"""Warm-start matched clean and IMU-outage PPO continuations in simulation."""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import gymnasium as gym
import numpy as np
import onnx
from onnx import helper, numpy_helper
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import DummyVecEnv
import torch
from torch import nn

from imu_robustness import ACTION_SIZE, IMU, OBS_SIZE, load_policy, simulator


HIDDEN = (512, 256, 128)
OPTIMIZER_SEEDS = (31, 47, 59)
VALUE_FIT_FIRST_SEED = 41_000
VALUE_FIT_EPISODES = 24
VALUE_FIT_EPOCHS = 10
N_ENVS = 4
N_STEPS = 512
GAMMA = 0.98
LEARNING_RATE = 2e-5
REWARD_SCALE = 0.02
GAP_RANGE = (5, 20)
FRESH_RANGE = (35, 115)


def read_teacher(path: Path):
    """Read the released ONNX actor only if its operators match the transplant."""
    graph = onnx.load(path).graph
    ops = ("Sub", "Div", "Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm")
    if tuple(node.op_type for node in graph.node) != ops:
        raise ValueError("Unsupported teacher architecture. Expected input normalization and four ELU/linear blocks.")
    tensors = {tensor.name: numpy_helper.to_array(tensor).copy() for tensor in graph.initializer}
    input_name = graph.input[0].name
    for node in graph.node:
        if node.input[0] != input_name:
            raise ValueError("Teacher actor is not a single chain of layers.")
        input_name = node.output[0]
        attributes = {item.name: helper.get_attribute_value(item) for item in node.attribute}
        expected = {"alpha": 1.0, "beta": 1.0, "transB": 1} if node.op_type == "Gemm" else (
            {"alpha": 1.0} if node.op_type == "Elu" else {}
        )
        if attributes != expected:
            raise ValueError(f"Unsupported {node.op_type} attributes: {attributes}.")
    if input_name != graph.output[0].name:
        raise ValueError("Teacher graph output is not its final linear layer.")

    mean = tensors[graph.node[0].input[1]].reshape(-1)
    std = tensors[graph.node[1].input[1]].reshape(-1)
    if mean.shape != (OBS_SIZE,) or std.shape != mean.shape or np.any(std <= 0):
        raise ValueError("Expected positive scales for all 61 teacher observations.")
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Teacher normalization must be finite.")
    layers = [(tensors[node.input[1]], tensors[node.input[2]]) for node in graph.node if node.op_type == "Gemm"]
    dimensions = (OBS_SIZE, *HIDDEN, ACTION_SIZE)
    shapes = zip(dimensions[:-1], dimensions[1:], strict=True)
    for (in_features, out_features), (weight, bias) in zip(shapes, layers, strict=True):
        if weight.shape != (out_features, in_features) or bias.shape != (out_features,):
            raise ValueError("Teacher layer dimensions do not match the published control contract.")
    return mean, std, layers


class FixedNormalization(BaseFeaturesExtractor):
    """Apply the teacher's normalization inside both the trainer and export."""

    def __init__(self, observation_space: gym.Space, mean: np.ndarray, std: np.ndarray):
        super().__init__(observation_space, features_dim=OBS_SIZE)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return (observations - self.mean) / self.std


class OutageTrainingEnv(gym.Wrapper):
    """Simulate packet losses without altering physics, rewards, or commands."""

    def __init__(self, env: gym.Env, *, fault_training: bool, schedule_seed: int):
        super().__init__(env)
        self.fault_training = fault_training
        self.schedule_rng = np.random.default_rng(schedule_seed)
        self.last_packet: np.ndarray | None = None
        self.fresh_left = self.gap_left = 0
        self.transitions = self.corrupted_transitions = 0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.last_packet = observation[IMU].copy()
        self.fresh_left = int(self.schedule_rng.integers(FRESH_RANGE[0], FRESH_RANGE[1] + 1))
        self.gap_left = 0
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.transitions += 1
        if self.gap_left == 0 and self.fresh_left == 0:
            self.gap_left = int(self.schedule_rng.integers(GAP_RANGE[0], GAP_RANGE[1] + 1))
        if self.gap_left:
            self.gap_left -= 1
            if self.fault_training and not (terminated or truncated):
                assert self.last_packet is not None
                observation = observation.copy()
                observation[IMU] = self.last_packet
                self.corrupted_transitions += 1
            if self.gap_left == 0:
                self.fresh_left = int(self.schedule_rng.integers(FRESH_RANGE[0], FRESH_RANGE[1] + 1))
        else:
            self.last_packet = observation[IMU].copy()
            self.fresh_left -= 1
        return observation, REWARD_SCALE * reward, terminated, truncated, info


def make_model(mean, std, seed, *, fault_training):
    env = DummyVecEnv([
        lambda rank=rank: OutageTrainingEnv(simulator(), fault_training=fault_training,
                                            schedule_seed=60_000 + seed * N_ENVS + rank)
        for rank in range(N_ENVS)
    ])
    model = PPO(
        "MlpPolicy", env, seed=seed, device="cpu",
        n_steps=N_STEPS, batch_size=256, n_epochs=4, gamma=GAMMA,
        learning_rate=LEARNING_RATE, target_kl=0.015,
        policy_kwargs={
            "features_extractor_class": FixedNormalization,
            "features_extractor_kwargs": {"mean": mean, "std": std},
            "activation_fn": nn.ELU, "net_arch": {"pi": list(HIDDEN), "vf": [128, 64]},
            "log_std_init": -2.8, "ortho_init": False,
        },
    )
    env.seed(30_000 + 10 * seed)
    return model, env


def copy_actor(model, layers):
    actor = [layer for layer in model.policy.mlp_extractor.policy_net if isinstance(layer, nn.Linear)]
    with torch.no_grad():
        for layer, (weight, bias) in zip([*actor, model.policy.action_net], layers, strict=True):
            layer.weight.copy_(torch.from_numpy(weight))
            layer.bias.copy_(torch.from_numpy(bias))


def collect_teacher_returns(teacher):
    observations, actions, returns = [], [], []
    with simulator() as env:
        for index in range(VALUE_FIT_EPISODES):
            observation, _ = env.reset(seed=VALUE_FIT_FIRST_SEED + index)
            rewards = []
            done = False
            while not done:
                action = teacher(observation)
                observations.append(observation.copy())
                actions.append(action.copy())
                observation, reward, terminated, truncated, _ = env.step(action)
                rewards.append(REWARD_SCALE * reward)
                done = terminated or truncated
            running = 0.0
            targets = []
            for reward in reversed(rewards):
                running = reward + GAMMA * running
                targets.append(running)
            returns.extend(reversed(targets))
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32), np.asarray(returns, dtype=np.float32)


def fit_value_function(model, observations, returns, seed):
    critic = model.policy
    optimizer = torch.optim.Adam(
        [*critic.mlp_extractor.value_net.parameters(), *critic.value_net.parameters()], lr=0.001
    )
    inputs = torch.from_numpy(observations)
    targets = torch.from_numpy(returns)
    rng = np.random.default_rng(seed)
    for _ in range(VALUE_FIT_EPOCHS):
        order = rng.permutation(len(inputs))
        for start in range(0, len(inputs), 512):
            subset = order[start:start + 512]
            predicted = critic.predict_values(inputs[subset]).flatten()
            loss = nn.functional.mse_loss(predicted, targets[subset])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


class DeterministicActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.features = policy.features_extractor
        self.hidden = policy.mlp_extractor.policy_net
        self.actions = policy.action_net
        self.register_buffer("low", torch.tensor(policy.action_space.low))
        self.register_buffer("high", torch.tensor(policy.action_space.high))

    def forward(self, obs):
        return torch.clamp(self.actions(self.hidden(self.features(obs))), self.low, self.high)


def export_actor(model, path: Path, observations: np.ndarray) -> float:
    actor = DeterministicActor(model.policy).eval()
    torch.onnx.export(
        actor, (torch.zeros(1, OBS_SIZE, dtype=torch.float32),), str(path),
        input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False,
    )
    loaded = load_policy(path)
    expected = model.predict(observations, deterministic=True)[0]
    error = float(np.max(np.abs(np.stack([loaded(obs) for obs in observations]) - expected)))
    if not error <= 2e-5:
        raise RuntimeError(f"Export and training actor differ by {error}.")
    return error


def train(args):
    mean, std, layers = read_teacher(args.teacher)
    teacher = load_policy(args.teacher)
    args.out.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    observations, actions, returns = collect_teacher_returns(teacher)
    print(f"Collected {len(observations):,} critic warm-start transitions", flush=True)
    probe = observations[::max(1, len(observations) // 256)]
    probe_actions = actions[::max(1, len(observations) // 256)]
    records = []
    metadata = {
        "teacher_sha256": sha256(args.teacher.read_bytes()).hexdigest(),
        "initialization": "Copy teacher normalization and all mean-actor layers from ONNX. Fit critic on clean Monte Carlo returns.",
        "value_fit_ep_seeds": list(range(VALUE_FIT_FIRST_SEED, VALUE_FIT_FIRST_SEED + VALUE_FIT_EPISODES)),
        "value_fit_transitions": len(observations),
        "value_fit_epochs": VALUE_FIT_EPOCHS,
        "optimizer_seeds": args.seeds,
        "training_env_seed_formula": "30000 + 10 * optimizer_seed + env_rank",
        "packet_schedule_seed_formula": "60000 + 4 * optimizer_seed + env_rank",
        "fault_gap_steps_inclusive": GAP_RANGE,
        "fresh_steps_between_gaps_inclusive": FRESH_RANGE,
        "envs": N_ENVS,
        "rollout_steps_per_env": N_STEPS,
        "steps_per_arm": args.steps,
        "gamma": GAMMA,
        "reward_scale": REWARD_SCALE,
        "learning_rate": LEARNING_RATE,
        "batch_size": 256,
        "epochs_per_update": 4,
        "target_kl": .015,
        "actor_log_std_init": -2.8,
        "simulator": "imu_robustness.simulator() (MuJoCo XML actuator, fixed initial center-of-mass ranges, no velocity pushes)",
        "torch_version": torch.__version__,
        "runs": records,
    }
    for seed in args.seeds:
        (args.out / f"seed-{seed}").mkdir()
        clean, clean_env = make_model(mean, std, seed, fault_training=False)
        try:
            copy_actor(clean, layers)
            max_error = float(np.max(np.abs(clean.predict(probe, deterministic=True)[0] - probe_actions)))
            if not max_error <= 2e-5:
                raise RuntimeError(f"Warm-start actor differs from teacher by {max_error}.")
            fit_value_function(clean, observations, returns, seed)
            start_weights = deepcopy(clean.policy.state_dict())
            for arm in ("clean", "fault"):
                actor, env = (clean, clean_env) if arm == "clean" else make_model(mean, std, seed, fault_training=True)
                try:
                    actor.policy.load_state_dict(start_weights)
                    actor.learn(total_timesteps=args.steps)
                    if actor.num_timesteps != args.steps:
                        raise RuntimeError("PPO must use the same exact transition budget in both arms.")
                    path = args.out / f"seed-{seed}" / f"{arm}_ppo.onnx"
                    export_error = export_actor(actor, path, probe)
                    records.append({
                        "seed": seed, "arm": arm, "path": str(path.relative_to(args.out)),
                        "timesteps": actor.num_timesteps, "initial_actor_max_error": max_error,
                        "stale_inputs_before_policy": sum(item.corrupted_transitions for item in env.envs),
                        "export_max_error": export_error, "sha256": sha256(path.read_bytes()).hexdigest(),
                    })
                    (args.out / "training.json").write_text(json.dumps(metadata, indent=2) + "\n")
                    print(f"Seed {seed} {arm}: {actor.num_timesteps:,} steps, saved {path.name}; elapsed {monotonic() - started:.0f}s", flush=True)
                finally:
                    if arm == "fault":
                        env.close()
        finally:
            clean_env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(OPTIMIZER_SEEDS))
    parser.add_argument("--steps", type=int, default=24_576)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % (N_ENVS * N_STEPS):
        parser.error(f"--steps must be a positive multiple of {N_ENVS * N_STEPS}.")
    if any(seed < 0 for seed in args.seeds) or len(args.seeds) != len(set(args.seeds)):
        parser.error("Provide unique nonnegative optimization seeds.")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    train(args)


if __name__ == "__main__":
    main()
