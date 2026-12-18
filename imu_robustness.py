"""Paired sensor-fault evaluation of the shipped Microduck walking policy."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
import math
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from microduck_local.walk_env import MicroduckWalkEnv


FloatArray = NDArray[np.float32]
IMU = slice(0, 6)
GYRO = slice(0, 3)
COMMANDS = slice(48, 61)
TWIST = slice(48, 51)
OBS_SIZE = 61
ACTION_SIZE = 14


@dataclass(frozen=True)
class ImuFault:
    bias_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drift_rad_s_per_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    noise_std_rad_s: float = 0.0
    stale_start_step: int = 250
    stale_steps: int = 0

    def __post_init__(self) -> None:
        if len(self.bias_rad_s) != 3 or len(self.drift_rad_s_per_s) != 3:
            raise ValueError("Gyroscope bias and drift need x, y, and z values.")
        if not all(math.isfinite(x) for x in (*self.bias_rad_s, *self.drift_rad_s_per_s, self.noise_std_rad_s)):
            raise ValueError("IMU settings must be finite.")
        if self.noise_std_rad_s < 0 or self.stale_start_step < 1 or self.stale_steps < 0:
            raise ValueError("Noise and packet count cannot be negative, and a gap needs a prior packet.")


PROFILES = {
    "clean": ImuFault(),
    "yaw-bias-0.2": ImuFault(bias_rad_s=(0, 0, 0.2)),
    "yaw-bias-0.6": ImuFault(bias_rad_s=(0, 0, 0.6)),
    "roll-drift-noise": ImuFault(drift_rad_s_per_s=(0.03, 0, 0), noise_std_rad_s=0.06),
    "imu-stale-100ms": ImuFault(stale_steps=5),
    "imu-stale-400ms": ImuFault(stale_steps=20),
}


class ImuStream:
    """Transform policy input without owning physics or the simulator RNG."""

    def __init__(self, fault: ImuFault, seed: int, dt: float) -> None:
        self.fault = fault
        self.dt = dt
        self.rng = np.random.default_rng([seed, 20261217])
        self.last_packet: FloatArray | None = None
        self.step = 0
        self.disturbed_steps = 0
        self.packet_age_steps = 0
        self.bias = np.asarray(fault.bias_rad_s, dtype=np.float32)
        self.drift = np.asarray(fault.drift_rad_s_per_s, dtype=np.float32)
        self.adjust_gyro = bool(np.any(self.bias) or np.any(self.drift) or fault.noise_std_rad_s)

    def read(self, observation: FloatArray) -> FloatArray:
        """Deliver a fresh packet, or hold the last packet during a gap."""
        if observation.shape != (OBS_SIZE,):
            raise ValueError("Expected the 61-element Microduck observation.")
        step = self.step
        self.step += 1
        fault = self.fault
        if not (self.adjust_gyro or fault.stale_steps):
            return observation

        result = observation.copy()
        if fault.stale_start_step <= step < fault.stale_start_step + fault.stale_steps:
            assert self.last_packet is not None
            result[IMU] = self.last_packet
            self.packet_age_steps += 1
        else:
            self.packet_age_steps = 0
            if self.adjust_gyro:
                result[GYRO] += self.bias + self.drift * (step * self.dt)
                if fault.noise_std_rad_s:
                    result[GYRO] += self.rng.normal(0.0, fault.noise_std_rad_s, 3).astype(np.float32)
            self.last_packet = result[IMU].copy()
        self.disturbed_steps += int(not np.array_equal(result[IMU], observation[IMU]))
        return result


def stop_on_stale(observation: FloatArray, age_steps: int, timeout_steps: int) -> FloatArray:
    """Ask the actor to stop after a transport timeout, without changing tracking truth."""
    if age_steps <= timeout_steps:
        return observation
    request = observation.copy()
    request[TWIST] = 0.0
    return request


Policy = Callable[[FloatArray], FloatArray]


def load_policy(path: Path) -> Policy:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    model_input, = session.get_inputs()
    model_output, = session.get_outputs()
    if model_input.shape[-1] != OBS_SIZE or model_output.shape[-1] != ACTION_SIZE:
        raise ValueError("Expected the 61-observation, 14-action Microduck policy.")

    def predict(observation: FloatArray) -> FloatArray:
        return session.run([model_output.name], {model_input.name: observation[None]})[0][0]

    return predict


@dataclass(frozen=True)
class Rollout:
    reset_sha256: str
    trajectory_sha256: str
    errors: NDArray[np.float64]
    commands: FloatArray
    fell: bool
    disturbed_steps: int
    stop_steps: int = 0

    @property
    def steps(self) -> int:
        return len(self.errors)


def simulator() -> MicroduckWalkEnv:
    from microduck_local.walk_env import HEAD_COM_STAGES, TRUNK_COM_STAGES, MicroduckWalkEnv

    # Keep the ranges used by the first five eval-walk episodes. The upstream
    # curriculum otherwise widens center-of-mass randomization after 12,000
    # steps, which would make repeated resets at the same seed incomparable.
    return MicroduckWalkEnv(
        push_robot=False, actuator_force="xml",
        trunk_com_offset_m=TRUNK_COM_STAGES[0][1],
        head_com_offset_m=HEAD_COM_STAGES[0][1],
    )


def roll_out(
    env: MicroduckWalkEnv,
    policy: Policy,
    seed: int,
    fault: ImuFault | None,
    *,
    stop_after_steps: int | None = None,
    repair_observation: Callable[[FloatArray, int], FloatArray] | None = None,
) -> Rollout:
    from microduck_local.contract import CTRL_DT
    from microduck_local.walk_env import DR_MODEL_FIELDS

    observation, _ = env.reset(seed=seed)
    reset = sha256(observation.tobytes())
    for array in (env.data.qpos, env.data.qvel, *(getattr(env.model, field) for field in DR_MODEL_FIELDS)):
        reset.update(array.tobytes())
    stream = ImuStream(fault, seed, CTRL_DT) if fault is not None else None
    trajectory = sha256()
    errors, commands = [], []
    stop_steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        policy_input = observation if stream is None else stream.read(observation)
        age = stream.packet_age_steps if stream is not None else 0
        if repair_observation is not None:
            policy_input = repair_observation(policy_input, age)
        if stop_after_steps is not None:
            guarded_input = stop_on_stale(policy_input, age, stop_after_steps)
            stop_steps += int(guarded_input is not policy_input)
            policy_input = guarded_input
        action = policy(policy_input)
        if action.shape != (ACTION_SIZE,) or not np.isfinite(action).all():
            raise ValueError("Policy must output 14 finite actions.")
        observation, _, terminated, truncated, _ = env.step(action)
        linear = env.body_lin_vel()[:2]
        yaw = env.data.sensordata[env.gyro_adr][2]
        if not (np.isfinite(linear).all() and math.isfinite(yaw)
                and np.isfinite(env.data.qpos).all() and np.isfinite(env.data.qvel).all()):
            raise RuntimeError("Simulator state is nonfinite. Refusing to count it as a fall.")
        if terminated and not (
            env._projected_gravity()[2] > env.FALL_GRAVITY_Z
            or env.data.xpos[env.trunk_body_id][2] < env.FALL_HEIGHT
        ):
            raise RuntimeError("Episode terminated without a physical fall.")
        # Match eval-walk's post-step tracking convention. These reads never
        # consult the injected IMU, even when yaw was intentionally biased.
        command = env.twist_cmd
        errors.append((float(np.linalg.norm(command[:2] - linear)), abs(float(command[2] - yaw))))
        commands.append(observation[COMMANDS].copy())
        for array in (action, env.data.qpos, env.data.qvel):
            trajectory.update(array.tobytes())
    return Rollout(reset.hexdigest(), trajectory.hexdigest(), np.asarray(errors),
                   np.asarray(commands), bool(terminated), stream.disturbed_steps if stream else 0,
                   stop_steps)


@dataclass(frozen=True)
class PairedTrial:
    seed: int
    profile: str
    clean_steps: int
    fault_steps: int
    shared_steps: int
    clean_fell: bool
    fault_fell: bool
    disturbed_steps: int
    clean_linear_m_s: float
    fault_linear_m_s: float
    clean_yaw_rad_s: float
    fault_yaw_rad_s: float
    reset_sha256: str
    clean_trajectory_sha256: str
    fault_trajectory_sha256: str


def shared_horizon(seed: int, *rollouts: Rollout) -> int:
    reference = max(rollouts, key=lambda rollout: rollout.steps)
    for rollout in rollouts:
        if reference.reset_sha256 != rollout.reset_sha256:
            raise ValueError(f"Unequal reset for seed {seed}.")
        if not np.array_equal(reference.commands[:rollout.steps], rollout.commands):
            raise ValueError(f"Unequal command sequence for seed {seed}.")
    return min(rollout.steps for rollout in rollouts)


def pair(seed: int, profile: str, clean: Rollout, fault: Rollout) -> PairedTrial:
    shared = shared_horizon(seed, clean, fault)
    clean_linear, clean_yaw = (float(value) for value in clean.errors[:shared].mean(axis=0))
    fault_linear, fault_yaw = (float(value) for value in fault.errors[:shared].mean(axis=0))
    return PairedTrial(
        seed, profile, clean.steps, fault.steps, shared, clean.fell, fault.fell, fault.disturbed_steps,
        clean_linear, fault_linear, clean_yaw, fault_yaw, clean.reset_sha256,
        clean.trajectory_sha256, fault.trajectory_sha256,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Path to the shipped alpha_walking.onnx")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--profiles", nargs="+", choices=tuple(PROFILES), default=list(PROFILES))
    parser.add_argument("--out", type=Path, required=True, help="Destination for paired CSV results")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("Use at least one episode and a nonnegative seed.")
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("List each profile only once.")
    if args.out.exists():
        parser.error(f"Choose a new output file. {args.out} already exists.")

    policy = load_policy(args.policy)
    rows = []
    with simulator() as env:
        for seed in range(args.seed, args.seed + args.episodes):
            clean = roll_out(env, policy, seed, None)
            for profile in args.profiles:
                trial = pair(seed, profile, clean, roll_out(env, policy, seed, PROFILES[profile]))
                if profile == "clean" and (
                    trial.clean_trajectory_sha256 != trial.fault_trajectory_sha256
                    or trial.clean_linear_m_s != trial.fault_linear_m_s
                    or trial.clean_yaw_rad_s != trial.fault_yaw_rad_s
                    or trial.clean_steps != trial.fault_steps or trial.clean_fell != trial.fault_fell
                    or trial.disturbed_steps
                ):
                    raise RuntimeError(f"Zero-fault path differs from unwrapped rollout for seed {seed}.")
                rows.append(trial)

    with args.out.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(PairedTrial)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(asdict, rows))
    print(f"Wrote {len(rows)} paired trials across {args.episodes} rollout seeds to {args.out}")


if __name__ == "__main__":
    main()
