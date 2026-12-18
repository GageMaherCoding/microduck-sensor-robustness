"""Re-score fixed IMU recovery methods on the same held-out walking tasks."""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from imu_robustness import FloatArray, ImuFault, Policy, Rollout, load_policy, roll_out, shared_horizon, simulator


class ImuRepair(Protocol):
    def reset(self) -> None: ...

    def step(self, observation: FloatArray, packet_age_steps: int) -> FloatArray: ...


class ConstantRate:
    """Propagate body-frame gravity using the last three valid gyro readings."""

    def __init__(self, dt: float):
        self.dt = dt
        self.gyro: deque[FloatArray] = deque(maxlen=3)
        self.last_gravity: FloatArray | None = None

    def reset(self) -> None:
        self.gyro.clear()
        self.last_gravity = None

    def step(self, observation: FloatArray, packet_age_steps: int) -> FloatArray:
        if packet_age_steps == 0:
            self.gyro.append(observation[:3].copy())
            self.last_gravity = observation[3:6].copy()
            return observation
        if self.last_gravity is None:
            raise ValueError("A stale IMU packet requires a preceding fresh packet.")

        velocity = np.mean(self.gyro, axis=0)
        speed = float(np.linalg.norm(velocity))
        gravity = self.last_gravity
        repaired = observation.copy()
        repaired[:3] = velocity
        if speed > 1e-8:
            # Gravity expressed in the robot's frame rotates opposite its body.
            axis = velocity / speed
            angle = -speed * packet_age_steps * self.dt
            cosine, sine = np.cos(angle), np.sin(angle)
            gravity = (gravity * cosine + np.cross(axis, gravity) * sine
                       + axis * np.dot(axis, gravity) * (1.0 - cosine))
        repaired[3:6] = gravity
        return repaired


@dataclass(frozen=True)
class Arm:
    policy: Policy
    repair: ImuRepair | None = None
    stop_after: int | None = None

    def run(self, env, seed: int, fault: ImuFault | None) -> Rollout:
        if self.repair is not None:
            self.repair.reset()
        return roll_out(
            env, self.policy, seed, fault, stop_after_steps=self.stop_after,
            repair_observation=self.repair.step if self.repair is not None else None,
        )


@dataclass(frozen=True)
class Score:
    seed: int
    onset_step: int
    gap_steps: int
    arm: str
    fell: bool
    pre_gap_fall: bool
    fell_by_recovery: bool
    steps: int
    stop_steps: int
    disturbed_steps: int
    paired_gap_steps: int
    gap_linear_m_s: float | None
    gap_yaw_rad_s: float | None
    stop_gap_linear_m_s: float | None
    stop_gap_yaw_rad_s: float | None
    paired_recovery_steps: int
    recovery_linear_m_s: float | None
    recovery_yaw_rad_s: float | None
    stop_recovery_linear_m_s: float | None
    stop_recovery_yaw_rad_s: float | None
    reset_sha256: str
    trajectory_sha256: str


def tracking(rollout: Rollout, start: int, stop: int) -> tuple[float | None, float | None]:
    if start >= stop:
        return None, None
    linear, yaw = rollout.errors[start:stop].mean(axis=0)
    return float(linear), float(yaw)


def score(seed: int, onset: int, gap: int, recovery: int, name: str,
          trial: Rollout, stop_rule: Rollout) -> Score:
    common = shared_horizon(seed, trial, stop_rule)
    gap_end = onset + gap
    recovery_end = gap_end + recovery
    return Score(
        seed, onset, gap, name, trial.fell, bool(gap and trial.fell and trial.steps <= onset),
        bool(trial.fell and trial.steps <= recovery_end), trial.steps, trial.stop_steps,
        trial.disturbed_steps, max(0, min(common, gap_end) - onset),
        *tracking(trial, onset, min(common, gap_end)),
        *tracking(stop_rule, onset, min(common, gap_end)),
        max(0, min(common, recovery_end) - gap_end),
        *tracking(trial, gap_end, min(common, recovery_end)),
        *tracking(stop_rule, gap_end, min(common, recovery_end)),
        trial.reset_sha256, trial.trajectory_sha256,
    )


def evaluate(arms: dict[str, Arm], plan: dict, out: Path) -> None:
    seeds = range(plan["first_test_seed"], plan["first_test_seed"] + plan["rollout_seeds"])
    reference = arms["request_stop"]
    with simulator() as env, out.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(Score.__dataclass_fields__), lineterminator="\n")
        writer.writeheader()
        for seed in seeds:
            healthy = reference.run(env, seed, None)
            for name, arm in arms.items():
                rollout = healthy if arm is reference else arm.run(env, seed, None)
                if arm.policy is reference.policy and rollout.trajectory_sha256 != healthy.trajectory_sha256:
                    raise RuntimeError(f"{name} altered a healthy trajectory at seed {seed}.")
                writer.writerow(asdict(score(seed, 0, 0, healthy.steps, name, rollout, healthy)))

            for onset in plan["onset_steps"]:
                for gap in plan["gap_steps"]:
                    fault = ImuFault(stale_start_step=onset, stale_steps=gap)
                    stop_run = reference.run(env, seed, fault)
                    for name, arm in arms.items():
                        rollout = stop_run if arm is reference else arm.run(env, seed, fault)
                        writer.writerow(asdict(score(seed, onset, gap, plan["recovery_steps"], name, rollout, stop_run)))
            output.flush()
            print(f"Scored seed {seed} with {len(arms)} arms", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Frozen alpha_walking ONNX")
    parser.add_argument("--mlp", type=Path)
    parser.add_argument("--gru", type=Path)
    parser.add_argument("--ppo-pair", metavar=("SEED", "CLEAN_ONNX", "FAULT_ONNX"), nargs=3,
                        action="append", default=[])
    parser.add_argument("--arms", nargs="+", help="Evaluate a named subset alongside request_stop")
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"), default=(1, 1),
                        help="Score one contiguous seed shard, with INDEX starting at 1")
    parser.add_argument("--protocol", type=Path, default=Path("evidence/imu-recovery/protocol.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.protocol.read_text(encoding="utf-8"))
    if args.out.exists():
        parser.error("Choose a new output CSV.")
    if sha256(args.policy.read_bytes()).hexdigest() != plan["policy_sha256"]:
        parser.error("The frozen walking policy does not match the evaluation protocol.")
    if args.ppo_pair and args.gru is None:
        parser.error("Provide the GRU checkpoint for the combined arm.")
    index, count = args.shard
    total_seeds = plan["rollout_seeds"]
    if not 1 <= index <= count <= total_seeds:
        parser.error("Use 1 <= shard INDEX <= COUNT <= rollout_seeds.")
    first = (index - 1) * total_seeds // count
    plan["first_test_seed"] += first
    plan["rollout_seeds"] = index * total_seeds // count - first

    from microduck_local.contract import CTRL_DT

    if abs(CTRL_DT * plan["control_hz"] - 1.0) > 1e-9:
        parser.error("The simulator timestep does not match the protocol.")
    alpha = load_policy(args.policy)
    arms = {
        "hold_last": Arm(alpha),
        "request_stop": Arm(alpha, stop_after=plan["stop_after_steps"]),
        "constant_rate": Arm(alpha, repair=ConstantRate(CTRL_DT)),
    }
    if args.mlp or args.gru:
        import torch

        from imu_temporal import load_estimator

        torch.set_num_threads(1)
        if args.mlp is not None:
            arms["mlp"] = Arm(alpha, repair=load_estimator(args.mlp))
        if args.gru is not None:
            arms["gru"] = Arm(alpha, repair=load_estimator(args.gru))
        for seed, clean, fault in args.ppo_pair:
            prefix = f"ppo_{int(seed)}"
            if f"{prefix}_fault" in arms:
                parser.error(f"PPO pair {seed} was provided more than once.")
            faulty = load_policy(Path(fault))
            arms[f"{prefix}_clean"] = Arm(load_policy(Path(clean)))
            arms[f"{prefix}_fault"] = Arm(faulty)
            arms[f"{prefix}_combined"] = Arm(faulty, repair=load_estimator(args.gru))

    if args.arms:
        requested = {*args.arms, "request_stop"}
        if missing := requested - arms.keys():
            parser.error(f"Unknown arms: {', '.join(sorted(missing))}.")
        arms = {name: arm for name, arm in arms.items() if name in requested}
    evaluate(arms, plan, args.out)


if __name__ == "__main__":
    main()
