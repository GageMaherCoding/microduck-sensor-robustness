"""Compare a packet-age stop rule with holding the last IMU packet."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

from imu_robustness import ImuFault, Rollout, load_policy, roll_out, shared_horizon, simulator


@dataclass(frozen=True)
class Arm:
    steps: int
    fell: bool
    stop_steps: int
    mean_linear_m_s: float
    mean_yaw_rad_s: float
    trajectory_sha256: str


@dataclass(frozen=True)
class StaleTrial:
    seed: int
    onset_step: int
    gap_steps: int
    shared_steps: int
    reset_sha256: str
    healthy: Arm
    hold_last: Arm
    request_stop: Arm


def score(rollout: Rollout, shared: int) -> Arm:
    linear, yaw = (float(value) for value in rollout.errors[:shared].mean(axis=0))
    return Arm(rollout.steps, rollout.fell, rollout.stop_steps, linear, yaw, rollout.trajectory_sha256)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("evidence/stale-sweep-run.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Choose a new output file. {args.out} already exists.")
    plan = json.loads(args.protocol.read_text(encoding="utf-8"))
    if sha256(args.policy.read_bytes()).hexdigest() != plan["policy_sha256"]:
        parser.error("The policy does not match the frozen protocol.")

    policy = load_policy(args.policy)
    timeout = plan["stop_if_age_steps_exceeds"]
    rows = []
    with simulator() as env:
        for seed in range(plan["first_test_seed"], plan["first_test_seed"] + plan["rollout_seeds"]):
            healthy = roll_out(env, policy, seed, None)
            healthy_guarded = roll_out(env, policy, seed, None, stop_after_steps=timeout)
            if healthy_guarded.stop_steps or healthy.trajectory_sha256 != healthy_guarded.trajectory_sha256:
                raise RuntimeError(f"Guard affected healthy packets at seed {seed}.")
            for onset in plan["onset_steps"]:
                for gap in plan["gap_steps"]:
                    fault = ImuFault(stale_start_step=onset, stale_steps=gap)
                    hold_last = roll_out(env, policy, seed, fault)
                    stop = roll_out(env, policy, seed, fault, stop_after_steps=timeout)
                    shared = shared_horizon(seed, healthy, hold_last, stop)
                    if gap <= timeout and (stop.stop_steps or hold_last.trajectory_sha256 != stop.trajectory_sha256):
                        raise RuntimeError(f"Guard activated before timeout at seed {seed}.")
                    rows.append(StaleTrial(
                        seed, onset, gap, shared, healthy.reset_sha256,
                        score(healthy, shared), score(hold_last, shared), score(stop, shared),
                    ))

    with args.out.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(asdict(row), separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} matched three-arm trials to {args.out}")


if __name__ == "__main__":
    main()
