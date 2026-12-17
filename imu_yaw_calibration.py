"""Evaluate a fixed yaw gyro offset estimated before walking begins."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from imu_robustness import FloatArray, ImuFault, Policy, load_policy, roll_out, shared_horizon, simulator


YAW_GYRO = 2


@dataclass(frozen=True)
class YawOffset:
    rad_s: float

    @classmethod
    def from_stationary(cls, measured_yaw: FloatArray) -> YawOffset:
        """Fit once to samples from an externally confirmed stationary interval."""
        if measured_yaw.ndim != 1 or not measured_yaw.size or not np.isfinite(measured_yaw).all():
            raise ValueError("Calibration needs a nonempty vector of finite stationary yaw samples.")
        return cls(float(measured_yaw.mean(dtype=np.float64)))

    def wrap(self, policy: Policy) -> Policy:
        def calibrated(observation: FloatArray) -> FloatArray:
            corrected = observation.copy()
            corrected[YAW_GYRO] -= self.rad_s
            return policy(corrected)

        return calibrated


def simulated_stationary_yaw(seed: int, count: int, bias_rad_s: float) -> FloatArray:
    from microduck_local.contract import NOISE_GYRO

    # Commissioning is a separate period when the robot is held still. Its
    # packet noise doesn't advance the walker reset RNG or need the simulator's
    # hidden state. The same stationary draws serve each signed-bias arm.
    rng = np.random.default_rng([seed, 20261218])
    return (rng.uniform(-NOISE_GYRO, NOISE_GYRO, count) + bias_rad_s).astype(np.float32)


@dataclass(frozen=True)
class CalibrationTrial:
    seed: int
    bias_rad_s: float
    estimated_bias_rad_s: float
    clean_steps: int
    uncalibrated_steps: int
    calibrated_steps: int
    shared_steps: int
    clean_fell: bool
    uncalibrated_fell: bool
    calibrated_fell: bool
    clean_yaw_error_rad_s: float
    uncalibrated_yaw_error_rad_s: float
    calibrated_yaw_error_rad_s: float
    clean_linear_error_m_s: float
    uncalibrated_linear_error_m_s: float
    calibrated_linear_error_m_s: float
    reset_sha256: str
    clean_trajectory_sha256: str
    uncalibrated_trajectory_sha256: str
    calibrated_trajectory_sha256: str


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("evidence/yaw-calibration-run.json"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Choose a new output file. {args.out} already exists.")
    plan = json.loads(args.protocol.read_text(encoding="utf-8"))
    if sha256(args.policy.read_bytes()).hexdigest() != plan["policy_sha256"]:
        parser.error("The policy does not match the frozen protocol.")

    policy = load_policy(args.policy)
    rows = []
    with simulator() as env:
        for seed in range(plan["first_test_seed"], plan["first_test_seed"] + plan["rollout_seeds"]):
            clean = roll_out(env, policy, seed, None)
            for bias in plan["biases_rad_s"]:
                stationary = simulated_stationary_yaw(seed, plan["stationary_samples"], bias)
                calibration = YawOffset.from_stationary(stationary)
                fault = ImuFault(bias_rad_s=(0, 0, bias))
                uncalibrated = roll_out(env, policy, seed, fault) if bias else clean
                calibrated = roll_out(env, calibration.wrap(policy), seed, fault)
                shared = shared_horizon(seed, clean, uncalibrated, calibrated)
                measurements = [tuple(map(float, rollout.errors[:shared].mean(axis=0)))
                                for rollout in (clean, uncalibrated, calibrated)]
                linear, yaw = zip(*measurements, strict=True)
                rows.append(CalibrationTrial(
                    seed, bias, calibration.rad_s,
                    clean.steps, uncalibrated.steps, calibrated.steps, shared,
                    clean.fell, uncalibrated.fell, calibrated.fell,
                    *yaw, *linear, clean.reset_sha256, clean.trajectory_sha256,
                    uncalibrated.trajectory_sha256, calibrated.trajectory_sha256,
                ))

    with args.out.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(asdict(row), separators=(",", ":")) + "\n")
    print(f"Wrote {len(rows)} matched calibration trials to {args.out}")


if __name__ == "__main__":
    main()
