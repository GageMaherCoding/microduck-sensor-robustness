import os
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from imu_robustness import ImuFault, ImuStream, PROFILES, Rollout, load_policy, pair, roll_out, simulator, stop_on_stale
from imu_yaw_calibration import YawOffset


class ImuStreamTests(unittest.TestCase):
    def test_clean_path_returns_the_exact_packet(self):
        observation = np.arange(61, dtype=np.float32)
        stream = ImuStream(ImuFault(), 123, 0.02)
        self.assertIs(stream.read(observation), observation)
        self.assertEqual(stream.disturbed_steps, 0)

    def test_bias_and_drift_only_change_selected_gyro_axes(self):
        observation = np.zeros(61, dtype=np.float32)
        stream = ImuStream(ImuFault(bias_rad_s=(0, 0, 0.2), drift_rad_s_per_s=(0.5, 0, 0)), 123, 0.02)
        np.testing.assert_allclose(stream.read(observation)[:3], [0, 0, 0.2])
        second = stream.read(observation)
        np.testing.assert_allclose(second[:3], [0.01, 0, 0.2])
        np.testing.assert_array_equal(second[3:], observation[3:])
        np.testing.assert_array_equal(observation, np.zeros(61, dtype=np.float32))

    def test_stale_imu_does_not_freeze_joints_or_commands(self):
        stream = ImuStream(ImuFault(stale_start_step=1, stale_steps=2), 123, 0.02)
        packets = [np.full(61, step, dtype=np.float32) for step in range(4)]
        delivered, ages = [], []
        for packet in packets:
            delivered.append(stream.read(packet))
            ages.append(stream.packet_age_steps)
        for step in (1, 2):
            np.testing.assert_array_equal(delivered[step][:6], packets[0][:6])
            np.testing.assert_array_equal(delivered[step][6:], packets[step][6:])
        np.testing.assert_array_equal(delivered[3], packets[3])
        self.assertEqual(stream.disturbed_steps, 2)
        self.assertEqual(ages, [0, 1, 2, 0])

    def test_stop_guard_changes_only_actor_twist_after_timeout(self):
        observation = np.arange(61, dtype=np.float32)
        self.assertIs(stop_on_stale(observation, age_steps=0, timeout_steps=5), observation)
        self.assertIs(stop_on_stale(observation, age_steps=5, timeout_steps=5), observation)
        stopped = stop_on_stale(observation, age_steps=6, timeout_steps=5)
        expected = np.arange(61, dtype=np.float32)
        expected[48:51] = 0.0
        np.testing.assert_array_equal(stopped, expected)
        np.testing.assert_array_equal(observation, np.arange(61, dtype=np.float32))

    def test_noise_repeats_only_with_same_seed(self):
        fault = ImuFault(noise_std_rad_s=0.06)
        observation = np.zeros(61, dtype=np.float32)
        streams = [ImuStream(fault, seed, 0.02) for seed in (123, 123, 124)]
        for _ in range(5):
            a, b, c = (stream.read(observation) for stream in streams)
            np.testing.assert_array_equal(a, b)
            self.assertFalse(np.array_equal(a, c))


class PairTests(unittest.TestCase):
    def test_pairs_refuse_different_initial_states_or_commands(self):
        clean = Rollout("reset", "clean", np.ones((2, 2)), np.zeros((2, 13), dtype=np.float32), False, 0)
        with self.assertRaisesRegex(ValueError, "Unequal reset"):
            pair(123, "example", clean, replace(clean, reset_sha256="other reset"))
        with self.assertRaisesRegex(ValueError, "Unequal command"):
            pair(123, "example", clean, replace(clean, commands=np.ones_like(clean.commands)))

    def test_tracking_errors_use_the_shared_horizon(self):
        clean = Rollout("reset", "clean", np.array([[1, 2], [9, 9]]),
                        np.zeros((2, 13), dtype=np.float32), False, 0)
        fault = Rollout("reset", "fault", np.array([[3, 4]]), clean.commands[:1], True, 1)
        result = pair(123, "test", clean, fault)
        self.assertEqual((result.clean_steps, result.fault_steps, result.shared_steps), (2, 1, 1))
        self.assertEqual((result.clean_linear_m_s, result.fault_linear_m_s), (1, 3))
        self.assertEqual((result.clean_yaw_rad_s, result.fault_yaw_rad_s), (2, 4))
        self.assertTrue(result.fault_fell)


class CalibrationTests(unittest.TestCase):
    def test_frozen_offset_preserves_real_turns_and_leaves_other_channels_unchanged(self):
        calibration = YawOffset.from_stationary(np.array([0.58, 0.6, 0.62], dtype=np.float32))
        seen = []

        def policy(observation):
            seen.append(observation.copy())
            return np.zeros(14, dtype=np.float32)

        prediction = calibration.wrap(policy)
        sample = np.arange(61, dtype=np.float32)
        # Motion continues throughout these samples. The estimator must not
        # start interpreting a sustained legitimate turn as a changing bias.
        actual_yaw = [0.0, *([0.45] * 10), -0.7, 0.0]
        for yaw in actual_yaw:
            sample[2] = 0.6 + yaw
            prediction(sample)
            self.assertAlmostEqual(float(sample[2]), 0.6 + yaw, places=6)
        np.testing.assert_allclose([packet[2] for packet in seen], actual_yaw, atol=1e-6)
        for packet in seen:
            np.testing.assert_array_equal(packet[3:], sample[3:])
            np.testing.assert_array_equal(packet[:2], sample[:2])

    def test_calibration_rejects_missing_or_invalid_stationary_evidence(self):
        with self.assertRaisesRegex(ValueError, "stationary yaw samples"):
            YawOffset.from_stationary(np.array([], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "stationary yaw samples"):
            YawOffset.from_stationary(np.array([np.nan], dtype=np.float32))


@unittest.skipUnless(os.environ.get("MICRODUCK_ALPHA_WALKING"), "Set MICRODUCK_ALPHA_WALKING for MuJoCo checks.")
class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = staticmethod(load_policy(Path(os.environ["MICRODUCK_ALPHA_WALKING"])))

    def test_real_policy_zero_parity_and_fault_repeatability(self):
        with simulator() as env:
            clean = roll_out(env, self.policy, 123, None)
            fault = roll_out(env, self.policy, 123, PROFILES["yaw-bias-0.6"])
            clean_wrapped = roll_out(env, self.policy, 123, ImuFault())
            fault_repeat = roll_out(env, self.policy, 123, PROFILES["yaw-bias-0.6"])
        zero = pair(123, "clean", clean, clean_wrapped)
        self.assertEqual(zero.clean_trajectory_sha256, zero.fault_trajectory_sha256)
        self.assertEqual(zero.clean_yaw_rad_s, zero.fault_yaw_rad_s)
        self.assertEqual(zero.clean_fell, zero.fault_fell)
        self.assertEqual(zero.disturbed_steps, 0)
        comparison = pair(123, "yaw-bias-0.6", clean, fault)
        self.assertNotEqual(comparison.clean_trajectory_sha256, comparison.fault_trajectory_sha256)
        self.assertEqual(comparison.disturbed_steps, fault.steps)
        self.assertEqual(fault.trajectory_sha256, fault_repeat.trajectory_sha256)
        np.testing.assert_array_equal(fault.errors, fault_repeat.errors)

    def test_truth_does_not_change_when_actor_ignores_corrupted_input(self):
        def fixed_action(_observation):
            return np.zeros(14, dtype=np.float32)

        with simulator() as env:
            clean = roll_out(env, fixed_action, 123, None)
            fault = roll_out(env, fixed_action, 123, PROFILES["yaw-bias-0.6"])
            stale = ImuFault(stale_start_step=1, stale_steps=20)
            guard = roll_out(env, fixed_action, 123, stale, stop_after_steps=5)
        result = pair(123, "yaw-bias-0.6", clean, fault)
        self.assertGreater(result.disturbed_steps, 0)
        self.assertEqual(result.clean_trajectory_sha256, result.fault_trajectory_sha256)
        np.testing.assert_array_equal(clean.errors, fault.errors)
        self.assertEqual(result.clean_fell, result.fault_fell)
        self.assertGreater(guard.stop_steps, 0)
        self.assertEqual(clean.trajectory_sha256, guard.trajectory_sha256)
        np.testing.assert_array_equal(clean.commands, guard.commands)
        np.testing.assert_array_equal(clean.errors, guard.errors)


if __name__ == "__main__":
    unittest.main()
