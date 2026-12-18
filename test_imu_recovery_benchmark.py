from dataclasses import replace
import unittest

import numpy as np

from imu_recovery_benchmark import ConstantRate, score
from imu_robustness import Rollout


class RecoveryBenchmarkTests(unittest.TestCase):
    def test_rate_propagation_preserves_fresh_inputs_and_moves_gravity_into_body_frame(self):
        repair = ConstantRate(0.02)
        fresh = np.zeros(61, dtype=np.float32)
        fresh[2:4] = (np.pi / 2, 1.0)
        self.assertIs(repair.step(fresh, 0), fresh)

        stale = fresh.copy()
        stale[6:] = np.arange(55)
        prediction = repair.step(stale, 50)
        np.testing.assert_allclose(prediction[3:6], (0.0, -1.0, 0.0), atol=1e-6)
        np.testing.assert_array_equal(prediction[6:], stale[6:])
        np.testing.assert_array_equal(stale[3:6], fresh[3:6])

        repair.reset()
        with self.assertRaisesRegex(ValueError, "preceding fresh"):
            repair.step(stale, 1)

    def test_a_fall_cannot_improve_outage_tracking_by_shortening_only_one_arm(self):
        baseline = Rollout("reset", "stop", np.array([[1, 2], [1, 2], [6, 7], [90, 90]]),
                           np.zeros((4, 13), dtype=np.float32), False, 2)
        trial = replace(baseline, trajectory_sha256="trial", errors=np.array([[2, 3], [2, 3], [4, 5]]),
                        commands=baseline.commands[:3], fell=True)
        outcome = score(1, onset=2, gap=2, recovery=2, name="trial", trial=trial, stop_rule=baseline)
        self.assertTrue(outcome.fell)
        self.assertEqual(outcome.paired_gap_steps, 1)
        self.assertEqual((outcome.gap_linear_m_s, outcome.stop_gap_linear_m_s), (4.0, 6.0))
        self.assertIsNone(outcome.recovery_linear_m_s)


if __name__ == "__main__":
    unittest.main()
