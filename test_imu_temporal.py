"""Regression checks for causal IMU reconstruction inputs and runtime parity."""

import unittest

import numpy as np
import torch

from imu_robustness import IMU, OBS_SIZE
from imu_temporal import TemporalEstimator, TemporalModel
from train_imu_temporal import SEEDS, stale_timeline


class TemporalEstimatorTests(unittest.TestCase):
    def test_packet_mask_holds_only_the_most_recent_valid_imu(self):
        nominal = np.arange(500 * OBS_SIZE, dtype=np.float32).reshape(500, OBS_SIZE)
        delivered, ages = stale_timeline(nominal, seed=1000, test=False)
        ticks = np.flatnonzero(ages)
        self.assertGreater(len(ticks), 20)
        np.testing.assert_array_equal(delivered[:, IMU.stop:], nominal[:, IMU.stop:])
        np.testing.assert_array_equal(delivered[ticks, IMU], nominal[ticks - ages[ticks], IMU])
        np.testing.assert_array_equal(delivered[ages == 0, IMU], nominal[ages == 0, IMU])

    def test_runtime_preserves_all_fresh_and_non_imu_inputs(self):
        for kind in ("mlp", "gru"):
            with self.subTest(kind=kind):
                model = TemporalModel(kind, window=4)
                with torch.no_grad():
                    model.head.bias.fill_(.5)
                estimator = TemporalEstimator(model)
                row = np.zeros(OBS_SIZE, dtype=np.float32)
                row[5] = -1.
                self.assertIs(estimator.step(row, 0), row)
                next_row = row.copy()
                next_row[9] = 1.
                corrected = estimator.step(next_row, 1)
                self.assertIsNot(corrected, next_row)
                self.assertFalse(np.array_equal(corrected[IMU], next_row[IMU]))
                np.testing.assert_array_equal(corrected[IMU.stop:], next_row[IMU.stop:])
                np.testing.assert_array_equal(estimator.history[-1][:OBS_SIZE], next_row)
                self.assertAlmostEqual(np.linalg.norm(corrected[3:6]), 1., places=6)
                estimator.reset()
                self.assertFalse(estimator.history)

    def test_episode_splits_are_disjoint(self):
        train, validation, test = map(set, SEEDS.values())
        self.assertEqual(len(train | validation | test), len(train) + len(validation) + len(test))


if __name__ == "__main__":
    unittest.main()
