# Causal IMU reconstruction

The MLP and GRU estimate the six missing IMU inputs of the frozen `alpha_walking` policy. They read the last 32 control ticks of delivered observations and packet ages. Gyroscope and gravity values are held at the last received sample during a gap. Joint angles, joint velocities, previous actions, and commanded motion remain available at their original timing. Predictions are residuals relative to the stale packet, with projected gravity normalized to unit length at inference. Fresh packets pass through unchanged.

## Data and validation

The original ONNX actor generated the nominal walking trajectories in the benchmark's pinned MuJoCo setup. Uncorrupted body-frame gyroscope and projected-gravity values at the same control tick supply supervision. Those simulator signals are labels only. Inputs use the measurements and commands already available by that tick, and the estimator never adds its own estimates to its input history.

Complete episodes are assigned to training (96 seeds), validation (16 seeds), or offline test (24 seeds) before constructing any windows. We synthetically drop contiguous packets for up to 20 ticks during training and validation. Offline test gaps use 5, 10, 15, 20, and 25 ticks. Each model fits input normalization on training data and selects its checkpoint by validation loss. The offline test measures reconstruction under recorded nominal motion. The separate closed-loop benchmark answers whether supplying those estimates improves walking after actions begin to change.

| Offline test on 9,335 stale ticks | Gyro RMSE (rad/s) | Mean gravity-direction error (degrees) |
| --- | ---: | ---: |
| Hold the last packet | 0.574 | 2.202 |
| Fixed-window MLP | 0.152 | 0.436 |
| GRU | 0.124 | 0.343 |

[Training record and offline metrics](training.json) · [MLP weights](mlp.pt) · [GRU weights](gru.pt)

## Reproduce

Run from the repository root after setting up the [pinned simulator](../../README.md#reproduce-the-outage-sweep). Use its Python environment for MuJoCo, ONNX Runtime, and PyTorch.

```sh
lab=../microduck-lab
python="$lab/microduck_local/.venv/bin/python"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/microduck-temporal.XXXXXX")
"$python" -B train_imu_temporal.py collect \
    --policy "$lab/microduck/policies/alpha_walking.onnx" --out "$scratch/nominal.npz"
"$python" -B train_imu_temporal.py train \
    --data "$scratch/nominal.npz" --out "$scratch/models" --epochs 12
"$python" -B -m unittest test_imu_temporal -v
```
