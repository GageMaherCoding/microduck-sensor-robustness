# Fault-aware PPO continuations

These six deterministic ONNX policies compare continuing PPO on nominal observations with continuing PPO under simulated IMU packet losses. Each matched pair branches from the same actor and critic initialization and gets the same optimizer settings and 24,576 simulator transitions. There are three optimizer seeds.

The mean actor and observation normalizer are copied from the released Pollen Robotics `alpha_walking.onnx`. The trainer checks its outputs against the release, then fits an initial critic on discounted returns from 24 clean teacher episodes. The fault-trained arm gets contiguous runs of 5–20 stale packets, separated by 35–115 fresh steps at 50 Hz. The wrapper keeps the previous six IMU values during an outage. Joint observations, commands, physics, and the walking reward remain the same. Both arms use the benchmark's XML actuator setting. The simulator and outage schedule have separate random streams.

## Reproduce the training

From the repository root, with the [benchmark simulator and pinned policy](../../README.md) set up:

```sh
lab=../microduck-lab
"$lab/microduck_local/.venv/bin/python" -B imu_fault_ppo.py \
    --teacher "$lab/microduck/policies/alpha_walking.onnx" \
    --out fault-ppo-reproduction --seeds 31 47 59 --steps 24576
```

The simulator loops and neural updates use the Mac CPU. The script exports the mean actor, verifies ONNX and trainer predictions agree, and records the per-run seed, observed number of stale inputs, and checkpoint hash in [training.json](training.json). These are simulation checkpoints.

A separate [development budget check](budget-development.md) compares these policies with a four-times-longer continuation.

## Upstream model

The ONNX files here are modified versions of the Apache-2.0-licensed Pollen Robotics walking policy. They were fine-tuned by the experiment above. The initial actor is the policy vendored in the pinned upstream checkout, with its SHA-256 recorded in `training.json`. [Pollen Robotics model release](https://huggingface.co/pollen-robotics/microduck-policies) · [Upstream Apache-2.0 license](LICENSE-Pollen-Microduck.txt)
