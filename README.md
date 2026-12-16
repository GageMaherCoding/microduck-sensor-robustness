# Microduck sensor robustness

This project measures how simulated sensor noise affects the pretrained `alpha_walking` policy in [Microduck Lab](https://github.com/jonathanhawkins/microduck-lab).

## Walking baseline

Measured on December 16, 2026, using the shipped `alpha_walking.onnx` policy and the evaluator's default settings. The evaluator ran five episodes with seed `123` and used its built-in observation noise and domain randomization.

| Metric | Result |
| --- | --- |
| Falls | 0 of 5 episodes |
| Mean episode length | 1,000 of 1,000 steps |
| Linear velocity tracking error | 0.151 m/s mean, 0.323 m/s at the 90th percentile |
| Angular velocity tracking error | 0.434 rad/s mean, 0.920 rad/s at the 90th percentile |

## Reproduce the test

With Microduck Lab set up, run this from its `microduck_local` directory.

```sh
uv run --no-sync eval-walk ../microduck/policies/alpha_walking.onnx --episodes 5 --seed 123
```

## First check in the live viewer

Find `alpha_walking` in the table. The `m/s` column shows actual speed on the left and target speed on the right. One observed reading was `0.44 / 0.90` m/s. Watch for 30 seconds and note whether the `falls` count increases.

For the sensor-noise experiment, keep the policy and evaluation settings fixed, vary the noise level, and compare falls and tracking error with the baseline.
