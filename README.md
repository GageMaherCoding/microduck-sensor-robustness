# Microduck sensor robustness

This project measures how simulated sensor noise affects the pretrained `alpha_walking` policy in [Microduck Lab](https://github.com/jonathanhawkins/microduck-lab).

## Walking through an IMU outage

A GRU reconstructed missing gyroscope and gravity readings from recent IMU packets, live joint readings, past actions, commands, and packet age. On new **400 ms outages**, the frozen walking policy with GRU reconstruction fell **0 times in 48 matched rollouts**, compared with **12 falls** using the packet-age stop rule. Mean yaw tracking error during those outages fell from **0.955 to 0.487 rad/s** on the paired intervals. At **500 ms**, beyond the training range, falls went from **17 to 1**.

![Matched 400 ms IMU outage replay. The stop-rule controller falls on the left while the GRU-assisted walking controller stays upright on the right.](evidence/imu-recovery/learned-recovery.gif)

The replay shows seed 21019, with the same walking policy, starting state, and command sequence on both sides. The stop-rule rollout falls at 5.40 s. The learned-recovery rollout completes the 20 s episode. Both trajectories match the [recorded scores](evidence/imu-recovery/trials.csv).

![Fall counts by outage duration for holding the last packet, requesting a stop, MLP reconstruction, and GRU reconstruction. A second panel shows lower turning error for the GRU than the stop request at 400 and 500 ms.](evidence/imu-recovery/closed-loop.png)

A separate three-seed PPO continuation tested whether exposing the walking controller to outages during training had the same effect. At 400 ms, the fault-aware policies fell **53 times in 144 policy–scenario evaluations**, compared with **54** for clean continuation. Adding the GRU reduced that to **0**. The frozen actor with GRU reconstruction achieved the same zero-fall result at 400 ms in its 48 cases. These results measure simulated behavior on a fixed outage grid.

[Closed-loop results and reproduction](evidence/imu-recovery/README.md) · [Train the MLP and GRU](evidence/temporal/README.md) · [Train fault-aware PPO](evidence/fault-ppo/README.md)

## Initial stop-rule study

At a **400 ms outage**, requesting zero movement after 100 ms without a fresh inertial measurement reduced falls from **29 to 19 across 72 matched trials**. The policy still selected the actuator commands. The fallback changed its requested movement while it continued to receive the last available inertial measurement unit (IMU) packet.

![Paired MuJoCo replay of Microduck walking and losing fresh IMU packets. The hold-last run falls on the left. The stop-request run recovers on the right.](evidence/microduck-imu-outage.gif)

One matched trial from the recorded sweep, seed 223 with the outage starting at 5.00 s. The left playback freezes when a fall ends its trial at 5.58 s. The right run recovers and completes the 20 s trial. Both replayed trajectories match the hashes in the [recorded trials](evidence/stale-sweep.jsonl).

![Microduck fall counts across 100, 200, 300, and 400 ms outages. Holding the last reading produced 0, 0, 10, and 29 falls. Adding a stop request produced 0, 0, 7, and 19 falls.](evidence/stale-sweep-falls.png)

The two conditions used the same starting states, walking commands, and frozen policy. The simulator scored physical falls independently of the faulted readings. The result describes one policy and a controlled set of simulated outages. A hardware trial would be needed to evaluate the rule on a real robot.

[Reproduce the outage sweep](#reproduce-the-outage-sweep) · [Recorded trials](evidence/stale-sweep.jsonl) · [Frozen protocol](evidence/stale-sweep-run.json)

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

## Paired IMU benchmark

Each of 24 rollout seeds drove the same policy from the same randomized reset and command sequence under six input conditions. The clean arm retained the simulator's ordinary training noise. Additional disturbances changed only the gyroscope or the six-element IMU block delivered to the policy. The simulator's true velocity and fall state supplied the scores.

| Input condition | Falls | Mean change in yaw tracking error |
| --- | ---: | ---: |
| Zero disturbance through the IMU wrapper | 0/24 | 0.000 rad/s |
| +0.2 rad/s yaw bias | 0/24 | +0.009 rad/s |
| +0.6 rad/s yaw bias | 0/24 | +0.098 rad/s |
| Roll gyro drift of 0.03 rad/s per second plus 0.06 rad/s gyro noise | 0/24 | +0.019 rad/s |
| Hold the last IMU packet for 100 ms | 0/24 | −0.0005 rad/s |
| Hold the last IMU packet for 400 ms | 9/24 | +0.086 rad/s |

The +0.6 rad/s bias increased mean yaw error from 0.370 to 0.468 rad/s, with higher error on 23 of 24 seeds. All 24 matched clean episodes survived. The nine falls in the 400 ms condition were detected 0.34–0.92 s after the packet interruption began. The interruption began at 5 s, when commands can change. Tracking error compares only the steps both arms completed, so a fall stays visible in the fall column and cannot be hidden by averaging a shorter rollout. These are simulated fault profiles and have no hardware calibration.

The default simulator widens center-of-mass randomization after 12,000 accumulated steps. The paired experiment pins its initial ±3 mm range for both arms, retaining seeded variation within that range, built-in sensor noise, and action delay. Every repeated zero-disturbance trajectory matched exactly.

[Paired trial data](evidence/paired-trials.csv) · [Run provenance and settings](evidence/paired-run.json)

Run the benchmark and its checks from this repository with an existing Microduck Lab checkout. The commands use that checkout's Python environment and shipped policy.

```sh
lab=../microduck-lab
policy="$lab/microduck/policies/alpha_walking.onnx"
"$lab/microduck_local/.venv/bin/python" -B imu_robustness.py \
    --policy "$policy" --seed 123 --episodes 24 --out paired-reproduction.csv
MICRODUCK_ALPHA_WALKING="$policy" "$lab/microduck_local/.venv/bin/python" -B -m unittest -v
```

In [`imu_robustness.py`](imu_robustness.py), `ImuStream.read` alters what the policy sees, `roll_out` records independent physical outcomes, and `pair` rejects different resets or command sequences. The [tests](test_imu_robustness.py) exercise those boundaries and use the real policy to check repeatability and exact zero-disturbance behavior.

## Stale-packet duration and stop request

The follow-up used 24 fresh seeds and began each interruption at 2.5, 5.0, or 7.5 s. One arm held the last IMU packet as before. The other held the same packet and asked the same policy for zero twist once packet age exceeded 100 ms. It restored the original command on receipt of a fresh packet. The guard uses only the packet age and current policy input.

| Gap duration | Hold-last falls | Falls with stop request | Paired cases prevented | Paired cases introduced |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 0/72 | 0/72 | 0 | 0 |
| 200 ms | 0/72 | 0/72 | 0 | 0 |
| 300 ms | 10/72 | 7/72 | 5 | 2 |
| 400 ms | 29/72 | 19/72 | 11 | 1 |

Each row reuses the same 24 seeds at three different onset times. Every healthy rollout survived, and the guard left those trajectories unchanged. At 400 ms, the stop request reduced falls at the 5.0 s and 7.5 s onsets, with six falls in each arm at 2.5 s. Falls that still occurred at 400 ms had a median detection time of 0.58 s after the gap began in both arms. Mean tracking error against the original command decreased by 0.0015 m/s in linear speed and 0.010 rad/s in yaw on the shared horizon. The response helped on this grid and caused falls in three cases the hold-last arm survived.

### Reproduce the outage sweep

From this repository, set up the simulator in a sibling directory. The recorded run used macOS arm64 with Python 3.12.14. [Simulator and runtime provenance](evidence/paired-run.json)

```sh
lab=../microduck-lab
git clone https://github.com/jonathanhawkins/microduck-lab "$lab"
git -C "$lab" checkout 8dad9218062f7b0ad29ae6d564305411f5a117c2
git clone https://github.com/pollen-robotics/microduck "$lab/microduck"
git -C "$lab/microduck" checkout 2c61dcc1f03440541cdc0729f7a375b2a9ea3005
git clone https://github.com/pollen-robotics/microduck_rl "$lab/microduck_rl"
git -C "$lab/microduck_rl" checkout badc4e7ffe5507fd7acb1a21487bd2925c1afe5a
uv sync --locked --project "$lab/microduck_local"
```

With those checkouts in place, run the sweep from this repository. The runner verifies the shipped policy's SHA-256 before replaying seeds 223–246 at the three onset times. It checks that the fallback leaves the trajectories unchanged with healthy packets or before the 100 ms timeout.

```sh
lab=../microduck-lab
policy="$lab/microduck/policies/alpha_walking.onnx"
"$lab/microduck_local/.venv/bin/python" -B imu_stale_sweep.py \
    --policy "$policy" --protocol evidence/stale-sweep-run.json \
    --out stale-sweep-reproduction.jsonl
```

The output contains 288 rows with the healthy, hold-last, and stop-request results. The expected counts are in the table above. [Runner](imu_stale_sweep.py) · [Reference output](evidence/stale-sweep.jsonl)

## Stationary yaw calibration

On another 24 seeds, the policy received a fixed yaw-offset correction fitted before walking. The calibration fixture supplied 25 gyro packets at a known standstill, with the simulator's normal ±0.03 rad/s noise band. The correction averages those readings and subtracts the same offset throughout the rollout. It does not update during a turn.

| Injected yaw bias | Mean yaw error before calibration | Mean yaw error after calibration | Seeds improved |
| --- | ---: | ---: | ---: |
| None | 0.365 rad/s | 0.363 rad/s | 15/24 |
| −0.6 rad/s | 0.465 rad/s | 0.365 rad/s | 23/24 |
| +0.6 rad/s | 0.463 rad/s | 0.365 rad/s | 24/24 |

There were no falls in any arm. The calibrated estimate missed the injected offset by 0.00285 rad/s on average. The fixture tests a stationary calibration for a constant offset. It assumes the robot is held still during calibration and leaves drift after commissioning outside this experiment.

[`imu_yaw_calibration.py`](imu_yaw_calibration.py) runs the [calibration protocol](evidence/yaw-calibration-run.json) and writes the [paired calibration trials](evidence/yaw-calibration.jsonl).

```sh
"$lab/microduck_local/.venv/bin/python" -B imu_yaw_calibration.py \
    --policy "$policy" --out yaw-calibration-reproduction.jsonl
```
