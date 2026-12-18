# Walking through an IMU outage

The test asks whether reconstructing missing inertial measurements or adapting the walking policy lets Microduck stay upright and follow its original command. The environment uses the pinned MuJoCo model and the same start state, command sequence, and outage schedule for each policy on a given case. Only the observation stream delivered to the actor changes. Velocity and falls are scored from the simulator.

## Results

| Input to the frozen walking actor | 200 ms falls | 400 ms falls | 500 ms falls |
| --- | ---: | ---: | ---: |
| Hold last | 0/48 | 11/48 | 25/48 |
| Stop request | 0/48 | 12/48 | 17/48 |
| Constant-rate propagation | 5/48 | 24/48 | 32/48 |
| MLP reconstruction | 0/48 | 1/48 | 3/48 |
| GRU reconstruction | 0/48 | 0/48 | 1/48 |

For 400 ms outages, GRU reconstruction prevented all 12 falls from the stop-rule arm. Over the shared outage steps in each pair, mean yaw error fell from **0.955 to 0.487 rad/s**, and planar speed-vector error fell from **0.224 to 0.208 m/s**. At 500 ms the GRU prevented 17 falls and introduced one. All methods survived all 24 healthy rollouts. On this new timing grid, the stop rule helped at 500 ms and had one more fall than hold-last at 400 ms.

| PPO continuation across three training seeds | 200 ms falls | 400 ms falls | 500 ms falls |
| --- | ---: | ---: | ---: |
| Clean observations in training | 3/144 | 54/144 | 76/144 |
| Outages in training | 4/144 | 53/144 | 80/144 |
| Outages in training + GRU at inference | 0/144 | 0/144 | 9/144 |

Under the tested PPO budget, the fault-trained actor alone failed at similar rates to clean continuation. The GRU made the largest difference in these comparisons. The 144 evaluations per duration in the PPO table repeat the same 48 simulator cases across three independently continued policies. The GRU-plus-frozen-actor rows use one controller and 48 cases.

A separate development check increased the PPO budget from 24,576 to 98,304 transitions per arm. At 400 ms, the longer fault-aware run fell 26 times in 72 cases, compared with 24 for the shorter run. The matched clean arms each fell 22 times. [Development check and reproduction](../fault-ppo/budget-development.md)

[All 2,352 rollouts](trials.csv) · [Grouped scores](summary.csv) · [Plot](closed-loop.png) · [Recorded versions and artifact hashes](run.json)

## Compared methods

- **Hold last** feeds the last known IMU packet to the frozen `alpha_walking` policy.
- **Stop request** uses the same stale packet and requests zero twist once the packet is over 100 ms old. This is the reference in the paired result columns.
- **Constant rate** averages the last three valid gyroscope measurements and propagates projected gravity in the rotating body frame.
- **MLP and GRU** estimate the missing gyroscope and projected-gravity values using a causal 32-tick history. Both send fresh packets to the actor unchanged when reception resumes. [Training procedure and offline evaluation](../temporal/README.md)
- **Clean and fault-aware PPO** continue from the same transplanted pretrained actor and fitted critic. They use the same PPO budget; only the fault-aware training arm sees simulated packet outages. **Combined** runs the fault-aware actor with the same GRU used in the frozen-actor comparison. [Policy training and checkpoint hashes](../fault-ppo/README.md)

## Held-out evaluation

The [fixed protocol](protocol.json) tests 24 new simulator seeds, with outage starts at 4.94 and 9.80 seconds and durations of 200, 400, and 500 ms. Every method also runs each seed with healthy packets. The 500 ms duration exceeds the training range. The PPO rows are available per training seed. The pooled rows count the same test cases once for each of the three training pairs.

Falls are counted independently of tracking quality. The tracking columns compare each method with the stop rule up to the shorter of the two trajectories, separately during the gap and in the first second after it. A rollout that ends before a period contributes a fall but lacks a tracking score for that period. `gap_pairs` and `recovery_pairs` give the denominators of those comparisons. As in the initial benchmark, the scorer uses the simulator's post-step command, including when a new command is sampled. The fresh-packet run must reproduce the original trajectory exactly for any arm that uses the original actor.

## Reproduce the closed-loop results

Run from the repository root after [setting up the pinned simulator](../../README.md#reproduce-the-outage-sweep). The checkpoints let you reproduce the held-out test without retraining.

```sh
lab=../microduck-lab
python="$lab/microduck_local/.venv/bin/python"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/microduck-imu-recovery.XXXXXX")
"$python" -B imu_recovery_benchmark.py \
  --policy "$lab/microduck/policies/alpha_walking.onnx" \
  --mlp evidence/temporal/mlp.pt --gru evidence/temporal/gru.pt \
  --ppo-pair 31 evidence/fault-ppo/seed-31/clean_ppo.onnx evidence/fault-ppo/seed-31/fault_ppo.onnx \
  --ppo-pair 47 evidence/fault-ppo/seed-47/clean_ppo.onnx evidence/fault-ppo/seed-47/fault_ppo.onnx \
  --ppo-pair 59 evidence/fault-ppo/seed-59/clean_ppo.onnx evidence/fault-ppo/seed-59/fault_ppo.onnx \
  --out "$scratch/trials.csv"
"$python" -B summarize_imu_recovery.py "$scratch/trials.csv" --out "$scratch/summary.csv"
```
