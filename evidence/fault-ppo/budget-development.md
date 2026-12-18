# Development check for longer PPO training

We compared two training budgets, **24,576 and 98,304 simulator transitions per arm**, using the same teacher, value-fit data, PPO settings, and paired seeds. Each model started from the teacher and its fitted critic. The larger budget was a separate run from that same initialization.

The development suite used twelve reset seeds **42100–42111**. Each seed ran a 400 ms IMU outage at 2.5 s and 7.5 s, plus one nominal rollout to check healthy gait. At each budget the clean-training and fault-training arms saw the same development cases.

| PPO seed | 24,576 clean training | 24,576 fault training | 98,304 clean training | 98,304 fault training |
| ---: | ---: | ---: | ---: | ---: |
| 31 | 7/24 | 9/24 | 8/24 | 10/24 |
| 47 | 9/24 | 7/24 | 7/24 | 8/24 |
| 59 | 6/24 | 8/24 | 7/24 | 8/24 |
| All three pairs | 22/72 | 24/72 | 22/72 | 26/72 |

The entries are falls under 400 ms outages. All four combinations completed their 36 nominal runs upright. Longer fault-aware training added one fall in each of two seed pairs and tied the third. The checkpoint set used for the main benchmark is the original 24,576-step configuration. This exploratory comparison uses distinct reset seeds from the main held-out benchmark.

## Reproduce

Set up the pinned Microduck Lab simulator, then run these commands from the repository root. The smaller-budget models are in this directory. The larger-budget run took about four minutes on the development Mac while other experiments were running.

```sh
lab=../microduck-lab
"$lab/microduck_local/.venv/bin/python" -B imu_fault_ppo.py \
    --teacher "$lab/microduck/policies/alpha_walking.onnx" \
    --out fault-ppo-budget-reproduction --seeds 31 47 59 --steps 98304

"$lab/microduck_local/.venv/bin/python" -B - <<'PY'
from pathlib import Path

from imu_robustness import ImuFault, load_policy, roll_out, shared_horizon, simulator

folders = (Path("evidence/fault-ppo"), Path("fault-ppo-budget-reproduction"))
profiles = (None, ImuFault(stale_start_step=125, stale_steps=20), ImuFault(stale_start_step=375, stale_steps=20))
with simulator() as env:
    for optimizer_seed in (31, 47, 59):
        policies = [
            load_policy(folder / f"seed-{optimizer_seed}" / f"{arm}_ppo.onnx")
            for folder in folders for arm in ("clean", "fault")
        ]
        falls = [[0, 0] for _ in policies]
        for reset_seed in range(42100, 42112):
            for profile in profiles:
                episodes = [roll_out(env, policy, reset_seed, profile) for policy in policies]
                shared_horizon(reset_seed, *episodes)
                for totals, episode in zip(falls, episodes, strict=True):
                    totals[profile is not None] += int(episode.fell)
        print(optimizer_seed, falls)  # Each pair is [nominal falls, outage falls].
PY
```
