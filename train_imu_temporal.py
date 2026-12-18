"""Collect nominal Microduck walks and train two causal IMU estimators."""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from imu_robustness import FloatArray, IMU, load_policy, simulator
from imu_temporal import MODEL_KINDS, TemporalModel, feature_rows


SEEDS = {"train": range(1000, 1096), "validation": range(2000, 2016), "test": range(3000, 3024)}
WINDOW = 32
TRAIN_MAX_GAP = 20
TEST_GAPS = (5, 10, 15, 20, 25)
BATCH = 256
INIT_SEED = 20261217


def collect(policy_path: Path, out: Path) -> None:
    policy = load_policy(policy_path)
    data: dict[str, np.ndarray] = {"policy_sha256": np.asarray(sha256(policy_path.read_bytes()).hexdigest())}
    with simulator() as env:
        for split, seeds in SEEDS.items():
            inputs, labels = [], []
            lengths, falls = [], []
            for seed in seeds:
                observation, _ = env.reset(seed=seed)
                rows, truth = [], []
                terminated = truncated = False
                while not (terminated or truncated):
                    rows.append(observation)
                    truth.append(np.r_[env.data.sensordata[env.gyro_adr], env._projected_gravity()])
                    observation, _, terminated, truncated, _ = env.step(policy(observation))
                inputs.extend(rows)
                labels.extend(truth)
                lengths.append(len(rows))
                falls.append(terminated)
                if (seed - seeds.start + 1) % 16 == 0:
                    print(f"{split}: collected {seed - seeds.start + 1}/{len(seeds)} trajectories", flush=True)
            data[f"{split}_inputs"] = np.asarray(inputs, dtype=np.float32)
            data[f"{split}_truth"] = np.asarray(labels, dtype=np.float32)
            data[f"{split}_lengths"] = np.asarray(lengths)
            data[f"{split}_falls"] = np.asarray(falls)
    with out.open("xb") as file:
        np.savez_compressed(file, **data)
    print(f"Saved nominal walk traces to {out}", flush=True)


def stale_timeline(nominal: FloatArray, seed: int, *, test: bool) -> tuple[FloatArray, np.ndarray]:
    """Hold the last packet across each complete contiguous gap."""
    rng = np.random.default_rng([INIT_SEED, seed])
    delivered = nominal.copy()
    ages = np.zeros(len(nominal), dtype=np.int32)
    onset = WINDOW + int(rng.integers(0, 20))
    gap_index = seed % len(TEST_GAPS)
    while onset < len(nominal):
        length = TEST_GAPS[gap_index % len(TEST_GAPS)] if test else int(rng.integers(1, TRAIN_MAX_GAP + 1))
        if onset + length > len(nominal):
            break
        delivered[onset:onset + length, IMU] = nominal[onset - 1, IMU]
        ages[onset:onset + length] = np.arange(1, length + 1)
        onset += length + int(rng.integers(12, 33))
        gap_index += 1
    return delivered, ages


def partition(dataset, split: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    lengths = dataset[f"{split}_lengths"]
    inputs = dataset[f"{split}_inputs"]
    truth = dataset[f"{split}_truth"]
    if len(lengths) != len(SEEDS[split]) or int(lengths.sum()) != len(inputs) or len(inputs) != len(truth):
        raise ValueError(f"Invalid episode boundaries in {split}.")
    input_windows, targets, ages_all = [], [], []
    start = 0
    for seed, length in zip(SEEDS[split], lengths, strict=True):
        end = start + int(length)
        delivered, ages = stale_timeline(inputs[start:end], seed, test=split == "test")
        rows = feature_rows(delivered, ages)
        stale_ticks = np.flatnonzero(ages)
        if len(stale_ticks):
            indices = stale_ticks[:, None] + np.arange(1 - WINDOW, 1)
            input_windows.append(rows[indices])
            targets.append(truth[start + stale_ticks])
            ages_all.append(ages[stale_ticks])
        start = end
    features = torch.from_numpy(np.concatenate(input_windows))
    labels = torch.from_numpy(np.concatenate(targets))
    ages = np.concatenate(ages_all)
    return features, labels, {
        "first_seed": SEEDS[split].start, "last_seed": SEEDS[split].stop - 1,
        "episodes": len(lengths), "nominal_falls": int(dataset[f"{split}_falls"].sum()),
        "nominal_steps": int(lengths.sum()), "gap_ticks": len(ages), "largest_packet_age_steps": int(ages.max()),
    }


def normalized_loss(model: TemporalModel, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    residual = (labels - features[:, -1, IMU]) / model.residual_scale
    return (model(features) - residual).square().mean()


def errors(predicted: torch.Tensor, labels: torch.Tensor) -> dict:
    gyro = (predicted[:, :3] - labels[:, :3]).square().mean().sqrt()
    normal = torch.nn.functional.normalize
    cosine = (normal(predicted[:, 3:]) * normal(labels[:, 3:])).sum(dim=-1)
    angular = torch.rad2deg(torch.acos(cosine.clamp(-1., 1.))).mean()
    return {"gyro_rmse_rad_s": float(gyro), "mean_gravity_direction_error_degrees": float(angular)}


def fit(kind: str, train, validation, test, epochs: int, out: Path) -> dict:
    torch.manual_seed(INIT_SEED)
    model = TemporalModel(kind, WINDOW)
    x, y = train
    # Fit all normalization constants using only training trajectories.
    model.input_mean.copy_(x.mean(dim=(0, 1)))
    model.input_scale.copy_(x.std(dim=(0, 1)).clamp_min(.02))
    minimum = torch.tensor([.10, .10, .10, .025, .025, .025])
    model.residual_scale.copy_((y - x[:, -1, IMU]).std(dim=0).maximum(minimum))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    validation_x, validation_y = validation
    test_x, test_y = test
    validation_curve = []
    best, best_epoch, best_loss = None, None, float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in torch.randperm(len(x)).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            normalized_loss(model, x[batch], y[batch]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            batch_losses = [len(a) * normalized_loss(model, a, b).item()
                            for a, b in zip(validation_x.split(BATCH), validation_y.split(BATCH), strict=True)]
            score = sum(batch_losses) / len(validation_x)
        validation_curve.append(score)
        if score < best_loss:
            best, best_epoch, best_loss = deepcopy(model.state_dict()), epoch, score
        print(f"{kind} epoch {epoch}/{epochs}: validation loss {score:.5f}", flush=True)
    model.load_state_dict(best)
    with torch.inference_mode():
        predictions = torch.cat([model.reconstruct(batch) for batch in test_x.split(BATCH)])
        offline = errors(predictions, test_y)
    path = out / f"{kind}.pt"
    torch.save({"kind": kind, "window": WINDOW, "model_state": best}, path)
    return {
        "parameter_count": sum(p.numel() for p in model.parameters()), "selected_epoch": best_epoch,
        "validation_loss_by_epoch": validation_curve, "offline_test": offline,
        "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
    }


def train(data_path: Path, out: Path, epochs: int) -> None:
    out.mkdir(parents=True, exist_ok=False)
    with np.load(data_path, allow_pickle=False) as data:
        parts = {split: partition(data, split) for split in SEEDS}
        teacher = data["policy_sha256"].item()
    x_test, y_test, _ = parts["test"]
    report = {
        "teacher_policy_sha256": teacher, "dataset_sha256": sha256(data_path.read_bytes()).hexdigest(),
        "torch": str(torch.__version__), "numpy": np.__version__, "control_hz": 50,
        "torch_seed": INIT_SEED, "window_steps": WINDOW, "training_max_gap_steps": TRAIN_MAX_GAP,
        "offline_test_gap_steps": TEST_GAPS, "batch_size": BATCH, "epochs": epochs,
        "partitions": {name: part[2] for name, part in parts.items()},
        "offline_hold_last": errors(x_test[:, -1, IMU], y_test),
        "models": {},
    }
    for kind in MODEL_KINDS:
        report["models"][kind] = fit(kind, *(parts[name][:2] for name in SEEDS), epochs, out)
    (out / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect_args = commands.add_parser("collect")
    collect_args.add_argument("--policy", required=True, type=Path)
    collect_args.add_argument("--out", required=True, type=Path)
    train_args = commands.add_parser("train")
    train_args.add_argument("--data", required=True, type=Path)
    train_args.add_argument("--out", required=True, type=Path)
    train_args.add_argument("--epochs", default=12, type=int)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path.")
    torch.set_num_threads(2)
    if args.command == "collect":
        collect(args.policy, args.out)
    elif args.epochs < 1:
        parser.error("Train for at least one epoch.")
    else:
        train(args.data, args.out, args.epochs)


if __name__ == "__main__":
    main()
