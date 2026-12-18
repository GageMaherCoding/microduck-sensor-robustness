"""Causal reconstruction of the six missing Microduck IMU inputs."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn

from imu_robustness import FloatArray, IMU, OBS_SIZE


IMU_SIZE = IMU.stop
FEATURE_SIZE = OBS_SIZE + 1
AGE_SCALE = 20
MODEL_KINDS = ("mlp", "gru")


def feature_rows(observations: FloatArray, ages: np.ndarray) -> FloatArray:
    """Encode delivered packets, live inputs, and packet age in control steps."""
    return np.concatenate((observations, (ages / AGE_SCALE)[..., None]), axis=-1).astype(np.float32)


class TemporalModel(nn.Module):
    """Predict a residual to the most recent delivered IMU packet."""

    def __init__(self, kind: str, window: int) -> None:
        super().__init__()
        if kind not in MODEL_KINDS or window < 1:
            raise ValueError("Choose an MLP or GRU with a positive history length.")
        self.kind = kind
        self.window = window
        self.register_buffer("input_mean", torch.zeros(FEATURE_SIZE))
        self.register_buffer("input_scale", torch.ones(FEATURE_SIZE))
        self.register_buffer("residual_scale", torch.ones(IMU_SIZE))
        if kind == "mlp":
            self.encoder = nn.Sequential(
                nn.Flatten(start_dim=1), nn.Linear(window * FEATURE_SIZE, 64), nn.SiLU(),
                nn.Linear(64, 64), nn.SiLU(),
            )
            self.head = nn.Linear(64, IMU_SIZE)
        else:
            self.encoder = nn.GRU(FEATURE_SIZE, 128, batch_first=True)
            self.head = nn.Linear(128, IMU_SIZE)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        values = (features - self.input_mean) / self.input_scale
        if self.kind == "gru":
            encoded, _ = self.encoder(values)
            return self.head(encoded[:, -1])
        return self.head(self.encoder(values))

    def reconstruct(self, features: torch.Tensor) -> torch.Tensor:
        most_recent = features[:, -1, IMU]
        prediction = most_recent + self.residual_scale * self(features)
        gravity = prediction[:, 3:]
        norm = torch.linalg.vector_norm(gravity, dim=-1, keepdim=True)
        gravity = torch.where(norm > 1e-6, gravity / norm.clamp_min(1e-6), most_recent[:, 3:])
        return torch.cat((prediction[:, :3], gravity), dim=-1)


class TemporalEstimator:
    def __init__(self, model: TemporalModel) -> None:
        self.model = model.eval()
        self.history: deque[FloatArray] = deque(maxlen=model.window)

    def reset(self) -> None:
        self.history.clear()

    def step(self, observation: FloatArray, packet_age_steps: int) -> FloatArray:
        if observation.shape != (OBS_SIZE,) or packet_age_steps < 0:
            raise ValueError("Expected a 61-value observation and nonnegative packet age.")
        row = feature_rows(observation, np.asarray(packet_age_steps))
        if not self.history:
            self.history.extend([row] * (self.model.window - 1))
        self.history.append(row)
        if not packet_age_steps:
            return observation
        features = torch.from_numpy(np.stack(self.history))[None]
        with torch.inference_mode():
            estimated = self.model.reconstruct(features)[0].numpy()
        result = observation.copy()
        result[IMU] = estimated
        return result


def load_estimator(path: Path) -> TemporalEstimator:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TemporalModel(checkpoint["kind"], checkpoint["window"])
    model.load_state_dict(checkpoint["model_state"])
    return TemporalEstimator(model)
