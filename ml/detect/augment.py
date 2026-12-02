"""Window augmentations (pure numpy, no torch). Parameters follow the adaptation strategy:
time stretching up to +-20%, amplitude reduction up to 20% (elderly move slower / softer),
random sensor orientation changes, plus clipping that mimics the +-2 g SmartFallMM hip sensor.

Each augmentation is an *engineering choice*, not a published value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AugmentConfig:
    yaw: bool = True  # random rotation about the vertical (Y) axis: yaw is arbitrary per dataset
    tilt_max_deg: float = 30.0  # random mounting tilt about a horizontal axis, up to this angle
    stretch_max: float = 0.2  # time stretch factor drawn from [1 - s, 1 + s]
    stretch_prob: float = 0.5
    amp_min: float = 0.8  # dynamic (non-gravity) part scaled by a factor in [amp_min, 1]
    amp_prob: float = 0.5
    clip_prob: float = 0.2  # clip each acceleration axis at +-clip_ms2 (SmartFallMM-like saturation)
    clip_ms2: float = 19.6
    noise_acc: float = 0.05  # m/s^2
    noise_gyr: float = 0.01  # rad/s
    gyro_dropout_prob: float = 0.1  # zero the gyroscope, so the model also works with accelerometer only


def rotation_about_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def random_rotation(rng: np.random.Generator, cfg: AugmentConfig) -> np.ndarray:
    rotation = np.eye(3)
    if cfg.tilt_max_deg > 0:
        phi = rng.uniform(0, 2 * np.pi)  # direction of the tilt in the horizontal plane
        axis = np.array([np.cos(phi), 0.0, np.sin(phi)])
        rotation = rotation_about_axis(axis, np.radians(rng.uniform(0, cfg.tilt_max_deg)))
    if cfg.yaw:
        rotation = rotation_about_y(rng.uniform(0, 2 * np.pi)) @ rotation
    return rotation


def resample_segment(signal: np.ndarray, start: float, step: float, length: int) -> np.ndarray:
    """Linear interpolation of signal at positions start + k * step, k = 0..length-1."""
    positions = start + step * np.arange(length)
    base = np.arange(len(signal))
    return np.stack([np.interp(positions, base, signal[:, c]) for c in range(signal.shape[1])], axis=1)


def augment_window(
    acc: np.ndarray, gyr: np.ndarray | None, rng: np.random.Generator, cfg: AugmentConfig,
    apply_clip: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Amplitude scaling, rotation, clipping, noise on one already-cut window (W, 3)."""
    acc = acc.copy()
    gyr = None if gyr is None else gyr.copy()
    if rng.random() < cfg.amp_prob:
        factor = rng.uniform(cfg.amp_min, 1.0)
        mean = acc.mean(axis=0, keepdims=True)  # ~ gravity direction over the window
        acc = mean + factor * (acc - mean)
        if gyr is not None:
            gyr = gyr * factor
    rotation = random_rotation(rng, cfg)
    acc = acc @ rotation.T
    if gyr is not None:
        gyr = gyr @ rotation.T
    if apply_clip and rng.random() < cfg.clip_prob:
        acc = np.clip(acc, -cfg.clip_ms2, cfg.clip_ms2)
    acc = acc + rng.normal(0.0, cfg.noise_acc, acc.shape)
    if gyr is not None:
        gyr = gyr + rng.normal(0.0, cfg.noise_gyr, gyr.shape)
        if rng.random() < cfg.gyro_dropout_prob:
            gyr = np.zeros_like(gyr)
    return acc, gyr
