"""Domain-appropriate MRI preprocessing and perceptual hashing utilities."""

from __future__ import annotations

import hashlib
from typing import Tuple

import imagehash
import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def robust_intensity_normalize(
    image: np.ndarray,
    low_pct: float = 1.0,
    high_pct: float = 99.0,
    zscore: bool = True,
    foreground_only: bool = False,
) -> np.ndarray:
    """Clip MRI intensities to [low_pct, high_pct] percentiles and normalize.

    When foreground_only=True, statistics are computed strictly over non-zero
    foreground pixels (arr > 0) and background pixels remain 0.0.
    Constant slices safely return zeros.
    """
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        if arr.ndim == 3 and arr.shape[-1] in (1, 3):
            arr = arr.mean(axis=-1)
        elif arr.ndim == 3 and arr.shape[0] in (1, 3):
            arr = arr.mean(axis=0)
        else:
            raise ValueError(f"Expected 2D MRI slice, got shape {arr.shape}")

    if foreground_only:
        fg_mask = arr > 0.0
        if int(fg_mask.sum()) < 16:
            fg_mask = np.ones_like(arr, dtype=bool)
        vals = arr[fg_mask]
    else:
        fg_mask = None
        vals = arr

    lo, hi = np.percentile(vals, [low_pct, high_pct])

    if not zscore:
        denom = float(hi - lo)
        if denom < 1e-6:
            return np.zeros_like(arr, dtype=np.float32)
        if fg_mask is not None:
            out = np.zeros_like(arr, dtype=np.float32)
            out[fg_mask] = np.clip((arr[fg_mask] - lo) / denom, 0.0, 1.0)
            return out
        return np.clip((arr - lo) / denom, 0.0, 1.0).astype(np.float32)

    clipped_vals = np.clip(vals, lo, hi)
    mean = float(clipped_vals.mean())
    std = float(clipped_vals.std())
    if std < 1e-6:
        return np.zeros_like(arr, dtype=np.float32)
    if fg_mask is not None:
        out = np.zeros_like(arr, dtype=np.float32)
        out[fg_mask] = (clipped_vals - mean) / std
        return out
    return ((np.clip(arr, lo, hi) - mean) / std).astype(np.float32)


def array_to_uint8(image: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> np.ndarray:
    """Scale a 2D slice into [0, 255] uint8 after percentile clipping."""
    scaled = robust_intensity_normalize(image, low_pct=low_pct, high_pct=high_pct, zscore=False)
    return np.clip(np.round(scaled * 255.0), 0, 255).astype(np.uint8)


def letterbox_pad(
    image: np.ndarray,
    target_size: int = 224,
    fill_value: float = 0.0,
    is_mask: bool = False,
) -> np.ndarray:
    """Resize preserving aspect ratio and pad symmetrically to target_size x target_size."""
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for letterbox_pad, got shape {arr.shape}")

    h, w = arr.shape
    if h == 0 or w == 0:
        raise ValueError(f"Empty image passed to letterbox_pad: {arr.shape}")

    scale = min(target_size / h, target_size / w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))

    if is_mask:
        pil_img = Image.fromarray((arr > 0).astype(np.uint8) * 255, mode="L")
        resized = np.asarray(
            pil_img.resize((new_w, new_h), resample=Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
        canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    else:
        pil_img = Image.fromarray(arr.astype(np.float32), mode="F")
        resized = np.asarray(
            pil_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        canvas = np.full((target_size, target_size), fill_value, dtype=np.float32)

    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    if is_mask:
        return (canvas > 0).astype(np.uint8)
    return canvas


def unit_slice_to_imagenet_tensor(unit_padded: np.ndarray) -> torch.Tensor:
    """Convert a [0, 1] 2D letterbox-padded slice to a (3, H, W) ImageNet-normalized tensor."""
    chw = np.repeat(np.asarray(unit_padded, dtype=np.float32)[None, :, :], 3, axis=0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    return torch.from_numpy(((chw - mean) / std).astype(np.float32))


def slice_to_tensor(
    image: np.ndarray,
    target_size: int = 224,
    clip_percentiles: Tuple[float, float] = (1.0, 99.0),
    imagenet_norm: bool = True,
    foreground_only: bool = False,
) -> torch.Tensor:
    """Full preprocessing pipeline from raw 2D slice to (3, target_size, target_size) tensor."""
    low_pct, high_pct = clip_percentiles
    if imagenet_norm:
        # Map [low, high] percentiles to [0, 1], letterbox pad, then apply ImageNet stats
        unit = robust_intensity_normalize(
            image,
            low_pct=low_pct,
            high_pct=high_pct,
            zscore=False,
            foreground_only=foreground_only,
        )
        padded = letterbox_pad(unit, target_size=target_size, fill_value=0.0, is_mask=False)
        return unit_slice_to_imagenet_tensor(padded)

    normed = robust_intensity_normalize(
        image,
        low_pct=low_pct,
        high_pct=high_pct,
        zscore=True,
        foreground_only=foreground_only,
    )
    padded = letterbox_pad(normed, target_size=target_size, fill_value=0.0, is_mask=False)
    chw = np.repeat(padded[None, :, :], 3, axis=0)
    return torch.from_numpy(chw.astype(np.float32))


def compute_image_hashes(image_uint8: np.ndarray) -> Tuple[str, str]:
    """Return (md5_hex, perceptual_phash_hex) for duplicate / near-duplicate auditing."""
    arr = np.asarray(image_uint8, dtype=np.uint8)
    md5_hex = hashlib.md5(arr.tobytes()).hexdigest()
    phash_hex = str(imagehash.phash(Image.fromarray(arr, mode="L")))
    return md5_hex, phash_hex
