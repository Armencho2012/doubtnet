"""Grad-CAM++, Energy-Based Pointing Game, CAM-vs-Mask IoU, and Mask Deletion Check."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAMPlusPlus:
    """Grad-CAM++ saliency attribution on a target convolutional layer."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _save_gradient(
        self, _mod: nn.Module, _grad_in: tuple, grad_out: tuple[torch.Tensor, ...]
    ) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def __call__(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> Tuple[np.ndarray, int, float]:
        """Compute normalized (H, W) Grad-CAM++ heatmap in [0, 1] for a (1, C, H, W) input."""
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(f"Expected input shape (1, C, H, W), got {tuple(input_tensor.shape)}")

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)

        if target_class is None:
            target_class = int(torch.argmax(probs, dim=1).item())
        conf = float(probs[0, target_class].item())

        score = logits[0, target_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM++ hooks did not capture activations or gradients.")

        acts = self.activations[0]  # (K, h, w)
        grads = self.gradients[0]  # (K, h, w)

        grads_sq = grads.pow(2)
        grads_cu = grads.pow(3)
        sum_acts = torch.sum(acts, dim=(1, 2), keepdim=True)
        denom = 2.0 * grads_sq + sum_acts * grads_cu + 1e-8
        alpha = grads_sq / denom
        alpha = torch.where(grads != 0, alpha, torch.zeros_like(alpha))

        positive_grads = F.relu(grads)
        weights = torch.sum(alpha * positive_grads, dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * acts, dim=0)
        cam = F.relu(cam)

        cam_4d = cam.unsqueeze(0).unsqueeze(0)
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        cam_up = F.interpolate(cam_4d, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        cam_np = cam_up.cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), target_class, conf


def compute_mask_alignment_metrics(
    cam: np.ndarray, mask: np.ndarray, cam_threshold: float = 0.5
) -> Dict[str, float]:
    """Compute Energy Inside Mask, True Pointing-Game Hit, Mask Area Fraction, and IoU.

    - energy_inside_mask = sum(cam * mask) / (sum(cam) + eps)
    - pointing_game_hit = 1.0 if argmax(cam) lies inside mask else 0.0
    - mask_area_fraction = mean(mask) (chance baseline for both metrics)
    """
    c = np.clip(np.asarray(cam, dtype=np.float64), 0.0, 1.0)
    m = (np.asarray(mask) > 0).astype(np.float64)
    if c.shape != m.shape:
        raise ValueError(f"Shape mismatch: CAM {c.shape} vs mask {m.shape}")

    total_energy = float(c.sum())
    in_mask_energy = float((c * m).sum())
    energy_inside_mask = in_mask_energy / total_energy if total_energy > 1e-12 else 0.0

    max_y, max_x = np.unravel_index(int(np.argmax(c)), c.shape)
    pointing_game_hit = 1.0 if m[max_y, max_x] > 0.5 else 0.0
    mask_area_fraction = float(m.mean())

    cam_bin = c >= cam_threshold
    mask_bin = m > 0.5
    inter = float(np.logical_and(cam_bin, mask_bin).sum())
    union = float(np.logical_or(cam_bin, mask_bin).sum())
    iou = inter / union if union > 0 else 0.0

    return {
        "energy_inside_mask": float(energy_inside_mask),
        "pointing_game_hit": float(pointing_game_hit),
        "mask_area_fraction": float(mask_area_fraction),
        "cam_mask_iou": float(iou),
    }


@torch.no_grad()
def mask_deletion_confidence_drop(
    model: nn.Module,
    input_tensor: torch.Tensor,
    mask: np.ndarray,
    target_class: int | None = None,
) -> Dict[str, float]:
    """Zero out the tumor mask region and measure drop in predicted probability.

    A large positive drop confirms the model relies on the tumor; near-zero drop warns
    of shortcut learning (relying on skull/background artifacts).
    """
    model.eval()
    probs_orig = F.softmax(model(input_tensor), dim=1)
    if target_class is None:
        target_class = int(torch.argmax(probs_orig, dim=1).item())
    p_orig = float(probs_orig[0, target_class].item())

    m_t = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32)).to(input_tensor.device)
    occluded = input_tensor.clone()
    # Replace tumor region with slice minimum intensity
    fill_val = float(occluded.min().item())
    occluded[:, :, m_t > 0.5] = fill_val

    probs_occ = F.softmax(model(occluded), dim=1)
    p_occ = float(probs_occ[0, target_class].item())
    return {
        "orig_prob": p_orig,
        "occluded_prob": p_occ,
        "confidence_drop": p_orig - p_occ,
    }
