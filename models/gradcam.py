"""PyTorch Grad-CAM visual explanation generator for EfficientNet-B0."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models.model import FreshVisionEfficientNetB0


class GradCAMError(RuntimeError):
    """Raised when Grad-CAM cannot be computed cleanly."""


class GradCAMExplainer:
    """Compute Grad-CAM heatmaps and overlay explanations on original images."""

    def __init__(self, model: FreshVisionEfficientNetB0, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

    def _forward_hook(
        self, _module: torch.nn.Module, _inputs: Tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        _module: torch.nn.Module,
        _grad_inputs: Tuple[Optional[torch.Tensor], ...],
        grad_outputs: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_outputs and grad_outputs[0] is not None:
            self._gradients = grad_outputs[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_image: Image.Image,
        output_path: Path,
        target_head: str = "freshness",
        target_class_idx: Optional[int] = None,
        alpha: float = 0.42,
    ) -> Dict[str, int | str]:
        """Compute Grad-CAM heatmap and save overlay PNG to output_path."""
        target_layer = self.model.get_target_layer()
        fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

        try:
            self.model.eval()
            self.model.zero_grad(set_to_none=True)

            tensor = input_tensor.to(self.device)
            if tensor.ndim == 3:
                tensor = tensor.unsqueeze(0)
            tensor = tensor.clone().detach().requires_grad_(True)

            with torch.enable_grad():
                produce_logits, freshness_logits = self.model(tensor)
                logits = freshness_logits if target_head == "freshness" else produce_logits
                if target_class_idx is None:
                    target_class_idx = int(torch.argmax(logits, dim=1).item())
                score = logits[0, target_class_idx]
                score.backward()

            if self._activations is None or self._gradients is None:
                raise GradCAMError("Grad-CAM hooks failed to capture activations or gradients.")

            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)

            cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
            cam_min = float(cam_np.min())
            cam_max = float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            orig_rgb = np.array(original_image.convert("RGB"))
            height, width = orig_rgb.shape[:2]

            cam_resized = cv2.resize(cam_np, (width, height), interpolation=cv2.INTER_CUBIC)
            cam_resized = np.clip(cam_resized, 0.0, 1.0)
            heatmap_uint8 = np.uint8(255 * cam_resized)
            heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            overlay_rgb = cv2.addWeighted(orig_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(overlay_rgb).save(output_path, format="PNG")

            return {
                "target_head": target_head,
                "target_class_idx": int(target_class_idx),
                "width": int(width),
                "height": int(height),
            }
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self._activations = None
            self._gradients = None
