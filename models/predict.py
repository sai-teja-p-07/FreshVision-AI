"""PyTorch EfficientNet-B0 inference and Grad-CAM service for FreshVision AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from config import Config


class ModelNotTrainedError(RuntimeError):
    """Raised when trained EfficientNet-B0 weights are unavailable."""


class FreshVisionPredictor:
    """Loads PyTorch EfficientNet-B0 checkpoint and runs prediction + Grad-CAM."""

    def __init__(self, weights_path: Optional[Path] = None) -> None:
        self.weights_path = Path(weights_path).resolve() if weights_path else Config.MODEL_WEIGHTS_PATH
        self.model: Any = None
        self.device: Any = None
        self.transform: Any = None
        self.freshness_labels: List[str] = list(Config.FRESHNESS_LABELS)
        self.produce_labels: List[str] = []
        self.produce_stage_available: bool = False
        self.image_size: int = Config.IMAGE_SIZE
        self.evaluation_metrics: Dict[str, Any] = {}
        self.trained_at: Optional[str] = None
        self.model_loaded: bool = False
        self.status_message: str = ""
        self.load_models()

    def load_models(self) -> None:
        """Load trained .pth checkpoint safely; never fabricate weights when absent."""
        self.model = None
        self.model_loaded = False

        if not self.weights_path.is_file():
            self.status_message = (
                f"Trained EfficientNet-B0 model weights were not found at '{self.weights_path}'. "
                "Prepare a labeled dataset and run 'python models/train.py' first."
            )
            return

        try:
            import torch
            from models.model import FreshVisionEfficientNetB0, get_inference_transform
        except (ImportError, OSError) as exc:
            self.status_message = (
                f"PyTorch / torchvision failed to load ({exc}). "
                "Verify PyTorch installation and Windows Application Control permissions."
            )
            return

        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            checkpoint = torch.load(str(self.weights_path), map_location=self.device, weights_only=False)
            if not isinstance(checkpoint, dict) or not checkpoint.get("trained", False):
                self.status_message = "Checkpoint exists but is not marked as trained. Re-run 'python models/train.py'."
                return

            produce_classes = list(checkpoint.get("produce_classes") or ["Produce"])
            freshness_classes = list(checkpoint.get("freshness_classes") or Config.FRESHNESS_LABELS)
            has_produce = bool(checkpoint.get("has_produce_labels", len(produce_classes) >= 2))
            image_size = int(checkpoint.get("image_size", Config.IMAGE_SIZE))

            model = FreshVisionEfficientNetB0(
                num_produce_classes=len(produce_classes),
                num_freshness_classes=len(freshness_classes),
                pretrained=False,
            )
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(self.device)
            model.eval()

            self.model = model
            self.produce_labels = produce_classes if has_produce else []
            self.produce_stage_available = has_produce
            self.freshness_labels = freshness_classes
            self.image_size = image_size
            self.transform = get_inference_transform(image_size)
            self.trained_at = checkpoint.get("trained_at")

            if Config.METRICS_PATH.is_file():
                self.evaluation_metrics = json.loads(Config.METRICS_PATH.read_text(encoding="utf-8"))
            else:
                self.evaluation_metrics = {"validation": checkpoint.get("metrics", {})}

            self.model_loaded = True
            self.status_message = (
                f"Fine-tuned EfficientNet-B0 weights loaded on {str(self.device).upper()}."
            )
        except Exception as exc:
            self.model = None
            self.model_loaded = False
            self.status_message = f"Failed to load EfficientNet-B0 weights: {exc}"

    def get_status(self) -> Dict[str, Any]:
        """Return honest model readiness, architecture, and training metrics."""
        if not self.model_loaded and self.weights_path.is_file():
            self.load_models()

        val_metrics = self.evaluation_metrics.get("validation", self.evaluation_metrics)
        return {
            "model_loaded": self.model_loaded,
            "architecture": "PyTorch EfficientNet-B0",
            "device": str(self.device) if self.device is not None else "cpu",
            "weights_path": str(self.weights_path),
            "weights_exists": self.weights_path.is_file(),
            "produce_stage_available": self.produce_stage_available,
            "freshness_labels": self.freshness_labels,
            "produce_classes": self.produce_labels,
            "produce_labels": self.produce_labels,
            "trained_at": self.trained_at,
            "training_metrics": val_metrics,
            "evaluation_metrics": self.evaluation_metrics,
            "message": self.status_message,
        }

    def predict(
        self,
        image_path: Path,
        gradcam_output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Run EfficientNet-B0 prediction + Grad-CAM explainability."""
        if not self.model_loaded and self.weights_path.is_file():
            self.load_models()
        if not self.model_loaded or self.model is None:
            raise ModelNotTrainedError(self.status_message)

        import torch
        import torch.nn.functional as F
        from models.gradcam import GradCAMError, GradCAMExplainer

        with Image.open(image_path) as img:
            rgb_image = img.convert("RGB")
            input_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

            with torch.no_grad():
                produce_logits, freshness_logits = self.model(input_tensor)
                produce_probs = F.softmax(produce_logits, dim=1)[0]
                freshness_probs = F.softmax(freshness_logits, dim=1)[0]

            fresh_idx = int(torch.argmax(freshness_probs).item())
            freshness_status = self.freshness_labels[fresh_idx]
            confidence_score = round(float(freshness_probs[fresh_idx].item()) * 100.0, 2)

            f_pos = self.freshness_labels.index("Fresh") if "Fresh" in self.freshness_labels else 0
            r_pos = self.freshness_labels.index("Rotten") if "Rotten" in self.freshness_labels else 1
            fresh_prob = round(float(freshness_probs[f_pos].item()) * 100.0, 2)
            rotten_prob = round(float(freshness_probs[r_pos].item()) * 100.0, 2)

            if self.produce_stage_available and self.produce_labels:
                p_idx = int(torch.argmax(produce_probs).item())
                produce_category = self.produce_labels[p_idx]
                produce_confidence = round(float(produce_probs[p_idx].item()) * 100.0, 2)
                top_produce = [
                    {
                        "product": self.produce_labels[i],
                        "probability": round(float(produce_probs[i].item()) * 100.0, 2),
                    }
                    for i in torch.argsort(produce_probs, descending=True)[:5].tolist()
                ]
            else:
                produce_category = "Produce (Freshness-Only Model)"
                produce_confidence = 0.0
                top_produce = []

            gradcam_saved_path: Optional[str] = None
            gradcam_meta: Optional[Dict[str, Any]] = None
            gradcam_error: Optional[str] = None
            if gradcam_output_path is not None:
                try:
                    explainer = GradCAMExplainer(model=self.model, device=self.device)
                    gradcam_meta = explainer.generate(
                        input_tensor=input_tensor,
                        original_image=rgb_image,
                        output_path=gradcam_output_path,
                        target_head="freshness",
                        target_class_idx=fresh_idx,
                    )
                    gradcam_saved_path = str(gradcam_output_path)
                except (GradCAMError, Exception) as exc:
                    gradcam_error = str(exc)

        return {
            "produce_category": produce_category,
            "produce_confidence": produce_confidence,
            "freshness_status": freshness_status,
            "confidence_score": confidence_score,
            "fresh_probability": fresh_prob,
            "rotten_probability": rotten_prob,
            "top_produce_predictions": top_produce,
            "device_used": str(self.device),
            "gradcam_image_path": gradcam_saved_path,
            "gradcam_meta": gradcam_meta,
            "gradcam_error": gradcam_error,
        }

    def generate_gradcam(
        self,
        image_path: Path,
        output_path: Path,
        target_head: str = "freshness",
    ) -> Dict[str, Any]:
        """Generate a standalone Grad-CAM explanation image."""
        if not self.model_loaded and self.weights_path.is_file():
            self.load_models()
        if not self.model_loaded or self.model is None:
            raise ModelNotTrainedError(self.status_message)

        from models.gradcam import GradCAMExplainer

        with Image.open(image_path) as img:
            rgb_image = img.convert("RGB")
            input_tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
            explainer = GradCAMExplainer(model=self.model, device=self.device)
            return explainer.generate(
                input_tensor=input_tensor,
                original_image=rgb_image,
                output_path=output_path,
                target_head=target_head,
            )


_predictor: Optional[FreshVisionPredictor] = None


def get_predictor() -> FreshVisionPredictor:
    """Return singleton FreshVisionPredictor instance."""
    global _predictor
    if _predictor is None:
        _predictor = FreshVisionPredictor()
    return _predictor


def reset_predictor(weights_path: Optional[Path] = None) -> FreshVisionPredictor:
    """Reload singleton predictor (used in tests or after retraining)."""
    global _predictor
    _predictor = FreshVisionPredictor(weights_path=weights_path)
    return _predictor
