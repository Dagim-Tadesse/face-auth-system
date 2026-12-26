"""Passive face anti-spoofing adapter using MiniFASNetV2 ONNX (Apache 2.0)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.ml import DetectedFace, LivenessResult


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return np.asarray(exp / np.sum(exp), dtype=np.float32)


def crop_context_patch(
    image_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    *,
    scale: float = 2.7,
    out_size: tuple[int, int] = (80, 80),
) -> np.ndarray:
    """Crop an expanded context region around the face (Silent-Face convention)."""
    src_h, src_w = image_bgr.shape[:2]
    x, y, box_w, box_h = bbox

    eff_scale = min((src_h - 1) / max(box_h, 1.0), min((src_w - 1) / max(box_w, 1.0), scale))
    new_w = box_w * eff_scale
    new_h = box_h * eff_scale
    center_x = x + box_w / 2.0
    center_y = y + box_h / 2.0

    x1 = center_x - new_w / 2.0
    y1 = center_y - new_h / 2.0
    x2 = center_x + new_w / 2.0
    y2 = center_y + new_h / 2.0

    if x1 < 0:
        x2 -= x1
        x1 = 0
    if y1 < 0:
        y2 -= y1
        y1 = 0
    if x2 > src_w - 1:
        x1 -= x2 - (src_w - 1)
        x2 = src_w - 1
    if y2 > src_h - 1:
        y1 -= y2 - (src_h - 1)
        y2 = src_h - 1

    xi1, yi1 = max(0, int(round(x1))), max(0, int(round(y1)))
    xi2, yi2 = min(src_w, int(round(x2)) + 1), min(src_h, int(round(y2)) + 1)
    crop = image_bgr[yi1:yi2, xi1:xi2]
    if crop.size == 0:
        crop = image_bgr
    return cv2.resize(crop, out_size, interpolation=cv2.INTER_LINEAR)


class MiniFASNetLiveness:
    """Runs MiniFASNetV2 ONNX via ONNX Runtime (preferred) or OpenCV DNN."""

    model_name = "minifasnet_v2"

    def __init__(
        self,
        model_path: Path,
        *,
        threshold: float = 0.65,
        crop_scale: float = 2.7,
        real_class_index: int = 1,
        input_scale: float = 1.0,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"MiniFASNet model not found at {model_path}. "
                "Run: python ml/models/download_models.py"
            )
        self._threshold = threshold
        self._crop_scale = crop_scale
        self._real_class_index = real_class_index
        self._input_scale = input_scale
        self._ort_session = None
        self._ort_input_name = ""
        self._cv_net = None

        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self._ort_session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._ort_input_name = self._ort_session.get_inputs()[0].name
        except Exception:
            self._cv_net = cv2.dnn.readNetFromONNX(str(model_path))

    def predict(self, image_bgr: np.ndarray, face: DetectedFace) -> LivenessResult:
        patch = crop_context_patch(image_bgr, face.bbox, scale=self._crop_scale, out_size=(80, 80))
        blob = patch.astype(np.float32) * self._input_scale
        nchw = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]  # (1, 3, 80, 80) BGR

        if self._ort_session is not None:
            raw_out = self._ort_session.run(None, {self._ort_input_name: nchw})[0]
        else:
            assert self._cv_net is not None
            self._cv_net.setInput(nchw)
            raw_out = self._cv_net.forward()

        logits = np.asarray(raw_out, dtype=np.float32).reshape(-1)
        probs = _softmax(logits)
        if probs.size < 3:
            real_prob = float(probs[-1])
            print_prob = 1.0 - real_prob
            replay_prob = 0.0
        else:
            idx = self._real_class_index
            real_prob = float(probs[idx])
            other = [float(probs[i]) for i in range(3) if i != idx]
            print_prob, replay_prob = other[0], other[1]

        return LivenessResult(
            is_live=real_prob >= self._threshold,
            score=real_prob,
            print_score=print_prob,
            replay_score=replay_prob,
            model_name=self.model_name,
        )
