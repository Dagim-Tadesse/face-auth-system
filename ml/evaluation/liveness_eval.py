"""Evaluate passive anti-spoofing (APCER / BPCER) on consented live vs spoof folders.

Expected folder layout:
  <data-dir>/live/*.jpg      (genuine live camera frames)
  <data-dir>/print/*.jpg     (printed photo attack frames)
  <data-dir>/replay/*.jpg    (screen/phone replay attack frames)

Usage:
  python ml/evaluation/liveness_eval.py --data-dir data/spoof_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "apps" / "api"))

from app.ml.liveness import MiniFASNetLiveness  # noqa: E402
from app.ml.yunet import YuNetDetector  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def score_folder(
    folder: Path, detector: YuNetDetector, liveness: MiniFASNetLiveness
) -> list[float]:
    if not folder.exists():
        return []
    scores: list[float] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTS:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        faces = detector.detect(img)
        if not faces:
            continue
        res = liveness.predict(img, faces[0])
        scores.append(res.score)
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute APCER/BPCER for passive anti-spoofing.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "ml" / "models")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--real-class-index", type=int, default=1)
    parser.add_argument("--input-scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    detector = YuNetDetector(args.models_dir / "face_detection_yunet_2023mar.onnx", score_threshold=0.7)
    liveness = MiniFASNetLiveness(
        args.models_dir / "minifasnet_v2.onnx",
        threshold=args.threshold,
        real_class_index=args.real_class_index,
        input_scale=args.input_scale,
    )

    live_scores = np.array(score_folder(args.data_dir / "live", detector, liveness))
    print_scores = np.array(score_folder(args.data_dir / "print", detector, liveness))
    replay_scores = np.array(score_folder(args.data_dir / "replay", detector, liveness))

    spoof_scores = np.concatenate([print_scores, replay_scores]) if (print_scores.size + replay_scores.size) else np.array([])
    bpcer = float(np.mean(live_scores < args.threshold)) if live_scores.size else None
    apcer_print = float(np.mean(print_scores >= args.threshold)) if print_scores.size else None
    apcer_replay = float(np.mean(replay_scores >= args.threshold)) if replay_scores.size else None
    apcer_overall = float(np.mean(spoof_scores >= args.threshold)) if spoof_scores.size else None

    report = {
        "threshold": args.threshold,
        "counts": {
            "live": int(live_scores.size),
            "print": int(print_scores.size),
            "replay": int(replay_scores.size),
        },
        "bpcer": round(bpcer, 5) if bpcer is not None else None,
        "apcer_print": round(apcer_print, 5) if apcer_print is not None else None,
        "apcer_replay": round(apcer_replay, 5) if apcer_replay is not None else None,
        "apcer_overall": round(apcer_overall, 5) if apcer_overall is not None else None,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
