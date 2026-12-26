"""Reproducible evaluation & benchmark script for FaceGate v2 vs legacy v1.

Computes biometric verification metrics on a folder-structured dataset (<root>/<identity>/*.jpg):
  - FAR  (False Accept Rate)
  - FRR  (False Reject Rate)
  - EER  (Equal Error Rate) & threshold at EER
  - Latency p50 / p95 (ms) for detect + embed
  - ROC curve points (exported as JSON for the Threshold Lab UI)
  - Side-by-side comparison with v1 raw-pixel KNN (using identical train/test split)

Privacy guarantee: reports use anonymized identity counts only — no names, images, or embeddings.

Usage:
  python ml/evaluation/benchmark.py --data-dir data/raw --out ml/evaluation/reports/benchmark.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "apps" / "api"))

from app.ml.sface import SFaceEmbedder, cosine_similarity  # noqa: E402
from app.ml.yunet import YuNetDetector  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_dataset(data_dir: Path, min_images_per_id: int = 2) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for subdir in sorted(data_dir.iterdir()):
        if not subdir.is_dir():
            continue
        files = sorted(
            p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(files) >= min_images_per_id:
            groups[subdir.name] = files
    return groups


def compute_roc_metrics(
    genuine_scores: np.ndarray,
    impostor_scores: np.ndarray,
    *,
    num_thresholds: int = 400,
) -> dict:
    """Compute FAR, FRR, EER, and sampled ROC/DET curve points."""
    thresholds = np.linspace(-0.2, 1.0, num_thresholds)
    fars = np.array([float(np.mean(impostor_scores >= t)) for t in thresholds])
    frrs = np.array([float(np.mean(genuine_scores < t)) for t in thresholds])

    diff = np.abs(fars - frrs)
    eer_idx = int(np.argmin(diff))
    eer = float((fars[eer_idx] + frrs[eer_idx]) / 2.0)
    eer_threshold = float(thresholds[eer_idx])

    # Default SFace threshold 0.363
    sface_far = float(np.mean(impostor_scores >= 0.363))
    sface_frr = float(np.mean(genuine_scores < 0.363))

    # Downsample curve for compact UI JSON (40 points)
    step = max(1, num_thresholds // 40)
    curve = [
        {
            "threshold": round(float(thresholds[i]), 4),
            "far": round(float(fars[i]), 5),
            "frr": round(float(frrs[i]), 5),
        }
        for i in range(0, num_thresholds, step)
    ]

    return {
        "eer": round(eer, 5),
        "eer_threshold": round(eer_threshold, 4),
        "default_threshold": 0.363,
        "far_at_default": round(sface_far, 5),
        "frr_at_default": round(sface_frr, 5),
        "genuine_pairs": int(genuine_scores.size),
        "impostor_pairs": int(impostor_scores.size),
        "genuine_mean": round(float(np.mean(genuine_scores)), 4),
        "genuine_std": round(float(np.std(genuine_scores)), 4),
        "impostor_mean": round(float(np.mean(impostor_scores)), 4),
        "impostor_std": round(float(np.std(impostor_scores)), 4),
        "curve": curve,
    }


def evaluate_v2_embeddings(
    groups: dict[str, list[Path]],
    detector: YuNetDetector,
    embedder: SFaceEmbedder,
    *,
    enroll_per_id: int = 5,
) -> tuple[dict, dict[int, list[np.ndarray]], dict[int, list[np.ndarray]]]:
    """Extract SFace embeddings and evaluate 1:1 verification across identities."""
    latencies_ms: list[float] = []
    skipped = 0
    total_images = 0

    id_to_embeddings: dict[int, list[np.ndarray]] = defaultdict(list)
    id_to_pixels: dict[int, list[np.ndarray]] = defaultdict(list)

    for idx, (_identity, paths) in enumerate(groups.items()):
        for path in paths:
            total_images += 1
            img = cv2.imread(str(path))
            if img is None:
                skipped += 1
                continue

            t0 = time.perf_counter()
            faces = detector.detect(img)
            if not faces:
                skipped += 1
                continue
            face = faces[0]
            emb = embedder.embed(img, face)
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed)
            id_to_embeddings[idx].append(emb)

            # Build matching 64x64 grayscale normalized pixel vector for fair v1 comparison
            h, w = img.shape[:2]
            x, y, bw, bh = face.bbox
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                vec = cv2.resize(gray, (64, 64)).astype(np.float32).reshape(-1) / 255.0
                norm = np.linalg.norm(vec)
                if norm > 1e-12:
                    vec = vec / norm
                id_to_pixels[idx].append(vec)
            else:
                id_to_pixels[idx].append(np.zeros(64 * 64, dtype=np.float32))

    # Split each identity's images deterministically: first half/enroll_per_id as enroll, rest as probe.
    # For an even stricter split, pass separate capture sessions (not interleaved frames).
    genuine_v2: list[float] = []
    impostor_v2: list[float] = []
    genuine_v1: list[float] = []
    impostor_v1: list[float] = []

    valid_ids = [i for i, embs in id_to_embeddings.items() if len(embs) >= 2]
    enroll_v2: dict[int, list[np.ndarray]] = {}
    probe_v2: dict[int, list[np.ndarray]] = {}
    enroll_v1: dict[int, list[np.ndarray]] = {}
    probe_v1: dict[int, list[np.ndarray]] = {}

    for uid in valid_ids:
        embs = id_to_embeddings[uid]
        pix = id_to_pixels[uid]
        split = min(enroll_per_id, max(1, len(embs) // 2))
        enroll_v2[uid] = embs[:split]
        probe_v2[uid] = embs[split:]
        enroll_v1[uid] = pix[:split]
        probe_v1[uid] = pix[split:]

    for claim_id in valid_ids:
        ref_embs = enroll_v2[claim_id]
        ref_pix = enroll_v1[claim_id]
        for probe_id in valid_ids:
            for pe, pp in zip(probe_v2[probe_id], probe_v1[probe_id], strict=True):
                sim_v2 = max(cosine_similarity(pe, re) for re in ref_embs)
                sim_v1 = max(cosine_similarity(pp, rp) for rp in ref_pix)
                if probe_id == claim_id:
                    genuine_v2.append(sim_v2)
                    genuine_v1.append(sim_v1)
                else:
                    impostor_v2.append(sim_v2)
                    impostor_v1.append(sim_v1)

    v2_metrics = compute_roc_metrics(np.array(genuine_v2), np.array(impostor_v2))
    v1_metrics = compute_roc_metrics(np.array(genuine_v1), np.array(impostor_v1))

    lat = np.array(latencies_ms) if latencies_ms else np.array([0.0])
    summary = {
        "identities": len(valid_ids),
        "total_images": total_images,
        "valid_images": int(sum(len(v) for v in id_to_embeddings.values())),
        "skipped_images": skipped,
        "latency_ms": {
            "p50": round(float(np.percentile(lat, 50)), 2),
            "p95": round(float(np.percentile(lat, 95)), 2),
            "mean": round(float(np.mean(lat)), 2),
        },
        "v2_sface_cosine": v2_metrics,
        "v1_raw_pixels_cosine": v1_metrics,
        "note": (
            "1:1 verification benchmark using identical YuNet crops and enrollment/probe splits. "
            "No identity names, raw images, or embeddings are stored in this report."
        ),
    }
    return summary, enroll_v2, probe_v2


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark FaceGate v2 (SFace) vs v1 (raw pixels).")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "ml" / "models")
    parser.add_argument(
        "--out", type=Path, default=REPO_ROOT / "ml" / "evaluation" / "reports" / "local_benchmark.json"
    )
    parser.add_argument("--enroll-per-id", type=int, default=5)
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"Dataset directory not found: {args.data_dir}")
        return 1

    groups = load_dataset(args.data_dir, min_images_per_id=2)
    if len(groups) < 2:
        print("Need at least 2 identity folders with >= 2 images each.")
        return 1

    detector = YuNetDetector(args.models_dir / "face_detection_yunet_2023mar.onnx", score_threshold=0.7)
    embedder = SFaceEmbedder(args.models_dir / "face_recognition_sface_2021dec.onnx")

    summary, _, _ = evaluate_v2_embeddings(
        groups, detector, embedder, enroll_per_id=args.enroll_per_id
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    v2 = summary["v2_sface_cosine"]
    v1 = summary["v1_raw_pixels_cosine"]
    print(f"Identities: {summary['identities']} | Valid images: {summary['valid_images']}/{summary['total_images']}")
    print(f"Latency: p50={summary['latency_ms']['p50']} ms | p95={summary['latency_ms']['p95']} ms")
    print(f"v1 (raw pixels): EER={v1['eer']*100:.2f}% @ threshold={v1['eer_threshold']:.3f}")
    print(f"v2 (SFace 128D): EER={v2['eer']*100:.2f}% @ threshold={v2['eer_threshold']:.3f}")
    print(f"v2 @ default 0.363: FAR={v2['far_at_default']*100:.2f}% | FRR={v2['frr_at_default']*100:.2f}%")
    print(f"Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
