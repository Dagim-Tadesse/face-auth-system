"""Download permissive-license ONNX models for FaceGate with SHA-256 verification.

Models:
  - YuNet face detector (MIT license, OpenCV Zoo)
  - SFace face recognizer / embedder (Apache 2.0 license, OpenCV Zoo)
  - MiniFASNetV2 passive anti-spoof (Apache 2.0 license, Silent-Face-Anti-Spoofing export)

Usage:
  python ml/models/download_models.py
  python ml/models/download_models.py --update-checksums   # pin freshly downloaded digests
  python ml/models/download_models.py --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent
CHECKSUMS_FILE = MODELS_DIR / "checksums.json"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    license: str
    source: str
    urls: tuple[str, ...]
    description: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yunet",
        filename="face_detection_yunet_2023mar.onnx",
        license="MIT",
        source="opencv/opencv_zoo",
        urls=(
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ),
        description="Face detector with 5 facial landmarks (OpenCV FaceDetectorYN).",
    ),
    ModelSpec(
        key="sface",
        filename="face_recognition_sface_2021dec.onnx",
        license="Apache-2.0",
        source="opencv/opencv_zoo",
        urls=(
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        ),
        description="128-D face embedding model (OpenCV FaceRecognizerSF).",
    ),
    ModelSpec(
        key="minifasnet_v2",
        filename="minifasnet_v2.onnx",
        license="Apache-2.0",
        source="minivision-ai/Silent-Face-Anti-Spoofing (ONNX export)",
        urls=(
            "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/minifasnet_v2.onnx",
            "https://github.com/yakhyo/face-anti-spoofing/releases/download/v0.0.1/MiniFASNetV2.onnx",
        ),
        description="2.7x 80x80 passive face anti-spoofing classifier (print/replay).",
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checksums() -> dict[str, str]:
    if not CHECKSUMS_FILE.exists():
        return {}
    data = json.loads(CHECKSUMS_FILE.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in data.items()}


def save_checksums(checksums: dict[str, str]) -> None:
    CHECKSUMS_FILE.write_text(
        json.dumps(checksums, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def download_file(urls: tuple[str, ...], destination: Path) -> str:
    last_error: Exception | None = None
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    for url in urls:
        print(f"  downloading from {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "FaceGate-ModelDownloader/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_path.replace(destination)
            return url
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            print(f"  failed: {exc}")
    raise RuntimeError(f"Could not download {destination.name}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify FaceGate ONNX models.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing files.")
    parser.add_argument(
        "--update-checksums",
        action="store_true",
        help="Write SHA-256 digests of present model files to checksums.json.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=[m.key for m in MODEL_SPECS],
        help="Download/verify only specified model keys.",
    )
    args = parser.parse_args()

    selected = [m for m in MODEL_SPECS if not args.only or m.key in args.only]
    checksums = load_checksums()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    had_error = False

    for spec in selected:
        dest = MODELS_DIR / spec.filename
        expected = checksums.get(spec.filename, "")
        print(f"[{spec.key}] {spec.filename} ({spec.license})")

        if not dest.exists():
            if args.verify_only:
                print(f"  MISSING: {dest}")
                had_error = True
                continue
            try:
                download_file(spec.urls, dest)
            except RuntimeError as exc:
                print(f"  ERROR: {exc}")
                had_error = True
                continue

        actual = sha256_file(dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  size={size_mb:.2f} MB sha256={actual}")

        if args.update_checksums:
            checksums[spec.filename] = actual
            print("  checksum updated.")
        elif expected:
            if actual != expected:
                print(f"  MISMATCH! expected={expected}")
                had_error = True
            else:
                print("  checksum OK.")
        else:
            print("  WARNING: no pinned checksum in checksums.json.")

    if args.update_checksums:
        save_checksums(checksums)
        print(f"Saved checksums to {CHECKSUMS_FILE}")

    return 1 if had_error else 0


if __name__ == "__main__":
    sys.exit(main())
