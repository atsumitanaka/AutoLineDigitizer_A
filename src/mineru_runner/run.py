#!/usr/bin/env python3
"""MinerU PP-DocLayoutV2 subprocess runner.

Called by pdf_figures.extract_figures_via_mineru_subprocess(). Takes a PDF
path, runs detection via the mineru_layout package located one directory
up (../mineru_layout), writes cropped PNGs + a JSON manifest, and prints
the manifest path to stdout.

Usage:
    run.py <pdf_path> <out_dir> [--dpi 200] [--conf 0.45]
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf_path")
    ap.add_argument("out_dir")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--min-size", type=int, default=200)
    args = ap.parse_args()

    # Local mineru_layout lives alongside this runner's parent (src/).
    here = os.path.dirname(os.path.abspath(__file__))
    src_root = os.path.dirname(here)
    if src_root not in sys.path:
        sys.path.insert(0, src_root)

    # Monkey-patch _user_models_dir so we share the same weights cache
    # path the in-env (py3.8) attempt uses. This way, the one-time 215MB
    # download is reused if it happened in the main env.
    import numpy as np
    import cv2
    import fitz
    import torch
    from huggingface_hub import snapshot_download
    from mineru_layout import ChartDetector

    # Weights dir: ~/Library/Application Support/AutoLineDigitizer/models/pp_doclayoutv2_weights/models/Layout/PP-DocLayoutV2
    if sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library",
                            "Application Support", "AutoLineDigitizer")
    elif sys.platform == "win32":
        base = os.path.join(os.environ.get("LOCALAPPDATA",
                                            os.path.expanduser("~")),
                            "AutoLineDigitizer")
    else:
        base = os.path.join(os.path.expanduser("~"), ".autolinedigitizer")
    weights_root = os.path.join(base, "models", "pp_doclayoutv2_weights")
    model_dir = os.path.join(weights_root, "models", "Layout", "PP-DocLayoutV2")
    if not os.path.exists(os.path.join(model_dir, "model.safetensors")):
        os.makedirs(weights_root, exist_ok=True)
        snapshot_download(
            repo_id="opendatalab/PDF-Extract-Kit-1.0",
            allow_patterns=["models/Layout/PP-DocLayoutV2/*"],
            local_dir=weights_root,
        )

    if torch.backends.mps.is_available():
        dev = "mps"
    elif torch.cuda.is_available():
        dev = "cuda"
    else:
        dev = "cpu"
    det = ChartDetector(model_dir, device=dev, conf=args.conf)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(args.pdf_path)
    zoom = args.dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)

    manifest = []
    try:
        for page_idx, page in enumerate(doc, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n)
            if pix.n == 4:
                img = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            elif pix.n == 3:
                img = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                img = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            img = np.ascontiguousarray(img)
            H, W = img.shape[:2]
            try:
                charts = det.detect_charts(img, include_images=False,
                                           gutter_split=False)
            except Exception as e:
                print(f"[page {page_idx}] detect failed: {e}", file=sys.stderr)
                continue
            seq = 0
            for c in charts:
                x0, y0, x1, y1 = [int(round(v)) for v in c["bbox"]]
                x0 = max(0, x0); y0 = max(0, y0)
                x1 = min(W, x1); y1 = min(H, y1)
                if x1 - x0 < args.min_size or y1 - y0 < args.min_size:
                    continue
                seq += 1
                crop = img[y0:y1, x0:x1]
                fname = f"p{page_idx:02d}_{seq:02d}.png"
                cv2.imwrite(str(out_dir / fname), crop)
                manifest.append({
                    "file": fname,
                    "page": page_idx,
                    "idx_on_page": seq,
                    "width": int(x1 - x0),
                    "height": int(y1 - y0),
                    "bbox_px": [x0, y0, x1, y1],
                    "page_size_px": [W, H],
                    "det_class": c.get("label", "chart"),
                    "conf": float(c.get("score", 0.0)),
                })
    finally:
        doc.close()

    manifest_path = out_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"figures": manifest, "device": dev}, f, indent=1,
                  ensure_ascii=False)
    print(str(manifest_path))


if __name__ == "__main__":
    main()
