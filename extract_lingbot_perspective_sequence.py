#!/usr/bin/env python3
"""Extract a fixed-yaw perspective sequence from an equirectangular video.

The perspective frames are intended for LingBot-Map.  The matching original
equirectangular frames are saved beside them so UNav's existing slicer can still
consume panorama keyframes after LingBot estimates the trajectory.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
from tqdm import tqdm

from unav.mapper.slicer import equirectangular_to_perspective


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", required=True)
    parser.add_argument("--perspective_dir", required=True)
    parser.add_argument("--pano_dir", required=True)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--first_k", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--yaw_deg", type=float, default=0.0)
    parser.add_argument("--pitch_deg", type=float, default=0.0)
    parser.add_argument("--fov_deg", type=float, default=90.0)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    perspective_dir = Path(args.perspective_dir)
    pano_dir = Path(args.pano_dir)
    if args.overwrite:
        for path in (perspective_dir, pano_dir):
            if path.exists():
                shutil.rmtree(path)
    perspective_dir.mkdir(parents=True, exist_ok=True)
    pano_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval = max(1, round(src_fps / args.fps)) if args.fps > 0 else 1
    stride = max(1, int(args.stride))

    saved = 0
    sampled = 0
    frame_idx = 0
    limit = args.first_k if args.first_k and args.first_k > 0 else None

    with tqdm(total=total, desc="Extracting LingBot perspective input", unit="frame") as pbar:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % interval == 0:
                if sampled % stride == 0:
                    pano_path = pano_dir / f"image{saved}.png"
                    perspective_path = perspective_dir / f"frame_{saved:06d}.png"
                    cv2.imwrite(str(pano_path), frame)
                    perspective = equirectangular_to_perspective(
                        frame,
                        fov_deg=args.fov_deg,
                        yaw_deg=args.yaw_deg,
                        pitch_deg=args.pitch_deg,
                        width=args.width,
                        height=args.height,
                    )
                    cv2.imwrite(str(perspective_path), perspective)
                    saved += 1
                    if limit is not None and saved >= limit:
                        pbar.update(1)
                        break
                sampled += 1
            frame_idx += 1
            pbar.update(1)
    cap.release()

    print(f"[OK] Wrote {saved} perspective frames to {perspective_dir}")
    print(f"[OK] Wrote {saved} matching equirectangular keyframes to {pano_dir}")
    print(f"[INFO] source_fps={src_fps:.3f}, interval={interval}, stride={stride}")


if __name__ == "__main__":
    main()
