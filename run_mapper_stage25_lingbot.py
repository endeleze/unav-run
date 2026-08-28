#!/usr/bin/env python3
"""Run UNav mapping stages 2-5 from LingBot-exported Stage 1 artifacts."""

from __future__ import annotations

import argparse
import os
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run UNav stages 2-5 using LingBot SLAM artifacts.")
    parser.add_argument("data_temp_root")
    parser.add_argument("data_final_root")
    parser.add_argument("feature_model")
    parser.add_argument("place")
    parser.add_argument("building")
    parser.add_argument("floor")
    parser.add_argument("--slam-dirname", default="lingbot_map")
    parser.add_argument("--num-perspectives", type=int, default=18)
    return parser.parse_args()


def patch_slam_paths(cfg, slam_dirname: str) -> None:
    slam_dir = os.path.join(cfg.data_temp_dir, slam_dirname)
    cfg.slicer_config["input_keyframe_dir"] = os.path.join(slam_dir, "keyframes")
    cfg.slicer_config["trajectory_file"] = os.path.join(slam_dir, "eval_logs", "keyframe_trajectory.txt")
    cfg.aligner_config["map_db_out"] = os.path.join(slam_dir, "final_map.msg")


def main() -> None:
    args = parse_args()

    from unav.config import UNavConfig
    from unav.mapper.slicer import slice_perspectives
    from unav.mapper.feature_extractor import extract_features_from_dir
    from unav.mapper.matcher import generate_and_stream_colmap
    from unav.mapper.colmap_triangulator import run_colmap_triangulation

    cfg = UNavConfig(
        data_temp_root=args.data_temp_root,
        data_final_root=args.data_final_root,
        mapping_place=args.place,
        mapping_building=args.building,
        mapping_floor=args.floor,
        global_descriptor_model=args.feature_model,
    ).mapping_config
    patch_slam_paths(cfg, args.slam_dirname)
    cfg.slicer_config["num_perspectives"] = args.num_perspectives

    print(
        f"Starting UNav stages 2-5 with SLAM artifacts from {args.slam_dirname!r}, "
        f"num_perspectives={args.num_perspectives}..."
    )

    t0 = time.time()
    slice_perspectives(cfg)
    print(f"[Stage 2] Perspective slicing completed in {time.time() - t0:.2f} seconds.")

    t1 = time.time()
    extract_features_from_dir(cfg)
    print(f"[Stage 3] Feature extraction completed in {time.time() - t1:.2f} seconds.")

    t2 = time.time()
    verified_pairs = generate_and_stream_colmap(cfg)
    print(
        f"[Stage 4] Feature matching and verification completed in {time.time() - t2:.2f} seconds. "
        f"Verified pairs: {len(verified_pairs)}"
    )

    t3 = time.time()
    run_colmap_triangulation(cfg)
    print(f"[Stage 5] COLMAP triangulation completed in {time.time() - t3:.2f} seconds.")

    print("UNav LingBot stages 2-5 finished.")


if __name__ == "__main__":
    sys.exit(main())
