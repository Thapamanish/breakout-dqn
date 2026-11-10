#!/usr/bin/env python3
"""Combines individual life video clips from test_videos/ into a single continuous MP4 video.

Usage:
    python3 combine_videos.py [--input_dir test_videos] [--output breakout_champion_753_full.mp4]
"""

import argparse
import glob
import os
import subprocess
import sys


def combine_videos(input_dir="test_videos", output_path="assets/breakout_champion_753.mp4"):
    # Find all mp4 files in input_dir sorted by name / creation
    video_files = sorted(glob.glob(os.path.join(input_dir, "*.mp4")))
    if not video_files:
        print(f"Error: No .mp4 files found in {input_dir}/")
        print("Run `python3 record_champion_video.py` first to generate clips.")
        sys.exit(1)

    print(f"Found {len(video_files)} video clips in {input_dir}/:")
    for f in video_files:
        print(f"  - {f}")

    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    # Build concat file for ffmpeg
    list_file = os.path.join(input_dir, "concat_list.txt")
    with open(list_file, "w") as f:
        for fpath in video_files:
            abs_path = os.path.abspath(fpath)
            f.write(f"file '{abs_path}'\n")

    print(f"\nStitching {len(video_files)} clips into: {output_path}...")
    cmd = [
        "ffmpeg", "-y",
        "-f", "concat",
        "-safe", "0",
        "-i", list_file,
        "-c", "copy",
        output_path
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        print(f"SUCCESS! Combined video created: {output_path}")
        print(f"File size: {os.path.getsize(output_path) / (1024 * 1024):.2f} MB")
    except subprocess.CalledProcessError as e:
        print(f"Error running ffmpeg: {e.stderr.decode('utf-8', errors='ignore')}")
        sys.exit(1)
    finally:
        if os.path.exists(list_file):
            os.remove(list_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", default="test_videos")
    parser.add_argument("--output", default="breakout_champion_753_full.mp4")
    args = parser.parse_args()
    combine_videos(args.input_dir, args.output)
