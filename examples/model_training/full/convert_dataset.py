#!/usr/bin/env python3
"""
Dataset format conversion script for relation_art.json.

Converts from:
    {"file_path": "xxx.jpg", "text": "prompt", "type": "image"}

To DiffSynth format:
    {"video": "path/to/file", "prompt": "text prompt"}

The "video" key is used because WanVideoPipeline uses default_video_operator,
which can handle both images and videos.
"""

import json
import os
import argparse


def convert_dataset(input_json, output_json, base_path):
    """
    Convert dataset from relation_art format to DiffSynth format.

    Args:
        input_json: Path to input JSON file (relation_art.json)
        output_json: Path to output JSON file
        base_path: Base path for image files (will be prepended to file_path)
    """
    print(f"Loading dataset from: {input_json}")
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Found {len(data)} samples")

    converted = []
    for item in data:
        # Map file_path -> video (framework uses "video" key for WanVideoPipeline)
        # Map text -> prompt
        new_item = {
            "video": item["file_path"],  # Keep relative path, base_path will be added by framework
            "prompt": item["text"],
        }
        converted.append(new_item)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_json)), exist_ok=True)

    print(f"Saving converted dataset to: {output_json}")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"Conversion complete! {len(converted)} samples converted.")

    # Print sample
    print("\nSample converted data:")
    print(json.dumps(converted[0], ensure_ascii=False, indent=2))

    return converted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert dataset format for DiffSynth training")
    parser.add_argument("--input", type=str, required=True, help="Input JSON file path")
    parser.add_argument("--output", type=str, required=True, help="Output JSON file path")
    parser.add_argument("--base_path", type=str, default="", help="Base path for image files (info only)")

    args = parser.parse_args()
    convert_dataset(args.input, args.output, args.base_path)
