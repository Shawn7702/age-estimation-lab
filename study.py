"""Controlled image sweeps. Pass a detect-and-estimate callable to collect()."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


WIDTHS = [640, 480, 384, 320, 256, 224, 192, 160, 128, 112, 96, 80, 64, 48, 32]
STUDIES = {
    "exposure": [round(-1.75 + i * .25, 2) for i in range(15)],
    "blur": [i * .5 for i in range(15)],
    "resolution": WIDTHS,
}
TILE = 384


def transform(original, name, value):
    if name == "exposure":
        return np.clip(original.astype(np.float32) * 2**value, 0, 255).astype(np.uint8)
    if name == "blur":
        return cv2.GaussianBlur(original, (0, 0), value) if value else original.copy()
    small = cv2.resize(original, (value, value), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (640, 640), interpolation=cv2.INTER_LINEAR)


def collect(image_path, output, infer):
    """infer returns (age in years, pixel xywh) or (None, None) for a missed face."""
    source = cv2.imread(str(image_path))
    if source is None or source.shape[:2] != (640, 640):
        raise ValueError("Provide the 640 by 640 source portrait")
    output = Path(output)
    rows = []
    tiles = []
    for condition, values in STUDIES.items():
        for step, value in enumerate(values):
            frame = transform(source, condition, value)
            age, box = infer(frame)
            rows.append(dict(condition=condition, step=step + 1, setting=value,
                             estimate=None if age is None else round(float(age), 3), box=box))
            tiles.append(cv2.resize(frame, (TILE, TILE), interpolation=cv2.INTER_AREA))
    sheet = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)])
    if not cv2.imwrite(str(output / "frames.webp"), sheet, [cv2.IMWRITE_WEBP_QUALITY, 85]):
        raise IOError("Frame export failed")
    (output / "recording.js").write_text("const RECORDING = " + json.dumps(rows, separators=(",", ":")) + ";\n")
    with (output / "measurements.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "step", "setting", "estimated_years", "detected"])
        for row in rows:
            writer.writerow([row["condition"], row["step"], row["setting"],
                             row["estimate"], row["box"] is not None])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export modified inputs for independent inspection")
    parser.add_argument("condition", choices=STUDIES)
    parser.add_argument("step", type=int, choices=range(1, 16))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = cv2.imread(str(Path(__file__).with_name("portrait.jpg")))
    result = transform(source, args.condition, STUDIES[args.condition][args.step - 1])
    if not cv2.imwrite(str(args.output), result):
        raise SystemExit("Cannot write output image")
