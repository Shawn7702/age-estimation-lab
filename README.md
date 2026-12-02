# The Age Estimate
An interactive computer vision case study. One synthetic adult portrait, 45 measured inputs, three controlled image treatments.

Open `index.html` in a current desktop or mobile browser. There is no backend, installation or upload. Choose Exposure, Blur or Resolution and scrub the samples, or play a sweep. The chart shares one vertical scale across all three modes. The slider moves through the recorded model inputs; it does not run inference in the browser. Download `measurements.csv` to inspect the source values.

## What the model did
Each of the 15 settings per treatment was applied independently to the same synthetic 640 × 640 source image. YuNet detects the face again on each input; MiVOLO v2 estimates age from the detected face crop with a blank body input. The overlay is the detected face rectangle, not an explanation of the model's reasoning. The dashed line is the trailing median of up to 15 detected readings within that sweep, not a correction or confidence interval. An undetected frame leaves a gap.

| Treatment | Raw range, years | Detected |
|---|---:|---:|
| Exposure | 29.3–35.1 | 15 / 15 |
| Gaussian blur | 31.1–34.6 | 15 / 15 |
| Downsample and re-enlarge | 29.7–34.7 | 15 / 15 |

## What this does not establish
This is a sensitivity study on one synthetic portrait, not an accuracy, fairness or robustness benchmark. The subject has no chronological age. It does not verify identity or eligibility. All 45 frames in this capture returned a detection; the chart can represent a miss, but this capture does not contain one.

`study.py` records the transformations and export procedure. Regenerating the study requires a separately installed inference pipeline, OpenCV and NumPy; its `collect()` receives an inference callback. The original recordings are shipped so the demo can be inspected offline.
