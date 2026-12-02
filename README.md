# The Age Estimate

**Same face. Different pixels. Different estimate.**  
One synthetic adult portrait, 45 recorded model outputs, three ways to change the input.

**Live lab:** choose a photo, video, or camera and estimate apparent age in your browser. Adults only; use media you have permission to use. No media upload, recording, or paid API. The live lab uses a different age model than the recorded study. [Model details and licenses](LIVE-MODELS.md).

[**▶ Try live estimation**](https://shawn7702.github.io/age-estimation-lab/live.html) · [Replay the recorded study](https://shawn7702.github.io/age-estimation-lab/) · [Download the measurements](measurements.csv) · [See the experiment code](study.py)

[![Animated preview showing the portrait and measured age estimate changing across exposure, blur and resolution sweeps](estimate-preview.gif)](https://shawn7702.github.io/age-estimation-lab/)

## What changed?

![Three charts on the same age axis: exposure 29.3–35.1 years, Gaussian blur 31.1–34.6 years, resolution 29.7–34.7 years](estimate-comparison.png)

**Exposure produced the widest swing in this capture: 5.9 years.** The same portrait returned 35.1 at +0.50 EV and 29.3 at +1.50 EV. Those are recorded model estimates, not changes in the subject's age.

In the [recorded study](https://shawn7702.github.io/age-estimation-lab/), switch between the three treatments, drag the slider or play a sweep. The portrait, detection box and chart update together. Nothing is uploaded; the browser replays recorded measurements.

<details>
<summary>Method, limitations and offline use</summary>

- **Method:** each of 15 settings per treatment was applied independently to the same synthetic 640 × 640 portrait. YuNet detected the face on each input; MiVOLO v2 estimated age from the face crop with a blank body input. All 45 samples returned a detection.
- **Reading the chart:** the lab's dashed line is a trailing median of up to 15 detected readings within the same sweep, not a confidence interval. The detector rectangle is not an explanation of the model's reasoning.
- **Limits:** this is a sensitivity study on a single synthetic face with no chronological age. It does not establish accuracy, fairness, eligibility or identity.
- **Offline:** download the repository and open `index.html`. To reproduce the inference rather than replay it, `study.py` requires a separately installed inference pipeline plus OpenCV and NumPy.

</details>
