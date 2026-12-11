# Rat Utopia

Non-contact monitoring of lab rats: a camera rig, a heart-rate sensor, and PyTorch models that read a rat's breathing from video.

This is the code behind our IEEE GEM 2025 paper:

**Generative AI Digital Twin of Rats: Predicting Drug Efficacy Using Non-invasive Vital Signs and Skeleton Analysis**
2025 IEEE Gaming, Entertainment, and Media Conference (GEM), Kaohsiung, Taiwan.
[IEEE Xplore](https://ieeexplore.ieee.org/document/11155319) · DOI [10.1109/GEM66882.2025.11155319](https://doi.org/10.1109/GEM66882.2025.11155319)

## How it works

1. **Record.** A 3D-printed dual-lens camera films the rat while a pressure-based heart-rate sensor on its tail streams a reference signal. Both are time-stamped in one recording app.
2. **Segment.** A U-Net predicts a mask of the rat in each frame, so later models see the rat and not the cage.
3. **Predict.** A 3D CNN turns the masked video, plus a frame-difference channel, into a breathing waveform. It is trained with an MSE loss plus a GAN adversarial loss, so the predicted waveform is not over-smoothed.

## Results (from the paper)

- **Breathing:** the predicted waveform lines up in phase with the reference signal.
- **Heart rate:** not reliable yet. The reference sensor signal is noisy and lags the camera, which makes the labels hard to trust. Cleaning and re-timing the reference signal is the next step.

## Folders

| Folder | What it holds |
|---|---|
| `rat-analysis` | First version: U-Net mask training, breathing model training, annotation-to-mask tool, heart-rate plots |
| `rat-analysis-v2` | Second version: the 3D CNN (`models/cnn_3d.py`) and its training script (`train/train_rat.py`) |
| `rat-heart-rate-sensor` | Arduino firmware for the heart-rate sensor (BM1390GLV pressure sensor) |
| `rat_heart_rate_sensor_new_sleep` | Updated firmware for the same sensor |
| `rat-server` | FastAPI back end for the recording system |
| `rat-web` | Vue 3 and TypeScript web app for recording, annotation and live charts |

## Stack

Python, PyTorch, FastAPI, Vue 3, TypeScript, Chart.js, Arduino (C++).
