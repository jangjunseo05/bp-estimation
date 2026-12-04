# Non-invasive Blood Pressure Estimation via Multi-modal Signal Synchronization

[한국어](README.md)

## 📌 Project Overview
A pipeline that estimates systolic (SBP) and diastolic (DBP) blood pressure from ECG · PPG signals in the VitalDB dataset.
- **Data**: ECG and PPG were cut into 60-second windows (100 Hz, 6,000 samples), and only windows whose beat-interval correlation between the two signals was 0.9 or higher were kept, giving 3,308 segments from 885 patients.
- **Features**: ECG and PPG peaks were detected with HeartPy to build a **PAT (Pulse Arrival Time)** sequence, the per-beat time difference between the two signals.
- **Model**: A **Time Series Transformer (TST)** encoder reads the PAT sequence, and **MiniRocket** features from the raw ECG · PPG signals are concatenated for regression.

## 🛠️ Key Decisions
* **Hybrid architecture (TST + MiniRocket)**: TST looks at how PAT changes from beat to beat, and MiniRocket looks at the shape of the raw waveforms. MiniRocket uses fixed filters with no trainable parameters, so it adds stable features even with a small dataset.
* **ECG · PPG input only**: The blood pressure labels (SBP/DBP) are derived from the arterial blood pressure (ABP) waveform, so only the ECG · PPG channels are fed to MiniRocket.
* **Patient (case)-level split**: train/val/test = 6:2:2, so that signals from the same patient never appear in both training and test.

## 📊 Results
Averages over five case-level 6:2:2 splits on 899 cases · 2,132 segments, obtained by downloading VitalDB again and applying the same segment selection rule (Huber loss).

| Input | SBP MAE (mmHg) | DBP MAE (mmHg) |
|---|---|---|
| ECG · PPG (PAT + MiniRocket) | 16.5 | 9.0 |
| Predicting the mean (baseline) | 20.2 | 10.4 |

The error is lower than the mean-prediction baseline, but not yet at a level suitable for practical use.

> The code in this repository is a later version that was being extended to predict the full arterial pressure waveform and was then paused, so it does not output the SBP/DBP results above as is.
