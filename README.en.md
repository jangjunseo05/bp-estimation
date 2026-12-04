# Non-invasive Blood Pressure Estimation via Multi-modal Signal Synchronization

Further details regarding this project are available in the attached Presentation file!

> **Correction (2026-12-04)**: The MAE figures under "Key Research Points & Decisions" below were obtained with the arterial blood pressure (ABP) signal, which the labels are derived from, mixed into the model input. Please read "Re-verification" just below first.
>
> The figures below are from the final presentation. The current code is a version in which some post-presentation improvements (such as arterial blood pressure waveform generation) were partly applied and then paused, so it may differ from the portfolio and slides.
&nbsp;<br>

## 📌 Project Overview
Developed an end-to-end pipeline to estimate Systolic (SBP) and Diastolic (DBP) blood pressure using **Time Series Transformer (TST)** on the vitalDB dataset.



## 🔎 Re-verification (2026-12)
- **What was wrong**: Segments were stored as 3 channels `[ECG, PPG, ABP]` (`prep.py`), and the whole array was passed to MiniRocket (`global_transformer.transform(data)` in `data_loader.py`). The `transformer.pkl` in this repository is also fitted on 3 channels. Since the blood pressure labels (SBP/DBP) are derived from ABP, one third of the input features came from the answer signal.
- **How it was checked**: VitalDB was downloaded again and the same selection rule applied (899 cases · 2,132 segments). SBP/DBP models were trained with this repository's `transformer.pkl` and `model.py`, with and without the ABP channel. Averages over five case-level 6:2:2 splits:

| MiniRocket input | SBP MAE | DBP MAE |
|---|---|---|
| ECG · PPG · ABP (saved file as-is) | 5.6 | 4.0 |
| ECG · PPG only | 16.5 | 9.0 |
| Predicting the mean (baseline) | 20.2 | 10.4 |

- Values close to the presented figures (4.87 / 4.25) appear only when ABP is included; with ECG · PPG alone the model is only slightly better than predicting the mean.
- The peak-detector comparison, the MiniRocket gain, the N tuning and the Huber result below were all measured with ABP mixed in, so they cannot be used as evidence as they stand.
- The original data and cleaning criteria were not kept, so this is not a rerun on the same data. Labels were the max / min of ABP within each segment (segments with implausible values excluded), and the loss was Huber (δ=5).
- `data_loader.py` has since been fixed to pass only the ECG · PPG channels to MiniRocket. `transformer.pkl` is the 3-channel file saved at presentation time and is kept as a record.

## 🛠️ Key Research Points & Decisions (as presented)
* **Decision 1: Beat-level Feature Engineering**
  - Detected ECG and PPG peaks with **HeartPy** to extract **Pulse Arrival Time (PAT)** sequences. HeartPy was chosen over a Pan-Tompkins (PPG) · BioSPPy (ECG) combination because it gave a lower average MAE (5.51 vs 5.66).
* **Decision 2: Hybrid Architecture (TST + MiniRocket)**
  - Integrated **MiniRocket** as a feature extractor to capture local temporal patterns, which reduced **MAE from 13.67 to 5.51** compared to the baseline TST model.
* **Decision 3: Robustness against Outliers**
  - After tuning the peak-pairing tolerance to N=9 (average MAE 5.51 → 5.21), adopted **Huber Loss** to mitigate the impact of sensor noise and physiological outliers, achieving a final MAE of **4.87 (SBP) / 4.25 (DBP)**.

## 📊 Performance Visualization (as presented)
- **Prediction Error Distribution:** Errors are concentrated near zero (not validated against clinical standards).
  
<img width="453" height="350" alt="스크린샷 2026-01-06 055828" src="https://github.com/user-attachments/assets/9d6051b7-b709-4793-918e-36a600abbeb0" />
