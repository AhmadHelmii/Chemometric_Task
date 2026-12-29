# NIR Calibration Transfer Across NeoSpectra Scanners (Task 2)

**ITI × Si-Ware Systems Physical AI Fellowship — Phase 1 (Chemometrics Assessment)**  
**Author:** Ahmad Muhammad Helmy

An end-to-end, leakage-free chemometrics pipeline for **Near-Infrared (NIR) calibration transfer** across 7 NeoSpectra scanners (`3921.6 – 7407.3 cm⁻¹`, 257 aligned wavenumber channels), predicting **TLC/SUM (%)** and **Starch/SUM (%)** with automated out-of-domain governance (`ReviewFlagger`) and strict holdout deployment on an unseen production scanner.

> **Full Project Folder (Google Drive):** [Open Complete Project Folder on Google Drive](https://drive.google.com/drive/folders/1Cv7jrNYdhx33aUbsL8qCVSp5Q86bgHo3?usp=drive_link)  
> **Viewing the Interactive Report:** GitHub displays raw source code for `.html` files. To view the interactive charts and What-If Standards Sandbox, **download `report.html` locally (from this repository or the Google Drive folder) and open it in any web browser** (100% self-contained offline file with embedded Plotly.js — no internet connection required).

---

## Executive Decision & Deployment Policy

**Approved Policy:** Deploy **`SNV + PLS`** (frozen source models: `n = 6` components for `TLC/SUM`, `n = 2` for `Starch/SUM`) with **Paired Bias Adjustment** estimated from **6 global Kennard-Stone (KS) source standards** (`[3, 11, 14, 16, 23, 26]`).

Both targets **PASS** the deployment gate (`Scanner 41 Corrected RMSEP / Scanner 3 Reference RMSEP ≤ 1.2×`):

| Target | Scanner 3 (Source Ref) | Scanner 41 Uncorrected | Scanner 41 Corrected (6 KS) | RMSEP Δ | Bias (MSE) Shift | S41 / S3 Gate (≤ 1.2×) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TLC/SUM (%)** | 5.372 | 6.387 | **5.155** | **−19.3%** | −3.179 → **+0.307** (90% removed) | **0.960×** | **PASS** |
| **Starch/SUM (%)** | 4.642 | 4.929 | **4.989** | +1.2% | −0.889 → **+0.228** (centered) | **1.075×** | **PASS** |

* **Bootstrap Confidence (`B = 10,000`):** `P(ΔRMSEP < 0) = 96.9%` for `TLC/SUM`, with strongly positive bias removal CI `[+3.08, +3.89]`.
* **Blind Deployment (`predictions.csv`):** 42 blind predictions (`6 blind cups × 7 scanners`) — **27 clean (`review = 0`)** and **15 flagged (`review = 1`)** for operator review.
* **Verification:** **5 / 5** automated `pytest` invariants passed (zero-leakage checks, deterministic seed `42`, schema compliance, finite outputs).

---

## Experimental Governance & Scanner Roles (Strict `5 + 1 + 1` Split)

To mirror real-world fleet deployment and eliminate optimistic bias, all 7 scanners and 30 physical samples (`3 repeat scans` per cup) were strictly partitioned in **Step 1**:

* **Source Calibration Fleet (5 units — Scanners `3, 4, 11, 22, 52`):** 24 labeled physical samples averaged across repeats (`120 source rows`). Scanner `3` serves as the source benchmark for the `≤ 1.2×` gate.
* **Transfer Validation Unit (1 unit — Scanner `41`):** Strictly excluded from source training; used solely to validate paired bias transfer inside 6-fold grouped cross-validation.
* **Final Deployment Holdout (1 unit — Scanner `74`):** Strictly untouched until Step 5 model freeze (**zero hyperparameter or threshold tuning**). Only the 6 global KS standards were used to compute its transfer bias (`+4.898 TLC / +1.161 Starch`); the other 18 labeled Scanner `74` cups were ignored.
* **Blind Quarantine:** The 6 blind samples (`[2, 4, 13, 18, 21, 27]`) were isolated in Step 1 before any averaging, SNV scaling, PCA, Kennard-Stone selection, or PLS fitting (**0% leakage**).

---

## Pipeline Summary (Steps 1 – 5)

1. **Step 1 — Data Audit & Grid Alignment:** Verified `0 NaNs`, stripped trailing blank CSV columns, aligned a `0.061 cm⁻¹` wavenumber shift via linear interpolation onto 257 common channels (`3921.57 – 7407.35 cm⁻¹`), and applied row-wise **Standard Normal Variate (SNV)** to collapse inter-scanner baseline and scatter offsets.
2. **Step 2 — 6-Fold Grouped CV & Data Leakage Proof:** Grouped folds strictly by `sample_id` (`0/24` cup overlap). Demonstrated that random scan-level splitting (`n = 360`) leaks `21.83 / 24` cups across train/validation and artificially deflates RMSEP by `24–31%`. On source 6-fold grouped CV, `SNV + PLS` reduced `Starch/SUM` RMSEP by **23.0%** (`6.553 → 5.047`) and `TLC/SUM` RMSEP by **4.0%** (`6.072 → 5.829`).
3. **Step 3 — Calibration Transfer (Scanner 41):** Inside every outer fold, 6 Kennard-Stone standards were selected from the 20 training cups using source SNV spectra alone, estimating `bias = mean(pred_target − pred_source)` to correct held-out Scanner `41` predictions.
4. **Step 4 — Error Analysis, ReviewFlagger & SFM Assessment:**
   * **Failure Case X-Ray:** Largest residuals (`Sample 29` TLC/SUM `−11.00`; `Sample 22` max Starch/SUM `43.18%` upper-edge extrapolation `−12.66`) occur identically across all 5 source scanners — proving they are sample-driven, not transfer failures.
   * **Label-Free `ReviewFlagger` (99th Percentile, Source-Only):** Flags `review = 1` if `repeat_spread > 1.373`, `Hotelling T² > 15.53`, `PCA Q-residual > 10.253`, or prediction falls outside `[0%, 100%]`. **100%** of flagged Scanner `41` samples (`4/24 = 16.7%`) were retained in all reported metrics.
   * **Spectral Foundation Model (SFM) Verdict:** Not justified on `n = 24` independent cups (high overfitting risk to scanner/batch signatures). Justified only with optical grid compatibility, substantially larger independent `n` with proven nonlinear residuals, and a head-to-head grouped CV victory over `SNV + PLS`.
5. **Step 5 — Frozen Production Bundle & Blind Inference:** Refitted frozen source models on all 120 rows, applied global 6-KS biases (`S41: −3.869 / −0.805`; `S74: +4.898 / +1.161`), and generated 42 blind predictions. All 6 Scanner `74` blind rows triggered `review = 1` (elevated raw reflectance mean `72.2%`, max `126.2%`, pushing PCA Q-residual to `11.49 – 30.46`), while bias-corrected predictions align tightly with the rest of the fleet.

---

## Deliverables & Repository Structure

```text
.
├── README.md                  # Project overview, results, and reproduction instructions
├── requirements.txt           # Python dependencies
├── predictions.csv            # Final 42 blind predictions (exact required schema)
├── report.html                # Offline interactive technical review report (Plotly.js embedded)
├── src/                       # Modular Python pipeline (audit, CV, transfer, flagger, inference)
└── tests/                     # Automated pytest suite (5/5 leakage, schema & parity checks)
