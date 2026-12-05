# Multicollinearity, Conditioning and Regularisation in Hourly Building-Energy Forecasting

**Course:** Mathematical and Statistical Foundations for Data Science & Computational Intelligence (Fall 2026)  
**Track:** (1) PCA / SVD · (2) Regression & Regularisation  
**Authors:** M. Kalim Khan Abbasi (`26i-8013`) & M. Fasseh (`26i-8025`)  
**Environment:** Python `3.13.18` · `numpy 2.4.6` · `pandas 2.2.3` · `scipy 1.16.3` · `scikit-learn 1.6.1` · `matplotlib 3.10.0`

---

## Research Question & Scope

In hourly energy load forecasting across **40 building meters in Shanghai** (20 office buildings × meters `Q` and `W`, 2015–2017) combined with 3 years of hourly weather observations, *when* do correlated weather-history features destabilize Ordinary Least Squares (OLS), and how much do **Ridge ($L_2$)**, **PCA-Regression (Truncated SVD / PCR)**, and **Lasso ($L_1$)** repair it?

- **(a) Diagnosis:** Track singular values, condition number $\kappa(X)$, and Variance Inflation Factors (VIFs) across nested feature sets (`S1 ⊂ S2 ⊂ S3`).
- **(b) Cure:** Compare OLS, Ridge, PCR, and Lasso implemented directly from a shared thin SVD ($X = U\Sigma V^\top$) and evaluated chronologically (Train: `2015`, Validation: `2016`, Test: `2017`).
- **(c) Data Size & Stability:** Test learning curves from `7` days to `~358` days and measure coefficient stability via 200 day-block bootstrap replicates.

---

## Summary of Key Findings

| Mathematical Diagnosis / Experiment | Observed Result | Verdict |
|---|---|---|
| **Collinearity Growth (`S1` → `S2`)** | $\kappa(X)$ rises from `33.6` (`S1`) to `274.4` (`S2`), $\kappa(X^\top X)$ from `1.1e+03` to `7.5e+04`; `VIF(Temp)` rises from `130` to `478.5` (`Temp_rm6` = `3,899.0`) | **H1a Supported** |
| **Coefficient Stability (Bootstrap)** | Day-block bootstrap SD of `Temp` coefficient is **5–16× smaller** with Ridge (`Ridge/OLS` `0.06–0.20`) and **6–27× smaller** with PCR (`PCR/OLS` `0.04–0.17`); i.i.d. variance formula underestimates true SD by `1.6–3.3×` | **H1b Supported** |
| **Short-Window Learning Curves** | At `60` training days, Ridge/PCR/Lasso reduce OLS test RMSE by **29%–35%** (`S2`) and **59%–71%** (`S3`); at `7` days (`168` rows), OLS is rank-deficient (`rank 31 of 33`) and blows up (`CV-RMSE = 3.6e+09`) | **H2a Supported** |
| **Convergence at `240` Days** | Regularization advantage disappears by `240` training days as mean test leverage $z_0^\top(X^\top X)^+ z_0$ shrinks | **H2b Supported** |
| **Full-Year Forecasting (`~8,600` hrs)** | All four estimators achieve virtually identical test RMSE (median ratio vs. OLS `0.9990–1.0001`, within `0.1%`), matching theoretical excess risk $\approx p/n \approx 0.4\%$ | **H3 Supported** |
| **SVD Implementation Verification** | Custom SVD solvers match `scikit-learn` predictions within `8.53e-13` (OLS/PCR) and `2.93e-12` (Ridge); Ridge conditioning formula $\kappa(X^\top X + \alpha I) = (\sigma_1^2+\alpha)/(\sigma_p^2+\alpha)$ verified numerically | **Verified** |

---

## Visualizations

| Data Cleaning (Sensor Spikes vs. Cleaned Series) | Singular Values & VIF Diagnostics (`S1`, `S2`, `S3`) |
|---|---|
| ![Data Cleaning](figures/01_data_cleaning_spikes.png) | ![Singular Values & VIF](figures/02_svd_and_vif_diagnostics.png) |

| Spectral Filter Factors (OLS vs. Ridge vs. PCR) | Experiment 1: Full-Year Forecast Accuracy (`2017` Test) |
|---|---|
| ![Spectral Filters](figures/03_spectral_filter_factors.png) | ![Experiment 1](figures/04_experiment1_full_year_rmse.png) |

| Experiment 2: Learning Curves & Mean Test Leverage | Experiment 3: Bootstrap Coefficient Stability (`Temp`) |
|---|---|
| ![Experiment 2](figures/05_experiment2_learning_curves.png) | ![Experiment 3](figures/06_experiment3_bootstrap_stability.png) |

---

## Repository Structure

```text
building-energy-conditioning-regularisation/
├── Mathprojectfinal_v2.ipynb             # Full reproducible notebook (40 cells, all outputs & plots)
├── data/
│   └── mathdataset/
│       ├── ref_building_info.csv         # Metadata for 20 Shanghai office buildings
│       ├── ref_building_records.csv      # 1.05M hourly meter records (Q & W, 2015–2017)
│       ├── shanghai_weather_2015.csv     # Hourly weather (2015)
│       ├── shanghai_weather_2016.csv     # Hourly weather (2016)
│       ├── shanghai_weather_2017.csv     # Hourly weather (2017)
│       └── test_building_records.csv     # Held-out building records
├── figures/
│   ├── 01_data_cleaning_spikes.png
│   ├── 02_svd_and_vif_diagnostics.png
│   ├── 03_spectral_filter_factors.png
│   ├── 04_experiment1_full_year_rmse.png
│   ├── 05_experiment2_learning_curves.png
│   └── 06_experiment3_bootstrap_stability.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## How to Run Locally

```bash
git clone https://github.com/Kalimabbasi/building-energy-conditioning-regularisation.git
cd building-energy-conditioning-regularisation
pip install -r requirements.txt
jupyter notebook Mathprojectfinal_v2.ipynb
```

`find_data_dir()` inside `Mathprojectfinal_v2.ipynb` automatically detects `data/mathdataset/` when launched from the repository root.
