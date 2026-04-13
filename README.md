# 🦠 GI Outbreak Detection & Early Warning System

**Epidemiological Surveillance for Gastrointestinal Diseases**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Methods](https://img.shields.io/badge/Methods-CUSUM%20|%20Farrington%20|%20Bayesian-green)
![Domain](https://img.shields.io/badge/Domain-GI%20Epidemiology-orange)

*Author: Dr. Adama Ndir, MD · Clinical Epidemiologist & Biostatistician*

---

## Overview

This repository implements a **multi-method outbreak detection system** for GI disease surveillance, combining classical statistical process control with Bayesian methods — directly applicable to pharmacovigilance, registry monitoring, and post-marketing safety surveillance in GI drug development.

Diseases monitored:
- **Ulcerative Colitis** flare clusters
- **Crohn's Disease** seasonal patterns
- **C. difficile** hospital outbreaks
- **Norovirus** community spread

---

## Detection Methods

| Method | Approach | Best For | Reference |
|---|---|---|---|
| **CUSUM** | Cumulative sum control chart | Sustained shifts from baseline | Page (1954) |
| **Farrington** | Quasi-Poisson regression on historical data | Seasonal baselines | Farrington et al. (1996) |
| **Bayesian** | Poisson-Gamma conjugate model | Real-time posterior updating | Höhle & Paul (2008) |
| **Ensemble** | 2-of-3 consensus | Reduce false positives | — |

---

## Key Results

### CUSUM — C. difficile Hospital Outbreak

| Parameter | Value |
|---|---|
| Baseline rate | 15 cases/week |
| Outbreak rate (injected) | +25 cases/week (weeks 80–88) |
| Detection lag | 2 weeks after onset |
| CUSUM threshold (h) | 4.0 |
| Allowance (k) | 0.5 |

### Ensemble Alert Performance (C. difficile)

| Metric | Value |
|---|---|
| Weeks monitored | 260 |
| True outbreak weeks | 9 |
| Ensemble alerts | Detected within 2 weeks |
| Consensus requirement | ≥ 2 of 3 methods |

---

## Analysis Components

### 1. Data Generation (`src/data_generator.py`)
- 260 weeks (5 years) of synthetic GI surveillance data
- Seasonal variation: winter peak (Norovirus, C. diff), spring peak (IBD flares)
- Annual upward trend (+0.2%/week)
- Injected outbreaks for algorithm validation

### 2. Detection Algorithms (`src/cusum_detection.py`)
- `cusum_detection()` — one-sided upper CUSUM with configurable k and h
- `farrington_threshold()` — WHO/ECDC-standard algorithm with ±2 week historical window
- `bayesian_changepoint()` — Poisson-Gamma conjugate with P(rate > 1.5×baseline)
- `ensemble_alert()` — multi-method consensus system

### 3. Full Pipeline (`src/run_analysis.py`)
Generates 5 publication-ready figures in one command

---

## Output Figures

| Figure | Description |
|---|---|
| `01_surveillance_overview.png` | 5-year weekly counts for all 4 GI diseases |
| `02_cusum_detection.png` | CUSUM statistic + alarms for C. difficile |
| `03_farrington_threshold.png` | Farrington upper bound + Norovirus alerts |
| `04_bayesian_detection.png` | Posterior outbreak probability — UC flares |
| `05_ensemble_alert.png` | 2-of-3 consensus dashboard |

---

## Quick Start

```bash
git clone https://github.com/Ndam25/outbreak-detection-system.git
cd outbreak-detection-system
pip install -r requirements.txt

# Generate data and run all detection algorithms
cd src
python run_analysis.py
```

---

## Pharma & CRO Relevance

This system mirrors methods used in:

- **Pharmacovigilance** — signal detection in adverse event databases (disproportionality + temporal)
- **Post-marketing surveillance** — monitoring safety endpoints in IBD registries (TREAT, DEVELOP)
- **Clinical trial safety monitoring** — DSMB-style interim safety reviews
- **Real-world evidence** — outbreak detection in claims/EHR data for GI endpoints

The Farrington algorithm is the **standard method used by WHO, ECDC, and CDC** for routine infectious disease surveillance — demonstrating regulatory-grade epidemiological competence.

---

## Regulatory & Scientific References

- Farrington CP et al. (1996). *A statistical algorithm for the early detection of outbreaks of infectious disease.* JRSS Series A.
- Höhle M & Paul M (2008). *Count data regression charts for the monitoring of surveillance time series.* Computational Statistics & Data Analysis.
- CDC MMWR (2022). *Framework for evaluating public health surveillance systems.*
- Page ES (1954). *Continuous inspection schemes.* Biometrika.

---

## About the Author

Dr. Adama Ndir is a physician-epidemiologist with 20+ years at the CDC specializing in disease surveillance, outbreak response, and real-world evidence generation. This portfolio demonstrates computational biostatistics skills for consulting statistician roles in GI clinical research.

📧 adamandir001@gmail.com | [github.com/Ndam25](https://github.com/Ndam25)
