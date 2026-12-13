# Rough Volatility Models

*A statistical investigation into Hurst exponent estimation, robustness, and structural changes in financial volatility.*

Author: Shyam Banerjee

Repository structure

```bash
Rough-Volatility-Models/
│
├── notebooks/
│   ├── 01_hurst_estimation.ipynb
│   ├── 02_monte_carlo_validation.ipynb
│   ├── 03_robustness_analysis.ipynb
│   ├── 04_changepoint_detection.ipynb
│   └── 05_empirical_market_study.ipynb
│
├── src/
│   ├── data.py
│   ├── volatility.py
│   ├── estimators.py
│   ├── simulations.py
│   └── changepoints.py
│
├── tests/
├── figures/
├── outputs/
├── README.md
├── REPORT.md
└── requirements.txt
```


## Overview

This repository develops a computational and statistical framework for studying the roughness of financial volatility, motivated by the seminal paper *Volatility is Rough* by Gatheral, Jaisson and Rosenbaum (2018).

Empirical studies suggest that log-volatility exhibits scaling behaviour resembling fractional Brownian motion with a Hurst exponent significantly below 0.5. This observation motivates the development of rough volatility models as an alternative to classical stochastic volatility models.

The project begins with the implementation and validation of the moment-based Hurst exponent estimator and subsequently investigates two principal extensions:

- Robustness of Hurst exponent estimation under varying statistical and observational conditions.
- Changepoint detection in the Hurst exponent of financial volatility.

## Research Objectives

- Develop a generalizable framework for estimating the Hurst exponent from historical financial market data.
- Replicate the empirical scaling methodology proposed by Gatheral et al. (2018).
- Validate the estimation procedure through simulations of fractional Brownian motion.
- Investigate the finite-sample properties and robustness of the estimator.
- Examine the effects of measurement error, sampling frequency, volatility proxies and estimation hyperparameters.
- Investigate whether the roughness parameter remains constant over time.
- Develop and evaluate statistical methodologies for detecting structural changes in the Hurst exponent.
- Distinguish genuine changes in volatility roughness from changes induced by observational noise or volatility magnitude.

## Methodological Framework

The foundational estimation procedure relies on the empirical scaling properties of the moments of log-volatility increments.

The relationship between moment order, temporal lag and the corresponding scaling exponent provides a basis for estimating the Hurst parameter through log-log regression.

The computational pipeline consists of:

1. Historical financial data acquisition.
2. Logarithmic return computation.
3. Volatility estimation.
4. Empirical structure function computation.
5. Scaling exponent estimation.
6. Hurst exponent estimation.
7. Statistical validation and diagnostic analysis.

## Research Extensions

### I. Robustness of Hurst Exponent Estimation

This component investigates the sensitivity and reliability of the estimated Hurst exponent under:

- Finite sample sizes.
- Different moment orders and temporal lag ranges.
- Alternative volatility proxies.
- Measurement error and observational noise.
- Outliers and missing observations.
- Alternative estimation methodologies.

Monte Carlo simulations will be employed to evaluate estimator bias, variance, mean squared error and confidence interval coverage.

### II. Changepoint Detection

This component investigates the hypothesis that the roughness of financial volatility may vary over time.

The proposed analysis includes:

- Rolling-window Hurst exponent estimation.
- Statistical tests for structural changes in roughness.
- Estimation of changepoint locations.
- Regime-specific Hurst exponent estimation.
- Simulation-based evaluation of detection accuracy.
- Robustness of changepoint detection under measurement uncertainty.

## Repository Structure

| Notebook | Description |
|---|---|
| `01_hurst_estimation.ipynb` | Mathematical foundations and empirical Hurst exponent estimation |
| `02_monte_carlo_validation.ipynb` | Validation using simulated stochastic processes |
| `03_robustness_analysis.ipynb` | Sensitivity analysis and finite-sample properties |
| `04_changepoint_detection.ipynb` | Statistical detection of structural changes in roughness |
| `05_empirical_market_study.ipynb` | Comparative analysis across financial markets |

Additional Python modules, research reports, figures and documentation will be incorporated as the project progresses.

## Computational Tools

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- yfinance
- Jupyter Notebook

Additional statistical and computational libraries may be introduced as required.

## References

1. Gatheral, J., Jaisson, T., & Rosenbaum, M. (2018). Volatility is rough. *Quantitative Finance*, 18(6), 933–949. [arXiv](https://arxiv.org/abs/1410.3394)

2. Cont, R., & Das, P. (2024). Rough volatility: Fact or artefact? *Sankhyā B*.

## Project Status

**Under active development.**

This repository is an ongoing research project, under the supervision of Prof. Diganta Mukherjee, ISI Kolkata. The methodologies, experimental results and conclusions will be documented progressively as the investigation develops.