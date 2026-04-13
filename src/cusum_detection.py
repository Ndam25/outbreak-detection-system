"""
CUSUM and Farrington-Based Outbreak Detection for GI Disease Surveillance
Author: Dr. Adama Ndir, MD | Clinical Trial Biostatistician
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import poisson, norm
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. CUSUM (Cumulative Sum) Detection
# ─────────────────────────────────────────────

def cusum_detection(counts: pd.Series,
                    baseline_mean: float = None,
                    k: float = 0.5,
                    h: float = 4.0) -> pd.DataFrame:
    """
    One-sided upper CUSUM for outbreak detection.

    Parameters
    ----------
    counts       : observed case counts (weekly/daily)
    baseline_mean: expected rate; if None, estimated from first 52 weeks
    k            : allowance (slack) parameter — half the detectable shift
    h            : decision threshold (alarm when S_t > h)

    Returns
    -------
    DataFrame with CUSUM statistic, alarm flag, and expected counts
    """
    if baseline_mean is None:
        baseline_mean = counts.iloc[:52].mean()

    n = len(counts)
    S = np.zeros(n)
    alarm = np.zeros(n, dtype=bool)

    for t in range(1, n):
        S[t] = max(0, S[t-1] + counts.iloc[t] - baseline_mean - k)
        alarm[t] = S[t] > h

    return pd.DataFrame({
        'date': counts.index,
        'observed': counts.values,
        'expected': baseline_mean,
        'cusum_stat': S,
        'alarm': alarm
    })


# ─────────────────────────────────────────────
# 2. Farrington Algorithm
# ─────────────────────────────────────────────

def farrington_threshold(counts: pd.Series,
                         window_years: int = 5,
                         alpha: float = 0.05) -> pd.DataFrame:
    """
    Farrington (1996) algorithm — used by WHO and ECDC for routine surveillance.

    Fits a quasi-Poisson regression using historical same-period data
    from prior years to generate an upper prediction bound.

    Parameters
    ----------
    counts       : weekly case counts indexed by date
    window_years : number of prior years to use as baseline
    alpha        : significance level for upper bound

    Returns
    -------
    DataFrame with observed, expected, upper threshold, and alarm flag
    """
    counts = counts.copy()
    counts.index = pd.to_datetime(counts.index)
    counts.name = 'observed'
    df = counts.reset_index()
    df.columns = ['date', 'observed']
    df['week'] = df['date'].dt.isocalendar().week.astype(int)
    df['year'] = df['date'].dt.year

    thresholds = []
    for i, row in df.iterrows():
        w = row['week']
        y = row['year']
        # Use ±2 week window from same week in prior years
        hist = df[
            (df['year'] < y) &
            (df['year'] >= y - window_years) &
            (df['week'].between(w - 2, w + 2))
        ]['observed']

        if len(hist) < 3:
            thresholds.append({'expected': np.nan, 'threshold': np.nan, 'alarm': False})
            continue

        mu = hist.mean()
        # Quasi-Poisson overdispersion
        phi = max(1.0, hist.var() / mu) if mu > 0 else 1.0
        se = np.sqrt(phi * mu / len(hist))
        threshold = mu + norm.ppf(1 - alpha) * se * np.sqrt(len(hist))
        thresholds.append({
            'expected': round(mu, 2),
            'threshold': round(threshold, 2),
            'alarm': row['observed'] > threshold
        })

    thresh_df = pd.DataFrame(thresholds)
    result = pd.concat([df.reset_index(drop=True), thresh_df], axis=1)
    return result


# ─────────────────────────────────────────────
# 3. Bayesian Changepoint Detection
# ─────────────────────────────────────────────

def bayesian_changepoint(counts: pd.Series,
                         prior_lambda: float = None,
                         threshold_prob: float = 0.80) -> pd.DataFrame:
    """
    Bayesian online changepoint detection using Poisson-Gamma model.

    At each time point, computes the posterior probability that
    the current rate exceeds the baseline by >50% (outbreak signal).

    Parameters
    ----------
    counts          : observed case counts
    prior_lambda    : prior expected rate; if None, uses first-year mean
    threshold_prob  : posterior probability threshold to trigger alarm

    Returns
    -------
    DataFrame with posterior rate estimates and alarm flags
    """
    if prior_lambda is None:
        prior_lambda = counts.iloc[:52].mean()

    # Gamma prior: mean = alpha/beta = prior_lambda
    alpha0 = 10.0
    beta0 = alpha0 / prior_lambda if prior_lambda > 0 else 1.0

    results = []
    alpha_t = alpha0
    beta_t = beta0

    for t, y in enumerate(counts):
        # Posterior update
        alpha_t += y
        beta_t += 1

        posterior_mean = alpha_t / beta_t
        posterior_var = alpha_t / (beta_t ** 2)
        posterior_sd = np.sqrt(posterior_var)

        # P(lambda_t > 1.5 * prior_lambda) — outbreak signal
        outbreak_threshold = 1.5 * prior_lambda
        # Approximate via normal
        z = (outbreak_threshold - posterior_mean) / posterior_sd if posterior_sd > 0 else np.inf
        prob_outbreak = 1 - norm.cdf(z)

        results.append({
            'date': counts.index[t],
            'observed': y,
            'posterior_mean': round(posterior_mean, 3),
            'posterior_sd': round(posterior_sd, 3),
            'prob_outbreak': round(prob_outbreak, 4),
            'alarm': prob_outbreak > threshold_prob
        })

    return pd.DataFrame(results)


# ─────────────────────────────────────────────
# 4. Ensemble Alert System
# ─────────────────────────────────────────────

def ensemble_alert(counts: pd.Series,
                   require_n_methods: int = 2) -> pd.DataFrame:
    """
    Combines CUSUM, Farrington, and Bayesian signals.
    Raises an alert only when ≥ N methods agree (reduces false positives).

    Parameters
    ----------
    counts            : weekly case counts
    require_n_methods : minimum number of methods that must agree

    Returns
    -------
    DataFrame with individual method signals and ensemble alert
    """
    cusum = cusum_detection(counts)
    farrington = farrington_threshold(counts)
    bayesian = bayesian_changepoint(counts)

    n = min(len(cusum), len(farrington), len(bayesian))

    ensemble = pd.DataFrame({
        'date': counts.index[:n],
        'observed': counts.values[:n],
        'cusum_alarm': cusum['alarm'].values[:n],
        'farrington_alarm': farrington['alarm'].values[:n],
        'bayesian_alarm': bayesian['alarm'].values[:n],
    })

    ensemble['n_alarms'] = (
        ensemble['cusum_alarm'].astype(int) +
        ensemble['farrington_alarm'].astype(int) +
        ensemble['bayesian_alarm'].astype(int)
    )
    ensemble['ensemble_alert'] = ensemble['n_alarms'] >= require_n_methods

    return ensemble


if __name__ == "__main__":
    # Demo: simulate 3 years of weekly GI case counts with an outbreak at week 100
    rng = np.random.default_rng(42)
    n_weeks = 156
    baseline = 12  # expected cases/week

    counts_arr = rng.poisson(baseline, n_weeks).astype(float)
    # Inject outbreak: weeks 100-108
    counts_arr[100:109] += rng.poisson(18, 9)

    dates = pd.date_range('2022-01-03', periods=n_weeks, freq='W-MON')
    counts = pd.Series(counts_arr, index=dates, name='gi_cases')

    result = ensemble_alert(counts, require_n_methods=2)
    alerts = result[result['ensemble_alert']]
    print(f"Ensemble alerts detected at {len(alerts)} weeks:")
    print(alerts[['date', 'observed', 'n_alarms']].to_string())
