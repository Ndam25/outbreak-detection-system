"""
Synthetic GI Disease Surveillance Data Generator
Simulates weekly case counts for Crohn's, UC, C. difficile, and Norovirus
Author: Dr. Adama Ndir, MD
"""

import numpy as np
import pandas as pd


def generate_gi_surveillance_data(
        n_weeks: int = 260,
        start_date: str = '2019-01-07',
        seed: int = 42,
        inject_outbreaks: bool = True) -> pd.DataFrame:
    """
    Generate synthetic weekly GI disease surveillance data.

    Includes:
    - Seasonal variation (winter peak for Norovirus, spring for IBD flares)
    - Baseline trend (slight annual increase)
    - Injected outbreaks for testing detection algorithms

    Parameters
    ----------
    n_weeks          : number of weeks to simulate
    start_date       : start of surveillance period
    seed             : random seed for reproducibility
    inject_outbreaks : whether to add artificial outbreak events

    Returns
    -------
    DataFrame with weekly counts per disease
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_weeks, freq='W-MON')
    weeks = np.arange(n_weeks)

    # ── Seasonal components ──────────────────────────────────────────────
    winter_peak = np.sin(2 * np.pi * (weeks / 52) + np.pi) * 0.4 + 1.0
    spring_peak = np.sin(2 * np.pi * (weeks / 52) - np.pi / 2) * 0.3 + 1.0
    flat = np.ones(n_weeks)

    # ── Trend (slight upward) ────────────────────────────────────────────
    trend = 1 + 0.002 * weeks

    # ── Baseline rates (cases/week) ──────────────────────────────────────
    crohn_base = 8 * spring_peak * trend
    uc_base = 10 * spring_peak * trend
    cdiff_base = 15 * winter_peak * trend
    noro_base = 20 * winter_peak * trend

    # ── Generate counts ──────────────────────────────────────────────────
    crohn = rng.poisson(crohn_base).astype(float)
    uc = rng.poisson(uc_base).astype(float)
    cdiff = rng.poisson(cdiff_base).astype(float)
    noro = rng.poisson(noro_base).astype(float)

    # ── Inject outbreaks ─────────────────────────────────────────────────
    if inject_outbreaks:
        # C. diff outbreak: hospital cluster, weeks 80-88
        cdiff[80:89] += rng.poisson(25, 9)
        # Norovirus outbreak: community spread, weeks 130-136
        noro[130:137] += rng.poisson(40, 7)
        # UC flare cluster (environmental trigger): weeks 170-174
        uc[170:175] += rng.poisson(12, 5)

    df = pd.DataFrame({
        'date': dates,
        'week': weeks + 1,
        'crohns_disease': crohn.astype(int),
        'ulcerative_colitis': uc.astype(int),
        'c_difficile': cdiff.astype(int),
        'norovirus': noro.astype(int),
    })
    df['total_gi'] = df[['crohns_disease', 'ulcerative_colitis',
                          'c_difficile', 'norovirus']].sum(axis=1)
    df.set_index('date', inplace=True)

    return df


if __name__ == "__main__":
    df = generate_gi_surveillance_data()
    df.to_csv('data/raw/gi_surveillance_synthetic.csv')
    print(f"Generated {len(df)} weeks of surveillance data")
    print(df.describe().round(1))
