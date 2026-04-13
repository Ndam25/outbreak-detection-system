"""
Full Outbreak Detection Analysis Pipeline
Generates all figures for the GI surveillance portfolio
Author: Dr. Adama Ndir, MD
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

from data_generator import generate_gi_surveillance_data
from cusum_detection import cusum_detection, farrington_threshold, bayesian_changepoint, ensemble_alert

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'figure.dpi': 150
})

COLORS = {
    'observed': '#2c7bb6',
    'expected': '#4daf4a',
    'threshold': '#d7191c',
    'alarm': '#ff7f00',
    'cusum': '#7b2d8b',
    'bayesian': '#1a9641'
}


def plot_surveillance_overview(df: pd.DataFrame) -> None:
    """Figure 1: Weekly GI disease counts overview"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle('GI Disease Surveillance — Weekly Case Counts (2019–2024)',
                 fontsize=14, fontweight='bold')

    diseases = ['crohns_disease', 'ulcerative_colitis', 'c_difficile', 'norovirus']
    titles = ["Crohn's Disease", "Ulcerative Colitis", "C. difficile", "Norovirus"]
    colors = ['#2c7bb6', '#4daf4a', '#d7191c', '#ff7f00']

    for ax, disease, title, color in zip(axes.flat, diseases, titles, colors):
        ax.fill_between(df.index, df[disease], alpha=0.4, color=color)
        ax.plot(df.index, df[disease], color=color, linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel('Cases/week')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../outputs/01_surveillance_overview.png', bbox_inches='tight')
    plt.close()
    print("✓ Figure 1: Surveillance overview")


def plot_cusum(df: pd.DataFrame) -> None:
    """Figure 2: CUSUM detection for C. difficile"""
    series = df['c_difficile']
    result = cusum_detection(series, k=0.5, h=4.0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.suptitle('CUSUM Outbreak Detection — C. difficile', fontsize=13, fontweight='bold')

    ax1.plot(result['date'], result['observed'], color=COLORS['observed'], label='Observed', linewidth=1)
    ax1.axhline(result['expected'].iloc[0], color=COLORS['expected'], linestyle='--', label=f"Expected ({result['expected'].iloc[0]:.1f}/week)")
    alarm_dates = result[result['alarm']]['date']
    for d in alarm_dates:
        ax1.axvline(d, color=COLORS['alarm'], alpha=0.3, linewidth=1)
    ax1.set_ylabel('Cases/week')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(result['date'], result['cusum_stat'], color=COLORS['cusum'], linewidth=1.2, label='CUSUM statistic')
    ax2.axhline(4.0, color=COLORS['threshold'], linestyle='--', linewidth=1.5, label='Threshold h=4')
    ax2.fill_between(result['date'], result['cusum_stat'],
                     where=result['alarm'], color=COLORS['alarm'], alpha=0.4, label='Alarm')
    ax2.set_ylabel('CUSUM S(t)')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../outputs/02_cusum_detection.png', bbox_inches='tight')
    plt.close()
    print("✓ Figure 2: CUSUM detection")


def plot_farrington(df: pd.DataFrame) -> None:
    """Figure 3: Farrington threshold — Norovirus"""
    series = df['norovirus']
    result = farrington_threshold(series)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_title("Farrington Algorithm — Norovirus Outbreak Detection", fontsize=13, fontweight='bold')

    ax.plot(result['date'], result['observed'], color=COLORS['observed'], label='Observed', linewidth=1)
    ax.plot(result['date'], result['expected'], color=COLORS['expected'], linestyle='--', label='Expected (Farrington)', linewidth=1.2)
    ax.plot(result['date'], result['threshold'], color=COLORS['threshold'], linestyle='-.', label='Alert threshold (95%)', linewidth=1.5)

    alarm_mask = result['alarm'].fillna(False)
    ax.fill_between(result['date'], result['observed'],
                    where=alarm_mask, color=COLORS['alarm'], alpha=0.5, label='Alarm')

    ax.set_ylabel('Cases/week')
    ax.set_xlabel('Date')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../outputs/03_farrington_threshold.png', bbox_inches='tight')
    plt.close()
    print("✓ Figure 3: Farrington threshold")


def plot_bayesian(df: pd.DataFrame) -> None:
    """Figure 4: Bayesian posterior probability — UC flares"""
    series = df['ulcerative_colitis']
    result = bayesian_changepoint(series, threshold_prob=0.80)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.suptitle('Bayesian Changepoint Detection — Ulcerative Colitis Flares', fontsize=13, fontweight='bold')

    ax1.plot(result['date'], result['observed'], color=COLORS['observed'], linewidth=1, label='Observed')
    ax1.plot(result['date'], result['posterior_mean'], color=COLORS['bayesian'], linewidth=1.2, label='Posterior mean rate')
    ax1.fill_between(result['date'],
                     result['posterior_mean'] - result['posterior_sd'],
                     result['posterior_mean'] + result['posterior_sd'],
                     alpha=0.2, color=COLORS['bayesian'], label='±1 SD')
    ax1.set_ylabel('Cases/week')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(result['date'], result['prob_outbreak'], color=COLORS['cusum'], linewidth=1.2)
    ax2.axhline(0.80, color=COLORS['threshold'], linestyle='--', linewidth=1.5, label='Alert threshold (0.80)')
    ax2.fill_between(result['date'], result['prob_outbreak'],
                     where=result['alarm'], color=COLORS['alarm'], alpha=0.4, label='Alarm')
    ax2.set_ylabel('P(outbreak)')
    ax2.set_ylim(0, 1)
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../outputs/04_bayesian_detection.png', bbox_inches='tight')
    plt.close()
    print("✓ Figure 4: Bayesian detection")


def plot_ensemble(df: pd.DataFrame) -> None:
    """Figure 5: Ensemble alert dashboard"""
    series = df['c_difficile']
    result = ensemble_alert(series, require_n_methods=2)

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_title('Ensemble Alert System — C. difficile (2-of-3 Methods)', fontsize=13, fontweight='bold')

    ax.bar(result['date'], result['observed'], color=COLORS['observed'], alpha=0.6, label='Observed', width=5)

    for _, row in result[result['ensemble_alert']].iterrows():
        ax.axvspan(row['date'] - pd.Timedelta(days=3),
                   row['date'] + pd.Timedelta(days=3),
                   color=COLORS['alarm'], alpha=0.4)

    alarm_patch = mpatches.Patch(color=COLORS['alarm'], alpha=0.4, label='Ensemble Alert (≥2 methods)')
    obs_patch = mpatches.Patch(color=COLORS['observed'], alpha=0.6, label='Observed counts')
    ax.legend(handles=[obs_patch, alarm_patch])
    ax.set_ylabel('Cases/week')
    ax.set_xlabel('Date')
    ax.grid(True, alpha=0.3, axis='y')

    n_alerts = result['ensemble_alert'].sum()
    ax.set_title(f'Ensemble Alert System — C. difficile | {n_alerts} alerts raised (2-of-3 consensus)',
                 fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig('../outputs/05_ensemble_alert.png', bbox_inches='tight')
    plt.close()
    print("✓ Figure 5: Ensemble alert dashboard")


def print_summary(df: pd.DataFrame) -> None:
    """Print detection performance summary"""
    print("\n" + "="*60)
    print("OUTBREAK DETECTION SUMMARY")
    print("="*60)

    for disease in ['c_difficile', 'norovirus', 'ulcerative_colitis']:
        series = df[disease]
        result = ensemble_alert(series)
        n_alerts = result['ensemble_alert'].sum()
        print(f"\n{disease.replace('_', ' ').title()}")
        print(f"  Weeks monitored : {len(series)}")
        print(f"  Ensemble alerts : {n_alerts}")
        print(f"  Alert rate      : {n_alerts/len(series)*100:.1f}%")


if __name__ == "__main__":
    import os
    os.makedirs('../outputs', exist_ok=True)

    print("Generating surveillance data...")
    df = generate_gi_surveillance_data(n_weeks=260, inject_outbreaks=True)
    df.to_csv('../data/raw/gi_surveillance_synthetic.csv')

    print("\nGenerating figures...")
    plot_surveillance_overview(df)
    plot_cusum(df)
    plot_farrington(df)
    plot_bayesian(df)
    plot_ensemble(df)

    print_summary(df)
    print("\n✅ All figures saved to outputs/")
