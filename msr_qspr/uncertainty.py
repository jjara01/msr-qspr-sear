"""Prediction intervals and error structure of the selected model from its verified outputs.

Post-processing only: these functions read the selected-model out-of-fold (OOF) predictions with
their applicability (AD) status, the recorded holdout predictions and the characterization tables.
Nothing is refitted or rescored. All errors are in log10(MSR), error = predicted - observed.

- Grouped split-conformal intervals: absolute OOF residuals pooled by scenario and AD status give
  the finite-sample conformal half-width. Coverage is checked by leave-one-group-out recalibration
  (a held-out chemical group never calibrates its own interval) and on the recorded holdout with
  widths calibrated on unseen-surfactant OOF only. The reported coverage is the empirical one.
- Study effect: method-of-moments between-publication share of the OOF error variance.
- Assay temperature: signed error by recorded temperature band and its Spearman correlation.
- Repeated active pairs and curated extremes: descriptive context, not a noise floor.
"""

import math

import numpy as np
import pandas as pd

CONFORMAL_LEVELS = (0.8, 0.9)
TEMPERATURE_BINS = (-np.inf, 22.99, 27.0, np.inf)
TEMPERATURE_LABELS = ('<23 °C', '23–27 °C', '>27 °C')


def _ad_class(status):
    return status.where(status.isin(['inside', 'outside']), 'incomplete')


def conformal_quantile(scores, level):
    """Finite-sample split-conformal quantile: the ceil((n + 1) * level)-th smallest score."""
    n = len(scores)
    rank = math.ceil((n + 1) * level)
    return float(np.sort(scores)[rank - 1]) if rank <= n else math.inf


def _with_absolute_error(frame):
    return frame.assign(ad=_ad_class(frame.ad_status),
                        abs_error=(frame.predicted_log10_MSR - frame.actual_log10_MSR).abs())


def conformal_intervals(status, holdout):
    """Half-widths per scenario and AD status, and their empirical coverage.

    status: selected-model OOF rows with Scenario, support_group, ad_status and predictions.
    holdout: recorded holdout predictions with ad_status. Returns (widths, coverage).
    """
    status = _with_absolute_error(status)
    widths, checks = [], []
    for scenario, frame in status.groupby('Scenario'):
        for ad, group in frame.groupby('ad'):
            for level in CONFORMAL_LEVELS:
                widths.append({'Scenario': scenario, 'ad_status': ad, 'level': level, 'n': len(group),
                               'half_width_log10': conformal_quantile(group.abs_error.to_numpy(), level)})
        for level in CONFORMAL_LEVELS:
            covered = total = 0
            width_sum = 0.0
            for group, held in frame.groupby('support_group'):
                calibration = frame[frame.support_group.ne(group)]
                for ad, rows in held.groupby('ad'):
                    q = conformal_quantile(calibration[calibration.ad.eq(ad)].abs_error.to_numpy(), level)
                    covered += int((rows.abs_error <= q).sum())
                    total += len(rows)
                    width_sum += q * len(rows)
            checks.append({'Scenario': scenario, 'population': 'leave-one-group-out OOF', 'level': level,
                           'n': total, 'coverage': covered / total, 'mean_half_width_log10': width_sum / total})
    widths = pd.DataFrame(widths)
    holdout = _with_absolute_error(holdout)
    reference = widths[widths.Scenario.eq('unseen_surfactant')]
    for level in CONFORMAL_LEVELS:
        q = holdout.ad.map(reference[reference.level.eq(level)].set_index('ad_status').half_width_log10)
        checks.append({'Scenario': 'holdout', 'population': 'reserved holdout, widths from unseen_surfactant',
                       'level': level, 'n': len(holdout), 'coverage': float((holdout.abs_error <= q).mean()),
                       'mean_half_width_log10': float(q.mean())})
    return widths, pd.DataFrame(checks)


def study_effect(oof):
    """Between-publication share of the selected-model OOF error variance, per scenario.

    Repetitions are averaged per observation first, so each observation counts once.
    """
    rows = []
    for scenario, frame in oof.groupby('Scenario'):
        per_observation = (frame.assign(e=frame.predicted_log10_MSR - frame.actual_log10_MSR)
                           .groupby(['observation_id', 'publication_group']).e.mean().reset_index())
        groups = per_observation.groupby('publication_group').e
        sizes, means, variances = groups.size(), groups.mean(), groups.var(ddof=1)
        multiple = sizes >= 2
        within = float(np.average(variances[multiple], weights=sizes[multiple] - 1))
        between = max(float(means.var(ddof=1) - within * np.mean(1 / sizes)), 0.0)
        rows.append({'Scenario': scenario, 'n_observations': len(per_observation), 'n_publications': len(sizes),
                     'within_publication_var': within, 'between_publication_var': between,
                     'study_share_of_error_var': between / (between + within),
                     'total_MSE': float((per_observation.e ** 2).mean())})
    return pd.DataFrame(rows)


def temperature_errors(status, temperatures):
    """Signed error by recorded assay temperature (°C), with the Spearman correlation.

    temperatures: Series of recorded temperature in °C indexed by observation_id (NaN if not
    reported as a single value).
    """
    from scipy.stats import spearmanr
    rows = []
    for scenario, frame in status.groupby('Scenario'):
        errors = (frame.assign(e=frame.predicted_log10_MSR - frame.actual_log10_MSR)
                  .groupby('observation_id').e.mean().reset_index())
        errors['T'] = errors.observation_id.map(temperatures)
        bands = pd.cut(errors['T'], list(TEMPERATURE_BINS), labels=list(TEMPERATURE_LABELS))
        bands = bands.cat.add_categories('not reported').fillna('not reported')
        for label, group in errors.groupby(bands, observed=True):
            rows.append({'Scenario': scenario, 'temperature': label, 'n': len(group),
                         'bias': group.e.mean(), 'RMSE': float(np.sqrt((group.e ** 2).mean()))})
        valid = errors.dropna(subset=['T'])
        rows.append({'Scenario': scenario, 'temperature': 'Spearman(T, error)', 'n': len(valid),
                     'bias': float(spearmanr(valid['T'], valid.e).statistic), 'RMSE': np.nan})
    return pd.DataFrame(rows)


def repeated_pair_spread(repeated_pairs):
    """Pooled SD of active pairs repeated through counterion variants; not a measurement noise floor."""
    pooled = float(np.sqrt(np.average(repeated_pairs['std'] ** 2, weights=repeated_pairs.n - 1)))
    table = repeated_pairs[['group', 'n', 'std', 'publications', 'surfactant_labels']].copy()
    table.insert(0, 'pooled_sd_log10', pooled)
    return table


def extreme_errors(extremes, status):
    """OOF errors of the observations flagged as extreme during curation, per scenario."""
    errors = (status.assign(error=status.predicted_log10_MSR - status.actual_log10_MSR)
              .pivot_table(index='observation_id', columns='Scenario', values='error', aggfunc='mean'))
    table = extremes.merge(errors, left_on='row_id', right_index=True, how='left')
    table['max_abs_error'] = table[list(errors.columns)].abs().max(axis=1)
    return table.sort_values('max_abs_error', ascending=False)
