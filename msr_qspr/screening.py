"""Preliminary surfactant screening for one contaminant, with reliability information.

For each candidate surfactant the table reports the predicted molar solubilization
ratio (MSR, mol contaminant per mol micellized surfactant) and the weight
solubilization ratio (WSR = MSR * MW_contaminant / MW_surfactant, g/g), with separate
rankings by MSR and by WSR. The inverse of WSR is reported as the mass of micellized
surfactant per mass of additional contaminant solubilized, under the assay
assumptions of the training measurements (above the CMC, equilibrium solubilization).
"""

import itertools
import math

import numpy as np
import pandas as pd

SCREENING_NOTICE = (
    'Predicted MSR is an equilibrium solubilization capacity estimated from literature '
    'measurements. It is not a prediction of aquifer remediation performance: sorption, '
    'phase behaviour, Krafft point, precipitation, toxicity, cost and site conditions are '
    'outside the model. Rankings support preliminary selection for experimental verification.')
SURFACTANT_COLUMNS = ('surfactant', 'smiles', 'cmc')
COLUMN_DEFINITIONS = {
    'rank_by_MSR': 'Rank by predicted MSR (1 = highest molar solubilization capacity).',
    'rank_by_WSR': 'Rank by predicted WSR (1 = highest mass solubilization capacity).',
    'predicted_log10_MSR': 'Predicted log10(MSR), MSR in mol contaminant per mol micellized surfactant.',
    'predicted_MSR_mol_per_mol': 'Predicted MSR, mol contaminant per mol micellized surfactant.',
    'predicted_WSR_g_per_g': 'Predicted WSR = MSR * MW_contaminant / MW_surfactant, g contaminant per g micellized surfactant.',
    'micellized_surfactant_g_per_g_additional_contaminant': (
        'Inverse WSR: mass of micellized surfactant per mass of additional contaminant solubilized, '
        'under the assay assumptions of the training measurements (above the CMC, equilibrium).'),
    'surfactant_molecular_weight_g_per_mol': 'Surfactant molecular weight used for WSR (supplied or from the structure).',
    'applicability_domain': 'Combined applicability status: inside, outside or incomplete.',
    'input_space_support': 'Chemical input-space support relative to the training structures.',
    'prediction_range': 'Whether the prediction lies within the training response range.',
    'local_reliability': 'Cross-fitted local-error status of the nearest training groups.',
    'abraham_descriptor_status': 'Provenance of the contaminant Abraham descriptors, when the model uses them.',
    'imputed_reference_properties': 'Reference inputs replaced by training medians.',
    'decision_support': 'Summary flag combining applicability and descriptor provenance.',
}


def molecular_weight(smiles):
    """Average molecular weight (g/mol) of the full represented structure."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f'Invalid SMILES: {smiles}')
    return float(Descriptors.MolWt(mol))


def _decision_support(ad_status, descriptor_status):
    if ad_status == 'outside':
        return 'outside_applicability_domain'
    if ad_status != 'inside' or descriptor_status not in {'not_required', 'curated_literature',
                                                          'curated_qspr_estimate', 'curated_estimate'}:
        return 'incomplete_reliability_information'
    return 'within_applicability_domain'


def rank_surfactants(predictor, *, contaminant_smiles, water_solubility, surfactants,
                     contaminant_type='Unknown', contaminant_name=None, contaminant_cas=None):
    """Rank surfactants for one contaminant with a fitted MSRPredictor.

    surfactants requires columns 'surfactant', 'smiles' and 'cmc' (mol/L); optional
    'surfactant_type' and 'molecular_weight' (g/mol, e.g. a nominal commercial value)
    columns are used when present. water_solubility is in g/L.
    """
    missing = set(SURFACTANT_COLUMNS) - set(surfactants)
    if missing or surfactants.empty or surfactants.surfactant.duplicated().any():
        raise ValueError(f'Screening requires unique surfactants with columns {SURFACTANT_COLUMNS}.')
    contaminant_weight = molecular_weight(contaminant_smiles)
    rows = []
    for record in surfactants.to_dict('records'):
        result = predictor.predict(
            cont_smiles=contaminant_smiles, surf_smiles=record['smiles'],
            cont_type=contaminant_type, surf_type=record.get('surfactant_type', 'Unknown'),
            cmc=None if pd.isna(record['cmc']) else record['cmc'], water_solubility=water_solubility,
            contaminant_name=contaminant_name, contaminant_cas=contaminant_cas)
        weight = record.get('molecular_weight')
        weight = molecular_weight(record['smiles']) if weight is None or pd.isna(weight) else float(weight)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError('Surfactant molecular weight must be finite and positive.')
        wsr = result.msr * contaminant_weight / weight
        rows.append({
            'surfactant': record['surfactant'],
            'predicted_log10_MSR': result.log10_msr,
            'predicted_MSR_mol_per_mol': result.msr,
            'predicted_WSR_g_per_g': wsr,
            'micellized_surfactant_g_per_g_additional_contaminant': 1 / wsr,
            'surfactant_molecular_weight_g_per_mol': weight,
            'applicability_domain': result.ad.status,
            'input_space_support': result.ad.structural.availability_status,
            'prediction_range': result.ad.y_range.availability_status,
            'local_reliability': result.ad.local_error.availability_status,
            'abraham_descriptor_status': result.abraham_descriptor_status,
            'imputed_reference_properties': ', '.join(result.imputed_reference_properties),
            'decision_support': _decision_support(result.ad.status, result.abraham_descriptor_status),
        })
    table = pd.DataFrame(rows)
    table.insert(1, 'rank_by_WSR', table.predicted_WSR_g_per_g.rank(ascending=False, method='min').astype(int))
    table.insert(1, 'rank_by_MSR', table.predicted_log10_MSR.rank(ascending=False, method='min').astype(int))
    return table.sort_values(['rank_by_MSR', 'surfactant'], kind='stable').reset_index(drop=True)


# ---------------------------------------------------------------- laboratory effort and recalibration
# Retrospective analyses of the unseen-contaminant ranking lists (see reporting.ranking_lists):
# one list per (repetition, contaminant), the same lists for every compared model.
EFFORT_SEED = 42
RANDOM_ORDER = 'random_order'
TIE_DRAWS = 500             # random tie-breaking orders per list and model
TEST_BUDGETS = range(1, 11)
CALIBRATION_K = (1, 2, 3)   # measured surfactants used to estimate a contaminant's offset
MAX_SUBSETS = 2000          # random measurement subsets per list (all subsets when fewer exist)
BOOTSTRAP = 2000            # contaminant bootstrap resamples for intervals


def _test_orders(predicted, rng):
    """TIE_DRAWS testing orders by descending prediction, ties broken uniformly at random."""
    keys = rng.random((TIE_DRAWS, len(predicted)))
    return np.lexsort((keys, np.broadcast_to(-predicted, keys.shape)), axis=1)


def testing_effort(lists, models):
    """Per list, model and number of tests n: probability that the tested set contains the
    observed best or an observed top-three surfactant (ties at the boundary included), and the
    regret (observed best minus best tested, log10 units). Random order is the reference.
    Lists shorter than n are counted with all their surfactants tested."""
    rng = np.random.default_rng(EFFORT_SEED)
    rows = []
    reference = lists[lists.Configuration.eq(models[0])]
    for (repetition, contaminant), ref in reference.groupby(['Repetition', 'contaminant_group']):
        actual = ref.sort_values('observation_id').actual_log10_MSR.to_numpy()
        best = actual == actual.max()
        top3 = actual >= np.sort(actual)[-3]
        scorers = {m: lists[lists.Configuration.eq(m) & lists.Repetition.eq(repetition)
                            & lists.contaminant_group.eq(contaminant)]
                   .sort_values('observation_id').predicted_log10_MSR.to_numpy() for m in models}
        scorers[RANDOM_ORDER] = np.zeros(len(actual))
        for model, predicted in scorers.items():
            order = _test_orders(predicted, rng)
            hit_best = np.cumsum(best[order], axis=1) > 0
            hit_top3 = np.cumsum(top3[order], axis=1) > 0
            regret = actual.max() - np.maximum.accumulate(actual[order], axis=1)
            for n in TEST_BUDGETS:
                j = min(n, len(actual)) - 1
                rows.append({'Configuration': model, 'Repetition': repetition, 'contaminant_group': contaminant,
                             'ContaminantType': ref.ContaminantType.iloc[0], 'list_size': len(actual),
                             'tests': n, 'p_best_found': hit_best[:, j].mean(),
                             'p_top3_found': hit_top3[:, j].mean(), 'regret_log10': regret[:, j].mean()})
    return pd.DataFrame(rows)


def _contaminant_bootstrap(values, column, rng):
    """Percentile 95% interval of the list mean, resampling contaminants with all repetitions."""
    groups = {c: g[column].to_numpy() for c, g in values.groupby('contaminant_group')}
    names = list(groups)
    statistics = [np.mean(np.concatenate([groups[c] for c in rng.choice(names, len(names))]))
                  for _ in range(BOOTSTRAP)]
    return tuple(np.percentile(statistics, [2.5, 97.5]))


def testing_effort_summary(effort):
    """List means per model and number of tests, with the paired top-three gain over random order."""
    rng = np.random.default_rng(EFFORT_SEED)
    rows = []
    for (model, n), group in effort.groupby(['Configuration', 'tests']):
        row = {'Configuration': model, 'tests': n, 'n_lists': len(group),
               'p_best_found': group.p_best_found.mean(), 'p_top3_found': group.p_top3_found.mean(),
               'regret_log10_mean': group.regret_log10.mean(), 'regret_log10_median': group.regret_log10.median()}
        if model != RANDOM_ORDER and n <= 3:
            paired = group.merge(effort[effort.Configuration.eq(RANDOM_ORDER) & effort.tests.eq(n)],
                                 on=['Repetition', 'contaminant_group'], suffixes=('', '_random'))
            paired['gain_top3'] = paired.p_top3_found - paired.p_top3_found_random
            row['gain_top3_vs_random'] = paired.gain_top3.mean()
            row['gain_top3_lo'], row['gain_top3_hi'] = _contaminant_bootstrap(paired, 'gain_top3', rng)
        rows.append(row)
    return pd.DataFrame(rows)


def tests_needed(effort, targets=(0.8, 0.9)):
    """Smallest number of tests whose list-mean probability reaches each target."""
    mean = effort.groupby(['Configuration', 'tests'])[['p_best_found', 'p_top3_found']].mean().reset_index()
    rows = []
    for model, group in mean.groupby('Configuration'):
        for criterion in ('p_best_found', 'p_top3_found'):
            for target in targets:
                reached = group[group[criterion] >= target].tests
                rows.append({'Configuration': model, 'criterion': criterion, 'target': target,
                             'tests_needed': int(reached.min()) if len(reached) else np.nan})
    return pd.DataFrame(rows)


def _shrinkage(errors, exclude):
    """lambda = within-list residual variance / between-list offset variance, excluding one list."""
    kept = [e for key, e in errors.items() if key != exclude]
    within = sum(((e - e.mean()) ** 2).sum() for e in kept) / sum(len(e) - 1 for e in kept)
    offsets = np.array([e.mean() for e in kept])
    between = offsets.var(ddof=1) - within * np.mean([1 / len(e) for e in kept])
    return within / between if between > 0 else math.inf


def _measurement_subsets(n, k, rng):
    if math.comb(n, k) <= MAX_SUBSETS:
        return list(itertools.combinations(range(n), k))
    return [tuple(rng.choice(n, k, replace=False)) for _ in range(MAX_SUBSETS)]


def offset_recalibration(lists, models, frequency):
    """Error on the remaining surfactants of each list after measuring k of them.

    The measured surfactants are the k most frequently studied structures ('reference': frequency
    of the active structure among the eligible-list observations, ties in Row ID order), the k
    with the highest predictions ('top_predicted') or random subsets ('random'). The offset is the
    mean residual of the measured observations, and a shrunken variant k / (k + lambda) times it,
    with lambda estimated without the list's own contaminant. Uncalibrated and calibrated errors are
    computed on the same remaining observations. 'oracle_full_offset' removes each list's own mean
    residual from all its observations: an in-sample comparator on a different denominator.
    """
    rng = np.random.default_rng(EFFORT_SEED)
    rows = []
    for model in models:
        frame = lists[lists.Configuration.eq(model)]
        for repetition, by_repetition in frame.groupby('Repetition'):
            groups = {c: g.sort_values('observation_id') for c, g in by_repetition.groupby('contaminant_group')}
            errors = {c: g.error.to_numpy() for c, g in groups.items()}
            for contaminant, group in groups.items():
                lam = _shrinkage(errors, contaminant)
                e = errors[contaminant]
                n = len(e)
                counts = group.active_structure_group.map(frequency).to_numpy()
                by_prediction = np.argsort(-group.predicted_log10_MSR.to_numpy(), kind='stable')
                base = {'Configuration': model, 'Repetition': repetition, 'contaminant_group': contaminant,
                        'ContaminantType': group.ContaminantType.iloc[0], 'list_size': n}
                for k in CALIBRATION_K:
                    designs = {'random': _measurement_subsets(n, k, rng),
                               'reference': [tuple(np.argsort(-counts, kind='stable')[:k])],
                               'top_predicted': [tuple(by_prediction[:k])]}
                    for design, subsets in designs.items():
                        raw = mean_offset = shrunk = 0.0
                        weight = 0.0 if math.isinf(lam) else k / (k + lam)
                        for subset in subsets:
                            rest = np.setdiff1d(np.arange(n), subset)
                            offset = e[list(subset)].mean()
                            raw += (e[rest] ** 2).sum()
                            mean_offset += ((e[rest] - offset) ** 2).sum()
                            shrunk += ((e[rest] - weight * offset) ** 2).sum()
                        m = len(subsets) * (n - k)
                        rows.append({**base, 'k': k, 'design': design, 'lambda': lam, 'n_eval': n - k,
                                     'mse_uncalibrated': raw / m, 'mse_mean_offset': mean_offset / m,
                                     'mse_shrunk_offset': shrunk / m})
                rows.append({**base, 'k': 0, 'design': 'oracle_full_offset', 'lambda': 0.0, 'n_eval': n,
                             'mse_uncalibrated': (e ** 2).mean(), 'mse_mean_offset': ((e - e.mean()) ** 2).mean(),
                             'mse_shrunk_offset': ((e - e.mean()) ** 2).mean()})
    return pd.DataFrame(rows)


def offset_recalibration_summary(calibration):
    """RMSE pooled over evaluated observations (lists weighted by their evaluated count), averaged
    over repetitions; the interval resamples contaminants for the shrunken-offset RMSE."""
    rng = np.random.default_rng(EFFORT_SEED)

    def pooled(frame, column):
        per_repetition = frame.groupby('Repetition').apply(
            lambda r: np.average(r[column], weights=r.n_eval), include_groups=False)
        return float(np.sqrt(per_repetition).mean())

    rows = []
    for (model, design, k), group in calibration.groupby(['Configuration', 'design', 'k']):
        row = {'Configuration': model, 'design': design,
               'k_measured': 'all' if design == 'oracle_full_offset' else k, 'n_lists': len(group),
               'RMSE_uncalibrated': pooled(group, 'mse_uncalibrated'),
               'RMSE_mean_offset': pooled(group, 'mse_mean_offset'),
               'RMSE_shrunk_offset': pooled(group, 'mse_shrunk_offset'),
               'lambda_median': float(group['lambda'].median())}
        # Contaminant bootstrap of pooled(group, 'mse_shrunk_offset') with per-contaminant sums: the
        # same draws as resampling rows contaminant by contaminant, without rebuilding frames.
        names = group.contaminant_group.unique()
        position = {name: i for i, name in enumerate(names)}
        weighted = group.assign(sse=group.mse_shrunk_offset * group.n_eval)
        sums = weighted.pivot_table(index='contaminant_group', columns='Repetition', values='sse',
                                    aggfunc='sum', fill_value=0.0).reindex(names).to_numpy()
        weights = weighted.pivot_table(index='contaminant_group', columns='Repetition', values='n_eval',
                                       aggfunc='sum', fill_value=0).reindex(names).to_numpy(float)
        resamples = []
        for _ in range(BOOTSTRAP):
            counts = np.bincount([position[c] for c in rng.choice(names, len(names))], minlength=len(names))
            total, weight = counts @ sums, counts @ weights
            resamples.append(float(np.sqrt(total[weight > 0] / weight[weight > 0]).mean()))
        row['RMSE_shrunk_lo'], row['RMSE_shrunk_hi'] = np.percentile(resamples, [2.5, 97.5])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- equilibrium demand of a saved case
def equilibrium_demand(case, cmc, *, contaminant_kg, surfactant_g_per_l):
    """Idealized batch balance for one saved screening case.

    case: ranking written by `msr-qspr screen --save`; cmc: case CMC (mol/L) per surfactant label.
    Additional solubility dC = WSR * (C_surf - CMC * MW_full) [g/L] above the CMC; flushing volume
    V = M / dC; surfactant mass = V * C_surf. Equilibrium solubilization only, without sorption,
    precipitation or transport losses: a conditional comparison of candidates, not a design value.
    """
    rows = case[['surfactant', 'applicability_domain', 'predicted_MSR_mol_per_mol', 'predicted_WSR_g_per_g',
                 'surfactant_molecular_weight_g_per_mol']].copy()
    rows['CMC_mol_per_L'] = rows.surfactant.map(cmc)
    if rows.CMC_mol_per_L.isna().any():
        raise ValueError(f'No case CMC for: {sorted(rows.surfactant[rows.CMC_mol_per_L.isna()])}')
    above = surfactant_g_per_l - rows.CMC_mol_per_L * rows.surfactant_molecular_weight_g_per_mol
    rows['micellized_surfactant_g_per_g_contaminant'] = 1 / rows.predicted_WSR_g_per_g
    rows['above_CMC'] = above > 0
    rows['additional_solubility_g_per_L'] = np.where(above > 0, rows.predicted_WSR_g_per_g * above, np.nan)
    rows['flushing_volume_m3'] = contaminant_kg / rows.additional_solubility_g_per_L   # kg / (g/L) = m3
    rows['surfactant_mass_t'] = rows.flushing_volume_m3 * surfactant_g_per_l / 1e3
    rows.insert(1, 'contaminant_kg', contaminant_kg)
    rows.insert(2, 'surfactant_g_per_L', surfactant_g_per_l)
    return rows.sort_values('surfactant_mass_t', kind='stable').reset_index(drop=True)
