"""Predicted MSR for every contaminant x surfactant combination represented in the dataset.

The atlas applies the published fitted bundle, unchanged, to the cross product of the dataset's
distinct contaminants and active surfactant structures (after counterion removal). Each pair
gets the predicted log10(MSR), MSR, WSR, the inverse WSR (micellized surfactant per mass of
additional contaminant solubilized) and the fitted applicability-domain (AD) status. Pairs
measured in the dataset are marked, and each pair carries the number of development observations
in its (contaminant class, surfactant class) cell: the AD judges each component separately, so a
pair can be inside it although its class combination was never measured.

Entities: contaminants are grouped by canonical structure and take their most frequent label,
class and median curated aqueous solubility; surfactants are grouped by active structure and take
their most frequent label, class, median reported CMC and the full SMILES of that label (used for
the counterion-aware inputs and for the molecular weight in WSR). No MSR value is read here.

Outputs (signed, under <artifacts>/screening/atlas/): atlas.csv, contaminants.csv,
surfactants.csv and atlas.json.
"""

import json

import numpy as np
import pandas as pd

from msr_qspr import artifacts, config

ATLAS_FILES = ('atlas.csv', 'contaminants.csv', 'surfactants.csv')
CLASS_SUPPORT_MIN = 5      # development observations per class cell considered supported
AD_CHUNK = 500
CHECK_SAMPLE, CHECK_SEED = 6, 42


def atlas_directory(root=None):
    return artifacts.artifact_directory('screening', root=root) / 'atlas'


def observation_groups(metadata):
    """Observations with their contaminant structure (cont_group) and active surfactant structure."""
    from msr_qspr.chemistry import canonicalize
    from msr_qspr.validation import _active_structure
    return metadata.assign(cont_group=metadata.SMILES_contaminant.map(lambda s: canonicalize(s, True)),
                           surf_group=metadata.SMILES_surfactant.map(_active_structure))


def entities(metadata):
    """Distinct contaminants and active surfactant structures, and the measured pairs."""
    frame = observation_groups(metadata)
    contaminants = (frame.groupby('cont_group')
                    .agg(contaminant=('Contaminant', lambda s: s.mode().iloc[0]),
                         smiles=('SMILES_contaminant', 'first'), contaminant_type=('ContaminantType', 'first'),
                         water_solubility=('WaterSolubility', 'median')).reset_index())
    surfactants = (frame.groupby('surf_group')
                   .agg(surfactant=('Surfactant', lambda s: s.mode().iloc[0]),
                        surfactant_type=('SurfactantType', 'first'), cmc=('CMC', 'median'),
                        n_observations=('row_id', 'size')).reset_index())
    label_smiles = frame.drop_duplicates('Surfactant').set_index('Surfactant').SMILES_surfactant
    surfactants['smiles'] = surfactants.surfactant.map(label_smiles)
    measured = frame.groupby(['cont_group', 'surf_group']).size().rename('n_observations').reset_index()
    return contaminants, surfactants, measured


def development_class_cells(metadata):
    """Development observations per (contaminant class, surfactant class)."""
    from msr_qspr.validation import workflow_partitions
    development, _ = workflow_partitions(metadata).holdout_positions(metadata)
    return (metadata.iloc[development].groupby(['ContaminantType', 'SurfactantType']).size()
            .rename('class_cell_development_n'))


def predict_grid(predictor, contaminants, surfactants):
    """Score the full cross product with the fitted pipeline and its AD in one batch."""
    from msr_qspr.screening import molecular_weight
    grid = contaminants.add_prefix('c_').merge(surfactants.add_prefix('s_'), how='cross')
    queries = pd.DataFrame({'SMILES_contaminant': grid.c_smiles, 'SMILES_surfactant': grid.s_smiles,
                            'ContaminantType': grid.c_contaminant_type, 'SurfactantType': grid.s_surfactant_type,
                            'CMC': grid.s_cmc, 'WaterSolubility': grid.c_water_solubility,
                            'Contaminant': grid.c_contaminant})
    X, descriptor_status = predictor.build_inputs(queries)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        predicted = predictor.pipe.predict(X)
    metadata = pd.DataFrame({'row_id': [f'atlas_{i}' for i in range(len(grid))],
                             'active_structure_group': grid.s_surf_group.to_numpy(),
                             'contaminant_group': grid.c_cont_group.to_numpy()})
    status = []
    for start in range(0, len(grid), AD_CHUNK):
        block = X.iloc[start:start + AD_CHUNK].copy()
        block.attrs = dict(X.attrs)
        assessed = predictor.reference.assess(predictor.pipe, block, metadata.iloc[start:start + AD_CHUNK])
        status += [predictor._compute_ad(a).status for _, a in assessed.iterrows()]
    contaminant_weight = grid.c_smiles.map(molecular_weight).to_numpy()
    surfactant_weight = grid.s_smiles.map(molecular_weight).to_numpy()
    atlas = pd.DataFrame({
        'contaminant': grid.c_contaminant, 'contaminant_type': grid.c_contaminant_type,
        'cont_group': grid.c_cont_group, 'surfactant': grid.s_surfactant,
        'surfactant_type': grid.s_surfactant_type, 'surf_group': grid.s_surf_group})
    atlas = pd.concat([atlas, X.reset_index(drop=True)], axis=1)
    atlas['abraham_descriptor_status'] = descriptor_status
    atlas['predicted_log10_MSR'] = predicted
    atlas['ad_status'] = status
    atlas['predicted_MSR'] = 10 ** atlas.predicted_log10_MSR
    atlas['predicted_WSR_g_per_g'] = atlas.predicted_MSR * contaminant_weight / surfactant_weight
    atlas['surfactant_g_per_g_contaminant'] = 1 / atlas.predicted_WSR_g_per_g
    atlas['surfactant_MW_full'] = surfactant_weight
    return atlas, grid


def check_against_scalar(predictor, atlas, grid):
    """Batch results must equal MSRPredictor.predict on a seeded sample of pairs."""
    rng = np.random.default_rng(CHECK_SEED)
    for i in rng.choice(len(grid), CHECK_SAMPLE, replace=False):
        row = grid.iloc[i]
        result = predictor.predict(cont_smiles=row.c_smiles, surf_smiles=row.s_smiles,
                                   cont_type=row.c_contaminant_type, surf_type=row.s_surfactant_type,
                                   cmc=row.s_cmc, water_solubility=row.c_water_solubility,
                                   contaminant_name=row.c_contaminant)
        if (not np.isclose(result.log10_msr, atlas.predicted_log10_MSR.iloc[i], rtol=0, atol=1e-9)
                or result.ad.status != atlas.ad_status.iloc[i]):
            raise ValueError(f'Batch atlas differs from MSRPredictor.predict for pair {i}.')


def run(output=None, *, log=None):
    """Build and sign the atlas for the fitted bundle; refuse to overwrite a different atlas."""
    from msr_qspr.abraham import verify_files
    from msr_qspr.data import corpus_metadata, verify_scientific_inputs
    from msr_qspr.inference import MSRPredictor
    output = atlas_directory() if output is None else output
    predictor = MSRPredictor()
    inputs = {'workbook': verify_scientific_inputs(), 'abraham': verify_files(),
              'model_sha256': predictor.bundle['model_sha256']}
    identity = artifacts.fingerprint({'stage': 'atlas', 'inputs': inputs,
                                      'software': artifacts.software_signature('atlas'),
                                      'settings': {'class_support_min': CLASS_SUPPORT_MIN,
                                                   'check_sample': CHECK_SAMPLE, 'check_seed': CHECK_SEED}})
    artifacts.protect_stage_destination(output, identity, (*ATLAS_FILES, 'atlas.json'))
    metadata = corpus_metadata()
    contaminants, surfactants, measured = entities(metadata)
    if log:
        log(f'Atlas: {len(contaminants)} contaminants x {len(surfactants)} surfactant structures')
    atlas, grid = predict_grid(predictor, contaminants, surfactants)
    check_against_scalar(predictor, atlas, grid)
    atlas = atlas.merge(measured, on=['cont_group', 'surf_group'], how='left')
    atlas['measured'] = atlas.n_observations.notna()
    atlas['n_observations'] = atlas.n_observations.fillna(0).astype(int)
    cells = development_class_cells(metadata)
    atlas = atlas.merge(cells, left_on=['contaminant_type', 'surfactant_type'], right_index=True, how='left')
    atlas['class_cell_development_n'] = atlas.class_cell_development_n.fillna(0).astype(int)
    atlas['class_combination_supported'] = atlas.class_cell_development_n.ge(CLASS_SUPPORT_MIN)
    tables = {'atlas.csv': atlas, 'contaminants.csv': contaminants, 'surfactants.csv': surfactants}
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        with artifacts.atomic_artifact(output / name) as temporary:
            table.to_csv(temporary, index=False)
        artifacts.record_cache(output / name, identity)
    record = {'identity': identity, **inputs, 'n_pairs': len(atlas), 'n_measured_pairs': int(atlas.measured.sum()),
              'share_inside_ad': float(atlas.ad_status.eq('inside').mean()),
              'files': {name: artifacts.file_sha256(output / name) for name in tables}}
    with artifacts.atomic_artifact(output / 'atlas.json') as temporary:
        temporary.write_text(json.dumps(record, indent=2, default=str) + '\n')
    artifacts.record_cache(output / 'atlas.json', identity)
    return {'output': str(output), 'pairs': len(atlas), 'measured_pairs': record['n_measured_pairs'],
            'share_inside_ad': record['share_inside_ad']}


# ---------------------------------------------------------------- analyses of the signed atlas
def variance_decomposition(atlas):
    """Balanced two-way decomposition of predicted log10(MSR) over all pairs; inside the AD the
    table is unbalanced, so only the share left to the interaction after an additive fit is given."""
    y = atlas.pivot_table(index='cont_group', columns='surf_group', values='predicted_log10_MSR').to_numpy()
    grand = y.mean()
    a, b = y.mean(axis=1) - grand, y.mean(axis=0) - grand
    total = ((y - grand) ** 2).sum()
    rows = [{'subset': 'all pairs', 'n_pairs': y.size,
             'contaminant_share': y.shape[1] * (a ** 2).sum() / total,
             'surfactant_share': y.shape[0] * (b ** 2).sum() / total,
             'interaction_share': ((y - grand - a[:, None] - b[None, :]) ** 2).sum() / total}]
    inside = atlas[atlas.ad_status.eq('inside')]
    Y = inside.pivot_table(index='cont_group', columns='surf_group', values='predicted_log10_MSR').to_numpy()
    mask = np.isfinite(Y)
    mu, a, b = np.nanmean(Y), np.zeros(Y.shape[0]), np.zeros(Y.shape[1])
    for _ in range(500):   # alternating least squares for the additive model on observed cells
        a = np.nanmean(Y - mu - b[None, :], axis=1)
        b = np.nan_to_num(np.nanmean(Y - mu - a[:, None], axis=0))
    residual = (Y - mu - a[:, None] - b[None, :])[mask]
    rows.append({'subset': 'inside AD', 'n_pairs': int(mask.sum()), 'contaminant_share': np.nan,
                 'surfactant_share': np.nan,
                 'interaction_share': (residual ** 2).sum() / ((Y[mask] - Y[mask].mean()) ** 2).sum()})
    return pd.DataFrame(rows)


def additive_departure(atlas, observations):
    """Departure from additivity on the measured pairs, observed and predicted.

    observations: every dataset observation with cont_group, surf_group and log10 MSR. Repeated
    observations of a pair are averaged on log10(MSR) and every measured pair has equal weight. The
    same intercept + contaminant + surfactant least-squares model (no interaction; minimum-norm
    solution for redundant indicators) is fitted separately to the observed means and to the atlas
    predictions of the same pairs. The SD is the population SD of the residuals (denominator: number
    of pairs). Pairs whose contaminant or surfactant occurs only once have zero residual by
    construction. Descriptive: this is not a prediction error.
    """
    keys = ['cont_group', 'surf_group']
    cells = observations.groupby(keys).log10_MSR.agg(['mean', 'size']).reset_index()
    paired = cells.merge(atlas[keys + ['predicted_log10_MSR']], on=keys, validate='one_to_one')
    if len(paired) != len(cells):
        raise ValueError('Every measured pair must have exactly one atlas prediction.')
    design = np.column_stack([np.ones(len(paired)), pd.get_dummies(paired.cont_group).to_numpy(float),
                              pd.get_dummies(paired.surf_group).to_numpy(float)])
    responses = paired[['mean', 'predicted_log10_MSR']].to_numpy()
    coefficients, _, rank, _ = np.linalg.lstsq(design, responses, rcond=None)
    residuals = responses - design @ coefficients
    paired['observed_residual_log10'], paired['predicted_residual_log10'] = residuals.T
    summary = pd.DataFrame({
        'response': ['observed mean log10(MSR)', 'predicted log10(MSR)'],
        'n_pairs': len(paired), 'n_repeated_pairs': int(paired['size'].gt(1).sum()),
        'design_rank': int(rank), 'residual_df': len(paired) - int(rank),
        'n_single_contaminant_pairs': int(paired.cont_group.map(paired.cont_group.value_counts()).eq(1).sum()),
        'n_single_surfactant_pairs': int(paired.surf_group.map(paired.surf_group.value_counts()).eq(1).sum()),
        'sse': (residuals ** 2).sum(axis=0), 'sd_log10': residuals.std(axis=0, ddof=0)})
    return summary, paired


def class_coverage(atlas):
    """Atlas pairs per class cell, AD status and number of development observations."""
    return (atlas.groupby(['contaminant_type', 'surfactant_type', 'ad_status', 'class_cell_development_n'])
            .size().rename('atlas_pairs').reset_index())
