"""Exploratory physics-structured MSR models: micelle-water partitioning with Abraham LSERs.

Exploratory comparison only; it is not part of the candidate comparison that selected the
published model, and nothing here changes that model or its reserved evaluation.

Physical structure (Edwards et al., 1991): the solute mole fraction in the micellar pseudophase,
X_m = MSR / (1 + MSR), equals K_m * X_a, where X_a = 0.01805 L/mol * S_w,molar is the aqueous mole
fraction at saturation (reference solubility as a proxy for solubility at the CMC). The response is
transformed exactly into an empirical partition coefficient,

    t = log10 K_m = log10(MSR / (1 + MSR)) - log10(X_a),

modelled as an Abraham linear solvation energy relationship whose coefficients may depend on
standardized surfactant inputs z (log10 CMC, MW, SLogP, TPSA, anionic, cationic):

    log10 K_m = c(z) + e(z) E + s(z) S + a(z) A + b(z) B + v(z) V.

Predictions are mapped back exactly: X_m = K_m X_a (capped at 0.999), MSR = X_m / (1 - X_m).

Candidates
  lser_global      one LSER for all surfactants (no z)
  lser_varying     coefficients linear in z (bilinear ridge; base LSER nearly unpenalized)
  lser_hypernet    coefficients from a small neural network of z (ensemble of 3, Torch), with a
                   soft penalty on v < 0 and b > 0
  lser_hybrid_gb   lser_varying base plus gradient boosting on its log10(MSR) residual, using
                   the selected model's 13 inputs with CMC and solubility in log10
  lser_free_slope_diagnostic  lser_varying fitted to log10(MSR) with a free slope on log10 X_a;
                   not physically consistent, it locates the limiting input

Evaluation reuses the published outer folds, reconstructed from the validation memberships of the
selected model's OOF predictions. Hyperparameters are tuned inside each outer training set with
three surfactant-grouped and three contaminant-grouped GroupKFold folds and the worst-axis RMSE
relative to the training-mean baseline (not the MILP inner folds of the original comparison). The
reserved holdout is scored at most once, only with explicit confirmation, after development tuning,
with every candidate refitted on all development observations.

Descriptors are those of the signed atlas (one value per contaminant and per active surfactant
structure); CMC and aqueous solubility are the observation's own reference values.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from msr_qspr import artifacts

V_WATER = 0.01805  # L/mol
ABRAHAM = ['Abraham_E', 'Abraham_S', 'Abraham_A', 'Abraham_B', 'Abraham_V']
CONTAMINANT_INPUTS = ['Cont_MW', 'Cont_SLogP', 'Cont_TopoPSA', *ABRAHAM]
SURFACTANT_INPUTS = ['Surf_MW', 'Surf_SLogP', 'Surf_TopoPSA']
COEF_NAMES = ['c', 'e', 's', 'a', 'b', 'v']
SELECTED = 'abraham_anchored_gb'
ALPHAS = tuple(np.logspace(-2, 3, 11))
WEIGHT_DECAYS = (1e-3, 1e-2, 1e-1)
SEED = 42
FILES = ('oof_predictions.csv', 'summary.csv', 'surfactant_lser_coefficients.csv', 'final_fit.json')
HOLDOUT_FILE = 'holdout.csv'
IMPORTED_HOLDOUT_FILE = 'holdout_imported.csv'
IMPORTED_HOLDOUT_RECORD = 'holdout_imported.json'


# ------------------------------------------------------------------ data
def observations(metadata, atlas, responses):
    """Observations with their own CMC and solubility and per-structure atlas descriptors.

    metadata: corpus metadata (no MSR); responses: MSR by row_id for the rows to be used.
    """
    from msr_qspr.chemistry import canonicalize
    from msr_qspr.validation import _active_structure
    frame = metadata[metadata.row_id.isin(responses.index)].copy()
    frame['cont_group'] = frame.SMILES_contaminant.map(lambda s: canonicalize(s, True))
    frame['surf_group'] = frame.SMILES_surfactant.map(_active_structure)
    contaminants = atlas.drop_duplicates('cont_group').set_index('cont_group')[CONTAMINANT_INPUTS]
    surfactants = atlas.drop_duplicates('surf_group').set_index('surf_group')[SURFACTANT_INPUTS]
    frame = frame.join(contaminants, on='cont_group').join(surfactants, on='surf_group')
    frame = frame.rename(columns={'row_id': 'observation_id'})
    frame['y'] = np.log10(frame.observation_id.map(responses).astype(float))
    if frame[ABRAHAM + SURFACTANT_INPUTS + ['Cont_MW', 'CMC', 'WaterSolubility', 'y']].isna().any().any():
        raise ValueError('Missing LSER inputs after joining the atlas descriptors.')
    return frame.reset_index(drop=True)


def log_xa(frame):
    return np.log10(frame.WaterSolubility.to_numpy(float) / frame.Cont_MW.to_numpy(float) * V_WATER)


def to_partition(y, frame):
    xm = 10 ** y / (1 + 10 ** y)
    return np.log10(xm) - log_xa(frame)


def from_partition(t, frame):
    log_xm = np.minimum(t + log_xa(frame), np.log10(0.999))
    xm = 10 ** log_xm
    return np.log10(xm / (1 - xm))


class SurfactantScaler:
    def fit(self, frame):
        z = self._raw(frame)
        self.mean, std = z.mean(0), z.std(0)
        self.std = np.where(std > 1e-8, std, 1.0)   # absent class in a fold: column becomes zero
        return self

    @staticmethod
    def _raw(frame):
        t = frame.SurfactantType.to_numpy()
        return np.column_stack([np.log10(frame.CMC.to_numpy(float)), frame.Surf_MW.to_numpy(float) / 100,
                                frame.Surf_SLogP.to_numpy(float), frame.Surf_TopoPSA.to_numpy(float) / 100,
                                (t == 'Anionic').astype(float), (t == 'Cationic').astype(float)])

    def transform(self, frame):
        return (self._raw(frame) - self.mean) / self.std


def abraham(frame):
    return np.column_stack([np.ones(len(frame)), frame[ABRAHAM].to_numpy(float)])


# ------------------------------------------------------------------ models
class LinearLSER:
    """Ridge on [d, d x z]; d = (1, E, S, A, B, V) nearly unpenalized, interactions penalized by alpha."""

    def __init__(self, alpha=1.0, varying=True):
        self.alpha, self.varying = alpha, varying

    def _design(self, frame):
        d = abraham(frame)
        if not self.varying:
            return d
        z = self.scaler.transform(frame)
        return np.column_stack([d] + [d * z[:, [j]] for j in range(z.shape[1])])

    def fit(self, frame):
        self.scaler = SurfactantScaler().fit(frame)
        X, t = self._design(frame), to_partition(frame.y.to_numpy(), frame)
        penalty = np.r_[np.full(6, 1e-6), np.full(X.shape[1] - 6, self.alpha)]
        self.beta = np.linalg.solve(X.T @ X + np.diag(penalty), X.T @ t)
        return self

    def coefficients(self, frame):
        """Surfactant-specific (c, e, s, a, b, v) for each row of frame."""
        if not self.varying:
            return np.repeat(self.beta[None, :], len(frame), axis=0)
        z = np.column_stack([np.ones(len(frame)), self.scaler.transform(frame)])
        return z @ self.beta.reshape(-1, 6)

    def predict(self, frame):
        return from_partition(self._design(frame) @ self.beta, frame)


class HyperLSER:
    """Coefficients theta(z) = theta0 + MLP(z); ensemble of seeds; soft physics penalty."""

    def __init__(self, weight_decay=1e-2, hidden=8, epochs=1500, members=3, physics=1.0):
        self.weight_decay, self.hidden, self.epochs = weight_decay, hidden, epochs
        self.members, self.physics = members, physics

    def fit(self, frame):
        import torch
        torch.set_num_threads(1)
        self.scaler = SurfactantScaler().fit(frame)
        z = torch.tensor(self.scaler.transform(frame), dtype=torch.float64)
        d = torch.tensor(abraham(frame), dtype=torch.float64)
        t = torch.tensor(to_partition(frame.y.to_numpy(), frame), dtype=torch.float64)
        theta0 = torch.linalg.lstsq(d, t[:, None]).solution[:, 0]
        self.nets = []
        for m in range(self.members):
            torch.manual_seed(SEED + m)
            net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], self.hidden), torch.nn.Tanh(),
                                      torch.nn.Linear(self.hidden, 6)).double()
            base = torch.nn.Parameter(theta0.clone())
            optimizer = torch.optim.Adam([{'params': net.parameters(), 'weight_decay': self.weight_decay},
                                          {'params': [base], 'weight_decay': 0.0}], lr=1e-2)
            for _ in range(self.epochs):
                optimizer.zero_grad()
                coef = base + net(z)
                loss = ((coef * d).sum(1) - t).pow(2).mean()
                loss = loss + self.physics * (torch.relu(-coef[:, 5]).mean() + torch.relu(coef[:, 4]).mean())
                loss.backward()
                optimizer.step()
            self.nets.append((net, base.detach()))
        return self

    def coefficients(self, frame):
        import torch
        z = torch.tensor(self.scaler.transform(frame), dtype=torch.float64)
        with torch.no_grad():
            return np.mean([(base + net(z)).numpy() for net, base in self.nets], axis=0)

    def predict(self, frame):
        return from_partition((self.coefficients(frame) * abraham(frame)).sum(1), frame)


class FreeSlopeLSER(LinearLSER):
    """Diagnostic, not physics-consistent: log10 MSR modelled directly, with log10 X_a as a
    free-slope regressor instead of the exact unit slope of the partition transform."""

    def _design(self, frame):
        return np.column_stack([super()._design(frame), log_xa(frame)])

    def fit(self, frame):
        self.scaler = SurfactantScaler().fit(frame)
        X, y = self._design(frame), frame.y.to_numpy()
        penalty = np.r_[np.full(6, 1e-6), np.full(X.shape[1] - 7, self.alpha), 1e-6]
        self.beta = np.linalg.solve(X.T @ X + np.diag(penalty), X.T @ y)
        return self

    def coefficients(self, frame):
        z = np.column_stack([np.ones(len(frame)), self.scaler.transform(frame)])
        return z @ self.beta[:-1].reshape(-1, 6)

    def predict(self, frame):
        return self._design(frame) @ self.beta


class HybridLSER:
    """Varying-coefficient LSER as physical base, gradient boosting on its log10(MSR) residual.

    The boosting inputs are the selected model's 13 inputs (CMC and solubility in log10). The
    boosting settings and the tuning procedure differ from the selected model's.
    """

    def __init__(self, n_estimators=300, alpha=100.0):
        self.n_estimators, self.alpha = n_estimators, alpha

    @staticmethod
    def _inputs(frame):
        X = frame[['Cont_MW', 'Cont_SLogP', 'Cont_TopoPSA', *SURFACTANT_INPUTS, *ABRAHAM]].copy()
        X['log10_CMC'] = np.log10(frame.CMC.astype(float))
        X['log10_Sw'] = np.log10(frame.WaterSolubility.astype(float))
        return X.to_numpy(float)

    def fit(self, frame):
        from sklearn.ensemble import GradientBoostingRegressor
        self.base = LinearLSER(alpha=self.alpha).fit(frame)
        residual = frame.y.to_numpy() - self.base.predict(frame)
        self.gb = GradientBoostingRegressor(n_estimators=self.n_estimators, learning_rate=0.03, max_depth=2,
                                            min_samples_leaf=10, subsample=0.8, random_state=SEED)
        self.gb.fit(self._inputs(frame), residual)
        return self

    def coefficients(self, frame):
        return self.base.coefficients(frame)

    def predict(self, frame):
        return self.base.predict(frame) + self.gb.predict(self._inputs(frame))


CANDIDATES = {
    'lser_global': (lambda h: LinearLSER(varying=False), (None,)),
    'lser_varying': (lambda h: LinearLSER(alpha=h), ALPHAS),
    'lser_hypernet': (lambda h: HyperLSER(weight_decay=h), WEIGHT_DECAYS),
    'lser_hybrid_gb': (lambda h: HybridLSER(n_estimators=h), (100, 300, 600)),
    'lser_free_slope_diagnostic': (lambda h: FreeSlopeLSER(alpha=h), ALPHAS),
}


# ------------------------------------------------------------------ validation
def rmse(errors):
    return float(np.sqrt(np.mean(np.square(errors))))


def tune(name, train):
    """Worst-axis relative RMSE over 3 surfactant- and 3 contaminant-grouped inner folds."""
    from sklearn.model_selection import GroupKFold
    make, grid = CANDIDATES[name]
    if len(grid) == 1:
        return grid[0]
    scores = {}
    for h in grid:
        worst = 0.0
        for column in ('surf_group', 'cont_group'):
            errors, baseline = [], []
            for fit_rows, validation_rows in GroupKFold(3).split(train, groups=train[column]):
                a, b = train.iloc[fit_rows], train.iloc[validation_rows]
                errors.append(make(h).fit(a).predict(b) - b.y.to_numpy())
                baseline.append(a.y.mean() - b.y.to_numpy())
            worst = max(worst, rmse(np.concatenate(errors)) / rmse(np.concatenate(baseline)))
        scores[h] = worst
    return min(scores, key=scores.get)


def outer_folds(oof):
    """Published outer folds of the selected model: (scenario, repetition, fold, validation IDs)."""
    selected = oof[oof.Configuration.eq(SELECTED)]
    return [(scenario, repetition, fold, set(group.observation_id))
            for (scenario, repetition, fold), group in selected.groupby(['Scenario', 'Repetition', 'OuterFold'])]


def run_fold(name, development, scenario, repetition, fold, validation_ids):
    train = development[~development.observation_id.isin(validation_ids)]
    validation = development[development.observation_id.isin(validation_ids)]
    h = tune(name, train)
    predicted = CANDIDATES[name][0](h).fit(train).predict(validation)
    return validation[['observation_id', 'y', 'cont_group', 'surf_group', 'ContaminantType', 'SurfactantType']].assign(
        Scenario=scenario, Repetition=repetition, OuterFold=fold, Configuration=name, hyperparameter=h,
        predicted_log10_MSR=predicted)


def _ranking(frame):
    from scipy.stats import spearmanr
    rows = []
    for _, group in frame[frame.Scenario.eq('unseen_contaminant')].groupby(['Repetition', 'cont_group']):
        if len(group) < 5 or group.y.nunique() < 3:
            continue
        top = group.y >= np.sort(group.y)[-3]
        best = group.predicted_log10_MSR == group.predicted_log10_MSR.max()
        rows.append({'n': len(group), 'spearman': spearmanr(group.predicted_log10_MSR, group.y).statistic,
                     'top1_in_top3': top[best].mean()})
    r = pd.DataFrame(rows)
    return {'n_lists': len(r), 'weighted_spearman': float(np.average(r.spearman, weights=r.n)),
            'top1_in_observed_top3': float(r.top1_in_top3.mean())}


def summarize(oof):
    """RMSE (mean over repetitions), R2, bias below log10 MSR = -3 and ranking statistics."""
    rows = []
    for (name, scenario), group in oof.groupby(['Configuration', 'Scenario']):
        per_repetition = group.groupby('Repetition').apply(
            lambda r: rmse(r.predicted_log10_MSR - r.y), include_groups=False)
        low = group[group.y < -3]
        rows.append({'Configuration': name, 'Scenario': scenario, 'RMSE': per_repetition.mean(),
                     'R2': 1 - np.mean(group.groupby('Repetition').apply(
                         lambda r: np.sum((r.predicted_log10_MSR - r.y) ** 2) / np.sum((r.y - r.y.mean()) ** 2),
                         include_groups=False)),
                     'bias_obs_below_-3': float((low.predicted_log10_MSR - low.y).mean()) if len(low) else np.nan,
                     **(_ranking(group) if scenario == 'unseen_contaminant' else {})})
    return pd.DataFrame(rows)


def _settings():
    return {'alphas': list(ALPHAS), 'weight_decays': list(WEIGHT_DECAYS), 'hybrid_n_estimators': [100, 300, 600],
            'seed': SEED, 'v_water_L_per_mol': V_WATER, 'inner_folds': 'GroupKFold(3) per chemical axis',
            'candidates': list(CANDIDATES)}


def _identity(inputs, holdout=False):
    return artifacts.fingerprint({'stage': 'exploratory_lser', 'inputs': inputs, 'holdout': holdout,
                                  'software': artifacts.software_signature('exploratory_lser'),
                                  'settings': _settings()})


def _write_csv(path, table, identity):
    with artifacts.atomic_artifact(path) as temporary:
        table.to_csv(temporary, index=False)
    artifacts.record_cache(path, identity)


def run(outputs, output, *, confirm_holdout=False, n_jobs=-1, log=None):
    """Cross-validate the exploratory candidates on the published folds; optionally score the holdout once.

    outputs: VerifiedOutputs of the published study (comparison OOF, signed atlas, recorded holdout).
    """
    from joblib import Parallel, delayed
    from msr_qspr.data import _read_workbook, corpus_metadata
    oof = outputs.comparison.table('primary_oof_predictions.csv', dtype={'observation_id': str})
    atlas = outputs.atlas.table('atlas.csv')
    folds = outer_folds(oof)
    development_ids = sorted(set(oof.observation_id))
    inputs = {'comparison_oof_sha256': artifacts.file_sha256(outputs.comparison.files['primary_oof_predictions.csv']),
              'atlas_sha256': artifacts.file_sha256(outputs.atlas.files['atlas.csv'])}
    identity = _identity(inputs)
    artifacts.protect_stage_destination(output, identity, FILES)
    metadata = corpus_metadata()
    if not (output / 'summary.csv').exists():
        responses, _ = _read_workbook(['row_id', 'MSR'], development_ids)
        development = observations(metadata, atlas, responses.set_index('row_id').MSR)
        if len(development) != 390:
            raise ValueError('Development population does not match the published run.')
        if log:
            log(f'Exploratory LSER: {len(CANDIDATES)} candidates x {len(folds)} published outer folds')
        tasks = [(name, *fold) for name in CANDIDATES for fold in folds]
        parts = Parallel(n_jobs=n_jobs)(delayed(run_fold)(name, development, s, r, f, ids)
                                        for name, s, r, f, ids in tasks)
        lser_oof = pd.concat(parts, ignore_index=True)
        reference = oof[oof.Configuration.eq(SELECTED)].rename(
            columns={'actual_log10_MSR': 'y', 'contaminant_group': 'cont_group'})[
            ['Configuration', 'Scenario', 'Repetition', 'OuterFold', 'observation_id', 'y', 'cont_group',
             'predicted_log10_MSR']]
        summary = summarize(pd.concat([lser_oof, reference], ignore_index=True))
        final, coefficients = {}, []
        surfactant_rows = development.drop_duplicates('surf_group')
        surfactant_rows = surfactant_rows.assign(CMC=development.groupby('surf_group').CMC.median()
                                                 .reindex(surfactant_rows.surf_group).to_numpy())
        for name in CANDIDATES:
            h = tune(name, development)
            model = CANDIDATES[name][0](h).fit(development)
            final[name] = {'hyperparameter': h}
            coefficients.append(pd.DataFrame(model.coefficients(surfactant_rows), columns=COEF_NAMES).assign(
                Configuration=name, surfactant=surfactant_rows.Surfactant.to_numpy(),
                surfactant_type=surfactant_rows.SurfactantType.to_numpy(), CMC=surfactant_rows.CMC.to_numpy()))
            if name == 'lser_free_slope_diagnostic':
                final[name]['slope_on_log10_Xa'] = float(model.beta[-1])
        output.mkdir(parents=True, exist_ok=True)
        _write_csv(output / 'oof_predictions.csv', lser_oof, identity)
        _write_csv(output / 'summary.csv', summary, identity)
        _write_csv(output / 'surfactant_lser_coefficients.csv', pd.concat(coefficients), identity)
        with artifacts.atomic_artifact(output / 'final_fit.json') as temporary:
            temporary.write_text(json.dumps({'identity': identity, **inputs, 'settings': _settings(),
                                             'development_rows': len(development), 'final': final},
                                            indent=2, default=str) + '\n')
        artifacts.record_cache(output / 'final_fit.json', identity)
    for name in FILES:
        artifacts.verify_signed_file(output / name, identity)
    result = {'output': str(output), 'summary': pd.read_csv(output / 'summary.csv').to_dict('records')}
    if not confirm_holdout:
        return result

    # Reserved holdout: scored once, after development tuning; never rescored.
    holdout_path = output / HOLDOUT_FILE
    if holdout_path.exists() or holdout_path.with_name(HOLDOUT_FILE + '.provenance.json').exists():
        raise ValueError(f'{holdout_path} already exists; the exploratory holdout is scored only once.')
    recorded = outputs.holdout.table('predictions.csv', dtype={'observation_id': str})
    holdout_ids = sorted(set(recorded.observation_id))
    if set(holdout_ids) & set(development_ids) or len(holdout_ids) + len(development_ids) != 459:
        raise ValueError('Holdout and development memberships do not partition the dataset.')
    responses, _ = _read_workbook(['row_id', 'MSR'], development_ids + holdout_ids)
    responses = responses.set_index('row_id').MSR
    development = observations(metadata, atlas, responses[development_ids])
    holdout = observations(metadata, atlas, responses[holdout_ids])
    rows = []
    for name in CANDIDATES:
        h = tune(name, development)
        predicted = CANDIDATES[name][0](h).fit(development).predict(holdout)
        rows.append({'Configuration': name, 'hyperparameter': h, 'n': len(holdout),
                     'RMSE': rmse(predicted - holdout.y),
                     'R2': 1 - np.sum((predicted - holdout.y) ** 2) / np.sum((holdout.y - holdout.y.mean()) ** 2)})
    _write_csv(holdout_path, pd.DataFrame(rows), _identity(inputs, holdout=True))
    result['holdout'] = rows
    return result


# ------------------------------------------------------------------ imported historical holdout
def import_holdout(output, source, provenance):
    """Store an already produced exploratory holdout table byte for byte, with its provenance.

    Used for the historical result of the unchanged original script; it is labelled as imported and
    never as an output of this implementation. provenance must describe the producing code,
    environment, settings and execution.
    """
    target = output / IMPORTED_HOLDOUT_FILE
    record_path = output / IMPORTED_HOLDOUT_RECORD
    if target.exists() or record_path.exists():
        raise ValueError(f'{target} already exists; an imported holdout is never replaced.')
    required = {'producing_code', 'producing_code_sha256', 'environment', 'settings', 'execution'}
    if not required <= set(provenance):
        raise ValueError(f'Imported holdout provenance requires {sorted(required)}.')
    data = Path(source).read_bytes()
    output.mkdir(parents=True, exist_ok=True)
    with artifacts.atomic_artifact(target) as temporary:
        temporary.write_bytes(data)
    record = {'origin': 'imported historical result; not produced by msr_qspr.lser',
              'file': IMPORTED_HOLDOUT_FILE, 'sha256': artifacts.file_sha256(target), **provenance}
    with artifacts.atomic_artifact(record_path) as temporary:
        temporary.write_text(json.dumps(record, indent=2, default=str) + '\n')
    return record


def verify_imported_holdout(output):
    record = json.loads((output / IMPORTED_HOLDOUT_RECORD).read_text())
    if record.get('sha256') != artifacts.file_sha256(output / IMPORTED_HOLDOUT_FILE):
        raise artifacts.InvalidArtifact('The imported exploratory holdout differs from its provenance record.')
    return record
