# msr-qspr

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24464885.svg)](https://doi.org/10.5281/zenodo.24464885)
[![Article](https://img.shields.io/badge/article-pending-lightgrey)](#)
[![License: MIT](https://img.shields.io/badge/code-MIT-yellow.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightblue.svg)](data/LICENSE.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](environment.yml)
[![Streamlit app](https://img.shields.io/badge/app-Streamlit-FF4B4B.svg)](#prediction-application-and-screening)

<p align="center">
  <img src="msr_qspr/ui/appgif.gif" alt="MSR Estimator application: name-based input, estimate, applicability and interpretation tabs" width="900">
</p>

`msr-qspr` predicts the molar solubilization ratio (MSR, mol/mol) of hydrophobic
organic contaminants in aqueous surfactant solutions, for preliminary surfactant
screening in surfactant-enhanced aquifer remediation (SEAR). The response is
`log10(MSR)`.

The workflow compares quantitative structure–property relationship (QSPR)
procedures under grouped, leakage-safe validation, selects and interprets one
model, and assesses its applicability, uncertainty and reserved-holdout
performance. The selected model is then used for surfactant screening: ranking
candidates, estimating laboratory testing effort and the benefit of offset
recalibration, mapping predicted capacity across the dataset chemistry, and
translating capacities into idealized equilibrium surfactant demand. The
workflow also includes an exploratory comparison with physics-structured LSER
models. A local application provides predictions with applicability and
interpretation.

This repository contains the code and the complete scientific inputs of the study:

> Jara-Elizeche, J. M., Santos, A., Romero, A., Lorenzo, D. *Predicting molar
> solubilization ratios for resource-efficient surfactant selection in aquifer
> remediation.* DOI: pending.

## Repository contents

| Path | Contents |
| --- | --- |
| `msr_qspr/` | Workflow package, command-line interface and prediction application |
| `data/msr_dataset.xlsx` | Curated dataset: 459 MSR observations from 67 literature sources |
| `data/abraham/` | Abraham solute descriptors of all 52 contaminants and their provenance |
| `data/screening/` | Screening case inputs (the phenanthrene case of the article) |
| `environment.yml`, `requirements.txt` | Pinned Python 3.12 environment |
| `LICENSE`, `data/LICENSE.md`, `data/abraham/LICENSE.md` | Software (MIT), MSR dataset (CC BY 4.0) and Abraham-descriptor (third-party) terms |
| `CITATION.cff` | Citation metadata |

## Installation

From the repository root, create the Python 3.12 environment:

```bash
conda env create -f environment.yml
conda activate msr-qspr
python -m pip install -e . --no-deps
```

Alternatively, use Python 3.12 and a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The exploratory LSER comparison (`explore-lser`) additionally needs PyTorch,
which prediction, screening, the application and `report` never import:

```bash
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
```

Run all commands from the repository root. The installed `msr-qspr` command is
equivalent to `python -m msr_qspr`; use `python -m msr_qspr <command> --help`
for stage-specific options.

## Scientific workflow

### Dataset and molecular descriptors

**MSR dataset.** The curated workbook `data/msr_dataset.xlsx` contains the 459
observations in the `full_dataset` sheet, with molecular structures,
reference critical micelle concentrations (CMC), aqueous contaminant
solubilities, temperature metadata, source locations and a numbered
bibliography. Stable row IDs identify observations, and the workflow verifies
the workbook's SHA-256 before use. Measurements span heterogeneous assay
conditions, and nominal molecular graphs may approximate commercial materials.
Reference properties need not match the assay conditions. Temperature is
recorded but not used as a predictor.

**Abraham solute descriptors.** `data/abraham/descriptors.csv` holds the
descriptors E, S, A, B and V of every contaminant in the dataset, and
`data/abraham/provenance.csv` records the source of each row: 49 contaminants
from the UFZ-LSER compilation for CompTox users (2017), 2 UFZ-LSER QSPR
predictions, and 1 literature estimate (Tülp et al., 2008). The
`source_file` and `source_xlsx_row` columns refer to the UFZ-LSER export used
during curation. Both files are verified by SHA-256 before use; a different
directory can be supplied with `MSR_ABRAHAM_DIRECTORY`.

Please cite the original sources when reusing the data: the literature sources
listed in the workbook bibliography for MSR values; for Abraham descriptors, the
UFZ-LSER database (Ebert et al., *LSERD*, Zenodo, 2026,
[doi:10.5281/zenodo.22109107](https://doi.org/10.5281/zenodo.22109107)) and
Tülp et al. (2008), *Environ. Sci. Technol.* 42, 2034–2040,
[doi:10.1021/es702473f](https://doi.org/10.1021/es702473f).

### Model development and grouped validation

Twelve candidate procedures progress from reference properties to descriptor-rich
and physically informed models:

| Candidates | Representation | Estimators |
|---|---|---|
| `property_linear` | log CMC and log aqueous solubility | linear regression |
| `molecular_ridge`, `molecular_gb` | ranked molecular descriptors | Ridge, gradient boosting |
| `enriched_rf`, `enriched_gb`, `enriched_xgb` | ranked descriptors with CMC and solubility | random forest, gradient boosting, XGBoost |
| `physicochemical_ridge`, `physicochemical_gb` | eight compact physicochemical predictors | Ridge, gradient boosting |
| `solubility_anchored_gb` | compact predictors with a solubility anchor | gradient boosting |
| `abraham_anchored_ridge`, `abraham_anchored_gb` | compact predictors, Abraham descriptors and anchor | Ridge, gradient boosting |
| `abraham_hybrid_gb` | compact predictors, Abraham descriptors and anchor | Ridge-initialized gradient boosting |

The compact panel contains contaminant and surfactant molecular weight, SLogP and
topological polar surface area, CMC (mol/L) and aqueous solubility (g/L).
Ranked procedures select from 2D contaminant and surfactant descriptors and six
contaminant–surfactant pair descriptors. The solubility anchor fits
`log10(MSR) - beta * s`, with `s = log10(WaterSolubility / Cont_MW)` the log10
molar solubility after training-median imputation, and restores `beta * s` at
prediction; `beta` is tuned over {0, 0.5, 1}. Surfactant counterions are removed
before descriptor calculation.

A target-blind grouped split reserves 69 observations from 12 complete
surfactant groups for final evaluation and leaves 390 for development. Grouped
outer validation assesses unseen surfactants and unseen contaminants over three
repetitions each, with one complementary unseen-study repetition; each has five
outer folds. Tuning uses three surfactant-grouped and three contaminant-grouped
folds within each training partition. Imputation, descriptor selection and
tuning are fitted on training data only. Candidate selection minimizes the
worst relative deterioration in error across the two chemical axes. The
selected procedure is refitted on all development observations and scored once
on the reserved holdout.

### Interpretation and target randomization

SHAP values attribute the fitted model's predictions on the development
observations; for anchored models, the imposed solubility offset is reported
separately from the learned contributions. Target randomization reruns the
selected procedure on permuted development responses with the same grouped
splits.

### Applicability and uncertainty

Applicability assessment combines fitted input-space support, the training
response range and cross-fitted local error. Input-space support uses the
model's own fitted, training-standardized coordinates, grouped into contaminant,
surfactant and pair blocks of equal total weight, and compares each query with
the nearest training chemical groups against a training-derived threshold.
Queries whose inputs had to be imputed are marked incomplete rather than inside
the domain.

Empirical prediction intervals are calibrated from absolute cross-validated
residuals within each validation scenario and applicability stratum. Their
coverage is assessed with the evaluated support group excluded from
calibration and on the reserved holdout predictions. Signed residuals are used
to examine the between-publication share of error variance and error by assay
temperature.

### Surfactant ranking and laboratory testing effort

Ranking ability is assessed separately from overall error: for each contaminant,
surfactants are ranked by unseen-contaminant cross-validated predictions and
compared with the observed order (within-contaminant Spearman correlation and
top-three agreement). Laboratory testing effort is the probability of reaching
the best or a top-three surfactant within n tests in predicted versus random
order. Offset recalibration corrects a contaminant's absolute MSR from k
reference measurements and is compared with uncalibrated predictions on the same
remaining observations.

### Prediction atlas

The atlas (`atlas`) predicts every dataset contaminant × active surfactant
structure (5,356 pairs) with MSR, WSR, applicability, measured-pair markers and
the development observations of its class combination. It stores no measured
MSR values; analyses that need them read the verified workbook. `report`
derives the variance decomposition, class-combination coverage and the
departure from additivity on measured pairs (the same contaminant + surfactant
model fitted to observed means and to predictions).

### Screening example and equilibrium surfactant demand

The phenanthrene case ranks ten dataset surfactants never measured with
phenanthrene by predicted MSR and weight solubilization ratio (WSR), each with
its applicability status. `report` translates each saved case into an
idealized equilibrium demand (total surfactant mass and flushing volume for
1 t of contaminant at 10 g/L surfactant, with the case's own CMC values).

### Exploratory LSER comparison

`explore-lser` evaluates micelle–water partitioning models with Abraham
coefficients (single, surfactant-dependent linear or neural, a
gradient-boosting hybrid and a free-slope diagnostic), cross-validated on the
selected model's outer folds with their own inner tuning. These candidates are
exploratory: they are not part of the candidate comparison and cannot change
the selected model.

## Reproducing the study

The study is reproduced by running the complete computational workflow from
`data/`. Because the model comparison alone requires several hundred CPU-hours,
the published computational results provide a practical alternative that
rebuilds the tables and figures without repeating the expensive computations.

### Complete computational workflow

Check input integrity and the grouped partitions, and list the computational
work units, without fitting any model:

```bash
python -m msr_qspr verify
python -m msr_qspr plan
```

Every stage writes signed outputs under `--artifacts DIR` (default
`./artifacts`) and verifies the outputs it depends on: their checksums, the
selected model, the fitted bundle and the input data. A stage refuses to write
over incompatible outputs.

The stages below reproduce the study from `data/`. They are listed in dependency
order; the right-hand column names what each stage needs.

| Command | Cost | Requires |
|---|---|---|
| `python -m msr_qspr verify` | seconds | `data/` |
| `python -m msr_qspr characterize` | minutes; reads all 459 responses, including the reserved holdout | `data/` |
| `python -m msr_qspr compare` | **several hundred CPU-hours** | `data/` |
| `python -m msr_qspr aggregate` | minutes | all `compare` units |
| `python -m msr_qspr select` | seconds | `aggregate` |
| `python -m msr_qspr fit` | expensive (tuning and refit) | `select` |
| `python -m msr_qspr interpret` | expensive (SHAP, permutation importance) | `fit` |
| `python -m msr_qspr reliability` | moderate | `select` |
| `python -m msr_qspr randomize --permutations 99` | **expensive** | `select` |
| `python -m msr_qspr holdout --confirm-holdout` | minutes; scores the reserved holdout once | `fit` |
| `python -m msr_qspr screen ... --save phenanthrene` (below) | seconds | `fit` |
| `python -m msr_qspr atlas` | minutes | `fit` |
| `python -m msr_qspr explore-lser` | ~1 CPU-hour, parallel (`MSR_N_JOBS`) | `aggregate`, `atlas`; PyTorch |
| `python -m msr_qspr explore-lser --confirm-holdout` | as above; scores the exploratory candidates once on the reserved holdout | `holdout` |
| `python -m msr_qspr report` | minutes; writes tables and figures to `artifacts/<stage>/tables/` and `figures/` | completed stages |

`compare` and `randomize` split into independent work units for parallel
execution on any scheduler:

- `compare --scenario S --repetition R --outer-fold F --candidate C` runs one
  candidate × outer-fold unit; `plan` lists every unit as JSON without reading
  data. Scenarios are `unseen_surfactant`, `unseen_contaminant` and
  `unseen_study`.
- `randomize --permutation K --scenario S --repetition R` runs one target
  randomization unit (permutations `0` to `N-1`; three repetitions for the
  chemical axes, one for `unseen_study`); `randomize --permutations N
  --aggregate` then publishes metrics from all verified units.

When running units concurrently from one Python process, start workers with
the `forkserver` or `spawn` method rather than `fork`. `report` builds every output whose
verified inputs exist, records the others as missing in `artifacts/INDEX.md`,
and reports `incomplete` until every required output is built.

### From the published computational results

Download the [computational results](https://doi.org/10.5281/zenodo.25184762)
that accompany this software and check the archive checksum shown on the
record before loading the fitted model. Extract the archive into the
repository root so that `artifacts/index.json` is at `./artifacts/index.json`;
its `data/` files are identical to the software copies. With the environment
above installed, run:

```bash
python -m msr_qspr report
```

This verifies the saved inputs and rebuilds the tables and quantitative
figures of the article. It uses the supplied fitted model, atlas and recorded
evaluation results. It does not fit models, rerun atlas inference, score the
holdout, or require PyTorch. A full reproduction ends with
`"status": "complete"` and `Report complete: 49 of 49 required outputs built`,
which `artifacts/INDEX.md` also records. Any other state is not a successful
reproduction: `incomplete` lists the required outputs that could not be built,
`failed` lists outputs whose inputs are invalid, and `report --stage` runs are
`partial`. `incomplete` and `failed` exit with a non-zero code. The results
archive's README describes the supplied files and their provenance. Run on a
copy if you need to preserve the exact archived figure and index bytes.

## Prediction application and screening

The application and `screen` need a fitted prediction bundle. Fit one with the
workflow above, or extract the published computational results as described
above, then start the local prediction application:

```bash
python -m msr_qspr app
```

`python -m msr_qspr screen` ranks a CSV of candidate surfactants (`surfactant`,
`smiles`, `cmc` in mol/L; optional `surfactant_type` and `molecular_weight`) for
one contaminant by predicted MSR and weight solubilization ratio (WSR), with
applicability information. Pass `--save NAME` to retain a case for the report;
an existing case cannot be overwritten. When set, the `MSR_BUNDLE_DIR`
environment variable selects another bundle for both `app` and `screen`. The
phenanthrene case of the article is regenerated with:

```bash
python -m msr_qspr screen --contaminant-smiles 'C1=CC=C2C(=C1)C=CC3=CC=CC=C32' \
    --water-solubility 0.0011 --contaminant-type PAHs --contaminant-name Phenanthrene \
    --surfactants data/screening/phenanthrene_surfactants.csv --save phenanthrene
```

Predicted MSR is an equilibrium solubilization capacity at reference
conditions, not a prediction of aquifer remediation performance. Supply CMC
values appropriate to the material and assay; a blank CMC uses the fitted
training-median imputation and is flagged in the applicability output. WSR uses
the molecular weight of the full supplied contaminant SMILES and, for the
surfactant, the supplied molecular weight if present, otherwise the full
supplied SMILES. This mass basis can differ from the main organic fragment used
for molecular descriptors, especially for salts.

Contaminants are matched to the curated Abraham table by structure, name or CAS
number. A structure with more than one unspecified stereocentre (for example
γ-hexachlorocyclohexane, CAS 58-89-9) resolves only through its curated name or
CAS number when the submitted structure matches the recorded graph. Uncurated
contaminants receive training-median imputation and an explicit status that
marks applicability as incomplete; an optional descriptor provider can supply
labelled estimates during prediction.

## Outputs and computational provenance

Outputs are written under `artifacts/`:

| Location | Contents |
| --- | --- |
| `characterization/` | Descriptive figures, tables and report |
| `comparison/` | Comparison metrics, diagnostics and selected model |
| `final_model/` | Fitted prediction bundle |
| `interpretation/`, `reliability/` | Selected-model interpretation and applicability results |
| `y_randomization/`, `holdout/` | Negative control and reserved evaluation |
| `screening/cases/`, `screening/atlas/` | Saved screening cases and the prediction atlas |
| `exploratory_lser/` | Exploratory LSER predictions, summaries, coefficients and holdout results |
| `<stage>/tables/`, `<stage>/figures/` | Report outputs |
| `INDEX.md`, `index.json` | Report index with output and source checksums |
| `workspace/` | Worker outputs, checkpoints and caches |

Run metadata record settings, seeds, input checksums, software versions and code
hashes, and every reused output is checked against them. The artifact indexes
and signed provenance records of the published computational results identify
the software revision and environment that produced each output. Keep the
numerical environment and thread settings consistent when resuming a run.
Inspect a run without fitting using `python -m msr_qspr progress`. Every stage
accepts `--artifacts DIR` (default `./artifacts`) and `--workspace DIR` (default
`<artifacts>/workspace`) to choose output locations.

## Citation

Please cite the software version you used and, when used, the
[computational results](https://doi.org/10.5281/zenodo.25184762). Every
software version has its own DOI in the
[software record](https://doi.org/10.5281/zenodo.24464885), and `CITATION.cff`
gives the DOI of this version. Also cite the associated article when published.

## License

The software is distributed under the [MIT license](LICENSE). The MSR dataset
(`data/msr_dataset.xlsx`) is distributed under the
[Creative Commons Attribution 4.0 International license](data/LICENSE.md). The
Abraham descriptors in `data/abraham/` are third-party values redistributed
under the terms of their original sources and are not covered by the CC BY 4.0
license; see [`data/abraham/LICENSE.md`](data/abraham/LICENSE.md).
