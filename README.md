# Multiwell bottomhole flowing pressure prediction using coarse-grid reservoir simulation and temporal residual learning

Given a production schedule, a coarse-grid reservoir simulation produces coupled well and completion histories. Two independently trained temporal convolutional networks (TCNs) estimate the correction to bottomhole flowing pressure (BHP) and the probability of BHP control. The correction applies only to well outputs. Each reservoir has its own trained networks.

This repository accompanies the manuscript. It includes all five study inputs needed to regenerate the experimental design and check the results. The reservoir models are retrieved from the sources in the [data guide](DATA_SOURCES.md). The [reproducibility record](REPRODUCIBILITY.md) describes which stages were rerun and which used archived outputs.

## Check the repository

From the repository root, run `python check_repository.py --inputs` with Python 3.10 or later. This checks the release manifest and compares the five included study inputs with their [frozen hashes](design/STUDY_INPUTS.sha256). No model dependencies or downloads are needed for this check.

## Generate schedules and check the networks

Use 64-bit Python 3.10.11 on a CPU. The generator reads the three CSV files in `design/input/`. Run commands from the repository root with assertions enabled. For a new run, start with a fresh checkout or an empty `work/` directory. The commands below use PowerShell 7. The scripts use paths relative to the repository.

```powershell
py -3.10 -m venv .venv
$py = (Resolve-Path .venv/Scripts/python.exe).Path
& $py -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = '3'
$env:MKL_NUM_THREADS = '3'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_DYNAMIC = 'FALSE'
$env:OMP_DYNAMIC = 'FALSE'
& $py design/generate.py
& $py src/verify.py
```

The generator writes five files to `work/plans/` and checks their hashes. The smoke test checks the package manifest, case splits, batch orders, network dimensions, causality, gradients, pressure units and control rules. Its synthetic inputs are for unit checks only. No trained models or simulation outputs are needed for these checks. The tests do not execute a reservoir simulation. The generated plans may be reused. To regenerate them independently, pass a new output directory to `design/generate.py`.

## Rebuild the models and reproduce the experiment

Use Julia 1.11.7 with the shared Julia manifest in `env/`. The reference stack uses JutulDarcy 0.4.0, Jutul 0.5.5 and GeoEnergyIO 1.2.3. The Norne static operator was generated with Python 3.12.16. Keep that environment separate from the training environment. See [data sources and rights](DATA_SOURCES.md) before downloading. A network connection is needed for package installation and upstream data retrieval unless these have been cached.

```powershell
py -3.12 -m venv .venv-static
$env:BHP_STATIC_PYTHON = (Resolve-Path .venv-static/Scripts/python.exe).Path
& $env:BHP_STATIC_PYTHON -m pip install -r requirements-static.txt
$env:JULIA = (Get-Command julia).Source
& $env:JULIA --startup-file=no --project=env -e 'using Pkg; Pkg.instantiate()'
& $py src/fetch.py
& $py src/simulate.py build SPE9
& $py src/simulate.py build Norne
```

SPE9 uses the original C2 grid (12 × 13 × 15), with fine-grid well indices. Norne uses the NOHYST model with a history restart, protected completions, fault and region boundaries, non-neighbor connections and local flow-based transmissibilities. The static Norne files are checked against `design/static_reference.json`. The hashes of serialized Julia objects in `design/snapshot_reference.json` are diagnostic only. Equivalent model fields can serialize differently. Do not load untrusted Julia snapshots or model weights.

A full run requires 608 forecasts across both grid resolutions, plus the Norne restart. The included `design/scalers_8.json` preserves the training statistics for the eight-schedule fits. The included `design/benchmark.json` is used only to check the final scores. Reserve substantial disk space for accepted time steps, layer histories and prediction arrays. Use one process per working directory. Stop if any command fails. A completed simulation can be reused by the same stage after its output manifest is checked. A partial run without `done.json` is not accepted. Use a fresh copy to retry a failed stage. For a single development case, use `python src/simulate.py development SPE9 --case S14` after the builds.

```powershell
& $py src/simulate.py development SPE9
& $py src/simulate.py development Norne
& $py src/pipeline.py train
& $py src/simulate.py test-coarse SPE9
& $py src/simulate.py test-coarse Norne
& $py src/pipeline.py predict
& $py src/simulate.py test-fine SPE9
& $py src/simulate.py test-fine Norne
& $py src/pipeline.py score
& $py src/verify.py --results
& $py src/pipeline.py timings
```

Training and validation precede test prediction. The test-fine stage checks the model and prediction locks. The 1,344 prediction files are 64 × 5 × 3 for SPE9 and 32 × 4 × 3 for Norne. The independent sample comprises 96 schedules. Each file represents one schedule, budget and seed. The main run produces `work/scores.csv`, `work/paired.csv`, `work/validation.csv` and timing tables. Repeated runs may differ in runtime and numerical precision. A mismatch reported by `--results` requires inspection. Never change thresholds or schedules to pass the check.

Run the retrospective controls after the main results have been locked. These steps do not select a different primary model.

```powershell
& $py src/pipeline.py train-controls
& $py src/pipeline.py predict-controls
& $py src/pipeline.py score-controls
& $py src/supplement.py
$env:BHP_FONT_DIR = (Join-Path $env:WINDIR 'Fonts')
& $py figures/render.py all
& $py figures/calibration.py
```

The plotting scripts require licensed Times New Roman regular, bold, italic and bold italic files. See `work/figures/` for the 15 main figures and underlying tables, and `work/supplement/` for calibration, thresholds, matched comparisons and paired intervals. `figures/render.py prepare` regenerates the data and `figures/render.py draw` renders the figures separately.

### Submission figures

The original scientific code and inputs are pinned at [8daaa77](https://github.com/zengyongxin0817-a11y/dual-tcn-bhp/commit/8daaa774dcc83a74dba60f3631e0be90cf62472b). The submission proof uses a separate vector editing step after the original plotting commands. To reproduce that step, supply the original Matplotlib PDFs in the first directory. Run it once on the original files, with a separate output directory.

    & $py figures/submission_proof.py work/figures work/submission_figures --font (Join-Path $env:BHP_FONT_DIR 'times.ttf')

The script writes revised PDFs and 600 dpi PNG previews for Figs. 6, 8, 9, 10, 11, 12 and 13. Use the other eight PDFs directly from the original rendering. The input is the vector artwork, so editing a set of existing original PDFs requires neither model fitting nor simulation. See [the scope of the checks](REPRODUCIBILITY.md#submission-proof).

## Study design and implementation

| Reservoir | Predicted wells | Days | Training budgets | Validation | Test | Pressure |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| SPE9 | 25 of 26 | 900 | 8, 16, 32, 64, 128 | 8 | 64 | psia |
| Norne | 4 of 36 | 180 | 8, 16, 32, 64 | 8 | 32 | bara |

* `design/generate.py` uses the original 16 S schedules, eight N schedules and four rate bounds. The nested scrambled Sobol blocks have fixed seeds in the script. Training uses S14, S13, S15, S09, S16, S02, S07, S03 followed by X01–X120, or N01–N08 followed by R01–R56. The remaining S schedules and D01–D08 are for validation. Y01–Y64 and T01–T32 are held out.
* `src/build_models.jl`, `src/static_upscaling.py` and `src/coarse_assemble.jl` implement grid construction. `src/spe.jl` and `src/norne.jl` run the original coupled black-oil solves. `src/qc.py`, `src/speqc.py` and `src/nqc.py` check report integrity, mass balance, completion fluxes and well storage.
* `src/features.py` and `src/prepare.py` use only coarse-grid inputs for prediction. The 16 channels comprise nine completion variables and seven well variables. The oil-rate control mode is denoted by ORAT. The completion variables include signed oil flow. Standardization uses training rows only. The eight-schedule branch checks the recomputed statistics before applying the stored training aggregates to preserve the original rounding. Only active connections contribute to the normalized static well-index weights.
* `src/network.py`, `src/networks.py` and `src/train.py` implement two independent 3,153-parameter TCNs. Each uses four causal convolutions with 16 channels, kernel size 3, dilations 1, 2, 4 and 8, ReLU and a linear head. The receptive field is 31 days. The pressure network minimizes the mean absolute error of the scaled fine-grid minus coarse-grid pressure residual. The classifier uses binary cross-entropy with logits. For Norne, both grids must be in ORAT or BHP control for a row to enter training.
* Seeds are 17, 29 and 43. Each network uses Adam at 0.003, 30 rounds, batches of 10 complete well histories and 25 × budget draws per round. SPE9 uses a permutation. Norne uses repeated permutations truncated to the same number of draws. The 600-update checkpoint is for the fixed-update validation comparison. The final weights are used in the test.
* For ORAT/BHP, recover the pressure residual using 100 psi or 6.894757293168361 bar. Enforce the lower bound of 1,000 psia for SPE9 or 60 bara for Norne. A probability of at least 0.5 selects BHP control and assigns the minimum pressure. Otherwise use ORAT and the clipped pressure. Other coarse modes retain their original mode and pressure. Norne's fine-grid BHP days occur only at B-2H.
* `src/metrics.py`, `src/score.py` and `src/paired.py` use native fine-grid ORAT days for the primary pressure metrics. Each schedule is scored separately. Average over seeds and schedules, not over pooled well-days. Paired bootstrap uses 20,000 schedule resamples, seeds 20261204 and 20261205. Misses use true BHP days as denominator, false alarms use non-BHP days and disagreement uses all target well-days.
* A is the raw coarse model. B uses a same-day MLP, C a well-only TCN, D the pressure network alone and E both TCNs. The original B–D mode rule uses a pressure margin equivalent to 1 psi. The main B–D pressure scores use the clipped residual prediction without a forced reset. The supplementary reconstruction resets BHP-classified days to the floor. The separate retrospective comparison minimizes overall mode disagreement on validation alone for each method and seed, then applies the common pressure reconstruction. The primary E result uses 0.5 throughout. The well/day baseline uses training frequencies only.
* The online cost includes the coarse simulation, feature assembly, normalization and inference for one model pair. The reported means exclude the first schedules of the archived timing batches, Y01, Y47, Y48 and T01. Reproducing the historical exclusions does not recreate the original hardware or batch starts. The risk ranking uses the share of predicted BHP-control days and a lowest-quartile shortlist. It is a retrospective screening exercise.

## Comparison with the archived results

The [benchmark](design/benchmark.json) contains the frozen aggregate metrics. The result check compares the regenerated coarse-grid and dual-TCN metrics against those values. The benchmark is used only after scoring. See [verification notes](REPRODUCIBILITY.md) for exactly what was checked, including the distinction between fitting and replaying archived weights. The primary mean ORAT MAE falls from 275.870 to 44.503 psi for SPE9 and from 3.728 to 0.739 bar for Norne. These checks use the 64 and 32 held-out schedules, respectively, with equal weighting of the three seeds.

## License and data attribution

The author's original software and its documentation are available under the [MIT License](LICENSE). Dependencies and third-party materials retain their own terms. The study data have separate terms in the [data notice](design/NOTICE.md).

The SPE9 and Norne source databases are credited to Statoil (2015) in the model headers. They are available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) with contents under [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). See [data sources and derivations](DATA_SOURCES.md) for the upstream versions, use of the Norne reference summaries, and attribution for derived data and study outputs.
