# Reproducibility record

The checks below were performed on the reviewed source package using the original experiment archives. The repository contains the same scientific programs and the five study inputs. See [DATA_SOURCES.md](DATA_SOURCES.md) for provenance and [README.md](README.md) for commands.

## What was checked

| Stage | Evidence from the review |
| --- | --- |
| Input acquisition | All seven upstream files passed SHA-256 checks. |
| Schedule generation | The 304 schedules reproduced both rate tables, the split table, learning-curve plan and training budgets byte for byte. |
| SPE9 grid construction | The rebuilt models contained 9,000 fine and 2,340 coarse cells. Initial states, partitions, 6,489 coarse faces and 80 completion connections matched the relevant archived fields. The Julia serialization hashes differed. |
| Norne static construction | All three fine-grid exports matched. The 44,431 active cells formed 20,429 coarse cells. The partition, transmissibility, completion mapping and independent flux tables matched their archived SHA-256 digests, including the mapping for 504 completions. |
| Training inputs | The 192 training schedules reproduced the feature arrays, normalization statistics, coverage and 27 batch orders. |
| Refitting | With seed 17, both networks were trained at the eight-schedule and full budgets in each reservoir. All tensors in the eight refitted networks matched the corresponding archived weights exactly. |
| Prediction replay | Frozen weights reproduced the arrays for all 1,344 primary predictions and all 1,344 retrospective comparison files. The latter count covers 112 validation and test schedules, four methods and three seeds. These counts overlap. |
| Evaluation | The 55,968 main scores, 1,800 paired results, 448 validation rows, 26,936 comparison scores and 2,976 comparison intervals matched the archive. Floating-point tables were compared with absolute tolerance 1e-10 and relative tolerance 1e-11. |
| Classifier and matched controls | The 24 validation thresholds, 24 classification rows, 240 calibration bins, 4,608 matched reconstruction scores, 256 summaries and 384 paired rows matched the corresponding archived tables. |
| Figures | All 15 paper figures were rendered from the archived measurements and reproduced scores. The PDF page dimensions matched and the raster comparisons at 1.5× scale showed zero pixel differences. The supplementary calibration plot was also generated. The timing plot used archived measurements. |

## Submission proof

The figure replay in the table above refers to original artwork at commit 8daaa774dcc83a74dba60f3631e0be90cf62472b. The subsequent proof is a layout-only pass using PyMuPDF 1.28.0 and licensed Times New Roman. It reads the original PDF streams, preserves the source plots, and writes separate files. Input and output PDF byte hashes may differ across renderers and dates. The script checks the expected text structure and the full original label multiset.

- Figure 6 identifies the SPE9 minimum BHP (1,000 psia) and enlarges the labels. The Norne floor of 60 bara is below the two displayed pressure ranges.
- Figures 8, 9 and 12 enlarge small labels. Figure 10 uses larger switch-day labels and a leader at day 851. Figure 11 preserves matrix values and bar lengths while reducing the visual weight of the fills.
- Figure 13 separates panels and reduces marker and cap sizes. It retains the position of every marker relative to its own axes and both endpoints of each seed range.

The proof was compared with the archived manuscript figures. All original labels were retained. Vector paths for trajectories and uncertainty bands were checked against those originals. The matrix values, bar widths, marker positions relative to panel axes and seed-range endpoints were checked separately. This typography pass uses the frozen figures, without a new simulation, training run or evaluation.

## Study input checks

The two schedule files were compared with their frozen designs and their Sobol rate assignments were independently regenerated. The 2,000 SPE9 rows and 96 Norne rows matched. The four Norne operating intervals were checked against the historical control schedule and the ECL 2014.2 summary. The calculation used eight positive historical targets and 34 producing summary records per target well. Quantiles were evaluated in double precision.

The two sets of training-only feature means and standard deviations match the saved eight-schedule fits. The benchmark contains eight aggregate metrics per reservoir and method. All 32 values were recomputed from the archived scores. No test labels or individual predictions are included. The [five input hashes](design/STUDY_INPUTS.sha256) identify the exact files used for this check.

## Interpretation

The primary pressure metric uses well-days under native fine-grid oil-rate control. The evaluation computes an error for each schedule and seed, then averages with equal weights. The 96 independent schedules are the sampling units for the main comparisons. Predictions at different training budgets or seeds are repeated evaluations of those schedules.

The BHP classifier is evaluated against native fine-grid modes. The primary model always uses the 0.5 cutoff. The supplementary analysis chooses thresholds using only validation schedules and applies the same pressure reconstruction to each comparator. The two sets of results have separate interpretations. Norne's fine-grid BHP-control days occur only at B-2H. Other coarse-grid modes, including liquid-rate control, retain the coarse pressure and mode.

## Limits and local verification

The archive review did not rerun the Norne 187-report history or all 608 coarse and fine forecasts from scratch. It did not refit every budget and seed. The refit checks used the existing simulation outputs. The prediction replay used archived weights. The full workflow retrieves upstream reservoir files and installs the specified dependencies. The five study inputs are included. No archived simulator output or fitted model is required as a starting point.

The original CPU training environment used Python 3.10.11, PyTorch 2.11.0+cpu, NumPy 2.2.6, SciPy 1.15.3 and pandas 2.3.3. The Norne static calculations used Python 3.12.16 and the versions in `requirements-static.txt`. Using the training environment for these calculations changed the least significant digits. The original static environment restored the archived file hashes. The graphics replay used Matplotlib 3.10.8, PyMuPDF 1.28.0 and locally installed Times New Roman fonts.

Run `python check_repository.py --inputs` to verify the checkout and the five frozen study inputs. The quick test in `src/verify.py` checks synthetic inputs and generated plans. After the full workflow, `python src/verify.py --results` checks the aggregate benchmark and the direction of the pressure improvement for each held-out schedule. It does not establish that every regenerated weight or output is identical. Runtime depends on hardware, compilation, thread settings and batch starts.
