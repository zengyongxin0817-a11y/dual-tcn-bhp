# Data provenance and rights

This repository contains the scientific code, dependency manifests, source references and checksums. The five study-specific inputs are included in the checkout. Reservoir decks, simulator source code, fonts, trained weights, field history, daily reports, test labels and predictions are excluded.

## Reservoir inputs for the simulations

The seven URLs and SHA-256 digests in [sources.json](design/sources.json) are the download specification. Download with `python src/fetch.py` or supply a local mirror with the same relative paths using `python src/fetch.py --local <mirror>`. The script checks the original bytes, including the NOHYST archive, and extracts the model under `work/inputs/`. Use a fresh work directory if a download or extraction was interrupted.

* SPE9 uses the corner-point deck, grid and permeability files from [OPM/opm-tests, SPE9](https://github.com/OPM/opm-tests/tree/cae00057db5ca85159428c5fcd5e51d21ae0dcac/spe9). This is the SPE Ninth Comparative Solution Project model based on J. E. Killough (1995).
* Norne uses the SPE ATW 2013 NOHYST variant in [GeoEnergyIO.jl v1.2.3, Artifacts.toml](https://github.com/sintefmath/GeoEnergyIO.jl/blob/v1.2.3/Artifacts.toml), artifact `norne_nohyst`, tree `3c00109c0605d68efb151f3d4d94c8305fd30a06`. The deck is read through JutulDarcy. The historical restart at 1 July 2004 is reconstructed from 187 reports. Do not substitute a different Norne deck.
* [OPM/opm-tests, Norne](https://github.com/OPM/opm-tests/tree/2035476062f9c776687d679671f417fb1b5318c6/norne) supplies the fault include and legacy EGRID/INIT files for the static topology, region and non-neighbor connection checks. The legacy simulator's production predictions are not used as training or test labels.

## Study inputs in the repository

The files below are sufficient to regenerate the production designs, reproduce the eight-schedule normalization and check the main metrics. The [study checksums](design/STUDY_INPUTS.sha256) match the frozen files. Run `python check_repository.py --inputs` before generating plans.

| File | Origin and use |
| --- | --- |
| [S.csv](design/input/S.csv) | The original 16 SPE9 schedules, 25 producers and five stages per producer. A scrambled 125-dimensional Sobol design with seed 12032026 assigns the 16 rate levels between 100 and 1,500 STB/d. The eight training and eight validation schedules are selected in the generator. |
| [N.csv](design/input/N.csv) | The first eight Norne training schedules, four producers and three 60-day stages. A scrambled 12-dimensional Sobol design with seed 2026120501 samples the middle half of each rate interval. Values are rounded to six decimal places in Sm³/d. |
| [bounds.csv](design/input/bounds.csv) | Four study-specific Norne rate intervals, derived from the public benchmark controls and ECL 2014.2 summaries. The table holds only the endpoints. |
| [scalers_8.json](design/scalers_8.json) | Training-only means and population standard deviations for the 16 features in the original eight-schedule fits. The code recomputes and checks the statistics before using the archived values to preserve rounding. |
| [benchmark.json](design/benchmark.json) | Eight aggregate metrics for each reservoir and method at the primary budgets. The values are computed from the held-out scores after averaging over seeds and schedules. This file is used only for post-run checks. |

[The generator](design/generate.py) extends the original designs using the frozen seeds, verifies the splits and checks all five generated plan hashes. No further private file is needed.

## How the Norne rate intervals were derived

The source is the [OPM Norne benchmark at the pinned revision](https://github.com/OPM/opm-tests/tree/2035476062f9c776687d679671f417fb1b5318c6/norne). The [provenance record](design/bounds_sources.json) identifies the historical schedule, the ECL 2014.2 summary files and their SHA-256 hashes. These three files document the design basis. They are not additional runtime inputs.

For each target well, use positive oil targets from `WCONHIST` between 1 January 2004 inclusive and 1 July 2004 exclusive. Separately, take the first 180 calendar days beginning 1 January 2004 in the ECL 2014.2 output. Keep producing rows with WOPR above 10 Sm³/d and WBHP above 1 bar. Compute the linear 10th and 90th percentiles of each series in double precision. The lower endpoint is the larger of the two 10th percentiles. The upper endpoint is the smaller of the two 90th percentiles. All four intervals were checked against the frozen design.

The ECL summary is a simulator reference used to set the design range. The prediction targets come from the study's fine-grid simulations. The reference binary files, historical records and individual simulator results are not redistributed.

## Rights and attribution

The [MIT license](LICENSE) covers the author's original software and its documentation. Python and Julia dependencies are installed from their own distributions and retain their licenses. Fonts are supplied by the user under their own terms.

SPE9_CP.DATA, NORNE_NOHYST.DATA, BC0407_HIST01122006.SCH and FAULT_JUN_05.INC identify **Copyright (C) 2015 Statoil**. The model databases are available under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) with individual contents under the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/). See the [OPM dataset notes](https://opm-project.org/?page_id=559). The linked model files retain their original notices.

The [study data notice](design/NOTICE.md) specifies the terms for the author's data. The tables and the code for the transformations are supplied in machine-readable form. When reusing the data, retain the source and license notices, follow the ODbL share-alike and access terms for derivative databases, and include the attribution notice with produced works where applicable. The study does not grant separate redistribution rights for the upstream simulator binaries or reference files.
