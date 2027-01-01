# Data provenance and rights

This repository contains the scientific code, dependency manifests, source references and checksums. The five study-specific inputs are supplied separately to authorized users. Reservoir decks, simulator source code, fonts, trained weights, field history, daily reports, test labels and predictions are excluded.

## Inputs

The seven URLs and SHA-256 digests in [sources.json](design/sources.json) are the download specification. Download with `python src/fetch.py` or supply a local mirror with the same relative paths using `python src/fetch.py --local <mirror>`. The script checks the original bytes, including the NOHYST archive, and extracts the model under `work/inputs/`. Use a fresh work directory if a download or extraction was interrupted.

* SPE9 uses the corner-point deck, grid and permeability files from [OPM/opm-tests, SPE9](https://github.com/OPM/opm-tests/tree/cae00057db5ca85159428c5fcd5e51d21ae0dcac/spe9). This is the SPE Ninth Comparative Solution Project model based on J. E. Killough (1995).
* Norne uses the SPE ATW 2013 NOHYST variant in [GeoEnergyIO.jl v1.2.3, Artifacts.toml](https://github.com/sintefmath/GeoEnergyIO.jl/blob/v1.2.3/Artifacts.toml), artifact `norne_nohyst`, tree `3c00109c0605d68efb151f3d4d94c8305fd30a06`. The deck is read through JutulDarcy. The historical restart at 1 July 2004 is reconstructed from 187 reports. Do not substitute a different Norne deck.
* [OPM/opm-tests, Norne](https://github.com/OPM/opm-tests/tree/2035476062f9c776687d679671f417fb1b5318c6/norne) supplies the fault include and legacy EGRID/INIT files for the static topology, region and non-neighbor connection checks. The legacy simulator's production predictions are not used as training or test labels.

## Study inputs supplied separately

For the exact experiment, request the five files below from the study authors. An authorized user with the original review package can extract just these paths from its top-level directory into the checkout. Preserve the original bytes and verify them with `python check_repository.py --inputs`. The entries in [LOCAL_INPUTS.sha256](LOCAL_INPUTS.sha256) identify the exact versions. The paths are ignored by Git.

| Local path | Purpose |
| --- | --- |
| `design/input/S.csv` | Original 16 SPE9 schedule designs, which the generator assigns to training and validation. |
| `design/input/N.csv` | Eight original Norne training schedules for the four target wells. |
| `design/input/bounds.csv` | Four well-specific rate ranges derived from the historical operating envelope. These values are study inputs. |
| `design/scalers_8.json` | Training-only means and standard deviations for the eight-schedule legacy fits, used after checking the recomputed statistics. |
| `design/benchmark.json` | Aggregate reference metrics for the optional post-run result check. Never used in training or prediction. |

The first three files suffice for schedule generation. The saved normalization statistics are required for the eight-schedule training branch. The reference metrics are needed only for `src/verify.py --results`. These inputs cannot be recovered from the checksums alone.

## Attribution and release review

The headers in SPE9_CP.DATA, NORNE_NOHYST.DATA and FAULT_JUN_05.INC identify **Copyright (C) 2015 Statoil**. They refer to the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/) for the database and the [Database Contents License 1.0](https://opendatacommons.org/licenses/dbcl/1-0/) for individual contents. See also the [OPM dataset notes](https://opm-project.org/?page_id=559). Retain the source notices. A software package license does not determine the terms for the data it reads.

Before any public release, review the attribution and share-alike conditions for the proposed use, including access to any derivative database and the notice required for produced works. The deck headers do not establish separate permission to redistribute each legacy binary reference file. This repository links to the upstream files and checks their hashes locally.

The authors must confirm rights to release the study code and any associated inputs, including derived rate ranges and aggregate statistics. Check relevant third-party notices and obtain approval for a code license before changing visibility. No new license is assigned here. Keep the study inputs and the generated `work/` directory outside version control.
