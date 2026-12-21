# Multiphase reactive transport image segmentation

Yuxin Cheng’s V8-closed workflow segments rock, CO₂ and brine in time-lapse
micro-CT images from the Ketton limestone co-injection experiments. It tracks
which pores formed through dissolution and measures connected porosity along
the sample.

The workflow starts with registered, cropped greyscale images. The experimental
data will be shared separately on Zenodo. This repository contains code,
configuration and tests only. It includes no experimental scans, sample masks,
phase labels or historical voxel counts.

## Getting started

Use 64-bit Python 3.12 in a fresh virtual environment. Run these commands from
the repository root. The study uses NumPy 2.2.6 and SciPy 1.14.1.

~~~sh
python -m pip install -r requirements.txt
python -m unittest discover -v
~~~

The tests work without experimental data. A small synthetic cylinder exercises
mask construction, two time intervals, nominal and bootstrap estimates, the
saved phase labels and the connected-porosity audit. These checks establish
software consistency. Reproducing the experimental results requires the scans.

## Run a sample

After placing the images under `data/Q2/`, verify the inputs and run the nominal case.

~~~sh
python run.py check Q2 --data data
python run.py run Q2 --data data --rid 0 --output Q2_r00
~~~

For a full run, use a new output directory with an existing parent and at least
300 GiB free in addition to the inputs. Run one sample and one realisation at
a time. If a run stops early, preserve the failed directory for diagnosis and
choose a fresh output directory for the next attempt.

## Inputs

settings.py defines the original filenames, sample grids, chronological order and seeds. Use data/Q1, data/Q2 or data/Q3. Each sample requires its aligned dry and brine-saturated reference images, a binary sample mask and all reactive scans. The mask can be reconstructed from the reference images. Existing phase labels are never needed.

| Sample | Experiment | Total flow (mL/min) | Reactive scans for fitting |
|---|---|---:|---:|
| Q1 | Exp4 | 0.15 | 14 |
| Q2 | Exp1 | 0.30 | 7 |
| Q3 | Exp3 | 1.00 | 8 |

The temporal fit uses the entire sequence. Include Q1 through 28 h and Q3 through 8 h even though the paper analyses earlier endpoints. Do not fill missing scans by interpolation.

Use uncompressed little-endian Avizo .am files with uint16 intensities and a uint8 sample mask (0 outside, 1 inside). Reactive scans may also be headerless uint16 little-endian files named Q2_1.raw, Q2_2.raw and so on, starting at 1 in the order given in settings.py. Array order is Z, Y, X with shape 1923 by 1328 by 1328 and X fastest. Original .am names take precedence. The driver checks dimensions and file sizes. Check scan identity and orientation against the data record before running.

For alternative names, copy [paths.example.json](paths.example.json) to
`paths.json`, edit the paths and replace `--data data` with
`--manifest paths.json`. Keep all the keys for the selected sample.
Relative paths resolve against the manifest directory. RAW files have no
header. Their byte order, orientation and scan identity need independent checks.

The `check` command reads the mask to verify binary labels and nonempty
cross-sections. This prevents undefined per-slice porosities. Each AM file
must declare an uncompressed lattice at `@1` and explicit little-endian encoding.

## Optional mask construction

~~~sh
python build_mask.py Q2 --dry data/Q2/Exp1.dry.third_crop.V8.am --wet data/Q2/Exp1.saturated.third_crop.V8.am --output mask_Q2
~~~

Allow more than 8 GiB of free workspace. Copy the final
`*.common-core.*.labels.am` file to the sample folder under its configured
name. Keep the intermediate `intersection.am` out of the input set.

## Workflow and outputs

1. Segment initial rock and pore space using dry and wet scans with local greyscale normalisation.
2. Normalise reactive scans against the wet reference. Filter 3-D candidate components using 26-connectivity.
3. Estimate each voxel's dissolution onset across the full series. Select the irreversible sequence with the fewest disagreements, preferring later onset in a tie.
4. Identify CO2 and brine within the resulting pores using local greyscale evidence and face-connected components.
5. Check phase closure, temporal consistency and connected porosity. Review counts.csv, run.json, the calibration diagnostics and QC_logs. A completed run writes verified.json.

Use --rid 0 for the nominal segmentation. Use 1 to 5 for paired block-bootstrap sensitivity runs, each with its own output directory. The weights are shared across all scans of each sample and realisation.

Three-phase outputs use 0 for the exterior, 1 for rock, 2 for CO2 and 3 for brine. Six-phase outputs use 2 and 3 for CO2 and brine in initial pores, and 4 and 5 for the same fluids in newly dissolved pores.

## Inspect the results

| Output | What to check |
|---|---|
| `run.json` | Scan paths, sizes and modification times, software hash, seed and versions |
| `counts.csv` | Six label counts per interval, including the exterior |
| `results/<interval>/` | Three-phase and six-phase Avizo labels, component summaries and calibration diagnostics |
| `QC_logs/full_series_audit.json` | Nested pore geometry, dissolved volume and porosity profiles |
| `verified.json` | Completion marker after the on-disk label and full-series checks |

The driver reads back both saved volumes, checks the six-label counts and
verifies the mapping `[0, 1, 2, 3, 2, 3]` voxel by voxel. For strict connected
porosity, the workflow opens the pore mask by one voxel with six neighbours,
then keeps face-connected components of at least 10,000 voxels that touch
both Z faces with at least 64 voxels each.

The numerical modules in `src/` retain the archived V8-closed implementation.
The driver checks file encodings, manifests, mask contents and saved outputs.
Review any recorded calibration warnings before interpreting a run.
The logs contain local file paths and should remain with the data.
