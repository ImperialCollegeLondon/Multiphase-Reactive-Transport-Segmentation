# V8-closed | Micro-CT phase segmentation

Python implementation for the Ketton limestone co-injection experiments.
This code starts from registered, cropped greyscale images. The author will share the experimental data separately on Zenodo. No scans, masks, phase labels or historical voxel counts are included.

## Getting started

Use 64-bit Python 3.12. Run these commands from the directory containing run.py.

~~~sh
python -m pip install -r requirements.txt
python test_workflow.py
python run.py check Q2 --data data
python run.py run Q2 --data data --rid 0 --output Q2_r00
~~~ 

The tests require no CT data. For a full run, use a new output directory with an existing parent and at least 300 GiB free. Run one sample and one realisation at a time.

## Inputs

settings.py defines the original filenames, sample grids, chronological order and seeds. Use data/Q1, data/Q2 or data/Q3. Each sample requires its aligned dry and brine-saturated reference images, a binary sample mask and all reactive scans. The mask can be reconstructed from the reference images. Existing phase labels are never needed.

| Sample | Experiment | Total flow (mL/min) | Reactive scans for fitting |
|---|---|---:|---:|
| Q1 | Exp4 | 0.15 | 14 |
| Q2 | Exp1 | 0.30 | 7 |
| Q3 | Exp3 | 1.00 | 8 |

The temporal fit uses the entire sequence. Include Q1 through 28 h and Q3 through 8 h even though the paper analyses earlier endpoints. Do not fill missing scans by interpolation.

Use uncompressed little-endian Avizo .am files with uint16 intensities and a uint8 sample mask (0 outside, 1 inside). Reactive scans may also be headerless uint16 little-endian files named Q2_1.raw, Q2_2.raw and so on, starting at 1 in the order given in settings.py. Array order is Z, Y, X with shape 1923 by 1328 by 1328 and X fastest. Original .am names take precedence. The driver checks dimensions and file sizes. Check scan identity and orientation against the data record before running.

For alternative names, replace --data data with --manifest paths.json. The JSON file should map each sample ID to its file keys and paths, following the files dictionary in settings.py. Relative paths resolve against the manifest directory.

## Optional mask construction

~~~sh
python build_mask.py Q2 --dry data/Q2/Exp1.dry.third_crop.V8.am --wet data/Q2/Exp1.saturated.third_crop.V8.am --output mask_Q2
~~~

Place the final common-core mask in the sample folder under its configured name. The intermediate intersection.am is not the final mask.

## Workflow and outputs

1. Segment initial rock and pore space using dry and wet scans with local greyscale normalisation.
2. Normalise reactive scans against the wet reference. Filter 3-D candidate components using 26-connectivity.
3. Estimate each voxel's dissolution onset across the full series. Select the irreversible sequence with the fewest disagreements, preferring later onset in a tie.
4. Identify CO2 and brine within the resulting pores using local greyscale evidence and face-connected components.
5. Check phase closure, temporal consistency and connected porosity. Review counts.csv, run.json, the calibration diagnostics and QC_logs. A completed run writes verified.json.

Use --rid 0 for the nominal segmentation. Use 1 to 5 for paired block-bootstrap sensitivity runs, each with its own output directory. The weights are shared across all scans of each sample and realisation.

Three-phase outputs use 0 for the exterior, 1 for rock, 2 for CO2 and 3 for brine. Six-phase outputs use 2 and 3 for CO2 and brine in initial pores, and 4 and 5 for the same fluids in newly dissolved pores.

This edition checks internal consistency without comparing against private reference counts. The segmentation functions in src are unchanged from the archived workflow.
