# V8-closed numerical modules

Run the commands in the [project guide](../README.md) from the repository root. The Python modules here retain the archived segmentation implementation.

| Stage | Modules |
|---|---|
| Input and mask | `am_io_register_V8.py`, `mask.py` |
| Initial pore space | `pilot_common_V8.py`, `initial_state_common_V8.py` |
| Reaction and fluid evidence | `reaction_pilot_common_V8.py`, `fluid_evidence_V8_closed.py`, `closed_common.py` |
| Connected components | `components_exact_V8.py` (26 neighbours), `components_V8_closed.py` (6 neighbours) |
| Time series and paired bootstrap | `full_series_ensemble.py`, `uncertainty_test1.py` |
| Porosity profiles | `porosity_dry_wet_V8.py` |
