# HXL-GridNet++ (revised, leakage-free) — code for ISI_46021

Reproduces every result of the revised manuscript.

1. Place the data next to the scripts:
   - `Dataset-Indore/Indore_2023_2024_2025_Combined.xlsx`
   - `Dataset-Mhow/JAN 2023 APRIL 2025 MHOW DATASET.xlsx`
   (or set the environment variables `INDORE_FILE` and `MHOW_FILE`).
2. `pip install -r requirements.txt`
3. `mkdir Results Figures && python run.py`  -> `Results/results.json`, prediction CSVs (about 25 min on 2 CPU cores)
4. `python figures.py` -> PNG figures and the editable `HXL-GridNet++_Figures_Editable.pptx`

Files
- `clean.py`     harmonisation and admissibility filter (Section 3.3, Eq. 5-6)
- `features.py`  leakage-free features for Task N (billing-close nowcast) and Task F (one-month-ahead)
- `run.py`       tuning on monthly folds, out-of-fold ensemble integration, benchmarks, Wilcoxon tests,
                 ablation, rolling-origin seasonal evaluation, conformal coverage, risk layer, TreeSHAP
- `figures.py`, `diagrams.py`  figures (PNG + native editable PowerPoint charts and shapes)

No test-partition information is used for any selection decision; random seed 42.
