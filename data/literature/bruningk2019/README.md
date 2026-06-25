# Brüningk 2019 Digitized Observations

## Source

- Paper: Brüningk SC et al. (2019), *A cellular automaton model for spheroid response to radiation and hyperthermia treatments*
- DOI: `10.1038/s41598-019-54117-x`
- Image source used here:
  - `source_fig5A.png`
  - `source_fig6.png`

## What is in this folder

- `metadata.json`
  - extraction metadata and per-panel point counts
- `extracted/all_points.csv`
  - all digitized observation points in one table
- `extracted/fig5_untreated_growth.csv`
  - Figure 5A untreated growth points
- `extracted/fig6_top.csv`
  - Figure 6 top-row points: `10 Gy`, `5 Gy`, `2 Gy`
- `extracted/fig6_middle.csv`
  - Figure 6 middle-row points: `240 CEM43`, `80 CEM43`, `40 CEM43`
- `extracted/fig6_bottom.csv`
  - Figure 6 bottom-row points: `2 Gy + 160 CEM43`, `2 Gy + 80 CEM43`, `2 Gy + 40 CEM43`
- `review_overlays/*.png`
  - panel-level review images with numbered detected points

## Current reliability

- This is a semi-automatic digitization from screenshots, not publisher raw data.
- `y_sem_um` is still empty in this version.
- The current extraction is suitable for:
  - replacing hard-coded estimated observation arrays
  - making `R²` inputs traceable and reviewable
  - first-pass calibration and qualitative/relative comparison
- The current extraction is not yet ideal for:
  - publication-grade absolute fitting claims
  - uncertainty analysis that depends on true experimental SEM/error bars

## Review status

- Better aligned groups:
  - `80 CEM43`
  - `2 Gy + 80 CEM43`
  - `240 CEM43`
  - `2 Gy + 160 CEM43`
  - `10 Gy`
  - `2 Gy`
- Still worth a final manual glance before formal benchmarking:
  - `Control`
  - `5 Gy`
  - `40 CEM43`
  - `2 Gy + 40 CEM43`

## Suggested next step

1. Load `extracted/all_points.csv` in `run_v9.py` instead of using hard-coded `OBS_*` arrays.
2. Keep the data file path explicit in logs and outputs.
3. If needed, add a second manual-clean pass that removes or adjusts any remaining low-confidence points by panel.
