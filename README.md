# Crop yield prediction on YieldSAT

Pixel-level crop yield prediction on the [YieldSAT](https://yieldsat.github.io/) dataset (Miranda et al., CVPR 2026;
paper in `docs/Yieldsat.pdf`): 2,173 fields in Argentina, Brazil, Uruguay and Germany (corn, rapeseed, soybean,
wheat, 2016–2024), 12.4 M labelled 10 m pixels, each with a 24-step Sentinel-2 time series plus weather, soil and
topography.

The repository contains

1. a **split suite**: 24 train/val/test splits that hold out whole years (`loyo`) or whole regions (`loro`), for
   Germany, South America and the world, per crop and for all crops pooled (`docs/splits.md`), plus 6
   cross-validation folds over years for the World model (`world/cv<year>/all`, test years 2018–2023);
2. the **paper's LSTM**, replicated and trained once per split, with Sentinel-2 only and with the additional
   modalities (S2 + ADM);
3. **LSTM v2**, the paper LSTM with extra inputs, per-crop target scaling, field-balanced training,
   regularisation and a 5-member Deep Ensemble.

Results: `docs/results_summary.md` (all models, short), full tables in `docs/results_convlstm.md` (current split suite), `docs/results_inputs_quick.md` (quick input test with the new loader) and `docs/results_lstm.md` (old suite, before Switzerland); World variants (base + one change each, val and test) in `docs/world_variants_screening.md` and their test tables in `docs/results_world_variants.md`; cross-validation over years in `docs/results_cv_<topic>.md` (`scripts/LSTM/22_cv_report.py`; so far `docs/results_cv_criterion.md`: stopping criterion on the 1-D model, `docs/results_cv_convlstm.md`: ConvLSTM vs 1-D, `docs/results_cv_addons.md`: add-ons on the 1-D model; year offsets diagnosed in `docs/year_offsets_screening.md`, `docs/results_cv_field_loss.md`: field-level loss, `docs/results_cv_tuning.md`: hyperparameter tuning, `docs/results_cv_latlon.md`: field location instead of country, `docs/results_cv_nopatchy.md`: training without the patchy maps, `docs/results_cv_nobad.md` / `docs/results_cv_rep_nobad.md`: training without the maps graded Bad, on the map / reported-yield target, `docs/results_cv_reported.md` / `docs/results_cv_reported_maptarget.md`: maps rescaled to the reported field yield, scored on the reported yield / on the map means, `docs/results_cv_cybench.md`: CY-Bench pretraining + fine-tuning of a field-level and a pixel-level model vs the same from scratch (also with the 12 S2 bands added as zero-init channels), `docs/cybench_finetune_datasize.md`: the same with 10-50 % of the training fields (no gain from pretraining at any share), and the pixel LSTM with the pretrained model's year score as an input, `docs/results_cv_tabular.md`: field-level tabular models (TabPFN v2, XGBoost) and their blend with the pixel LSTM; `docs/results_cv_prevsow.md`: previous crop + sowing day as field inputs; `docs/results_cv_district.md`: past district yield level as a field input; `docs/results_cv_soilterr.md`: SoilGrids 0–30 cm + terrain as field inputs; `docs/results_cv_inseason.md`: in-season forecast, inputs cut 30 / 60 days before the typical harvest); how high the field-level score can get (oracles, label-noise ceiling) in `docs/ceiling_analysis.md`; the CV predictions averaged per farm (farm vs field level, also for the in-season runs) in `docs/farm_level_cv.md`; missing patches in the yield maps vs the CV errors in `docs/patchy_fields_cv.md` (and on the visualizer's Patchy fields page); data audit of the yield labels (expert quality grades, map mean vs reported field yield, duplicates) in `docs/data_audit.md` (and on the visualizer's Data audit page); CY-Bench (regional maize / wheat statistics for pretraining, `.claude/plans/cybench.md`): inventory in `docs/cybench_inventory.md`, overlap with our fields and year alignment in `docs/cybench_overlap.md`, regional vs field year anomalies (and vs the misses of `cv_1d_aug_fz`) in `docs/cybench_region_vs_field.md`, CY-Bench inputs (MODIS NDVI, AgERA5, WorldCereal calendar) vs ours in `docs/cybench_inputs.md`, checks of all CY-Bench countries before world training (year alignment, usable data, errors) in `docs/cybench_world_checks.md`, region models trained on the whole world (trend / ridge / LSTM; LOYO 2002–2023, test; reference: conv LSTM with attention pooling, unit trend slopes pooled to the group slope and our 250 m NDVI with a static crop mask, 6-member rows `_6m`) in `docs/cybench_baselines_world.md`, the same reference under the walk-forward protocol of the CY-Bench benchmark paper (train only on the past, each group tested on its last 5 years) in `docs/cybench_walk_forward.md`, the same reference as an in-season forecast (inputs cut 0 / 30 / 60 / 90 days before the typical harvest, walk-forward) in `docs/cybench_inseason.md`, data audit of the world data from the raw files to the model's inputs (label artefacts, input gaps, season vs window, error by data flag) in `docs/cybench_data_audit.md`, crop share of the units vs the yield signal of NDVI / fPAR (is the 5 km NDVI mix a problem?) in `docs/cybench_crop_share.md`, year shifts of every crop × country with six indicators (NDVI, weather), per year and region, the file's year columns and the cause in CY-Bench's reading code, plus statistics and label flags per group, in `docs/cybench_year_shifts.md`, odd national years (far from the trend) and whether NDVI / weather explain them in `docs/cybench_odd_years.md`, CY-Bench national yields vs FAOSTAT year by year (year shifts, coverage, level, odd years) in `docs/cybench_faostat.md`, the observations from all data checks for the CY-Bench team (purely informational, with plots, also as PDF), in `docs/cybench_errors.md`, the region model on anomalies and odd years in `docs/cybench_model_odd_years.md`, the pretraining for the fine-tuning on fields (one region model per field CV fold, weights saved) in `docs/cybench_pretrain.md`, the field inputs in the region model's channels in `docs/cybench_field_inputs.md`, the frozen region model's embedding and year score vs the errors of `cv_1d_aug_fz` in `docs/cybench_embedding_residuals.md`, the past yield level of each field's district (allowed input) vs the fields and the misses of `cv_1d_aug_fz` in `docs/cybench_district_level.md`, a post-hoc correction of `cv_1d_aug_fz` by that level (one slope per country × crop, leave-one-year-out, also with the field's farm left out) in `docs/cybench_district_correction.md`; also on the visualizer's homepage, its Cross-validation page (with a switch to score all setups on the map mean or the reported field yield) and its Tuning page (hyperparameter tuning as one plot).

## Setup

```bash
source /scratch2/oscipal/cropyield/bin/activate   # Python 3.13 venv
pip install -r requirements.txt
```

All paths are set in `configs/paths.yaml` (data, work directory, split store). The YieldSAT data itself
(preprocessed NetCDF per country and raw files) is not in the repository. Derived files go to `work_dir`
(`/scratch2/oscipal/yieldsat_work`), never into the repository.

Training logs to Weights & Biases (project `yieldsat`, one group per config). Use `--no-wandb` or set
`wandb.mode: disabled` in the config to switch it off.

## Layout

```
configs/
  paths.yaml              data (YieldSAT, SwissYield, CY-Bench), work_dir and split store locations
  lstm_s2.yaml            paper LSTM, Sentinel-2 only
  lstm_s2_adm.yaml        paper LSTM, S2 + weather, soil, topography (input fusion)
  lstm_v2_s2.yaml         LSTM v2, Sentinel-2 only
  inputs_quick/           small pixel LSTM via src/loader.py: quick_s2 (S2 only), quick_all (+ weather, soil, terrain)
  loyo_conv/              LOYO screening of the ConvLSTM (time axis, LAI, ERA5-Land soil water; .claude/plans/loyo_conv.md)
  world_variants/         base model (convlstm_base, World LOYO) + one change each: edge, 1d, wxdaily, sm, smanom,
                          gdd, scenes; base_aug, 1d_aug (+ _s2, _scenes); base_aug_fz (+ _s2): early stopping on
                          the field-level criterion (.claude/plans/world_variants.md)
  cv/                     cross-validation over years (6 folds world/cv<year>/all): 1d_aug (+ _fz, _fz_s2, _strong_fz, _smanom_fz, _fl_fz, _latlon_fz, _nopatchy_fz, _rep_fz: maps rescaled to the reported field yield, _nobad_fz / _rep_nobad_fz: trained without the maps graded Bad), base_aug_fz (ConvLSTM); hp/ = tuning of 1d_aug_fz, one change per config
                          (.claude/plans/cross_validation.md)
  field_image_s2.yaml     field-image model (temporal encoder + U-Net over the whole field)
scripts/
  05_build_field_table.py one row per field-year (physical fields, regions)
  06_make_split_suite.py  builds the 24 splits and the CV folds world/cv<year>/all (--methods cv)
  07_split_report.py      writes docs/splits.md
  check_loader.py         src/loader.py against the old input pipeline and the source files
  check_lai.py            src/lai.py against the reference SNAP LAI script, plausibility, angle sensitivity
  loyo_diagnosis.py       read-only diagnosis of the LOYO val errors and the data behind them -> docs/loyo_diagnosis.md
  loyo_eval.py            val-only LOYO evaluation: peak-NDVI baseline, new-fields-only score, paired bootstrap CIs -> docs/loyo_eval.md
  features_doc.py         writes docs/features.md from src/features.py
  LSTM/
    01_extract.py         NetCDF -> memmaps for training (once)
    02_train.py           paper LSTM, one model per split
    03_report.py          writes docs/results_lstm.md
    04_train_v2.py        LSTM v2, one ensemble per split
    17_baseline_peak_ndvi.py  peak-NDVI baseline (loyo_eval.py's OLS per country x crop) as run peak_ndvi, 6 pooled splits, val + test
    lstm_lib.py           paper LSTM model, band groups, normalisation
    lstm_v2.py            v2 features, target scaling, model, field sampling
    07_train_field_image.py  field-image model, one ensemble per split (inputs and outputs as 04)
    field_image.py        field images from the pixel memmaps, crops, tiles, encoder + U-Net
    check_field_image.py  data alignment and shape checks (--gpu: memory of a training step)
    convlstm.py           ConvLSTM model (gates = convolutions over the pixel's neighbourhood; optional late GRU branch)
    check_convlstm.py     ConvLSTM shape / gradient checks
    11_build_s2_grid.py   Sentinel-2 cubes on 30 / 15 / 10-day windows from the raw scenes -> lstm/data_w<days>/
    12_scene_availability.py  per field x window: scenes, valid share, cause of gaps -> docs/scene_availability.md
    13_build_weather_grid.py  ERA5 weather per field on the S2 time grids (degC, mm, GDD, ...) -> lstm/<grid>/weather.npy
    14_build_terrain.py   elevation, slope, aspect, curvature recomputed from the raw DEM -> lstm/terrain.npy
    15_download_era5land.py  ERA5-Land soil water + weather per 0.1 deg cell, 1995-2024, from the CDS -> era5land/
    16_build_era5land_grid.py  ERA5-Land on the S2 time grids, with anomalies vs 1995-2015 -> lstm/<grid>/era5land.npy
                          (--grids daily: one value per day, days 210-719 -> lstm/daily/, for model.daily_features)
    19_build_s2_scenes.py all usable S2 scenes per field-year, no windows (>= 5 % clear) -> lstm/scenes/
    20_build_gdd_grid.py  S2 cube on a thermal-time axis (17 windows of equal GDD, fixed start per hemisphere x crop)
                          -> lstm/data_gdd/ (grid "gdd")
    21_patchiness.py      a run's errors vs the patchiness of the yield map (holes, edge share) -> docs/patchiness_<run>.md
    22_cv_report.py       cross-validation over years: pooled scores of configs trained on the CV folds -> docs/results_cv_<topic>.md
    23_patchy_fields.py   missing patches in the yield maps (vs the delivered field footprint) and the CV errors -> docs/patchy_fields_cv.md
    24_data_audit.py      data audit: raw metadata (quality grade, reported yield), map mean vs reported yield, map checks -> docs/data_audit.md
    26_ceiling.py         ceiling analysis: oracles (perfect year, past farm / field effects, this year's farm) and the label-noise ceiling (map vs reported yield) next to the model -> docs/ceiling_analysis.md
    27_farm_level.py      field vs farm level: the CV predictions averaged per farm x crop x year (area-weighted) and scored
    25_tabular.py         field-level tabular models on the CV folds: field means of the pixel inputs, TabPFN v2 / XGBoost / blend with cv_1d_aug_fz -> lstm/runs/cv_tab_*, report via 22_cv_report.py -> docs/results_cv_tabular.md
    paper_lstm_results.yaml   the paper's LSTM results (appendix Tab. 13–18)
  cybench/
    01_inventory.py       CY-Bench inventory per crop x country + parquet copies in <work_dir>/cybench/ -> docs/cybench_inventory.md
    02_overlap.py         CY-Bench unit per field-year, statistic coverage, year alignment -> docs/cybench_overlap.md, <work_dir>/cybench/field_adm.parquet
    03_region_vs_field.py regional statistic vs field yield: level ratio, year anomalies, vs the CV misses of a config -> docs/cybench_region_vs_field.md
    04_inputs_vs_yieldsat.py  CY-Bench NDVI / weather / calendar of the unit vs the field's S2 NDVI, ERA5-Land / ERA5 CSV, sowing / harvest dates -> docs/cybench_inputs.md
    05_region_baselines.py    region models (trend / ridge / LSTM / XGBoost and its blend with the LSTM) on the whole world, daily inputs of src/cybench.py, LOYO 2002–2023 -> docs/cybench_baselines_world.md
    06_world_checks.py        all CY-Bench countries: year alignment (+ neighbour check), usable region-years, data errors -> docs/cybench_world_checks.md
    07_data_audit.py          world data from the raw files to the Batcher: funnel, labels, input gaps / ranges, window, error by flag -> docs/cybench_data_audit.md
    08_crop_share.py          crop share of the unit vs r of the NDVI / fPAR season anomalies with the yield anomaly -> docs/cybench_crop_share.md
    09_year_shifts.py         year shift per crop x country (NDVI + weather indicators, per year / region, year columns, reading code) and statistics per group -> docs/cybench_year_shifts.md
    10_odd_years.py           odd national years per group and whether the season (NDVI + weather, leave-year-out fit) explains them -> docs/cybench_odd_years.md
    11_faostat.py             CY-Bench national yields vs FAOSTAT (lags, coverage, level, odd years; downloaded QCL bulk file) -> docs/cybench_faostat.md
    12_model_odd_years.py     region model (test predictions) on anomalies and on the odd years -> docs/cybench_model_odd_years.md
    13_ndvi250.py             250 m MODIS NDVI per region via Earth Engine, static vs per-year crop mask (test DE / US maize) -> docs/cybench_ndvi250_test.md
    14_ndvi250_world.py       the same for every CY-Bench country (both crops, masks at 60 m, resumable) -> docs/cybench_ndvi250_world.md
    15_pretrain.py            the reference region model once per field CV fold (without the CY-Bench labels of the test / val year), weights saved for the fine-tuning on fields -> docs/cybench_pretrain.md
    16_field_daily.py         the region model's daily channels for every field-year (S2 field-mean NDVI, ERA5-Land weather, same formulas) -> <work_dir>/cybench/field_daily/, docs/cybench_field_inputs.md
    17_finetune.py            fine-tuning of the pretrained region model on the field CV folds (cyft_pre: all weights, cyft_head: last layer only) and the same network from scratch (cyft_scratch) -> lstm/runs/<run>/, report via 22_cv_report.py -> docs/results_cv_cybench.md
    23_finetune_pixel.py      the same fine-tuning on pixel labels (own daily S2 NDVI per pixel, 200 pixels per field-year; cyftpx_pre, cyftpx_scratch; + 12 S2 bands, NDRE, NDMI: cyftpxb_pre, cyftpxb_scratch) -> <work_dir>/cybench/pixel_daily/, lstm/runs/<run>/, report via 22_cv_report.py -> docs/results_cv_cybench.md
    18_field_region_z.py      the pretrained region model's year score per field-year and CV fold (loader feature cyz) -> <work_dir>/cybench/field_region_z.parquet, docs/cybench_field_region_z.md
    20_district_level.py      past yield level of each field's district vs the country (only years before the field's year; loader feature district) -> <work_dir>/cybench/district_level.parquet, docs/cybench_district_level.md
    22_error_report.py        observations from the CY-Bench v1.10 data checks for the CY-Bench team (one section per finding, where, example plots; purely informational) -> docs/cybench_errors.md / .pdf, docs/figures/cybench_errors/
    21_district_correction.py post-hoc correction of cv_1d_aug_fz by the district level within each year (slope per country x crop, leave-one-year-out, new-farm variant; no training) -> docs/cybench_district_correction.md
    19_embedding_residuals.py ridge on the frozen region model's embedding / score vs the out-of-sample errors of cv_1d_aug_fz (does it know more?) -> docs/cybench_embedding_residuals.md
    atlas/                    parts of the German "CY-Bench Atlas" page for the supervisors (exports, HTML / JS; see atlas/README.md)
    models_page/              parts of the German "CY-Bench Regionsmodelle" page (run ledger, world map; see models_page/README.md)
src/
  config.py               loads configs/paths.yaml
  loader.py               load(): pick features and time grid, get arrays; fit_scaler, YieldDataset (torch)
  features.py             registry of the loader's features (groups, units, sources, known issues)
  soil.py                 SoilGrids soil in physical units, depth selection
  lai.py                  leaf area index from S2 reflectances (SNAP / S2ToolBox biophysical network)
  scenes.py               scene-sequence inputs (every usable S2 scene a step; padded batches, augmentation)
  data.py                 opening the NetCDF files, decoded pixel metadata
  metrics.py              field- and pixel-level R² and RMSE
  splits.py               load_split()
  season.py               sowing / harvest dates of a field-year on the cube's day axis
  splitting.py            split construction and scoring (used by 06/07); CV_YEARS, cv_folds
  cv.py                   cross-validation over years: pools a config's fold predictions, scores per group and year
  cybench.py              CY-Bench daily features (interpolated NDVI, weather, agronomic indices, anomalies, sin / cos location), region cube, label cleaning / shifts, region_scores
viz/                      browser visualizer (Streamlit): fields + inputs, runs, predictions, splits, results explorer,
                          configure run
                          (writes configs/custom/<name>.yaml for 04_train_v2.py; never starts training)
  run.sh                  starts it on 127.0.0.1:8501 (builds viz/build_index.py outputs on first start)
docs/
  results_summary.md      short comparison of all models (scripts/LSTM/10_summary.py)
  results_convlstm.md     full tables on the current split suite, ConvLSTM and 10-day S2 series
  results_lstm.md         full tables on the old split suite (before Switzerland), compared with the paper
  convlstm_screening.md   val-only screening of the ConvLSTM variants
  results_inputs_quick.md full tables of the quick input test (S2 only vs. + weather, soil, terrain)
  inputs_quick_screening.md  val-only screening of the quick input test
  loyo_conv_screening.md  val-only LOYO screening of the ConvLSTM (time axis, LAI, ERA5-Land soil water)
  loyo_diagnosis.md       where the LOYO error comes from (level / scale / ranking), year structure, S2 coverage, sowing dates, seen vs new fields, edge pixels
  loyo_literature.md      how the literature handles each problem of loyo_diagnosis.md, candidate fixes with references
  world_vs_regional_screening.md  ConvLSTM LOYO: one World model vs separate Europe / South America models (val, South America)
  world_inputs_screening.md       World LOYO: + weather, + soil/terrain, edge loss mask vs loyo_ref and the early ConvLSTMs (val)
  world_variants_screening.md     World LOYO: base ConvLSTM without augmentation + one change per variant (val and test)
  results_world_variants.md       test tables of the world variants (03_report.py)
  results_cv_criterion.md         cross-validation: old vs field-level stopping criterion, 1-D model (22_cv_report.py)
  results_cv_convlstm.md          cross-validation: ConvLSTM vs 1-D pixel LSTM (22_cv_report.py)
  results_cv_addons.md            cross-validation: stronger augmentation, soil-moisture anomalies on the 1-D model
  year_offsets_screening.md       cross-validation: share of year offsets in the field error, does the model see the year
  results_cv_field_loss.md        cross-validation: field-level loss term on the 1-D model (22_cv_report.py)
  results_cv_tuning.md            cross-validation: hyperparameter tuning of the 1-D model, one change per run
  results_cv_latlon.md            cross-validation: field lat / lon instead of country, new vs seen fields
  patchy_fields_cv.md             missing patches in the yield maps and how they affect the CV errors (23_patchy_fields.py)
  results_cv_nopatchy.md          cross-validation: the 1-D model trained without the patchy yield maps
  results_cv_nobad.md             cross-validation: the 1-D model trained without the maps graded Bad (scored by grade)
  results_cv_rep_nobad.md         cross-validation: the same on the reported-yield target (scored on the reported yield)
  results_cv_reported.md          cross-validation: maps rescaled to the reported field yield, all runs scored on the reported yield
  results_cv_reported_maptarget.md  the same runs scored on the map means
  data_audit.md                   data audit of the yield labels: quality grades, map mean vs reported field yield, duplicates (24_data_audit.py)
  cybench_inventory.md            CY-Bench v1.10: files, yield statistics, predictor coverage, checks per crop x country (scripts/cybench/01_inventory.py)
  cybench_overlap.md              CY-Bench vs our fields: unit per field, statistic per CV year, year-axis alignment (02_overlap.py)
  cybench_region_vs_field.md      CY-Bench regional vs field year anomalies, map vs reported, vs the CV misses (03_region_vs_field.py)
  cybench_inputs.md               CY-Bench inputs vs ours: MODIS vs S2 NDVI, AgERA5 vs field weather, WorldCereal vs farmers' dates (04_inputs_vs_yieldsat.py)
  cybench_world_checks.md         CY-Bench, all countries: year shifts, usable data, removed values (06_world_checks.py)
  cybench_baselines_world.md      CY-Bench region models on the whole world, test (05_region_baselines.py)
  cybench_walk_forward.md         region model under the walk-forward protocol (train only on the past, each group on its last 5 years) vs leave one year out (05_region_baselines.py --walk-forward)
  cybench_inseason.md             region model as an in-season forecast: inputs cut 0-90 d before the typical harvest, walk-forward (05_region_baselines.py)
  cybench_data_audit.md           CY-Bench world data audit: funnel, label artefacts, inputs, window, error by flag (07_data_audit.py)
  cybench_crop_share.md           CY-Bench crop share vs the NDVI / fPAR yield signal (08_crop_share.py)
  cybench_year_shifts.md          CY-Bench year shifts of every group, their cause, statistics and label flags per group (09_year_shifts.py)
  cybench_odd_years.md            CY-Bench odd national years and the season check (10_odd_years.py)
  cybench_faostat.md              CY-Bench vs FAOSTAT: year shifts, coverage, level, odd years (11_faostat.py)
  cybench_model_odd_years.md      region model on anomalies and odd years (12_model_odd_years.py)
  cybench_ndvi250_test.md         250 m NDVI with a crop mask per year vs CY-Bench's 5 km NDVI (13_ndvi250.py)
  cybench_ndvi250_world.md        the same per crop x country for the world run (14_ndvi250_world.py; CN pending)
  cybench_pretrain.md             pretraining per field CV fold for the fine-tuning: test year vs the reference (15_pretrain.py)
  ceiling_analysis.md             how high the field-level score can get: oracles and the label-noise ceiling vs cv_1d_aug_fz (26_ceiling.py)
  farm_level_cv.md                CV predictions averaged per farm vs per field, with a perfect-year baseline (27_farm_level.py)
  results_cv_tabular.md           CV: field-level tabular models (TabPFN v2, XGBoost) and their blend with cv_1d_aug_fz (25_tabular.py, 22_cv_report.py)
  results_cv_prevsow.md           CV: + previous crop and sowing day as field inputs (cv_1d_aug_prevsow_fz, 22_cv_report.py)
  results_cv_district.md          CV: + past district yield level as a field input (cv_1d_aug_district_fz, 22_cv_report.py)
  results_cv_soilterr.md          CV: + SoilGrids 0-30 cm + terrain as field inputs (cv_1d_aug_soilterr_fz, 22_cv_report.py)
  results_cv_inseason.md          CV: in-season forecast, inputs cut 30 / 60 d before the typical harvest (cv_1d_aug_cut30/60_fz, 22_cv_report.py)
  pages/cybench_finetuning.html   meeting page on the CY-Bench fine-tuning: inputs of the region model and the fine-tuned field model, test scores per approach pretrained vs scratch, published as a private claude.ai artifact https://claude.ai/artifact/9PERDrqnKAhGQyNUiXsN1c
  cybench_finetune_datasize.md    fine-tuning with fewer fields: pretrained vs scratch at 10 / 25 / 50 / 100 % of the training field-years, test only (23_finetune_pixel.py)
  results_cv_cybench.md           CV: CY-Bench pretrained + fine-tuned field-level and pixel-level models vs scratch vs cv_1d_aug_fz (17_finetune.py, 23_finetune_pixel.py, 22_cv_report.py)
  cybench_field_region_z.md       pretrained region model's year score on our fields: year r / cell r vs field yield (18_field_region_z.py)
  cybench_district_level.md       past district yield level vs our fields and vs the misses of cv_1d_aug_fz (20_district_level.py)
  cybench_errors.md / .pdf        observations from the CY-Bench data checks for the CY-Bench team, purely informational, with plots (22_error_report.py)
  cybench_district_correction.md  post-hoc district correction of cv_1d_aug_fz, leave-one-year-out and new-farm (21_district_correction.py)
  cybench_embedding_residuals.md  frozen region model's embedding / score vs the pixel LSTM's field errors, leave-one-year-out ridge (19_embedding_residuals.py)
  cybench_field_inputs.md         field inputs in the region model's channels: coverage, field vs region channel statistics (16_field_daily.py)
  patchiness_wv_base.md           error vs patchiness of the yield map (holes, edges) for wv_base (scripts/LSTM/21_patchiness.py)
  loyo_eval.md            val scores vs a peak-NDVI baseline, on new fields only, with paired bootstrap CIs
  features.md             every loader feature: unit, source, known issues, coverage per country
  scene_availability.md   Sentinel-2 scene availability per window (scripts/LSTM/12_scene_availability.py)
  splits.md               dataset statistics and every split
  literature_review.md    best practices from the two reviews in docs/ and ~45 papers they cite (models, inputs,
                          validation) and what they suggest for this project
  Yieldsat.pdf            the YieldSAT paper
  agronomy-14-02264.pdf, PIIS2405844024168673.pdf   the two reviews (Wang et al. 2024; Jabed & Azmi Murad 2024)
```

## Visualizer

```
bash viz/run.sh                                  # on the server (setsid nohup ... & to keep it running)
ssh -L 8501:localhost:8501 pf-pc37.ethz.ch       # on your laptop, then open http://localhost:8501
```
It reads only derived files in `work_dir` (memmaps sliced per field) and binds to localhost only: the data holds
exact field locations, do not expose or host it.
The Results page scores setups on the ensemble by default; its Method switch has LOYO, LORO and **CV** (all
cross-validation runs, incl. the hyperparameter tuning, each scored on its 6 folds pooled as on the
Cross-validation page; field scores only; ensemble or one model, map mean or reported yield as target under More options). It has a
**Training curves and diagnostics** dropdown per setup:
- loss curves per model, with the epoch that early stopping kept;
- single models vs ensemble per country × crop;
- predicted vs observed field means.

The **Cross-validation** page pools the CV folds of each setup (test or val): a score-development chart as on the
Results page (one point per setup in run order, best so far, click a point to compare with it), a *Score of* switch
(ensemble or one of the 5 models alone), per-setup overview
with paired differences, scores per country × crop and year, and per country × crop over all CV years.

The **CY-Bench** page (`viz/pages/11_CY_Bench.py`, data functions `cy_*` in `viz/data.py`) shows the CY-Bench analysis
of `scripts/cybench/` live from `<work_dir>/cybench/`: coverage (units with a statistic per country × year, a map of
the units of one country with our fields on top), one unit at a time (statistic over our harvest-year axis with our
field yields, MODIS NDVI / fPAR of the unit next to the S2 field means, weather), region vs field year anomalies per
farm-year (map or reported target), the input comparison of step 4, the year shifts (how: one season on the calendar
with our year and the CY-Bench year; why: national statistic vs NDVI / fPAR season peaks as delivered and shifted, our
own fields vs their units' statistic, the unit-level lag test), the checks of all countries, the data audit (one
check per group as bars, the test error by data flag, crop share vs the NDVI / fPAR signal, a unit's label series
with its repeated values) and the region models
trained on the whole world (test only, metrics of the field CV: group R², cell R², rRMSE, bias; medians over Europe,
all groups or ours, per crop × country, a world map of the group R²; scored live with `src/cybench.py
region_cv_tables` / `region_scores`, the functions of the report).

## Pipeline

Run from the repository root with the venv active.

### 1. Split suite (already built)

```bash
python scripts/05_build_field_table.py     # -> work_dir/fields.parquet
python scripts/06_make_split_suite.py      # -> split_suite (zarr); --scopes world --methods cv: only the CV folds
python scripts/07_split_report.py          # -> docs/splits.md
```

The unit of a split is the field-year; pixels of a field are never split. A region is a farm, merged with other
farms that share a field or have fields within 10 km, so in `loro` every physical field (the same land across
years) stays on one side and held-out regions are more than 10 km from any training field. `docs/splits.md`
explains how the splits are chosen. Load one with

```python
from src.splits import load_split
s = load_split("/scratch2/oscipal/yieldsat_splits.zarr", "south_america", "loro", "soybean")
s["train_fields"], s["val_fields"], s["test_fields"], s["attrs"]
```

### 2. Extract the data for training (once, ~20 min)

```bash
python scripts/LSTM/01_extract.py
```

Writes `work_dir/lstm/data` (~23 GB): the 16 bands that change over time (12 S2 + 4 weather) as
pixels × 24 × 16, the 104 static bands (soil, topography, coordinates) once per pixel, and pixel metadata. Bands are
matched by name, since their order differs between the country files.

### 2b. Inputs on the 30 / 15 / 10-day grids and the loader (once, already built)

```bash
python scripts/LSTM/11_build_s2_grid.py --window-days 10   # also 15, 30 -> work_dir/lstm/data_w<days>/
python scripts/LSTM/13_build_weather_grid.py               # weather on every grid
python scripts/LSTM/14_build_terrain.py                    # -> work_dir/lstm/terrain.npy (~30 s)
python scripts/check_loader.py                             # loader checks
python scripts/features_doc.py                             # -> docs/features.md
```

The delivered weather bands are sums between selected scenes (K, m) and the delivered slope / curvature / TWI are
inconsistent between countries, so these are rebuilt from the raw files; `docs/features.md` lists every feature
with unit, source and known issues. Load any combination on any grid with

```python
from src.loader import load, fit_scaler, YieldDataset
d = load("world/loyo/all", role="train", grid="10d",
         features=["s2", "indices", "observed", "weather:tmean_c,prec_mm", "terrain", "soil:0-30cm", "crop"])
d.dyn, d.static, d.y, d.meta, d.dyn_names, d.static_names, d.units, d.days
ds = YieldDataset(d, fit_scaler(d))   # torch Dataset, z-scored, NaN -> 0
```

Options: `align="sowing"|"harvest"` with `season=(first, last)` days (e.g. inputs up to two months before
harvest), `patch=k` for any odd k, pixel filters `edge_buffer_m`, `min_observed`, `countries` / `crops` / `years`,
`pixels_per_field`; table in `docs/features.md`. `04_train_v2.py` uses the loader for configs with
`inputs: {features: [...], grid: 10d}` (optional `align`, `season`, and `train_filters` for the training pixels
only; quote specs with commas in YAML); configs with `inputs.dynamic` keep the old input path
(`work_dir/lstm/data`, 24 × 30 days).

### 3. Train and evaluate

```bash
python scripts/LSTM/02_train.py --config configs/lstm_s2.yaml        # paper LSTM, S2       (~3 h)
python scripts/LSTM/02_train.py --config configs/lstm_s2_adm.yaml    # paper LSTM, S2 + ADM (~3 h)
python scripts/LSTM/04_train_v2.py --config configs/lstm_v2_s2.yaml  # LSTM v2              (~4 h)
python scripts/LSTM/07_train_field_image.py --config configs/field_image_s2.yaml   # field-image model (not run yet)
python scripts/LSTM/17_baseline_peak_ndvi.py                        # peak-NDVI baseline run, pooled splits (~10 min)
python scripts/LSTM/04_train_v2.py --config configs/world_variants/base.yaml   # world variants: base (+ edge, 1d,
                                     # wxdaily, sm, smanom, gdd, scenes), World LOYO, 5 members (~3 h each, scenes ~10 h)
python scripts/LSTM/03_report.py --out docs/results_<topic>.md       # full tables of the given --configs
python scripts/LSTM/22_cv_report.py --configs <a> <b> --out docs/results_cv_<topic>.md   # CV over years (pooled folds)
                                                    # --seen: new vs seen fields separately
                                                    # --target map|reported: score every run on the map means / reported field yields
                                                    # --by-grade: Good + Average vs Bad yield maps separately
python scripts/LSTM/24_data_audit.py --config cv_1d_aug_fz   # data audit of the yield labels -> docs/data_audit.md
python scripts/LSTM/04_train_v2.py --config configs/cv/1d_aug_prevsow_fz.yaml --no-wandb   # + previous crop + sowing day (~1 h)
python scripts/LSTM/22_cv_report.py --configs cv_1d_aug_prevsow_fz cv_1d_aug_fz_s2 --ref cv_1d_aug_fz --out docs/results_cv_prevsow.md
python scripts/LSTM/26_ceiling.py --config cv_1d_aug_fz       # ceiling analysis -> docs/ceiling_analysis.md (~1 min)
python scripts/LSTM/27_farm_level.py --configs cv_1d_aug_fz cv_1d_aug_cut30_fz cv_1d_aug_cut60_fz   # farm vs field level -> docs/farm_level_cv.md (seconds)
python scripts/LSTM/04_train_v2.py --config configs/cv/1d_aug_cut60_fz.yaml --no-wandb   # in-season: inputs end 60 d before the typical harvest (~1 h)
python scripts/LSTM/04_train_v2.py --config configs/cv/1d_aug_cut30_fz.yaml --no-wandb   # in-season: 30 d before (~1 h)
python scripts/LSTM/22_cv_report.py --configs cv_1d_aug_cut30_fz cv_1d_aug_cut60_fz cv_1d_aug_fz_s2 --ref cv_1d_aug_fz --title "CV: in-season forecast ..." --note "..." --out docs/results_cv_inseason.md
python scripts/LSTM/25_tabular.py                            # tabular field models (TabPFN v2, XGBoost, blend), 6 folds (~10 min)
python scripts/LSTM/22_cv_report.py --configs cv_tab_tabpfn cv_tab_xgb cv_tab_blend cv_1d_aug_fz_s2 --ref cv_1d_aug_fz --out docs/results_cv_tabular.md
python -I scripts/cybench/01_inventory.py                    # CY-Bench inventory + parquet copies -> docs/cybench_inventory.md (~15 min first time)
python -I scripts/cybench/02_overlap.py                      # CY-Bench unit per field-year + year alignment -> docs/cybench_overlap.md (~2 min)
python -I scripts/cybench/03_region_vs_field.py --config cv_1d_aug_fz   # region vs field year anomalies -> docs/cybench_region_vs_field.md
python -I scripts/cybench/04_inputs_vs_yieldsat.py           # CY-Bench inputs vs ours -> docs/cybench_inputs.md (~2 min)
python -I scripts/cybench/05_region_baselines.py --methods trend ridge lstm_conv_reg_full --variants c_loc d_loc   # world region models (~2 h, GPU)
python -I scripts/cybench/05_region_baselines.py --methods lstm_conv_reg_full_attn_uslope_ndvi250s_soil --variants c_loc   # + soil moisture / soil, FAOSTAT shifts (~40 min)
python -I scripts/cybench/05_region_baselines.py --methods xgb_uslope_ndvi250s blend_xgb --variants c_loc   # XGBoost + 1:1 blend with the reference
python -I scripts/cybench/05_region_baselines.py --methods trend lstm_conv_reg_full_attn_uslope_ndvi250s --variants c_loc --walk-forward 8 --force   # forecast protocol (train only on the past), test 2016-2023, each group on its last 5 years -> docs/cybench_walk_forward.md (~25 min)
python -I scripts/cybench/05_region_baselines.py --methods lstm_conv_reg_full_attn_uslope_ndvi250s_cut0 lstm_conv_reg_full_attn_uslope_ndvi250s_cut30 \
    lstm_conv_reg_full_attn_uslope_ndvi250s_cut60 lstm_conv_reg_full_attn_uslope_ndvi250s_cut90 --variants c_loc --walk-forward 8   # in-season (~45 min) -> docs/cybench_inseason.md
python -I scripts/cybench/05_region_baselines.py --methods lstm_conv_reg_full_attn_uslope_ndvi250s_geo1 --variants c_loc   # loss weight per crop x 1 degree cell = region reference since 2026-12-01 (~40 min)
python -I scripts/cybench/06_world_checks.py                 # checks of all CY-Bench countries -> docs/cybench_world_checks.md (~1 min)
python -I scripts/cybench/07_data_audit.py                   # data audit of the world data -> docs/cybench_data_audit.md (~15 min, GPU)
python -I scripts/cybench/08_crop_share.py                   # crop share vs NDVI / fPAR signal -> docs/cybench_crop_share.md (~3 min)
python -I scripts/cybench/09_year_shifts.py                  # year shifts + statistics per group -> docs/cybench_year_shifts.md (~10 min; --report-only reuses the lag tables)
python -I scripts/cybench/10_odd_years.py                    # odd years + season check -> docs/cybench_odd_years.md (~10 min first run, caches indicators)
python -I scripts/cybench/11_faostat.py                      # vs FAOSTAT (needs <work_dir>/faostat/raw/ QCL bulk csv; run after 09 and 10) -> docs/cybench_faostat.md
python -I scripts/cybench/12_model_odd_years.py              # region model on anomalies / odd years -> docs/cybench_model_odd_years.md
python -I scripts/cybench/13_ndvi250.py                       # 250 m NDVI via Earth Engine (project aicoding-491811) -> docs/cybench_ndvi250_test.md
python -I scripts/cybench/14_ndvi250_world.py                 # world run of the 250 m NDVI (needs the Contributor tier) -> docs/cybench_ndvi250_world.md
python -I scripts/cybench/15_pretrain.py                      # pretraining per field CV fold, 6 x 5 members, ~30 min -> <work_dir>/cybench/pretrain/, docs/cybench_pretrain.md
python -I scripts/cybench/16_field_daily.py                   # field inputs for the fine-tuning (~2 min) -> <work_dir>/cybench/field_daily/, docs/cybench_field_inputs.md
python -I scripts/cybench/17_finetune.py                      # fine-tuning (all weights / last layer only) + scratch, 6 folds x 5 members (~3 min) -> lstm/runs/cyft_pre, cyft_head, cyft_scratch
python -I scripts/cybench/23_finetune_pixel.py                # pixel-level fine-tuning + scratch, 6 folds x 5 members (~75 min) -> lstm/runs/cyftpx_pre, cyftpx_scratch
python -I scripts/cybench/23_finetune_pixel.py --fracs 0.1 0.25 0.5   # data-size curve: 10 / 25 / 50 % of the training fields, 3 draws (~4 h) -> docs/cybench_finetune_datasize.md
python -I scripts/cybench/23_finetune_pixel.py --runs cyftpxb_pre cyftpxb_scratch   # + the 12 S2 bands, NDRE, NDMI (zero-init in the pretrained model; builds cybench/pixel_bands/, ~6.7 GB; ~1.5 h)
python -I scripts/cybench/18_field_region_z.py               # year score per field-year and fold (feature cyz) -> docs/cybench_field_region_z.md
python -I scripts/cybench/20_district_level.py --config cv_1d_aug_fz   # past district level per field-year (feature district) -> docs/cybench_district_level.md
python -I scripts/cybench/22_error_report.py                 # CY-Bench data errors for the CY-Bench team -> docs/cybench_errors.md / .pdf (~1 min, needs pandoc + xelatex)
python -I scripts/cybench/21_district_correction.py           # post-hoc district correction of cv_1d_aug_fz -> docs/cybench_district_correction.md (seconds)
python scripts/LSTM/04_train_v2.py --config configs/cv/1d_aug_district_fz.yaml --no-wandb   # + district level (~1 h)
python scripts/LSTM/04_train_v2.py --config configs/cv/1d_aug_soilterr_fz.yaml --no-wandb   # + SoilGrids 0-30 cm + terrain (~1 h)
python scripts/LSTM/22_cv_report.py --configs cv_1d_aug_district_fz cv_1d_aug_fz_s2 --ref cv_1d_aug_fz --out docs/results_cv_district.md
python scripts/LSTM/22_cv_report.py --configs cv_1d_aug_soilterr_fz cv_1d_aug_fz_s2 --ref cv_1d_aug_fz --title "CV: SoilGrids 0–30 cm + terrain as field inputs" --note "..." --out docs/results_cv_soilterr.md
python -I scripts/cybench/19_embedding_residuals.py          # embedding / score vs the errors of cv_1d_aug_fz (~1 min) -> docs/cybench_embedding_residuals.md
python scripts/LSTM/04_train_v2.py --config configs/cv/1d_aug_cyz_fz.yaml --no-wandb   # pixel LSTM + cyz (~1 h)
python scripts/LSTM/22_cv_report.py --configs cyftpxb_pre cyftpxb_scratch cyftpx_pre cyftpx_scratch cyft_head cyft_pre cyft_scratch cv_1d_aug_cyz_fz cv_1d_aug_fz_s2 --ref cv_1d_aug_fz --out docs/results_cv_cybench.md
python scripts/LSTM/10_summary.py                                    # -> docs/results_summary.md
```

`03_report.py` reports the configs given with `--configs` (default: paper LSTMs, v2, baselines); add
`configs/field_image_s2.yaml` there to include the field-image model.

Runtimes are for all 24 splits on one RTX 2080 Ti. Each script trains every split of the suite (or only those
given with `--splits germany/loyo/rapeseed ...`) and skips splits that already have results, so an interrupted run
continues where it stopped (`--overwrite` retrains). For long runs, start them detached so they survive a
disconnect, e.g.

```bash
setsid nohup bash -c "source /scratch2/oscipal/cropyield/bin/activate && \
  python scripts/LSTM/04_train_v2.py --config configs/lstm_v2_s2.yaml >> /scratch2/oscipal/yieldsat_work/logs/v2.log 2>&1" \
  < /dev/null > /dev/null 2>&1 &
```

Outputs per split in `work_dir/lstm/runs/<config>/<scope>__<method>__<crop>/`: test and val predictions per pixel
(`preds_*.parquet`), training history, `metrics.json` (overall and per country × crop) and model weights.

## Models

**Paper LSTM** (paper ref. [36], Pathak et al., IGARSS 2023): 2 stacked LSTM layers with 128 hidden units, last
hidden state, FC 128 → BatchNorm → ReLU → FC 1; MSE, Adam lr 1e-3, batch 1024, at most 50 epochs, early stopping
after 8 epochs without improvement on the split's val set. Every pixel is an independent sample. Not given in the
paper and chosen here: z-score per band with the training pixels' statistics, missing time steps set to 0 after
that; the ADM set is weather + soil (8 properties × 6 depths, no uncertainty layers) + 5 topography bands.

**LSTM v2** adds, each switchable in `configs/lstm_v2_s2.yaml`:

- NDVI, NDRE, NDMI per time step;
- a channel marking observed time steps;
- crop and country as one-hot inputs;
- the yield z-scored per crop × country (predictions converted back to t/ha);
- field-balanced training (at most 500 pixels per field per epoch) and early stopping on the field-averaged val error
  (`train.select_on: field_mse`, the default: pixel MSE in t/ha² averaged per field), or, with `select_on: field_z`
  (from 2026-10-30), on the field-mean error divided by the country × crop training SD, averaged per group and then
  over groups with ≥ 5 val fields (≈ 1 − field R² per group); both are logged per epoch;
- optional field-level loss term (`train.field_loss: {weight, pixels}`, from 2026-11-01): batches of k-pixel chunks
  of one field, loss + weight × (mean error of the chunk)²;
- dropout 0.2 and weight decay 1e-4;
- a Deep Ensemble of 5 models with different seeds, averaged.

## Evaluation

Every model is evaluated on its split's test set, at pixel level and at field level (mean prediction vs. mean
measured yield per field-year), overall and per country × crop. The per country × crop values are the
meaningful ones: R² on pooled crops is inflated by the yield differences between crops.

The paper's held-out year and region results are averages over many folds of per country × crop models, ours come
from single held-out sets, so the comparison in `docs/results_lstm.md` is approximate. In short: the replicated
paper LSTM is below the paper (median field R² 0.04 vs. 0.39 over the same subsets), the additional modalities do
not help it on average, and LSTM v2 is the best variant (median 0.20, better than the baseline in 43 of 52 subsets,
lower RMSE than the paper on average).

**Cross-validation over years** (World model, from 2026-10-30): one fold per test year 2018–2023, the years with
enough data (> 200 field-years and ≥ 6 country × crop groups with ≥ 10 fields, Switzerland not counted). Each fold's
val year is the next of these years (cyclic), so every CV year is test once and val once; 2016, 2017 and 2024 (and
later years) are always train. Fold 2021 is the same split as `world/loyo/all`, so an existing World LOYO run counts
as that fold. A config trains the folds with `splits: [world/cv2018/all, ...]`; `splits: all` never includes them.
Scores (`src/cv.py`) use the ensemble field means and only country × crop × year cells with ≥ 10 fields: per
country × crop with all CV years pooled (rewards getting each year's level right) and per country × crop × year.
