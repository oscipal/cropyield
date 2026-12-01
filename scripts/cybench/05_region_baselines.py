"""CY-Bench region models on the whole world (plan .claude/plans/cybench.md, step 5; user, 2026-11-14: region models
train on all CY-Bench countries at once, never on a subset such as AR / BR / DE alone): how well region yields can be
predicted from the daily inputs of C1. Field-free; nothing here touches our fields. Results are not shown on the
visualizer or reported until the user asks.

    python -I scripts/cybench/05_region_baselines.py --methods trend ridge lstm_conv_reg_full --variants c_loc d_loc
    python -I scripts/cybench/05_region_baselines.py --methods lstm_conv_reg_full --variants d_loc --folds 2014 \
        --members 1 --verbose                                                      # timing / loss per epoch
    python -I scripts/cybench/05_region_baselines.py --report-only                 # rewrite the doc from the preds
    python -I scripts/cybench/05_region_baselines.py --methods xgb_uslope_ndvi250s blend_xgb --variants c_loc
    python -I scripts/cybench/05_region_baselines.py --methods trend lstm_conv_reg_full_attn_uslope_ndvi250s \
        --variants c_loc --walk-forward 8                                          # forecast protocol, 2016-2023
    python -I scripts/cybench/05_region_baselines.py --methods lstm_conv_reg_full --variants c_loc --seed-offset 3 \
        --tag _s1                                                                  # seed repeat (noise floor)

Data: every usable CY-Bench crop x country, labels cleaned and shifted per docs/cybench_world_checks.md
(src/cybench.py labels: yield > 0, our harvest-year axis, values above the cap or 3 x the unit median removed,
harvest years with a full input window 2002-2023); daily features of src/cybench.py built once into
<work_dir>/cybench/region_daily_world/.
Folds: leave one year out over all years, for all countries at once; test year T, val year V = the next year
(cyclic), both left out of training; every year is test once and val once; groups without training years in a fold
are not predicted in it. Scored on the AR / BR / DE groups and on all groups with >= MIN_TEST_YEARS test years, all
years and the CV years 2018-2023, val and test side by side.
Target: deviation from the unit's trend (one slope per crop x country, one intercept per unit, fitted on the training
years of the fold); trend = baseline method; the others predict the deviation, scaled by its SD per crop x country.
Methods:
    trend   the trend alone
    ridge   per crop x country, ridge on 30-day means of the variant's daily features (17 windows; cumulative GDD at
            the window end), alpha by 3-fold grouped CV over the training years
    lstm    LSTMv2 (scripts/LSTM/lstm_v2.py) on the 510 daily steps, crop and country one-hot (+ location) as static
            inputs, one model for all crop x country groups, group-balanced sampling of 32k region-years per epoch,
            early stopping on the val year, MEMBERS seeds averaged (ensemble)
Variants (inputs besides crop / country one-hot):
    a      NDVI (+ observed flag)
    b      a + raw daily weather: tavg, tmax, tmin, prec, rad
    c      a + agronomic: gdd, cumulative gdd, kdd, frost, et0, wb, wb30, rad
    d      a + the same as anomalies against the series' 2001-2017 climatology
    cd_loc         indices and anomalies together (c + d inputs, cumulative GDD of both) + location
    cw_loc         indices + raw tavg, tmax, tmin, prec (c + b inputs) + location
    c_loconly      c_loc without the country one-hot: crop + location are the only static inputs (countries not
           in CY-Bench, e.g. CH / UY, then need nothing new)
    c_loc, d_loc   c / d + location of the unit, encoded with sin / cos (src/cybench.py location_encoding: point on
           the unit sphere + sin / cos of lat and lon at 1, 4, 16 degree wavelengths; 15 static inputs)
LSTM runs (method names):
    lstm                as above
    lstm_conv           + learned compression in front of the LSTM: Conv1d over time (CONV: 32 channels, 7-day
                        kernel, stride 5 -> 102 steps), batch norm, ReLU, dropout; inputs stay daily
    lstm_conv_reg       + regularisation against memorising years (REG): dropout 0.4, weight decay 1e-3, and in
                        training Gaussian noise (0.1 SD) on the standardised inputs, a random shift of the window by
                        +-10 days, NDVI scaled by U(0.75, 1.25) and offset by N(0, 0.1) (standardised units)
    lstm_conv_reg_full  as lstm_conv_reg, but every epoch is one full pass over all training region-years (no
                        subsampling); balancing moves into the loss: weight 1 / sqrt(region-years of the group),
                        normalised to mean 1 (the val loss weights the groups by sqrt of their size alike)
    lstm_conv_reg_full_big   as lstm_conv_reg_full, larger: LSTM 128 units, conv 64 channels, head 128
    lstm_conv_reg_full_clean as lstm_conv_reg_full, but the network neither trains nor stops on flagged labels
                        (docs/cybench_data_audit.md): values equal to the unit's year before, units with a level jump,
                        units on an empty crop mask. Trend, SD and the test set stay as in the reference (paired;
                        excluded units still get their own trend). Needs audit_units.parquet (07_data_audit.py).
    lstm_conv_reg_full_attn  as lstm_conv_reg_full, plus attention pooling over time: a learned score per conv step
                        (v . tanh(W o_t)) of the LSTM outputs o_t, softmax over the 102 steps, the weighted mean
                        of o_t joins the last hidden state at the head; mean attention per group and fold of the
                        test region-years -> <work_dir>/cybench/attention/<run>.parquet (step j = window day stride x j, column stride)
    lstm_conv_reg_full_clean_attn  the same on top of lstm_conv_reg_full_clean
    lstm_conv_reg_full_attn4    as lstm_conv_reg_full_attn with 4 attention heads (4 learned scores per step, 4
                        weighted means of o_t join the last hidden state; saved attention = mean over the heads)
    lstm_conv_reg_full_attn_st3 as lstm_conv_reg_full_attn with conv stride 3 (170 steps of 3 days instead of 102 x 5)
    lstm_conv_reg_full_attn_h128 as lstm_conv_reg_full_attn with LSTM hidden size 128 (head 64 as before)
    Data-caveat runs, each one change on top of lstm_conv_reg_full_attn (user 2026-11-15):
    lstm_conv_reg_full_attn_share  + crop share of the unit as a static input, sqrt(share / 100) (WorldCereal crop
                        area / unit area; lets the model learn how far to trust the mixed NDVI; a field = 1)
    lstm_conv_reg_full_attn_env    NDVI upper envelope against cloud dips (CY-Bench's QA ranking skips the main
                        cloud flag): per series over the observations, ENV["iter"] times y = max(y, Savitzky-Golay(y)), then one final SG pass, then
                        daily interpolation as before (cached in region_daily_world/ndvi_env.npy)
    lstm_conv_reg_full_attn_huber  Huber training loss (2 x huber, delta HUBER on the z-scored target: = squared error
                        below delta, linear above) against label noise; early stopping on the squared error as before
    lstm_conv_reg_full_attn_uslope trend with unit slopes partially pooled to the group slope (empirical Bayes:
                        b_u = b_g + tau2 / (tau2 + s2 / Sxx_u) (b_u,raw - b_g)); new units / units with < 3 years
                        keep the group slope. Changes trend, target and test trend; does not carry over to new fields
    Last training-setting batch on the reference lstm_conv_reg_full_attn_uslope (user 2026-11-16), one change each:
    lstm_conv_reg_full_attn_uslope_usd    target scaled per unit: residual SD of the unit pooled to the group SD,
                        sqrt((sum r^2 + USD_PRIOR sd_g^2) / (n_u - 1 + USD_PRIOR)) (new units: group SD)
    lstm_conv_reg_full_attn_uslope_lr5    learning rate 5e-4 (1e-3)
    lstm_conv_reg_full_attn_uslope_do3    dropout 0.3, weight decay 1e-4 (0.4, 1e-3)
    lstm_conv_reg_full_attn_uslope_noaug  no augmentation (window shift, input noise, NDVI scale / offset)
    lstm_conv_reg_full_attn_uslope_ndvi250  NDVI and its observed flag from our 250 m MODIS NDVI (scripts/cybench/
                        14_ndvi250_world.py: Terra + Aqua 16-day composites, crop mask per year, composites with < 50 %
                        valid mask weight dropped, dated at the composite middle) instead of CY-Bench's 5 km NDVI, then
                        the same daily interpolation; series without enough 250 m composites (all of CN, which timed
                        out, and units without data) keep CY-Bench's NDVI (user 2026-11-24, variant 1; cached in
                        region_daily_world/ndvi250_<mask>.npz, source per series in ndvi250_<mask>_source.parquet)
    lstm_conv_reg_full_attn_uslope_ndvi250s  the same with the static crop mask (WorldCereal 2021) in every year: the
                        per-year mask switches to EUCROPMAP only in 2018 / 2022 in the EU, which shifts the NDVI in
                        exactly those years (maize CZ +0.07 in Jun-Aug of the 2018 drought; user 2026-11-24)
    lstm_conv_reg_full_attn_uslope_ndvi250s_soil  the reference (ndvi250s) plus soil (user 2026-11-27: the region
                        model now stands alone, so the inputs that fields lack may come in): daily GLDAS soil moisture
                        ssm / rsm (CY-Bench soil_moisture, from 2003-02-01; earlier days and gaps filled with the
                        series' day-of-year climatology, series without data with their group's mean; cached in
                        region_daily_world/soil_moisture.npy) as dynamic inputs, WISE awc / bulk_density /
                        drainage_class (CY-Bench soil.parquet, z-scored, missing = 0) as static inputs; labels with
                        the FAOSTAT shift corrections (src/cybench.py FAO_SHIFT: maize PT +1 -> 0, wheat IN 0 -> -1;
                        so maize PT / wheat IN are not comparable with the reference)
    lstm_conv_reg_full_attn_uslope_nogw   no group weights (user 2026-11-23: "everything in as is"): every
                        region-year weighs the same in the loss, so the big groups (BR maize, US) dominate; the val
                        loss is the plain mean over the val region-years alike. Labels cleaned and shifted as before
    lstm_conv_reg_full_nogw  the same on the first world model lstm_conv_reg_full (user 2026-11-25: "as if it were the
                        first thing we tried, with the settings from the start"): no attention, group trend slopes,
                        CY-Bench NDVI, no group weights
    tf_conv_reg_full    as lstm_conv_reg_full_attn, but a transformer encoder replaces the LSTM (full temporal
                        attention between the 102 conv steps): static inputs joined to every step, linear projection
                        to TF["dim"], learned position embedding per step, TF["layers"] pre-norm encoder layers
                        (TF["heads"] heads, feed-forward 2 x dim), then the attention pooling of the *_attn runs
    tf_conv_reg_full_wu as tf_conv_reg_full with transformer-typical training: lr 3e-4, linear warm-up over the
                        first epoch
    lstm_conv_reg_full_clean_cs  + crop-share loss weight min(1, max(SHARE_FLOOR, share / SHARE_FULL)) per
                        region-year (share = WorldCereal crop area / unit area, docs/cybench_crop_share.md),
                        normalised to mean 1 within each group (no group gets heavier; user 2026-11-14: no extra
                        Europe weight yet), times the group weight
    lstm_conv_reg_3v    + early stopping on three val years (the next three, cyclic; all left out of training)
Weighting by place instead of country (user 2026-11-30):
    lstm_conv_reg_full_attn_uslope_ndvi250s_geo1  the reference (ndvi250s) with the loss weight 1 / sqrt(region-years
                        of the same crop in the same 1 x 1 degree cell of the unit's centre) instead of per crop x
                        country, and the val loss averaged over those cells (weighted by sqrt of their size) instead of
                        over the groups: areas with many small units (BR municipalities, US counties, DE districts) no
                        longer count more than areas with few large ones, and borders play no part. A 0.1 degree grid
                        would give nearly every unit its own cell, i.e. the unweighted *_nogw run.
In-season runs (user 2026-11-30, feasibility check for an in-season thesis; meant for --walk-forward):
    lstm_conv_reg_full_attn_uslope_ndvi250s_cut<k>  the reference (ndvi250s) with every input after
                        (typical harvest - k days) set to "no data" (standardised value 0, NDVI observed flag 0;
                        cumulated inputs stop growing), in training and prediction, k in CUTS. Typical harvest = the
                        median WorldCereal end of season (CY-Bench crop_calendar eos) of the crop x country, on the
                        window's day axis; climatological, so nothing about the year's own timing leaks. cut0 = up to
                        the harvest (the reference also sees the days after it, to 31 Dec). Report:
                        docs/cybench_inseason.md (walk-forward, each group's last WF_LAST test years).
Tree model and blend (user 2026-11-27: a second, different model next to the LSTM, averaged):
    xgb_uslope_ndvi250s XGBoost (XGB), one model for all groups, on the ridge features of the variant (30-day means,
                        cumulative GDD, location) with the 250 m NDVI (static mask) and crop / country one-hot;
                        target and trend as the reference (unit slopes); loss weight 1 / sqrt(group size) as the
                        LSTM; early stopping on the val year; MEMBERS seeds (row / column subsampling) averaged
    blend_xgb           mean of xgb_uslope_ndvi250s and the reference REF_RUN (fixed 1:1, nothing fitted) ->
                        blend_xgb_<variant>.parquet; compare it also with REF_RUN_6m (6 LSTM members), since the
                        blend averages more models than the 3-member reference
Walk-forward (--walk-forward N; user 2026-11-28, the protocol of the CY-Bench benchmark paper instead of leave one
year out): test years = the last N years; for test year T the training uses only years before T - 1, val year =
T - 1 (early stopping only), so nothing from T or later is seen, as in a real forecast (the trend is fitted on the
training years and extrapolated two years). Outputs in <work_dir>/cybench/baselines_world_wf/; report
docs/cybench_walk_forward.md: the same run under leave one year out (baselines_world/, same test years) next to it;
each group is scored on its own last WF_LAST test years (as the paper: European statistics mostly end in 2020).
Outputs: <work_dir>/cybench/baselines_world/<method>_<variant>.parquet (role, fold, series, crop, country, adm_id,
year, obs, trend, pred), docs/cybench_baselines_world.md (val and test side by side).
"""
from __future__ import annotations

import argparse
import importlib
import functools
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "LSTM"))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

LSTMv2 = importlib.import_module("lstm_v2").LSTMv2

PAIRS = [(c, cc) for c in ("maize", "wheat") for cc in ("AR", "BR", "DE")]   # our groups, scored separately
NDVI = ["ndvi", "ndvi_obs"]
VARIANTS = {
    "a": (NDVI, None, False),
    "b": (NDVI + cb.WEATHER, None, False),
    "c": (NDVI + cb.AGRO + ["rad"], "gdd", False),
    "d": (NDVI + cb.ANOM, "gdd_a", False),
    "c_loc": (NDVI + cb.AGRO + ["rad"], "gdd", True),
    "c_loconly": (NDVI + cb.AGRO + ["rad"], "gdd", True),   # as c_loc without the country one-hot (NO_COUNTRY)
    "cd_loc": (NDVI + cb.AGRO + ["rad"] + cb.ANOM, ("gdd", "gdd_a"), True),
    "cw_loc": (NDVI + cb.AGRO + ["rad", "tavg", "tmax", "tmin", "prec"], "gdd", True),
    "d_loc": (NDVI + cb.ANOM, "gdd_a", True),
}
NO_COUNTRY = {"c_loconly"}   # variants without the country one-hot (location only)
CV_YEARS = range(2018, 2024)
BIN = 30
HP = {"hidden": 64, "layers": 1, "head": 64, "dropout": 0.2, "lr": 1e-3, "wd": 1e-4, "batch": 512,
      "epoch_samples": 32768, "max_epochs": 40, "patience": 6}
ALPHAS = [0.1, 1, 10, 100, 1000, 10000]
VERBOSE = False
CUTS = (0, 30, 60, 90)   # in-season runs: days before the typical harvest (user 2026-11-30)
LSTM_RUNS = {"lstm": {"conv": False, "reg": False, "val_years": 1},
             "lstm_conv": {"conv": True, "reg": False, "val_years": 1},
             "lstm_conv_reg": {"conv": True, "reg": True, "val_years": 1},
             "lstm_conv_reg_3v": {"conv": True, "reg": True, "val_years": 3},
             "lstm_conv_reg_full": {"conv": True, "reg": True, "val_years": 1, "full": True},
             "lstm_conv_reg_full_big": {"conv": True, "reg": True, "val_years": 1, "full": True,
                                        "hidden": 128, "channels": 64, "head": 128},
             "lstm_conv_reg_full_clean": {"conv": True, "reg": True, "val_years": 1, "full": True, "clean": True},
             "lstm_conv_reg_full_clean_cs": {"conv": True, "reg": True, "val_years": 1, "full": True, "clean": True,
                                             "share_weight": True},
             "lstm_conv_reg_full_attn": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True},
             "lstm_conv_reg_full_clean_attn": {"conv": True, "reg": True, "val_years": 1, "full": True, "clean": True,
                                               "attn": True},
             "lstm_conv_reg_full_attn4": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                          "attn_heads": 4},
             "lstm_conv_reg_full_attn_st3": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                             "stride": 3},
             "lstm_conv_reg_full_attn_h128": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                              "hidden": 128},
             "lstm_conv_reg_full_attn_share": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                               "share_input": True},
             "lstm_conv_reg_full_attn_env": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                             "ndvi_env": True},
             "lstm_conv_reg_full_attn_huber": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                               "huber": True},
             "lstm_conv_reg_full_attn_uslope": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                                "unit_slope": True},
             "lstm_conv_reg_full_attn_uslope_usd": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True, "unit_slope": True,
                                                    "unit_sd": True},
             "lstm_conv_reg_full_attn_uslope_lr5": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True, "unit_slope": True,
                                                    "lr": 5e-4},
             "lstm_conv_reg_full_attn_uslope_do3": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True, "unit_slope": True,
                                                    "dropout": 0.3, "wd": 1e-4},
             "lstm_conv_reg_full_attn_uslope_noaug": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True, "unit_slope": True,
                                                      "aug": False},
             "lstm_conv_reg_full_attn_uslope_ndvi250": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                                        "unit_slope": True, "ndvi250": "yearly"},
             "lstm_conv_reg_full_attn_uslope_ndvi250s": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True,
                                                         "unit_slope": True, "ndvi250": "static"},
             "lstm_conv_reg_full_attn_uslope_ndvi250s_soil": {"conv": True, "reg": True, "val_years": 1, "full": True,
                                                              "attn": True, "unit_slope": True, "ndvi250": "static",
                                                              "soil": True, "fao_shift": True},
             **{f"lstm_conv_reg_full_attn_uslope_ndvi250s_cut{k}": {"conv": True, "reg": True, "val_years": 1,
                                                                    "full": True, "attn": True, "unit_slope": True,
                                                                    "ndvi250": "static", "cut": k}
                for k in CUTS},
             "lstm_conv_reg_full_attn_uslope_ndvi250s_geo1": {"conv": True, "reg": True, "val_years": 1, "full": True,
                                                              "attn": True, "unit_slope": True, "ndvi250": "static",
                                                              "geo_weight": 1.0},
             "lstm_conv_reg_full_attn_uslope_nogw": {"conv": True, "reg": True, "val_years": 1, "full": True, "attn": True, "unit_slope": True,
                                                     "group_weight": False},
             "lstm_conv_reg_full_nogw": {"conv": True, "reg": True, "val_years": 1, "full": True, "group_weight": False},
             "tf_conv_reg_full": {"conv": True, "reg": True, "val_years": 1, "full": True, "tf": True},
             "tf_conv_reg_full_wu": {"conv": True, "reg": True, "val_years": 1, "full": True, "tf": True,
                                     "lr": 3e-4, "warmup": 1}}
TF = {"dim": 64, "heads": 4, "layers": 2}
TREE_RUNS = {"xgb_uslope_ndvi250s": {"val_years": 1, "unit_slope": True, "ndvi250": "static"}}
XGB = {"n_estimators": 5000, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 20, "subsample": 0.8,
       "colsample_bytree": 0.5, "reg_lambda": 1.0, "early_stopping_rounds": 100}
SOIL = ["awc", "bulk_density", "drainage_class"]
WF_LAST = 5   # walk-forward report: each group's last WF_LAST test years
SHARE_FULL, SHARE_FLOOR = 15.0, 0.25   # crop share (%) with full loss weight; lowest weight
MIN_TEST_YEARS = 8    # world summaries: groups with at least this many test years
CONV = {"channels": 32, "kernel": 7, "stride": 5}
ENV = {"window": 9, "order": 2, "iter": 3, "final": 5}   # NDVI upper envelope (Savitzky-Golay, in observations)
HUBER = 1.5
NDVI250 = {"min_valid": 0.5, "mid": 8, "min_share": 0.3}   # *_ndvi250*: least valid mask weight of a composite,
#   days from composite start to its middle, least share of the 2001-2023 composites a series needs (else CY-Bench)
USD_PRIOR = 5   # *_usd: prior degrees of freedom of the group SD when a unit's own residual SD is pooled to it
REG = {"dropout": 0.4, "wd": 1e-3, "noise": 0.1, "shift": 10, "ndvi_scale": 0.25, "ndvi_offset": 0.1}


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


# ---------------------------------------------------------------------------------------------------- data
def load_data(work: Path, fao: bool = False) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    cyb = work / "cybench"
    y = cb.labels(cyb, None, clean=True, fao=fao)
    out, pairs = cyb / "region_daily_world", sorted(set(zip(y["crop"], y["country"])))
    if not (out / "values.npy").exists():
        print(f"building {out.name}", flush=True)
        units = {p: sorted(g["adm_id"].unique()) for p, g in y.groupby(["crop", "country"])}
        cb.build_region_daily(cyb, pairs, units, out)
    X = np.load(out / "values.npy", mmap_mode="r")
    series = pd.read_parquet(out / "series.parquet").reset_index(names="series")
    rows = y.merge(series, on=["crop", "country", "adm_id"])[["series", "crop", "country", "adm_id", "year", "yield"]]
    rows["start"] = cb.first_index(rows["year"].to_numpy())
    rows["group"] = rows["crop"] + " " + rows["country"]
    rows = rows.reset_index(drop=True)
    # label flags of the data audit (used by the *_clean runs) and the crop share (*_cs)
    o = rows.sort_values(["series", "year"])
    same = ((o["series"] == o["series"].shift()) & (o["year"] == o["year"].shift() + 1)
            & np.isclose(o["yield"], o["yield"].shift()))
    rows["same_prev"] = same.reindex(rows.index).to_numpy()
    key = ["crop", "country", "adm_id"]
    au = cyb / "audit_units.parquet"
    if au.exists():
        u = pd.read_parquet(au, columns=key + ["jump", "mask0"]).drop_duplicates(key)
        rows = rows.merge(u, on=key, how="left")
    else:
        rows["jump"], rows["mask0"] = np.nan, np.nan
    rows["flagged"] = (rows["same_prev"] | rows["jump"].fillna(False).astype(bool)
                       | rows["mask0"].fillna(False).astype(bool))
    cm = pd.read_parquet(cyb / "crop_mask.parquet", columns=key + ["crop_area_percentage"]).drop_duplicates(key)
    rows = rows.merge(cm, on=key, how="left").rename(columns={"crop_area_percentage": "share"})
    rows["share"] = rows["share"].fillna(rows["share"].median())
    return X, series, rows


def folds(rows: pd.DataFrame, val_years: int = 1, walk_forward: int = 0) -> list[tuple[int, list[int]]]:
    """(test year, val years): the val years are the next val_years years, cyclic; walk_forward = N: the last N years,
    each with the year before as val year."""
    yrs = sorted(rows["year"].unique())
    if walk_forward:
        return [(t, [t - 1]) for t in yrs[-walk_forward:]]
    return [(t, [yrs[(i + j) % len(yrs)] for j in range(1, val_years + 1)]) for i, t in enumerate(yrs)]


# ---------------------------------------------------------------------------------------------------- trend
def trend(train: pd.DataFrame, rows: pd.DataFrame, unit_slope: bool = False) -> np.ndarray:
    """Unit intercept + one slope per group, fitted on train, evaluated for rows (new units: group mean intercept).
    unit_slope: unit slopes partially pooled to the group slope (empirical Bayes, see lstm_conv_reg_full_attn_uslope)."""
    out = np.full(len(rows), np.nan)
    for g, d in train.groupby("group"):
        x = d["year"] - d.groupby("series")["year"].transform("mean")
        v = d["yield"] - d.groupby("series")["yield"].transform("mean")
        b = (x * v).sum() / (x * x).sum() if (x * x).sum() > 0 else 0.0
        bu = pd.Series(b, index=d["series"].unique())
        if unit_slope:
            sxx, sxv, n = (x * x).groupby(d["series"]).sum(), (x * v).groupby(d["series"]).sum(), d.groupby("series").size()
            ok = (n >= 3) & (sxx > 0)
            if ok.sum() >= 3:
                s2 = ((v - b * x) ** 2).sum() / max(len(d) - len(n) - 1, 1)     # residual variance of the group fit
                raw = sxv[ok] / sxx[ok]
                tau2 = max(float(((raw - b) ** 2).mean() - (s2 / sxx[ok]).mean()), 0.0)   # between-unit slope var.
                bu[ok[ok].index] = b + tau2 / (tau2 + s2 / sxx[ok]) * (raw - b)
        icpt = d.groupby("series")["yield"].mean() - bu * d.groupby("series")["year"].mean()
        m = (rows["group"] == g).to_numpy()
        r = rows.loc[m, "series"]
        out[m] = r.map(icpt).fillna(icpt.mean()).to_numpy() + r.map(bu).fillna(b).to_numpy() * rows.loc[m, "year"].to_numpy()
    return out


# ---------------------------------------------------------------------------------------------------- ridge
def bin_features(X, rows: pd.DataFrame, feats: list[str], cum, series: pd.DataFrame, loc: bool,
                 chunk: int = 4096, ndvi: np.ndarray | None = None) -> np.ndarray:
    """ndvi: daily NDVI (series, days) in place of the cube's (the 250 m NDVI of the *_ndvi250* runs)."""
    fi = [cb.FEATURES.index(f) for f in feats if f != "ndvi_obs"]
    nb = cb.N_DAYS // BIN
    parts = []
    for a in range(0, len(rows), chunk):
        r = rows.iloc[a:a + chunk]
        idx = r["start"].to_numpy()[:, None] + np.arange(nb * BIN)
        w = np.asarray(X[r["series"].to_numpy()[:, None], idx][..., fi], dtype=np.float32)   # (n, days, f)
        if ndvi is not None:
            w[..., [cb.FEATURES[i] for i in fi].index("ndvi")] = ndvi[r["series"].to_numpy()[:, None], idx]
        b = w.reshape(len(r), nb, BIN, len(fi)).mean(axis=2).reshape(len(r), -1)
        cols = [b]
        names = [cb.FEATURES[i] for i in fi]
        for cf in ((cum,) if isinstance(cum, str) else (cum or ())):
            cols.append(w[..., names.index(cf)].reshape(len(r), nb, BIN).sum(axis=2).cumsum(axis=1))
        if loc:
            ll = series.loc[r["series"], ["lat", "lon"]].to_numpy(np.float64)
            cols.append(cb.location_encoding(ll[:, 0], ll[:, 1]))
        parts.append(np.concatenate(cols, axis=1))
    return np.concatenate(parts)


def ridge_fit_predict(F: np.ndarray, z: np.ndarray, yrs: np.ndarray, Fp: np.ndarray) -> np.ndarray:
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A, Ap = (F - mu) / sd, (Fp - mu) / sd
    uy = np.unique(yrs)
    grp = np.searchsorted(uy, yrs) % 3

    def solve(A_, z_, alpha):
        return np.linalg.solve(A_.T @ A_ + alpha * np.eye(A_.shape[1]), A_.T @ (z_ - z_.mean())), z_.mean()

    best, best_err = ALPHAS[0], np.inf
    for alpha in ALPHAS:
        err = 0.0
        for k in range(3):
            tr, va = grp != k, grp == k
            if va.sum() == 0 or tr.sum() == 0:
                continue
            w, c = solve(A[tr], z[tr], alpha)
            err += ((A[va] @ w + c - z[va]) ** 2).sum()
        if err < best_err:
            best, best_err = alpha, err
    w, c = solve(A, z, best)
    return Ap @ w + c


# ---------------------------------------------------------------------------------------------------- lstm
def ndvi_envelope(X, work: Path) -> np.ndarray:
    """Daily NDVI upper envelope per series (ENV), (series, days) float16, cached next to the cube."""
    f = work / "cybench" / "region_daily_world" / "ndvi_env.npy"
    if f.exists():
        return np.load(f)
    from scipy.signal import savgol_filter
    print("building ndvi_env.npy", flush=True)
    iv, io = cb.FEATURES.index("ndvi"), cb.FEATURES.index("ndvi_obs")
    out = np.empty(X.shape[:2], np.float16)
    for s in range(X.shape[0]):
        v, o = np.asarray(X[s, :, iv], np.float32), np.asarray(X[s, :, io])
        day = np.flatnonzero(o > 0)
        if len(day) < ENV["window"]:
            out[s] = v
            continue
        y = v[day]
        for _ in range(ENV["iter"]):
            y = np.maximum(y, savgol_filter(y, ENV["window"], ENV["order"]))
        y = savgol_filter(y, ENV["final"], ENV["order"])
        out[s] = cb.ndvi_daily(day, y, X.shape[1])[0]
    np.save(f, out)
    return out


def ndvi250_daily(X, series: pd.DataFrame, work: Path, mask: str) -> tuple[np.ndarray, np.ndarray]:
    """Daily NDVI and observed flag per series from the 250 m NDVI with crop mask `mask` (static / yearly; NDVI250),
    (series, days) float16 each, cached next to the cube; series without enough 250 m composites keep the cube's
    CY-Bench NDVI."""
    d = work / "cybench" / "region_daily_world"
    f = d / f"ndvi250_{mask}.npz"
    if f.exists():
        z = np.load(f)
        return z["ndvi"], z["obs"]
    print(f"building {f.name}", flush=True)
    iv, io = cb.FEATURES.index("ndvi"), cb.FEATURES.index("ndvi_obs")
    nd, ob = np.empty(X.shape[:2], np.float16), np.empty(X.shape[:2], np.float16)
    root, src = work / "cybench" / "ndvi250" / "world", []
    for (crop, cc), g in series.groupby(["crop", "country"]):
        p = root / f"{crop}_{cc}.parquet"
        T = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["adm_id", "date", "mask", "ndvi", "valid"])
        n_comp = T["date"].nunique()
        T = T[(T["mask"] == mask) & (T["valid"] >= NDVI250["min_valid"]) & T["ndvi"].notna()]
        T = T.assign(day=(pd.to_datetime(T["date"]) - cb.ORIGIN).dt.days + NDVI250["mid"])
        by = dict(tuple(T.groupby("adm_id")))
        for s, a in zip(g["series"], g["adm_id"]):
            u = by.get(a)
            if u is not None and len(u) >= NDVI250["min_share"] * n_comp:
                u = u.groupby("day")["ndvi"].mean()         # Terra and Aqua on the same day (none expected)
                nd[s], ob[s] = cb.ndvi_daily(u.index.to_numpy(), u.to_numpy(np.float32), X.shape[1])
                src.append((s, crop, cc, a, "250m", len(u)))
            else:
                nd[s], ob[s] = X[s, :, iv], X[s, :, io]
                src.append((s, crop, cc, a, "cybench", 0 if u is None else len(u)))
    np.savez(f, ndvi=nd, obs=ob)
    S = pd.DataFrame(src, columns=["series", "crop", "country", "adm_id", "source", "composites"])
    S.to_parquet(d / f"ndvi250_{mask}_source.parquet", index=False)
    print(S.groupby("source").size().to_string(), flush=True)
    return nd, ob


def soil_daily(series: pd.DataFrame, work: Path) -> np.ndarray:
    """Daily soil moisture ssm / rsm per series on the cube's days (series, days, 2) float16, cached next to the
    cube: days before the data start (2003-02-01) and gaps from the series' day-of-year climatology, series without
    data from their group's mean series (else the mean of all)."""
    d = work / "cybench" / "region_daily_world"
    f = d / "soil_moisture.npy"
    if f.exists():
        return np.load(f)
    print("building soil_moisture.npy", flush=True)
    days = pd.date_range(cb.ORIGIN, cb.LAST_INPUT, freq="D")
    doy = days.dayofyear.to_numpy().clip(max=365) - 1
    out = np.full((len(series), len(days), 2), np.nan, np.float32)
    missing, filled = [], 0
    for (crop, cc), g in series.groupby(["crop", "country"]):
        p = work / "cybench" / "soil_moisture" / f"{crop}_{cc}.parquet"
        m = pd.read_parquet(p) if p.exists() else pd.DataFrame(columns=["adm_id", "date", "ssm", "rsm"])
        m["date"] = pd.to_datetime(m["date"])
        by = dict(tuple(m.groupby("adm_id")))
        for s, a in zip(g["series"], g["adm_id"]):
            u = by.get(a)
            if u is None:
                missing.append(s)
                filled += 1
                continue
            v = u.groupby("date")[["ssm", "rsm"]].mean().reindex(days).to_numpy(np.float32, copy=True)
            for k in range(2):
                clim = pd.Series(v[:, k]).groupby(doy).mean().reindex(range(365)).interpolate(limit_direction="both")
                v[:, k] = np.where(np.isnan(v[:, k]), clim.to_numpy()[doy], v[:, k])
            out[s] = v
        rest = [s for s in g["series"] if s in set(missing)]
        known = [s for s in g["series"] if s not in set(missing)]
        if rest and known:
            out[rest] = out[known].mean(axis=0)
            missing = [s for s in missing if s not in set(rest)]
    if missing:
        out[missing] = np.nanmean(out, axis=0)
    np.save(f, out.astype(np.float16))
    print(f"  soil moisture: {len(series)} series, without own data {filled}", flush=True)
    return out.astype(np.float16)


def soil_static(series: pd.DataFrame, work: Path) -> np.ndarray:
    """WISE soil properties SOIL per series, z-scored over the series, missing = 0 (series, 3)."""
    s = series.merge(pd.read_parquet(work / "cybench" / "soil.parquet").drop_duplicates(["crop", "country", "adm_id"]),
                     on=["crop", "country", "adm_id"], how="left")[SOIL].astype(float)
    return ((s - s.mean()) / s.std()).fillna(0.0).to_numpy(np.float32)


def cut_days(series: pd.DataFrame, work: Path, k: int) -> np.ndarray:
    """Per series: last window day with inputs = median end of season (CY-Bench crop_calendar eos, day of year of the
    harvest year) of its crop x country on the window's day axis, minus k; groups without a calendar take their
    crop's median."""
    cal = pd.read_parquet(work / "cybench" / "crop_calendar.parquet").drop_duplicates(["crop", "country", "adm_id"])
    cal["day"] = 365 + np.round(cal["eos"]) - 2 - cb.DAY_FIRST   # 1 Jan Y + eos - 1 minus the window start
    g = cal.groupby(["crop", "country"])["day"].median()
    d = pd.Series([g.get((c, k_), np.nan) for c, k_ in zip(series["crop"], series["country"])], index=series.index)
    miss = d.isna()
    if miss.any():
        d[miss] = series.loc[miss, "crop"].map(cal.groupby("crop")["day"].median())
        print(f"  cut: {series.loc[miss, ['crop', 'country']].drop_duplicates().shape[0]} groups without a crop "
              "calendar take their crop's median", flush=True)
    return np.clip(d.to_numpy() - k, 0, cb.N_DAYS - 1)


class Batcher:
    """Region-year windows gathered on the GPU from the daily cube of one variant."""

    def __init__(self, X, series: pd.DataFrame, feats: list[str], cum, loc: bool, dev, cut: np.ndarray | None = None,
                 country: bool = True, share: np.ndarray | None = None, ndvi_env: np.ndarray | None = None,
                 ndvi_obs: tuple[np.ndarray, np.ndarray] | None = None, extra_dyn: np.ndarray | None = None,
                 extra_static: np.ndarray | None = None):
        fi = [cb.FEATURES.index(f) for f in feats]
        self.X = torch.from_numpy(np.ascontiguousarray(X[:, :, fi])).to(dev)          # float16
        if extra_dyn is not None:   # more daily inputs after the variant's (soil moisture of the *_soil run)
            self.X = torch.cat([self.X, torch.from_numpy(extra_dyn).to(dev)], dim=2)
        if ndvi_env is not None:   # NDVI upper envelope in place of the raw NDVI (lstm_conv_reg_full_attn_env)
            self.X[:, :, feats.index("ndvi")] = torch.from_numpy(ndvi_env).to(dev)
        if ndvi_obs is not None:   # another NDVI with its own observed flag (lstm_conv_reg_full_attn_uslope_ndvi250)
            self.X[:, :, feats.index("ndvi")] = torch.from_numpy(ndvi_obs[0]).to(dev)
            self.X[:, :, feats.index("ndvi_obs")] = torch.from_numpy(ndvi_obs[1]).to(dev)
        self.cum = [feats.index(c) for c in ((cum,) if isinstance(cum, str) else (cum or ()))]   # cumulated inputs
        self.ndvi = feats.index("ndvi") if "ndvi" in feats else None
        self.flag = feats.index("ndvi_obs") if "ndvi_obs" in feats else None
        self.days = torch.arange(cb.N_DAYS, device=dev)
        # in-season runs: last window day with inputs per series (later days = no data)
        self.cut = None if cut is None else torch.from_numpy(cut.astype(np.int64)).to(dev)
        self.dev = dev
        sample = self.X[:, ::7].float()
        self.mu = sample.mean(dim=(0, 1))
        self.sd = sample.std(dim=(0, 1)).clamp_min(1e-6)
        if "ndvi_obs" in feats:   # flags stay 0 / 1
            k = feats.index("ndvi_obs")
            self.mu[k], self.sd[k] = 0.0, 1.0
        crop = pd.get_dummies(series["crop"]).reindex(columns=["maize", "wheat"], fill_value=0)
        ctry = pd.get_dummies(series["country"]).reindex(columns=sorted(series["country"].unique()), fill_value=0)
        st = [crop.to_numpy(np.float32)] + ([ctry.to_numpy(np.float32)] if country else [])
        if loc:
            ll = series[["lat", "lon"]].to_numpy(np.float64)
            st.append(cb.location_encoding(ll[:, 0], ll[:, 1]))
        if share is not None:   # crop share per series (lstm_conv_reg_full_attn_share)
            st.append(np.sqrt(np.clip(share, 0, 100) / 100)[:, None].astype(np.float32))
        if extra_static is not None:   # soil properties of the *_soil run
            st.append(extra_static)
        self.S = torch.from_numpy(np.concatenate(st, axis=1)).to(dev)
        self.cum_mu = self.cum_sd = None
        if self.cum:
            s = torch.randint(0, self.X.shape[0], (2048,), device=dev)
            t = torch.randint(0, self.X.shape[1] - cb.N_DAYS, (2048,), device=dev)
            c = self._raw(s, t)[..., self.cum].float().cumsum(1)                  # (n, days, n_cum)
            self.cum_mu, self.cum_sd = c.mean(dim=(0, 1)), c.std(dim=(0, 1)).clamp_min(1e-6)

    def _raw(self, s, t):
        return self.X[s[:, None], t[:, None] + self.days]

    @property
    def n_dyn(self) -> int:
        return self.X.shape[2] + len(self.cum)

    @property
    def n_in(self) -> int:
        return self.n_dyn + self.S.shape[1]

    def __call__(self, s: torch.Tensor, t: torch.Tensor, aug: bool = False):
        limit = None if self.cut is None else t + self.cut[s]          # last cube day with inputs (before any shift)
        if aug:   # random shift of the window (REG["shift"] days), kept inside the input years
            t = (t + torch.randint(-REG["shift"], REG["shift"] + 1, t.shape, device=t.device)).clamp(
                0, self.X.shape[1] - cb.N_DAYS)
        x = self._raw(s, t).float()
        z = (x - self.mu) / self.sd
        late = None if limit is None else (t[:, None] + self.days) > limit[:, None]     # (n, days)
        if late is not None:
            x = x.masked_fill(late[..., None], 0.0)
        if aug:
            noise = torch.randn_like(z) * REG["noise"]
            if self.flag is not None:
                noise[..., self.flag] = 0
            z = z + noise
            if self.ndvi is not None:
                a = 1 + (torch.rand(len(s), 1, device=z.device) * 2 - 1) * REG["ndvi_scale"]
                b = torch.randn(len(s), 1, device=z.device) * REG["ndvi_offset"]
                z[..., self.ndvi] = z[..., self.ndvi] * a + b
        if late is not None:   # after the augmentation, so "no data" stays exactly 0 (= flag 0, mean value)
            z = z.masked_fill(late[..., None], 0.0)
        parts = [z]
        if self.cum:
            parts.append((x[..., self.cum].cumsum(1) - self.cum_mu) / self.cum_sd)
        return torch.cat(parts, dim=-1), self.S[s]


class ConvLSTM(torch.nn.Module):
    """Learned compression of the daily inputs (Conv1d over time, CONV) in front of LSTMv2."""

    def __init__(self, n_dyn: int, n_static: int, dropout: float, channels: int | None = None,
                 hidden: int | None = None, head: int | None = None, attn: bool = False, heads: int = 1,
                 stride: int | None = None):
        super().__init__()
        c, k, st = channels or CONV["channels"], CONV["kernel"], stride or CONV["stride"]
        h, hd = hidden or HP["hidden"], head or HP["head"]
        self.conv = torch.nn.Sequential(torch.nn.Conv1d(n_dyn, c, k, stride=st, padding=k // 2),
                                        torch.nn.BatchNorm1d(c), torch.nn.ReLU(), torch.nn.Dropout(dropout))
        self.lstm = LSTMv2(c + n_static, hidden_size=h, num_layers=HP["layers"], head_size=hd, dropout=dropout)
        self.attn = None
        self.last_attn = None    # (batch, steps) attention weights of the last forward pass
        if attn:   # attention pooling over the LSTM outputs (one score per head); the means join the last state
            self.attn = torch.nn.Sequential(torch.nn.Linear(h, h), torch.nn.Tanh(),
                                            torch.nn.Linear(h, heads, bias=False))
            self.lstm.head = torch.nn.Sequential(torch.nn.Linear((heads + 1) * h, hd), torch.nn.BatchNorm1d(hd), torch.nn.ReLU(),
                                                 torch.nn.Dropout(dropout), torch.nn.Linear(hd, 1))

    def forward(self, xd: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        z = self.conv(xd.transpose(1, 2)).transpose(1, 2)
        if self.attn is None:
            return self.lstm(z, xs)
        z = torch.cat([z, xs[:, None, :].expand(-1, z.shape[1], -1)], dim=-1)
        o, (hn, _) = self.lstm.lstm(z)                                      # o: (batch, steps, hidden)
        a = torch.softmax(self.attn(o).float(), dim=1)                      # (batch, steps, heads)
        self.last_attn = a.mean(-1).detach()
        pooled = torch.einsum("bsk,bsh->bkh", a.to(o.dtype), o).flatten(1)  # (batch, heads x hidden)
        return self.lstm.head(torch.cat([hn[-1], pooled], dim=-1)).squeeze(-1)


class ConvTransformer(torch.nn.Module):
    """Conv front of ConvLSTM, then a transformer encoder over the conv steps and attention pooling (TF)."""

    def __init__(self, n_dyn: int, n_static: int, dropout: float):
        super().__init__()
        c, k, st = CONV["channels"], CONV["kernel"], CONV["stride"]
        d, hd = TF["dim"], HP["head"]
        self.conv = torch.nn.Sequential(torch.nn.Conv1d(n_dyn, c, k, stride=st, padding=k // 2),
                                        torch.nn.BatchNorm1d(c), torch.nn.ReLU(), torch.nn.Dropout(dropout))
        steps = (cb.N_DAYS + 2 * (k // 2) - k) // st + 1
        self.proj = torch.nn.Linear(c + n_static, d)
        self.pos = torch.nn.Parameter(torch.zeros(1, steps, d))
        torch.nn.init.normal_(self.pos, std=0.02)
        layer = torch.nn.TransformerEncoderLayer(d, TF["heads"], 2 * d, dropout, batch_first=True, norm_first=True)
        self.encoder = torch.nn.TransformerEncoder(layer, TF["layers"], enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(d)
        self.attn = torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.Tanh(), torch.nn.Linear(d, 1, bias=False))
        self.head = torch.nn.Sequential(torch.nn.Linear(d, hd), torch.nn.BatchNorm1d(hd), torch.nn.ReLU(),
                                        torch.nn.Dropout(dropout), torch.nn.Linear(hd, 1))
        self.last_attn = None

    def forward(self, xd: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        z = self.conv(xd.transpose(1, 2)).transpose(1, 2)
        z = torch.cat([z, xs[:, None, :].expand(-1, z.shape[1], -1)], dim=-1)
        o = self.norm(self.encoder(self.proj(z) + self.pos))                 # (batch, steps, dim)
        a = torch.softmax(self.attn(o).squeeze(-1).float(), dim=1)
        self.last_attn = a.detach()
        pooled = (a.unsqueeze(-1).to(o.dtype) * o).sum(1)
        return self.head(pooled).squeeze(-1)


def lstm_member(B: Batcher, tr: pd.DataFrame, ztr: np.ndarray, va: pd.DataFrame, zva: np.ndarray,
                pred_rows: list[pd.DataFrame], seed: int, opts: dict) -> list[np.ndarray]:
    dev = B.dev
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dropout = opts.get("dropout", REG["dropout"] if opts["reg"] else HP["dropout"])
    if opts.get("tf"):
        model = ConvTransformer(B.n_dyn, B.S.shape[1], dropout).to(dev)
    elif opts["conv"]:
        model = ConvLSTM(B.n_dyn, B.S.shape[1], dropout, opts.get("channels"), opts.get("hidden"),
                         opts.get("head"), attn=opts.get("attn", False), heads=opts.get("attn_heads", 1),
                         stride=opts.get("stride")).to(dev)
    else:
        model = LSTMv2(B.n_in, hidden_size=HP["hidden"], num_layers=HP["layers"], head_size=HP["head"],
                       dropout=dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=opts.get("lr", HP["lr"]),
                            weight_decay=opts.get("wd", REG["wd"] if opts["reg"] else HP["wd"]))
    # optional linear warm-up of the learning rate over the first opts["warmup"] epochs (counted in batches)
    n_warm = int(opts.get("warmup", 0) * np.ceil(len(tr) / HP["batch"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / n_warm)) if n_warm else None
    scaler = torch.amp.GradScaler()
    ts, tt = (torch.from_numpy(tr[c].to_numpy()).to(dev) for c in ("series", "start"))
    tz = torch.from_numpy(ztr.astype(np.float32)).to(dev)
    wk = "wkey" if "wkey" in tr else "group"   # balancing unit: crop x country, or crop x grid cell (*_geo*)
    gcode = tr[wk].astype("category").cat.codes.to_numpy()
    full = opts.get("full", False)
    p = 1.0 / np.bincount(gcode)[gcode]
    p /= p.sum()
    gweight = opts.get("group_weight", True)
    w = 1.0 / np.sqrt(np.bincount(gcode)[gcode]) if gweight else np.ones(len(tr))   # full passes: loss weight per region-year
    if "lw" in tr:                                          # extra weight (crop share)
        w = w * tr["lw"].to_numpy()
    tw = torch.from_numpy((w / w.mean()).astype(np.float32)).to(dev)

    attn_out = []   # attention weights of the last predict() call (attention models only)

    def predict(d: pd.DataFrame) -> np.ndarray:
        model.eval()
        s, t = (torch.from_numpy(d[c].to_numpy()).to(dev) for c in ("series", "start"))
        out = []
        attn_out.clear()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for a in range(0, len(d), 4096):
                xd, xs = B(s[a:a + 4096], t[a:a + 4096])
                out.append(model(xd, xs).float().cpu().numpy())
                if getattr(model, "last_attn", None) is not None:
                    attn_out.append(model.last_attn.cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    vg = va[wk].to_numpy()
    best, best_state, bad = np.inf, None, 0
    tl = []
    for ep in range(HP["max_epochs"]):
        model.train()
        order = torch.from_numpy(rng.permutation(len(tr)) if full else rng.choice(len(tr), HP["epoch_samples"], p=p)).to(dev)
        for a in range(0, len(order), HP["batch"]):
            i = order[a:a + HP["batch"]]
            if len(i) < 2:   # batch norm needs >= 2 samples; the order is reshuffled every epoch
                continue
            xd, xs = B(ts[i], tt[i], aug=opts["reg"] and opts.get("aug", True))
            with torch.autocast("cuda", dtype=torch.float16):
                err = model(xd, xs).float() - tz[i]
                if opts.get("huber"):   # 2 x huber: squared error below HUBER, linear above
                    err2 = 2 * torch.nn.functional.huber_loss(err, torch.zeros_like(err), reduction="none", delta=HUBER)
                else:
                    err2 = err ** 2
                loss = (err2 * tw[i]).mean() if full else err2.mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched is not None:
                sched.step()
            tl.append(float(loss))
        e2 = (predict(va) - zva) ** 2
        ug = np.unique(vg)
        gw = np.array([(vg == g).sum() for g in ug], float) ** (0.5 if gweight else 1.0) if full else np.ones(len(ug))
        vloss = float(np.average([e2[vg == g].mean() for g in ug], weights=gw))
        if VERBOSE:
            v0 = float(np.mean([(zva[vg == g] ** 2).mean() for g in np.unique(vg)]))
            print(f"    epoch {ep}: train {np.mean(tl[-64:]):.3f} val {vloss:.3f} (trend alone {v0:.3f})", flush=True)
        if vloss < best - 1e-4:
            best, bad = vloss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= HP["patience"]:
                break
    model.load_state_dict(best_state)
    if opts.get("keep_state"):   # trained weights for the fine-tuning on fields (15_pretrain.py)
        opts.setdefault("_states", []).append({"state": {k: v.cpu() for k, v in best_state.items()},
                                               "val_loss": best, "epochs": ep + 1})
    preds = []
    attn = None
    for i, d in enumerate(pred_rows):
        preds.append(predict(d))
        if i == 0 and attn_out:
            attn = np.concatenate(attn_out)          # attention of the first prediction set (test)
    if attn is not None:
        opts.setdefault("_attn", []).append(attn)
    return preds


# ---------------------------------------------------------------------------------------------------- run
def fold_scale(tr: pd.DataFrame, resid: np.ndarray, opts: dict):
    """Target scale per row of one fold, from the training residuals: the group SD, or (*_usd) the unit residual SD
    pooled to the group SD with USD_PRIOR degrees of freedom."""
    sd = pd.Series(resid).groupby(tr["group"].to_numpy()).std()
    sd = sd.where(sd > 0).fillna(sd.median())      # groups with a single training value
    if not opts.get("unit_sd"):
        return lambda d: d["group"].map(sd).to_numpy()
    u = pd.DataFrame({"series": tr["series"].to_numpy(), "r2": resid ** 2,
                      "g2": tr["group"].map(sd).to_numpy() ** 2}).groupby("series")
    usd = np.sqrt((u["r2"].sum() + USD_PRIOR * u["g2"].first()) / (u.size() - 1 + USD_PRIOR))
    return lambda d: d["series"].map(usd).fillna(d["group"].map(sd)).to_numpy()


def xgb_member(Ftr, ztr, wtr, Fva, zva, wva, Fp: list, seed: int) -> list[np.ndarray]:
    import xgboost as xgb
    m = xgb.XGBRegressor(**XGB, tree_method="hist", device="cuda", random_state=seed)
    m.fit(Ftr, ztr, sample_weight=wtr, eval_set=[(Fva, zva)], sample_weight_eval_set=[wva], verbose=False)
    return [m.predict(x) for x in Fp]


def blend(work: Path, variant: str) -> None:
    """blend_xgb_<variant>: mean of xgb_uslope_ndvi250s_<variant> and REF_RUN on their common rows."""
    d = work / "cybench" / "baselines_world"
    a, b = pd.read_parquet(d / f"xgb_uslope_ndvi250s_{variant}.parquet"), pd.read_parquet(d / f"{REF_RUN}.parquet")
    k = ["role", "fold", "series", "year"]
    m = a.merge(b[k + ["obs", "trend", "pred"]], on=k, suffixes=("", "_ref"))
    assert np.allclose(m["obs"], m["obs_ref"]) and np.allclose(m["trend"], m["trend_ref"]), "rows differ"
    m["pred"] = (m["pred"] + m["pred_ref"]) / 2
    m[a.columns].to_parquet(d / f"blend_xgb_{variant}.parquet", index=False)
    print(f"wrote blend_xgb_{variant}.parquet ({len(m)} of {len(a)} / {len(b)} rows)", flush=True)


def run(args, work: Path) -> None:
    fao = any(LSTM_RUNS.get(m, {}).get("fao_shift") for m in args.methods)
    if fao and len(args.methods) > 1:
        raise SystemExit("a fao_shift run changes the labels: run it alone")
    X, series, rows = load_data(work, fao=fao)
    out = work / "cybench" / ("baselines_world_wf" if args.walk_forward else "baselines_world")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    print(f"{len(rows)} region-years, {rows['series'].nunique()} series", flush=True)

    jobs = []
    if "trend" in args.methods:
        jobs.append(("trend", "none"))
    for m in ("ridge", *TREE_RUNS, *LSTM_RUNS):
        if m in args.methods:
            jobs += [(m, v) for v in args.variants]
    for method, variant in jobs:
        dst = out / f"{method}_{variant}{args.tag}.parquet"
        if dst.exists() and not args.force and not args.folds:
            print(f"skip {dst.name} (exists)", flush=True)
            continue
        t0 = time.time()
        feats, cum, loc = VARIANTS.get(variant, (None, None, False))
        opts = LSTM_RUNS.get(method) or TREE_RUNS.get(method) or {"val_years": 1}
        n250 = ndvi250_daily(X, series, work, opts["ndvi250"]) if opts.get("ndvi250") else None
        F = (bin_features(X, rows, feats, cum, series, loc, ndvi=None if n250 is None else n250[0])
             if method == "ridge" or method in TREE_RUNS else None)
        if method in TREE_RUNS:   # one model for all groups: crop / country one-hot as columns
            F = np.concatenate([F, pd.get_dummies(rows[["crop", "country"]]).to_numpy(np.float32)], axis=1)
        share = (rows.groupby("series")["share"].first().reindex(range(len(series)))
                 .fillna(rows["share"].median()).to_numpy() if opts.get("share_input") else None)
        env = ndvi_envelope(X, work) if opts.get("ndvi_env") else None
        soil = opts.get("soil")
        B = (Batcher(X, series, feats, cum, loc, dev,
                     cut=cut_days(series, work, opts["cut"]) if "cut" in opts else None, country=variant not in NO_COUNTRY, share=share, ndvi_env=env,
                     ndvi_obs=n250, extra_dyn=soil_daily(series, work) if soil else None,
                     extra_static=soil_static(series, work) if soil else None)
             if method in LSTM_RUNS else None)
        tfun = functools.partial(trend, unit_slope=opts.get("unit_slope", False))
        rows = rows.drop(columns="wkey", errors="ignore")
        if opts.get("geo_weight"):   # balancing key crop x grid cell of the unit's centre (*_geo runs)
            deg = opts["geo_weight"]
            ll = series.set_index("series")[["lat", "lon"]].reindex(rows["series"]).to_numpy()
            rows["wkey"] = (rows["crop"] + " " + np.floor(ll[:, 0] / deg).astype(int).astype(str) + " "
                            + np.floor(ll[:, 1] / deg).astype(int).astype(str))
            print(f"  geo weight: {rows['wkey'].nunique()} crop x {deg:g} degree cells", flush=True)
        fl = [f for f in folds(rows, opts["val_years"], args.walk_forward) if not args.folds or f[0] in args.folds]
        # finished folds are saved after each fold (<dst>.partial.parquet) and skipped on a restart
        part = dst.with_suffix(".partial.parquet")
        res = [pd.read_parquet(part)] if part.exists() and not args.folds and not args.force else []
        done = set(res[0]["fold"]) if res else set()
        if done:
            print(f"  resuming {dst.name}: folds {sorted(done)} done", flush=True)
        # attention profiles (attention runs): <work_dir>/cybench/attention/<run>.parquet, rebuilt unless resuming
        af = work / "cybench" / "attention" / f"{dst.stem}{'__folds' if args.folds else ''}.parquet"
        if opts.get("attn") or opts.get("tf"):
            af.parent.mkdir(exist_ok=True)
            if not done:
                af.unlink(missing_ok=True)
        for T, Vs in fl:
            if T in done:
                continue
            tr = rows[~rows["year"].isin([T, *Vs])]
            if args.walk_forward:   # only the past: no year after the val year
                tr = tr[tr["year"] < min(Vs)]
            # groups without training years in this fold cannot be predicted (no trend): left out of test / val
            seen = set(tr["group"])
            parts = {"test": rows[(rows["year"] == T) & rows["group"].isin(seen)],
                     "val": rows[(rows["year"] == Vs[0]) & rows["group"].isin(seen)]}
            resid = tr["yield"].to_numpy() - tfun(tr, tr)
            scale = fold_scale(tr, resid, opts)
            ztr = resid / scale(tr)
            preds = {}
            for role, d in parts.items():
                preds[role] = np.zeros(len(d))
            if method == "ridge":
                for g in tr["group"].unique():
                    mt = (tr["group"] == g).to_numpy()
                    for role, d in parts.items():
                        md = (d["group"] == g).to_numpy()
                        if md.any():
                            preds[role][md] = ridge_fit_predict(F[tr.index[mt]], ztr[mt], tr["year"].to_numpy()[mt],
                                                                F[d.index[md]])
            elif method in TREE_RUNS:
                va = rows[rows["year"].isin(Vs) & rows["group"].isin(seen)]
                zva = (va["yield"].to_numpy() - tfun(tr, va)) / scale(va)
                gw = [1.0 / np.sqrt(d["group"].map(d["group"].value_counts()).to_numpy()) for d in (tr, va)]
                ens = [xgb_member(F[tr.index], ztr, gw[0] / gw[0].mean(), F[va.index], zva, gw[1] / gw[1].mean(),
                                  [F[parts["test"].index], F[parts["val"].index]], seed)
                       for seed in range(args.seed_offset, args.seed_offset + args.members)]
                preds["test"] = np.mean([e[0] for e in ens], axis=0)
                preds["val"] = np.mean([e[1] for e in ens], axis=0)
            elif method in LSTM_RUNS:
                va = rows[rows["year"].isin(Vs) & rows["group"].isin(seen)]   # early stopping on all val years
                zva = (va["yield"].to_numpy() - tfun(tr, va)) / scale(va)
                trn, ztrn = tr, ztr
                if opts.get("clean"):   # flagged labels neither train nor stop the network (trend / test unchanged)
                    if rows["jump"].isna().all():
                        raise SystemExit("run scripts/cybench/07_data_audit.py first (audit_units.parquet)")
                    k, kv = ~tr["flagged"].to_numpy(), ~va["flagged"].to_numpy()
                    trn, ztrn, va, zva = tr[k], ztr[k], va[kv], zva[kv]
                if opts.get("share_weight"):   # within-group weights (mean 1 per group: no group gets heavier)
                    lw = pd.Series(np.clip(trn["share"].to_numpy() / SHARE_FULL, SHARE_FLOOR, 1.0), index=trn.index)
                    trn = trn.assign(lw=lw / lw.groupby(trn["group"]).transform("mean"))
                ens = [lstm_member(B, trn, ztrn, va, zva, [parts["test"], parts["val"]], seed, opts)
                       for seed in range(args.seed_offset, args.seed_offset + args.members)]
                preds["test"] = np.mean([e[0] for e in ens], axis=0)
                preds["val"] = np.mean([e[1] for e in ens], axis=0)
                if opts.get("_attn"):   # mean attention over members and the group's test region-years
                    w = np.mean(opts.pop("_attn"), axis=0)
                    g = parts["test"]["group"].to_numpy()
                    att = pd.concat([pd.DataFrame({"fold": T, "group": k, "step": np.arange(w.shape[1]),
                                                   "weight": w[g == k].mean(0), "n": int((g == k).sum()),
                                                   "stride": opts.get("stride", CONV["stride"])})
                                     for k in np.unique(g)], ignore_index=True)
                    if af.exists():
                        att = pd.concat([pd.read_parquet(af).query("fold != @T"), att], ignore_index=True)
                    att.to_parquet(af, index=False)
            for role, d in parts.items():
                tv = tfun(tr, d)
                pr = tv + preds[role] * scale(d)
                res.append(d[["series", "crop", "country", "adm_id", "year"]].assign(
                    role=role, fold=T, obs=d["yield"].to_numpy(), trend=tv, pred=pr))
            if not args.folds:
                pd.concat(res, ignore_index=True).to_parquet(part, index=False)
            print(f"  {method} {variant} fold {T}: {time.time() - t0:.0f} s", flush=True)
        r = pd.concat(res, ignore_index=True)
        if args.folds:
            dst = out / f"{method}_{variant}__folds{'-'.join(map(str, args.folds))}.parquet"
        r.to_parquet(dst, index=False)
        part.unlink(missing_ok=True)
        print(f"wrote {dst.name} ({time.time() - t0:.0f} s)", flush=True)
        del B
        torch.cuda.empty_cache()
    if "blend_xgb" in args.methods:
        for v in args.variants:
            blend(work, v)


# ---------------------------------------------------------------------------------------------------- report
group_scores = cb.region_scores   # shared with the visualizer (viz/data.py)


REF_RUN = "lstm_conv_reg_full_attn_uslope_ndvi250s_geo1_c_loc"   # reference for the paired differences (user
# 2026-12-01; before: lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc from 2026-11-25,
# lstm_conv_reg_full_attn_uslope_c_loc from 2026-11-16, lstm_conv_reg_full_c_loc)
WF_REF = "lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc"   # walk-forward / in-season reference: those runs were made
# on the country-weighted reference of 2026-11-25 (no walk-forward run of REF_RUN)


def _paired(a: pd.Series, b: pd.Series) -> str:
    d = (a - b).dropna()
    return f"{d.median():+.3f} ({int((d > 0).sum())} / {len(d)})" if len(d) else "–"


def report_world(work: Path, out_md: Path) -> None:
    """Test scores only (user, 2026-11-14). Main metrics = those of the field CV (src/cv.py, user 2026-11-14): median
    group R² and cell R² per crop x country (x year), rRMSE, bias, cells with >= 10 regions, paired differences to
    REF_RUN; skill and year r as secondary. Medians over Europe (main view), all groups and our AR / BR / DE. Runs
    with a seed repeat (_s1) also get a 6-member row <run>_6m (cb.region_runs)."""
    runs = cb.region_runs(work / "cybench" / "baselines_world")   # incl. <run>_6m for runs with a seed repeat
    if not runs:
        print("no predictions yet")
        return
    order = ["trend_none"] + [f"{m}_{v}" for m in ("ridge", *LSTM_RUNS, *TREE_RUNS, "blend_xgb") for v in VARIANTS]
    names = [n for n in order if n in runs] + sorted(set(runs) - set(order))
    tabs, sec = {}, []
    for n in names:
        r = runs[n][runs[n]["role"] == "test"]
        if n == "trend_none":
            r = r.assign(pred=r["trend"])
        for subset, rr in (("all years", r), ("CV years 2018–2023", r[r["year"].isin(CV_YEARS)])):
            g, c = cb.region_cv_tables(rr)
            tabs[(n, subset)] = (g.set_index(["crop", "country"]), c.set_index(["crop", "country", "year"]).sort_index())
            for grp, dd in rr.groupby(rr["crop"] + " " + rr["country"]):
                if dd["year"].nunique() >= 3:
                    sec.append({"run": n, "subset": subset, "crop": grp.split()[0], "country": grp.split()[1],
                                **group_scores(dd)})
    sec = pd.DataFrame(sec).set_index(["crop", "country"])
    sets = {"Europe": lambda k: k in cb.EUROPE, "all groups": lambda k: True,
            "ours (AR / BR / DE)": lambda k: k in {"AR", "BR", "DE"}}
    ft = runs[names[0]][runs[names[0]]["role"] == "test"]
    g0 = tabs[(REF_RUN if REF_RUN in runs else names[0], "all years")][0]
    L = ["# CY-Bench region models, whole world", "",
         f"Generated {date.today()} by `scripts/cybench/05_region_baselines.py` (plan `.claude/plans/cybench.md`). "
         f"Trained on every usable CY-Bench crop × country at once ({ft['crop'].str.cat(ft['country']).nunique()} "
         f"groups, {len(ft)} region-years, harvest years {ft['year'].min()}–{ft['year'].max()}), labels shifted and "
         "cleaned per `docs/cybench_world_checks.md`. Leave one year out for all countries at once; the next year is "
         "held out too and used only to stop the LSTM's training. **Test scores only** (user, 2026-11-14); main view "
         "= Europe. Methods and inputs in the script docstring.", "",
         "**Main metrics = those of our field CV** (`src/cv.py`, `src/cybench.py region_cv_tables`; user, 2026-11-14), "
         "with regions in place of fields: *group R²* per crop × country over all test years pooled (includes the "
         "year-to-year differences), *cell R²* per crop × country × year across the regions of that year, *rRMSE* in % "
         "of the mean yield, *bias* = mean prediction / mean observed − 1 per cell; only cells with ≥ 10 regions count "
         f"(as ≥ 10 fields), so groups with fewer regions per year drop out ({len(g0)} groups qualify). *vs ref* = "
         f"median over the common groups / cells of the difference to `{REF_RUN}` and how many are better. "
         "Secondary: *skill* = 1 − SSE / SSE of the region's trend, *year r* = r over the years of the mean deviation "
         "from the trend. The trend row shows how much of R² the trend alone gives (region level + technology slope). "
         "Noise from a seed repeat (Europe): per group |Δ group R²| median 0.02, p90 0.07; an improvement needs a paired "
         "median group R² gain clearly > 0.02, better in ≥ 2/3 of the groups, and cell R² not worse. *_6m* rows = "
         "6-member ensembles (mean of a run and its seed repeat _s1); their *vs ref* is against the 3-member reference "
         "(the 1° reference has no seed repeat, so a _6m row compares with the 3 + 3 members of the earlier "
         "reference `lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc_6m`).", ""]
    for subset in ("all years", "CV years 2018–2023"):
        for label, keep in sets.items():
            L += [f"## Test, {subset}, {label}", "",
                  "| run | groups | group R² | cell R² | group rRMSE % | abs. cell bias % | group R² vs ref | "
                  "cell R² vs ref | skill | skill vs ref | year r |", "|---|---|---|---|---|---|---|---|---|---|---|"]
            for n in names:
                g, c = tabs[(n, subset)]
                g = g[[keep(k) for k in g.index.get_level_values("country")]]
                c = c[[keep(k) for k in c.index.get_level_values("country")]]
                rg, rc = tabs.get((REF_RUN, subset), (None, None))
                vs_g = "–" if n == REF_RUN or rg is None else _paired(g["r2"], rg["r2"].reindex(g.index))
                vs_c = "–" if n == REF_RUN or rc is None else _paired(c["r2"], rc["r2"].reindex(c.index))
                s2 = sec[(sec["run"] == n) & (sec["subset"] == subset)].reindex(g.index)
                r2s = sec[(sec["run"] == REF_RUN) & (sec["subset"] == subset)].reindex(g.index)
                vs_s = "–" if n == REF_RUN or r2s.empty else _paired(s2["skill"], r2s["skill"])
                L.append(f"| `{n}` | {len(g)} | {fmt(g['r2'].median(), '.3f')} | {fmt(c['r2'].median(), '.3f')} | "
                         f"{fmt(g['rrmse'].median(), '.1f')} | {fmt(c['bias'].abs().median(), '.1f')} | {vs_g} | {vs_c} | "
                         f"{fmt(s2['skill'].median())} | {vs_s} | {fmt(s2['year_r'].median())} |")
            L.append("")
    gref = tabs[(names[-1] if REF_RUN not in runs else REF_RUN, "all years")][0]
    keys = sorted(gref.index, key=lambda k: (k[1] not in cb.EUROPE, k[1] not in {"AR", "BR"}, -gref.loc[k, "n_fields"]))
    L += ["## Per group, test, all years: group R² / cell R² (median over the group's cells)", "",
          "Rows: European groups first, then AR / BR, then the rest by size (region-years in brackets).", "",
          "| group | " + " | ".join(f"`{n}`" for n in names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        cells = []
        for n in names:
            g, c = tabs[(n, "all years")]
            cm = c.xs(k, level=(0, 1))["r2"].median() if k in c.droplevel(2).index else np.nan
            cells.append(f"{fmt(g['r2'].get(k, np.nan))} / {fmt(cm)}")
        L.append(f"| {k[0]} {k[1]} ({int(gref.loc[k, 'n_fields'])}) | " + " | ".join(cells) + " |")
    L += ["", f"LSTM: {json.dumps(HP)}; conv: {json.dumps(CONV)}; reg: {json.dumps(REG)}.", ""]
    out_md.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out_md}")


def report_walk_forward(work: Path, out_md: Path) -> None:
    """Walk-forward runs (baselines_world_wf/) next to the same runs under leave one year out on the same test years:
    the field-CV metrics (median group / cell R², paired) and the CY-Bench paper's view (per crop x country R² and
    NRMSE over the test years, median per crop)."""
    wf = cb.region_runs(work / "cybench" / "baselines_world_wf")
    loyo = cb.region_runs(work / "cybench" / "baselines_world")
    names = [n for n in ["trend_none", f"{WF_REF}"] if n in wf and n in loyo] + \
        sorted(n for n in wf if n in loyo and n not in ("trend_none", WF_REF))
    if not names:
        print("no walk-forward predictions yet")
        return
    t0 = wf[names[0]].query("role == 'test'")
    years = sorted(t0["year"].unique())
    last = (t0[["crop", "country", "year"]].drop_duplicates().sort_values("year")
            .groupby(["crop", "country"]).tail(WF_LAST))          # each group's last WF_LAST test years
    sets = {"Europe": lambda k: k in cb.EUROPE, "all groups": lambda k: True,
            "ours (AR / BR / DE)": lambda k: k in {"AR", "BR", "DE"}}
    tab, sec = {}, []
    for n in names:
        for proto, runs in (("walk-forward", wf), ("leave one year out", loyo)):
            r = runs[n][runs[n]["role"] == "test"].merge(last, on=["crop", "country", "year"])
            if n == "trend_none":
                r = r.assign(pred=r["trend"])
            g, c = cb.region_cv_tables(r)
            tab[(n, proto)] = (g.set_index(["crop", "country"]), c.set_index(["crop", "country", "year"]))
            for (cr, cc), d in r.groupby(["crop", "country"]):
                if d["year"].nunique() >= 2:
                    sec.append({"run": n, "proto": proto, "crop": cr, "country": cc, **group_scores(d)})
    sec = pd.DataFrame(sec)
    L = ["# CY-Bench region models: walk-forward vs leave one year out", "",
         f"Generated {date.today()} by `scripts/cybench/05_region_baselines.py --walk-forward` (plan "
         f"`.claude/plans/cybench.md`). Walk-forward test years {years[0]}–{years[-1]}; every crop × country is scored "
         f"on its own last {WF_LAST} of them (as the paper's last 5 years per country). *Walk-forward* (the protocol of the CY-Bench "
         "benchmark paper, a real forecast): for test year T the models train only on years before T − 1, T − 1 is the "
         "val year (early stopping), the trend is extrapolated two years. *Leave one year out*: the same run as in "
         "`docs/cybench_baselines_world.md`, which trains on all other years (also later ones), scored on the same test "
         "years. Both: one world model, test scores only. Main metrics as there (cells ≥ 10 regions); *paired* = "
         "median over the common groups of walk-forward − leave one year out, with the number where walk-forward is "
         "better. Paper view: per crop × country over the test years (≥ 2), R² and NRMSE (RMSE in % of the mean "
         "yield), median over the countries of a crop. Not 1:1 comparable with the paper (it trains one model per "
         "country with weekly inputs; we train one world model).", "",
         "Test years per European group: " + ", ".join(
             f"{k}: {v}" for k, v in last[last["country"].isin(cb.EUROPE)].groupby(["crop", "country"])["year"]
             .agg(lambda s: f"{s.min()}–{s.max()}").value_counts().items()) + " groups (CY-Bench's European statistics "
         "mostly end in 2020, Germany 2021).", ""]
    for label, keep in sets.items():
        L += [f"## {label}", "", "| run | protocol | groups | group R² | cell R² | group rRMSE % | group R² paired | "
              "cell R² paired |", "|---|---|---|---|---|---|---|---|"]
        for n in names:
            for proto in ("leave one year out", "walk-forward"):
                g, c = tab[(n, proto)]
                g = g[[keep(k) for k in g.index.get_level_values("country")]]
                c = c[[keep(k) for k in c.index.get_level_values("country")]]
                pg = pc = "–"
                if proto == "walk-forward":
                    g0, c0 = tab[(n, "leave one year out")]
                    pg, pc = _paired(g["r2"], g0["r2"].reindex(g.index)), _paired(c["r2"], c0["r2"].reindex(c.index))
                L.append(f"| `{n}` | {proto} | {len(g)} | {fmt(g['r2'].median(), '.3f')} | "
                         f"{fmt(c['r2'].median(), '.3f')} | {fmt(g['rrmse'].median(), '.1f')} | {pg} | {pc} |")
        L.append("")
    L += ["## Paper view: median over the countries of a crop, R² / NRMSE %", "",
          "| run | protocol | " + " | ".join(f"{cr} {s}" for s in ("Europe", "all") for cr in ("maize", "wheat")) + " |",
          "|---|---|" + "---|" * 4]
    for n in names:
        for proto in ("leave one year out", "walk-forward"):
            cells = []
            for s in ("Europe", "all"):
                for cr in ("maize", "wheat"):
                    d = sec[(sec["run"] == n) & (sec["proto"] == proto) & (sec["crop"] == cr)]
                    d = d[d["country"].map(sets[s if s == "Europe" else "all groups"])]
                    cells.append(f"{fmt(d['r2'].median())} / {fmt(d['nrmse'].median(), '.1f')} (n {len(d)})")
            L.append(f"| `{n}` | {proto} | " + " | ".join(cells) + " |")
    L += ["", "## Germany per crop: R² / NRMSE % over the test years", "", "| run | protocol | maize DE | wheat DE |",
          "|---|---|---|---|"]
    for n in names:
        for proto in ("leave one year out", "walk-forward"):
            d = sec[(sec["run"] == n) & (sec["proto"] == proto) & (sec["country"] == "DE")].set_index("crop")
            L.append(f"| `{n}` | {proto} | " + " | ".join(
                f"{fmt(d.loc[cr, 'r2'])} / {fmt(d.loc[cr, 'nrmse'], '.1f')}" if cr in d.index else "–"
                for cr in ("maize", "wheat")) + " |")
    out_md.write_text("\n".join(L) + "\n")
    print(f"wrote {out_md}")


def report_inseason(work: Path, out_md: Path) -> None:
    """In-season runs (*_cut<k>) under walk-forward next to the full-season reference: the walk-forward report's
    metrics on each group's last WF_LAST test years, paired against the reference."""
    wf = cb.region_runs(work / "cybench" / "baselines_world_wf")
    cuts = [f"{WF_REF.replace('_c_loc', '')}_cut{k}_c_loc" for k in sorted(CUTS, reverse=True)]
    names = [n for n in ["trend_none", WF_REF] + cuts if n in wf]
    if not any(n in wf for n in cuts) or WF_REF not in wf:
        print("no in-season predictions yet")
        return
    t0 = wf[WF_REF].query("role == 'test'")
    last = (t0[["crop", "country", "year"]].drop_duplicates().sort_values("year")
            .groupby(["crop", "country"]).tail(WF_LAST))
    sets = {"Europe": lambda k: k in cb.EUROPE, "all groups": lambda k: True,
            "ours (AR / BR / DE)": lambda k: k in {"AR", "BR", "DE"}}
    tab, sec = {}, []
    for n in names:
        r = wf[n][wf[n]["role"] == "test"].merge(last, on=["crop", "country", "year"])
        if n == "trend_none":
            r = r.assign(pred=r["trend"])
        g, c = cb.region_cv_tables(r)
        tab[n] = (g.set_index(["crop", "country"]), c.set_index(["crop", "country", "year"]))
        for (cr, cc), d in r.groupby(["crop", "country"]):
            if d["year"].nunique() >= 2:
                sec.append({"run": n, "crop": cr, "country": cc, **group_scores(d)})
    sec = pd.DataFrame(sec)
    cal = pd.read_parquet(work / "cybench" / "crop_calendar.parquet")
    eos = cal.groupby(["crop", "country"])["eos"].median()
    when = lambda cr, k: (pd.Timestamp("2021-01-01") + pd.Timedelta(days=int(round(eos[(cr, "DE")])) - 1 - k)
                          ).strftime("%d %b")
    label = {WF_REF: "full season (to 31 Dec)", "trend_none": "trend only"} | {
        c: f"cut {k} d before harvest" for c, k in zip(cuts, sorted(CUTS, reverse=True))}
    L = ["# CY-Bench region model: in-season forecast", "",
         f"Generated {date.today()} by `scripts/cybench/05_region_baselines.py --walk-forward` (plan "
         "`.claude/plans/cybench.md`; user 2026-11-30, feasibility check for an in-season thesis). The reference "
         f"`{WF_REF}` retrained with every input after (typical harvest − k days) set to *no data*, in training "
         "and prediction (`*_cut<k>`). Typical harvest = median WorldCereal end of season of the crop × country "
         "(CY-Bench `crop_calendar`), the same every year. Walk-forward as `docs/cybench_walk_forward.md` (train only "
         f"on the past, val = the year before, test years scored on each group's last {WF_LAST}); test scores only; "
         "*paired* = median over the common groups / cells of the difference to the full-season reference, with the "
         "number better.", "",
         f"Germany, typical harvest: maize {when('maize', 0)}, wheat {when('wheat', 0)}; cut 30 / 60 / 90 days = "
         f"maize {when('maize', 30)} / {when('maize', 60)} / {when('maize', 90)}, wheat {when('wheat', 30)} / "
         f"{when('wheat', 60)} / {when('wheat', 90)}.", "",
         "Caveats: one run (3 members) per cut; the cut is the same date every year (a late season is cut earlier "
         "in its development); the trend part (level + slope) is known at any date, so R² does not fall to 0.", ""]
    for lab, keep in sets.items():
        L += [f"## {lab}", "", "| run | inputs | groups | group R² | cell R² | group rRMSE % | group R² paired | "
              "cell R² paired |", "|---|---|---|---|---|---|---|---|"]
        g0, c0 = tab[WF_REF]
        for n in names:
            g, c = tab[n]
            g = g[[keep(k) for k in g.index.get_level_values("country")]]
            c = c[[keep(k) for k in c.index.get_level_values("country")]]
            pg = pc = "–"
            if n != WF_REF:
                pg, pc = _paired(g["r2"], g0["r2"].reindex(g.index)), _paired(c["r2"], c0["r2"].reindex(c.index))
            L.append(f"| `{n}` | {label[n]} | {len(g)} | {fmt(g['r2'].median(), '.3f')} | {fmt(c['r2'].median(), '.3f')} | "
                     f"{fmt(g['rrmse'].median(), '.1f')} | {pg} | {pc} |")
        L.append("")
    L += ["## Paper view: median over the countries of a crop, R² / NRMSE %", "",
          "| run | inputs | maize Europe | wheat Europe | maize all | wheat all |", "|---|---|---|---|---|---|"]
    for n in names:
        cells = []
        for s_ in ("Europe", "all"):
            for cr in ("maize", "wheat"):
                d = sec[(sec["run"] == n) & (sec["crop"] == cr)]
                d = d[d["country"].map(sets[s_ if s_ == "Europe" else "all groups"])]
                cells.append(f"{fmt(d['r2'].median())} / {fmt(d['nrmse'].median(), '.1f')} (n {len(d)})")
        L.append(f"| `{n}` | {label[n]} | " + " | ".join(cells) + " |")
    L += ["", "## Per European group and Germany: group R² over the test years", "",
          "| group | " + " | ".join(label[n] for n in names) + " |", "|---|" + "---|" * len(names)]
    ge = tab[WF_REF][0]
    for k in sorted([k for k in ge.index if k[1] in cb.EUROPE], key=lambda k: (k[1] != "DE", k)):
        L.append(f"| {k[0]} {k[1]} | " + " | ".join(fmt(tab[n][0]["r2"].get(k, np.nan)) for n in names) + " |")
    out_md.write_text("\n".join(L) + "\n")
    print(f"wrote {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["trend", "ridge", "lstm"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="test years (timing / debugging only)")
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--seed-offset", type=int, default=0, help="LSTM member seeds = offset + 0..members-1")
    ap.add_argument("--tag", default="", help="suffix of the output name, e.g. _s1 for a seed repeat")
    ap.add_argument("--walk-forward", type=int, default=0, help="test on the last N years, train only on the past")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_baselines_world.md"))
    ap.add_argument("--verbose", action="store_true", help="LSTM loss per epoch")
    for k, v in HP.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    args = ap.parse_args()
    global VERBOSE
    VERBOSE = args.verbose
    HP.update({k: getattr(args, k) for k in HP})
    work = load_paths()["work_dir"]
    if not args.report_only:
        run(args, work)
    if args.walk_forward and not args.folds:
        report_walk_forward(work, REPO_ROOT / "docs" / "cybench_walk_forward.md")
        report_inseason(work, REPO_ROOT / "docs" / "cybench_inseason.md")
    elif not args.folds:
        report_world(work, Path(args.out))


if __name__ == "__main__":
    main()
