"""Data access for the visualizer. Everything is read from the derived files in <work_dir> (never the raw data
folders); large arrays are memory-mapped and sliced one field-year at a time."""
from __future__ import annotations

import json
import sys
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_paths  # noqa: E402
from src import cv  # noqa: E402
from src.splits import load_split  # noqa: E402

PATHS = load_paths()
WORK = PATHS["work_dir"]
RUNS = WORK / "lstm" / "runs"
GRIDS = {"30-day (lstm/data)": "data", "10-day": "data_w10", "15-day": "data_w15", "30-day S2 only": "data_w30"}
WEATHER = ["temp_mean", "temp_max", "temp_min", "total_prec"]
warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN steps outside the season
SETS = {0: "train", 1: "val", 2: "test"}
# default configs on the Runs page: the models of docs/results_summary.md (scripts/LSTM/10_summary.py)
SUMMARY_MODELS = ["mean", "mean_crop_country", "lstm_s2", "lstm_s2_adm", "lstm_v2_s2", "lstm_patch_s2",
                  "lstm_patch_v3_s2", "convlstm_s2"]


# --------------------------------------------------------------------------- fields

@st.cache_data
def fields_table() -> pd.DataFrame:
    return pd.read_parquet(WORK / "fields.parquet")


@st.cache_data
def field_index() -> pd.DataFrame:
    path = WORK / "viz" / "field_index.parquet"
    if not path.exists():
        st.error(f"{path} is missing: run `python viz/build_index.py` once.")
        st.stop()
    return pd.read_parquet(path).set_index("field")


@st.cache_data
def field_shapes():
    """Display outline per field-year (EPSG:4326, viz/build_index.py) with the field table columns; fields without
    a polygon in field_shapes.gpkg are absent."""
    import geopandas as gpd
    path = WORK / "viz" / "field_shapes_display.parquet"
    if not path.exists():
        st.error(f"{path} is missing: run `python viz/build_index.py` once.")
        st.stop()
    return gpd.read_parquet(path).merge(fields_table(), on="field", how="inner")


# --------------------------------------------------------------------------- pixel inputs

@st.cache_data
def grid_info(grid: str) -> dict:
    return json.loads((WORK / "lstm" / grid / "info.json").read_text())


@st.cache_resource
def _arrays(grid: str) -> tuple[np.ndarray, np.ndarray]:
    d = WORK / "lstm" / grid
    return np.load(d / "dyn.npy", mmap_mode="r"), np.load(d / "static.npy", mmap_mode="r")


def time_labels(grid: str) -> list[str]:
    """Window start of every time step; day 0 = 1 January of the year before harvest (Y-1)."""
    info = grid_info(grid)
    start, days = info.get("start_day", 0), info.get("window_days", 30)
    out = []
    for k in range(info["n_times"]):
        d = start + k * days
        yr = "Y-1" if d < 365 else "Y"
        out.append(f"{(date(2001, 1, 1) + timedelta(days=d % 365)).strftime('%d %b')} {yr}")
    return out


@st.cache_data(max_entries=8)
def field_inputs(field: str, grid: str) -> dict:
    """Pixels of one field-year: grid position inside its bounding box, target, dynamic (n, T, B) float32 with
    NaN = missing, static (n, 104), band names."""
    ix = field_index().loc[field]
    a, b = int(ix["start"]), int(ix["end"])
    dyn_mm, static_mm = _arrays(grid)
    dyn = np.asarray(dyn_mm[a:b])
    if dyn.dtype == np.uint16:
        miss = dyn == grid_info(grid).get("missing_value", 65535)
        dyn = dyn.astype(np.float32)
        dyn[miss] = np.nan
    meta = pq.ParquetFile(WORK / "lstm" / "data" / "meta.parquet")
    rows = _read_rows(meta, a, b, ["row", "col", "target"])
    info = grid_info(grid)
    return {"lr": rows["row"].to_numpy(np.int32) - int(ix["row_min"]),
            "lc": rows["col"].to_numpy(np.int32) - int(ix["col_min"]),
            "h": int(ix["row_max"] - ix["row_min"] + 1), "w": int(ix["col_max"] - ix["col_min"] + 1),
            "target": rows["target"].to_numpy(np.float32), "dyn": dyn, "static": np.asarray(static_mm[a:b]),
            "dyn_bands": info["dynamic_bands"], "static_bands": grid_info("data")["static_bands"]}


def _read_rows(pf: pq.ParquetFile, a: int, b: int, columns: list[str]) -> pd.DataFrame:
    """Rows [a, b) of a parquet file, reading only the row groups that hold them."""
    bounds = np.cumsum([0] + [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
    groups = [i for i in range(pf.num_row_groups) if bounds[i] < b and bounds[i + 1] > a]
    t = pf.read_row_groups(groups, columns=columns).to_pandas()
    return t.iloc[a - bounds[groups[0]]: b - bounds[groups[0]]].reset_index(drop=True)


def to_image(values: np.ndarray, lr: np.ndarray, lc: np.ndarray, h: int, w: int) -> np.ndarray:
    """Scatter per-pixel values (n,) or (n, C) into an (h, w[, C]) image, NaN where there is no pixel."""
    img = np.full((h, w) + values.shape[1:], np.nan, dtype=np.float32)
    img[lr, lc] = values
    return img


def band(inp: dict, name: str) -> np.ndarray:
    """(n, T) values of one dynamic band."""
    return inp["dyn"][:, :, inp["dyn_bands"].index(name)]


def ndvi(inp: dict) -> np.ndarray:
    nir, red = band(inp, "B08"), band(inp, "B04")
    with np.errstate(divide="ignore", invalid="ignore"):
        return (nir - red) / (nir + red)


# --------------------------------------------------------------------------- runs

def _parse_split(name: str) -> tuple[str, str, str]:
    scope, method, crop = name.split("__")
    return scope, method, crop


# Only the pooled all-crop splits are shown (user decision 2026-10-25): World, Europe, South America x LOYO / LORO;
# germany/*/all is the old Europe (before Switzerland). Crop-specific splits (*/loyo/wheat, ...) never appear.
SHOWN_SCOPES = ("world", "europe", "south_america", "germany")
SCOPE_LABELS = {"world": "World", "europe": "Europe", "south_america": "South America",
                "germany": "Europe (old: Germany only)"}


@st.cache_data(ttl=120)
def list_runs() -> pd.DataFrame:
    """Every <config>/<scope>__<method>__all folder of a shown scope, finished (metrics.json) or not."""
    rows = []
    for cfg in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for d in sorted(p for p in cfg.iterdir() if p.is_dir() and p.name.count("__") == 2):
            scope, method, crop = _parse_split(d.name)
            if crop != "all" or scope not in SHOWN_SCOPES:
                continue
            rows.append({"config": cfg.name, "split": f"{scope}/{method}/{crop}", "scope": scope, "method": method,
                         "crop": crop, "path": str(d), "done": (d / "metrics.json").exists(),
                         "has_val": (d / "preds_val.parquet").exists(),
                         "has_history": (d / "history.csv").exists()})
    return pd.DataFrame(rows)


@st.cache_data(ttl=120)
def train_times() -> pd.DataFrame:
    """Training time per run: sum of history.csv epoch times over all members (data loading not included)."""
    rows = []
    for r in list_runs().query("has_history").itertuples():
        h = pd.read_csv(Path(r.path) / "history.csv")
        if "epoch_time_s" in h:
            rows.append({"config": r.config, "split": r.split, "train_s": float(h["epoch_time_s"].sum()),
                         "epochs": len(h)})
    return pd.DataFrame(rows, columns=["config", "split", "train_s", "epochs"])


@st.cache_data(ttl=120)
def metrics_long() -> pd.DataFrame:
    """One row per run x set x group ("all" or "Country|crop") with the ensemble metrics."""
    rows = []
    for r in list_runs().query("done").itertuples():
        m = json.loads((Path(r.path) / "metrics.json").read_text())
        for role, groups in m["metrics"].items():
            members = m.get("metrics_members", {}).get(role) or []
            for g, vals in groups.items():
                spread = [mm[g]["field_r2"] for mm in members if g in mm]
                rows.append({"config": r.config, "split": r.split, "scope": r.scope, "method": r.method,
                             "crop": r.crop, "set": role, "group": g, **vals,
                             "member_std_field_r2": float(np.std(spread)) if len(spread) > 1 else np.nan,
                             "best_epoch": m.get("best_epoch"), "path": r.path})
    return pd.DataFrame(rows)


@st.cache_data(ttl=120)
def run_summary(path: str) -> dict:
    m = json.loads((Path(path) / "metrics.json").read_text())
    return {k: m.get(k) for k in ("split", "config", "best_epoch", "epochs_run", "n_pixels", "n_fields")}


@st.cache_data(ttl=120)
def history(path: str) -> pd.DataFrame:
    return pd.read_csv(Path(path) / "history.csv")


@st.cache_data(ttl=120)
def run_members(path: str) -> pd.DataFrame:
    """Per member of a run: the epoch early stopping kept (best_epoch), epochs run, the selection criterion
    (select_on) and its value there (best_score)."""
    m = json.loads((Path(path) / "metrics.json").read_text())
    d = pd.DataFrame(m.get("members") or [], columns=["member", "best_epoch", "best_val_field_mse", "select_on",
                                                       "best_score", "epochs_run"])
    d["select_on"] = d["select_on"].fillna("field_mse")   # runs before train.select_on existed
    return d.assign(best_score=d["best_score"].fillna(d["best_val_field_mse"]))


@st.cache_data(max_entries=3)
def preds(path: str, role: str) -> pd.DataFrame:
    pf = pq.ParquetFile(Path(path) / f"preds_{role}.parquet")
    cols = [c for c in ("pixel", "field", "country", "crop", "year", "row", "col", "target", "pred", "pred_std")
            if c in pf.schema_arrow.names]
    return pf.read(columns=cols).to_pandas()


@st.cache_data(max_entries=3)
def field_level(path: str, role: str) -> pd.DataFrame:
    """Field-year means of target and prediction, sorted by absolute error."""
    p = preds(path, role)
    f = p.groupby("field", sort=False).agg(country=("country", "first"), crop=("crop", "first"),
                                           year=("year", "first"), target=("target", "mean"),
                                           pred=("pred", "mean"), n_pixels=("target", "size")).reset_index()
    f["error"] = f["pred"] - f["target"]
    return f.sort_values("error", key=np.abs, ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- splits

@st.cache_data
def split_groups() -> pd.DataFrame:
    import zarr
    g = zarr.open_group(str(PATHS["split_suite"]), mode="r")
    rows = [{"scope": s, "method": m, "crop": c}
            for s in sorted(g.group_keys()) for m in sorted(g[s].group_keys()) for c in sorted(g[s][m].group_keys())]
    return pd.DataFrame(rows)


@st.cache_data
def split_table(scope: str, method: str, crop: str) -> tuple[pd.DataFrame, dict]:
    """Field table of one split with a ``set`` column (train/val/test) and the split's attributes."""
    s = load_split(PATHS["split_suite"], scope, method, crop)
    sets = {f: name for name in ("train", "val", "test") for f in s[f"{name}_fields"]}
    t = fields_table()
    t = t[t["field"].isin(sets)].copy()
    t["set"] = t["field"].map(sets)
    return t.reset_index(drop=True), s["attrs"]


# --------------------------------------------------------------------------- season, weather, scenes

@st.cache_data
def field_dates() -> pd.DataFrame:
    """Sowing / harvest dates and their day on the cube axis (viz/build_index.py, src/season.py)."""
    return pd.read_parquet(WORK / "viz" / "field_dates.parquet").set_index("field")


def step_dates(field: str, grid: str) -> pd.DataFrame:
    """Calendar start / end date of every window of a grid for one field-year, and the share of its days in season."""
    info, s = grid_info(grid), field_dates().loc[field]
    start, days = info.get("start_day", 0), info.get("window_days", 30)
    k = np.arange(info["n_times"])
    a, b = start + k * days, start + (k + 1) * days - 1
    jan1 = pd.Timestamp(s["jan1"])
    lo, hi = int(s["sow_day"]), int(s["harvest_day"])
    in_season = (np.minimum(b, hi) - np.maximum(a, lo) + 1).clip(0) / days
    # day d is the date jan1 + d + 1 (src/season.py: day = (date - jan1).days - 1)
    return pd.DataFrame({"step": k, "start": jan1 + pd.to_timedelta(a + 1, "D"),
                         "end": jan1 + pd.to_timedelta(b + 1, "D"), "in_season": in_season})


@st.cache_data
def weather_grid(grid: str) -> tuple[np.ndarray, dict]:
    """Weather features per field-year on a grid (scripts/LSTM/13_build_weather_grid.py)."""
    d = WORK / "lstm" / grid
    if not (d / "weather.npy").exists():
        return None, None
    return np.load(d / "weather.npy"), json.loads((d / "weather.json").read_text())


def field_weather(field: str, grid: str) -> pd.DataFrame | None:
    arr, info = weather_grid(grid)
    if arr is None:
        return None
    w = pd.DataFrame(arr[info["fields"].index(field)], columns=info["features"])
    return pd.concat([step_dates(field, grid), w], axis=1)


@st.cache_data(max_entries=16)
def daily_weather(field: str) -> pd.DataFrame:
    """The field's raw daily ERA5 CSV in readable units (°C, mm); read by the app, not printed anywhere."""
    from src.config import country_dirs
    country = fields_table().set_index("field").at[field, "country"]
    w = pd.read_csv(next((country_dirs(PATHS, country)[1] / field / "weather").glob("*.csv")), parse_dates=["Date"])
    out = pd.DataFrame({"date": w["Date"], "tmean_c": w["Temp_mean"] - 273.15, "tmax_c": w["Temp_max"] - 273.15,
                        "tmin_c": w["Temp_min"] - 273.15, "prec_mm": w["Total_prec"] * 1000.0})
    for src, dst in (("RH_mean", "rh_mean"), ("S_rad", "srad")):
        if src in w:
            out[dst] = w[src]
    s = field_dates().loc[field]
    sown = out["date"] >= pd.Timestamp(s["seeding_date"])
    in_season = sown & (out["date"] <= pd.Timestamp(s["harvesting_date"]))
    out["prec_cum_mm"] = out["prec_mm"].where(in_season, 0.0).cumsum().where(sown)
    return out


@st.cache_data
def scene_windows() -> pd.DataFrame | None:
    """Per field x 30-day window: chosen scene, valid shares and class (scripts/LSTM/12_scene_availability.py)."""
    path = WORK / "scene_availability" / "windows_w30.parquet"
    return pd.read_parquet(path).set_index(["field", "step"]) if path.exists() else None


@st.cache_data
def _scenes() -> pd.DataFrame | None:
    path = WORK / "scene_availability" / "scenes.parquet"
    return pd.read_parquet(path) if path.exists() else None


def field_scenes(field: str) -> pd.DataFrame | None:
    """Every Sentinel-2 scene of a field-year: day (cube convention), date, valid and cloud / cirrus / shadow / snow /
    dark / nodata / water shares of the field's pixels, chosen = used by the 30-day cube
    (scripts/LSTM/12_scene_availability.py). None if that script has not been run."""
    s = _scenes()
    return None if s is None else s[s["field"] == field]


# --------------------------------------------------------------------------- soil and terrain

DEPTHS = ["0-5", "5-15", "15-30", "30-60", "60-100", "100-200"]
# SoilGrids 2.0 mapped units as stored in the cube (sand + silt + clay = 1000 g/kg): name, display unit, factor
SOIL = {"clay": ("Clay", "%", 0.1), "silt": ("Silt", "%", 0.1), "sand": ("Sand", "%", 0.1),
        "phh2o": ("pH (H₂O)", "", 0.1), "soc": ("Organic carbon", "g/kg", 0.1),
        "cec": ("Cation exchange capacity", "cmol(c)/kg", 0.1), "nitrogen": ("Nitrogen", "g/kg", 0.01),
        "cfvo": ("Coarse fragments", "vol %", 0.1)}
TERRAIN = {"dem": ("Elevation", "m"), "slope": ("Slope", "RichDEM, as delivered"), "aspect": ("Aspect", "°"),
           "twi": ("Topographic wetness index", ""), "curvature": ("Curvature", "")}
TEXTURE = ["sand", "loamy sand", "sandy loam", "loam", "silt loam", "silt", "sandy clay loam", "clay loam",
           "silty clay loam", "sandy clay", "silty clay", "clay"]


def soil_values(inp: dict, prop: str, depth: str, uncertainty: bool = False) -> np.ndarray:
    name = f"{prop}_{depth}" + ("_uncertainty" if uncertainty else "")
    return inp["static"][:, inp["static_bands"].index(name)] * SOIL[prop][2]


def texture_class(sand, silt, clay) -> np.ndarray:
    """USDA soil texture class index into TEXTURE (-1 = no data) from sand / silt / clay in %."""
    sand, silt, clay = (np.asarray(x, dtype=float) for x in (sand, silt, clay))
    tot = sand + silt + clay
    with np.errstate(invalid="ignore", divide="ignore"):
        sand, silt, clay = sand / tot * 100, silt / tot * 100, clay / tot * 100
    conds = [
        silt + 1.5 * clay < 15,
        (silt + 1.5 * clay >= 15) & (silt + 2 * clay < 30),
        ((clay >= 7) & (clay < 20) & (sand > 52) & (silt + 2 * clay >= 30))
        | ((clay < 7) & (silt < 50) & (silt + 2 * clay >= 30)),
        (clay >= 7) & (clay < 27) & (silt >= 28) & (silt < 50) & (sand <= 52),
        ((silt >= 50) & (clay >= 12) & (clay < 27)) | ((silt >= 50) & (silt < 80) & (clay < 12)),
        (silt >= 80) & (clay < 12),
        (clay >= 20) & (clay < 35) & (silt < 28) & (sand > 45),
        (clay >= 27) & (clay < 40) & (sand > 20) & (sand <= 45),
        (clay >= 27) & (clay < 40) & (sand <= 20),
        (clay >= 35) & (sand > 45),
        (clay >= 40) & (silt >= 40),
        (clay >= 40) & (sand <= 45) & (silt < 40),
    ]
    out = np.select(conds, np.arange(len(TEXTURE)), default=-1)
    return np.where(np.isfinite(tot) & (tot > 0), out, -1)


# --------------------------------------------------------------------------- models

# menu entry -> configs (first = main config); configs on disk but not listed go to "Other"
MODEL_FAMILIES = {
    "Baselines": ["mean", "mean_crop_country", "peak_ndvi"],
    "LSTM v1 (paper)": ["lstm_s2", "lstm_s2_adm"],
    "LSTM v2": ["lstm_v2_s2"],
    "Patch LSTM": ["lstm_patch_v3_s2", "lstm_patch_s2", "lstm_patch_v3_w10_s2", "patch_aug_spec", "patch_aug_time",
                   "patch_soil_dem", "patch_weather"],
    "ConvLSTM": ["convlstm_s2", "convlstm_base", "convlstm_h64", "convlstm_k9", "convlstm_l2", "convlstm_w10",
                 "convlstm_w10_s1", "convlstm_w15", "convlstm_w30"],
    "Field image": ["field_image_s2_screen", "field_image_s2_crop256", "field_image_s2_fmean",
                    "field_image_s2_small", "field_image_s2_tf"],
    "Input tests (loader)": ["quick_all", "quick_s2"],
    "LOYO screening (ConvLSTM)": ["loyo_ref", "loyo_sow", "loyo_lai", "loyo_lai_only", "loyo_edge20", "loyo_wx", "loyo_soilterr", "loyo_e5_sw",
                                  "loyo_e5_sw_anom", "loyo_e5_anom_wx"],
    "World variants (ConvLSTM)": ["wv_base", "wv_edge", "wv_1d", "wv_wxdaily", "wv_sm", "wv_smanom", "wv_gdd",
                                  "wv_scenes", "wv_base_aug", "wv_1d_aug", "wv_1d_aug_s2",
                                  "wv_1d_aug_scenes", "wv_base_aug_fz", "wv_base_aug_fz_s2"],
    "Cross-validation (World)": ["cv_1d_aug", "cv_1d_aug_fz", "cv_1d_aug_fz_s2", "cv_base_aug_fz",
                                 "cv_1d_aug_strong_fz", "cv_1d_aug_smanom_fz", "cv_1d_aug_fl_fz",
                                 "cv_1d_aug_latlon_fz", "cv_1d_aug_nopatchy_fz", "cv_1d_aug_rep_fz",
                                 "cv_1d_aug_nobad_fz", "cv_1d_aug_rep_nobad_fz", "cv_1d_aug_prevsow_fz",
                                 "cv_1d_aug_district_fz", "cv_1d_aug_soilterr_fz", "cv_1d_aug_cut60_fz",
                                 "cv_1d_aug_cut30_fz"],
    "Hyperparameter tuning (CV)": ["cv_1d_hp_h16", "cv_1d_hp_h64", "cv_1d_hp_h128", "cv_1d_hp_l2", "cv_1d_hp_l3", "cv_1d_hp_lr3e3",
                                   "cv_1d_hp_lr1e2", "cv_1d_hp_lr3e4", "cv_1d_hp_do04", "cv_1d_hp_wd1e3", "cv_1d_hp_ppf100", "cv_1d_hp_lr1e4"],
    "CY-Bench fine-tuning (CV)": ["cyft_pre", "cyft_head", "cyft_scratch", "cyftpx_pre", "cyftpx_scratch",
                                  "cyftpxb_pre", "cyftpxb_scratch",
                                  "cv_1d_aug_cyz_fz"]
    + [f"cyftpx_{i}_f{p}_d{d}" for p in (10, 25, 50) for d in range(3) for i in ("pre", "scratch")],
    "Tabular field models (CV)": ["cv_tab_tabpfn", "cv_tab_xgb", "cv_tab_blend"],
}


# what was done per family, in a few sentences (shown above the variant menu)
FAMILY_NOTES = {
    "Baselines": "Reference points without a model: every pixel gets a training mean yield, or its field's "
                 "prediction from a regression on the field's peak NDVI. A model has to beat these to be worth "
                 "anything.",
    "LSTM v1 (paper)": "Re-implementation of the YieldSAT paper's pixel LSTM, to check that we reproduce its numbers "
                       "on our splits: Sentinel-2 only, and with the paper's ADM fusion (weather, soil, terrain).",
    "LSTM v2": "The paper LSTM with a set of training and input improvements (vegetation indices, observed-step "
               "channel, crop / country one-hot, per crop × country target scaling, pixel subsampling, "
               "regularisation, 5-model ensemble). Each addition can be switched off.",
    "Patch LSTM": "LSTM v2 with spatial context: each pixel is seen with its 5 × 5 neighbourhood (small CNN per time "
                  "step, then the LSTM). A 2-member val screening tried extra inputs and augmentations; only the "
                  "time augmentation helped, which became Patch LSTM v3, the main model.",
    "ConvLSTM": "Replaces the CNN + LSTM by one ConvLSTM whose gates are 3 × 3 convolutions, mixing space and time. "
                "A 2-member val screening (docs/convlstm_screening.md) compared model sizes and time grids; the "
                "10-day Sentinel-2 grid with a 30-day time shift was chosen for the final 5-member run, on the "
                "pooled all-crop splits only.",
    "Input tests (loader)": "Quick tests of the new data loader (src/loader.py, docs/features.md): a small pixel "
                            "LSTM (1 layer, 64 units, 2 members) on the 10-day grid and the six pooled splits, with "
                            "Sentinel-2 only (quick_s2) and with the rebuilt weather (precipitation, GDD per window), "
                            "soil 0–30 cm and terrain (quick_all).",
    "LOYO screening (ConvLSTM)": "Held-out-year screening (.claude/plans/loyo_conv.md): the 10-day ConvLSTM through "
                                 "the loader, 2 members, europe/loyo/all and south_america/loyo/all, one change per "
                                 "variant (time axis, LAI, ERA5-Land soil water, level vs. pattern), judged on val.",
    "World variants (ConvLSTM)": "One base model and one change at a time, before hyperparameter tuning "
                                 "(.claude/plans/world_variants.md): convlstm_base on the new loader (30-day grid), "
                                 "World LOYO only, 5 members each; variants: edge mask, 1-D model, daily weather, "
                                 "soil moisture, soil-moisture anomalies, GDD time axis, all scenes without windows.",
    "Cross-validation (World)": "Cross-validation over years (.claude/plans/cross_validation.md): 6 folds "
                                "world/cv<year>/all, test years 2018-2023, val = the next CV year; scores pooled over "
                                "the folds on the Cross-validation page.",
    "Hyperparameter tuning (CV)": "Step 6 of .claude/plans/cross_validation.md: cv_1d_aug_fz with one hyperparameter "
                                  "changed per run, all 6 CV folds; chosen on CV val, reported on CV test.",
    "CY-Bench fine-tuning (CV)": "Part C of .claude/plans/cybench.md: the CY-Bench region model (conv LSTM with "
                                 "attention, daily S2 field-mean NDVI + ERA5-Land weather indices, crop / country / "
                                 "location) on field level, one prediction per field-year; pretrained per CV fold on "
                                 "CY-Bench without the test and val years, then fine-tuned, vs the same network from "
                                 "scratch (field-level model: no yield maps on the Predictions page); and the pixel LSTM "
                                 "cv_1d_aug_fz with the pretrained model's year score as an extra input.",
    "Tabular field models (CV)": "One row per field-year: the field means of cv_1d_aug_fz's inputs (S2 bands + "
                                 "indices per 30-day step, observed share, crop / country), scripts/LSTM/25_tabular.py; "
                                 "TabPFN v2 (tabular foundation model, in-context) and XGBoost, 5 seeds, all 6 CV folds; "
                                 "and the 1:1 blend of TabPFN with cv_1d_aug_fz (field-level models: no yield maps on "
                                 "the Predictions page).",
    "Field image": "Predicts the whole yield map of a field in one pass (temporal encoder per pixel, then a 2D U-Net "
                   "over the field). Screened on 4 splits; not better than the patch LSTM, so not pursued.",
}

# one line per variant: what it is or what it changes against its reference
VARIANT_NOTES = {
    "cv_1d_aug": "CV baseline: 1-D pixel LSTM + augmentation (as wv_1d_aug), old stopping criterion (field-balanced "
                 "pixel MSE, t/ha).",
    "cv_1d_aug_fz": "cv_1d_aug with early stopping on the field-level criterion (select_on: field_z); same seed.",
    "cv_1d_aug_fz_s2": "cv_1d_aug_fz with other random seeds: run-to-run noise under CV.",
    "cv_base_aug_fz": "ConvLSTM baseline under CV: as wv_base_aug_fz (5 x 5 patch, augmentation, field_z "
                      "criterion), all 6 folds.",
    "cv_1d_aug_strong_fz": "cv_1d_aug_fz with stronger augmentation: ±2 steps shift, 20 % step dropout.",
    "cv_1d_aug_smanom_fz": "cv_1d_aug_fz + daily soil-moisture anomalies (layer 1, root zone) in a late GRU "
                           "branch, as wv_smanom.",
    "cv_1d_aug_fl_fz": "cv_1d_aug_fz + field-level loss: batches of 8-pixel chunks of one field, + (mean error of "
                       "the chunk)² with weight 1.",
    "cv_1d_aug_latlon_fz": "cv_1d_aug_fz with the field location (centroid lat / lon) instead of the country "
                           "one-hot; can memorise land seen in other years (score new fields).",
    "cv_1d_aug_nopatchy_fz": "cv_1d_aug_fz trained without the patchy yield maps (> 20 % of the footprint in "
                             "missing patches ≥ 0.25 ha; mostly Uruguay); val / test keep all fields.",
    "cv_1d_aug_nobad_fz": "cv_1d_aug_fz trained without the yield maps graded Bad in the raw metadata (332 field-years; train_filters.drop_quality); val / test keep all fields; map-mean target.",
    "cv_1d_aug_rep_nobad_fz": "cv_1d_aug_rep_fz (maps rescaled to the reported field yield) trained without the yield maps graded Bad; val / test keep all fields.",
    "cv_1d_aug_rep_fz": "cv_1d_aug_fz with every yield map rescaled to the field yield reported in the raw metadata "
                        "(train, val and test; Uruguay keeps its maps). Its targets differ from the other runs, so "
                        "compare it via docs/results_cv_reported.md (all runs scored on the reported yield).",
    "cv_1d_hp_h16": "cv_1d_aug_fz with hidden size 16 (one change; step 6 tuning).",
    "cv_1d_hp_h64": "cv_1d_aug_fz with hidden size 64 (one change; step 6 tuning).",
    "cv_1d_hp_h128": "cv_1d_aug_fz with hidden size 128 (one change; step 6 tuning).",
    "cv_1d_hp_l2": "cv_1d_aug_fz with 2 LSTM layers (one change; step 6 tuning).",
    "cv_1d_hp_l3": "cv_1d_aug_fz with 3 LSTM layers (one change; step 6 tuning).",
    "cv_1d_hp_lr3e3": "cv_1d_aug_fz with learning rate 3e-3 (one change; step 6 tuning).",
    "cv_1d_hp_lr1e2": "cv_1d_aug_fz with learning rate 1e-2 (one change; step 6 tuning).",
    "cv_1d_hp_lr3e4": "cv_1d_aug_fz with learning rate 3e-4 (one change; step 6 tuning).",
    "cv_1d_hp_do04": "cv_1d_aug_fz with dropout 0.4 (one change; step 6 tuning).",
    "cv_1d_hp_wd1e3": "cv_1d_aug_fz with weight decay 1e-3 (one change; step 6 tuning).",
    "cv_1d_hp_ppf100": "cv_1d_aug_fz with 100 pixels per field per epoch (one change; step 6 tuning).",
    "cv_1d_hp_lr1e4": "cv_1d_aug_fz with learning rate 1e-4 (one change; step 6 tuning).",
    "cyft_pre": "CY-Bench region model pretrained per fold (scripts/cybench/15_pretrain.py), all weights fine-tuned on "
                "the fields at lr 3e-4 (scripts/cybench/17_finetune.py); 5 members, field_z stopping.",
    "cv_1d_aug_soilterr_fz": "cv_1d_aug_fz + SoilGrids 0-30 cm (8 properties) and terrain (6 features) as static "
                             "inputs; same seed (after the ceiling analysis, 2026-11-28). Test median group R² 0.29 vs 0.32, val 0.25 vs "
                             "0.39 (2 / 9 and 1 / 9 groups better); DE wheat worse on both (test -0.25 vs 0.06, val "
                             "-0.26 vs 0.11); DE rapeseed test 0.29 vs -0.24 but val equal (0.43). Not kept.",
    "cv_1d_aug_cut60_fz": "In-season forecast: cv_1d_aug_fz with the inputs ending 60 days before the typical "
                          "harvest of the country x crop (30-day windows: last window ends 60-90 days before; German "
                          "wheat ~late May). Median group R² test 0.06 / val 0.19 vs 0.32 / 0.39 at full season; "
                          "soybean collapses (UY 0.58 -> -0.16), corn keeps its score, German wheat flat (~0.1).",
    "cv_1d_aug_cut30_fz": "In-season forecast: as cv_1d_aug_cut60_fz but 30 days before the typical harvest (German "
                          "wheat ~late June). Median group R² test 0.40 / val 0.29 vs 0.32 / 0.39 at full season "
                          "(paired -0.03 / -0.07): most of the full-season score remains.",
    "cyft_head": "The pretrained region model frozen except the head's final linear layer, trained on the fields "
                 "(lr 1e-3; as Bueechi et al. 2025). Test median group R² -0.01 vs cyft_pre 0.08 and cv_1d_aug_fz "
                 "0.32; val 0.01 vs 0.35 / 0.39. Not kept.",
    "cyft_scratch": "The same field-level network and inputs from a random start, lr 1e-3 (the scratch baseline of "
                    "cyft_pre).",
    "cyftpx_pre": "Pixel-level fine-tuning (scripts/cybench/23_finetune_pixel.py): the pretrained region model "
                  "trained on pixel yields with each pixel's own daily S2 NDVI (200 sampled pixels per field-year) + "
                  "the field's weather, all weights, lr 3e-4; field = mean of its pixels' predictions. Test median group "
                  "R² 0.26 vs scratch -0.01, field-level cyft_pre 0.08, cv_1d_aug_fz 0.32; pre vs scratch paired "
                  "+0.01, cell R² equal. Data-size curve (runs _f<pct>_d<draw>: 10 / 25 / 50 % of the training "
                  "field-years, 3 draws x 3 members, same fields for pre and scratch; docs/cybench_finetune_datasize.md): "
                  "pre vs scratch paired group R² (median of draws) +0.03 / -0.00 / +0.00, cell R² +0.05 / +0.01 / "
                  "-0.08; draws spread -0.11 to +0.20 at 10 %; no gain with few fields either. Not kept.",
    "cyftpx_scratch": "The same pixel-level network and inputs from a random start, lr 1e-3 (the scratch baseline of "
                      "cyftpx_pre).",
    "cyftpxb_pre": "cyftpx_pre + the pixel's 12 S2 bands, NDRE and NDMI as 14 extra daily channels whose conv weights "
                   "start at 0 (= empty S2 channels in the pretraining; scripts/cybench/23_finetune_pixel.py), lr 3e-4. "
                   "Test median group R² 0.34 / cell -0.02 (cv_1d_aug_fz 0.32 / 0.20); paired vs cv_1d_aug_fz -0.06 "
                   "(3 / 9), cell -0.10 (19 / 44); vs cyftpxb_scratch -0.06 (3 / 9), cell -0.07 (19 / 44): the "
                   "pretraining costs once the bands are in. Not kept.",
    "cyftpxb_scratch": "The same 24-channel pixel network (NDVI + weather + 14 S2 channels) from a random start, lr 1e-3. "
                       "Test 0.27 / 0.11; paired vs cv_1d_aug_fz -0.02 (4 / 9), cell +0.01 (23 / 44), i.e. at the pixel "
                       "LSTM's level; vs cyftpx_scratch (no bands) +0.08 (8 / 9), cell +0.19 (32 / 44).",
    "cv_1d_aug_prevsow_fz": "cv_1d_aug_fz + previous crop (one-hot, unknown = all zeros; known for ~40 % of the "
                            "field-years) + sowing day as static inputs; same seed. Result: within seed noise (test group "
                            "-0.01, val -0.05 vs cv_1d_aug_fz; DE wheat / rapeseed unchanged), BR corn worse; AR "
                            "soybean after wheat over-predicted less (13 -> 8 %). Not kept.",
    "cv_1d_aug_district_fz": "cv_1d_aug_fz + the past yield level of the field's district vs the country (CY-Bench "
                             "unit mean of the 5 years before the field's year / national mean; missing for UY / CH; "
                             "scripts/cybench/20_district_level.py); same seed. Result: DE rapeseed better (test -0.02 vs -0.24, "
                             "val 0.48 vs 0.43), DE wheat worse (test -0.06 vs 0.06, val -0.07 vs 0.11; the net "
                             "ignores the level for wheat), world within noise, AR corn worse. Not kept.",
    "cv_tab_tabpfn": "TabPFN v2 regressor on the field-mean table, fitted on the fold's training field-years, "
                     "target z per country x crop; no tuning, val unused.",
    "cv_tab_xgb": "XGBoost on the same table, fixed hyperparameters (depth 4, lr 0.02), early stopping on the val year.",
    "cv_tab_blend": "Mean of the field predictions of cv_1d_aug_fz and cv_tab_tabpfn (fixed 1:1).",
    "cv_1d_aug_cyz_fz": "cv_1d_aug_fz + one static input cyz: the pretrained CY-Bench region model's year score of the "
                        "field-year from its own daily inputs (fold's pretraining, no fine-tuning; "
                        "scripts/cybench/18_field_region_z.py); same seed. Result: within the seed noise of "
                        "cv_1d_aug_fz on val and test (group R2 -0.02 / -0.03, cells +0.00); not kept.",
    "wv_base": "Base: convlstm_base on the new loader (S2 + indices + observed + crop / country, 30-day grid), 5 members.",
    "wv_base_aug": "wv_base with augmentation as convlstm_base (±1-step time shift, 10 % step dropout): what dropping it costs.",
    "wv_1d_aug": "wv_1d (pixel LSTM, no neighbourhood) with the augmentation of wv_base_aug.",
    "wv_1d_aug_s2": "wv_1d_aug with other random seeds: how much a run differs from itself.",
    "wv_1d_aug_scenes": "wv_1d_aug on all S2 scenes (no windows), ±30-day shift and 10 % scene dropout.",
    "wv_base_aug_fz": "wv_base_aug with early stopping on the field-level criterion (field-mean error / country × "
                      "crop training SD, groups equal); same seed.",
    "wv_base_aug_fz_s2": "wv_base_aug_fz with other random seeds: run-to-run noise of the ConvLSTM.",
    "wv_edge": "wv_base with training pixels within 20 m of the outline or of holes ≥ 0.25 ha left out of the loss.",
    "wv_1d": "wv_base as a pixel LSTM (32 units): the pixel's own series, no neighbourhood.",
    "wv_wxdaily": "wv_base + daily ERA5-Land temperature and precipitation per field, late GRU branch.",
    "wv_sm": "wv_base + daily ERA5-Land soil moisture (3 layers + root zone, absolute), late GRU branch.",
    "wv_smanom": "wv_base + daily ERA5-Land soil-moisture anomalies (layer 1, root zone; vs 1995-2015), late GRU branch.",
    "wv_gdd": "wv_base on a thermal-time axis: 17 windows of equal GDD from a fixed start per hemisphere × crop.",
    "wv_scenes": "wv_base without windows: every usable S2 scene is a step, with its date and the gap as inputs.",
    "loyo_ref": "Reference: ConvLSTM (10-day, S2 + indices + observed + crop / country) via the loader, 2 members.",
    "loyo_lai": "loyo_ref + leaf area index per step (SNAP S2 biophysical network, src/lai.py).",
    "loyo_lai_only": "loyo_ref with LAI + NDVI / NDRE / NDMI instead of the 12 reflectance bands.",
    "loyo_e5_sw": "loyo_ref + ERA5-Land soil water (3 layers, 0-100 cm, 2 anomalies), late GRU branch, modality dropout 0.3.",
    "loyo_e5_sw_anom": "loyo_ref + ERA5-Land soil-water anomalies only (vs 1995-2015), late GRU branch.",
    "loyo_e5_anom_wx": "loyo_e5_sw_anom + temperature, precipitation and VPD anomalies, late GRU branch.",
    "loyo_wx": "loyo_ref + rebuilt weather (rain, GDD per 10-day window); World LOYO only.",
    "loyo_soilterr": "loyo_ref + soil 0-30 cm and terrain; World LOYO only.",
    "loyo_edge20": "loyo_ref with training pixels within 20 m of the field edge left out of the loss (still patch inputs).",
    "loyo_sow": "loyo_ref with the time axis aligned on each field-year's sowing date (36 steps after sowing).",
    "quick_s2": "Control: S2 + indices + observed + crop / country, augmentation (±30 d shift, step dropout 0.1).",
    "quick_all": "quick_s2 + weather (prec_mm, gdd per 10-day window), soil 0–30 cm (8 properties), rebuilt terrain.",
    "mean": "Every pixel gets the mean yield of the training pixels.",
    "mean_crop_country": "Every pixel gets the training mean of its crop × country.",
    "peak_ndvi": "Per country × crop linear regression of field-mean yield on the field's season peak NDVI (100 "
                 "pixels per field-year, 10-day steps between sowing and harvest), fitted on the train fields; every "
                 "pixel gets its field's prediction. scripts/LSTM/17_baseline_peak_ndvi.py",
    "lstm_s2": "Paper pixel LSTM: 12 Sentinel-2 bands × 24 monthly steps, 2 LSTM layers, one model.",
    "lstm_s2_adm": "Paper LSTM + weather, soil and terrain repeated at every time step (ADM input fusion).",
    "lstm_v2_s2": "Paper LSTM + indices, observed-step channel, crop / country, target scaling, ensemble of 5.",
    "lstm_patch_s2": "LSTM v2 + 5 × 5 neighbourhood per pixel (CNN per time step, then LSTM). Ensemble of 5.",
    "lstm_patch_v3_s2": "Main model. Patch LSTM + time augmentation: series shifted by ±1 step, steps dropped "
                        "with p = 0.1. Ensemble of 5.",
    "lstm_patch_v3_w10_s2": "Patch LSTM v3 on the 10-day grid (±3 steps shift): control for the ConvLSTM, separates "
                            "the gain from the finer time grid from the gain from the model.",
    "patch_aug_spec": "Screen: Patch LSTM + spectral noise (0.1). No gain on val.",
    "patch_aug_time": "Screen: Patch LSTM + time shift ±1 step and step dropout 0.1. Helped on val → Patch LSTM v3.",
    "patch_soil_dem": "Screen: Patch LSTM + soil and terrain inputs. No gain on val.",
    "patch_weather": "Screen: Patch LSTM + weather inputs. No gain on val.",
    "convlstm_s2": "Final ConvLSTM: 10-day Sentinel-2 grid, time shift ±3 steps (30 days), ensemble of 5, pooled "
                   "all-crop splits.",
    "convlstm_base": "Screen: reference ConvLSTM on the original 30-day grid.",
    "convlstm_h64": "Screen: wider ConvLSTM (64 hidden channels). Worst of the model variants.",
    "convlstm_k9": "Screen: 9 × 9 neighbourhood. About as good as base, 2.6× slower, less stable.",
    "convlstm_l2": "Screen: two ConvLSTM layers. Similar to base.",
    "convlstm_w10": "Screen: 10-day grid, shift ±3 steps (30 days). Chosen for the final run.",
    "convlstm_w10_s1": "Screen: 10-day grid, shift ±1 step (10 days).",
    "convlstm_w15": "Screen: 15-day grid, shift ±2 steps (30 days).",
    "convlstm_w30": "Screen: 30-day grid rebuilt from the raw scenes; control, should match base.",
    "field_image_s2_screen": "Screen: reference field-image model (temporal encoder + U-Net), single model.",
    "field_image_s2_crop256": "Screen: field-image model trained on 256 px crops, batch 4.",
    "field_image_s2_fmean": "Screen: field-image model + a field-mean loss term.",
    "field_image_s2_small": "Screen: smaller U-Net (3 levels), dropout 0.3.",
    "field_image_s2_tf": "Screen: transformer instead of the LSTM as temporal encoder.",
}


@st.cache_data(ttl=120)
def model_families() -> dict[str, list[str]]:
    """MODEL_FAMILIES restricted to configs that have a run folder, plus "Other" for unlisted ones."""
    on_disk = list(dict.fromkeys(list_runs()["config"]))
    fam = {k: [c for c in v if c in on_disk] for k, v in MODEL_FAMILIES.items()}
    fam = {k: v for k, v in fam.items() if v}
    listed = {c for v in fam.values() for c in v}
    other = [c for c in on_disk if c not in listed]
    return fam | ({"Other": other} if other else {})


def family_of(config: str) -> str:
    return next((k for k, v in model_families().items() if config in v), "Other")


@st.cache_data(ttl=120)
def config_paths() -> dict[str, Path]:
    """Run name (the config's `name:`) -> config file; configs whose file name differs from the run name, e.g.
    configs/loyo_conv/ref.yaml = loyo_ref, are found this way. configs/custom/ is left out."""
    import yaml
    from src.config import REPO_ROOT
    out = {}
    for p in sorted((REPO_ROOT / "configs").rglob("*.yaml")):
        if p.parent.name == "custom" or p.name == "paths.yaml":
            continue
        try:
            name = (yaml.safe_load(p.read_text()) or {}).get("name")
        except Exception:
            continue
        if isinstance(name, str):
            out.setdefault(name, p)
    return out


@st.cache_data(ttl=120)
def config_info(config: str) -> dict:
    """Config file, its header comment (the screens describe their change there) and the summary description."""
    from src.config import REPO_ROOT
    path = config_paths().get(config) or next(iter(sorted((REPO_ROOT / "configs").rglob(f"{config}.yaml"))), None)
    text = path.read_text() if path else ""
    header = " ".join(l.lstrip("# ").strip() for l in text.splitlines()[:6] if l.startswith("#"))
    return {"path": str(path.relative_to(REPO_ROOT)) if path else None, "yaml": text, "header": header,
            "desc": VARIANT_NOTES.get(config) or _summary_descriptions().get(config, ""),
            "screen": bool(path) and path.parent.name.endswith("_screen")}


def _summary_module():
    """scripts/LSTM/10_summary.py as a module (None if it does not load; the report is optional for the viewer)."""
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("summary10", REPO / "scripts" / "LSTM" / "10_summary.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:
        return None


@st.cache_data(ttl=120)
def _summary_descriptions() -> dict[str, str]:
    """Model descriptions of scripts/LSTM/10_summary.py (config -> text)."""
    mod = _summary_module()
    return {cfg.strip("`"): text for _, cfg, text in mod.DESCRIPTIONS} if mod else {}


@st.cache_data(ttl=120)
def results_summary() -> dict | None:
    """The tables of docs/results_summary.md, computed live from the runs' metrics.json by 10_summary.py:
    overview (median subset R2 per model), per split (test field R2, model columns) and the model labels."""
    mod = _summary_module()
    if mod is None:
        return None
    sp, sub, single, paper = mod.load()
    return {"overview": mod.overview(single, paper), "splits": sp, "subsets": sub, "models": dict(mod.MODELS),
            "scopes": dict(mod.SCOPES), "methods": dict(mod.METHODS), "pooled": tuple(mod.POOLED),
            "dense": tuple(mod.DENSE)}


REPO = Path(__file__).resolve().parents[1]


@st.cache_data
def split_membership() -> pd.DataFrame:
    """Set (train / val / test) of every field-year in every split of the suite."""
    rows = []
    for g in split_groups().itertuples():
        t, _ = split_table(g.scope, g.method, g.crop)
        rows.append(pd.DataFrame({"field": t["field"], "split": f"{g.scope}/{g.method}/{g.crop}", "set": t["set"]}))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------- results explorer (pages/6_Results.py)

def architecture(config: str) -> str:
    """Model architecture of a run, from its config (model.type); groups the setups on the Results page."""
    import yaml
    if config in ("mean", "mean_crop_country", "peak_ndvi"):
        return "Baselines"
    if config.startswith("field_image"):
        return "Field image"
    path = config_paths().get(config)
    cfg = yaml.safe_load(path.read_text()) if path else {}
    kind = ((cfg or {}).get("model") or {}).get("type")
    if kind is None:
        fam = family_of(config)
        kind = "convlstm" if "ConvLSTM" in fam else "patch" if "Patch" in fam else "lstm"
    return {"convlstm": "ConvLSTM", "patch": "Patch LSTM"}.get(kind, "LSTM (pixel)")


@st.cache_data(ttl=120)
def results_long() -> pd.DataFrame:
    """One row per run x score kind x set x group ("all" or "Country|crop"). kind "ensemble" = the run's ensemble,
    "single" = mean of the members' metrics (comparable between 2- and 5-member runs; = ensemble for one member),
    "m<i>" = member i alone (its own seed)."""
    rows = []
    for r in list_runs().query("done").itertuples():
        f = Path(r.path) / "metrics.json"
        m = json.loads(f.read_text())
        n_members = len(m.get("members") or []) or 1
        mem = m.get("metrics_members") or {}
        per_member = [(f"m{i}", {role: ms[i] for role, ms in mem.items() if i < len(ms)})
                      for i in range(max((len(ms) for ms in mem.values()), default=0))]
        for kind, src in (("ensemble", m["metrics"]), ("single", m.get("metrics_member_mean") or m["metrics"]),
                          *per_member):
            for role, groups in src.items():
                for g, vals in groups.items():
                    country, _, crop = g.partition("|")
                    rows.append({"config": r.config, "split": r.split, "scope": r.scope, "method": r.method,
                                 "split_crop": r.crop, "kind": kind, "set": role, "group": g,
                                 "country": country if crop else None, "crop": crop or None,
                                 "n_members": n_members, "finished": f.stat().st_mtime,
                                 **{k: vals.get(k) for k in ("field_r2", "field_rmse", "pixel_r2", "pixel_rmse",
                                                              "n_fields", "n_pixels")}})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    key = ["config", "split", "set", "group"]          # the member means carry no counts: take the ensemble's
    n = d[d["kind"] == "ensemble"].set_index(key)[["n_fields", "n_pixels"]]
    single = d["kind"] != "ensemble"
    for c in ("n_fields", "n_pixels"):
        d.loc[single, c] = d.loc[single, key].merge(n[c], left_on=key, right_index=True, how="left")[c].to_numpy()
    # relative field RMSE: the group mean is a property of the split's labels; a run scored on other fields (count
    # differs, e.g. runs on an older split version) gets none. "single": member-mean RMSE / mean = mean of rRMSEs
    gm = group_yield_means()
    m = d[["split", "set", "group"]].merge(gm, on=["split", "set", "group"], how="left")
    ok = (m["n_label"].to_numpy() == d["n_fields"].to_numpy())
    d["field_rrmse"] = np.where(ok, 100 * d["field_rmse"].astype(float) / m["yield_mean"].to_numpy(), np.nan)
    return d


@st.cache_data(ttl=120)
def group_yield_means() -> pd.DataFrame:
    """Mean observed field yield (fields.parquet yield_mean = the field mean of the pixel targets) of the val / test
    field-years per split and group ("all" or "Country|crop"), with their count: the denominator of field rRMSE.
    Shown splits only (list_runs)."""
    rows = []
    for split in sorted(set(list_runs()["split"])):
        try:
            t, _ = split_table(*split.split("/"))
        except Exception:                                        # run on a split no longer in the suite
            continue
        for role in ("val", "test"):
            e = t[t["set"] == role]
            rows.append({"split": split, "set": role, "group": "all", "yield_mean": e["yield_mean"].mean(),
                         "n_label": len(e)})
            for (c, k), g in e.groupby(["country", "crop"]):
                rows.append({"split": split, "set": role, "group": f"{c}|{k}", "yield_mean": g["yield_mean"].mean(),
                             "n_label": len(g)})
    return pd.DataFrame(rows, columns=["split", "set", "group", "yield_mean", "n_label"])


# field sets of the Results page: val / test field-years by whether their physical field (same land, other years)
# has a field-year in the split's train set (the definition of scripts/loyo_eval.py)
FIELD_SETS = {"all": "all", "new": "new only", "seen": "seen only"}
MIN_FIELDS = 5                                    # groups with fewer fields in a set are dropped
_SCORES = ("field_r2", "field_rmse", "field_rrmse", "pixel_r2", "pixel_rmse")


@st.cache_data
def field_status(split: str) -> pd.Series:
    """val / test field-year -> "new" (its physical field has no field-year in the split's train set) or "seen"."""
    t, _ = split_table(*split.split("/"))
    train = set(t.loc[t["set"] == "train", "physical_field"])
    ev = t[t["set"] != "train"]
    return pd.Series(np.where(ev["physical_field"].isin(train), "seen", "new"), index=ev["field"].to_numpy())


@st.cache_data(max_entries=2000)
def _field_sums(path: str, role: str, mtime: float) -> pd.DataFrame:
    """Per field-year sums of a run's preds_<role>.parquet: pixels, target sum and sum of squares, and per prediction
    column ("pred" = ensemble, "pred_m<i>" = members) the prediction sum and squared-error sum, from which the field
    and pixel metrics of any set of field-years follow. mtime only keys the cache (a rewritten file is read again)."""
    f = Path(path) / f"preds_{role}.parquet"
    names = pq.ParquetFile(f).schema_arrow.names
    key = "field_year" if "field_year" in names else "field"          # the field-year id (src.metrics.field_level)
    pcols = ["pred"] + sorted((c for c in names if c.startswith("pred_m")), key=lambda c: int(c[6:]))
    d = pq.read_table(f, columns=[key, "country", "crop", "target"] + pcols,
                      read_dictionary=[key, "country", "crop"]).to_pandas()
    code = d[key].cat.codes.to_numpy()
    u, first = np.unique(code, return_index=True)
    bc = lambda w=None: np.bincount(code, weights=w, minlength=len(d[key].cat.categories))[u]
    t = d["target"].to_numpy(np.float64)
    out = {"field": d[key].cat.categories.to_numpy()[u].astype(str),
           "country": d["country"].to_numpy()[first].astype(str), "crop": d["crop"].to_numpy()[first].astype(str),
           "n": bc(), "t_sum": bc(t), "t_sq": bc(t * t)}
    for c in pcols:
        p = d[c].to_numpy(np.float64)
        out[f"{c}:sum"], out[f"{c}:sse"] = bc(p), bc((t - p) ** 2)
    return pd.DataFrame(out)


def _scores(g: pd.DataFrame, col: str) -> dict:
    """src.metrics.compute_metrics of prediction column `col` on the field-years of g, from their sums, plus field
    rRMSE (% of the mean observed field yield of g)."""
    from src.metrics import r2, rmse
    n = g["n"].sum()
    ss_tot = g["t_sq"].sum() - g["t_sum"].sum() ** 2 / n
    sse = g[f"{col}:sse"].sum()
    fm = g["t_sum"] / g["n"]
    f_rmse = rmse(fm, g[f"{col}:sum"] / g["n"])
    return {"field_r2": r2(fm, g[f"{col}:sum"] / g["n"]), "field_rmse": f_rmse,
            "field_rrmse": 100 * f_rmse / fm.mean() if fm.mean() else np.nan,
            "pixel_r2": float(1 - sse / ss_tot) if ss_tot > 0 else np.nan, "pixel_rmse": float(np.sqrt(sse / n)),
            "n_fields": len(g), "n_pixels": int(n)}


@st.cache_data(ttl=120, show_spinner=False)
def results_fieldset(field_set: str, role: str, configs: tuple[str, ...], splits: tuple[str, ...]) -> pd.DataFrame:
    """results_long() rows of one role, recomputed from the runs' preds_<role>.parquet on a field set: "all", "new" or
    "seen" field-years (field_status). Same scores as metrics.json: "ensemble" from `pred`, "single" = mean over the
    members' `pred_m<i>` scores (= ensemble without member columns). Groups with < MIN_FIELDS fields in the set are
    dropped; runs without the preds file (the mean baselines have no preds_val) are left out."""
    runs = list_runs().query("done")
    runs = runs[runs["config"].isin(configs) & runs["split"].isin(splits)]
    rows = []
    for r in runs.itertuples():
        f = Path(r.path) / f"preds_{role}.parquet"
        if not f.exists():
            continue
        s = _field_sums(r.path, role, f.stat().st_mtime)
        if field_set != "all":
            s = s[s["field"].map(field_status(r.split)).eq(field_set).to_numpy()]
        members = [c[:-4] for c in s.columns if c.startswith("pred_m") and c.endswith(":sum")]
        groups = [("all", s)] + [(f"{c}|{k}", g) for (c, k), g in s.groupby(["country", "crop"])]
        for g_name, g in groups:
            if len(g) < MIN_FIELDS:
                continue
            ens = _scores(g, "pred")
            ms = [_scores(g, m) for m in members]
            single = {**ens, **{k: float(np.mean([m[k] for m in ms])) for k in _SCORES}} if ms else ens
            country, _, crop = g_name.partition("|")
            for kind, vals in (("ensemble", ens), ("single", single), *zip([c[5:] for c in members], ms)):
                rows.append({"config": r.config, "split": r.split, "scope": r.scope, "method": r.method,
                             "split_crop": r.crop, "kind": kind, "set": role, "group": g_name,
                             "country": country if crop else None, "crop": crop or None,
                             "n_members": len(members) or 1, "finished": f.stat().st_mtime, **vals})
    return pd.DataFrame(rows)


@st.cache_data(ttl=120)
def setups() -> pd.DataFrame:
    """Every finished config with architecture, experiment (menu family), date of its first finished split and
    description, in the order the setups were tried."""
    r = results_long()
    if r.empty:
        return pd.DataFrame()
    s = r.groupby("config").agg(first=("finished", "min"), last=("finished", "max"), splits=("split", "nunique"),
                                n_members=("n_members", "max")).reset_index()
    import yaml
    planned = []
    for c, n in zip(s["config"], s["splits"]):
        p = config_paths().get(c)
        sp = ((yaml.safe_load(p.read_text()) or {}).get("splits") if p else None) or []
        planned.append(max(len(sp), n))
    s["planned"] = planned
    s["complete"] = s["splits"] >= s["planned"]                  # False while a run is still going
    s["architecture"] = [architecture(c) for c in s["config"]]
    s["experiment"] = [family_of(c) for c in s["config"]]
    s["desc"] = [config_info(c)["desc"] or config_info(c)["header"] for c in s["config"]]
    return s.sort_values("first").reset_index(drop=True)


CUBES = {"data_w10": "10-day cube (51 steps)", "data_w15": "15-day cube (34 steps)",
         "data_w30": "30-day cube rebuilt from day 210 (17 steps)"}
CUBE_DAYS = {"data_w10": 10, "data_w15": 15, "data_w30": 30}
INPUT_NAMES = {"s2": "Sentinel-2 bands (12)", "indices": "NDVI, NDRE, NDMI", "observed": "observed-step flag",
               "lai": "LAI (SNAP)", "crop": "crop", "country": "country", "terrain": "terrain",
               "era5land": "ERA5-Land soil water", "weather": "weather", "soil": "soil", "coords": "coordinates"}


def _input_name(spec: str) -> str:
    g, _, arg = spec.partition(":")
    return INPUT_NAMES.get(g, g) + (f" ({arg.replace(',', ', ')})" if arg else "")


@st.cache_data(ttl=120)
def config_bullets(config: str) -> list[str]:
    """The run's setup as short plain-language bullet points; special settings (edge masking, late fusion, sowing
    axis, ...) only when used."""
    import yaml
    path = config_paths().get(config)
    if not path:
        return []
    c = yaml.safe_load(path.read_text()) or {}
    inp, mc, tc = c.get("inputs") or {}, c.get("model") or {}, c.get("train") or {}
    out = []
    if "unet_channels" in mc:                                   # field-image model (07_train_field_image.py)
        enc = mc.get("encoder") or {}
        out.append(f"**Model:** field image: per-pixel {enc.get('type', 'lstm')} encoder ({enc.get('hidden_size')} "
                   f"hidden, {enc.get('num_layers', 1)} layers) + U-Net over the whole field "
                   f"({' / '.join(str(x) for x in mc['unet_channels'])} channels), dropout {mc.get('dropout')}")
        mc = {}
    kind = {"convlstm": "ConvLSTM", "patch": "Patch LSTM", "lstm": "pixel LSTM"}.get(mc.get("type", "lstm"),
                                                                                       mc.get("type"))
    size = mc.get("hidden_channels") or mc.get("hidden_size")
    if mc or not out:
        out.append(f"**Model:** {kind}" + (f", {mc['patch_size']} × {mc['patch_size']} pixel neighbourhood"
                                           if mc.get("patch_size") else "")
                   + (f", {size} hidden {'channels' if mc.get('hidden_channels') else 'units'}" if size else "")
                   + (f", {mc.get('num_layers', 1)} layer{'s' if mc.get('num_layers', 1) > 1 else ''}")
                   + (f", dropout {mc['dropout']}" if mc.get("dropout") else ""))
    if "features" in inp:                                       # loader configs
        names = [_input_name(f) for f in inp["features"]]
        grid = str(inp.get("grid", "10d"))
        step = int(grid.rstrip("d")) if grid.rstrip("d").isdigit() else 1
        if inp.get("scenes"):
            names += ["scene date and days since the previous scene"]
            axis = ("no windows: every usable Sentinel-2 scene (≥ 5 % clear pixels on the field, days 210–720) is "
                    "one step")
        elif grid == "gdd":
            axis = ("thermal time: 17 windows of equal growing degree days from a fixed start date per hemisphere × "
                    "crop, best scene per window")
        else:
            axis = (f"{step}-day steps, aligned on the sowing date" if inp.get("align") == "sowing"
                    else f"{step}-day steps on the calendar (from day 210)")
    else:                                                       # old input path
        names = [_input_name(f) for f in (inp.get("dynamic") or [])] + [_input_name(f) for f in inp.get("static") or []]
        names += [", ".join(i.upper() for i in inp.get("indices") or [])] if inp.get("indices") else []
        names += ["observed-step flag"] if inp.get("mask_channel") else []
        names += list(inp.get("categorical") or [])
        step = CUBE_DAYS.get(c.get("data_dir"), 30)
        axis = CUBES.get(c.get("data_dir"), "original 30-day cube (24 steps)")
    out.append("**Inputs:** " + ", ".join(n for n in names if n))
    out.append(f"**Time axis:** {axis}")
    if mc.get("late_features"):
        out.append(f"**Late fusion:** {', '.join(mc['late_features'])} through a separate small GRU into the head")
    if mc.get("daily_features"):
        out.append(f"**Daily branch:** {', '.join(mc['daily_features'])} per field and day (ERA5-Land, days "
                   f"210–719) through a separate small GRU ({mc.get('late_hidden', 16)} units) into the head"
                   + (f"; switched off for {mc['late_dropout']:.0%} of the training samples" if mc.get("late_dropout")
                      else ""))
    filt = inp.get("train_filters") or {}
    if filt.get("edge_buffer_m"):
        out.append(f"**Edge filter:** training pixels within {filt['edge_buffer_m']} m of the field edge removed")
    if tc.get("loss_edge_buffer_m"):
        holes = (f" (field outline and holes of ≥ {tc['loss_edge_min_hole_px']} pixels; smaller holes count as field)"
                 if tc.get("loss_edge_min_hole_px") else " (every hole in the yield map counts as edge)")
        out.append(f"**Edge masking:** training pixels within {tc['loss_edge_buffer_m']} m of the field edge left out "
                   f"of the loss (still used as neighbourhood inputs){holes}")
    for k in ("min_observed", "countries", "crops", "years"):
        if filt.get(k):
            out.append(f"**Training filter:** {k} = {filt[k]}")
    if (c.get("target") or {}).get("standardize_by"):
        out.append(f"**Target:** yield standardised per {' × '.join(c['target']['standardize_by'])}")
    aug = tc.get("augment") or {}
    aug_on = aug is True                                     # field-image configs: augment: true (flips, crops)
    aug = aug if isinstance(aug, dict) else {}
    tr = [f"{tc.get('pixels_per_field') or 'all'} pixels per field and round",
          f"up to {tc.get('max_epochs')} rounds, stop after {tc.get('patience')} without improvement"]
    if aug.get("time_shift"):
        tr.append(f"random time shift ±{aug['time_shift']} GDD window" if str(inp.get("grid")) == "gdd"
                  else f"random time shift ±{aug['time_shift'] * step} days")
    if aug.get("day_shift"):
        tr.append(f"random shift of the scene dates by ±{aug['day_shift']} days")
    if aug.get("step_dropout"):
        tr.append(f"{aug['step_dropout']:.0%} of time steps dropped at random")
    if aug_on:
        tr.append("augmentation on")
    out.append("**Training:** " + "; ".join(tr))
    n = (c.get("ensemble") or {}).get("n_members", 1)
    seed = c.get("seed")
    out.append(f"**Models:** {n} ({'final run' if n >= 5 else 'screening'})"
               + (f", seeds {', '.join(str(seed + 1000 * i) for i in range(n))}" if seed is not None else ""))
    facts = run_facts(config)
    for f in facts.itertuples():
        scope, method, _ = f.split.split("/")
        out.append(f"**Trained on {SCOPE_LABELS.get(scope, scope)} {method.upper()}:** {f._2} fields (train / val / "
                   f"test); rounds per model {f._4}; {f._5} training")
    return out


@st.cache_data(ttl=120)
def run_facts(config: str) -> pd.DataFrame:
    """What was done per finished split: field and pixel counts, epochs per member, training time, inputs used."""
    rows = []
    times = train_times().set_index(["config", "split"])["train_s"]
    for r in list_runs().query("done & config == @config").itertuples():
        m = json.loads((Path(r.path) / "metrics.json").read_text())
        mem = m.get("members") or []
        f = m.get("features") if isinstance(m.get("features"), dict) else {}
        s = times.get((config, r.split))
        rows.append({"split": r.split,
                     "fields train / val / test": " / ".join(str(m.get("n_fields", {}).get(k, "–"))
                                                           for k in ("train", "val", "test")),
                     "train pixels": m.get("n_pixels", {}).get("train"),
                     "epochs run (best) per model": ", ".join(f"{x['epochs_run']} (best {x['best_epoch'] + 1})"
                                                              for x in mem)
                                                     or "–",
                     "training time": "–" if s is None or pd.isna(s) else f"{s / 3600:.1f} h" if s >= 3600
                     else f"{s / 60:.0f} min",
                     "inputs used": f"{len(f.get('dyn_names') or [])} time series, "
                                    f"{len(f.get('static_names') or [])} static" if f else "–"})
    return pd.DataFrame(rows)


def flat_config(config: str) -> dict[str, str]:
    """The run's config as flat `section.key: value` strings (name, wandb and comments left out), for diffs."""
    import yaml
    path = config_paths().get(config)
    if not path:
        return {}
    out = {}

    def walk(d, pre=""):
        for k, v in d.items():
            key = f"{pre}{k}"
            if isinstance(v, dict) and v and k != "augment":
                walk(v, key + ".")
            else:
                out[key] = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
    walk({k: v for k, v in (yaml.safe_load(path.read_text()) or {}).items() if k not in ("name", "wandb")})
    return out


# --------------------------------------------------------------------------- cross-validation over years (src/cv.py)

@st.cache_data(ttl=120)
def cv_configs(scope: str = "world") -> pd.DataFrame:
    """Configs with at least one CV fold folder <scope>__cv<year>__all: the CV years started and finished (finished
    includes world__loyo__all as the stand-in for its fold, src.cv.fold_dirs)."""
    rows = []
    for cfg in sorted(p for p in RUNS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        started = sorted(d.name.split("__")[1].removeprefix("cv") for d in cfg.glob(f"{scope}__cv*__all") if d.is_dir())
        if started:
            rows.append({"config": cfg.name, "started": started, "done": list(cv.fold_dirs(cfg, scope))})
    return pd.DataFrame(rows, columns=["config", "started", "done"])


@st.cache_data
def field_footprint() -> pd.DataFrame | None:
    """Missing shares of every field-year's delivered footprint (scripts/LSTM/23_patchy_fields.py; no Switzerland),
    with country / crop / year."""
    path = WORK / "lstm" / "field_footprint.parquet"
    if not path.exists():
        return None
    f = fields_table().set_index("field")[["country", "crop", "year"]]
    return pd.read_parquet(path).join(f, how="inner")


@st.cache_resource
def _missing_pixels() -> pd.DataFrame:
    return pd.read_parquet(WORK / "lstm" / "field_missing_pixels.parquet")


def missing_pixels(field: str) -> pd.DataFrame:
    """Footprint pixels without yield of one field-year: row / col (frame of meta.parquet), large patch or small gap."""
    m = _missing_pixels()
    return m[m["field_year"] == field]


@st.cache_data(ttl=120, show_spinner=False)
def cv_within_r(config: str, role: str, scope: str = "world") -> pd.Series:
    """Within-field Pearson r between pixel prediction and target per field-year (> 20 pixels), all CV folds."""
    out = []
    for d in cv.fold_dirs(RUNS / config, scope).values():
        p = pd.read_parquet(d / f"preds_{role}.parquet", columns=["field_year", "target", "pred"])
        out.append(p.groupby("field_year", observed=True).apply(
            lambda x: np.corrcoef(x["target"], x["pred"])[0, 1]
            if len(x) > 20 and x["pred"].std() > 0 and x["target"].std() > 0 else np.nan, include_groups=False))
    s = pd.concat(out) if out else pd.Series(dtype=float)
    s.index = s.index.astype(str)
    return s


@st.cache_data(ttl=120)
def cv_field_preds(config: str, role: str, scope: str = "world", target: str = "stored",
                   pred: str = "pred") -> pd.DataFrame:
    """Field-mean target and ensemble prediction of all finished folds of a config (src.cv.field_preds); target
    "map" / "reported" replaces the stored field target by the map mean / the reported field yield (src.cv.to_target),
    so runs trained on different targets can be compared. pred = "pred_m<i>": ensemble member i alone."""
    f = cv.field_preds(cv.fold_dirs(RUNS / config, scope), role, pred=pred)
    return f if target == "stored" or f.empty else cv.to_target(f, target)


CV_TARGETS = {"map": "map mean", "reported": "reported yield", "stored": "as trained"}
CV_SPLIT = "world/cv/all"      # pseudo split of the Results page: all CV folds of a config pooled


@st.cache_data(ttl=120, show_spinner=False)
def results_cv(field_set: str, role: str, configs: tuple[str, ...], target: str = "map",
               kind: str = "ensemble") -> pd.DataFrame:
    """results_long()-style rows of the CV configs for the Results page: ensemble field scores per country x crop over
    the pooled CV years (src.cv.scores, cells with >= CV_MIN_FIELDS field-years, as on the Cross-validation page) and
    over all those fields ("all"), on all / new / seen field-years (src.cv.mark_seen), scored against `target`
    (CV_TARGETS); split = CV_SPLIT. kind "ensemble" or "m<i>" (member i alone). No pixel scores."""
    from src.splitting import CV_MIN_FIELDS
    done = set(cv_configs()["config"])
    rows = []
    for c in configs:
        if c not in done:
            continue
        f = cv_field_preds(c, role, target=target, pred="pred" if kind == "ensemble" else f"pred_{kind}")
        if f.empty:
            continue
        if field_set != "all":
            f = cv.mark_seen(f)
            f = f[f["seen"] == (field_set == "seen")]
        groups, _ = cv.scores(f)
        k = f[f.groupby(["country", "crop", "year"])["field_year"].transform("size") >= CV_MIN_FIELDS]
        if k.empty:
            continue
        mean = k.groupby(["country", "crop"])["target"].mean()
        allg = cv._scores(k)
        for g in [None, *groups.itertuples()]:
            country, crop = (None, None) if g is None else (g.country, g.crop)
            s = allg if g is None else g
            m = k["target"].mean() if g is None else mean[(country, crop)]
            rows.append({"config": c, "split": CV_SPLIT, "scope": "world", "method": "cv", "split_crop": "all",
                         "kind": kind, "set": role, "group": "all" if g is None else f"{country}|{crop}",
                         "country": country, "crop": crop, "n_members": None, "finished": None,
                         "field_r2": s.r2, "field_rmse": s.rrmse / 100 * m, "field_rrmse": s.rrmse,
                         "pixel_r2": np.nan, "pixel_rmse": np.nan, "n_fields": int(s.n_fields), "n_pixels": np.nan,
                         "n_years": k["year"].nunique() if g is None else g.n_years})
    return pd.DataFrame(rows)


@st.cache_data(ttl=600)
def field_audit() -> pd.DataFrame | None:
    """Per-field audit table of scripts/LSTM/24_data_audit.py (raw metadata: quality grade, reported yield; map mean,
    ratios, coverage, duplicates), or None before the script has run. Switzerland is not in it."""
    path = WORK / "lstm" / "field_audit.parquet"
    return pd.read_parquet(path) if path.exists() else None


# --------------------------------------------------------------------------- CY-Bench (scripts/cybench/, docs/cybench_*.md)

CYB = WORK / "cybench"


def cy_ready() -> bool:
    return (CYB / "yield.parquet").exists()


@st.cache_resource
def _cy_module(name: str):
    """scripts/cybench/<name>.py as a module (its functions are reused, not copied)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"cy_{name}", REPO / "scripts" / "cybench" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "scripts" / "cybench"))
    spec.loader.exec_module(mod)
    return mod


def _cy_parquet(name: str) -> pd.DataFrame | None:
    p = CYB / name
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data
def cy_yield() -> pd.DataFrame:
    """CY-Bench statistics > 0 of every unit-year; `year` = our harvest year (CY-Bench harvest_year minus the shift of
    the world checks, docs/cybench_world_checks.md)."""
    from src import cybench as cb
    y = pd.read_parquet(CYB / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield"])
    y = y[y["yield"] > 0].dropna(subset=["harvest_year"])
    y["harvest_year"] = y["harvest_year"].astype(int)
    sh = cb.year_shifts(CYB)
    y["shift"] = [sh.get((c, k), 0) for c, k in zip(y["crop"], y["country"])]
    y["year"] = y["harvest_year"] - y["shift"]
    return y


@st.cache_data
def cy_world_groups() -> pd.DataFrame | None:
    return _cy_parquet("world_groups.parquet")


@st.cache_data
def cy_audit() -> dict[str, pd.DataFrame] | None:
    """Data audit tables (scripts/cybench/07_data_audit.py): groups, units, test error by data flag."""
    parts = {k: _cy_parquet(f"audit_{k}.parquet") for k in ("groups", "units", "error_flags")}
    return parts if all(v is not None for v in parts.values()) else None


@st.cache_data(ttl=120)
def cy_attention() -> dict[str, pd.DataFrame]:
    """Mean attention per group, fold and conv step of the attention runs (scripts/cybench/05_region_baselines.py,
    <work_dir>/cybench/attention/<run>.parquet; step j = window day 5 j)."""
    d = CYB / "attention"
    return {f.stem: pd.read_parquet(f) for f in sorted(d.glob("*.parquet")) if "__folds" not in f.stem} \
        if d.exists() else {}


@st.cache_data
def cy_crop_share() -> dict[str, pd.DataFrame] | None:
    """Crop share vs the NDVI / fPAR yield signal (scripts/cybench/08_crop_share.py): bins and groups."""
    parts = {k: _cy_parquet(f"crop_share_{k}.parquet") for k in ("bins", "groups")}
    return parts if all(v is not None for v in parts.values()) else None


@st.cache_data
def cy_field_adm() -> pd.DataFrame | None:
    """CY-Bench unit and matched statistic per field-year (scripts/cybench/02_overlap.py)."""
    return _cy_parquet("field_adm.parquet")


@st.cache_data
def cy_inputs_compare() -> pd.DataFrame | None:
    """Per field-year comparison of CY-Bench and our inputs (scripts/cybench/04_inputs_vs_yieldsat.py)."""
    return _cy_parquet("inputs_compare.parquet")


@st.cache_data
def cy_polygons(country: str, tolerance: float = 0.01):
    """Simplified CY-Bench unit polygons of one country (EPSG:4326)."""
    import geopandas as gpd
    g = gpd.read_parquet(CYB / "polygons.parquet", filters=[("country", "==", country)])
    g["geometry"] = g.geometry.simplify(tolerance, preserve_topology=True)
    return g


@st.cache_data(max_entries=32)
def cy_region_series(prefix: str, crop: str, country: str, adm_id: str) -> pd.DataFrame:
    """CY-Bench time series (ndvi, fpar, meteo, soil_moisture) of one unit."""
    t = pq.read_table(CYB / prefix / f"{crop}_{country}.parquet", filters=[("adm_id", "==", adm_id)]).to_pandas()
    t["date"] = pd.to_datetime(t["date"])
    return t.drop(columns="adm_id")


@st.cache_data(max_entries=64)
def s2_field_ndvi(field: str) -> pd.DataFrame | None:
    """Field-mean S2 NDVI per scene (day on the cube axis, clear share), as in scripts/cybench/04_inputs_vs_yieldsat.py."""
    return _cy_module("04_inputs_vs_yieldsat").s2_ndvi(WORK, [field]).get(field)


@st.cache_data(ttl=120)
def cy_region_vs_field(target: str) -> pd.DataFrame | None:
    """Farm x year table of field yield vs regional statistic with year anomalies a(F), a(R) (log ratio to the farm's
    own years), from scripts/cybench/03_region_vs_field.py (farm_years). target: map | reported."""
    fa = cy_field_adm()
    if fa is None:
        return None
    fa = fa[fa["cy_crop"].notna()].copy()
    fa["group"] = fa["country"] + " " + fa["crop"]
    if target == "map":
        val = fields_table().set_index("field")["yield_mean"]
    else:
        au = field_audit()
        if au is None:
            return None
        val = au["reported"].dropna()
    return _cy_module("03_region_vs_field").farm_years(fa, val)


@st.cache_data
def cy_year_series() -> pd.DataFrame | None:
    """National year anomalies per crop x country (z-scored): CY-Bench statistic by its harvest_year as delivered, NDVI /
    fPAR season peak by the calendar year the season ends (scripts/cybench/06_world_checks.py)."""
    return _cy_parquet("year_series.parquet")


@st.cache_data
def cy_crop_calendar() -> pd.DataFrame:
    """WorldCereal start / end of season (day of year) per unit."""
    return pd.read_parquet(CYB / "crop_calendar.parquet")


@st.cache_data(ttl=120)
def cy_field_years_vs_stat(group: str) -> pd.DataFrame | None:
    """Year means of our fields' anomaly a(F) (map mean) and of their units' statistic a(R), once with the statistic of
    the same CY-Bench year as our year (`stat`, as delivered) and once with the matched season (`stat_matched`, after
    the shift); farm-years as in scripts/cybench/03_region_vs_field.py. group = '<Country> <crop>' (ours)."""
    fa = cy_field_adm()
    if fa is None:
        return None
    fa = fa[fa["cy_crop"].notna()].copy()
    fa["group"] = fa["country"] + " " + fa["crop"]
    fa = fa[fa["group"] == group]
    if fa.empty:
        return None
    fy = fields_table().set_index("field")["yield_mean"]
    out = []
    for label, col in (("as delivered", "stat"), ("after the shift", "stat_matched")):
        t = _cy_module("03_region_vs_field").farm_years(fa.assign(stat_matched=fa[col]), fy)
        out.append(t.groupby("year")[["aF", "aR"]].mean().assign(alignment=label, n=t.groupby("year").size()))
    return pd.concat(out).reset_index()


def _cy_pred_files() -> tuple[tuple[str, float], ...]:
    d = CYB / "baselines_world"
    return tuple((str(f), f.stat().st_mtime) for f in sorted(d.glob("*.parquet"))
                 if "__folds" not in f.stem and ".partial" not in f.name) if d.exists() else ()


@st.cache_data
def _cy_runs(files: tuple[tuple[str, float], ...]) -> dict[str, pd.DataFrame]:
    """Region-run predictions incl. the 6-member '<run>_6m' averages (src/cybench.py region_runs); files = cache key."""
    from src import cybench as cb
    return cb.region_runs(CYB / "baselines_world") if files else {}


@st.cache_data
def _cy_scores(files: tuple[tuple[str, float], ...]) -> pd.DataFrame:
    from src import cybench as cb
    rows = []
    for name, r in _cy_runs(files).items():
        for subset, rr in (("all years", r), ("CV years 2018–2023", r[r["year"].between(2018, 2023)])):
            for (role, g), dd in rr.groupby(["role", rr["crop"] + " " + rr["country"]]):
                if dd["year"].nunique() >= 3:
                    rows.append({"run": name, "subset": subset, "role": role, "group": g, **cb.region_scores(dd)})
    return pd.DataFrame(rows)


def cy_world_scores() -> pd.DataFrame:
    """Scores per run x subset x role x crop-country group of the CY-Bench region models trained on the whole world
    (scripts/cybench/05_region_baselines.py; read live, recomputed when a prediction file changes; same score
    function as docs/cybench_baselines_world.md)."""
    return _cy_scores(_cy_pred_files())


@st.cache_data
def _cy_cv_tables(files: tuple[tuple[str, float], ...]) -> dict:
    from src import cybench as cb
    out = {}
    for name, r in _cy_runs(files).items():
        r = r[r["role"] == "test"]
        if name == "trend_none":
            r = r.assign(pred=r["trend"])
        for subset, rr in (("all years", r), ("CV years 2018–2023", r[r["year"].between(2018, 2023)])):
            out[(name, subset)] = cb.region_cv_tables(rr)
    return out


def cy_world_cv_tables() -> dict:
    """{(run, subset): (groups, cells)} test scores of the world region models with the field-CV metrics
    (src/cybench.py region_cv_tables -> src/cv.py scores; cells with >= 10 regions); read live."""
    return _cy_cv_tables(_cy_pred_files())
