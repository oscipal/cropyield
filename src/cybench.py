"""CY-Bench region inputs on our daily cube axis (plan .claude/plans/cybench.md, C1 decision of 2026-11-14: daily
weather + daily interpolated NDVI). The feature functions are meant for regions and fields alike, so that pretraining
and fine-tuning see the same inputs.

Axis: harvest year Y (ours), cube day d = date 1 Jan (Y - 1) + d + 1 (src/season.py), days 210-719 (31 Jul of Y - 1 to
31 Dec of Y, as lstm/daily). CY-Bench yield labels of AR wheat and BR maize sit one year later than ours
(docs/cybench_overlap.md); their inputs are dated and need no shift.

Daily features (per series and calendar day, `build_region_daily`):
    ndvi, ndvi_obs    NDVI linearly interpolated between observations (held constant outside them); obs = 1 on days
                      with an observation (MODIS 8-day composites are dated by their first day)
    tavg, tmax, tmin, prec, rad     AgERA5 as delivered (degC, mm, MJ m-2 d-1)
    gdd               max(0, tavg - TBASE[crop])
    kdd               max(0, tmax - THEAT): heat degree days
    frost             max(0, -tmin): frost degree days
    et0               Hargreaves reference ET (mm; FAO-56 eq. 52, needs only tmin, tmax, latitude, day of year, so
                      regions and fields get the same formula)
    wb, wb30          prec - et0, and its trailing 30-day sum
    <x>_a             anomaly of gdd, kdd, frost, et0, wb, wb30, rad: minus the series' climatology of the calendar
                      day (mean over CLIM_YEARS, 31-day circular smoothing)
Cumulative GDD since the window start (gdd_cum, gdd_a_cum) depends on the window, so it is computed per sample
(`window`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DAY_FIRST, DAY_LAST = 210, 720
N_DAYS = DAY_LAST - DAY_FIRST
ORIGIN = pd.Timestamp("2001-01-01")       # first day of the CY-Bench inputs
LAST_INPUT = pd.Timestamp("2023-12-31")
TBASE = {"maize": 10.0, "wheat": 0.0,     # as src/features.py (corn / soybean 10, cereals / rapeseed 0); the field
         "corn": 10.0, "soybean": 10.0, "rapeseed": 0.0, "winter_cereal": 0.0}   # crops for the fine-tuning
THEAT = 30.0
YEAR_SHIFT = {("wheat", "AR"): 1, ("maize", "BR"): 1}   # CY-Bench harvest_year = our year + shift (AR / BR / DE)
# shifts recommended by the FAOSTAT comparison where they differ from the world checks (docs/cybench_faostat.md;
# labels(fao=True), user 2026-11-27: taken along in the next region-model run)
FAO_SHIFT = {("maize", "PT"): 0, ("wheat", "IN"): -1}
# label cleaning for world training (docs/cybench_world_checks.md, scripts/cybench/06_world_checks.py)
CAP = {"maize": 20.0, "wheat": 15.0}      # t/ha
HI_RATIO, LO_RATIO = 3.0, 0.2             # > HI_RATIO x the unit's median is removed; < LO_RATIO is kept (crop failure)
MIN_UNIT_YEARS = 5
# European CY-Bench countries (main evaluation set of the region models, user 2026-11-14)
EUROPE = {"AT", "BE", "BG", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IT", "LT", "LV", "NL",
          "PL", "PT", "RO", "SE", "SK"}
CLIM_YEARS = (2001, 2017)                 # before all CV test years
WEATHER = ["tavg", "tmax", "tmin", "prec", "rad"]
AGRO = ["gdd", "kdd", "frost", "et0", "wb", "wb30"]
ANOM = [f"{v}_a" for v in AGRO + ["rad"]]
FEATURES = ["ndvi", "ndvi_obs"] + WEATHER + AGRO + ANOM


def first_index(year: int | np.ndarray) -> np.ndarray:
    """Index of cube day DAY_FIRST of harvest year `year` in a daily array starting at ORIGIN."""
    y = np.asarray(year)
    jan1 = pd.to_datetime(pd.DataFrame({"year": np.atleast_1d(y) - 1, "month": 1, "day": 1}))
    return ((jan1 + pd.Timedelta(days=DAY_FIRST + 1)) - ORIGIN).dt.days.to_numpy()


def years_with_inputs() -> range:
    """Harvest years whose whole window lies inside the CY-Bench inputs."""
    lo = next(y for y in range(2001, 2030) if first_index(y)[0] >= 0)
    hi = max(y for y in range(2001, 2030) if first_index(y)[0] + N_DAYS - 1 <= (LAST_INPUT - ORIGIN).days)
    return range(lo, hi + 1)


def year_shifts(cyb: Path) -> dict[tuple[str, str], int]:
    """Shift per (crop, country) from the world checks (world_groups.parquet), else the AR / BR / DE ones."""
    p = cyb / "world_groups.parquet"
    if not p.exists():
        return dict(YEAR_SHIFT)
    g = pd.read_parquet(p, columns=["crop", "country", "shift"])
    return {(c, k): int(s) for c, k, s in zip(g["crop"], g["country"], g["shift"])}


def labels(cyb: Path, countries: set[str] | None = None, clean: bool = True, fao: bool = False) -> pd.DataFrame:
    """CY-Bench yields on our harvest-year axis: yield > 0, year = harvest_year - shift, harvest years with a full
    input window. clean: shifts of the world checks, values above CAP or above HI_RATIO x the unit's median (units
    with >= MIN_UNIT_YEARS years) removed, duplicate unit-years averaged; clean=False: the AR / BR / DE shifts only,
    duplicates dropped (raw view, not used for training). fao: the FAO_SHIFT corrections on top (clean only)."""
    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield"])
    y = y[y["yield"] > 0].dropna(subset=["harvest_year"])
    if countries is not None:
        y = y[y["country"].isin(countries)]
    y["harvest_year"] = y["harvest_year"].astype(int)
    shifts = year_shifts(cyb) if clean else YEAR_SHIFT
    if clean and fao:
        shifts = {**shifts, **FAO_SHIFT}
    y["year"] = y["harvest_year"] - [shifts.get((c, k), 0) for c, k in zip(y["crop"], y["country"])]
    if clean:
        med = y.groupby(["crop", "country", "adm_id"])["yield"].transform("median")
        n = y.groupby(["crop", "country", "adm_id"])["harvest_year"].transform("nunique")
        bad = (y["yield"] > y["crop"].map(CAP)) | ((n >= MIN_UNIT_YEARS) & (y["yield"] > HI_RATIO * med))
        y = y[~bad].groupby(["crop", "country", "adm_id", "year"], as_index=False)["yield"].mean()
    else:
        y = y.drop_duplicates(["crop", "country", "adm_id", "year"])
    yrs = years_with_inputs()
    return y[y["year"].between(yrs.start, yrs.stop - 1)][["crop", "country", "adm_id", "year", "yield"]]


def ndvi_daily(day: np.ndarray, value: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Daily NDVI on days 0..n-1 from observations (day index, value): linear interpolation, constant outside."""
    ok = np.isfinite(value) & (day >= 0) & (day < n)
    day, value = day[ok], value[ok]
    out = np.full(n, np.nan, np.float32)
    obs = np.zeros(n, np.float32)
    if len(day):
        order = np.argsort(day)
        out = np.interp(np.arange(n), day[order], value[order]).astype(np.float32)
        obs[day] = 1.0
    return out, obs


def extraterrestrial_rad(lat_deg: float | np.ndarray, doy: np.ndarray) -> np.ndarray:
    """Ra (MJ m-2 d-1), FAO-56 eq. 21-25."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def agro(w: pd.DataFrame, lat: float, crop: str) -> pd.DataFrame:
    """Agronomic daily indices from a daily frame with columns tavg, tmax, tmin, prec and a DatetimeIndex."""
    doy = w.index.dayofyear.to_numpy()
    et0 = 0.0023 * 0.408 * extraterrestrial_rad(lat, doy) * (w["tavg"] + 17.8) * np.sqrt((w["tmax"] - w["tmin"]).clip(lower=0))
    out = pd.DataFrame({"gdd": (w["tavg"] - TBASE[crop]).clip(lower=0), "kdd": (w["tmax"] - THEAT).clip(lower=0),
                        "frost": (-w["tmin"]).clip(lower=0), "et0": et0}, index=w.index)
    out["wb"] = w["prec"] - out["et0"]
    out["wb30"] = out["wb"].rolling(30, min_periods=1).sum()
    return out


def anomalies(x: pd.DataFrame) -> pd.DataFrame:
    """x minus its climatology per calendar day (CLIM_YEARS, 31-day circular moving average)."""
    doy = np.minimum(x.index.dayofyear.to_numpy(), 365)
    sel = (x.index.year >= CLIM_YEARS[0]) & (x.index.year <= CLIM_YEARS[1])
    clim = x[sel].groupby(doy[sel]).mean().reindex(range(1, 366)).interpolate(limit_direction="both")
    pad = pd.concat([clim.iloc[-15:], clim, clim.iloc[:15]])
    clim = pad.rolling(31, center=True).mean().iloc[15:-15]
    return pd.DataFrame(x.to_numpy() - clim.to_numpy()[doy - 1], index=x.index, columns=[f"{c}_a" for c in x.columns])


LOC_SCALES = (1.0, 4.0, 16.0)   # wavelengths (degrees) of the multi-scale sin / cos location encoding


def location_encoding(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """(n, 3 + 4 * len(LOC_SCALES)) location features: the point on the unit sphere (cos lat cos lon, cos lat sin lon,
    sin lat; distances follow great-circle distances, no wrap at +-180 deg) and sin / cos of lat and lon at the
    wavelengths LOC_SCALES (nearby units agree at the fine scales, distant ones only at the coarse ones)."""
    la, lo = np.deg2rad(lat), np.deg2rad(lon)
    parts = [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    for s in LOC_SCALES:
        for v in (lat, lon):
            parts += [np.sin(2 * np.pi * v / s), np.cos(2 * np.pi * v / s)]
    return np.stack(parts, axis=1).astype(np.float32)


def build_region_daily(cyb: Path, pairs: list[tuple[str, str]], units: dict[tuple[str, str], list[str]],
                       out: Path) -> None:
    """Daily FEATURES per (crop, country, adm_id) series from ORIGIN to LAST_INPUT -> out/values.npy (float16,
    series x days x features), out/series.parquet (crop, country, adm_id, lat, lon), out/info.json."""
    import pyarrow.parquet as pq

    days = pd.date_range(ORIGIN, LAST_INPUT, freq="D")
    loc = pd.read_parquet(cyb / "location.parquet").set_index(["crop", "country", "adm_id"])
    rows, blocks = [], []
    for crop, cc in pairs:
        ids = units[(crop, cc)]
        met = pq.read_table(cyb / "meteo" / f"{crop}_{cc}.parquet", filters=[("adm_id", "in", ids)]).to_pandas()
        nd = pq.read_table(cyb / "ndvi" / f"{crop}_{cc}.parquet", filters=[("adm_id", "in", ids)]).to_pandas()
        met["date"], nd["date"] = pd.to_datetime(met["date"]), pd.to_datetime(nd["date"])
        mg, ng = dict(tuple(met.groupby("adm_id"))), dict(tuple(nd.groupby("adm_id")))
        for a in ids:
            if a not in mg or a not in ng or (crop, cc, a) not in loc.index:
                continue
            lat, lon = (float(v) for v in loc.loc[(crop, cc, a), ["latitude", "longitude"]])
            w = mg[a].set_index("date").reindex(days)[["tavg", "tmax", "tmin", "prec", "rad"]]
            w["rad"] = w["rad"] / 1e6
            w = w.interpolate(limit_direction="both")
            ag = agro(w, lat, crop)
            an = anomalies(pd.concat([ag, w[["rad"]]], axis=1))
            n = ng[a]
            v, o = ndvi_daily((n["date"] - ORIGIN).dt.days.to_numpy(), n["ndvi"].to_numpy(np.float32), len(days))
            f = pd.concat([pd.DataFrame({"ndvi": v, "ndvi_obs": o}, index=days), w, ag, an], axis=1)[FEATURES]
            blocks.append(f.to_numpy(np.float16))
            rows.append({"crop": crop, "country": cc, "adm_id": a, "lat": lat, "lon": lon})
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out / "values.npy", mode="w+", dtype=np.float16,
                                    shape=(len(blocks), len(days), len(FEATURES)))
    for i, b in enumerate(blocks):
        arr[i] = b
    arr.flush()
    pd.DataFrame(rows).to_parquet(out / "series.parquet", index=False)
    (out / "info.json").write_text(json.dumps({"features": FEATURES, "origin": str(ORIGIN.date()),
                                               "n_days": len(days), "tbase": TBASE, "theat": THEAT,
                                               "clim_years": CLIM_YEARS}, indent=1))


def region_scores(d: pd.DataFrame) -> pd.Series:
    """Scores of region predictions (columns year, obs, trend, pred) of one crop x country: R², skill = 1 - SSE /
    SSE of the trend, year r = r over the years of the mean deviation from the trend (observed vs predicted), year
    R² = median over the years of R² across the regions, nRMSE % (scripts/cybench/05_region_baselines.py, viz)."""
    o, p, t = d["obs"].to_numpy(), d["pred"].to_numpy(), d["trend"].to_numpy()
    ym = d.assign(ao=o - t, ap=p - t).groupby("year")[["ao", "ap"]].mean()
    yr = np.corrcoef(ym["ao"], ym["ap"])[0, 1] if len(ym) > 2 and ym["ap"].std() > 0 else np.nan
    year_r2 = d.groupby("year").apply(
        lambda g: 1 - ((g["obs"] - g["pred"]) ** 2).sum() / ((g["obs"] - g["obs"].mean()) ** 2).sum()
        if len(g) > 2 else np.nan).median()
    return pd.Series({"r2": 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum(),
                      "skill": 1 - ((o - p) ** 2).sum() / ((o - t) ** 2).sum(),
                      "year_r": yr, "year_r2": year_r2, "nrmse": 100 * np.sqrt(((o - p) ** 2).mean()) / o.mean(),
                      "n": len(d), "years": d["year"].nunique()})


def region_runs(d: Path) -> dict[str, pd.DataFrame]:
    """Prediction files of the world region runs (scripts/cybench/05_region_baselines.py) by run name, plus
    '<run>_6m' for every run with a seed repeat '<run>_s1': the mean prediction of the two 3-member ensembles, i.e. the
    6-member ensemble (same trend; one-member-set test files and partial files left out)."""
    runs = {f.stem: pd.read_parquet(f) for f in sorted(d.glob("*.parquet"))
            if "__folds" not in f.stem and ".partial" not in f.name}
    key = ["series", "year", "role", "fold"]
    for n in [n for n in runs if n + "_s1" in runs]:
        a, b = runs[n], runs[n + "_s1"]
        m = a.merge(b[key + ["pred"]], on=key, suffixes=("", "_s1"), validate="one_to_one")
        if len(m) == len(a) == len(b):
            runs[n + "_6m"] = m.assign(pred=(m["pred"] + m["pred_s1"]) / 2).drop(columns="pred_s1")
    return runs


def region_cv_tables(r: pd.DataFrame, min_regions: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Field-CV metrics (src/cv.py scores) on region predictions (columns crop, country, series, year, obs, pred):
    groups = crop x country over all years pooled (r2, rrmse, bias), cells = crop x country x year across the regions
    of that year; only cells with >= min_regions regions count, as CV_MIN_FIELDS for the fields."""
    from src import cv
    f = pd.DataFrame({"country": r["country"].to_numpy(), "crop": r["crop"].to_numpy(),
                      "year": r["year"].astype(str).to_numpy(), "field_year": r["series"].to_numpy(),
                      "target": r["obs"].to_numpy(), "pred": r["pred"].to_numpy()})
    return cv.scores(f, min_regions)
