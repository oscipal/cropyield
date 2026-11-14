"""CY-Bench inputs vs ours (plan .claude/plans/cybench.md, step 4): how close the regional CY-Bench predictors of a
field's admin unit come to the field's own inputs. Decides the shared input space of pretraining (plan C1). Trains
nothing.

    python -I scripts/cybench/04_inputs_vs_yieldsat.py     # -> docs/cybench_inputs.md, <work_dir>/cybench/inputs_compare.parquet

Field-years: Argentina, Brazil, Germany, every crop, with their CY-Bench unit (field_adm.parquet, step 2). Regional
series from the unit's file of the matching CY-Bench crop: corn and soybean -> maize, wheat and rapeseed -> wheat
(soybean and rapeseed have no CY-Bench crop; their region series stand on another crop's mask). CY-Bench inputs are
dated, so no year shift applies to them (the shift of step 2 concerns the yield labels only).

Time axis: our cube axis, day 0 = 1 January of the year before harvest (`jan1`), day d = date jan1 + d + 1
(src/season.py). Season window = sowing - 30 d .. harvest (field_dates.parquet), clipped to the cube days [210, 720).

NDVI (corn and wheat only, the crops whose mask the MODIS series uses):
    S2      field mean NDVI per Sentinel-2 scene (scene store <work_dir>/lstm/scenes, scenes with >= MIN_CLEAR clear
            pixels on the field), linearly interpolated to the MODIS dates inside the S2 coverage
    MODIS   CY-Bench `ndvi` of the unit (8-day)
    r (shape), offset (mean S2 - MODIS), amplitude ratio (S2 range / MODIS range in the window), peak-day difference
    (day of the S2 maximum scene - day of the MODIS maximum, days), and year anomaly agreement of the season peaks
    (farm-demeaned as in step 3).
Weather (every crop): CY-Bench AgERA5 `meteo` of the unit vs two field sources
    ERA5-Land  <work_dir>/lstm/daily/era5land.npy (scripts/LSTM/16_build_era5land_grid.py; t2m, tmax, tp, ssrd, vpd)
    YieldSAT   the field's raw daily ERA5 CSV (Temp_mean / max / min, Total_prec; Switzerland is not compared)
    per variable: bias (field - region), r of the daily values, r of 10-day means (precipitation: 10-day sums), ratio
    of the season sums (precipitation) and year anomaly agreement of the season mean / sum (farm-demeaned).
Calendar (corn and wheat): WorldCereal sos / eos of the unit vs the field's sowing / harvest date (days, circular).
Only differences, ratios and correlations are written, no field values.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import REPO_ROOT, country_dirs, load_paths  # noqa: E402

CY_CROP = {"corn": "maize", "soybean": "maize", "wheat": "wheat", "rapeseed": "wheat"}
NDVI_CROPS = ("corn", "wheat")
FIRST_DAY, LAST_DAY = 210, 720
PRE_SOW = 30
MIN_CLEAR = 0.5
MIN_POINTS = 6
B04, B08 = 3, 7


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def q(s: pd.Series, spec=".2f") -> str:
    s = s.dropna()
    return "–" if s.empty else f"{fmt(s.median(), spec)} ({fmt(s.quantile(.1), spec)}–{fmt(s.quantile(.9), spec)})"


def r_(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4 or a[ok].std() == 0 or b[ok].std() == 0:
        return np.nan
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def to_day(dates: pd.Series, jan1: pd.Timestamp) -> np.ndarray:
    return (pd.to_datetime(dates) - jan1).dt.days.to_numpy() - 1


def region_series(cyb: Path, prefix: str, crop: str, cc: str, ids: list[str], cols: list[str]) -> pd.DataFrame:
    t = pq.read_table(cyb / prefix / f"{crop}_{cc}.parquet", columns=["adm_id", "date", *cols],
                      filters=[("adm_id", "in", ids)])
    d = t.to_pandas()
    d["date"] = pd.to_datetime(d["date"])
    return d


# ------------------------------------------------------------------------------------------------ S2 field NDVI
def s2_ndvi(work: Path, fields: list[str]) -> dict[str, pd.DataFrame]:
    d = work / "lstm" / "scenes"
    info = json.loads((d / "info.json").read_text())
    values = np.memmap(d / "values.u16", dtype=np.uint16, mode="r", shape=tuple(info["shape"]))
    fy = pd.read_parquet(d / "fields.parquet").set_index("field")
    sc = pd.read_parquet(d / "scenes.parquet").sort_values(["field", "k"])
    sc = sc[sc["field"].isin(fields)]
    out = {}
    for f, s in sc.groupby("field"):
        r = fy.loc[f]
        n = int(r["n_scenes"])
        if n == 0:
            continue
        raw = np.asarray(values[int(r["offset"]):int(r["offset"]) + (int(r["stop"]) - int(r["start"])) * n])
        raw = raw.reshape(-1, n, 12)
        red, nir = raw[..., B04].astype(np.float32), raw[..., B08].astype(np.float32)
        ok = (raw[..., B04] != info["missing_value"]) & (raw[..., B08] != info["missing_value"]) & (nir + red > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(ok, (nir - red) / (nir + red), np.nan)
        out[f] = pd.DataFrame({"day": s["day"].to_numpy(), "clear": s["clear_share"].to_numpy(),
                               "ndvi": np.nanmean(v, axis=0)})
    return out


def ndvi_metrics(fa: pd.DataFrame, s2: dict, modis: pd.DataFrame) -> pd.DataFrame:
    rows = []
    mg = {k: g for k, g in modis.groupby("adm_id")}
    for r in fa.itertuples():
        if r.field not in s2 or r.adm_id not in mg:
            continue
        lo, hi = max(FIRST_DAY, r.sow_day - PRE_SOW), min(LAST_DAY - 1, r.harvest_day)
        s = s2[r.field]
        s = s[(s["clear"] >= MIN_CLEAR) & s["day"].between(lo, hi)].dropna()
        m = mg[r.adm_id].assign(day=lambda x: to_day(x["date"], r.jan1))
        m = m[m["day"].between(lo, hi)]
        if len(s) < MIN_POINTS or len(m) < MIN_POINTS:
            continue
        mm = m[m["day"].between(s["day"].min(), s["day"].max())]
        si = np.interp(mm["day"], s["day"], s["ndvi"])
        rows.append({"field": r.field, "n_s2": len(s), "n_modis": len(mm), "ndvi_r": r_(si, mm["ndvi"]),
                     "ndvi_offset": float(np.mean(si - mm["ndvi"])),
                     "ndvi_amp_ratio": float((s["ndvi"].max() - s["ndvi"].min()) / (m["ndvi"].max() - m["ndvi"].min())),
                     "peak_day_diff": int(s["day"].iloc[s["ndvi"].argmax()] - m["day"].iloc[m["ndvi"].argmax()]),
                     "s2_peak": float(s["ndvi"].max()), "modis_peak": float(m["ndvi"].max())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ weather
def weather_metrics(paths: dict, fa: pd.DataFrame, met: dict, e5: np.ndarray, e5info: dict) -> pd.DataFrame:
    e5f = {f: i for i, f in enumerate(e5info["fields"])}
    feat = e5info["features"]
    rows = []
    for r in fa.itertuples():
        g = met.get((r.cy_crop_in, r.cy_country))
        if g is None or r.adm_id not in g:
            continue
        a = g[r.adm_id].assign(day=lambda x: to_day(x["date"], r.jan1))
        lo, hi = max(FIRST_DAY, r.sow_day - PRE_SOW), min(LAST_DAY - 1, r.harvest_day)
        a = a[a["day"].between(lo, hi)].set_index("day")
        if len(a) < 30:
            continue
        a["rad_mj"] = a["rad"] / 1e6
        a["vpd_kpa"] = a["vpd"] / 10
        out = {"field": r.field, "days": len(a)}
        # ERA5-Land
        if r.field in e5f:
            e = pd.DataFrame(e5[e5f[r.field]], columns=feat, index=np.arange(FIRST_DAY, LAST_DAY)).reindex(a.index)
            for ours, theirs, name in (("t2m_c", "tavg", "tavg"), ("tmax_c", "tmax", "tmax"),
                                       ("ssrd_mj", "rad_mj", "rad"), ("vpd_kpa", "vpd_kpa", "vpd"), ("tp_mm", "prec", "prec")):
                x, y = e[ours], a[theirs]
                k10 = (x.index - lo) // 10
                agg = "sum" if name == "prec" else "mean"
                out[f"e5_{name}_bias"] = float((x - y).mean())
                out[f"e5_{name}_r"] = r_(x, y)
                out[f"e5_{name}_r10"] = r_(x.groupby(k10).agg(agg), y.groupby(k10).agg(agg))
                out[f"e5_{name}_ratio"] = float(x.sum() / y.sum()) if y.sum() > 0 else np.nan
                out[f"e5_{name}_season"], out[f"cy_{name}_season"] = float(x.agg(agg)), float(y.agg(agg))
        # YieldSAT CSV
        csv = next((country_dirs(paths, r.country)[1] / r.field / "weather").glob("*.csv"), None)
        if csv is not None:
            w = pd.read_csv(csv, parse_dates=["Date"])
            w = w.assign(day=to_day(w["Date"], r.jan1)).set_index("day").reindex(a.index)
            for col, theirs, name, f in (("Temp_mean", "tavg", "tavg", lambda v: v - 273.15),
                                         ("Temp_max", "tmax", "tmax", lambda v: v - 273.15),
                                         ("Temp_min", "tmin", "tmin", lambda v: v - 273.15),
                                         ("Total_prec", "prec", "prec", lambda v: v * 1000.0)):
                if col not in w:
                    continue
                x, y = f(w[col]), a[theirs]
                k10 = (x.index - lo) // 10
                agg = "sum" if name == "prec" else "mean"
                out[f"ys_{name}_bias"] = float((x - y).mean())
                out[f"ys_{name}_r"] = r_(x, y)
                out[f"ys_{name}_r10"] = r_(x.groupby(k10).agg(agg), y.groupby(k10).agg(agg))
                out[f"ys_{name}_ratio"] = float(x.sum() / y.sum()) if y.sum() > 0 else np.nan
        rows.append(out)
    return pd.DataFrame(rows)


def farm_r(d: pd.DataFrame, a: str, b: str) -> tuple[float, int]:
    """Year-anomaly agreement: r of a and b after removing each farm's mean (farms with >= 2 years)."""
    d = d.dropna(subset=[a, b])
    d = d[d.groupby("farm")["year"].transform("nunique") >= 2]
    if len(d) < 6:
        return np.nan, len(d)
    x = d[a] - d.groupby("farm")[a].transform("mean")
    y = d[b] - d.groupby("farm")[b].transform("mean")
    return r_(x, y), len(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_inputs.md"))
    args = ap.parse_args()
    paths = load_paths()
    work = paths["work_dir"]
    cyb = work / "cybench"
    fa = pd.read_parquet(cyb / "field_adm.parquet")
    fa = fa[fa["adm_id"].notna()].copy()
    dates = pd.read_parquet(work / "viz" / "field_dates.parquet")
    fa = fa.merge(dates[["field", "seeding_date", "harvesting_date", "seeding_date_type", "jan1", "sow_day",
                         "harvest_day"]], on="field")
    fa = fa.dropna(subset=["sow_day", "harvest_day"])
    fa["sow_day"], fa["harvest_day"] = fa["sow_day"].astype(int), fa["harvest_day"].astype(int)
    fa["cy_crop_in"] = fa["crop"].map(CY_CROP)
    fa["group"] = fa["country"] + " " + fa["crop"]

    print("NDVI", flush=True)
    nd = fa[fa["crop"].isin(NDVI_CROPS)]
    s2 = s2_ndvi(work, nd["field"].tolist())
    parts = []
    for (crop, cc), d in nd.groupby(["cy_crop_in", "cy_country"]):
        modis = region_series(cyb, "ndvi", crop, cc, d["adm_id"].unique().tolist(), ["ndvi"])
        parts.append(ndvi_metrics(d, s2, modis))
    ndm = pd.concat(parts, ignore_index=True)

    print("weather", flush=True)
    met = {}
    for (crop, cc), d in fa.groupby(["cy_crop_in", "cy_country"]):
        m = region_series(cyb, "meteo", crop, cc, d["adm_id"].unique().tolist(),
                          ["tmin", "tmax", "tavg", "prec", "rad", "vpd"])
        met[(crop, cc)] = {k: g.drop(columns="adm_id") for k, g in m.groupby("adm_id")}
    e5 = np.load(work / "lstm" / "daily" / "era5land.npy", mmap_mode="r")
    e5info = json.loads((work / "lstm" / "daily" / "era5land.json").read_text())
    wm = weather_metrics(paths, fa, met, e5, e5info)

    cal = pd.read_parquet(cyb / "crop_calendar.parquet").rename(columns={"crop": "cy_crop", "country": "cy_country"})
    cm = fa[fa["crop"].isin(NDVI_CROPS)].merge(cal, on=["cy_crop", "cy_country", "adm_id"])
    circ = lambda x: (x + 182) % 365 - 182  # noqa: E731
    cm["sow_diff"] = circ(cm["seeding_date"].dt.dayofyear - cm["sos"].round())
    cm["harvest_diff"] = circ(cm["harvesting_date"].dt.dayofyear - cm["eos"].round())

    allm = (fa[["field", "country", "crop", "year", "farm", "group", "adm_id", "seeding_date_type"]]
            .merge(ndm, on="field", how="left").merge(wm, on="field", how="left")
            .merge(cm[["field", "sow_diff", "harvest_diff"]], on="field", how="left"))
    allm.to_parquet(cyb / "inputs_compare.parquet", index=False)
    groups = sorted(fa["group"].unique())

    # -------------------------------------------------------------------------------------------- report
    L = ["# CY-Bench inputs vs our inputs", "",
         f"Generated {date.today()} by `scripts/cybench/04_inputs_vs_yieldsat.py` (plan `.claude/plans/cybench.md`, "
         "step 4). Field-years of Argentina, Brazil and Germany against the CY-Bench predictors of their admin unit "
         "(`docs/cybench_overlap.md`); corn and soybean use the unit's maize file, wheat and rapeseed its wheat file. "
         f"Window: sowing − {PRE_SOW} d to harvest, on our cube axis. Values: median (p10–p90) over the field-years. "
         "*Year r*: agreement of the year anomalies (season value minus the farm's mean over its years, farms with "
         "≥ 2 years; pooled r over the farm-years, n in brackets). Per field-year table in "
         "`<work_dir>/cybench/inputs_compare.parquet`. Only differences, ratios and correlations.", ""]

    L += ["## A. NDVI: Sentinel-2 field mean vs MODIS of the region", "",
          f"S2 = mean NDVI of the field per scene (scenes with ≥ {MIN_CLEAR:.0%} clear pixels), interpolated to the "
          "MODIS dates; MODIS = CY-Bench `ndvi` of the unit (8-day composite over the WorldCereal crop mask). "
          f"Field-years with ≥ {MIN_POINTS} S2 scenes and MODIS dates in the window. *r* = shape agreement inside the "
          "season; *offset* = mean S2 − MODIS; *amplitude* = S2 range / MODIS range; *peak days* = day of the S2 "
          "maximum − day of the MODIS maximum (> 0: field peaks later); *peak year r* = year anomalies of the two "
          "season peaks.", "",
          "| group | field-years | S2 scenes | r | offset | amplitude ratio | peak days | peak year r (n) |",
          "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        d = allm[(allm["group"] == g) & allm["ndvi_r"].notna()]
        if d.empty:
            continue
        pr, pn = farm_r(d, "s2_peak", "modis_peak")
        L.append(f"| {g} | {len(d)} | {q(d['n_s2'], '.0f')} | {q(d['ndvi_r'])} | {q(d['ndvi_offset'])} | "
                 f"{q(d['ndvi_amp_ratio'])} | {q(d['peak_day_diff'], '.0f')} | {fmt(pr)} ({pn}) |")
    L.append("")

    L += ["## B. Weather: field vs AgERA5 of the region", "",
          "Field weather from two sources: ERA5-Land of the field's cell (0.1°, what our models can read, "
          "`lstm/daily/era5land.npy`) and the ERA5 CSV delivered with YieldSAT. Region = CY-Bench `meteo` (AgERA5, "
          "0.1°, averaged over the unit's crop mask; rad J m⁻² → MJ m⁻², vpd hPa → kPa). *bias* = field − region "
          "(°C, MJ m⁻² d⁻¹, kPa); *r day* / *r 10 d*: daily values / 10-day means (precipitation: sums); "
          "*ratio* = season sum field / region; *year r* = year anomalies of the season mean (sum for "
          "precipitation), ERA5-Land vs AgERA5.", ""]
    for src, label, names in (("e5", "ERA5-Land of the field", ("tavg", "tmax", "prec", "rad", "vpd")),
                              ("ys", "YieldSAT ERA5 CSV of the field", ("tavg", "tmax", "tmin", "prec"))):
        L += [f"### {label} vs AgERA5", "", "| group | variable | field-years | bias | r day | r 10 d | ratio | "
              + ("year r (n) |" if src == "e5" else ""), "|---|---|---|---|---|---|---|" + ("---|" if src == "e5" else "")]
        for g in groups:
            d = allm[allm["group"] == g]
            for v in names:
                c = f"{src}_{v}_r"
                if c not in d or d[c].notna().sum() == 0:
                    continue
                dv = d[d[c].notna()]
                row = (f"| {g} | {v} | {len(dv)} | {q(dv[f'{src}_{v}_bias'])} | {q(dv[c])} | {q(dv[f'{src}_{v}_r10'])} | "
                       + (q(dv[f"{src}_{v}_ratio"]) if v == "prec" else "–") + " |")
                if src == "e5":
                    yr, yn = farm_r(dv, f"e5_{v}_season", f"cy_{v}_season")
                    row += f" {fmt(yr)} ({yn}) |"
                L.append(row)
        L.append("")

    L += ["## C. Crop calendar: WorldCereal vs the farmers' dates", "",
          "Field sowing / harvest date minus the unit's WorldCereal sos / eos (days, circular; > 0: field later). "
          "`seeding_date_type` from the raw metadata (provided by the farmer or estimated).", "",
          "| group | sowing date type | field-years | sowing − sos | harvest − eos |", "|---|---|---|---|---|"]
    for (g, t), d in allm.dropna(subset=["sow_diff"]).groupby(["group", "seeding_date_type"]):
        L.append(f"| {g} | {t} | {len(d)} | {q(d['sow_diff'], '.0f')} | {q(d['harvest_diff'], '.0f')} |")
    bc = allm[(allm["group"] == "Brazil corn")].merge(dates[["field", "seeding_date"]], on="field")
    if len(bc):
        first = bc["seeding_date"].dt.month.isin([8, 9, 10, 11, 12])
        L += ["", "Brazil corn by season (sowing Aug–Dec = first crop, Jan–Jul = second crop / safrinha): "
              + "; ".join(f"{name}: {int(m.sum())} field-years, sowing − sos {q(bc.loc[m, 'sow_diff'], '.0f')}, "
                          f"harvest − eos {q(bc.loc[m, 'harvest_diff'], '.0f')}"
                          for name, m in (("first crop", first), ("second crop", ~first))) + "."]
    L.append("")

    out_md = Path(args.out)
    out_md.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
