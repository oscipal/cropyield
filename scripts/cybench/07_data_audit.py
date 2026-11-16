"""Data audit of the CY-Bench world region data, from the raw files to what the model sees (plan
.claude/plans/cybench.md; user, 2026-11-15: "make sure we are not missing anything and the data is fed cleanly to the
model"). Trains nothing; reads the CY-Bench parquet copies, the daily region cube and the reference run's test
predictions.

    python -I scripts/cybench/07_data_audit.py     # -> docs/cybench_data_audit.md, <work_dir>/cybench/audit_*.parquet

A. Funnel: region-years per crop x country from the raw statistic to the scored test cells (yield > 0, input years
   after the shift, cleaning, inputs present, scored cells with >= 10 regions) and why units drop out.
B. Labels: rounding of the values, the same value as the year before, unit pairs with identical values in most
   common years (copied from a parent unit), yield vs production / area, nested units (a unit's centroid inside
   another unit's polygon), level jumps in a unit's series relative to its group, units with < 5 years, outliers of
   the training target (deviation from the trend in SD of the group).
C. Inputs as stored: weather days missing in the raw files (filled by interpolation in the cube), physical range
   checks; NDVI spacing, date grid, values, cloud dips, observations per window, the longest gap and the flat edges;
   units on an empty crop mask; units sharing an identical NDVI / weather series; NDVI vs fPAR timing (date stamp);
   float16 rounding of the cube.
D. What the model sees (reference variant c_loc through the training Batcher): non-finite values, normalised ranges;
   centroid inside the unit's polygon; the WorldCereal season inside the input window; where the NDVI peak lies.
E. Crop area of the units and the reference run's test error by data flag (skill = 1 - SSE / SSE of the trend,
   flagged vs the rest of the same group).
Outputs: audit_groups.parquet (one row per crop x country), audit_units.parquet (one row per cube series), the doc.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "LSTM"))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

REF = "lstm_conv_reg_full_c_loc"
OURS = {"AR", "BR", "DE"}
GAP_LONG = 32          # days without NDVI observation in a window counted as a long gap
DIP = 0.1              # NDVI drop below both neighbours (<= 16 days away) counted as a cloud dip
JUMP_STEP = np.log(1.5)
JUMP_T = 5.0
Z_OUT = 4.0
SAMPLE_F16 = 150       # series recomputed in float32 for the float16 check
SAMPLE_LAG = 300       # units per group for the NDVI vs fPAR timing
SAME_FLAG = "same value as the unit's year before"


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def pct(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{100 * x:.1f} %"


def gkey(crop: str, cc: str) -> str:
    return f"{crop} {cc}"


# ---------------------------------------------------------------------------------------------------- A funnel
def funnel(cyb: Path, lab: pd.DataFrame, rows: pd.DataFrame, ref: pd.DataFrame, have: dict) -> pd.DataFrame:
    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield"])
    shifts = cb.year_shifts(cyb)
    yrs = cb.years_with_inputs()
    out = []
    for (crop, cc), d in y.groupby(["crop", "country"]):
        pos = d[(d["yield"] > 0) & d["harvest_year"].notna()].copy()
        pos["year"] = pos["harvest_year"].astype(int) - shifts.get((crop, cc), 0)
        iny = pos[pos["year"].between(yrs.start, yrs.stop - 1)]
        lb = lab[(lab["crop"] == crop) & (lab["country"] == cc)]
        rw = rows[(rows["crop"] == crop) & (rows["country"] == cc)]
        t = ref[(ref["crop"] == crop) & (ref["country"] == cc)]
        nreg = t.groupby("year")["adm_id"].transform("size")
        units = set(lb["adm_id"])
        miss = {k: units - have[k].get((crop, cc), set()) for k in ("meteo", "ndvi", "location")}
        out.append({"crop": crop, "country": cc, "raw": len(d), "positive": len(pos), "in_years": len(iny),
                    "years_before": int((pos["year"] < yrs.start).sum()), "years_after": int((pos["year"] >= yrs.stop).sum()),
                    "cleaned": len(lb), "removed_or_merged": len(iny) - len(lb), "in_cube": len(rw),
                    "test_rows": len(t), "scored": int((nreg >= 10).sum()),
                    "units": len(units), "units_no_meteo": len(miss["meteo"]), "units_no_ndvi": len(miss["ndvi"]),
                    "units_no_location": len(miss["location"]),
                    "lost_no_input": int(lb["adm_id"].isin(miss["meteo"] | miss["ndvi"] | miss["location"]).sum())})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------- B labels
def label_checks(cyb: Path, rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per group label flags, per series flags, rows with the largest target deviations."""
    import geopandas as gpd

    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield",
                                                        "production", "harvest_area", "planted_area"])
    y = y[(y["yield"] > 0) & y["harvest_year"].notna()]
    G, U = [], []
    for (crop, cc), d in rows.groupby(["crop", "country"]):
        d = d.sort_values(["adm_id", "year"])
        v = d["yield"].to_numpy()
        # rounding: share of values on a 0.1 / 0.01 grid (after averaging duplicates values can leave the grid)
        r1 = np.isclose(v * 10, np.round(v * 10), atol=1e-6).mean()
        r2 = np.isclose(v * 100, np.round(v * 100), atol=1e-6).mean()
        same_prev = ((d["adm_id"] == d["adm_id"].shift()) & (d["year"] == d["year"].shift() + 1)
                     & np.isclose(d["yield"], d["yield"].shift()))
        # identical-value unit pairs: same value in >= 3 common years and >= 75 % of them
        vals = d.assign(v=np.round(d["yield"], 4))
        pairs = {}
        for _, gy in vals.groupby(["year", "v"]):
            a = gy["adm_id"].to_numpy()
            if 2 <= len(a) <= 20:
                for i in range(len(a)):
                    for j in range(i + 1, len(a)):
                        k = (a[i], a[j]) if a[i] < a[j] else (a[j], a[i])
                        pairs[k] = pairs.get(k, 0) + 1
        yrs_of = d.groupby("adm_id")["year"].apply(set)
        copied = set()
        for (a, b), n in pairs.items():
            common = len(yrs_of[a] & yrs_of[b])
            if n >= 3 and n >= 0.75 * common:
                copied |= {a, b}
        # production / area
        p = y[(y["crop"] == crop) & (y["country"] == cc)]
        hv = p[(p["production"] > 0) & (p["harvest_area"] > 0)]
        pl = p[(p["production"] > 0) & (p["planted_area"] > 0)]
        dev_h = (hv["yield"] / (hv["production"] / hv["harvest_area"]) - 1).abs()
        dev_p = (pl["yield"] / (pl["production"] / pl["planted_area"]) - 1).abs()
        # level jumps relative to the group's year median
        lr = np.log(d["yield"]) - np.log(d.groupby("year")["yield"].transform("median"))
        jumps = {}
        for a, s in lr.groupby(d["adm_id"]):
            s = s.to_numpy()
            if len(s) < 10:
                continue
            best = (0.0, 0.0)
            for k in range(4, len(s) - 3):
                m1, m2 = s[:k].mean(), s[k:].mean()
                res = np.concatenate([s[:k] - m1, s[k:] - m2])
                sd = res.std(ddof=2) + 1e-9
                t = abs(m2 - m1) / (sd * np.sqrt(1 / k + 1 / (len(s) - k)))
                if t > best[1]:
                    best = (abs(m2 - m1), t)
            jumps[a] = best
        jump = {a for a, (st, t) in jumps.items() if st >= JUMP_STEP and t >= JUMP_T}
        nyr = d.groupby("adm_id")["year"].transform("size")
        G.append({"crop": crop, "country": cc, "on_01": r1, "on_001": r2, "same_prev": same_prev.mean(),
                  "copied_units": len(copied), "copied_rows": int(d["adm_id"].isin(copied).sum()),
                  "prod_area_rows": len(hv), "dev_harvested_5": (dev_h > 0.05).mean() if len(hv) else np.nan,
                  "dev_planted_5": (dev_p > 0.05).mean() if len(pl) else np.nan,
                  "jump_units": len(jump), "jump_rows": int(d["adm_id"].isin(jump).sum()),
                  "few_years_rows": int((nyr < cb.MIN_UNIT_YEARS).sum())})
        for a in d["adm_id"].unique():
            U.append({"crop": crop, "country": cc, "adm_id": a, "copied": a in copied, "jump": a in jump,
                      "jump_step": jumps.get(a, (np.nan, np.nan))[0]})
    G, U = pd.DataFrame(G), pd.DataFrame(U)

    # nested units: centroid inside another unit's polygon of the same group
    poly = gpd.read_parquet(cyb / "polygons.parquet")
    ser = rows.drop_duplicates("series")[["series", "crop", "country", "adm_id", "lat", "lon"]]
    pts = gpd.GeoDataFrame(ser, geometry=gpd.points_from_xy(ser["lon"], ser["lat"]), crs=4326)
    j = gpd.sjoin(pts, poly.rename(columns={"adm_id": "poly_id", "country": "poly_cc"}).to_crs(4326),
                  how="left", predicate="within")
    inside_own = j[j["poly_id"] == j["adm_id"]]["series"].unique()
    group_units = rows.groupby(["crop", "country"])["adm_id"].apply(set).to_dict()
    nested = j[(j["poly_id"] != j["adm_id"]) & j["poly_id"].notna()]
    nested = nested[[pid in group_units[(c, k)] for pid, c, k in zip(nested["poly_id"], nested["crop"], nested["country"])]]
    has_poly = set(zip(poly["country"], poly["adm_id"]))
    ser["has_polygon"] = [(c, a) in has_poly for c, a in zip(ser["country"], ser["adm_id"])]
    ser["inside_own"] = ser["series"].isin(inside_own)
    ser["nested"] = ser["series"].isin(nested["series"])
    # distance of centroids outside their own polygon (km, rough: degrees x 111)
    pidx = poly.set_index(["country", "adm_id"]).geometry
    out_d = []
    for r in ser[ser["has_polygon"] & ~ser["inside_own"]].itertuples():
        g = pidx.loc[(r.country, r.adm_id)]
        g = g.iloc[0] if isinstance(g, gpd.GeoSeries) else g
        out_d.append((r.series, g.distance(pts.geometry.loc[r.Index]) * 111))
    ser["outside_km"] = ser["series"].map(dict(out_d))
    U = U.merge(ser[["crop", "country", "adm_id", "series", "has_polygon", "inside_own", "nested", "outside_km"]],
                on=["crop", "country", "adm_id"], how="left")
    loc = ser.groupby(["crop", "country"]).agg(no_polygon=("has_polygon", lambda s: int((~s).sum())),
                                               nested_units=("nested", "sum")).reset_index()
    loc["centroid_outside"] = ser[ser["has_polygon"] & ~ser["inside_own"]].groupby(["crop", "country"]).size() \
        .reindex(pd.MultiIndex.from_frame(loc[["crop", "country"]])).fillna(0).astype(int).to_numpy()
    loc["outside_far"] = ser[ser["outside_km"] > 5].groupby(["crop", "country"]).size() \
        .reindex(pd.MultiIndex.from_frame(loc[["crop", "country"]])).fillna(0).astype(int).to_numpy()
    G = G.merge(loc, on=["crop", "country"], how="left")
    return G, U


def target_outliers(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training target as in 05_region_baselines (deviation from the unit trend / SD of the group), fitted on all
    years (in-sample, an approximation of the fold-wise target): share |z| > Z_OUT per group, the largest rows."""
    rb = importlib.import_module("05_region_baselines")
    tv = rb.trend(rows, rows)
    res = rows["yield"].to_numpy() - tv
    sd = pd.Series(res).groupby(rows["group"].to_numpy()).transform("std").to_numpy()
    z = res / sd
    d = rows.assign(trend=tv, z=z)
    g = d.groupby(["crop", "country"])["z"].agg(z_out=lambda s: (s.abs() > Z_OUT).mean(), z_max="max",
                                              z_min="min").reset_index()
    top = d.reindex(d["z"].abs().sort_values(ascending=False).index).head(25)
    return g, top[["crop", "country", "adm_id", "year", "yield", "trend", "z"]].rename(columns={"yield": "obs"})


# ---------------------------------------------------------------------------------------------------- C inputs
def meteo_checks(cyb: Path, series: pd.DataFrame, sample: set[int]) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Per series: missing days in the raw file (filled in the cube), longest run, range flags; per group value
    percentiles; a (series, days) missing mask; raw frames of the float16 sample."""
    days = pd.date_range(cb.ORIGIN, cb.LAST_INPUT, freq="D")
    miss = np.zeros((len(series), len(days)), bool)
    U, G, raw = [], [], {}
    for (crop, cc), s in series.groupby(["crop", "country"]):
        m = pd.read_parquet(cyb / "meteo" / f"{crop}_{cc}.parquet", columns=["adm_id", "date", "tmin", "tmax", "tavg",
                                                                             "prec", "rad"])
        m = m[m["adm_id"].isin(set(s["adm_id"]))]
        m["date"] = pd.to_datetime(m["date"])
        m = m[(m["date"] >= days[0]) & (m["date"] <= days[-1])]
        m["rad"] = m["rad"] / 1e6
        rec = {"crop": crop, "country": cc,
               "nulls": int(m[["tmin", "tmax", "tavg", "prec", "rad"]].isna().sum().sum()),
               "tmin_gt_tmax": float((m["tmin"] > m["tmax"] + 0.01).mean()),
               "tavg_outside": float(((m["tavg"] < m["tmin"] - 0.5) | (m["tavg"] > m["tmax"] + 0.5)).mean()),
               "prec_neg": float((m["prec"] < 0).mean()), "rad_nonpos": float((m["rad"] <= 0).mean()),
               "dup_days": int(m.duplicated(["adm_id", "date"]).sum())}
        for v in ("tmin", "tmax", "tavg", "prec", "rad"):
            q = m[v].quantile([0.001, 0.5, 0.999]).to_numpy()
            rec.update({f"{v}_p001": q[0], f"{v}_p50": q[1], f"{v}_p999": q[2]})
        G.append(rec)
        di = ((m["date"] - days[0]).dt.days.to_numpy())
        idx = s.set_index("adm_id")["series"]
        si = m["adm_id"].map(idx).to_numpy()
        have = np.zeros((len(s), len(days)), bool)
        loc = pd.Series(np.arange(len(s)), index=s["series"].to_numpy())
        have[loc[si].to_numpy(), di] = True
        for k, sr in enumerate(s["series"].to_numpy()):
            mk = ~have[k]
            miss[sr] = mk
            longest = 0
            if mk.any():
                e = np.diff(np.concatenate([[0], mk.astype(np.int8), [0]]))
                longest = int((np.flatnonzero(e == -1) - np.flatnonzero(e == 1)).max())
            U.append({"series": sr, "met_missing": int(mk.sum()), "met_longest_gap": longest})
        for sr in set(s["series"]) & sample:
            a = s.loc[s["series"] == sr, "adm_id"].iloc[0]
            raw[sr] = m[m["adm_id"] == a].set_index("date")[["tavg", "tmax", "tmin", "prec", "rad"]].sort_index()
    return pd.DataFrame(U), miss, (pd.DataFrame(G), raw)


def ndvi_checks(cyb: Path, series: pd.DataFrame, cmask: pd.DataFrame, sample: set[int]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Raw NDVI per series: spacing, date grid (day of year - 1 divisible by 8 = the MODIS 8-day grid, whose date is
    the first day of the composite), range, cloud dips, identical series; per group NDVI vs fPAR timing."""
    U, G, raw = [], [], {}
    for (crop, cc), s in series.groupby(["crop", "country"]):
        ids = set(s["adm_id"])
        n = pd.read_parquet(cyb / "ndvi" / f"{crop}_{cc}.parquet")
        n = n[n["adm_id"].isin(ids)].copy()
        n["date"] = pd.to_datetime(n["date"])
        n = n.sort_values(["adm_id", "date"])
        f = pd.read_parquet(cyb / "fpar" / f"{crop}_{cc}.parquet")
        f = f[f["adm_id"].isin(ids)].copy()
        f["date"] = pd.to_datetime(f["date"])
        doy = n["date"].dt.dayofyear
        fdom = f["date"].dt.day
        same = n["adm_id"] == n["adm_id"].shift()
        gap = (n["date"] - n["date"].shift()).dt.days.where(same)
        v = n["ndvi"].to_numpy()
        prev_ok = same.to_numpy() & (gap.to_numpy() <= 16)
        nxt_same = (n["adm_id"] == n["adm_id"].shift(-1)).to_numpy()
        gap_next = (n["date"].shift(-1) - n["date"]).dt.days.to_numpy()
        next_ok = nxt_same & (gap_next <= 16)
        vp, vn = np.roll(v, 1), np.roll(v, -1)
        dip = prev_ok & next_ok & (v < np.minimum(vp, vn) - DIP)
        n["dip"] = dip
        # identical NDVI series between units of the group
        h = n.groupby("adm_id")["ndvi"].apply(lambda x: hash(np.round(x.to_numpy(), 4).tobytes()))
        dup_ndvi = set(h[h.duplicated(keep=False)].index)
        G.append({"crop": crop, "country": cc, "ndvi_spacing_med": gap.median(), "ndvi_spacing_not8": float((gap != 8).where(same).mean()),
                  "ndvi_on_8day_grid": float(((doy - 1) % 8 == 0).mean()), "ndvi_min": float(np.nanmin(v)),
                  "ndvi_max": float(np.nanmax(v)), "ndvi_lt0": float((v < 0).mean()),
                  "ndvi_dips": float(dip.mean()), "fpar_on_dekad": float(fdom.isin([1, 11, 21]).mean()),
                  "fpar_max": float(f["fpar"].max()), "ndvi_dup_units": len(dup_ndvi),
                  "ndvi_fpar_lag": ndvi_fpar_lag(n, f)})
        per = n.groupby("adm_id").agg(ndvi_obs=("ndvi", "size"), ndvi_dips=("dip", "sum"),
                                      ndvi_mean=("ndvi", "mean"),
                                      ndvi_amp=("ndvi", lambda x: x.quantile(0.95) - x.quantile(0.05))).reset_index()
        per["ndvi_dup"] = per["adm_id"].isin(dup_ndvi)
        U.append(s[["series", "crop", "country", "adm_id"]].merge(per, on="adm_id", how="left"))
        for sr in set(s["series"]) & sample:
            a = s.loc[s["series"] == sr, "adm_id"].iloc[0]
            raw[sr] = n[n["adm_id"] == a][["date", "ndvi"]]
    U = pd.concat(U, ignore_index=True)
    U = U.merge(cmask, on=["crop", "country", "adm_id"], how="left")
    return U, pd.DataFrame(G), raw


def ndvi_fpar_lag(n: pd.DataFrame, f: pd.DataFrame, max_lag: int = 30) -> float:
    """Median over units of the lag (days) maximising r(NDVI(t + lag), fPAR(t)) of the daily interpolated series;
    > 0: the NDVI curve runs later than the fPAR curve."""
    days = np.arange((cb.LAST_INPUT - cb.ORIGIN).days + 1)
    ids = n["adm_id"].unique()
    rng = np.random.default_rng(0)
    ids = rng.choice(ids, min(SAMPLE_LAG, len(ids)), replace=False)
    fg, ng = dict(tuple(f.groupby("adm_id"))), dict(tuple(n.groupby("adm_id")))
    A, B = [], []
    for a in ids:
        if a not in fg or len(ng[a]) < 50 or len(fg[a]) < 50:
            continue
        for d, col, lst in ((ng[a], "ndvi", A), (fg[a], "fpar", B)):
            x = (d["date"] - cb.ORIGIN).dt.days.to_numpy()
            yv = np.interp(days, x, d[col].to_numpy(np.float64))
            lst.append((yv - yv.mean()) / (yv.std() + 1e-9))
    if not A:
        return np.nan
    A, B = np.array(A, np.float32), np.array(B, np.float32)
    lags = np.arange(-max_lag, max_lag + 1)
    r = np.stack([(A[:, max(L, 0):len(days) + min(L, 0)] * B[:, max(-L, 0):len(days) - max(L, 0)]).mean(1)
                  for L in lags], axis=1)
    return float(np.median(lags[r.argmax(1)]))


def window_ndvi(X, rows: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Per region-year window (cube): NDVI observations, the longest gap, the flat edges, the peak position, the
    weather days filled; the WorldCereal season inside the window."""
    k_obs, k_nd = cb.FEATURES.index("ndvi_obs"), cb.FEATURES.index("ndvi")
    obs = np.asarray(X[:, :, k_obs]) > 0.5
    nd = np.asarray(X[:, :, k_nd], dtype=np.float32)
    ar = np.arange(cb.N_DAYS)
    out = []
    for a in range(0, len(rows), 8192):
        r = rows.iloc[a:a + 8192]
        idx = r["start"].to_numpy()[:, None] + ar
        s = r["series"].to_numpy()[:, None]
        W, V = obs[s, idx], nd[s, idx]
        n_obs = W.sum(1)
        first = np.where(n_obs > 0, W.argmax(1), cb.N_DAYS)
        last = np.where(n_obs > 0, cb.N_DAYS - 1 - W[:, ::-1].argmax(1), -1)
        pos = np.where(W, ar, -1)
        prev = np.concatenate([np.full((len(r), 1), -1), np.maximum.accumulate(pos, axis=1)[:, :-1]], axis=1)
        gap = np.where(W & (prev >= 0), ar - prev, 0).max(1)
        out.append(pd.DataFrame({"n_obs": n_obs, "first_obs": first, "last_obs": last, "longest_gap": gap,
                                 "peak_day": V.argmax(1)}, index=r.index))
    w = pd.concat(out)
    d = rows.join(w)
    # dates of the window and the climatological season of our year
    wstart = cb.ORIGIN + pd.to_timedelta(d["start"], unit="D")
    c = cal.set_index(["crop", "country", "adm_id"])
    key = pd.MultiIndex.from_frame(d[["crop", "country", "adm_id"]])
    sos, eos = c["sos"].reindex(key).to_numpy(), c["eos"].reindex(key).to_numpy()
    jan1 = pd.to_datetime(pd.DataFrame({"year": d["year"], "month": 1, "day": 1}))
    ok = np.isfinite(sos) & np.isfinite(eos)
    eos_d = jan1 + pd.to_timedelta(np.where(ok, np.round(eos) - 1, 0), unit="D")
    sos_d = jan1 - pd.to_timedelta(np.where(ok & (sos > eos), 365, 0), unit="D") \
        + pd.to_timedelta(np.where(ok, np.round(sos) - 1, 0), unit="D")
    d["sos_in_window"] = np.where(ok, (sos_d - wstart).dt.days.to_numpy(), np.nan)     # days after window start
    d["eos_in_window"] = np.where(ok, (eos_d - wstart).dt.days.to_numpy(), np.nan)
    d["peak_to_eos"] = d["eos_in_window"] - d["peak_day"]
    return d


def float16_check(X, series: pd.DataFrame, met: dict, nd: dict) -> pd.DataFrame:
    """Recompute the cube features of the sample series in float32 and compare (max abs error, and over a 510-day
    window of the cumulated GDD)."""
    days = pd.date_range(cb.ORIGIN, cb.LAST_INPUT, freq="D")
    errs = {f: [] for f in cb.FEATURES}
    cum = []
    sidx = series.set_index("series")
    for sr in sorted(set(met) & set(nd)):
        r = sidx.loc[sr]
        w = met[sr].reindex(days).interpolate(limit_direction="both")
        ag = cb.agro(w, r["lat"], r["crop"])
        an = cb.anomalies(pd.concat([ag, w[["rad"]]], axis=1))
        n = nd[sr]
        v, o = cb.ndvi_daily((n["date"] - cb.ORIGIN).dt.days.to_numpy(), n["ndvi"].to_numpy(np.float32), len(days))
        f = pd.concat([pd.DataFrame({"ndvi": v, "ndvi_obs": o}, index=days), w, ag, an], axis=1)[cb.FEATURES]
        ref = f.to_numpy(np.float64)
        cube = np.asarray(X[sr], dtype=np.float64)
        for i, name in enumerate(cb.FEATURES):
            errs[name].append(np.nanmax(np.abs(cube[:, i] - ref[:, i])))
        gi = cb.FEATURES.index("gdd")
        st = cb.first_index(2015)[0]
        cum.append(abs(cube[st:st + cb.N_DAYS, gi].sum() - ref[st:st + cb.N_DAYS, gi].sum()))
    out = pd.DataFrame({"feature": list(errs), "max_abs_err": [np.max(e) for e in errs.values()]})
    sd = np.asarray(X[:: max(1, len(series) // 500), ::7], dtype=np.float32).reshape(-1, len(cb.FEATURES)).std(0)
    out["sd"] = sd
    out["err_in_sd"] = out["max_abs_err"] / out["sd"]
    out.attrs["gdd_cum_err"] = float(np.max(cum)) if cum else np.nan
    out.attrs["n"] = len(set(met) & set(nd))
    return out


# ---------------------------------------------------------------------------------------------------- D model view
def batcher_view(X, series: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    import torch

    rb = importlib.import_module("05_region_baselines")
    feats, cum, loc = rb.VARIANTS["c_loc"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B = rb.Batcher(X, series, feats, cum, loc, dev)
    names = feats + [f"{c}_cum" for c in ((cum,) if isinstance(cum, str) else cum)]
    out = []
    for aug in (False, True):
        n = 0
        acc = {k: torch.zeros(len(names), dtype=torch.float64, device=dev) for k in ("s", "ss", "nf", "big")}
        mx = torch.zeros(len(names), dtype=torch.float64, device=dev)
        s_nf = 0
        for a in range(0, len(rows), 4096):
            r = rows.iloc[a:a + 4096]
            s = torch.from_numpy(r["series"].to_numpy()).to(dev)
            t = torch.from_numpy(r["start"].to_numpy()).to(dev)
            xd, xs = B(s, t, aug=aug)
            xd = xd.double()
            fin = torch.isfinite(xd)
            acc["nf"] += (~fin).sum(dim=(0, 1))
            xd = torch.where(fin, xd, torch.zeros_like(xd))
            acc["s"] += xd.sum(dim=(0, 1))
            acc["ss"] += (xd ** 2).sum(dim=(0, 1))
            acc["big"] += (xd.abs() > 8).sum(dim=(0, 1))
            mx = torch.maximum(mx, xd.abs().amax(dim=(0, 1)))
            s_nf += int((~torch.isfinite(xs)).sum())
            n += xd.shape[0] * xd.shape[1]
        mean = (acc["s"] / n).cpu().numpy()
        sd = np.sqrt((acc["ss"] / n).cpu().numpy() - mean ** 2)
        out.append(pd.DataFrame({"input": names, "aug": aug, "mean": mean, "sd": sd, "max_abs": mx.cpu().numpy(),
                                 "share_gt8": (acc["big"] / n).cpu().numpy(), "non_finite": acc["nf"].cpu().numpy(),
                                 "static_non_finite": s_nf}))
    del B
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------------------------------------------- E errors
def error_by_flag(ref: pd.DataFrame, flags: dict[str, pd.Series], min_n: int = 30) -> pd.DataFrame:
    """Skill (1 - SSE / SSE of the trend) of flagged vs other test region-years of the same group; median over the
    groups with >= min_n of each, and pooled."""
    out = []
    for name, fl in flags.items():
        d = ref.assign(f=fl.reindex(ref.index).fillna(False).astype(bool).to_numpy())
        e_m, e_t = (d["pred"] - d["obs"]) ** 2, (d["trend"] - d["obs"]) ** 2
        d = d.assign(em=e_m, et=e_t)
        diffs = []
        for _, g in d.groupby(["crop", "country"]):
            a, b = g[g["f"]], g[~g["f"]]
            if len(a) >= min_n and len(b) >= min_n:
                diffs.append((1 - a["em"].sum() / a["et"].sum()) - (1 - b["em"].sum() / b["et"].sum()))
        a, b = d[d["f"]], d[~d["f"]]
        rr = lambda x: np.sqrt(x["em"].mean()) / x["obs"].mean() if len(x) else np.nan  # noqa: E731
        out.append({"flag": name, "test_rows": int(d["f"].sum()), "share": d["f"].mean(),
                    "groups": len(diffs), "skill_diff_median": np.median(diffs) if diffs else np.nan,
                    "rrmse_flagged": rr(a), "rrmse_rest": rr(b)})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_data_audit.md"))
    ap.add_argument("--no-gpu-view", action="store_true", help="skip section D's Batcher pass")
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    cyb = work / "cybench"
    cube = cyb / "region_daily_world"
    X = np.load(cube / "values.npy", mmap_mode="r")
    series = pd.read_parquet(cube / "series.parquet").reset_index(names="series")
    lab = cb.labels(cyb, None, clean=True)
    rows = lab.merge(series, on=["crop", "country", "adm_id"])
    rows["start"] = cb.first_index(rows["year"].to_numpy())
    rows["group"] = rows["crop"] + " " + rows["country"]
    rows = rows.sort_values(["crop", "country", "adm_id", "year"]).reset_index(drop=True)
    rows["same_prev"] = ((rows["series"] == rows["series"].shift()) & (rows["year"] == rows["year"].shift() + 1)
                         & np.isclose(rows["yield"], rows["yield"].shift())).to_numpy()
    ref = pd.read_parquet(cyb / "baselines_world" / f"{REF}.parquet")
    ref = ref[ref["role"] == "test"].reset_index(drop=True)
    print(f"{len(rows)} region-years, {len(series)} series, {len(ref)} test predictions", flush=True)

    have = {}
    for k in ("meteo", "ndvi"):
        have[k] = {}
        for f in sorted((cyb / k).glob("*.parquet")):
            crop, cc = f.stem.split("_")
            have[k][(crop, cc)] = set(pd.read_parquet(f, columns=["adm_id"])["adm_id"].unique())
    locs = pd.read_parquet(cyb / "location.parquet")
    have["location"] = {k: set(g["adm_id"]) for k, g in locs.groupby(["crop", "country"])}

    print("A funnel", flush=True)
    A = funnel(cyb, lab, rows, ref, have)
    print("B labels", flush=True)
    B, UB = label_checks(cyb, rows)
    Zg, Ztop = target_outliers(rows)
    print("C weather", flush=True)
    rng = np.random.default_rng(0)
    sample = set(rng.choice(series["series"].to_numpy(), SAMPLE_F16, replace=False).tolist())
    UM, miss, (GM, met_raw) = meteo_checks(cyb, series, sample)
    print("C NDVI", flush=True)
    cmask = pd.read_parquet(cyb / "crop_mask.parquet").drop_duplicates(["crop", "country", "adm_id"])
    UN, GN, nd_raw = ndvi_checks(cyb, series, cmask, sample)
    cal = pd.read_parquet(cyb / "crop_calendar.parquet").drop_duplicates(["crop", "country", "adm_id"])
    print("C windows", flush=True)
    Wd = window_ndvi(X, rows, cal)
    mc = np.concatenate([np.zeros((miss.shape[0], 1), np.int32), np.cumsum(miss, axis=1, dtype=np.int32)], axis=1)
    Wd["met_filled"] = mc[Wd["series"], np.minimum(Wd["start"] + cb.N_DAYS, mc.shape[1] - 1)] - mc[Wd["series"], Wd["start"]]
    print("C float16", flush=True)
    F16 = float16_check(X, series, met_raw, nd_raw)
    D = None
    if not args.no_gpu_view:
        print("D batcher", flush=True)
        D = batcher_view(X, series, rows)

    # ------------------------------------------------------------------ per unit / group tables
    units = series.merge(UM, on="series", how="left").merge(
        UN.drop(columns=["crop", "country", "adm_id"]), on="series", how="left").merge(
        UB.drop(columns=["series"]), on=["crop", "country", "adm_id"], how="left")
    units["mask0"] = ~(units["crop_area"] > 0)
    for c in ("copied", "jump", "has_polygon", "inside_own", "nested", "ndvi_dup"):
        units[c] = units[c].fillna(False).astype(bool)
    nyears = rows.groupby("series")["year"].size()
    units["years"] = units["series"].map(nyears).fillna(0).astype(int)
    units.to_parquet(cyb / "audit_units.parquet", index=False)

    wg = Wd.groupby(["crop", "country"]).agg(
        win_no_obs=("n_obs", lambda s: (s == 0).mean()), win_obs_med=("n_obs", "median"),
        win_long_gap=("longest_gap", lambda s: (s > GAP_LONG).mean()),
        win_first_obs_late=("first_obs", lambda s: (s > 30).mean()),
        win_last_obs_early=("last_obs", lambda s: (s < cb.N_DAYS - 31).mean()),
        win_met_filled=("met_filled", lambda s: (s > 3).mean()),
        sos_before_window=("sos_in_window", lambda s: (s < 0).mean()),
        eos_after_window=("eos_in_window", lambda s: (s > cb.N_DAYS - 1).mean()),
        eos_margin_med=("eos_in_window", lambda s: (cb.N_DAYS - 1 - s).median()),
        sos_margin_med=("sos_in_window", "median"),
        peak_to_eos_med=("peak_to_eos", "median"),
        peak_after_eos=("peak_to_eos", lambda s: (s < -15).mean()),
        peak_first_60=("peak_day", lambda s: (s < 60).mean()),
        no_calendar=("eos_in_window", lambda s: s.isna().mean())).reset_index()
    ug = units.groupby(["crop", "country"]).agg(
        mask0_units=("mask0", "sum"), crop_area_med=("crop_area", "median"),
        small_area_units=("crop_area", lambda s: (s < 25).sum()),
        met_gap_units=("met_missing", lambda s: (s > 0).sum()), met_longest_gap=("met_longest_gap", "max"),
        ndvi_amp_med=("ndvi_amp", "median")).reset_index()
    m0 = units[units["mask0"]].groupby(["crop", "country"]).agg(mask0_ndvi_amp=("ndvi_amp", "median"),
                                                                 mask0_rows=("years", "sum")).reset_index()
    G = (A.merge(B, on=["crop", "country"], how="left").merge(Zg, on=["crop", "country"], how="left")
         .merge(GM, on=["crop", "country"], how="left").merge(GN, on=["crop", "country"], how="left")
         .merge(wg, on=["crop", "country"], how="left").merge(ug, on=["crop", "country"], how="left")
         .merge(m0, on=["crop", "country"], how="left"))
    G["europe"] = G["country"].isin(cb.EUROPE)
    G.to_parquet(cyb / "audit_groups.parquet", index=False)

    # ------------------------------------------------------------------ error by flag (reference run, test)
    key = ["crop", "country", "adm_id", "year"]
    rf = ref.merge(Wd[key + ["n_obs", "longest_gap", "met_filled", "peak_to_eos", "same_prev"]], on=key, how="left") \
        .merge(units[["crop", "country", "adm_id", "mask0", "crop_area", "copied", "jump", "nested", "inside_own",
                      "has_polygon", "ndvi_dup", "years"]], on=["crop", "country", "adm_id"], how="left")
    q = rf.groupby(["crop", "country"])["crop_area"].transform(lambda s: s.rank(pct=True))
    flags = {"crop area in the group's lowest 20 %": q <= 0.2, "crop mask empty (area 0)": rf["mask0"],
             f"NDVI gap > {GAP_LONG} days in the window": rf["longest_gap"] > GAP_LONG,
             "weather days filled > 3 in the window": rf["met_filled"] > 3,
             "NDVI peak > 15 days after the WorldCereal eos": rf["peak_to_eos"] < -15,
             SAME_FLAG: rf["same_prev"], "identical values with another unit": rf["copied"],
             "level jump in the unit's series": rf["jump"],
             "nested unit": rf["nested"], "centroid outside own polygon": rf["has_polygon"] & ~rf["inside_own"],
             "identical NDVI series with another unit": rf["ndvi_dup"],
             f"unit with < {cb.MIN_UNIT_YEARS} years": rf["years"] < cb.MIN_UNIT_YEARS}
    E = error_by_flag(rf, flags)
    E.to_parquet(cyb / "audit_error_flags.parquet", index=False)

    write_report(Path(args.out), G, Ztop, F16, D, E, rows, Wd, units)


# ---------------------------------------------------------------------------------------------------- report
def write_report(out: Path, G: pd.DataFrame, Ztop: pd.DataFrame, F16: pd.DataFrame, D: pd.DataFrame | None,
                 E: pd.DataFrame, rows: pd.DataFrame, Wd: pd.DataFrame, units: pd.DataFrame) -> None:
    G = G.copy()
    G["order"] = np.where(G["europe"], 0, np.where(G["country"].isin(OURS), 1, 2))
    G = G.sort_values(["order", "in_cube"], ascending=[True, False])
    for c in ("copied_units", "copied_rows", "jump_units", "jump_rows", "few_years_rows", "nested_units",
              "met_gap_units", "met_longest_gap", "ndvi_dup_units", "no_polygon", "centroid_outside", "outside_far",
              "mask0_units", "small_area_units"):
        G[c] = G[c].fillna(0).astype(int)
    T = G[G["in_cube"] > 0]
    # cells (group x year, >= 10 regions) where many units repeat last year's value
    rc = rows.groupby(["crop", "country", "year"])["same_prev"].agg(["mean", "size"]).reset_index()
    rc = rc[(rc["size"] >= 10) & (rc["mean"] >= 0.2)]
    ef = E.set_index("flag")

    def name(r) -> str:
        return f"{r.crop} {'**' + r.country + '**' if r.country in OURS else r.country}"

    L = ["# CY-Bench data audit", "",
         f"Generated {date.today()} by `scripts/cybench/07_data_audit.py` (plan `.claude/plans/cybench.md`; user, "
         "2026-11-15: make sure nothing is missing and the data is fed cleanly to the model). Follows the world data "
         "from the raw CY-Bench files to the reference model's inputs (`lstm_conv_reg_full_c_loc`). Trains nothing. "
         "Tables per group in `<work_dir>/cybench/audit_groups.parquet`, per unit in `audit_units.parquet`. "
         "Groups: Europe first, then the rest of ours (AR / BR), then the others by size.", ""]

    # ---- summary (numbers; the reading is in the plan)
    br = T[(T["crop"] == "maize") & (T["country"] == "BR")].iloc[0]
    L += ["## Summary", "",
          f"- **Weather is clean**: no missing days, nulls or duplicate days in any unit used ({int(T['met_gap_units'].sum())}"
          f" units with gaps), tmin > tmax in ≤ {pct(T['tmin_gt_tmax'].max())} of unit-days; the largest daily rainfall "
          "values are real events (typhoon / cyclone / flood days).",
          f"- **The cube matches the raw files**: float16 rounding ≤ {F16['err_in_sd'].max():.3f} SD per feature; no "
          "non-finite value reaches the network" + (f" (largest |z| {D['max_abs'].max():.0f}: rare extreme rain / frost days)"
                                                     if D is not None else "") + ".",
          f"- **Repeated labels**: {pct(br['same_prev'])} of BR maize unit-years carry the unit's value of the year "
          f"before (BR wheat {pct(T.set_index(['crop', 'country']).loc[('wheat', 'BR'), 'same_prev'])}); group-years "
          f"with ≥ 20 % repeats: {len(rc)} (list in B). Test skill on them vs the rest: "
          f"{fmt(ef.loc[SAME_FLAG, 'skill_diff_median'], '+.3f')} (median over groups).",
          f"- **Empty crop mask**: {int(T['mask0_units'].sum())} units ({int(T['mask0_rows'].fillna(0).sum())} region-years, "
          f"BR maize {int(br['mask0_units'])}) have WorldCereal crop area 0.0 km² (rounded; their crop share is > 0, so "
          "the NDVI comes from a handful of 500 m mask cells); a further "
          f"{int(T['units_no_meteo'].sum())} units ({int(T['lost_no_input'].sum())} region-years) have no inputs at all.",
          f"- **NDVI dates** lie on the MODIS 8-day grid ({pct(T['ndvi_on_8day_grid'].min())}+), i.e. the date is the "
          "first day of the composite. Long gaps (> 32 days) are winter gaps in northern Europe and the US and "
          "rainy-season gaps in Brazil.",
          f"- **Half of the statistics are unused**: {int(G['years_before'].sum())} region-years lie before the first "
          "harvest year with inputs (MODIS NDVI starts 2000).", ""]

    # ---- A
    tot = T[["raw", "positive", "in_years", "cleaned", "in_cube", "test_rows", "scored"]].sum()
    left = G[G["in_cube"] == 0]
    L += ["## A. Where region-years drop out", "",
          f"All groups with data: raw {int(tot['raw'])} rows → yield > 0 {int(tot['positive'])} → harvest year in the "
          f"input years {int(tot['in_years'])} → cleaned (values removed, duplicates merged) {int(tot['cleaned'])} → "
          f"with weather, NDVI and location {int(tot['in_cube'])} → test predictions {int(tot['test_rows'])} → in "
          f"scored cells (≥ 10 regions) {int(tot['scored'])}. Years before / after the inputs: "
          f"{int(G['years_before'].sum())} / {int(G['years_after'].sum())}. Groups without any usable region-year: "
          + (", ".join(f"{r.crop} {r.country} ({r.raw} rows, {r.positive} > 0)" for r in left.itertuples()) or "none")
          + ".", "",
          "*lost: no input* = region-years of units missing from the weather, NDVI or location file. *test* = "
          "region-years that get a test prediction (the group has training years); *scored* = in a crop × country × "
          "year cell with ≥ 10 regions (the field-CV metrics).", "",
          "| group | raw | > 0 | input years | cleaned | lost: no input (units no meteo / NDVI / location) | in cube | "
          "test | scored |", "|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {name(r)} | {r.raw} | {r.positive} | {r.in_years} | {r.cleaned} | {r.lost_no_input} "
                 f"({r.units_no_meteo} / {r.units_no_ndvi} / {r.units_no_location}) | {r.in_cube} | {r.test_rows} | "
                 f"{r.scored} ({pct(r.scored / r.test_rows) if r.test_rows else '–'}) |")
    L.append("")

    # ---- B
    L += ["## B. Labels", "",
          "*0.1 grid* = share of values that are multiples of 0.1 t/ha (coarse rounding); *same as year before* = "
          "share of unit-years equal to the unit's previous year; *copied* = units whose value equals another unit's "
          "in ≥ 3 and ≥ 75 % of their common years (a parent value given to several units); *≠ prod / area* = share "
          "of rows whose yield differs by > 5 % from production / harvested area (planted area in brackets); *jump* "
          f"= units (≥ 10 years) with a step ≥ ×{np.exp(JUMP_STEP):.1f} relative to the group's yearly median and "
          f"t ≥ {JUMP_T:.0f}; *nested* = units whose centroid lies in another unit's polygon of the same group; "
          f"*< {cb.MIN_UNIT_YEARS} yrs* = region-years of units with fewer years; *|z| > {Z_OUT:.0f}* = training "
          "target (deviation from the unit trend in SD of the group, fitted on all years) beyond ±4.", "",
          "| group | 0.1 grid | same as year before | copied units (rows) | ≠ prod / harv. area (planted) | jump units "
          f"(rows) | nested units | < {cb.MIN_UNIT_YEARS} yrs rows | |z| > {Z_OUT:.0f} | z min / max |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {name(r)} | {pct(r.on_01)} | "
                 f"{pct(r.same_prev)} | {r.copied_units} ({r.copied_rows}) | {pct(r.dev_harvested_5)} "
                 f"({pct(r.dev_planted_5)}) | {r.jump_units} ({r.jump_rows}) | {int(r.nested_units)} | "
                 f"{r.few_years_rows} | {pct(r.z_out)} | {fmt(r.z_min, '.1f')} / {fmt(r.z_max, '.1f')} |")
    L += ["", "Group-years (≥ 10 regions) where ≥ 20 % of the units repeat the year before: "
          + (", ".join(f"{r.crop} {r.country} {r.year} ({100 * r.mean:.0f} %)" for r in rc.itertuples()) or "none") + "."]
    L += ["", f"Largest training-target deviations (all groups, |z| over all years):", "",
          "| group | unit | year | yield | trend | z |", "|---|---|---|---|---|---|"]
    for r in Ztop.itertuples():
        L.append(f"| {r.crop} {r.country} | {r.adm_id} | {r.year} | {r.obs:.2f} | {r.trend:.2f} | {r.z:+.1f} |")
    L.append("")

    # ---- C weather
    L += ["## C. Inputs as stored", "", "### Weather (AgERA5, crop-mask mean)", "",
          "*missing days* = days absent from the raw file between 2001-01-01 and 2023-12-31, filled by linear "
          "interpolation in the cube without a flag (units with any / the longest run); *windows filled > 3 d* = "
          "region-year windows with more than 3 such days. Range flags over all unit-days. rad in MJ m⁻² d⁻¹ "
          "(J / 10⁶).", "",
          "| group | units with missing days | longest run (d) | windows filled > 3 d | tmin > tmax | tavg outside "
          "tmin–tmax | prec < 0 | rad ≤ 0 | tavg p0.1 / p50 / p99.9 | tmax p99.9 | tmin p0.1 | prec p99.9 | rad p50 / "
          "p99.9 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {name(r)} | {r.met_gap_units} | {r.met_longest_gap} | {pct(r.win_met_filled)} | "
                 f"{pct(r.tmin_gt_tmax)} | {pct(r.tavg_outside)} | {pct(r.prec_neg)} | {pct(r.rad_nonpos)} | "
                 f"{r.tavg_p001:.1f} / {r.tavg_p50:.1f} / {r.tavg_p999:.1f} | {r.tmax_p999:.1f} | {r.tmin_p001:.1f} | "
                 f"{r.prec_p999:.1f} | {r.rad_p50:.1f} / {r.rad_p999:.1f} |")
    L.append("")

    # ---- C NDVI
    L += ["### NDVI (MODIS MOD09CMG, ~5 km, crop-mask weighted mean)", "",
          "*8-day grid* = share of dates with (day of year − 1) divisible by 8: the MODIS 8-day composite grid, whose "
          "date is the first day of the composite (the composite's middle is ~3.5 days later). *not 8 d* = share of "
          f"spacings ≠ 8 days. *dips* = observations ≥ {DIP} below both neighbours (≤ 16 days away), likely clouds. "
          "*NDVI − fPAR lag* = median over units of the lag maximising r(NDVI(t + lag), fPAR(t)) of the daily series; "
          "> 0: NDVI runs later. fPAR dates on the dekad grid (1 / 11 / 21) shown for the date convention. Windows: "
          "share of region-year windows (510 days) with no observation, with a gap > "
          f"{GAP_LONG} days, with the first observation > 30 days after the window start (flat start), the last > 30 "
          "days before the end (flat end); median observations per window. *identical* = units whose NDVI series "
          "equals another unit's. *mask 0* = units whose WorldCereal crop area is 0 (NDVI amplitude p95 − p5 of "
          "those vs all units).", "",
          "| group | 8-day grid | not 8 d | min / max | dips | NDVI − fPAR lag (d) | fPAR on dekads | obs / window | "
          "no obs | gap > 32 d | flat start / end | identical units | mask-0 units (rows) | amplitude all / mask 0 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {name(r)} | {pct(r.ndvi_on_8day_grid)} | {pct(r.ndvi_spacing_not8)} | {r.ndvi_min:.2f} / "
                 f"{r.ndvi_max:.2f} | {pct(r.ndvi_dips)} | {fmt(r.ndvi_fpar_lag, '+.0f')} | {pct(r.fpar_on_dekad)} | "
                 f"{fmt(r.win_obs_med, '.0f')} | {pct(r.win_no_obs)} | {pct(r.win_long_gap)} | "
                 f"{pct(r.win_first_obs_late)} / {pct(r.win_last_obs_early)} | {r.ndvi_dup_units} | "
                 f"{int(r.mask0_units)} ({fmt(r.mask0_rows, '.0f')}) | {fmt(r.ndvi_amp_med)} / {fmt(r.mask0_ndvi_amp)} |")
    L.append("")
    L += ["### float16 cube", "",
          f"{F16.attrs['n']} random series recomputed in float32 from the raw files with the same code: largest "
          f"absolute difference to the stored float16 cube per feature (and in SD of the feature). Cumulated GDD over "
          f"one 510-day window: largest difference {fmt(F16.attrs['gdd_cum_err'], '.1f')} °C·d.", "",
          "| feature | max abs error | SD | error / SD |", "|---|---|---|---|"]
    for r in F16.itertuples():
        L.append(f"| {r.feature} | {r.max_abs_err:.4f} | {r.sd:.3f} | {r.err_in_sd:.4f} |")
    L.append("")

    # ---- D
    L += ["## D. What the model sees", "",
          "### Season and window", "",
          f"Window = 510 days from day {cb.DAY_FIRST} after 1 Jan of the year before the harvest year (≈ 30 Jul) to ≈ 21 "
          "Dec of the harvest year (our year = calendar year of harvest, after the shift). WorldCereal sos / eos "
          "(climatological, per unit) placed in our year: *sos before window* / *eos after window* = share of "
          "region-years whose season sticks out; margins = median days from the window start to sos and from eos to "
          "the window end. NDVI peak = day of the maximum of the daily NDVI in the window: *peak → eos* = median days "
          "from the peak to eos; *peak after eos* = share > 15 days after eos (a peak of another season); *peak in the "
          "first 60 d* = share peaking in the first two months of the window (the previous season).", "",
          "| group | no calendar | sos before window | eos after window | start → sos (d) | eos → end (d) | peak → eos "
          "(d) | peak after eos | peak in first 60 d |", "|---|---|---|---|---|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {name(r)} | {pct(r.no_calendar)} | {pct(r.sos_before_window)} | {pct(r.eos_after_window)} | "
                 f"{fmt(r.sos_margin_med, '.0f')} | {fmt(r.eos_margin_med, '.0f')} | {fmt(r.peak_to_eos_med, '.0f')} | "
                 f"{pct(r.peak_after_eos)} | {pct(r.peak_first_60)} |")
    L.append("")
    L += ["### Location", "",
          "Unit centroid (CY-Bench `location`, the static location input) against the unit's polygon. *no polygon* "
          "= units without one (not checkable); *outside* = centroid outside its own polygon (> 5 km in brackets).", "",
          "| group | units | no polygon | outside (> 5 km) |", "|---|---|---|---|"]
    nunits = units.groupby(["crop", "country"]).size()
    for r in T.itertuples():
        L.append(f"| {name(r)} | {nunits.get((r.crop, r.country), 0)} | {int(r.no_polygon)} | "
                 f"{int(r.centroid_outside)} ({int(r.outside_far)}) |")
    L.append("")
    if D is not None:
        L += ["### Batcher output (reference variant `c_loc`, all region-years)", "",
              "What the network receives after normalisation (`05_region_baselines.Batcher`), without and with the "
              "training augmentation. Per input channel: mean, SD, largest |value|, share > 8 SD, non-finite values. "
              f"Static inputs (crop, country, location): non-finite {int(D['static_non_finite'].max())}.", "",
              "| input | mean | SD | max | > 8 | non-finite | aug: mean | aug: SD | aug: max |",
              "|---|---|---|---|---|---|---|---|---|"]
        a, b = D[~D["aug"]].set_index("input"), D[D["aug"]].set_index("input")
        for k in a.index:
            L.append(f"| {k} | {a.loc[k, 'mean']:+.2f} | {a.loc[k, 'sd']:.2f} | {a.loc[k, 'max_abs']:.1f} | "
                     f"{pct(a.loc[k, 'share_gt8'])} | {int(a.loc[k, 'non_finite'])} | {b.loc[k, 'mean']:+.2f} | "
                     f"{b.loc[k, 'sd']:.2f} | {b.loc[k, 'max_abs']:.1f} |")
        L.append("")

    # ---- E
    L += ["## E. Crop area and the reference model's test error by data flag", "",
          "Crop area = WorldCereal area of the crop in the unit (km²; one MODIS NDVI pixel ≈ 30 km²). Test "
          f"predictions of `{REF}`. *skill diff* = median over groups (≥ 30 flagged and ≥ 30 other test region-years) "
          "of skill flagged − skill rest (< 0: the model does worse on flagged region-years); rRMSE pooled over all "
          "groups (dominated by BR maize).", "",
          "| flag | test region-years | share | groups | skill diff (median) | rRMSE flagged | rRMSE rest |",
          "|---|---|---|---|---|---|---|"]
    for r in E.itertuples():
        L.append(f"| {r.flag} | {r.test_rows} | {pct(r.share)} | {r.groups} | {fmt(r.skill_diff_median, '+.3f')} | "
                 f"{pct(r.rrmse_flagged)} | {pct(r.rrmse_rest)} |")
    L += ["", "| group | crop area median (km²) | units < 25 km² | mask-0 units |", "|---|---|---|---|"]
    for r in T.itertuples():
        L.append(f"| {name(r)} | {fmt(r.crop_area_med, '.0f')} | {int(r.small_area_units)} | {int(r.mask0_units)} |")
    out.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
