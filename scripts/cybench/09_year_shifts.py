"""CY-Bench year alignment, done systematically (user, 2026-11-18, from the supervisors: which crop x country is
shifted, with absolute numbers and several yield indicators; where the errors are; a look at CY-Bench's reading code).
Extends the single NDVI / fPAR peak test of 06_world_checks.py. Trains nothing (~10 min, the weather files are large).

    python -I scripts/cybench/09_year_shifts.py   # -> docs/cybench_year_shifts.md, <work_dir>/cybench/shift_*.parquet
    python -I scripts/cybench/09_year_shifts.py --report-only   # verdict and report from the saved lag tables

A. Season indicators per unit and season-end year S, the season ending at the unit's WorldCereal eos: NDVI peak and
   mean over the SEASON_DAYS before eos; rain and climatic water balance sums, mean tmax and hot days (tmax > 30 °C)
   over the WX_DAYS before eos (flowering and grain fill). No fPAR (user, 2026-11-18: not an input of ours).
B. Per lag L: the cleaned yield of CY-Bench harvest_year H (as delivered, before our shift) against the indicators of
   the season ending in S = H + L, both as within-unit anomalies (unit mean and one common linear trend removed, as
   02_overlap.py). Per indicator Pearson r with a 90 % interval from a bootstrap over the years H. Combined: R² of a
   least-squares fit of the yield anomaly on the indicators, for all indicators, NDVI only and weather only
   (independent of the satellite data and the crop mask). Lags -1..+1 on the same unit-years (units with >=
   MIN_SEASONS of them) with the same number of indicators, so the in-sample R² compares the lags fairly (an out-of-
   year R² was negative almost everywhere: the single signals are weak); the gain over lag 0 gets a 90 % interval
   from a bootstrap over the years H (refit per draw). Lags -2 / +2 on their own unit-years.
C. Stability: per year H, r over the units of the yield anomaly with the fitted prediction of each lag (a
   shift that starts or stops in some year shows up here); per first-level region (state / province / NUTS1) the
   R² per lag (a shift in part of the country shows up here).
D. Absolute numbers from the yield file: production, area and production-weighted yield per CY-Bench year; the year
   columns (planting year, planting / harvest date) and the offset between them.
E. Statistics per group: regions, years, region-years, production-weighted yield, its trend and year-to-year
   variation (national series, our year axis), production and area, and the label flags of 06 / 07 (rounding,
   repeats, copies, jumps, outliers, zeros, short series, empty crop mask).
F. Verdict per group: lag of the combined fit if it beats lag 0 with a bootstrap interval above 0, else 0; agreement
   of satellite, weather, years and regions; compared with the shift in use (world_groups.parquet); the cause found in
   CY-Bench's reading code (CODE_NOTES, github.com/WUR-AI/AgML-CY-Bench/data_preparation, read 2026-11-18).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

SEASON_DAYS = 240             # as 02_overlap.py
WX_DAYS = 120
HOT = 30.0
LAGS = (-2, -1, 0, 1, 2)
MAIN = (-1, 0, 1)
MIN_SEASONS = 5
MIN_ROWS = 50
N_BOOT = 300
SAT = ["ndvi_peak", "ndvi_mean"]
WX = ["prec", "cwb", "tmax", "hot"]
IND = SAT + WX
LABEL = {"ndvi_peak": "NDVI peak", "ndvi_mean": "NDVI mean", "prec": "rain", "cwb": "water balance", "tmax": "tmax", "hot": "hot days"}
CODE_NOTES = {
    ("maize", "BR"): "reading code: IBGE table 1612 `Ano` is the harvest year; CY-Bench reads it as the planting year "
                     "(October) with the harvest in June of the next year (file: planting_year = harvest_year - 1 in "
                     "all rows). Wheat from the same table is read with offset 0 and is right.",
    ("wheat", "AR"): "reading code: campaign `2017/18` -> harvest_year = first year + 1 (file: all 13,028 rows). Right "
                     "for maize (harvest Mar-Jul of the 2nd year, notebook `harvest_year_offset = 1`), wrong for wheat "
                     "(harvest Nov-Dec of the 1st year; the source README says so).",
    ("wheat", "AU"): "source label: ABARES `Year` renamed to harvest_year without an offset (ABARES seasons span two "
                     "years); yield = production / planted area.",
    ("maize", "PT"): "unknown: JRC / Eurostat `YEAR` renamed to harvest_year, no offset in the code.",
    ("maize", "LS"): "unknown: FEWS NET harmonised file, harmonisation code not published (ZA from the same file is "
                     "right).",
    ("maize", "IN"): "possibly source label: ICRISAT `Year` assumed to be the harvest year (\"not specified in the "
                     "documentation\"); Indian statistics use the agricultural year July-June.",
    ("wheat", "IN"): "possibly source label: ICRISAT `Year` assumed to be the harvest year (\"not specified in the "
                     "documentation\"); rabi wheat is harvested Mar-May of the agricultural year's 2nd year.",
    ("maize", "MG"): "unknown: FEWS NET harmonised file.",
    ("maize", "NE"): "unknown: FEWS NET harmonised file.",
}


def adm1(cc: str, a: pd.Series) -> pd.Series:
    """First-level region from the unit id: BR state, AR province, NUTS1, US / IN state, FEWS NET admin 1."""
    if cc == "BR":
        return a.str[:4]
    if cc == "AR":
        return "AR" + (a.str[2:].astype(int) // 1000).astype(str).str.zfill(2)
    if cc in ("US", "IN"):
        return a.str[:5]
    if cc == "AU":
        return a.str[:4]
    if cc == "ML":
        return a.str[:4]
    if a.str.contains("-A2-").all():
        return a.str[:8]
    if a.str.match(r"^[A-Z]{2}[0-9A-Z]{2,}$").all() and cc not in ("CN", "MX"):
        return a.str[:3]
    return pd.Series(cc, index=a.index)


def season_end(d: pd.Series, eos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Season-end year of each date (the season ending at eos of the date's year, or of the next year if the date lies
    after eos) and days to that season end."""
    doy = d.dt.dayofyear.to_numpy()
    end_year = d.dt.year.to_numpy() + (doy > eos)
    end = pd.to_datetime(pd.DataFrame({"year": end_year, "month": 1, "day": 1})) + pd.to_timedelta(eos - 1, unit="D")
    return end_year, (end - d).dt.days.to_numpy()


def complete(s: pd.DataFrame) -> pd.Series:
    """Seasons not cut by the start / end of the series (as 02_overlap.py)."""
    n = s.groupby(["adm_id", "season"]).size()
    return n[n >= n.median() * 0.9].index


def indicators(cyb: Path, crop: str, cc: str, eos: pd.Series) -> pd.DataFrame:
    out = []
    for var in ("ndvi",):
        ts = pd.read_parquet(cyb / var / f"{crop}_{cc}.parquet", columns=["adm_id", "date", var])
        ts = ts[ts["adm_id"].isin(eos.index)]
        if ts.empty:
            continue
        yr, left = season_end(pd.to_datetime(ts["date"]), ts["adm_id"].map(eos).to_numpy())
        k = left < SEASON_DAYS
        s = pd.DataFrame({"adm_id": ts["adm_id"].to_numpy()[k], "season": yr[k], "v": ts[var].to_numpy()[k]})
        a = s.groupby(["adm_id", "season"])["v"].agg(["max", "mean"])
        a = a.loc[a.index.intersection(complete(s))]
        out.append(a.set_axis([f"{var}_peak", f"{var}_mean"], axis=1))
    w = pd.read_parquet(cyb / "meteo" / f"{crop}_{cc}.parquet", columns=["adm_id", "date", "prec", "cwb", "tmax"])
    w = w[w["adm_id"].isin(eos.index)]
    if len(w):
        yr, left = season_end(pd.to_datetime(w["date"]), w["adm_id"].map(eos).to_numpy())
        k = left < WX_DAYS
        s = pd.DataFrame({"adm_id": w["adm_id"].to_numpy()[k], "season": yr[k], "prec": w["prec"].to_numpy()[k],
                          "cwb": w["cwb"].to_numpy()[k], "tmax": w["tmax"].to_numpy()[k]})
        s["hot"] = (s["tmax"] > HOT).astype(float)
        a = s.groupby(["adm_id", "season"]).agg(prec=("prec", "sum"), cwb=("cwb", "sum"), tmax=("tmax", "mean"),
                                                 hot=("hot", "sum"))
        out.append(a.loc[a.index.intersection(complete(s))])
    return pd.concat(out, axis=1).reset_index() if out else pd.DataFrame()


def anomaly(d: pd.DataFrame, col: str) -> np.ndarray:
    """Residual after a unit mean and one common linear trend in H (as 02_overlap.anomaly)."""
    x = d["H"] - d.groupby("adm_id")["H"].transform("mean")
    v = d[col] - d.groupby("adm_id")[col].transform("mean")
    b = (x * v).sum() / (x * x).sum()
    return (v - b * x).to_numpy()


def year_moments(cols: list[np.ndarray], y: np.ndarray, yr: np.ndarray, years: np.ndarray) -> np.ndarray:
    """Per-year cross-products Z'Z of Z = [indicators, 1, y], shape (years, k + 2, k + 2)."""
    Z = np.column_stack(cols + [np.ones(len(y)), y])
    return np.stack([Z[yr == h].T @ Z[yr == h] for h in years])


def fit_r2(M: np.ndarray) -> np.ndarray:
    """R² of the least-squares fit of y on the indicators (+ intercept) from summed cross-products (any batch shape)."""
    k = M.shape[-1] - 1
    Mxx, Mxy, Myy = M[..., :k, :k], M[..., :k, k], M[..., k, k]
    beta = np.linalg.solve(Mxx + 1e-9 * np.eye(k), Mxy[..., None])[..., 0]
    sse = Myy - (beta * Mxy).sum(-1)
    sst = Myy - M[..., k - 1, k] ** 2 / M[..., k - 1, k - 1]
    return 1 - sse / sst


def fitted(cols: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    X = np.column_stack(cols + [np.ones(len(y))])
    return X @ np.linalg.lstsq(X, y, rcond=None)[0]


def by_year_sums(yr: np.ndarray, cols: dict[str, np.ndarray]) -> tuple[np.ndarray, pd.DataFrame]:
    """Per-year sums for the bootstrap over years."""
    d = pd.DataFrame(cols).assign(H=yr).groupby("H").sum()
    return d.index.to_numpy(), d


def boot_weights(n_years: int, rng: np.random.Generator) -> np.ndarray:
    return np.stack([np.bincount(rng.integers(0, n_years, n_years), minlength=n_years) for _ in range(N_BOOT)])


def r_from(S: pd.DataFrame | np.ndarray) -> np.ndarray:
    n, sx, sy, sxy, sxx, syy = (S[..., i] for i in range(6))
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx ** 2) * (n * syy - sy ** 2))


def analyse(crop: str, cc: str, y: pd.DataFrame, ind: pd.DataFrame, rng: np.random.Generator) -> dict:
    """All lag statistics of one group; returns rows for the parquet tables."""
    res = {"lags": [], "years": [], "adm1": []}
    if ind.empty:
        return res
    yy = y[["adm_id", "H", "yield"]]
    m = {L: yy.assign(season=yy["H"] + L).merge(ind, on=["adm_id", "season"]).dropna(subset=IND) for L in LAGS}
    # lags -1..+1 on the same unit-years
    keys = None
    for L in MAIN:
        k = set(zip(m[L]["adm_id"], m[L]["H"]))
        keys = k if keys is None else keys & k
    sets = {}
    for L in LAGS:
        d = m[L]
        if L in MAIN:
            d = d[pd.Series(list(zip(d["adm_id"], d["H"])), index=d.index).isin(keys)]
        d = d[d.groupby("adm_id")["H"].transform("size") >= MIN_SEASONS].sort_values(["adm_id", "H"])
        if len(d) < MIN_ROWS or d["H"].nunique() < 6:
            continue
        sets[L] = d.reset_index(drop=True)
    if not all(L in sets for L in MAIN):
        return res
    base = sets[0][["adm_id", "H"]]
    ya = {L: anomaly(sets[L], "yield") for L in sets}
    years = np.unique(sets[0]["H"])
    W = boot_weights(len(years), rng)
    preds, moments = {}, {}
    for L, d in sets.items():
        yr = d["H"].to_numpy()
        X = {c: anomaly(d, c) for c in IND}
        rec = {"crop": crop, "country": cc, "lag": L, "rows": len(d), "units": d["adm_id"].nunique(),
               "years": d["H"].nunique()}
        for c in IND:
            x, v = X[c], ya[L]
            rec[c] = np.corrcoef(x, v)[0, 1]
            if L in MAIN:
                _, S = by_year_sums(yr, {"n": np.ones(len(x)), "sx": x, "sy": v, "sxy": x * v, "sxx": x * x,
                                         "syy": v * v})
                rb = r_from((W @ S.loc[years].to_numpy())[..., :])
                rec[f"{c}_lo"], rec[f"{c}_hi"] = np.nanpercentile(rb, [5, 95])
        for name, cols in (("all", IND), ("sat", SAT), ("wx", WX)):
            xs = [X[c] for c in cols]
            rec[f"r2_{name}"] = fit_r2(year_moments(xs, ya[L], yr, np.unique(yr)).sum(0))
            if L in MAIN:
                moments[(L, name)] = year_moments(xs, ya[L], yr, years)
                if name == "all":
                    preds[L] = fitted(xs, ya[L])
        res["lags"].append(rec)
    # bootstrap over years of the R² gain of each lag over lag 0 (same unit-years, same number of indicators)
    for rec in res["lags"]:
        L = rec["lag"]
        if L not in MAIN or L == 0:
            continue
        for name in ("all", "sat", "wx"):
            gain = (fit_r2(np.einsum("by,yij->bij", W, moments[(L, name)]))
                    - fit_r2(np.einsum("by,yij->bij", W, moments[(0, name)])))
            rec[f"gain_{name}_lo"], rec[f"gain_{name}_hi"] = np.nanpercentile(gain, [5, 95])
    # per year: r over the units of the yield anomaly with each lag's prediction (all indicators)
    dfy = base.assign(**{f"p{L:+d}": preds[L] for L in MAIN}, **{f"y{L:+d}": ya[L] for L in MAIN})
    for h, g in dfy.groupby("H"):
        if len(g) < 10:
            continue
        rec = {"crop": crop, "country": cc, "H": int(h), "units": len(g)}
        for L in MAIN:
            rec[f"r{L:+d}"] = np.corrcoef(g[f"p{L:+d}"], g[f"y{L:+d}"])[0, 1] if g[f"p{L:+d}"].std() > 0 else np.nan
        res["years"].append(rec)
    # per first-level region: R² per lag
    dfy["adm1"] = adm1(cc, dfy["adm_id"]).to_numpy()
    if dfy["adm1"].nunique() > 1:
        for a, g in dfy.groupby("adm1"):
            if len(g) < 100 or g["adm_id"].nunique() < 5:
                continue
            rec = {"crop": crop, "country": cc, "adm1": a, "rows": len(g), "units": g["adm_id"].nunique()}
            for L in MAIN:
                e = g[f"y{L:+d}"] - g[f"p{L:+d}"]
                rec[f"r2{L:+d}"] = 1 - (e ** 2).sum() / ((g[f"y{L:+d}"] - g[f"y{L:+d}"].mean()) ** 2).sum()
            res["adm1"].append(rec)
    return res


def national(raw: pd.DataFrame) -> pd.DataFrame:
    """Production, area and production-weighted yield per CY-Bench year (as delivered, all rows with yield > 0)."""
    d = raw[raw["yield"] > 0].copy()
    d["area"] = d["harvest_area"].fillna(d["planted_area"])
    ok = d["production"].notna() & d["area"].notna() & (d["area"] > 0)
    g = d.groupby(["crop", "country", "harvest_year"])
    out = g.agg(regions=("adm_id", "nunique"), yield_mean=("yield", "mean")).reset_index()
    p = d[ok].groupby(["crop", "country", "harvest_year"]).agg(production=("production", "sum"),
                                                                 area=("area", "sum")).reset_index()
    out = out.merge(p, on=["crop", "country", "harvest_year"], how="left")
    out["yield_weighted"] = out["production"] / out["area"]
    return out


def year_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """What the year columns of the yield file say per group."""
    d = raw.copy()
    py = pd.to_numeric(d["planting_year"].astype("string").str[:4], errors="coerce")
    d["offset"] = d["harvest_year"] - py
    d["pm"] = pd.to_datetime(d["planting_date"].astype("string").str[-2:], format="%m", errors="coerce").dt.month
    d["hm"] = pd.to_datetime(d["harvest_date"].astype("string").str[-2:], format="%m", errors="coerce").dt.month
    rows = []
    for (c, k), g in d.groupby(["crop", "country"]):
        rows.append({"crop": c, "country": k, "planting_year_given": g["planting_year"].notna().mean(),
                     "planting_year_example": g["planting_year"].dropna().astype(str).iloc[-1]
                     if g["planting_year"].notna().any() else "",
                     "offset": ", ".join(f"{int(o):+d}: {n}" for o, n in g["offset"].value_counts().items()),
                     "planting_month": ", ".join(f"{int(o)}" for o in g["pm"].dropna().unique()[:3]),
                     "harvest_month": ", ".join(f"{int(o)}" for o in g["hm"].dropna().unique()[:3]),
                     "area_used": "harvested" if g["harvest_area"].notna().mean() > 0.5
                     else ("planted" if g["planted_area"].notna().mean() > 0.5 else "–"),
                     "source": g["source"].dropna().iloc[0] if g["source"].notna().any() else ""})
    return pd.DataFrame(rows)



def group_stats(N: pd.DataFrame, lab: pd.DataFrame, wg: pd.DataFrame, ag: pd.DataFrame, shifts: dict) -> pd.DataFrame:
    """Statistics per group on our year axis (2002-2023). Level: national production-weighted yield (mean of the
    regions where production / area are missing) and production / area, averaged over the years. Trend, variation and
    worst year from a coverage-robust index (each region's yield / its own mean, averaged per year, times the level),
    since the set of reporting regions changes between years. Plus the label flags of the world checks and the
    data audit."""
    yrs = cb.years_with_inputs()
    rows = []
    for (c, k), g in N.groupby(["crop", "country"]):
        g = g.assign(year=g["harvest_year"] - shifts.get((c, k), 0))
        g = g[g["year"].between(yrs.start, yrs.stop - 1)].sort_values("year")
        if g.empty:
            continue
        lvl = g["yield_weighted"].where(g["yield_weighted"].notna(), g["yield_mean"])
        rec = {"crop": c, "country": k, "years_stat": len(g), "yield_t": lvl.mean(),
               "production_kt": g["production"].mean() / 1e3, "area_kha": g["area"].mean() / 1e3}
        u = lab[(lab["crop"] == c) & (lab["country"] == k)]
        u = u[u.groupby("adm_id")["year"].transform("size") >= MIN_SEASONS]
        if u["year"].nunique() >= 5:
            idx = (u["yield"] / u.groupby("adm_id")["yield"].transform("mean")).groupby(u["year"]).mean()
            idx = idx * rec["yield_t"]
            b = np.polyfit(idx.index, idx.to_numpy(), 1)
            res = idx - np.polyval(b, idx.index)
            rec.update(yield_min=idx.min(), yield_max=idx.max(), trend=b[0], trend_pct=100 * b[0] / idx.mean(),
                       cv_pct=100 * res.std() / idx.mean(), worst_year=int(res.idxmin()),
                       worst_pct=100 * res.min() / idx.mean())
        rows.append(rec)
    S = pd.DataFrame(rows)
    S = S.merge(wg[["crop", "country", "region_years", "regions", "first", "last", "zeros", "duplicates", "cap",
                    "high", "low_kept"]], on=["crop", "country"], how="left")
    return S.merge(ag[["crop", "country", "raw", "in_cube", "on_01", "same_prev", "copied_rows", "jump_rows",
                       "few_years_rows", "z_out", "mask0_rows", "crop_area_med"]], on=["crop", "country"], how="left")


def verdict(L: pd.DataFrame, Y: pd.DataFrame, A: pd.DataFrame, wg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (c, k), g in L[L["lag"].isin(MAIN)].groupby(["crop", "country"]):
        g = g.set_index("lag")
        rec = {"crop": c, "country": k, "rows": int(g.loc[0, "rows"]), "units": int(g.loc[0, "units"]),
               "years": int(g.loc[0, "years"])}
        for name in ("all", "sat", "wx"):
            best = int(g[f"r2_{name}"].idxmax())
            rec[f"lag_{name}"] = best
            rec[f"r2_{name}_best"] = g.loc[best, f"r2_{name}"]
            rec[f"r2_{name}_0"] = g.loc[0, f"r2_{name}"]
            rec[f"gain_{name}"] = g.loc[best, f"r2_{name}"] - g.loc[0, f"r2_{name}"]
            rec[f"gain_{name}_lo"] = g.loc[best, f"gain_{name}_lo"] if best != 0 else np.nan
        best = rec["lag_all"]
        # a shift also needs the NDVI to rise with the yield at the new lag, more than at lag 0 (greener = more yield)
        rec["ndvi_plausible"] = bool(max(g.loc[best, c] - g.loc[0, c] for c in SAT) > 0
                                     and max(g.loc[best, c] for c in SAT) > 0)
        rec["lag0_sig"] = bool((g.loc[[-1, 1], "gain_all_hi"] < 0).all())   # lag 0 beats both neighbours
        if rec["r2_all_best"] < 0.02:
            lag, status = 0, "no signal"
        elif best != 0 and rec["gain_all_lo"] > 0 and rec["ndvi_plausible"]:
            lag, status = best, "shifted"
        elif best != 0:
            lag, status = 0, "unclear"
        elif rec["lag0_sig"]:
            lag, status = 0, "aligned"
        else:
            lag, status = 0, "likely aligned"
        rec["lag"], rec["status"], rec["shift"] = lag, status, -lag
        yg = Y[(Y["crop"] == c) & (Y["country"] == k)]
        if len(yg):
            alt = [x for x in MAIN if x != best] if best != 0 else [x for x in MAIN if x != 0]
            rec["years_tested"] = len(yg)
            rec["years_for_best"] = int((yg[f"r{best:+d}"] >= yg[[f"r{x:+d}" for x in alt]].max(axis=1)).sum())
            if best != 0:
                rec["years_best_over_0"] = int((yg[f"r{best:+d}"] > yg["r+0"]).sum())
        ag = A[(A["crop"] == c) & (A["country"] == k)]
        if len(ag):
            bl = ag[[f"r2{x:+d}" for x in MAIN]].to_numpy().argmax(1)
            rec["adm1_tested"] = len(ag)
            rec["adm1_for_best"] = int((np.array(MAIN)[bl] == best).sum())
        w = wg[(wg["crop"] == c) & (wg["country"] == k)]
        rec["shift_in_use"] = int(w["shift"].iloc[0]) if len(w) else 0
        rec["code"] = CODE_NOTES.get((c, k), "")
        rows.append(rec)
    V = pd.DataFrame(rows)
    rest = wg[~wg.set_index(["crop", "country"]).index.isin(V.set_index(["crop", "country"]).index)
              & ~wg["only_zeros"]]
    few = pd.DataFrame({"crop": rest["crop"], "country": rest["country"], "status": "too few", "lag": 0, "shift": 0,
                        "shift_in_use": rest["shift"].astype(int),
                        "code": [CODE_NOTES.get((c, k), "") for c, k in zip(rest["crop"], rest["country"])]})
    V = pd.concat([V, few], ignore_index=True)
    for c in ("lag", "shift", "shift_in_use"):
        V[c] = V[c].astype(int)
    for c in ("lag_all", "lag_sat", "lag_wx", "rows", "units", "years"):
        V[c] = V[c].astype("Int64")
    return V


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_year_shifts.md"))
    ap.add_argument("--report-only", action="store_true", help="reuse shift_{lags,years,adm1}.parquet")
    args = ap.parse_args()
    cyb = load_paths()["work_dir"] / "cybench"
    raw = pd.read_parquet(cyb / "yield.parquet")
    raw = raw.dropna(subset=["harvest_year"])
    raw["harvest_year"] = raw["harvest_year"].astype(int)
    wg = pd.read_parquet(cyb / "world_groups.parquet")
    shifts = cb.year_shifts(cyb)
    lab = cb.labels(cyb, clean=True)
    lab["H"] = lab["year"] + [shifts.get((c, k), 0) for c, k in zip(lab["crop"], lab["country"])]
    cal = pd.read_parquet(cyb / "crop_calendar.parquet")
    rng = np.random.default_rng(0)

    Ls, Ys, As = [], [], []
    for crop, cc in [] if args.report_only else sorted(set(zip(lab["crop"], lab["country"]))):
        eos = cal[(cal["crop"] == crop) & (cal["country"] == cc)].set_index("adm_id")["eos"].dropna().round()
        eos = eos.astype(int)
        print(f"{crop} {cc}", flush=True)
        ind = indicators(cyb, crop, cc, eos)
        res = analyse(crop, cc, lab[(lab["crop"] == crop) & (lab["country"] == cc)], ind, rng)
        Ls += res["lags"]
        Ys += res["years"]
        As += res["adm1"]
    L, Y, A = pd.DataFrame(Ls), pd.DataFrame(Ys), pd.DataFrame(As)
    if args.report_only:
        L, Y, A = (pd.read_parquet(cyb / f"shift_{n}.parquet") for n in ("lags", "years", "adm1"))
    V = verdict(L, Y, A, wg)
    N, C = national(raw), year_columns(raw)
    S = group_stats(N, lab, wg, pd.read_parquet(cyb / "audit_groups.parquet"), shifts)
    for name, t in (("lags", L), ("years", Y), ("adm1", A), ("groups", V), ("national", N), ("year_columns", C),
                    ("stats", S)):
        t.to_parquet(cyb / f"shift_{name}.parquet", index=False)

    # ---------------------------------------------------------------------------------------------- report
    V = V.merge(C, on=["crop", "country"], how="left")
    V["eu"] = V["country"].isin(cb.EUROPE)
    order = {"shifted": 0, "unclear": 1, "likely aligned": 2, "aligned": 3, "no signal": 4, "too few": 5}
    V = V.sort_values(["status", "crop", "country"], key=lambda s: s.map(order) if s.name == "status" else s)
    changed = V[V["shift"] != V["shift_in_use"]]
    Lines = [
        "# CY-Bench year shifts", "",
        f"Generated {date.today()} by `scripts/cybench/09_year_shifts.py` (plan `.claude/plans/cybench.md`). User, "
        "2026-11-18, from the supervisors: work out systematically which crop × country is shifted, with absolute "
        "numbers and several yield indicators, and look at CY-Bench's code. Extends the NDVI / fPAR peak test of "
        "`docs/cybench_world_checks.md` with six indicators (no fPAR: not an input of ours), a weather-only test, a test per year and per region, "
        "the year columns of the file and the reading code. Trains nothing.", "",
        "Method: the yield anomaly of CY-Bench year H (as delivered) is compared with the season ending in H + lag. "
        "*lag* −1 = the season of the year before fits, i.e. CY-Bench stores the yield one year late (shift +1). "
        "Indicators per unit and season (season end = WorldCereal eos): NDVI peak and mean over the 240 days before eos; "
        " rain, climatic water balance, mean tmax and days > 30 °C over the 120 days before eos. "
        "*R²* = R² of a least-squares fit of the yield anomaly on the indicators (same unit-years and number of "
        "indicators at lags −1 / 0 / +1, so they compare fairly): "
        "*all*, *NDVI* or *weather* (independent of satellite and crop mask). *gain* = R² of the "
        "best lag − R² of lag 0, 90 % interval by a bootstrap over years. Verdict: *shifted* if the best lag of *all* "
        "is ≠ 0, its gain interval lies above 0 and the NDVI rises with the yield at that lag (more than at lag 0); "
        "*unclear* if a lag ≠ 0 is best but not significantly; *aligned* if "
        "lag 0 beats both −1 and +1 with intervals below 0; *likely aligned* if lag 0 is best but not significantly; "
        "*no signal* if no lag reaches R² 0.02; *too few* below 50 unit-years with ≥ 5 seasons per unit. *years*: years whose across-unit r of yield vs "
        "prediction is highest at the verdict's lag; *regions*: first-level regions (state / province / NUTS1, ≥ 100 "
        "unit-years) whose R² is highest at it.", "",
        "## Summary", "",
        "- " + ", ".join(f"{int((V['status'] == s_).sum())} {s_}" for s_ in order) + f" (of {len(V)} groups with "
        "yields > 0).",
        "- Shifted: " + ", ".join(f"{r.crop} {r.country} ({r.shift:+d})" for r in V[V["status"] == "shifted"].itertuples())
        + ".",
        "- Different from the shift in use: " + (", ".join(
            f"{r.crop} {r.country} (in use {r.shift_in_use:+d}, now {r.shift:+d}, {r.status})" for r in changed.itertuples())
            or "none") + ".", "",
        "## A. Verdict per group", "",
        "| group | verdict | shift (in use) | R² lag −1 / 0 / +1 (all) | NDVI best lag (gain) | weather best lag (gain) "
        "| gain all [90 %] | years | regions | unit-years | year columns in the file | area |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in V[V["status"] != "too few"].itertuples():
        g = L[(L["crop"] == r.crop) & (L["country"] == r.country)].set_index("lag")
        r2s = " / ".join(fmt(g.loc[x, "r2_all"]) if x in g.index else "–" for x in MAIN)
        yrs = f"{int(r.years_for_best)} / {int(r.years_tested)}" if pd.notna(getattr(r, "years_tested", np.nan)) else "–"
        reg = f"{int(r.adm1_for_best)} / {int(r.adm1_tested)}" if pd.notna(getattr(r, "adm1_tested", np.nan)) else "–"
        gain = f"{fmt(r.gain_all)} [{fmt(r.gain_all_lo)}]" if r.lag_all != 0 else "–"
        cols = f"planting {r.planting_year_example}, offset {r.offset}" if r.offset else "harvest year only"
        name = f"{r.crop} **{r.country}**" if r.eu else f"{r.crop} {r.country}"
        Lines.append(f"| {name} | {r.status} | {int(r.shift):+d} ({int(r.shift_in_use):+d}) | {r2s} | {int(r.lag_sat):+d} "
                     f"({fmt(r.gain_sat)}) | {int(r.lag_wx):+d} ({fmt(r.gain_wx)}) | {gain} | {yrs} | {reg} | {r.rows} | "
                     f"{cols} | {r.area_used} |")
    Lines += ["", "**bold** = Europe. *gain* in brackets: the best lag's R² minus lag 0's (0.00 = lag 0 is best); "
              "the interval is only given for *all*. *year columns*: planting_year / harvest_year as stored "
              "(offset = harvest_year − planting year: count of rows).", "",
              "Too few unit-years for the test: " + ", ".join(f"{r.crop} {r.country}" for r in
                                                                V[V["status"] == "too few"].itertuples()) + ".", "",
              "## B. Cause in CY-Bench's reading code", "",
              "Read 2026-11-18 in github.com/WUR-AI/AgML-CY-Bench/data_preparation (README and notebooks per source). "
              "The per-country notebooks are contributor notebooks (local paths, one crop each), so the code that "
              "produced each shipped file is not always in the repository; the file's own year columns confirm the "
              "two clear cases.", "",
              "| group | verdict | cause |", "|---|---|---|"]
    for r in V[V["code"] != ""].itertuples():
        Lines.append(f"| {r.crop} {r.country} | {r.status} ({r.shift:+d}) | {r.code} |")
    Lines += ["", "## C. Indicators per lag (shifted and unclear groups)", "",
              "Pearson r of the yield anomaly with each indicator's anomaly at lag −1 / 0 / +1 (90 % interval of the "
              "verdict's lag in brackets). Weather r is negative where heat or rain hurts.", "",
              "| group | " + " | ".join(LABEL[c] for c in IND) + " |", "|---|" + "---|" * len(IND)]
    for r in V[V["status"].isin(["shifted", "unclear"])].itertuples():
        g = L[(L["crop"] == r.crop) & (L["country"] == r.country)].set_index("lag")
        best = r.lag_all
        cells = []
        for c in IND:
            v = " / ".join((f"**{fmt(g.loc[x, c])}**" if x == best else fmt(g.loc[x, c])) for x in MAIN)
            cells.append(f"{v} [{fmt(g.loc[best, f'{c}_lo'])}, {fmt(g.loc[best, f'{c}_hi'])}]")
        Lines.append(f"| {r.crop} {r.country} | " + " | ".join(cells) + " |")
    Lines += ["", "## D. Per year (shifted and unclear groups)", "",
              "r over the units of one CY-Bench year between the yield anomaly and the fitted prediction from "
              "the season at lag −1 / 0 / +1 (all indicators). The highest of the three in bold.", ""]
    for r in V[V["status"].isin(["shifted", "unclear"])].itertuples():
        yg = Y[(Y["crop"] == r.crop) & (Y["country"] == r.country)].sort_values("H")
        if yg.empty:
            continue
        Lines += [f"**{r.crop} {r.country}** ({r.status}, shift {r.shift:+d}):", "",
                  "| year H | " + " | ".join(str(h) for h in yg["H"]) + " |", "|---|" + "---|" * len(yg)]
        for x in MAIN:
            cells = []
            for _, q in yg.iterrows():
                v = q[f"r{x:+d}"]
                top = v == q[[f"r{z:+d}" for z in MAIN]].max()
                cells.append(f"**{fmt(v)}**" if top else fmt(v))
            Lines.append(f"| lag {x:+d} | " + " | ".join(cells) + " |")
        Lines.append("")
    Lines += ["## E. Per region (shifted and unclear groups)", "",
              "R² per first-level region at lag −1 / 0 / +1 (all indicators; ≥ 100 unit-years and ≥ 5 units).", "",
              "| group | region | unit-years | R² −1 / 0 / +1 |", "|---|---|---|---|"]
    for r in V[V["status"].isin(["shifted", "unclear"])].itertuples():
        for q in A[(A["crop"] == r.crop) & (A["country"] == r.country)].itertuples():
            v = list(q[6:9])
            top = int(np.argmax(v))
            Lines.append(f"| {r.crop} {r.country} | {q.adm1} | {q.rows} | "
                         + " / ".join(f"**{fmt(x)}**" if i == top else fmt(x) for i, x in enumerate(v)) + " |")
    Lines += ["", "## F. Statistics per group", "",
              "Our year axis (after the shifts in use), 2002–2023. *yield*: national production-weighted yield (t/ha; "
              "mean of the regions where production / area are missing), mean over the years; range, *trend* (linear, "
              "t/ha per year and % of the mean), *variation* (SD of the detrended series in % of the mean) and *worst* "
              "(year with the largest detrended loss) from a coverage-robust index: each region's yield / its own "
              "mean, averaged per year, times the mean yield (the set of reporting regions changes between years). Flags (share of region-years in 2002–2023 unless "
              "a count): *0.1 grid* = rounded to 0.1 t/ha; *repeat* = same as the unit's year before; *copied* / "
              "*jump* = rows of units with copied values / a level jump; *removed* = values above the cap or 3 × the "
              "unit median (count, all years); *zeros* = rows with yield 0 (count, all years); *< 5 yrs* = rows of "
              "units with fewer years; *mask 0* = rows of units with an empty crop mask; *crop km²* = median crop "
              "area per unit.", "",
              "| group | regions | years | region-years | yield t/ha (range) | trend t/ha/yr (%) | variation % | worst "
              "year | production kt | area kha | 0.1 grid | repeat | copied | jump | removed | zeros | < 5 yrs | "
              "mask 0 | crop km² |", "|---|" + "---|" * 18]
    S2 = S.assign(eu=S["country"].isin(cb.EUROPE)).sort_values(["eu", "region_years"], ascending=False)
    for r in S2.itertuples():
        pct = lambda x: f"{100 * x:.1f} %" if pd.notna(x) else "–"
        share = lambda n: pct(n / r.in_cube) if pd.notna(n) and r.in_cube else "–"
        name = f"{r.crop} **{r.country}**" if r.eu else f"{r.crop} {r.country}"
        worst = f"{fmt(r.worst_year, '.0f')} ({fmt(r.worst_pct, '+.0f')} %)" if pd.notna(r.worst_pct) else "–"
        Lines.append(f"| {name} | {fmt(r.regions, '.0f')} | {fmt(r.first, '.0f')}–{fmt(r.last, '.0f')} | "
                     f"{fmt(r.region_years, ',.0f')} | {fmt(r.yield_t)} ({fmt(r.yield_min, '.1f')}–{fmt(r.yield_max, '.1f')}) | "
                     f"{fmt(r.trend, '+.3f')} ({fmt(r.trend_pct, '+.1f')}) | {fmt(r.cv_pct, '.1f')} | {worst} | "
                     f"{fmt(r.production_kt, ',.0f')} | {fmt(r.area_kha, ',.0f')} | {pct(r.on_01)} | {pct(r.same_prev)} | "
                     f"{share(r.copied_rows)} | {share(r.jump_rows)} | {fmt(r.cap + r.high, '.0f')} | "
                     f"{fmt(r.zeros, '.0f')} | {share(r.few_years_rows)} | {share(r.mask0_rows)} | "
                     f"{fmt(r.crop_area_med, '.0f')} |")
    Lines += ["", "## G. Lags ±2 (sanity check)", "",
              "R² (all indicators) at lag −2 / −1 / 0 / +1 / +2, each lag on its own unit-years. A lag of ±2 should "
              "never win.", "", "| group | R² −2 / −1 / 0 / +1 / +2 |", "|---|---|"]
    for r in V[V["status"] != "too few"].itertuples():
        g = L[(L["crop"] == r.crop) & (L["country"] == r.country)].set_index("lag")
        Lines.append(f"| {r.crop} {r.country} | " + " / ".join(fmt(g.loc[x, "r2_all"]) if x in g.index else "–"
                                                         for x in LAGS) + " |")
    Path(args.out).write_text("\n".join(Lines) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
