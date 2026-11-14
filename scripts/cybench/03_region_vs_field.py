"""CY-Bench region vs field yield (plan .claude/plans/cybench.md, step 3): does the regional statistic carry the year
level of our fields, the quantity our leave-one-year-out models miss? Trains nothing.

    python -I scripts/cybench/03_region_vs_field.py --config cv_1d_aug_fz    # -> docs/cybench_region_vs_field.md

Inputs: <work_dir>/cybench/field_adm.parquet (scripts/cybench/02_overlap.py: unit per field-year and the statistic of
the matching season, `stat_matched`, with the AR wheat / BR maize year shifts applied), fields.parquet (map mean =
our field label), <work_dir>/lstm/field_audit.parquet (reported field yield, scripts/LSTM/24_data_audit.py) and the
config's CV test predictions (src/cv.py: each field-year predicted by the fold that held its year out).

Unit of comparison: farm x year (fields of one farm in one year share weather and management; counting each field
would inflate n). Per farm-year: F = mean field yield (map mean or reported), R = mean statistic of the fields' units.
Year anomalies are log ratios to the same farm's own years: a(F) = log F - mean over the farm's years of log F, the
same for R, so farm level, region level and the changing set of farms drop out; only farms with >= 2 years count.
    farm-year r     Pearson r of a(F) and a(R), pooled over the farm-years of a group, 90 % CI (Fisher z)
    slope           OLS slope of a(F) on a(R): 1 = the field moves by the same share as its region
    year r          Pearson r over the years of a group of the mean a(F) and the mean a(R) of the year (few years)
Model: miss = log(observed) - log(predicted) per farm-year (CV test predictions), demeaned by farm in the same way;
r with a(R) > 0 means the model under-predicts the years that were good in the region, i.e. the statistic holds
year-level information the model lacks. Only ratios, correlations and slopes, no yield levels.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import cv  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.splitting import CV_YEARS  # noqa: E402

CVY = [int(y) for y in CV_YEARS["world"]]


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def corr_ci(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, int]:
    """Pearson r with a 90 % Fisher-z interval; n = pairs."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    if n < 4 or a.std() == 0 or b.std() == 0:
        return np.nan, np.nan, np.nan, n
    r = np.corrcoef(a, b)[0, 1]
    z, se = np.arctanh(np.clip(r, -0.999999, 0.999999)), 1 / np.sqrt(n - 3)
    return r, np.tanh(z - 1.645 * se), np.tanh(z + 1.645 * se), n


def slope(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
    return float((x * y).sum() / (x * x).sum()) if (x * x).sum() > 0 else np.nan


def demean(d: pd.DataFrame, col: str) -> pd.Series:
    v = np.log(d[col])
    return v - v.groupby(d["farm"]).transform("mean")


def farm_years(fa: pd.DataFrame, value: pd.Series) -> pd.DataFrame:
    """Farm x year table of one field value (indexed by field) and the matched statistic, with anomalies."""
    d = fa.assign(F=fa["field"].map(value)).dropna(subset=["F", "stat_matched"])
    d = d[d["F"] > 0]
    g = d.groupby(["group", "farm", "year"]).agg(F=("F", "mean"), R=("stat_matched", "mean"), n=("field", "size"),
                                                  units=("adm_id", "nunique")).reset_index()
    g = g[g.groupby(["group", "farm"])["year"].transform("nunique") >= 2].copy()
    for v in ("F", "R"):   # log ratio to the farm's own years (farm within group)
        lv = np.log(g[v])
        g[f"a{v}"] = lv - lv.groupby([g["group"], g["farm"]]).transform("mean")
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="cv_1d_aug_fz")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_region_vs_field.md"))
    args = ap.parse_args()
    paths = load_paths()
    work = paths["work_dir"]
    fa = pd.read_parquet(work / "cybench" / "field_adm.parquet")
    fa = fa[fa["cy_crop"].notna()].copy()
    fa["group"] = fa["country"] + " " + fa["crop"]
    fields = pd.read_parquet(work / "fields.parquet", columns=["field", "yield_mean"]).set_index("field")["yield_mean"]
    rep = pd.read_parquet(work / "lstm" / "field_audit.parquet", columns=["reported"])["reported"].dropna()
    groups = sorted(fa["group"].unique())
    tabs = {"map": farm_years(fa, fields), "reported": farm_years(fa, rep)}

    L = ["# CY-Bench region vs field yield", "",
         f"Generated {date.today()} by `scripts/cybench/03_region_vs_field.py` (plan `.claude/plans/cybench.md`, step 3). "
         "Our corn and wheat field-years in Argentina, Brazil and Germany against the CY-Bench statistic of their admin "
         "unit for the matching season (`docs/cybench_overlap.md`: AR wheat and BR maize shifted by one year). "
         "Compared per farm × year, as log ratios to the same farm's own years (method in the script docstring). "
         "Map = mean of the yield map (our label), reported = field yield from the raw metadata. Only ratios, "
         "correlations and slopes. Few farms and years per group: the intervals are wide, read them as indications.", ""]

    # ------------------------------------------------------------------------------------- A. level
    L += ["## A. Field yield relative to the region", "",
          "Ratio field yield / regional statistic of the same season, per field-year: median (p10–p90). Fields of "
          "commercial farms are expected above the regional mean; a ratio that drifts over the years points at one of "
          "the two series.", "",
          "| group | field-years | farms | units | map / statistic | reported / statistic | map / statistic by year "
          "| reported / statistic by year |", "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        d = fa[fa["group"] == g].dropna(subset=["stat_matched"])
        rm = d["field"].map(fields) / d["stat_matched"]
        rr = d["field"].map(rep) / d["stat_matched"]
        by = rm.groupby(d["year"]).median()
        byr = rr.groupby(d["year"]).median().dropna()
        L.append(f"| {g} | {len(d)} | {d['farm'].nunique()} | {d['adm_id'].nunique()} | {fmt(rm.median())} "
                 f"({fmt(rm.quantile(.1))}–{fmt(rm.quantile(.9))}) | {fmt(rr.median())} "
                 f"({fmt(rr.quantile(.1))}–{fmt(rr.quantile(.9))}) | "
                 + ", ".join(f"{y}: {v:.2f}" for y, v in by.items()) + " | "
                 + ", ".join(f"{y}: {v:.2f}" for y, v in byr.items()) + " |")
    L.append("")

    # ------------------------------------------------------------------------------------- B. year anomalies
    L += ["## B. Do the year anomalies agree?", "",
          "a(F), a(R): log ratio of the farm-year's field yield and regional statistic to the farm's own mean over its "
          "years (farms with ≥ 2 years). *farm-year r* pooled over the farm-years of the group (90 % CI); *slope* of "
          "a(F) on a(R); *year r*: over the years, mean a(F) vs mean a(R) of the year; *same sign*: share of the "
          "years where both year means have the same sign. SD columns: spread of the anomalies (log ≈ relative). "
          "The CI treats farm-years as independent, but the farm-years of one year share its weather and often its "
          "unit, so the effective n is nearer the number of years: the CI is too narrow; *year r* (n = years) is the "
          "honest but very noisy counterpart.", "",
          "| group | target | farm-years | farms | years | farm-year r [90 % CI] | slope | year r | same sign | "
          "SD a(F) | SD a(R) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    yearly = {}
    for g in groups:
        for t, tab in tabs.items():
            d = tab[tab["group"] == g]
            if d.empty:
                continue
            r, lo, hi, n = corr_ci(d["aF"].to_numpy(), d["aR"].to_numpy())
            ym = d.groupby("year")[["aF", "aR"]].mean()
            yr = corr_ci(ym["aF"].to_numpy(), ym["aR"].to_numpy())[0]
            same = (np.sign(ym["aF"]) == np.sign(ym["aR"])).mean()
            yearly[(g, t)] = ym
            L.append(f"| {g} | {t} | {n} | {d['farm'].nunique()} | {len(ym)} | {fmt(r)} [{fmt(lo)}, {fmt(hi)}] | "
                     f"{fmt(slope(d['aR'].to_numpy(), d['aF'].to_numpy()))} | {fmt(yr)} | {same:.0%} | "
                     f"{fmt(d['aF'].std(), '.3f')} | {fmt(d['aR'].std(), '.3f')} |")
    # the year matching of step 2 checked on our own fields: CY-Bench year = our year + k
    y = pd.read_parquet(work / "cybench" / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield"])
    y = y[y["yield"] > 0]
    st = y.set_index(["crop", "country", "adm_id", "harvest_year"])["yield"]
    st = st[~st.index.duplicated()]
    L += ["", "Check of the year matching of step 2 on our own fields (map target): farm-year r (n) and year r when "
          "a field-year of year Y is compared with the CY-Bench statistic of Y + k. The matching used above "
          "(`stat_year`) is marked **bold**.", "",
          "| group | k = −1 | k = 0 | k = +1 |", "|---|---|---|---|"]
    lagrows = {}
    for k in (-1, 0, 1):
        f = fa.copy()
        f["stat_matched"] = st.reindex(pd.MultiIndex.from_arrays(
            [f["cy_crop"], f["cy_country"], f["adm_id"], f["year"] + k])).to_numpy()
        t = farm_years(f, fields)
        for g, d in t.groupby("group"):
            r, _, _, n = corr_ci(d["aF"].to_numpy(), d["aR"].to_numpy())
            ym = d.groupby("year")[["aF", "aR"]].mean()
            lagrows.setdefault(g, {})[k] = f"{fmt(r)} ({n}), year r {fmt(corr_ci(ym['aF'].to_numpy(), ym['aR'].to_numpy())[0])}"
    used = (fa["stat_year"] - fa["year"]).groupby(fa["group"]).first()
    for g in groups:
        L.append(f"| {g} | " + " | ".join(("**" + lagrows[g].get(k, "–") + "**") if int(used[g]) == k
                                          else lagrows[g].get(k, "–") for k in (-1, 0, 1)) + " |")
    L += ["", "Year means (map target): mean a(F) / mean a(R) per year, in % (100 × log ratio):", "",
          "| group | " + " | ".join(str(y) for y in range(2016, 2025)) + " |", "|---|" + "---|" * 9]
    for g in groups:
        ym = yearly.get((g, "map"))
        if ym is None:
            continue
        L.append(f"| {g} | " + " | ".join(f"{100 * ym.loc[y, 'aF']:+.0f} / {100 * ym.loc[y, 'aR']:+.0f}"
                                          if y in ym.index else "" for y in range(2016, 2025)) + " |")
    L.append("")

    # ------------------------------------------------------------------------------------- C. model miss
    run = work / "lstm" / "runs" / args.config
    dirs = cv.fold_dirs(run)
    L += [f"## C. Does the region explain what `{args.config}` misses?", "",
          f"CV test predictions of `{args.config}` ({len(dirs)} folds, ensemble), field-years of the CV years with a "
          "matched statistic. miss = log(observed / predicted) per farm-year, demeaned by farm like a(F) (the farm's "
          "constant bias removed, the year-level part kept). r(miss, a(R)) > 0: the model under-predicts the years that "
          "were good in the region. *r² share*: share of the farm-year miss variance that a(R) explains linearly. "
          "*year r*: over the years, the cell bias (log mean observed / mean predicted of the group's field-years "
          "in the year, no farm demeaning) vs the mean a(R) of the year.", "",
          "| group | target | farm-years | farms | years | r(miss, a(R)) [90 % CI] | r² share | slope | year r | "
          "SD miss |", "|---|---|---|---|---|---|---|---|---|---|"]
    if dirs:
        fp = cv.field_preds(dirs, "test")
        for t in ("map", "reported"):
            p = cv.to_target(fp, t) if t == "reported" else fp
            p = p.rename(columns={"field_year": "field"})[["field", "target", "pred"]]
            m = fa.merge(p, on="field").dropna(subset=["stat_matched"])
            m = m[(m["target"] > 0) & (m["pred"] > 0)]
            g_ = m.groupby(["group", "farm", "year"]).agg(obs=("target", "mean"), pred=("pred", "mean"),
                                                          R=("stat_matched", "mean")).reset_index()
            g_ = g_[g_.groupby(["group", "farm"])["year"].transform("nunique") >= 2].copy()
            g_["miss"] = np.log(g_["obs"] / g_["pred"])
            g_["miss"] -= g_.groupby(["group", "farm"])["miss"].transform("mean")
            g_["aR"] = g_.groupby("group", group_keys=False).apply(lambda x: demean(x, "R"))
            cells = m.groupby(["group", "year"]).agg(obs=("target", "mean"), pred=("pred", "mean"))
            cells["bias"] = np.log(cells["obs"] / cells["pred"])
            for g in groups:
                d = g_[g_["group"] == g]
                if len(d) < 4:
                    continue
                r, lo, hi, n = corr_ci(d["miss"].to_numpy(), d["aR"].to_numpy())
                ym = d.groupby("year")["aR"].mean()
                cb = cells.loc[g]["bias"].reindex(ym.index) if g in cells.index.get_level_values(0) else ym * np.nan
                yr = corr_ci(cb.to_numpy(), ym.to_numpy())[0]
                L.append(f"| {g} | {t} | {n} | {d['farm'].nunique()} | {len(ym)} | {fmt(r)} [{fmt(lo)}, {fmt(hi)}] | "
                         f"{fmt(r * r if np.isfinite(r) else np.nan)} | {fmt(slope(d['aR'].to_numpy(), d['miss'].to_numpy()))} "
                         f"| {fmt(yr)} | {fmt(d['miss'].std(), '.3f')} |")
    else:
        L.append(f"| – | no CV runs of {args.config} found | | | | | | | | |")
    L.append("")

    out_md = Path(args.out)
    out_md.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
