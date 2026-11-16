"""Does the coarse MODIS NDVI lose the yield signal where the crop covers little of the unit? (plan
.claude/plans/cybench.md; user, 2026-11-15, after the data audit: CY-Bench NDVI is a ~5 km MOD09CMG pixel mix averaged
over the WorldCereal mask, so a value need not show the crop.) Trains nothing.

    python -I scripts/cybench/08_crop_share.py      # -> docs/cybench_crop_share.md, <work_dir>/cybench/crop_share_*.parquet

Per region-year: the season peak (max) and season mean of NDVI and fPAR over the SEASON_DAYS before the unit's
WorldCereal eos in our harvest year (as the year test of 02_overlap.py), next to the statistic (labels of
src/cybench.py, shifts and cleaning applied; values equal to the unit's year before dropped: they carry no year
signal, docs/cybench_data_audit.md). Units with >= MIN_YEARS years: every series linearly detrended within the unit
and z-scored. Units split by crop share (WorldCereal crop area / unit area) into quintiles within their group; r =
pooled correlation of the yield anomaly with the input anomaly over the units of a quintile.
Reading: if r rises with the crop share, the mixed pixels cost signal; fPAR (500 m, JRC-smoothed) is the contrast with
a finer, cleaner product over the same mask.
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

SEASON_DAYS = 240
MIN_YEARS = 10
N_Q = 5
VARS = ["ndvi_max", "ndvi_mean", "fpar_max", "fpar_mean"]
ABS_BINS = [0, 1, 5, 15, 30, 100]     # crop share bins (%) for the pooled view over all groups
OURS = {"AR", "BR", "DE"}


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def season_stats(cyb: Path, crop: str, cc: str, var: str, cal: pd.Series) -> pd.DataFrame:
    """Max and mean of `var` over the SEASON_DAYS before eos, per unit and season-end year (seasons cut by the
    series ends dropped)."""
    ts = pd.read_parquet(cyb / var / f"{crop}_{cc}.parquet", columns=["adm_id", "date", var])
    ts = ts[ts["adm_id"].isin(cal.index)]
    d = pd.to_datetime(ts["date"])
    eos = ts["adm_id"].map(cal).round().astype(int).to_numpy()
    doy = d.dt.dayofyear.to_numpy()
    end_year = d.dt.year.to_numpy() + (doy > eos)
    end = pd.to_datetime(pd.DataFrame({"year": end_year, "month": 1, "day": 1})) + pd.to_timedelta(eos - 1, unit="D")
    keep = (end - d).dt.days.to_numpy() < SEASON_DAYS
    s = pd.DataFrame({"adm_id": ts["adm_id"].to_numpy()[keep], "year": end_year[keep], "v": ts[var].to_numpy()[keep]})
    n = s.groupby(["adm_id", "year"])["v"].agg(["max", "mean", "size"])
    n = n[n["size"] >= n["size"].median() * 0.9]
    return n[["max", "mean"]].rename(columns=lambda c: f"{var}_{c}").reset_index()


def unit_anomalies(d: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Linear detrend within the unit and z-score by the unit's residual SD."""
    out = d.copy()
    for c in cols:
        def f(g):
            x, v = g["year"].to_numpy(float), g[c].to_numpy(float)
            r = v - np.polyval(np.polyfit(x, v, 1), x)
            return pd.Series(r / (r.std() + 1e-12), index=g.index)
        out[c] = d.groupby("adm_id", group_keys=False)[["year", c]].apply(f)
    return out


def pooled_r(d: pd.DataFrame, v: str) -> float:
    return float(np.corrcoef(d["yield"], d[v])[0, 1]) if len(d) > 10 else np.nan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_crop_share.md"))
    args = ap.parse_args()
    cyb = load_paths()["work_dir"] / "cybench"
    lab = cb.labels(cyb, None, clean=True).sort_values(["crop", "country", "adm_id", "year"])
    rep = ((lab["adm_id"] == lab["adm_id"].shift()) & (lab["year"] == lab["year"].shift() + 1)
           & np.isclose(lab["yield"], lab["yield"].shift()))
    lab = lab[~rep.to_numpy()]
    cal = pd.read_parquet(cyb / "crop_calendar.parquet").drop_duplicates(["crop", "country", "adm_id"])
    cm = pd.read_parquet(cyb / "crop_mask.parquet").drop_duplicates(["crop", "country", "adm_id"])
    loc = pd.read_parquet(cyb / "location.parquet").drop_duplicates(["crop", "country", "adm_id"])

    units, cells = [], []
    for (crop, cc), y in lab.groupby(["crop", "country"]):
        c = cal[(cal["crop"] == crop) & (cal["country"] == cc)].set_index("adm_id")["eos"].dropna()
        if c.empty:
            continue
        d = y
        for var in ("ndvi", "fpar"):
            d = d.merge(season_stats(cyb, crop, cc, var, c), on=["adm_id", "year"])
        n = d.groupby("adm_id")["year"].transform("size")
        d = d[n >= MIN_YEARS]
        if d["adm_id"].nunique() < 2 * N_Q:
            continue
        a = unit_anomalies(d, ["yield"] + VARS)
        share = cm[(cm["crop"] == crop) & (cm["country"] == cc)].set_index("adm_id")["crop_area_percentage"]
        u = pd.DataFrame({"adm_id": a["adm_id"].unique()})
        u["share"] = u["adm_id"].map(share)
        u = u.dropna(subset=["share"])
        u["q"] = pd.qcut(u["share"].rank(method="first"), N_Q, labels=False) + 1
        a = a.merge(u, on="adm_id")
        for aid, g in a.groupby("adm_id"):
            rec = {"crop": crop, "country": cc, "adm_id": aid, "share": g["share"].iloc[0], "q": g["q"].iloc[0],
                   "years": len(g)}
            rec.update({f"r_{v}": pooled_r(g, v) if len(g) >= MIN_YEARS else np.nan for v in VARS})
            units.append(rec)
        rec = {"crop": crop, "country": cc, "units": u["adm_id"].nunique(), "rows": len(a),
               "share_med": u["share"].median()}
        for v in VARS:
            rec[f"r_{v}"] = pooled_r(a, v)
            for q in range(1, N_Q + 1):
                rec[f"r_{v}_q{q}"] = pooled_r(a[a["q"] == q], v)
        for q in range(1, N_Q + 1):
            rec[f"share_q{q}"] = u.loc[u["q"] == q, "share"].median()
        cells.append(rec)
        a["bin"] = pd.cut(a["share"], ABS_BINS, include_lowest=True)
        a["crop"], a["country"] = crop, cc
        cells[-1]["_anoms"] = a[["crop", "country", "adm_id", "year", "share", "bin", "yield"] + VARS]
        print(f"{crop} {cc}: {u['adm_id'].nunique()} units, r ndvi_max {rec['r_ndvi_max']:.2f}", flush=True)

    anoms = pd.concat([c.pop("_anoms") for c in cells], ignore_index=True)
    G = pd.DataFrame(cells)
    U = pd.DataFrame(units)
    G["europe"] = G["country"].isin(cb.EUROPE)
    G.to_parquet(cyb / "crop_share_groups.parquet", index=False)
    U.to_parquet(cyb / "crop_share_units.parquet", index=False)

    # pooled over all groups by absolute crop share (anomalies are z-scores within units, so groups are comparable)
    B = []
    for b, g in anoms.groupby("bin", observed=True):
        rec = {"bin": str(b), "units": g["adm_id"].nunique(), "rows": len(g),
               "europe_units": g.loc[g["country"].isin(cb.EUROPE), "adm_id"].nunique()}
        rec.update({f"r_{v}": pooled_r(g, v) for v in VARS})
        eu = g[g["country"].isin(cb.EUROPE)]
        rec.update({f"eu_r_{v}": pooled_r(eu, v) for v in VARS})
        B.append(rec)
    B = pd.DataFrame(B)
    B.to_parquet(cyb / "crop_share_bins.parquet", index=False)
    write_report(Path(args.out), G, B)


def write_report(out: Path, G: pd.DataFrame, B: pd.DataFrame) -> None:
    G = G.assign(order=np.where(G["europe"], 0, np.where(G["country"].isin(OURS), 1, 2))).sort_values(
        ["order", "rows"], ascending=[True, False])
    eu = G[G["europe"]]

    def d15(g: pd.DataFrame, v: str) -> pd.Series:
        return g[f"r_{v}_q{N_Q}"] - g[f"r_{v}_q1"]

    L = ["# CY-Bench: crop share vs the NDVI / fPAR yield signal", "",
         f"Generated {date.today()} by `scripts/cybench/08_crop_share.py` (plan `.claude/plans/cybench.md`). Question "
         "(user, 2026-11-15): the CY-Bench NDVI is a ~5 km MODIS pixel mix averaged over the WorldCereal crop mask, so "
         "is the yield signal lost where the crop covers little of the unit? Trains nothing.", "",
         f"Per region-year: season peak (*max*) and *mean* of NDVI / fPAR over the {SEASON_DAYS} days before the "
         "unit's WorldCereal eos in our harvest year; the statistic with shifts and cleaning, values equal to the "
         f"unit's year before dropped. Units with ≥ {MIN_YEARS} years; every series detrended within the unit and "
         "z-scored. *r* = pooled correlation of the yield anomaly with the input anomaly. *Crop share* = WorldCereal "
         f"crop area / unit area; Q1–Q{N_Q} = crop-share quintiles of the units within the group. fPAR (500 m, "
         "smoothed by the JRC) is the contrast: same mask, finer and cleaner pixels.", "",
         "Caveats: units with little crop may also have less reliable statistics (small production, estimates), so a "
         "lower r there is not only the NDVI's fault; the fPAR column helps to separate the two (both inputs share "
         "the label). The season window (240 days before eos) of southern cereals also holds the summer crop.", "",
         "## Summary", ""]
    for name, g in (("Europe", eu), ("all groups", G)):
        L.append(f"- {name} ({len(g)} groups): median r NDVI max {fmt(g['r_ndvi_max'].median())}, NDVI mean "
                 f"{fmt(g['r_ndvi_mean'].median())}, fPAR max {fmt(g['r_fpar_max'].median())}, fPAR mean "
                 f"{fmt(g['r_fpar_mean'].median())}. Q{N_Q} − Q1 (high − low crop share), median over groups: NDVI "
                 f"max {fmt(d15(g, 'ndvi_max').median(), '+.2f')} (higher in {int((d15(g, 'ndvi_max') > 0).sum())} / "
                 f"{len(g)}), NDVI mean {fmt(d15(g, 'ndvi_mean').median(), '+.2f')}, fPAR max "
                 f"{fmt(d15(g, 'fpar_max').median(), '+.2f')}, fPAR mean {fmt(d15(g, 'fpar_mean').median(), '+.2f')}.")
    L += ["", "## Pooled over all groups by crop share", "",
          "r over all region-years whose unit falls in the crop-share bin (z-scored anomalies, so groups mix fairly); "
          "Europe only in the right half.", "",
          "| crop share | units (Europe) | region-years | NDVI max | NDVI mean | fPAR max | fPAR mean | EU NDVI max | "
          "EU NDVI mean | EU fPAR max | EU fPAR mean |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in B.itertuples():
        L.append(f"| {r.bin} % | {r.units} ({r.europe_units}) | {r.rows} | {fmt(r.r_ndvi_max)} | {fmt(r.r_ndvi_mean)} "
                 f"| {fmt(r.r_fpar_max)} | {fmt(r.r_fpar_mean)} | {fmt(r.eu_r_ndvi_max)} | {fmt(r.eu_r_ndvi_mean)} | "
                 f"{fmt(r.eu_r_fpar_max)} | {fmt(r.eu_r_fpar_mean)} |")
    L += ["", "## Per group", "",
          f"r per crop-share quintile (Q1 lowest … Q{N_Q} highest; median crop share of Q1 / Q{N_Q} in brackets) for "
          "the NDVI and fPAR season peak; *all* = all units of the group.", "",
          "| group | units | crop share Q1 / Q5 (%) | NDVI max all | NDVI max Q1 … Q5 | fPAR max all | fPAR max Q1 … Q5 "
          "| NDVI mean all | fPAR mean all |", "|---|---|---|---|---|---|---|---|---|"]
    for r in G.itertuples():
        q = lambda v: " / ".join(fmt(getattr(r, f"r_{v}_q{i}")) for i in range(1, N_Q + 1))  # noqa: E731
        cname = f"**{r.country}**" if r.country in OURS else r.country
        L.append(f"| {r.crop} {cname} | {r.units} | {fmt(r.share_q1, '.1f')} / {fmt(r.share_q5, '.1f')} | "
                 f"{fmt(r.r_ndvi_max)} | {q('ndvi_max')} | {fmt(r.r_fpar_max)} | {q('fpar_max')} | "
                 f"{fmt(r.r_ndvi_mean)} | {fmt(r.r_fpar_mean)} |")
    out.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
