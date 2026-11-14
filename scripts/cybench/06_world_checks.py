"""CY-Bench checks before training on the whole world (plan .claude/plans/cybench.md; user, 2026-11-14: region models
train on all countries, so the checks of steps 1-2 are needed for every crop x country, not only AR / BR / DE).
Trains nothing.

    python -I scripts/cybench/06_world_checks.py      # -> docs/cybench_world_checks.md, <work_dir>/cybench/world_groups.parquet

A. Year alignment: the test of scripts/cybench/02_overlap.py on every crop x country: Pearson r of the within-unit
   anomaly of the statistic of harvest year H with that of the NDVI / fPAR season peak of the season ending in H + lag
   (season = 240 days before the unit's WorldCereal eos). Rule as in step 2: a lag != 0 only if it beats lag 0 by
   MIN_MARGIN for NDVI and fPAR alike. Status: clear (best r >= MIN_R for both), weak (signal below MIN_R: the lag
   stays 0: a weak signal never shifts), too few (fewer than 50 unit-years with >= 5 seasons per unit; lag 0).
   shift = -best lag: CY-Bench harvest_year = our year + shift. Second check for groups with a neighbour that shares
   their weather (NEIGHBOUR): r of the two national year anomalies (unit-demeaned, detrended) at the neighbour's
   year H - 1 / H / H + 1.
B. Data for world training: region-years with a statistic > 0 whose harvest year (after the shift) has a full input
   window (src/cybench.py years_with_inputs), regions, years.
C. Data errors: groups with only zeros; duplicate unit-years; removed = yield above a hard cap (CAP) or above HI x
   the unit's median over its years (units with >= 5 years); values below LO x the median are counted but kept (crop
   failures are real and carry the year signal). CY-Bench's own CROP_YIELD_RANGES is shown for comparison only (it
   cuts real high-yield regions, docs/cybench_inventory.md).
world_groups.parquet: crop, country, status, shift, best lag, r per lag, region-years, regions, years, flags; the
basis for the world region cube.
year_series.parquet (for the visualizer's Year shifts tab): per group and year the national anomaly of the statistic
(by CY-Bench harvest_year as delivered) and of the NDVI / fPAR season peak (by the calendar year the season ends):
unit-demeaned, mean over the units, linearly detrended, z-scored per series.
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
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

ov = importlib.import_module("02_overlap")
MIN_MARGIN = ov.MIN_MARGIN
MIN_R = 0.1
CAP = cb.CAP
LO, HI = cb.LO_RATIO, cb.HI_RATIO
CYB_RANGE = {"maize": 14.0, "wheat": 9.0}
OURS = {"AR", "BR", "DE"}
NEIGHBOUR = {("maize", "LS"): "ZA", ("maize", "PT"): "ES", ("wheat", "PT"): "ES", ("maize", "MG"): "MZ",
             ("maize", "MZ"): "ZA", ("maize", "AR"): "BR", ("wheat", "AR"): "BR"}


def national(y: pd.DataFrame, crop: str, cc: str) -> pd.Series:
    """National year anomaly: mean over units of the unit-demeaned yield, linearly detrended."""
    d = y[(y["crop"] == crop) & (y["country"] == cc) & (y["yield"] > 0)]
    s = (d["yield"] - d.groupby("adm_id")["yield"].transform("mean")).groupby(d["harvest_year"]).mean()
    return s - np.polyval(np.polyfit(s.index, s.to_numpy(), 1), s.index)


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_world_checks.md"))
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    cyb = work / "cybench"
    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield",
                                                        "crop_name"])
    y = y.dropna(subset=["harvest_year"])
    y["harvest_year"] = y["harvest_year"].astype(int)
    pairs = sorted(set(zip(y["crop"], y["country"])))

    print(f"year alignment for {len(pairs)} groups", flush=True)
    al = ov.alignment(cyb, pairs)
    rows = []
    for crop, cc in pairs:
        a = al[(al["crop"] == crop) & (al["country"] == cc)]
        r = a.pivot(index="lag", columns="var", values="r") if len(a) else pd.DataFrame()
        rec = {"crop": crop, "country": cc}
        for v in ("ndvi", "fpar"):
            for g in ov.LAGS:
                rec[f"{v}_{g:+d}"] = r.loc[g, v] if g in r.index and v in r.columns else np.nan
        rec["unit_years_test"] = a["n"].max() if len(a) else 0
        if r.shape != (3, 2) or r.isna().any().any():
            rec.update(status="too few", lag=0)
        else:
            clear = [g for g in ov.LAGS if g != 0 and (r.loc[g] - r.loc[0] >= MIN_MARGIN).all()]
            lag = max(clear, key=lambda g: r.loc[g].mean()) if clear else 0
            status = "clear" if (r.loc[lag] >= MIN_R).all() else "weak"
            rec.update(lag=lag if status == "clear" else 0, status=status, lag_signal=lag)
        rec["shift"] = -rec["lag"]
        rows.append(rec)
    G = pd.DataFrame(rows)

    # ---------------------------------------------------------------------------------------------- B / C
    yrs = cb.years_with_inputs()
    q = []
    for g in G.itertuples():
        d = y[(y["crop"] == g.crop) & (y["country"] == g.country)].copy()
        d["year"] = d["harvest_year"] - g.shift
        pos = d[d["yield"] > 0]
        dup = int(pos.duplicated(["adm_id", "harvest_year"], keep=False).sum())
        med = pos.groupby("adm_id")["yield"].transform("median")
        nyr = pos.groupby("adm_id")["harvest_year"].transform("nunique")
        ratio = pos["yield"] / med
        bad = (pos["yield"] > CAP[g.crop]) | ((nyr >= 5) & (ratio > HI))
        use = pos[pos["year"].between(yrs.start, yrs.stop - 1) & ~bad]
        use = use.drop_duplicates(["adm_id", "year"])
        q.append({"rows": len(d), "zeros": int((d["yield"] <= 0).sum()), "only_zeros": bool(len(pos) == 0),
                  "duplicates": dup, "cap": int((pos["yield"] > CAP[g.crop]).sum()),
                  "high": int(((nyr >= 5) & (ratio > HI)).sum()), "low_kept": int(((nyr >= 5) & (ratio < LO)).sum()),
                  "cybench_bound": int((pos["yield"] > CYB_RANGE[g.crop]).sum()),
                  "region_years": len(use), "regions": use["adm_id"].nunique(), "years": use["year"].nunique(),
                  "first": use["year"].min() if len(use) else np.nan, "last": use["year"].max() if len(use) else np.nan,
                  "cv_years": int(use["year"].isin(range(2018, 2024)).groupby(use["year"]).any().sum()) if len(use) else 0})
    G = pd.concat([G, pd.DataFrame(q)], axis=1)
    G.to_parquet(cyb / "world_groups.parquet", index=False)

    print("national year series", flush=True)
    ser = []
    for g in G[G["status"] != "too few"].itertuples():
        parts = {"stat": national(y, g.crop, g.country)}
        for v in ("ndvi", "fpar"):
            pk = ov.season_peaks(cyb, g.crop, g.country, v)
            a = (pk["peak"] - pk.groupby("adm_id")["peak"].transform("mean")).groupby(pk["season"]).mean()
            parts[v] = a - np.polyval(np.polyfit(a.index, a.to_numpy(), 1), a.index)
        for name, sr in parts.items():
            z = (sr - sr.mean()) / sr.std()
            ser.append(pd.DataFrame({"crop": g.crop, "country": g.country, "series": name,
                                     "year": z.index.astype(int), "z": z.to_numpy()}))
    pd.concat(ser, ignore_index=True).to_parquet(cyb / "year_series.parquet", index=False)

    # ---------------------------------------------------------------------------------------------- report
    L = ["# CY-Bench checks for training on the whole world", "",
         f"Generated {date.today()} by `scripts/cybench/06_world_checks.py` (plan `.claude/plans/cybench.md`). All "
         f"{len(G)} crop × country groups of CY-Bench v1.10. Per group table in `<work_dir>/cybench/world_groups.parquet`. "
         "Trains nothing.", ""]
    st = G["status"].value_counts()
    sh = G[G["shift"] != 0]
    usable = G[(G["region_years"] > 0)]
    L += ["## Summary", "",
          f"- Year alignment: {int(st.get('clear', 0))} groups clear, {int(st.get('weak', 0))} weak (signal below "
          f"r = {MIN_R}, lag 0 kept by default), {int(st.get('too few', 0))} too few unit-years for the test.",
          "- Shifted (CY-Bench `harvest_year` = our year + shift; clear signals only): "
          + (", ".join(f"{r.crop} {r.country} ({r.shift:+d})" for r in sh.itertuples()) or "none") + ". Weak "
          "signals pointing to another lag (not applied): "
          + (", ".join(f"{r.crop} {r.country} (lag {int(r.lag_signal):+d})" for r in G[(G['status'] == 'weak')
                                                                                      & (G['lag_signal'] != 0)].itertuples())
             or "none") + ".",
          f"- Usable for world training: {len(usable)} groups, {int(usable['region_years'].sum())} region-years "
          f"(harvest years {yrs.start}–{yrs.stop - 1}, yield > 0, flagged values removed), "
          f"{int(usable['regions'].sum())} region series; by crop: "
          + ", ".join(f"{c} {int(d['region_years'].sum())} ({len(d)} groups)" for c, d in usable.groupby("crop")) + ".",
          "- Left out: " + (", ".join(f"{r.crop} {r.country}" for r in G[G["region_years"] == 0].itertuples()) or "none")
          + " (no usable region-year).",
          f"- Removed: {int(G['cap'].sum())} values above the hard cap (maize {CAP['maize']:.0f}, wheat "
          f"{CAP['wheat']:.0f} t/ha) and {int(G['high'].sum())} above {HI} × the unit's median (overlap possible). "
          f"Kept: {int(G['low_kept'].sum())} below {LO} × the median (crop failures). CY-Bench's bound would cut "
          f"{int(G['cybench_bound'].sum())}.", ""]

    L += ["## A. Year alignment", "",
          "r of the within-unit anomalies (statistic vs season peak) at lag −1 / 0 / +1; lag −1 = the statistic belongs "
          "to the season that ended the calendar year before its `harvest_year` (shift +1). **Bold** = the lag used. "
          "Southern-hemisphere and late-harvest groups are where shifts are expected.", "",
          "| crop | country | NDVI r −1 / 0 / +1 | fPAR r −1 / 0 / +1 | unit-years | status | shift |",
          "|---|---|---|---|---|---|---|"]
    for r in G.sort_values(["status", "crop", "country"]).itertuples():
        def cell(v: str) -> str:
            vals = [fmt(G.loc[r.Index, f"{v}_{g:+d}"]) for g in ov.LAGS]
            return " / ".join(f"**{x}**" if g == r.lag else x for g, x in zip(ov.LAGS, vals))
        L.append(f"| {r.crop} | {'**' + r.country + '**' if r.country in OURS else r.country} | {cell('ndvi')} | "
                 f"{cell('fpar')} | {int(r.unit_years_test)} | {r.status} | {r.shift:+d} |")
    L.append("")

    L += ["Neighbour check (national year anomalies, unit-demeaned and detrended, all years): r of the group's year H "
          "with the neighbour's year H − 1 / H / H + 1. A shift +1 of the group should show as the best r at H − 1 "
          "(its statistic belongs to the season before), −1 at H + 1. The neighbour's own lag must be 0.", "",
          "| crop | group | neighbour | r at H − 1 / H / H + 1 | years | shift of the group |", "|---|---|---|---|---|---|"]
    gi = G.set_index(["crop", "country"])
    for (c, a), b in NEIGHBOUR.items():
        A, B = national(y, c, a), national(y, c, b)
        rr = []
        for k in (-1, 0, 1):
            j = pd.concat([A, B.rename(lambda h: h - k)], axis=1, join="inner").dropna()
            rr.append(j.corr().iloc[0, 1] if len(j) > 3 else np.nan)
        n = len(pd.concat([A, B], axis=1, join="inner").dropna())
        L.append(f"| {c} | {a} | {b} (shift {int(gi.loc[(c, b), 'shift']):+d}) | {' / '.join(fmt(v) for v in rr)} | "
                 f"{n} | {int(gi.loc[(c, a), 'shift']):+d} |")
    L.append("")

    L += ["## B. Data for world training and C. data errors", "",
          f"*region-years*: yield > 0, harvest year (after the shift) in {yrs.start}–{yrs.stop - 1}, flagged values "
          "removed, duplicates collapsed. *CV years*: how many of 2018–2023 have data. Flags count all years.", "",
          "| crop | country | region-years | regions | years | first–last | CV years | zeros | duplicates | "
          f"> cap | > {HI} × median (removed) | < {LO} × median (kept) | > CY-Bench bound |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in G.sort_values(["crop", "region_years"], ascending=[True, False]).itertuples():
        L.append(f"| {r.crop} | {'**' + r.country + '**' if r.country in OURS else r.country} | {r.region_years} | "
                 f"{r.regions} | {r.years} | {fmt(r.first, '.0f')}–{fmt(r.last, '.0f')} | {r.cv_years} | "
                 f"{r.zeros}{' (all)' if r.only_zeros else ''} | {r.duplicates} | {r.cap} | {r.high} | {r.low_kept} | "
                 f"{r.cybench_bound} |")
    L.append("")
    out = Path(args.out)
    out.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
