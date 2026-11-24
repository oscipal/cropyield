"""CY-Bench national yields vs FAOSTAT, year by year (user, 2026-11-18: "mach 2 und dann 1": an independent statistic
in absolute numbers, to see reading / unit / year errors directly in t/ha). Trains nothing (~1 min).

    python -I scripts/cybench/11_faostat.py   # -> docs/cybench_faostat.md, <work_dir>/cybench/faostat_{years,groups}.parquet

FAOSTAT QCL bulk file (Production_Crops_Livestock_E_All_Data_(Normalized).csv, downloaded 2026-11-18 from
bulks-faostat.fao.org into <work_dir>/faostat/raw/): maize (item 56) and wheat (15), area harvested, production, yield,
per country and year. FAOSTAT's year is the calendar year in which the harvest (or its bulk) falls, i.e. our year.
CY-Bench national per CY-Bench harvest_year as delivered (09's shift_national.parquet): production / area summed over
the regions that report both (production-weighted yield), else the mean regional yield (marked; not comparable in
level). Per lag k the CY-Bench year H is matched with FAOSTAT year H + k: k = -1 means CY-Bench stores the season one
year late (shift +1), as in 09. Per lag: r of the year-to-year change of log yield (independent of level and of a
partial coverage), the median |difference| of the level, the share of years within 2 % (the same statistic), and the
coverage = CY-Bench production / FAOSTAT production. Best lag by the change r; compared with 09's verdict.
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

M49 = {"AO": 24, "AR": 32, "AT": 40, "AU": 36, "BE": 56, "BF": 854, "BG": 100, "BR": 76, "CN": 156, "CZ": 203, "DE": 276,
       "DK": 208, "EE": 233, "EL": 300, "ES": 724, "ET": 231, "FI": 246, "FR": 250, "HR": 191, "HU": 348, "IE": 372,
       "IN": 356, "IT": 380, "LS": 426, "LT": 440, "LV": 428, "MG": 450, "ML": 466, "MW": 454, "MX": 484, "MZ": 508,
       "NE": 562, "NL": 528, "PL": 616, "PT": 620, "RO": 642, "SE": 752, "SK": 703, "SN": 686, "TD": 148, "US": 840,
       "ZA": 710, "ZM": 894}
ITEM = {56: "maize", 15: "wheat"}
ELEMENT = {5312: "area", 5510: "production", 5412: "yield"}
LAGS = (-1, 0, 1)
FILE = "Production_Crops_Livestock_E_All_Data_(Normalized).csv"


def fao(work: Path) -> pd.DataFrame:
    """Maize / wheat area (ha), production (t) and yield (t/ha) per ISO2 country and year; cached as parquet."""
    out = work / "faostat" / "fao_maize_wheat.parquet"
    if out.exists():
        return pd.read_parquet(out)
    d = pd.read_csv(work / "faostat" / "raw" / FILE, usecols=["Area Code (M49)", "Item Code", "Element Code", "Year",
                                                                 "Unit", "Value", "Flag"], encoding="latin-1",
                    dtype={"Area Code (M49)": str})
    d = d[d["Item Code"].isin(ITEM) & d["Element Code"].isin(ELEMENT) & (d["Year"] >= 1995)].copy()
    d["m49"] = d["Area Code (M49)"].str.strip("'").astype(int)
    iso = {v: k for k, v in M49.items()}
    d = d[d["m49"].isin(iso)]
    d["country"], d["crop"], d["el"] = d["m49"].map(iso), d["Item Code"].map(ITEM), d["Element Code"].map(ELEMENT)
    units = d.groupby("el")["Unit"].unique()
    print("FAOSTAT units:", units.to_dict())
    w = d.pivot_table(index=["crop", "country", "Year"], columns="el", values="Value", aggfunc="first").reset_index()
    w = w.rename(columns={"Year": "year"})
    w["yield_fao"] = w["production"] / w["area"]          # t/ha, independent of the yield element's unit
    flags = d[d["el"] == "production"].set_index(["crop", "country", "Year"])["Flag"]
    w["flag"] = [flags.get((c, k, y), "") for c, k, y in zip(w["crop"], w["country"], w["year"])]
    w.to_parquet(out, index=False)
    return w


def dlog(s: pd.Series) -> pd.Series:
    """Year-to-year change of log yield over consecutive years."""
    s = s.sort_index()
    d = np.log(s).diff()
    return d[s.index.to_series().diff() == 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_faostat.md"))
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    cyb = work / "cybench"
    F = fao(work)
    N = pd.read_parquet(cyb / "shift_national.parquet")
    V = pd.read_parquet(cyb / "shift_groups.parquet").set_index(["crop", "country"])
    in_use = cb.year_shifts(cyb)
    yrs = cb.years_with_inputs()
    rows, Ys = [], []
    for (c, k), n in N.groupby(["crop", "country"]):
        f = F[(F["crop"] == c) & (F["country"] == k)].set_index("year")
        if f.empty:
            continue
        n = n.set_index("harvest_year").sort_index()
        n = n[(n.index >= yrs.start - 2) & (n.index <= yrs.stop + 1)]
        weighted = n["yield_weighted"].notna().mean() > 0.5
        cy = n["yield_weighted"] if weighted else n["yield_mean"]
        cy = cy[cy > 0]
        rec = {"crop": c, "country": k, "weighted": weighted, "years": len(cy)}
        for L in LAGS:
            fy = f["yield_fao"].rename(lambda y: y - L)          # FAOSTAT year H + L shown at H
            j = pd.concat([cy.rename("cy"), fy.rename("fao")], axis=1, join="inner").dropna()
            j = j[j["fao"] > 0]
            if len(j) < 5:
                continue
            dj = pd.concat([dlog(j["cy"]), dlog(j["fao"])], axis=1).dropna()
            rec[f"r{L:+d}"] = dj.corr(method="spearman").iloc[0, 1] if len(dj) >= 4 else np.nan
            rel = j["cy"] / j["fao"] - 1
            rec[f"diff{L:+d}"] = rel.abs().median()
            rec[f"same{L:+d}"] = (rel.abs() < 0.02).mean()
            rec[f"n{L:+d}"] = len(j)
        r = {L: rec.get(f"r{L:+d}", np.nan) for L in LAGS}
        if all(np.isnan(v) for v in r.values()):
            continue
        same = {L: rec.get(f"same{L:+d}", np.nan) for L in LAGS}
        top = max((L for L in LAGS if not np.isnan(same[L])), key=lambda L: same[L])
        others = [v for L, v in same.items() if L != top and not np.isnan(v)]
        if same[top] >= 0.5 and (not others or same[top] - max(others) >= 0.25):
            best, how = top, "exact"          # the same statistic: most years within 2 % at one lag
        else:
            best, how = max((L for L in LAGS if not np.isnan(r[L])), key=lambda L: r[L]), "changes"
        rec["lag"], rec["shift_fao"], rec["how"] = best, -best, how
        others = [v for L, v in r.items() if L != best and not np.isnan(v)]
        rec["clear"] = bool(how == "exact" or (others and r[best] >= 0.5 and r[best] - max(others) >= 0.2))
        v = V.loc[(c, k)] if (c, k) in V.index else None
        rec["shift_09"] = int(v["shift"]) if v is not None else 0
        rec["status_09"] = v["status"] if v is not None else "–"
        rec["shift_in_use"] = int(in_use.get((c, k), 0))
        # coverage and level on our axis with the FAOSTAT shift
        fa = f.rename(lambda y: y + rec["shift_fao"])            # FAOSTAT shown at the CY-Bench year it matches
        j = pd.concat([n[["production", "area", "regions"]], cy.rename("cy"),
                       fa[["production", "area", "yield_fao", "flag"]].add_suffix("_f")], axis=1, join="inner")
        j = j[(j.index >= yrs.start + rec["shift_fao"]) & (j.index <= yrs.stop - 1 + rec["shift_fao"])]
        ratio = (j["production"] / j["production_f"]).median() if weighted else np.nan
        rec["kt"] = bool(ratio < 0.01)        # production in kt (AU), area in kha
        rec["coverage"] = ratio * 1000 if rec["kt"] else ratio
        rec["level"] = (j["cy"] / j["yield_fao_f"] - 1).median()
        rows.append(rec)
        for H, q in j.iterrows():
            Ys.append({"crop": c, "country": k, "harvest_year": int(H), "year": int(H - rec["shift_fao"]),
                       "cy": q["cy"], "fao": q["yield_fao_f"], "cov": q["production"] / q["production_f"] * (1000 if rec["kt"] else 1)
                       if weighted and q["production_f"] > 0 else np.nan, "flag": q["flag_f"],
                       "regions": q["regions"]})
    G = pd.DataFrame(rows)
    # recommendation: FAOSTAT where its lag is clear (the same statistic, or clearly correlated changes), else 09
    G["shift_final"] = [r.shift_fao if r.clear else (r.shift_09 if r.status_09 == "shifted" else 0)
                        for r in G.itertuples()]
    Y = pd.DataFrame(Ys)
    Y["diff"] = Y["cy"] / Y["fao"] - 1
    G.to_parquet(cyb / "faostat_groups.parquet", index=False)
    Y.to_parquet(cyb / "faostat_years.parquet", index=False)

    G["eu"] = G["country"].isin(cb.EUROPE)
    agree = G["shift_fao"] == G["shift_09"]
    f = lambda x, s=".2f": "–" if pd.isna(x) else format(x, s)
    L = ["# CY-Bench vs FAOSTAT", "",
         f"Generated {date.today()} by `scripts/cybench/11_faostat.py` (plan `.claude/plans/cybench.md`). User, "
         "2026-11-18: compare CY-Bench with an independent statistic in absolute numbers. FAOSTAT QCL (bulk file of "
         "2025-12-23, maize item 56, wheat item 15; yield = production / area harvested), whose year is the calendar "
         "year of the harvest. Trains nothing.", "",
         "Method: CY-Bench national yield per CY-Bench harvest_year as delivered (production / area summed over the "
         "reporting regions; the mean regional yield where production or area are missing, marked *mean*: level not "
         "comparable). Per lag k, CY-Bench year H vs FAOSTAT year H + k (k = −1: CY-Bench one year late, shift +1). "
         "*r* = Spearman correlation of the year-to-year change of log yield (insensitive to level, coverage and single "
         "outlier years); *diff* = median |CY-Bench / FAOSTAT − 1|; *same* = share of years within 2 %. Best lag: the "
         "lag where ≥ 50 % of the years are within 2 % and ≥ 25 points more than at the other lags (*exact*: the same "
         "statistic), else the lag with the highest r (*changes*, *clear* if r ≥ 0.5 and ≥ 0.2 above the other lags). "
         "Australia reports production in kt (coverage scaled). *coverage* = CY-Bench production / FAOSTAT production (median over the years, "
         "at the best lag); *level* = median CY-Bench / FAOSTAT yield − 1.", "",
         "## Summary", "",
         f"- {len(G)} groups compared; FAOSTAT's best lag agrees with the verdict of `docs/cybench_year_shifts.md` in "
         f"{int(agree.sum())}, clear FAOSTAT lags: {int(G['clear'].sum())}.",
         "- Shifted by FAOSTAT (clear): " + (", ".join(f"{r.crop} {r.country} ({r.shift_fao:+d})" for r in
                                                    G[G["clear"] & (G["shift_fao"] != 0)].itertuples()) or "none") + ".",
         "- FAOSTAT and 09 disagree: " + (", ".join(f"{r.crop} {r.country} (FAOSTAT {r.shift_fao:+d}{' clear' if r.clear else ''}, "
                                                     f"09 {r.shift_09:+d} {r.status_09})" for r in G[~agree].itertuples()) or "none") + ".",
         "- Recommended shifts (FAOSTAT where clear, else 09's verdict): " + ", ".join(
             f"{r.crop} {r.country} {r.shift_final:+d}" for r in G[G["shift_final"] != 0].itertuples()) + "; different "
         "from the shifts in use: " + (", ".join(f"{r.crop} {r.country} ({r.shift_in_use:+d} -> {r.shift_final:+d})"
                                         for r in G[G["shift_final"] != G["shift_in_use"]].itertuples()) or "none") + ".",
         "- Level off by > 15 % (weighted groups): " + (", ".join(f"{r.crop} {r.country} ({r.level:+.0%})" for r in
                                                            G[G["weighted"] & (G["level"].abs() > 0.15)].itertuples()) or "none") + ".", "",
         "## A. Year alignment and level per group", "",
         "| group | yield | r lag −1 / 0 / +1 | diff −1 / 0 / +1 | same −1 / 0 / +1 | FAOSTAT shift (by) | 09 verdict | in use "
         "| coverage | level |", "|---|---|---|---|---|---|---|---|---|---|"]
    order = G.sort_values(["eu", "crop", "country"], ascending=[False, True, True])
    for g in order.to_dict("records"):
        r = pd.Series(g)
        name = f"{r.crop} **{r.country}**" if r.eu else f"{r.crop} {r.country}"
        rr = " / ".join((f"**{f(g.get(f'r{x:+d}'))}**" if x == r.lag else f(g.get(f"r{x:+d}"))) for x in LAGS)
        dd = " / ".join(f(g.get(f"diff{x:+d}"), ".1%") for x in LAGS)
        ss = " / ".join(f(g.get(f"same{x:+d}"), ".0%") for x in LAGS)
        L.append(f"| {name} | {'weighted' if r.weighted else 'mean'} | {rr} | {dd} | {ss} | {r.shift_fao:+d}"
                 f" ({r.how}{', clear' if r.clear and r.how != 'exact' else ''}) | {r.shift_09:+d} ({r.status_09}) | {r.shift_in_use:+d} | "
                 f"{f(r.coverage, '.0%')} | {f(r.level, '+.0%')} |")
    L += ["", "**bold** = Europe; r in bold = best lag.", "",
          "## B. Years far from FAOSTAT", "",
          "Years (our axis, FAOSTAT's shift) where the CY-Bench national yield differs from FAOSTAT by more than 15 % "
          "beyond the group's median level difference (weighted groups only).", "",
          "| group | year | CY-Bench t/ha | FAOSTAT t/ha | diff | group median diff | coverage | regions | FAOSTAT flag |",
          "|---|---|---|---|---|---|---|---|---|"]
    lv = G.set_index(["crop", "country"])["level"]
    wt = G.set_index(["crop", "country"])["weighted"]
    for r in Y.sort_values(["crop", "country", "year"]).itertuples():
        if not wt.get((r.crop, r.country), False):
            continue
        base = lv.get((r.crop, r.country), 0)
        if abs((1 + r.diff) / (1 + base) - 1) > 0.15 and yrs.start <= r.year < yrs.stop:
            L.append(f"| {r.crop} {r.country} | {r.year} | {r.cy:.2f} | {r.fao:.2f} | {r.diff:+.0%} | {base:+.0%} | "
                     f"{f(r.cov, '.0%')} | {int(r.regions)} | {r.flag or '–'} |")
    # odd years of 10_odd_years.py vs FAOSTAT: does the independent statistic show the same break?
    odd_p = cyb / "odd_years.parquet"
    if odd_p.exists():
        Od = pd.read_parquet(odd_p)
        Od = Od[Od["odd"]].copy()
        V2 = V.reset_index()
        sh10 = {(r.crop, r.country): (r.shift if r.status != "too few" else r.shift_in_use) for r in V2.itertuples()}
        recs = []
        for r in Od.itertuples():
            fs = F[(F["crop"] == r.crop) & (F["country"] == r.country)].set_index("year")["yield_fao"].dropna()
            fs = fs[(fs.index >= yrs.start) & (fs.index < yrs.stop) & (fs > 0)]
            fa = np.nan
            if len(fs) >= 8 and r.year in fs.index:
                lf = np.log(fs)
                fa = float(np.expm1(lf[r.year] - np.polyval(np.polyfit(lf.index, lf.to_numpy(), 1), r.year)))
            H = r.year + sh10.get((r.crop, r.country), 0)
            y = Y[(Y["crop"] == r.crop) & (Y["country"] == r.country) & (Y["harvest_year"] == H)]
            d = float(y["diff"].iloc[0]) if len(y) else np.nan
            flag = F[(F["crop"] == r.crop) & (F["country"] == r.country) & (F["year"] == r.year)]["flag"]
            flag = flag.iloc[0] if len(flag) else ""
            base = lv.get((r.crop, r.country), 0.0)
            same_number = not np.isnan(d) and abs((1 + d) / (1 + base) - 1) < 0.03
            if same_number:
                fao_check = "same number"
            elif np.isnan(fa):
                fao_check = "no FAOSTAT"
            elif flag not in ("A", "X"):
                fao_check = f"FAOSTAT not official ({flag})"
            elif np.sign(fa) == np.sign(r.pct) and abs(fa) >= 0.5 * abs(r.pct):
                fao_check = "FAOSTAT agrees"
            else:
                fao_check = "FAOSTAT differs"
            if fao_check in ("same number", "FAOSTAT agrees"):
                verdict = "real"
            elif fao_check == "FAOSTAT differs":
                verdict = "conflict" if r.check == "explained" else "likely data error"
            else:
                verdict = "real" if r.check == "explained" else "open"
            recs.append({"crop": r.crop, "country": r.country, "year": int(r.year), "pct": r.pct, "check": r.check,
                         "fao_anomaly": fa, "fao_diff": d, "fao_flag": flag, "fao_check": fao_check, "verdict": verdict,
                         "hints": r.hints})
        OF = pd.DataFrame(recs)
        OF.to_parquet(cyb / "odd_years_fao.parquet", index=False)
        vc = OF["verdict"].value_counts()
        L += ["", "## C. Odd years of `docs/cybench_odd_years.md` vs FAOSTAT", "",
              "*FAOSTAT anomaly*: FAOSTAT's national yield of that year vs its own log-linear trend (2002–2023). "
              "*FAOSTAT agrees*: same direction and at least half the size of CY-Bench's anomaly. *diff*: CY-Bench / "
              "FAOSTAT − 1 in that year; *same number*: CY-Bench equals FAOSTAT within 3 % of the group's usual level "
              "difference (then the anomalies differ only by how they are averaged). Only official FAOSTAT values "
              "(flag A / X) count as evidence; imputed or estimated ones (I / E) do not. Verdict: *real* if FAOSTAT "
              "has the same number or the same break, or (without official FAOSTAT evidence) the season explains it; "
              "*conflict* if the season explains it but official FAOSTAT differs; *likely data error* if the season "
              "does not explain it and official FAOSTAT differs; *open* otherwise.", "",
              f"{len(OF)} odd years: " + ", ".join(f"{int(vc.get(k, 0))} {k}" for k in ("real", "conflict", "likely data error", "open"))
              + ".", "",
              "| group | year | CY-Bench anomaly | season check | FAOSTAT anomaly | diff to FAOSTAT | FAOSTAT check | verdict | data hints |",
              "|---|---|---|---|---|---|---|---|---|"]
        vo = {"likely data error": 0, "conflict": 1, "open": 2, "real": 3}
        for r in OF.sort_values(["verdict", "crop", "country", "year"], key=lambda s_: s_.map(vo) if s_.name == "verdict" else s_).itertuples():
            L.append(f"| {r.crop} {r.country} | {r.year} | {r.pct:+.0%} | {r.check} | {f(r.fao_anomaly, '+.0%')} | "
                     f"{f(r.fao_diff, '+.0%')} | {r.fao_check} | {r.verdict} | {r.hints or '–'} |")
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
