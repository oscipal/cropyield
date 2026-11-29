"""Observations from the CY-Bench v1.10 data checks for the CY-Bench team (user, 2026-11-28: one heading per error,
what it is, where it occurs, example plots; md and pdf; purely informational: no advice, no interpretation; figures
fixed in place). Collects the findings of 01 / 06 / 07 / 09 / 10 / 11 from their tables and the raw
yield file; trains nothing (~1 min).

    python -I scripts/cybench/22_error_report.py     # -> docs/cybench_errors.md, docs/cybench_errors.pdf,
                                                     #    docs/figures/cybench_errors/*.png

Needs: <work_dir>/cybench/yield.parquet (01), shift_groups / shift_national (09), audit_units (07), crop_mask (01),
odd_years_fao / faostat_groups / faostat_years (11), <work_dir>/faostat/fao_maize_wheat.parquet (11),
region_daily_world/series.parquet (05). Part A = yield labels, part B = inputs.
Counts are on the raw file (yield as delivered, CY-Bench harvest_year), all years.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

FIG = REPO_ROOT / "docs" / "figures" / "cybench_errors"
MD = REPO_ROOT / "docs" / "cybench_errors.md"
CYB_RANGE = {"maize": 14.0, "wheat": 9.0}     # CROP_YIELD_RANGES upper bounds in CY-Bench's code (as 06)
HI_RATIO, MIN_YEARS = 3.0, 5                   # implausible: > HI_RATIO x the unit's median (units >= MIN_YEARS)
REPEAT_SHARE = 0.2                             # group-years with >= this share of carried-over values (>= 10 units)
# cause per shifted group, from CY-Bench's data_preparation code and the files' year columns (docs/cybench_year_shifts.md B)
CAUSE = {
    ("maize", "BR"): "IBGE table 1612: the column `Ano` is read as the planting year and harvest_year = `Ano` + 1 "
                     "(all rows: planting_year = harvest_year − 1). Wheat from the same table is read with offset 0.",
    ("wheat", "AR"): "Campaigns such as `2017/18` are stored as harvest_year = second year, for maize and wheat. The "
                     "source README gives the wheat harvest as November–December of the first year.",
    ("wheat", "AU"): "ABARES `Year` (a season spanning two calendar years) is renamed to harvest_year without an "
                     "offset.",
    ("wheat", "IN"): "ICRISAT `Year` is used as harvest_year; the preparation notes state that the year definition is "
                     "not specified in the source documentation.",
    ("maize", "LS"): "FEWS NET harmonised file; the harmonisation code is not in the repository.",
}


def fig_path(name: str) -> str:
    return f"figures/cybench_errors/{name}.png"


def save(fig, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)


def raw_labels(cyb: Path) -> pd.DataFrame:
    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield",
                                                        "production", "harvest_area", "crop_name"])
    y = y.dropna(subset=["harvest_year", "yield"])
    y["harvest_year"] = y["harvest_year"].astype(int)
    y["group"] = y["crop"] + " " + y["country"]
    return y


def grp(c: str, k: str) -> str:
    return f"{c} {k}" + (" (EU)" if k in cb.EUROPE else "")


# ------------------------------------------------------------------------------------------------ A1 year shifts
def year_shifts(cyb: Path, work: Path) -> tuple[list[str], pd.DataFrame]:
    s = pd.read_parquet(cyb / "shift_groups.parquet")
    f = pd.read_parquet(cyb / "faostat_groups.parquet")
    m = s.merge(f[["crop", "country", "shift_fao", "clear"]], on=["crop", "country"], how="left")
    sel = m[(m["status"] == "shifted") & (m["shift"] == m["shift_fao"]) |
            (m["clear"].fillna(False).astype(bool) & (m["shift_fao"] != 0))]
    sel = sel.sort_values(["crop", "country"])
    rows = ["| group | best offset, season indicators per region | best offset, FAOSTAT |", "|---|---|---|"]
    causes = ["", "Preparation code and source files:", ""]
    for r in sel.itertuples():
        fa = f"{int(r.shift_fao):+d}" if pd.notna(r.shift_fao) else "–"
        rows.append(f"| {grp(r.crop, r.country)} | {-int(r.lag_all):+d} | {fa} |")
        causes.append(f"- **{r.crop} {r.country}:** {CAUSE.get((r.crop, r.country), 'unknown')}")
    rows += causes
    # figure: CY-Bench national yield by its harvest_year vs FAOSTAT by calendar year of harvest
    nat = pd.read_parquet(cyb / "shift_national.parquet")
    fao = pd.read_parquet(work / "faostat" / "fao_maize_wheat.parquet")
    show = [(r.crop, r.country) for r in sel.itertuples() if r.shift != 0][:4]   # both tests agree
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.4))
    for ax, (c, k) in zip(axs.ravel(), show):
        n = nat[(nat["crop"] == c) & (nat["country"] == k)].set_index("harvest_year").sort_index()
        n = n["yield_weighted"].fillna(n["yield_mean"])
        fa = fao[(fao["crop"] == c) & (fao["country"] == k)].set_index("year")["yield_fao"].sort_index()
        yrs = range(2002, 2024)
        ax.plot(fa.reindex(yrs).index, fa.reindex(yrs), color="#555555", lw=2, label="FAOSTAT (harvest year)")
        ax.plot(n.reindex(yrs).index, n.reindex(yrs), color="#d1495b", lw=1.6, marker="o", ms=3,
                label="CY-Bench (harvest_year as delivered)")
        ax.set_title(f"{c} {k}", fontsize=11)
        ax.set_ylabel("national yield (t/ha)")
        style(ax)
    axs.ravel()[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "year_shift")
    return rows, sel


# ------------------------------------------------------------------------------------------------ A2 zeros
def zeros(y: pd.DataFrame) -> list[str]:
    z = y.groupby(["crop", "country"]).agg(rows=("yield", "size"), zeros=("yield", lambda s: int((s == 0).sum())))
    z = z[z["zeros"] > 0].assign(share=lambda d: d["zeros"] / d["rows"]).sort_values("zeros", ascending=False)
    rows = ["| group | rows | yield = 0 | share |", "|---|---|---|---|"]
    for (c, k), r in z.iterrows():
        rows.append(f"| {grp(c, k)} | {int(r.rows)} | {int(r.zeros)} | {r.share:.0%}"
                    f"{' (all)' if r.zeros == r.rows else ''} |")
    top = z.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh([f"{c} {k}" for c, k in top.index], top["share"] * 100,
            color=["#d1495b" if s == 1 else "#edae49" for s in top["share"]])
    for i, (s, n) in enumerate(zip(top["share"], top["zeros"])):
        ax.text(s * 100 + 1, i, f"{n}", va="center", fontsize=8)
    ax.set_xlabel("share of rows with yield = 0 (%)  (label: number of rows)")
    ax.set_title("Rows with yield = 0 per group (red: all rows of the group)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "zeros")
    return rows


# ------------------------------------------------------------------------------------------------ A3 carried over
def carried(y: pd.DataFrame) -> tuple[list[str], list[str]]:
    d = y[y["yield"] > 0].drop_duplicates(["crop", "country", "adm_id", "harvest_year"]).sort_values(
        ["crop", "country", "adm_id", "harvest_year"])
    prev = d.groupby(["crop", "country", "adm_id"])[["harvest_year", "yield"]].shift()
    d["same"] = (d["harvest_year"] == prev["harvest_year"] + 1) & np.isclose(d["yield"], prev["yield"])
    d["has_prev"] = d["harvest_year"] == prev["harvest_year"] + 1
    g = d[d["has_prev"]].groupby(["crop", "country"])["same"].agg(["mean", "sum", "size"])
    g = g[g["mean"] >= 0.03].sort_values("mean", ascending=False)
    grid = d.assign(g=np.isclose(d["yield"] * 10, np.round(d["yield"] * 10))).groupby(["crop", "country"])["g"].mean()
    rows = ["| group | region-years with a year before | same value as the year before | share | values on a 0.1 t/ha "
            "grid |", "|---|---|---|---|---|"]
    for (c, k), r in g.iterrows():
        rows.append(f"| {grp(c, k)} | {int(r['size'])} | {int(r['sum'])} | {r['mean']:.1%} | {grid[(c, k)]:.0%} |")
    gy = d[d["has_prev"]].groupby(["crop", "country", "harvest_year"])["same"].agg(["mean", "size"])
    gy = gy[(gy["size"] >= 10) & (gy["mean"] >= REPEAT_SHARE)]
    years = []
    for (c, k), g in gy.groupby(level=[0, 1]):
        h = g.index.get_level_values(2)
        worst = g["mean"].idxmax()[2]
        years.append(f"{grp(c, k)}: " + (", ".join(f"{y} ({v:.0%})" for y, v in zip(h, g["mean"])) if len(g) <= 6 else
                     f"{len(g)} years between {h.min()} and {h.max()}, most in {worst} ({g['mean'].max():.0%})"))
    # figure: share per year for the worst groups + one example unit
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4))
    for (c, k), col in zip([("maize", "BR"), ("wheat", "BR"), ("maize", "IT"), ("maize", "AO")],
                           ["#d1495b", "#edae49", "#00798c", "#30638e"]):
        s = d[(d["crop"] == c) & (d["country"] == k) & d["has_prev"]].groupby("harvest_year")["same"].mean()
        a1.plot(s.index, s * 100, marker="o", ms=3, color=col, label=f"{c} {k}")
    a1.set_ylabel("share of regions (%)")
    a1.set_title("Regions with the same value as the year before", fontsize=11)
    a1.legend(fontsize=8, frameon=False)
    style(a1)
    br = d[(d["crop"] == "maize") & (d["country"] == "BR")]
    runs = br.groupby("adm_id")["same"].sum().sort_values(ascending=False)
    ex = br[br["adm_id"] == runs.index[0]]
    a2.plot(ex["harvest_year"], ex["yield"], color="#555555", marker="o", ms=4)
    a2.scatter(ex.loc[ex["same"], "harvest_year"], ex.loc[ex["same"], "yield"], color="#d1495b", zorder=3, s=22,
               label="identical to the year before")
    a2.set_title(f"Example: maize BR {runs.index[0]}", fontsize=11)
    a2.set_ylabel("yield (t/ha)")
    a2.legend(fontsize=8, frameon=False)
    style(a2)
    save(fig, "carried_over")
    return rows, years


# ------------------------------------------------------------------------------------------------ A4 copied
def copied(y: pd.DataFrame, cyb: Path) -> list[str]:
    a = pd.read_parquet(cyb / "audit_units.parquet", columns=["crop", "country", "adm_id", "copied"])
    c = a.groupby(["crop", "country"])["copied"].agg(["sum", "size"])
    c = c[c["sum"] > 0].sort_values("sum", ascending=False)
    rows = ["| group | units | units sharing their series with another unit |", "|---|---|---|"]
    for (cr, k), r in c.iterrows():
        rows.append(f"| {grp(cr, k)} | {int(r['size'])} | {int(r['sum'])} |")
    # figure: the pair with the most identical years in a European group with copies
    best = None
    for cr, k in [g for g in c.index if g[1] in cb.EUROPE] or list(c.index):
        units = a[(a["crop"] == cr) & (a["country"] == k) & a["copied"]]["adm_id"]
        p = (y[(y["crop"] == cr) & (y["country"] == k) & y["adm_id"].isin(units) & (y["yield"] > 0)]
             .drop_duplicates(["adm_id", "harvest_year"]).pivot(index="harvest_year", columns="adm_id", values="yield"))
        cols = list(p.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                both = p[[cols[i], cols[j]]].dropna()
                same = int(np.isclose(both.iloc[:, 0], both.iloc[:, 1]).sum())
                if len(both) >= 8 and (best is None or (same / len(both), same) > (best[0] / len(best[5]), best[0])):
                    best = (same, cr, k, cols[i], cols[j], both)
    if best:
        same, cr, k, u1, u2, both = best
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        ax.plot(both.index, both[u1], color="#30638e", lw=3, alpha=0.6, label=u1)
        ax.plot(both.index, both[u2], color="#d1495b", lw=1.2, marker="o", ms=3, label=u2)
        ax.set_title(f"{cr} {k}: two regions, identical yields in {same} of {len(both)} years", fontsize=11)
        ax.set_ylabel("yield (t/ha)")
        ax.legend(fontsize=8, frameon=False)
        style(ax)
        save(fig, "copied")
    return rows


# ------------------------------------------------------------------------------------------------ A5 implausible
def implausible(y: pd.DataFrame) -> list[str]:
    d = y[y["yield"] > 0].groupby(["crop", "country", "adm_id", "harvest_year"], as_index=False)["yield"].mean()
    key = ["crop", "country", "adm_id"]
    d["med"] = d.groupby(key)["yield"].transform("median")
    d["n"] = d.groupby(key)["harvest_year"].transform("nunique")
    d["ratio"] = d["yield"] / d["med"]
    bad = d[(d["n"] >= MIN_YEARS) & (d["ratio"] > HI_RATIO)]
    g = bad.groupby(["crop", "country"]).agg(rows=("yield", "size"), units=("adm_id", "nunique"),
                                             max_ratio=("ratio", "max")).sort_values("rows", ascending=False)
    rows = [f"| group | values > {HI_RATIO:g} × the region's median | regions | largest ratio |", "|---|---|---|---|"]
    for (c, k), r in g.iterrows():
        rows.append(f"| {grp(c, k)} | {int(r.rows)} | {int(r.units)} | {r.max_ratio:.0f} × |")
    # figure: two example regions (largest ratio in maize BR and in another group)
    ex = [bad[(bad["crop"] == "maize") & (bad["country"] == "BR")].nlargest(1, "ratio"),
          bad[bad["country"] != "BR"].nlargest(1, "ratio")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, e in zip(axs, ex):
        if e.empty:
            continue
        r = e.iloc[0]
        s = d[(d["crop"] == r.crop) & (d["country"] == r.country) & (d["adm_id"] == r.adm_id)]
        ax.plot(s["harvest_year"], s["yield"], color="#555555", marker="o", ms=3)
        ax.axhline(r.med, color="#00798c", ls="--", lw=1, label="median of the region")
        ax.scatter([r.harvest_year], [r["yield"]], color="#d1495b", s=40, zorder=3,
                   label=f"{r['yield']:.1f} t/ha = {r.ratio:.0f} × median")
        ax.set_yscale("log")
        ax.set_title(f"{r.crop} {r.country} {r.adm_id}", fontsize=11)
        ax.set_ylabel("yield (t/ha, log)")
        ax.legend(fontsize=8, frameon=False)
        style(ax)
    save(fig, "implausible")
    return rows


# ------------------------------------------------------------------------------------------------ A6 bound
def bound(y: pd.DataFrame, work: Path) -> list[str]:
    d = y[y["yield"] > 0].drop_duplicates(["crop", "country", "adm_id", "harvest_year"])
    d = d[d["harvest_year"] >= 2001]
    d["over"] = d["yield"] > d["crop"].map(CYB_RANGE)
    g = d.groupby(["crop", "country"])["over"].agg(["sum", "size"])
    g = g[g["sum"] > 0].sort_values("sum", ascending=False)
    rows = ["| group | region-years (2001 on) | above CY-Bench's bound | share |", "|---|---|---|---|"]
    for (c, k), r in g.iterrows():
        rows.append(f"| {grp(c, k)} | {int(r['size'])} | {int(r['sum'])} | {r['sum'] / r['size']:.1%} |")
    fao = pd.read_parquet(work / "faostat" / "fao_maize_wheat.parquet")
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
    for ax, k in zip(axs, ["DE", "NL"]):
        s = d[(d["crop"] == "wheat") & (d["country"] == k)]
        ax.hist(s["yield"], bins=np.arange(2, 13, 0.25), color="#30638e")
        ax.axvline(CYB_RANGE["wheat"], color="#d1495b", lw=2, label=f"CY-Bench bound {CYB_RANGE['wheat']:g} t/ha")
        f = fao[(fao["crop"] == "wheat") & (fao["country"] == k) & fao["year"].between(2001, 2023)]["yield_fao"]
        ax.axvline(f.max(), color="#555555", ls="--", lw=1.2, label=f"best national year (FAOSTAT) {f.max():.1f}")
        ax.set_title(f"wheat {k}: regional yields 2001–2023 (n = {len(s)})", fontsize=11)
        ax.set_xlabel("yield (t/ha)")
        ax.legend(fontsize=8, frameon=False)
        style(ax)
    save(fig, "bound")
    return rows


# ------------------------------------------------------------------------------------------------ A7 duplicates
def duplicates(y: pd.DataFrame) -> list[str]:
    k = ["crop", "country", "adm_id", "harvest_year"]
    dup = y[y.duplicated(k, keep=False)]
    rows = ["| group | duplicated region-years | rows | crop names in the duplicates |", "|---|---|---|---|"]
    for (c, cc), g in dup.groupby(["crop", "country"]):
        rows.append(f"| {grp(c, cc)} | {g[k].drop_duplicates().shape[0]} | {len(g)} | "
                    f"{', '.join(sorted(g['crop_name'].astype(str).unique()))} |")
    ok = y.dropna(subset=["production", "harvest_area"])
    ok = ok[ok["harvest_area"] > 0]
    off = (ok["yield"] / (ok["production"] / ok["harvest_area"]) - 1).abs() > 0.05
    mx = off[(ok["crop"] == "maize") & (ok["country"] == "MX")]
    rows += ["", f"Maize MX: yield differs by > 5 % from production / harvested area in {mx.mean():.0%} of its "
             f"{len(mx)} rows with both (all other groups: {off[ok['country'] != 'MX'].mean():.1%})."]
    return rows


# ------------------------------------------------------------------------------------------------ B odd years, level
def odd_years(cyb: Path, work: Path) -> list[str]:
    o = pd.read_parquet(cyb / "odd_years_fao.parquet")
    o = o[o["verdict"] == "likely data error"]
    rows = ["| group | year | CY-Bench national anomaly | FAOSTAT anomaly | CY-Bench / FAOSTAT − 1 | note |",
            "|---|---|---|---|---|---|"]
    for r in o.itertuples():
        rows.append(f"| {grp(r.crop, r.country)} | {r.year} | {r.pct:+.0%} | {r.fao_anomaly:+.0%} | {r.fao_diff:+.0%} | "
                    f"{r.hints.strip() or '–'} |")
    nat = pd.read_parquet(cyb / "shift_national.parquet")
    fao = pd.read_parquet(work / "faostat" / "fao_maize_wheat.parquet")
    o_eu = o["country"].isin(cb.EUROPE)                # a European example first
    show = list(pd.concat([o[o_eu], o[~o_eu]])[["crop", "country", "year"]].itertuples(index=False))[:2]
    fig, axs = plt.subplots(1, len(show), figsize=(5.5 * len(show), 3.2))
    for ax, (c, k, yr) in zip(np.atleast_1d(axs), show):
        n = nat[(nat["crop"] == c) & (nat["country"] == k)].set_index("harvest_year").sort_index()
        n = n["yield_weighted"].fillna(n["yield_mean"])
        fa = fao[(fao["crop"] == c) & (fao["country"] == k)].set_index("year")["yield_fao"].sort_index()
        yrs = range(2001, 2024)
        ax.plot(fa.reindex(yrs).index, fa.reindex(yrs), color="#555555", lw=2, label="FAOSTAT")
        ax.plot(n.reindex(yrs).index, n.reindex(yrs), color="#d1495b", lw=1.6, marker="o", ms=3, label="CY-Bench")
        ax.axvspan(yr - 0.4, yr + 0.4, color="#edae49", alpha=0.3)
        ax.set_title(f"{c} {k}: {yr}", fontsize=11)
        ax.set_ylabel("national yield (t/ha)")
        ax.legend(fontsize=8, frameon=False)
        style(ax)
    save(fig, "odd_years")
    return rows


def level(cyb: Path) -> list[str]:
    g = pd.read_parquet(cyb / "faostat_groups.parquet")
    y = pd.read_parquet(cyb / "faostat_years.parquet")
    w = g[g["weighted"].astype(bool)][["crop", "country"]]
    med = y.merge(w, on=["crop", "country"]).groupby(["crop", "country"])["diff"].median()
    med = med[med.abs() > 0.15].sort_values()
    rows = ["| group | median CY-Bench / FAOSTAT − 1 (national, production-weighted) |", "|---|---|"]
    for (c, k), v in med.items():
        rows.append(f"| {grp(c, k)} | {v:+.0%} |")
    return rows


def inputs(y: pd.DataFrame, cyb: Path) -> list[str]:
    m = pd.read_parquet(cyb / "crop_mask.parquet").drop_duplicates(["crop", "country", "adm_id"])
    yrs = cb.years_with_inputs()
    lab = y[(y["yield"] > 0) & y["harvest_year"].between(yrs.start, yrs.stop - 1)]
    lab = lab.drop_duplicates(["crop", "country", "adm_id"])[["crop", "country", "adm_id"]]
    s = pd.read_parquet(cyb / "region_daily_world" / "series.parquet")
    lab = lab.merge(m, on=["crop", "country", "adm_id"], how="left").merge(
        s[["crop", "country", "adm_id"]].assign(inp=True), on=["crop", "country", "adm_id"], how="left")
    g = lab.groupby(["crop", "country"]).agg(units=("adm_id", "size"),
                                             area0=("crop_area", lambda v: int((v == 0).sum())),
                                             no_input=("inp", lambda v: int(v.isna().sum())))
    g = g[(g["area0"] > 0) | (g["no_input"] > 0)].sort_values("area0", ascending=False)
    rows = [f"| group | regions with yields {yrs.start}–{yrs.stop - 1} | crop mask area = 0 km² | "
            "no weather / NDVI / location |", "|---|---|---|---|"]
    for (c, k), r in g.iterrows():
        rows.append(f"| {grp(c, k)} | {r.units} | {r.area0} | {r.no_input} |")
    return rows


# ------------------------------------------------------------------------------------------------ document
def main() -> None:
    work = load_paths()["work_dir"]
    cyb = work / "cybench"
    FIG.mkdir(parents=True, exist_ok=True)
    y = raw_labels(cyb)
    shift_rows, _ = year_shifts(cyb, work)
    carried_rows, carried_years = carried(y)
    L = ["---", "title: \"CY-Bench v1.10: observations from data checks\"", f"date: \"{date.today():%d %B %Y}\"",
         "geometry: margin=2cm", "fontsize: 10pt", "header-includes:", "  - \\usepackage{float}",
         "  - \\floatplacement{figure}{H}", "---", "",
         "This document lists observations from checks of the CY-Bench v1.10 data (Zenodo). Each section describes "
         "one observation, the crop × country groups in which it occurs, and an example. Counts refer to the yield "
         "file as delivered (`harvest_year` as stored), all years, unless stated otherwise. Country codes as in "
         "CY-Bench; (EU) marks member states of the European Union.", "",
         "Checks: year alignment against six season indicators per region (NDVI peak and mean, rain, climatic water "
         "balance, mean maximum temperature, days > 30 °C) and against FAOSTAT national yields; per-region label "
         "checks (zeros, repeats, identical series, ratios to the region's median, duplicates); the preparation "
         "code in github.com/WUR-AI/AgML-CY-Bench (`data_preparation`). Scripts: "
         "`scripts/cybench/06_world_checks.py`, `07_data_audit.py`, `09_year_shifts.py`, `10_odd_years.py`, "
         "`11_faostat.py`, `22_error_report.py`.", "",
         "# Part A: yield labels", "",
         "## A1. Harvest year offset by one year", "",
         "For each group the year-to-year changes of the yields were compared with the season ending in the stored "
         "`harvest_year`, one year earlier and one year later: per region with the six season indicators, and "
         "nationally with FAOSTAT. Offset +1: the best match is the season one year before the stored "
         "`harvest_year`; −1: one year after; 0: the stored year. The table lists the groups with a significant "
         "offset in at least one test (indicator test: bootstrap interval of the gain over offset 0 above 0; "
         "FAOSTAT: best offset clearly ahead of the others).", "",
         "**Where:**", ""] + shift_rows + ["",
         f"![CY-Bench national yield (production-weighted) and FAOSTAT yield per year.]({fig_path('year_shift')})", "",
         "The optional `planting_year` / `harvest_date` columns contain fixed-month values.", "",
         "## A2. Yield = 0", "",
         "Rows with yield = 0 t/ha. In four groups all rows are 0.", "", "**Where:**", ""] + zeros(y) + ["",
         f"![Rows with yield = 0 per group.]({fig_path('zeros')})", "",
         "## A3. Same value as in the year before", "",
         "Regions whose yield in a year is identical (to all stored digits) to their yield in the year before. The "
         "last column gives the share of all values of the group that are multiples of 0.1 t/ha.", "",
         "**Where** (groups with ≥ 3 %):", ""] + carried_rows + ["",
         f"Group-years (≥ 10 regions) in which ≥ {REPEAT_SHARE:.0%} of the regions have the same value as in the "
         "year before:", ""] + [f"- {s}" for s in carried_years] + ["",
         f"![Share of regions with the same value as in the year before, per year, and one example region.]"
         f"({fig_path('carried_over')})", "",
         "## A4. Identical series in several regions", "",
         "Regions whose yields equal those of another region of the same group in ≥ 3 years and in ≥ 75 % of their "
         "common years.", "", "**Where:**", ""] + copied(y, cyb) + ["",
         f"![Two regions with identical yields.]({fig_path('copied')})", "",
         "## A5. Values above 3 × the region's median", "",
         f"Values above {HI_RATIO:g} × the median of the same region over all its years (regions with ≥ "
         f"{MIN_YEARS} years).", "", "**Where:**", ""] + implausible(y) + ["",
         f"![Two examples (log scale).]({fig_path('implausible')})", "",
         "## A6. Values above `CROP_YIELD_RANGES`", "",
         f"CY-Bench's `CROP_YIELD_RANGES` has upper bounds of {CYB_RANGE['wheat']:g} t/ha for wheat and "
         f"{CYB_RANGE['maize']:g} t/ha for maize. The table counts the stored values above these bounds (harvest "
         "years 2001 on).", "", "**Where:**", ""] + bound(y, work) + ["",
         f"![Regional wheat yields 2001–2023, the bound and FAOSTAT's highest national yield of the same years.]"
         f"({fig_path('bound')})", "",
         "## A7. Duplicated region-years", "",
         "Region-years that appear more than once.", "", "**Where:**", ""] + duplicates(y) + ["",
         "## A8. National anomalies not present in FAOSTAT", "",
         "Years in which the CY-Bench national yield (aggregated from the regions) deviates strongly from its trend, "
         "the six season indicators do not show the deviation, and FAOSTAT's anomaly differs in sign or is less than "
         "half as large.", "", "**Where:**", ""] + odd_years(cyb, work) + ["",
         f"![CY-Bench national yield and FAOSTAT; the year is shaded.]({fig_path('odd_years')})", "",
         "## A9. National level differs from FAOSTAT", "",
         "Groups whose production-weighted national yield differs from FAOSTAT's by more than 15 % (median over the "
         "years).", "", "**Where:**", ""] + level(cyb) + ["",
         "# Part B: inputs", "",
         "## B1. Crop mask area 0 and regions without inputs", "",
         "Regions with yields whose `crop_area` in the crop mask file is 0 km² (as stored, rounded), and regions with "
         "yields that are missing from the weather, NDVI or location files.", "",
         "**Where** (groups with any):", ""] + inputs(y, cyb) + ["",
         "## B2. NDVI compositing and dating", "",
         "- The 8-day MOD09CMG composites are built with the octvi package, which selects per pixel the observation "
         "with the best QA rank. In octvi the MOD09 cloud-state bits (0–1) and the cloud-adjacent bit are commented "
         "out; the internal cloud algorithm flag is used.",
         "- Each composite (days d … d + 7) is stored with date d.", ""]
    MD.write_text("\n".join(L) + "\n")
    print(f"wrote {MD}")
    pdf = MD.with_suffix(".pdf")
    subprocess.run(["pandoc", MD.name, "-o", pdf.name, "--pdf-engine=xelatex", "--resource-path=.",
                    "-V", "mainfont=DejaVu Sans", "-V", "colorlinks=true"], cwd=MD.parent, check=True)
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
