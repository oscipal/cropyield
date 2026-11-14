"""CY-Bench overlap with YieldSAT (plan .claude/plans/cybench.md, step 2): which CY-Bench admin unit each of our
fields lies in, whether that unit has a statistic in the field's year, and whether the two year axes line up.
Trains nothing.

    python -I scripts/cybench/02_overlap.py            # -> docs/cybench_overlap.md, <work_dir>/cybench/field_adm.parquet

Needs the parquet copies of scripts/cybench/01_inventory.py. Our side: <work_dir>/fields.parquet and
<work_dir>/field_shapes.gpkg (layer all; Switzerland only through these work_dir tables), <work_dir>/viz/field_dates.parquet
(sowing / harvest dates from the raw metadata, viz/build_index.py).

Field -> unit: the field's representative point inside the CY-Bench polygons of its country; points outside every
polygon (coast, borders, gaps) take the nearest polygon within MAX_NEAR_KM, and the distance is kept. All fields of AR,
BR, DE get a unit, also soybean and rapeseed (for later weather / region features); a statistic exists only for
corn -> maize and wheat -> wheat. Uruguay and Switzerland have no CY-Bench polygons.

Year alignment: our `year` is the calendar year of harvest. CY-Bench's harvest_year comes from campaigns in AR
(`2017/18` -> 2018). Check, per CY-Bench crop x country, on all units (not only ours): Pearson r between the
within-unit anomaly of the yield statistic of harvest year H and that of the season peak of NDVI / fPAR of the season
ending in H - 1, H, H + 1 (season = the SEASON_DAYS before the unit's WorldCereal eos in that calendar year; anomaly =
residual after a unit mean and one linear trend per crop x country). A lag other than 0 is taken only if its r beats
lag 0 by MIN_MARGIN for both NDVI and fPAR. Second check: the national yield series per year against known bad
years (production / harvest area summed over the units, else the median unit).

field_adm.parquet: field, country, crop, year, farm, cy_crop (maize / wheat / null), cy_country, adm_id, dist_km (0 =
inside), stat (statistic of the unit in `year`, t/ha), stat_next (in `year` + 1), stat_year (the year whose statistic
matches our year per the alignment check; null without counterpart), stat_matched (statistic of stat_year).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.splitting import CV_MIN_FIELDS, CV_YEARS  # noqa: E402

ISO = {"Argentina": "AR", "Brazil": "BR", "Germany": "DE"}
CROP = {"corn": "maize", "wheat": "wheat"}
MAX_NEAR_KM = 10
SEASON_DAYS = 240
LAGS = (-1, 0, 1)
MIN_MARGIN = 0.05   # a lag != 0 is taken only if its r beats lag 0 by this much for NDVI and fPAR alike
CV = [int(y) for y in CV_YEARS["world"]]


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def pct(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{100 * x:.0f} %"


def field_units(work: Path, cyb: Path) -> pd.DataFrame:
    f = pd.read_parquet(work / "fields.parquet", columns=["field", "country", "farm", "crop", "year"])
    f["year"] = f["year"].astype(int)
    g = gpd.read_file(work / "field_shapes.gpkg", layer="all")[["field", "geometry"]]
    pts = gpd.GeoDataFrame(f.merge(g, on="field", how="left"), geometry="geometry", crs=g.crs).to_crs(4326)
    pts["geometry"] = pts.geometry.representative_point()
    poly = gpd.read_parquet(cyb / "polygons.parquet")
    parts = []
    for country, d in pts.groupby("country"):
        cc = ISO.get(country)
        p = poly[poly["country"] == cc] if cc else poly.iloc[:0]
        if p.empty:
            parts.append(pd.DataFrame(d.drop(columns="geometry")).assign(adm_id=None, dist_km=np.nan))
            continue
        # metric CRS per country for the distance (UTM zone of the fields' mean longitude)
        crs = d.estimate_utm_crs()
        j = gpd.sjoin_nearest(d.to_crs(crs), p[["adm_id", "geometry"]].to_crs(crs), how="left",
                              max_distance=MAX_NEAR_KM * 1000, distance_col="dist_m")
        j = j[~j.index.duplicated()]   # ties on shared borders: keep the first
        parts.append(pd.DataFrame(j.drop(columns=["geometry", "index_right"]))
                     .assign(dist_km=lambda x: x.pop("dist_m") / 1000))
    out = pd.concat(parts, ignore_index=True)
    out["cy_country"] = out["country"].map(ISO)
    out["cy_crop"] = out["crop"].map(CROP).where(out["cy_country"].notna())
    return out


def season_peaks(cyb: Path, crop: str, cc: str, var: str) -> pd.DataFrame:
    """Max of `var` in the SEASON_DAYS before the unit's WorldCereal eos, per unit and season-end year."""
    ts = pd.read_parquet(cyb / var / f"{crop}_{cc}.parquet", columns=["adm_id", "date", var])
    cal = pd.read_parquet(cyb / "crop_calendar.parquet")
    cal = cal[(cal["crop"] == crop) & (cal["country"] == cc)].set_index("adm_id")["eos"]
    ts = ts[ts["adm_id"].isin(cal.index)]
    d = pd.to_datetime(ts["date"])
    eos = ts["adm_id"].map(cal).round().astype(int).to_numpy()
    doy = d.dt.dayofyear.to_numpy()
    # season-end year: the date belongs to the season ending at eos of its own year if it lies before eos,
    # otherwise to the season ending in the next year
    end_year = d.dt.year.to_numpy() + (doy > eos)
    end = pd.to_datetime(pd.DataFrame({"year": end_year, "month": 1, "day": 1})) + pd.to_timedelta(eos - 1, unit="D")
    keep = (end - d).dt.days.to_numpy() < SEASON_DAYS
    s = pd.DataFrame({"adm_id": ts["adm_id"].to_numpy()[keep], "season": end_year[keep],
                      "v": ts[var].to_numpy()[keep]})
    n = s.groupby(["adm_id", "season"])["v"].agg(["max", "size"])
    # drop seasons cut by the start / end of the series
    return n[n["size"] >= n["size"].median() * 0.9]["max"].rename("peak").reset_index()


def anomaly(d: pd.DataFrame, col: str, year: str) -> pd.Series:
    """Residual of `col` after a unit mean and one common linear trend in `year`."""
    x = d[year] - d.groupby("adm_id")[year].transform("mean")
    v = d[col] - d.groupby("adm_id")[col].transform("mean")
    b = (x * v).sum() / (x * x).sum()
    return v - b * x


def alignment(cyb: Path, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield"])
    y = y[y["yield"] > 0].dropna(subset=["harvest_year"])
    y["harvest_year"] = y["harvest_year"].astype(int)
    rows = []
    for crop, cc in pairs:
        yy = y[(y["crop"] == crop) & (y["country"] == cc)][["adm_id", "harvest_year", "yield"]]
        for var in ("ndvi", "fpar"):
            pk = season_peaks(cyb, crop, cc, var)
            for lag in LAGS:
                m = yy.assign(season=yy["harvest_year"] + lag).merge(pk, on=["adm_id", "season"])
                m = m[m.groupby("adm_id")["season"].transform("size") >= 5]
                if len(m) < 50:
                    continue
                r = np.corrcoef(anomaly(m, "yield", "harvest_year"), anomaly(m, "peak", "harvest_year"))[0, 1]
                rows.append({"crop": crop, "country": cc, "var": var, "lag": lag, "r": r, "n": len(m),
                             "units": m["adm_id"].nunique()})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_overlap.md"))
    args = ap.parse_args()
    paths = load_paths()
    work = paths["work_dir"]
    cyb = work / "cybench"

    print("field -> unit", flush=True)
    fa = field_units(work, cyb)
    pairs = [(c, cc) for c in CROP.values() for cc in ISO.values()]
    print("year alignment", flush=True)
    al = alignment(cyb, pairs)
    best = {}
    for (crop, cc), a in al.groupby(["crop", "country"]):
        r = a.pivot(index="lag", columns="var", values="r")
        clear = [g for g in LAGS if g != 0 and g in r.index and (r.loc[g] - r.loc[0] >= MIN_MARGIN).all()]
        best[(crop, cc)] = max(clear, key=lambda g: r.loc[g].mean()) if clear else 0
    best = pd.Series(best)

    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield",
                                                        "production", "harvest_area"])
    y = y[y["yield"] > 0].dropna(subset=["harvest_year"])
    y["harvest_year"] = y["harvest_year"].astype(float)
    stat = y.set_index(["crop", "country", "adm_id", "harvest_year"])["yield"]
    stat = stat[~stat.index.duplicated()]

    def lookup(yr: pd.Series) -> pd.Series:
        idx = pd.MultiIndex.from_arrays([fa["cy_crop"], fa["cy_country"], fa["adm_id"], yr.astype(float)])
        return pd.Series(stat.reindex(idx).to_numpy(), index=fa.index)

    fa["stat"] = lookup(fa["year"])
    fa["stat_next"] = lookup(fa["year"] + 1)
    shift = pd.Series([best.get((c, cc), 0) if isinstance(c, str) else np.nan
                       for c, cc in zip(fa["cy_crop"], fa["cy_country"])], index=fa.index)
    # best lag L: statistic of H matches the season ending in H + L; our year = season end -> stat year = year - L
    fa["stat_year"] = (fa["year"] - shift).where(fa["cy_crop"].notna()).astype("Int64")
    fa["stat_matched"] = lookup(fa["stat_year"].astype("float"))
    mask = pd.read_parquet(cyb / "crop_mask.parquet").set_index(["crop", "country", "adm_id"])["crop_area"]
    fa["unit_crop_area_km2"] = mask.reindex(pd.MultiIndex.from_arrays([fa["cy_crop"], fa["cy_country"], fa["adm_id"]])).to_numpy()
    cols = ["field", "country", "crop", "year", "farm", "cy_crop", "cy_country", "adm_id", "dist_km", "stat",
            "stat_next", "stat_year", "stat_matched", "unit_crop_area_km2"]
    fa[cols].to_parquet(cyb / "field_adm.parquet", index=False)

    # ------------------------------------------------------------------------------------------- report
    L = ["# CY-Bench overlap with YieldSAT", "",
         f"Generated {date.today()} by `scripts/cybench/02_overlap.py` (plan `.claude/plans/cybench.md`, step 2). "
         f"{len(fa)} field-years of `<work_dir>/fields.parquet`, each placed in a CY-Bench admin unit by its "
         f"representative point (nearest unit within {MAX_NEAR_KM} km if outside all polygons). Statistic = CY-Bench "
         "yield > 0 of that unit. YieldSAT corn ↔ maize, wheat ↔ wheat. Per field-year table in "
         "`<work_dir>/cybench/field_adm.parquet`. Only counts and correlations, no yield levels. Trains nothing.", ""]

    # A. year alignment
    L += ["## A. Do the year axes line up?", "",
          "Our `year` is the calendar year of the harvest in every group (checked against the raw harvest dates: "
          "harvest year − `year` = 0 for all field-years but one). CY-Bench's `harvest_year` is checked against its "
          "own satellite data, on all units of the country: Pearson r of the within-unit anomaly of the statistic of "
          f"harvest year H with that of the season peak (max over the {SEASON_DAYS} days before the unit's "
          "WorldCereal eos) of the season ending in H + lag. The lag with the highest r (mean of NDVI and fPAR) is "
          "the season the statistic belongs to; lag 0 = same year as ours. A lag ≠ 0 is taken only if it beats lag 0 by "
          f"≥ {MIN_MARGIN} in NDVI and fPAR alike.", "",
          "| crop | country | WorldCereal eos (median doy) | NDVI r at lag −1 / 0 / +1 | fPAR r at lag −1 / 0 / +1 | "
          "unit-years | best lag |", "|---|---|---|---|---|---|---|"]
    cal = pd.read_parquet(cyb / "crop_calendar.parquet")
    for crop, cc in pairs:
        a = al[(al["crop"] == crop) & (al["country"] == cc)]
        if a.empty:
            continue
        rr = {v: " / ".join(fmt(a[(a["var"] == v) & (a["lag"] == g)]["r"].mean()) for g in LAGS) for v in ("ndvi", "fpar")}
        eos = cal[(cal["crop"] == crop) & (cal["country"] == cc)]["eos"].median()
        n = a[(a["lag"] == 0)]["n"].max()
        b = int(best[(crop, cc)])
        L.append(f"| {crop} | {cc} | {fmt(eos, '.0f')} | {rr['ndvi']} | {rr['fpar']} | {n} | **{b:+d}** |")
    nat_years = list(range(2014, 2025))
    L += ["", "Second check, the national yield per CY-Bench `harvest_year` (t/ha; production / harvest area summed "
          "over the units, Germany has no production: median unit). Known bad seasons: Argentina drought 2017/18 "
          "(maize harvested 2018) and 2022/23 (wheat harvested Nov–Dec 2022, maize 2023); Brazil second-crop maize "
          "failures 2016 and 2021; Germany drought 2018.", "",
          "| crop | country | " + " | ".join(str(v) for v in nat_years) + " | first–last year |",
          "|---|---|" + "---|" * (len(nat_years) + 1)]
    for crop, cc in pairs:
        d = y[(y["crop"] == crop) & (y["country"] == cc)]
        if d.empty:
            continue
        ha = d["harvest_area"].where(d["harvest_area"] > 0)
        if d["production"].notna().any():
            s = (d.assign(ha=ha).dropna(subset=["production", "ha"]).groupby("harvest_year")
                 .apply(lambda g: g["production"].sum() / g["ha"].sum()))
        else:
            s = d.groupby("harvest_year")["yield"].median()
        lo = s.reindex(nat_years).nsmallest(2).index
        L.append(f"| {crop} | {cc} | " + " | ".join(("**" + fmt(s.get(v)) + "**") if v in lo else fmt(s.get(v))
                                                    for v in nat_years)
                 + f" | {int(d['harvest_year'].min())}–{int(d['harvest_year'].max())} |")
    L += ["", "**Bold** = the two lowest years of 2014–2024. Brazil maize dips in 2017 and 2022, one year after the "
          "known failures, and its series runs one year later than Brazil wheat from the same IBGE table 1612 "
          "(1975–2023 vs 1974–2022): CY-Bench's Brazil maize `harvest_year` is the IBGE year + 1. Argentina wheat dips "
          "in 2023 = campaign 2022/23, harvested in Dec 2022 = our year 2022. Argentina maize (2018, 2023) and "
          "Germany wheat (2018) sit in the right year. Brazil wheat: the satellite check has no clear signal, its "
          "national series peaks in 2022 (record crop harvested in 2022), so no shift."]
    shifted = [f"{c} {cc}" for (c, cc), b in best.items() if b != 0]
    L += ["", ("Shifted: " + ", ".join(f"{s} (best lag {int(best[tuple(s.split())]):+d})" for s in shifted)
               + ". For these, our field-year `year` is matched to the CY-Bench statistic of `year` − lag "
               "(`stat_year` in field_adm.parquet); everywhere else to the same year." if shifted
               else "No pair is shifted: our `year` and CY-Bench's `harvest_year` are the same season everywhere."),
          ""]

    # B. field -> unit
    L += ["## B. Fields in CY-Bench units", "",
          "| country | crop | field-years | CY-Bench crop | inside a polygon | nearest (≤ 10 km) | no unit | units "
          "| field-years per unit (median, max) | farms | units per farm (median, max) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (country, crop), d in fa.groupby(["country", "crop"]):
        has = d["adm_id"].notna()
        per_unit = d[has].groupby("adm_id").size()
        per_farm = d[has].groupby("farm")["adm_id"].nunique()
        L.append(f"| {country} | {crop} | {len(d)} | {d['cy_crop'].iloc[0] if d['cy_crop'].notna().any() else 'no counterpart'} "
                 f"| {int((d['dist_km'] == 0).sum())} | {int((d['dist_km'] > 0).sum())} | {int((~has).sum())} "
                 f"| {d['adm_id'].nunique()} | {fmt(per_unit.median(), '.0f')}, {fmt(per_unit.max(), '.0f')} "
                 f"| {d['farm'].nunique()} | {fmt(per_farm.median(), '.0f')}, {fmt(per_farm.max(), '.0f')} |")
    near = fa[fa["dist_km"] > 0]
    L += ["", f"Fields outside every polygon: {len(near)}" + (f", max distance {near['dist_km'].max():.1f} km" if len(near) else "")
          + ". Uruguay and Switzerland: no CY-Bench polygons. Soybean and rapeseed get a unit (usable for its weather "
          "and soil) but no statistic.", ""]
    zero = fa[(fa["unit_crop_area_km2"] == 0)]
    if len(zero):
        L += [f"Field-years with a counterpart whose unit has WorldCereal crop area 0 (CY-Bench predictors over an "
              f"empty mask): {len(zero)} (" + ", ".join(f"{c} {k} {len(g)}" for (c, k), g in zero.groupby(["country", "crop"])) + ").", ""]

    # C. statistic per country x crop x year
    cp = fa[fa["cy_crop"].notna()]
    yrs = sorted(cp["year"].unique())
    L += ["## C. Field-years with a statistic, per year", "",
          "Each cell: field-years with a matched statistic / field-years (matched = statistic of `stat_year`, see A). "
          f"**Bold** years are our CV years ({CV[0]}–{CV[-1]}); `*` = cell with ≥ {CV_MIN_FIELDS} field-years "
          "(scored in the CV).", "",
          "| country | crop | " + " | ".join(f"**{v}**" if v in CV else str(v) for v in yrs) + " | all | CV years |",
          "|---|---|" + "---|" * (len(yrs) + 2)]
    for (country, crop), d in cp.groupby(["country", "crop"]):
        cells = []
        for v in yrs:
            dv = d[d["year"] == v]
            cells.append("" if dv.empty else f"{int(dv['stat_matched'].notna().sum())}/{len(dv)}"
                         + ("*" if len(dv) >= CV_MIN_FIELDS else ""))
        dc = d[d["year"].isin(CV)]
        L.append(f"| {country} | {crop} | " + " | ".join(cells)
                 + f" | {int(d['stat_matched'].notna().sum())}/{len(d)} | {int(dc['stat_matched'].notna().sum())}/{len(dc)} |")
    L += ["", "Units behind them (distinct units with a matched statistic / distinct units of the field-years):", "",
          "| country | crop | " + " | ".join(str(v) for v in yrs) + " |", "|---|---|" + "---|" * len(yrs)]
    for (country, crop), d in cp.groupby(["country", "crop"]):
        cells = []
        for v in yrs:
            dv = d[d["year"] == v]
            cells.append("" if dv.empty else f"{dv.loc[dv['stat_matched'].notna(), 'adm_id'].nunique()}/{dv['adm_id'].nunique()}")
        L.append(f"| {country} | {crop} | " + " | ".join(cells) + " |")
    L.append("")

    # D. CV view
    allf = fa
    L += ["## D. What this means for the CV folds", "",
          "Share of all field-years of each CV year (every country and crop) that have a CY-Bench counterpart and a "
          "matched statistic, and which groups are left without one:", "",
          "| CV year | field-years | with counterpart crop + country | with matched statistic | groups (≥ "
          f"{CV_MIN_FIELDS} field-years) with statistic | groups without |", "|---|---|---|---|---|---|"]
    for v in CV:
        d = allf[allf["year"] == v]
        g = d.groupby(["country", "crop"])
        ok, no = [], []
        for (c, k), dd in g:
            if len(dd) < CV_MIN_FIELDS:
                continue
            (ok if dd["stat_matched"].notna().mean() >= 0.5 else no).append(f"{c} {k}")
        L.append(f"| {v} | {len(d)} | {int(d['cy_crop'].notna().sum())} | {int(d['stat_matched'].notna().sum())} "
                 f"| {', '.join(ok) or '–'} | {', '.join(no) or '–'} |")
    L.append("")

    out_md = Path(args.out)
    out_md.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
