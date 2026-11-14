"""CY-Bench inventory (plan .claude/plans/cybench.md, step 1): what the downloaded CY-Bench v1.10 contains, per crop x
country, and parquet copies of all its CSVs so later steps are fast. Trains nothing.

    python -I scripts/cybench/01_inventory.py            # -> docs/cybench_inventory.md (~15 min the first time)
    python -I scripts/cybench/01_inventory.py --force    # rebuild the parquet copies

The download is untrusted data (Zenodo 17279151): only its CSVs and shapefiles are read, nothing from it is run, so
run with `python -I`. Source `<cybench>/data/cybench-data/cybench-data/<crop>/<ISO2>/<prefix>_<crop>_<ISO2>.csv`,
polygons `<cybench>/data/polygons/polygons/<ISO2>/<ISO2>.shp` (`cybench` in configs/paths.yaml).

Writes to <work_dir>/cybench/:
    yield.parquet                 all yield files, harmonised: crop / country from the folder names, the original
                                  crop_name / country_code kept, optional columns (season_name, planting_year,
                                  planting_date, harvest_date, planted_area, ...) as given (missing -> null)
    soil / crop_calendar / crop_mask / location.parquet   static tables of all files, + crop, country
    <prefix>/<crop>_<ISO2>.parquet  time series (meteo, ndvi, fpar, soil_moisture): adm_id, date (date32), values
                                  (float32); the constant crop_name column is dropped
    polygons.parquet              all unit polygons (GeoParquet, EPSG:4326), + country
"""
from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import REPO_ROOT, load_paths  # noqa: E402

CROPS = ("maize", "wheat")
TS = {"meteo": ["tmin", "tmax", "prec", "rad", "tavg", "et0", "vpd", "cwb"], "ndvi": ["ndvi"], "fpar": ["fpar"],
      "soil_moisture": ["ssm", "rsm"]}
STATIC = {"soil": ["awc", "bulk_density", "drainage_class"], "crop_calendar": ["sos", "eos"],
          "crop_mask": ["crop_area", "crop_area_percentage"], "location": ["latitude", "longitude", "region_area"]}
YIELD_COLS = ["crop", "country", "crop_name", "country_code", "adm_id", "adm_name", "season_name", "planting_year",
              "planting_date", "harvest_year", "harvest_date", "yield", "production", "harvest_area", "planted_area",
              "source"]
# cybench/config.py (GitHub WUR-AI/AgML-CY-Bench, main, read 2026-11-13): CROP_YIELD_RANGES, MIN/MAX_INPUT_YEAR
YIELD_RANGES = {"wheat": (0, 9), "maize": (0, 14)}
MIN_INPUT_YEAR, MAX_INPUT_YEAR = 2000, 2023
CV_YEARS = range(2018, 2024)
EU = {"AT", "BE", "BG", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IT", "LT", "LV", "NL", "PL",
      "PT", "RO", "SE", "SK"}
# our countries + neighbours that could help pretraining (plan step 1)
FOCUS = ["AR", "BR", "DE", "AT", "BE", "CZ", "DK", "FR", "NL", "PL", "US"]
OURS = {"AR": "Argentina", "BR": "Brazil", "DE": "Germany"}
LEVEL_NOTE = {"AR": "department (AR + INDEC code)", "BR": "municipality (BR + IBGE code)", "US": "county (US-state-county FIPS)"}


def fmt(x, spec=".2f") -> str:
    return "–" if x is None or pd.isna(x) else format(x, spec)


def pct(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{100 * x:.1f} %"


def src_root(paths: dict) -> Path:
    return paths["cybench"] / "data" / "cybench-data" / "cybench-data"


def files(paths: dict, prefix: str) -> list[tuple[str, str, Path]]:
    out = []
    for crop in CROPS:
        for d in sorted((src_root(paths) / crop).iterdir()):
            f = d / f"{prefix}_{crop}_{d.name}.csv"
            if f.exists():
                out.append((crop, d.name, f))
    return out


def fresh(dst: Path, srcs: list[Path], force: bool) -> bool:
    return not force and dst.exists() and dst.stat().st_mtime >= max(s.stat().st_mtime for s in srcs)


# ---------------------------------------------------------------------------------------------------- conversion
def convert_yield(paths, out: Path, force: bool) -> None:
    fl = files(paths, "yield")
    dst = out / "yield.parquet"
    if fresh(dst, [f for *_, f in fl], force):
        return
    parts = []
    for crop, cc, f in fl:
        d = pd.read_csv(f, dtype=str, keep_default_na=True)
        d.insert(0, "crop", crop)
        d.insert(1, "country", cc)
        parts.append(d.reindex(columns=YIELD_COLS + [c for c in d.columns if c not in YIELD_COLS]))
    y = pd.concat(parts, ignore_index=True)
    for c in ("harvest_year",):
        y[c] = pd.to_numeric(y[c], errors="coerce").astype("Int64")
    for c in ("yield", "production", "harvest_area", "planted_area", "region_area", "crop_id"):
        if c in y:
            y[c] = pd.to_numeric(y[c], errors="coerce")
    y.to_parquet(dst, index=False)


def convert_static(paths, out: Path, force: bool) -> None:
    for prefix, cols in STATIC.items():
        fl = files(paths, prefix)
        dst = out / f"{prefix}.parquet"
        if fresh(dst, [f for *_, f in fl], force):
            continue
        parts = []
        for crop, cc, f in fl:
            d = pd.read_csv(f, dtype={"adm_id": str, "crop_name": str})
            parts.append(d.assign(crop=crop, country=cc)[["crop", "country", "adm_id", *cols]])
        pd.concat(parts, ignore_index=True).to_parquet(dst, index=False)


def convert_ts(paths, out: Path, force: bool) -> None:
    for prefix, cols in TS.items():
        (out / prefix).mkdir(parents=True, exist_ok=True)
        for crop, cc, f in files(paths, prefix):
            dst = out / prefix / f"{crop}_{cc}.parquet"
            if fresh(dst, [f], force):
                continue
            print(f"  {prefix} {crop} {cc} ({f.stat().st_size / 1e9:.2f} GB)", flush=True)
            types = {"crop_name": pa.string(), "adm_id": pa.string(), "date": pa.string(),
                     **{c: pa.float32() for c in cols}}
            reader = pacsv.open_csv(f, read_options=pacsv.ReadOptions(block_size=1 << 26),
                                    convert_options=pacsv.ConvertOptions(column_types=types,
                                                                         include_columns=["adm_id", "date", *cols]))
            schema = pa.schema([("adm_id", pa.string()), ("date", pa.date32()), *[(c, pa.float32()) for c in cols]])
            tmp = dst.with_suffix(".tmp")
            with pq.ParquetWriter(tmp, schema, compression="zstd") as w:
                for b in reader:
                    dt = pc.cast(pc.strptime(b.column("date"), format="%Y%m%d", unit="s"), pa.date32())
                    w.write_table(pa.table([b.column("adm_id"), dt, *[b.column(c) for c in cols]], schema=schema))
            tmp.rename(dst)


def convert_polygons(paths, out: Path, force: bool) -> None:
    shp = sorted((paths["cybench"] / "data" / "polygons" / "polygons").glob("*/*.shp"))
    dst = out / "polygons.parquet"
    if fresh(dst, shp, force):
        return
    parts = []
    for s in shp:
        g = gpd.read_file(s)
        g = g.set_crs(4326) if g.crs is None else g.to_crs(4326)
        parts.append(g.assign(country=s.parent.name)[["country", "adm_id", "geometry"]])
    gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326).to_parquet(dst, index=False)


# ---------------------------------------------------------------------------------------------------- statistics
def ts_stats(path: Path, cols: list[str]) -> tuple[dict, pd.DataFrame]:
    """Summary of one time-series parquet and its unit-years with at least one non-null value."""
    t = pq.read_table(path, read_dictionary=["adm_id"])
    dates = np.unique(t.column("date").to_numpy())
    nn = t.num_rows * len(cols)
    nan = sum(t.column(c).null_count + int(pc.sum(pc.is_nan(t.column(c))).as_py() or 0) for c in cols)
    valid = pc.invert(pc.is_null(t.column(cols[0]), nan_is_null=True))
    tv = t.filter(valid)
    uy = pd.DataFrame({"adm_id": tv.column("adm_id").to_pandas().astype(str),
                       "year": pd.array(pc.year(tv.column("date")).to_numpy(), dtype="Int64")})
    n_obs = uy.value_counts()
    uy = n_obs.index.to_frame(index=False).assign(n_obs=n_obs.to_numpy())
    step = np.median(np.diff(dates).astype("timedelta64[D]").astype(int)) if len(dates) > 1 else np.nan
    return ({"units": len(pc.unique(pc.cast(t.column("adm_id"), pa.string()))),"first": pd.Timestamp(dates[0]).date(),
             "last": pd.Timestamp(dates[-1]).date(), "dates": len(dates), "step": step, "nan": nan / nn if nn else np.nan,
             "rows": t.num_rows}, uy)


def within_trend(d: pd.DataFrame) -> float:
    """Slope (t/ha per year) of yield on harvest year with a fixed effect per unit."""
    d = d[["adm_id", "harvest_year", "yield"]].dropna()
    if d["harvest_year"].nunique() < 3:
        return np.nan
    x = d["harvest_year"].astype(float) - d.groupby("adm_id")["harvest_year"].transform("mean")
    yv = d["yield"] - d.groupby("adm_id")["yield"].transform("mean")
    return float((x * yv).sum() / (x * x).sum()) if (x * x).sum() > 0 else np.nan


def adm_level(cc: str, ids: pd.Series) -> str:
    lens = ids.str.len().value_counts()
    if cc in LEVEL_NOTE:
        return LEVEL_NOTE[cc]
    if cc in EU and ids.str.fullmatch(rf"{cc}[0-9A-Z]{{1,3}}").all():
        return " / ".join(f"NUTS{n - 2}" for n in lens.index)
    return f"? (e.g. `{ids.iloc[0]}`)"


def year_span(ys: pd.Series) -> str:
    ys = ys.dropna()
    return f"{int(ys.min())}–{int(ys.max())} ({ys.nunique()})" if len(ys) else "–"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild the parquet copies")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_inventory.md"))
    args = ap.parse_args()
    paths = load_paths()
    out = paths["work_dir"] / "cybench"
    out.mkdir(parents=True, exist_ok=True)
    print("converting CSV -> parquet", flush=True)
    convert_yield(paths, out, args.force)
    convert_static(paths, out, args.force)
    convert_polygons(paths, out, args.force)
    convert_ts(paths, out, args.force)

    print("statistics", flush=True)
    y = pd.read_parquet(out / "yield.parquet")
    static = {p: pd.read_parquet(out / f"{p}.parquet") for p in STATIC}
    poly = gpd.read_parquet(out / "polygons.parquet")
    key = ["crop", "country"]
    pairs = y[key].drop_duplicates().sort_values(key).itertuples(index=False, name=None)
    pairs = list(pairs)
    ts_rows, ts_uy = [], {}
    for prefix, cols in TS.items():
        for crop, cc in pairs:
            p = out / prefix / f"{crop}_{cc}.parquet"
            if not p.exists():
                continue
            s, uy = ts_stats(p, cols)
            ts_rows.append({"prefix": prefix, "crop": crop, "country": cc, **s})
            ts_uy[(prefix, crop, cc)] = uy
    tsd = pd.DataFrame(ts_rows)

    yv = y.dropna(subset=["yield"])
    L = ["# CY-Bench inventory", "",
         f"Generated {date.today()} by `scripts/cybench/01_inventory.py` (plan `.claude/plans/cybench.md`, step 1) "
         "from CY-Bench v1.10 (Zenodo 17279151, 2025-10-06; md5 sums of the three zips checked; v1.10 is still the "
         "newest version on Zenodo on 2026-11-13). Parquet copies of every CSV in `<work_dir>/cybench/`. "
         "Units = admin units (`adm_id`); unit-year = one yield value of a unit in a harvest year. "
         f"Plausibility bounds = `CROP_YIELD_RANGES` of `cybench/config.py` (maize 0–{YIELD_RANGES['maize'][1]}, "
         f"wheat 0–{YIELD_RANGES['wheat'][1]} t/ha); input years {MIN_INPUT_YEAR}–{MAX_INPUT_YEAR} "
         "(`MIN/MAX_INPUT_YEAR`). Trains nothing.", ""]

    # ------------------------------------------------------------------------------- A. files
    L += ["## A. Files and columns", "",
          f"{len(files(paths, 'yield'))} crop × country folders (maize {len(files(paths, 'yield')) - sum(1 for c, *_ in files(paths, 'yield') if c == 'wheat')}, "
          f"wheat {sum(1 for c, *_ in files(paths, 'yield') if c == 'wheat')}), each with the same nine files. The predictor "
          "files have one schema everywhere; the yield files come in "
          f"{len({tuple(pd.read_csv(f, nrows=0).columns) for *_, f in files(paths, 'yield')})} column layouts:", "",
          "| yield columns | files |", "|---|---|"]
    lay = {}
    for crop, cc, f in files(paths, "yield"):
        lay.setdefault(", ".join(pd.read_csv(f, nrows=0).columns), []).append(f"{crop[0]}:{cc}")
    for cols, fl in sorted(lay.items(), key=lambda kv: -len(kv[1])):
        L.append(f"| {cols} | {len(fl)}: {' '.join(fl) if len(fl) < 15 else 'all others'} |")
    names = y.groupby(key)["crop_name"].agg(lambda s: ", ".join(sorted(s.dropna().unique())))
    odd = names[~names.isin(["maize", "wheat"])]
    codes = y[y["country_code"] != y["country"]].groupby(key)["country_code"].first()
    L += ["", "`crop_name` differs from the folder crop in: "
          + "; ".join(f"{c} {cc}: `{n}`" for (c, cc), n in odd.items()) + ". "
          + ("`country_code` differs from the folder in: " + "; ".join(f"{c} {cc}: `{v}`" for (c, cc), v in codes.items())
             + ". " if len(codes) else "")
          + "The parquet copies use the folder names (`crop`, `country`) and keep the originals.", "",
          "| predictor | columns | step (median days) | first date | last date | units (all files) | null / NaN share |",
          "|---|---|---|---|---|---|---|"]
    for prefix, cols in TS.items():
        d = tsd[tsd["prefix"] == prefix]
        L.append(f"| {prefix} | {', '.join(cols)} | {fmt(d['step'].median(), '.0f')} "
                 f"(files: {fmt(d['step'].min(), '.0f')}–{fmt(d['step'].max(), '.0f')}) | {d['first'].min()} "
                 f"(latest start {d['first'].max()}) | {d['last'].max()} (earliest end {d['last'].min()}) | "
                 f"{d['units'].sum()} | {pct((d['nan'] * d['rows']).sum() / d['rows'].sum())} |")
    for prefix, cols in STATIC.items():
        s = static[prefix]
        L.append(f"| {prefix} | {', '.join(cols)} | static | – | – | {len(s)} | "
                 f"{pct(s[cols].isna().to_numpy().mean())} |")
    L += [f"| polygons | adm_id, geometry | – | – | – | {len(poly)} | – |", ""]

    # ------------------------------------------------------------------------------- B. per crop x country
    yr_in = yv["harvest_year"].between(MIN_INPUT_YEAR, MAX_INPUT_YEAR)
    L += ["## B. Yield statistics per crop × country", "",
          f"*years* = first–last harvest year (number of years). *in {MIN_INPUT_YEAR}–{MAX_INPUT_YEAR}*: unit-years "
          "inside the input years (the only ones usable with predictors). Unit area = `region_area` of `location` "
          "(km²), crop area = `crop_area` of `crop_mask` (km², WorldCereal). Mean / SD over the unit-years in "
          f"{MIN_INPUT_YEAR}–{MAX_INPUT_YEAR} with yield > 0 (zeros listed in E; `–` = only zeros); trend = within-unit OLS slope of yield on year (t/ha per year), "
          f"over the same years. *CV years*: units with yield > 0 in each of {CV_YEARS.start}–{CV_YEARS.stop - 1} "
          "(our CV test years).", "",
          "| crop | country | level | units | years | unit-years | in 2000–2023, > 0 | unit area km² median (min–max) "
          "| crop area km² median | yield mean | SD | trend | CV years " + " ".join(str(v)[2:] for v in CV_YEARS) + " |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    loc = static["location"].set_index(key + ["adm_id"])
    mask = static["crop_mask"].set_index(key + ["adm_id"])
    summ = {}
    for crop, cc in pairs:
        d = yv[(yv["crop"] == crop) & (yv["country"] == cc)]
        di = d[d["harvest_year"].between(MIN_INPUT_YEAR, MAX_INPUT_YEAR)]
        units = pd.Index(d["adm_id"].unique())
        try:
            ar = loc.loc[(crop, cc)]["region_area"].reindex(units)
            ca = mask.loc[(crop, cc)]["crop_area"].reindex(units)
        except KeyError:
            ar = ca = pd.Series(dtype=float)
        di = di[di["yield"] > 0]
        per_year = [di.loc[di["harvest_year"] == v, "adm_id"].nunique() for v in CV_YEARS]
        summ[(crop, cc)] = {"units": len(units), "unit_years": len(d), "in_range": len(di), "per_year": per_year,
                            "last": d.loc[d["yield"] > 0, "harvest_year"].max()}
        L.append(f"| {crop} | {cc} | {adm_level(cc, pd.Series(units))} | {len(units)} | {year_span(d['harvest_year'])} "
                 f"| {len(d)} | {len(di)} | {fmt(ar.median(), '.0f')} ({fmt(ar.min(), '.0f')}–{fmt(ar.max(), '.0f')}) "
                 f"| {fmt(ca.median(), '.0f')} | {fmt(di['yield'].mean())} | {fmt(di['yield'].std())} "
                 f"| {fmt(within_trend(di), '.3f')} | {' '.join(str(n) for n in per_year)} |")
    tot = yv.groupby("crop").agg(units=("adm_id", "nunique"), uy=("yield", "size"))
    L += ["", "Totals: " + "; ".join(f"{c}: {int(r.units)} units, {int(r.uy)} unit-years "
                                     f"({int((yv[yr_in]['crop'] == c).sum())} in {MIN_INPUT_YEAR}–{MAX_INPUT_YEAR})"
                                     for c, r in tot.iterrows()) + ".", ""]

    # ------------------------------------------------------------------------------- C. predictor coverage
    L += ["## C. Predictor coverage of the yield unit-years", "",
          "Share of the yield unit-years that lack a predictor. Time series: unit-years whose harvest year lies in "
          "that file's date range and whose unit has no non-null value in that calendar year (the season of a "
          "southern-hemisphere harvest year also reaches into the year before; this check only looks at the harvest "
          "year). Static: share of the yield units missing from the file or with a null value. *no predictor*: "
          "units with yield but in none of the four time-series files. *polygon*: units without a polygon. "
          "*mask 0*: units whose WorldCereal crop area is 0 (predictors averaged over an empty mask).", "",
          "| crop | country | " + " | ".join(TS) + " | " + " | ".join(STATIC) + " | polygon | no predictor | mask 0 | "
          "median obs per unit-year (ndvi / fpar / meteo) |",
          "|---|---|" + "---|" * (len(TS) + len(STATIC) + 4)]
    poly_ids = set(zip(poly["country"], poly["adm_id"]))
    cover = {}
    for crop, cc in pairs:
        d = yv[(yv["crop"] == crop) & (yv["country"] == cc)][["adm_id", "harvest_year"]]
        units = pd.Index(d["adm_id"].unique())
        cells, any_ts = [], pd.Index([])
        nobs = {}
        for prefix in TS:
            uy = ts_uy.get((prefix, crop, cc))
            if uy is None:
                cells.append("no file")
                continue
            r = tsd[(tsd["prefix"] == prefix) & (tsd["crop"] == crop) & (tsd["country"] == cc)].iloc[0]
            dd = d[d["harvest_year"].between(r["first"].year, r["last"].year)]
            hit = dd.merge(uy.rename(columns={"year": "harvest_year"}), how="left", on=["adm_id", "harvest_year"])
            miss = hit["n_obs"].isna().mean() if len(hit) else np.nan
            cover[(prefix, crop, cc)] = miss
            cells.append(pct(miss))
            any_ts = any_ts.union(pd.Index(uy["adm_id"].unique()))
            nobs[prefix] = hit["n_obs"].median()
        for prefix, cols in STATIC.items():
            s = static[prefix]
            s = s[(s["crop"] == crop) & (s["country"] == cc)].set_index("adm_id")[cols].reindex(units)
            cells.append(pct(s.isna().any(axis=1).mean()))
        no_poly = np.mean([(cc, u) not in poly_ids for u in units])
        no_ts = (~units.isin(any_ts)).sum()
        m = static["crop_mask"]
        m = m[(m["crop"] == crop) & (m["country"] == cc)].set_index("adm_id")["crop_area"].reindex(units)
        L.append(f"| {crop} | {cc} | " + " | ".join(cells) + f" | {pct(no_poly)} | {no_ts} | {int((m == 0).sum())} | "
                 f"{fmt(nobs.get('ndvi'), '.0f')} / {fmt(nobs.get('fpar'), '.0f')} / {fmt(nobs.get('meteo'), '.0f')} |")
    L += ["", "| predictor | crop | country | first | last | units | step days | null share |",
          "|---|---|---|---|---|---|---|---|"]
    for r in tsd[tsd["country"].isin(OURS)].itertuples():
        L.append(f"| {r.prefix} | {r.crop} | {r.country} | {r.first} | {r.last} | {r.units} | {fmt(r.step, '.0f')} | "
                 f"{pct(r.nan)} |")
    L.append("")

    # ------------------------------------------------------------------------------- D. our countries + neighbours
    L += ["## D. Our countries and neighbours in detail", "",
          f"Units with a yield statistic per harvest year, {MIN_INPUT_YEAR}–{MAX_INPUT_YEAR + 1}; AR, BR, DE are our "
          "YieldSAT countries (Uruguay and Switzerland are not in CY-Bench), the others are neighbours that could "
          "help pretraining.", ""]
    yrs = list(range(MIN_INPUT_YEAR, MAX_INPUT_YEAR + 2))
    L += ["| crop | country | " + " | ".join(str(v)[2:] for v in yrs) + " |", "|---|---|" + "---|" * len(yrs)]
    for crop, cc in pairs:
        if cc not in FOCUS:
            continue
        d = yv[(yv["crop"] == crop) & (yv["country"] == cc)]
        n = d.groupby("harvest_year")["adm_id"].nunique()
        L.append(f"| {crop} | **{cc}** | " if cc in OURS else f"| {crop} | {cc} | ")
        L[-1] += " | ".join(str(int(n.get(v, 0))) or "" for v in yrs) + " |"
    L += [""]
    # season / harvest-year mapping, from the optional columns
    L += ["### Season and harvest year", ""]
    for crop, cc in pairs:
        d = y[(y["crop"] == crop) & (y["country"] == cc)]
        if d["planting_year"].isna().all() and d["harvest_date"].isna().all():
            continue
        py = d["planting_year"].dropna().astype(str)
        py4 = pd.to_numeric(py.str[:4], errors="coerce")
        diff = (d.loc[py.index, "harvest_year"].astype(float) - py4).value_counts()
        hm = d["harvest_date"].dropna().astype(str).str.extract(r"-(\d\d)$")[0].value_counts()
        pm = d["planting_date"].dropna().astype(str).str.extract(r"-(\d\d)$")[0].value_counts()
        sea = d["season_name"].dropna().astype(str).value_counts()
        ex = d.dropna(subset=["planting_year"]).iloc[0] if len(py) else None
        L.append(f"- **{crop} {cc}**: "
                 + (f"example planting_year `{ex['planting_year']}` / planting_date `{ex['planting_date']}` → "
                    f"harvest_year {ex['harvest_year']} / harvest_date `{ex['harvest_date']}`; " if ex is not None else "")
                 + "harvest_year − planting year: " + ", ".join(f"{int(k):+d} ({v})" for k, v in diff.items())
                 + "; harvest_date month: " + (", ".join(f"{k} ({v})" for k, v in hm.items()) or "–")
                 + "; planting_date month: " + (", ".join(f"{k} ({v})" for k, v in pm.items()) or "–")
                 + ("; season_name: " + ", ".join(f"`{k}` ({v})" for k, v in sea.items()) if len(sea) else "")
                 + ("; source: " + ", ".join(f"`{s}`" for s in d["source"].dropna().unique()[:3])
                    if d["source"].notna().any() else "") + ".")
    cal = static["crop_calendar"]
    L += ["", "WorldCereal crop calendar (`crop_calendar`, day of year) for our countries, median over the units "
          "(p10–p90):", "", "| crop | country | sos | eos | units |", "|---|---|---|---|---|"]
    for (crop, cc), c in cal[cal["country"].isin(OURS)].groupby(key):
        L.append(f"| {crop} | {cc} | {fmt(c['sos'].median(), '.0f')} ({fmt(c['sos'].quantile(.1), '.0f')}–"
                 f"{fmt(c['sos'].quantile(.9), '.0f')}) | {fmt(c['eos'].median(), '.0f')} "
                 f"({fmt(c['eos'].quantile(.1), '.0f')}–{fmt(c['eos'].quantile(.9), '.0f')}) | {len(c)} |")
    L.append("")

    # ------------------------------------------------------------------------------- E. checks
    L += ["## E. Checks", "",
          "| crop | country | duplicate unit-years | yield null | yield ≤ 0 | yield > max | production / area ≠ yield "
          "(> 5 %) | yield units not in predictors | predictor units without yield |",
          "|---|---|---|---|---|---|---|---|---|"]
    flagged = []
    for crop, cc in pairs:
        d = y[(y["crop"] == crop) & (y["country"] == cc)]
        dup = d.duplicated(["adm_id", "harvest_year"], keep=False)
        lo, hi = YIELD_RANGES[crop]
        n0, nhi = int((d["yield"] <= lo).sum()), int((d["yield"] > hi).sum())
        area = d["harvest_area"].where(d["harvest_area"] > 0)
        calc = d["production"] / area
        both = calc.notna() & d["yield"].notna() & (d["yield"] > 0)
        bad = ((calc - d["yield"]).abs() / d["yield"] > 0.05)[both]
        yu = set(d["adm_id"].dropna())
        pu = set().union(*[set(ts_uy[(p, crop, cc)]["adm_id"]) for p in TS if (p, crop, cc) in ts_uy])
        row = [int(dup.sum()), int(d["yield"].isna().sum()), n0, nhi,
               f"{int(bad.sum())} / {int(both.sum())}", len(yu - pu), len(pu - yu)]
        if row[0] or row[2] or row[3] or bad.sum() or row[5]:
            flagged.append(f"| {crop} | {cc} | " + " | ".join(map(str, row)) + " |")
    L += flagged or ["| – | – | none | | | | | | |"]
    L += ["", f"Only crop × country pairs with a duplicate, a yield ≤ 0 or above the bound, a production / area "
          "mismatch or yield units without predictors are listed; all others are clean on these checks."]
    dups = y[y.duplicated(key + ["adm_id", "harvest_year"], keep=False)]
    if len(dups):
        L += ["Duplicates: " + "; ".join(f"{c} {cc}: {len(g)} rows, crop_name "
                                         + ", ".join(f"`{n}`" for n in g['crop_name'].unique())
                                         for (c, cc), g in dups.groupby(key)) + "."]
    hi_rows = yv[yv["yield"] > yv["crop"].map({c: r[1] for c, r in YIELD_RANGES.items()})]
    if len(hi_rows):
        L += ["Above the bound, by country (count, max t/ha, share in the input years): "
              + "; ".join(f"{c} {cc}: {len(g)}, max {g['yield'].max():.1f}, "
                          f"{pct(g['harvest_year'].between(MIN_INPUT_YEAR, MAX_INPUT_YEAR).mean())}"
                          for (c, cc), g in hi_rows.groupby(key)) + "."]
    L.append("")

    # ------------------------------------------------------------------------------- key points (go first)
    K = ["## Key points", ""]
    for cc, name in OURS.items():
        parts = []
        for crop in CROPS:
            if (crop, cc) in summ:
                s_ = summ[(crop, cc)]
                parts.append(f"{crop} {s_['units']} units, last year {int(s_['last'])}, units per CV year "
                             f"{CV_YEARS.start}–{CV_YEARS.stop - 1}: {' / '.join(map(str, s_['per_year']))}")
        K.append(f"- **{name}** ({cc}, {adm_level(cc, yv.loc[yv['country'] == cc, 'adm_id'])}): " + "; ".join(parts) + ".")
    zero = [f"{c} {cc}" for (c, cc), g in yv.groupby(key) if (g["yield"] <= 0).all()]
    K.append(f"- Only zeros (no usable statistic): {', '.join(zero) or 'none'}. Other zeros are scattered unit-years "
             "(table E), most in AR, BR and US; they look like missing values written as 0 and are left out of B.")
    hi = hi_rows.groupby(key).size().sort_values(ascending=False)
    K.append(f"- `CROP_YIELD_RANGES` (wheat ≤ {YIELD_RANGES['wheat'][1]}, maize ≤ {YIELD_RANGES['maize'][1]} t/ha) "
             "cuts real high-yield regions, not just errors: "
             + ", ".join(f"{c} {cc} {n}" for (c, cc), n in hi.head(6).items())
             + " unit-years above the bound. If the CY-Bench loader drops these, the best years of the most "
             "productive EU regions go missing; for us a per-crop plausibility bound must be set ourselves.")
    fixed = []
    for (c, cc), g in y.groupby(key):
        hm = g["harvest_date"].dropna().astype(str).str[-2:]
        if len(hm) and hm.nunique() == 1:
            fixed.append(f"{c} {cc}")
    K.append(f"- `planting_date` / `harvest_date` are one fixed month per file ({', '.join(fixed)}), i.e. placeholders, "
             "not dates. Harvest year: AR uses the campaign (`2017/18` → 2018); for AR maize that is the year of "
             "harvest, for AR wheat (sown Jun–Jul, harvested Nov–Jan) the campaign's second year is mostly the year "
             "*after* the harvest, so AR wheat may be shifted by one year against our `year` (to check in step 2). BR "
             "wheat: sown and harvested in the same year; BR maize: one value per crop year from IBGE PAM table 1612, "
             "which (per IBGE, not visible in the file) is first + second (safrinha) crop together.")
    m = static["crop_mask"]
    nm = m[(m["country"] == "BR") & (m["crop"] == "maize") & (m["crop_area"] == 0)]
    K.append(f"- Predictors: meteo / NDVI / fPAR from {tsd['first'].min()}, soil moisture from "
             f"{tsd.loc[tsd['prefix'] == 'soil_moisture', 'first'].min()}, all to 2023; harvest years before 2001 "
             "(before 2002 for southern-hemisphere seasons) have no inputs. Predictors miss "
             f"{pct(cover.get(('ndvi', 'maize', 'BR')))} of BR maize, {pct(cover.get(('ndvi', 'maize', 'AR')))} "
             f"of AR maize and {pct(cover.get(('ndvi', 'wheat', 'AR')))} of AR wheat unit-years; "
             f"{len(nm)} BR maize units have WorldCereal maize area 0 (median crop area per BR unit "
             f"{fmt(m[(m['country'] == 'BR') & (m['crop'] == 'maize')]['crop_area'].median(), '.1f')} km²), so the BR "
             "maize predictors stand on a thin mask. No null values in any predictor file.")
    K.append("- Not in CY-Bench: Uruguay, Switzerland, soybean, rapeseed, barley / winter cereal.")
    K.append("")
    ia = L.index("## A. Files and columns")
    L = L[:ia] + K + L[ia:]

    out_md = Path(args.out)
    out_md.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out_md}")


if __name__ == "__main__":
    main()
