"""250 m MODIS NDVI for the CY-Bench regions via Google Earth Engine, with a crop mask per year (user, 2026-11-23:
CY-Bench's NDVI is 5 km MOD09CMG with one static crop mask, WorldCereal 2021, for all years; "can we use the actual crop
mask from the year?"). Test on maize DE and maize US (Corn Belt) before a world run. Trains nothing.

    python -I scripts/cybench/13_ndvi250.py                  # masks (batch exports), NDVI, report
    python -I scripts/cybench/13_ndvi250.py --report-only    # report from the saved series

NDVI: MOD13Q1 (Terra) and MYD13Q1 (Aqua) v6.1, 16-day composites at 250 m offset by 8 days (Aqua from July 2002), so
one composite every 8 days, dated at its first day as CY-Bench's 8-day composites; pixels with SummaryQA <= QA_MAX
(0 good, 1 marginal; 2 snow, 3 cloud dropped).
Crop weight per 250 m pixel = share of crop pixels of a finer mask (reduceResolution, mean), stored as an Earth Engine
asset per group (band per mask, 0..250 = 0..100 %), on the MODIS sinusoidal grid:
    static  WorldCereal 2021 (maize: product maize; wheat: winter + spring cereals), as CY-Bench (which resamples it to
            500 m) but at 250 m
    yearly  the crop map of that year where one exists: USDA CDL (US, 2008+), EUCROPMAP (EU, 2018 and 2022); else the
            GLAD cropland of the nearest map year (2003, 2007, 2011, 2015, 2019; 30 m) x WorldCereal 2021 crop type
Region mean = sum(NDVI x weight) / sum(weight) over the pixel centres in the region with a valid NDVI (as CY-Bench:
AFI-weighted mean over pixel centres); valid = that weight / all crop weight in the region. Composites with valid <
MIN_VALID are dropped.
Report: season NDVI peak / mean (240 days before the WorldCereal end of season, as 09_year_shifts.py) of CY-Bench's NDVI
and of both 250 m variants, on the same unit-years, against the cleaned yield: within-unit anomalies (unit mean and
one common trend removed), r, R² in sample and leave one year out, r of the yearly means; crop area of the masks
against CY-Bench's crop area and the reported harvested area; Earth Engine compute (EECU) per step.
Outputs: <work_dir>/cybench/ndvi250/<crop>_<cc>.parquet (adm_id, date, sat, mask, ndvi, valid, crop_ha, source),
<crop>_<cc>_usage.json, docs/cybench_ndvi250_test.md.
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import ee
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

ys = importlib.import_module("09_year_shifts")
oy = importlib.import_module("10_odd_years")

PROJECT = "aicoding-491811"
ASSETS = f"projects/{PROJECT}/assets/cybench_ndvi250"
YEARS = range(2001, 2024)
QA_MAX = 1
MIN_VALID = 0.5
SCALE = 250                     # weight band 0..SCALE = 0..100 % crop
FINE = 20                       # m, WorldCereal read at this scale for the shares (10 m native)
GLAD_YEARS = (2003, 2007, 2011, 2015, 2019)
WC = "ESA/WorldCereal/2021/MODELS/v100"
WC_PRODUCTS = {"maize": ["maize"], "wheat": ["wintercereals", "springcereals"]}
CDL_CLASSES = {"maize": [1, 225, 226, 228, 237, 241],                  # corn + double crops with corn
               "wheat": [22, 23, 24, 26, 225, 236, 238]}              # durum, spring, winter wheat + doubles
EUCROP_CLASSES = {"maize": [216], "wheat": [211, 212]}
EUCROP_YEARS = {2018: "EU28_2018", 2022: "EU27_2022"}
EU = set(cb.EUROPE)
US_STATES = {"19": "IA", "17": "IL", "18": "IN", "31": "NE"}         # test subset: Corn Belt
GROUPS = [("maize", "DE"), ("maize", "US")]
CHUNK = 60
THREADS = 8
PIXEL_HA = 231.656358 ** 2 / 1e4


# ---------------------------------------------------------------------------------------------------------- masks
def yearly_key(crop: str, cc: str, y: int) -> str:
    if cc == "US" and y >= 2008:
        return f"cdl{y}"
    if cc in EU and y in EUCROP_YEARS:
        return f"eucrop{y}"
    g = min(GLAD_YEARS, key=lambda a: (abs(a - y), a))
    return f"glad{g}"


def fine_mask(crop: str, key: str, region: ee.Geometry) -> ee.Image:
    """Binary crop mask (1 crop, 0 else) with a fine default projection."""
    wcc = ee.ImageCollection(WC).filter(ee.Filter.inList("product", WC_PRODUCTS[crop])).filterBounds(region)
    wproj = wcc.first().projection().atScale(FINE)
    wc = wcc.select("classification").max().eq(100).unmask(0).setDefaultProjection(wproj)
    if key == "wc":
        return wc
    if key.startswith("cdl"):
        img = ee.Image(f"USDA/NASS/CDL/{key[3:]}").select("cropland")
        return img.remap(CDL_CLASSES[crop], [1] * len(CDL_CLASSES[crop]), 0).unmask(0) \
            .setDefaultProjection(img.projection())
    if key.startswith("eucrop"):
        img = ee.Image(f"JRC/D5/EUCROPMAP/V1/{EUCROP_YEARS[int(key[6:])]}").select("classification")
        return img.remap(EUCROP_CLASSES[crop], [1] * len(EUCROP_CLASSES[crop]), 0).unmask(0) \
            .setDefaultProjection(img.projection().atScale(FINE))
    glad = ee.ImageCollection(f"users/potapovpeter/Global_cropland_{key[4:]}").mosaic().eq(1).unmask(0)
    return wc.multiply(glad).setDefaultProjection(wproj)


def modis_grid() -> dict:
    p = ee.Image("MODIS/061/MOD13Q1/2018_07_12").select("NDVI").projection().getInfo()
    return {"crs": p["crs"], "crsTransform": p["transform"]}


def weight_image(crop: str, keys: list[str], grid: dict, region: ee.Geometry) -> ee.Image:
    bands = []
    for k in keys:
        share = fine_mask(crop, k, region).reduceResolution(ee.Reducer.mean(), maxPixels=1024)
        bands.append(share.reproject(crs=grid["crs"], crsTransform=grid["crsTransform"])
                     .multiply(SCALE).round().toUint8().rename(k))
    return ee.Image.cat(bands)


def ensure_folder() -> None:
    try:
        ee.data.getAsset(ASSETS)
    except ee.EEException:
        ee.data.createAsset({"type": "FOLDER"}, ASSETS)


def export_weights(crop: str, cc: str, keys: list[str], region: list[float], grid: dict) -> dict:
    """Batch export of the weight bands to an asset (once); returns the task's EECU seconds."""
    aid = f"{ASSETS}/w_{crop}_{cc}"
    try:
        have = ee.Image(aid).bandNames().getInfo()
        if set(keys) <= set(have):
            return {"asset": aid, "eecu_s": 0.0, "reused": True}
        ee.data.deleteAsset(aid)
    except ee.EEException:
        pass
    geom = ee.Geometry.Rectangle(region, None, False)
    task = ee.batch.Export.image.toAsset(image=weight_image(crop, keys, grid, geom), description=f"w_{crop}_{cc}",
                                         assetId=aid, region=geom,
                                         crs=grid["crs"], crsTransform=grid["crsTransform"], maxPixels=1e12,
                                         pyramidingPolicy={k: "mean" for k in keys})
    task.start()
    t0 = time.time()
    while True:
        st = ee.data.getTaskStatus(task.id)[0]
        if st["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(30)
    if st["state"] != "COMPLETED":
        raise RuntimeError(f"export w_{crop}_{cc}: {st}")
    print(f"  weights {crop} {cc}: {len(keys)} bands, {time.time() - t0:.0f} s, "
          f"{st.get('batch_eecu_usage_seconds', 0):.0f} EECU-s", flush=True)
    return {"asset": aid, "eecu_s": float(st.get("batch_eecu_usage_seconds", 0)), "reused": False}


# ----------------------------------------------------------------------------------------------------------- NDVI
def composites(y: int) -> list[tuple[str, str]]:
    out = []
    for sat, coll in (("T", "MODIS/061/MOD13Q1"), ("A", "MODIS/061/MYD13Q1")):
        ids = ee.ImageCollection(coll).filterDate(f"{y}-01-01", f"{y + 1}-01-01").aggregate_array("system:index")
        out += [(sat, f"{coll}/{i}") for i in ids.getInfo()]
    return sorted(out, key=lambda t: t[1].split("/")[-1])


def stack(W: ee.Image, comps: list[tuple[str, str]], ykey: str) -> ee.Image:
    ws, wy = W.select("wc").divide(SCALE), W.select(ykey).divide(SCALE)
    bands = [ws.rename("ws"), wy.rename("wy")]
    for i, (_, cid) in enumerate(comps):
        img = ee.Image(cid)
        nd = img.select("NDVI").multiply(1e-4).updateMask(img.select("SummaryQA").lte(QA_MAX))
        bands += [nd.multiply(ws).rename(f"c{i}_ns"), ws.updateMask(nd.mask()).rename(f"c{i}_vs"),
                  nd.multiply(wy).rename(f"c{i}_ny"), wy.updateMask(nd.mask()).rename(f"c{i}_vy")]
    return ee.Image.cat(bands)


def eecu(buf: io.StringIO) -> float:
    s = 0.0
    for line in buf.getvalue().splitlines():
        tok = line.split()
        try:
            s += float(tok[0])
        except (ValueError, IndexError):
            pass
    return s


def fetch(job: tuple) -> tuple[list[dict], float]:
    asset, grid, feats, y, comps, ykey = job
    fc = ee.FeatureCollection(feats)
    img = stack(ee.Image(asset), comps, ykey)
    for attempt in range(4):
        buf = io.StringIO()
        try:
            with ee.profilePrinting(destination=buf):
                res = img.reduceRegions(collection=fc, reducer=ee.Reducer.sum().unweighted(), crs=grid["crs"],
                                        crsTransform=grid["crsTransform"], tileScale=2).getInfo()
            break
        except ee.EEException as e:
            if attempt == 3:
                raise
            print(f"    retry {y}: {str(e)[:120]}", flush=True)
            time.sleep(20 * (attempt + 1))
    rows = []
    for f in res["features"]:
        p = f["properties"]
        for i, (sat, cid) in enumerate(comps):
            day = pd.Timestamp(cid.split("/")[-1].replace("_", "-"))
            for m, w in (("static", "s"), ("yearly", "y")):
                tot, v, n = p.get(f"w{w}", 0) or 0, p.get(f"c{i}_v{w}", 0) or 0, p.get(f"c{i}_n{w}", 0) or 0
                rows.append({"adm_id": p["adm_id"], "date": day, "sat": sat, "mask": m,
                             "ndvi": n / v if v > 0 else np.nan, "valid": v / tot if tot > 0 else np.nan,
                             "crop_ha": tot * PIXEL_HA, "source": "wc" if m == "static" else ykey})
    return rows, eecu(buf)


def features(P: gpd.GeoDataFrame) -> list[ee.Feature]:
    out = []
    for a, g in zip(P["adm_id"], P.geometry):
        g = shapely.simplify(g, 0.001, preserve_topology=True)
        out.append(ee.Feature(ee.Geometry(shapely.geometry.mapping(g), None, False), {"adm_id": a}))
    return out


def run_group(cyb: Path, crop: str, cc: str, grid: dict) -> None:
    out = cyb / "ndvi250" / f"{crop}_{cc}.parquet"
    if out.exists():
        print(f"{crop} {cc}: have {out.name}")
        return
    lab = cb.labels(cyb, {cc})
    units = set(lab.loc[lab["crop"] == crop, "adm_id"])
    P = pd.read_parquet(cyb / "polygons.parquet")
    P = P[(P["country"] == cc) & P["adm_id"].isin(units)]
    if cc == "US":
        P = P[P["adm_id"].str[3:5].isin(US_STATES)]
    P = gpd.GeoDataFrame(P, geometry=gpd.GeoSeries.from_wkb(P["geometry"]), crs=4326)
    keys = ["wc"] + sorted({yearly_key(crop, cc, y) for y in YEARS})
    print(f"{crop} {cc}: {len(P)} units, masks {keys}", flush=True)
    ensure_folder()
    usage = {"weights": export_weights(crop, cc, keys, list(P.total_bounds), grid)}
    feats = features(P)
    chunks = [feats[i:i + CHUNK] for i in range(0, len(feats), CHUNK)]
    jobs = []
    for y in YEARS:
        comps = composites(y)
        jobs += [(usage["weights"]["asset"], grid, ch, y, comps, yearly_key(crop, cc, y)) for ch in chunks]
    rows, used, t0 = [], 0.0, time.time()
    with ThreadPoolExecutor(THREADS) as ex:
        for k, (r, e) in enumerate(ex.map(fetch, jobs), 1):
            rows += r
            used += e
            if k % 20 == 0 or k == len(jobs):
                print(f"  {k} / {len(jobs)} requests, {time.time() - t0:.0f} s, {used:.0f} EECU-s", flush=True)
    usage["ndvi"] = {"requests": len(jobs), "eecu_s": used, "seconds": time.time() - t0, "units": len(P)}
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    (cyb / "ndvi250" / f"{crop}_{cc}_usage.json").write_text(json.dumps(usage, indent=1))


# --------------------------------------------------------------------------------------------------------- report
def season_ind(ts: pd.DataFrame, eos: pd.Series) -> pd.DataFrame:
    ts = ts[ts["adm_id"].isin(eos.index)].reset_index(drop=True)
    yr, left = ys.season_end(pd.to_datetime(ts["date"]), ts["adm_id"].map(eos).to_numpy())
    k = left < ys.SEASON_DAYS
    s = pd.DataFrame({"adm_id": ts["adm_id"].to_numpy()[k], "season": yr[k], "v": ts["ndvi"].to_numpy()[k]})
    a = s.groupby(["adm_id", "season"])["v"].agg(["max", "mean"])
    return a.loc[a.index.intersection(ys.complete(s))].set_axis(["peak", "mean"], axis=1)


def scores(d: pd.DataFrame, src: str) -> dict:
    y = oy.demean_trend(d, "yield")
    X = np.column_stack([oy.demean_trend(d, f"{src}_peak"), oy.demean_trend(d, f"{src}_mean")])
    Xi = np.column_stack([X, np.ones(len(y))])
    b = np.linalg.lstsq(Xi, y, rcond=None)[0]
    r2_in = 1 - ((y - Xi @ b) ** 2).sum() / (y ** 2).sum()
    p = oy.loyo_pred(X, y, d["year"].to_numpy())
    r2_loyo = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    ym = pd.DataFrame({"yr": d["year"], "y": y, "x": X[:, 0]}).groupby("yr").mean()
    return {"r_peak": np.corrcoef(y, X[:, 0])[0, 1], "r_mean": np.corrcoef(y, X[:, 1])[0, 1], "r2_in": r2_in,
            "r2_loyo": r2_loyo, "year_r": np.corrcoef(ym["y"], ym["x"])[0, 1]}


def boot_diff(d: pd.DataFrame, a: str, b: str, n: int = 300, seed: int = 0) -> tuple[float, float]:
    """90 % interval of R²(a) - R²(b), in sample, bootstrap over the years."""
    rng = np.random.default_rng(seed)
    yrs = d["year"].unique()
    g = {y: d[d["year"] == y] for y in yrs}
    out = []
    for _ in range(n):
        s = pd.concat([g[y] for y in rng.choice(yrs, len(yrs))], ignore_index=True)
        out.append(scores(s, a)["r2_in"] - scores(s, b)["r2_in"])
    return tuple(np.percentile(out, [5, 95]))


def report(cyb: Path, out_md: Path) -> None:
    cal = pd.read_parquet(cyb / "crop_calendar.parquet")
    cm = pd.read_parquet(cyb / "crop_mask.parquet")
    raw = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "harvest_area"])
    f = lambda x, s=".2f": "–" if pd.isna(x) else format(x, s)
    L = ["# 250 m MODIS NDVI with a crop mask per year (test)", "",
         f"Generated {date.today()} by `scripts/cybench/13_ndvi250.py` (plan `.claude/plans/cybench.md`). User, "
         "2026-11-23: replace CY-Bench's 5 km NDVI (MOD09CMG, static WorldCereal 2021 mask) with 250 m NDVI and a crop "
         "mask per year; test on maize DE and maize US (Corn Belt: IA, IL, IN, NE) first. Earth Engine project "
         f"`{PROJECT}` (Community tier, 150 EECU-hours / month).", "",
         "**Sources.** *CY-Bench*: their NDVI as delivered (MOD09CMG 0.05°, 8-day best pixel, WorldCereal 2021 at 500 "
         "m). *250 m static*: MOD13Q1 + MYD13Q1 (16-day, offset 8 days), SummaryQA ≤ 1, weight = WorldCereal 2021 "
         "share per 250 m pixel. *250 m yearly*: weight = the crop map of the year (US: USDA CDL from 2008; EU: "
         "EUCROPMAP 2018 / 2022), else GLAD cropland of the nearest map year × WorldCereal 2021 crop type. Composites "
         f"with < {MIN_VALID:.0%} of the crop weight valid are dropped.", "",
         "**Test.** Season NDVI peak and mean (240 days before the WorldCereal end of season), cleaned yield; both as "
         "within-unit anomalies (unit mean and one common trend removed), on the same unit-years for all sources. "
         "*r peak / r mean*: pooled r with the yield anomaly; *R² in / LOYO*: fit of the yield anomaly on peak + mean, "
         "in sample and leave one year out; *year r*: r of the yearly means (yield vs NDVI peak). ΔR² with a 90 % "
         "interval from a bootstrap over the years.", ""]
    for crop, cc in GROUPS:
        p = cyb / "ndvi250" / f"{crop}_{cc}.parquet"
        if not p.exists():
            continue
        T = pd.read_parquet(p)
        U = json.loads((cyb / "ndvi250" / f"{crop}_{cc}_usage.json").read_text())
        eos = cal[(cal["crop"] == crop) & (cal["country"] == cc)].set_index("adm_id")["eos"].dropna().round().astype(int)
        units = set(T["adm_id"])
        ind = {"cyb": oy.cached_indicators(cyb, crop, cc, eos).set_index(["adm_id", "season"])[["ndvi_peak", "ndvi_mean"]]
               .set_axis(["peak", "mean"], axis=1)}
        for m in ("static", "yearly"):
            ts = T[(T["mask"] == m) & (T["valid"] >= MIN_VALID)]
            ind[m] = season_ind(ts, eos)
        lab = cb.labels(cyb, {cc})
        lab = lab[(lab["crop"] == crop) & lab["adm_id"].isin(units)].rename(columns={"year": "season"})
        d = lab.set_index(["adm_id", "season"])
        for k, v in ind.items():
            d = d.join(v.add_prefix(f"{k}_"), how="inner")
        d = d.dropna().reset_index().rename(columns={"season": "year"})
        S = {k: scores(d, k) for k in ind}
        name = {"cyb": "CY-Bench 5 km", "static": "250 m, WorldCereal 2021", "yearly": "250 m, mask per year"}
        L += [f"## {crop} {cc}", "",
              f"{d['adm_id'].nunique()} units, {d['year'].nunique()} years, {len(d)} unit-years with all three sources "
              f"(yield units in the test: {len(units)}).", "",
              "| NDVI | r peak | r mean | R² in | R² LOYO | year r |", "|---|---|---|---|---|---|"]
        for k in ind:
            s = S[k]
            L.append(f"| {name[k]} | {f(s['r_peak'])} | {f(s['r_mean'])} | {f(s['r2_in'], '.3f')} | "
                     f"{f(s['r2_loyo'], '.3f')} | {f(s['year_r'])} |")
        L += [""]
        for a, b in (("static", "cyb"), ("yearly", "cyb"), ("yearly", "static")):
            lo, hi = boot_diff(d, a, b)
            L.append(f"- ΔR² in sample, {name[a]} − {name[b]}: {S[a]['r2_in'] - S[b]['r2_in']:+.3f} "
                     f"(90 % {lo:+.3f} … {hi:+.3f})")
        ym = T[T["mask"] == "yearly"]
        real = ym[ym["source"].str.startswith(("cdl", "eucrop"))]
        if len(real):
            yrs = sorted(pd.to_datetime(real["date"]).dt.year.unique())
            dr = d[d["year"].isin(yrs)]
            if dr["year"].nunique() >= 3:
                Sr = {k: scores(dr, k) for k in ind}
                L.append(f"- Only the years with a real crop map ({yrs[0]}–{yrs[-1]}, {len(yrs)} years, {len(dr)} "
                         "unit-years): R² in " + ", ".join(f"{name[k]} {Sr[k]['r2_in']:.3f}" for k in ind) +
                         "; LOYO " + ", ".join(f"{name[k]} {Sr[k]['r2_loyo']:.3f}" for k in ind))
        # data: valid share, crop area
        v = T[T["mask"] == "static"]
        L += ["", "**Data.** Composites (8-day steps) per unit and year: "
              f"{v.groupby(['adm_id', pd.to_datetime(v['date']).dt.year]).size().median():.0f}; valid crop weight "
              f"per composite median {v['valid'].median():.0%}, below {MIN_VALID:.0%} in {(v['valid'] < MIN_VALID).mean():.0%} "
              "of the unit-composites."]
        A = T.drop_duplicates(["adm_id", "mask", "source"])[["adm_id", "mask", "source", "crop_ha"]]
        st = A[A["mask"] == "static"].set_index("adm_id")["crop_ha"]
        c = cm[(cm["crop"] == crop) & (cm["country"] == cc)].set_index("adm_id")["crop_area"] * 100
        j = pd.concat([st, c], axis=1, keys=["ours", "cyb"]).dropna()
        L.append(f"Crop area of the static mask vs CY-Bench's crop area (WorldCereal 2021 at 500 m): sum "
                 f"{j['ours'].sum() / 1e3:,.0f} vs {j['cyb'].sum() / 1e3:,.0f} kha, r over the units "
                 f"{np.corrcoef(j['ours'], j['cyb'])[0, 1]:.2f}.")
        ya = A[A["mask"] == "yearly"].copy()
        yk = {yearly_key(crop, cc, y): y for y in YEARS}
        ya = ya[ya["source"].isin(yk)]
        ra = raw[(raw["crop"] == crop) & (raw["country"] == cc)].dropna(subset=["harvest_area", "harvest_year"])
        rows = []
        for key, g in ya.groupby("source"):
            for y in [yy for yy in YEARS if yearly_key(crop, cc, yy) == key]:
                rows.append(g.assign(year=y))
        if rows and len(ra):
            ya = pd.concat(rows)
            ra = ra.assign(year=ra["harvest_year"].astype(int)).groupby(["adm_id", "year"])["harvest_area"].sum()
            jj = ya.set_index(["adm_id", "year"])["crop_ha"].to_frame("mask").join(ra.rename("rep"), how="inner")
            jj = jj[(jj["mask"] > 0) & (jj["rep"] > 0)].reset_index()
            real_k = jj["year"].map(lambda y: yearly_key(crop, cc, y).startswith(("cdl", "eucrop")))
            for lab_, m in (("years with a real crop map", real_k), ("other years", ~real_k)):
                q = jj[m]
                if len(q) > 30 and q["year"].nunique() >= 3:
                    a1 = np.log(q["mask"]) - np.log(q["mask"]).groupby(q["adm_id"]).transform("mean")
                    a2 = np.log(q["rep"]) - np.log(q["rep"]).groupby(q["adm_id"]).transform("mean")
                    L.append(f"Yearly mask area vs reported harvested area, {lab_}: level ratio "
                             f"{q['mask'].sum() / q['rep'].sum():.2f}, r of the within-unit year-to-year changes "
                             f"{np.corrcoef(a1, a2)[0, 1]:.2f} ({len(q)} unit-years).")
        w, n = U["weights"], U["ndvi"]
        L += ["", f"**Compute.** Weight asset: {w['eecu_s'] / 3600:.2f} EECU-h ({'reused' if w.get('reused') else 'export'}); "
              f"NDVI: {n['requests']} requests, {n['eecu_s'] / 3600:.2f} EECU-h, {n['seconds'] / 60:.0f} min wall time "
              f"for {n['units']} units × {len(YEARS)} years.", ""]
    out_md.write_text("\n".join(L) + "\n")
    print(f"wrote {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--groups", nargs="+", default=[f"{c}_{k}" for c, k in GROUPS])
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_ndvi250_test.md"))
    args = ap.parse_args()
    cyb = load_paths()["work_dir"] / "cybench"
    if not args.report_only:
        ee.Initialize(project=PROJECT)
        grid = modis_grid()
        for g in args.groups:
            crop, cc = g.split("_")
            run_group(cyb, crop, cc, grid)
    report(cyb, Path(args.out))


if __name__ == "__main__":
    main()
