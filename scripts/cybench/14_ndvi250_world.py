"""World run of the 250 m NDVI with a crop mask per year (user, 2026-11-23: "ich will die volle Welt-Runde", after
the test of 13_ndvi250.py: maize US R² LOYO 0.31 -> 0.46, maize DE 0.30 -> 0.34). Every CY-Bench country with maize or
wheat labels, 2001-2023, Google Earth Engine project of 13. Trains nothing.

    python -I scripts/cybench/14_ndvi250_world.py                 # masks + NDVI per country (resumes), report
    python -I scripts/cybench/14_ndvi250_world.py --countries DE  # one country
    python -I scripts/cybench/14_ndvi250_world.py --report-only

Same NDVI as 13 (MOD13Q1 + MYD13Q1, SummaryQA <= 1, region mean weighted by crop share over pixel centres). Changes
against the test, for the cost (test: ~2.7 EECU-s per unit-year for the NDVI, masks 4-20 EECU-h per group; the world
units cover 46 M km², of which ~3 M km² crop):
- one weight asset per country for both crops (`world_w_<cc>`), clipped to the units (union, simplified), shares
  from the fine masks read at FINE_W = 60 m (Earth Engine pyramid) instead of 20 / 30 m;
- the cropland of a year without its own crop map is crop-independent: GLAD cropland share per map year as its own
  band, and the yearly weight = WorldCereal share x min(1, GLAD share of the nearest map year / GLAD share 2019)
  (= the static weight, reduced where the cropland did not exist yet); the test multiplied the masks at 20 m;
- CDL (US, 2008+) and EUCROPMAP (EU28, 2018 / 2022) as in the test, both crops of a map in one band pass;
- NDVI pixels without crop weight are dropped before the sums; EECU measured on every PROFILE_EVERY-th request.
Outputs: <work_dir>/cybench/ndvi250/world/<crop>_<cc>.parquet (adm_id, date, sat, mask, ndvi, valid, crop_ha,
source), parts/<cc>_<year>.parquet (resume), usage_<cc>.json; docs/cybench_ndvi250_world.md.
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

t13 = importlib.import_module("13_ndvi250")
oy = importlib.import_module("10_odd_years")
PROJECT, ASSETS, YEARS, QA_MAX, MIN_VALID, SCALE = t13.PROJECT, t13.ASSETS, t13.YEARS, t13.QA_MAX, t13.MIN_VALID, t13.SCALE
GLAD_YEARS, GLAD_REF = t13.GLAD_YEARS, 2019
FINE_W = 60
EU28 = {"AT", "BE", "BG", "CY", "CZ", "DE", "DK", "EE", "EL", "ES", "FI", "FR", "HR", "HU", "IE", "IT", "LT", "LU",
        "LV", "MT", "NL", "PL", "PT", "RO", "SE", "SI", "SK", "UK"}
CROPS = ("maize", "wheat")
CHUNK = 60
THREADS = 8
PROFILE_EVERY = 10
FIRST = ("DE", "US")             # run order: the test countries first (check against 13), then Europe, then the rest


# ---------------------------------------------------------------------------------------------------------- masks
def real_key(crop: str, cc: str, y: int) -> str | None:
    if cc == "US" and y >= 2008:
        return f"cdl{y}_{crop}"
    if cc in EU28 and y in t13.EUCROP_YEARS:
        return f"eucrop{y}_{crop}"
    return None


def glad_year(y: int) -> int:
    return min(GLAD_YEARS, key=lambda a: (abs(a - y), a))


def share(binary: ee.Image, proj: ee.Projection, grid: dict) -> ee.Image:
    """Share of 1-pixels per MODIS 250 m pixel, read at FINE_W, as 0..SCALE."""
    s = binary.unmask(0).setDefaultProjection(proj.atScale(FINE_W)).reduceResolution(ee.Reducer.mean(), maxPixels=64)
    return s.reproject(crs=grid["crs"], crsTransform=grid["crsTransform"]).multiply(SCALE).round().toUint8()


def weight_image(cc: str, crops: list[str], grid: dict, geom: ee.Geometry) -> ee.Image:
    bands = []
    for c in crops:
        wcc = ee.ImageCollection(t13.WC).filter(ee.Filter.inList("product", t13.WC_PRODUCTS[c])).filterBounds(geom)
        bands.append(share(wcc.select("classification").max().eq(100), wcc.first().projection(), grid)
                     .rename(f"wc_{c}"))
    for g in GLAD_YEARS:
        gc = ee.ImageCollection(f"users/potapovpeter/Global_cropland_{g}")
        bands.append(share(gc.mosaic().eq(1), gc.first().projection(), grid).rename(f"glad{g}"))
    maps = sorted({real_key(c, cc, y) .rsplit("_", 1)[0] for c in crops for y in YEARS if real_key(c, cc, y)})
    for m in maps:
        if m.startswith("cdl"):
            img = ee.Image(f"USDA/NASS/CDL/{m[3:]}").select("cropland")
            cls = t13.CDL_CLASSES
        else:
            img = ee.Image(f"JRC/D5/EUCROPMAP/V1/{t13.EUCROP_YEARS[int(m[6:])]}").select("classification")
            cls = t13.EUCROP_CLASSES
        two = ee.Image.cat([img.remap(cls[c], [1] * len(cls[c]), 0).rename(f"{m}_{c}") for c in crops])
        bands.append(share(two, img.projection(), grid))
    return ee.Image.cat(bands).clip(geom)


def band_names(cc: str, crops: list[str]) -> list[str]:
    maps = sorted({real_key(c, cc, y) for c in crops for y in YEARS if real_key(c, cc, y)})
    return [f"wc_{c}" for c in crops] + [f"glad{g}" for g in GLAD_YEARS] + maps


def export_weights(cc: str, crops: list[str], geom: ee.Geometry, bounds: list[float], grid: dict) -> dict:
    aid = f"{ASSETS}/world_w_{cc}"
    keys = band_names(cc, crops)
    try:
        if set(keys) <= set(ee.Image(aid).bandNames().getInfo()):
            return {"asset": aid, "eecu_s": 0.0, "reused": True}
        ee.data.deleteAsset(aid)
    except ee.EEException:
        pass
    img = weight_image(cc, crops, grid, geom)
    task = ee.batch.Export.image.toAsset(image=img, description=f"world_w_{cc}", assetId=aid,
                                         region=ee.Geometry.Rectangle(bounds, None, False), crs=grid["crs"],
                                         crsTransform=grid["crsTransform"], maxPixels=1e13,
                                         pyramidingPolicy={k: "mean" for k in keys})
    task.start()
    t0 = time.time()
    while True:
        st = ee.data.getTaskStatus(task.id)[0]
        if st["state"] in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(30)
    if st["state"] != "COMPLETED":
        raise RuntimeError(f"export world_w_{cc}: {st.get('error_message', st)}")
    e = float(st.get("batch_eecu_usage_seconds", 0))
    print(f"  {cc} weights: {len(keys)} bands, {time.time() - t0:.0f} s, {e / 3600:.2f} EECU-h", flush=True)
    return {"asset": aid, "eecu_s": e, "reused": False}


# ----------------------------------------------------------------------------------------------------------- NDVI
def year_weights(W: ee.Image, crop: str, cc: str, y: int) -> tuple[ee.Image, ee.Image, str]:
    ws = W.select(f"wc_{crop}").divide(SCALE)
    k = real_key(crop, cc, y)
    if k:
        return ws, W.select(k).divide(SCALE), k
    g, r = W.select(f"glad{glad_year(y)}").toFloat(), W.select(f"glad{GLAD_REF}").toFloat()
    ratio = g.divide(r.max(1)).where(r.eq(0), 1).min(1)
    return ws, ws.multiply(ratio), f"wc x glad{glad_year(y)}/{GLAD_REF}"


def stack(W: ee.Image, crops: list[str], cc: str, y: int, comps: list[tuple[str, str]]) -> tuple[ee.Image, dict]:
    ws = {c: year_weights(W, c, cc, y) for c in crops}
    anyw = ee.Image.cat([w for c in crops for w in ws[c][:2]]).reduce(ee.Reducer.max()).gt(0)
    bands = []
    for c in crops:
        bands += [ws[c][0].rename(f"{c}_ws"), ws[c][1].rename(f"{c}_wy")]
    for i, (_, cid) in enumerate(comps):
        img = ee.Image(cid)
        nd = img.select("NDVI").multiply(1e-4).updateMask(img.select("SummaryQA").lte(QA_MAX).And(anyw))
        for c in crops:
            s, yw = ws[c][0], ws[c][1]
            bands += [nd.multiply(s).rename(f"c{i}_{c}_ns"), s.updateMask(nd.mask()).rename(f"c{i}_{c}_vs"),
                      nd.multiply(yw).rename(f"c{i}_{c}_ny"), yw.updateMask(nd.mask()).rename(f"c{i}_{c}_vy")]
    return ee.Image.cat(bands), {c: ws[c][2] for c in crops}


def fetch(job: tuple) -> tuple[pd.DataFrame, float | None]:
    asset, grid, feats, cc, crops, y, comps, k = job
    img, src = stack(ee.Image(asset), crops, cc, y, comps)
    fc = ee.FeatureCollection(feats)
    prof = k % PROFILE_EVERY == 0
    res, used = None, None
    for attempt in range(5):
        buf = io.StringIO()
        try:
            call = lambda: img.reduceRegions(collection=fc, reducer=ee.Reducer.sum().unweighted(), crs=grid["crs"],
                                             crsTransform=grid["crsTransform"], tileScale=4).getInfo()
            if prof:
                with ee.profilePrinting(destination=buf):
                    res = call()
                used = t13.eecu(buf)
            else:
                res = call()
            break
        except ee.EEException as e:
            if "Profile" in str(e):
                prof = False
                continue
            if attempt == 4:
                raise
            print(f"    retry {cc} {y}: {str(e)[:120]}", flush=True)
            time.sleep(30 * (attempt + 1))
    days = [pd.Timestamp(cid.split("/")[-1].replace("_", "-")) for _, cid in comps]
    sats = [s for s, _ in comps]
    out = []
    for f in res["features"]:
        p = f["properties"]
        for c in crops:
            if not p.get(f"has_{c}"):
                continue
            for m, w in (("static", "s"), ("yearly", "y")):
                tot = p.get(f"{c}_w{w}", 0) or 0
                v = np.array([p.get(f"c{i}_{c}_v{w}", 0) or 0 for i in range(len(comps))], float)
                n = np.array([p.get(f"c{i}_{c}_n{w}", 0) or 0 for i in range(len(comps))], float)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out.append(pd.DataFrame({"crop": c, "adm_id": p["adm_id"], "date": days, "sat": sats, "mask": m,
                                             "ndvi": np.where(v > 0, n / v, np.nan),
                                             "valid": v / tot if tot > 0 else np.nan, "crop_ha": tot * t13.PIXEL_HA,
                                             "source": "wc" if m == "static" else src[c]}))
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), used


def polygonal(g):
    """2D valid polygons only: Earth Engine rejects 3D coordinates (all AR units carry a z) and the lines / points
    make_valid can leave behind."""
    g = shapely.make_valid(shapely.force_2d(g))
    if g.geom_type == "GeometryCollection":
        g = shapely.union_all([p for p in g.geoms if p.geom_type in ("Polygon", "MultiPolygon")])
    return g


def features(P: gpd.GeoDataFrame) -> list[ee.Feature]:
    out = []
    for r in P.itertuples():
        g = polygonal(shapely.simplify(r.geometry, 0.001, preserve_topology=True))
        out.append(ee.Feature(ee.Geometry(shapely.geometry.mapping(g), None, False),
                              {"adm_id": r.adm_id, "has_maize": int(r.has_maize), "has_wheat": int(r.has_wheat)}))
    return out


def run_country(cyb: Path, cc: str, lab: pd.DataFrame, poly: pd.DataFrame, grid: dict) -> None:
    root = cyb / "ndvi250" / "world"
    crops = [c for c in CROPS if ((lab["country"] == cc) & (lab["crop"] == c)).any()]
    if all((root / f"{c}_{cc}.parquet").exists() for c in crops):
        print(f"{cc}: done")
        return
    P = poly[poly["country"] == cc].copy()
    for c in CROPS:
        P[f"has_{c}"] = P["adm_id"].isin(set(lab.loc[(lab["country"] == cc) & (lab["crop"] == c), "adm_id"]))
    P = P[P["has_maize"] | P["has_wheat"]]
    P = gpd.GeoDataFrame(P, geometry=gpd.GeoSeries.from_wkb(P["geometry"]), crs=4326)
    hull = polygonal(shapely.simplify(shapely.union_all(P.geometry.buffer(0.02)), 0.02))
    geom = ee.Geometry(shapely.geometry.mapping(hull), None, False)
    print(f"{cc}: {len(P)} units, crops {crops}", flush=True)
    usage = {"weights": export_weights(cc, crops, geom, list(P.total_bounds), grid)}
    feats = features(P)
    chunks = [feats[i:i + CHUNK] for i in range(0, len(feats), CHUNK)]
    (root / "parts").mkdir(parents=True, exist_ok=True)
    t0, req, eecu = time.time(), 0, []
    for y in YEARS:
        part = root / "parts" / f"{cc}_{y}.parquet"
        if part.exists():
            continue
        comps = t13.composites(y)
        jobs = [(usage["weights"]["asset"], grid, ch, cc, crops, y, comps, req + i) for i, ch in enumerate(chunks)]
        req += len(jobs)
        with ThreadPoolExecutor(THREADS) as ex:
            res = list(ex.map(fetch, jobs))
        eecu += [e for _, e in res if e is not None]
        pd.concat([d for d, _ in res], ignore_index=True).to_parquet(part, index=False)
        print(f"  {cc} {y}: {len(jobs)} requests, {time.time() - t0:.0f} s, ~{np.mean(eecu) * req / 3600 if eecu else 0:.2f}"
              " EECU-h so far", flush=True)
    D = pd.concat([pd.read_parquet(root / "parts" / f"{cc}_{y}.parquet") for y in YEARS], ignore_index=True)
    for c in crops:
        D[D["crop"] == c].drop(columns="crop").to_parquet(root / f"{c}_{cc}.parquet", index=False)
    usage["ndvi"] = {"requests": req, "eecu_s_est": float(np.mean(eecu) * req) if eecu else None,
                     "profiled": len(eecu), "seconds": time.time() - t0, "units": len(P)}
    (root / f"usage_{cc}.json").write_text(json.dumps(usage, indent=1))


# --------------------------------------------------------------------------------------------------------- report
def report(cyb: Path, out_md: Path) -> None:
    root = cyb / "ndvi250" / "world"
    cal = pd.read_parquet(cyb / "crop_calendar.parquet")
    cm = pd.read_parquet(cyb / "crop_mask.parquet")
    lab = cb.labels(cyb)
    name = {"cyb": "CY-Bench 5 km", "static": "250 m WorldCereal 2021", "yearly": "250 m mask per year"}
    rows, eecu_h, ok = [], 0.0, []
    for p in sorted(root.glob("*_*.parquet")):
        crop, cc = p.stem.split("_")
        T = pd.read_parquet(p)
        eos = cal[(cal["crop"] == crop) & (cal["country"] == cc)].set_index("adm_id")["eos"].dropna().round().astype(int)
        if eos.empty:
            continue
        ind = {"cyb": oy.cached_indicators(cyb, crop, cc, eos).set_index(["adm_id", "season"])[["ndvi_peak", "ndvi_mean"]]
               .set_axis(["peak", "mean"], axis=1)}
        for m in ("static", "yearly"):
            ind[m] = t13.season_ind(T[(T["mask"] == m) & (T["valid"] >= MIN_VALID)], eos)
        d = lab[(lab["crop"] == crop) & (lab["country"] == cc)].rename(columns={"year": "season"}).set_index(["adm_id", "season"])
        for k, v in ind.items():
            d = d.join(v.add_prefix(f"{k}_"), how="inner")
        d = d.dropna().reset_index().rename(columns={"season": "year"})
        st = T[T["mask"] == "static"]
        ca = T.drop_duplicates(["adm_id", "mask", "source"])
        ca = ca[ca["mask"] == "static"].set_index("adm_id")["crop_ha"]
        c0 = cm[(cm["crop"] == crop) & (cm["country"] == cc)].set_index("adm_id")["crop_area"] * 100
        r = {"crop": crop, "country": cc, "units": T["adm_id"].nunique(), "unit_years": len(d),
             "years": d["year"].nunique(), "valid": st["valid"].median(), "low_valid": (st["valid"] < MIN_VALID).mean(),
             "area_ratio": ca.sum() / c0.reindex(ca.index).sum() if c0.reindex(ca.index).sum() > 0 else np.nan,
             "real_map": T.loc[T["mask"] == "yearly", "source"].str.startswith(("cdl", "eucrop")).any()}
        if len(d) >= 50 and d["year"].nunique() >= 5 and d["adm_id"].nunique() >= 3:
            S = {k: t13.scores(d, k) for k in ind}
            for k in ind:
                r[f"loyo_{k}"], r[f"yr_{k}"] = S[k]["r2_loyo"], S[k]["year_r"]
        rows.append(r)
    for u in root.glob("usage_*.json"):
        U = json.loads(u.read_text())
        eecu_h += (U["weights"]["eecu_s"] + (U["ndvi"].get("eecu_s_est") or 0)) / 3600
    R = pd.DataFrame(rows)
    R.to_parquet(root / "scores.parquet", index=False)
    f = lambda x, s=".2f": "–" if pd.isna(x) else format(x, s)
    has = R.dropna(subset=["loyo_cyb"]) if "loyo_cyb" in R else R.iloc[:0]
    eu = has["country"].isin(cb.EUROPE)
    L = ["# 250 m MODIS NDVI with a crop mask per year: world run", "",
         f"Generated {date.today()} by `scripts/cybench/14_ndvi250_world.py` (plan `.claude/plans/cybench.md`; test: "
         "`docs/cybench_ndvi250_test.md`). Same test as there per crop × country: yield anomaly on the NDVI season peak "
         "+ mean anomalies (unit mean and one common trend removed), leave one year out, same unit-years for all three "
         "NDVI sources; *year r* = r of the yearly means (yield vs NDVI peak). Masks from 60 m reads; the yearly mask "
         "is a real crop map only in the US (CDL 2008+) and the EU (EUCROPMAP 2018 / 2022), elsewhere WorldCereal 2021 "
         "reduced to the GLAD cropland of the nearest map year. Simple linear fit, not our region model.", "",
         f"{len(R)} groups, {len(has)} with scores. Earth Engine compute ≈ {eecu_h:.0f} EECU-h.", ""]
    for lab_, m in (("all", slice(None)), ("Europe", eu)):
        h = has[m]
        if len(h):
            L.append(f"- **{lab_}** ({len(h)} groups), median R² LOYO: " + ", ".join(
                f"{name[k]} {h[f'loyo_{k}'].median():.3f}" for k in ("cyb", "static", "yearly")) +
                f"; 250 m per year better than CY-Bench in {(h['loyo_yearly'] > h['loyo_cyb']).sum()} / {len(h)}, "
                f"per year better than static in {(h['loyo_yearly'] > h['loyo_static']).sum()} / {len(h)}")
    L += ["", "| group | units | unit-years | R² LOYO CY-Bench | 250 m static | 250 m per year | year r CY-Bench | "
          "per year | valid | crop area vs CY-Bench | yearly crop map |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in R.sort_values(["crop", "country"]).itertuples():
        g = f"{r.crop} **{r.country}**" if r.country in cb.EUROPE else f"{r.crop} {r.country}"
        L.append(f"| {g} | {r.units} | {r.unit_years} | {f(getattr(r, 'loyo_cyb', np.nan), '.3f')} | "
                 f"{f(getattr(r, 'loyo_static', np.nan), '.3f')} | {f(getattr(r, 'loyo_yearly', np.nan), '.3f')} | "
                 f"{f(getattr(r, 'yr_cyb', np.nan))} | {f(getattr(r, 'yr_yearly', np.nan))} | {f(r.valid, '.0%')} | "
                 f"{f(r.area_ratio)} | {'yes' if r.real_map else 'GLAD'} |")
    out_md.write_text("\n".join(L) + "\n")
    print(f"wrote {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--countries", nargs="+", default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_ndvi250_world.md"))
    args = ap.parse_args()
    cyb = load_paths()["work_dir"] / "cybench"
    if not args.report_only:
        ee.Initialize(project=PROJECT)
        grid = t13.modis_grid()
        lab = cb.labels(cyb)
        poly = pd.read_parquet(cyb / "polygons.parquet")
        have = set(lab["country"]) - set(FIRST)
        cs = args.countries or [c for c in FIRST if c in set(lab["country"])] + sorted(have & EU28) + sorted(have - EU28)
        for cc in cs:
            try:
                run_country(cyb, cc, lab, poly, grid)
            except Exception as e:      # one country failing must not stop the others
                print(f"{cc}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    report(cyb, Path(args.out))


if __name__ == "__main__":
    main()
