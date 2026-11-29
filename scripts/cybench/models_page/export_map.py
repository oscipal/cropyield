"""World-map data of the models page: region polygons (map_geo.json, Equal Earth km) and per run the R² and skill of
every region over its test years (map_vals.json, int8 x 100 clipped to +-1 as base64, -128 = fewer than MIN_YEARS test
years). Only regions with a polygon and enough test years in at least one run.

    python -I export_map.py map_geo.json map_vals.json          # both (geometry ~1 min)
    python -I export_map.py - map_vals.json                     # values only (geometry unchanged)
"""
import base64
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, "/home/oscipal/cropyield")
from src import cybench as cb  # noqa: E402
from src.config import load_paths  # noqa: E402

cyb = load_paths()["work_dir"] / "cybench"
CRS = "EPSG:8857"   # Equal Earth
TOL_KM = 3          # simplification of the region polygons
LAND = Path("/scratch2/oscipal/cropyield/lib/python3.13/site-packages/pyogrio/tests/fixtures/naturalearth_lowres/"
            "naturalearth_lowres.shp")
MIN_YEARS = 8       # test years a region needs for its own R² (as MIN_TEST_YEARS of the groups)


def rings(g) -> list[list[int]]:
    """Exterior rings of a (multi)polygon in km, flattened x, y, without slivers below 1 km²."""
    out = []
    for p in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
        if p.geom_type != "Polygon" or p.area < 1e6:
            continue
        c = np.round(np.asarray(p.exterior.coords)[:, :2] / 1000).astype(int)
        c = c[np.r_[True, np.any(np.diff(c, axis=0) != 0, axis=1)]]
        if len(c) >= 4:
            out.append(c.ravel().tolist())
    return out


def geometry(keep: set[str]) -> dict:
    P = gpd.read_parquet(cyb / "polygons.parquet")
    P = P[P["adm_id"].isin(keep)].copy()
    P["geometry"] = shapely.make_valid(shapely.force_2d(P.geometry.to_numpy()))
    P = P.to_crs(CRS)
    P["geometry"] = P.geometry.simplify(TOL_KM * 1000, preserve_topology=True)
    units = {a: r for a, g in zip(P["adm_id"], P.geometry) if g is not None and not g.is_empty and (r := rings(g))}
    land = gpd.read_file(LAND).to_crs(CRS)
    land["geometry"] = land.geometry.simplify(TOL_KM * 1000)
    return {"units": units, "land": [r for g in land.geometry for r in rings(g)]}


def b64(v: np.ndarray) -> str:
    q = np.where(np.isnan(v), -128, np.round(np.clip(v, -1, 1) * 100)).astype(np.int8)
    return base64.b64encode(q.tobytes()).decode()


def values() -> dict:
    runs = cb.region_runs(cyb / "baselines_world")
    test = {n: r[r["role"] == "test"].assign(pred=lambda d: d["trend"] if n == "trend_none" else d["pred"])
            for n, r in runs.items()}
    keys = (pd.concat([t[["crop", "country", "adm_id"]] for t in test.values()]).drop_duplicates()
            .sort_values(["country", "crop", "adm_id"]).reset_index(drop=True))
    have = set(pd.read_parquet(cyb / "polygons.parquet", columns=["adm_id"])["adm_id"])
    keys = keys[keys["adm_id"].isin(have)]
    keys = keys[keys.join(test["trend_none"].groupby(["crop", "adm_id"]).size().rename("n"), on=["crop", "adm_id"])["n"]
                >= MIN_YEARS].reset_index(drop=True)
    out = {"crop": keys["crop"].tolist(), "country": keys["country"].tolist(), "adm": keys["adm_id"].tolist(),
           "runs": {}, "group": {}}
    for n, t in test.items():
        e = t.assign(se=(t["obs"] - t["pred"]) ** 2, st=(t["obs"] - t["trend"]) ** 2)
        e["sm"] = (e["obs"] - e.groupby(["crop", "adm_id"])["obs"].transform("mean")) ** 2
        a = e.groupby(["crop", "adm_id"]).agg(n=("obs", "size"), se=("se", "sum"), st=("st", "sum"), sm=("sm", "sum"))
        a = a[a["n"] >= MIN_YEARS]
        a["r2"] = 1 - a["se"] / a["sm"].where(a["sm"] > 0)
        a["skill"] = 1 - a["se"] / a["st"].where(a["st"] > 0)
        m = keys.join(a, on=["crop", "adm_id"])
        out["runs"][n] = {"r2": b64(m["r2"].to_numpy(float)), "skill": b64(m["skill"].to_numpy(float))}
        g = e.assign(sg=(e["obs"] - e.groupby(["crop", "country"])["obs"].transform("mean")) ** 2) \
            .groupby(["crop", "country"])[["se", "sg"]].sum()   # group R² over all test region-years pooled
        out["group"][n] = {f"{c} {k}": round(float(1 - r.se / r.sg), 3) for (c, k), r in g.iterrows() if r.sg > 0}
    return out


if __name__ == "__main__":
    geo_out, vals_out = sys.argv[1:3]
    v = values()
    json.dump(v, open(vals_out, "w"), separators=(",", ":"))
    if geo_out != "-":
        json.dump(geometry(set(v["adm"])), open(geo_out, "w"), separators=(",", ":"))
    print("runs:", len(v["runs"]), "regions:", len(v["adm"]))
