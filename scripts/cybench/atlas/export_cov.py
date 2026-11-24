"""Coverage chapter data: simplified region polygons, per-region attributes per crop, group x year reporting counts."""
import json
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, "/home/oscipal/cropyield")
from src import cybench as cb
from src.config import load_paths

cyb = load_paths()["work_dir"] / "cybench"
TOL = 0.02

# ---- polygons: simplified, quantised to 0.01 deg, delta-encoded rings
P = gpd.read_parquet(cyb / "polygons.parquet")
P["geometry"] = P.geometry.simplify(TOL, preserve_topology=True)
geo = {}
for adm, g in zip(P["adm_id"], P.geometry):
    if g is None or g.is_empty:
        continue
    rings = []
    polys = g.geoms if g.geom_type == "MultiPolygon" else [g]
    for p in polys:
        if p.area < 1e-4:            # drop slivers < ~1 km2
            continue
        c = np.round(np.asarray(p.exterior.coords)[:, :2] * 100).astype(int)   # some files are POLYGON Z
        if len(c) < 4:
            continue
        d = np.vstack([c[:1], np.diff(c, axis=0)])
        rings.append(d.ravel().tolist())
    if rings:
        geo[adm] = rings

# ---- per-region attributes per crop (our year axis, shifts in use)
U = pd.read_parquet(cyb / "audit_units.parquet")
lab = cb.labels(cyb, clean=True)
raw = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "adm_name", "harvest_year", "yield"])
names = raw.drop_duplicates("adm_id").set_index("adm_id")["adm_name"]
loc = pd.read_parquet(cyb / "location.parquet")
regions = []
for (crop, cc), g in lab.groupby(["crop", "country"]):
    for adm, u in g.groupby("adm_id"):
        u = u.sort_values("year")
        yv = u["yield"].to_numpy()
        rep = float(np.mean(np.isclose(yv[1:], yv[:-1]) & (np.diff(u["year"].to_numpy()) == 1))) if len(yv) > 1 else 0.0
        tr = None
        if len(u) >= 5:
            b = np.polyfit(u["year"], np.log(yv), 1)[0]
            tr = round(100 * float(np.expm1(b)), 2)
        regions.append({"c": crop, "k": cc, "a": adm, "n": len(u), "y": round(float(np.mean(yv)), 2), "t": tr,
                        "r": round(rep, 3)})
R = pd.DataFrame(regions)
A = U.set_index(["crop", "adm_id"])
def attr(row, col, default=None):
    k = (row.c, row.a)
    return A.at[k, col] if k in A.index else default
R["share"] = [attr(r, "crop_area_percentage") for r in R.itertuples()]
R["inp"] = [k in A.index for k in zip(R["c"], R["a"])]
R["jump"] = [bool(attr(r, "jump", False)) for r in R.itertuples()]
R["copy"] = [bool(attr(r, "copied", False)) for r in R.itertuples()]
R["mask0"] = [bool(attr(r, "mask0", False)) for r in R.itertuples()]
L = loc.drop_duplicates("adm_id").set_index("adm_id")
R["lat"] = R["a"].map(L["latitude"])
R["lon"] = R["a"].map(L["longitude"])
reg = []
for r in R.itertuples():
    nm = names.get(r.a, "")
    reg.append([r.c[0], r.k, r.a, "" if pd.isna(nm) else str(nm), r.n, r.y, None if pd.isna(r.t) else r.t, r.r,
                None if r.share is None or pd.isna(r.share) else round(float(r.share), 2), int(r.inp), int(r.jump),
                int(r.copy), int(r.mask0),
                None if pd.isna(r.lat) else round(float(r.lat), 2), None if pd.isna(r.lon) else round(float(r.lon), 2)])

# ---- group x year: reporting regions, all years of the file (our axis, shifts in use)
sh = cb.year_shifts(cyb)
raw = raw[raw["yield"] > 0].dropna(subset=["harvest_year"])
raw["year"] = raw["harvest_year"].astype(int) - [sh.get((c, k), 0) for c, k in zip(raw["crop"], raw["country"])]
H = raw.groupby(["crop", "country", "year"])["adm_id"].nunique().reset_index()
heat = {f"{c} {k}": {int(y): int(n) for y, n in zip(g["year"], g["adm_id"])} for (c, k), g in H.groupby(["crop", "country"])}

out = {"geo": geo, "reg": reg, "heat": heat}
s = json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
open(sys.argv[1], "w").write(s)
print(len(geo), "polygons", len(reg), "region rows", round(len(s) / 1e6, 2), "MB")
