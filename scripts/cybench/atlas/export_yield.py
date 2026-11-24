"""Yield chapter data: per-group distributions of region-year yields, and example series for every label problem."""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/oscipal/cropyield")
from src import cybench as cb
from src.config import load_paths

cyb = load_paths()["work_dir"] / "cybench"
sh = cb.year_shifts(cyb)
lab = cb.labels(cyb, clean=True)

# ---- distributions (cleaned, our axis, 2002-2023)
dist = {}
for (c, k), g in lab.groupby(["crop", "country"]):
    q = np.percentile(g["yield"], [5, 25, 50, 75, 95])
    dist[f"{c} {k}"] = {"q": [round(float(v), 2) for v in q], "n": int(len(g)), "mean": round(float(g["yield"].mean()), 2)}

# ---- raw series for examples (our axis, all years 1995-2024)
raw = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "adm_name", "harvest_year", "yield"])
raw = raw.dropna(subset=["harvest_year"])
raw["year"] = raw["harvest_year"].astype(int) - [sh.get((c, k), 0) for c, k in zip(raw["crop"], raw["country"])]
raw = raw[raw["year"].between(1995, 2024)].drop_duplicates(["crop", "country", "adm_id", "year"])
U = pd.read_parquet(cyb / "audit_units.parquet")


def series(c, k, a):
    s = raw[(raw["crop"] == c) & (raw["country"] == k) & (raw["adm_id"] == a)].sort_values("year")
    pos = s[s["yield"] > 0]
    med = pos["yield"].median() if len(pos) else np.nan
    pts = []
    prev_y, prev_v = None, None
    for r in s.itertuples():
        f = []
        if r._6 == 0:
            f.append("zero")
        elif r._6 > cb.CAP[c] or (len(pos) >= 5 and r._6 > cb.HI_RATIO * med):
            f.append("removed")
        if prev_y is not None and r.year == prev_y + 1 and r._6 > 0 and np.isclose(r._6, prev_v):
            f.append("rep")
        pts.append({"y": int(r.year), "v": round(float(r._6), 3), "f": f})
        prev_y, prev_v = r.year, r._6
    nm = s["adm_name"].dropna()
    return {"crop": c, "cc": k, "id": a, "name": str(nm.iloc[0]) if len(nm) else "", "pts": pts}


def in_window(c, k):
    return raw[(raw["crop"] == c) & (raw["country"] == k) & raw["year"].between(2002, 2023)]


ex = {}
# repeats: the unit with the most repeated values 2002-2023
for c, k in (("maize", "BR"), ("maize", "IT")):
    d = in_window(c, k).sort_values(["adm_id", "year"])
    rep = (d["adm_id"] == d["adm_id"].shift()) & (d["year"] == d["year"].shift() + 1) & pd.Series(np.isclose(d["yield"], d["yield"].shift()), index=d.index) & (d["yield"] > 0)
    n = rep.groupby(d["adm_id"]).sum()
    ex.setdefault("rep", []).append(series(c, k, n.idxmax()))
# copied: a pair of units of one group with identical values in most common years
for c, k in (("maize", "FR"), ("wheat", "DK")):
    d = in_window(c, k)
    cop = U[(U["crop"] == c) & (U["country"] == k) & U["copied"]]["adm_id"].tolist()
    best = None
    piv = d.pivot_table(index="year", columns="adm_id", values="yield")
    for a in cop:
        for b in piv.columns:
            if b == a:
                continue
            j = piv[[a, b]].dropna()
            if len(j) >= 5:
                same = np.isclose(j[a], j[b]).mean()
                if best is None or same > best[0]:
                    best = (same, a, b)
    if best:
        ex.setdefault("copy", []).append([series(c, k, best[1]), series(c, k, best[2])])
# level jump: the unit with the largest step and >= 15 years (BR), and one in Europe
for c, k in (("maize", "BR"), ("wheat", "EL")):
    u = U[(U["crop"] == c) & (U["country"] == k) & U["jump"] & (U["years"] >= 15)].sort_values("jump_step", ascending=False)
    if len(u):
        ex.setdefault("jump", []).append(series(c, k, u["adm_id"].iloc[0]))
# rounding: the unit with the largest share of whole t/ha values (>= 15 years)
for c, k in (("maize", "AR"), ("maize", "ZA")):
    d = in_window(c, k)
    d = d[d["yield"] > 0]
    sh1 = pd.Series(np.isclose(d["yield"].round(), d["yield"]), index=d.index).groupby(d["adm_id"]).mean()
    nn = d.groupby("adm_id").size()
    sh1 = sh1[nn >= 15]
    ex.setdefault("round", []).append(series(c, k, sh1.idxmax()))
# removed outliers: the unit with the largest ratio to its median
for c, k in (("maize", "BR"), ("wheat", "BR")):
    d = in_window(c, k)
    d = d[d["yield"] > 0]
    med = d.groupby("adm_id")["yield"].transform("median")
    nn = d.groupby("adm_id")["yield"].transform("size")
    r = (d["yield"] / med)[nn >= 12]
    ex.setdefault("removed", []).append(series(c, k, d.loc[r.idxmax(), "adm_id"]))
# zeros between positive years
for c, k in (("maize", "BR"), ("maize", "US")):
    d = in_window(c, k)
    z = d[d["yield"] == 0].groupby("adm_id").size()
    p = d[d["yield"] > 0].groupby("adm_id").size()
    cand = (z.reindex(p.index).fillna(0))[p >= 12]
    ex.setdefault("zeros", []).append(series(c, k, cand.idxmax()))
# a whole-year data error: ES maize 2002
for a in ("ES521", "ES415"):
    ex.setdefault("year_error", []).append(series("maize", "ES", a))
# short series: a DE maize unit with < 5 years
d = in_window("maize", "DE")
nn = d[d["yield"] > 0].groupby("adm_id").size()
ex["short"] = [series("maize", "DE", nn[nn < 5].index[0])]

out = {"dist": dist, "ex": ex}
s = json.dumps(out, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
open(sys.argv[1], "w").write(s)
print(round(len(s) / 1e3), "kB")
for k, v in ex.items():
    for e in v:
        e = e if isinstance(e, list) else [e]
        print(k, [(x["cc"], x["id"], x["name"], len(x["pts"])) for x in e])
