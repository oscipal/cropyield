"""Export the CY-Bench atlas data (shift_*.parquet, audit, labels) to one JSON for the page."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/home/oscipal/cropyield")
from src import cybench as cb
from src.config import load_paths
cyb = load_paths()["work_dir"] / "cybench"
V = pd.read_parquet(cyb / "shift_groups.parquet")
S = pd.read_parquet(cyb / "shift_stats.parquet")
C = pd.read_parquet(cyb / "shift_year_columns.parquet")
L = pd.read_parquet(cyb / "shift_lags.parquet")
Y = pd.read_parquet(cyb / "shift_years.parquet")
N = pd.read_parquet(cyb / "shift_national.parquet")
shifts = cb.year_shifts(cyb)
lab = cb.labels(cyb, clean=True)
SA = {"AR", "BR"}
def region(cc):
    return "Europa" if cc in cb.EUROPE else ("Südamerika" if cc in SA else ("USA" if cc == "US" else "Übrige"))
def num(x, d=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) or pd.isna(x) else round(float(x), d)
out = []
for r in S.itertuples():
    v = V[(V.crop == r.crop) & (V.country == r.country)]
    v = v.iloc[0] if len(v) else None
    c = C[(C.crop == r.crop) & (C.country == r.country)].iloc[0]
    g = {"crop": r.crop, "cc": r.country, "region": region(r.country),
         "regions": num(r.regions, 0), "first": num(r.first, 0), "last": num(r.last, 0),
         "ry": num(r.region_years, 0), "yield": num(r.yield_t, 2), "trend": num(r.trend_pct, 2),
         "cv": num(r.cv_pct, 1), "worst": num(r.worst_year, 0), "worst_pct": num(r.worst_pct, 0),
         "prod": num(r.production_kt, 0), "area": num(r.area_kha, 0),
         "f": {"grid": num(r.on_01, 4), "rep": num(r.same_prev, 4),
               "copy": num(r.copied_rows / r.in_cube, 4) if r.in_cube else None,
               "jump": num(r.jump_rows / r.in_cube, 4) if r.in_cube else None,
               "short": num(r.few_years_rows / r.in_cube, 4) if r.in_cube else None,
               "mask": num(r.mask0_rows / r.in_cube, 4) if r.in_cube and pd.notna(r.mask0_rows) else 0.0,
               "removed": num(r.cap + r.high, 0), "zeros": num(r.zeros, 0)},
         "crop_km2": num(r.crop_area_med, 0),
         "area_basis": {"harvested": "geerntete Fläche", "planted": "Aussaatfläche"}.get(c.area_used, "keine Angabe"),
         "planting": c.planting_year_example or None, "offset": c.offset or None,
         "status": v["status"] if v is not None else "too few",
         "shift": int(v["shift"]) if v is not None else 0,
         "in_use": int(shifts.get((r.crop, r.country), 0)),
         "code": (v["code"] if v is not None else "") or None}
    if v is not None and v["status"] != "too few":
        g.update(lag_all=int(v["lag_all"]), lag_sat=int(v["lag_sat"]), lag_wx=int(v["lag_wx"]), gain=num(v["gain_all"]), gain_lo=num(v["gain_all_lo"]),
                 yrs=[num(v.get("years_for_best"), 0), num(v.get("years_tested"), 0)],
                 adm=[num(v.get("adm1_for_best"), 0), num(v.get("adm1_tested"), 0)], n=int(v["rows"]))
        lg = L[(L.crop == r.crop) & (L.country == r.country)].set_index("lag")
        g["lags"] = {str(k): {"all": num(lg.loc[k, "r2_all"]), "ndvi": num(lg.loc[k, "r2_sat"]), "wx": num(lg.loc[k, "r2_wx"]),
                              "r_ndvi": num(lg.loc[k, "ndvi_peak"]), "r_ndvim": num(lg.loc[k, "ndvi_mean"])}
                     for k in lg.index}
        yy = Y[(Y.crop == r.crop) & (Y.country == r.country)]
        g["years"] = [{"H": int(q.H), "r": [num(q[5]), num(q[6]), num(q[7])]} for q in yy.itertuples()]
    # national series on our year axis: production-weighted yield, regions, coverage-robust index
    n = N[(N.crop == r.crop) & (N.country == r.country)].copy()
    n["year"] = n["harvest_year"] - shifts.get((r.crop, r.country), 0)
    n = n[n.year.between(2002, 2023)].sort_values("year")
    u = lab[(lab.crop == r.crop) & (lab.country == r.country)]
    u = u[u.groupby("adm_id")["year"].transform("size") >= 5]
    idx = (u["yield"] / u.groupby("adm_id")["yield"].transform("mean")).groupby(u["year"]).mean() * (r.yield_t or np.nan)
    g["series"] = [{"y": int(q.year), "w": num(q.yield_weighted if pd.notna(q.yield_weighted) else q.yield_mean, 2),
                    "n": int(q.regions), "i": num(idx.get(q.year), 2)} for q in n.itertuples()]
    out.append(g)
FG = pd.read_parquet(cyb / "faostat_groups.parquet").set_index(["crop", "country"])
FY = pd.read_parquet(cyb / "faostat_years.parquet")
F = pd.read_parquet(load_paths()["work_dir"] / "faostat" / "fao_maize_wheat.parquet")
OF = pd.read_parquet(cyb / "odd_years_fao.parquet")
for g in out:
    k = (g["crop"], g["cc"])
    if k in FG.index:
        q = FG.loc[k]
        g["fao"] = {"shift": int(q["shift_fao"]), "how": q["how"], "clear": bool(q["clear"]), "final": int(q["shift_final"]),
                    "same": {str(L): num(q.get(f"same{L:+d}"), 3) for L in (-1, 0, 1)},
                    "r": {str(L): num(q.get(f"r{L:+d}"), 3) for L in (-1, 0, 1)},
                    "coverage": num(q["coverage"], 3), "level": num(q["level"], 3), "kt": bool(q["kt"])}
        f = F[(F.crop == k[0]) & (F.country == k[1]) & F.year.between(2002, 2023)].sort_values("year")
        g["fao_series"] = [{"y": int(r.year), "v": num(r.yield_fao, 2), "flag": r.flag} for r in f.itertuples() if pd.notna(r.yield_fao)]
    else:
        g["fao"] = None
        g["fao_series"] = []
    o = OF[(OF.crop == k[0]) & (OF.country == k[1])].sort_values("year")
    g["odd"] = [{"y": int(r.year), "pct": num(r.pct, 3), "check": r.check, "fa": num(r.fao_anomaly, 3), "diff": num(r.fao_diff, 3),
                 "fcheck": r.fao_check, "verdict": r.verdict, "hints": r.hints or ""} for r in o.itertuples()]
meta = {"counts": V.status.value_counts().to_dict(), "groups": len(out)}
open(sys.argv[1], "w").write(json.dumps({"meta": meta, "groups": out}, ensure_ascii=False, separators=(",", ":")))
print(len(out), meta)
