"""Field vs farm level: how well do the CV predictions do once averaged per farm? (user, 2026-11-28, feasibility check
for an in-season thesis: farms / insurers / traders mostly need the farm's or the region's total, where field noise
averages out). Trains nothing (seconds).

    python scripts/LSTM/27_farm_level.py --configs cv_1d_aug_fz cv_1d_aug_cut30_fz cv_1d_aug_cut60_fz
        # -> docs/farm_level_cv.md

Rows: the val / test field-years of the CV folds world/cv2018-2023/all as in docs/results_cv_*.md (ensemble field
predictions, cells >= CV_MIN_FIELDS fields, Switzerland left out). Farm level: per farm x crop x year the
area-weighted (yield pixels) mean of the field targets and of the field predictions, i.e. the farm's harvest / its
area. Scored per country x crop with all CV years pooled, like the field group R² (includes the differences between
years). Baseline *year*: every farm-year gets the area-weighted mean of its country x crop x year (a perfect year
forecast, nothing about farms; the plain mean of the cell's farm-years, the best constant per cell for this R²),
so model - year shows what the model adds beyond the year level.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.cv import field_preds, fold_dirs  # noqa: E402
from src.splitting import CV_MIN_FIELDS  # noqa: E402

CELL = ["country", "crop", "year"]


def r2(y: pd.Series, p: pd.Series) -> float:
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def rrmse(y: pd.Series, p: pd.Series) -> float:
    return float(100 * np.sqrt(((y - p) ** 2).mean()) / y.mean())


def farm_rows(f: pd.DataFrame) -> pd.DataFrame:
    """Area-weighted farm x crop x year means of target and prediction, plus the year baseline."""
    f = f.assign(wt=f["target"] * f["n_pixels"], wp=f["pred"] * f["n_pixels"])
    g = f.groupby(CELL + ["farm"]).agg(wt=("wt", "sum"), wp=("wp", "sum"), w=("n_pixels", "sum"),
                                       fields=("field_year", "size")).reset_index()
    g["target"], g["pred"] = g["wt"] / g["w"], g["wp"] / g["w"]
    g["base"] = g.groupby(CELL)["target"].transform("mean")
    return g


def table(f: pd.DataFrame) -> pd.DataFrame:
    fr = farm_rows(f)
    out = []
    for (cc, cr), g in f.groupby(["country", "crop"]):
        h = fr[(fr["country"] == cc) & (fr["crop"] == cr)]
        out.append({"group": f"{cc} {cr}", "field_years": len(g), "farm_years": len(h), "farms": h["farm"].nunique(),
                    "field_r2": r2(g["target"], g["pred"]), "farm_r2": r2(h["target"], h["pred"]),
                    "year_r2": r2(h["target"], h["base"]), "field_rrmse": rrmse(g["target"], g["pred"]),
                    "farm_rrmse": rrmse(h["target"], h["pred"])})
    return pd.DataFrame(out).set_index("group")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["cv_1d_aug_fz"])
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    meta = pd.read_parquet(work / "fields.parquet", columns=["field", "farm", "n_pixels"]).set_index("field")
    L = ["# Field vs farm level in the cross-validation", "",
         f"Generated {date.today()} by `scripts/LSTM/27_farm_level.py` (user, 2026-11-28). The ensemble field "
         "predictions of the CV folds `world/cv2018–2023/all` (cells ≥ "
         f"{CV_MIN_FIELDS} fields, Switzerland left out as in the CV docs) averaged per farm × crop × year, weighted "
         "by the field's yield area: the farm's harvest per hectare. R² per country × crop with all CV years pooled "
         "(includes the differences between years, like the field group R²). *year* = every farm-year predicted by "
         "the true mean of the farm-years of its country × crop × year (a perfect year forecast): the farm-level counterpart of the "
         "year oracle in `docs/ceiling_analysis.md`. Median over the 9 groups in the last row.", "",
         "Caveats: few farm-years per group (Germany: 6 farms, about 15–20 farm-years per crop, and in the test / val "
         "cells farms 3–6 have one field per year, so for them farm = field; Brazil 6–9 farms), "
         "so single farms move the farm R² a lot; farm R² and field R² are on different rows and not a paired "
         "comparison; the year baseline uses the true year mean, which no model has.", ""]
    for cfg in args.configs:
        dirs = fold_dirs(work / "lstm" / "runs" / cfg)
        if not dirs:
            print(f"{cfg}: no folds, skipped")
            continue
        for role in ("test", "val"):
            f = field_preds(dirs, role, ("Switzerland",))
            f = f[f.groupby(CELL)["field_year"].transform("size") >= CV_MIN_FIELDS]
            f = f.join(meta, on="field_year")
            t = table(f)
            L += [f"## `{cfg}`: {role} ({len(dirs)} folds)", "",
                  "| group | field-years | farm-years | farms | field R² | farm R² | year (farm) | field rRMSE % | "
                  "farm rRMSE % |", "|---|---|---|---|---|---|---|---|---|"]
            for g, r in t.iterrows():
                L.append(f"| {g} | {r.field_years:.0f} | {r.farm_years:.0f} | {r.farms:.0f} | {r.field_r2:+.2f} | "
                         f"{r.farm_r2:+.2f} | {r.year_r2:+.2f} | {r.field_rrmse:.1f} | {r.farm_rrmse:.1f} |")
            m = t.median(numeric_only=True)
            L += [f"| **median** | {int(t.field_years.sum())} | {int(t.farm_years.sum())} | – | {m.field_r2:+.2f} | "
                  f"{m.farm_r2:+.2f} | {m.year_r2:+.2f} | {m.field_rrmse:.1f} | {m.farm_rrmse:.1f} |", ""]
    out = REPO_ROOT / "docs" / "farm_level_cv.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
