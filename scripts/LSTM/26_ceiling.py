"""How high can a field-level score realistically get with our data? (user, 2026-11-28: "do the ceiling analysis",
after asking about a target of 0.8). Trains nothing (~1 min).

    python scripts/LSTM/26_ceiling.py --config cv_1d_aug_fz      # -> docs/ceiling_analysis.md

Rows: the test field-years of the CV folds world/cv2018-2023/all (as docs/results_cv_*.md: field target = map mean,
cells >= CV_MIN_FIELDS fields, Switzerland left out), so every number is comparable with the model's group R² /
cell R² (src/cv.py scores). Each "oracle" replaces the prediction by a value built from knowledge a model could at
best have, and is scored like the model:
    year             the cell mean (true mean of the country x crop x year): a perfect year forecast, nothing about
                     individual fields
    + farm, past     + the farm's mean deviation from the cell mean in the OTHER years (same crop): what is
                     persistent about the farm (soil, management style); fields of farms without other years get 0
    + field, past    + the physical field's mean deviation in the OTHER years (same crop; falls back to the farm's
                     when the field has no other year): what is persistent about the land itself
    + farm, this year  + the mean deviation of the OTHER fields of the same farm in the same year (falls back to the
                     past farm effect): local weather and this year's management (current-year information, never
                     available for a new farm; an upper bound for "local" signal)
The deviations of other years / other fields are shrunk to the cell level by n / (n + SHRINK) (n = their number of
field-years), so single values do not dominate.
Noise ceiling: the farmer-reported field yield (raw metadata, <work_dir>/lstm/field_audit.parquet from
scripts/LSTM/24_data_audit.py) is a second, independent measurement of the same yield. If map = true + e1 and
reported = true + e2 with independent errors, cov(map, reported) = var(true), so reliability = cov / var(map) is the
largest R² any model can reach on the map target (group: deviations from the group mean; within-cell: deviations from
the cell mean). An upper bound: errors shared by both (e.g. a farmer reporting the monitor's total) make it higher
than the truth. Uruguay has no reported yields.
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
from src.cv import field_preds, fold_dirs, scores  # noqa: E402
from src.splitting import CV_MIN_FIELDS  # noqa: E402

SHRINK = 2.0
CELL = ["country", "crop", "year"]
ORACLES = ["year", "+ farm, past", "+ field, past", "+ farm, this year"]


def past_effect(dev: pd.Series, key: pd.Series, year: pd.Series) -> pd.Series:
    """Per row: shrunk mean of `dev` over the rows with the same key in other years (0 without)."""
    d = pd.DataFrame({"dev": dev, "key": key, "year": year})
    tot = d.groupby("key")["dev"].agg(["sum", "size"])
    ky = d.groupby(["key", "year"])["dev"].agg(["sum", "size"])
    s = d["key"].map(tot["sum"]) - pd.Series(list(zip(d["key"], d["year"])), index=d.index).map(ky["sum"])
    n = d["key"].map(tot["size"]) - pd.Series(list(zip(d["key"], d["year"])), index=d.index).map(ky["size"])
    return (s / (n + SHRINK)).where(n > 0, 0.0).fillna(0.0)


def oracles(work: Path) -> pd.DataFrame:
    """Oracle predictions for every field-year (all years, all fields of a cell; Switzerland left out)."""
    f = pd.read_parquet(work / "fields.parquet", columns=["field", "country", "farm", "crop", "year", "yield_mean",
                                                          "physical_field"])
    f = f[f["country"] != "Switzerland"].copy()
    f["year"] = f["year"].astype(str)
    f["cell_mean"] = f.groupby(CELL)["yield_mean"].transform("mean")
    f["dev"] = f["yield_mean"] - f["cell_mean"]
    gk = f["country"] + "|" + f["crop"] + "|"
    farm_past = past_effect(f["dev"], gk + f["farm"].astype(str), f["year"])
    phys = f["physical_field"].astype(str).where(f["physical_field"].notna(), f["field"])
    field_past = past_effect(f["dev"], gk + phys, f["year"])
    has_field_past = past_effect(pd.Series(1.0, index=f.index), gk + phys, f["year"]) > 0
    # other fields of the same farm in the same year (leave the field out), shrunk
    fy = f.groupby(CELL + ["farm"])["dev"]
    s, n = fy.transform("sum") - f["dev"], fy.transform("size") - 1
    farm_now = (s / (n + SHRINK)).where(n > 0)
    f["o_year"] = f["cell_mean"]
    f["o_farm"] = f["cell_mean"] + farm_past
    f["o_field"] = f["cell_mean"] + field_past.where(has_field_past, farm_past)
    f["o_now"] = f["o_field"] + farm_now.fillna(0.0)
    f["has_field_past"] = has_field_past
    return f


def reliability(work: Path, rows: pd.DataFrame) -> pd.DataFrame:
    """Noise ceiling per group: cov(map, reported) / var(map), around the group mean and around the cell means."""
    au = pd.read_parquet(work / "lstm" / "field_audit.parquet", columns=["yield_mean", "reported"])
    d = rows.merge(au[["reported"]], left_on="field_year", right_index=True, how="inner").dropna(subset=["reported"])
    out = []
    for (cc, cr), g in d.groupby(["country", "crop"]):
        m, r = g["target"], g["reported"]
        mc = m - m.groupby([g[c] for c in CELL]).transform("mean")
        rc = r - r.groupby([g[c] for c in CELL]).transform("mean")
        out.append({"country": cc, "crop": cr, "n_reported": len(g),
                    "rel_group": float(((m - m.mean()) * (r - r.mean())).sum() / ((m - m.mean()) ** 2).sum()),
                    "rel_cell": float((mc * rc).sum() / (mc ** 2).sum())})
    return pd.DataFrame(out).set_index(["country", "crop"])


def within_r2(f: pd.DataFrame) -> float:
    """R² of the field deviations from their cell mean (cells pooled) within one country x crop."""
    t = f["target"] - f.groupby("year")["target"].transform("mean")
    p = f["pred"] - f.groupby("year")["pred"].transform("mean")
    return float(1 - ((t - p) ** 2).sum() / (t ** 2).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="cv_1d_aug_fz")
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    o = oracles(work).set_index("field")
    L = ["# How high can the field-level score get? A ceiling analysis", "",
         f"Generated {date.today()} by `scripts/LSTM/26_ceiling.py` (user, 2026-11-28). Rows: the test field-years "
         f"of `{args.config}` in the CV folds 2018–2023 (cells ≥ {CV_MIN_FIELDS} fields, Switzerland left out as in the "
         "CV docs), field target = map mean. Each *oracle* replaces the prediction with what perfect knowledge of one "
         "more component would give, scored exactly like the model (src/cv.py): *year* = the true cell mean (a perfect "
         "year forecast); *+ farm, past* = plus the farm's average deviation in the other years; *+ field, past* = plus "
         "the same land's average deviation in the other years (farm's where the field has no other year); *+ farm, "
         "this year* = plus the deviation of the farm's other fields in the same year (current-year information). "
         f"Other-year / other-field deviations are shrunk by n / (n + {SHRINK:g}). *Noise ceiling* = cov(map, "
         "reported) / var(map): the largest R² possible on the map target if the map and the farmer-reported yield "
         "are two independent measurements of the same yield (an upper bound). *Group R²* includes the differences "
         "between years; *within-year R²* = R² of the field deviations from their cell mean (cells pooled), the part "
         "that tells fields apart inside one year.", "",
         "Caveats: 6 test years; Germany 6 farms; the past-effect oracles use other years of the same farms (in the "
         "target scenario a new farm has none), so they bound what static field / farm information (soil, terrain, "
         "management style) could add; Uruguay fields almost never repeat (no field past) and have no reported "
         "yields. The oracle and noise columns are the same under test and val (every CV year is test once and val "
         "once); only the model column differs.", ""]
    for role in ("test", "val"):
        p = field_preds(fold_dirs(work / "lstm" / "runs" / args.config), role, ("Switzerland",))
        p = p[p.groupby(CELL)["field_year"].transform("size") >= CV_MIN_FIELDS].copy()
        p = p.join(o[["o_year", "o_farm", "o_field", "o_now", "has_field_past"]], on="field_year")
        variants = {"model": p} | {name: p.assign(pred=p[c]) for name, c in
                                   zip(ORACLES, ["o_year", "o_farm", "o_field", "o_now"])}
        G = {k: scores(v)[0].set_index(["country", "crop"]) for k, v in variants.items()}
        W = {k: v.groupby(["country", "crop"]).apply(within_r2, include_groups=False) for k, v in variants.items()}
        rel = reliability(work, p)
        L += [f"## {role}", "", "Group R² (within-year R²). Median over the 9 groups in the last row.", "",
              "| group | field-years | with own past | `" + args.config + "` | " + " | ".join(ORACLES) +
              " | noise ceiling |", "|---|---|---|---|" + "---|" * len(ORACLES) + "---|"]
        for k in G["model"].index:
            g = p[(p["country"] == k[0]) & (p["crop"] == k[1])]
            cells = [f"{G[v].loc[k, 'r2']:+.2f} ({W[v].loc[k]:+.2f})" for v in ["model"] + ORACLES]
            nc = (f"{rel.loc[k, 'rel_group']:.2f} ({rel.loc[k, 'rel_cell']:.2f})" if k in rel.index else "–")
            L.append(f"| {k[0]} {k[1]} | {len(g)} | {g['has_field_past'].mean():.0%} | " + " | ".join(cells) +
                     f" | {nc} |")
        med = [f"{G[v]['r2'].median():+.2f} ({W[v].median():+.2f})" for v in ["model"] + ORACLES]
        L.append(f"| **median** | {len(p)} | {p['has_field_past'].mean():.0%} | " + " | ".join(med) +
                 f" | {rel['rel_group'].median():.2f} ({rel['rel_cell'].median():.2f}) |")
        L.append("")
    out = REPO_ROOT / "docs" / "ceiling_analysis.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
