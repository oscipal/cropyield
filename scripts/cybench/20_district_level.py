"""District (Kreis) yield level of the past years for every field-year, as a field input (plan
.claude/plans/cross_validation.md; user, 2026-11-27: for a new field in a new year the past district statistics are
known, the current year's statistic and past field yields are not). Trains nothing.

    python -I scripts/cybench/20_district_level.py --config cv_1d_aug_fz   # -> <work_dir>/cybench/district_level.parquet,
                                                                            #    docs/cybench_district_level.md

Per field-year (unit from <work_dir>/cybench/field_adm.parquet, scripts/cybench/02_overlap.py; labels cleaned and
shifted as for the region models, src/cybench.py labels): the mean CY-Bench yield of the field's admin unit over its
last PAST_YEARS years before the field's year (at least 2), divided by the national mean of all units of that crop
over the same years. So `district` = how much better the district is than the country (log ratio), with no
information from the field's own year. CY-Bench has maize and wheat only: soybean uses the unit's maize, rapeseed /
winter_cereal its wheat (proxy for the district's productivity). Missing: Uruguay and Switzerland (no CY-Bench
units), units without 2 past years. CY-Bench ends 2021 (DE), 2022 (BR), 2023 (AR): later field years use the last
available years.
Report: is the level related to the field yields within a country x crop x year cell, and to what the pixel model
(--config, CV predictions) misses there? log ratios to the cell mean; r pooled over the cells (>= 10 fields) of a
group; test and val predictions separately. Germany: 7 units for 6 farms, so the district is close to the farm.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.cv import field_preds, fold_dirs  # noqa: E402
from src.splitting import CV_MIN_FIELDS  # noqa: E402

PAST_YEARS = 5
PROXY = {"corn": "maize", "soybean": "maize", "wheat": "wheat", "rapeseed": "wheat", "winter_cereal": "wheat"}


def district_level(work: Path) -> pd.DataFrame:
    lab = cb.labels(work / "cybench", {"AR", "BR", "DE"}, clean=True)
    fa = pd.read_parquet(work / "cybench" / "field_adm.parquet",
                         columns=["field", "country", "crop", "year", "cy_country", "adm_id"])
    fa["cy_crop"] = fa["crop"].map(PROXY)
    fa["year"] = fa["year"].astype(int)
    units = {k: g.set_index("year")["yield"] for k, g in lab.groupby(["crop", "country", "adm_id"])}
    nat = lab.groupby(["crop", "country", "year"])["yield"].mean()
    out = []
    for r in fa.itertuples():
        s = units.get((r.cy_crop, r.cy_country, r.adm_id))
        s = s[s.index < r.year].sort_index().tail(PAST_YEARS) if s is not None else None
        if s is None or len(s) < 2:
            out.append((np.nan, np.nan, 0 if s is None else len(s)))
            continue
        n = nat.loc[(r.cy_crop, r.cy_country)].reindex(s.index)
        out.append((s.mean(), n.mean(), len(s)))
    fa[["unit_level", "national_level", "n_past"]] = out
    fa["district"] = np.log(fa["unit_level"] / fa["national_level"])
    return fa


def report(t: pd.DataFrame, config: str, md: Path) -> None:
    runs = load_paths()["work_dir"] / "lstm" / "runs"
    cov = t.assign(known=t["district"].notna()).groupby(["country", "crop"]).agg(
        field_years=("known", "size"), known=("known", "sum"), units=("adm_id", "nunique"),
        median_ratio=("district", lambda s: np.exp(s.median())))
    L = ["# District yield level of the past years vs our fields", "",
         f"Generated {date.today()} by `scripts/cybench/20_district_level.py`. `district` = log of the field's admin "
         f"unit's mean CY-Bench yield over its last {PAST_YEARS} years before the field's year divided by the "
         "national mean over the same years (soybean: the unit's maize, rapeseed / winter cereal: its wheat). Uses "
         "only past statistics, as allowed in the target scenario. Switzerland and Uruguay have no CY-Bench units.",
         "", "| group | field-years | known | units | median unit / national |", "|---|---|---|---|---|"]
    for (cc, cr), r in cov.iterrows():
        L.append(f"| {cc} {cr} | {int(r.field_years)} | {int(r.known)} | {int(r.units)} | "
                 f"{'–' if pd.isna(r.median_ratio) else format(r.median_ratio, '.2f')} |")
    L += ["", f"## Within a year: district level vs field yield and vs the misses of `{config}`", "",
          "Log ratios to the mean of the country × crop × year cell (cells ≥ "
          f"{CV_MIN_FIELDS} fields), pooled over a group's cells. r(level, yield) > 0: fields in better districts "
          "yield more; r(level, miss) > 0: the model under-predicts the fields in better districts (miss = log "
          "observed − log predicted), i.e. the level holds information the model lacks; r(level, pred): how much "
          "the model already follows it. Switzerland left out (CV docs).", "",
          "| group | role | fields | units | r(level, yield) | r(level, miss) | r(level, pred) |",
          "|---|---|---|---|---|---|---|"]
    k = ["country", "crop", "year"]
    for role in ("test", "val"):
        p = field_preds(fold_dirs(runs / config), role, ("Switzerland",)).merge(
            t[["field", "district", "adm_id"]], left_on="field_year", right_on="field").dropna(subset=["district"])
        p = p[p.groupby(k)["field_year"].transform("size") >= CV_MIN_FIELDS].copy()
        for c in ("target", "pred"):
            x = np.log(p[c])
            p[c + "_c"] = x - x.groupby([p[j] for j in k]).transform("mean")
        p["level_c"] = p["district"] - p.groupby(k)["district"].transform("mean")
        p["miss_c"] = p["target_c"] - p["pred_c"]
        for (cc, cr), g in p.groupby(["country", "crop"]):
            if g["level_c"].std() == 0:
                continue
            rr = [np.corrcoef(g["level_c"], g[c])[0, 1] for c in ("target_c", "miss_c", "pred_c")]
            L.append(f"| {cc} {cr} | {role} | {len(g)} | {g['adm_id'].nunique()} | " +
                     " | ".join(f"{x:+.2f}" for x in rr) + " |")
    md.write_text("\n".join(L) + "\n")
    print(f"wrote {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="cv_1d_aug_fz")
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    t = district_level(work)
    t[["field", "adm_id", "cy_crop", "unit_level", "national_level", "n_past", "district"]].to_parquet(
        work / "cybench" / "district_level.parquet", index=False)
    report(t, args.config, REPO_ROOT / "docs" / "cybench_district_level.md")


if __name__ == "__main__":
    main()
