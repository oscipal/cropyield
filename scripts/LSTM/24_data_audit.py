"""Data audit of the yield labels (user, 2026-11-03): what the raw metadata says about each yield map, whether the map
means agree with the farmer-reported field yields, and map-level checks. Trains nothing.

    python scripts/LSTM/24_data_audit.py --config cv_1d_aug_fz        # -> docs/data_audit.md

Sources: the raw `metadata-<field>.json` of every field-year (Argentina, Brazil, Germany, Uruguay; Switzerland is left
out entirely, CLAUDE.md), fields.parquet (map mean = our field label: mean of the labelled pixels) and meta.parquet
(pixel targets and positions). Metadata used:
    yieldmap_quality     Good / Average / Bad, manual expert label per map (YieldSAT paper, sec. 4.4: low quality =
                         sparse data, spatial misalignment, erroneous values, harvester-turn or delay artefacts)
    yield_ground_truth   field yield reported with the map (t/ha; "UNKNOWN" for all of Uruguay and a few Argentina)
    area_ground_truth / area_calculated   reported / outline area (ha)
    data_provider, standard_moisture, max_yield_per_hectare, seeding_date(_type), harvesting_date, quality_density
Per field-year (cached in <work_dir>/lstm/field_audit.parquet for later use):
    ratio        map mean / reported yield
    ratio_cell   ratio / median ratio of its country x crop x year: the field-level disagreement left after the
                 year-level offset is removed
    coverage     labelled area / outline area
    isolated     share of labelled pixels without a labelled 4-neighbour (sparse point maps)
    cv           within-field coefficient of variation of the pixel yields
Model side: the config's CV predictions (ensemble; each field-year from the fold that held its year out), test and val,
compared with both the map mean and the reported yield, and scored on clean subsets of the field-years (no Bad grade,
map mean agreeing with the reported yield, no duplicates) next to removing as many random field-years. Only ratios, correlations, shares and scores are written, no
yield levels.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import cv  # noqa: E402
from src.config import REPO_ROOT, country_dirs, load_paths  # noqa: E402
from src.splitting import CV_MIN_FIELDS  # noqa: E402

pf = importlib.import_module("23_patchy_fields")
HIDDEN = "Switzerland"
GRADES = ["Good", "Average", "Bad"]
META_COLS = ["data_provider", "yieldmap_quality", "yield_ground_truth", "area_ground_truth", "area_calculated",
             "standard_moisture", "max_yield_per_hectare", "seeding_date", "seeding_date_type", "harvesting_date",
             "quality_density"]


def fmt(x, spec=".2f") -> str:
    return "–" if pd.isna(x) else format(x, spec)


def metadata(fields: pd.DataFrame) -> pd.DataFrame:
    paths = load_paths()
    rows = []
    for name, country in zip(fields.index, fields["country"]):
        d = json.loads((country_dirs(paths, country)[1] / name / f"metadata-{name}.json").read_text())
        rows.append({"field": name, **{c: d.get(c) for c in META_COLS}})
    m = pd.DataFrame(rows).set_index("field")
    for c in ("yield_ground_truth", "area_ground_truth", "area_calculated"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    for c in ("seeding_date", "harvesting_date"):
        m[c] = pd.to_datetime(m[c], format="%d.%m.%Y", errors="coerce")
    return m


def map_stats(names) -> pd.DataFrame:
    mt = pd.read_parquet(load_paths()["work_dir"] / "lstm" / "data" / "meta.parquet",
                         columns=["country", "field", "row", "col", "target"])
    mt = mt[mt["country"].astype(str) != HIDDEN]
    mt = mt[mt["field"].astype(str).isin(set(names))]
    rows = []
    for fld, d in mt.groupby("field", sort=False, observed=True):
        r = d["row"].to_numpy(int)
        c = d["col"].to_numpy(int)
        r, c = r - r.min(), c - c.min()
        a = np.zeros((r.max() + 3, c.max() + 3), bool)
        a[r + 1, c + 1] = True
        nb = a[:-2, 1:-1].astype(int) + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
        t = d["target"].to_numpy(np.float64)
        rows.append({"field": str(fld), "isolated": float((nb[r, c] == 0).mean()), "cv": t.std() / t.mean(),
                     "hash": hashlib.md5(np.round(t, 3).tobytes()).hexdigest()})
    return pd.DataFrame(rows).set_index("field")


def audit_table() -> pd.DataFrame:
    paths = load_paths()
    f = pd.read_parquet(paths["work_dir"] / "fields.parquet").set_index("field")
    f = f[f["country"] != HIDDEN]
    f = f.join(metadata(f)).join(map_stats(f.index))
    f["group"] = f["country"] + " " + f["crop"]
    f["reported"] = f["yield_ground_truth"]
    f["ratio"] = f["yield_mean"] / f["reported"]
    f["ratio_cell"] = f["ratio"] / f.groupby(["group", "year"])["ratio"].transform("median")
    f["coverage"] = f["n_pixels"] / 100 / f["area_calculated"]
    f["area_ratio"] = f["area_ground_truth"] / f["area_calculated"]
    f["season_days"] = (f["harvesting_date"] - f["seeding_date"]).dt.days
    f["identical_map"] = f.duplicated("hash", keep=False)
    f["same_crop_repeat"] = f.duplicated(["physical_field", "year", "crop"], keep=False)
    f.drop(columns=["hash"]).to_parquet(paths["work_dir"] / "lstm" / "field_audit.parquet")
    return f


def cell_median(d: pd.DataFrame, fn) -> float:
    v = [fn(c) for _, c in d.groupby("year") if len(c) >= CV_MIN_FIELDS]
    return float(np.median(v)) if v else np.nan


def pearson(a, b) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan


def subsets(f: pd.DataFrame) -> dict[str, pd.Series]:
    """Clean subsets of the field-years (True = kept). Fields without a reported yield count as agreeing."""
    agree = ~(abs(f["ratio_cell"] - 1) > .2)
    first = ~(f.duplicated("hash") | f.duplicated(["physical_field", "year", "crop"]))
    return {"no Bad grade": f["yieldmap_quality"] != "Bad",
            "Good grade only": f["yieldmap_quality"] == "Good",
            "map agrees with reported (≤ 20 %)": agree,
            "no Bad + agrees + no duplicate": (f["yieldmap_quality"] != "Bad") & agree & first}


def clean_scores(f: pd.DataFrame, config: str, draws: int = 100) -> list[str]:
    """Scores of the config's CV predictions on the clean subsets, next to removing the same number of random
    field-years per group (sample-size control)."""
    rng = np.random.default_rng(0)
    sub = subsets(f)
    L = ["", f"## G. Scores of `{config}` on clean subsets", "",
         "The CV predictions as they are (nothing retrained), scored only on the kept field-years: field R² and rRMSE "
         f"per country × crop, all CV years pooled, cells ≥ {CV_MIN_FIELDS} fields (src/cv.py). *Random* = the same "
         f"number of random field-years removed from each group instead, mean [5–95 %] of {draws} draws: a subset "
         "only counts as better if it beats this, since fewer fields alone move R². *Agrees* = map mean within 20 % "
         "of the reported yield after the year-wide offset is removed (section B); fields without a reported yield "
         "(Uruguay, 18 Argentina soybean) are kept. The year-level drift of section C is not removed by any subset.",
         ""]
    for role in ("test", "val"):
        e = pf.errors(config, role).set_index("field_year", drop=False).rename_axis(None)
        e = e[e.index.isin(f.index)]
        base = e[["country", "crop", "year", "field_year", "target", "pred", "fold"]]
        g0, _ = cv.scores(base)
        g0 = g0.set_index(["country", "crop"])
        L += [f"### {role}", "",
              "| subset | field-years kept | median group R² | random | median group rRMSE % | random | groups better "
              "than random (R²) |", "|---|---|---|---|---|---|---|",
              f"| all | {len(base)} | {g0.r2.median():+.2f} | – | {g0.rrmse.median():.1f} | – | – |"]
        per_group = {}
        for name, keep in sub.items():
            k = keep.reindex(e.index).fillna(False).to_numpy()
            gk, _ = cv.scores(base[k])
            gk = gk.set_index(["country", "crop"])
            n_keep = pd.Series(k, index=e.index).groupby([e["country"], e["crop"]]).sum()
            R = []
            for _ in range(draws):
                idx = []
                for key, d in e.groupby(["country", "crop"]):
                    idx += list(rng.choice(d.index, size=int(n_keep[key]), replace=False))
                R.append(cv.scores(base.loc[idx])[0].set_index(["country", "crop"])[["r2", "rrmse"]])
            D = pd.concat(R, keys=range(draws))
            med = D.groupby(level=0).median()
            hi = D["r2"].groupby(level=[1, 2]).quantile(.95)
            better = int((gk["r2"] > hi.reindex(gk.index)).sum())
            L.append(f"| {name} | {int(k.sum())} | {gk.r2.median():+.2f} | {med.r2.mean():+.2f} "
                     f"[{med.r2.quantile(.05):+.2f}, {med.r2.quantile(.95):+.2f}] | {gk.rrmse.median():.1f} | "
                     f"{med.rrmse.mean():.1f} | {better} / {len(gk)} |")
            per_group[name] = (gk, D)
        name = "no Bad + agrees + no duplicate"
        gk, D = per_group[name]
        L += ["", f"Per group, subset *{name}* (random: mean [5–95 %]):", "",
              "| group | fields all / kept | R² all | R² kept | R² random | rRMSE % all | rRMSE % kept | rRMSE % random |",
              "|---|---|---|---|---|---|---|---|"]
        for key, r in g0.iterrows():
            if key not in gk.index:
                L.append(f"| {' '.join(key)} | {int(r.n_fields)} / – | {r.r2:+.2f} | – | – | {r.rrmse:.1f} | – | – |")
                continue
            x = D.xs(key, level=[1, 2])
            q = gk.loc[key]
            rnd = (f"{x.r2.mean():+.2f} [{x.r2.quantile(.05):+.2f}, {x.r2.quantile(.95):+.2f}]",
                   f"{x.rrmse.mean():.1f} [{x.rrmse.quantile(.05):.1f}, {x.rrmse.quantile(.95):.1f}]")
            if int(q.n_fields) == int(r.n_fields):
                rnd = ("–", "–")
            L.append(f"| {' '.join(key)} | {int(r.n_fields)} / {int(q.n_fields)} | {r.r2:+.2f} | {q.r2:+.2f} | {rnd[0]} | "
                     f"{r.rrmse:.1f} | {q.rrmse:.1f} | {rnd[1]} |")
        L.append("")
    return L


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="cv_1d_aug_fz")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    f = audit_table()
    groups = sorted(f["group"].unique())
    L = ["# Data audit of the yield labels", "",
         f"Generated {date.today()} by `scripts/LSTM/24_data_audit.py`. Argentina, Brazil, Germany and Uruguay "
         f"({len(f)} field-years); Switzerland is left out (its raw data is not read). Map mean = our field label "
         "(mean of the labelled pixels of the delivered `mean_scaled_yield` map). Reported yield = "
         "`yield_ground_truth` of the field's raw metadata. How it was measured is not documented (weighed harvest, "
         "the farmer's own yield-monitor total or an estimate), so it is a second, independent value, not the truth. "
         "Only ratios, correlations, shares and scores, no yield levels. Trains nothing.", ""]

    # ---------------------------------------------------------------- A. metadata
    L += ["## A. What the metadata says per group", "",
          "| group | field-years | provider | quality Good / Average / Bad | reported yield given | sowing date "
          "| moisture standard % | yield cap t/ha |", "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        d = f[f["group"] == g]
        q = d["yieldmap_quality"].value_counts()
        sow = ", ".join(f"{k} {v}" for k, v in d["seeding_date_type"].value_counts().items())
        L.append(f"| {g} | {len(d)} | {', '.join(sorted(d['data_provider'].unique()))} | "
                 + " / ".join(str(int(q.get(k, 0))) for k in GRADES)
                 + f" | {d['reported'].notna().sum()} | {sow} | "
                 f"{', '.join(map(str, sorted(d['standard_moisture'].unique())))} | "
                 f"{', '.join(map(str, sorted(d['max_yield_per_hectare'].unique())))} |")
    qd = f[f["quality_density"].notna()]
    L += ["", "One provider per country, so country, provider and the provider's processing cannot be told apart. "
          "Germany also has `quality_density` (good / bad) for "
          + ", ".join(f"{g}: {len(d)} maps, {int((d.quality_density == 'bad').sum())} bad" for g, d in qd.groupby("group"))
          + "."]

    # ---------------------------------------------------------------- B. map mean vs reported yield
    r = f.dropna(subset=["reported"])
    L += ["", "## B. Map mean vs reported field yield", "",
          "ratio = map mean / reported yield. *Within-year r* = Pearson r of map mean and reported yield inside a "
          f"country × crop × year cell (cells ≥ {CV_MIN_FIELDS} fields), median over the cells: how well the two "
          "values rank the fields of one year. *Field-level off* = |ratio / median ratio of the cell − 1| > 20 %: "
          "disagreement left after a year-wide offset is removed.", "",
          "| group | field-years | median ratio | ratio 10–90 % | ratio off by > 20 % | within-year r | "
          "field-level off > 20 % | Spearman ρ pooled |", "|---|---|---|---|---|---|---|---|"]
    for g in groups:
        d = r[r["group"] == g]
        if d.empty:
            L.append(f"| {g} | 0 | – | – | – | – | – | – |")
            continue
        L.append(f"| {g} | {len(d)} | {d.ratio.median():.2f} | {d.ratio.quantile(.1):.2f}–{d.ratio.quantile(.9):.2f} | "
                 f"{100 * (abs(d.ratio - 1) > .2).mean():.0f} % | "
                 f"{fmt(cell_median(d, lambda c: pearson(c.yield_mean, c.reported)))} | "
                 f"{100 * (abs(d.ratio_cell - 1) > .2).mean():.0f} % | "
                 f"{spearmanr(d.yield_mean, d.reported)[0]:.2f} |")
    L += ["", "By quality grade: share of the field-years whose ratio is off by > 20 % from its cell's median "
          "(n in brackets)", "", "| group | " + " | ".join(GRADES) + " |", "|---|" + "---|" * len(GRADES)]
    for g in groups:
        d = r[r["group"] == g]
        if d.empty:
            continue
        cells = []
        for k in GRADES:
            x = d[d["yieldmap_quality"] == k]
            cells.append(f"{100 * (abs(x.ratio_cell - 1) > .2).mean():.0f} % ({len(x)})" if len(x) else "–")
        L.append(f"| {g} | " + " | ".join(cells) + " |")

    # ---------------------------------------------------------------- C. by year
    years = sorted(r["year"].unique())
    L += ["", "## C. Median ratio map mean / reported yield by year", "",
          "A drift here means the map and the reported values disagree on the year level, the quantity a "
          "leave-one-year-out model has to predict. Field-years in brackets.", "",
          "| group | " + " | ".join(years) + " |", "|---|" + "---|" * len(years)]
    for g in groups:
        d = r[r["group"] == g]
        if d.empty:
            continue
        t = d.groupby("year")["ratio"].agg(["median", "size"])
        L.append(f"| {g} | " + " | ".join(f"{t.at[y, 'median']:.2f} ({int(t.at[y, 'size'])})" if y in t.index else "–"
                                          for y in years) + " |")

    # ---------------------------------------------------------------- D. model vs both values
    for role in ("test", "val"):
        e = pf.errors(args.config, role).join(f[["reported", "yieldmap_quality"]], on="field_year")
        e["group"] = e["country"] + " " + e["crop"]
        e["abs_err"] = e["field_rel_err"].abs()
        er = e.dropna(subset=["reported"])
        L += ["", f"## D. {role}: does `{args.config}` follow the map or the reported yield?", "",
              f"Within-year r: median over the cells (≥ {CV_MIN_FIELDS} fields) of the Pearson r inside the cell. "
              "Year level: Pearson r over the cells of the group between the predicted cell mean and the cell mean of "
              "the map / of the reported yields (3–6 cells per group, so a rough indication).", "",
              "| group | field-years | cells | within-year r map vs reported | within-year r pred vs map | "
              "within-year r pred vs reported | year level: r pred vs map | year level: r pred vs reported |",
              "|---|---|---|---|---|---|---|---|"]
        for g in groups:
            d = er[er["group"] == g]
            c = d.groupby("year").filter(lambda x: len(x) >= CV_MIN_FIELDS).groupby("year").agg(
                m=("target", "mean"), rep=("reported", "mean"), p=("pred", "mean"))
            if c.empty:
                continue
            L.append(f"| {g} | {len(d)} | {len(c)} | {fmt(cell_median(d, lambda x: pearson(x.target, x.reported)))} | "
                     f"{fmt(cell_median(d, lambda x: pearson(x.pred, x.target)))} | "
                     f"{fmt(cell_median(d, lambda x: pearson(x.pred, x.reported)))} | "
                     f"{fmt(pearson(c.p, c.m), '+.2f')} | {fmt(pearson(c.p, c.rep), '+.2f')} |")
        L += ["", f"### {role}: errors by quality grade", "",
              "Median absolute field error (%, vs the map mean) and median within-field r (pixels, fields > 20 "
              "pixels); field-years in brackets.", "",
              "| group | " + " | ".join(f"abs. error {k}" for k in GRADES) + " | "
              + " | ".join(f"within r {k}" for k in GRADES) + " |", "|---|" + "---|" * (2 * len(GRADES))]
        for g in groups:
            d = e[e["group"] == g]
            if d.empty:
                continue
            a = [f"{d[d.yieldmap_quality == k].abs_err.median():.1f} ({(d.yieldmap_quality == k).sum()})"
                 if (d.yieldmap_quality == k).any() else "–" for k in GRADES]
            w = [fmt(d[d.yieldmap_quality == k].within_r.median()) for k in GRADES]
            L.append(f"| {g} | " + " | ".join(a + w) + " |")

    # ---------------------------------------------------------------- E. map checks
    L += ["", "## E. Map-level checks", "",
          "coverage = labelled area / outline area; area ratio = reported / outline area; isolated = share of "
          "labelled pixels without a labelled 4-neighbour (sparse point maps); CV = within-field coefficient of "
          "variation of the pixel yields.", "",
          "| group | median coverage | coverage < 50 % | median area ratio | area ratio off > 10 % | median isolated "
          "| isolated > 30 % | median CV | CV > 0.5 | season days (5–95 %) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in groups:
        d = f[f["group"] == g]
        L.append(f"| {g} | {d.coverage.median():.2f} | {int((d.coverage < .5).sum())} | {fmt(d.area_ratio.median())} | "
                 f"{int((abs(d.area_ratio - 1) > .1).sum())} | {100 * d.isolated.median():.1f} % | "
                 f"{int((d.isolated > .3).sum())} | {d.cv.median():.2f} | {int((d.cv > .5).sum())} | "
                 f"{d.season_days.quantile(.05):.0f}–{d.season_days.quantile(.95):.0f} |")
    ident = f[f["identical_map"]].sort_values(["yield_mean"])
    rep = f[f["same_crop_repeat"]]
    L += ["", "**Duplicates.** Field-years with a pixel-identical map: "
          + (", ".join(f"`{x}`" for x in ident.index) if len(ident) else "none") + ". "
          f"Same physical field (footprints overlap, IoU > 0.5), same year and same crop: {len(rep)} field-years in "
          f"{rep.groupby(['physical_field', 'year']).ngroups} pairs ("
          + ", ".join(f"{k} {v}" for k, v in rep.groupby("country").size().items())
          + "), all in the same year and so always in the same fold: no leak across folds, but counted twice in the "
          "scores. The other same-year repeats of a physical field are double crops (e.g. soybean then wheat).", ""]
    dc = f.reset_index()
    dc = dc[dc.duplicated(["physical_field", "year"], keep=False) & ~dc["same_crop_repeat"]]
    ov = []
    for _, x in dc.groupby(["physical_field", "year"]):
        x = x.sort_values("seeding_date").reset_index(drop=True)
        for i in range(len(x) - 1):
            ov.append({"country": x.country[i], "pair": f"{x.crop[i]} → {x.crop[i + 1]}",
                       "gap": (x.seeding_date[i + 1] - x.harvesting_date[i]).days})
    if ov:
        ov = pd.DataFrame(ov)
        L += ["**Double crops.** Days between the harvest of the first and the sowing of the second crop on the same "
              "physical field and year (negative = the second crop is sown before the first is harvested, so the "
              "season windows overlap):", "", "| country | sequence | pairs | overlapping | median gap (days) |",
              "|---|---|---|---|---|"]
        for (co, p), x in ov.groupby(["country", "pair"]):
            L.append(f"| {co} | {p} | {len(x)} | {int((x.gap < 0).sum())} | {x.gap.median():.0f} |")

    # ---------------------------------------------------------------- F. flag counts
    flags = {"Bad grade": f["yieldmap_quality"] == "Bad",
             "field-level off > 20 %": abs(f["ratio_cell"] - 1) > .2,
             "coverage < 50 %": f["coverage"] < .5,
             "isolated > 30 %": f["isolated"] > .3,
             "CV > 0.5": f["cv"] > .5,
             "duplicate": f["identical_map"] | f["same_crop_repeat"]}
    any_flag = np.logical_or.reduce(list(flags.values()))
    L += ["", "## F. Flagged field-years per group", "",
          "| group | field-years | " + " | ".join(flags) + " | any |", "|---|---|" + "---|" * (len(flags) + 1)]
    for g in groups:
        k = f["group"] == g
        L.append(f"| {g} | {int(k.sum())} | " + " | ".join(str(int((v & k).sum())) for v in flags.values())
                 + f" | {int((any_flag & k).sum())} ({100 * (any_flag & k).sum() / k.sum():.0f} %) |")
    L += ["", "Uruguay has no reported yields, so its field-level check is missing. Per-field values: "
          "`<work_dir>/lstm/field_audit.parquet`."]
    L += clean_scores(f, args.config)

    out =Path(args.out) if args.out else REPO_ROOT / "docs" / "data_audit.md"
    out.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
