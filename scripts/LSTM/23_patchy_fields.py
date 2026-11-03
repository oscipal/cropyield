"""How missing patches in the yield maps affect the results under cross-validation (user, 2026-11-02). Trains nothing.

    python scripts/LSTM/23_patchy_fields.py --config cv_1d_aug_fz        # -> docs/patchy_fields_cv.md

Unlike 21_patchiness.py (outline = labelled area with its holes filled, so a missing corner or strip on the border
does not count), the footprint here is the field as delivered: the pixels of the raw
`yield_masks/number_scaled_yield_*.tif` with a valid value (>= 0, including 0 points). Labelled = pixels of
`mean_scaled_yield_*.tif` > -1 (the pixels in our cube). Per field-year:
    missing_share   share of the footprint without yield
    large_share     share of the footprint in missing patches >= 25 pixels (0.25 ha; 4-connected): unlogged strips,
                    unharvested corners, obstacles
    small_share     share in smaller gaps
    largest_share   share of the footprint in the largest missing patch
Cached in <work_dir>/lstm/field_footprint.parquet; the missing pixels themselves (row / col in the frame of
meta.parquet, large patch or small gap) in <work_dir>/lstm/field_missing_pixels.parquet for the visualizer's Patchy
fields page. Switzerland is left out entirely (raw Swiss data is not read, CLAUDE.md).

Errors of the config's CV predictions (ensemble; each field-year from the fold that held its year out), test and val:
    field_rel_err   (mean prediction - mean target) / mean target of the field-year (%)
    within_r        Pearson r between pixel prediction and target inside the field-year (fields with > 20 pixels)
Summaries: share of fields per country x crop above thresholds; pooled quintiles of large_share; per country x crop
(>= 10 field-years) Spearman rho of large_share with |field_rel_err| and within_r; and the group scores (field R2,
rRMSE, src/cv.py) with and without the fields whose large_share exceeds a threshold, next to removing the same number
of random fields (sample-size control).
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import label
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import cv  # noqa: E402
from src.config import REPO_ROOT, country_dirs, load_paths  # noqa: E402
from src.splitting import CV_MIN_FIELDS  # noqa: E402

LARGE = 25            # pixels (10 m): 0.25 ha
HIDDEN = "Switzerland"
LAB = "mean_scaled_yield_masked_regional_statistical_outlier.tif"
NUM = "number_scaled_yield_masked_regional_statistical_outlier.tif"
THRESHOLDS = (0.1, 0.2, 0.3)


def footprint_stats(ym: Path) -> tuple[dict, pd.DataFrame]:
    with rasterio.open(ym / LAB) as r:
        lab = r.read(1) > -1
    with rasterio.open(ym / NUM) as r:
        a = r.read(1)
        nod = r.nodata
    fp = np.isfinite(a) & (a >= 0)
    if nod is not None:
        fp &= a != nod
    fp |= lab
    miss = fp & ~lab
    lb, n = label(miss)
    sizes = np.bincount(lb.ravel())[1:] if n else np.zeros(0, int)
    n_fp = fp.sum()
    rr, cc = np.nonzero(miss)
    px = pd.DataFrame({"row": rr.astype(np.int32), "col": cc.astype(np.int32),
                       "large": np.isin(lb[rr, cc], np.flatnonzero(sizes >= LARGE) + 1)})
    return {"fp_px": int(n_fp), "lab_px": int(lab.sum()), "missing_share": miss.sum() / n_fp,
            "large_share": sizes[sizes >= LARGE].sum() / n_fp, "small_share": sizes[sizes < LARGE].sum() / n_fp,
            "largest_share": (sizes.max() / n_fp) if n else 0.0}, px


def footprints() -> pd.DataFrame:
    paths = load_paths()
    out = paths["work_dir"] / "lstm" / "field_footprint.parquet"
    out_px = paths["work_dir"] / "lstm" / "field_missing_pixels.parquet"
    if out.exists() and out_px.exists():
        return pd.read_parquet(out)
    f = pd.read_parquet(paths["work_dir"] / "fields.parquet", columns=["field", "country"])
    f = f[f["country"] != HIDDEN]
    rows, pxs = [], []
    for name, country in zip(f["field"], f["country"]):
        try:
            s, px = footprint_stats(country_dirs(paths, country)[1] / name / "yield_masks")
        except Exception as e:  # noqa: BLE001
            print(f"  {name}: {e}", flush=True)
            continue
        rows.append({"field_year": name, **s})
        pxs.append(px.assign(field_year=name))
    t = pd.DataFrame(rows).set_index("field_year")
    t.to_parquet(out)
    px = pd.concat(pxs, ignore_index=True)
    px["field_year"] = px["field_year"].astype("category")
    px.to_parquet(out_px)
    return t


def errors(config: str, role: str) -> pd.DataFrame:
    """Field-level relative error and within-field r of every field-year of the config's CV folds."""
    runs = load_paths()["work_dir"] / "lstm" / "runs"
    parts = []
    for y, d in cv.fold_dirs(runs / config).items():
        p = pd.read_parquet(d / f"preds_{role}.parquet", columns=["country", "crop", "year", "field_year", "target", "pred"])
        p = p[p["country"].astype(str) != HIDDEN]
        g = p.groupby("field_year", observed=True)
        f = g.agg(country=("country", "first"), crop=("crop", "first"), year=("year", "first"),
                  target=("target", "mean"), pred=("pred", "mean"), n=("pred", "size"))
        f["within_r"] = g.apply(lambda x: np.corrcoef(x["target"], x["pred"])[0, 1]
                                if len(x) > 20 and x["pred"].std() > 0 and x["target"].std() > 0 else np.nan,
                                include_groups=False)
        parts.append(f.reset_index().assign(fold=y))
    f = pd.concat(parts, ignore_index=True)
    for c in ("country", "crop", "year"):
        f[c] = f[c].astype(str)
    f["field_rel_err"] = 100 * (f["pred"] / f["target"] - 1)
    return f


def fmt(x, spec=".2f") -> str:
    return "–" if pd.isna(x) else format(x, spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="cv_1d_aug_fz")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    fp = footprints()
    L = [f"# Patchy yield maps and the errors of `{args.config}` (cross-validation)", "",
         f"Generated {date.today()} by `scripts/LSTM/23_patchy_fields.py`. Footprint = the field as delivered (valid "
         "pixels of the raw `number_scaled_yield` raster), so missing corners and strips on the border count, unlike "
         f"`docs/patchiness_wv_base.md`. Large patch = missing area of ≥ {LARGE} pixels (0.25 ha). Errors: ensemble "
         "predictions of the CV folds (each field-year from the fold that held its year out). Switzerland is left "
         "out (its raw data is not read). Only relative errors, shares and scores, no yield levels.", ""]

    # ---- how common
    g = pd.read_parquet(load_paths()["work_dir"] / "fields.parquet", columns=["field", "country", "crop"]).set_index(
        "field").join(fp, how="inner")
    L += ["## How patchy are the maps?", "",
          "| group | field-years | median missing share | median large-patch share | " +
          " | ".join(f"large share > {int(100 * t)} %" for t in THRESHOLDS) + " |",
          "|---|---|---|---|" + "---|" * len(THRESHOLDS)]
    for (co, cr), d in g.groupby(["country", "crop"]):
        L.append(f"| {co} {cr} | {len(d)} | {100 * d.missing_share.median():.1f} % | {100 * d.large_share.median():.1f} % | "
                 + " | ".join(f"{100 * (d.large_share > t).mean():.0f} %" for t in THRESHOLDS) + " |")
    L += ["", f"All: {len(g)} field-years; median missing share {100 * g.missing_share.median():.1f} %, of it in large "
          f"patches {100 * g.large_share.median():.1f} %; {100 * (g.large_share > 0.2).mean():.0f} % of the field-years "
          "have more than 20 % of their footprint in large missing patches."]

    for role in ("test", "val"):
        e = errors(args.config, role).join(fp, on="field_year", how="inner")
        e["abs_err"] = e["field_rel_err"].abs()
        L += ["", f"## {role}", "", f"{len(e)} field-years with footprint data.", "",
              "### Pooled quintiles of the large-patch share", "",
              "| quintile | large share (range) | fields | median abs. field error % | median signed field error % "
              "| median within-field r |", "|---|---|---|---|---|---|"]
        q = pd.qcut(e["large_share"].rank(method="first"), 5, labels=False)
        for k, d in e.groupby(q):
            L.append(f"| {k + 1} | {100 * d.large_share.min():.1f}–{100 * d.large_share.max():.1f} % | {len(d)} | "
                     f"{d.abs_err.median():.1f} | {d.field_rel_err.median():+.1f} | {fmt(d.within_r.median())} |")
        L += ["", "Pooled over crops and countries, so the quintiles also differ in their mix of groups (Uruguay is "
              "the patchiest). The per-group correlations below hold the group fixed.", "",
              "### Per group: Spearman ρ of the large-patch share with the errors", "",
              "| group | fields | ρ with abs. field error | ρ with signed field error | ρ with within-field r |",
              "|---|---|---|---|---|"]
        rhos = []
        for (co, cr), d in e.groupby(["country", "crop"]):
            if len(d) < 10 or d.large_share.nunique() < 3:
                continue
            r = [spearmanr(d.large_share, d[c], nan_policy="omit")[0] for c in ("abs_err", "field_rel_err", "within_r")]
            rhos.append(r)
            L.append(f"| {co} {cr} | {len(d)} | {r[0]:+.2f} | {r[1]:+.2f} | {fmt(r[2], '+.2f')} |")
        if rhos:
            m = np.nanmedian(np.array(rhos, float), axis=0)
            L.append(f"| **median** | | {m[0]:+.2f} | {m[1]:+.2f} | {m[2]:+.2f} |")

        L += ["", "### Group scores without the patchy fields", "",
              "Field R² and rRMSE per country × crop (all CV years pooled; cells with ≥ "
              f"{CV_MIN_FIELDS} fields, src/cv.py), median over the groups. \"random\" = removing the same number of "
              "random field-years from each group (mean of 20 draws), to separate the effect of the patchy fields "
              "from that of fewer fields.", "",
              "| fields used | field-years | median group R² | median group rRMSE % | random removal: median group R² "
              "| random removal: median group rRMSE % |", "|---|---|---|---|---|---|"]
        f0 = e[["country", "crop", "year", "field_year", "target", "pred", "fold"]]
        g0, _ = cv.scores(f0)
        L.append(f"| all | {len(f0)} | {g0.r2.median():+.2f} | {g0.rrmse.median():.1f} | – | – |")
        rng = np.random.default_rng(0)
        for t in THRESHOLDS:
            keep = e["large_share"] <= t
            gk, _ = cv.scores(f0[keep])
            rr = []
            for _ in range(20):
                idx = []
                for (co, cr), d in e.groupby(["country", "crop"]):
                    k = int((d.large_share > t).sum())
                    idx += list(rng.choice(d.index, size=len(d) - k, replace=False))
                gr, _ = cv.scores(f0.loc[idx])
                rr.append((gr.r2.median(), gr.rrmse.median()))
            rr = np.array(rr)
            L.append(f"| large share ≤ {int(100 * t)} % | {int(keep.sum())} | {gk.r2.median():+.2f} | "
                     f"{gk.rrmse.median():.1f} | {rr[:, 0].mean():+.2f} | {rr[:, 1].mean():.1f} |")
        # per group at 20 %, with the random-removal control per group (100 draws: mean and 5-95 % range)
        t = 0.2
        keep = e["large_share"] <= t
        gk, _ = cv.scores(f0[keep])
        m = g0.merge(gk, on=["country", "crop"], suffixes=("_all", "_clean"))
        draws = []
        for _ in range(100):
            idx = []
            for (co, cr), d in e.groupby(["country", "crop"]):
                idx += list(rng.choice(d.index, size=len(d) - int((d.large_share > t).sum()), replace=False))
            draws.append(cv.scores(f0.loc[idx])[0].set_index(["country", "crop"])[["r2", "rrmse"]])
        D = pd.concat(draws, keys=range(len(draws)))
        L += ["", f"Per group, all fields vs large share ≤ {int(100 * t)} % (random: the same number of random "
              "field-years removed, mean [5–95 %] of 100 draws):", "",
              "| group | fields all / kept | R² all | R² kept | R² random | rRMSE % all | rRMSE % kept | rRMSE % random |",
              "|---|---|---|---|---|---|---|---|"]
        for r in m.itertuples():
            x = D.xs((r.country, r.crop), level=[1, 2])
            rnd = (f"{x.r2.mean():+.2f} [{x.r2.quantile(.05):+.2f}, {x.r2.quantile(.95):+.2f}]",
                   f"{x.rrmse.mean():.1f} [{x.rrmse.quantile(.05):.1f}, {x.rrmse.quantile(.95):.1f}]")
            if r.n_fields_all == r.n_fields_clean:
                rnd = ("–", "–")
            L.append(f"| {r.country} {r.crop} | {r.n_fields_all} / {r.n_fields_clean} | {r.r2_all:+.2f} | "
                     f"{r.r2_clean:+.2f} | {rnd[0]} | {r.rrmse_all:.1f} | {r.rrmse_clean:.1f} | {rnd[1]} |")
    out = Path(args.out) if args.out else REPO_ROOT / "docs" / "patchy_fields_cv.md"
    out.write_text("\n".join(L).rstrip() + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
