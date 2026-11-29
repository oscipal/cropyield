"""Post-hoc district correction of the pixel LSTM (plan .claude/plans/cross_validation.md; user, 2026-11-27, after the
cv_1d_aug_district_fz run: the world net used the district level for German rapeseed but ignored it for wheat). No
training: the finished out-of-sample predictions of `cv_1d_aug_fz` are corrected by the past district yield level
(scripts/cybench/20_district_level.py), with one slope per country x crop.

    python -I scripts/cybench/21_district_correction.py     # -> docs/cybench_district_correction.md (seconds)

Within a country x crop x year cell: log miss = log observed - log predicted, centred on the cell mean; level =
district (log unit / national past mean) centred on the cell mean. Slope b = least squares of the centred miss on
the centred level, pooled over the cells of the training years. Corrected prediction = pred x exp(b x centred
level): only fields within a year are moved against each other, the cell mean (the year level) stays, so the gain
comes from the district information alone. Leave-one-year-out over the 6 CV years (b from the other 5 years),
separately for the test residuals (each fold's test year) and the val residuals (each fold's val year, a second
independent set). Variants:
    none          the pixel model as it is
    district      b from the other years (the same farms appear in them)
    new_farm      b from the other years and the other farms only (the field's farm left out of the fit): the
                  honest number for a farm we have never seen, as in the target scenario
Groups without district levels (Uruguay, Switzerland) and fields without one stay unchanged. Scored with src/cv.py
as 22_cv_report.py (cells >= 10 fields, Switzerland left out). Caveats: Germany has 6 farms in 7 districts, so the
district is close to the farm and `district` partly learns farm effects; `new_farm` removes that.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.cv import field_preds, fold_dirs, paired, scores, summary  # noqa: E402
from src.splitting import CV_MIN_FIELDS  # noqa: E402

REF = "cv_1d_aug_fz"
VARIANTS = ["none", "district", "new_farm"]
CELL = ["country", "crop", "year"]


def slope(tr: pd.DataFrame) -> float:
    """Least-squares slope through the origin of the centred miss on the centred level."""
    d = (tr["level_c"] ** 2).sum()
    return float((tr["level_c"] * tr["miss_c"]).sum() / d) if d > 0 else 0.0


def corrected(f: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    f = f.copy()
    f["miss"] = np.log(f["target"] / f["pred"])
    f["miss_c"] = f["miss"] - f.groupby(CELL)["miss"].transform("mean")
    lv = f["district"].fillna(f.groupby(CELL)["district"].transform("mean"))
    f["level_c"] = (lv - lv.groupby([f[k] for k in CELL]).transform("mean")).fillna(0.0)
    out = {v: [] for v in VARIANTS}
    log = []
    for (cc, cr), g in f.groupby(["country", "crop"]):
        for T, te in g.groupby("year"):
            tr = g[g["year"] != T]
            b = {"none": 0.0, "district": slope(tr)}
            nf = np.zeros(len(te))
            for farm in te["farm"].unique():
                nf[(te["farm"] == farm).to_numpy()] = slope(tr[tr["farm"] != farm])
            for v in VARIANTS:
                k = nf if v == "new_farm" else b[v]
                out[v].append(te.assign(pred=te["pred"] * np.exp(k * te["level_c"])))
            log.append({"group": f"{cc} {cr}", "year": T, "b": b["district"], "b_new_farm": float(np.mean(nf))})
    return {v: pd.concat(p, ignore_index=True) for v, p in out.items()}, log


def main() -> None:
    work = load_paths()["work_dir"]
    lev = pd.read_parquet(work / "cybench" / "district_level.parquet", columns=["field", "district"])
    farm = pd.read_parquet(work / "fields.parquet", columns=["field", "farm"])
    dirs = fold_dirs(work / "lstm" / "runs" / REF)
    res, logs = {}, {}
    for role in ("test", "val"):
        f = field_preds(dirs, role, ("Switzerland",))
        f = f.merge(lev, left_on="field_year", right_on="field", how="left").drop(columns="field")
        f = f.merge(farm, left_on="field_year", right_on="field", how="left").drop(columns="field")
        n = f.groupby(CELL)["field_year"].transform("size")
        res[role], logs[role] = corrected(f[n >= CV_MIN_FIELDS])
    report(res, logs, REPO_ROOT / "docs" / "cybench_district_correction.md")


def within_r2(f: pd.DataFrame) -> float:
    t = np.log(f["target"]) - np.log(f["target"]).groupby([f[k] for k in CELL]).transform("mean")
    p = np.log(f["pred"]) - np.log(f["pred"]).groupby([f[k] for k in CELL]).transform("mean")
    return float(1 - ((t - p) ** 2).sum() / (t ** 2).sum())


def report(res: dict, logs: dict, md: Path) -> None:
    L = ["# Post-hoc district correction of the pixel LSTM", "",
         f"Generated {date.today()} by `scripts/cybench/21_district_correction.py`. The out-of-sample field "
         f"predictions of `{REF}` are moved within each country × crop × year cell by the field's past district "
         "yield level (`20_district_level.py`: log of the district's mean CY-Bench yield over the 5 years before "
         "the field's year / national mean), with one slope per country × crop fitted leave-one-year-out on the "
         "other years' misses. The cell mean (year level) is not changed. `district` = slope from the other years; "
         "`new_farm` = slope from the other years and the other farms only (honest for a never-seen farm). "
         "*test* = each fold's test-year residuals, *val* = each fold's val-year residuals (a second, independent "
         "set). Ensemble field scores, cells ≥ "
         f"{CV_MIN_FIELDS} fields, Switzerland left out (no CY-Bench data; CV docs leave it out). Within-cell R² = "
         "R² of the log field deviations from their cell mean.", "",
         "Caveats: Germany has 6 farms in 7 districts (the district is close to the farm, so `district` partly "
         "learns farm effects; `new_farm` leaves the field's farm out of the fit); 6 years; Uruguay has no district "
         "data and stays unchanged.", ""]
    for role in ("test", "val"):
        R = res[role]
        G, C = {}, {}
        for v in VARIANTS:
            G[v], C[v] = scores(R[v])
        L += [f"## {role}", "", "Paired columns: median over the common groups (cells) of the difference to `none`, "
              "with the number better.", "",
              "| variant | median group R² | median cell R² | pooled rRMSE % | group R² vs none | cell R² vs none |",
              "|---|---|---|---|---|---|"]
        for v in VARIANTS:
            s = summary(R[v])
            cmp = ["–", "–"]
            if v != "none":
                cmp = [f"{d:+.2f} ({nb} / {n})" for d, nb, n in
                       (paired(G[v], G["none"], "r2", ["country", "crop"]),
                        paired(C[v], C["none"], "r2", CELL))]
            L.append(f"| `{v}` | {s['group_r2']:+.2f} | {s['cell_r2']:+.2f} | {s['pooled_rrmse']:.1f} | "
                     + " | ".join(cmp) + " |")
        b = pd.DataFrame(logs[role]).groupby("group")[["b", "b_new_farm"]].mean()
        L += ["", f"### {role}: per group, group R² / within-cell R² (mean slope over the left-out years)", "",
              "| group | " + " | ".join(f"`{v}`" for v in VARIANTS) + " | slope `district` | slope `new_farm` |",
              "|---|" + "---|" * (len(VARIANTS) + 2)]
        for (cc, cr), _ in G["none"].groupby(["country", "crop"]):
            row = []
            for v in VARIANTS:
                g = G[v].set_index(["country", "crop"]).loc[(cc, cr)]
                f = R[v][(R[v]["country"] == cc) & (R[v]["crop"] == cr)]
                row.append(f"{g['r2']:+.2f} / {within_r2(f):+.2f}")
            L.append(f"| {cc} {cr} | " + " | ".join(row) +
                     f" | {b.loc[f'{cc} {cr}', 'b']:+.2f} | {b.loc[f'{cc} {cr}', 'b_new_farm']:+.2f} |")
        L += ["", f"### {role}: Germany per cell, R²", "", "| group | year | fields | farms | " +
              " | ".join(f"`{v}`" for v in VARIANTS) + " |", "|---|---|---|---|" + "---|" * len(VARIANTS)]
        de = R["none"][R["none"]["country"] == "Germany"]
        for (cr, y), g in de.groupby(["crop", "year"]):
            r2 = [C[v].set_index(CELL).loc[("Germany", cr, y), "r2"] for v in VARIANTS]
            L.append(f"| {cr} | {y} | {len(g)} | {g['farm'].nunique()} | " + " | ".join(f"{x:+.2f}" for x in r2) + " |")
        L.append("")
    md.write_text("\n".join(L) + "\n")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
