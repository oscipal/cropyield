"""How the region model does on anomalies and on the odd years (user, 2026-11-18: "was haben unsere Modelle bei den
Anomalie-Jahren für Ergebnisse erzielt?", after reading Kallenberg et al. 2026, arXiv 2611.19330, whose best median
anomaly r is ~0.13-0.18). Trains nothing; reads the test predictions of the LOYO runs (05_region_baselines.py).

    python -I scripts/cybench/12_model_odd_years.py   # -> docs/cybench_model_odd_years.md

A. Anomaly r per crop x country, median over the groups (all / Europe): their definition (obs and pred minus the
   region's observed mean, pooled Pearson r over the region-years) and ours (obs and pred minus the trend the model is
   given). Different protocol from theirs: LOYO 2002-2023 with one world model vs walk-forward on the last five years
   with one model per country; end of season in both.
B. Odd years of 10_odd_years.py with the verdict of 11_faostat.py: national anomaly of the observations vs that of the
   predictions (mean over the regions of log(obs / trend) and log(pred / trend), test predictions of the year's fold),
   share of the anomaly captured, and r over the regions within the year. Years are matched on the CY-Bench year.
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

RUNS = {"lstm_conv_reg_full_attn_uslope_c_loc_6m": "reference, 6 members",
        "lstm_conv_reg_full_attn_uslope_c_loc": "reference, 3 members",
        "trend_none": "trend only"}
VERDICT_DE = {"real": "real", "conflict": "conflict", "likely data error": "likely data error", "open": "open"}


def anomaly_r(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (c, k), g in d.groupby(["crop", "country"]):
        if len(g) < 30 or g["year"].nunique() < 5:
            continue
        m = g.groupby("adm_id")["obs"].transform("mean")
        r_theirs = np.corrcoef(g["obs"] - m, g["pred"] - m)[0, 1]
        a_o, a_p = g["obs"] - g["trend"], g["pred"] - g["trend"]
        r_ours = np.corrcoef(a_o, a_p)[0, 1] if a_p.std() > 0 else np.nan
        rows.append({"crop": c, "country": k, "rows": len(g), "r_theirs": r_theirs, "r_ours": r_ours})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_model_odd_years.md"))
    args = ap.parse_args()
    cyb = load_paths()["work_dir"] / "cybench"
    runs = cb.region_runs(cyb / "baselines_world")
    in_use = cb.year_shifts(cyb)
    A, P = {}, {}
    for name in RUNS:
        d = runs[name]
        d = d[d["role"] == "test"].copy()
        d["H"] = d["year"] + [in_use.get((c, k), 0) for c, k in zip(d["crop"], d["country"])]
        P[name] = d
        A[name] = anomaly_r(d)
    ref = "lstm_conv_reg_full_attn_uslope_c_loc_6m"

    # odd years on the CY-Bench year
    V = pd.read_parquet(cyb / "shift_groups.parquet")
    sh10 = {(r.crop, r.country): (r.shift if r.status != "too few" else r.shift_in_use) for r in V.itertuples()}
    OF = pd.read_parquet(cyb / "odd_years_fao.parquet")
    d = P[ref]
    rows = []
    for r in OF.itertuples():
        H = r.year + sh10.get((r.crop, r.country), 0)
        g = d[(d["crop"] == r.crop) & (d["country"] == r.country) & (d["H"] == H)]
        g = g[(g["obs"] > 0) & (g["pred"] > 0) & (g["trend"] > 0)]
        if len(g) < 1:
            continue
        ao, ap_ = np.log(g["obs"] / g["trend"]), np.log(g["pred"] / g["trend"])
        O, Pn = float(np.expm1(ao.mean())), float(np.expm1(ap_.mean()))
        rows.append({"crop": r.crop, "country": r.country, "year": r.year, "regions": len(g), "obs": O, "pred": Pn,
                     "captured": ao.mean() and ap_.mean() / ao.mean(), "r_within": np.corrcoef(ao, ap_)[0, 1]
                     if len(g) >= 10 and ap_.std() > 0 else np.nan, "verdict": r.verdict, "season": r.check})
    T = pd.DataFrame(rows)
    T["eu"] = T["country"].isin(cb.EUROPE)
    T.to_parquet(cyb / "model_odd_years.parquet", index=False)

    f = lambda x, s=".2f": "–" if pd.isna(x) else format(x, s)
    L = ["# CY-Bench region model on anomalies and odd years", "",
         f"Generated {date.today()} by `scripts/cybench/12_model_odd_years.py` (plan `.claude/plans/cybench.md`). User, "
         "2026-11-18, after Kallenberg et al. 2026 (arXiv 2611.19330; best median anomaly r ≈ 0.13–0.18 at the end of "
         "the season, walk-forward on the last five years, one model per country): how does our region model do on "
         "anomalies and on the odd years of `docs/cybench_odd_years.md`? Test predictions, LOYO 2002–2023, one world "
         "model, shifts in use (not yet the corrections of `docs/cybench_faostat.md`). Trains nothing.", "",
         "## A. Anomaly r, median over the crop × country groups", "",
         "*their definition*: obs and pred minus the region's observed mean (includes the trend: a good trend alone "
         "scores here); *ours*: obs and pred minus the trend the model gets (year-to-year deviations only; trend only "
         "= 0 by construction).", "",
         "| run | groups | their definition, all | Europe | ours (vs trend), all | Europe |", "|---|---|---|---|---|---|"]
    for name, lab in RUNS.items():
        a = A[name]
        e = a[a["country"].isin(cb.EUROPE)]
        L.append(f"| {lab} (`{name}`) | {len(a)} | {f(a['r_theirs'].median())} | {f(e['r_theirs'].median())} | "
                 f"{f(a['r_ours'].median())} | {f(e['r_ours'].median())} |")
    ok = T[T["verdict"] == "real"]
    L += ["", "## B. Odd years", "",
          f"{len(T)} odd years with test predictions. Real (season or FAOSTAT confirm): {len(ok)}; the model predicts the "
          f"right direction in {int((np.sign(ok['pred']) == np.sign(ok['obs'])).sum())}, median share of the anomaly "
          f"captured {f(ok['captured'].median())} (Europe {f(ok.loc[ok['eu'], 'captured'].median())}), median r over the "
          f"regions within the year {f(ok['r_within'].median())}. For the likely data errors the model should not "
          "follow the label: captured share there " + ", ".join(f"{r.crop} {r.country} {r.year}: {f(r.captured)}" for r in
                                                                T[T['verdict'] != 'real'].itertuples()) + ".", "",
          "*observed* / *predicted*: national anomaly vs the trend (mean of the regions' log ratio); *captured* = "
          "predicted / observed log anomaly; *r within* = r over the regions of that year (≥ 10 regions).", "",
          "| group | year | verdict | NDVI + weather | regions | observed | predicted | captured | r within |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in T.sort_values(["verdict", "eu", "obs"], ascending=[True, False, True]).itertuples():
        name = f"{r.crop} **{r.country}**" if r.eu else f"{r.crop} {r.country}"
        L.append(f"| {name} | {r.year} | {r.verdict} | {r.season} | {r.regions} | {r.obs:+.0%} | {r.pred:+.0%} | "
                 f"{f(r.captured)} | {f(r.r_within)} |")
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
