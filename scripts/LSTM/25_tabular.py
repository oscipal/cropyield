"""Field-level tabular models on the CV folds (user, 2026-11-27: "TabFM"): one row per field-year with the field
means of the inputs of cv_1d_aug_fz, a tabular foundation model (TabPFN v2, in-context, no training) and gradient
boosting (XGBoost) as the classical reference, plus the blend of TabPFN with the pixel LSTM.

    python scripts/LSTM/25_tabular.py                          # table (cached) + all runs, 6 folds (~10 min)
    python scripts/LSTM/25_tabular.py --runs cv_tab_xgb --folds 2018
    python scripts/LSTM/22_cv_report.py --configs cv_tab_tabpfn cv_tab_xgb cv_tab_blend cv_1d_aug_fz_s2 --ref cv_1d_aug_fz --out docs/results_cv_tabular.md

Table (<work_dir>/lstm/tabular/field_table_30d.parquet): per field-year the mean over all its pixels of every
dynamic feature of cv_1d_aug_fz (S2 bands + indices on the 30-day grid, calendar time axis; NaN where no pixel had
a clear observation) and the share of observed pixels per step, the crop / country one-hot, and the target = mean
of the yield map (the field target of src/cv.py). Same inputs as the pixel model, only averaged over the field.
Runs (RUNS), on the folds world/cv<T>/all; target z-scored per country x crop with the training field-years
(as target.standardize_by of cv_1d_aug_fz); 5 members (seeds); outputs as 04_train_v2.py (one row per field-year)
so src/cv.py, 22_cv_report.py and the visualizer read them:
    cv_tab_tabpfn  TabPFN v2 regressor (open weights, Prior Labs; v2 is not gated), fitted on the training
                   field-years; val unused (no early stopping, no tuning)
    cv_tab_xgb     XGBoost, fixed hyperparameters (XGB), early stopping on the val year's z RMSE
    cv_tab_blend   mean of the field predictions of cv_1d_aug_fz and cv_tab_tabpfn (fixed 1:1, no weights fitted)
Weights cache: TABPFN_MODEL_CACHE_DIR = <work_dir>/tabpfn_models.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_paths  # noqa: E402
from src.cv import field_preds, fold_dirs  # noqa: E402
from src.loader import load  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.splits import load_split  # noqa: E402
from src.splitting import CV_YEARS  # noqa: E402

FEATURES = ["s2", "indices", "observed", "crop", "country"]   # as configs/cv/1d_aug_fz.yaml
GRID = "30d"
MEMBERS = 5
XGB = {"n_estimators": 3000, "learning_rate": 0.02, "max_depth": 4, "min_child_weight": 5, "subsample": 0.8,
       "colsample_bytree": 0.5, "reg_lambda": 1.0, "early_stopping_rounds": 100}
RUNS = ["cv_tab_tabpfn", "cv_tab_xgb", "cv_tab_blend"]
PIXEL_REF = "cv_1d_aug_fz"
META = ["field", "farm", "country", "crop", "year"]


def build_table(path: Path) -> pd.DataFrame:
    """Field-year means of the dynamic features (per country, to keep the memory small)."""
    parts = []
    for c in ["Argentina", "Brazil", "Germany", "Switzerland", "Uruguay"]:
        d = load(None, features=FEATURES, grid=GRID, countries=[c], dtype=np.float32)
        code, fields = pd.factorize(d.meta["field"])
        n = np.bincount(code)
        X = {}
        for j, nm in enumerate(d.dyn_names):
            for k, day in enumerate(d.days):
                x = d.dyn[:, k, j]
                ok = ~np.isnan(x)
                s = np.bincount(code[ok], weights=x[ok], minlength=len(fields))
                m = np.bincount(code[ok], minlength=len(fields))
                X[f"{nm}_d{day}"] = np.where(m > 0, s / np.maximum(m, 1), np.nan)
        first = np.unique(code, return_index=True)[1]
        t = d.meta.iloc[first][META].reset_index(drop=True)
        t["target"] = np.bincount(code, weights=d.y) / n
        t["n_pixels"] = n
        st = pd.DataFrame(d.static[first], columns=d.static_names)
        parts.append(pd.concat([t, st, pd.DataFrame(X)], axis=1))
        print(f"  {c}: {len(t)} field-years", flush=True)
        del d
    out = pd.concat(parts, ignore_index=True)
    out["year"] = out["year"].astype(str)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def feature_cols(t: pd.DataFrame) -> list[str]:
    return [c for c in t.columns if c not in META + ["target", "n_pixels"]]


def fit_predict(run: str, Xtr, ztr, Xva, zva, Xp: list, seed: int) -> tuple[list[np.ndarray], dict]:
    if run == "cv_tab_tabpfn":
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V2, device="cuda", random_state=seed,
                                                       ignore_pretraining_limits=True)
        m.fit(Xtr, ztr)
        return [m.predict(x) for x in Xp], {}
    import xgboost as xgb
    m = xgb.XGBRegressor(**XGB, tree_method="hist", device="cuda", random_state=seed)
    m.fit(Xtr, ztr, eval_set=[(Xva, zva)], verbose=False)
    return [m.predict(x) for x in Xp], {"best_iteration": int(m.best_iteration)}


def group_metrics(p: pd.DataFrame, col: str = "pred") -> dict:
    p = p.assign(pred=p[col])
    return {"all": compute_metrics(p)} | {f"{c}|{k}": compute_metrics(g) for (c, k), g in p.groupby(["country", "crop"])}


def write(out: Path, T: str, run: str, sp: dict, d: dict, extra: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metrics, mm = {}, {}
    for r, p in d.items():
        cols = [c for c in p.columns if c.startswith("pred_m")]
        p["pred"], p["pred_std"] = p[cols].mean(axis=1), p[cols].std(axis=1, ddof=0)
        p.to_parquet(out / f"preds_{r}.parquet", index=False)
        metrics[r] = group_metrics(p)
        mm[r] = [group_metrics(p, c) for c in cols]
    (out / "metrics.json").write_text(json.dumps({
        "split": f"world/cv{T}/all", "config": run, "split_attrs": sp["attrs"], "model": run.removeprefix("cv_tab_"),
        "features": FEATURES, "grid": GRID, "n_fields": {r: len(p) for r, p in d.items()}, "metrics": metrics,
        "metrics_members": mm, "source": "scripts/LSTM/25_tabular.py"} | extra, indent=1, default=str))
    print(f"  {run} cv{T}: test field R2 {metrics['test']['all']['field_r2']:.3f} "
          f"(val {metrics['val']['all']['field_r2']:.3f})", flush=True)


def run_fold(run: str, T: str, t: pd.DataFrame, paths: dict, out: Path) -> None:
    sp = load_split(paths["split_suite"], "world", f"cv{T}", "all")
    pos = pd.Series(np.arange(len(t)), index=t["field"])
    idx = {r: pos.reindex(sp[f"{r}_fields"]).dropna().astype(int).to_numpy() for r in ("train", "val", "test")}
    base = {r: t.iloc[idx[r]][META + ["target"]].assign(field_year=lambda x: x["field"]).reset_index(drop=True)
            for r in ("val", "test")}
    if run == "cv_tab_blend":
        runs = paths["work_dir"] / "lstm" / "runs"
        for r, p in base.items():
            for k, src in enumerate([PIXEL_REF, "cv_tab_tabpfn"]):
                f = field_preds({T: fold_dirs(runs / src)[T]}, r).set_index("field_year")["pred"]
                p[f"pred_m{k}"] = p["field_year"].map(f).to_numpy()
        write(out, T, run, sp, base, {"blend_of": [PIXEL_REF, "cv_tab_tabpfn"]})
        return
    g = (t["country"] + "|" + t["crop"]).to_numpy()
    st = pd.Series(t["target"].to_numpy()[idx["train"]]).groupby(g[idx["train"]]).agg(["mean", "std"])
    mu, sd = pd.Series(g).map(st["mean"]).to_numpy(), pd.Series(g).map(st["std"]).to_numpy()
    z = (t["target"].to_numpy() - mu) / sd
    X = t[feature_cols(t)].to_numpy(np.float32)
    info = []
    for k in range(MEMBERS):
        p, i = fit_predict(run, X[idx["train"]], z[idx["train"]], X[idx["val"]], z[idx["val"]],
                           [X[idx["val"]], X[idx["test"]]], 1000 * k + 42)
        for r, pz in zip(("val", "test"), p):
            base[r][f"pred_m{k}"] = mu[idx[r]] + pz * sd[idx[r]]
        info.append(i)
    write(out, T, run, sp, base, {"members": info, "xgb": XGB if run == "cv_tab_xgb" else None,
                                  "n_features": X.shape[1], "tabpfn": "v2" if run == "cv_tab_tabpfn" else None})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--folds", nargs="+", default=CV_YEARS["world"])
    ap.add_argument("--rebuild", action="store_true", help="rebuild the field table")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    paths = load_paths()
    os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(paths["work_dir"] / "tabpfn_models"))
    path = paths["work_dir"] / "lstm" / "tabular" / f"field_table_{GRID[:-1]}d.parquet"
    t = build_table(path) if args.rebuild or not path.exists() else pd.read_parquet(path)
    print(f"table: {len(t)} field-years, {len(feature_cols(t))} features", flush=True)
    for run in args.runs:
        for T in args.folds:
            t0 = time.time()
            run_fold(run, T, t, paths, paths["work_dir"] / "lstm" / "runs" / f"{run}{args.tag}" / f"world__cv{T}__all")
            print(f"    {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
