"""Pretraining of the region model for the fine-tuning on fields (plan .claude/plans/cybench.md, Part C; user,
2026-11-25): the reference lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc of 05_region_baselines.py, trained once per
field CV fold (world/cv<T>/all, T = 2018-2023, val year V = the next CV year, cyclic) without the CY-Bench labels of
T and V in any country (C3: a regional statistic of T would tell the model the year level of T), early stopping on
the CY-Bench year W = T - 1 (also left out of training). Data, inputs, trend, target and settings as in 05; only the
folds differ and the weights are saved. Member k of a fold is meant to start fine-tuning member k of that fold.

    python -I scripts/cybench/15_pretrain.py                                        # 6 folds x MEMBERS
    python -I scripts/cybench/15_pretrain.py --folds 2018 --members 1 --tag _smoke  # quick test
    python -I scripts/cybench/15_pretrain.py --report-only                          # rewrite the doc

Outputs <work_dir>/cybench/pretrain/<RUN>_<VARIANT><tag>/:
    fold<T>_m<k>.pt  state dict + what the fine-tuning needs to feed the model: features and cumulated inputs, their
                     mean / SD on the region cube, the static layout (crop columns, country list, location encoding),
                     model arguments, fold years, best stop loss, epochs
    preds.parquet    ensemble predictions of the region-years of T (role test), V (role val; held out, not used for
                     stopping) and W (role stop), columns as 05's run files
and docs/cybench_pretrain.md: test year T of every fold against the reference's fold T (05; trains on W too).
"""
from __future__ import annotations

import argparse
import functools
import importlib
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

R = importlib.import_module("05_region_baselines")

RUN, VARIANT = "lstm_conv_reg_full_attn_uslope_ndvi250s", "c_loc"   # = R.REF_RUN
FIELD_FOLDS = list(range(2018, 2024))   # test years of world/cv<T>/all; val year = the next one, cyclic (src/cv.py)
MEMBERS = 5                             # as the field ensembles (cv_1d_aug_fz)


def fold_years(T: int) -> tuple[int, int]:
    """(val year V of the field fold, stop year W of the pretraining)."""
    return FIELD_FOLDS[(FIELD_FOLDS.index(T) + 1) % len(FIELD_FOLDS)], T - 1


def run(args, work: Path, out: Path) -> None:
    X, series, rows = R.load_data(work)
    dev = torch.device("cuda")
    opts = dict(R.LSTM_RUNS[RUN], keep_state=True)
    feats, cum, loc = R.VARIANTS[VARIANT]
    B = R.Batcher(X, series, feats, cum, loc, dev, ndvi_obs=R.ndvi250_daily(X, series, work, opts["ndvi250"]))
    tfun = functools.partial(R.trend, unit_slope=opts.get("unit_slope", False))
    dropout = opts.get("dropout", R.REG["dropout"])
    static = {"crops": ["maize", "wheat"], "countries": sorted(series["country"].unique()), "location": loc}
    model_kw = {"n_dyn": B.n_dyn, "n_static": int(B.S.shape[1]), "dropout": dropout, "attn": opts.get("attn", False),
                "heads": opts.get("attn_heads", 1), "conv": R.CONV, "hidden": R.HP["hidden"], "head": R.HP["head"],
                "layers": R.HP["layers"]}
    norm = {k: None if v is None else v.cpu().numpy() for k, v in
            {"mu": B.mu, "sd": B.sd, "cum_mu": B.cum_mu, "cum_sd": B.cum_sd}.items()}
    print(f"{len(rows)} region-years, {rows['series'].nunique()} series", flush=True)
    pf = out / "preds.parquet"
    res = [pd.read_parquet(pf)] if pf.exists() and not args.force else []
    done = set(res[0]["fold"]) if res else set()
    for T in args.folds:
        if T in done:
            print(f"skip fold {T} (done)", flush=True)
            continue
        t0 = time.time()
        V, W = fold_years(T)
        tr = rows[~rows["year"].isin([T, V, W])]
        seen = set(tr["group"])
        parts = {r: rows[(rows["year"] == y) & rows["group"].isin(seen)] for r, y in (("test", T), ("val", V), ("stop", W))}
        resid = tr["yield"].to_numpy() - tfun(tr, tr)
        scale = R.fold_scale(tr, resid, opts)
        st = parts["stop"]
        zst = (st["yield"].to_numpy() - tfun(tr, st)) / scale(st)
        roles = list(parts)
        ens = [R.lstm_member(B, tr, resid / scale(tr), st, zst, [parts[r] for r in roles], seed, opts)
               for seed in range(args.seed_offset, args.seed_offset + args.members)]
        opts.pop("_attn", None)
        for k, s in enumerate(opts.pop("_states")):
            torch.save({**s, "run": RUN, "variant": VARIANT, "seed": args.seed_offset + k, "fold": T, "val_year": V,
                        "stop_year": W, "feats": feats, "cum": cum, "norm": norm, "static": static,
                        "model": model_kw, "reg": R.REG, "train_years": sorted(tr["year"].unique().tolist())},
                       out / f"fold{T}_m{k}.pt")
        for i, r in enumerate(roles):
            d = parts[r]
            tv = tfun(tr, d)
            res.append(d[["series", "crop", "country", "adm_id", "year"]].assign(
                role=r, fold=T, obs=d["yield"].to_numpy(), trend=tv,
                pred=tv + np.mean([e[i] for e in ens], axis=0) * scale(d)))
        pd.concat(res, ignore_index=True).to_parquet(pf, index=False)
        ep = [s["epochs"] for s in [torch.load(out / f"fold{T}_m{k}.pt", weights_only=False) for k in range(args.members)]]
        print(f"fold {T} (val {V}, stop {W}): {len(tr)} training region-years, epochs {ep}, {time.time() - t0:.0f} s",
              flush=True)


def report(work: Path, out: Path, md: Path) -> None:
    """Test year of every fold vs the reference's prediction of the same region-years (its fold T: trained without T
    and T + 1, stopped on T + 1, W included)."""
    p = pd.read_parquet(out / "preds.parquet").query("role == 'test'")
    ref = cb.region_runs(work / "cybench" / "baselines_world")[R.REF_RUN]
    ref = ref[(ref["role"] == "test") & ref["year"].isin(p["year"].unique())]
    key = ["series", "year"]
    m = p.merge(ref[key + ["trend", "pred"]], on=key, suffixes=("", "_ref"), validate="one_to_one")
    L = ["# CY-Bench pretraining for the fine-tuning on fields", "",
         f"Generated {date.today()} by `scripts/cybench/15_pretrain.py` (plan `.claude/plans/cybench.md`, Part C). "
         f"Region model `{RUN}_{VARIANT}` (the reference of `docs/cybench_baselines_world.md`), trained once per field "
         "CV fold (test year T = 2018–2023, val year V = the next CV year, cyclic) without the CY-Bench labels of T and "
         "V in any country, early stopping on T − 1 (also left out of training); weights saved per member in "
         f"`<work_dir>/cybench/{out.relative_to(work / 'cybench')}/`. Sanity check: the test year T against the "
         "reference's prediction of the same region-years (05, 3 members, trained without T and T + 1, stopped on "
         "T + 1, so one more training year). Test scores only; per fold one year, so cell R² (across the regions of a "
         "crop × country, ≥ 10 regions) and skill (1 − SSE / SSE of the trend, per crop × country) of that year; "
         "pretraining and reference have their own trend (fitted on their own training years). Right columns, all "
         "cells: cell R² of the trend alone and of the reference's trend + the pretrained network's deviation from its "
         "own trend (separates the trend, which loses the neighbour year T − 1, from the network; the fine-tuning on "
         "fields uses the network only).", "",
         "| T | V | stop | members | Europe cells | cell R² | cell R² ref | Δ (better) | skill | skill ref | "
         "all cells | cell R² | cell R² ref | Δ (better) | trend | trend ref | ref trend + net |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n_mem = {T: len(list(out.glob(f"fold{T}_m*.pt"))) for T in sorted(m["fold"].unique())}
    for T, d in m.groupby("fold"):
        _, c = cb.region_cv_tables(d)
        _, cr = cb.region_cv_tables(d.assign(trend=d["trend_ref"], pred=d["pred_ref"]))
        c, cr = c.set_index(["crop", "country"])["r2"], cr.set_index(["crop", "country"])["r2"]
        eu = [k in cb.EUROPE for k in c.index.get_level_values("country")]
        sk = lambda t, pr: d.assign(e=(d["obs"] - d[pr]) ** 2, et=(d["obs"] - d[t]) ** 2)[  # noqa: E731
            d["country"].isin(cb.EUROPE)].groupby(["crop", "country"])[["e", "et"]].sum().pipe(
            lambda s: (1 - s["e"] / s["et"]).median())
        cm = lambda pr: cb.region_cv_tables(d.assign(pred=pr))[1]["r2"].median()   # noqa: E731
        V, W = fold_years(T)
        L.append(f"| {T} | {V} | {W} | {n_mem[T]} | {sum(eu)} | {c[eu].median():.3f} | {cr[eu].median():.3f} | "
                 f"{R._paired(c[eu], cr[eu])} | {sk('trend', 'pred'):.2f} | {sk('trend_ref', 'pred_ref'):.2f} | "
                 f"{len(c)} | {c.median():.3f} | {cr.median():.3f} | {R._paired(c, cr)} | {cm(d['trend']):.3f} | "
                 f"{cm(d['trend_ref']):.3f} | {cm(d['trend_ref'] + d['pred'] - d['trend']):.3f} |")
    md.write_text("\n".join(L) + "\n")
    print(f"wrote {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=FIELD_FOLDS)
    ap.add_argument("--members", type=int, default=MEMBERS)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_pretrain.md"))
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    out = work / "cybench" / "pretrain" / f"{RUN}_{VARIANT}{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        run(args, work, out)
    if not args.tag:
        report(work, out, Path(args.out))


if __name__ == "__main__":
    main()
