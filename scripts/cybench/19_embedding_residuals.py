"""Does the pretrained region model know anything the pixel LSTM misses? (plan .claude/plans/cybench.md, Part C after
the cyz run; user, 2026-11-25). Diagnostic, no new pixel run: the frozen pretraining networks of each field CV fold
(15_pretrain.py) embed every field-year from its own daily inputs (16_field_daily.py), and a ridge regression on
that embedding tries to predict the out-of-sample errors of `cv_1d_aug_fz`. If it cannot, adapting the network
(fine-tuning, LoRA, adapters) has nothing to pass on either.

    python -I scripts/cybench/19_embedding_residuals.py     # -> docs/cybench_embedding_residuals.md (~1 min)

Embedding: the input of the region model's head, i.e. the last LSTM state + the attention-pooled LSTM outputs
(2 x 64 values), per member, in eval mode (as 18_field_region_z.py: no new columns, corn / soybean -> maize, the
winter crops -> wheat). Residuals: field-mean target - ensemble prediction of `cv_1d_aug_fz` in each fold's test
year (role test: years 2018-2023 from the folds' test sets) and, as a second independent set, in each fold's val
year (role val: the next year, cyclic), divided by the group's (country x crop) target SD of the training years.
Leave-one-year-out over the 6 years: for year T only fold T's networks (pretrained without the CY-Bench labels of
T) embed all rows; the ridge is fitted on the other 5 years' rows and predicts year T; its alpha comes from an inner
leave-one-year-out over those 5 years. One ridge per member, corrections averaged. Variants:
    none        the pixel model as it is
    cyz         + a ridge on the region model's output (the cyz score of this member)
    emb         + a ridge on the 128-dim embedding
    bias        + the group's mean residual of the other years (control: a plain per-group level correction)
    bias+cyz    cyz on top of bias (ridge on the residuals minus their group mean)
    bias+emb    emb on top of bias
A ridge whose inner choice lands on the largest alpha predicts ~ the mean residual: no usable signal.
Corrected prediction = pred + correction x group SD; scored with src/cv.py as 22_cv_report.py (cells >= 10
fields, Switzerland left out: it has no CY-Bench data, and the CV docs leave it out). Caveat: fold T's networks
saw the CY-Bench region labels of the ridge's training years (not of T), so their embedding of those years may be
sharper than of T; that makes the test conservative, not leaky.
"""
from __future__ import annotations

import importlib
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.cv import field_preds, fold_dirs, paired, scores, summary  # noqa: E402
from src.splitting import CV_MIN_FIELDS, CV_YEARS  # noqa: E402

FT = importlib.import_module("17_finetune")
FD = importlib.import_module("16_field_daily")
RZ = importlib.import_module("18_field_region_z")

REF = "cv_1d_aug_fz"
ALPHAS = [1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e7]
VARIANTS = ["none", "cyz", "emb", "bias", "bias+cyz", "bias+emb"]


def embed(X: np.ndarray, t: pd.DataFrame, ndvi_ms: tuple[float, float], T: int, dev) -> list[tuple[np.ndarray, np.ndarray]]:
    """(embedding (n, 128), output z (n,)) of every field-year for each pretraining member of fold T."""
    out = []
    idx = torch.arange(len(t), device=dev)
    for ck_path in sorted((load_paths()["work_dir"] / "cybench" / "pretrain" / FT.PRETRAIN).glob(f"fold{T}_m*.pt")):
        ck = torch.load(ck_path, weights_only=False)
        B = FT.FieldBatcher(X, t, ck, ndvi_ms, dev, crop_map=RZ.CROP_MAP)
        model = FT.build_model(ck, "pretrain", dev).eval()
        e, z = [], []
        hook = model.lstm.head.register_forward_pre_hook(lambda m, a: e.append(a[0].float().cpu().numpy()))
        with torch.no_grad():
            for a in range(0, len(t), 512):
                z.append(model(*B(idx[a:a + 512])).float().cpu().numpy())
        hook.remove()
        out.append((np.concatenate(e), np.concatenate(z)))
    return out


def fit_ridge(F: np.ndarray, r: np.ndarray, yr: np.ndarray, Fp: np.ndarray) -> tuple[np.ndarray, float]:
    """Ridge of r on standardised F, alpha by inner leave-one-year-out (MSE); prediction for Fp."""
    mu, sd = F.mean(0), F.std(0) + 1e-6
    F, Fp = (F - mu) / sd, (Fp - mu) / sd
    err = []
    for a in ALPHAS:
        e = 0.0
        for y in np.unique(yr):
            m = yr == y
            e += ((Ridge(alpha=a).fit(F[~m], r[~m]).predict(F[m]) - r[m]) ** 2).sum()
        err.append(e)
    a = ALPHAS[int(np.argmin(err))]
    return Ridge(alpha=a).fit(F, r).predict(Fp), a


def corrected(f: pd.DataFrame, emb: dict, idx: pd.Series) -> tuple[dict[str, pd.DataFrame], list[dict]]:
    """Leave-one-year-out corrections of one residual set f (field_preds of REF, one role)."""
    f = f.copy()
    f["g"] = f["country"] + " " + f["crop"]
    out = {v: [] for v in VARIANTS}
    log = []
    for T in sorted(f["year"].unique()):
        tr, te = f[f["year"] != T].copy(), f[f["year"] == T].copy()
        sd = tr.groupby("g")["target"].std()
        tr["r"] = (tr["target"] - tr["pred"]) / tr["g"].map(sd)
        bias = tr.groupby("g")["r"].mean()
        tr["r0"] = tr["r"] - tr["g"].map(bias)
        s = te["g"].map(sd).to_numpy()
        b = te["g"].map(bias).fillna(0).to_numpy()
        corr = {"none": 0.0, "bias": b}
        it, ie = idx.loc[tr["field_year"]].to_numpy(), idx.loc[te["field_year"]].to_numpy()
        for name in VARIANTS[1:3] + VARIANTS[4:]:
            on_bias = name.startswith("bias")
            hats = []
            for E, Z in emb[str(T)]:
                F = Z[:, None] if name.endswith("cyz") else E
                h, a = fit_ridge(F[it], tr["r0" if on_bias else "r"].to_numpy(), tr["year"].to_numpy(), F[ie])
                hats.append(h)
                log.append({"year": T, "variant": name, "alpha": a})
            corr[name] = (b if on_bias else 0.0) + np.mean(hats, axis=0)
        for v in VARIANTS:
            out[v].append(te.assign(pred=te["pred"] + corr[v] * s))
    return {v: pd.concat(p, ignore_index=True) for v, p in out.items()}, log


def decompose(f: pd.DataFrame) -> tuple[float, float]:
    """(median over groups of the RMS cell bias in %, median over groups of the within-cell R2)."""
    n = f.groupby(["country", "crop", "year"])["field_year"].transform("size")
    f = f[n >= CV_MIN_FIELDS].copy()
    k = ["country", "crop", "year"]
    m = f.groupby(k)[["target", "pred"]].mean()
    yb = (100 * (m["pred"] / m["target"] - 1)).pow(2).groupby(level=[0, 1]).mean().pow(0.5)
    f["t"] = f["target"] - f.groupby(k)["target"].transform("mean")
    f["p"] = f["pred"] - f.groupby(k)["pred"].transform("mean")
    w = f.groupby(["country", "crop"]).apply(lambda g: 1 - ((g.t - g.p) ** 2).sum() / (g.t ** 2).sum(),
                                             include_groups=False)
    return float(yb.median()), float(w.median())


def main() -> None:
    work = load_paths()["work_dir"]
    X = np.load(work / "cybench" / "field_daily" / "values.npy")
    t = pd.read_parquet(work / "cybench" / "field_daily" / "fields.parquet")
    nd = X[:, FD.PAD:-FD.PAD, FD.FEATS.index("ndvi")]
    ndvi_ms = (float(np.nanmean(nd)), float(np.nanstd(nd)))
    idx = pd.Series(np.arange(len(t)), index=t["field"].to_numpy())
    dev = torch.device("cuda")
    emb = {T: embed(X, t, ndvi_ms, T, dev) for T in CV_YEARS["world"]}
    print("embedded", {T: len(v) for T, v in emb.items()}, flush=True)
    dirs = fold_dirs(work / "lstm" / "runs" / REF)
    res, logs = {}, {}
    for role in ("test", "val"):
        f = field_preds(dirs, role, ("Switzerland",))
        f = f[f["field_year"].isin(idx.index)]
        res[role], logs[role] = corrected(f, emb, idx)
    report(res, logs, REPO_ROOT / "docs" / "cybench_embedding_residuals.md")


def report(res: dict, logs: dict, md: Path) -> None:
    L = ["# Region-model embedding vs the pixel LSTM's errors", "",
         f"Generated {date.today()} by `scripts/cybench/19_embedding_residuals.py` (plan `.claude/plans/cybench.md`, "
         "Part C, after the `cv_1d_aug_cyz_fz` run). Question: does the frozen pretrained CY-Bench region model "
         f"carry information about our field yields that `{REF}` misses? A ridge regression on the region model's "
         "embedding (last LSTM state + attention-pooled outputs, 128 values, per member; fold T's pretraining "
         "networks, never trained on the CY-Bench labels of T) predicts the pixel model's out-of-sample field "
         "errors, leave-one-year-out over the 6 CV years (alpha by an inner leave-one-year-out), corrections "
         "averaged over the 5 members. *test* = the residuals of each fold's test year, *val* = of each fold's val "
         "year (a second, independent residual set of other models). Variants: `none` = the pixel model; `cyz` = "
         "+ a ridge on the region model's output score; `emb` = + a ridge on the embedding; `bias` = + the group's "
         "mean residual of the other years (control); `bias+cyz` / `bias+emb` = the ridges on top of `bias`. A "
         "ridge whose inner choice lands on the largest alpha (1e7) predicts about the mean residual: no usable "
         "signal. Ensemble field scores, cells ≥ "
         f"{CV_MIN_FIELDS} fields, Switzerland left out (no CY-Bench data; CV docs leave it out). Year error = "
         "median over groups of the RMS over cells of the cell bias (mean prediction / mean observed − 1, %); "
         "within-cell R² = R² of the field deviations from their cell mean (median over groups).", "",
         "Caveats: 6 years, 9 groups, 44 cells; fold T's networks saw the CY-Bench labels of the ridge's training "
         "years (not of T), so their embedding of those years may be sharper than of T (conservative, not leaky); "
         "linear read-out only.", ""]
    for role in ("test", "val"):
        R = res[role]
        G, C = {}, {}
        for v in VARIANTS:
            G[v], C[v] = scores(R[v])
        L += [f"## {role}", "", "Paired columns: median over the common groups (cells) of the difference to `none`, "
              "with the number better.", "",
              "| variant | median group R² | median cell R² | pooled rRMSE % | year error % | within-cell R² | "
              "group R² vs none | cell R² vs none |", "|---|---|---|---|---|---|---|---|"]
        for v in VARIANTS:
            s = summary(R[v])
            yb, wc = decompose(R[v])
            cmp = ["–", "–"]
            if v != "none":
                cmp = [f"{d:+.2f} ({nb} / {n})" for d, nb, n in
                       (paired(G[v], G["none"], "r2", ["country", "crop"]),
                        paired(C[v], C["none"], "r2", ["country", "crop", "year"]))]
            L.append(f"| `{v}` | {s['group_r2']:+.2f} | {s['cell_r2']:+.2f} | {s['pooled_rrmse']:.1f} | {yb:.1f} | "
                     f"{wc:+.2f} | " + " | ".join(cmp) + " |")
        L += ["", f"### {role}: per group, group R² (year error %)", "",
              "| group | " + " | ".join(f"`{v}`" for v in VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        for (cc, cr), _ in G["none"].groupby(["country", "crop"]):
            row = []
            for v in VARIANTS:
                g = G[v].set_index(["country", "crop"]).loc[(cc, cr)]
                f = R[v][(R[v]["country"] == cc) & (R[v]["crop"] == cr)]
                row.append(f"{g['r2']:+.2f} ({decompose(f)[0]:.1f})")
            L.append(f"| {cc} {cr} | " + " | ".join(row) + " |")
        a = pd.DataFrame(logs[role]).groupby("variant")["alpha"].agg(lambda s: ", ".join(
            f"{k:g}: {n}" for k, n in s.value_counts().sort_index().items()))
        L += ["", f"Chosen alphas ({role}, count over years x members): " +
              "; ".join(f"{k}: {v}" for k, v in a.items()), ""]
    md.write_text("\n".join(L) + "\n")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
