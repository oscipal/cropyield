"""Fine-tuning of the pretrained region model on our fields (plan .claude/plans/cybench.md, Part C step 3; user,
2026-11-25): per field CV fold world/cv<T>/all, member k starts from the pretraining checkpoint fold<T>_m<k>
(15_pretrain.py, trained without the CY-Bench labels of T and V) and trains all weights on the fold's training
field-years; the same network from a random start is the scratch baseline. Field level (one prediction per
field-year, the field yield = mean of the yield map), inputs of 16_field_daily.py.

    python -I scripts/cybench/17_finetune.py                              # both runs, 6 folds x 5 members
    python -I scripts/cybench/17_finetune.py --runs cyft_pre --folds 2018 --members 1 --tag _smoke

Runs (RUNS):
    cyft_pre      init from the checkpoint, lr 3e-4 (below the pretraining's 1e-3, so the pretrained weights are
                  adapted rather than overwritten)
    cyft_scratch  random init, lr 1e-3 (the region model's own learning rate from scratch)
    cyft_head     init from the checkpoint, only the last layer trained (the head's final linear layer, 65 weights),
                  everything else frozen and in eval mode (batch norm statistics and dropout of the pretraining), lr
                  1e-3; as Bueechi et al. 2025 (regional -> field transfer, only the last layer fine-tuned; user,
                  2026-11-28). The new static columns (soybean, rapeseed, winter_cereal, UY, CH) stay at 0 weight, so
                  these crops / countries differ only through the per-group z-scoring of the target
Inputs: the checkpoint's 9 daily channels + cumulative GDD, standardised with the region cube's mean / SD (the
pretrained model's scale; docs/cybench_field_inputs.md: field weather within 0.3 region SD), except NDVI: own
mean / SD of the fold's training field-years (S2 field NDVI sits 0.9 region SD lower with a 1.4x SD). Static: the
checkpoint's layout (crop one-hot maize / wheat, 43 CY-Bench countries, location encoding of the field centroid;
corn -> maize, AR / BR / DE -> their columns) plus new columns at the end for soybean, rapeseed, winter_cereal,
Uruguay and Switzerland, whose LSTM input weights start at 0 (the network starts exactly as pretrained).
Target: field yield z-scored per country x crop with the training field-years' mean / SD (as target.standardize_by
of cv_1d_aug_fz, here on field means); loss = MSE over field-years (every field-year equal, as the pixel model's
per-field sampling); augmentation as the pretraining (REG of 05: window shift +-10 d, input noise, NDVI scale /
offset); early stopping on field_z of the val year (z error per group squared, mean over groups with >= 5 val
field-years; as train.select_on field_z). Training field-years without full weather (1 Swiss field-year of 2025)
are left out.
Outputs as scripts/LSTM/04_train_v2.py, so src/cv.py, 22_cv_report.py and the visualizer read them:
<work_dir>/lstm/runs/<run><tag>/world__cv<T>__all/ preds_val.parquet, preds_test.parquet (one row per field-year:
field, field_year, farm, country, crop, year, target, pred_m<i>, pred, pred_std), metrics.json, history.csv.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import cybench as cb  # noqa: E402
from src.config import load_paths  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.splits import load_split  # noqa: E402
from src.splitting import CV_YEARS  # noqa: E402

R = importlib.import_module("05_region_baselines")
FD = importlib.import_module("16_field_daily")

PRETRAIN = "lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc"
RUNS = {"cyft_pre": {"init": "pretrain", "lr": 3e-4}, "cyft_scratch": {"init": "scratch", "lr": 1e-3},
        "cyft_head": {"init": "pretrain", "lr": 1e-3, "train_only": "last"}}
TRAIN = {"batch": 128, "max_epochs": 200, "patience": 20, "min_val_fields": 5}
MEMBERS = 5
CROP_MAP = {"corn": "maize", "wheat": "wheat"}                  # field crop -> pretrained crop column
COUNTRY_MAP = {"Argentina": "AR", "Brazil": "BR", "Germany": "DE"}
NEW = ["soybean", "rapeseed", "winter_cereal", "Uruguay", "Switzerland"]   # new static columns (zero-init weights)


class FieldBatcher:
    """Field-year windows on the GPU in the pretrained model's input layout (R.Batcher for fields)."""

    def __init__(self, X: np.ndarray, t: pd.DataFrame, ck: dict, ndvi_ms: tuple[float, float], dev,
                 crop_map: dict = CROP_MAP):
        feats = ck["feats"]
        self.X = torch.from_numpy(np.ascontiguousarray(X[:, :, [FD.FEATS.index(f) for f in feats]])).to(dev)
        self.cum = [feats.index(ck["cum"])]
        self.ndvi, self.flag = feats.index("ndvi"), feats.index("ndvi_obs")
        mu, sd = ck["norm"]["mu"].copy(), ck["norm"]["sd"].copy()
        mu[self.ndvi], sd[self.ndvi] = ndvi_ms
        self.mu, self.sd = torch.tensor(mu, device=dev), torch.tensor(sd, device=dev)
        self.cum_mu = torch.tensor(ck["norm"]["cum_mu"], device=dev)
        self.cum_sd = torch.tensor(ck["norm"]["cum_sd"], device=dev)
        self.days = torch.arange(cb.N_DAYS, device=dev)
        s = ck["static"]
        crop = np.stack([(t["crop"].map(crop_map) == c).to_numpy(np.float32) for c in s["crops"]], axis=1)
        ctry = np.stack([(t["country"].map(COUNTRY_MAP) == c).to_numpy(np.float32) for c in s["countries"]], axis=1)
        loc = cb.location_encoding(t["lat"].to_numpy(np.float64), t["lon"].to_numpy(np.float64))
        new = np.stack([((t["crop"] == c) | (t["country"] == c)).to_numpy(np.float32) for c in NEW], axis=1)
        self.S = torch.from_numpy(np.concatenate([crop, ctry, loc, new], axis=1)).to(dev)

    def __call__(self, i: torch.Tensor, aug: bool = False):
        t = torch.full_like(i, FD.PAD)
        if aug:
            t = t + torch.randint(-R.REG["shift"], R.REG["shift"] + 1, t.shape, device=t.device)
        x = self.X[i[:, None], t[:, None] + self.days]
        z = (x - self.mu) / self.sd
        if aug:
            noise = torch.randn_like(z) * R.REG["noise"]
            noise[..., self.flag] = 0
            z = z + noise
            a = 1 + (torch.rand(len(i), 1, device=z.device) * 2 - 1) * R.REG["ndvi_scale"]
            b = torch.randn(len(i), 1, device=z.device) * R.REG["ndvi_offset"]
            z[..., self.ndvi] = z[..., self.ndvi] * a + b
        c = (torch.nan_to_num(x[..., self.cum]).cumsum(1) - self.cum_mu) / self.cum_sd
        return torch.nan_to_num(torch.cat([z, c], dim=-1)), self.S[i]


def build_model(ck: dict, init: str, dev) -> torch.nn.Module:
    m = ck["model"]
    model = R.ConvLSTM(m["n_dyn"], m["n_static"] + len(NEW), m["dropout"], attn=m["attn"], heads=m["heads"])
    if init == "pretrain":
        st = dict(ck["state"])
        w = st["lstm.lstm.weight_ih_l0"]
        st["lstm.lstm.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], len(NEW))], dim=1)
        model.load_state_dict(st)
    return model.to(dev)


def field_z(pz: np.ndarray, z: np.ndarray, g: np.ndarray) -> float:
    """Mean over groups (>= min_val_fields field-years; all if none) of the mean squared z error."""
    per = pd.Series((pz - z) ** 2).groupby(g).agg(["mean", "size"])
    keep = per["size"] >= TRAIN["min_val_fields"]
    return float(per.loc[keep, "mean"].mean() if keep.any() else per["mean"].mean())


def member(B: FieldBatcher, ck: dict, opts: dict, tr: np.ndarray, ztr: np.ndarray, va: np.ndarray, zva: np.ndarray,
           gva: np.ndarray, pred_idx: list[np.ndarray], seed: int, dev) -> tuple[list[np.ndarray], dict, list[dict]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(ck, opts["init"], dev)
    frozen = opts.get("train_only") == "last"
    if frozen:   # only the head's final linear layer learns (cyft_head)
        for prm in model.parameters():
            prm.requires_grad_(False)
        for prm in model.lstm.head[-1].parameters():
            prm.requires_grad_(True)
    opt = torch.optim.AdamW([prm for prm in model.parameters() if prm.requires_grad], lr=opts["lr"],
                            weight_decay=R.REG["wd"])
    scaler = torch.amp.GradScaler()
    tz = torch.from_numpy(ztr.astype(np.float32)).to(dev)

    def predict(idx: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            xd, xs = B(torch.from_numpy(idx).to(dev))
            return model(xd, xs).float().cpu().numpy()

    best, best_state, bad, best_ep, hist = np.inf, None, 0, 0, []
    for ep in range(TRAIN["max_epochs"]):
        model.train(not frozen)   # frozen: batch norm and dropout stay as pretrained
        order = rng.permutation(len(tr))
        losses = []
        for a in range(0, len(order), TRAIN["batch"]):
            j = order[a:a + TRAIN["batch"]]
            if len(j) < 2:   # batch norm needs >= 2 samples
                continue
            xd, xs = B(torch.from_numpy(tr[j]).to(dev), aug=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = ((model(xd, xs).float() - tz[torch.from_numpy(j).to(dev)]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        fz = field_z(predict(va), zva, gva)
        hist.append({"member": seed, "epoch": ep, "train_loss": float(np.mean(losses)), "val_field_z": fz})
        if fz < best - 1e-4:
            best, bad, best_ep = fz, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= TRAIN["patience"]:
                break
    model.load_state_dict(best_state)
    return [predict(i) for i in pred_idx], {"best_epoch": best_ep, "epochs_run": ep + 1, "best_val_field_z": best}, hist


def group_metrics(p: pd.DataFrame, col: str = "pred") -> dict:
    p = p.assign(pred=p[col])
    return {"all": compute_metrics(p)} | {f"{c}|{k}": compute_metrics(g) for (c, k), g in p.groupby(["country", "crop"])}


def run_fold(name: str, opts: dict, T: str, X: np.ndarray, t: pd.DataFrame, paths: dict, members: int, out: Path,
             dev) -> None:
    t0 = time.time()
    sp = load_split(paths["split_suite"], "world", f"cv{T}", "all")
    pos = pd.Series(np.arange(len(t)), index=t["field"])
    idx = {r: pos.reindex(sp[f"{r}_fields"]).dropna().astype(int).to_numpy() for r in ("train", "val", "test")}
    idx["train"] = idx["train"][t["weather"].to_numpy()[idx["train"]]]   # full weather only
    tr = t.iloc[idx["train"]]
    g = t["country"] + "|" + t["crop"]
    st = tr.groupby(g.iloc[idx["train"]])["yield_mean"].agg(["mean", "std"])
    mu, sd = g.map(st["mean"]).to_numpy(), g.map(st["std"]).to_numpy()
    z = (t["yield_mean"].to_numpy() - mu) / sd
    nd = X[idx["train"], FD.PAD:-FD.PAD, FD.FEATS.index("ndvi")]
    ndvi_ms = (float(np.nanmean(nd)), float(np.nanstd(nd)))
    preds = {r: [] for r in ("val", "test")}
    bests, hist = [], []
    for k in range(members):
        ck = torch.load(paths["work_dir"] / "cybench" / "pretrain" / PRETRAIN / f"fold{T}_m{k}.pt", weights_only=False)
        B = FieldBatcher(X, t, ck, ndvi_ms, dev)
        p, b, h = member(B, ck, opts, idx["train"], z[idx["train"]], idx["val"], z[idx["val"]],
                         g.to_numpy()[idx["val"]], [idx["val"], idx["test"]], 1000 * k + 42, dev)
        preds["val"].append(p[0])
        preds["test"].append(p[1])
        bests.append(b)
        hist += h
    out.mkdir(parents=True, exist_ok=True)
    metrics, mm = {}, {}
    for r in ("val", "test"):
        d = t.iloc[idx[r]][["field", "farm", "country", "crop", "year", "yield_mean"]].rename(
            columns={"yield_mean": "target"}).reset_index(drop=True)
        d["field_year"] = d["field"]
        d["year"] = d["year"].astype(str)
        for k, pz in enumerate(preds[r]):
            d[f"pred_m{k}"] = mu[idx[r]] + pz * sd[idx[r]]
        cols = [f"pred_m{k}" for k in range(members)]
        d["pred"], d["pred_std"] = d[cols].mean(axis=1), d[cols].std(axis=1, ddof=0)
        d.to_parquet(out / f"preds_{r}.parquet", index=False)
        metrics[r] = group_metrics(d)
        mm[r] = [group_metrics(d, c) for c in cols]
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "split": f"world/cv{T}/all", "config": name, "split_attrs": sp["attrs"], "model": "cybench_finetune",
        "init": opts["init"], "train_only": opts.get("train_only", "all"), "pretrain": PRETRAIN if opts["init"] == "pretrain" else None, "lr": opts["lr"],
        "train": TRAIN, "reg": R.REG, "ndvi_standardisation": ndvi_ms, "best_epoch": int(np.median([b["best_epoch"] for b in bests])),
        "members": bests, "epochs_run": int(np.sum([b["epochs_run"] for b in bests])),
        "n_fields": {r: int(len(idx[r])) for r in idx}, "metrics": metrics, "metrics_members": mm,
        "source": "scripts/cybench/17_finetune.py"}, indent=1, default=str))
    m = metrics["test"]["all"]
    print(f"  {name} cv{T}: test field R2 {m['field_r2']:.3f} (val {metrics['val']['all']['field_r2']:.3f}), "
          f"epochs {[b['best_epoch'] for b in bests]}, {time.time() - t0:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--folds", nargs="+", default=CV_YEARS["world"])
    ap.add_argument("--members", type=int, default=MEMBERS)
    ap.add_argument("--tag", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    paths = load_paths()
    work = paths["work_dir"]
    X = np.load(work / "cybench" / "field_daily" / "values.npy")
    t = pd.read_parquet(work / "cybench" / "field_daily" / "fields.parquet")
    t = t.merge(pd.read_parquet(work / "fields.parquet", columns=["field", "yield_mean"]), on="field", how="left")
    dev = torch.device("cuda")
    for name in args.runs:
        for T in map(str, args.folds):
            out = work / "lstm" / "runs" / f"{name}{args.tag}" / f"world__cv{T}__all"
            if (out / "metrics.json").exists() and not args.overwrite:
                print(f"skip {out} (exists)", flush=True)
                continue
            run_fold(f"{name}{args.tag}", RUNS[name], T, X, t, paths, args.members, out, dev)


if __name__ == "__main__":
    main()
