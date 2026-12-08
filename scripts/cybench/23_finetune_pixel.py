"""Pixel-level fine-tuning of the pretrained region model on our fields (plan .claude/plans/cybench.md, Part C; user,
2026-12-01: "why didn't we use the pixel labels for fine-tuning?" -> "yes run the pixel-level fine-tuning").
As 17_finetune.py (same network, checkpoints, static inputs, weather, augmentation, folds, members, outputs), but
trained on pixel yields with each pixel's own NDVI series instead of field means: the fair test of the transfer, since
the field-mean version also loses the within-field information the pixel LSTM cv_1d_aug_fz uses.

    python -I scripts/cybench/23_finetune_pixel.py --build-only        # pixel inputs -> <work_dir>/cybench/pixel_daily/
    python -I scripts/cybench/23_finetune_pixel.py                     # both runs, 6 folds x 5 members
    python -I scripts/cybench/23_finetune_pixel.py --runs cyftpx_pre --folds 2018 --members 1 --tag _smoke
    python -I scripts/cybench/23_finetune_pixel.py --fracs 0.1 0.25 0.5   # data-size curve (3 draws x 3 members each)
    python -I scripts/cybench/23_finetune_pixel.py --report                # -> docs/cybench_finetune_datasize.md
    python -I scripts/cybench/23_finetune_pixel.py --runs cyftpxb_pre cyftpxb_scratch   # + S2 bands (builds pixel_bands/)

Runs (RUNS):
    cyftpx_pre      init from the pretraining checkpoint (15_pretrain.py), all weights, lr 3e-4 (as cyft_pre)
    cyftpx_scratch  random init, lr 1e-3 (as cyft_scratch)
    cyftpxb_pre     cyftpx_pre + the pixel's 12 S2 bands, NDRE and NDMI as 14 extra daily channels (user, 2026-12-02:
                    "empty S2 inputs in the region model, available when fine-tuning"): zero inputs in the pretraining
                    would leave their weights untrained, so the checkpoint gets the channels with conv weights starting
                    at 0 (the network starts exactly as pretrained; as the new static columns of 17)
    cyftpxb_scratch the same 24-channel network from a random start, lr 1e-3
Pixels: a fixed random sample of up to PIXELS labelled pixels per field-year (all if fewer; seed SEED), the same for
training and prediction; field prediction = mean over the field-year's sampled pixels (the map mean of the sample).
Pixel NDVI: B08 / B04 of every kept scene of lstm/scenes (>= 5 % of the field clear) where the pixel itself is clear
(SCL 4 / 5), linearly interpolated per day as the regions (cb.ndvi_daily, constant outside), observed flag 1 on the
pixel's clear scene days; axis as 16_field_daily.py (window + PAD days each side). Weather / GDD channels: the
field-year's (16_field_daily.py). NDVI standardised with the mean / SD of the fold's training pixels, the rest with
the region cube's statistics (as 17).
Target: pixel yield z-scored per country x crop with the training pixels' mean / SD (as target.standardize_by of
cv_1d_aug_fz); loss = MSE over pixels; early stopping on field_z of the val year (field mean of the pixel
predictions vs the field mean target, in the same z units; groups with >= 5 val field-years). Training field-years
without full weather are left out (1 Swiss field-year of 2025).
Bands (cyftpxb_*): BANDS of the same sampled pixels, reflectance (DN / 10000) where the band is valid, NDRE (B08, B05) /
NDMI (B08, B11) clipped to [-1, 1], all as src/features.py, each linearly interpolated per day as the NDVI (interp_daily = cb.ndvi_daily per channel,
NaN without any observation -> 0 after standardising); standardised per channel with the mean / SD of up to
BAND_SAMPLE training pixels of the fold; augmentation noise as the other channels. Stored as
<work_dir>/cybench/pixel_bands/bands.npy (float16, pixels x days x 14, ~6.7 GB, kept on the GPU).
Data-size curve (plan Part C4 step 4; user, 2026-12-01: does the pretraining help with few fields?): --fracs keeps
only that share of the fold's training field-years, drawn per country x crop (at least MIN_GROUP per group, all if
fewer; seed = draw, fold, share, so pretrained and scratch get the same fields), DRAWS draws, SUB_MEMBERS members;
val / test unchanged. Each epoch repeats the kept pixels round(1 / share) times, so an epoch has about as many steps
as with all fields (same early-stopping cadence). Runs <run>_f<pct>_d<draw>; the 100 % point = the full runs.
Outputs as 17_finetune.py: <work_dir>/lstm/runs/<run><tag>/world__cv<T>__all/ (one row per field-year, target = map
mean yield_mean), so src/cv.py, 22_cv_report.py and the visualizer read them.
"""
from __future__ import annotations

import argparse
import importlib
import json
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
from src.cv import field_preds, fold_dirs, paired, scores  # noqa: E402
from src.splits import load_split  # noqa: E402
from src.splitting import CV_YEARS  # noqa: E402

R = importlib.import_module("05_region_baselines")
FD = importlib.import_module("16_field_daily")
FT = importlib.import_module("17_finetune")
B04, B08 = 3, 7

RUNS = {"cyftpx_pre": {"init": "pretrain", "lr": 3e-4}, "cyftpx_scratch": {"init": "scratch", "lr": 1e-3},
        "cyftpxb_pre": {"init": "pretrain", "lr": 3e-4, "bands": True},
        "cyftpxb_scratch": {"init": "scratch", "lr": 1e-3, "bands": True}}
TRAIN = {"batch": 1024, "max_epochs": 60, "patience": 10, "min_val_fields": 5, "eval_batch": 4096}
PIXELS, SEED = 200, 0
MEMBERS = 5
FRACS_DEFAULT, DRAWS, SUB_MEMBERS, MIN_GROUP = (0.1, 0.25, 0.5), 3, 3, 5
S2 = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]   # lstm/scenes band order
INDICES = {"ndre": ("B08", "B05"), "ndmi": ("B08", "B11")}   # as src/features.py (NDVI is already a channel)
BANDS = S2 + list(INDICES)
BAND_SAMPLE = 5000


# ---------------------------------------------------------------------------------------------------- inputs
def build(work: Path, out: Path) -> None:
    """Daily NDVI + observed flag of the sampled pixels on the 16_field_daily axis; pixel targets."""
    sd = work / "lstm" / "scenes"
    info = json.loads((sd / "info.json").read_text())
    values = np.memmap(sd / "values.u16", dtype=np.uint16, mode="r", shape=tuple(info["shape"]))
    fy = pd.read_parquet(sd / "fields.parquet").set_index("field")
    sc = {f: g.sort_values("k")["day"].to_numpy() for f, g in pd.read_parquet(sd / "scenes.parquet").groupby("field")}
    target = pd.read_parquet(work / "lstm" / "data" / "meta.parquet", columns=["target"])["target"].to_numpy(np.float32)
    t = pd.read_parquet(work / "cybench" / "field_daily" / "fields.parquet", columns=["field"])
    n_days, first = cb.N_DAYS + 2 * FD.PAD, cb.DAY_FIRST - FD.PAD
    rng = np.random.default_rng(SEED)
    rows, ndvi, obs = [], [], []
    for i, f in enumerate(t["field"]):
        r = fy.loc[f]
        a, b, n = int(r["start"]), int(r["stop"]), int(r["n_scenes"])
        p = np.sort(rng.choice(b - a, min(PIXELS, b - a), replace=False))
        nd = np.full((len(p), n_days), np.nan, np.float32)
        ob = np.zeros((len(p), n_days), np.uint8)
        if n:
            raw = np.asarray(values[int(r["offset"]):int(r["offset"]) + (b - a) * n]).reshape(b - a, n, 12)[p]
            red, nir = raw[..., B04].astype(np.float32), raw[..., B08].astype(np.float32)
            ok = (raw[..., B04] != info["missing_value"]) & (raw[..., B08] != info["missing_value"]) & (nir + red > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(ok, (nir - red) / (nir + red), np.nan)
            day = sc[f] - first
            for k in range(len(p)):
                nd[k], o = cb.ndvi_daily(day, v[k], n_days)
                ob[k] = o
        rows.append(pd.DataFrame({"fy": i, "pixel": a + p, "target": target[a + p]}))
        ndvi.append(nd.astype(np.float16))
        obs.append(ob)
        if (i + 1) % 250 == 0:
            print(f"{i + 1} field-years", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    px = pd.concat(rows, ignore_index=True)
    px.to_parquet(out / "pixels.parquet", index=False)
    np.save(out / "ndvi.npy", np.concatenate(ndvi))
    np.save(out / "obs.npy", np.concatenate(obs))
    (out / "info.json").write_text(json.dumps(
        {"pixels_per_field": PIXELS, "seed": SEED, "first_day": first, "pad": FD.PAD, "n_days": n_days,
         "field_order": "cybench/field_daily/fields.parquet", "source": "scripts/cybench/23_finetune_pixel.py"}, indent=1))
    print(f"{len(px)} pixels of {len(t)} field-years; without any clear scene: "
          f"{int((np.concatenate(obs).sum(1) == 0).sum())}", flush=True)


def interp_daily(day: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    """cb.ndvi_daily for many series at once: v (series, scenes, channels) with NaN = no observation -> (series, n,
    channels) linearly interpolated on days 0..n-1, constant outside the observations, NaN without any."""
    keep = (day >= 0) & (day < n)
    day, v = day[keep], v[:, keep]
    o = np.argsort(day, kind="stable")
    day, v = day[o], v[:, o]
    m = v.shape[1]
    out = np.full((v.shape[0], n, v.shape[2]), np.nan, np.float32)
    if m == 0:
        return out
    ok = np.isfinite(v)
    k = np.arange(m)[None, :, None]
    prev = np.maximum.accumulate(np.where(ok, k, -1), axis=1)                        # last valid scene <= j
    nxt = np.minimum.accumulate(np.where(ok, k, m)[:, ::-1], axis=1)[:, ::-1]        # first valid scene >= j
    j = np.searchsorted(day, np.arange(n), side="right") - 1                         # last scene on / before the day
    lo = np.where((j >= 0)[None, :, None], prev[:, np.clip(j, 0, m - 1)], -1)
    hi = np.where((j + 1 < m)[None, :, None], nxt[:, np.clip(j + 1, 0, m - 1)], m)
    vl = np.take_along_axis(v, np.clip(lo, 0, m - 1), axis=1)
    vh = np.take_along_axis(v, np.clip(hi, 0, m - 1), axis=1)
    dl, dh = day[np.clip(lo, 0, m - 1)], day[np.clip(hi, 0, m - 1)]
    has_l, has_h = lo >= 0, hi < m
    with np.errstate(divide="ignore", invalid="ignore"):
        w = (np.arange(n)[None, :, None] - dl) / (dh - dl)
        both = vl + w * (vh - vl)
    out = np.where(has_l & has_h, both, np.where(has_l, vl, np.where(has_h, vh, np.nan)))
    return out.astype(np.float32)


def build_bands(work: Path, src: Path, out: Path) -> None:
    """Daily S2 bands + NDRE / NDMI of the pixels sampled by build() (same order as pixels.parquet)."""
    sd = work / "lstm" / "scenes"
    info = json.loads((sd / "info.json").read_text())
    assert info["bands"] == S2
    values = np.memmap(sd / "values.u16", dtype=np.uint16, mode="r", shape=tuple(info["shape"]))
    fy = pd.read_parquet(sd / "fields.parquet").set_index("field")
    sc = {f: g.sort_values("k")["day"].to_numpy() for f, g in pd.read_parquet(sd / "scenes.parquet").groupby("field")}
    t = pd.read_parquet(work / "cybench" / "field_daily" / "fields.parquet", columns=["field"])
    px = pd.read_parquet(src / "pixels.parquet")
    pinfo = json.loads((src / "info.json").read_text())
    n_days, first = pinfo["n_days"], pinfo["first_day"]
    out.mkdir(parents=True, exist_ok=True)
    arr = np.lib.format.open_memmap(out / "bands.npy", mode="w+", dtype=np.float16, shape=(len(px), n_days, len(BANDS)))
    bounds = np.flatnonzero(np.r_[True, np.diff(px["fy"].to_numpy()) != 0, True])
    fys, pix = px["fy"].to_numpy(), px["pixel"].to_numpy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        f = t["field"].iat[fys[a]]
        r = fy.loc[f]
        s0, s1, n = int(r["start"]), int(r["stop"]), int(r["n_scenes"])
        if not n:
            arr[a:b] = np.nan
            continue
        raw = np.asarray(values[int(r["offset"]):int(r["offset"]) + (s1 - s0) * n]).reshape(s1 - s0, n, 12)[pix[a:b] - s0]
        x = np.where(raw != info["missing_value"], raw.astype(np.float32) / 10000, np.nan)   # DN / 10000 as src/scenes.py
        idx = []
        for i1, i2 in INDICES.values():
            u, w = x[..., S2.index(i1)], x[..., S2.index(i2)]
            with np.errstate(divide="ignore", invalid="ignore"):
                idx.append(np.where(u + w > 0, np.clip((u - w) / (u + w), -1, 1), np.nan))
        arr[a:b] = interp_daily(sc[f] - first, np.concatenate([x, np.stack(idx, -1)], -1), n_days).astype(np.float16)
        if fys[a] % 250 == 0:
            print(f"{fys[a]} field-years", flush=True)
    arr.flush()
    (out / "info.json").write_text(json.dumps(
        {"bands": BANDS, "pixels": "cybench/pixel_daily/pixels.parquet (same rows)", "first_day": first,
         "n_days": n_days, "source": "scripts/cybench/23_finetune_pixel.py"}, indent=1))
    print(f"bands of {len(px)} pixels -> {out / 'bands.npy'}", flush=True)


def build_model(ck: dict, init: str, dev, extra: int) -> torch.nn.Module:
    """FT.build_model with `extra` dynamic channels at the end; their conv weights start at 0 when pretrained."""
    if not extra:
        return FT.build_model(ck, init, dev)
    m = ck["model"]
    model = R.ConvLSTM(m["n_dyn"] + extra, m["n_static"] + len(FT.NEW), m["dropout"], attn=m["attn"], heads=m["heads"])
    if init == "pretrain":
        st = dict(ck["state"])
        w = st["lstm.lstm.weight_ih_l0"]
        st["lstm.lstm.weight_ih_l0"] = torch.cat([w, torch.zeros(w.shape[0], len(FT.NEW))], dim=1)
        w = st["conv.0.weight"]
        st["conv.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], extra, w.shape[2])], dim=1)
        model.load_state_dict(st)
    return model.to(dev)


class PixelBatcher(FT.FieldBatcher):
    """FieldBatcher over pixels: the field-year's weather and static inputs, the pixel's own NDVI and flag."""

    def __init__(self, X, t, ck, ndvi_ms, dev, pfy: np.ndarray, pndvi: np.ndarray, pobs: np.ndarray,
                 pbands: torch.Tensor | None = None, bands_ms: tuple[torch.Tensor, torch.Tensor] | None = None):
        super().__init__(X, t, ck, ndvi_ms, dev)
        self.fy = torch.from_numpy(pfy).to(dev)
        self.pn = torch.from_numpy(pndvi).to(dev)
        self.po = torch.from_numpy(pobs).to(dev)
        self.pb, self.bands_ms = pbands, bands_ms   # GPU (pixels, days, BANDS) and per-channel mean / SD, or None

    def __call__(self, i: torch.Tensor, aug: bool = False):
        f = self.fy[i]
        t = torch.full_like(i, FD.PAD)
        if aug:
            t = t + torch.randint(-R.REG["shift"], R.REG["shift"] + 1, t.shape, device=t.device)
        d = t[:, None] + self.days
        x = self.X[f[:, None], d].clone()
        x[..., self.ndvi] = self.pn[i[:, None], d].float()
        x[..., self.flag] = self.po[i[:, None], d].float()
        z = (x - self.mu) / self.sd
        if aug:
            noise = torch.randn_like(z) * R.REG["noise"]
            noise[..., self.flag] = 0
            z = z + noise
            a = 1 + (torch.rand(len(i), 1, device=z.device) * 2 - 1) * R.REG["ndvi_scale"]
            b = torch.randn(len(i), 1, device=z.device) * R.REG["ndvi_offset"]
            z[..., self.ndvi] = z[..., self.ndvi] * a + b
        c = (torch.nan_to_num(x[..., self.cum]).cumsum(1) - self.cum_mu) / self.cum_sd
        parts = [z, c]
        if self.pb is not None:
            zb = (self.pb[i[:, None], d].float() - self.bands_ms[0]) / self.bands_ms[1]
            if aug:
                zb = zb + torch.randn_like(zb) * R.REG["noise"]
            parts.append(zb)
        return torch.nan_to_num(torch.cat(parts, dim=-1)), self.S[f]


# ---------------------------------------------------------------------------------------------------- training
def member(B: PixelBatcher, ck: dict, opts: dict, tr: np.ndarray, ztr: np.ndarray, va: np.ndarray, va_fy: np.ndarray,
           zva: np.ndarray, gva: np.ndarray, pred_idx: list[np.ndarray], seed: int, dev, repeat: int = 1):
    """tr / va / pred_idx: pixel positions; va_fy: the val pixels' field-year; zva / gva per val field-year (sorted);
    repeat: each epoch passes over the training pixels this many times (data-size curve)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(ck, opts["init"], dev, len(BANDS) if B.pb is not None else 0)
    opt = torch.optim.AdamW(model.parameters(), lr=opts["lr"], weight_decay=R.REG["wd"])
    scaler = torch.amp.GradScaler()
    tz = torch.from_numpy(ztr.astype(np.float32)).to(dev)

    def predict(idx: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for a in range(0, len(idx), TRAIN["eval_batch"]):
                xd, xs = B(torch.from_numpy(idx[a:a + TRAIN["eval_batch"]]).to(dev))
                out.append(model(xd, xs).float().cpu().numpy())
        return np.concatenate(out)

    best, best_state, bad, best_ep, hist = np.inf, None, 0, 0, []
    for ep in range(TRAIN["max_epochs"]):
        model.train()
        order = np.concatenate([rng.permutation(len(tr)) for _ in range(repeat)])
        losses = []
        for a in range(0, len(order), TRAIN["batch"]):
            j = order[a:a + TRAIN["batch"]]
            if len(j) < 2:
                continue
            xd, xs = B(torch.from_numpy(tr[j]).to(dev), aug=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = ((model(xd, xs).float() - tz[torch.from_numpy(j).to(dev)]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        pf = pd.Series(predict(va)).groupby(va_fy).mean().to_numpy()
        fz = FT.field_z(pf, zva, gva)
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


def subsample(idx: np.ndarray, g: np.ndarray, frac: float, draw: int, T: str) -> np.ndarray:
    """Share frac of the field-year positions idx per group (>= MIN_GROUP, all if fewer); same for every init."""
    rng = np.random.default_rng([draw, int(T), round(100 * frac)])
    keep = []
    for k in np.unique(g[idx]):
        v = idx[g[idx] == k]
        keep.append(rng.choice(v, min(len(v), max(MIN_GROUP, round(frac * len(v)))), replace=False))
    return np.sort(np.concatenate(keep))


def run_fold(name: str, opts: dict, T: str, X: np.ndarray, t: pd.DataFrame, px: pd.DataFrame, pndvi: np.ndarray,
             pobs: np.ndarray, paths: dict, members: int, out: Path, dev, frac: float = 1.0, draw: int = 0,
             pbands: torch.Tensor | None = None) -> None:
    t0 = time.time()
    sp = load_split(paths["split_suite"], "world", f"cv{T}", "all")
    pos = pd.Series(np.arange(len(t)), index=t["field"])
    fidx = {r: np.sort(pos.reindex(sp[f"{r}_fields"]).dropna().astype(int).to_numpy()) for r in ("train", "val", "test")}
    fidx["train"] = fidx["train"][t["weather"].to_numpy()[fidx["train"]]]   # full weather only
    g = (t["country"] + "|" + t["crop"]).to_numpy()
    if frac < 1:
        fidx["train"] = subsample(fidx["train"], g, frac, draw, T)
    repeat = max(1, round(1 / frac))
    pfy = px["fy"].to_numpy()
    pidx = {r: np.flatnonzero(np.isin(pfy, v)) for r, v in fidx.items()}
    st = px.iloc[pidx["train"]].groupby(g[pfy[pidx["train"]]])["target"].agg(["mean", "std"])
    mu = pd.Series(g).map(st["mean"]).to_numpy()   # per field-year (pixel statistics of its group)
    sd = pd.Series(g).map(st["std"]).to_numpy()
    zpx = (px["target"].to_numpy() - mu[pfy]) / sd[pfy]
    zf = (t["yield_mean"].to_numpy() - mu) / sd
    nd = pndvi[pidx["train"]][:, FD.PAD:-FD.PAD].astype(np.float32)
    ndvi_ms = (float(np.nanmean(nd)), float(np.nanstd(nd)))
    del nd
    bands_ms = None
    if opts.get("bands"):
        sel = np.random.default_rng(int(T)).choice(pidx["train"], min(BAND_SAMPLE, len(pidx["train"])), replace=False)
        xb = pbands[torch.from_numpy(np.sort(sel)).to(dev)][:, FD.PAD:-FD.PAD].float()
        bm = torch.nanmean(xb, dim=(0, 1))
        bands_ms = (bm, torch.sqrt(torch.nanmean((xb - bm) ** 2, dim=(0, 1))))
        del xb
        torch.cuda.empty_cache()
    preds = {r: [] for r in ("val", "test")}
    bests, hist = [], []
    for k in range(members):
        ck = torch.load(paths["work_dir"] / "cybench" / "pretrain" / FT.PRETRAIN / f"fold{T}_m{k}.pt", weights_only=False)
        B = PixelBatcher(X, t, ck, ndvi_ms, dev, pfy, pndvi, pobs, pbands if opts.get("bands") else None, bands_ms)
        p, b, h = member(B, ck, opts, pidx["train"], zpx[pidx["train"]], pidx["val"], pfy[pidx["val"]],
                         zf[fidx["val"]], g[fidx["val"]], [pidx["val"], pidx["test"]], 1000 * k + 42, dev, repeat)
        for r, pp in zip(("val", "test"), p):
            preds[r].append(pd.Series(pp).groupby(pfy[pidx[r]]).mean().reindex(fidx[r]).to_numpy())
        bests.append(b)
        hist += h
        del B
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    metrics, mm = {}, {}
    n_px = px.groupby("fy").size()
    for r in ("val", "test"):
        d = t.iloc[fidx[r]][["field", "farm", "country", "crop", "year", "yield_mean"]].rename(
            columns={"yield_mean": "target"}).reset_index(drop=True)
        d["field_year"] = d["field"]
        d["year"] = d["year"].astype(str)
        d["n_pixels_sampled"] = n_px.reindex(fidx[r]).to_numpy()
        for k, pz in enumerate(preds[r]):
            d[f"pred_m{k}"] = mu[fidx[r]] + pz * sd[fidx[r]]
        cols = [f"pred_m{k}" for k in range(members)]
        d["pred"], d["pred_std"] = d[cols].mean(axis=1), d[cols].std(axis=1, ddof=0)
        d.to_parquet(out / f"preds_{r}.parquet", index=False)
        metrics[r] = FT.group_metrics(d)
        mm[r] = [FT.group_metrics(d, c) for c in cols]
    pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "split": f"world/cv{T}/all", "config": name, "split_attrs": sp["attrs"], "model": "cybench_finetune_pixel",
        "init": opts["init"], "pretrain": FT.PRETRAIN if opts["init"] == "pretrain" else None, "lr": opts["lr"],
        "train": TRAIN, "reg": R.REG, "pixels_per_field": PIXELS, "train_share": frac, "draw": draw,
        "epoch_repeat": repeat, "ndvi_standardisation": ndvi_ms, "bands": BANDS if opts.get("bands") else None,
        "bands_standardisation": None if bands_ms is None else [v.tolist() for v in bands_ms],
        "best_epoch": int(np.median([b["best_epoch"] for b in bests])), "members": bests,
        "epochs_run": int(np.sum([b["epochs_run"] for b in bests])),
        "n_fields": {r: int(len(fidx[r])) for r in fidx}, "n_pixels": {r: int(len(pidx[r])) for r in pidx},
        "metrics": metrics, "metrics_members": mm, "source": "scripts/cybench/23_finetune_pixel.py"},
        indent=1, default=str))
    m = metrics["test"]["all"]
    print(f"  {name} cv{T}: test field R2 {m['field_r2']:.3f} (val {metrics['val']['all']['field_r2']:.3f}), "
          f"epochs {[b['best_epoch'] for b in bests]}, {time.time() - t0:.0f} s", flush=True)


def report(work: Path, fracs: list[float], out_md: Path) -> None:
    """Data-size curve: test scores of pretrained vs scratch per share and draw (CH left out, as the CV docs)."""
    runs = work / "lstm" / "runs"

    def load(run: str):
        dirs = fold_dirs(runs / run)
        if len(dirs) < len(CV_YEARS["world"]):
            return None, None
        f = field_preds(dirs, "test", ("Switzerland",))
        n = [json.loads((d / "metrics.json").read_text())["n_fields"]["train"] for d in dirs.values()]
        return f, int(np.median(n))

    L = ["# Fine-tuning with fewer fields: pretrained vs scratch", "",
         f"Generated {date.today()} by `scripts/cybench/23_finetune_pixel.py --report` (plan `.claude/plans/cybench.md`, "
         "Part C4 step 4; user, 2026-12-01). Pixel-level fine-tuning (`cyftpx_pre`: CY-Bench region model pretrained "
         "per fold, all weights; `cyftpx_scratch`: same network, random start) on a share of each fold's training "
         f"field-years, drawn per country × crop (≥ {MIN_GROUP} per group); the same fields for both; {DRAWS} draws "
         f"per share, {SUB_MEMBERS} members each (100 %: the full runs, 5 members, one draw = all fields). Val / test "
         "unchanged. **Test only**, Switzerland left out, cells ≥ 10 fields; median group R² / cell R² over the 9 "
         "groups / 44 cells; *paired* = median over groups (cells) of pretrained − scratch, with the number where "
         "pretrained is better. Reference: the pixel LSTM `cv_1d_aug_fz` on all S2 bands, all fields.", "",
         "Caveats: 6 test years, 9 groups; each share's draws differ in which fields are kept, so the spread over "
         "draws shows how much the result depends on the sample; one seed set per run.", "",
         "| share | draw | training field-years (median fold) | pretrained group R² | scratch group R² | paired group R² "
         "| pretrained cell R² | scratch cell R² | paired cell R² |", "|---|---|---|---|---|---|---|---|---|"]
    for frac in sorted(fracs) + [1.0]:
        draws = [None] if frac == 1 else range(DRAWS)
        dg, dc = [], []
        for d in draws:
            sfx = "" if d is None else f"_f{round(100 * frac)}_d{d}"
            (fp, n), (fs, _) = load(f"cyftpx_pre{sfx}"), load(f"cyftpx_scratch{sfx}")
            if fp is None or fs is None:
                continue
            (gp, cp), (gs, cs) = scores(fp), scores(fs)
            pg, bg, ng = paired(gp, gs, "r2", ["country", "crop"])
            pc, bc, nc = paired(cp, cs, "r2", ["country", "crop", "year"])
            dg.append(pg)
            dc.append(pc)
            L.append(f"| {frac:.0%} | {'all' if d is None else d} | {n} | {gp['r2'].median():+.2f} | "
                     f"{gs['r2'].median():+.2f} | {pg:+.2f} ({bg} / {ng}) | {cp['r2'].median():+.2f} | "
                     f"{cs['r2'].median():+.2f} | {pc:+.2f} ({bc} / {nc}) |")
        if len(dg) > 1:
            L.append(f"| {frac:.0%} | median of draws | – | – | – | {np.median(dg):+.2f} | – | – | {np.median(dc):+.2f} |")
    ref, _ = load("cv_1d_aug_fz")
    if ref is not None:
        g, c = scores(ref)
        L += ["", f"Reference `cv_1d_aug_fz` (all fields): group R² {g['r2'].median():+.2f}, cell R² "
              f"{c['r2'].median():+.2f}.", ""]
    out_md.write_text("\n".join(L) + "\n")
    print(f"wrote {out_md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=list(RUNS))
    ap.add_argument("--folds", nargs="+", default=CV_YEARS["world"])
    ap.add_argument("--members", type=int, default=None, help="default MEMBERS, SUB_MEMBERS with --fracs")
    ap.add_argument("--fracs", nargs="+", type=float, default=None, help="data-size curve: shares of the training fields")
    ap.add_argument("--draws", nargs="+", type=int, default=list(range(DRAWS)))
    ap.add_argument("--tag", default="")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--report", action="store_true", help="write docs/cybench_finetune_datasize.md only")
    args = ap.parse_args()
    paths = load_paths()
    work = paths["work_dir"]
    if args.report:
        report(work, list(FRACS_DEFAULT), REPO_ROOT / "docs" / "cybench_finetune_datasize.md")
        return
    pd_dir = work / "cybench" / "pixel_daily"
    if args.build_only or not (pd_dir / "info.json").exists():
        build(work, pd_dir)
        if args.build_only:
            return
    X = np.load(work / "cybench" / "field_daily" / "values.npy")
    t = pd.read_parquet(work / "cybench" / "field_daily" / "fields.parquet")
    t = t.merge(pd.read_parquet(work / "fields.parquet", columns=["field", "yield_mean"]), on="field", how="left")
    px = pd.read_parquet(pd_dir / "pixels.parquet")
    pndvi, pobs = np.load(pd_dir / "ndvi.npy"), np.load(pd_dir / "obs.npy")
    dev = torch.device("cuda")
    pbands = None
    if any(RUNS[r].get("bands") for r in args.runs):
        pb_dir = work / "cybench" / "pixel_bands"
        if not (pb_dir / "info.json").exists():
            build_bands(work, pd_dir, pb_dir)
        pbands = torch.from_numpy(np.load(pb_dir / "bands.npy")).to(dev)
    plan = [(1.0, 0, "")] if args.fracs is None else \
        [(f, d, f"_f{round(100 * f)}_d{d}") for f in args.fracs for d in args.draws]
    members = args.members or (MEMBERS if args.fracs is None else SUB_MEMBERS)
    for frac, draw, sfx in plan:
        for name in args.runs:
            for T in map(str, args.folds):
                run = f"{name}{sfx}{args.tag}"
                out = work / "lstm" / "runs" / run / f"world__cv{T}__all"
                if (out / "metrics.json").exists() and not args.overwrite:
                    print(f"skip {out} (exists)", flush=True)
                    continue
                run_fold(run, RUNS[name], T, X, t, px, pndvi, pobs, paths, members, out, dev, frac, draw, pbands)
        if args.fracs is not None and not args.tag:
            report(work, list(FRACS_DEFAULT), REPO_ROOT / "docs" / "cybench_finetune_datasize.md")


if __name__ == "__main__":
    main()
