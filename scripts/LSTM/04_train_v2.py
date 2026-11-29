"""Train LSTM v2 (see lstm_v2.py) once per split, optionally as a Deep Ensemble, and evaluate on test.

Outputs in <work_dir>/lstm/runs/<config name>/<scope>__<method>__<crop>/ as for 02_train.py:
    preds_test.parquet, preds_val.parquet   pred = ensemble mean (t/ha), pred_std, pred_m<i> per member
    history.csv                             per member and epoch: train loss, val MSE, field-balanced val MSE
    metrics.json                            "metrics": ensemble; "metrics_members": every member;
                                            "metrics_member_mean": mean over members (single-model level)
    model_m<i>.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from convlstm import ConvLSTMModel  # noqa: E402
from lstm_v2 import (FeatureSpec, LSTMv2, PatchLSTM, TargetScaler, augment_batch,  # noqa: E402
                     field_balanced_mse, field_z_mse, gather_patches, sample_per_field)
from src.config import REPO_ROOT, load_paths, load_yaml  # noqa: E402
from src.features import INDICES, S2_BANDS  # noqa: E402
from src.loader import edge_distance, fit_scaler, load  # noqa: E402
from src.metrics import compute_metrics  # noqa: E402
from src.scenes import SceneSet, augment_scenes, fit_scene_stats, load_scene_set  # noqa: E402
from src.splits import load_split  # noqa: E402

ROLE_NAMES = {0: "train", 1: "val", 2: "test"}
METRIC_KEYS = ("field_r2", "field_rmse", "pixel_r2", "pixel_rmse")


def all_split_names(store: Path) -> list[str]:
    import zarr
    root = zarr.open_group(store, mode="r")
    return [f"{s}/{m}/{c}" for s in sorted(root.group_keys()) for m in sorted(root[s].group_keys())
            if not m.startswith("cv") for c in sorted(root[s][m].group_keys())]   # cv folds only when named


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def batch(inputs, b: torch.Tensor, device):
    """Model inputs for the rows b of one set. inputs = (Xd, Xs, nbr[, dfi, D]); nbr is None for pixel models, else
    the set's local neighbour table, and the dynamic input becomes the patch (B, k*k, T, F + 1). With the daily
    per-field series (model.daily_features), dfi = row -> field-year row of D (n_fy, days, F_daily), and a third
    input xf (B, days, F_daily) is returned."""
    Xd, Xs, nbr, *daily = inputs
    b = b.to(Xd.device)
    if isinstance(Xd, SceneSet):   # scene sequences (inputs.scenes), padded per batch
        xd = Xd.gather(b, None if nbr is None else nbr[b.to(nbr.device)])
    else:
        xd = Xd[b] if nbr is None else gather_patches(Xd, nbr[b])
    out = (xd.to(device, non_blocking=True).float(), Xs[b].to(device, non_blocking=True).float())
    if daily:
        dfi, D = daily
        out += (D[dfi[b.to(dfi.device)].to(D.device)].to(device, non_blocking=True).float(),)
    return out


@torch.no_grad()
def predict(model, inputs, batch_size, device) -> np.ndarray:
    model.eval()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    n = len(inputs[0])
    out = [model(*batch(inputs, torch.arange(i, min(i + batch_size, n)), device)).cpu()
           for i in range(0, n, batch_size)]
    return torch.cat(out).numpy()


def build_model(cfg: dict, n_dyn: int, n_static: int, dyn_names: list[str] | None = None) -> torch.nn.Module:
    mc = cfg["model"]
    late = mc.get("late_features") or []          # convlstm only: dynamic inputs fused late (per-field series)
    daily = mc.get("daily_features") or []        # convlstm / lstm: daily per-field series, own GRU branch, fused late
    if late and mc.get("type") != "convlstm":
        raise ValueError("model.late_features needs model.type: convlstm")
    if daily and mc.get("type", "lstm") not in ("convlstm", "lstm"):
        raise ValueError("model.daily_features needs model.type: convlstm or lstm")
    if mc.get("type", "lstm") == "patch":
        return PatchLSTM(n_dyn, n_static, mc["patch_size"], mc["conv_channels"], mc["hidden_size"],
                         mc["num_layers"], mc["head_size"], mc.get("dropout", 0.0))
    if mc.get("type", "lstm") == "convlstm":
        missing = [n for n in late if n not in (dyn_names or [])]
        if missing:
            raise KeyError(f"model.late_features {missing} are not dynamic inputs; inputs: {dyn_names}")
        return ConvLSTMModel(n_dyn, n_static, mc["patch_size"], mc["hidden_channels"], mc["num_layers"],
                             mc["kernel_size"], mc["head_size"], mc.get("dropout", 0.0),
                             [dyn_names.index(n) for n in late], mc.get("late_hidden", 16),
                             mc.get("late_dropout", 0.0), len(daily))
    return LSTMv2(n_dyn + n_static, mc["hidden_size"], mc["num_layers"], mc["head_size"], mc.get("dropout", 0.0),
                  len(daily), mc.get("late_hidden", 16), mc.get("late_dropout", 0.0))


def local_neighbours(nbr_all: np.ndarray, idx: np.ndarray, n_total: int) -> torch.Tensor:
    """Neighbour table of one set with row indices into that set (-1 = missing). Neighbours never leave a
    field-year, so every existing neighbour of a pixel in the set is in the set too."""
    loc = np.full(n_total, -1, dtype=np.int32)
    loc[idx] = np.arange(len(idx), dtype=np.int32)
    nb = np.asarray(nbr_all[idx])
    out = np.where(nb >= 0, loc[np.maximum(nb, 0)], -1).astype(np.int32)
    assert ((out >= 0) == (nb >= 0)).all(), "a neighbour lies outside its pixel's set"
    return torch.from_numpy(out).long()


def group_metrics(preds: pd.DataFrame, col: str = "pred") -> dict:
    p = preds.assign(pred=preds[col])
    out = {"all": compute_metrics(p)}
    for (country, crop), g in p.groupby(["country", "crop"], observed=True):
        out[f"{country}|{crop}"] = compute_metrics(g)
    return out


def train_member(member, X, y_z, y_true, codes, scal, cfg, device, run, spec=None, loss_pos=None, groups=None):
    """Train one model with early stopping on train.select_on. Returns model, history and best epoch.
      field_mse (default): field-balanced val pixel MSE in t/ha2
      field_z: field-mean val error in units of the country x crop training SD, groups weighted equally
               (field_z_mse; ranks like the field R2 per group). Needs groups (per-pixel group codes).
    loss_pos: training positions that enter the loss (default all); the others stay as patch inputs.
    train.field_loss {weight: w, pixels: k}: the epoch's pixels are grouped into chunks of k pixels of the same field
    (field_chunks), and the loss gets + w * mean over the chunks in the batch of (mean error of the chunk)^2, i.e. the
    error the pixels of a field share (field level) counts again; errors that cancel within a field do not."""
    tc, mc = cfg["train"], cfg["model"]
    select_on = tc.get("select_on", "field_mse")
    assert select_on in ("field_mse", "field_z"), f"unknown train.select_on {select_on}"
    assert groups is not None or select_on == "field_mse", "select_on field_z needs groups"
    seed = cfg["seed"] + 1000 * member
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(cfg, X[0][0].shape[-1], X[0][1].shape[-1], getattr(spec, "dyn_names", None)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    loss_fn = torch.nn.MSELoss()
    y_tr = torch.from_numpy(y_z)
    fl = tc.get("field_loss") or {}
    assert not (fl and tc.get("bucket_by_length")), "train.field_loss does not work with bucket_by_length"
    aug = tc.get("augment") or {}
    if aug:
        n_feat = X[0][0].shape[-1]
        gen = torch.Generator(device=device).manual_seed(seed)

    history, best, bad = [], {"score": np.inf, "epoch": -1, "state": None}, 0
    for epoch in range(tc["max_epochs"]):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        if loss_pos is None:
            pos = torch.from_numpy(sample_per_field(codes[0], tc.get("pixels_per_field"), rng))
        else:
            pos = torch.from_numpy(loss_pos[sample_per_field(codes[0][loss_pos], tc.get("pixels_per_field"), rng)])
        if tc.get("bucket_by_length") and isinstance(X[0][0], SceneSet):
            pos = bucket_by_length(pos, X[0][0].n.cpu(), tc["batch_size"], rng)
        if fl:
            pos, cid = field_chunks(pos, codes[0], fl.get("pixels", 8), rng)
        for i in range(0, len(pos), tc["batch_size"]):
            b = pos[i:i + tc["batch_size"]]
            if len(b) < 2:  # BatchNorm needs more than one sample
                continue
            xd, xs, *xf = batch(X[0], b, device)
            if aug and isinstance(X[0][0], SceneSet):
                xd = augment_scenes(xd, aug, gen, spec.scene_stats)
            elif aug:
                xd = augment_batch(xd, aug, gen, spec.obs_index, spec.jitter_cols, n_feat, spec.fill,
                                   getattr(spec, "drop_cols", None))
            yb = y_tr[b].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(xd, xs, *xf)
            loss = loss_fn(out, yb)
            if fl:   # field level: mean error per chunk (pixels of one field) of this batch, squared
                _, inv = torch.unique(cid[i:i + tc["batch_size"]].to(device), return_inverse=True)
                k = int(inv.max()) + 1
                s = torch.zeros(k, device=device).index_add_(0, inv, out - yb)
                c = torch.zeros(k, device=device).index_add_(0, inv, torch.ones_like(yb))
                loss = loss + fl.get("weight", 1.0) * ((s / c) ** 2).mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
            n += len(b)
        pred = predict(model, X[1], tc["eval_batch_size"], device) * scal[1][1] + scal[1][0]
        err2 = (pred - y_true[1]) ** 2
        rec = {"member": member, "epoch": epoch, "train_loss": total / n, "val_mse": float(err2.mean()),
               "val_field_mse": field_balanced_mse(err2, codes[1])}
        if groups is not None:
            rec["val_field_z"] = field_z_mse(pred - y_true[1], scal[1][1], codes[1], groups[1],
                                             tc.get("select_min_fields", 5))
        rec["epoch_time_s"] = time.time() - t0
        history.append(rec)
        if run:
            run.log({f"m{member}/{k}": v for k, v in rec.items() if k != "member"})
        score = rec[f"val_{select_on}"]
        improved = score < best["score"]
        fz = f"val_field_z {rec['val_field_z']:.4f} " if "val_field_z" in rec else ""
        print(f"  m{member} epoch {epoch:2d} train_loss {rec['train_loss']:.4f} val_mse {rec['val_mse']:.4f} "
              f"val_field_mse {rec['val_field_mse']:.4f} {fz}({rec['epoch_time_s']:.0f} s){' *' if improved else ''}",
              flush=True)
        if improved:
            best, bad = {"score": score, "epoch": epoch, "val_field_mse": rec["val_field_mse"],
                         "state": copy.deepcopy(model.state_dict())}, 0
        else:
            bad += 1
            if bad >= tc["patience"]:
                break
    model.load_state_dict(best["state"])
    return model, history, best


def field_chunks(pos: torch.Tensor, field_codes: np.ndarray, k: int, rng) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder the epoch's (shuffled) sample positions into chunks of k pixels of the same field, in random chunk
    order; returns the positions and a chunk id per position (train.field_loss). A field's last chunk can be smaller."""
    p = pos.numpy()
    f = field_codes[p]
    order = np.argsort(f, kind="stable")              # by field, random within field (pos is shuffled)
    fs = f[order]
    start = np.r_[0, np.flatnonzero(fs[1:] != fs[:-1]) + 1]
    rank = np.arange(len(fs)) - np.repeat(start, np.diff(np.r_[start, len(fs)]))
    chunk = np.repeat(np.cumsum(np.r_[0, (np.diff(np.r_[start, len(fs)]) + k - 1) // k][:-1]),
                      np.diff(np.r_[start, len(fs)])) + rank // k      # global chunk id
    perm = rng.permutation(chunk.max() + 1)
    o2 = np.argsort(perm[chunk], kind="stable")
    return torch.from_numpy(p[order][o2]), torch.from_numpy(chunk[o2])


def bucket_by_length(pos: torch.Tensor, n: torch.Tensor, batch_size: int, rng, chunk: int = 50) -> torch.Tensor:
    """Reorder the epoch's sample positions so that a batch holds sequences of similar length (less padding):
    within chunks of `chunk` batches the positions are sorted by length, then the batches are shuffled."""
    size = chunk * batch_size
    parts = [pos[i:i + size][torch.argsort(n[pos[i:i + size]], stable=True)] for i in range(0, len(pos), size)]
    batches = [b for p in parts for b in torch.split(p, batch_size)]
    return torch.cat([batches[i] for i in rng.permutation(len(batches))])


class LoaderSpec:
    """What train_member / save_results need from FeatureSpec, for inputs from src/loader.py."""

    def __init__(self, d, scaler, inputs: dict):
        self.dyn_names, self.static_names = d.dyn_names, d.static_names
        self.obs_index = d.dyn_names.index("observed") if "observed" in d.dyn_names else None
        self.jitter_cols = [i for i, n in enumerate(d.dyn_names) if n in S2_BANDS or n in INDICES]
        # step dropout imitates a missing scene: only S2-derived channels, not per-field weather / ERA5-Land
        self.drop_cols = [i for i, n in enumerate(d.dyn_names) if n in S2_BANDS or n in INDICES
                          or n in ("lai", "observed")]
        self.fill = 0.0
        self.units, self.scaler, self.inputs = d.units, scaler, inputs

    daily = None         # set by add_daily: names, mean, std of the daily per-field series
    scene_stats = None   # set by scene_inputs: names, mean, std of the scene-sequence features

    def state(self) -> dict:
        sc = self.scaler
        return {"loader": self.inputs, "dyn_names": self.dyn_names, "static_names": self.static_names,
                "units": self.units, "dyn_mean": sc.dyn_mean.tolist(), "dyn_std": sc.dyn_std.tolist(),
                "static_mean": sc.static_mean.tolist(), "static_std": sc.static_std.tolist(),
                **({"daily": self.daily} if self.daily else {}),
                **({"scenes": self.scene_stats} if self.scene_stats else {})}


def add_daily(X: dict, idx: dict, meta: pd.DataFrame, names: list[str], spec) -> dict:
    """Append (dfi, D) to every X[r]: D (n_fy, days, F) float32 = the daily per-field ERA5-Land series of
    <work>/lstm/daily/era5land.npy (scripts/LSTM/16_build_era5land_grid.py --grids daily; days 210-719), z-scored
    with the mean / std over the training field-years, NaN -> 0; dfi (n,) = row of D of each pixel."""
    d = load_paths()["work_dir"] / "lstm" / "daily"
    dj = json.loads((d / "era5land.json").read_text())
    missing = [n for n in names if n not in dj["features"]]
    if missing:
        raise KeyError(f"model.daily_features {missing} not in {dj['features']}")
    D = np.load(d / "era5land.npy")[..., [dj["features"].index(n) for n in names]]
    pos = pd.Series(np.arange(len(dj["fields"])), index=dj["fields"])
    field = meta["field"].astype(str).to_numpy()
    dfi = {r: pos.reindex(field[idx[r]]).to_numpy() for r in X}
    if any(pd.isna(v).any() for v in dfi.values()):
        raise ValueError("pixels whose field-year has no daily series")
    tr = np.unique(dfi[0]).astype(np.int64)
    mean, std = np.nanmean(D[tr], axis=(0, 1)), np.nanstd(D[tr], axis=(0, 1))
    std[~(std > 1e-12)] = 1.0
    D = torch.from_numpy(np.nan_to_num((D - mean) / std, nan=0.0).astype(np.float32))
    spec.daily = {"names": list(names), "mean": mean.tolist(), "std": std.tolist(), "days": [dj["start_day"],
                  dj["start_day"] + dj["n_times"]]}
    print(f"  daily features {names}: {D.shape[1]} days, {len(tr)} training field-years", flush=True)
    return {r: (*X[r], torch.from_numpy(dfi[r].astype(np.int64)), D) for r in X}


TIME_OPTIONS = ("align", "season", "cutoff")                       # applied to train, val and test
FILTER_OPTIONS = ("edge_buffer_m", "min_observed", "countries", "crops", "years",
                  "max_large_patch_share", "drop_quality")   # inputs.train_filters only


def loader_inputs(split_name: str, inputs: dict, patch: int | None):
    """X[r] = (Xd float16 (n, T, F), Xs float16 (n, S), nbr or None) and the pixel rows of every set, from
    src/loader.py, z-scored with training statistics in float32, NaN -> 0 (`observed` marks real steps).
    Config: inputs.features (list of specs), inputs.grid, optional inputs.align / season / cutoff (all sets) and
    inputs.train_filters (training pixels only, so val / test stay comparable between runs)."""
    common = {"features": inputs["features"], "grid": inputs["grid"],
              **{k: inputs[k] for k in TIME_OPTIONS if k in inputs}}
    filters = dict(inputs.get("train_filters") or {})
    unknown = set(filters) - set(FILTER_OPTIONS)
    if unknown:
        raise KeyError(f"unknown train_filters {sorted(unknown)}; known: {FILTER_OPTIONS}")
    if "season" in common:
        common["season"] = tuple(common["season"])
    if "max_large_patch_share" in filters:
        # drop training field-years whose delivered footprint has more than this share in missing patches of
        # >= 0.25 ha (<work>/lstm/field_footprint.parquet from scripts/LSTM/23_patchy_fields.py; Switzerland is
        # not in it and is never dropped)
        fp = pd.read_parquet(load_paths()["work_dir"] / "lstm" / "field_footprint.parquet")
        filters["exclude_fields"] = list(fp.index[fp["large_share"] > filters.pop("max_large_patch_share")])
        print(f"  train_filters: {len(filters['exclude_fields'])} field-years with large missing patches excluded "
              "from training", flush=True)
    if "drop_quality" in filters:
        # drop training field-years whose yield map has one of these expert grades (raw metadata yieldmap_quality:
        # Good / Average / Bad, <work>/lstm/field_audit.parquet from scripts/LSTM/24_data_audit.py; Switzerland is
        # not in it and is never dropped)
        drop = set(filters.pop("drop_quality"))
        au = pd.read_parquet(load_paths()["work_dir"] / "lstm" / "field_audit.parquet", columns=["yieldmap_quality"])
        bad = list(au.index[au["yieldmap_quality"].isin(drop)])
        print(f"  train_filters: {len(bad)} field-years graded {sorted(drop)} excluded from training", flush=True)
        filters["exclude_fields"] = sorted(set(filters.get("exclude_fields", [])) | set(bad))
    sc = fit_scaler(split=split_name, role="train", **common, **filters)
    X, rows, d0 = {}, {}, None
    for r in (0, 1, 2):
        d = load(split_name, ROLE_NAMES[r], **common, **(filters if r == 0 else {}), patch=patch, scaler=sc)
        nbr = None if d.nbr is None else torch.from_numpy(d.nbr)
        X[r] = (torch.from_numpy(d.dyn), torch.from_numpy(d.static.astype(np.float16)), nbr)
        rows[r] = d.rows
        d0 = d if r == 0 else d0
    return LoaderSpec(d0, sc, inputs), X, rows


def scene_inputs(split_name: str, inputs: dict, patch: int | None):
    """inputs.scenes: the dynamic input is the sequence of all usable S2 scenes (src/scenes.py) instead of the
    loader's windowed features; the loader still provides the static features (inputs.features minus the
    dynamic ones: crop, country, ...) and the neighbour tables. X[r] = (SceneSet, Xs, nbr)."""
    static_only = [f for f in inputs["features"] if f.split(":")[0] not in
                   ("s2", "indices", "observed", "lai", "weather", "era5land")]
    spec, X, rows = loader_inputs(split_name, {**inputs, "features": static_only, "grid": inputs.get("grid", "30d")},
                                  patch)
    if inputs.get("train_filters"):
        raise ValueError("inputs.train_filters are not supported with inputs.scenes")
    stats = fit_scene_stats(rows[0])
    X = {r: (load_scene_set(rows[r], stats), X[r][1], X[r][2]) for r in X}
    spec.dyn_names, spec.scene_stats = list(stats["names"]), stats
    return spec, X, rows


def prepare_split(split_name, cfg, data) -> dict:
    """Set membership, normalised inputs X[r] = (Xd, Xs), target scaling and field codes of one split
    (r = 0 train, 1 val, 2 test). Shared with 07_train_field_image.py."""
    dyn, stat, meta, info = data
    scope, method, crop = split_name.split("/")
    s = load_split(load_paths()["split_suite"], scope, method, crop)
    role_of = {f: r for r, key in ((0, "train_fields"), (1, "val_fields"), (2, "test_fields")) for f in s[key]}
    role = meta["field"].map(role_of).to_numpy()
    idx = {r: np.flatnonzero(role == r) for r in (0, 1, 2)}
    if len(role_of) != meta.loc[~pd.isna(role), "field"].nunique():
        raise ValueError(f"{split_name}: some split fields have no pixels")
    print(f"\n=== {split_name}: train {len(idx[0]):,} / val {len(idx[1]):,} / test {len(idx[2]):,} pixels",
          flush=True)

    t0 = time.time()
    if "features" in cfg["inputs"]:
        mc = cfg["model"]
        patch = mc["patch_size"] if mc.get("type", "lstm") in ("patch", "convlstm") else None
        if cfg["inputs"].get("scenes"):
            spec, X, idx = scene_inputs(split_name, cfg["inputs"], patch)
        else:
            spec, X, idx = loader_inputs(split_name, cfg["inputs"], patch)   # train rows may be filtered
        if len(idx[0]) != len(np.flatnonzero(role == 0)):
            print(f"  train_filters: {len(idx[0]):,} of {int((role == 0).sum()):,} training pixels kept", flush=True)
    else:  # legacy configs: inputs.dynamic / static / indices / mask_channel / categorical on cfg["data_dir"]
        spec = FeatureSpec(cfg["inputs"], info).fit(dyn, stat, idx[0], meta)
        X = {r: spec.transform(dyn, stat, idx[r], meta) for r in (0, 1, 2)}
    tscaler = TargetScaler(cfg.get("target", {}).get("standardize_by")).fit(meta, idx[0])
    scal = {r: tscaler.params(meta, idx[r]) for r in (0, 1, 2)}
    y_true = {r: meta["target"].to_numpy(np.float32)[idx[r]] for r in (0, 1, 2)}
    y_z = ((y_true[0] - scal[0][0]) / scal[0][1]).astype(np.float32)
    codes = {r: pd.factorize(meta["field"].iloc[idx[r]])[0] for r in (0, 1, 2)}
    gkey = meta.groupby(["country", "crop"], observed=True).ngroup().to_numpy()
    groups = {r: gkey[idx[r]] for r in (0, 1, 2)}   # country x crop code per pixel (for select_on field_z)
    if cfg["model"].get("daily_features"):
        if "features" not in cfg["inputs"]:
            raise ValueError("model.daily_features needs loader inputs (inputs.features)")
        X = add_daily(X, idx, meta, cfg["model"]["daily_features"], spec)
    loss_pos = None
    buf = cfg["train"].get("loss_edge_buffer_m")
    if buf:  # edge pixels stay as inputs (ConvLSTM patches) but leave the loss; val / test are untouched
        if "features" not in cfg["inputs"]:
            raise ValueError("train.loss_edge_buffer_m needs loader inputs (inputs.features)")
        inner = edge_distance(idx[0], cfg["train"].get("loss_edge_min_hole_px")) > buf
        has_inner = np.bincount(codes[0], weights=inner, minlength=codes[0].max() + 1) > 0
        keep = inner | ~has_inner[codes[0]]   # field-years without any inner pixel keep all their pixels
        loss_pos = np.flatnonzero(keep)
        print(f"  loss_edge_buffer_m {buf}: {len(loss_pos):,} of {len(keep):,} training pixels in the loss; "
              f"{int((~has_inner).sum())} of {len(has_inner)} field-years have no pixel beyond the buffer "
              f"(all their pixels kept)", flush=True)
    print(f"  features: {len(spec.dyn_names)} dynamic {spec.dyn_names}, {X[0][1].shape[1]} static; "
          f"prepared in {time.time() - t0:.0f} s", flush=True)
    return {"split": s, "idx": idx, "spec": spec, "X": X, "tscaler": tscaler, "scal": scal, "y_true": y_true,
            "y_z": y_z, "codes": codes, "groups": groups, "loss_pos": loss_pos}


def init_wandb(cfg, split_name, n_train_pixels):
    import wandb
    return wandb.init(project=cfg["wandb"]["project"], entity=cfg["wandb"]["entity"], mode=cfg["wandb"]["mode"],
                      group=cfg["name"], name=f"{cfg['name']}_{split_name.replace('/', '_')}",
                      config={**cfg, "split": split_name, "n_train_pixels": n_train_pixels}, reinit=True)


def pred_frames(meta, idx) -> dict:
    """Per-pixel output tables of val and test; members add pred_m<i> columns."""
    cols = ["pixel", "country", "field", "farm", "crop", "year", "row", "col", "target"]
    return {r: meta.iloc[idx[r]][cols].reset_index(drop=True) for r in (1, 2)}


def save_results(split_name, cfg, prep, meta, preds, history, bests, out_dir, run):
    """Ensemble mean, metrics and output files of one split (layout in the module docstring)."""
    idx, n_members = prep["idx"], len(bests)
    member_cols = [f"pred_m{m}" for m in range(n_members)]
    metrics, metrics_members = {}, {}
    for r in (1, 2):
        p = preds[r]
        p["pred"] = p[member_cols].mean(axis=1)
        p["pred_std"] = p[member_cols].std(axis=1, ddof=0)
        p["field_year"] = p["field"]  # field names are per field-year
        p.to_parquet(out_dir / f"preds_{ROLE_NAMES[r]}.parquet", index=False)
        metrics[ROLE_NAMES[r]] = group_metrics(p)
        metrics_members[ROLE_NAMES[r]] = [group_metrics(p, c) for c in member_cols]
    member_mean = {role: {g: {k: float(np.mean([mm[g][k] for mm in ms])) for k in METRIC_KEYS}
                          for g in ms[0]} for role, ms in metrics_members.items()}
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    summary = {"split": split_name, "config": cfg["name"], "split_attrs": prep["split"]["attrs"],
               "best_epoch": int(np.median([b["best_epoch"] for b in bests])), "members": bests,
               "epochs_run": int(np.sum([b["epochs_run"] for b in bests])),
               "n_pixels": {ROLE_NAMES[r]: int(len(idx[r])) for r in idx},
               "n_fields": {ROLE_NAMES[r]: int(meta["field"].iloc[idx[r]].nunique()) for r in idx},
               "metrics": metrics, "metrics_member_mean": member_mean, "metrics_members": metrics_members,
               "features": prep["spec"].state(), "target_scaler": prep["tscaler"].state()}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=1, default=str))

    m, mm = metrics["test"]["all"], member_mean["test"]["all"]
    print(f"  TEST {split_name}: ensemble field R2 {m['field_r2']:.3f} RMSE {m['field_rmse']:.3f} | "
          f"pixel R2 {m['pixel_r2']:.3f} RMSE {m['pixel_rmse']:.3f} || member mean field R2 {mm['field_r2']:.3f} "
          f"pixel R2 {mm['pixel_r2']:.3f}", flush=True)
    if run:
        run.summary.update({f"test/{k}": v for k, v in m.items()} |
                           {f"test_member_mean/{k}": v for k, v in mm.items()})
        run.finish()


def run_split(split_name, cfg, data, out_dir, device, use_wandb):
    dyn, stat, meta, info = data
    tc = cfg["train"]
    prep = prepare_split(split_name, cfg, data)
    idx, X, scal = prep["idx"], prep["X"], prep["scal"]
    if "features" in cfg["inputs"]:  # the loader already added the neighbour tables (or None)
        pass
    elif cfg["model"].get("type", "lstm") in ("patch", "convlstm"):
        nbr_all = np.load(info["data_dir"] / f"nbr_k{cfg['model']['patch_size']}.npy", mmap_mode="r")
        X = {r: (*X[r], local_neighbours(nbr_all, idx[r], len(meta))) for r in X}
    else:
        X = {r: (*X[r], None) for r in X}

    gb = sum(t.element_size() * t.nelement() for t in X[0] if t is not None) / 1e9
    if str(device).startswith("cuda") and gb <= tc["gpu_data_max_gb"]:
        X[0] = tuple(t.to(device) if t is not None else None for t in X[0])
    print(f"  training data {gb:.1f} GB on {X[0][0].device}", flush=True)

    run = init_wandb(cfg, split_name, len(idx[0])) if use_wandb else None
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = pred_frames(meta, idx)
    history, bests = [], []
    n_members = cfg.get("ensemble", {}).get("n_members", 1)
    for m in range(n_members):
        model, hist, best = train_member(m, X, prep["y_z"], prep["y_true"], prep["codes"], scal, cfg, device, run,
                                          prep["spec"], prep["loss_pos"], prep["groups"])
        history += hist
        bests.append({"member": m, "best_epoch": best["epoch"], "best_val_field_mse": best["val_field_mse"],
                      "select_on": tc.get("select_on", "field_mse"), "best_score": best["score"],
                      "epochs_run": len(hist)})
        torch.save(model.state_dict(), out_dir / f"model_m{m}.pt")
        for r in (1, 2):
            preds[r][f"pred_m{m}"] = predict(model, X[r], tc["eval_batch_size"], device) * scal[r][1] + scal[r][0]
        del model
    del X, prep["X"]
    torch.cuda.empty_cache()
    save_results(split_name, cfg, prep, meta, preds, history, bests, out_dir, run)


def main(run_split=run_split, default_config: str = "lstm_v2_s2.yaml") -> None:
    """Command line shared with 07_train_field_image.py, which passes its own run_split."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / default_config))
    ap.add_argument("--splits", nargs="*", default=None, help="override config, e.g. germany/loyo/rapeseed")
    ap.add_argument("--overwrite", action="store_true", help="retrain splits that already have metrics.json")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-epochs", type=int, default=None, help="override (for quick tests)")
    ap.add_argument("--members", type=int, default=None, help="override ensemble size (for quick tests)")
    ap.add_argument("--run-name", default=None, help="override output folder name (for quick tests)")
    args = ap.parse_args()

    cfg = load_yaml(args.config)
    if args.max_epochs:
        cfg["train"]["max_epochs"] = args.max_epochs
    if args.members:
        cfg.setdefault("ensemble", {})["n_members"] = args.members
    if args.run_name:
        cfg["name"] = args.run_name
    paths = load_paths()
    data_dir = paths["work_dir"] / "lstm" / cfg.get("data_dir", "data")
    run_root = paths["work_dir"] / "lstm" / "runs" / cfg["name"]
    torch.backends.cudnn.benchmark = True

    info = json.loads((data_dir / "info.json").read_text())
    info["data_dir"] = data_dir
    dyn = np.load(data_dir / "dyn.npy", mmap_mode="r")
    stat = np.load(data_dir / "static.npy", mmap_mode="r")
    meta = pd.read_parquet(data_dir / "meta.parquet")
    for c in ("country", "crop", "year", "farm"):
        meta[c] = meta[c].astype("category")
    if cfg.get("target", {}).get("rescale_to") == "reported":
        # scale every map so that its mean is the field yield reported in the raw metadata (all sets, so val / test
        # are scored against it too); the within-field pattern stays. <work>/lstm/field_audit.parquet from
        # scripts/LSTM/24_data_audit.py; field-years without a reported yield (Uruguay, a few Argentina soybean) and
        # Switzerland (not in the table) keep their map values
        au = pd.read_parquet(paths["work_dir"] / "lstm" / "field_audit.parquet", columns=["yield_mean", "reported"])
        fac = (au["reported"] / au["yield_mean"]).dropna()
        names = meta["field"].astype(str)
        meta["target"] = (meta["target"] * names.map(fac).fillna(1.0)).astype(np.float32)
        print(f"  target.rescale_to reported: {names.drop_duplicates().isin(fac.index).sum()} field-years rescaled "
              "to the reported yield", flush=True)
    elif cfg.get("target", {}).get("rescale_to"):
        raise ValueError(f"unknown target.rescale_to {cfg['target']['rescale_to']}")
    print(f"{cfg['name']}: {len(meta):,} pixels, device {args.device}")

    splits = args.splits or (all_split_names(paths["split_suite"]) if cfg["splits"] == "all" else cfg["splits"])
    use_wandb = not args.no_wandb and cfg["wandb"]["mode"] != "disabled"
    failed = []
    for name in splits:
        out_dir = run_root / name.replace("/", "__")
        if (out_dir / "metrics.json").exists() and not args.overwrite:
            print(f"skip {name} (done)")
            continue
        try:
            run_split(name, cfg, (dyn, stat, meta, info), out_dir, args.device, use_wandb)
        except Exception:  # keep going with the other splits, report at the end
            traceback.print_exc()
            print(f"FAILED {name}", flush=True)
            failed.append(name)
            if use_wandb:
                import wandb
                if wandb.run is not None:
                    wandb.run.finish(exit_code=1)
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"failed splits: {failed}")


if __name__ == "__main__":
    main()
