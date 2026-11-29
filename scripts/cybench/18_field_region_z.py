"""The pretrained region model's year score for every field-year, as an input for the pixel LSTM (plan
.claude/plans/cybench.md, Part C after step 3; user, 2026-11-25): per field CV fold T, the 5 pretraining members of
fold T (15_pretrain.py, trained without the CY-Bench labels of T and V) predict, without fine-tuning, the region
model's target, (yield - trend) / group SD, from the field's own daily inputs (16_field_daily.py); the member mean
is the loader feature `cyz` (src/features.py) of that fold. All field-years get a value per fold, so train, val and
test of fold T all use the model of fold T.

    python -I scripts/cybench/18_field_region_z.py     # -> <work_dir>/cybench/field_region_z.parquet, docs/cybench_field_region_z.md

Inputs as in 17_finetune.py (FieldBatcher, no augmentation): region statistics for weather / GDD, NDVI standardised
with the mean / SD of all field-years (inputs only, no labels). The pretrained crop columns are maize and wheat:
corn and the other summer crop soybean -> maize, wheat and the winter crops rapeseed and winter_cereal -> wheat (the
GDD base temperature stays the field crop's own); Argentina / Brazil / Germany -> their country columns, Uruguay
and Switzerland -> no country column (location encoding only). No new columns: the network is used exactly as
pretrained.
Report: does the score carry the year level and the field differences? Per fold only the field-years of its test
year T (the model never saw T): r over the years of the group's mean score vs its mean field yield (one point per
CV year), and r across the fields within each country x crop x year cell.
"""
from __future__ import annotations

import importlib
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.splitting import CV_MIN_FIELDS, CV_YEARS  # noqa: E402

FT = importlib.import_module("17_finetune")
FD = importlib.import_module("16_field_daily")

CROP_MAP = {"corn": "maize", "soybean": "maize", "wheat": "wheat", "rapeseed": "wheat", "winter_cereal": "wheat"}


def main() -> None:
    paths = load_paths()
    work = paths["work_dir"]
    X = np.load(work / "cybench" / "field_daily" / "values.npy")
    t = pd.read_parquet(work / "cybench" / "field_daily" / "fields.parquet")
    t = t.merge(pd.read_parquet(work / "fields.parquet", columns=["field", "yield_mean"]), on="field", how="left")
    nd = X[:, FD.PAD:-FD.PAD, FD.FEATS.index("ndvi")]
    ndvi_ms = (float(np.nanmean(nd)), float(np.nanstd(nd)))
    dev = torch.device("cuda")
    idx = torch.arange(len(t), device=dev)
    parts = []
    for T in CV_YEARS["world"]:
        z = {}
        for ck_path in sorted((work / "cybench" / "pretrain" / FT.PRETRAIN).glob(f"fold{T}_m*.pt")):
            ck = torch.load(ck_path, weights_only=False)
            B = FT.FieldBatcher(X, t, ck, ndvi_ms, dev, crop_map=CROP_MAP)
            model = FT.build_model(ck, "pretrain", dev).eval()   # new columns start at 0 and stay 0 here
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                z[f"z_m{len(z)}"] = np.concatenate([model(*B(idx[a:a + 512])).float().cpu().numpy()
                                                    for a in range(0, len(t), 512)])
        d = pd.DataFrame({"field": t["field"], "fold": T, **z})
        d["cyz"] = d[list(z)].mean(axis=1)
        parts.append(d)
        print(f"fold {T}: {len(z)} members", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.loc[~out["field"].isin(t.loc[t["weather"], "field"]), "cyz"] = np.nan   # no full weather (Swiss 2025)
    out.to_parquet(work / "cybench" / "field_region_z.parquet", index=False)
    report(t, out, REPO_ROOT / "docs" / "cybench_field_region_z.md")


def report(t: pd.DataFrame, out: pd.DataFrame, md: Path) -> None:
    d = t[["field", "country", "crop", "year", "yield_mean"]].assign(year=t["year"].astype(str)).merge(
        out[["field", "fold", "cyz"]], left_on=["field", "year"], right_on=["field", "fold"])   # test year only
    d = d[d["country"] != "Switzerland"].dropna(subset=["cyz"])
    L = ["# Region-model year score on our fields", "",
         f"Generated {date.today()} by `scripts/cybench/18_field_region_z.py` (plan `.claude/plans/cybench.md`, Part "
         "C). Score `cyz` = the pretrained region model's prediction of (yield − trend) / group SD from the field's "
         "own daily inputs (S2 field-mean NDVI, ERA5-Land weather indices), member mean of the fold's 5 pretraining "
         "members, no fine-tuning; input of the pixel LSTM run `cv_1d_aug_cyz_fz`. Here only each fold's test year "
         "(the pretraining never saw its CY-Bench labels); Switzerland left out (CLAUDE.md docs rule of the CV "
         "reports). *year r* = r over the CV years of the group's mean score vs its mean field yield (few points: "
         "the number of years); *cell r* = median over the country × crop × year cells (≥ "
         f"{CV_MIN_FIELDS} fields) of r across the fields; corn / wheat are the crops the pretraining knows.", "",
         "| group | years | field-years | year r | cells | median cell r | mean score |", "|---|---|---|---|---|---|---|"]
    for (cc, cr), g in d.groupby(["country", "crop"]):
        y = g.groupby("year")[["cyz", "yield_mean"]].mean()
        yr = np.corrcoef(y["cyz"], y["yield_mean"])[0, 1] if len(y) >= 3 else np.nan
        cells = [np.corrcoef(c["cyz"], c["yield_mean"])[0, 1] for _, c in g.groupby("year") if len(c) >= CV_MIN_FIELDS]
        L.append(f"| {cc} {cr} | {len(y)} | {len(g)} | {yr:+.2f} | {len(cells)} | "
                 f"{np.nanmedian(cells) if cells else np.nan:+.2f} | {g['cyz'].mean():+.2f} |")
    md.write_text("\n".join(L) + "\n")
    print(f"wrote {md}")


if __name__ == "__main__":
    main()
