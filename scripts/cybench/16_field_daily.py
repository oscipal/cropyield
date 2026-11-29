"""Daily inputs of the region model for our field-years (plan .claude/plans/cybench.md, Part C step 2; user,
2026-11-25: S2 field mean as the field NDVI, all crops): the same channels and formulas as the CY-Bench region cube
(src/cybench.py), so that the pretrained model (15_pretrain.py) can be fine-tuned on the fields.

    python -I scripts/cybench/16_field_daily.py              # -> <work_dir>/cybench/field_daily/, docs/cybench_field_inputs.md
    python -I scripts/cybench/16_field_daily.py --report-only

Axis: the field-year's cube days (day d = 1 Jan of the year before harvest + d + 1, jan1 of viz/field_dates.parquet),
days DAY_FIRST - PAD .. DAY_LAST + PAD - 1 (the model's 510-day window plus PAD days on each side for the window shift
of the augmentation, REG["shift"]); the window starts at index PAD.
Channels (FEATS, raw units; standardised only in the fine-tuning):
    ndvi, ndvi_obs   S2 field mean NDVI (mean over the field's clear pixels, B08 / B04 of lstm/scenes, scenes with at
                     least MIN_CLEAR of the labelled pixels clear), linearly interpolated per day as the regions
                     (cb.ndvi_daily: constant before the first / after the last scene; scenes exist only on days
                     210-719, so the PAD days outside are held constant); obs = 1 on scene days
    tavg, tmax, tmin, prec, rad   ERA5-Land of the field's 0.1 deg cell (era5land/daily: t2m_c, tmax_c, tmin_c, tp_mm,
                     ssrd_mj), in place of AgERA5 (docs/cybench_inputs.md: weather transfers almost 1:1); a cell without
                     data (water) is replaced by the nearest cell with data (column weather_cell)
    gdd, kdd, frost, et0, wb, wb30   cb.agro with the field's crop (cb.TBASE: corn / soybean 10, wheat / rapeseed /
                     winter cereal 0 degC) and its centroid latitude (Hargreaves)
Static inputs (crop, country, location) are kept as columns of fields.parquet and encoded in the fine-tuning.
Outputs in <work_dir>/cybench/field_daily/: values.npy float32 (field-years in viz/field_index.parquet order, days,
FEATS), fields.parquet (field, country, crop, year, farm, jan1, cell, lat, lon, NDVI scene counts), info.json; and
docs/cybench_field_inputs.md (coverage, channel mean / SD of fields vs the region cube the model was pretrained on).
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402
from src.loader import field_lonlat  # noqa: E402

PAD = 10            # days on each side of the window (augmentation shift)
MIN_CLEAR = 0.5     # least share of the field's labelled pixels clear for a scene to count (lstm/scenes keeps >= 0.05)
FEATS = ["ndvi", "ndvi_obs"] + cb.WEATHER + cb.AGRO
ERA5 = {"tavg": "t2m_c", "tmax": "tmax_c", "tmin": "tmin_c", "prec": "tp_mm", "rad": "ssrd_mj"}
PRETRAIN = "lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc"   # 15_pretrain.py run whose input statistics the report shows


def cell_ll(cell: str) -> tuple[float, float]:
    """lat, lon of an ERA5-Land cell name such as s034.1_w058.2."""
    a, b = cell.split("_")
    return (-1 if a[0] == "s" else 1) * float(a[1:]), (-1 if b[0] == "w" else 1) * float(b[1:])


def cell_weather(work: Path, cell: str) -> tuple[pd.DataFrame, str]:
    """Daily ERA5 columns of a cell; a cell without any data (water: s034.1_w058.2 in the Rio de la Plata) is replaced
    by the nearest downloaded cell with data. Returns the frame and the cell used."""
    files = sorted((work / "era5land" / "daily").glob("*.parquet"))
    lat, lon = cell_ll(cell)
    for c in sorted((f.stem for f in files), key=lambda c: np.hypot(cell_ll(c)[0] - lat, cell_ll(c)[1] - lon)):
        d = pd.read_parquet(work / "era5land" / "daily" / f"{c}.parquet", columns=["date", *ERA5.values()])
        if d["t2m_c"].notna().any():
            w = pd.DataFrame({k: d[v].to_numpy() for k, v in ERA5.items()}, index=pd.DatetimeIndex(d["date"]))
            return w.sort_index(), c
    raise ValueError(cell)


def field_table(work: Path) -> pd.DataFrame:
    order = pd.read_parquet(work / "viz" / "field_index.parquet", columns=["field"])["field"]
    f = pd.read_parquet(work / "fields.parquet", columns=["field", "country", "crop", "year", "farm"])
    dates = pd.read_parquet(work / "viz" / "field_dates.parquet", columns=["field", "jan1"])
    cells = pd.read_parquet(work / "era5land" / "cells.parquet", columns=["field", "cell"])
    t = order.to_frame().merge(f, on="field", how="left").merge(dates, on="field", how="left")
    t = t.merge(cells, on="field", how="left").join(field_lonlat(), on="field")
    t["year"] = t["year"].astype(int)
    t["jan1"] = pd.to_datetime(t["jan1"])
    return t


def build(work: Path, out: Path) -> None:
    t = field_table(work)
    n_days = cb.N_DAYS + 2 * PAD
    first = cb.DAY_FIRST - PAD
    X = np.full((len(t), n_days, len(FEATS)), np.nan, np.float32)
    wi = [FEATS.index(c) for c in cb.WEATHER + cb.AGRO]
    no_cell = 0
    t["weather_cell"] = None
    for k, (cell, g) in enumerate(t.groupby("cell", dropna=False)):
        if pd.isna(cell) or not (work / "era5land" / "daily" / f"{cell}.parquet").exists():
            no_cell += len(g)
            continue
        w, used = cell_weather(work, cell)
        t.loc[g.index, "weather_cell"] = used
        for r in g.itertuples():
            a = r.jan1 + pd.Timedelta(days=first + 1)                  # date of array day 0
            days = pd.date_range(a, periods=n_days)
            ww = w.loc[a - pd.Timedelta(days=40):days[-1]]              # 30 days before for wb30
            ag = cb.agro(ww, r.lat, r.crop)
            X[r.Index][:, wi] = pd.concat([ww, ag], axis=1)[cb.WEATHER + cb.AGRO].reindex(days).to_numpy(np.float32)
        if (k + 1) % 50 == 0:
            print(f"{k + 1} cells", flush=True)
    s2 = importlib.import_module("04_inputs_vs_yieldsat").s2_ndvi(work, t["field"].tolist())
    n_all, n_used = np.zeros(len(t), int), np.zeros(len(t), int)
    iv, io = FEATS.index("ndvi"), FEATS.index("ndvi_obs")
    for i, f in enumerate(t["field"]):
        s = s2.get(f)
        if s is None:
            continue
        n_all[i] = len(s)
        s = s[(s["clear"] >= MIN_CLEAR) & np.isfinite(s["ndvi"])].groupby("day")["ndvi"].mean()
        n_used[i] = len(s)
        if len(s):
            X[i, :, iv], X[i, :, io] = cb.ndvi_daily(s.index.to_numpy() - first, s.to_numpy(np.float32), n_days)
        else:
            X[i, :, io] = 0.0
    t = t.assign(n_scenes=n_all, n_scenes_used=n_used, weather=np.isfinite(X[:, PAD:-PAD, wi]).all(axis=(1, 2)))
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "values.npy", X)
    t.to_parquet(out / "fields.parquet", index=False)
    (out / "info.json").write_text(json.dumps(
        {"features": FEATS, "first_day": first, "pad": PAD, "window": [cb.DAY_FIRST, cb.DAY_LAST], "n_days": n_days,
         "min_clear": MIN_CLEAR, "tbase": cb.TBASE, "theat": cb.THEAT, "era5land": ERA5,
         "source": "scripts/cybench/16_field_daily.py"}, indent=1))
    print(f"{len(t)} field-years: {int(t['weather'].sum())} with full weather ({no_cell} without a cell), "
          f"{int((n_used > 0).sum())} with NDVI scenes; weather from a neighbour cell: "
          f"{t.loc[t['weather_cell'] != t['cell'], 'cell'].value_counts().to_dict()}", flush=True)


def report(work: Path, out: Path, md: Path) -> None:
    X = np.load(out / "values.npy", mmap_mode="r")[:, PAD:-PAD]
    t = pd.read_parquet(out / "fields.parquet")
    ck = torch.load(next((work / "cybench" / "pretrain" / PRETRAIN).glob("fold*_m0.pt")), weights_only=False)
    L = ["# Field inputs for the fine-tuning of the region model", "",
         f"Generated {date.today()} by `scripts/cybench/16_field_daily.py` (plan `.claude/plans/cybench.md`, Part C "
         "step 2). Every field-year gets the daily channels of the CY-Bench region cube on its own cube-day axis "
         f"(window days {cb.DAY_FIRST}–{cb.DAY_LAST - 1}, plus {PAD} days on each side for the augmentation shift): "
         "NDVI = S2 field mean of the scenes with ≥ "
         f"{MIN_CLEAR:.0%} of the labelled pixels clear, interpolated per day with an observed flag; weather = "
         "ERA5-Land of the field's 0.1° cell (AgERA5 for the regions); GDD / KDD / frost / Hargreaves ET0 / water "
         "balance with the formulas of the regions (base temperature per field crop). Raw units; standardised only "
         "in the fine-tuning.", "",
         "## Coverage", "",
         "Field-years per country × crop; *weather* = full ERA5-Land window; *NDVI* = at least one usable scene; "
         "*scenes* = median usable scenes in the window (of all kept scenes); *max gap* = median longest gap between "
         "usable scenes (days).", "",
         "| country | crop | field-years | weather | NDVI | scenes (all) | max gap |", "|---|---|---|---|---|---|---|"]
    io = FEATS.index("ndvi_obs")
    gaps = np.array([np.diff(np.flatnonzero(X[i, :, io] > 0)).max(initial=0) for i in range(len(t))])
    t = t.assign(gap=np.where(t["n_scenes_used"] > 1, gaps, np.nan))
    for (cc, cr), g in t.groupby(["country", "crop"]):
        L.append(f"| {cc} | {cr} | {len(g)} | {int(g['weather'].sum())} | {int((g['n_scenes_used'] > 0).sum())} | "
                 f"{g['n_scenes_used'].median():.0f} ({g['n_scenes'].median():.0f}) | {g['gap'].median():.0f} |")
    L += ["", f"## Channel mean / SD: fields vs the region cube of the pretraining (`{PRETRAIN}`)", "",
          "Fields: over all field-years and window days (NDVI over field-years with scenes). Regions: the input "
          "mean / SD the pretrained model standardises with (all series and days of the region cube, 250 m NDVI). "
          "*z of field mean* = (field mean − region mean) / region SD: how far the fields sit from what the model "
          "saw; *SD ratio* = field SD / region SD.", "",
          "| channel | field mean | field SD | region mean | region SD | z of field mean | SD ratio |",
          "|---|---|---|---|---|---|---|"]
    mu, sd = ck["norm"]["mu"], ck["norm"]["sd"]
    for j, c in enumerate(ck["feats"]):
        if c == "ndvi_obs":
            continue
        v = np.asarray(X[:, :, FEATS.index(c)])
        fm, fs = np.nanmean(v), np.nanstd(v)
        L.append(f"| {c} | {fm:.3g} | {fs:.3g} | {mu[j]:.3g} | {sd[j]:.3g} | {(fm - mu[j]) / sd[j]:+.2f} | {fs / sd[j]:.2f} |")
    L += ["", "Observed-flag share (days with a scene): fields "
          f"{np.asarray(X[:, :, io]).mean():.3f}.", ""]
    md.write_text("\n".join(L))
    print(f"wrote {md}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_field_inputs.md"))
    args = ap.parse_args()
    work = load_paths()["work_dir"]
    out = work / "cybench" / "field_daily"
    if not args.report_only:
        build(work, out)
    report(work, out, Path(args.out))


if __name__ == "__main__":
    main()
