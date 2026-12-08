"""Figures for the A0 poster (outputs/poster/poster.tex; user, 2026-12-02: poster session, specialists, YieldSAT field
model and CY-Bench region model side by side, each as dataset -> cleaning -> inputs and model -> results; then
pretraining / fine-tuning and a discussion; in outputs/, not the README). Test scores only, ensemble predictions,
Switzerland left out of the scores as in the CV docs (it stays on the map and in the data descriptions).

    python -I scripts/poster/01_figures.py            # all figures -> outputs/poster/figures/*.pdf

Figures are drawn at half their print width (column = 7.2 in here, 14.4 in on the poster), so 11 pt prints at 22 pt.
    map               country borders (Natural Earth 1:110m), CY-Bench regions of the region model, our fields
    field_windows     what a 30-day step is: every Sentinel-2 scene of the German example field with its clear share,
                      the scene picked per window and the field-mean NDVI (scene_availability, lstm/scenes)
    region_cleaning   delivered CY-Bench labels -> used district-years, step by step (as src/cybench.labels), and a
                      harvest-year shift found with FAOSTAT (maize, Brazil)
    region_trend      a German wheat district's yield series, its trend and the 2018 deviation (inside the model
                      diagram; the inputs themselves are drawn as symbols in poster.tex)
    field_maps        harvester map next to the test prediction, two example fields (EXAMPLE_FIELDS)
    region_maps       observed next to predicted district yield, wheat 2018 (held-out year), Germany and Argentina
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from matplotlib import font_manager

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

OUT = REPO_ROOT / "outputs" / "poster" / "figures"
FONT_DIR = Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/fira")
EXAMPLE_FIELDS = [("Argentina_DUP1_farm52_field721_soybean_2021", "2021", "Argentina, soybean 2021"),
                  ("Germany_DUP3_farm5_field274_wheat_2018", "2018", "Germany, wheat 2018")]
FIELD_RUN = "cv_1d_aug_latlon_fz"   # pixel LSTM with the field location instead of the country (user, 2026-12-06)
REGION_RUN = "lstm_conv_reg_full_attn_uslope_ndvi250s_geo1_c_loc"
REGION_EXAMPLE = ("wheat", 2018)
SHIFT_EXAMPLE = ("maize", "BR")
W = 7.2   # column width at half print size (in)

# colours (user, 2026-12-06): deep blue = field model, dark red = region model, neutral greys
FIELD = "#215caf"
REGION, REGION_L = "#b7352d", "#e9c2bf"
RED, GREY, GREY_L, INK = "#c0392b", "#666666", "#dddddd", "#000000"
YELLOW = "#f2c94c"
MAP_CMAP = "viridis"   # both result maps
COUNTRY_COL = {"Argentina": "#1f4e79", "Brazil": "#4c9bd6", "Uruguay": "#a6d1f0", "Germany": "#1b7a5a",
               "Switzerland": "#6a3d9a"}


def style() -> None:
    for f in FONT_DIR.glob("FiraSans-*.otf"):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({
        "font.family": "Fira Sans", "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": GREY,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "semibold",
        "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 3, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", transparent=True)
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf", flush=True)


def countries() -> gpd.GeoDataFrame:
    """Natural Earth 1:110m countries (the copy shipped with pyogrio's test fixtures; no download)."""
    import pyogrio
    w = gpd.read_file(Path(pyogrio.__file__).parent / "tests" / "fixtures" / "naturalearth_lowres" / "naturalearth_lowres.shp")
    return w[w["continent"] != "Antarctica"]


# ---------------------------------------------------------------------------------------------------- map
def fig_map(work: Path) -> None:
    world = countries()
    poly = gpd.read_parquet(work / "cybench" / "polygons.parquet")
    ser = pd.read_parquet(work / "cybench" / "region_daily_world" / "series.parquet")
    poly = poly[poly["adm_id"].isin(set(ser["adm_id"]))].copy()
    poly["geometry"] = poly.geometry.simplify(0.05)
    pts = pd.read_parquet(work / "cybench" / "field_daily" / "fields.parquet", columns=["country", "lat", "lon"]) \
        .drop_duplicates(["lat", "lon"])

    def draw(ax, lw_border, s):
        world.plot(ax=ax, color="#eeeeee", edgecolor="none")
        poly.plot(ax=ax, color=REGION_L, edgecolor="none")
        world.boundary.plot(ax=ax, color="#aaaaaa", linewidth=lw_border)
        for c, g in pts.groupby("country"):
            ax.scatter(g["lon"], g["lat"], s=s, color=COUNTRY_COL[c], edgecolor="white", linewidth=0.5, zorder=3)

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    draw(ax, 0.35, 30)
    ax.set_xlim(-170, 180)
    ax.set_ylim(-57, 78)
    ax.set_aspect("equal")
    ax.axis("off")
    for (x0, x1, y0, y1), pos in [((-66, -51, -36, -26), (-168, -56, 63, 42)), ((5.5, 14.5, 46, 54.5), (-62, -2, 42, 39.7))]:
        ins = ax.inset_axes(pos, transform=ax.transData)
        draw(ins, 0.8, 22)
        ins.set_xlim(x0, x1)
        ins.set_ylim(y0, y1)
        ins.set_aspect("equal")
        ins.set_xticks([])
        ins.set_yticks([])
        ins.set_xlabel("")
        ins.set_ylabel("")
        for sp in ins.spines.values():
            sp.set_visible(True)
            sp.set_color(GREY)
            sp.set_linewidth(0.8)
        ax.indicate_inset((x0, y0, x1 - x0, y1 - y0), ins, edgecolor=GREY, linewidth=0.8)
    hs = [mpl.patches.Patch(color=REGION_L, label="CY-Bench districts")]
    hs += [mpl.lines.Line2D([], [], marker="o", ls="", color=COUNTRY_COL[c], markeredgecolor="white", markersize=8,
                            label=c) for c in COUNTRY_COL]
    ax.legend(handles=hs, loc="upper center", ncol=6, fontsize=9.5, handletextpad=0.2, columnspacing=0.9,
              bbox_to_anchor=(0.5, 0.02))
    save(fig, "map")


# ---------------------------------------------------------------------------------------------------- cleaning
def fig_field_windows(work: Path) -> None:
    """What a 30-day step is: every Sentinel-2 scene of one field-year with the share of the field that is clear, the
    scene the YieldSAT rule picks per window (fewest cloud pixels), and the field-mean NDVI of the clear scenes."""
    field = EXAMPLE_FIELDS[1][0]
    sc = pd.read_parquet(work / "scene_availability" / "scenes.parquet")
    sc = sc[sc["field"] == field].sort_values("day")
    # field-mean NDVI per scene with >= 5 % of the field clear (lstm/scenes, the store of scripts/LSTM/19_build_s2_scenes.py)
    st = work / "lstm" / "scenes"
    info = json.loads((st / "info.json").read_text())
    fs = pd.read_parquet(st / "fields.parquet").set_index("field").loc[field]
    ss = pd.read_parquet(st / "scenes.parquet")
    ss = ss[ss["field"] == field].sort_values("k")
    v = np.memmap(st / "values.u16", dtype=np.uint16, mode="r", shape=tuple(info["shape"]))
    npx, ns = int(fs["stop"] - fs["start"]), int(fs["n_scenes"])
    x = np.asarray(v[int(fs["offset"]):int(fs["offset"]) + npx * ns]).reshape(npx, ns, -1).astype(np.float32)
    x[x == info["missing_value"]] = np.nan
    red, nir = x[..., info["bands"].index("B04")], x[..., info["bands"].index("B08")]
    ss = ss.assign(ndvi=np.nanmean((nir - red) / (nir + red), axis=0))
    sc = sc.merge(ss[["day", "ndvi"]], on="day", how="left")
    ch = sc[sc["chosen"]]
    w0, w1 = int(ch["day"].min()) // 30, int(ch["day"].max()) // 30 + 1
    day0 = pd.Timestamp(sc["date"].iat[0]) - pd.Timedelta(days=int(sc["day"].iat[0]))
    dt = lambda d: day0 + pd.to_timedelta(d, unit="D")   # noqa: E731
    fig, axs = plt.subplots(2, 1, figsize=(W, 1.5), sharex=True, gridspec_kw={"hspace": 0.08, "height_ratios": [0.42, 1]})
    edges = [dt(30 * k) for k in range(w0, w1 + 1)]
    # top: one tick per scene, coloured by how much of the field is clear; the picked scene marked above
    ax = axs[0]
    for lo, hi, c, lab in [(-1, 0.05, GREY_L, "cloudy"), (0.05, 0.5, "#9ec3e6", "partly clear"), (0.5, 2, FIELD, "clear")]:
        q = sc[(sc["valid"] > lo) & (sc["valid"] <= hi)]
        ax.vlines(pd.to_datetime(q["date"]), 0, 1, color=c, lw=1.6, label=lab)
    # picked marker only where the picked scene shows part of the field: in a fully cloudy window the least cloudy
    # scene is still picked, but it adds nothing (the window stays empty)
    ok = ch[ch["ndvi"].notna()]
    ax.scatter(pd.to_datetime(ok["date"]), np.full(len(ok), 1.35), marker="v", s=22, color=INK, label="picked", zorder=3)
    for e in edges:
        ax.axvline(e, color=INK, lw=0.8)
    ax.set_ylim(0, 1.6)
    ax.set_yticks([0.5], ["scenes"])
    ax.tick_params(axis="y", length=0)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4, fontsize=9.5, handlelength=1.0, handletextpad=0.4,
              columnspacing=1.2, borderaxespad=0.1)
    # bottom: the one NDVI value per window that the model gets (field mean of the picked scene)
    ax = axs[1]
    for e in edges:
        ax.axvline(e, color=GREY_L, lw=0.8, zorder=0)
    for r in ch.itertuples():
        k = int(r.day) // 30
        mid = dt(30 * k + 15)
        if np.isfinite(r.ndvi):
            ax.hlines(r.ndvi, dt(30 * k) + pd.Timedelta(days=3), dt(30 * (k + 1)) - pd.Timedelta(days=3), color=FIELD, lw=2.6)
        else:
            ax.text(mid, 0.45, "no clear\nview", ha="center", va="center", color=GREY, fontsize=8.5, linespacing=0.9)
        ax.text(mid, -0.17, str(k - w0 + 1), ha="center", va="bottom", fontsize=9.5, color=GREY)
    ax.set_ylim(-0.2, 1)   # window numbers below 0
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel("NDVI", fontsize=10)
    ax.set_xlim(edges[0], edges[-1])
    ax.xaxis.set_major_locator(mpl.dates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
    ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%b %y"))
    save(fig, "field_windows")
    print(f"  {field}: {len(sc)} scenes, {len(ch)} windows, {int(sc['ndvi'].notna().sum())} with >= 5 % clear", flush=True)


def fig_region_cleaning(work: Path) -> None:
    """From the delivered CY-Bench labels to the district-years the region model uses (the steps of cb.labels in
    order, then the districts without inputs), and one harvest-year shift found with FAOSTAT."""
    cyb = work / "cybench"
    y = pd.read_parquet(cyb / "yield.parquet", columns=["crop", "country", "adm_id", "harvest_year", "yield"])
    steps = [("CY-Bench labels", len(y))]
    z = y[(y["yield"] > 0) & y["harvest_year"].notna()].copy()
    steps.append(("zero or missing", len(z) - len(y)))
    z["harvest_year"] = z["harvest_year"].astype(int)
    sh = cb.year_shifts(cyb)
    z["year"] = z["harvest_year"] - [sh.get((c, k), 0) for c, k in zip(z["crop"], z["country"])]
    med = z.groupby(["crop", "country", "adm_id"])["yield"].transform("median")
    n = z.groupby(["crop", "country", "adm_id"])["harvest_year"].transform("nunique")
    bad = (z["yield"] > z["crop"].map(cb.CAP)) | ((n >= cb.MIN_UNIT_YEARS) & (z["yield"] > cb.HI_RATIO * med))
    steps.append(("implausible", -int(bad.sum())))
    m = z[~bad].groupby(["crop", "country", "adm_id", "year"], as_index=False)["yield"].mean()
    steps.append(("duplicates merged", len(m) - int((~bad).sum())))
    yrs = cb.years_with_inputs()
    m2 = m[m["year"].between(yrs.start, yrs.stop - 1)]
    steps.append((f"outside {yrs.start}–{yrs.stop - 1}", len(m2) - len(m)))
    ser = pd.read_parquet(cyb / "region_daily_world" / "series.parquet")[["crop", "adm_id"]].drop_duplicates()
    used = len(m2.merge(ser, on=["crop", "adm_id"]))
    steps.append(("district without inputs", used - len(m2)))
    steps.append(("used", used))

    fig, axs = plt.subplots(1, 2, figsize=(W, 1.6), gridspec_kw={"wspace": 0.12, "width_ratios": [1.55, 1]})
    ax = axs[0]
    left = steps[0][1]
    for i, (lab, v) in enumerate(steps):
        if i in (0, len(steps) - 1):
            ax.barh(i, v, color=REGION, height=0.62)
            ax.text(v + 6000, i, f"{v:,}", va="center", fontsize=10, fontweight="bold")
        else:
            ax.barh(i, -v, left=left + v, color=REGION_L, height=0.62)
            ax.text(left + 6000, i, f"−{-v:,}", va="center", fontsize=10)
            left += v
        ax.text(-8000, i, lab, va="center", ha="right", fontsize=10)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlim(0, steps[0][1] * 1.2)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 200_000, 400_000], ["0", "200k", "400k"])
    ax.set_xlabel("district-years")
    ax = axs[1]
    crop, ctry = SHIFT_EXAMPLE
    fa = pd.read_parquet(cyb / "faostat_years.parquet")
    x = fa[(fa["crop"] == crop) & (fa["country"] == ctry) & fa["year"].between(2008, 2020)].sort_values("year")
    ax.plot(x["year"], x["fao"], color=GREY, lw=2.6, label="FAOSTAT")
    ax.plot(x["harvest_year"], x["cy"], "o-", color=REGION, lw=1.3, ms=3, label="CY-Bench")
    ax.set_xticks([2010, 2015, 2020])
    ax.set_title("maize, Brazil (national, t/ha)", fontsize=10.5)
    lo, hi = x[["fao", "cy"]].min().min(), x[["fao", "cy"]].max().max()
    ax.set_ylim(lo - 0.15, hi + 0.9)   # room for the legend above the series
    ax.legend(loc="upper left", fontsize=8.5, handlelength=1.6, borderaxespad=0.1, ncol=1)
    save(fig, "region_cleaning")
    print(f"  region labels: {steps}; shifted groups: {sorted(k for k, v in sh.items() if v)}", flush=True)


# ---------------------------------------------------------------------------------------------------- trend example
def trend_district(d: pd.DataFrame) -> str:
    """A German wheat district with a calm series and a clear 2018 dip (> 15 % below trend) the model predicts well."""
    crop, year = REGION_EXAMPLE
    d = d[(d["crop"] == crop) & (d["country"] == "DE") & (d["role"] == "test")].assign(dev=lambda t: t["obs"] - t["trend"])
    sd = d[d["year"] != year].groupby("adm_id")["dev"].agg(["std", "size"])
    y = d[d["year"] == year].set_index("adm_id").join(sd)
    y = y[(y["size"] >= 17) & ((y["pred"] - y["obs"]).abs() < 0.3) & (y["dev"] < -0.15 * y["trend"])]
    return y["std"].idxmin()


def fig_region_trend(work: Path) -> None:
    """The example district: yield series and its trend (model diagram; no year marked, user 2026-12-06)."""
    crop, _ = REGION_EXAMPLE
    d = pd.read_parquet(work / "cybench" / "baselines_world" / f"{REGION_RUN}.parquet")
    adm = trend_district(d)
    s = d[(d["crop"] == crop) & (d["adm_id"] == adm) & (d["role"] == "test")].sort_values("year")
    tl = np.polyval(np.polyfit(s["year"], s["trend"], 1), s["year"])   # the per-fold trends, drawn as one line
    fig, ax = plt.subplots(figsize=(3.2, 1.0))   # printed at ~1.2x
    ax.plot(s["year"], tl, color=GREY, lw=1.4, ls="--")
    ax.plot(s["year"], s["obs"], "o-", color=REGION, ms=2.5, lw=1.0)
    ax.text(s["year"].iat[-1] + 0.6, tl[-1], "trend", color=GREY, fontsize=16, va="center")
    ax.set_xticks([2005, 2015])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(labelsize=14)
    ax.set_xlim(s["year"].iat[0] - 0.5, s["year"].iat[-1] + 5.5)
    save(fig, "region_trend")
    print(f"  trend example {adm} ({crop})", flush=True)


# ---------------------------------------------------------------------------------------------------- results maps
def pair_axes(h: float):
    fig = plt.figure(figsize=(W, h))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 0.05], hspace=0.12, width_ratios=[1, 1, 0.25, 1, 1], wspace=0.04)
    return fig, gs


def fig_field_maps(work: Path) -> None:
    meta_ds = ds.dataset(work / "lstm" / "data" / "meta.parquet")
    fig, gs = pair_axes(2.1)
    for k, (field, fold, title) in enumerate(EXAMPLE_FIELDS):
        meta = meta_ds.to_table(columns=["row", "col", "target"], filter=ds.field("field") == field).to_pandas()
        pr = ds.dataset(work / "lstm" / "runs" / FIELD_RUN / f"world__cv{fold}__all" / "preds_test.parquet") \
            .to_table(columns=["row", "col", "pred"], filter=ds.field("field") == field).to_pandas()
        rr, cc = meta["row"].to_numpy() - meta["row"].min(), meta["col"].to_numpy() - meta["col"].min()
        pv = meta[["row", "col"]].merge(pr, on=["row", "col"], how="left")["pred"].to_numpy()
        vmin, vmax = np.nanpercentile(meta["target"], [2, 98])
        for j, (v, lab) in enumerate([(meta["target"].to_numpy(), "harvester map"), (pv, "prediction")]):
            ax = fig.add_subplot(gs[0, 3 * k + j])
            g = np.full((rr.max() + 1, cc.max() + 1), np.nan, np.float32)
            g[rr, cc] = v
            im = ax.imshow(g, cmap=MAP_CMAP, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_title(f"{lab}\n{np.nanmean(v):.2f} t/ha", fontsize=10, fontweight="regular", loc="center")
            ax.axis("off")
        cax = fig.add_subplot(gs[1, 3 * k:3 * k + 2])
        cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
        cbar.set_label(f"{title}, t/ha", fontsize=10)
        cbar.outline.set_visible(False)
        cax.tick_params(labelsize=9)
    save(fig, "field_maps")


def fig_region_maps(work: Path) -> None:
    crop, year = REGION_EXAMPLE
    world = countries()
    poly = gpd.read_parquet(work / "cybench" / "polygons.parquet")
    d = pd.read_parquet(work / "cybench" / "baselines_world" / f"{REGION_RUN}.parquet")
    d = d[(d["crop"] == crop) & (d["year"] == year) & (d["role"] == "test")]
    fig, gs = pair_axes(2.1)
    for k, (c, name) in enumerate([("DE", "Germany"), ("AR", "Argentina")]):
        x = poly.merge(d[d["country"] == c][["adm_id", "obs", "pred"]], on="adm_id")
        x["geometry"] = x.geometry.simplify(0.01)
        vmin, vmax = np.nanpercentile(x["obs"], [3, 97])
        x0, y0, x1, y1 = x.total_bounds
        r2 = 1 - ((x["obs"] - x["pred"]) ** 2).sum() / ((x["obs"] - x["obs"].mean()) ** 2).sum()
        for j, (col, lab) in enumerate([("obs", "statistics"), ("pred", "prediction")]):
            ax = fig.add_subplot(gs[0, 3 * k + j])
            world.plot(ax=ax, color="#eeeeee", edgecolor="none")
            x.plot(ax=ax, column=col, cmap=MAP_CMAP, vmin=vmin, vmax=vmax, edgecolor="white", linewidth=0.08)
            world.boundary.plot(ax=ax, color="#aaaaaa", linewidth=0.5)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
            ax.set_title(lab, fontsize=10, fontweight="regular", loc="center")
            ax.axis("off")
        cax = fig.add_subplot(gs[1, 3 * k:3 * k + 2])
        sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(vmin, vmax), cmap=MAP_CMAP)
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cbar.set_label(f"{name}, wheat {year}, t/ha (R² {r2:.2f})", fontsize=10)
        cbar.outline.set_visible(False)
        cax.tick_params(labelsize=9)
        print(f"  {name} {crop} {year}: {len(x)} districts, within-year R² {r2:.2f}", flush=True)
    save(fig, "region_maps")


def main() -> None:
    style()
    work = load_paths()["work_dir"]
    fig_map(work)
    fig_field_windows(work)
    fig_region_cleaning(work)
    fig_region_trend(work)
    fig_field_maps(work)
    fig_region_maps(work)


if __name__ == "__main__":
    main()
