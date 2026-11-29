"""Registry of the loader's input features: one place that says what a feature is, its unit and where it comes from.

A feature list is a list of group specs, each `group` or `group:argument` (in YAML, quote specs with commas:
"weather:tmean_c,prec_mm", otherwise the flow list splits them):

    s2                      12 Sentinel-2 bands, surface reflectance (DN / 10000)            dynamic
    s2:B04,B08              selected bands
    indices                 ndvi, ndre, ndmi from the reflectances; indices:ndvi           dynamic
    observed                1 where the pixel has a clear S2 observation in the window      dynamic
    lai                     leaf area index (m2 m-2), SNAP S2 network on the reflectances (src/lai.py)  dynamic
    weather                 default weather set (WEATHER_DEFAULT); weather:tmean_c,prec_mm;  dynamic, per field
                            weather:all
    era5land                ERA5-Land soil water (ERA5LAND_DEFAULT), era5land:all, era5land:swvl_rz,tp_anom_mm;
                            names prefixed e5_                                              dynamic, per field
    terrain                 6 terrain features (scripts/LSTM/14_build_terrain.py); terrain:slope,elevation
    soil                    8 SoilGrids properties 0-30 cm in physical units; soil:<spec> (src/soil.py)
    coords                  coord_x / y / z as delivered (location; encoding undocumented; leaks the region under LORO)
    latlon                  lat / lon (deg) of the field-year's outline centroid (location; leaks the region under LORO)
    crop, country           one-hot (categories of the whole dataset, so train / val / test agree)
    cyz                     CY-Bench region model's year score of the field-year (scripts/cybench/18_field_region_z.py),
                            from the pretraining of the split's CV fold; CV splits <scope>/cv<year>/all only
    prevcrop                one-hot previous crop on the same physical field (all zeros = unknown)
    sowing                  sowing day on the cube's day axis
    district                past yield level of the field's district vs the country (scripts/cybench/20_district_level.py)

Dynamic features have one value per time step of the grid, static ones one per pixel.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src import soil

S2_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
INDICES = {"ndvi": ("B08", "B04"), "ndre": ("B08", "B05"), "ndmi": ("B08", "B11")}  # (a - b) / (a + b)
WEATHER_UNITS = {"tmean_c": "degC", "tmax_c": "degC", "tmin_c": "degC", "prec_mm": "mm", "gdd": "degC d",
                 "gdd_cum": "degC d", "prec_cum_mm": "mm", "frost_days": "d", "heat_days": "d", "rh_mean": "%",
                 "srad": "as delivered (likely Wh m-2 d-1)", "vpd_kpa": "kPa", "season_frac": "0-1"}
# rh_mean, srad, vpd_kpa are missing for all Brazilian and most Argentine fields; season_frac is a mask
WEATHER_DEFAULT = ["tmean_c", "tmax_c", "tmin_c", "prec_mm", "gdd", "gdd_cum", "prec_cum_mm", "frost_days",
                   "heat_days"]
TERRAIN_UNITS = {"elevation": "m", "rel_elevation": "m", "slope": "deg", "aspect_sin": "-1..1 (east +)",
                 "aspect_cos": "-1..1 (north +)", "curvature": "1/km (convex +)"}
ERA5LAND_UNITS = {"swvl1": "m3 m-3", "swvl2": "m3 m-3", "swvl3": "m3 m-3", "swvl_rz": "m3 m-3",
                  "swvl1_anom": "m3 m-3", "swvl_rz_anom": "m3 m-3", "t2m_c": "degC", "tmax_c": "degC", "tp_mm": "mm",
                  "ssrd_mj": "MJ m-2 d-1", "vpd_kpa": "kPa", "t2m_anom_c": "degC", "tp_anom_mm": "mm",
                  "vpd_anom_kpa": "kPa"}
ERA5LAND_DEFAULT = ["swvl1", "swvl2", "swvl3", "swvl_rz", "swvl1_anom", "swvl_rz_anom"]   # soil water only
COORDS = ["coord_x", "coord_y", "coord_z"]

# group -> (source, what it is, known issues); used by scripts/features_doc.py for docs/features.md
GROUP_DOCS = {
    "s2": ("`<work>/lstm/data_w<days>/dyn.npy`, `scripts/LSTM/11_build_s2_grid.py` from the raw scenes",
           "Sentinel-2 L2A surface reflectance (DN / 10000) of the best scene per window (fewest SCL 8 + 9 cloud "
           "pixels on the field raster, ties to the latest); only SCL 4 / 5 (vegetation, bare soil) pixels kept. "
           "B10 is not part of L2A.",
           "Windows without a scene or with the pixel clouded are NaN. Lower-resolution bands (20 m, 60 m) are "
           "upsampled to 10 m in the delivered rasters."),
    "indices": ("computed by the loader from the reflectances",
                "Normalised differences (a - b) / (a + b): NDVI = (B08 - B04), NDRE = (B08 - B05), NDMI = (B08 - "
                "B11); clipped to [-1, 1].", "NaN where the S2 bands are NaN."),
    "observed": ("computed by the loader", "1 where the pixel has a clear S2 observation in the window, else 0.",
                 "Never NaN; models should get it whenever NaN inputs are filled."),
    "lai": ("computed by the loader from the reflectances, `src/lai.py`",
            "Leaf area index (green leaf area per ground area) from the ESA S2ToolBox / SNAP biophysical processor "
            "network (Weiss & Baret 2016; 8 bands B03-B12 + sun / view angle cosines). Sun zenith from the window "
            "centre date and the field latitude at 10:30 solar time; view zenith 5°, relative azimuth cos 0 "
            "(angles are not in the data). Clipped to [0, 8].",
            "NaN where the S2 bands are NaN. A fixed function of the bands, so it adds no new information, only a "
            "physical scale; the assumed angles move it by < 0.03 (median, `scripts/check_lai.py`). The network "
            "was trained on PROSAIL simulations, absolute values for a given crop may be biased."),
    "weather": ("`<work>/lstm/data_w<days>/weather.npy`, `scripts/LSTM/13_build_weather_grid.py` from the daily "
                "ERA5 CSVs", "Daily ERA5 aggregated over the same calendar windows as S2: means of temperature, "
                "sums of precipitation and GDD (sum of max(0, Tmean - Tbase), Tbase 0 °C for wheat / winter "
                "cereal / rapeseed, 10 °C for corn / soybean), cumulative GDD / precipitation since sowing at the "
                "window end, frost days (Tmin < 0 °C), heat days (Tmax > 30 °C). One value per field, the same "
                "for all its pixels.",
                "NaN outside the CSV record (sowing - 60 d .. harvest + 60 d); cumulative values NaN before "
                "sowing. rh_mean, srad, vpd_kpa are missing for all Brazilian and most Argentine fields (not in "
                "the default set). Replaces the delivered weather bands, which were sums between selected scenes "
                "in K and m (mostly the gap length)."),
    "era5land": ("`<work>/lstm/data_w<days>/era5land.npy`, `scripts/LSTM/16_build_era5land_grid.py` from the "
                 "ERA5-Land point time series (`scripts/LSTM/15_download_era5land.py`, CDS "
                 "`reanalysis-era5-land-timeseries`, 1995-2024)",
                 "ERA5-Land (~9 km) at the grid point nearest to the field centroid, on the S2 windows: volumetric "
                 "soil water of layers 0-7 / 7-28 / 28-100 cm and 0-100 cm (`swvl_rz`), 2 m temperature, "
                 "precipitation, solar radiation, VPD; `*_anom` = minus the cell's 1995-2015 climatology of the "
                 "same calendar days (31-day smoothed). Names get the prefix `e5_` (e.g. `e5_swvl1`). Default: the "
                 "6 soil-water features; `era5land:all` for everything. One value per field, the same for all its "
                 "pixels.",
                 "A model-based reanalysis, not a measurement: one cell covers several fields. Like all per-field-"
                 "year inputs it can act as a year / place identifier (docs/inputs_quick_screening.md); the "
                 "anomalies are meant to reduce that. Climatology ends 2015, before the first harvest year."),
    "terrain": ("`<work>/lstm/terrain.npy`, `scripts/LSTM/14_build_terrain.py` from the raw `dem/dem-*.tif`",
                "Elevation from the raw SRTM DEM; slope, aspect and curvature from a Gaussian-weighted local "
                "quadratic fit (σ 1.5 px ≈ 30 m) per pixel; rel_elevation = elevation minus the field median.",
                "Replaces the delivered slope (unknown unit), curvature (clipped, integers in Brazil) and TWI "
                "(missing for most pixels; not recomputed, needs the upstream catchment). The delivered elevation "
                "is 0 for 408 Brazilian pixels; here it is the raw DEM value. The Brazilian DEM is integer metres "
                "in 30 m blocks, so its slopes are coarser."),
    "soil": ("`<work>/lstm/data/static.npy` (= raw `soil/*.tif`), converted by `src/soil.py`",
             "SoilGrids 2.0 at 250 m: 8 properties at 6 standard depths, converted from mapped units, averaged "
             "over the requested depth weighted by layer thickness (default 0-30 cm).",
             "Near-constant within a field (250 m). Uncertainty layers are not offered (unit undocumented, "
             "extreme tails)."),
    "coords": ("`<work>/lstm/data/static.npy`", "Pixel location as delivered (coord_x / y / z, values in [-1, 1]).",
               "Encoding undocumented and not a plain unit sphere (Brazil and Uruguay, both southern hemisphere, "
               "have opposite signs of coord_z). Identifies the region: leaks it under LORO splits; opt-in only."),
    "latlon": ("`<work_dir>/field_shapes.gpkg` (cached in `<work>/lstm/field_lonlat.parquet`)",
               "Latitude and longitude (degrees) of the field-year's outline centroid, the same for all its pixels.",
               "Added 2026-11-02 because `coords` does not map smoothly onto latitude / longitude (within Argentina "
               "a linear fit on coord_x/y/z explains 4 % of the latitude). Identifies the region and, under LOYO, "
               "physical fields that recur across years: score seen and new fields separately."),
    "cyz": ("`<work_dir>/cybench/field_region_z.parquet` (scripts/cybench/18_field_region_z.py)",
            "The CY-Bench region model's prediction of (yield − trend) / group SD from the field-year's own daily "
            "inputs (S2 field-mean NDVI, ERA5-Land weather indices), mean of the 5 pretraining members of the "
            "split's CV fold (pretrained without the CY-Bench labels of the fold's test and val year); the same for "
            "all pixels of a field-year.",
            "Defined per CV fold, so only for splits <scope>/cv<year>/all (other splits: an error; no split: "
            "missing). Field-years without full ERA5-Land weather (1 Swiss field-year of 2025) are missing. "
            "Weak or negative in Brazil (docs/cybench_field_region_z.md)."),
    "prevcrop": ("`<work_dir>/fields.parquet` physical_field + sowing / harvest dates of `seasons()` (cached in "
                 "`<work>/lstm/prev_crop.parquet`)",
                 "One-hot previous crop: the crop harvested last on the same physical field before this sowing "
                 "(at most 400 days before; double crops within one year count); all zeros = unknown.",
                 "Known only where the same physical field has a yield map of its previous crop (about half of "
                 "the field-years; Uruguay and Switzerland almost never). Allowed in the target scenario (the "
                 "user knows the previous crop of a new field)."),
    "district": ("`<work_dir>/cybench/district_level.parquet` (scripts/cybench/20_district_level.py)",
                 "log(mean CY-Bench yield of the field's admin unit over its last 5 years before the field's year / "
                 "national mean over the same years); soybean uses the unit's maize, rapeseed / winter cereal its "
                 "wheat. Only past statistics (allowed in the target scenario).",
                 "Missing for Uruguay and Switzerland (no CY-Bench units). Germany: 7 units for 6 farms, so close "
                 "to a farm identity there. CY-Bench ends 2021 (DE) / 2022 (BR) / 2023 (AR)."),
    "sowing": ("`seasons()` (raw metadata seeding dates, src/season.py)",
               "Sowing day on the cube's day axis (day 0 = 1 January of the year before harvest).",
               "Uruguay's dates are estimated (one day per year); 16 German and 19 Swiss field-years use a fixed "
               "290 / 333 days before harvest."),
    "crop": ("`meta.parquet`", "One-hot crop over all crops in the dataset.",
             "Swiss winter_cereal is barley and triticale together (per the dataset README)."),
    "country": ("`meta.parquet`", "One-hot country over all countries in the dataset.",
                "Under LORO a held-out country's column is all zeros in training."),
}
INDEX_DOCS = {"ndvi": "vegetation greenness", "ndre": "red-edge chlorophyll", "ndmi": "canopy water content"}
WEATHER_DOCS = {"tmean_c": "mean daily mean temperature", "tmax_c": "mean daily maximum temperature",
                "tmin_c": "mean daily minimum temperature", "prec_mm": "precipitation sum",
                "gdd": "growing degree days in the window", "gdd_cum": "GDD since sowing (window end)",
                "prec_cum_mm": "precipitation since sowing (window end)", "frost_days": "days with Tmin < 0 °C",
                "heat_days": "days with Tmax > 30 °C", "rh_mean": "mean relative humidity",
                "srad": "mean daily solar radiation", "vpd_kpa": "mean vapour pressure deficit",
                "season_frac": "share of the window between sowing and harvest"}
TERRAIN_DOCS = {"elevation": "height above sea level", "rel_elevation": "height relative to the field median "
                "(low / high spots)", "slope": "steepness", "aspect_sin": "east (+1) / west (-1) facing",
                "aspect_cos": "north (+1) / south (-1) facing; both 0 on flat ground (< 0.1°)",
                "curvature": "convex (crest, +) / concave (hollow, -), minus the Laplacian"}
CATEGORICAL = ("crop", "country")
DYNAMIC_GROUPS = ("s2", "indices", "observed", "lai", "weather", "era5land")
STATIC_GROUPS = ("terrain", "soil", "coords", "latlon", "cyz", "prevcrop", "sowing", "district") + CATEGORICAL


@dataclass
class Group:
    """One resolved group spec: the feature names it produces and how to compute them."""
    group: str
    names: list[str]
    units: list[str]
    dynamic: bool
    arg: object = None           # group-specific: band names, weather columns, soil columns, categories
    extra: dict = field(default_factory=dict)


def _pick(arg: str | None, available: list[str], default: list[str], what: str) -> list[str]:
    if not arg:
        return list(default)
    if arg == "all":
        return list(available)
    names = [a.strip() for a in arg.split(",")]
    unknown = [n for n in names if n not in available]
    if unknown:
        raise KeyError(f"unknown {what} {unknown}; available: {available}")
    return names


def resolve(features: list[str], static_names: list[str], categories: dict[str, list[str]]) -> list[Group]:
    """Feature specs -> resolved groups, in the given order; duplicate feature names are an error."""
    out: list[Group] = []
    for spec in features:
        g, _, arg = spec.partition(":")
        arg = arg or None
        if g == "s2":
            b = _pick(arg, S2_BANDS, S2_BANDS, "S2 bands")
            out.append(Group(g, b, ["reflectance"] * len(b), True, b))
        elif g == "indices":
            i = _pick(arg, list(INDICES), list(INDICES), "indices")
            out.append(Group(g, i, ["-1..1"] * len(i), True, i))
        elif g == "observed":
            out.append(Group(g, ["observed"], ["0/1"], True))
        elif g == "lai":
            out.append(Group(g, ["lai"], ["m2 m-2"], True))
        elif g == "weather":
            w = _pick(arg, list(WEATHER_UNITS), WEATHER_DEFAULT, "weather features")
            out.append(Group(g, w, [WEATHER_UNITS[n] for n in w], True, w))
        elif g == "era5land":
            w = _pick(arg, list(ERA5LAND_UNITS), ERA5LAND_DEFAULT, "ERA5-Land features")
            out.append(Group(g, [f"e5_{n}" for n in w], [ERA5LAND_UNITS[n] for n in w], True, w))
        elif g == "terrain":
            t = _pick(arg, list(TERRAIN_UNITS), list(TERRAIN_UNITS), "terrain features")
            out.append(Group(g, t, [TERRAIN_UNITS[n] for n in t], False, t))
        elif g == "soil":
            cols = soil.columns(arg, static_names)
            out.append(Group(g, [c[0] for c in cols], [c[2] for c in cols], False, cols))
        elif g == "coords":
            out.append(Group(g, list(COORDS), ["as delivered"] * 3, False, [static_names.index(c) for c in COORDS]))
        elif g == "latlon":
            out.append(Group(g, ["lat", "lon"], ["deg N", "deg E"], False))
        elif g == "cyz":
            out.append(Group(g, ["cyz"], ["z (region-model year score)"], False))
        elif g == "prevcrop":
            cats = categories["crop"]
            out.append(Group(g, [f"prevcrop={c}" for c in cats], ["one-hot"] * len(cats), False, cats))
        elif g == "district":
            out.append(Group(g, ["district"], ["log ratio (district / country)"], False))
        elif g == "sowing":
            out.append(Group(g, ["sow_day"], ["day (origin 1 Jan of the year before harvest)"], False))
        elif g in CATEGORICAL:
            cats = categories[g]
            out.append(Group(g, [f"{g}={c}" for c in cats], ["one-hot"] * len(cats), False, cats))
        else:
            names = (set(S2_BANDS) | set(INDICES) | set(WEATHER_UNITS) | set(TERRAIN_UNITS) | set(ERA5LAND_UNITS)
                     | set(soil.PROPS))
            hint = (f" ('{g}' is a feature name: in YAML a spec with commas must be quoted, e.g. "
                    f"\"weather:tmean_c,prec_mm\")") if g in names else ""
            raise KeyError(f"unknown feature group {g!r}; known: {list(DYNAMIC_GROUPS + STATIC_GROUPS)}{hint}")
    names = [n for grp in out for n in grp.names]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"features listed twice: {dup}")
    return out
