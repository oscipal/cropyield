"""CY-Bench odd years: national years far from the trend, and whether the season explains them (user, 2026-11-18:
"mach 2", after the year shifts of 09_year_shifts.py: is an odd year a real crop failure / bumper year or a data
error?). Trains nothing (~10 min on the first run, which caches the season indicators).

    python -I scripts/cybench/10_odd_years.py   # -> docs/cybench_odd_years.md, <work_dir>/cybench/odd_years.parquet

Year axis: the shift of 09's verdict (shift_groups.parquet; the shift in use where too few data). Units with >= 5
years. Per unit-year the log anomaly of the yield: log yield minus the unit's mean, minus one common linear trend in the
year. National year anomaly O = mean over the reporting units (≈ fraction above / below trend; coverage-robust).
Odd year: |O - median| >= ODD_K robust SDs (1.4826 x MAD over the group's years) and |O| >= ODD_MIN.
Season check, per odd year: the six indicators of 09 (NDVI peak / mean, rain, water balance, mean tmax, hot days) of
the season ending in that year, as unit anomalies (unit mean and a common trend removed). P = mean prediction of a
least-squares fit on the unit-years of all other years (leave the year out, so a year never explains itself),
z-scored over the years; NDVI z = mean of the NDVI peak / mean anomalies of the year, z-scored over the years.
  explained: P or the NDVI moves the same way with |z| >= 1;  partly: same way with |z| >= 0.5;  not explained: else.
Data hints for the year: coverage (units reporting / median over the years), coherence (share of units with the
same sign as O), repeats (share of units with the same value as the year before), and the units furthest from their
own prediction.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

ys = importlib.import_module("09_year_shifts")
IND = ys.IND
MIN_YEARS = 5
ODD_K = 2.5
ODD_MIN = 0.08
CN = {"AO": "Angola", "AR": "Argentina", "AT": "Austria", "AU": "Australia", "BE": "Belgium", "BF": "Burkina Faso",
      "BG": "Bulgaria", "BR": "Brazil", "CN": "China", "CZ": "Czechia", "DE": "Germany", "DK": "Denmark",
      "EE": "Estonia", "EL": "Greece", "ES": "Spain", "ET": "Ethiopia", "FI": "Finland", "FR": "France",
      "HR": "Croatia", "HU": "Hungary", "IE": "Ireland", "IN": "India", "IT": "Italy", "LS": "Lesotho",
      "LT": "Lithuania", "LV": "Latvia", "MG": "Madagascar", "ML": "Mali", "MW": "Malawi", "MX": "Mexico",
      "MZ": "Mozambique", "NE": "Niger", "NL": "Netherlands", "PL": "Poland", "PT": "Portugal", "RO": "Romania",
      "SE": "Sweden", "SK": "Slovakia", "SN": "Senegal", "TD": "Chad", "US": "USA", "ZA": "South Africa",
      "ZM": "Zambia"}


def cached_indicators(cyb: Path, crop: str, cc: str, eos: pd.Series) -> pd.DataFrame:
    p = cyb / "indicators" / f"{crop}_{cc}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    ind = ys.indicators(cyb, crop, cc, eos)
    p.parent.mkdir(exist_ok=True)
    ind.to_parquet(p, index=False)
    return ind


def demean_trend(d: pd.DataFrame, col: str) -> np.ndarray:
    """Unit mean and one common linear trend in `year` removed."""
    x = d["year"] - d.groupby("adm_id")["year"].transform("mean")
    v = d[col] - d.groupby("adm_id")[col].transform("mean")
    b = (x * v).sum() / (x * x).sum()
    return (v - b * x).to_numpy()


def loyo_pred(X: np.ndarray, y: np.ndarray, yr: np.ndarray) -> np.ndarray:
    X = np.column_stack([X, np.ones(len(y))])
    A, b, p = X.T @ X, X.T @ y, np.full(len(y), np.nan)
    for h in np.unique(yr):
        m = yr == h
        p[m] = X[m] @ np.linalg.solve(A - X[m].T @ X[m] + 1e-6 * np.eye(X.shape[1]), b - X[m].T @ y[m])
    return p


def group_years(crop: str, cc: str, u: pd.DataFrame, ind: pd.DataFrame, names: pd.Series) -> tuple[pd.DataFrame, list]:
    u = u[u.groupby("adm_id")["year"].transform("size") >= MIN_YEARS].sort_values(["adm_id", "year"]).copy()
    if u.empty or u["year"].nunique() < 6:
        return pd.DataFrame(), []
    u["ly"] = np.log(u["yield"])
    u["a"] = demean_trend(u, "ly")
    prev = u.groupby("adm_id")["yield"].shift()
    u["rep"] = np.isclose(u["yield"], prev) & (u.groupby("adm_id")["year"].diff() == 1)
    Y = u.groupby("year").agg(O=("a", "mean"), units=("a", "size"), rep=("rep", "mean"))
    Y["coverage"] = Y["units"] / Y["units"].median()
    Y["coherence"] = [float((np.sign(g["a"]) == np.sign(Y.loc[h, "O"])).mean()) for h, g in u.groupby("year")]
    # season evidence (lag 0 on our axis)
    m = u.merge(ind.rename(columns={"season": "year"}), on=["adm_id", "year"]).dropna(subset=IND)
    m = m[m.groupby("adm_id")["year"].transform("size") >= MIN_YEARS]
    if len(m) >= 50 and m["year"].nunique() >= 6:
        X = np.column_stack([demean_trend(m, c) for c in IND])
        X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        m["p"] = loyo_pred(X, m["a"].to_numpy(), m["year"].to_numpy())
        m["ndvi"] = X[:, :len(ys.SAT)].mean(1)
        for c, j in (("cwb", IND.index("cwb")), ("hot", IND.index("hot"))):
            m[c] = X[:, j]
        E = m.groupby("year").agg(P=("p", "mean"), ndvi=("ndvi", "mean"), cwb=("cwb", "mean"), hot=("hot", "mean"),
                                  units_ind=("p", "size"))
        for c in ("P", "ndvi", "cwb", "hot"):
            E[f"{c}_z"] = (E[c] - E[c].mean()) / E[c].std()
        Y = Y.join(E)
    s = 1.4826 * (Y["O"] - Y["O"].median()).abs().median()
    Y["robust_sd"] = s
    Y["odd"] = ((Y["O"] - Y["O"].median()).abs() >= ODD_K * s) & (Y["O"].abs() >= ODD_MIN)
    Y = Y.reset_index().assign(crop=crop, country=cc)
    tops = []
    if "p" in m:
        m["res"] = m["a"] - m["p"]
        for h in Y.loc[Y["odd"], "year"]:
            t = m[m["year"] == h].assign(dev=lambda d: d["res"] * np.sign(Y.set_index("year").loc[h, "O"]))
            for _, r in t.nlargest(5, "dev").iterrows():
                tops.append({"crop": crop, "country": cc, "year": int(h), "adm_id": r["adm_id"],
                             "name": names.get(r["adm_id"], ""), "anomaly": float(np.expm1(r["a"])),
                             "predicted": float(np.expm1(r["p"])), "yield": float(r["yield"])})
    return Y, tops


def classify(r) -> str:
    if pd.isna(r.get("P_z", np.nan)):
        return "no season data"
    sgn = np.sign(r["O"])
    best = max(sgn * r["P_z"], sgn * r["ndvi_z"])
    return "explained" if best >= 1 else ("partly" if best >= 0.5 else "not explained")


def hints(r) -> str:
    h = []
    if r["coverage"] < 0.7:
        h.append(f"only {r['coverage']:.0%} of the usual units report")
    elif r["coverage"] > 1.3:
        h.append(f"{r['coverage']:.0%} of the usual units report")
    if r["coherence"] < 0.65:
        h.append(f"only {r['coherence']:.0%} of the units move the same way")
    if r["rep"] > 0.3:
        h.append(f"{r['rep']:.0%} of the values repeat the year before")
    return "; ".join(h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "cybench_odd_years.md"))
    args = ap.parse_args()
    cyb = load_paths()["work_dir"] / "cybench"
    V = pd.read_parquet(cyb / "shift_groups.parquet")
    shift = {(r.crop, r.country): (r.shift if r.status != "too few" else r.shift_in_use) for r in V.itertuples()}
    in_use = cb.year_shifts(cyb)
    lab = cb.labels(cyb, clean=True)
    lab["H"] = lab["year"] + [in_use.get((c, k), 0) for c, k in zip(lab["crop"], lab["country"])]
    lab["year"] = lab["H"] - [shift.get((c, k), 0) for c, k in zip(lab["crop"], lab["country"])]
    raw = pd.read_parquet(cyb / "yield.parquet", columns=["adm_id", "adm_name"]).drop_duplicates("adm_id")
    names = raw.set_index("adm_id")["adm_name"]
    cal = pd.read_parquet(cyb / "crop_calendar.parquet")
    Ys, Ts = [], []
    for crop, cc in sorted(set(zip(lab["crop"], lab["country"]))):
        print(f"{crop} {cc}", flush=True)
        eos = cal[(cal["crop"] == crop) & (cal["country"] == cc)].set_index("adm_id")["eos"].dropna().round().astype(int)
        ind = cached_indicators(cyb, crop, cc, eos)
        Y, t = group_years(crop, cc, lab[(lab["crop"] == crop) & (lab["country"] == cc)], ind, names)
        if len(Y):
            Ys.append(Y)
            Ts += t
    Y = pd.concat(Ys, ignore_index=True)
    Y["pct"] = np.expm1(Y["O"])
    Y["check"] = [classify(r) if r["odd"] else "" for _, r in Y.iterrows()]
    Y["hints"] = [hints(r) if r["odd"] else "" for _, r in Y.iterrows()]
    T = pd.DataFrame(Ts)
    Y.to_parquet(cyb / "odd_years.parquet", index=False)
    T.to_parquet(cyb / "odd_years_units.parquet", index=False)

    O = Y[Y["odd"]].copy()
    O["eu"] = O["country"].isin(cb.EUROPE)
    order = {"not explained": 0, "partly": 1, "no season data": 2, "explained": 3}
    O = O.sort_values(["check", "eu", "crop", "country", "year"], key=lambda s: s.map(order) if s.name == "check"
                      else (-s.astype(int) if s.name == "eu" else s))
    nO = O["check"].value_counts()
    L = ["# CY-Bench odd years", "",
         f"Generated {date.today()} by `scripts/cybench/10_odd_years.py` (plan `.claude/plans/cybench.md`). User, "
         "2026-11-18: find the odd years per crop × country and check whether they are real crop failures / bumper "
         "years or data errors. Year axis: the shift of `docs/cybench_year_shifts.md` (its verdict, the shift in use "
         "for groups with too few data). Trains nothing.", "",
         f"Method: national year anomaly = mean over the units (≥ {MIN_YEARS} years) of the log yield minus the unit's "
         "mean and a common linear trend (≈ % above / below trend; robust to units that report only in some years). "
         f"Odd year: ≥ {ODD_K} robust SDs (1.4826 × MAD over the years) from the median and ≥ {ODD_MIN:.0%} from the "
         "trend. *season*: NDVI peak / mean, rain, water balance, mean tmax and hot days of the same season, as unit "
         "anomalies; *predicted* = mean prediction of a least-squares fit trained on all other years (the year never "
         "explains itself), z over the years; *NDVI z* = mean NDVI anomaly of the year, z over the years. *explained* "
         "= predicted or NDVI move the same way with |z| ≥ 1, *partly* = ≥ 0.5, *not explained* = less. Hints: "
         "coverage = units reporting / their median over the years; coherence = share of units with the same sign; "
         "repeats = share of units with the value of the year before.", "",
         "## Summary", "",
         f"- {int(Y['odd'].sum())} odd years in {Y.loc[Y['odd'], ['crop', 'country']].drop_duplicates().shape[0]} of "
         f"{Y[['crop', 'country']].drop_duplicates().shape[0]} groups: "
         + ", ".join(f"{int(nO.get(k, 0))} {k}" for k in order) + ".",
         "- Not explained by the season (candidates for data errors): "
         + (", ".join(f"{r.crop} {r.country} {int(r.year)} ({r.pct:+.0%})" for r in O[O["check"] == "not explained"].itertuples())
            or "none") + ".", "",
         "## A. Odd years", "",
         "| group | year | anomaly | robust SD | check | predicted z | NDVI z | water balance z | hot days z | units | "
         "coverage | coherence | repeats | data hints |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = ys.fmt
    for r in O.itertuples():
        name = f"{r.crop} **{r.country}**" if r.eu else f"{r.crop} {r.country}"
        L.append(f"| {name} | {int(r.year)} | {r.pct:+.0%} | {r.robust_sd:.0%} | {r.check} | {f(getattr(r, 'P_z', np.nan), '+.1f')} | "
                 f"{f(getattr(r, 'ndvi_z', np.nan), '+.1f')} | {f(getattr(r, 'cwb_z', np.nan), '+.1f')} | "
                 f"{f(getattr(r, 'hot_z', np.nan), '+.1f')} | {int(r.units)} | {r.coverage:.0%} | {r.coherence:.0%} | "
                 f"{r.rep:.0%} | {r.hints or '–'} |")
    L += ["", "**bold** = Europe. z > 0: wetter / greener / more hot days than usual.", "",
          "## B. Units furthest from their own prediction in the odd years that are not (fully) explained", "",
          "Five units per year with the largest anomaly in the direction of the national anomaly beyond what their own "
          "season predicts.", "", "| group | year | unit | name | yield t/ha | anomaly | predicted |", "|---|---|---|---|---|---|---|"]
    for r in O[O["check"].isin(["not explained", "partly"])].itertuples():
        for q in T[(T["crop"] == r.crop) & (T["country"] == r.country) & (T["year"] == r.year)].itertuples():
            L.append(f"| {r.crop} {r.country} | {int(r.year)} | {q.adm_id} | {q.name} | {q._8:.2f} | {q.anomaly:+.0%} | "
                     f"{q.predicted:+.0%} |")
    L += ["", "## C. Odd years per group", "", "| group | odd years (anomaly, check) |", "|---|---|"]
    for (c, k), g in O.groupby(["crop", "country"]):
        L.append(f"| {c} {k} ({CN.get(k, k)}) | " + ", ".join(f"{int(r.year)} ({r.pct:+.0%}, {r.check})" for r in g.sort_values("year").itertuples()) + " |")
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
