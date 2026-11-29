"""Table data of the models page (data.json): the test medians per run from docs/cybench_baselines_world.md (all
years; Europe, all groups, ours), the run list of runs_meta.json and per group the group R² and median cell R² of
trend, ridge and the reference with 6 members.

    python -I export_tables.py data.json
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/home/oscipal/cropyield")
from src import cybench as cb  # noqa: E402
from src.config import REPO_ROOT, load_paths  # noqa: E402

HERE = Path(__file__).resolve().parent
GROUP_RUNS = ["trend_none", "ridge_c_loc", "lstm_conv_reg_full_attn_uslope_ndvi250s_c_loc_6m"]   # REF6 in app.js
VIEWS = {"eu": "Europe", "all": "all groups", "ours": "ours (AR / BR / DE)"}


def tables() -> dict:
    """Rows of the '## Test, all years, <view>' tables of the report."""
    md = (REPO_ROOT / "docs" / "cybench_baselines_world.md").read_text()
    out = {}
    for key, title in VIEWS.items():
        block = md.split(f"## Test, all years, {title}\n", 1)[1].split("\n## ", 1)[0]
        rows = []
        for line in block.splitlines():
            m = re.match(r"\| `(.+?)` \|(.*)\|$", line)
            if not m:
                continue
            c = [x.strip() for x in m.group(2).split("|")]
            num = lambda x: None if x in ("–", "nan") else float(x)   # noqa: E731
            d = re.match(r"(\S+) \((.+)\)", c[5])
            rows.append({"run": m.group(1), "group": num(c[1]), "cell": num(c[2]), "rrmse": c[3], "skill": c[7],
                         "yr": c[9], "dref": float(d.group(1)) if d else None, "better": d.group(2) if d else "–"})
        out[key] = rows
    return out


def groups() -> list[dict]:
    runs = cb.region_runs(load_paths()["work_dir"] / "cybench" / "baselines_world")
    res = {}
    for n in GROUP_RUNS:
        t = runs[n][runs[n]["role"] == "test"]
        if n == "trend_none":
            t = t.assign(pred=t["trend"])
        g, c = cb.region_cv_tables(t)
        cm = c.groupby(["crop", "country"])["r2"].median()
        res[n] = {(r.crop, r.country): [round(float(r.r2), 2), round(float(cm[(r.crop, r.country)]), 2)]
                  for r in g.itertuples()}
        size = t.groupby(["crop", "country"]).size()   # test region-years of the reference (last run)
    keys = sorted(res[GROUP_RUNS[0]], key=lambda k: -size[k])
    return [{"crop": k[0], "cc": k[1], "n": int(size[k]), **{n: res[n].get(k) for n in GROUP_RUNS}} for k in keys]


if __name__ == "__main__":
    D = {"tables": tables(), "runs": json.load(open(HERE / "runs_meta.json")), "groups": groups()}
    json.dump(D, open(sys.argv[1], "w"), ensure_ascii=False, separators=(",", ":"))
    print({k: len(v) for k, v in D["tables"].items()}, "runs", len(D["runs"]), "groups", len(D["groups"]))
