# CY-Bench Regionsmodelle (page parts)

German page on the world region models for the supervisors (claude.ai artifact 19Fo3zXRLoWXgMw8EEjqiE): reference
architecture, the ladder of kept steps, a ledger of every run (`runs_meta.json`: label, family, verdict chip, text;
edit by hand when a run is added or decided), a world map per run and the per-group dots. Needs the predictions in
`<work_dir>/cybench/baselines_world/` and `docs/cybench_baselines_world.md` (05_region_baselines.py). Run from a scratch directory (script paths relative to
this folder):

    source /scratch2/oscipal/cropyield/bin/activate
    python -I export_tables.py data.json                     # report medians, run list, per-group scores
    python -I export_map.py map_geo.json map_vals.json       # region polygons (Equal Earth) + per-region R² / skill
    python -I export_map.py - map_vals.json                  # values only, geometry unchanged
    python3 build.py                                         # -> cybench_models.html (parts read from this folder)

Publish `cybench_models.html` with the files `map_geo.json` and `map_vals.json`. The reference run is set in
`export_tables.py` (GROUP_RUNS) and `app.js` (REF6, STEPS); the facts and texts in `body.html`.
