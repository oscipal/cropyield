# CY-Bench Atlas (page parts)

German overview page of the CY-Bench data for the supervisors (claude.ai artifact RKSfY5RHEUCASwme7DU6Km). Needs the
outputs of `scripts/cybench/06`–`11` in `<work_dir>/cybench/`. Build in a scratch directory (copy these files there):

    source /scratch2/oscipal/cropyield/bin/activate
    python -I export.py data.json         # groups, shifts, FAOSTAT, odd years
    python -I export_cov.py cov.json      # region polygons, per-region attributes, group x year heatmap (~20 s)
    python -I export_yield.py yield.json  # yield distributions, error-gallery series
    python3 build.py                      # -> cybench_atlas.html (head.html + body.html + data + app.js / cov.js / yield.js)
