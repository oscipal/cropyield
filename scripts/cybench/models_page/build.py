"""Assemble the models page: head.html + body.html + app.js (next to this script) + data.json (current directory, as
const D) -> cybench_models.html in the current directory. map_geo.json and map_vals.json are published next to it as
files (the page fetches them)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = open("data.json").read()
assert "</script" not in d and "NaN" not in d
part = lambda n: (HERE / n).read_text()   # noqa: E731
html = part("head.html") + part("body.html") + "<script>\nconst D = " + d + ";\n" + part("app.js") + "</script>\n"
open("cybench_models.html", "w").write(html)
print(round(len(html) / 1e6, 2), "MB")
