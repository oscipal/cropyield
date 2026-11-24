"""Assemble the atlas page and preview files from the parts."""
import sys
h, b = open("head.html").read(), open("body.html").read()
d, c, yj = open("data.json").read(), open("cov.json").read(), open("yield.json").read()
s, cj, yjs = open("app.js").read(), open("cov.js").read(), open("yield.js").read()
for x in (d, c, yj):
    assert "</script" not in x and "NaN" not in x
html = (h + b + '<script type="application/json" id="atlas-data">' + d + '</script>\n<script type="application/json" id="atlas-cov">'
        + c + '</script>\n<script type="application/json" id="atlas-yield">' + yj + '</script>\n<script>\n' + s + '</script>\n<script>\n' + cj + '</script>\n<script>\n' + yjs + '</script>\n')
open("cybench_atlas.html", "w").write(html)
catcher = ("<script>window.addEventListener('error', function(e){ var d=document.createElement('pre'); d.style.cssText='position:absolute;top:0;"
           "left:0;background:#ff0;color:#000;font-size:22px;z-index:99;white-space:pre-wrap;width:1200px'; d.textContent='ERR: '+e.message+' @'+e.lineno; "
           "document.body.appendChild(d); });</script>")
for i, rep in enumerate(sys.argv[1:]):
    a, z = rep.split("=>")
    pv = html.replace(a, z) if a else html
    open(f"preview{i}.html", "w").write('<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                                         + catcher + '</head><body>' + pv + '</body></html>')
print(round(len(html) / 1e6, 2), "MB")
