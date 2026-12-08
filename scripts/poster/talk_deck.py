"""Helpers for the talks in the ETH template (scripts/poster/03_talk_pptx.py, 04_talk_long_pptx.py): the template
opened without its example slides, PDF figures as trimmed PNGs, and a Deck that adds native PowerPoint text, boxes,
tables and charts while drawing a rough PIL preview of each slide (LibreOffice crashes on this machine; Liberation
Sans has the Arial metrics). The preview warns when a text box overflows.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_LABEL_POSITION
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Mm, Pt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs" / "poster"
TEMPLATE = REPO / "docs" / "eth_pp_praesentation_template" / "ohne_klassifizierungsvermerk" / \
    "eth_pp_praesentation_ohne_klassifizierung.potx"
FONT = "Arial"
INK, MUTED, FCOL, RCOL, GREY = "1A1A1A", "575757", "215CAF", "B7352D", "F2F2F2"
UNIT = "Institute of Geodesy and Photogrammetry"
K = 8                                  # preview pixels per mm
PT = 25.4 / 72                         # mm per pt
LIB = Path("/usr/share/fonts/truetype/liberation")


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def template() -> Presentation:
    """The .potx opened as a presentation (only the content type of the main part differs)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(TEMPLATE) as zin, zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "[Content_Types].xml":
                data = data.replace(b"presentationml.template.main+xml", b"presentationml.presentation.main+xml")
            zout.writestr(item, data)
    prs = Presentation(buf)
    ids = prs.slides._sldIdLst
    for sid in list(ids):                                      # drop the 19 example slides
        prs.part.drop_rel(sid.get(qn("r:id")))
        ids.remove(sid)
    return prs


# ---- figures
def pdf_png(pdf: Path, out: Path, clip=None, dpi: int = 300, bg=None) -> Path:
    """Render (a clip in pt of) a PDF page to a PNG trimmed to its content; bg = colour made transparent."""
    page = pymupdf.open(pdf)[0]
    pix = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(*clip) if clip else None, alpha=bg is None)
    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n).copy()
    if bg is not None:
        alpha = np.where(np.abs(arr[..., :3].astype(int) - bg).max(axis=2) <= 4, 0, 255).astype(np.uint8)
        arr = np.dstack([arr[..., :3], alpha])
    ys, xs = np.nonzero(arr[..., 3] > 8)
    pad = int(dpi / 25.4)
    arr = arr[max(ys.min() - pad, 0):ys.max() + pad + 1, max(xs.min() - pad, 0):xs.max() + pad + 1]
    Image.fromarray(arr, "RGBA").save(out)
    return out


# ---- deck with a rough preview
class Deck:
    def __init__(self):
        self.prs = template()
        self.layouts = {lay.name: lay for lay in self.prs.slide_layouts}
        self.media = {}
        with zipfile.ZipFile(TEMPLATE) as z:                   # ETH logos for the preview
            for name in ("image1.png", "image5.png"):
                self.media[name] = Image.open(io.BytesIO(z.read(f"ppt/media/{name}"))).convert("RGBA")
        self.previews: list[Image.Image] = []

    # preview helpers
    @staticmethod
    def font(size: float, bold: bool = False):
        return ImageFont.truetype(str(LIB / f"LiberationSans-{'Bold' if bold else 'Regular'}.ttf"), int(size * PT * K))

    def _box(self, x, y, w, h, fill, radius=0.0):
        d = ImageDraw.Draw(self.img)
        r = [x * K, y * K, (x + w) * K, (y + h) * K]
        if radius:
            d.rounded_rectangle(r, radius * K, fill="#" + fill)
        else:
            d.rectangle(r, fill="#" + fill)

    def _lines(self, paras, size, w, bullet):
        """Wrap paragraphs of (text, bold) runs to width w mm -> per paragraph a list of lines of (word, bold)."""
        out = []
        for runs in paras:
            words = [(wd, b) for t, b in runs for wd in t.split(" ") if wd]
            lines, cur, cw = [], [], 0.0
            avail = w - (bullet * 5.5)
            for wd, b in words:
                ww = self.font(size, b).getlength(wd + " ") / K
                if cur and cw + ww - self.font(size, b).getlength(" ") / K > avail:
                    lines.append(cur)
                    cur, cw = [], 0.0
                cur.append((wd, b))
                cw += ww
            lines.append(cur)
            out.append(lines)
        return out

    # slides
    def slide(self, layout: str, title: str | None = None, notes: str = ""):
        s = self.prs.slides.add_slide(self.layouts[layout])
        for ph in list(s.placeholders):
            if ph.placeholder_format.type in (18, 7):          # picture / content placeholders: not used
                ph._element.getparent().remove(ph._element)
        self.s = s
        self.img = Image.new("RGB", (int(338.67 * K), int(190.5 * K)), "white")
        self.previews.append(self.img)
        s.notes_slide.notes_text_frame.text = notes
        if layout == "Inhalt":
            s.shapes.title.text = title
            self.preview_text(20, 7, 298, 25, [[(title, False)]], 26, INK, anchor="b")
            for ph in self.layouts[layout].placeholders:       # footer, date, slide number as in the template
                idx = ph.placeholder_format.idx
                if idx not in (10, 11, 12):
                    continue
                new = s.shapes.clone_placeholder(ph)
                p = s.placeholders[idx].text_frame.paragraphs[0]
                if idx == 11:
                    p.text = UNIT
                else:
                    fld = p._p.makeelement(qn("a:fld"), {"id": "{5ACA52AF-F19D-405C-AD5F-7D94B96A5CC3}" if idx == 12
                                                         else "{D5CE5686-0170-47AF-9B8A-7DF387E652FA}",
                                                         "type": "slidenum" if idx == 12 else "datetime1"})
                    t = fld.makeelement(qn("a:t"), {})
                    t.text = str(len(self.prs.slides)) if idx == 12 else "07.12.26"
                    fld.append(t)
                    p._p.append(fld)
            self.preview_text(60, 181, 150, 6, [[(UNIT, False)]], 8, INK)
            self.preview_text(309, 181, 9, 6, [[(str(len(self.prs.slides)), False)]], 8, INK)
            self.img.paste(self.media["image5.png"].resize((27 * K, 4 * K)), (20 * K, 181 * K), self.media["image5.png"].resize((27 * K, 4 * K)))
        return s

    def preview_text(self, x, y, w, h, paras, size, color, align="l", anchor="t", bullet=False, gap=0.0,
                     colors=None, name=""):
        lines = self._lines(paras, size, w, bullet)
        lh = size * PT * 1.2
        total = sum(len(ls) * lh for ls in lines) + gap * PT * (len(lines) - 1)
        if total > h + 0.5:
            print(f"  WARN overflow slide {len(self.previews)} '{name or paras[0][0][0][:30]}': {total:.1f} > {h:.1f} mm")
        cy = y + {"t": 0, "m": (h - total) / 2, "b": h - total}[anchor]
        d = ImageDraw.Draw(self.img)
        for k, ls in enumerate(lines):
            col = "#" + (colors[k] if colors else color)
            for j, line in enumerate(ls):
                lw = sum(self.font(size, b).getlength(wd + " ") for wd, b in line) / K
                cx = x + (bullet * 5.5) + {"l": 0, "c": (w - lw) / 2, "r": w - lw}[align]
                if bullet and j == 0:
                    d.text((x * K, cy * K), "•", font=self.font(size), fill=col)
                for wd, b in line:
                    d.text((cx * K, cy * K), wd, font=self.font(size, b), fill=col)
                    cx += self.font(size, b).getlength(wd + " ") / K
                cy += lh
            cy += gap * PT

    def text(self, x, y, w, h, paras, size=16, color=INK, bold=False, align="l", anchor="t", bullet=False,
             gap=0.0, colors=None, name=""):
        """Text box; paras = strings with **bold** spans; colors = one colour per paragraph (optional)."""
        paras = [paras] if isinstance(paras, str) else paras
        runs = [[(seg, bold or i % 2 == 1) for i, seg in enumerate(re.split(r"\*\*", p)) if seg] for p in paras]
        tb = self.s.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        for k, para in enumerate(runs):
            p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align]
            p.space_after = Pt(gap)
            if bullet:
                ppr = p._p.get_or_add_pPr()
                ppr.set("marL", str(int(Mm(5.5))))
                ppr.set("indent", str(-int(Mm(5.5))))
                bu = ppr.makeelement(qn("a:buChar"), {"char": "•"})
                ppr.append(bu)
            for seg, b in para:
                r = p.add_run()
                r.text = seg
                r.font.name, r.font.size, r.font.bold = FONT, Pt(size), b
                r.font.color.rgb = rgb(colors[k] if colors else color)
        self.preview_text(x, y, w, h, runs, size, color, align, anchor, bullet, gap, colors, name)
        return tb

    def rect(self, x, y, w, h, fill, radius=0.0):
        shp = self.s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                      Mm(x), Mm(y), Mm(w), Mm(h))
        if radius:
            shp.adjustments[0] = radius / min(w, h)
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        shp.line.fill.background()
        shp.shadow.inherit = False
        self._box(x, y, w, h, fill, radius)
        return shp

    def arrow(self, x, y, w, h, fill):
        shp = self.s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Mm(x), Mm(y), Mm(w), Mm(h))
        shp.adjustments[0], shp.adjustments[1] = 0.62, 0.45      # shaft share of the height, head length / height
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        shp.line.fill.background()
        shp.shadow.inherit = False
        head = 0.45 * h
        body = 0.62 * h
        pts = [(x, y + (h - body) / 2), (x + w - head, y + (h - body) / 2), (x + w - head, y), (x + w, y + h / 2),
               (x + w - head, y + h), (x + w - head, y + (h + body) / 2), (x, y + (h + body) / 2)]
        ImageDraw.Draw(self.img).polygon([(px * K, py * K) for px, py in pts], fill="#" + fill)

    def picture(self, path: Path, x, y, w=None, h=None):
        im = Image.open(path)
        if w is None:
            w = h * im.width / im.height
        if h is None:
            h = w * im.height / im.width
        self.s.shapes.add_picture(str(path), Mm(x), Mm(y), Mm(w), Mm(h))
        small = im.convert("RGBA").resize((int(w * K), int(h * K)), Image.LANCZOS)
        self.img.paste(small, (int(x * K), int(y * K)), small)
        return w, h

    def table(self, x, y, widths, rows, size=12, row_h=7.5, bold_col0=False):
        """Plain table: header row bold, thin rules under the header and at the bottom, first column left."""
        n, m = len(rows), len(widths)
        tbl = self.s.shapes.add_table(n, m, Mm(x), Mm(y), Mm(sum(widths)), Mm(row_h * n)).table
        tblpr = tbl._tbl.tblPr
        for k in ("firstRow", "bandRow"):
            tblpr.set(k, "0")
        sid = tblpr.find(qn("a:tableStyleId"))
        if sid is not None:
            sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # "No Style, No Grid"
        d = ImageDraw.Draw(self.img)
        for j, w in enumerate(widths):
            tbl.columns[j].width = Mm(w)
        for i, row in enumerate(rows):
            tbl.rows[i].height = Mm(row_h)
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.fill.background()
                cell.margin_left = cell.margin_right = Mm(1.5)
                cell.margin_top = cell.margin_bottom = Mm(0.5)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = p.add_run()
                r.text = val
                bold = i == 0 or (bold_col0 and j == 0)
                r.font.name, r.font.size, r.font.color.rgb, r.font.bold = FONT, Pt(size), rgb(INK), bold
                tcpr = cell._tc.get_or_add_tcPr()
                pos = 0
                for side, on in (("a:lnT", i == 1), ("a:lnB", i == n - 1)):
                    if on:
                        ln = tcpr.makeelement(qn(side), {"w": str(int(Pt(0.75))), "cmpd": "sng"})
                        fill = ln.makeelement(qn("a:solidFill"), {})
                        fill.append(fill.makeelement(qn("a:srgbClr"), {"val": INK}))
                        ln.append(fill)
                        tcpr.insert(pos, ln)
                        pos += 1
                cx = x + sum(widths[:j])
                f = self.font(size, bold)
                tw = f.getlength(val) / K
                if tw > widths[j] - 3:
                    print(f"  WARN table cell too wide: '{val}' {tw:.1f} > {widths[j] - 3:.1f} mm")
                tx = cx + 1.5 if j == 0 else cx + (widths[j] - tw) / 2
                d.text((tx * K, (y + i * row_h + (row_h - size * PT * 1.15) / 2) * K), val, font=f, fill="#" + INK)
            if i in (0, n - 1):
                yy = (y + (i + 1) * row_h) * K
                d.line([(x * K, yy), ((x + sum(widths)) * K, yy)], fill="#" + INK, width=2)

    def title_slide(self, title: str, subtitle: str, notes: str = ""):
        """Layout "Titelfolie 03": title + subtitle in white on the ETH-blue block, author lines as placeholders."""
        s = self.slide("Titelfolie 03", notes=notes)
        s.shapes.title.text_frame.text = title
        r = s.shapes.title.text_frame.add_paragraph().add_run()
        r.text = subtitle
        r.font.size, r.font.bold = Pt(24), False
        body = [ph for ph in s.placeholders if ph.placeholder_format.idx == 13][0].text_frame
        body.text = "[First Last]"
        body.paragraphs[0].runs[0].font.bold = True
        for line in ("[Function / affiliation]", "[DD Month YYYY, Place]"):
            body.add_paragraph().text = line
        [ph for ph in s.placeholders if ph.placeholder_format.idx == 16][0].text_frame.text = UNIT
        self._box(20, 28, 298, 146, FCOL)
        logo = self.media["image1.png"].resize((49 * K, 8 * K))
        self.img.paste(logo, (20 * K, 10 * K), logo)
        self.preview_text(30, 61, 253, 40, [[(title, False)]], 36, "FFFFFF")
        self.preview_text(30, 79, 253, 20, [[(subtitle, False)]], 24, "FFFFFF")
        self.preview_text(30, 117, 240, 28, [[("[First Last]", True)], [("[Function / affiliation]", False)],
                                             [("[DD Month YYYY, Place]", False)]], 18, "FFFFFF")
        self.preview_text(269, 9, 50, 10, [[(UNIT, False)]], 11.5, INK, anchor="b")
        return s

    def tag(self, label: str, color: str):
        """Small section label at the top right of a content slide."""
        self.text(218, 9, 100, 6, label, 12, color, bold=True, align="r")

    def bars(self, x, y, w, h, cats, series, lo, hi, size=12, fmt="0.00", gap=60, label_w=None, ref=None,
             point_colors=None):
        """Native horizontal bar chart, categories top to bottom; series = [(name, colour, values)], value axis lo..hi
        (hidden: every bar carries its value). A legend on top when there are several series. ref = (value, label):
        dashed reference line, drawn as a native line over the plot. label_w = mm reserved for the category labels
        (the preview assumes the same plot geometry). point_colors = one colour per category (single series only)."""
        cd = CategoryChartData()
        cd.categories = cats
        for name, _, vals in series:
            cd.add_series(name, vals)
        gf = self.s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Mm(x), Mm(y), Mm(w), Mm(h), cd)
        ch = gf.chart
        ch.font.size, ch.font.name = Pt(size), FONT
        ch.font.color.rgb = rgb(INK)
        legend = len(series) > 1
        ch.has_legend = legend
        if legend:
            ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
            ch.legend.font.size = Pt(size)
        plot = ch.plots[0]
        plot.gap_width, plot.overlap = gap, 0
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format, dl.number_format_is_linked = fmt, False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
        dl.font.size = Pt(size)
        for ser, (_, col, _) in zip(plot.series, series):
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = rgb(col)
            ser.invert_if_negative = False
        if point_colors:
            for i, col in enumerate(point_colors):
                pt = plot.series[0].points[i]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = rgb(col)
        cat = ch.category_axis
        cat.reverse_order = True
        cat.tick_label_position = XL_TICK_LABEL_POSITION.LOW
        cat.has_major_gridlines = False
        cat.format.line.color.rgb = rgb("8C8C8C")
        cat.tick_labels.font.size = Pt(size)
        val = ch.value_axis
        val.minimum_scale, val.maximum_scale = lo, hi
        val.has_major_gridlines = False
        val.visible = False
        # manual plot area: category labels in the first label_w mm, legend row on top
        lw = label_w if label_w is not None else max(self.font(size).getlength(c) for c in cats) / K + 3
        top = 8 if legend else 1
        px0, pw, py0, ph = x + lw, w - lw - 1, y + top, h - top - 1
        plot_area = ch._chartSpace.chart.plotArea
        layout = plot_area.find(qn("c:layout"))
        if layout is None:
            layout = plot_area.makeelement(qn("c:layout"), {})
            plot_area.insert(0, layout)
        ml = layout.makeelement(qn("c:manualLayout"), {})
        for tag_, v in (("layoutTarget", "inner"), ("xMode", "edge"), ("yMode", "edge"), ("x", (px0 - x) / w),
                        ("y", (py0 - y) / h), ("w", pw / w), ("h", ph / h)):
            e = ml.makeelement(qn(f"c:{tag_}"), {"val": str(v)})
            ml.append(e)
        layout.append(ml)
        # preview
        d = ImageDraw.Draw(self.img)
        X = lambda v: (px0 + (v - lo) / (hi - lo) * pw) * K          # noqa: E731
        f = self.font(size)
        if legend:
            lx = x + lw
            for name, col, _ in series:
                d.rectangle([lx * K, (y + 2) * K, (lx + 3) * K, (y + 5) * K], fill="#" + col)
                d.text(((lx + 4) * K, (y + 1.6) * K), name, font=f, fill="#" + INK)
                lx += 8 + f.getlength(name) / K
        n, m = len(cats), len(series)
        band = ph / n
        bh = band / (m + gap / 100)
        for i, c in enumerate(cats):
            cy = py0 + i * band
            d.text(((px0 - 1.5) * K - f.getlength(c), (cy + band / 2 - size * PT * 0.6) * K), c, font=f, fill="#" + INK)
            for j, (_, col, vals) in enumerate(series):
                v = vals[i]
                if v is None:
                    continue
                by = cy + (gap / 200) * bh + j * bh
                a, b = sorted((X(0), X(v)))
                d.rectangle([a, by * K, b, (by + bh * 0.95) * K], fill="#" + (point_colors[i] if point_colors else col))
                t = format(v, "." + str(fmt.count("0") - 1) + "f") if "." in fmt else str(v)
                t = t.replace("-", "−")
                tx = b + 1.0 * K if v >= 0 else a - 1.0 * K - f.getlength(t)
                d.text((tx, (by + bh / 2 - size * PT * 0.6) * K), t, font=f, fill="#" + INK)
        d.line([(X(0), py0 * K), (X(0), (py0 + ph) * K)], fill="#8C8C8C", width=2)
        if ref is not None:
            v, lab = ref
            ln = self.s.shapes.add_connector(1, Mm((X(v)) / K), Mm(py0), Mm(X(v) / K), Mm(py0 + ph))
            ln.line.color.rgb = rgb(INK)
            ln.line.width = Pt(1.25)
            ln.line.dash_style = 4                                  # dash
            for yy in range(int(py0 * K), int((py0 + ph) * K), 24):
                d.line([(X(v), yy), (X(v), yy + 12)], fill="#" + INK, width=3)
            self.text(X(v) / K - 30, py0 + ph + 0.5, 60, 6, lab, size - 1, INK, align="c", name="ref label")
        return gf

    def save(self, path: Path, preview_dir: Path):
        self.prs.save(path)
        preview_dir.mkdir(exist_ok=True)
        for i, im in enumerate(self.previews, 1):
            im.save(preview_dir / f"slide{i}.png")
        print(f"wrote {path} and {len(self.previews)} previews in {preview_dir}")
