"""Editable PowerPoint version of the A0 poster (user, 2026-12-06): outputs/poster/poster.pptx, one A0 portrait slide.

Boxes, all text and the two result tables are native PowerPoint objects in Arial (the font of the ETH template
docs/eth_pp_praesentation_template); the figures and the TikZ diagrams (model sketches, pretraining mapping,
fine-tuning chart, ETH logo, world map) are pictures cropped from a 250 dpi render of poster.pdf. Positions come from
poster.pdf itself: text blocks from `pdftotext -bbox-layout`, box outlines from the box colours in the render. So
build the LaTeX poster first; the text below is a copy of poster.tex and has to follow it when the text changes.

Needs python-pptx, which is not in the project venv:
    python3 -m venv /tmp/pptx_venv && /tmp/pptx_venv/bin/pip install python-pptx numpy
    /tmp/pptx_venv/bin/python scripts/poster/02_pptx.py
"""
from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Mm, Pt

OUT = Path(__file__).resolve().parents[2] / "outputs" / "poster"
DPI = 250
PX = DPI / 25.4                      # pixels per mm
FONT = "Arial"
INK, MUTED, FCOL, RCOL = "1A1A1A", "575757", "215CAF", "B7352D"
GREY, BLUE, WHITE = (242, 242, 242), (33, 92, 175), (255, 255, 255)
BODY, NOTE, LEAD, NOTE_LEAD = 21, 19, 26.5, 24       # pt, as \body / \note in poster.tex


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


class Poster:
    def __init__(self, pdf: Path, tmp: Path):
        subprocess.run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile", str(pdf), str(tmp / "render")], check=True)
        Image.MAX_IMAGE_PIXELS = None
        self.arr = np.asarray(Image.open(tmp / "render.png").convert("RGB")).astype(np.int16)
        self.tmp, self.n = tmp, 0
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Mm(841), Mm(1189)
        self.slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])   # blank

    # ---- geometry from the render
    def _same(self, x: int, y: int, col) -> bool:
        return bool(np.all(np.abs(self.arr[y, x] - np.array(col)) <= 3))

    def outline(self, x: float, y: float, col, edge: float) -> tuple[float, float, float, float]:
        """Rectangle (mm) of the box of colour col around the point (x, y), which must lie in its left padding;
        edge = mm below the top where the row to the right edge is clear of the rounded corner and of content."""
        px, py = int(x * PX), int(y * PX)
        t, b, l = py, py, px
        while self._same(px, t - 1, col):
            t -= 1
        while self._same(px, b + 1, col):
            b += 1
        while self._same(l - 1, py, col):
            l -= 1
        ry, r = t + int(edge * PX), px
        while self._same(r + 1, ry, col):
            r += 1
        return l / PX, t / PX, (r + 1) / PX, (b + 1) / PX

    # ---- shapes
    def rect(self, box, fill: str, radius: float = 0.0):
        x0, y0, x1, y1 = box
        shp = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                          Mm(x0), Mm(y0), Mm(x1 - x0), Mm(y1 - y0))
        if radius:
            shp.adjustments[0] = radius / min(x1 - x0, y1 - y0)
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
        shp.line.fill.background()
        shp.shadow.inherit = False
        return shp

    def picture(self, x0: float, y0: float, x1: float, y1: float, bg, name: str):
        """Crop the region (mm) from the render, trimmed to what differs from the background bg, and place it."""
        sub = self.arr[int(y0 * PX):int(y1 * PX), int(x0 * PX):int(x1 * PX)]
        ys, xs = np.nonzero(np.abs(sub - np.array(bg)).max(axis=2) > 12)
        pad = int(0.8 * PX)
        a, b = max(ys.min() - pad, 0), min(ys.max() + pad + 1, sub.shape[0])
        c, d = max(xs.min() - pad, 0), min(xs.max() + pad + 1, sub.shape[1])
        f = self.tmp / f"{name}.png"
        Image.fromarray(sub[a:b, c:d].astype(np.uint8)).save(f)
        pic = self.slide.shapes.add_picture(str(f), Mm(x0 + c / PX), Mm(y0 + a / PX), Mm((d - c) / PX), Mm((b - a) / PX))
        pic.name = name

    def text(self, x: float, y: float, w: float, paras, size: float = BODY, lead: float = LEAD, color: str = INK,
             bold: bool = False, align=PP_ALIGN.LEFT, gap: float = 0.0, h: float = 10.0, name: str | None = None):
        """Text box at (x, y) mm, width w mm; paras = list of strings with **bold** spans; gap = pt after a para."""
        tb = self.slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
        if name:
            tb.name = name
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        for i, para in enumerate([paras] if isinstance(paras, str) else paras):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment, p.line_spacing = align, Pt(lead)
            p.space_after = Pt(gap)
            for j, seg in enumerate(re.split(r"\*\*", para)):
                if not seg:
                    continue
                r = p.add_run()
                r.text = seg
                r.font.name, r.font.size, r.font.color.rgb = FONT, Pt(size), rgb(color)
                r.font.bold = bold or j % 2 == 1
        return tb

    def table(self, x: float, y: float, widths, rows, bold_row: int, rule_after: int | None = None):
        """Booktabs-like table: no fill, rules above, below the header and at the bottom (and after rule_after)."""
        n, m = len(rows), len(widths)
        gt = self.slide.shapes.add_table(n, m, Mm(x), Mm(y), Mm(sum(widths)), Mm(10.5 * n))
        tbl = gt.table
        tblpr = tbl._tbl.tblPr
        for k in ("firstRow", "bandRow"):
            tblpr.set(k, "0")
        sid = tblpr.find(qn("a:tableStyleId"))
        if sid is not None:
            sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # "No Style, No Grid"
        for j, w in enumerate(widths):
            tbl.columns[j].width = Mm(w)
        rules = {0, 1} | ({rule_after} if rule_after else set())
        for i, row in enumerate(rows):
            tbl.rows[i].height = Mm(10.5)
            for j, val in enumerate(row):
                cell = tbl.cell(i, j)
                cell.fill.background()
                cell.margin_left = cell.margin_right = Mm(2.2)
                cell.margin_top = cell.margin_bottom = Mm(0.8)
                cell.text_frame.paragraphs[0].alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                r = cell.text_frame.paragraphs[0].add_run()
                r.text = val
                r.font.name, r.font.size, r.font.color.rgb = FONT, Pt(BODY), rgb(INK)
                r.font.bold = i == bold_row
                tcpr = cell._tc.get_or_add_tcPr()
                pos = 0                                            # borders come before the cell fill in tcPr
                for side, on in (("a:lnT", i in rules), ("a:lnB", i + 1 == n)):
                    if not on:
                        continue
                    ln = tcpr.makeelement(qn(side), {"w": str(int(Pt(1.6 if i in (0, n - 1) else 0.9))), "cmpd": "sng"})
                    fill = ln.makeelement(qn("a:solidFill"), {})
                    clr = fill.makeelement(qn("a:srgbClr"), {"val": INK})
                    fill.append(clr)
                    ln.append(fill)
                    tcpr.insert(pos, ln)
                    pos += 1


def blocks(pdf: Path) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Text blocks of the PDF in reading order: (words, bounding box in mm)."""
    html = subprocess.run(["pdftotext", "-bbox-layout", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    out = []
    for attrs, body in re.findall(r"<block (xMin=[^>]*)>(.*?)</block>", html, re.S):
        x0, y0, x1, y1 = [float(v) * 25.4 / 72 for v in re.findall(r'"([\d.]+)"', attrs)]
        out.append((" ".join(re.findall(r">([^<]+)</word>", body)), (x0, y0, x1, y1)))
    return out


def main() -> None:
    pdf = OUT / "poster.pdf"
    bl = blocks(pdf)

    def at(start: str, after: float = 0.0) -> tuple[float, float]:
        """(x, y) of the first block starting with `start` below y = after; y lifted to the top of the line."""
        for k, (x0, y0, _, _) in bl:
            if k.startswith(start) and y0 > after:
                return x0, y0 - 1.2
        raise KeyError(start)

    with tempfile.TemporaryDirectory() as tmp:
        P = Poster(pdf, Path(tmp))
        # ---- boxes (outline from the render; the left column of each box holds the probe point)
        title = P.outline(25, 40, BLUE, 3)
        P.rect(title, "215CAF")
        for name, (x, y) in {"motivation": (26, 120), "evaluation": (26, 215), "field": (26, 310), "region": (433, 310),
                             "pretraining": (26, 875), "discussion": (26, 1056), "conclusion": (433, 1056)}.items():
            P.rect(P.outline(x, y, GREY, 5), "F2F2F2", radius=4).name = name
        for y in (1076, 1104, 1133):                      # white cards
            for x in (36, 443):
                P.rect(P.outline(x, y, WHITE, 1.5), "FFFFFF", radius=2)

        # ---- pictures: logo, map, figures and diagrams
        P.picture(490, 18, 700, 60, WHITE, "eth_logo")
        P.picture(490, 60, 825, 200, WHITE, "map")
        for col, x0, x1 in (("field", 25, 412), ("region", 432, 816)):
            P.picture(x0, 405, x1, 498, GREY, f"{col}_data_preparation")
            P.picture(x0, 537, x1, 656, GREY, f"{col}_model")
        P.picture(25, 673, 412, 782, GREY, "field_maps")
        P.picture(432, 673, 816, 776, GREY, "region_maps")
        P.picture(25, 890, 482, 1000, GREY, "pretraining_mapping")
        P.picture(485, 889, 816, 971, GREY, "finetuning_chart")

        # ---- header
        x, y = at("Deep Learning")
        P.text(x, y, title[2] - x - 10, "Deep Learning-based Crop Yield Prediction", size=52, lead=60, color="FFFFFF",
               bold=True, name="title")
        x, y = at("[First Last")
        P.text(x, y, 300, ["**[First Last, First Last]**", "[Function / affiliation]", "[DD Month YYYY, Place]"],
               size=26, lead=32, color="FFFFFF", name="authors")
        P.text(620, at("Institute of")[1], 201, ["Institute of Geodesy", "and Photogrammetry"], size=24, lead=29,
               align=PP_ALIGN.RIGHT, name="organisational unit")

        # ---- motivation, evaluation
        for head in ("Motivation", "Evaluation", "Pretraining on districts", "Discussion", "Conclusion"):
            x, y = at(head)
            P.text(x, y - 1, 400, head if head != "Pretraining on districts" else
                   "Pretraining on districts, fine-tuning on fields", size=38, lead=44, bold=True)
        x, y = at("Predicting yield")
        P.text(x, y, 437, [
            "Predicting yield from satellites at the scale of single fields needs labels at that scale, and they are "
            "scarce: combine-harvester yield maps exist for a few thousand field-years. Yield statistics of "
            "administrative districts are plentiful (CY-Bench collects two decades for 43 countries) but say nothing "
            "about single fields.",
            "A Sentinel-2 model is trained on field yield maps (YieldSAT, SwissYield), a second model on district "
            "statistics (CY-Bench), and a third experiment tests whether pretraining on the districts helps the field "
            "model."], gap=8)
        x, y = at("Cross-validation")
        P.text(x, y, 218, "Cross-validation, leave-one-year-out: each year is held out once, so the models are tested "
               "on years they have never seen.")
        # three label-over-definition columns (0.215 of the box width each in poster.tex)
        for label, definition in (
                ("within-year R²", "Among the fields (or districts) of one crop, country and year: does the model "
                                   "tell the good fields from the poor ones?"),
                ("group R²", "Among all held-out years of one crop and country: also counts whether good and poor "
                             "years are hit. 1 = perfect, 0 = no better than the mean."),
                ("rRMSE", "Root-mean-square error in % of the group's mean yield: the typical size of a miss. Lower "
                          "is better.")):
            x, y = at(label)
            P.text(x, y, 167, f"**{label}**")
            P.text(x, y + LEAD * 25.4 / 72 + 1, 167, definition)

        # ---- the two columns
        heads = {"field": ("Field model: YieldSAT + SwissYield", FCOL), "region": ("Region model: CY-Bench", RCOL)}
        for col, (head, c) in heads.items():
            x0 = 33.0 if col == "field" else 440.5
            P.text(x0, at(head.split(":")[0], 300)[1] - 1, 367, head, size=38, lead=44, bold=True, color=c)
            for k, sec in enumerate(("Dataset", "Data preparation", "Inputs and model", "Results"), 1):
                y = [v[1] for kk, v in bl if kk.startswith(f"{k} {sec}") and abs(v[0] - x0) < 2][0] - 1.2
                P.text(x0, y, 367, f"{k}  {sec}", size=27, lead=32, bold=True, color=c)
        texts = {
            (33.0, "Combine-harvester"): "Combine-harvester yield maps of YieldSAT (Miranda et al., 2026) and SwissYield: "
            "2,246 field-years of 1,226 fields on 85 farms in five countries, 2016–2025; soybean, corn, wheat and "
            "rapeseed; 12.4 million 10 m pixels.",
            (440.5, "Official maize"): "Official maize and wheat yields per administrative district from CY-Bench: after "
            "cleaning 228,765 district-years in 43 countries, 2002–2023 (maize 8,938 districts, wheat 5,029).",
            (33.0, "Sentinel-2 passes"): "Sentinel-2 passes every few days, but clouds often hide the field. Per 30-day "
            "window the scene with the fewest cloud pixels is kept, and clouds and shadows are masked per pixel; a "
            "window without a clear view stays empty.",
            (440.5, "Kept:"): "Kept: district-years with satellite and weather inputs, 2002–2023. Dropped: zero and "
            "implausible yields. In five crop × country groups the yields lag one year behind; they were shifted back.",
            (33.0, "An LSTM"): "An LSTM reads each pixel’s series in 30-day steps and predicts the pixel yield; the field "
            "yield is the mean over the pixels. Five networks averaged; one model per held-out year 2018–2023.",
            (440.5, "The network reads"): "The network reads 510 days per district and predicts the deviation from the "
            "district’s yield trend. One model for all 43 countries, three networks averaged; one model per held-out "
            "year 2002–2023.",
        }
        for (x0, start), t in texts.items():
            P.text(x0, at(start)[1], 368, t)
        x, y = at("Each year 2018")
        P.text(x, y, 368, "Each year 2018–2023 held out once; median over 9 country × crop groups (within a year: 44 "
               "group-years). A perfect forecast of each year’s mean would reach a group R² of 0.25.",
               size=NOTE, lead=NOTE_LEAD, color=MUTED)
        x, y = at("Each year held out once")
        P.text(x, y, 368, "Each year held out once; median over 27 country × crop groups.", size=NOTE, lead=NOTE_LEAD,
               color=MUTED)
        # column edges halfway between the LaTeX columns (pdftotext word positions)
        P.table(88.9, at("group R²", 780)[1] - 1.8, [131.8, 33.0, 61.0, 29.9], [
            ["", "group R²", "within-year R²", "rRMSE"],
            ["Field model", "0.33", "0.17", "23 %"],
            ["Baseline (mean of the training years)", "−0.16", "−0.40", "34 %"]], bold_row=1)
        P.table(518.5, at("Europe, 2002")[1] - 1.8, [87.6, 37.8, 56.2, 29.9], [
            ["Europe, 2002–2023", "group R²", "within-year R²", "rRMSE"],
            ["Region model", "0.64", "0.53", "13 %"],
            ["Baseline (district trend)", "0.45", "0.36", "17 %"]], bold_row=1)

        # ---- pretraining
        x, y = at("Pretrained weights")
        P.text(x, y, 318, "Pretrained weights start the pixel model. With the same inputs, pretraining raises the "
               "medians but wins only 5 of 9 crop × country groups. With the 12 Sentinel-2 bands, the model from "
               "scratch is better (6 of 9 groups, within the year 0.11 vs −0.02). So far, pretraining does not help.")
        x, y = at("Still to do")
        P.text(x, y, 776, "**Still to do: harmonization.** The two models differ in sensor and resolution (MODIS 250 m "
               "vs Sentinel-2 10 m), in the weather source (AgERA5 vs ERA5-Land) and in the target (deviation from a "
               "trend vs absolute yield); soybean, rapeseed, Uruguay and Switzerland are new to the network.")

        # ---- discussion and conclusion cards: number / keyword (+ what it is) | statement
        cards = [
            ("0.17", "within-year R², fields", FCOL, "Sentinel-2 tells good fields from poor ones",
             "**Sentinel-2 tells good fields from poor ones**, in years the model has never seen. The mean of the "
             "training years reaches −0.40."),
            ("0.53", "within-year R², districts", RCOL, "One model for 43",
             "**One model for 43 countries ranks districts within a year.** The district trend reaches 0.36 (Europe)."),
            ("3 of 9", "groups helped by pretraining", INK, "Inputs matter",
             "**Inputs matter more than pretraining.** The 12 Sentinel-2 bands lift both fine-tuned models; with them, "
             "pretraining helps in only 3 of 9 crop × country groups."),
            ("Fields", "", FCOL, "Sentinel-2 predicts",
             "**Sentinel-2 predicts field yields in years the model has never seen**, beyond the year mean."),
            ("Districts", "", RCOL, "A single model",
             "**A single model for all CY-Bench countries** beats the district trend in years it has never seen."),
            ("Transfer", "", INK, "District statistics",
             "**District statistics do not help the field model yet.** Harmonized inputs and targets come first."),
        ]
        for key, cap, c, start, statement in cards:
            sx, sy = at(start, 1060)
            kx, ky = at(key, 1060)
            P.text(kx, ky, 70, key, size=30, lead=33, bold=True, color=c)
            if cap:
                P.text(kx, ky + 13.6, 62, cap, size=17, lead=20, color=MUTED)
            P.text(sx, sy, 276, statement)

        P.prs.core_properties.title = "Deep Learning-based Crop Yield Prediction"
        P.prs.save(OUT / "poster.pptx")
    print(f"wrote {OUT / 'poster.pptx'}")


if __name__ == "__main__":
    main()
