"""Three-minute talk (user, 2026-12-07): title + 3 content slides in the ETH template -> outputs/poster/talk.pptx.

Story (user): intro = why it matters and what is missing in existing work; approach = region model and field model
(+ the pretraining bridge); results and discussion on one slide. Numbers as on the poster (test scores, leave-one-year-
out CV): fields cv_1d_aug_latlon_fz, districts the Europe region model, fine-tuning docs/results_cv_cybench.md. The
spoken text is in the speaker notes. Text, boxes and the table are native PowerPoint objects; the figures come from
outputs/poster/figures/*.pdf and the two model diagrams are crops of outputs/poster/poster.pdf (build the poster first).

LibreOffice crashes on this machine, so the script also writes a rough PIL preview per slide (Liberation Sans =
Arial metrics) to outputs/poster/talk_preview/ and warns when a text box overflows.

Needs python-pptx and pymupdf, which are not in the project venv:
    python3 -m venv /tmp/pptx_venv && /tmp/pptx_venv/bin/pip install python-pptx pymupdf numpy
    /tmp/pptx_venv/bin/python scripts/poster/03_talk_pptx.py
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image

from talk_deck import FCOL, GREY, INK, MUTED, OUT, RCOL, Deck, pdf_png


def figures(tmp: Path) -> dict[str, Path]:
    fig, poster = OUT / "figures", OUT / "poster.pdf"
    grey = (242, 242, 242)                                     # box colour of the poster columns
    return {
        "map": pdf_png(fig / "map.pdf", tmp / "map.png"),
        "region_map": pdf_png(fig / "region_maps.pdf", tmp / "region_map.png", clip=(0, 0, 203.4, 168.5)),
        "field_map": pdf_png(fig / "field_maps.pdf", tmp / "field_map.png", clip=(202.3, 0, 404.7, 180.5)),
        # model diagrams of the poster's step 3 (positions in pt from the text of poster.pdf)
        "field_model": pdf_png(poster, tmp / "field_model.png", clip=(80, 1521, 1180, 1865), bg=grey),
        "region_model": pdf_png(poster, tmp / "region_model.png", clip=(1235, 1521, 2330, 1865), bg=grey),
    }


# ---- speaker notes (about 440 words, ~3 min at 140-150 words per minute)
NOTES = {
    "title": "Predicting crop yield from satellites: from district statistics down to single fields.",
    "intro": (
        "Yield forecasts matter: early-warning systems for food security and crop insurance rely on them, and "
        "farmers need them per field. Sentinel-2 sees every field every few days at 10 metres.\n\n"
        "In practice there are three problems. First, field labels are scarce: field yields come from "
        "combine-harvester maps, which are mostly private and noisy. Second, the data that is plentiful is coarse: "
        "CY-Bench has two decades of official statistics for 43 countries, the pink areas on the map, but one number "
        "per district: about a hundred times more data than the fields. Third, evaluation is often "
        "too optimistic: random pixel splits give R² up to 0.88; with whole years held out, the same kind of model "
        "drops to 0.4 or below zero.\n\n"
        "So my questions: can we predict yield in years a model has never seen, for districts and for fields? And "
        "can the plentiful district data help the scarce field data?"),
    "approach": (
        "I built two models. On the left, the region model reads 510 days of MODIS NDVI and weather per district "
        "and predicts how far this year's yield deviates from the district's long-term trend. One model for all 43 "
        "countries. The statistics needed cleaning first: in five crop-country groups they were one year off.\n\n"
        "On the right, the field model: for each 10-metre pixel, the clearest Sentinel-2 scene per 30-day window, "
        "clouds masked. An LSTM reads that series and predicts the pixel yield; the field yield is the mean of its "
        "pixels.\n\n"
        "The bridge: I pretrain the network on the districts and fine-tune it on the field pixels. Everything is "
        "tested leave-one-year-out: each year is held out once."),
    "results": (
        "The key score is within-year R²: in a year the model has never seen, does it rank the good and the poor "
        "fields, or districts, correctly?\n\n"
        "Districts: 0.53 in Europe, against 0.36 for the trend alone. One model for all countries beats the trend."
        "\n\n"
        "Fields: 0.17. The average of past years gives minus 0.40. So Sentinel-2 does tell good from poor fields in "
        "unseen years, but the signal is modest: the harvester labels are noisy, and each year has only a few test "
        "fields per group.\n\n"
        "Transfer: not yet. With all 12 Sentinel-2 bands, the median group R² looks better with pretraining, but it "
        "wins only 3 of 9 crop-country groups, and within the year the model from scratch is better. The two data "
        "sets differ too much: 250 metres against 10, different weather data, and a trend deviation against an "
        "absolute yield.\n\n"
        "So the next step is to harmonize the district and the field data, then try the transfer again. Thank you."),
}


def main() -> None:
    deck = Deck()
    with tempfile.TemporaryDirectory() as td:
        fig = figures(Path(td))

        # ---- title
        deck.title_slide("Deep Learning-based Crop Yield Prediction", "From district statistics to single fields",
                         NOTES["title"])

        # ---- 1 intro: why it matters, what is missing
        deck.slide("Inhalt", "Why it matters, and what is missing", NOTES["intro"])
        deck.text(20, 39, 138, 7, "Why yield forecasts", 15, FCOL, bold=True)
        deck.text(20, 48, 138, 56, [
            "**Food security and insurance:** early warning and crop insurance rely on yield forecasts.",
            "**Farm management:** which fields will fall short this year?",
            "**Sentinel-2** sees every field every few days at 10 m: in principle, every field can be predicted.",
        ], 16, bullet=True, gap=9, name="why")
        w, h = deck.picture(fig["map"], 166, 40, w=152)
        deck.text(166, 40 + h + 1.5, 152, 9, "Data used here: **228,765** district-years of statistics (CY-Bench, "
                  "pink) vs **2,246** field-years of yield maps (dots)", 10.5, MUTED, name="map caption")
        deck.text(20, 112, 298, 7, "What is missing in existing work", 15, FCOL, bold=True)
        cards = [
            ("1  Few field labels", "Field yields come from combine-harvester maps: mostly private, and noisy. "
             "The public YieldSAT set has 2,173 field-years."),
            ("2  Plentiful but coarse statistics", "CY-Bench: two decades of official yields for 43 countries, but "
             "one number per district."),
            ("3  Optimistic evaluation", "Random pixel splits give R² up to 0.88. With held-out years the same "
             "models fall to 0.42 or below zero (Perich et al., 2023)."),
        ]
        for k, (head, body_txt) in enumerate(cards):
            x = 20 + k * 102
            deck.rect(x, 120, 94, 35, GREY, radius=2)
            deck.text(x + 5, 123, 84, 7, head, 15, INK, bold=True)
            deck.text(x + 5, 131, 84, 22, body_txt, 13, INK, name=head)
        deck.rect(20, 159, 298, 15, FCOL)
        deck.text(26, 159, 286, 15, "Can we predict yield in years the model has never seen, for districts and for "
                  "fields? And can the plentiful district data help the scarce field data?", 15, "FFFFFF",
                  bold=True, anchor="m", name="question")

        # ---- 2 approach: two models and the bridge
        deck.slide("Inhalt", "Approach: a region model and a field model", NOTES["approach"])
        cols = [
            (20, RCOL, "Region model", "CY-Bench district statistics",
             "228,765 district-years of maize and wheat, 43 countries, 2002–2023", fig["region_model"],
             "Predicts how far a district's yield deviates from its long-term trend; one model for all countries. "
             "Cleaning: zero and implausible yields dropped; five crop × country groups shifted back by one year."),
            (176, FCOL, "Field model", "YieldSAT + SwissYield harvester maps",
             "2,246 field-years on 1,226 fields and 85 farms, 4 crops, 5 countries, 2016–2025", fig["field_model"],
             "Per 30-day window the clearest Sentinel-2 scene, clouds masked per pixel. An LSTM predicts each 10 m "
             "pixel; the field yield is the mean of its pixels."),
        ]
        for x, col, name, src, data, diag, desc in cols:
            deck.text(x, 39, 142, 8, f"**{name}:** {src}", 16, col, name=name)
            deck.text(x, 47.5, 142, 6, data, 11.5, MUTED, name=name + " data")
            im = Image.open(diag)
            dh = min(142 * im.height / im.width, 55)
            deck.picture(diag, x + (142 - dh * im.width / im.height) / 2, 56 + (55 - dh) / 2, h=dh)
            deck.text(x, 115, 142, 18, desc, 13, INK, name=name + " text")
        deck.arrow(20, 138, 298, 17, GREY)
        deck.text(26, 138, 270, 17, "**Bridge:** pretrain the network on the districts, fine-tune it on the field "
                  "pixels", 15, INK, align="c", anchor="m", name="bridge")
        deck.text(20, 160, 298, 12, "Both models are tested leave-one-year-out: each year is held out once, so every "
                  "score is for a season the model has never seen.", 13, MUTED, align="c", name="loyo")

        # ---- 3 results and discussion
        deck.slide("Inhalt", "Results and discussion", NOTES["results"])
        deck.text(20, 38.5, 298, 8, "**Within-year R²:** in a year the model has never seen, does it rank the good "
                  "and the poor fields (districts) correctly? Median over crop × country groups.", 12.5, MUTED,
                  name="definition")
        top, ch = 48, 108
        res = [
            (20, RCOL, "Districts", "0.53", ["within-year R², Europe", "district trend alone: 0.36"],
             "One model for 43 countries beats the district trend."),
            (122, FCOL, "Fields", "0.17", ["within-year R²", "mean of past years: −0.40"],
             "Sentinel-2 tells good from poor fields in unseen years, but the signal is modest."),
            (224, INK, "Transfer", "3 of 9", ["crop × country groups", "helped by pretraining"],
             "Not yet: the two data sets are too different."),
        ]
        for x, col, label, num, sub, take in res:
            deck.rect(x, top, 94, ch, GREY, radius=2)
            deck.text(x + 5, top + 3.5, 84, 7, label, 15, col, bold=True)
            deck.text(x + 5, top + 9.5, 46, 18, num, 40, col, bold=True, anchor="m", name=label + " number")
            nx = x + (45 if label == "Transfer" else 33)
            deck.text(nx, top + 12, x + 89 - nx, 12, sub, 12, INK, name=label + " sub")
            deck.text(x + 5, top + ch - 22, 84, 19, take, 13.5, INK, bold=True, anchor="b", name=label + " take")
        for key, x in (("region_map", 20), ("field_map", 122)):
            im = Image.open(fig[key])
            mh = 52
            mw = mh * im.width / im.height
            deck.picture(fig[key], x + (94 - mw) / 2, top + 29, h=mh)
        deck.text(229, top + 29, 84, 9, "Fine-tuned pixel model with all 12 Sentinel-2 bands, median R²", 11,
                  MUTED, name="table caption")
        deck.table(229, top + 39, [34, 25, 25], [
            ["", "group", "within-year"],
            ["pretrained", "0.34", "−0.02"],
            ["from scratch", "0.27", "0.11"],
            ["field model", "0.33", "0.17"],
        ], size=12, row_h=7)
        deck.text(229, top + 70, 84, 14, "MODIS 250 m vs Sentinel-2 10 m, different weather data, trend deviation "
                  "vs absolute yield", 11, MUTED, name="differences")
        deck.rect(20, 160, 298, 13, FCOL)
        deck.text(26, 160, 286, 13, "Next: harmonize district and field data (sensor, weather, target), then try the "
                  "transfer again.", 15, "FFFFFF", bold=True, anchor="m", name="next")

        deck.save(OUT / "talk.pptx", OUT / "talk_preview")


if __name__ == "__main__":
    main()
