"""15-20 minute talk for experts (user, 2026-12-07): title + 17 content slides + 3 backup slides in the ETH template
-> outputs/poster/talk_long.pptx, previews in outputs/poster/talk_long_preview/.

Story: why yield forecasts / what is missing (label scarcity, coarse statistics, optimistic evaluation) -> research
questions -> evaluation -> part A field model (data, preparation + label quality, model, what did not help, results,
ceiling) -> part B region model (data + cleaning, model, results) -> in-season (both) -> part C transfer (setup,
results) -> conclusions; backup: YieldSAT paper benchmark, field scores per group, CY-Bench data issues.

All numbers are test scores of the leave-one-year-out CV, hardcoded from the results docs (source next to each
block): fields docs/results_cv_*.md (cv_1d_aug_latlon_fz = the shown field model, as on the poster), ceiling
docs/ceiling_analysis.md, labels docs/data_audit.md, districts docs/cybench_baselines_world.md (Europe),
docs/cybench_walk_forward.md, docs/cybench_inseason.md, transfer docs/results_cv_cybench.md. The field baseline
"mean of the training years" (-0.16 / -0.40 / 34 %: per country x crop mean of fields.parquet yield_mean over the
fold's training years, test and val year left out, scored with src/cv.py) was recomputed on 2026-12-07; it is not in
a results doc. Literature numbers from docs/literature_review.md (as reported by the papers, not re-checked).

Needs python-pptx and pymupdf (not in the project venv), see scripts/poster/03_talk_pptx.py.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image

from talk_deck import FCOL, GREY, INK, MUTED, OUT, RCOL, Deck, pdf_png

LIGHT_F, LIGHT_R, BASE = "A9C1E6", "E9C2BF", "A6A6A6"      # light field blue, light region red, baseline grey


def figures(tmp: Path) -> dict[str, Path]:
    fig, poster = OUT / "figures", OUT / "poster.pdf"
    grey = (242, 242, 242)                                     # box colour of the poster columns
    return {
        "map": pdf_png(fig / "map.pdf", tmp / "map.png"),
        "windows": pdf_png(fig / "field_windows.pdf", tmp / "windows.png"),
        "cleaning": pdf_png(fig / "region_cleaning.pdf", tmp / "cleaning.png"),
        "field_maps": pdf_png(fig / "field_maps.pdf", tmp / "field_maps.png"),
        "region_maps": pdf_png(fig / "region_maps.pdf", tmp / "region_maps.png"),
        "harv_ar": pdf_png(fig / "field_maps.pdf", tmp / "harv_ar.png", clip=(0, 0, 96, 136)),
        "harv_de": pdf_png(fig / "field_maps.pdf", tmp / "harv_de.png", clip=(205, 0, 310, 136)),
        "field_model": pdf_png(poster, tmp / "field_model.png", clip=(80, 1521, 1180, 1865), bg=grey),
        "region_model": pdf_png(poster, tmp / "region_model.png", clip=(1235, 1521, 2330, 1865), bg=grey),
    }


def card(deck: Deck, x, y, w, h, head, body, color=INK, size=13, bullet=True, gap=5):
    deck.rect(x, y, w, h, GREY, radius=2)
    deck.text(x + 5, y + 3.5, w - 10, 7, head, 15, color, bold=True, name=head)
    deck.text(x + 5, y + 12, w - 10, h - 15, body, size, INK, bullet=bullet, gap=gap, name=head + " body")


def band(deck: Deck, y, h, text, size=15, fill=FCOL):
    deck.rect(20, y, 298, h, fill)
    deck.text(26, y, 286, h, text, size, "FFFFFF", bold=True, anchor="m", name="band")


def fit(path: Path, w=None, h=None) -> tuple[float, float]:
    im = Image.open(path)
    if w is None:
        return h * im.width / im.height, h
    return w, w * im.height / im.width


# ---- speaker notes (~1,800 words for the main slides: ~13 min read at 140 words per minute, ~15-16 min with pauses)
NOTES = [
    # title
    "Predicting crop yield from satellites: from district statistics down to single fields. Three parts: a field "
    "model, a district model, and whether the districts can help the fields.",
    # 1 why
    "Yield forecasts feed early warning for food security, commodity markets and crop insurance. Farmers and "
    "advisers need them per field: which fields will fall short this year, and why? With more variable seasons, last "
    "year's yield is a poor guide. The satellites are there: Sentinel-2 sees every field every few days at 10 metres, "
    "MODIS has twenty years of daily images at 250 metres. The map shows the data of this work: the pink districts "
    "with official statistics, about 229,000 district-years, and the dots, fields with harvester yield maps, about "
    "2,200 field-years. A hundred times more district data than field data. That imbalance is the thread of the talk.",
    # 2 missing
    "Three problems with existing work. First, field labels are scarce. They come from combine-harvester maps, which "
    "are private and noisy in position and value. YieldSAT, published this year, is a public set "
    "with about 2,200 field-years, one data provider per country. Many studies use one farm. Second, the data "
    "that is plentiful is coarse: CY-Bench collects official district statistics, but one number per district, and "
    "as we will see, not free of errors. Third, evaluation. Most reported R² values come from random or grouped "
    "splits that mix years: then the test fields share the season with the training fields, and R² of 0.75 to 0.96 "
    "are common. When whole years are held out, the same kind of model drops to 0.4 or below zero, for example "
    "Perich and colleagues on Swiss cereals.",
    # 3 questions
    "So three questions. One: can Sentinel-2 predict field yields in years the model has never seen, beyond the "
    "year's mean? Two: can one model for all countries predict district yields in unseen years better than the "
    "trend? Three: can the plentiful district statistics help the scarce field labels, by pretraining a network on "
    "the districts and fine-tuning it on the fields? The talk follows that order: evaluation first, then the field "
    "model, the region model, and the transfer.",
    # 4 evaluation
    "Everything is evaluated leave-one-year-out. For the fields there are six folds, test years 2018 to 2023. In each "
    "fold the next year is the validation year, used only for early stopping, and all other years train. 2016, 2017 "
    "and 2024 onwards are always training. The region model uses the same idea over 2002 to 2023. I report test "
    "scores only. The key score is the within-year R²: inside one crop, country and year, does the model rank the "
    "good and the poor fields correctly? The group R² pools all test years of a crop and country, so it also counts "
    "whether good and bad years are hit. I report medians over groups, because a single R² over all crops would "
    "mostly reward getting the crop right.",
    # 5 field data
    "The field data: YieldSAT plus SwissYield, 2,246 field-years on 1,226 fields and 85 farms, soybean, corn, wheat "
    "and rapeseed, 2016 to 2025. The bars show how unbalanced it is: Uruguay soybean and Argentina soybean dominate, "
    "German rapeseed has about a hundred maps, Switzerland is used for training only. The labels are harvester maps "
    "on a 10-metre grid, 12.4 million labelled pixels. Each country comes from one provider, so country, provider "
    "and processing cannot be told apart.",
    # 6 preparation + labels
    "Clouds are the main input problem. Per 30-day window I take the Sentinel-2 scene with the fewest cloud pixels "
    "over the field and mask clouds and shadows per pixel; an observed flag tells the model which steps are real. "
    "Windows without a clear view stay empty, like windows 3 and 6 here. On the labels: experts graded each map, and "
    "most fields also have a yield the farmer reported. In Argentina the map mean and the reported yield agree, r "
    "around 0.95 within a year. In Brazil and Germany they agree much less, 0.5 to 0.75, and Brazilian wheat has 46 "
    "percent of its maps graded Bad. Keep that in mind for the results: the model is worst exactly there.",
    # 7 model
    "The field model is deliberately simple: a pixel LSTM. Each pixel's series of 30-day steps, with the 12 bands, "
    "three indices and the observed flag, plus crop and the field's location, goes through one LSTM layer and a dense "
    "head to a pixel yield. The field yield is the mean of its pixels. The target is z-scored per crop and country. "
    "Training samples 500 pixels per field and epoch, so large fields do not dominate, and shifts the time series by "
    "one step and drops steps at random, which makes it robust to earlier or later seasons. Early stopping uses the "
    "field-level validation error. Five networks are averaged.",
    # 8 what did not help
    "A large part of the work was trying to beat this simple model. The second row is the most important one: the "
    "same model with another random seed moves the median group R² from 0.32 to 0.39. Measured against that, nothing "
    "here helped. A ConvLSTM over the pixel neighbourhood, a field-level loss, soil moisture, soil and terrain, "
    "previous crop and sowing date, the past yield level of the district, removing patchy or badly graded maps, a "
    "hyperparameter grid, and tabular models on field means: all within the noise or worse. Earlier, on the split "
    "suite, time-shift augmentation was the only change that clearly helped; weather and soil let the model memorise "
    "the year.",
    # 9 field results
    "Results. Median over nine groups: group R² 0.33, within-year R² 0.17, relative RMSE 23 percent. The baseline, "
    "each group's mean of the training years, reaches minus 0.16 and minus 0.40. Per group, Argentina and Uruguay "
    "are good, 0.33 to 0.65; Brazilian soybean, Brazilian wheat and the German groups are near zero or negative, "
    "the groups with the noisiest labels. The maps: an Argentinian soybean field and a German wheat field, harvester "
    "map against prediction. The prediction is smoother, it gets the level and the broad pattern but not the "
    "harvester's stripes.",
    # 10 ceiling
    "How good can it get? Here I replace the prediction with oracles. A perfect forecast of each year's mean reaches "
    "a group R² of only 0.25, so the model already beats perfect knowledge of the year. Adding the past deviation "
    "of the farm or of the same field brings that oracle to 0.32 or 0.33, about the model: static field information "
    "would not add much. Knowing the farm's deviation in the test year would give 0.46. And the agreement of the two "
    "label sources, map and reported yield, caps what is measurable at about 0.82. So there is room, but the next "
    "gains have to come from the season itself. Averaged per farm, the R² rises from 0.32 to 0.36.",
    # 11 cybench data
    "Part B, the districts. CY-Bench delivers about 492,000 district-years of maize and wheat. After removing zero "
    "and implausible yields, duplicates, years outside 2002 to 2023 and districts without inputs, about 229,000 are "
    "used, in 67 crop-country groups and 43 countries. One finding matters for everyone using CY-Bench: in five "
    "groups the yields lag one year. The right panel shows Brazilian maize: CY-Bench is one year behind FAOSTAT. I "
    "found these with NDVI and weather indicators, shifted them back, and reported them to the CY-Bench team together "
    "with the other data issues. The inputs are my own MODIS NDVI at 250 metres with a static crop mask, AgERA5 "
    "weather and the WorldCereal crop calendar.",
    # 12 region model
    "The region model reads 510 days of daily inputs per district: NDVI, degree days and heat, frost, the water "
    "balance, radiation, plus crop, country and location. A convolution and an LSTM read the series, attention pools "
    "the time steps, and a dense head predicts the deviation from the district's trend. The trend has one slope per "
    "district, pulled towards the group's slope, and the yield is trend plus deviation. One model for all 67 groups, "
    "three networks averaged, and a loss weight that keeps dense regions from dominating.",
    # 13 region results
    "Results for Europe, 27 groups. The trend alone reaches 0.36 within the year; ridge regression and XGBoost add "
    "a little; the convolutional LSTM jumps to 0.50, and attention plus the pooled trend slopes and the 250-metre "
    "NDVI bring it to 0.53, with a group R² of 0.64. The maps show wheat in 2018, the dry year in Germany: the "
    "within-year R² is 0.52 in Germany and 0.70 in Argentina. Compared with the published CY-Bench benchmark, under "
    "their walk-forward protocol on the last five years, we get 0.40 for maize against 0.25, and 0.52 for wheat "
    "against 0.46. That is not one to one: one world model against per-country models, different country sets, and "
    "our corrected labels.",
    # 14 in-season
    "How early does it work? For the fields, cutting the inputs 30 days before the typical harvest costs almost "
    "nothing; at 60 days the within-year R² falls below zero. Note that with 30-day windows the last usable window "
    "then ends two to three months before harvest. For the districts, under the walk-forward protocol, the score holds "
    "up to 60 days before harvest and drops at 90. The trend part is known at any date, so the district score cannot "
    "fall to zero.",
    # 15 transfer setup
    "Part C, the transfer. The idea is simple: pretrain the region network on 229,000 district-years, then fine-tune "
    "it on the fields. To make that possible, the field inputs are built like the district inputs: Sentinel-2 NDVI "
    "instead of MODIS NDVI, ERA5-Land weather indices with the same formulas instead of AgERA5. I tried four "
    "variants, each against the same network trained from scratch: fine-tuning on field means, only the last layer, "
    "on pixels, and on pixels with all 12 Sentinel-2 bands added as new input channels. Plus two side tests: the "
    "region model's year score as an input to the pixel LSTM, and fine-tuning with only 10 to 50 percent of the "
    "fields.",
    # 16 transfer results
    "The answer so far is no. With the same inputs, pretraining raises the medians on pixels, but it starts from a "
    "weak model. With all 12 bands, the model from scratch is better within the year, 0.11 against minus 0.02, and "
    "pretraining wins only 3 of 9 groups. None of the variants reaches the field model, 0.33 and 0.17. The year "
    "score as an input adds nothing, and with less field data pretraining does not help either. The two sides differ "
    "in sensor and scale, in weather source and in target: a deviation from a trend against an absolute yield. "
    "Soybean, rapeseed, Uruguay and Switzerland are new to the network.",
    # 17 conclusions
    "To conclude. Fields: Sentinel-2 predicts field yields in unseen years beyond the year mean, but modestly; label "
    "quality, not the architecture, seems to be the limit. Districts: one model for all CY-Bench countries beats the "
    "trend, and the published benchmark, but it captures only about 30 percent of extreme years. Transfer: not yet; "
    "the two data sets have to be harmonized first. Thank you, I am happy to take questions.",
    # backup 1
    "Backup: the YieldSAT paper's LSTM. With their aggregation, mean over years of the held-out year's R² and the "
    "median over groups, they report 0.19, we get minus 0.06, lower in 7 of 9 groups. Not one to one: per-group "
    "models against one world model, different folds, and both means dominated by single poor years.",
    # backup 2
    "Backup: field scores per group, with the reference model and the shown model.",
    # backup 3
    "Backup: the data issues found in CY-Bench, sent to the CY-Bench team as observations.",
]


def main() -> None:
    deck = Deck()
    notes = iter(NOTES)
    with tempfile.TemporaryDirectory() as td:
        fig = figures(Path(td))

        deck.title_slide("Deep Learning-based Crop Yield Prediction", "From district statistics to single fields",
                         next(notes))

        # ---- 1 why
        deck.slide("Inhalt", "Why crop yield forecasts?", next(notes))
        deck.text(20, 40, 140, 110, [
            "**Food security:** early warning and aid planning rely on yield outlooks.",
            "**Markets and insurance:** prices and index insurance follow the expected harvest.",
            "**Farm management:** which fields fall short this year, and why?",
            "**Climate:** more variable seasons make last year's yield a poor guide.",
            "**Satellites:** Sentinel-2 sees every field every few days at 10 m; MODIS has 20+ years of daily "
            "images at 250 m.",
        ], 16, bullet=True, gap=8, name="why")
        w, h = deck.picture(fig["map"], 166, 42, w=152)
        deck.text(166, 42 + h + 1.5, 152, 12, "Data of this work: **228,765** district-years of official statistics "
                  "(CY-Bench, pink) vs **2,246** field-years of harvester yield maps (dots)", 11.5, MUTED,
                  name="map caption")

        # ---- 2 what is missing (literature: docs/literature_review.md)
        deck.slide("Inhalt", "What is missing in existing work", next(notes))
        cards = [
            ("1  Few field labels", [
                "Field yields come from combine-harvester maps: mostly private, noisy in position and value.",
                "Public: YieldSAT (2026), 2,173 field-years in 4 countries, one data provider per country.",
                "Many studies: one farm or a few fields."]),
            ("2  Plentiful but coarse statistics", [
                "CY-Bench: two decades of official maize and wheat yields per district.",
                "One number per district: nothing about single fields.",
                "Not error-free: some series lag one year (found in this work)."]),
            ("3  Optimistic evaluation", [
                "Random or grouped splits mix years: R² 0.75–0.96 reported.",
                "YieldSAT benchmark: grouped 10-fold CV, fields held out, years mixed.",
                "Held-out years: 0.17–0.42, winter wheat below zero (Perich et al., 2023)."]),
        ]
        for k, (head, body) in enumerate(cards):
            card(deck, 20 + k * 102, 40, 94, 112, head, body, size=15, gap=8)
        deck.text(20, 156, 298, 12, "Perich et al. 2023, Field Crops Res.; Nevavuori et al. 2020, Remote Sens.; "
                  "Amankulova et al. 2023, Geocarto Int.; Miranda et al. 2026, CVPR (YieldSAT)", 10, MUTED, name="refs")

        # ---- 3 research questions + roadmap
        deck.slide("Inhalt", "Research questions", next(notes))
        rqs = [
            (FCOL, "Fields", "Can Sentinel-2 predict field yields in years the model has never seen, beyond the "
             "year's mean?"),
            (RCOL, "Districts", "Can one model for all countries predict district yields in unseen years better "
             "than the trend?"),
            (INK, "Transfer", "Do plentiful district statistics help the scarce field labels (pretrain on districts, "
             "fine-tune on fields)?"),
        ]
        for k, (col, head, q) in enumerate(rqs):
            y = 42 + k * 36
            deck.rect(20, y, 4, 30, col)
            deck.text(29, y, 30, 30, f"RQ{k + 1}", 26, col, bold=True, anchor="m")
            deck.text(52, y + 2, 120, 7, head, 15, col, bold=True)
            deck.text(52, y + 10, 120, 20, q, 15, INK, name=f"rq{k}")
        # roadmap
        deck.text(190, 42, 128, 7, "Roadmap", 15, MUTED, bold=True)
        steps = [(GREY, INK, "Evaluation: leave one year out"), (FCOL, "FFFFFF", "A  Field model: YieldSAT + "
                 "SwissYield"), (RCOL, "FFFFFF", "B  Region model: CY-Bench"), (INK, "FFFFFF", "C  Transfer: "
                 "pretraining → fine-tuning"), (GREY, INK, "Conclusions")]
        for k, (fill, txt, label) in enumerate(steps):
            y = 52 + k * 21
            deck.rect(190, y, 128, 16, fill, radius=2)
            deck.text(196, y, 118, 16, label, 14, txt, bold=True, anchor="m", name=label)

        # ---- 4 evaluation
        deck.slide("Inhalt", "Evaluation: leave one year out", next(notes))
        deck.tag("Evaluation", INK)
        years = list(range(2016, 2026))
        cv_years = list(range(2018, 2024))
        gx, gy, cw, chh = 46, 50, 11, 8
        deck.text(20, 41, 150, 7, "Field folds (test years 2018–2023)", 14, INK, bold=True)
        for j, yr in enumerate(years):
            deck.text(gx + j * cw, gy, cw, 6, str(yr)[2:], 11, MUTED, align="c")
        for i, t in enumerate(cv_years):
            v = cv_years[(i + 1) % len(cv_years)]
            deck.text(20, gy + 7 + i * chh, 24, chh - 1, f"fold {t}", 12, INK, anchor="m")
            for j, yr in enumerate(years):
                col = FCOL if yr == t else LIGHT_F if yr == v else "D9D9D9"
                deck.rect(gx + j * cw + 0.5, gy + 7 + i * chh + 0.5, cw - 1, chh - 1, col)
        ly = gy + 7 + 6 * chh + 3
        for k, (col, lab) in enumerate([(FCOL, "test"), (LIGHT_F, "validation (early stopping only)"),
                                        ("D9D9D9", "training")]):
            lx = gx + [0, 20, 82][k]
            deck.rect(lx, ly + 1, 4, 4, col)
            deck.text(lx + 5.5, ly, 60, 6, lab, 11.5, INK)
        deck.text(20, ly + 11, 150, 30, [
            "Region model: the same over 2002–2023, one fold per year.",
            "Scores: test only; ensembles scored by their mean prediction (5 field / 3 region networks). "
            "Switzerland (73 field-years) only in training.",
        ], 12.5, MUTED, bullet=True, gap=4, name="eval notes")
        card(deck, 180, 40, 138, 128, "Scores", [
            "**Within-year R²** (key score): across the fields of one crop × country × year (≥ 10 fields). Does the "
            "model rank good and poor fields? Median over 44 cells.",
            "**Group R²:** across all test field-years of one crop × country; also counts good and bad years. Median "
            "over 9 groups.",
            "**rRMSE:** RMSE in % of the mean yield.",
            "Why medians per group: one R² over all crops mostly rewards getting the crop right.",
        ], size=14, gap=7)

        # ---- 5 field data (docs/data_audit.md section A; Switzerland = 2,246 - 2,173)
        deck.slide("Inhalt", "Field data: YieldSAT + SwissYield", next(notes))
        deck.tag("A  Field model", FCOL)
        groups = ["Argentina corn", "Argentina soybean", "Argentina wheat", "Brazil corn", "Brazil soybean",
                  "Brazil wheat", "Germany rapeseed", "Germany wheat", "Uruguay soybean", "Switzerland (training only)"]
        deck.text(20, 40, 150, 7, "Field-years per country × crop", 14, INK, bold=True)
        deck.bars(20, 48, 150, 112, groups, [("field-years", FCOL, [185, 440, 126, 118, 293, 140, 111, 188, 572, 73])],
                  0, 700, size=12, fmt="0", gap=45)
        deck.text(180, 40, 138, 60, [
            "**2,246** field-years, 1,226 fields, 85 farms, 2016–2025",
            "Combine-harvester yield maps, cleaned and gridded to 10 m by the providers: **12.4 M** labelled pixels",
            "One data provider per country: country = provider = processing",
            "Inputs per pixel: Sentinel-2 L2A; weather, soil and terrain tested",
        ], 13.5, bullet=True, gap=5, name="data facts")
        for k, (key, cap) in enumerate([("harv_ar", "Argentina, soybean 2021"), ("harv_de", "Germany, wheat 2018")]):
            im = Image.open(fig[key])
            mw, mh = im.width / 300 * 25.4 * 1.15, im.height / 300 * 25.4 * 1.15   # same scale for both
            deck.picture(fig[key], 180 + k * 69 + (66 - mw) / 2, 158 - mh, w=mw)
            deck.text(180 + k * 69, 160, 66, 6, cap, 11, MUTED, align="c")

        # ---- 6 data preparation + label quality (docs/data_audit.md A + B)
        deck.slide("Inhalt", "Data preparation and label quality", next(notes))
        deck.tag("A  Field model", FCOL)
        deck.text(20, 40, 155, 7, "Clouds: one scene per 30-day window", 14, INK, bold=True)
        ww, wh = fit(fig["windows"], w=155)
        deck.picture(fig["windows"], 20, 49, w=155)
        deck.text(20, 49 + wh + 3, 155, 40, [
            "Per window the scene with the fewest cloud pixels over the field; clouds and shadows masked per pixel.",
            "An observed flag marks real steps; windows without a clear view stay empty.",
            "German wheat field, 2018: 115 scenes, 36 with ≥ 5 % of the field clear.",
        ], 12.5, bullet=True, gap=4, name="windows text")
        deck.text(185, 40, 133, 7, "Labels: two sources disagree", 14, INK, bold=True)
        deck.table(185, 49, [45, 30, 58], [
            ["group", "graded Bad", "r map vs reported"],
            ["Argentina (3 crops)", "0–0.5 %", "0.94–0.96"],
            ["Brazil corn", "20 %", "0.73"],
            ["Brazil soybean", "16 %", "0.49"],
            ["Brazil wheat", "46 %", "0.67"],
            ["Germany rapeseed", "14 %", "0.75"],
            ["Germany wheat", "7 %", "0.72"],
            ["Uruguay soybean", "29 %", "no reported yield"],
        ], size=12, row_h=7.2)
        deck.text(185, 109, 133, 40, [
            "r = correlation of map mean and farmer-reported field yield within a year (median over cells).",
            "Expert grades Good / Average / Bad come with the data.",
        ], 11, MUTED, bullet=True, gap=3, name="label notes")
        deck.text(185, 140, 133, 30, "Labels are least reliable where the model will be worst: Brazil and Germany.",
                  14, INK, bold=True, name="label take")

        # ---- 7 field model (configs/cv/1d_aug_latlon_fz.yaml)
        deck.slide("Inhalt", "Field model: a pixel LSTM", next(notes))
        deck.tag("A  Field model", FCOL)
        dw, dh = fit(fig["field_model"], w=210)
        deck.picture(fig["field_model"], 20 + (298 - 210) / 2, 40, w=210)
        y2 = 40 + dh + 6
        card(deck, 20, y2, 145, 170 - y2, "Inputs and target", [
            "Per pixel, 30-day steps: 12 Sentinel-2 bands, NDVI, NDRE, NDMI, observed flag",
            "Static: crop, field location (lat / lon)",
            "Target: pixel yield, z-scored per crop × country",
            "Field prediction = mean over its pixels",
        ], FCOL, size=12.5, gap=3)
        card(deck, 173, y2, 145, 170 - y2, "Training", [
            "1 LSTM layer (32 units), dense head (128), dropout 0.2",
            "500 pixels per field and epoch: fields count equally",
            "Augmentation: time shift ±1 step, 10 % of steps dropped",
            "Early stopping on the field-level validation error; 5 networks averaged",
        ], FCOL, size=12.5, gap=3)

        # ---- 8 what did not help (docs/results_cv_criterion / convlstm / addons / field_loss / soilterr / prevsow /
        #      district / nopatchy / nobad / latlon / tuning / tabular .md, test overviews)
        deck.slide("Inhalt", "What did not help", next(notes))
        deck.tag("A  Field model", FCOL)
        deck.table(20, 40, [118, 32, 36], [
            ["change (one at a time)", "group R²", "within-year R²"],
            ["reference: pixel LSTM, country one-hot", "0.32", "0.20"],
            ["same model, other random seed", "0.39", "0.21"],
            ["field location instead of country (shown)", "0.33", "0.17"],
            ["ConvLSTM over the 3 × 3 neighbourhood", "0.21", "0.21"],
            ["loss on the field mean", "0.30", "0.08"],
            ["+ soil-moisture anomalies (ERA5-Land)", "0.15", "0.15"],
            ["+ SoilGrids soil + terrain", "0.29", "0.11"],
            ["+ previous crop + sowing day", "0.13", "0.23"],
            ["+ past yield level of the district", "0.23", "0.15"],
            ["without patchy maps / maps graded Bad", "0.27 / 0.31", "0.11 / 0.15"],
            ["hyperparameter grid (12 settings)", "0.14–0.37", "0.08–0.26"],
            ["XGBoost / TabPFN on field means", "0.09 / 0.06", "−0.12 / −0.03"],
        ], size=12, row_h=9.3)
        deck.rect(214, 40, 104, 122, GREY, radius=2)
        deck.text(220, 44, 92, 116, [
            "**Seed noise is large:** the same model with another seed moves the median group R² by 0.07.",
            "**No change beat that.** Paired over the 44 test cells, no change gained more than +0.02, except one "
            "learning rate (+0.06, one seed); the tabular models lost 0.12–0.17.",
            "**Earlier (split suite):** time-shift augmentation was the only clear gain; weather and soil let the "
            "model memorise the year.",
        ], 12.5, gap=6, name="did not help text")

        # ---- 9 field results (docs/results_cv_latlon.md, baseline recomputed, see docstring)
        deck.slide("Inhalt", "Field results", next(notes))
        deck.tag("A  Field model", FCOL)
        deck.text(20, 40, 150, 7, "Group R² per country × crop (test years, fields)", 14, INK, bold=True)
        deck.bars(20, 48, 150, 116, ["Argentina corn (4, 146)", "Argentina soybean (6, 397)", "Argentina wheat (5, 114)",
                                     "Brazil corn (4, 87)", "Brazil soybean (6, 233)", "Brazil wheat (6, 124)",
                                     "Germany rapeseed (3, 49)", "Germany wheat (5, 132)",
                                     "Uruguay soybean (5, 572)"],
                  [("group R²", FCOL, [0.33, 0.58, 0.65, 0.33, 0.08, -0.15, -0.21, -0.38, 0.60])], -0.6, 0.9, size=11.5,
                  gap=45)
        deck.table(180, 40, [56, 24, 34, 24], [
            ["median", "group R²", "within-year R²", "rRMSE"],
            ["field model", "0.33", "0.17", "23 %"],
            ["mean of the training years", "−0.16", "−0.40", "34 %"],
        ], size=12, row_h=7.5)
        mw, mh = fit(fig["field_maps"], w=138)
        deck.picture(fig["field_maps"], 180, 68, w=138)
        deck.text(180, 68 + mh + 2, 138, 20, "Good where labels are clean (Argentina, Uruguay); near zero or negative "
                  "in Brazil and Germany. Predictions are smoother than the maps.", 12.5, INK, bold=True,
                  name="results take")

        # ---- 10 ceiling (docs/ceiling_analysis.md, medians; docs/farm_level_cv.md)
        deck.slide("Inhalt", "How good can it get? Oracles and the label ceiling", next(notes))
        deck.tag("A  Field model", FCOL)
        deck.text(20, 40, 160, 7, "Median group R², test (model with country one-hot)", 14, INK, bold=True)
        deck.bars(20, 48, 165, 100, ["field model", "perfect year forecast", "… + farm's past deviation",
                                     "… + field's past deviation", "… + farm's deviation this year",
                                     "label-noise ceiling"],
                  [("R²", BASE, [0.32, 0.25, 0.32, 0.33, 0.46, 0.82])], 0, 1.0, size=12, gap=40,
                  point_colors=[FCOL, BASE, BASE, BASE, BASE, INK])
        deck.text(20, 150, 165, 20, "Oracles replace the prediction with perfect knowledge (year mean of each crop × "
                  "country, plus past or present deviations). Ceiling: map mean vs reported yield.", 11, MUTED,
                  name="oracle note")
        deck.rect(195, 40, 123, 128, GREY, radius=2)
        deck.text(201, 45, 111, 120, [
            "**The model beats a perfect year forecast** (0.32 vs 0.25).",
            "**Static field information adds little:** the farm's or field's past on top of the perfect year reaches "
            "only 0.32–0.33.",
            "**Room is left:** the two label sources agree up to ~0.82.",
            "**Per farm:** averaging the field predictions raises the median R² from 0.32 to 0.36.",
        ], 15, gap=10, name="ceiling text")

        # ---- 11 CY-Bench data + cleaning (poster region_cleaning; docs/cybench_world_checks.md, cybench_errors.md)
        deck.slide("Inhalt", "District data: CY-Bench, cleaned", next(notes))
        deck.tag("B  Region model", RCOL)
        cw_, chh_ = fit(fig["cleaning"], w=262)
        deck.picture(fig["cleaning"], 20 + (298 - 262) / 2, 40, w=262)
        y3 = 40 + chh_ + 5
        deck.text(20, y3, 145, 170 - y3, [
            "Official maize and wheat yields per district: 67 crop × country groups, 43 countries, 2002–2023",
            "Inputs: own MODIS NDVI at 250 m with a static crop mask (Earth Engine), AgERA5 weather, WorldCereal "
            "crop calendar",
        ], 13, bullet=True, gap=5, name="cybench facts")
        deck.text(173, y3, 145, 170 - y3, [
            "**Year shifts:** in 5 groups the yields lag one year (maize Brazil, Portugal, Lesotho; wheat Argentina, "
            "Australia): found with NDVI / weather indicators and FAOSTAT, shifted back",
            "Findings reported to the CY-Bench team",
        ], 13, bullet=True, gap=5, name="cybench shifts")

        # ---- 12 region model (docs/cybench_baselines_world.md, plan cybench.md: uslope, geo1)
        deck.slide("Inhalt", "Region model: deviation from the trend", next(notes))
        deck.tag("B  Region model", RCOL)
        dw, dh = fit(fig["region_model"], w=205)
        deck.picture(fig["region_model"], 20 + (298 - 205) / 2, 39, w=205)
        y4 = 39 + dh + 4
        card(deck, 20, y4, 145, 171 - y4, "Inputs and target", [
            "510 days per district, daily: NDVI, degree days / heat, frost, water balance, radiation",
            "Static: crop, country, location",
            "Target: deviation from the district trend (slopes pooled towards the group slope)",
        ], RCOL, size=12.5, gap=3)
        card(deck, 173, y4, 145, 171 - y4, "Training", [
            "Convolution → LSTM → attention over time → dense",
            "One model for all 67 groups; 3 networks averaged",
            "Loss weight 1 / √(district-years in the 1° cell): dense regions do not dominate",
        ], RCOL, size=12.5, gap=3)

        # ---- 13 region results (docs/cybench_baselines_world.md Europe; cybench_walk_forward.md; plan cybench.md)
        deck.slide("Inhalt", "Region results: Europe, 27 crop × country groups", next(notes))
        deck.tag("B  Region model", RCOL)
        deck.text(20, 40, 160, 7, "Median R², leave one year out 2002–2023", 14, INK, bold=True)
        deck.bars(20, 48, 160, 118, ["trend only", "ridge regression", "XGBoost", "transformer", "conv-LSTM",
                                     "+ attention", "+ pooled trend slopes", "+ 250 m NDVI",
                                     "+ spatial loss weight (final)"],
                  [("within-year R²", RCOL, [0.36, 0.41, 0.48, 0.45, 0.50, 0.49, 0.54, 0.55, 0.53]),
                   ("group R²", LIGHT_R, [0.45, 0.46, 0.55, 0.54, 0.59, 0.62, 0.63, 0.62, 0.64])], 0, 0.8,
                  size=11.5, gap=35)
        mw, mh = fit(fig["region_maps"], w=133)
        deck.picture(fig["region_maps"], 185, 40, w=133)
        deck.rect(185, 40 + mh + 4, 133, 44, GREY, radius=2)
        deck.text(190, 40 + mh + 7, 123, 40, [
            "**Benchmark** (walk-forward, last 5 years, as Kallenberg et al. 2026): maize 0.40 vs 0.25, wheat 0.52 "
            "vs 0.46.",
            "Not 1:1: one world model vs per-country models, other country sets, our shifted labels.",
        ], 13, gap=5, name="benchmark")

        # ---- 14 in-season (docs/results_cv_inseason.md; docs/cybench_inseason.md, Europe, walk-forward)
        deck.slide("Inhalt", "How early? Inputs cut before the typical harvest", next(notes))
        deck.text(20, 40, 145, 7, "Fields: median within-year R² (LOYO)", 14, FCOL, bold=True)
        deck.bars(20, 49, 145, 60, ["full season", "30 days before harvest", "60 days before harvest"],
                  [("within-year R²", FCOL, [0.20, 0.18, -0.18])], -0.4, 0.6, size=12, gap=50)
        deck.text(173, 40, 145, 7, "Districts: median within-year R² (Europe, walk-forward)", 14, RCOL, bold=True)
        deck.bars(173, 49, 145, 90, ["full season", "at harvest", "30 days before", "60 days before",
                                     "90 days before", "trend only"],
                  [("within-year R²", RCOL, [0.44, 0.43, 0.42, 0.41, 0.28, 0.22])], 0, 0.6, size=12, gap=50)
        deck.text(20, 115, 145, 50, [
            "Field model with country one-hot; 30-day windows: at a 30-day cut the last window ends 30–60 days "
            "before harvest.",
            "Group R²: 0.32 / 0.40 / 0.06.",
        ], 11.5, MUTED, bullet=True, gap=3, name="field inseason notes")
        deck.text(173, 143, 145, 25, "Walk-forward = train only on earlier years. The trend is known at any date.",
                  11.5, MUTED, name="region inseason notes")
        band(deck, 162, 11, "A month before harvest is almost as good as the full season; two months is too early "
             "for fields.", 14)

        # ---- 15 transfer setup (docs/results_cv_cybench.md, docs/cybench_finetune_datasize.md)
        deck.slide("Inhalt", "Transfer: pretrain on districts, fine-tune on fields", next(notes))
        deck.tag("C  Transfer", INK)
        deck.table(20, 40, [30, 85, 85], [
            ["", "pretraining (districts)", "fine-tuning (fields)"],
            ["vegetation", "MODIS NDVI 250 m, district", "Sentinel-2 NDVI, field or 10 m pixel"],
            ["weather", "AgERA5, district", "ERA5-Land, same indices"],
            ["static", "crop, country, location", "crop, country, location"],
            ["target", "deviation from trend", "field or pixel yield"],
            ["data", "228,765 district-years", "2,246 field-years"],
        ], size=12.5, row_h=8.5)
        deck.text(228, 40, 90, 7, "Variants (each vs from scratch)", 14, INK, bold=True)
        deck.text(228, 49, 90, 60, [
            "field means, all weights",
            "last layer only",
            "pixels, all weights",
            "pixels + 12 Sentinel-2 bands, NDRE, NDMI (new channels start at zero)",
        ], 12.5, bullet=True, gap=3, name="variants")
        deck.text(20, 100, 298, 7, "Side tests", 14, INK, bold=True)
        deck.text(20, 108, 298, 30, [
            "The frozen region model's year score of the field as one extra input of the pixel LSTM",
            "Fine-tuning with only 10, 25 or 50 % of the training fields",
        ], 12.5, bullet=True, gap=3, name="side tests")
        band(deck, 150, 18, "Idea: 100 × more district-years teach the network the season; the fields only adjust "
             "it.", 15, fill=INK)

        # ---- 16 transfer results (docs/results_cv_cybench.md test overview)
        deck.slide("Inhalt", "Transfer results: no gain yet", next(notes))
        deck.tag("C  Transfer", INK)
        cats = ["field means", "last layer only", "pixels", "pixels + 12 bands"]
        deck.text(20, 40, 145, 7, "Median within-year R²", 14, INK, bold=True)
        deck.bars(20, 48, 145, 72, cats, [("pretrained", RCOL, [-0.10, -0.29, -0.02, -0.02]),
                                          ("from scratch", BASE, [-0.12, None, -0.32, 0.11])], -0.4, 0.3, size=11.5,
                  gap=40, ref=(0.17, "field model 0.17"))
        deck.text(173, 40, 145, 7, "Median group R²", 14, INK, bold=True)
        deck.bars(173, 48, 145, 72, cats, [("pretrained", RCOL, [0.08, -0.01, 0.26, 0.34]),
                                           ("from scratch", BASE, [0.13, None, -0.01, 0.27])], -0.2, 0.5, size=11.5,
                  gap=40, ref=(0.33, "field model 0.33"))
        deck.text(20, 130, 298, 30, [
            "Pixels + 12 bands: pretraining better than from scratch in only **3 of 9** groups; within the year "
            "from scratch is better (0.11 vs −0.02).",
            "Year score as an input: 0.30 / 0.11 vs 0.32 / 0.20 without. With 10–50 % of the fields: no gain at any "
            "share.",
        ], 12.5, bullet=True, gap=3, name="transfer text")
        band(deck, 158, 14, "Why not yet: sensor and scale (250 m vs 10 m), weather source, target (trend deviation "
             "vs absolute yield), new crops and countries.", 13, fill=INK)

        # ---- 17 conclusions
        deck.slide("Inhalt", "Conclusions", next(notes))
        concl = [
            (FCOL, "Fields", "Yes, beyond the year mean", [
                "Within-year R² 0.17 (baseline −0.40); group R² 0.33 > perfect year forecast 0.25",
                "Limit: label quality (Brazil, Germany), few years",
                "Model changes stayed within seed noise"]),
            (RCOL, "Districts", "Yes, better than the trend", [
                "Within-year R² 0.53 vs 0.36 (Europe); above the published benchmark (not 1:1)",
                "Limit: extremes, right direction in 48 of 52 odd years but only ~30 % of their size",
                "Holds up to 60 days before harvest"]),
            (INK, "Transfer", "Not yet", [
                "Pretraining wins 3 of 9 groups; none beats the field model",
                "Next: harmonize sensor, weather and target"]),
        ]
        for k, (col, head, ans, body) in enumerate(concl):
            x = 20 + k * 102
            deck.rect(x, 40, 94, 118, GREY, radius=2)
            deck.text(x + 5, 44, 84, 7, head, 15, col, bold=True)
            deck.text(x + 5, 52, 84, 16, ans, 18, col, bold=True, name=ans)
            deck.text(x + 5, 70, 84, 85, body, 15, INK, bullet=True, gap=8, name=head + " concl")
        band(deck, 161, 12, "Field yields in unseen years are predictable, modestly; labels and harmonized "
             "pretraining are the next levers.", 14)

        # ---- backup 1: YieldSAT paper benchmark (plan poster.md: cv_1d_aug_fz on their aggregation)
        deck.slide("Inhalt", "Backup: YieldSAT paper benchmark", next(notes))
        deck.tag("Backup", MUTED)
        deck.table(20, 42, [150, 40], [
            ["field model, YieldSAT aggregation", "R²"],
            ["YieldSAT paper LSTM (per-group models, LOYO)", "0.19"],
            ["ours (pixel LSTM, one world model, CV 2018–2023)", "−0.06"],
        ], size=13, row_h=9)
        deck.text(20, 75, 298, 60, [
            "Aggregation: mean over the held-out years of the within-year R², median over the 9 groups.",
            "Ours lower in 7 of 9 groups; both means are dominated by single poor years.",
            "Not 1:1: different folds and years, per-group models vs one model.",
            "Our model: country one-hot variant (cv_1d_aug_fz); not computed for the location variant.",
        ], 13, bullet=True, gap=4, name="benchmark notes")

        # ---- backup 2: field scores per group (docs/results_cv_latlon.md)
        deck.slide("Inhalt", "Backup: field scores per group", next(notes))
        deck.tag("Backup", MUTED)
        deck.table(20, 42, [62, 20, 20, 52, 52], [
            ["group", "years", "fields", "country one-hot", "location (shown)"],
            ["Argentina corn", "4", "146", "0.45 / 23.4 %", "0.33 / 25.8 %"],
            ["Argentina soybean", "6", "397", "0.64 / 21.5 %", "0.58 / 23.3 %"],
            ["Argentina wheat", "5", "114", "0.65 / 31.4 %", "0.65 / 31.6 %"],
            ["Brazil corn", "4", "87", "0.32 / 22.2 %", "0.33 / 22.1 %"],
            ["Brazil soybean", "6", "233", "0.07 / 16.5 %", "0.08 / 16.5 %"],
            ["Brazil wheat", "6", "124", "−0.27 / 24.3 %", "−0.15 / 23.1 %"],
            ["Germany rapeseed", "3", "49", "−0.24 / 35.7 %", "−0.21 / 35.2 %"],
            ["Germany wheat", "5", "132", "0.06 / 16.1 %", "−0.38 / 19.5 %"],
            ["Uruguay soybean", "5", "572", "0.58 / 28.7 %", "0.60 / 28.1 %"],
        ], size=12.5, row_h=8.5)
        deck.text(20, 132, 298, 20, "Group R² / rRMSE, all test years pooled. Few test fields per group and year; "
                  "single held-out years.", 12, MUTED, name="per group note")

        # ---- backup 3: CY-Bench data issues (docs/cybench_errors.md)
        deck.slide("Inhalt", "Backup: data issues found in CY-Bench", next(notes))
        deck.tag("Backup", MUTED)
        deck.text(20, 42, 298, 110, [
            "Harvest year offset by one year (5 crop × country groups)",
            "Yield = 0",
            "Same value as in the year before",
            "Identical series in several regions",
            "Values above 3 × the region's median, and above CY-Bench's own crop yield ranges",
            "Duplicated region-years",
            "National anomalies not present in FAOSTAT",
        ], 15, bullet=True, gap=6, name="issues")
        deck.text(20, 150, 298, 12, "Sent to the CY-Bench team as observations (docs/cybench_errors.pdf).", 12, MUTED)

        deck.save(OUT / "talk_long.pptx", OUT / "talk_long_preview")


if __name__ == "__main__":
    main()
