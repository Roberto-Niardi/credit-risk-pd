"""Render the validation report and management memo from saved results."""

import argparse
import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

INK = colors.HexColor("#183143")
MUTED = colors.HexColor("#4c6170")
TEAL = colors.HexColor("#126c85")
PALE = colors.HexColor("#eaf3f6")
RULE = colors.HexColor("#cddbe0")
WIDTH = A4[0] - 88
LABELS = {"prevalence": "Training prevalence", "logistic": "L2 logistic", "boosting": "Gradient boosting"}
SOURCE = 'Dataset source <link href="https://doi.org/10.24432/C55S3H" color="#126c85">Yeh (2009), UCI Machine Learning Repository, DOI 10.24432/C55S3H</link>.'

style = {
    "title": ParagraphStyle("title", fontName="Times-Bold", fontSize=28, leading=31, textColor=INK, spaceAfter=12),
    "detail": ParagraphStyle("detail", fontName="Helvetica", fontSize=11, leading=16, textColor=MUTED, spaceAfter=15),
    "section": ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=13, leading=17, textColor=INK, spaceBefore=11, spaceAfter=6),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=10.4, leading=15, textColor=INK, spaceAfter=8),
    "note": ParagraphStyle("note", fontName="Helvetica", fontSize=9, leading=12.4, textColor=MUTED, spaceAfter=9),
    "tile": ParagraphStyle("tile", fontName="Times-Bold", fontSize=24, leading=28, textColor=TEAL, alignment=TA_CENTER),
    "tile_label": ParagraphStyle("tile_label", fontName="Helvetica", fontSize=8.6, leading=11, textColor=MUTED, alignment=TA_CENTER),
}


def p(text, kind="body"):
    return Paragraph(text, style[kind])


def pct(number):
    return f"{100 * float(number):.1f}%" if number not in (None, "") else "n/a"


def table(headers, rows, widths, *, padding=7):
    grid = Table([headers, *rows], colWidths=widths, hAlign="LEFT", repeatRows=1)
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("BOTTOMPADDING", (0, 0), (-1, -1), padding),
        ("TOPPADDING", (0, 0), (-1, -1), padding),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]))
    return grid


def tiles(values):
    grid = Table([
        [p(value, "tile") for value, _ in values],
        [p(label, "tile_label") for _, label in values],
    ], colWidths=[WIDTH / len(values)] * len(values), hAlign="LEFT")
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("TOPPADDING", (0, 0), (-1, 0), 12),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
    ]))
    return grid


def chart(path, width):
    picture = Image(str(path))
    picture.drawHeight = picture.imageHeight * width / picture.imageWidth
    picture.drawWidth = width
    picture.hAlign = "CENTER"
    return picture


def heading(title, subtitle):
    return [p(title, "title"), p(subtitle, "detail")]


def write_pdf(path, story, title):
    def decorate(canvas, doc):
        width, height = A4
        canvas.saveState()
        canvas.setStrokeColor(TEAL)
        canvas.setLineWidth(2)
        canvas.line(44, height - 31, width - 44, height - 31)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.setFillColor(TEAL)
        canvas.drawString(44, height - 48, "QUANTITATIVE FINANCE PORTFOLIO")
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(width - 44, height - 48, "Roberto Niardi")
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.6)
        canvas.line(44, 44, width - 44, 44)
        canvas.drawString(44, 30, "Credit-card payment-default probability")
        canvas.drawRightString(width - 44, 30, f"{doc.page}")
        canvas.restoreState()

    document = SimpleDocTemplate(
        str(path), pagesize=A4, title=title, author="Roberto Niardi",
        leftMargin=44, rightMargin=44, topMargin=66, bottomMargin=57,
    )
    document.build(story, onFirstPage=decorate, onLaterPages=decorate)


def metric_rows(metrics):
    return [
        [LABELS[name], f"{row['roc_auc']:.3f}", f"{row['average_precision']:.3f}",
         f"{row['log_loss']:.3f}", f"{row['brier']:.3f}"]
        for name, row in metrics.items()
    ]


def metric_table(metrics):
    return table(
        ["Model", "ROC AUC", "Avg. precision", "Log loss", "Brier"],
        metric_rows(metrics), [WIDTH - 320, 80, 80, 80, 80],
    )


def build_reports(results, output):
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    protocol = json.loads((results / "frozen_protocol.json").read_text(encoding="utf-8"))
    audit = json.loads((results / "training_audit.json").read_text(encoding="utf-8"))
    with (results / "risk_bands.csv").open(newline="", encoding="utf-8") as file:
        bands = list(csv.DictReader(file))
    with (results / "group_diagnostic.csv").open(newline="", encoding="utf-8") as file:
        groups = list(csv.DictReader(file))
    with (results / "review_thresholds_validation.csv").open(newline="", encoding="utf-8") as file:
        validation_thresholds = list(csv.DictReader(file))
    with (results / "review_thresholds_test.csv").open(newline="", encoding="utf-8") as file:
        test_thresholds = list(csv.DictReader(file))

    chosen = protocol["selected"]
    label = LABELS[chosen]
    val = metrics["validation"][chosen]
    test = metrics["test"][chosen]
    policy = metrics["test_policy"]
    test_n = metrics["split_sizes"]["test"]
    intervals = metrics["test_ci_95"]
    lower, upper = intervals[chosen]["roc_auc"]
    threshold = protocol["score_threshold"]
    log_gain = 1 - test["log_loss"] / metrics["test"]["prevalence"]["log_loss"]
    log_diff = metrics["test"]["logistic"]["log_loss"] - test["log_loss"]
    auc_diff = test["roc_auc"] - metrics["test"]["logistic"]["roc_auc"]
    settings = protocol["tuning"]
    booster = settings["boosting"]["settings"]
    expanded_queue = next(row for row in test_thresholds if float(row["validation_capacity"]) == 0.20)
    extra_reviews = int(expanded_queue["flagged"]) - policy["flagged"]
    extra_defaults = int(expanded_queue["tp"]) - policy["tp"]
    validation_threshold_rows = [
        [
            f"{float(row['validation_capacity']):.0%}", f"{float(row['score_threshold']):.4f}",
            f"{int(row['flagged']):,}", pct(row["precision"]), pct(row["recall"]),
        ]
        for row in validation_thresholds
    ]
    test_threshold_rows = [
        [
            f"{float(row['validation_capacity']):.0%}",
            f"{int(row['flagged']):,} ({pct(row['flag_rate'])})",
            f"{int(row['tp']):,}", pct(row["precision"]), pct(row["recall"]), pct(row["fpr"]),
        ]
        for row in test_thresholds
    ]
    split_rows = [
        [name.capitalize(), f"{n:,}", f"{metrics['split_defaults'][name]:,}",
         pct(metrics["split_defaults"][name] / n)]
        for name, n in metrics["split_sizes"].items()
    ]

    story = [
        *heading("Credit-card default probability", "Validation report | UCI Default of Credit Card Clients"),
        p("Model selection", "section"),
        p(f"<b>{label}</b> achieved the lowest validation log loss ({val['log_loss']:.3f}). "
          f"On {test_n:,} held-out customers its ROC AUC was {test['roc_auc']:.3f} "
          f"(95% bootstrap interval {lower:.3f} to {upper:.3f}) and its log loss was "
          f"{test['log_loss']:.3f}. L2 logistic regression remains an interpretable benchmark."),
        tiles([
            (f"{test['roc_auc']:.3f}", "Test ROC AUC"),
            (f"{test['log_loss']:.3f}", "Test log loss"),
            (f"{test['brier']:.3f}", "Test Brier score"),
        ]),
        p("Prediction scope", "section"),
        p("The target is the dataset's next-month default-payment indicator. Inputs use application "
          "and account fields together with April to September 2005 histories. The split uses a single "
          "uniform random permutation of customer rows (seed 42). Each customer appears in one partition."),
        table(["Partition", "Customers", "Defaults", "Default rate"], split_rows, [WIDTH - 276, 92, 92, 92]),
        p("Data controls and feature construction", "section"),
        p(f"The source checksum, field layout, unique IDs, integer values and key amount ranges were checked. "
          f"The training partition contains {audit['repeated_predictor_rows_after_first']:,} repeated predictor "
          "vectors after their first occurrence. Distinct customer records were retained. Negative statement "
          "balances were kept as signed amounts."),
        p("The 21 predictors exclude ID, sex and marital status. Education codes without a source definition "
          "were pooled into one category. Payment-status integers were encoded as category labels. In "
          "particular, -2 and 0 retain their literal labels. The audit and data dictionary record the choices."),
        p("Fixed-prediction 95% bootstrap intervals", "section"),
        table(["Model", "ROC AUC", "Brier score"], [
            [LABELS[name], *[f"{a:.3f} to {b:.3f}" for a, b in interval.values()]]
            for name, interval in intervals.items()
        ], [WIDTH - 274, 137, 137], padding=5),
        p("Intervals use 1,000 resamples of the held-out customers with model predictions fixed. "
          "They describe uncertainty for this cohort and omit variability from refitting or future cohorts.", "note"),
        PageBreak(),
        *heading("Discrimination and loss", "Training-only tuning with selection on validation"),
        p("Tuning and selection", "section"),
        p("Five stratified training folds selected model settings by log loss. Candidate sigmoid calibrators "
          "learned from out-of-fold training scores at the selected settings. Validation log loss selected "
          "the raw or sigmoid variant within each family, then selected the overall model."),
        p(f"The logistic fit selected alpha {settings['logistic']['settings']['model__alpha']:g}. The booster "
          f"selected {booster['model__max_iter']} iterations, up to {booster['model__max_leaf_nodes']} leaves and "
          f"at least {booster['model__min_samples_leaf']} customers per leaf. Validation selected sigmoid "
          "calibration for both. The change in validation loss from calibration was below 0.0001 for each model.",
          "note"),
        p("Validation", "section"),
        metric_table(metrics["validation"]),
        p("Held-out test", "section"),
        metric_table(metrics["test"]),
        Spacer(1, 9),
        chart(results / "roc.png", 295),
        p(f"The selected booster improved test AUC by {auc_diff:.3f} and lowered log loss by "
          f"{log_diff:.3f} relative to logistic. Average precision is reported alongside AUC to "
          "characterize ranking when defaults are the minority outcome.", "note"),
        PageBreak(),
        *heading("Calibration and risk bands", "Observed default frequencies against model probabilities"),
        chart(results / "calibration.png", 274),
        p("Calibration points group each model's test scores by quantiles. The constant benchmark has one "
          "point. The diagonal marks agreement between the mean prediction and observed event fraction.", "note"),
        chart(results / "risk_bands.png", 386),
        p(f"Risk-band boundaries came from the selected model's validation scores. The observed test default rate "
          f"was {pct(bands[0]['observed'])} in the lowest band and {pct(bands[-1]['observed'])} in the highest band. "
          f"In the highest band the mean prediction was {pct(bands[-1]['predicted'])} for "
          f"{int(bands[-1]['n']):,} customers."),
        p("Band-level differences are descriptive. Boundaries are reused from validation, so the band "
          "headcounts on test may vary.", "note"),
        p(SOURCE, "note"),
        PageBreak(),
        *heading("Review thresholds", "Validation cutoffs and the workload-recall trade-off on test"),
        p("Selecting cutoffs on validation", "section"),
        p("The <b>validation cap</b> is the maximum share of validation customers to flag. A 10% cap "
          "allows up to 500 reviews out of 5,000. We flag customers at or above the PD cutoff, "
          "filling as many review slots as possible and keeping ties together."),
        table(["Validation cap", "PD cutoff", "Reviews", "Precision", "Recall"],
              validation_threshold_rows, [WIDTH - 338, 90, 90, 79, 79], padding=4),
        p("Applying the same cutoffs to the test set", "section"),
        table(["Validation cap", "Reviews (share)", "Defaults found", "Precision", "Recall", "False-pos. rate"],
              test_threshold_rows, [WIDTH - 415, 101, 87, 71, 70, 86], padding=4),
        p("The test review share may differ. Precision is the default rate among flagged "
          "customers. Recall is the share of all defaults flagged. The false-positive rate uses all "
          "non-defaulters as its denominator.", "note"),
        p(f"Moving from the 10% to the 20% validation capacity added {extra_reviews:,} reviews "
          f"and found {extra_defaults:,} additional defaults on test."),
        p("Exploratory subgroup results on test", "section"),
    ]
    names = {
        ("SEX", "1"): "Sex / male", ("SEX", "2"): "Sex / female",
        ("MARRIAGE", "0"): "Marital status / code 0", ("MARRIAGE", "1"): "Marital status / married",
        ("MARRIAGE", "2"): "Marital status / single", ("MARRIAGE", "3"): "Marital status / other",
    }
    group_rows = [
        [names[(row["attribute"], row["code"])], f"{int(row['n']):,}", row["defaults"],
         pct(row["flag_rate"]), pct(row["recall"]), pct(row["fpr"])]
        for row in groups
    ]
    story.extend([
        table(["Group", "Customers", "Defaults", "Flagged", "Recall", "False pos."],
              group_rows, [WIDTH - 295] + [59] * 5, padding=4),
        p("Group labels follow UCI. Small groups have noisy rates, and recall is undefined in groups "
          f"with zero observed defaults. The audit uses the 10% capacity reference (cutoff {threshold:.4f}).", "note"),
        p("Scope of the evidence", "section"),
        p("This historical cohort supports a retrospective comparison. A live review rule would require "
          "recent out-of-time validation and an identified review capacity.", "note"),
    ])
    write_pdf(output / "Credit_Risk_PD_Validation_Report.pdf", story, "Credit-card default probability | Validation report")

    memo = [
        *heading("Credit risk model review", "Executive summary | Next-month credit-card payment default"),
        p(f"<b>{label}</b> was selected on validation by log loss. On the 5,000-customer test set it "
          f"ranked defaults better than the logistic benchmark and reduced log loss by "
          f"{pct(log_gain)} relative to the constant training-prevalence forecast."),
        tiles([
            (f"{test['roc_auc']:.3f}", "Test ROC AUC"),
            (f"{test['log_loss']:.3f}", "Test log loss"),
            (pct(policy["precision"]), "Precision among flagged customers"),
        ]),
        p("What the models achieved on test", "section"),
        metric_table(metrics["test"]),
        p(f"The booster's 95% bootstrap AUC interval was {lower:.3f} to {upper:.3f}. Relative to logistic, "
          f"it gained {auc_diff:.3f} AUC and reduced log loss by {log_diff:.3f}. The logistic benchmark "
          "provides simpler coefficient-level interpretation.", "note"),
        p("Manual-review scenario", "section"),
        p(f"A threshold chosen to flag 10% of validation customers flagged {policy['flagged']} test customers "
          f"({pct(policy['flag_rate'])}). The flagged group contained {policy['tp']} of the "
          f"{policy['defaults']:,} observed defaults ({pct(policy['recall'])} recall). The false-positive "
          f"rate was {pct(policy['fpr'])}. The highest test risk band had a {pct(bands[-1]['observed'])} "
          f"observed default rate and a {pct(bands[-1]['predicted'])} mean predicted probability."),
        p("Review capacity trade-off", "section"),
        p(f"The 20% validation capacity produced {int(expanded_queue['flagged']):,} reviews "
          f"and flagged {int(expanded_queue['tp']):,} defaults on test "
          f"({pct(expanded_queue['recall'])} recall, {pct(expanded_queue['precision'])} precision). "
          f"That is {extra_defaults:,} additional defaults for {extra_reviews:,} additional reviews "
          "relative to the 10% scenario."),
        p("Evidence and coverage", "section"),
        p("The experiment uses 20,000 training, 5,000 validation and 5,000 held-out test customers from a "
          "historical Taiwanese cohort. The threshold comparisons show how review capacity affects "
          "observed coverage in this sample. A live policy would require recent out-of-time validation."),
        p(SOURCE, "note"),
        p("Portfolio implementation and write-up produced with AI assistance.", "note"),
    ]
    write_pdf(output / "Credit_Risk_PD_Executive_Summary.pdf", memo, "Credit risk model review | Executive summary")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build_reports(args.results, args.output)


if __name__ == "__main__":
    main()
