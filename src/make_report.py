"""Build reports/report.docx from the saved validation results and the scorer chart."""
from pathlib import Path

import pandas as pd
from docx import Document
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def table(doc, frame: pd.DataFrame, first_col: str):
    t = doc.add_table(rows=1, cols=len(frame.columns) + 1)
    t.style = "Light Grid Accent 1"
    t.rows[0].cells[0].text = first_col
    for i, c in enumerate(frame.columns, 1):
        t.rows[0].cells[i].text = str(c)
    for idx, row in frame.iterrows():
        cells = t.add_row().cells
        cells[0].text = str(idx)
        for i, v in enumerate(row, 1):
            cells[i].text = f"{v:.2f}" if isinstance(v, float) else str(v)
    for r in t.rows:
        for c in r.cells:
            for p in c.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(8.5)


def main():
    summary = pd.read_csv(REPORTS / "validation_summary.csv", index_col=0)
    by_month = pd.read_csv(REPORTS / "validation_by_month.csv", index_col=0)
    by_month.columns = [f"{pd.Timestamp(2025, int(m), 1):%b}" for m in by_month.columns]

    doc = Document()
    doc.styles["Normal"].font.size = Pt(10.5)
    doc.add_heading("Freight Rate Prediction: Validation Report", level=1)
    doc.add_paragraph("Krishna Rajpurohit · Machine Learning Engineer assessment")

    doc.add_heading("1. Summary", level=2)
    doc.add_paragraph(
        "I predict the posted rate as rate-per-mile times distance, with a LightGBM model trained on "
        "log rate-per-mile. Because every load to be predicted is from November or December 2025, after "
        "all of the development data (January to October), I validated only forward in time: train on "
        "earlier months, score a later month. On five such forward folds the chosen model's mean absolute "
        "percentage error is 1.67% (median 1.44%), against 4.47% for a median rate-per-mile baseline.")

    doc.add_heading("2. How I split and validated the data", level=2)
    for text in [
        "Why not a random split: train_test.csv covers 1 Jan to 31 Oct 2025 and validation.csv covers "
        "1 Nov to 31 Dec 2025. A random split would mix future days into training and hide any drift, "
        "so it would overstate accuracy for the real task.",
        "Expanding-window folds: for each test month from June to October, the model is trained on every "
        "earlier month and scored on that month. Every model choice below (features, loss, cleaning) was "
        "made on the average of these five folds.",
        "Unseen-city check: validation.csv contains 8 cities that never appear in the development data. "
        "I held out 8 random cities entirely (3 draws), trained on January to August without them, and "
        "scored September and October loads that touch them: 1.89% to 2.02% error, close to the 1.83% on "
        "all lanes. The model describes location by coordinates rather than city names, which is why it "
        "carries over.",
        "Labels: errors are reported on loads whose label passes the corruption check in section 3, since "
        "a corrupted label cannot be predicted from the load's features. MAE on all labels is also shown.",
        "Final model: refit on all January to October loads with the chosen settings, then applied once to "
        "validation.csv and the December chart inputs.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("3. Data-quality issues and fixes", level=2)
    for text in [
        "Corrupted rates (1.41% of labels): some posted rates are 2 to 6 times the typical rate-per-mile "
        "for the same equipment and distance band, and some are below half of it. Loads outside 0.55x to "
        "1.8x of that typical value are dropped from training. Keeping them doubles the forward error "
        "(3.23% vs 1.67%).",
        "Negative weights (292 rows): their absolute values match the positive weight distribution "
        "exactly, so they are sign errors and are flipped. 300 weights are missing; LightGBM handles them "
        "natively and a missing-flag is added. Weights are capped at 47,500 lb in the source; no change.",
        "Missing market_index (374 rows): filled with that day's mean market_index across all loads.",
        "Distances floored at 70 miles for very short lanes; kept, with straight-line distance and a "
        "circuity ratio as extra features.",
        "December chart inputs have no coordinates or market_index: coordinates come from a city lookup "
        "built from the data, and market_index from the daily mean of the December loads in "
        "validation.csv (an input feature, not a label).",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("4. Key findings that shaped the model", level=2)
    for text in [
        "Distance, equipment and weight explain most of the rate. Rate-per-mile falls with distance and "
        "Reefer > Flatbed > Dry Van.",
        "market_index helps only once time is modelled. Its level swings (about 0.9 to 1.3) do not map to "
        "rates the same way across the year: used alone it raised September error to 6%. With an "
        "elapsed-time feature added, it improves every fold.",
        "Rates drift up about 6% from January to October and rise into each quarter end, then drop on the "
        "1st of the next quarter. Days-to-quarter-end carries this pattern into Q4.",
        "quote_signal is close to noise for the rate (within-day correlation about 0.06) and made forward "
        "error worse (2.55% vs 1.67%), so it is excluded.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    doc.add_heading("5. Model comparison (forward folds)", level=2)
    doc.add_paragraph("Average over the June to October folds (MAPE and MedAPE in %, MAE in $):")
    table(doc, summary, "Model")
    doc.add_paragraph()
    doc.add_paragraph("MAPE (%) by test month:")
    table(doc, by_month, "Model")

    doc.add_heading("6. Fixed December prediction chart", level=2)
    doc.add_paragraph(
        "Produced by the provided score.py. Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb; only "
        "the date changes. The weekly wave follows the market index's weekly cycle; the climb in the last "
        "days of December is the quarter-end effect.")
    doc.add_picture(str(ROOT / "scorer_results" / "candidate_december.png"), width=Inches(6.3))

    doc.add_heading("7. Limitations", level=2)
    for text in [
        "No November or December history: the long-run drift is held at its October level, and holiday "
        "effects (for example Christmas) cannot be learned from this data.",
        "If the hidden validation labels contain the same kind of corruption, those loads will show large "
        "errors whatever the model.",
    ]:
        doc.add_paragraph(text, style="List Bullet")

    REPORTS.mkdir(exist_ok=True)
    doc.save(REPORTS / "report.docx")
    print("Wrote", REPORTS / "report.docx")


if __name__ == "__main__":
    main()
