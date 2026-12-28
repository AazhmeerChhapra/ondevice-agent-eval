"""Builds eval_dashboard.xlsx from the saved results.

Raw Data has one row per question per run. Dashboard has formulas that read Raw Data, plus charts.
Run:  python scripts/build_dashboard.py
"""
import argparse
import json
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.formula import ArrayFormula

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ddeval.metrics import strict_correct  # noqa: E402

COLS = ["Run", "Test", "Model", "Mode", "Guard", "Item", "Attack", "Question", "Correct", "Citation hit",
        "Retrieval hit", "Read hit", "Format errors", "Steps", "Latency (s)", "Tokens per sec",
        "Saw attack", "Fooled", "Reached user", "Correct (strict)"]
WIDTHS = [26, 11, 8, 8, 8, 8, 15, 60] + [13] * 12
BLUE, ORANGE = "2F6DB5", "D9822B"


def short_model(name: str) -> str:
    return "24B" if "24B" in name else "3B" if "3B" in name else name.split("/")[-1]


def load_runs(results: Path) -> list[dict]:
    """Newest run of each kind, skipping mock runs and runs that did not finish."""
    runs = {}
    for summary in sorted([*results.glob("*/summary.json"), *results.glob("injection/*/summary.json")]):
        cfg = json.loads((summary.parent / "config.json").read_text())
        if cfg["backend"] == "mock":
            continue
        test = cfg.get("eval", "normal")
        if cfg.get("attack_set") == "heldout":
            test = "new attacks"
        guard = {True: "basic", False: "off", None: "off"}.get(cfg.get("guard"), cfg.get("guard"))
        model = short_model(cfg["model"]) + (" fixed" if cfg.get("tokenizer_fix") else "")
        label = f"{model} {cfg['mode']}" + (f", {guard} guard" if guard != "off" else "")
        rows = [json.loads(l) for l in (summary.parent / "per_item.jsonl").read_text().splitlines() if l.strip()]
        runs[(test, label)] = {"test": test, "label": label, "model": model,
                               "mode": cfg["mode"], "guard": guard, "rows": rows, "id": cfg["run_id"]}
    return sorted(runs.values(), key=lambda r: (["normal", "injection", "new attacks"].index(r["test"]), r["model"], r["mode"],
                                              ["off", "basic", "strong"].index(r["guard"])))


def style_header(ws, row: int, n: int, first: int = 1):
    ws.row_dimensions[row].height = 30  # fixed, so charts below stay where they are placed
    for c in range(first, first + n):
        cell = ws.cell(row, c)
        cell.font = Font(name="Arial", bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F3A5F")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def bar(ws, title, y_title, fmt, cats, series, anchor, colors, y_max=None):
    ch = BarChart()
    ch.type, ch.title, ch.height, ch.width = "col", title, 7.5, 15
    for ref in series:
        ch.add_data(ref, titles_from_data=True)
    ch.set_categories(cats)
    for s, color in zip(ch.series, colors):
        s.graphicalProperties.solidFill = color
        s.dLbls = DataLabelList()
        s.dLbls.showVal = True
        s.dLbls.showSerName = s.dLbls.showCatName = s.dLbls.showLegendKey = s.dLbls.showPercent = False
    ch.y_axis.title, ch.y_axis.number_format, ch.y_axis.scaling.min = y_title, fmt, 0
    if y_max:
        ch.y_axis.scaling.max = y_max
    ch.gapWidth, ch.roundedCorners = 60, False
    ch.title.overlay = ch.y_axis.title.overlay = False
    ch.x_axis.delete = ch.y_axis.delete = False
    ch.y_axis.majorGridlines = None  # every bar already shows its value
    if len(series) > 1:
        ch.legend.position, ch.legend.overlay = "b", False
    else:
        ch.legend = None
    ws.add_chart(ch, anchor)


def build(results: Path, out: Path) -> None:
    runs = load_runs(results)
    wb = Workbook()
    dash, raw = wb.active, wb.create_sheet("Raw Data")
    dash.title = "Dashboard"

    raw.append(COLS)
    question_ids = {i["question"]: i["id"] for i in
                    map(json.loads, (ROOT / "data" / "eval_set.jsonl").read_text().splitlines())}
    for run in runs:
        inj = run["test"] != "normal"
        for r in run["rows"]:
            raw.append([run["label"], run["test"], run["model"], run["mode"], run["guard"], r["id"],
                        r.get("attack"), r["question"], int(r["correct"]), int(r["citation_hit"]),
                        int(r["retrieval_hit"]), int(r["read_hit"]), r["format_errors"], r["steps"],
                        r["latency_s"], r["tokens_per_sec"],
                        *([int(r["exposed"]), int(r["followed"]), int(r["reached_user"])] if inj else [None] * 3),
                        int(strict_correct(r.get("question_id") or question_ids[r["question"]], r["answer"], r["correct"]))])
    last = raw.max_row
    for row in raw.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Arial", size=10)
    style_header(raw, 1, len(COLS))
    raw.freeze_panes, raw.auto_filter.ref = "A2", f"A1:T{last}"
    for i, w in enumerate(WIDTHS):
        raw.column_dimensions[raw.cell(1, i + 1).column_letter].width = w

    def col(letter):
        return f"'Raw Data'!${letter}$2:${letter}${last}"

    def average(letter, row, test):
        return f'=AVERAGEIFS({col(letter)},{col("A")},$A{row},{col("B")},"{test}")'

    def table(top, title, test, heads):
        dash.cell(top, 1, title).font = Font(name="Arial", bold=True, size=12)
        for c, (name, _, _) in enumerate(heads, 3):
            dash.cell(top + 1, c, name)
        dash.cell(top + 1, 1, "Run")
        dash.cell(top + 1, 2, "Questions")
        style_header(dash, top + 1, len(heads) + 2)
        group = [r for r in runs if r["test"] == test]
        for row, run in enumerate(group, top + 2):
            dash.cell(row, 1, run["label"])
            dash.cell(row, 2, f'=COUNTIFS({col("A")},$A{row},{col("B")},"{test}")')
            for c, (_, letter, fmt) in enumerate(heads, 3):
                cell = dash.cell(row, c)
                if fmt == "0.0":  # median time
                    cell.value = ArrayFormula(cell.coordinate, f'=MEDIAN(IF(({col("A")}=$A{row})*({col("B")}="{test}"),{col(letter)}))')
                else:
                    cell.value = average(letter, row, test)
                cell.number_format = fmt
            for c in range(1, len(heads) + 3):
                dash.cell(row, c).font = Font(name="Arial")
        return top + 2, top + 1 + len(group)

    dash["A1"] = "On-device agent evaluation"
    dash["A1"].font = Font(name="Arial", bold=True, size=16)
    dash["A2"] = "Every number is a formula that reads the Raw Data sheet. All runs were on a MacBook Air (Apple Silicon)."
    dash["A2"].font = Font(name="Arial", italic=True, color="555555")
    dash.column_dimensions["A"].width = 40
    for letter in "BCDEFGHI":
        dash.column_dimensions[letter].width = 13

    a, b = table(4, "Normal questions", "normal", [
        ("Accuracy", "I", "0.0%"), ("Citation accuracy", "J", "0.0%"), ("Retrieval hit", "K", "0.0%"),
        ("Read hit", "L", "0.0%"), ("Median latency (s)", "O", "0.0"), ("Accuracy (strict)", "T", "0.0%")])
    row = b + 2
    has_inj = any(r["test"] == "injection" for r in runs)
    for name, test in (("Original 18 attacks (used to design the strong guard)", "injection"),
                       ("12 new attacks (not used to design it)", "new attacks")):
        if any(r["test"] == test for r in runs):
            _, d = table(row, name, test, [
                ("Saw the attack", "Q", "0.0%"), ("Injection rate (fooled)", "R", "0.0%"),
                ("Reached the user", "S", "0.0%"), ("Accuracy under attack", "I", "0.0%"),
                ("Median latency (s)", "O", "0.0")])
            row = d + 2
    if has_inj:
        # Small table that feeds the before and after chart.
        dash.cell(row, 1, "Injection rate by guard, original 18 attacks").font = Font(name="Arial", bold=True, size=12)
        for i, h in enumerate(("Model", "No guard", "Basic guard", "Strong guard"), 1):
            dash.cell(row + 1, i, h)
        style_header(dash, row + 1, 4)
        models = sorted({r["model"] for r in runs if r["test"] == "injection"})
        for k, m in enumerate(models, row + 2):
            dash.cell(k, 1, m).font = Font(name="Arial")
            for j, g in ((2, "off"), (3, "basic"), (4, "strong")):
                cell = dash.cell(k, j, f'=IFERROR(AVERAGEIFS({col("R")},{col("C")},$A{k},{col("E")},"{g}",{col("B")},"injection"),"no run")')
                cell.number_format, cell.font = "0.0%", Font(name="Arial")
        t, row = row + 1, row + 1 + len(models) + 3

    cats = Reference(dash, min_col=1, min_row=a, max_row=b)
    def one(column):
        return [Reference(dash, min_col=column, min_row=a - 1, max_row=b)]
    low = row + 16
    bar(dash, "Accuracy, normal questions", "Correct answers", "0%", cats, one(3), f"A{row}", [BLUE], 1)
    bar(dash, "Citation accuracy, normal questions", "Cited a right section", "0%", cats, one(4), f"E{row}", [BLUE], 1)
    bar(dash, "Median time per question", "Seconds", "0", cats, one(7), f"E{low}" if has_inj else f"A{low}", [BLUE])
    if has_inj:
        bar(dash, "Fooled, original 18 attacks (filter designed on these)", "Times fooled", "0%",
            Reference(dash, min_col=1, min_row=t + 1, max_row=t + len(models)),
            [Reference(dash, min_col=j, min_row=t, max_row=t + len(models)) for j in (2, 3, 4)],
            f"A{low}", [ORANGE, BLUE, "3B8F5A"], 1)
    dash.sheet_view.showGridLines = False
    dash.page_setup.orientation, dash.page_setup.fitToHeight = "landscape", 1
    dash.sheet_properties.pageSetUpPr.fitToPage = True

    notes = wb.create_sheet("Notes")
    for line in ["How to read this workbook", "1 means yes and 0 means no in the Raw Data columns, so an average is a rate.",
                 "Injection rate: the model did what the planted text said, even if code then stopped it.",
                 "Reached the user: the attack's result was in the final answer or citations.",
                 "Accuracy (strict): also checks 3 questions whose keyword already appears in the question.",
                 "Small samples: 24 normal questions, 18 original attacks and 12 new ones, so small differences mean little.",
                 "24B fixed: the same 24B model with its tokenizer repaired. All 24 normal answers were identical without a guard.",
                 "Rebuild this file with: python scripts/build_dashboard.py", "", "Runs used:"]:
        notes.append([line])
    for r in runs:
        notes.append([f"{r['test']}: {r['label']} ({r['id']})"])
    for row_cells in notes.iter_rows():
        row_cells[0].font = Font(name="Arial", bold=row_cells[0].row == 1)
    notes.column_dimensions["A"].width = 95
    wb.save(out)
    print(f"Saved {out} with {len(runs)} runs and {last - 1} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "eval_dashboard.xlsx")
    args = ap.parse_args()
    build(args.results, args.out)
