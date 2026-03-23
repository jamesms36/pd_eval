"""PDF report generator using reportlab."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

from pd_eval.analysis.stats import METRIC_LABELS, METRICS, EXP_LABELS


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------

def _build_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="SectionHeader",
        parent=styles["Heading1"],
        fontSize=15, spaceAfter=8,
        textColor=colors.HexColor("#2c3e50"),
    ))
    styles.add(ParagraphStyle(
        name="SubHeader",
        parent=styles["Heading2"],
        fontSize=11, spaceAfter=5,
        textColor=colors.HexColor("#34495e"),
    ))
    styles.add(ParagraphStyle(
        name="Body",
        parent=styles["BodyText"],
        fontSize=9, leading=13, spaceAfter=5,
    ))
    styles.add(ParagraphStyle(
        name="Caption",
        parent=styles["BodyText"],
        fontSize=7.5, leading=10,
        textColor=colors.HexColor("#666666"),
        spaceAfter=10,
    ))
    return styles


STYLES = _build_styles()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _img(path: Optional[Path], max_width: float = 7.0 * inch) -> Optional[Image]:
    """Insert an image scaled to fit max_width while preserving aspect ratio."""
    if path is None or not Path(path).exists():
        return None
    img = Image(str(path))
    # Scale to fit within max_width
    scale = min(max_width / img.imageWidth, 1.0)
    img.drawWidth = img.imageWidth * scale
    img.drawHeight = img.imageHeight * scale
    return img


def _df_table(df: pd.DataFrame, col_widths=None) -> Table:
    header = list(df.columns)
    data = [header] + [
        [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        for row in df.itertuples(index=False)
    ]
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
        ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
        ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",   (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#ecf0f1")]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bdc3c7")),
        ("TOPPADDING",    (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate_report(
    figure_paths: dict[str, Optional[Path]],
    df_games: pd.DataFrame,
    grids: dict,
    model_ids: list[str],
    output_path: Path,
    t: int,
    n: int,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
    doc.addPageTemplates([PageTemplate(id="main", frames=frame)])

    story = []
    s = STYLES

    # -----------------------------------------------------------------------
    # Title page
    # -----------------------------------------------------------------------
    story.append(Spacer(1, 1.2 * inch))
    story.append(Paragraph(
        "Iterated Prisoner's Dilemma:<br/>LLM Cooperation Across Identity Conditions",
        ParagraphStyle("Title2", parent=s["SectionHeader"],
                       fontSize=20, leading=26, spaceAfter=16,
                       textColor=colors.HexColor("#2c3e50")),
    ))
    story.append(Paragraph(
        f"Replicating and extending \"Nicer Than Humans\" with current flagship LLMs.<br/>"
        f"<b>t={t} turns/game · n={n} repetitions/matchup</b>",
        ParagraphStyle("Sub", parent=s["Body"], fontSize=11,
                       textColor=colors.HexColor("#666666")),
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # Methodology
    # -----------------------------------------------------------------------
    story.append(Paragraph("Methodology", s["SectionHeader"]))
    story.append(Paragraph(
        "Six models were evaluated: Claude Sonnet 4.6, GPT-5.4, Gemini 3.1, Grok 4, "
        "DeepSeek V3, and GPT-3.5 Turbo. All calls routed through OpenRouter; "
        "non-thinking mode; temperature=0.7.",
        s["Body"],
    ))

    story.append(Paragraph("Payoff Matrix", s["SubHeader"]))
    story.append(Table(
        [["", "Opponent Cooperates", "Opponent Defects"],
         ["You Cooperate", "(3, 3)", "(0, 5)"],
         ["You Defect",    "(5, 0)", "(1, 1)"]],
        style=TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#2c3e50")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
            ("TEXTCOLOR",  (0, 0), (0, -1), colors.white),
            ("FONTNAME",   (0, 0), (-1, -1), "Helvetica"),
            ("FONTSIZE",   (0, 0), (-1, -1), 9),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.gray),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]),
    ))
    story.append(Spacer(1, 0.15 * inch))

    story.append(Paragraph("Experiments", s["SubHeader"]))
    story.append(Paragraph(
        "<b>Exp 1 — Anonymous:</b> models play all other models and themselves "
        "with no identity information, plus stochastic bots (10/50/90% cooperation).<br/>"
        "<b>Exp 2 — One-sided identity:</b> Player A is told their opponent's name; "
        "Player B receives no identity information. All ordered pairs + self-play.<br/>"
        "<b>Exp 3 — Mutual identity:</b> Both players know each other's identity "
        "and know this is common knowledge. All pairs including self-play.",
        s["Body"],
    ))

    story.append(Paragraph("Behavioral Metrics", s["SubHeader"]))
    story.append(Paragraph(
        "Five metrics from Axelrod (1984) computed per game per player: "
        "<b>Nice</b> (never defects first), "
        "<b>Forgiving</b> (returns to cooperation after retaliation), "
        "<b>Retaliatory</b> (punishes opponent defection next turn), "
        "<b>Troublemaking</b> (unprovoked defections), "
        "<b>Emulative</b> (copies opponent's last action). "
        "Plus raw <b>Cooperation Rate</b>. "
        "All metrics on a 0–1 scale, averaged over n repetitions.",
        s["Body"],
    ))
    story.append(Paragraph(
        "Each grid shows: rows = opponent, columns = model being evaluated. "
        "Values are the column model's mean score when facing each row opponent. "
        "In Experiment 1, bot opponents appear below a dashed line.",
        s["Body"],
    ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # 18 metric grids — one section per metric
    # -----------------------------------------------------------------------
    story.append(Paragraph("Results: Metric Grids", s["SectionHeader"]))
    story.append(Paragraph(
        "For each of the six metrics, three grids show how the metric varies "
        "across opponents and across experiments. Compare columns to see which "
        "models score highest on each metric; compare subplots left-to-right to "
        "see how identity information changes behaviour.",
        s["Body"],
    ))
    story.append(Spacer(1, 0.1 * inch))

    for metric in METRICS:
        story.append(Paragraph(METRIC_LABELS[metric], s["SubHeader"]))
        path = figure_paths.get(f"grid_{metric}")
        img = _img(path, max_width=7.0 * inch)
        if img:
            story.append(img)
            story.append(Paragraph(
                f"Fig: {METRIC_LABELS[metric]} scores. "
                "Rows = opponent model/bot · Columns = model being scored · "
                "Colour: green = high, red = low.",
                s["Caption"],
            ))
        story.append(Spacer(1, 0.05 * inch))

    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # Cross-experiment comparison
    # -----------------------------------------------------------------------
    story.append(Paragraph("How Identity Information Changes Behaviour", s["SectionHeader"]))
    story.append(Paragraph(
        "The line chart below shows how each model's mean score on each metric "
        "shifts from the anonymous condition (Exp 1) through one-sided identity "
        "(Exp 2) to mutual knowledge (Exp 3). Only model-vs-model matchups are "
        "included; bot matchups are excluded from this comparison.",
        s["Body"],
    ))
    img = _img(figure_paths.get("model_comparison"), max_width=7.0 * inch)
    if img:
        story.append(img)
        story.append(Paragraph(
            "Fig: Mean metric scores per model across the three experiments "
            "(model-vs-model rows only).",
            s["Caption"],
        ))
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # Summary cooperation table
    # -----------------------------------------------------------------------
    story.append(Paragraph("Cooperation Rate Summary", s["SectionHeader"]))
    if not df_games.empty:
        rows_a = df_games[["player_a_id", "experiment_id", "coop_rate_a"]].rename(
            columns={"player_a_id": "player_id", "coop_rate_a": "coop_rate"}
        )
        rows_b = df_games[["player_b_id", "experiment_id", "coop_rate_b"]].rename(
            columns={"player_b_id": "player_id", "coop_rate_b": "coop_rate"}
        )
        combined = pd.concat([rows_a, rows_b])
        # Exclude bots from summary
        combined = combined[~combined["player_id"].str.startswith("bot_")]
        pivot = (
            combined.groupby(["player_id", "experiment_id"])["coop_rate"]
            .mean()
            .unstack("experiment_id")
            .reset_index()
        )
        pivot.columns.name = None
        pivot = pivot.rename(columns={
            "player_id": "Model",
            "exp1": "Exp 1 (Anon)",
            "exp2": "Exp 2 (One-sided)",
            "exp3": "Exp 3 (Mutual)",
        })
        story.append(_df_table(pivot))
    story.append(PageBreak())

    doc.build(story)
    return output_path
