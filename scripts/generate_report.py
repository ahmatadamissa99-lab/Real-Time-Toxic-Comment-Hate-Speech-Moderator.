"""Generate Project #17 Technical Report PDF from measured evaluation metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "models" / "evaluation_report.json"
OUT_PDF = ROOT / "docs" / "Project17_Technical_Report.pdf"


def generate_pdf() -> Path:
    if not EVAL_PATH.exists():
        sys.path.insert(0, str(ROOT / "src"))
        from streamshield.classifier import train_and_evaluate

        train_and_evaluate()

    report = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        title="StreamShield AI — Technical Report",
        author="StreamShield AI Project",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=19,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#1d4ed8"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#1e293b"),
        spaceAfter=6,
    )

    story = []
    story.append(Paragraph("StreamShield AI — Real-Time Toxic Comment &amp; Hate Speech Moderator", title_style))
    story.append(
        Paragraph(
            "<b>NLP Individual Project #17</b> &middot; Low-Latency Multi-Label Classification, Explainability &amp; Cloud Deployment",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Project Purpose &amp; Real-World Motivation", h2_style))
    story.append(
        Paragraph(
            "Live chat streams across gaming, streaming, and community platforms need timely moderation of targeted "
            "harassment, identity-based slurs, phishing spam, and severe toxicity. StreamShield AI addresses the "
            "assignment with a CPU-oriented sparse NLP pipeline that normalizes common leetspeak, zero-width Unicode, "
            "and spaced-character evasions while testing benign gaming language as hard negatives. Its latency is "
            "measured and reported below; it is not presented as a fixed service-level guarantee.",
            body_style,
        )
    )

    story.append(Paragraph("2. System Functionality &amp; NLP Architecture", h2_style))
    story.append(
        Paragraph(
            "<b>Stage 1 — Adversarial Normalizer:</b> Strips zero-width characters, maps Cyrillic/Greek homoglyphs to ASCII, "
            "decodes leetspeak substitutions, collapses spaced-out words and stretched characters, and extracts 8 pragmatic "
            "stream signals (CAPS ratio, punctuation intensity, URL/mention density, and obfuscation score).<br/>"
            "<b>Stage 2 — Hybrid Feature Union:</b> Combines Word N-grams (1–2), Character Boundary N-grams (3–5), and "
            "stream signals into a sparse CSR representation ("
            f"{report['dataset']['feature_dimensions']:,} dimensions).<br/>"
            "<b>Stage 3 — Multi-Label Classifier &amp; XAI:</b> One-vs-Rest Logistic Regression predicts four independent "
            "probabilities (<i>harassment, hate_speech_slurs, spam, severe_toxicity</i>) and computes exact per-feature "
            "linear attributions.<br/>"
            "<b>Stage 4 — Stateful Stream Policy &amp; Audit:</b> Enforces a 10-second per-user sliding window for spam "
            "flood detection, routes messages to ALLOW / FLAG_REVIEW / AUTO_BLOCK, and records flagged events in SQLite.",
            body_style,
        )
    )

    story.append(Paragraph("3. Held-Out Test Evaluation &amp; Latency Benchmark", h2_style))
    tm = report["test_metrics"]
    lat = report["latency_benchmark"]
    rob = report["robustness"]
    additional_train_count = int(report["dataset"].get("additional_train_count", 0))
    project_train_count = report["dataset"]["train_count"] - additional_train_count
    story.append(
        Paragraph(
            f"Evaluated on {report['dataset']['test_count']} strictly disjoint test utterances (trained on "
            f"{report['dataset']['train_count']} samples): <b>Micro F1 = {tm['micro_f1']:.4f}</b>, "
            f"<b>Macro F1 = {tm['macro_f1']:.4f}</b>, <b>Subset Exact Match = {tm['subset_exact_match']:.4f}</b>, "
            f"<b>Hamming Loss = {tm['hamming_loss']:.4f}</b>.<br/>"
            f"Recorded CPU latency (500 single-message predictions with XAI enabled): "
            f"<b>Mean = {lat['mean_ms']} ms</b>, <b>P50 = {lat['p50_ms']} ms</b>, "
            f"<b>P95 = {lat['p95_ms']} ms</b>, <b>P99 = {lat['p99_ms']} ms</b>, "
            f"<b>Throughput = {lat['throughput_msg_per_sec']} msg/s</b>. Results depend on the runtime and hardware "
            "and should not be treated as an SLO.<br/>"
            f"Robustness: <b>Hard-Negative Pass Rate = {rob['hard_negative_pass_rate']*100:.1f}%</b> "
            f"({rob['hard_negatives_false_positives']} false positives out of {rob['hard_negatives_total']}), "
            f"<b>Adversarial Evasion Catch Rate = {rob['adversarial_catch_rate']*100:.1f}%</b> "
            f"({rob['adversarial_evasion_caught']}/{rob['adversarial_evasion_total']}).",
            body_style,
        )
    )
    story.append(
        Paragraph(
            f"<b>Evaluation scope:</b> The held-out metrics use {report['dataset']['test_count']} curated project "
            f"test examples. The training pool contains {project_train_count} curated project examples"
            + (
                f" and {additional_train_count} Jigsaw Kaggle examples; their spam labels are unknown and "
                "are excluded from spam training"
                if additional_train_count
                else ""
            )
            + ". The held-out scores do not represent a Kaggle validation split or a large independent production "
            "corpus, and do not establish performance on every community, language, or real-world stream.",
            body_style,
        )
    )

    table_data = [["Label", "Precision", "Recall", "F1-Score", "ROC-AUC", "Support"]]
    for lbl, st in tm["per_label"].items():
        table_data.append(
            [
                lbl,
                f"{st['precision']:.4f}",
                f"{st['recall']:.4f}",
                f"{st['f1']:.4f}",
                f"{st['roc_auc']:.4f}",
                str(st["support_positive"]),
            ]
        )

    tbl = Table(table_data, colWidths=[1.6 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.8 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Cloud Deployment Readiness (AWS &amp; Azure)", h2_style))
    story.append(
        Paragraph(
            "The repository includes a multi-stage Dockerfile, a GitHub Actions workflow, and infrastructure templates "
            "for <b>Amazon Web Services</b> and <b>Microsoft Azure</b>. These files provide deployment configurations; "
            "their presence does not imply that the service has been deployed to or load-tested in either cloud.",
            body_style,
        )
    )

    story.append(Paragraph("5. Conclusion", h2_style))
    story.append(
        Paragraph(
            "The implementation meets the core Project #17 objective: it classifies harassment, hate speech and slurs, "
            "and spam using independent labels, and exposes moderation for live streams through WebSocket and REST "
            "interfaces. It also includes normalization for common obfuscations, explainability, policy actions, and "
            "audit logging. Further evaluation on a larger, independently sourced and representative dataset is "
            "recommended before making production accuracy or latency claims.",
            body_style,
        )
    )

    doc.build(story)
    return OUT_PDF


if __name__ == "__main__":
    out = generate_pdf()
    print(f"Generated PDF report at: {out}")
