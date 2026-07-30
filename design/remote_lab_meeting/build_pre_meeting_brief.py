"""Build the one-page English Remote Lab pre-meeting concept note."""
from pathlib import Path

from reportlab.lib.colors import Color, HexColor, white
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "output" / "pdf" / "opal_remote_lab_pre_meeting_brief_v1.pdf"

NAVY = HexColor("#17324D")
TEAL = HexColor("#007F7B")
GOLD = HexColor("#E3A72F")
INK = HexColor("#24323F")
MUTED = HexColor("#5E6B75")
PALE = HexColor("#EEF6F5")
LIGHT = HexColor("#F5F7F9")
RULE = HexColor("#D8E0E5")


def paragraph(c, text, x, y_top, width, font_size=8.4, leading=10.4,
              color=INK, bold=False):
    style = ParagraphStyle(
        "body",
        fontName="Helvetica-Bold" if bold else "Helvetica",
        fontSize=font_size,
        leading=leading,
        textColor=color,
        alignment=TA_LEFT,
        spaceAfter=0,
    )
    item = Paragraph(text, style)
    _, height = item.wrap(width, 200 * mm)
    item.drawOn(c, x, y_top - height)
    return y_top - height


def section_title(c, title, x, y, width):
    c.setFillColor(TEAL)
    c.setFont("Helvetica-Bold", 9.2)
    c.drawString(x, y, title.upper())
    c.setStrokeColor(RULE)
    c.setLineWidth(0.6)
    start = x + stringWidth(title.upper(), "Helvetica-Bold", 9.2) + 7
    c.line(start, y + 2, x + width, y + 2)
    return y - 7


def bullet(c, text, x, y, width, color=INK, font_size=7.8, leading=9.4):
    c.setFillColor(TEAL)
    c.circle(x + 2.2, y - 3.2, 1.25, fill=1, stroke=0)
    return paragraph(
        c, text, x + 8, y, width - 8, font_size=font_size,
        leading=leading, color=color,
    ) - 3


def flow_box(c, x, y, width, height, number, title, detail):
    c.setFillColor(PALE)
    c.setStrokeColor(Color(0, 0.5, 0.48, alpha=0.25))
    c.roundRect(x, y, width, height, 5, fill=1, stroke=1)
    c.setFillColor(TEAL)
    c.circle(x + 12, y + height - 12, 7, fill=1, stroke=0)
    c.setFillColor(white)
    c.setFont("Helvetica-Bold", 7.6)
    c.drawCentredString(x + 12, y + height - 14.5, str(number))
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 7.7)
    c.drawString(x + 23, y + height - 13.5, title)
    paragraph(c, detail, x + 8, y + height - 25, width - 16,
              font_size=6.8, leading=8.1, color=MUTED)


def build():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(OUTPUT), pagesize=A4)
    c.setTitle("Prospective physical validation of risk-controlled adaptive capacity")
    c.setAuthor("Jia")
    c.setSubject("Pre-meeting concept note for Causal Chambers Remote Lab")
    page_w, page_h = A4

    # Header band
    c.setFillColor(NAVY)
    c.rect(0, page_h - 40 * mm, page_w, 40 * mm, fill=1, stroke=0)
    c.setFillColor(GOLD)
    c.rect(0, page_h - 40 * mm, 6 * mm, 40 * mm, fill=1, stroke=0)
    c.setFillColor(white)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(15 * mm, page_h - 17 * mm,
                 "Prospective physical validation of")
    c.drawString(15 * mm, page_h - 25 * mm,
                 "risk-controlled adaptive capacity")
    c.setFont("Helvetica", 8.5)
    c.setFillColor(HexColor("#D8E8EE"))
    c.drawString(
        15 * mm, page_h - 33 * mm,
        "Pre-meeting concept note | Offline design stage | Jia",
    )

    margin = 15 * mm
    content_w = page_w - 2 * margin
    y = page_h - 48 * mm

    y = section_title(c, "Research question", margin, y, content_w)
    y = paragraph(
        c,
        "When should an autonomous laboratory pay for additional adaptive "
        "experimental capacity, and when should it remain with a simple fixed "
        "strategy? The proposed policy uses a small physical pilot, activates "
        "additional capacity only when supported, and otherwise falls back. "
        "Both genuine activation and correct abstention are scientifically "
        "informative outcomes.",
        margin, y, content_w, font_size=8.6, leading=10.8,
    ) - 7

    # Decision sequence
    gap = 4 * mm
    box_w = (content_w - 4 * gap) / 5
    box_h = 27 * mm
    flow_y = y - box_h
    boxes = [
        ("Context + pilot", "Only pre-decision physical measurements"),
        ("Deployable score", "No truth, oracle or future outcome"),
        ("Choose capacity", "K0 / K1 / K2 or fixed-K fallback"),
        ("Physical action", "Execute the selected nested settings"),
        ("Measured value", "Target reward minus registered costs"),
    ]
    for i, (title, detail) in enumerate(boxes):
        x = margin + i * (box_w + gap)
        flow_box(c, x, flow_y, box_w, box_h, i + 1, title, detail)
        if i < 4:
            c.setStrokeColor(GOLD)
            c.setFillColor(GOLD)
            c.setLineWidth(1.2)
            ax = x + box_w + 1
            ay = flow_y + box_h / 2
            c.line(ax, ay, ax + gap - 2, ay)
            c.line(ax + gap - 5, ay + 2, ax + gap - 2, ay)
            c.line(ax + gap - 5, ay - 2, ax + gap - 2, ay)
    y = flow_y - 8 * mm

    col_gap = 9 * mm
    col_w = (content_w - col_gap) / 2
    left = margin
    right = margin + col_w + col_gap
    left_y = section_title(c, "Candidate physical task", left, y, col_w)
    left_y = bullet(
        c, "<b>Candidate system:</b> Light Tunnel Mk2, subject to capability "
        "and physical-mechanism confirmation.", left, left_y, col_w)
    left_y = bullet(
        c, "<b>Nested capacities:</b> execute 1, 2 or 4 pre-registered "
        "polarizer/illumination settings after the same fixed pilot.",
        left, left_y, col_w)
    left_y = bullet(
        c, "<b>Executed utility:</b> measured target-matching reward minus "
        "pilot, settings, measurement and latency costs.",
        left, left_y, col_w)
    left_y = bullet(
        c, "<b>Characterization:</b> separate full-capacity measurement for "
        "evaluation only; never available to the policy.",
        left, left_y, col_w)

    right_y = section_title(c, "Evidence to be measured", right, y, col_w)
    right_y = bullet(
        c, "<b>Opportunity-absent regimes:</b> exact upper confidence bound "
        "on false activation.", right, right_y, col_w)
    right_y = bullet(
        c, "<b>Positive-opportunity regimes:</b> active-selection rate, "
        "reported as an estimate rather than a pass/fail gate.",
        right, right_y, col_w)
    right_y = bullet(
        c, "<b>Randomized execution:</b> measured value of OPAL versus a "
        "development-frozen fixed-K comparator.", right, right_y, col_w)
    right_y = bullet(
        c, "<b>Safety behaviour:</b> fallback, adverse outcomes, failed runs "
        "and all physical costs are retained and reported.",
        right, right_y, col_w)

    y = min(left_y, right_y) - 3 * mm
    y = section_title(c, "What we need to establish in the meeting",
                      margin, y, content_w)
    q_left = [
        "<b>Chamber and configuration:</b> which system gives the most "
        "physically meaningful nested capacity decision?",
        "<b>Real-time sequence:</b> can one session support pilot, local "
        "decision and selected second-stage instructions?",
        "<b>Independent units:</b> how are hardware resets, carry-over and "
        "calendar blocks defined?",
    ]
    q_right = [
        "<b>Characterization:</b> can full-capacity evaluation be obtained "
        "without invalidating the selected-action measurement?",
        "<b>Data contract:</b> inputs, responses, timestamps, failure flags, "
        "latency, checksums and reset metadata.",
        "<b>Resources:</b> session/queue quotas, typical duration, measurement "
        "limits, pricing and publication/data-release conditions.",
    ]
    qy_left = y
    qy_right = y
    for text in q_left:
        qy_left = bullet(c, text, left, qy_left, col_w,
                         font_size=7.6, leading=9.1)
    for text in q_right:
        qy_right = bullet(c, text, right, qy_right, col_w,
                          font_size=7.6, leading=9.1)
    y = min(qy_left, qy_right) - 3 * mm

    # Planning callout
    callout_h = 24 * mm
    c.setFillColor(LIGHT)
    c.setStrokeColor(RULE)
    c.roundRect(margin, y - callout_h, content_w, callout_h, 6,
                fill=1, stroke=1)
    c.setFillColor(GOLD)
    c.rect(margin, y - callout_h, 4, callout_h, fill=1, stroke=0)
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(margin + 9, y - 10, "PLANNING BOUND, NOT A PURCHASE REQUEST")
    paragraph(
        c,
        "With zero false activations, approximately <b>104 independent NULL "
        "families</b> would be needed to certify risk below 0.05 at a one-sided "
        "level of 0.005. Final scale depends on resets, physical variance, "
        "throughput, quota and cost. A smaller feasibility or estimation study "
        "remains scientifically useful but supports a narrower claim.",
        margin + 9, y - 15, content_w - 18, font_size=7.5,
        leading=9.0, color=INK,
    )
    y -= callout_h + 5 * mm

    # Prospective staging
    y = section_title(
        c, "Prospective staging and non-negotiable boundary",
        margin, y, content_w,
    )
    stage_gap = 5 * mm
    stage_w = (content_w - 2 * stage_gap) / 3
    stage_h = 28 * mm
    stage_y = y - stage_h
    stages = [
        (
            "1  Capability",
            "Confirm chamber, physical task, reset semantics, data fields, "
            "quota and cost. No outcome-based task selection.",
        ),
        (
            "2  Calibration + freeze",
            "Run only the registered calibration; then lock the score, actions, "
            "costs, sample size and secret-seed commitments.",
        ),
        (
            "3  One validation",
            "Randomize OPAL versus fixed K and seal every outcome. Success does "
            "not require universal superiority.",
        ),
    ]
    for i, (title, detail) in enumerate(stages):
        x = margin + i * (stage_w + stage_gap)
        c.setFillColor(PALE if i != 2 else HexColor("#FFF8E8"))
        c.setStrokeColor(RULE)
        c.roundRect(x, stage_y, stage_w, stage_h, 5, fill=1, stroke=1)
        c.setFillColor(NAVY)
        c.setFont("Helvetica-Bold", 8.2)
        c.drawString(x + 8, stage_y + stage_h - 13, title)
        paragraph(
            c, detail, x + 8, stage_y + stage_h - 21, stage_w - 16,
            font_size=7.2, leading=8.7, color=MUTED,
        )

    # Footer
    c.setStrokeColor(RULE)
    c.line(margin, 13 * mm, page_w - margin, 13 * mm)
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 6.8)
    c.drawString(
        margin, 8.5 * mm,
        "Current status: offline implementation only; no Remote Lab request "
        "or physical result has been generated.",
    )
    c.drawRightString(
        page_w - margin, 8.5 * mm,
        "Prepared for technical feasibility discussion",
    )

    c.showPage()
    c.save()


if __name__ == "__main__":
    build()
