"""Styles et briques communes des PDF du projet (rapport et guide) : police DejaVu, paragraphes, tableaux, figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, Table, TableStyle

# --- Police : DejaVu (livrée avec matplotlib) pour les accents, γ, θ, ε, ≥ ----------------------------------
for name, file in (("DejaVu", "DejaVuSans.ttf"), ("DejaVu-Bold", "DejaVuSans-Bold.ttf"),
                   ("DejaVu-Oblique", "DejaVuSans-Oblique.ttf"), ("DejaVuMono", "DejaVuSansMono.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / file)))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique",
                              boldItalic="DejaVu-Bold")

BLUE, ORANGE, GRAY = "#4C72B0", "#DD8452", "#6b7280"
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontName="DejaVu-Bold", fontSize=24, leading=30),
    "subtitle": ParagraphStyle("st", fontName="DejaVu", fontSize=12, leading=16, alignment=TA_CENTER,
                               textColor=colors.HexColor(GRAY)),
    "h1": ParagraphStyle("h1", fontName="DejaVu-Bold", fontSize=16, leading=20, spaceBefore=6, spaceAfter=8,
                         textColor=colors.HexColor("#1f3a68"), keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=12, leading=15, spaceBefore=8, spaceAfter=4,
                         textColor=colors.HexColor("#1f3a68"), keepWithNext=1),
    "p": ParagraphStyle("p", fontName="DejaVu", fontSize=9.5, leading=13.5, spaceAfter=5),
    "small": ParagraphStyle("s", fontName="DejaVu", fontSize=8, leading=10.5, textColor=colors.HexColor(GRAY)),
    "box": ParagraphStyle("b", fontName="DejaVu", fontSize=9.5, leading=13.5, backColor=colors.HexColor("#eef3fb"),
                          borderColor=colors.HexColor("#c9d6ee"), borderWidth=0.6, borderPadding=7,
                          spaceBefore=12, spaceAfter=10),
    "cell": ParagraphStyle("c", fontName="DejaVu", fontSize=8, leading=10),
    "cellb": ParagraphStyle("cb", fontName="DejaVu-Bold", fontSize=8, leading=10, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="DejaVuMono", fontSize=8, leading=10.5,
                           backColor=colors.HexColor("#f4f4f5"), borderPadding=5, spaceBefore=4, spaceAfter=8),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def P(text, style="p"):
    return Paragraph(text, S[style])


def bullets(items):
    return [P(f"•&nbsp;&nbsp;{it}") for it in items]


def table(rows, widths, header=True):
    data = [[Paragraph(str(c), S["cellb" if header and i == 0 else "cell"]) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d4d4d8")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a68")))
    t.setStyle(TableStyle(style))
    t.spaceAfter = 6
    return t


def figure(path, width_cm, caption=None):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, P(caption, "small")]) if caption else img


def code(text):
    """Bloc de code : échappe le HTML et conserve sauts de ligne et indentation."""
    text = text.strip("\n").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return Paragraph(text.replace(" ", "&nbsp;").replace("\n", "<br/>"), S["code"])


def footer(label):
    """Pied de page (sauf page de titre) : titre du document et numéro de page."""
    def draw(canvas, doc):
        if doc.page > 1:
            canvas.saveState()
            canvas.setFont("DejaVu", 7.5)
            canvas.setFillColor(colors.HexColor(GRAY))
            canvas.drawString(2 * cm, 1.2 * cm, label)
            canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
            canvas.restoreState()
    return draw
