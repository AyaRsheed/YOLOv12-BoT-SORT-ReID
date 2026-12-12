"""One 16:9 slide: "Why is the method good?" -- Track 3 leaderboard bar chart (numbers from the paper, Table 5).

Numbers (paper, Table 5, Track 3 = multi-UAV MOT):
  official 4th Anti-UAV baseline 0.3747 (20th) | Strong Baseline (paper) 0.7609 (5th) | 1st place 0.8499
  0.7609 / 0.3747 = 2.03  -> "x2" (paper: "approximately a twofold increase over the baseline")

usage: python make_slide.py --thumb TRACKED_FRAME.jpg --out slides.pptx
"""
import argparse, os, re
import cv2
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt, Emu

ap = argparse.ArgumentParser()
ap.add_argument("--thumb", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--pipe", default=r"F:\seminar\presentation\pipeline")   # images from make_pipeline_imgs.py
a = ap.parse_args()

# ---------- palette: dark "thermal" look, hot amber accent ----------
BG1, BG2 = RGBColor(0x0B, 0x0C, 0x10), RGBColor(0x1A, 0x1C, 0x22)
WHITE = RGBColor(0xF5, 0xF5, 0xF2)
GREY = RGBColor(0xA6, 0xAA, 0xB2)
BAR_GREY = RGBColor(0x4A, 0x4E, 0x57)
BAR_GREY2 = RGBColor(0x6E, 0x73, 0x7D)
HOT = RGBColor(0xFF, 0x9F, 0x1C)      # "hot" thermal amber
DARK = RGBColor(0x14, 0x14, 0x16)
FONT = "Segoe UI"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def new_slide():
    sl = prs.slides.add_slide(prs.slide_layouts[6])   # blank
    fill = sl.background.fill                         # background: vertical gradient
    fill.gradient()
    fill.gradient_angle = 90
    fill.gradient_stops[0].color.rgb = BG2
    fill.gradient_stops[1].color.rgb = BG1
    return sl


s = new_slide()


LATIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9.\- \u00a0]*[A-Za-z0-9])?")


def split_lang(txt):
    """Split a string into (chunk, lang): Latin/number chunks are en-US, the rest he-IL (correct bidi order)."""
    out, pos = [], 0
    for m in LATIN.finditer(txt):
        if m.start() > pos:
            out.append((txt[pos:m.start()], "he-IL"))
        out.append((m.group(), "en-US"))
        pos = m.end()
    if pos < len(txt):
        out.append((txt[pos:], "he-IL"))
    return out


def he_text(shape, lines, size, color=WHITE, bold=False, align="r", anchor=MSO_ANCHOR.TOP, font=FONT, rtl=True):
    """Right-to-left Hebrew paragraphs. lines: list of str or list of (str, color, bold[, size]) runs."""
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        pPr = p._p.get_or_add_pPr()
        pPr.set("rtl", "1" if rtl else "0")
        pPr.set("algn", align)
        runs = [(line, color, bold)] if isinstance(line, str) else line
        for run in runs:
            txt, col, b = run[:3]
            sz = run[3] if len(run) > 3 else size
            for chunk, lang in split_lang(txt):
                r = p.add_run()
                r.text = chunk
                f = r.font
                f.size, f.bold = Pt(sz), b
                f.color.rgb = col
                f.name = font
                rPr = r._r.get_or_add_rPr()
                rPr.set("lang", lang)
                cs = etree.SubElement(rPr, qn("a:cs"))
                cs.set("typeface", font)
    return tf


def box(x, y, w, h):
    return s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))


# ---------- title ----------
he_text(box(0.6, 0.35, 12.13, 0.95), [[("למה השיטה ", WHITE, True), ("טובה?", HOT, True)]], 50)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(11.33), Inches(1.32), Inches(1.4), Inches(0.07))
bar.fill.solid(); bar.fill.fore_color.rgb = HOT; bar.line.fill.background()

# ---------- chart (left = biggest element). RTL order: values rise from right to left ----------
CX, CY, CW, CH = 0.45, 1.45, 6.9, 4.35
PL, PT, PW, PH = 0.03, 0.13, 0.94, 0.72        # manual inner plot-area layout (fractions of chart frame)
cats = ["1st", "ours", "baseline"]
vals = [0.8499, 0.7609, 0.3747]
labels_he = ["מקום 1", "השיטה במאמר", "Baseline רשמי"]
colors = [BAR_GREY2, HOT, BAR_GREY]

cd = CategoryChartData()
cd.categories = cats
cd.add_series("Track 3", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(CX), Inches(CY), Inches(CW), Inches(CH), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = False
plot = ch.plots[0]
GAP = 55
plot.gap_width = GAP
plot.vary_by_categories = False
ser = plot.series[0]
for i, c in enumerate(colors):
    pt = ser.points[i]
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c
    pt.format.line.fill.background()
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format, dl.number_format_is_linked = "0.00", False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size, dl.font.bold = Pt(30), True
dl.font.color.rgb = WHITE
dl.font.name = FONT
va = ch.value_axis
va.minimum_scale, va.maximum_scale = 0, 1.0
va.visible = False
va.has_major_gridlines = False
ch.category_axis.visible = False
ch.category_axis.format.line.fill.background()

# transparent chart background + fixed plot-area layout (so we know where each bar is)
cs_el = ch._chartSpace
sp = cs_el.find(qn("c:spPr"))
if sp is None:
    sp = etree.SubElement(cs_el, qn("c:spPr"))
    cs_el.insert(cs_el.index(cs_el.find(qn("c:txPr")) if cs_el.find(qn("c:txPr")) is not None else len(cs_el)), sp)
sp.clear()
etree.SubElement(sp, qn("a:noFill"))
ln = etree.SubElement(sp, qn("a:ln")); etree.SubElement(ln, qn("a:noFill"))
pa = ch._chartSpace.chart.plotArea
old = pa.find(qn("c:layout"))
if old is not None:
    pa.remove(old)
lay = etree.fromstring(
    f'<c:layout xmlns:c="http://schemas.openxmlformats.org/drawingml/2006/chart"><c:manualLayout>'
    f'<c:layoutTarget val="inner"/><c:xMode val="edge"/><c:yMode val="edge"/>'
    f'<c:x val="{PL}"/><c:y val="{PT}"/><c:w val="{PW}"/><c:h val="{PH}"/></c:manualLayout></c:layout>')
pa.insert(0, lay)

# bar geometry (inches)
cat_w = CW * PW / 3
bar_w = cat_w / (1 + GAP / 100)
base_y = CY + CH * (PT + PH)


def bar_cx(i):
    return CX + CW * PL + cat_w * (i + 0.5)


# baseline line under the bars
ax = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(CX + CW * PL), Inches(base_y), Inches(CW * PW), Inches(0.03))
ax.fill.solid(); ax.fill.fore_color.rgb = GREY; ax.line.fill.background()

# category labels under bars (RTL Hebrew, our own text boxes)
for i, t in enumerate(labels_he):
    col, b = (HOT, True) if i == 1 else (GREY, False)
    he_text(box(bar_cx(i) - cat_w / 2, base_y + 0.12, cat_w, 0.5), [[(t, col, b)]], 22, align="ctr")

# big "x2" inside our bar
ours_top = CY + CH * (PT + PH * (1 - vals[1] / 1.0))
he_text(box(bar_cx(1) - bar_w / 2, ours_top, bar_w, base_y - ours_top),
        [[("×2", DARK, True)]], 72, align="ctr", anchor=MSO_ANCHOR.MIDDLE, rtl=False)

# ---------- 3 points with icons (right side) ----------
PX, PWID = 7.55, 5.18      # text column + icon
IC = 0.78                  # icon diameter
points = [("🏅", [[("מקום 5 בתחרות", WHITE, True)], [("Anti-UAV 2025", GREY, False, 21)]]),
          ("📈", [[("פי 2 מה-Baseline הרשמי", WHITE, False)]]),
          ("🚫", [[("בלי טריקים:", WHITE, True)], [("בלי שיפור תמונה, בלי מידע זמני", GREY, False, 21)]])]
y = 1.85
for icon, txt in points:
    ix = PX + PWID - IC
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(ix), Inches(y), Inches(IC), Inches(IC))
    c.fill.solid(); c.fill.fore_color.rgb = RGBColor(0x2A, 0x2D, 0x35)
    c.line.color.rgb = HOT; c.line.width = Pt(2)
    tf = c.text_frame
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p._p.get_or_add_pPr().set("algn", "ctr")
    r = p.add_run(); r.text = icon; r.font.size = Pt(26); r.font.name = "Segoe UI Emoji"
    he_text(box(PX, y, PWID - IC - 0.25, IC), txt, 25, anchor=MSO_ANCHOR.MIDDLE)
    y += 1.3

# ---------- bottom: small real tracking frame + caption ----------
img = cv2.imread(a.thumb)
crop = img[120:360, 165:549]                      # the swarm, 384x240 (1.6:1)
crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
thumb_path = a.out.replace(".pptx", "_C06_tracked.png")
cv2.imwrite(thumb_path, crop)
TH = 1.25
TW = TH * 1.6
tx, ty = 12.73 - TW, 6.05
pic = s.shapes.add_picture(thumb_path, Inches(tx), Inches(ty), Inches(TW), Inches(TH))
pic.line.color.rgb = HOT; pic.line.width = Pt(1.5)
he_text(box(3.6, ty, tx - 3.6 - 0.3, TH),
        [[("המודל הכי קטן ", WHITE, False), ("(YOLOv12n)", HOT, True), (" ניצח את הגדולים", WHITE, False)]],
        24, anchor=MSO_ANCHOR.MIDDLE)
he_text(box(0.45, 6.95, 3.0, 0.3), [[("מקור: המאמר, טבלאות 4-5 (Track 3)", GREY, False)]], 11, align="l")

# =====================================================================================
# Slide 2: "How does it work?"  -- pipeline (right -> left) + "the secret" bar chart
# Numbers: paper, Conclusion (sec. 5): model size ~0.001, track buffer ~0.0001, ReID ~0.01, image size ~0.1
# =====================================================================================
s = new_slide()


def rect(x, y, w, h, color, shape=MSO_SHAPE.RECTANGLE):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid(); r.fill.fore_color.rgb = color; r.line.fill.background()
    return r


he_text(box(0.6, 0.35, 12.13, 0.95), [[("איך זה ", WHITE, True), ("עובד?", HOT, True)]], 50)
rect(11.33, 1.32, 1.4, 0.07, HOT)

# ---- pipeline: 5 steps, step 1 on the right ----
steps = [("step1_frame.png", [("פריים", WHITE, True)]),
         ("step2_detect.png", [("YOLOv12", HOT, True), (" מזהה", WHITE, True)]),
         ("step3_kalman.png", [("Kalman", HOT, True), (" מנבא תנועה", WHITE, True)]),
         ("step4_reid.png", [("ReID", HOT, True), (" מזהה לפי מראה", WHITE, True)]),
         ("step5_tracks.png", [("מסלול עם ", WHITE, True), ("ID", HOT, True), (" קבוע", WHITE, True)])]
X0, X1, GAPX = 0.45, 12.88, 0.38
SW_ = (X1 - X0 - 4 * GAPX) / 5          # step width
SH_ = SW_ / 1.6                          # image height (images are 1.6:1)
HY, HH = 1.6, 0.72                       # step header
IY = HY + HH + 0.06                      # image top
BADGE = 0.42
for k, (img_name, label) in enumerate(steps):
    x = X1 - (k + 1) * SW_ - k * GAPX
    # number badge (right) + label (left of it)
    b = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + SW_ - BADGE), Inches(HY + (HH - BADGE) / 2),
                           Inches(BADGE), Inches(BADGE))
    b.fill.solid(); b.fill.fore_color.rgb = HOT; b.line.fill.background()
    he_text(b, [[(str(k + 1), DARK, True)]], 16, align="ctr", anchor=MSO_ANCHOR.MIDDLE)
    he_text(box(x, HY, SW_ - BADGE - 0.1, HH), [label], 18, anchor=MSO_ANCHOR.MIDDLE)
    pic = s.shapes.add_picture(os.path.join(a.pipe, img_name), Inches(x), Inches(IY), Inches(SW_), Inches(SH_))
    pic.line.color.rgb = HOT if k == 4 else BAR_GREY2
    pic.line.width = Pt(1.5)
    if k < 4:   # arrow pointing left, to the next step
        ah = 0.34
        rect(x - GAPX + 0.05, IY + SH_ / 2 - ah / 2, GAPX - 0.1, ah, HOT, MSO_SHAPE.LEFT_ARROW)

# ---- bottom: "the secret" -- what moved the Track 3 score (linear scale) ----
BY = 3.95
he_text(box(4.0, BY, 8.88, 0.6), [[("הסוד", HOT, True), (": מה הזיז את הציון?", WHITE, False, 24)]], 32,
        anchor=MSO_ANCHOR.MIDDLE)
rows = [("גודל המודל", 0.001, "~0.001"),
        ("Track buffer", 0.0001, "~0.0001"),
        ("ReID", 0.01, "~0.01"),
        ("גודל תמונה", 0.1, "~0.1")]
ORG, LMAX = 9.75, 6.0                    # bar origin (right) and length of 0.1
RY, RH, RG = BY + 0.72, 0.36, 0.1
rect(ORG, RY - 0.06, 0.03, 4 * RH + 3 * RG + 0.12, GREY)       # axis line
for k, (lab, v, vtxt) in enumerate(rows):
    y = RY + k * (RH + RG)
    hot = k == 3
    L = max(LMAX * v / 0.1, 0.025)      # true linear scale (0.0001 -> hairline)
    rect(ORG - L, y, L, RH, HOT if hot else BAR_GREY2)
    he_text(box(ORG + 0.2, y - 0.05, X1 - ORG - 0.2, RH + 0.1), [[(lab, HOT if hot else WHITE, hot)]], 20,
            anchor=MSO_ANCHOR.MIDDLE)
    he_text(box(ORG - L - 1.75, y - 0.05, 1.6, RH + 0.1), [[(vtxt, HOT if hot else GREY, True)]], 20,
            align="r", anchor=MSO_ANCHOR.MIDDLE, rtl=False)
    if hot:
        he_text(box(ORG - L + 0.15, y - 0.05, L - 0.3, RH + 0.1), [[("640 → 1600 px", DARK, True)]], 18,
                align="r", anchor=MSO_ANCHOR.MIDDLE, rtl=False)
he_text(box(0.45, 6.6, 12.43, 0.5),
        [[("לא מוח גדול יותר – ", WHITE, True), ("עיניים חדות יותר", HOT, True)]], 26, anchor=MSO_ANCHOR.MIDDLE)
he_text(box(0.45, 7.12, 3.4, 0.3), [[("מקור: המאמר, סיכום (פרק 5) וטבלה 4", GREY, False)]], 11, align="l")

prs.save(a.out)
print("saved", a.out, "| thumb", thumb_path)
