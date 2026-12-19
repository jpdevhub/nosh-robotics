from inspect_cases import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from PIL import Image
import csv, os
from textwrap import wrap

c = Canvas("Nosh-Egg-Report.pdf", pagesize=(600, 820))
c.setTitle("Egg segmentation and tracking | Karan Singh")
ink = "#122B3C"
teal = "#08796F"


def text(x, y, s, n=11, b=False, col=ink):
    c.setFillColor(HexColor(col))
    c.setFont("Helvetica-Bold" if b else "Helvetica", n)
    c.drawString(x, 820 - y, s)


def para(y, s):
    for line in wrap(s, 97):
        text(38, y, line)
        y += 15
    return y


def page(n, title):
    text(
        38,
        38,
        "KARAN SINGH     /     NOSH ROBOTICS     /     COMPUTER VISION",
        10,
        True,
        teal,
    )
    text(38, 84, title, 25, True)
    text(38, 798, "EGG SEGMENTATION AND TRACKING", 9, True, teal)
    text(527, 798, f"0{n} / 03", 9, True)


def rows(file):
    with open(file + ".csv") as f:
        return list(csv.DictReader(f))


def mean(d, k):
    return np.mean([float(r[k]) for r in d])


dev = rows("dev_arcs")
ev = rows("eval_arcs")
page(1, "Finding eggs from partial outlines")
para(
    119,
    "An ellipse fitted to a visible section of shell recovered eggs that thresholding missed. On 22 held-out images the method reached 0.834 mean IoU against prompted SlimSAM masks. Its development score was 0.631 across a wider range of backgrounds.",
)
for j, k in enumerate(["iou", "dice", "precision", "recall"]):
    x = 38 + 133 * j
    text(x, 192, k.upper(), 10, True, teal)
    text(x, 222, f"{mean(ev,k):.3f}", 24, True)
    text(x, 242, f"Dev   {mean(dev,k):.3f}", 10)
text(38, 285, "01    Reference masks", 15, True, teal)
para(
    310,
    "The Roboflow egg v1 archive contains 110 square images and folder labels. Each visible egg received a manually specified centre and horizontal and vertical radii on a 90 x 90 grid. A quantized SlimSAM-77-uniform encoder processes the RGB image at 1024 x 1024. The decoder receives three arrangements of positive interior and negative exterior points per egg.",
)
para(
    398,
    "Of nine proposals, the one with the highest predicted quality plus overlap with the prompt ellipse wins. Positive logits connected to the centre are retained and combined across eggs. Visual review informed prompt corrections. These are model references, with a shape bias that may favour ellipse fitting. They are not human-traced truth.",
)
text(38, 488, "02    Holding out entire scenes", 15, True, teal)
para(
    514,
    "Images were grouped visually by recurring background and setup before tuning. Wood, keyboard and woven mat were reserved together. The remaining 17 groups formed development. No group spans both partitions. Visual grouping cannot rule out shared objects or capture sessions.",
)
for j, g in enumerate(["wood", "keyboard", "mat"]):
    d = [r for r in ev if r["scene"] == g]
    v = mean(d, "iou")
    y = 586 + j * 26
    text(38, y, f"{g.capitalize()}  (n={len(d)})", 11, True)
    c.setFillColor(HexColor(teal))
    c.rect(170, 820 - y, 330 * v, 10, fill=1, stroke=0)
    text(514, y, f"{v:.3f}")
text(38, 675, "Mean IoU by evaluation scene   /   Bar scale 0 to 1", 10, True, teal)
para(
    704,
    "Wood contributes 15 of 22 evaluation images. The four development images on foil scored zero mean IoU. This difference in scene difficulty limits generalization. A stronger follow-up would rotate the held-out groups and audit reference masks independently.",
)
c.showPage()
page(2, "Development experiment log")
para(
    119,
    "All six trials use the same 88 images. Mean per-image IoU determines selection. The classical predictor receives only BGR pixels. Prompt coordinates and reference masks are excluded from inference.",
)
for j, (m, title, desc) in enumerate(
    [
        (
            "otsu",
            "Global threshold",
            "Start with Otsu on blurred 320 px grayscale to test brightness alone. Recall reached 0.856, but pale surfaces dominated foreground. Discard.",
        ),
        (
            "white",
            "Low saturation",
            "Require HSV saturation below 55 and value above 150. Close 7 x 7 gaps to reconnect highlights. Precision rose to 0.350, still too low on light backgrounds. Retain as a baseline.",
        ),
        (
            "oval",
            "One closed ellipse",
            "Sweep value from 100 to 240 by 20 at saturation below 65. Close 5 x 5 gaps, then score oval contours for compactness, brightness and uniformity. One winner missed additional eggs. Discard.",
        ),
        (
            "edges",
            "Multiple closed contours",
            "Add grayscale thresholds from 40 to 235 by 15 and Canny 15/45. Allow extra candidates scoring at least 1.58 with at most 12% overlap. Recall remained 0.360 because incomplete rims rarely closed. Discard.",
        ),
        (
            "arcs",
            "Partial contour fitting",
            "Use Canny 9/18 and 35/70 on gray and saturation at 256 px. Fit whole contours and 80 or 150 point windows. Compare colour at 90% and 110% of the radii along 64 directions. Keep for best development IoU.",
        ),
        (
            "narrow",
            "Tighter edge sampling",
            "Blend the original contrast with a 95% to 105% band at 60/40. Raise the interior noise penalty from 0.006 to 0.009 to reject texture. Precision rose to 0.754 but recall fell to 0.670. Discard.",
        ),
    ]
):
    d = rows("dev_" + m)
    y = 186 + 89 * j
    text(38, y, f"{j+1}   {title}", 13, True, teal)
    text(370, y, "IoU %.3f     Dice %.3f" % (mean(d, "iou"), mean(d, "dice")), 11, True)
    para(y + 20, desc)
text(38, 721, "Final selection rule", 13, True, teal)
para(
    741,
    "Reward contrast and bright, neutral, smooth interiors. Keep the highest-ranked valid ellipse. Additional fits need a score of 0.84 and at most 10% overlap. With no candidate, return an empty mask.",
)
c.showPage()
page(3, "Where the masks disagree")
for j, s in enumerate(["Input", "SlimSAM", "Classical", "Error overlay"]):
    text(38 + j * 131, 115, s, 11, True, teal)
for j, (i, desc) in enumerate(
    [
        (
            29,
            "The shadowed left side is missed. The fitted ellipse covers the bright side.",
        ),
        (
            103,
            "All three are found. SlimSAM includes streaks of background above the eggs.",
        ),
        (43, "A key becomes a false egg. The fitted shell also shifts to the right."),
    ]
):
    y = 124 + 145 * j
    c.drawImage(
        ImageReader(
            Image.fromarray(
                cv.cvtColor(cv.resize(panel(i), (1200, 300)), cv.COLOR_BGR2RGB)
            )
        ),
        38,
        820 - y - 123,
        492,
        123,
    )
    text(
        38,
        y + 136,
        "#%s   %.3f IoU    "
        % (i, float(next(r["iou"] for r in ev if int(r["id"]) == i)))
        + desc,
        10,
    )
text(
    38,
    578,
    "Teal = overlap      Purple = missed reference      Orange = extra prediction",
    11,
    True,
    teal,
)
para(
    601,
    "Missed pixels outnumber extra pixels 217,358 to 74,277. Test outward contour refinement in shadow and require stronger support for small secondary detections. IoU divides overlap by union. Dice divides twice the overlap by summed areas. Precision and recall divide overlap by prediction and reference area respectively. Empty denominators score zero.",
)
text(38, 682, "03    Video tracking", 14, True, teal)
url = os.getenv("VIDEO_URL", "https://drive.google.com/file/d/11RG8VmAaQeGHGDQKyLI65_RtP6fCaUIS/view")
if url:
    text(38, 702, "View tracked clip on Google Drive", 11, True, teal)
    c.linkURL(url, (38, 115, 265, 133))
else:
    text(38, 702, "Pending full clip validation and public Drive link.", 11, True)
para(
    720,
    "Across 1,440 frames at 24 fps, two-stage Hungarian matching reduced nine IDs to two. Tracks persist for four seconds through hand occlusion. Both eggs were detected in 545 frames and one in 227. Missing detections are hidden. IDs can swap under occlusion. AI disclosure - OpenAI Codex assisted with prompts, implementation, testing, analysis and writing.",
)
c.save()
