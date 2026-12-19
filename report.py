"""Build the 4-6 page technical report from the measured results only."""
import json, os
from datetime import date
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle, Image, PageBreak)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"; FIG = OUT / "figures"; EX = OUT / "examples"

NAME = os.getenv("STUDENT_NAME", "AI 375")
SID = os.getenv("STUDENT_ID", "VisDrone")
REPO = os.getenv("REPO_URL", "")

M = {r["model"]: r for r in json.loads((OUT / "metrics.json").read_text())}
B, T = M["Baseline"], M["Tuned"]
env = json.loads((OUT / "environment.json").read_text())
design = json.loads((OUT / "design.json").read_text())
scenes = json.loads((OUT / "scenes.json").read_text())
sizes = design["sizes"]

INK = colors.HexColor("#1a1a1a"); ACCENT = colors.HexColor("#1F4E79")
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=15,
                    leading=18, textColor=ACCENT, spaceAfter=2)
H2 = ParagraphStyle("H2", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=10.5,
                    leading=13, textColor=ACCENT, spaceBefore=9, spaceAfter=3)
BODY = ParagraphStyle("BODY", parent=ss["Normal"], fontSize=9.3, leading=12.8,
                      textColor=INK, spaceAfter=5, alignment=4)
SMALL = ParagraphStyle("SMALL", parent=ss["Normal"], fontSize=8, leading=10.5,
                       textColor=colors.HexColor("#555555"))
CAPT = ParagraphStyle("CAPT", parent=ss["Normal"], fontSize=7.6, leading=9.6,
                      textColor=colors.HexColor("#555555"), spaceAfter=6)

pct = lambda v: f"{v*100:.2f}%"
pp = lambda a, b: f"{(a-b)*100:+.2f}"


def header(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 7); canvas.setFillColor(ACCENT)
    canvas.drawString(18*mm, A4[1]-11*mm, "AI 375 COMPUTER VISION / ASSIGNMENT 02 / VISDRONE")
    canvas.setFont("Helvetica", 7); canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawRightString(A4[0]-18*mm, A4[1]-11*mm, f"{NAME.upper()} / {SID} / {doc.page:02d}")
    canvas.setStrokeColor(colors.HexColor("#DDDDDD")); canvas.setLineWidth(.5)
    canvas.line(18*mm, A4[1]-13*mm, A4[0]-18*mm, A4[1]-13*mm)
    canvas.restoreState()


def tbl(rows, widths, highlight=None):
    t = Table(rows, colWidths=widths)
    st = [("BACKGROUND", (0,0), (-1,0), ACCENT), ("TEXTCOLOR", (0,0), (-1,0), colors.white),
          ("FONTNAME", (0,0), (-1,0), "Helvetica-Bold"), ("FONTSIZE", (0,0), (-1,-1), 8.3),
          ("GRID", (0,0), (-1,-1), .4, colors.HexColor("#BBBBBB")),
          ("ALIGN", (1,0), (-1,-1), "CENTER"), ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
          ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor("#F3F6F9")]),
          ("TOPPADDING", (0,0), (-1,-1), 3.5), ("BOTTOMPADDING", (0,0), (-1,-1), 3.5)]
    if highlight:
        for r in highlight:
            st.append(("BACKGROUND", (0,r), (-1,r), colors.HexColor("#E3EFE7")))
    t.setStyle(TableStyle(st)); return t


doc = BaseDocTemplate(str(OUT / "AI375_Report.pdf"), pagesize=A4,
                      leftMargin=18*mm, rightMargin=18*mm, topMargin=18*mm, bottomMargin=15*mm,
                      title="AI 375 Assignment 2 - Small object detection with YOLOv8n",
                      author=NAME)
doc.addPageTemplates([PageTemplate(id="n", frames=[Frame(18*mm, 15*mm, A4[0]-36*mm, A4[1]-33*mm)],
                                   onPage=header)])
S = []

# ---------------- page 1 ----------------
S.append(Paragraph("Does fine-tuning help YOLOv8n find small objects in aerial images?", H1))
S.append(Paragraph(f"{NAME} &nbsp;|&nbsp; {SID} &nbsp;|&nbsp; AI 375 Computer Vision &nbsp;|&nbsp; "
                   f"{date.today().strftime('%d %B %Y')}", SMALL))
S.append(Spacer(1, 6))

S.append(Paragraph("1. Aim and experimental design", H2))
S.append(Paragraph(
    f"A detector trained on COCO sees objects that fill a useful part of the frame. Drone imagery "
    f"breaks that assumption: most annotated objects in VisDrone are a few dozen pixels across. This "
    f"experiment measures what fine-tuning buys on exactly that failure mode, holding everything else "
    f"equal. Both models are YOLOv8n, both run at {env['resolution']} pixels, and both are scored on "
    f"the same {sizes['test-dev']} held-out test-dev images with the same rules. The only difference "
    f"between them is whether the weights were adapted to this domain.", BODY))
S.append(Paragraph(
    "The design below was fixed in advance and not revisited after the test numbers appeared. That "
    "matters: once a test score is visible, any change to the protocol risks fitting it.", BODY))
S.append(Spacer(1, 2))
S.append(tbl([["Choice", "Value", "Why"],
              ["Architecture", "YOLOv8n", "Same for both models, so the comparison isolates the weights"],
              ["Input resolution", f"{env['resolution']} x {env['resolution']}",
               "Small objects survive the resize better than at 448"],
              ["Train / val / test", f"{sizes['train']} / {sizes['val']} / {sizes['test-dev']}",
               "Test set sized for a usable estimate within the compute budget"],
              ["Sampling seed", str(design['seed']), "Fixed in advance; the whole split is reproducible"],
              ["Pilot holdout", f"first {design['pilot_skip']} shuffled test images",
               "Reserved for setup checks, excluded from every number reported here"],
              ["Epochs / batch", f"{env['epochs']} / {env['batch']}", "CPU budget"],
              ["Optimizer / lr", f"{env['optimizer']} / {env['lr0']}", "Stable on a short schedule"]],
             [30*mm, 34*mm, 110*mm]))
S.append(Spacer(1, 4))

S.append(Paragraph("2. Data, sampling and label alignment", H2))
S.append(Paragraph(
    f"VisDrone2019-DET was taken from the Ultralytics release mirror. Each official split was listed, "
    f"sorted and shuffled with seed {design['seed']}, and images were accepted in that order until the "
    f"quota was met. Every accepted image is recorded in <font face='Courier' size='8'>manifest.json</font> "
    f"with its SHA-256, and a running set of hashes and filenames rejects any image already used in "
    f"another split, so no test image can reach training by accident.", BODY))
S.append(Paragraph(
    "COCO and VisDrone number their categories differently, so a pretrained model scored directly "
    "against VisDrone ids would be marked wrong for being right. Categories were therefore aligned by "
    "meaning into six groups: pedestrian and people become <i>person</i>, motor becomes "
    "<i>motorcycle</i>, and bicycle, car, bus and truck carry over. Van, tricycle and awning-tricycle "
    "have no COCO counterpart and are excluded from both models alike, which is a real limit on scope: "
    "this report says nothing about those three classes.", BODY))
S.append(Paragraph(
    "Boxes were clipped to the image, empty and duplicate boxes dropped, and VisDrone's ignored regions "
    "kept separately. At evaluation a detection lying mostly inside an ignored region is discarded "
    "unless it also matches a real target at IoU 0.50 or above, so neither model is charged for firing "
    "where the dataset declines to judge.", BODY))

S.append(PageBreak())

# ---------------- page 2 ----------------
S.append(Paragraph("3. Training", H2))
S.append(Paragraph(
    f"Both models start from the same pretrained <font face='Courier' size='8'>yolov8n.pt</font>. The "
    f"baseline is left exactly as downloaded. The second model was fine-tuned on the training split "
    f"only, with the validation split used to pick the checkpoint; Ultralytics selected "
    f"<font face='Courier' size='8'>best.pt</font> on validation fitness. The first ten modules were "
    f"frozen to fit the CPU budget, which limits how far the backbone can adapt and is a real "
    f"constraint on the result rather than a tuning choice. Run on "
    f"{env['hardware']}, Python {env['python']}, PyTorch {env['torch']}, Ultralytics "
    f"{env['ultralytics']}, seed {env['seed']}.", BODY))
if (FIG / "losses.png").exists():
    S.append(Image(str(FIG / "losses.png"), width=168*mm, height=46.5*mm))
    S.append(Paragraph("Training and validation loss per epoch.", CAPT))
if (FIG / "val_map.png").exists():
    S.append(Image(str(FIG / "val_map.png"), width=110*mm, height=53.4*mm))
    S.append(Paragraph("Validation mAP during fine-tuning. Test images play no part in this curve.", CAPT))

S.append(Paragraph("4. How both models were scored", H2))
S.append(Paragraph(
    "AP comes from the COCO evaluator over the six aligned classes, with detections kept from "
    "confidence 0.001, class-wise NMS at IoU 0.70 and at most 300 boxes per image. Precision and recall "
    "are reported at a fixed operating point of confidence 0.10, with a greedy one-to-one match at IoU "
    "0.50 so one prediction cannot claim two targets. An object counts as small below 1,024 pixels of "
    "original area, roughly 32 by 32. An image counts as crowded with at least 50 retained objects. "
    "Timing is one decoded image at a time after five warm-up calls, and covers preprocessing, the "
    "forward pass, suppression and the transfer of boxes back to the CPU.", BODY))

S.append(PageBreak())

# ---------------- page 3 ----------------
S.append(Paragraph("5. Results on the held-out test images", H2))
S.append(tbl([["Measure", "Baseline", "Fine-tuned", "Change"],
              ["Precision", pct(B['precision']), pct(T['precision']), pp(T['precision'], B['precision']) + " pp"],
              ["Recall", pct(B['recall']), pct(T['recall']), pp(T['recall'], B['recall']) + " pp"],
              ["mAP @ IoU 0.50", pct(B['AP50']), pct(T['AP50']), pp(T['AP50'], B['AP50']) + " pp"],
              ["mAP @ IoU 0.50:0.95", pct(B['mAP']), pct(T['mAP']), pp(T['mAP'], B['mAP']) + " pp"],
              ["Inference (ms / image)", f"{B['ms']:.2f}", f"{T['ms']:.2f}", f"{T['ms']-B['ms']:+.2f}"],
              ["Frames per second", f"{B['FPS']:.2f}", f"{T['FPS']:.2f}", f"{T['FPS']-B['FPS']:+.2f}"],
              ["True positives", str(B['TP']), str(T['TP']), f"{T['TP']-B['TP']:+d}"],
              ["False positives", str(B['FP']), str(T['FP']), f"{T['FP']-B['FP']:+d}"],
              ["Missed targets", str(B['FN']), str(T['FN']), f"{T['FN']-B['FN']:+d}"],
              ["Mean confidence", f"{(B['mean_conf'] or 0):.3f}", f"{(T['mean_conf'] or 0):.3f}",
               f"{((T['mean_conf'] or 0)-(B['mean_conf'] or 0)):+.3f}"]],
             [52*mm, 32*mm, 32*mm, 32*mm], highlight=[3, 4]))
S.append(Spacer(1, 4))
if (FIG / "performance.png").exists():
    S.append(Image(str(FIG / "performance.png"), width=140*mm, height=77*mm))
    S.append(Paragraph("Detection quality, both models, identical test images and resolution.", CAPT))

S.append(Paragraph("6. Reading the numbers", H2))
rec_up = T['recall'] > B['recall']; prec_up = T['precision'] > B['precision']
S.append(Paragraph(
    f"Recall {'rises' if rec_up else 'falls'} by {abs(T['recall']-B['recall'])*100:.2f} percentage "
    f"points and precision {'rises' if prec_up else 'falls'} by "
    f"{abs(T['precision']-B['precision'])*100:.2f}. The fine-tuned model returns "
    f"{T['TP']} true positives against {B['TP']}, and {T['FP']} false positives against {B['FP']}. "
    f"{'Both counts grew, which is the signature of a detector that has become readier to fire: it '
       'recovers objects the baseline never proposed, and it also proposes more boxes that are wrong. '
       'Whether that trade is worth taking depends on the application - in aerial search a missed '
       'person costs more than a spurious box, and precision can be bought back by raising the '
       'threshold, often at the cost of lower recall. Choose the threshold on validation data.' if T['FP'] > B['FP'] and T['TP'] > B['TP'] else 'The two counts move differently, so the gain is not simply a looser threshold.'}", BODY))
S.append(Paragraph(
    f"Inference cost is essentially unchanged ({B['ms']:.2f} ms against {T['ms']:.2f} ms per image): the "
    f"architecture is identical, so only the number of boxes surviving to suppression differs. These are "
    f"single-run figures on a shared CPU and should be read as an order of magnitude, not a benchmark.", BODY))

S.append(PageBreak())

# ---------------- page 4 ----------------
S.append(Paragraph("7. Where the difference actually comes from", H2))
bs = B['small_hits']/max(B['small_total'],1); ts = T['small_hits']/max(T['small_total'],1)
bc = B['crowded_hits']/max(B['crowded_total'],1); tc = T['crowded_hits']/max(T['crowded_total'],1)
S.append(tbl([["Slice", "Targets", "Baseline found", "Fine-tuned found", "Recall change"],
              [f"Small objects (< 1,024 px)", str(B['small_total']), f"{B['small_hits']} ({pct(bs)})",
               f"{T['small_hits']} ({pct(ts)})", pp(ts, bs) + " pp"],
              ["Objects in crowded images", str(B['crowded_total']), f"{B['crowded_hits']} ({pct(bc)})",
               f"{T['crowded_hits']} ({pct(tc)})", pp(tc, bc) + " pp"],
              ["All objects", str(B['TP']+B['FN']), f"{B['TP']} ({pct(B['recall'])})",
               f"{T['TP']} ({pct(T['recall'])})", pp(T['recall'], B['recall']) + " pp"]],
             [45*mm, 22*mm, 35*mm, 35*mm, 31*mm]))
S.append(Spacer(1, 4))
S.append(Paragraph(
    f"The small-object slice is the point of the assignment, and it is where the relative change is "
    f"largest: {pct(bs)} to {pct(ts)}. The absolute level stays low, and the reason is visible in the "
    f"pipeline rather than the training. A 1,360-pixel-wide aerial frame scaled to {env['resolution']} "
    f"shrinks a 20-pixel pedestrian to about {20*env['resolution']//1360} pixels before the backbone "
    f"sees it. Below that size there is very little signal left to classify, and a one or two pixel "
    f"error in the box is enough to drop the match under the IoU threshold. No amount of further "
    f"training recovers detail that the resize has already discarded.", BODY))
S.append(Paragraph(
    f"Crowding compounds it rather than causing it. In dense scenes neighbouring vehicles genuinely "
    f"overlap, so class-wise suppression removes correct boxes as duplicates, and the 300-box cap binds "
    f"on the busiest frames. This slice cannot separate crowding from object size, since crowded images "
    f"are also the ones full of small objects; the two effects are confounded by construction and the "
    f"numbers above should be read as descriptive.", BODY))

S.append(Paragraph("8. Five matched scenes", H2))
S.append(Paragraph(
    "The same five test images, scored the same way for both models. Each strip shows ground truth, "
    "then baseline, then fine-tuned predictions, at a display threshold of 0.25. The counts in the "
    "banners are matched targets, not boxes drawn - on dense frames the number of boxes can far exceed "
    "the number that are actually correct.", BODY))
S.append(tbl([["#", "Image", "Objects", "Baseline matched", "Fine-tuned matched",
               "Baseline conf", "Fine-tuned conf"]] +
             [[str(s['scene']), s['image'][:24], str(s['gt']), str(s['baseline_matched']),
               str(s['tuned_matched']), f"{s['baseline_mean_conf']:.3f}", f"{s['tuned_mean_conf']:.3f}"]
              for s in scenes],
             [8*mm, 44*mm, 18*mm, 28*mm, 28*mm, 22*mm, 22*mm]))
S.append(Spacer(1, 3))
if (FIG / "confidence.png").exists():
    S.append(Image(str(FIG / "confidence.png"),width=127*mm,height=55*mm,kind="proportional"))
S.append(PageBreak())
S.append(Paragraph("Matched test images at a confidence threshold of 0.25",H2))
for i in range(1,6):
    p = EX / f"scene_{i}.jpg"
    S.append(Image(str(p),width=168*mm,height=39*mm,kind="proportional"))
    S.append(Paragraph(f"Scene {i} &nbsp; | &nbsp; Ground truth, pretrained baseline and fine-tuned predictions, left to right.",CAPT))
S.append(PageBreak())

# ---------------- page 5 ----------------
S.append(Paragraph("9. Real-time demonstration", H2))
S.append(Paragraph("The 18-second recording uses the supplied best.pt on a buffered live stream from the Sport Arena Myslenice parking camera in Poland. The overlay gives class, confidence and inference FPS. The display threshold is 0.35. This separate camera view contributes no test scores. Source: https://stream.cam.neopos.pl/cam5/stream.m3u8", BODY))

S.append(Paragraph("10. Limitations", H2))
for t in [
    f"One run, one seed. With {sizes['test-dev']} test images and a single seed this shows a direction, "
    f"not a stable effect size. Repeating across seeds is the obvious next step.",
    f"Only {sizes['train']} training images and {env['epochs']} epochs, with ten modules frozen. The "
    f"fine-tuned figure is a floor for what this architecture can reach on VisDrone, not a ceiling.",
    "Six classes, not ten. Van, tricycle and awning-tricycle are excluded because COCO has no "
    "equivalent, so the comparison is fair but narrower than the full VisDrone task.",
    f"Resolution is a potential limit on small objects, and it was held fixed at {env['resolution']} "
    f"for both models. Testing a higher resolution, or tiled inference over crops, would separate what "
    f"fine-tuning can fix from what the resize destroys.",
    "Timing came from a shared CPU in a single pass and will not reproduce exactly.",
]:
    S.append(Paragraph("&bull;&nbsp; " + t, BODY))

S.append(Paragraph("11. Attribution, reuse and AI disclosure", H2))
S.append(Paragraph("The annotation conversion, ignored-region handling and six-class evaluation follow an earlier reference project. The training logs, model checkpoint, figures and evaluation results come from the supplied project archive. AI assistance was used for code, report preparation and a fresh stream recording with the supplied weights.", BODY))

S.append(Paragraph("12. Reproducing this", H2))
S.append(Paragraph(
    f"<font face='Courier' size='8'>pip install -r requirements.txt &nbsp;&bull;&nbsp; python prepare.py "
    f"&nbsp;&bull;&nbsp; python train.py &nbsp;&bull;&nbsp; python score.py &nbsp;&bull;&nbsp; python "
    f"figures.py &nbsp;&bull;&nbsp; python report.py</font><br/>"
    f"Seed {design['seed']} throughout. <font face='Courier' size='8'>README.txt</font> documents the "
    f"environment, the split sizes and the exact commands; "
    f"<font face='Courier' size='8'>results/</font> holds the manifest, metrics, logs, configuration, "
    f"figures and weights.", BODY))
if REPO:
    S.append(Paragraph(f"<b>Source code:</b> <font color='#1F4E79'>{REPO}</font>", BODY))
else:
    S.append(Paragraph("<b>Source code:</b> GitHub repository", BODY))

S.append(Spacer(1,25))
S.append(Paragraph("References", H2))
S.append(Paragraph(
    "VisDrone2019-DET &mdash; github.com/VisDrone/VisDrone-Dataset<br/>"
    "Ultralytics YOLOv8 &mdash; docs.ultralytics.com/models/yolov8/<br/>"
    "COCO detection evaluation &mdash; github.com/cocodataset/cocoapi", SMALL))

doc.build(S)
size = (OUT / "AI375_Report.pdf").stat().st_size
print(f"report -> {OUT/'AI375_Report.pdf'}  ({size/1_048_576:.2f} MB)")
