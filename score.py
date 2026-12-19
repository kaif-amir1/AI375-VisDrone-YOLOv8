"""Class-aligned COCO AP plus a fixed operating point, applied identically to both models.

The evaluation protocol - COCO AP over the six aligned classes, the ignore-region rule,
and the greedy one-to-one match at IoU 0.50 for the fixed-threshold counts - follows the
reference project supplied with the assignment handoff, and is credited in the report.
Test images are used only here, never for fitting or checkpoint selection.
"""
import csv, json, time
from pathlib import Path
import cv2, numpy as np, torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DS = ROOT / "sample"
torch.set_num_threads(2); cv2.setNumThreads(1)

design = json.loads((OUT / "design.json").read_text())
NAMES, COCO_MAP = design["names"], {int(k): v for k, v in design["coco_map"].items()}
RES = json.loads((OUT / "environment.json").read_text())["resolution"]
meta = json.loads((OUT / "manifest.json").read_text())["test-dev"]

CONF_OP = 0.10          # fixed operating point for precision / recall
SMALL_AREA = 1024       # an object is "small" below 32x32 original pixels
CROWD_MIN = 50          # an image is "crowded" with at least this many retained objects


def xywh(x, y, r, b):
    return [x, y, r - x, b - y]


def overlap(a, B, ioa=False):
    """IoU of box a against boxes B, or intersection-over-area-of-a when ioa."""
    if not len(B):
        return np.zeros(0)
    A, B = np.array(a, dtype=float), np.array(B, dtype=float)
    inter = np.prod(np.maximum(0, np.minimum(A[2:], B[:, 2:]) - np.maximum(A[:2], B[:, :2])), 1)
    area = np.prod(A[2:] - A[:2])
    return inter / np.maximum(1e-9, area if ioa else area + np.prod(B[:, 2:] - B[:, :2], 1) - inter)


# ---- ground truth in COCO form ----
gt = COCO()
ann = []
for i, d in enumerate(meta.values()):
    for c, x, y, r, b in d["gt"]:
        ann.append(dict(id=len(ann) + 1, image_id=i, category_id=c,
                        bbox=xywh(x, y, r, b), area=(r - x) * (b - y), iscrowd=0))
gt.dataset = dict(images=[dict(id=i) for i in range(len(meta))],
                  categories=[dict(id=i, name=n) for i, n in enumerate(NAMES)],
                  annotations=ann, info={})
gt.createIndex()
print(f"test set: {len(meta)} images, {len(ann)} annotated objects", flush=True)


def evaluate(tag, weights, mapper):
    model = YOLO(str(weights))
    predictions, detections, times, confidence = {}, [], [], []
    n = tp = fp = small = stp = dense = dtp = 0
    opts = dict(imgsz=RES, rect=False, conf=0.001, iou=0.7, max_det=300,
                classes=list(mapper), verbose=False, device="cpu")

    for i, (key, d) in enumerate(meta.items()):
        im = cv2.imread(str(DS / "images/test-dev" / (key + ".jpg")))
        if i == 0:
            for _ in range(5):          # warm-up before any timing
                model.predict(im, **opts)
        t = time.perf_counter()
        result = model.predict(im, **opts)[0]
        times.append((time.perf_counter() - t) * 1000)
        rows = result.boxes.data.cpu().numpy().tolist()

        boxes = d["gt"]; n += len(boxes)
        tiny = {j for j, (_, x, y, r, b) in enumerate(boxes) if (r - x) * (b - y) < SMALL_AREA}
        small += len(tiny)
        crowded = len(boxes) >= CROWD_MIN
        if crowded:
            dense += len(boxes)

        hit, preds = set(), []
        for x, y, r, b, s, c in sorted(rows, key=lambda a: -a[4]):
            cat = mapper[int(c)]
            box = [x, y, r, b]
            if r <= x or b <= y:
                continue
            # drop detections that sit inside an ignored region unless they match a real target
            if (max(overlap(box, d["ignore"], True), default=0) > 0.5
                    and max(overlap(box, [g[1:] for g in boxes]), default=0) < 0.5):
                continue
            detections.append(dict(image_id=i, category_id=cat, bbox=xywh(*box), score=s))
            if s < CONF_OP:
                continue
            confidence.append(s)
            cand = [j for j, g in enumerate(boxes) if j not in hit and g[0] == cat]
            sc = overlap(box, [boxes[j][1:] for j in cand])
            ok = bool(len(sc) and max(sc) >= 0.5)
            if ok:
                j = cand[int(sc.argmax())]; hit.add(j)
                tp += 1; stp += int(j in tiny); dtp += int(crowded)
            else:
                fp += 1
            preds.append([cat, *box, s, ok])
        predictions[key] = preds

    (OUT / f"{tag}_detections.json").write_text(json.dumps(predictions))
    (OUT / f"{tag}_coco.json").write_text(json.dumps(detections))

    ap = ap50 = 0.0
    if detections:
        ev = COCOeval(gt, gt.loadRes(detections), "bbox")
        ev.evaluate(); ev.accumulate(); ev.summarize()
        ap, ap50 = ev.stats[:2]
    ms = float(np.mean(times))
    row = dict(model=tag, precision=tp / max(tp + fp, 1), recall=tp / max(n, 1),
               AP50=ap50, mAP=ap, ms=ms, FPS=1000 / ms, TP=tp, FP=fp, FN=n - tp,
               small_hits=stp, small_total=small, crowded_hits=dtp, crowded_total=dense,
               mean_conf=float(np.mean(confidence)) if confidence else None)
    print(row, flush=True)
    return row


if __name__ == "__main__":
    rows = [evaluate("Baseline", "yolov8n.pt", COCO_MAP),
            evaluate("Tuned", OUT / "best.pt", {i: i for i in range(len(NAMES))})]
    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=2))
    print("\nSCORING DONE ->", OUT / "comparison.csv")
