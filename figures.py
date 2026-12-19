"""Figures: loss curves, metric comparison, five matched scenes, confidence comparison."""
import csv, json
from pathlib import Path
import cv2, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"; DS = ROOT / "sample"
FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
EX = OUT / "examples"; EX.mkdir(parents=True, exist_ok=True)

design = json.loads((OUT / "design.json").read_text())
NAMES = design["names"]
meta = json.loads((OUT / "manifest.json").read_text())["test-dev"]
rows = {r["model"]: r for r in json.loads((OUT / "metrics.json").read_text())}
base_det = json.loads((OUT / "Baseline_detections.json").read_text())
tuned_det = json.loads((OUT / "Tuned_detections.json").read_text())

INK, GREY, GREEN, RED, BLUE = "#1a1a1a", "#9aa7b8", "#2E7D4F", "#AC1A2F", "#1F4E79"
CONF_SHOW = 0.25


# ---------- 1. loss curves ----------
def loss_curves():
    data = list(csv.DictReader(open(OUT / "results.csv")))
    data = [{k.strip(): v for k, v in r.items()} for r in data]
    ep = [float(r["epoch"]) for r in data]
    panels = [("box_loss", "Box regression"), ("cls_loss", "Classification"),
              ("dfl_loss", "Distribution focal loss")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (key, title) in zip(axes, panels):
        for prefix, label, col in (("train/", "Training", BLUE), ("val/", "Validation", GREEN)):
            k = prefix + key
            if k in data[0]:
                ax.plot(ep, [float(r[k]) for r in data], "o-", ms=3, lw=1.6, color=col, label=label)
        ax.set_title(title, fontsize=10); ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "losses.png", dpi=150); plt.close(fig)
    print("[fig] losses.png")

    if "metrics/mAP50-95(B)" in data[0]:
        fig, ax = plt.subplots(figsize=(7, 3.4))
        ax.plot(ep, [float(r["metrics/mAP50(B)"]) * 100 for r in data], "o-", ms=3, color=GREEN, label="val mAP@0.5")
        ax.plot(ep, [float(r["metrics/mAP50-95(B)"]) * 100 for r in data], "o-", ms=3, color=BLUE, label="val mAP@0.5:0.95")
        ax.set_xlabel("Epoch"); ax.set_ylabel("%"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
        ax.set_title("Validation mAP during fine-tuning", fontsize=10)
        fig.tight_layout(); fig.savefig(FIG / "val_map.png", dpi=150); plt.close(fig)
        print("[fig] val_map.png")


# ---------- 2. metric comparison ----------
def comparison():
    keys = [("precision", "Precision"), ("recall", "Recall"),
            ("AP50", "mAP@0.5"), ("mAP", "mAP@0.5:0.95")]
    b, t = rows["Baseline"], rows["Tuned"]
    x = np.arange(len(keys)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.4))
    bv = [b[k] * 100 for k, _ in keys]; tv = [t[k] * 100 for k, _ in keys]
    ax.bar(x - w/2, bv, w, label="Baseline", color=GREY, edgecolor="black", lw=.6)
    ax.bar(x + w/2, tv, w, label="Fine-tuned", color=GREEN, edgecolor="black", lw=.6)
    for i in range(len(keys)):
        ax.text(i - w/2, bv[i], f"{bv[i]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w/2, tv[i], f"{tv[i]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in keys])
    ax.set_ylabel("%"); ax.set_ylim(0, max(bv + tv) * 1.3)
    ax.set_title("Baseline vs fine-tuned on the held-out test images", fontsize=11)
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "performance.png", dpi=150); plt.close(fig)
    print("[fig] performance.png")


# ---------- 3. five matched scenes ----------
def draw(img, boxes, colour, labelled):
    for item in boxes:
        if labelled:
            c, x, y, r, b, s, ok = item
            txt = f"{NAMES[int(c)]} {s:.2f}"
        else:
            c, x, y, r, b = item; s, txt = None, NAMES[int(c)]
        x, y, r, b = int(x), int(y), int(r), int(b)
        cv2.rectangle(img, (x, y), (r, b), colour, 2)
        if labelled:
            cv2.putText(img, txt, (x, max(11, y - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, colour, 1, cv2.LINE_AA)
    return img


def banner(img, text):
    h = 34
    out = np.full((img.shape[0] + h, img.shape[1], 3), 28, np.uint8)
    out[h:] = img
    cv2.putText(out, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def scenes(n=5):
    scored = []
    for key, d in meta.items():
        bm = sum(1 for p in base_det.get(key, []) if p[5] >= CONF_SHOW and p[6])
        tm = sum(1 for p in tuned_det.get(key, []) if p[5] >= CONF_SHOW and p[6])
        scored.append((bm + tm, len(d["gt"]), key, bm, tm))
    scored.sort(key=lambda a: -a[0])
    picked, table = scored[:n], []
    for i, (_, ngt, key, bm, tm) in enumerate(picked, 1):
        src = cv2.imread(str(DS / "images/test-dev" / (key + ".jpg")))
        g = banner(draw(src.copy(), meta[key]["gt"], (80, 200, 80), False),
                   f"Ground truth / {ngt} objects")
        bb = banner(draw(src.copy(), [p for p in base_det.get(key, []) if p[5] >= CONF_SHOW],
                         (60, 150, 255), True), f"Baseline / {bm} matched")
        tt = banner(draw(src.copy(), [p for p in tuned_det.get(key, []) if p[5] >= CONF_SHOW],
                         (255, 170, 60), True), f"Fine-tuned / {tm} matched")
        strip = np.hstack([g, bb, tt])
        cv2.imwrite(str(EX / f"scene_{i}.jpg"), strip, [cv2.IMWRITE_JPEG_QUALITY, 82])
        bc = [p[5] for p in base_det.get(key, []) if p[5] >= CONF_SHOW]
        tc = [p[5] for p in tuned_det.get(key, []) if p[5] >= CONF_SHOW]
        table.append(dict(scene=i, image=key, gt=ngt, baseline_matched=bm, tuned_matched=tm,
                          baseline_boxes=len(bc), tuned_boxes=len(tc),
                          baseline_mean_conf=round(float(np.mean(bc)), 3) if bc else 0.0,
                          tuned_mean_conf=round(float(np.mean(tc)), 3) if tc else 0.0))
        print(f"[img] scene_{i}.jpg  {key}  gt={ngt} base={bm} tuned={tm}")
    (OUT / "scenes.json").write_text(json.dumps(table, indent=2))

    # confidence comparison figure
    fig, ax = plt.subplots(figsize=(8, 3.8))
    idx = np.arange(len(table)); w = 0.38
    ax.bar(idx - w/2, [t["baseline_mean_conf"] for t in table], w, label="Baseline", color=GREY, edgecolor="black", lw=.6)
    ax.bar(idx + w/2, [t["tuned_mean_conf"] for t in table], w, label="Fine-tuned", color=GREEN, edgecolor="black", lw=.6)
    ax.set_xticks(idx); ax.set_xticklabels([f"Scene {t['scene']}" for t in table])
    ax.set_ylabel(f"Mean confidence (conf >= {CONF_SHOW})")
    ax.set_title("Detection confidence on the five matched scenes", fontsize=11)
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "confidence.png", dpi=150); plt.close(fig)
    print("[fig] confidence.png")
    return table


if __name__ == "__main__":
    loss_curves(); comparison(); scenes()
    print("\nFIGURES DONE")
