"""VisDrone -> YOLO preparation for the VisDrone experiment.

VisDrone annotation parsing, the ignore-region handling and the COCO<->VisDrone
category alignment follow the approach of the reference project supplied with the
assignment handoff (credited in the report); the split sizes, seed, resolution and
pilot holdout are chosen independently for this experiment.
"""
import hashlib, json, os, random, sys, zipfile
from pathlib import Path
from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parent
SEED = int(os.getenv("SEED", 2026))                 # independent of the reference seed
SIZES = dict(train=int(os.getenv("N_TRAIN", 500)),
             val=int(os.getenv("N_VAL", 100)),
             **{"test-dev": int(os.getenv("N_TEST", 200))})
PILOT_SKIP = int(os.getenv("PILOT_SKIP", 150))      # test-dev images reserved for pilot work

NAMES = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
# VisDrone category id -> our class index (pedestrian+people -> person, motor -> motorcycle)
VIS = {1: 0, 2: 0, 3: 1, 4: 2, 10: 3, 9: 4, 6: 5}
# COCO id -> same six classes, so the pretrained baseline is scored on equal terms
COCO = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}

OUT = ROOT / "results"; OUT.mkdir(exist_ok=True)
DS = ROOT / "sample"


def main():
    seen, meta = set(), {}
    for split, n in SIZES.items():
        z = ROOT / "data" / f"{split}.zip"
        for part in ("images", "labels"):
            d = DS / part / split
            if d.exists():
                import shutil; shutil.rmtree(d)
            d.mkdir(parents=True)
        (DS / "images" / f"{split}.cache").unlink(missing_ok=True)
        (DS / "labels" / f"{split}.cache").unlink(missing_ok=True)

        with zipfile.ZipFile(z) as arc:
            files = sorted(f for f in arc.namelist()
                           if f.endswith(".jpg") and "/images/" in f and "__MACOSX" not in f)
            random.Random(SEED).shuffle(files)
            if split == "test-dev":
                files = files[PILOT_SKIP:]          # keep the pilot images out of the final test set
            meta[split] = {}
            for f in files:
                key = Path(f).stem
                b = arc.read(f)
                h = hashlib.sha256(b).hexdigest()
                if h in seen or key in seen:        # leakage guard across splits
                    continue
                seen.update([h, key])
                p = DS / "images" / split / (key + ".jpg")
                p.write_bytes(b)
                with Image.open(p) as im:
                    W, H = im.size
                labels, boxes, ignore = [], [], []
                ann = arc.read(f.replace("/images/", "/annotations/")[:-4] + ".txt")
                for line in ann.decode("utf-8-sig").splitlines():
                    if not line.strip():
                        continue
                    x, y, w, t, score, c = map(int, line.split(",")[:6])
                    r, bot = min(W, x + w), min(H, y + t)
                    x, y = max(0, x), max(0, y)
                    if r <= x or bot <= y:
                        continue
                    if not score or c not in VIS:    # ignored region or excluded category
                        ignore.append([x, y, r, bot]); continue
                    row = [VIS[c], x, y, r, bot]
                    if row in boxes:                 # duplicate annotation
                        continue
                    boxes.append(row)
                    labels.append(f"{VIS[c]} {(x+r)/(2*W):.8f} {(y+bot)/(2*H):.8f} "
                                  f"{(r-x)/W:.8f} {(bot-y)/H:.8f}")
                (DS / "labels" / split / (key + ".txt")).write_text("\n".join(labels))
                meta[split][key] = dict(gt=boxes, ignore=ignore, shape=[W, H], sha256=h)
                if len(meta[split]) == n:
                    break
            print(f"{split:9s} {len(meta[split])} images", flush=True)
            assert len(meta[split]) == n, f"{split}: only {len(meta[split])} of {n}"

    (OUT / "manifest.json").write_text(json.dumps(meta))
    (OUT / "dataset.yaml").write_text(yaml.safe_dump(dict(
        path=str(DS), train="images/train", val="images/val",
        test="images/test-dev", names=NAMES)))
    (OUT / "design.json").write_text(json.dumps(dict(
        seed=SEED, sizes={k: v for k, v in SIZES.items()}, pilot_skip=PILOT_SKIP,
        names=NAMES, visdrone_map=VIS, coco_map=COCO), indent=2))
    print("prepared ->", OUT / "dataset.yaml")


if __name__ == "__main__":
    main()
