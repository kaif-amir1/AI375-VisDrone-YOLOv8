"""Record the 15-20 second real-time demo of THIS run's best.pt.

Run on your own machine, with a webcam:

    python demo.py                 # webcam 0, press SPACE to start recording
    python demo.py --source 1      # a second camera
    python demo.py --source clip.mp4   # a real-time video stream or file you are permitted to use

Writes results/demo.mp4 with boxes, class labels, confidence scores and live
inference FPS drawn in, then reports the file size against the 2 MB portal limit.
"""
import argparse, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import cv2, torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
LIMIT = 2_000_000


def shrink(path: Path):
    """Re-encode with ffmpeg until the clip fits the portal limit."""
    if path.stat().st_size <= LIMIT or not shutil.which("ffmpeg"):
        return
    for crf in (26, 30, 34, 38):
        tmp = path.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path),
                        "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                        "-an", str(tmp)], check=True)
        if tmp.stat().st_size <= LIMIT:
            tmp.replace(path); return
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--seconds", type=float, default=18.0)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--auto", action="store_true", help="start at once, no SPACE and no preview")
    a = ap.parse_args()

    weights = OUT / "best.pt"
    if not weights.exists():
        sys.exit(f"{weights} not found - run train.py first")
    size = json.loads((OUT / "environment.json").read_text())["resolution"]
    torch.set_num_threads(4)
    model = YOLO(str(weights))

    src = int(a.source) if a.source.isdigit() else a.source
    cam = cv2.VideoCapture(src)
    if not cam.isOpened():
        sys.exit("Cannot open the source. Allow camera access, close other camera apps, "
                 "or try --source 1")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 960); cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    if not a.auto:
        print("Aim at a permitted view with vehicles or people. "
              "SPACE starts the recording, Esc cancels.")
    start, count, hits, shape = (time.perf_counter() if a.auto else None), 0, 0, None

    with tempfile.TemporaryDirectory() as tmp:
        try:
            while True:
                ok, frame = cam.read()
                if not ok:
                    break
                t = time.perf_counter()
                r = model.predict(frame, imgsz=size, rect=False, conf=a.conf, verbose=False)[0]
                image = r.plot(line_width=2)
                fps = 1 / max(time.perf_counter() - t, 1e-3)
                elapsed = (time.perf_counter() - start) if start else 0.0
                tag = f"REC {elapsed:4.1f}s" if start else "SPACE to record"
                cv2.rectangle(image, (0, 0), (440, 36), (28, 36, 45), -1)
                cv2.putText(image, f"{tag}   |   {fps:.1f} inference FPS   |   {len(r.boxes)} objects",
                            (8, 25), 0, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                shape = image.shape
                if not a.auto:
                    cv2.imshow("VisDrone - YOLOv8n fine-tuned", image)
                    k = cv2.waitKey(1) & 0xFF
                    if k == 27:
                        sys.exit("Cancelled")
                    if start is None and k == 32:
                        start = time.perf_counter(); continue
                if start:
                    cv2.imwrite(f"{tmp}/{count}.jpg", image)
                    count += 1; hits += int(len(r.boxes) > 0)
                    if elapsed >= a.seconds:
                        break
        finally:
            cam.release(); cv2.destroyAllWindows()

        if count < 2:
            sys.exit("Nothing recorded.")
        if hits == 0:
            print("WARNING: no detections in any frame - point the camera at a different view "
                  "and record again before submitting.")
        dst = OUT / "demo.mp4"
        vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"),
                             count / a.seconds, (shape[1], shape[0]))
        for i in range(count):
            vw.write(cv2.imread(f"{tmp}/{i}.jpg"))
        vw.release()

    shrink(dst)
    mb = dst.stat().st_size / 1_048_576
    print(f"\n{dst}  |  {count} frames over {a.seconds:.0f}s  |  "
          f"{hits} frames with detections  |  {mb:.2f} MB "
          f"({'fits' if dst.stat().st_size <= LIMIT else 'TOO BIG'} the 2 MB limit)")
    print("Watch the clip before submitting it.")


if __name__ == "__main__":
    main()
