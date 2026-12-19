"""Fine-tune YOLOv8n on the prepared VisDrone subset."""
import json, platform, shutil, time
from pathlib import Path
import torch, ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
EPOCHS, RES, BATCH, SEED = 10, 640, 8, 2026

torch.set_num_threads(2)
gpu = torch.cuda.is_available()
env = dict(hardware=torch.cuda.get_device_name() if gpu else (platform.processor() or platform.machine()),
           torch=torch.__version__, ultralytics=ultralytics.__version__,
           python=platform.python_version(), resolution=RES,
           sizes=json.loads((OUT / "design.json").read_text())["sizes"],
           epochs=EPOCHS, batch=BATCH, optimizer="AdamW", lr0=0.001,
           seed=SEED, freeze=10, profile="cpu")
(OUT / "environment.json").write_text(json.dumps(env, indent=2))
print(json.dumps(env, indent=2), flush=True)

t0 = time.time()
m = YOLO("yolov8n.pt")
m.train(data=str(OUT / "dataset.yaml"), epochs=EPOCHS, batch=BATCH, imgsz=RES,
        optimizer="AdamW", lr0=0.001, seed=SEED, workers=2, device="cpu",
        project=str(ROOT / "training"), name="vis", exist_ok=True, plots=False,
        amp=False, close_mosaic=1, warmup_epochs=1, freeze=10, warmup_bias_lr=0.001)
run = Path(m.trainer.save_dir)
for f in ["weights/best.pt", "results.csv", "args.yaml"]:
    shutil.copy2(run / f, OUT / Path(f).name)
print(f"\nTRAINING DONE in {(time.time()-t0)/60:.1f} min -> {OUT/'best.pt'}", flush=True)
