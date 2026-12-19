================================================================================
AI 375 COMPUTER VISION - ASSIGNMENT 2
Small object detection with YOLOv8n on VisDrone: baseline vs fine-tuned
================================================================================

The technical report and demonstration are supplied separately.

--------------------------------------------------------------------------------
1. WHAT THIS IS
--------------------------------------------------------------------------------
Two models are compared on identical held-out images at identical resolution:

  Baseline    yolov8n.pt exactly as released, no training
  Fine-tuned  the same architecture, trained on the training split only

Headline result on 200 test-dev images:

  Measure              Baseline     Fine-tuned
  Precision               45.80%       29.37%
  Recall                  11.21%       30.23%
  mAP@0.5                  5.91%       14.10%
  mAP@0.5:0.95             3.29%        7.90%
  ms / image               96.47        95.52
  FPS                      10.37        10.47
  Small-object recall      2.70%       15.47%

--------------------------------------------------------------------------------
2. DATASET
--------------------------------------------------------------------------------
Name   : VisDrone2019-DET
Origin : https://github.com/VisDrone/VisDrone-Dataset
Pulled : https://github.com/ultralytics/assets/releases/download/v0.0.0/
         VisDrone2019-DET-{train,val,test-dev}.zip

Splits actually used (seeded random subsets of the official splits):
  train     450 images   (of 6471 available)
  val       100 images   (of 548 available)
  test-dev  200 images   (of 1610 available)

Sampling: each official split is listed, sorted, then shuffled with seed
2026; images are accepted in that order until the quota is met. The first
150 shuffled test-dev candidates are reserved for pilot/setup work and are
excluded from every number reported. results/manifest.json records the exact
image list, each file's SHA-256, its ground-truth boxes and its ignored regions.

Leakage guard: a running set of SHA-256 hashes and filenames rejects any image
already used by another split. No test image is used for training or for
checkpoint selection.

--------------------------------------------------------------------------------
3. PREPROCESSING AND CLASS MAPPING
--------------------------------------------------------------------------------
COCO and VisDrone number their categories differently, so the pretrained
baseline is aligned to VisDrone by MEANING into six classes:

  index  class        VisDrone ids            COCO id
  0      person       1 pedestrian, 2 people   0 person
  1      bicycle      3                        1 bicycle
  2      car          4                        2 car
  3      motorcycle   10 motor                 3 motorcycle
  4      bus          9                        5 bus
  5      truck        6                        7 truck

Excluded from both models alike: van, tricycle, awning-tricycle, others and
ignored regions. This is a six-class study, not official VisDrone leaderboard
scoring, and it reports nothing about the three excluded classes.

Boxes are clipped to the image; empty and duplicate boxes are dropped. Labels
are YOLO format (normalised centre x, centre y, width, height). At evaluation a
detection lying mostly inside an ignored region is discarded unless it also
matches a real target at IoU >= 0.50.

--------------------------------------------------------------------------------
4. ENVIRONMENT
--------------------------------------------------------------------------------
Hardware    : x86_64 (CPU only)
Python      : 3.13.18
PyTorch     : 2.16.0+cu132
Ultralytics : 8.4.249
Random seed : 2026 (sampling, training and evaluation)

Note: CPU training is deterministic only up to library-level variation; metrics
may move in the third decimal place between runs on identical settings.

--------------------------------------------------------------------------------
5. TRAINING CONFIGURATION
--------------------------------------------------------------------------------
Architecture     : yolov8n.pt (identical for baseline and fine-tuned)
Epochs           : 10
Batch size       : 8
Image resolution : 640 x 640
Optimizer        : AdamW
Initial LR       : 0.001
Frozen modules   : first 10 (CPU budget)
Model selection  : best validation fitness -> results/best.pt

results/args.yaml is the complete resolved configuration; results/results.csv is
the per-epoch log.

--------------------------------------------------------------------------------
6. EVALUATION PROTOCOL (identical for both models)
--------------------------------------------------------------------------------
AP               : COCO evaluator over the six aligned classes
Detections kept  : confidence >= 0.001, class-wise NMS at IoU 0.70, max 300/image
Precision/recall : fixed operating point confidence 0.10, greedy one-to-one
                   match at IoU 0.50
Small object     : original area < 1024 px (about 32 x 32)
Crowded image    : >= 50 retained objects
Timing           : one image at a time after 5 warm-up calls; includes
                   preprocessing, forward pass, NMS and transfer to CPU

--------------------------------------------------------------------------------
7. REPRODUCE
--------------------------------------------------------------------------------
    pip install -r requirements.txt
    python prepare.py     # downloads VisDrone, builds the seeded subset
    python train.py       # fine-tunes; writes results/best.pt
    python score.py       # evaluates BOTH models on the same test images
    python figures.py     # loss curves, comparison graph, five matched scenes
    python report.py      # builds the PDF report

Demo used in the report: python live.py (public HLS camera, ffmpeg on PATH, CPU torch 2.8.0 and Ultralytics 8.4.249). The live scene changes.

Alternative webcam demo:

    python demo.py                   # webcam, SPACE to start, 18 s
    python demo.py --source 1        # a second camera
    python demo.py --source clip.mp4 # a permitted real-time stream or file

demo.py writes results/demo.mp4 with boxes, labels, confidence and live FPS
drawn in, and re-encodes it if it exceeds the 2 MB portal limit.

--------------------------------------------------------------------------------
8. FILES
--------------------------------------------------------------------------------
prepare.py                 dataset download, seeded sampling, label conversion
train.py                   fine-tuning
score.py                   evaluation of both models
figures.py                 figures and the five matched scenes
report.py                  report builder
demo.py                    real-time demo recorder
requirements.txt           dependencies
results/AI375_Report.pdf   generated locally by report.py
results/metrics.json       both models' measured metrics
results/comparison.csv     the same numbers as a table
results/manifest.json      exact image list, hashes, boxes, ignored regions
results/design.json        the pre-registered experimental design
results/environment.json   hardware and library versions
results/best.pt            fine-tuned weights
results/args.yaml          resolved training configuration
results/results.csv        per-epoch training log
results/scenes.json        the five matched scenes and their confidences
results/figures/           losses, val mAP, performance, confidence
results/examples/          scene_1..5.jpg - ground truth / baseline / fine-tuned
results/demo.mp4           live output from live.py or demo.py, submitted separately
training.log, scoring.log  raw run output

--------------------------------------------------------------------------------
9. ATTRIBUTION AND AI DISCLOSURE
--------------------------------------------------------------------------------
A previous project on this assignment was provided as reference material. Its
VisDrone annotation parsing, ignored-region handling, six-class COCO alignment
and evaluation protocol were reused as method and are credited in the source
files and in the report. The supplied project provided the measured results and checkpoint. AI assistance was used for code, reporting and live stream recording.
