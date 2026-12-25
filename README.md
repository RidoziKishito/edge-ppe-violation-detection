# Edge-AI Construction PPE Violation Detection System

Real-time, privacy-preserving Personal Protective Equipment (PPE) compliance monitoring and hazard-zone enforcement system for construction sites, designed for edge deployment. Developed by **Group 04** at **Ho Chi Minh City University of Technology and Education (HCMUTE)**.

The system combines a dual-detector ONNX pipeline (`YOLO11n` for general person detection and `YOLO26n` fine-tuned on Dataset V6.11 for 4-class helmet/vest PPE detection), anonymous ByteTrack worker tracking, 1-to-1 worker–PPE association, foot-anchor polygon geofencing, a debounced worker-centric event engine, and a local Flask monitoring dashboard (`http://127.0.0.1:5055`).

---

## Key Features

- **Dual-Detector Architecture:** Decouples person detection (`YOLO11n`, COCO `person` class) from 4-class PPE detection (`YOLO26n` fine-tuned on Dataset V6.11: `helmet`, `no_helmet`, `vest`, `no_vest`), with automatic fallback to legacy single-model mode when the person detector is absent.
- **Anonymous Worker Tracking & State Modeling:** ByteTrack multi-object tracking ([`edge-pipeline/person_tracker.py`](edge-pipeline/person_tracker.py)), wired to `--person-conf` via `track_high_thresh` / `new_track_thresh` and low-threshold second-stage association (`track_low_thresh = min(0.10, person_conf)`), assigns temporary anonymous `WORKER #id` labels without facial recognition or biometric storage. Per-worker helmet and vest states (`WORN`, `NOT_WORN`, `UNKNOWN`) are aggregated in [`edge-pipeline/worker_state.py`](edge-pipeline/worker_state.py) using 1-to-1 center-containment assignment.
- **Zone-Aware Risk Engine & Debounced Event Lifecycle:** Foot-anchor point-in-polygon geofencing ([`edge-pipeline/rule_engine.py`](edge-pipeline/rule_engine.py), supporting `WARNING` and `DANGER` zones) is paired with `WorkerEventEngine` ([`edge-pipeline/pipeline_control.py`](edge-pipeline/pipeline_control.py)) providing a `START / UPDATE / END` lifecycle, 5-frame temporal confirmation, 3-frame zone-transition debounce, and a 5-second escalation cooldown to eliminate boundary-jitter alert spam.
- **Edge Runtime Optimization (4K Real-Time Ready):** Clamped ROI-only alpha blending ([`edge-pipeline/display.py`](edge-pipeline/display.py)), capped output and preview rendering (`--render-max-width 1280`) while preserving native 4K (`3840×2160`) coordinates for inference, zones, CSV logs, and evidence snapshots, optional `--no-debug-video`, H.264 `ultrafast` encoding, and ONNX Runtime GPU acceleration (`CUDAExecutionProvider` via `preload_dlls()`).
- **Local Edge Web Dashboard (`http://127.0.0.1:5055`):**
  - **Live Monitor:** Worker View / Debug View toggle, live MJPEG feed, interactive browser-based Polygon Zone Editor & Zone Assets, seekable H.264 run replay, and live PPE/Person confidence controls.
  - **Safety Analytics:** Confirmed `NOT_WORN` statistics, hourly violation frequency, PPE breakdown, daily severity trend, and Zone × PPE heatmap.
  - **Event Log:** Multi-run history, filtering by date/camera/zone/severity/violation, evidence snapshot viewer, and CSV export.
  - **System Status:** Resolved PPE/Person model paths, runtime diagnostics, and live/archived `pipeline.log` viewer.

---

## System Architecture

### Processing Pipeline

```text
Video / RTSP / Webcam
   ├──► YOLO11n (Person) ──► ByteTrack (Anonymous WORKER #id) ──┐
   └──► YOLO26n (4-Class PPE: helmet, no_helmet, vest, no_vest) ┴──► 1-to-1 Center Containment (WorkerState)
                                                                          │
                                                                          ▼
   Local Flask Dashboard (port 5055) ◄── EdgeLogger (events.csv + snapshots) ◄── WorkerEventEngine ◄── Polygon Geofencing (rule_engine)
```

### Risk Decision Matrix

Evaluated in [`edge-pipeline/rule_engine.py`](edge-pipeline/rule_engine.py) using the worker's bottom-center foot anchor and confirmed PPE violations (`no_helmet`, `no_vest`):

| Zone State | PPE Status | Alert Level |
|---|---|---|
| Outside defined zones | Compliant / `UNKNOWN` | `NORMAL` |
| Outside defined zones | Confirmed violation (`NOT_WORN`) | `WARNING` |
| Inside `warning_zone` | Compliant / `UNKNOWN` | `WARNING` |
| Inside `warning_zone` | Confirmed violation (`NOT_WORN`) | `CRITICAL` |
| Inside `danger_zone` | Compliant / `UNKNOWN` | `WARNING` |
| Inside `danger_zone` | Confirmed violation (`NOT_WORN`) | `CRITICAL` |

---

## Dataset V6.11 & Model Comparison

### Dataset V6.11

All PPE models were trained and evaluated on **Dataset V6.11**, standardized to **4 classes** (`helmet`, `no_helmet`, `vest`, `no_vest`) across 4 construction-site sources (**CSS**, **GSNVB**, **Mendeley**, **Ultralytics**) with leakage-audited splits, plus an out-of-domain **Pictor** holdout (`helmet` / `vest` only) for cross-domain generalization:

- **Train:** 1,567 images
- **Valid:** 341 images
- **Test:** 345 images (containing 154 `no_helmet` ground-truth boxes)
- **Out-of-Domain Holdout (Pictor):** 774 images

### 3-Seed Candidate Model Comparison

Trained on Kaggle T4×2 (`notebooks/01`–`11`, YOLO26n pretrained, AdamW `lr=0.001`, 100 epochs, `imgsz=640`, `mosaic=1.0`, `mixup=0.1`, `scale=0.5`), averaged across **3 random seeds** (`mean ± std`). Latency is measured via ONNX Runtime (`batch=1`, `640 px`) in `notebooks/09` on an RTX 3050 Ti Laptop / Intel CPU (Jetson on-device benchmarking remains future work).

| Model | Notebook | mAP50-95 | mAP50 | `helmet` AP50 | `no_helmet` AP50 | `vest` AP50 | `no_vest` AP50 | AP_small | Pictor mAP50 | Params / GFLOPs | ONNX FP16 GPU | ONNX FP32 CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `E0 Baseline YOLO26n` | `01` | 0.485 ± 0.004 | 0.801 ± 0.002 | 0.891 | 0.517 ± 0.002 | 0.936 | **0.860** | 0.189 ± 0.003 | **0.366** | 2.54M / 5.4 | **8.7 ms** | **27 ms** |
| `E1 DetectionHead (P2)` | `02` | 0.477 ± 0.002 | **0.809 ± 0.005** | 0.888 | **0.542 ± 0.011** | **0.946** | 0.859 | 0.194 ± 0.014 | 0.370 | 2.61M / 7.2 | 12.2 ms | 48 ms |
| **`E0 + A1 Sampling` (Recommended)** | `11` | **0.490 ± 0.004** | 0.807 ± 0.004 | **0.904** | 0.538 ± 0.007 | 0.937 | 0.847 | **0.200 ± 0.007** | 0.355 | 2.54M / 5.4 | **8.7 ms** | **27 ms** |

**Key Takeaways:**
- **Zero-Cost Training Gain:** Small-object oversampling (`A1`) achieves the highest `mAP50-95` (`0.490`), `helmet` AP50 (`0.904`), and `AP_small` (`0.200`) with identical inference cost to the baseline (`8.7 ms` FP16 GPU / `27 ms` FP32 CPU).
- **P2 Head Trade-off:** Adding a high-resolution P2 detection head increases latency by ~40% on GPU and ~77% on CPU without improving `mAP50-95`.

Full ablations (`A1/A2/A3` sampling & crop, `D1` learning curve, `D2` teacher-label ablation, `E2` leave-one-source-out) are documented in [`docs/research_notes/Experiments_DatasetV6_11/compare.md`](docs/research_notes/Experiments_DatasetV6_11/compare.md) and [`docs/research_notes/Experiments_DatasetV6_11/README.md`](docs/research_notes/Experiments_DatasetV6_11/README.md).

---

## End-to-End 4K Edge Pipeline Benchmark

Measured locally on `demo_video.mp4` (`3840×2160`, 235 frames) using dual-detector ONNX inference (`YOLO11n` + `YOLO26n E0+A1`) on an **NVIDIA GeForce RTX 5050 Laptop GPU**:

| Configuration | Throughput (FPS) | Alerts Logged | Notes |
|---|---|---|---|
| CPU Baseline (unoptimized 4K overlays) | 1.6 FPS | 15 (`4 WARNING`, `11 CRITICAL`) | Included 6 boundary-jitter duplicate escalations |
| **GPU CUDA + ROI Blending + 1280px Render** | **22.5 FPS** | **9** (`4 WARNING`, `5 CRITICAL`) | Worker & Debug MP4s generated; 0 jitter duplicates; 6 confirmed `NOT_WORN` events |
| **GPU CUDA + `--no-debug-video`** | **26.4 FPS** | **9** (`4 WARNING`, `5 CRITICAL`) | Skips secondary Debug MP4 encoding |

> **Cold-Start Note:** Launching a new `edge_infer.py` subprocess incurs a one-time CUDA/cuDNN initialization warm-up (`~70–92 s` on RTX 5050) before processing frames continuously at `22+ FPS`. In continuous camera deployments, this cost occurs only once at system startup.

---

## Repository Structure

```text
.
├── dashboard/                  # Local Flask web dashboard (port 5055)
│   ├── app.py                  # Flask server & REST/MJPEG endpoints
│   ├── workflow.py             # Dual-detector subprocess orchestration & run history
│   ├── run_local.py            # Recommended local launcher (auto-uses .venv-dashboard)
│   ├── LOCAL_DEMO.md           # Detailed operator guide for the web dashboard
│   ├── requirements.txt        # Dashboard-specific Python dependencies
│   ├── static/                 # Frontend styles & assets
│   └── templates/              # Dashboard HTML views
├── edge-pipeline/              # Core edge inference, tracking & rule engine
│   ├── edge_infer.py           # Main dual/single-detector inference & logging pipeline
│   ├── person_tracker.py       # Anonymous ByteTrack wrapper with low-conf rescue
│   ├── person_reid.py          # Long-term appearance ReID: re-uses a worker ID after leaving the frame
│   ├── tools/export_osnet_onnx.py  # Exports pretrained OSNet ReID weights to ONNX
│   ├── worker_state.py         # Per-worker PPE state aggregation (WORN/NOT_WORN/UNKNOWN)
│   ├── rule_engine.py          # Point-in-polygon geofencing, 1-to-1 PPE assignment, risk matrix
│   ├── pipeline_control.py     # WorkerEventEngine (confirmation, zone debounce, cooldown)
│   ├── display.py              # ROI-clamped worker cards, zone overlays & debug rendering
│   ├── logger.py               # CSV event logger & JPEG violation snapshot archiver
│   ├── zone_editor.py          # Standalone OpenCV polygon zone configuration utility
│   ├── requirements.txt        # CPU pipeline requirements
│   ├── requirements-gpu.txt    # NVIDIA CUDA 12.8 GPU requirements
│   └── tests/                  # Edge pipeline unit tests (32 tests)
├── notebooks/                  # Kaggle T4×2 training & benchmark notebooks (01–11 + old/)
├── docs/
│   └── research_notes/
│       └── Experiments_DatasetV6_11/  # Experiment tables, compare.md & learning_curve.png
├── ai-model/                   # Legacy competition training scripts & outputs
├── tests/                      # Dashboard workflow & zone unit tests (20 tests + demo test)
├── models/                     # Local gitignored ONNX weights (baseline_yolo26n_best.onnx, yolo11n.onnx)
├── demo.py                     # CLI demo orchestrator
├── .gitignore
└── README.md
```

---

## Setup and Installation

### Prerequisites

- **Python:** 3.10 or 3.11
- **Hardware Acceleration (Optional):** NVIDIA GPU with CUDA 12.8+ for `CUDAExecutionProvider` (CPU execution works out of the box via ONNX Runtime)
- **Important Version Pin:** `ultralytics==8.4.56` is required because the exported YOLO26n ONNX model produces end-to-end `[batch, 300, 6]` detections; older releases such as `8.3.240` do not decode this export correctly.

### 1. Create Virtual Environment

`dashboard/run_local.py` automatically detects and re-executes inside `.venv-dashboard` when present:

```powershell
# Windows (PowerShell)
python -m venv .venv-dashboard
.\.venv-dashboard\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python3 -m venv .venv-dashboard
source .venv-dashboard/bin/activate
```

### 2. Install Dependencies

Choose **either** GPU (NVIDIA CUDA 12.8) or CPU dependencies:

```bash
# Option A: NVIDIA GPU (Recommended for 4K / high-FPS streams)
pip install -r edge-pipeline/requirements-gpu.txt
pip install -r dashboard/requirements.txt

# Option B: CPU only
pip install -r edge-pipeline/requirements.txt
pip install -r dashboard/requirements.txt
```

### 3. Place ONNX Model Weights & Media

Model weights and input videos are excluded by `.gitignore`. Place the exported ONNX files under `models/` (or override paths with `TRINITY_MODEL` and `TRINITY_PERSON_MODEL`):

- `models/baseline_yolo26n_best.onnx` — YOLO26n `E0 + A1 Sampling` 4-class PPE detector
- `models/yolo11n.onnx` — YOLO11n COCO person detector (enables Dual-Detector + ByteTrack mode). Export it with `yolo export model=yolo11n.pt format=onnx` and move the file into `models/`.
- `models/reid/osnet_x0_25_msmt17.onnx` — OSNet x0.25 person-ReID model (0.2 M params, ~0.9 MB). Keeps the same worker ID when a person leaves and re-enters the frame. Without it the pipeline falls back to a weaker HSV-histogram matcher. To build it, download the [torchreid OSNet x0.25 MSMT17 weights](https://drive.google.com/uc?id=1sSwXSUlj4_tHZequ_iZ8w_Jh0VaRQMqF) and run `python edge-pipeline/tools/export_osnet_onnx.py --weights osnet_x0_25_msmt17.pt`.

Place local `.mp4` videos under `edge-pipeline/media/videos/input/` or upload videos directly through the dashboard (up to 2 GB).

---

## Quick Start and Usage

### 1. Local Web Dashboard (Recommended)

Launch the Flask web interface from the repository root:

```bash
python dashboard/run_local.py
```

Open **`http://127.0.0.1:5055`** in your browser (`TRINITY_PORT` overrides the port). For full walkthroughs of Worker/Debug views, the browser Zone Editor, Zone Assets, and saved run logs under `edge-pipeline/logs/runs/<run_id>/`, see [`dashboard/LOCAL_DEMO.md`](dashboard/LOCAL_DEMO.md).

### 2. Standalone Edge Pipeline CLI

Run inference directly without the web UI:

```bash
python edge-pipeline/edge_infer.py \
  --model models/baseline_yolo26n_best.onnx \
  --person-model models/yolo11n.onnx \
  --source edge-pipeline/media/videos/input/demo_video.mp4 \
  --zones edge-pipeline/configs/zones/demo_video.json \
  --conf 0.40 \
  --person-conf 0.20 \
  --smooth 5 \
  --alert-cooldown 5.0 \
  --render-max-width 1280 \
  --headless
```

Key flags:
- `--conf`: PPE detection confidence threshold (default CLI `0.25`; dashboard default `0.40`).
- `--person-conf`: Person tracker high/new-track threshold (default `0.20`).
- `--smooth`: Consecutive frames required to confirm a worker PPE violation/zone state (default `5`).
- `--alert-cooldown`: Seconds before re-logging an escalation for the same worker/zone transition (default `5.0`).
- `--render-max-width`: Maximum width of rendered output/preview frames while preserving source resolution for inference & alerts (default `1280`).
- `--no-debug-video`: Skip writing `output_debug.mp4` to maximize throughput.
- `--reid-memory`: Seconds an out-of-view worker is remembered for re-identification (default `120`).
- `--reid-thresh`: Cosine similarity required to re-use an old worker ID (default `0.75` for OSNet, `0.80` for the histogram fallback).
- `--reid-model` / `--no-reid`: Use a custom ReID ONNX model, or disable ReID and keep plain ByteTrack IDs.
- `--no-reid-spatial`: Match returning workers by appearance only. By default ReID also uses where/when the worker vanished: physically impossible re-appearances (faster than walking) are rejected, re-appearances near the exit point within 10 s need a lower similarity, and ones elsewhere need a higher similarity.

### 3. Reproducing Training & Ablation Experiments

All 11 Dataset V6.11 training, ablation, and ONNX export experiments (`01_E0_Baseline_YOLO26n.ipynb` through `11_E0_A1_Baseline_Sampling.ipynb`) live in `notebooks/` and were executed on Kaggle T4×2 GPUs.

---

## Verification and Unit Testing

The repository includes **52 core unit tests** (32 in `edge-pipeline/tests/` and 20 in `tests/`) covering dual-detector loading, ByteTrack tracking, 1-to-1 PPE assignment, `WorkerState`, point-in-polygon & risk classification, `WorkerEventEngine` temporal confirmation / 3-frame zone debounce / 5s cooldown, CSV logging, and dashboard workflow/zone APIs:

```bash
# Edge pipeline unit tests (32 tests)
python -m unittest discover -s edge-pipeline/tests -p "test_*.py"

# Dashboard workflow and zone editor unit tests (20 tests)
python -m unittest tests/test_dashboard_workflow.py tests/test_dashboard_zones.py
```

---

## Limitations and Future Work

- **Model Generalization & `no_helmet` Recall:** `no_helmet` (`0.538` AP50 overall, `~0.09` on distant CSS frames) and cross-domain drop on Pictor (`0.355` mAP50) motivate targeted multi-site hard-negative collection.
- **Embedded Target Benchmarking:** Notebook latency benchmarks were collected on an RTX 3050 Ti Laptop GPU / Intel CPU, and full pipeline FPS was benchmarked on an RTX 5050 Laptop GPU; measuring end-to-end throughput on NVIDIA Jetson Orin Nano with TensorRT FP16/INT8 calibration is planned next.
- **Persistent Inference Daemon:** Eliminating the per-subprocess CUDA warm-up (`~70–92 s`) by keeping models loaded in a persistent background worker process.
- **Production Scaling:** Extending the single-operator local Flask demo with multi-stream RTSP ingestion, authentication, and encrypted remote alerting.

---

## Team & License

**Group 04 — Ho Chi Minh City University of Technology and Education (HCMUTE)**

- **Tran Quoc Huy** (`23110026`)
- **Bui Quang Huy** (`23110022`)
- **Nguyen Minh Cuong** (`23110006`)

Developed for academic research and specialized project evaluation at HCMUTE.
