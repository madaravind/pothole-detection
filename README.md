# Pothole Detection using YOLOv8

Real-time pothole detection using YOLOv8 trained on a custom annotated dataset. Detects potholes in images and videos with bounding boxes and confidence scores.

---

## Project Structure

```
pothole/
├── dataset/                   # Processed training dataset (YOLO format)
│   ├── data.yaml              # Dataset config — paths + class names
│   ├── images/
│   │   ├── train/             # 532 training images
│   │   └── val/               # 133 validation images
│   └── labels/
│       ├── train/             # YOLO format label .txt files for train
│       └── val/               # YOLO format label .txt files for val
│
├── scripts/
│   ├── convert.py             # Converts raw XML annotations → YOLO format
│   ├── extract_frames.py      # Extracts frames from a video into dataset
│   ├── train.py               # Trains YOLOv8 on the dataset
│   └── predict.py             # Runs inference on a video using trained model
│
├── runs/
│   └── detect/
│       └── train-6/
│           └── weights/
│               ├── best.pt    # Best trained model weights (use this)
│               └── last.pt    # Weights from the last epoch
│
├── videos/
│   └── demo.mp4               # Sample video for inference
│
├── outputs/
│   └── predictions/           # Saved prediction results go here
│
├── yolov8n.pt                 # YOLOv8n base pretrained model (for training)
├── requirements.txt           # Python dependencies
└── .gitignore
```

---

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd pothole
```

### 2. Create a virtual environment

```bash
python3 -m venv venv
```

### 3. Activate the virtual environment

```bash
# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Workflow

The project has 4 stages. If the `dataset/` folder is already present (it is by default), skip directly to **Step 3 — Train**.

---

### Step 1 — Prepare Raw Dataset (only needed if starting from scratch)

If you have a fresh raw dataset in `pothole_raw/` with Pascal VOC XML annotations, run this to convert it to YOLO format and split into train/val:

```bash
cd scripts
python3 convert.py
```

**What it does:**
- Reads images from `pothole_raw/images/`
- Reads XML annotations from `pothole_raw/annotations/`
- Converts bounding boxes from Pascal VOC format to YOLO format
- Splits data 80% train / 20% val
- Outputs to `dataset/images/train`, `dataset/images/val`, `dataset/labels/train`, `dataset/labels/val`

---

### Step 2 — Extract Frames from Video (optional)

If you want to add frames from a video as training data:

```bash
python3 scripts/extract_frames.py
```

**What it does:**
- Reads `videos/demo.mp4`
- Saves every frame as a `.jpg` into `dataset/images/train/`

> Note: After extracting frames you will need to manually annotate them and add labels before training.

---

### Step 3 — Train the Model

Run from the **project root** (not inside `scripts/`):

```bash
python3 scripts/train.py
```

**What it does:**
- Loads `yolov8n.pt` (base pretrained YOLOv8 nano model)
- Trains on `dataset/` using config from `dataset/data.yaml`
- Runs for 50 epochs, image size 640, batch size 8
- Saves results to `runs/detect/train-*/weights/best.pt`

**Training config (inside `scripts/train.py`):**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `model`   | `yolov8n.pt` | Base model (nano — fast & lightweight) |
| `data`    | `dataset/data.yaml` | Dataset config |
| `epochs`  | `50` | Number of training cycles |
| `imgsz`   | `640` | Input image size |
| `batch`   | `8` | Batch size (lower if GPU runs out of memory) |

To change these, edit [scripts/train.py](scripts/train.py).

After training, the best weights are saved at:
```
runs/detect/train-<N>/weights/best.pt
```

---

### Step 4 — Run Inference (Predict)

Run from the **`scripts/` directory**:

```bash
cd scripts
python3 predict.py
```

**What it does:**
- Loads the trained model from `../runs/detect/train-6/weights/best.pt`
- Runs pothole detection on `../videos/demo.mp4`
- Displays the output in a window (`show=True`)
- Saves the annotated output video to `runs/detect/predict*/`

> If you trained a new model, update the model path in `scripts/predict.py` to point to your latest `best.pt`.

---

## Dataset

| Split | Images | Labels |
|-------|--------|--------|
| Train | 532    | 532    |
| Val   | 133    | 133    |
| **Total** | **665** | **665** |

- **Class:** `pothole` (single class, class id = `0`)
- **Annotation format:** YOLO (normalized `x_center y_center width height`)
- **Original format:** Pascal VOC XML

---

## Model

| Property | Value |
|----------|-------|
| Architecture | YOLOv8n (nano) |
| Base weights | `yolov8n.pt` (COCO pretrained) |
| Trained weights | `runs/detect/train-6/weights/best.pt` |
| Input size | 640 × 640 |
| Classes | 1 (pothole) |

---

## Requirements

```
ultralytics==8.4.46
opencv-python==4.13.0.92
numpy==2.0.2
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Quick Reference — All Commands

```bash
# Setup
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Convert raw dataset (only if starting fresh)
cd scripts && python3 convert.py

# Extract video frames into dataset (optional)
python3 scripts/extract_frames.py

# Train (run from project root)
python3 scripts/train.py

# Predict on video (run from scripts/ folder)
cd scripts && python3 predict.py
```
