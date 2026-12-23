# Chicken Egg Quality System

Classifies candled chicken eggs as **fertile**, **infertile** or **dead** with a YOLO26-nano image classifier, and
shows the result in a small Flask web page. A small Modbus TCP test server for the incubator side is included.

Student team project.

## What is in the repository

| Path | Purpose |
|---|---|
| `chicken_egg_system/app.py` | Flask server: web page plus three JSON endpoints that run the classifier |
| `chicken_egg_system/templates/index.html` | Web page: pick a random test image or upload one, see class, confidence and per-class probabilities |
| `chicken_egg_system/test_egg_model.py` | Command-line check of the model on one image; writes `result_output.jpg` |
| `chicken_egg_system/train_yolo_egg_quality.ipynb` | Training notebook (Kaggle, 2 × T4): dataset layout, training, evaluation plots, INT8 ONNX export |
| `chicken_egg_system/best.pt`, `last.pt` | Trained PyTorch weights (best epoch and last epoch) |
| `chicken_egg_system/best_int8.onnx` | Exported ONNX model, used by the scripts when `best.pt` is absent |
| `chicken_egg_system/modbus_test.py` | Modbus TCP server on port 5020 with 100 zeroed registers of each type, for client tests |
| `chicken_egg_system/system.png` | Concept illustration of the incubator (generated image, not a photo of a built machine) |

## Model

| | |
|---|---|
| Architecture | YOLO26-nano classification (`yolo26n-cls`), fine-tuned |
| Input | 224 × 224 RGB |
| Classes | `dead`, `fertile`, `infertile` |
| Training | 50 epochs, batch 32; rotation, scale, horizontal flip and HSV augmentation (see the notebook) |
| Dataset split | 3420 training images (1140 per class) and 855 test images (285 per class) |

**Result on the 855 test images** (`best_int8.onnx`, ONNX Runtime on CPU, measured 2026-12-23): 845 correct,
**98.8 % accuracy**.

| Actual ↓ / predicted → | dead | fertile | infertile |
|---|---|---|---|
| dead | 282 | 2 | 1 |
| fertile | 0 | 285 | 0 |
| infertile | 5 | 2 | 278 |

The notebook used these same 855 images as the validation split that selects `best.pt`, so this figure is optimistic
for new data. The model has not been evaluated on eggs photographed with our own camera.

## Set up

Python 3.10 or newer.

```bash
git clone https://github.com/nguyenhuy0426/chicken-egg-quality-system.git
cd chicken-egg-quality-system
python3 -m venv .venv
source .venv/bin/activate
pip install flask ultralytics opencv-python onnxruntime
```

`modbus_test.py` additionally needs a `pymodbus` 3.x release that still provides `ModbusSlaveContext`.

### Dataset

The images are not stored here. They come from the Kaggle dataset `hlnkmb/chicken-egg-analysis-dataset`
(an Edge Impulse export named *Eggs_Analysis*). Download it and unpack it so that the layout is:

```text
chicken_egg_system/archive/
├── info.labels
├── training/      3420 images
└── testing/        855 images
```

The web page's *random egg* button and `test_egg_model.py` without an argument read from `archive/testing/`.
Uploading your own image works without the dataset.

## Run

```bash
cd chicken_egg_system
python app.py                          # web page on http://localhost:5000
python test_egg_model.py               # random test image
python test_egg_model.py egg.jpg       # one image of your own
python test_egg_model.py --show        # also open a result window
```

### HTTP API

| Endpoint | Input | Output |
|---|---|---|
| `GET /api/random-egg` | — | A random test image (Base64), its file name and its actual label |
| `POST /api/predict` | JSON `{"filepath": "..."}` from the previous call | Class, confidence, per-class probabilities, annotated image |
| `POST /api/upload-egg` | Multipart form field `file` | The same result for an uploaded image; the temporary file is deleted afterwards |

> **Local use only.** `app.py` listens on all interfaces with Flask's debug mode on, `/api/predict` opens whatever
> path the client sends, and `/api/upload-egg` uses the client's file name as is. Do not expose it to a network you
> do not trust before fixing these three points.

## Status and limits

- Working: training notebook, exported model, web page and command-line test.
- Not connected yet: the classifier and the incubator hardware are separate parts; no code here reads sensors or
  turns heaters, fans or trays on or off.
- Code comments and the web page are in Vietnamese.

## Third-party material

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0) for training and inference.
- The dataset belongs to its author on Kaggle; check its terms before reuse.
- This repository has no license file yet.
