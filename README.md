# FreshVision AI – Intelligent Food Freshness Detection and Quality Inspection System

## 1. Project Introduction

**FreshVision AI** is an end-to-end computer vision web application built with **Python**, **Flask**, **TensorFlow / Keras (EfficientNet-B0 Transfer Learning)**, **Grad-CAM**, **SQLite**, **ReportLab**, **Pandas**, **Bootstrap 5**, and **Chart.js**. It enables automated food quality inspection by identifying fruit/vegetable categories, classifying freshness (`Fresh` vs `Rotten`), generating Grad-CAM visual explanations, persisting inspection history, and exporting PDF and CSV quality reports.

---

## 2. Problem Statement

Manual inspection of fruits and vegetables across agricultural supply chains, warehouses, and retail stores is slow, subjective, and prone to human error. Spoiled produce contaminates batches and increases food waste. Automated, explainable computer vision models provide consistent, auditable, real-time freshness grading.

---

## 3. Objectives

1. Identify supported fruit and vegetable categories from uploaded images using transfer learning (Stage 1).
2. Classify produce freshness as **Fresh** or **Rotten** with prediction confidence scores (Stage 2).
3. Explain neural predictions visually via **Grad-CAM** heatmaps overlaid onto original images.
4. Persist inspection records in **SQLite** with search, filtering, and analytics.
5. Generate downloadable **PDF** (ReportLab) and **CSV** (Pandas) inspection reports.

---

## 4. Key Features

- **Two-Stage EfficientNet-B0 Architecture**: Separates produce identification (Stage 1) and freshness classification (Stage 2), refusing to guess fruit names from freshness-only datasets.
- **Scikit-learn Evaluation**: Computes validation Accuracy, Precision, Recall, F1-score, and Confusion Matrix saved to `saved_models/evaluation_metrics.json`.
- **Grad-CAM Explainability**: Computes real gradients via `tf.GradientTape` on EfficientNet-B0's `top_conv` layer and renders side-by-side original + heatmap overlay with a color legend.
- **Secure Image Upload**: Drag-and-drop + browse picker supporting `.jpg`, `.jpeg`, `.png` up to 10 MB with server-side Pillow image verification and UUID filenames.
- **Interactive Dashboard**: Displays Total Inspections, Fresh Count, Rotten Count, Chart.js Freshness Distribution doughnut chart, quick upload, and recent history.
- **Honest Model Handling**: Displays clear training instructions if saved weights are absent—never uses fake predictions or random heatmaps.

---

## 5. Technology Stack

- **Frontend**: HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js
- **Backend**: Python 3.11+, Flask
- **Machine Learning**: TensorFlow / Keras, EfficientNet-B0, Transfer Learning, Grad-CAM, OpenCV, NumPy, Pillow, Scikit-learn
- **Database**: SQLite
- **Report Generation**: ReportLab (PDF), Pandas (CSV)

---

## 6. System Architecture

```text
FreshVision-AI/
├── app.py                     # Flask application & routes
├── config.py                  # Paths, upload limits, labels
├── requirements.txt           # Compatible Python dependencies
├── README.md
├── models/
│   ├── efficientnet_model.py  # EfficientNet-B0 builders & preprocessing
│   ├── train.py               # Two-stage training + Scikit-learn evaluation
│   ├── predict.py             # Safe model loading & inference
│   └── gradcam.py             # Real GradientTape Grad-CAM overlays
├── dataset/
│   ├── train/
│   │   ├── fresh/
│   │   └── rotten/
│   └── validation/
│       ├── fresh/
│       └── rotten/
├── saved_models/              # Trained .keras weights, labels, metrics
├── database/
│   └── inspections.db         # Auto-initialized SQLite database
├── reports/                   # Generated PDF & CSV files
├── static/
│   ├── css/style.css
│   ├── js/script.js
│   └── uploads/               # Stored inspection & Grad-CAM images
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   ├── results.html
│   └── history.html
├── tests/
│   └── test_freshvision.py    # End-to-end automated test suite
└── utils/
    ├── database.py
    ├── pdf_generator.py
    └── csv_generator.py
```

---

## 7. Dataset Requirements

To train **both Stage 1 (Produce Category) and Stage 2 (Freshness)**:

Organize labeled images under `dataset/train/` and `dataset/validation/` using **produce subfolders**:

```text
dataset/
├── train/
│   ├── fresh/
│   │   ├── Apple/
│   │   ├── Banana/
│   │   └── Orange/
│   └── rotten/
│       ├── Apple/
│       ├── Banana/
│       └── Orange/
└── validation/
    ├── fresh/
    │   ├── Apple/
    │   └── ...
    └── rotten/
        ├── Apple/
        └── ...
```

*(Kaggle combined folder names like `dataset/train/freshapples/`, `dataset/train/rottenapples/` are also supported automatically. If you place images directly inside `dataset/train/fresh/` and `dataset/train/rotten/` without produce subfolders, Stage 2 freshness classification trains normally while Stage 1 produce classification is omitted cleanly rather than guessing fruit names.)*

---

## 8. Installation Instructions (Windows)

```powershell
cd FreshVision-AI
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## 9. Model Training Commands

```powershell
python models/train.py
```

Optional flags:

```powershell
python models/train.py --data-dir dataset --epochs 10 --fine-tune-epochs 5 --batch-size 16
```

Saved artifacts in `saved_models/`:
- `freshness_classifier.keras`
- `produce_classifier.keras` *(when produce labels are present)*
- `class_labels.json`
- `evaluation_metrics.json`

---

## 10. Application Execution Command

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## 11. Testing Instructions

Run the complete automated test suite (imports, SQLite initialization, missing-model protection, two-stage training, model loading, prediction, Grad-CAM, all Flask routes, PDF, and CSV generation):

```powershell
pytest -v
```

---

## 12. Expected Output

- **Home (`/`)**: Upload produce image via drag-and-drop or Browse button; shows model readiness status.
- **Prediction (`POST /predict` -> `results.html`)**: Displays predicted produce category, `Fresh`/`Rotten` badge, confidence progress bar, and side-by-side Original vs Grad-CAM heatmap with color legend.
- **Dashboard (`/dashboard`)**: Displays real inspection totals, Chart.js Freshness Distribution doughnut chart, quick upload, and PDF/CSV report links.
- **History (`/history`)**: Searchable, filterable SQLite inspection table with View & PDF actions.
- **Reports**: Downloadable ReportLab PDF (`/download/pdf/<inspection_id>`) and Pandas CSV (`/download/csv`).

---

## 13. Future Enhancements

- Real-time webcam/conveyor belt video inspection stream via OpenCV.
- Multi-label defect localization (bruising, mold, discoloration).
- Batch folder inspection and cloud object storage integration.
