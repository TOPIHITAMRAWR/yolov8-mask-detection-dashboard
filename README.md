# MaskSense: AI Mask Detection Dashboard

Real-time mask detection system using YOLOv8 and Flask. Monitors mask compliance through computer vision with automated alerts and logging.

## Overview

MaskSense is a real-time mask detection dashboard that classifies individuals into three categories: properly masked, improperly masked, or unmasked. The system uses a fine-tuned YOLOv8 model trained on the Kaggle Face Mask Detection dataset with automated audio alerts and screenshot logging.

**Use Case:** Facility monitoring, compliance tracking, and occupancy analysis in mask-required environments.

## Screenshots

**Dashboard Utama**
![Dashboard Utama](images/dashboard.png)

**Log Pelanggaran**
![Log Pelanggaran](images/log_pelanggaran.png)

**Deteksi Real-time**
![Deteksi](images/screenshot.png)

## Key Features

- **Real-Time Detection:** YOLOv8-based inference with multi-class classification
- **Automated Audio Alerts:** Custom MP3 warnings triggered on mask violations
- **Dashboard Analytics:** Live monitoring, violation logging, and evidence capture
- **Web Interface:** Flask-based UI for remote monitoring

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Vision Model | YOLOv8 (Ultralytics) |
| Backend | Flask |
| Computer Vision | OpenCV |
| Audio Alerts | Custom MP3 (web audio AI generated) |
| Data Logging | CSV |

## Dataset & Model

**Model:** `best.pt` (YOLOv8 fine-tuned on Kaggle Face Mask Detection)  
**Training Data:** 853 images  
**Validation Data:** 171 images  
**Classes:** 3 classes
  - `with_mask`
  - `without_mask`
  - `mask_weared_incorrect`

**Performance (Validation Set):**
| Metric | Value |
|--------|-------|
| Precision | 83.31% |
| Recall | 78.74% |
| mAP@50 | 83.72% |
| mAP@50-95 | 57.06% |
| Inference Speed | 7.3ms/frame (Tesla T4 GPU) |

**Per-Class Performance:**
| Class | Precision | Recall | mAP@50 |
|-------|-----------|--------|--------|
| with_mask | 90.3% | 91.8% | 95.7% |
| without_mask | 88.3% | 71.7% | 81.8% |
| mask_weared_incorrect | 71.3% | 72.7% | 73.7% |

*Note: Inference speed tested on Tesla T4 GPU. CPU deployment speed [requires testing].*

## Installation

### Requirements
- Python 3.8+
- Webcam or IP camera

### Setup

1. **Clone repository:**
```bash
   git clone https://github.com/YOUR_USERNAME/yolov8-mask-detection-dashboard.git
   cd yolov8-mask-detection-dashboard
```

2. **Create virtual environment:**
```bash
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
   pip install -r requirements.txt
```

## Usage

```bash
python app.py
```

## Project Structure

```text
yolov8-mask-detection-dashboard/
├── app.py                      # Flask backend & inference pipeline
├── requirements.txt            # Python dependencies
├── best.pt                     # YOLOv8 trained model weights
├── README.md
├── images/                     # Dashboard & detection screenshots
│   ├── dashboard.png
│   ├── log_pelanggaran.png
│   └── screenshot.png
├── templates/
│   └── index.html              # Dashboard web UI
├── static/
│   ├── css/                    # Styling
│   ├── js/                     # Frontend logic
│   ├── logo.png                # Brand assets
│   └── screenshots/            # Violation screenshot archive
├── masker_salah.mp3            # Alert audio: incorrect mask
├── masker_salah_new.mp3        # Alert audio: incorrect mask (variant)
├── tanpa_masker.mp3            # Alert audio: no mask
├── tanpa_masker_new.mp3        # Alert audio: no mask (variant)
├── logs/                       # CSV violation logs
```

## Model Limitations

- **Class imbalance:** `mask_weared_incorrect` class trained on only 19 images, resulting in lowest precision (71.3%)
- **Single camera:** Current implementation supports one camera stream only

## Contact & Attribution

For questions or collaboration: [ramadhanadi408@gmail.com]

Dataset: [Face Mask Detection - Kaggle](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection)

---

*Developed for Data Processing Course*
