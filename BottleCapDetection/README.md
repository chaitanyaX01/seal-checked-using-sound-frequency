# BottleCapDetection

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![YOLO](https://img.shields.io/badge/YOLO-v8%20%7C%20v11-green)
![OpenCV](https://img.shields.io/badge/OpenCV-Real--Time%20Inference-orange)
![Roboflow](https://img.shields.io/badge/Roboflow-Dataset%20Annotation-purple)

Real-time image acquisition and analysis system for detecting the sealing status of bottle caps using YOLO-based object detection.

This repository was developed as a **System & Device Programming** course project at **Politecnico di Torino**. The goal is to inspect bottle caps automatically and classify them into three categories:

- `GoodCap`: properly sealed cap
- `LooseCap`: incorrectly or loosely sealed cap
- `NoCap`: bottle without a cap

A short project demo is available here: [YouTube Video](https://www.youtube.com/watch?v=CLfwm7Rr2iQ)

A presentation is available here: [Presentation Link](https://docs.google.com/presentation/d/1xus5LXn5H5IqMmkDAkyK_2oLaKC4kbgtVTEkC-KBhrU/edit?usp=drive_link)

## Motivation

Bottle inspection is an important step in industrial production lines. Manual inspection or purely mechanical solutions can be time-consuming, costly, and difficult to standardize. This project explores an AI-based alternative where a camera and a YOLO object detector are used to identify whether a bottle cap is correctly closed, loose, or missing.

The project focuses on a practical real-time scenario: training a task-specific detector, evaluating different YOLO models, and running inference on videos or screen-captured input.

## Main Features

- Custom bottle-cap dataset with three classes
- Roboflow-based annotation and augmentation workflow
- YOLOv8 and YOLOv11 model comparison
- Video inference with bounding boxes, confidence scores, and FPS display
- Screen-capture inference for real-time demonstrations
- Experiments with custom, public, and hybrid datasets

## Repository Structure

```text
BottleCapDetection/
├── README.md
├── train_model.ipynb
├── video_inference.py
├── screen_inference.py
├── models/
│   ├── yolo11l.pt/
│   ├── yolo11m.pt/
│   ├── yolo11n.pt/
│   ├── yolo11s.pt/
│   ├── yolov8n.pt/
│   └── yolov8s.pt/
├── models_public/
│   └── yolo11s.pt/
└── models_hybrid/
    └── yolo11s.pt/
```

### Important Files

| File | Description |
|---|---|
| `train_model.ipynb` | Google Colab notebook for dataset download, YOLO training, prediction, and validation. |
| `video_inference.py` | Runs YOLO inference on a video file and saves the processed output video. |
| `screen_inference.py` | Captures a selected screen region and runs real-time YOLO inference on it. |
| `models/` | Training outputs and evaluation results for models trained on the custom dataset. |
| `models_public/` | YOLO11s experiment trained or evaluated with the public dataset setup. |
| `models_hybrid/` | YOLO11s experiment using the hybrid dataset setup. |

## Dataset

Public bottle-cap datasets were found to include duplicated or less suitable images, so a task-specific dataset was created for this project.

Dataset design:

- **3 classes**: `GoodCap`, `LooseCap`, `NoCap`
- **7 different bottles**
- Bottles with different sizes and colors
- **6 different backgrounds**
- Varied lighting conditions

Preprocessing workflow:

- 405 images were manually labeled and annotated using Roboflow
- The dataset was split into training, validation, and test subsets
- Data augmentation increased the dataset size to 1629 images

## Methodology

The project follows a standard object-detection pipeline:

1. **Image acquisition**
   - Images were collected from different bottles, backgrounds, and lighting conditions.

2. **Annotation**
   - Bottle caps were labeled with bounding boxes using Roboflow.

3. **Dataset preparation**
   - The dataset was exported in YOLO format.
   - Augmentation was applied to increase variation and improve robustness.

4. **Model training**
   - YOLO models were trained using the Ultralytics framework.
   - Training was performed in Google Colab with GPU support.

5. **Evaluation**
   - Models were compared using validation loss, inference time, and confusion matrices.

6. **Real-time inference**
   - The trained detector was tested on video and screen-capture inputs.

## Model Training

The notebook `train_model.ipynb` is designed for Google Colab. It mounts Google Drive, installs the required packages, downloads the Roboflow dataset, and trains a selected YOLO model.

Example training command from the notebook:

```bash
yolo task=detect mode=train model=yolo11s.pt data=/path/to/data.yaml epochs=100 imgsz=640 plots=True device=cuda batch=32
```

The notebook also includes commands for prediction and validation:

```bash
yolo task=detect mode=predict model=/path/to/best.pt conf=0.6 source=/path/to/test/images save=True
```

```bash
yolo task=detect mode=val model=/path/to/best.pt data=/path/to/data.yaml
```

## Results

The following comparison summarizes the main results reported in the project presentation.

| Model / Setup | val/box_loss | val/cls_loss | Inference Time |
|---|---:|---:|---:|
| YOLO11s on custom dataset | 0.49 | 0.21 | 27.40 ms |
| YOLOv8s on custom dataset | 0.52 | 0.22 | 31.90 ms |
| YOLO11n on custom dataset | 0.52 | 0.24 | 23.20 ms |

Key observations:

- YOLO11s achieved the lowest validation losses among the compared models.
- YOLO11n was faster, but with slightly higher validation losses.
- YOLOv8s was slower than YOLO11s in the reported experiment.
- The custom dataset produced much cleaner confusion matrices than the public dataset experiment.
- The hybrid dataset improved over the public-only setup but still introduced some class confusion.

The custom dataset experiment correctly classified the shown test samples for all three classes in the reported confusion matrices:

- 18 `GoodCap` samples
- 15 `LooseCap` samples
- 18 `NoCap` samples

## Installation

Clone the repository:

```bash
git clone https://github.com/anilbayramgogebakan/BottleCapDetection.git
cd BottleCapDetection
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install ultralytics opencv-python pillow numpy roboflow ipython
```

For GPU training, install a PyTorch version compatible with your CUDA setup. The Colab notebook can be used as the easiest training environment.

## Inference on Video

The script `video_inference.py` loads a YOLO model, reads an input video, draws detections, displays FPS, and saves an output video.

Before running the script, update these paths inside the file:

```python
model = YOLO("path/to/best.pt")
input_video_path = "path/to/input_video.mp4"
output_video_path = "output_video.mp4"
```

Then run:

```bash
python video_inference.py
```

The output video will contain bounding boxes, predicted class names, confidence scores, and FPS information.

## Real-Time Screen Inference

The script `screen_inference.py` captures a fixed screen region and runs detection on that region.

Before running the script, update the model path:

```python
model = YOLO("path/to/best.pt")
```

You can also adjust the captured screen region:

```python
bbox = (100, 100, 800, 600)
```

Then run:

```bash
python screen_inference.py
```

Press `q` to stop the inference window.

## Suggested Improvements

The current scripts are simple and useful for demonstration. For a more reusable project structure, the next improvements could be:

- Replace hardcoded Windows paths with command-line arguments
- Add a `requirements.txt` file
- Add a small `config.yaml` file for model path, confidence threshold, and input source
- Add webcam inference support
- Add a cleaner evaluation script for comparing models automatically
- Test the detector on a larger real production-like dataset
- Deploy the model on an edge device for real inspection scenarios

## Authors

- **Anil Bayram Gogebakan**
- **Meric Ulucay**

System & Device Programming, A.Y. 2023-2024  
Politecnico di Torino
