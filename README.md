# Road Damage Detection Using YOLOv8

## Overview

Road Damage Detection is a computer vision project that uses YOLOv8 to identify and locate different types of road damage from images.

The project aims to assist in identifying road surface defects through automated object detection using a Django web application.

## Objectives

- Detect road damage from uploaded images.
- Identify different categories of road damage.
- Display detected damage with bounding boxes and confidence scores.
- Provide a simple web interface for image-based detection.

## Technologies Used

- Python 3.13.2
- YOLOv8 (Ultralytics)
- PyTorch
- OpenCV
- Django
- HTML/CSS

## Road Damage Classes

The model is trained to detect four categories:

1. Longitudinal Crack
2. Transverse Crack
3. Alligator Crack
4. Pothole

## Dataset

The project uses the India Road Damage dataset.

The dataset was processed through the following steps:

- Inspecting XML annotations.
- Converting XML annotations into YOLO format.
- Selecting four damage categories.
- Cleaning and validating annotations.
- Splitting the dataset into training and validation sets (80:20).

### Dataset Split

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 5,320 | 80% |
| Validation | 1,330 | 20% |
| **Total** | **6,650** | **100%** |

## Project Structure

```text
Road_Damage_Detection/
│
├── config/
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
│
├── detection/
│   ├── migrations/
│   ├── templates/
│   │   └── detection/
│   │       └── upload.html
│   ├── views.py
│   ├── urls.py
│   └── yolo_service.py
│
├── experiments/
│   ├── assets/
│   │   ├── comparison_images/
│   │   └── road.jpg
│   └── lessons/
│       ├── fundamentals/
│       ├── data_preparation/
│       ├── model_training/
│       ├── evaluation/
│       ├── inference/
│       └── visualization/
│
├── models/
│   └── road_damage_best.pt
│
├── screenshots/
├── docs/
├── media/
├── .env
├── .gitignore
├── data.yaml
├── manage.py
├── requirements.txt
└── README.md
```

**Note:** The dataset, virtual environment, generated media, and trained model weights are excluded from GitHub. The model file must be obtained separately.

## Features

- Image upload through a web interface.
- YOLOv8-based road damage detection.
- Bounding box visualization.
- Damage classification.
- Confidence score display.
- Django-based web application.

## Screenshots

### Web Application

![Web Interface](screenshots/web-interface.png)

### Road Damage Detection

![Detection Result](screenshots/detection-result.png)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Manu2061/Road-Damage-Detection.git

cd Road-Damage-Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv road_env
```

### 3. Activate the Environment (Windows)

```powershell
.\road_env\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

The requirements file uses PyTorch CUDA 11.8 packages. A compatible NVIDIA GPU and CUDA-enabled PyTorch environment are required by the current inference implementation.

### 5. Configure Environment Variables

Create a `.env` file in the project root.

Generate a new Django secret key:

```bash
python -c "import secrets; print(secrets.token_urlsafe(50))"
```

Add the generated key to `.env`:

```env
DJANGO_SECRET_KEY=your_generated_secret_key
DEBUG=True
```

Never commit your `.env` file or expose your secret key publicly.

### 6. Configure the Trained Model

The trained YOLOv8 weights are not included in this repository.

Obtain the trained model and place it at:

```text
models/road_damage_best.pt
```

The detection service expects this exact filename and location.

### 7. Apply Database Migrations

```bash
python manage.py migrate
```

### 8. Run the Django Application

```bash
python manage.py runserver
```

Open the application in your browser:

```text
http://127.0.0.1:8000/
```

## Model Information

The project uses YOLOv8n, a lightweight object detection model developed by Ultralytics.

### Model Configuration

| Configuration | Value |
|---|---|
| Model | YOLOv8n |
| Image Size | 416 × 416 |
| Parameters | 3.13 million |
| Validation Images | 1,330 |
| Validation Objects | 1,243 |
| Dataset Split | 80:20 |

### Overall Evaluation Results

| Metric | Score |
|---|---:|
| Precision | 34.8% |
| Recall | 21.7% |
| mAP50 | 20.1% |
| mAP50-95 | 8.41% |

### Class-wise Performance

| Damage Class | Precision | Recall | mAP50 |
|---|---:|---:|---:|
| Longitudinal Crack | 25.2% | 17.0% | 13.4% |
| Transverse Crack | 30.6% | 12.5% | 9.84% |
| Alligator Crack | 38.8% | 35.7% | 33.4% |
| Pothole | 44.5% | 21.5% | 23.7% |

### Performance Analysis

- Alligator Crack achieved the highest mAP50 at 33.4%.
- Pothole achieved the highest precision at 44.5%.
- Transverse Crack had the lowest recall at 12.5%.
- The model requires further improvement to achieve reliable road damage detection.

*Note: These results are measured on the validation dataset and do not guarantee equivalent performance on unseen real-world road images.*

## Limitations

- Detection performance depends on image quality and dataset diversity.
- The model may miss some road damage or produce incorrect detections.
- The model has not yet been extensively evaluated on Nepalese road conditions.
- Further training and testing on diverse road images are needed.
- The current inference implementation requires a CUDA-enabled NVIDIA GPU.

## Future Improvements

- Improve model performance through additional training and dataset improvements.
- Test the model on road images from Nepal.
- Explore real-time road damage detection.
- Integrate GPS-based road damage location mapping.
- Improve detection performance across all four damage categories.

## Author

**Manu Saru Magar**

GitHub: [Manu2061](https://github.com/Manu2061)

*This project was developed as an individual computer vision project.*
