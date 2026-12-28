\# Road Damage Detection Using YOLOv8



\## Overview

Road Damage Detection is a computer vision project that uses YOLOv8 to identify and locate different types of road damage from images.



The project aims to assist in identifying road surface defects through automated object detection.



\## Objectives

\- Detect road damage from uploaded images.

\- Identify different categories of road damage.

\- Display detected damage with bounding boxes and confidence scores.

\- Provide a simple web interface for image-based detection.



\## Technologies Used

\- Python

\- YOLOv8 (Ultralytics)

\- PyTorch

\- OpenCV

\- Django

\- HTML/CSS



\## Classes

The model is trained to detect four categories:



1\. Longitudinal Crack

2\. Transverse Crack

3\. Alligator Crack

4\. Pothole



\## Dataset

The project uses the India Road Damage dataset.



The dataset was processed by:

\- Inspecting XML annotations.

\- Converting XML annotations into YOLO format.

\- Selecting four damage categories.

\- Cleaning and validating annotations.

\- Splitting the dataset into training and validation sets (80:20).



\## Project Structure



```text

Road\_Damage\_Detection/

├── comparison\_images/

├── config/

├── detection/

│   ├── templates/

│   ├── views.py

│   └── yolo\_service.py

├── lesson1\_image.py

├── lesson2\_cnn.py

├── lesson10\_find\_validxml.py

├── ...

├── data.yaml

├── manage.py

└── README.md

```



\## Features

\- Image upload through a web interface.

\- YOLOv8-based road damage detection.

\- Bounding box visualization.

\- Damage classification and confidence scores.




## Screenshots

### Web Application
![Web Interface](screenshots/web-interface.png)

### Road Damage Detection
![Detection Result](screenshots/detection-result.png)




\## Installation



Clone the repository:



```bash

git clone https://github.com/Manu2061/Road-Damage-Detection.git

cd Road-Damage-Detection

```



Create a virtual environment:



```bash

python -m venv road\_env

```



Activate it on Windows:



```bash

road\_env\\Scripts\\activate

```



Install dependencies (after creating requirements.txt):



```bash

pip install -r requirements.txt

```



Run the Django application:



```bash

python manage.py runserver

```




## Model Information

The project uses YOLOv8n, a lightweight object detection model from Ultralytics.

**Model configuration:**
- Model: YOLOv8n
- Image size: 416 × 416
- Parameters: 3.13 million
- Validation images: 1,330
- Validation objects: 1,243

### Evaluation Results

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

*Note: These results are from the validation dataset and do not guarantee equivalent performance on unseen real-world road images.*







Dataset split:

\- Training: 80%

\- Validation: 20%



\## Limitations

\- Detection performance depends on image quality and dataset diversity.

\- The model may miss some road damage or produce incorrect detections.

\- Further training and testing on diverse road conditions are needed.



\## Future Improvements

\- Improve model accuracy through additional training and dataset improvements.

\- Test on road images from Nepal.

\- Explore real-time road damage detection.

\- Integrate GPS-based damage location mapping.



\## Author

\*\*Manu Saru Magar\*\*



GitHub: \[Manu2061](https://github.com/Manu2061)



\---



\*This project was developed as an individual computer vision project.\*

