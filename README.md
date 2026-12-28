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



\## Model Information

The project uses YOLOv8n, a lightweight object detection model.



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

