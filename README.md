
 FAKE FACE DETECTION USING CNN
 Project Overview

FAKE FACE DETECTION USING CNN is a Deep Learning–based web application designed to detect whether a given face image is Real or Fake (Deepfake) using a Convolutional Neural Network (CNN).

With the rapid rise of deepfake technology, verifying digital media authenticity has become critical. This project leverages CNN architecture to analyze facial features and classify images accurately.

🎯 Problem Statement

Deepfake technology can manipulate facial images , posing serious threats in:

Cybersecurity

Digital identity verification

Social media misinformation

Financial fraud

This project aims to build an intelligent system capable of detecting manipulated facial images using deep learning.

🛠️ Tech Stack

Programming Language: Python

Framework: TensorFlow / Keras

Model Architecture: Convolutional Neural Network (CNN)

Web Framework: Flask

Frontend: HTML, CSS

Tools: NumPy, OpenCV, Matplotlib

🧠 Model Architecture

The CNN model consists of:

Convolutional Layers

ReLU Activation

MaxPooling Layers

Flatten Layer

Fully Connected (Dense) Layers

Sigmoid Output Layer (Binary Classification)

The model is trained on real and fake face datasets to classify images into:

✅ Real Face

❌ Fake Face

🚀 Features

Upload image through web interface

Real-time prediction

Deep learning–based classification

Clean and simple UI

High accuracy detection model

📂 Project Structure
FAKE-FACE-DETECTION-USING-CNN/
│
├── static/
├── templates/
├── model/
├── app.py
├── train.py
├── requirements.txt
└── README.md

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/Uday-Sai-Bairu/FAKE-FACE-DETECTION-USING-CNN.git
cd FAKE-FACE-DETECTION-USING-CNN

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate   # Windows

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Run the Application
python app.py


Open in browser:

http://127.0.0.1:5000/

📊 Model Performance

 Accuracy: 98%


Binary Classification (Real vs Fake)


🔐 Future Enhancements

Extend to video deepfake detection

Improve accuracy using VGG19 / Transfer Learning

Deploy on cloud (AWS / Azure)

Add REST API support

Implement real-time webcam detection

 


🎓 Academic Context

This project was developed as part of an MCA Major Project to demonstrate practical implementation of:

Deep Learning

Computer Vision

CNN-based image classification

Web deployment using Flask

👨‍💻 Author

Uday Sai
MCA Graduate
Aspiring Python Developer | AI Enthusiast
