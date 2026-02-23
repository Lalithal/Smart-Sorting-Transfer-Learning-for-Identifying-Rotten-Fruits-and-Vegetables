📌 Introduction

Smart Sorting is a Deep Learning-based web application that classifies fruits and vegetables into Healthy or Rotten categories.

This project uses Transfer Learning with VGG16 to achieve high classification accuracy across 28 classes of fruits and vegetables.

The application is built using:
TensorFlow / Keras
VGG16 Pretrained Model
Flask (Backend)
HTML, CSS (Frontend)

🎯 Problem Statement

Manual sorting of fruits and vegetables is time-consuming and error-prone.
This project aims to automate the classification of:
Healthy Fruits & Vegetables
Rotten Fruits & Vegetables
using Computer Vision and Deep Learning.
🧠 Model Used – VGG16

We used:

VGG16 Transfer Learning
Pretrained on ImageNet
include_top=False
Frozen convolution layers
Custom fully connected layers added
Softmax output layer for 28 classes
Model Details
Input Size: 224 × 224 × 3
Total Classes: 28
Optimizer: Adam
Loss Function: Categorical Crossentropy
Validation Accuracy: ~82%

📂 Dataset

Total Classes: 28

Categories include:

Apple (Healthy / Rotten)
Banana (Healthy / Rotten)
Potato (Healthy / Rotten)
Tomato (Healthy / Rotten)
Strawberry (Healthy / Rotten)
and more...

Dataset Structure:
dataset/
│
├── Apple__Healthy/
├── Apple__Rotten/
├── Banana__Healthy/
├── Banana__Rotten/
...
🏗️ Project Structure:
Smart_Sorting/
│
├── dataset/
├── static/
│   └── uploads/
├── templates/
│   ├── index.html
│   ├── about.html
│   ├── inspect.html
│   └── output.html
│
├── train_model.py
├── app.py
├── fruit_vgg16_model.keras
├── class_indices.pkl
└── README.md

⚙️ Installation & Setup (Using VS Code)
🖥️ Requirements

Make sure you have:
Python 3.10+
VS Code installed
Open VS Code
Click File → Open Folder

🏋️ Training the Model:
python train_model.py

This will:
Train VGG16 model
Save model as fruit_vgg16_model.keras
Save class mapping as class_indices.pkl

🚀 Running the Flask Application
python app.py

Open browser:

http://127.0.0.1:5000

🔍 Prediction Flow

User uploads image
Image resized to 224×224
Image normalized (1/255)
Passed to VGG16 model
Softmax prediction generated
Class label & confidence displayed

📊 Results

Training Accuracy: ~73%
Validation Accuracy: ~82%
Model Parameters: 27M+
Efficient for multi-class classification

🌟 Future Enhancements

Fine-tune last VGG16 layers
Add data augmentation
Deploy on Render / Heroku
Add real-time camera prediction
Convert model to TensorFlow Lite