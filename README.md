# 🌍 SceneVision AI

A CNN-based image classification application that classifies natural and urban scenes into six categories and provides model explainability using Grad-CAM.

## 🚀 Project Overview

SceneVision AI is an end-to-end deep learning project built using TensorFlow and Streamlit.

The application classifies uploaded images into the following categories:

- 🏢 Buildings
- 🌲 Forest
- 🏔️ Glacier
- ⛰️ Mountain
- 🌊 Sea
- 🏙️ Street

Along with the predicted class, the application displays prediction probabilities and uses Grad-CAM to visualize the image regions that influenced the model's prediction.

## 🎯 Key Features

- Image classification using a Custom CNN
- Six-class scene classification
- Prediction probability visualization
- Top-3 prediction results
- Grad-CAM-based model explainability
- Interactive Streamlit web application

  ## 🖥️ App Preview

![SceneVision AI App](screenshots/sv_1.png)
--
![SceneVision AI App](screenshots/sv_2.png)
--
![SceneVision AI App](screenshots/sv_3.png)
--
![SceneVision AI App](screenshots/sv_4.png)

## 🧠 Model Performance

| Metric | Result |
|---|---|
| Test Accuracy | **76.47%** |
| Number of Classes | **6** |
| Model | Custom CNN |

## 🔍 Model Explainability with Grad-CAM

Grad-CAM helps understand the decision-making process of the CNN by highlighting the image regions that influenced the model's prediction.

The visualization uses color intensity to represent model attention:

- 🔴 Red/Orange → High influence
- 🟡 Yellow → Moderate influence
- 🔵 Blue → Low influence

## 🛠️ Tech Stack

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Matplotlib
- OpenCV
- Streamlit

##### Dataset Link
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

## 📂 Project Structure

```text
Image_Classification/
│
├── app/
│   └── app.py
│
├── model/
│   └── corrected_cnn_model.keras
│
├── notebooks/
│   └── image_classification.ipynb
│
├── README.md
└── requirements.txt

⚙️ Installation

Clone the repository:

git clone https://github.com/your-username/scenevision-ai.git
cd scenevision-ai

Install the required libraries:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run app/app.py
📊 Project Workflow
Image Upload
     ↓
Image Preprocessing
     ↓
CNN Classification
     ↓
Prediction Probabilities
     ↓
Top-3 Predictions
     ↓
Grad-CAM Explainability
💡 Key Learning

This project demonstrates how deep learning can be combined with model explainability techniques to build a more transparent image classification system.

Instead of only providing a prediction, the application also helps understand why the CNN made that prediction.

👩‍💻 Author

Gauri Borse

Aspiring Data Analyst | AI Explorer
