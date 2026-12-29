# 🌿 LeafGuard — Plant Disease Detection

A deep learning web application (MobileNetV2 + Grad-CAM) for detecting plant leaf diseases across **Pepper**, **Potato**, and **Tomato** crops.

## 🚀 Live App

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://plant--disease.streamlit.app/)

👉 **Try it live:** https://plant--disease.streamlit.app/

## 📂 Project Structure

- `app.py` — Streamlit web application
- `src/` — Preprocessing, augmentation, model, training, evaluation, Grad-CAM, and prediction modules
- `models/` — Trained MobileNetV2 model (`plant_disease_mobilenetv2.keras`) and `class_names.json`
- `eda.py` & `eda/` — Exploratory Data Analysis script and generated plots
- `outputs/` — Training history, confusion matrix, classification report, and sample Grad-CAM
- `01_EDA_Preprocessing_and_Data_Splitting.ipynb` — EDA & data splitting notebook
- `02_Model_Processing_and_Development.ipynb` — Model training & evaluation notebook
