![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-FF6F00.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.51-FF4B4B.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9.0-green.svg)
![Model](https://img.shields.io/badge/Model-MobileNetV2-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Last Commit](https://img.shields.io/github/last-commit/NitishPrasadShukla/solar-microcrack-detection)
![Stars](https://img.shields.io/github/stars/NitishPrasadShukla/solar-microcrack-detection?style=social)

🟦 Solar Panel Micro-Crack Detection using CNN + Grad-CAM + Streamlit

This project detects micro-cracks in solar panels using Electroluminescence (EL) images.
It uses a MobileNetV2 Convolutional Neural Network (CNN) for classification and Grad-CAM heatmaps for visual crack localization.

The project provides:

✔ Classification: Functional vs Defective

✔ Heatmap highlighting crack regions

✔ A clean Streamlit web app

✔ End-to-end deployment-ready code

🧠 Model Overview

Base model: MobileNetV2 (pretrained on ImageNet)

Input size: 224 × 224

Output classes:

functional

defective

Explainability: Grad-CAM for defect localization

📁 Project Structure
solar-microcrack-detection/
│── app.py                          # Streamlit app
│── solar_microcrack_mobilenetv2.h5 # Trained model
│── requirements.txt                # Dependencies
│── README.md                       # Documentation
│── .gitignore

🚀 How to Run This Project Locally
1️⃣ Clone the repository
git clone https://github.com/NitishPrasadShukla/solar-microcrack-detection.git
cd solar-microcrack-detection

2️⃣ Create a virtual environment
python -m venv venv


Activate it:

Windows:
venv\Scripts\activate

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the Streamlit app
streamlit run app.py


App will open at:

http://localhost:8501


Functional or Defective

Probability/Confidence score

🔥 Grad-CAM Heatmap

Overlays crack-sensitive regions on the EL image:

Red → high importance
Blue → low importance


Useful for explainability and defect localization.
Example Output:
<img width="632" height="928" alt="image" src="https://github.com/user-attachments/assets/a894e5ed-74ab-4bec-a478-463ea276b6c5" />

<img width="723" height="898" alt="image" src="https://github.com/user-attachments/assets/4f6b4d65-e1a9-464c-a619-b0df2cae2f9e" />



📊 Dataset Used:"https://www.kaggle.com/datasets/philanoe/defective-solar-cells-electroluminescence-images"

The model was trained on publicly available Electroluminescence (EL) solar cell images, containing:

Functional (no cracks)

Defective (micro-cracks, dark regions, hotspots)

🔧 Tech Stack
Component	Technology
Deep Learning	TensorFlow / Keras
Model	MobileNetV2
Explainability	Grad-CAM
UI	Streamlit
Image Processing	OpenCV, NumPy
🧩 Future Improvements

Add U-Net segmentation for pixel-level crack detection

Deploy Streamlit app to cloud (Streamlit Cloud / AWS / Render)

Train with larger EL datasets

Add more classes (e.g., hotspots, broken fingers, PID, etc.)

✨ Author

Nitish Prasad Shukla

Solar Micro-Crack Detection Project
GitHub: https://github.com/NitishPrasadShukla
