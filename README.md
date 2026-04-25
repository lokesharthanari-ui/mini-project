# Projectile Motion Range Predictor
Created by: Lokesh A
Institution: Periyar University, Salem
Year: 2025

# AI-Based Real-Time Projectile Motion Range Predictor

An interactive Machine Learning web application designed to predict projectile motion range in real time. Compare classical Physics formulas dynamically to Scikit-Learn Machine Learning inferences, visualize real-time trajectories, and automatically determine the optimal launch angle.

## Features
- **Real-Time Physics Simulations**: Sliders for initial velocity, launch angle, mass, and planetary gravity.
- **Machine Learning**: Synthetic Dataset Generation & On-the-fly model training (Linear Regression, Random Forest Regressor).
- **Optimal Angle Finder**: Employs the trained ML model to scan 0°-90° predictions instantly to find the max capability.
- **Interactive UI**: Rich charts and real-time simulator powered by Plotly and Streamlit.
- **Data Export**: Download generated synthesized datasets for independent study.

## Setup Instructions

This project requires Python. You can install all necessary dependencies locally or deploy straight to Streamlit Cloud.

### 1. Install Dependencies
Navigate into the project repository and install required packages:
```bash
pip install -r requirements.txt
```

### 2. Run the Application
Start the Streamlit Application interface locally:
```bash
streamlit run app.py
```

### 3. Usage
- Configure your starting velocity and angle.
- Hit the "Retrain Models" button to trigger a fresh dataset generation and inference fit.
- Use the **Simulation Time Progress** slider to animate the trajectory frame by frame.
- Check the **AI Insights Panel** to see an in-depth explanation of the physics involved.

---
*Created as a final-year ML mini-project.*
