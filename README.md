# Employee Attrition Prediction System 

An end-to-end Machine Learning web application designed to help HR teams proactively identify flight-risk employees and understand the key drivers behind employee turnover.

## Project Overview
Employee attrition is a major cost for organizations. This project leverages a dataset of 1,470 employee records to predict whether an individual is likely to leave the company. Beyond simple predictions, this tool provides actionable business insights by identifying the most critical factors contributing to turnover. The trained model is deployed via a custom Flask web interface, allowing HR managers to input employee profiles and receive instant attrition predictions.

## Key Business Insights
Through Exploratory Data Analysis (EDA) and extracting feature importances from the model, the top three factors driving employee attrition were identified as:
1. **Monthly Income:** Lower compensation heavily correlates with higher turnover.
2. **Age:** Younger employees in the earlier stages of their careers are significantly more likely to leave.
3. **Total Working Years:** Employees with lower overall career tenure pose a higher flight risk.

## Tech Stack
* **Language:** Python
* **Data Preprocessing & EDA:** Pandas, NumPy, Matplotlib
* **Machine Learning:** Scikit-Learn (Random Forest Classifier)
* **Model Serialization:** Pickle
* **Web Deployment:** Flask, HTML, CSS, Jinja2

## Machine Learning Architecture
* **Data Cleaning:** Handled boolean mappings and dropped zero-variance features (e.g., `EmployeeCount`, `StandardHours`) to reduce noise.
* **Feature Engineering:** Applied categorical one-hot encoding for variables like `Department`, `EducationField`, and `JobRole`.
* **Model Selection:** Utilized a **Random Forest Classifier** to capture complex, non-linear relationships between HR variables.
* **Evaluation:** Achieved **87% accuracy**. Special attention was paid to navigating dataset class imbalance by analyzing the Confusion Matrix and optimizing for Recall, ensuring the model effectively flags actual flight-risk talent rather than defaulting to the majority class.

## Repository Structure
```text
├── templates/
│   ├── index.html          # Front-end input form for HR managers
│   └── result.html         # Dynamic prediction output page (Jinja2)
├── model_training.ipynb    # Jupyter Notebook with EDA, preprocessing, and model training
├── app.py                  # Flask application serving the backend and ML model
├── data.csv                # Raw HR dataset (1,470 records)
├── model.pkl               # Serialized Random Forest model
└── requirements.txt        # Python dependencies
