# Loan Default Prediction

![CI](https://github.com/<your-username>/loan-default-prediction/actions/workflows/ci.yml/badge.svg)

## Overview

An end-to-end machine learning application that predicts loan default using ML models, explainable AI, and a production-ready deployment with FastAPI and Streamlit.
This is one of the most common use cases in banking and fintech. It demonstrates:

Credit risk assessment
Binary classification
Feature engineering
Imbalanced data handling
Probability calibration
Business decision-making
Explainable AI
Production deployment

Many banks, fintech companies, and insurance firms work on similar problems.

## Problem Statement

Financial institutions face significant challenges in identifying borrowers who are likely to default on their loans. Inaccurate risk assessment can lead to increased financial losses, while overly conservative lending may reject creditworthy applicants. Manual evaluation is often time-consuming and inconsistent, making it difficult to process large volumes of loan applications efficiently.

This project develops a machine learning–based loan default prediction system that analyzes applicant financial and demographic information to estimate the probability of loan default. The solution enables data-driven lending decisions, improves risk management, and supports faster, more consistent credit evaluation.


## Dataset

Kaggle - Loan Prediction Dataset

32586 transaction records

13 Features

## Project Architecture

                           Loan Default Prediction System
┌──────────────────────────────────────────────────────────────────────────┐
│                              Raw Dataset                                 │
│                     (Loan Applicant Information)                         │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │
                                ▼
                   ┌────────────────────────┐
                   │     Data Loading       │
                   │    load_data.py        │
                   └───────────┬────────────┘
                               │
                               ▼
                  ┌─────────────────────────┐
                  │ Data Preprocessing      │
                  │ • Missing Values        │
                  │ • Outlier Handling      │
                  │ • Feature Engineering   │
                  │ • Train/Valid/Test Split│
                  │ • Scaling & Encoding    │
                  └───────────┬─────────────┘
                              │
                              ▼
                  ┌─────────────────────────┐
                  │ Model Training          │
                  │ • Logistic Regression   │
                  │ • Decision Tree         │
                  │ • Random Forest         │
                  │ • Gradient Boosting     │
                  │ • XGBoost               │
                  └───────────┬─────────────┘
                              │
                              ▼
                  ┌─────────────────────────┐
                  │ Model Evaluation        │
                  │ • Accuracy              │
                  │ • Precision             │
                  │ • Recall                │
                  │ • F1 Score              │
                  │ • ROC-AUC               │
                  │ • PR-AUC                │
                  └───────────┬─────────────┘
                              │
                              ▼
                  ┌─────────────────────────┐
                  │ Best Model Selection    │
                  │ (Highest PR-AUC)        │
                  └───────────┬─────────────┘
                              │
                              ▼
                  ┌─────────────────────────┐
                  │ Model Persistence       │
                  │ best_model.joblib       │
                  └───────────┬─────────────┘
                              │
            ┌─────────────────┴──────────────────┐
            │                                    │
            ▼                                    ▼
┌────────────────────────┐           ┌────────────────────────┐
│ Explainability         │           │ Threshold Optimization │
│ • SHAP Summary         │           │ Optimal Decision Cutoff│
│ • Waterfall Plot       │           │ Business Rules         │
│ • Feature Importance   │           └─────────────┬──────────┘
└─────────────┬──────────┘                         │
              └──────────────────┬────────────────┘
                                 ▼
                     ┌─────────────────────────┐
                     │ FastAPI Backend         │
                     │ /predict endpoint       │
                     └───────────┬─────────────┘
                                 │
                                 ▼
                     ┌─────────────────────────┐
                     │ Streamlit Frontend      │
                     │ Loan Application Form   │
                     └───────────┬─────────────┘
                                 │
                                 ▼
                  ┌──────────────────────────────┐
                  │ Prediction Output            │
                  │ • Default Probability        │
                  │ • Risk Level                 │
                  │ • Recommendation             │
                  └──────────────────────────────┘

## Features

✔ Data Cleaning

✔ Business-focused EDA

✔ Feature Engineering

✔ Random Under Sampling

✔ Hyperparameter Tuning

✔ SHAP Explainability

✔ FastAPI

✔ Streamlit

✔ Docker

✔ GitHub Actions

## 🛠️ Tech Stack

| Category                    | Technologies                                       |
| --------------------------- | -------------------------------------------------- |
| **Programming Language**    | Python 3.12                                        |
| **Data Processing**         | Pandas, NumPy                                      |
| **Data Visualization**      | Matplotlib, SHAP                                   |
| **Machine Learning**        | Scikit-learn, XGBoost                              |
| **Model Selection**         | GridSearchCV, Stratified Train-Test Split          |
| **Feature Engineering**     | Custom Feature Engineering, Scikit-learn Pipelines |
| **Model Explainability**    | SHAP                                               |
| **Backend API**             | FastAPI                                            |
| **Frontend**                | Streamlit                                          |
| **Model Serialization**     | Joblib                                             |
| **API Testing**             | Pytest                                             |
| **Containerization**        | Docker, Docker Compose                             |
| **Version Control**         | Git, GitHub                                        |
| **Development Environment** | Jupyter Notebook, VS Code                          |


## Folder Structure

loan-default-prediction/

app/
frontend/
src/
tests/

data/
│
├── raw/
└── processed/

models/
artifacts/
images/
reports/
notebooks/

Dockerfile.api
Dockerfile.frontend
docker-compose.yml
README.md
requirements.txt

## Installation

</> Bash

    git clone https://github.com/ahmad1037/loan-default-prediction.git

    cd loan-default-prediction

    python -m venv .venv

    source .venv/bin/activate

    # Windows
    # .venv\Scripts\activate

    pip install -r requirements.txt

## Usage

1. Start the FastAPI backend server to serve the trained loan default prediction model.
2. Launch the Streamlit frontend application.
3. Open the Streamlit application in your web browser.
4. Enter the input details, including **age**, **loan_grade** features, and **loan_amnt** and so on /Use sample data given below
5. Click the **Predict** button to analyze the transaction.
6. View the prediction result, loan default probability, and risk level.
7. Use the FastAPI interactive documentation (`/docs`) to test the prediction API directly with custom JSON requests.

## Sample Inputs for testing


    Very-Low-Risk
{
  "customer_age": 45,
  "customer_income": 120000,
  "home_ownership": "MORTGAGE",
  "employment_duration": 15,
  "loan_intent": "EDUCATION",
  "loan_grade": "A",
  "loan_amnt": 10000,
  "loan_int_rate": 6.5,
  "term_years": 3,
  "historical_default": "No",
  "cred_hist_length": 20
}


    High Risk 
{
  "customer_age": 21,
  "customer_income": 18000,
  "home_ownership": "RENT",
  "employment_duration": 0,
  "loan_intent": "MEDICAL",
  "loan_grade": "G",
  "loan_amnt": 35000,
  "loan_int_rate": 24.0,
  "term_years": 10,
  "historical_default": "Yes",
  "cred_hist_length": 1
}


    Excellent Applicant
{
  "customer_age": 52,
  "customer_income": 180000,
  "home_ownership": "OWN",
  "employment_duration": 25,
  "loan_intent": "HOMEIMPROVEMENT",
  "loan_grade": "A",
  "loan_amnt": 15000,
  "loan_int_rate": 5.8,
  "term_years": 3,
  "historical_default": "No",
  "cred_hist_length": 28
}


## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| **GET** | `/` | Returns a welcome message indicating that the API is running. |
| **POST** | `/predict` | Predicts whether a loan customer will default in later and returns the prediction, default probability, and risk level. |

### Example Response

```json
{
  "prediction": 1,
  "default_probability": 0.9849,
  "risk_level": "High",
  "recommendation": "Reject"
}
```

## Streamlit Dashboard

![Streamlit Dashboard](reports/Streamlit-Dashboard.png)

## Explainability

![alt text](images/shap_summary.png)

## Model Performance Comparison

| Model                    |   Accuracy |  Precision |     Recall |   F1-Score |    ROC-AUC |     PR-AUC | Average Precision |
| ------------------------ | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: | ----------------: |
| Logistic Regression      |     0.9415 |     0.9066 |     0.8041 |     0.8523 |     0.9686 |     0.9275 |            0.9275 |
| Decision Tree            |     0.9529 |     0.8755 |     0.9045 |     0.8897 |     0.9351 |     0.8119 |            0.8119 |
| Random Forest            |     0.9763 |     0.9851 |     0.9006 |     0.9409 |     0.9903 |     0.9766 |            0.9766 |
| Gradient Boosting        |     0.9689 |     0.9802 |     0.8694 |     0.9215 |     0.9879 |     0.9713 |            0.9713 |
| **XGBoost (Best Model)** | **0.9791** | **0.9884** | **0.9113** | **0.9483** | **0.9924** | **0.9809** |        **0.9809** |

Best performance obtained from **XGBoost**

## Run API

uvicorn app.main:app --reload


## Run Streamlit

streamlit run frontend/app.py


## Docker

docker compose up --build

## Author

Ahmad Abbas

GitHub: https://github.com/ahmad1037

LinkedIn: www.linkedin.com/in/ahmad1037