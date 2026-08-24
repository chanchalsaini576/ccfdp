FraudLens

Explainable AI-Driven Credit Card Fraud Detection System with Real-Time Risk Monitoring

FraudLens is an end-to-end machine learning based credit card fraud detection system that combines imbalanced-data handling, multiple machine learning models, SHAP explainability, real-time risk scoring, and a Flask-based monitoring dashboard.

🚀 Live Demo

🌐 FraudLens Live Application

https://ccfdp-1.onrender.com

💻 GitHub Repository

https://github.com/chanchalsaini576/ccfdp

📌 Project Overview

Credit card fraud detection is a highly imbalanced classification problem because fraudulent transactions represent only a very small percentage of total transactions.

FraudLens addresses this problem by building a complete fraud detection pipeline that:

Generates realistic synthetic transaction data

Handles severe class imbalance using SMOTE

Trains multiple machine learning models

Compares models using PR-AUC and ROC-AUC

Selects the best-performing model

Uses SHAP for explainable predictions

Provides real-time transaction risk monitoring

Displays fraud alerts through an interactive Flask dashboard

Provides a research and methodology section for academic presentation

Is deployed as a public web application

1. Key Features

🔹 Synthetic Transaction Dataset

The project generates 50,000 synthetic transactions using:

data/generate_data.py

The dataset contains approximately 0.45% fraudulent transactions, representing a severely imbalanced classification problem.

Instead of anonymized features such as:

V1, V2, V3, ..., V28

the dataset uses human-readable transaction features such as:

Transaction amount

Distance from home

Merchant category

Card-present status

Transaction velocity

Transaction-related behavioral features

This makes the machine learning predictions easier to interpret using SHAP.

🔹 Machine Learning Pipeline

The training pipeline is implemented in:

src/train_model.py

The system performs:

Data loading

Feature preprocessing

Stratified train/test split

Feature scaling

SMOTE on training data

Model training

Model comparison

PR-AUC evaluation

ROC-AUC evaluation

Best model selection

SHAP explainer creation

Model artifact saving

🔹 Multiple Machine Learning Models

FraudLens compares three machine learning algorithms:

Logistic Regression

Used as an interpretable baseline classification model.

Random Forest

An ensemble learning algorithm capable of capturing nonlinear relationships between features.

XGBoost

A gradient boosting algorithm commonly used for structured/tabular machine learning problems.

The best-performing model is selected based on the evaluation results.

2. Handling Class Imbalance

Fraud detection datasets are naturally highly imbalanced.

In this project, fraudulent transactions represent approximately:

0.45%

of the dataset.

A model trained directly on such data may become biased toward the majority class.

FraudLens uses:

SMOTE

Synthetic Minority Over-sampling Technique

SMOTE is applied only to the training data after the train/test split.

This prevents information from the test set from leaking into the training process.

The workflow is:

Original Dataset
       ↓
Train / Test Split
       ↓
Training Data
       ↓
SMOTE
       ↓
Balanced Training Data
       ↓
Model Training

3. Model Evaluation

FraudLens uses metrics that are suitable for highly imbalanced classification.

PR-AUC

Precision-Recall Area Under the Curve is especially useful for evaluating minority-class performance in fraud detection.

It focuses on the relationship between:

Precision

Recall

for the fraud class.

ROC-AUC

ROC-AUC measures the ability of the model to distinguish between fraudulent and legitimate transactions across different classification thresholds.

The project compares the three models using both:

PR-AUC
ROC-AUC

4. Explainable AI with SHAP

FraudLens uses SHAP (SHapley Additive exPlanations) to explain individual model predictions.

Instead of only displaying:

Fraud Probability: 94%

the system also explains which features contributed to the prediction.

For example:

High Transaction Amount
        ↓
Higher Fraud Risk

Large Distance From Home
        ↓
Higher Fraud Risk

Normal Transaction Velocity
        ↓
Lower Fraud Risk

The dashboard visualizes these contributions as a feature-level SHAP tug-of-war.

Interpretation

Features contributing toward fraud are displayed as pushing the prediction toward:

FRAUD

Features contributing toward legitimate activity push the prediction toward:

SAFE

The magnitude of the SHAP value represents the contribution of the feature to the model's prediction.

5. Real-Time Risk Monitoring

FraudLens includes a Flask-based Analyst Console.

The application is implemented in:

src/app.py

The dashboard simulates transactions arriving continuously.

Each transaction goes through:

Transaction
     ↓
Feature Processing
     ↓
Trained ML Model
     ↓
Risk Score
     ↓
Fraud / Safe Classification
     ↓
SHAP Explanation
     ↓
Dashboard

The trained model is loaded when the application starts.

The system does not retrain the model for every transaction.

Instead:

Training happens offline

Inference happens in real time

This makes the application suitable for demonstrating real-time fraud risk monitoring.

6. Analyst Console

The live dashboard provides an analyst-oriented interface containing:

Live Risk Ledger

Transaction information

Fraud risk score

Fraud/Safe classification

SHAP feature explanations

Suspicious transaction simulation

Real-time transaction stream

Users can select transactions from the risk ledger to inspect the model's reasoning.

7. Suspicious Transaction Simulation

The dashboard includes a:

Simulate Suspicious Transaction

feature.

This allows a suspicious transaction pattern to be generated on demand.

It is useful for:

Project demonstrations

Viva presentations

Testing the fraud detection pipeline

Demonstrating SHAP explanations

The live demo traffic is intentionally more likely to contain suspicious transactions than the original training distribution so that fraud alerts are visible during a short demonstration.

The underlying training dataset remains highly imbalanced.

8. Project Architecture

                  Synthetic Dataset
                         │
                         ▼
                Data Preprocessing
                         │
                         ▼
              Stratified Train/Test Split
                         │
                         ▼
                       SMOTE
                         │
                         ▼
              ┌──────────┼──────────┐
              │          │          │
              ▼          ▼          ▼
          Logistic    Random      XGBoost
         Regression   Forest
              │          │          │
              └──────────┼──────────┘
                         ▼
                  Model Evaluation
                         │
                    PR-AUC / ROC-AUC
                         │
                         ▼
                   Best Model
                         │
                         ▼
                  SHAP Explainer
                         │
                         ▼
                Saved Model Artifacts
                         │
                         ▼
                   Flask Application
                         │
                         ▼
                 Real-Time Risk Engine
                         │
                         ▼
                  Analyst Dashboard

9. Project Structure

fraud-detection-project/
│
├── data/
│   ├── generate_data.py
│   └── transactions.csv
│
├── src/
│   ├── train_model.py
│   └── app.py
│
├── templates/
│   ├── base.html
│   ├── index.html
│   └── about.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── dashboard.js
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── explainer.pkl
│   └── metadata.json
│
├── requirements.txt
└── README.md

10. Technologies Used

Programming Language

Python

Machine Learning

Scikit-learn

XGBoost

Imbalanced-learn

SHAP

Data Processing

Pandas

NumPy

Joblib

Web Development

Flask

HTML

CSS

JavaScript

Deployment

GitHub

Render

Gunicorn

11. Installation

Step 1 — Clone the Repository

git clone https://github.com/chanchalsaini576/ccfdp.git

Navigate into the project:

cd ccfdp

Step 2 — Create Virtual Environment

Windows

python -m venv venv

Activate it:

venv\Scripts\activate

macOS / Linux

python3 -m venv venv

Activate it:

source venv/bin/activate

12. Install Dependencies

Run:

pip install -r requirements.txt

The project requires packages including:

Flask==3.0.3
scikit-learn==1.4.2
imbalanced-learn==0.12.3
xgboost==2.0.3
shap==0.45.1
joblib==1.4.2
pandas==2.2.2
numpy==1.26.4
gunicorn

13. Generate Dataset

The dataset is already included in:

data/transactions.csv

If you want to regenerate it:

python data/generate_data.py

Expected output is approximately:

Generated 50000 transactions -> data/transactions.csv
Fraud count: 224 (0.448%)

The generation process uses a fixed random seed for reproducibility.

14. Train the Models

The trained model files are already included in the repository.

To retrain the models:

python src/train_model.py

The script will:

Load the dataset

Preprocess the features

Split the dataset

Apply SMOTE to the training set

Train Logistic Regression

Train Random Forest

Train XGBoost

Calculate PR-AUC

Calculate ROC-AUC

Select the best model

Create the SHAP explainer

Save the model artifacts

The resulting files are stored in:

models/

15. Run the Application Locally

Start the Flask application:

python src/app.py

Open:

http://127.0.0.1:5000

The dashboard should start displaying simulated transactions.

16. Research & Methodology Page

The project includes a dedicated research page:

/about

When running locally:

http://127.0.0.1:5000/about

The page contains:

Abstract

Problem Statement

Literature Review

Research Gap

Proposed Methodology

System Architecture

Results

Project Timeline

References

This section is intended to support academic evaluation and project viva presentations.

17. Model Artifacts

The trained model components are stored in:

models/

best_model.pkl

Contains the selected machine learning model.

scaler.pkl

Contains the feature scaling object used during preprocessing.

explainer.pkl

Contains the SHAP explainer used for prediction explanations.

metadata.json

Contains model metadata and evaluation results used by the application.

18. Why the System Is Real-Time

The system separates training from prediction.

Training

Training happens offline:

python src/train_model.py

This is computationally expensive and does not need to happen for every transaction.

Prediction

The Flask application loads the trained model when it starts.

For each incoming transaction:

Transaction
     ↓
Preprocessing
     ↓
Model Prediction
     ↓
Risk Score
     ↓
Classification
     ↓
SHAP Explanation

Only inference is performed during live operation.

This allows the application to simulate real-time fraud monitoring.

19. Why Accuracy Is Not the Main Metric

Fraud detection is a highly imbalanced classification problem.

For example, if almost all transactions are legitimate, a model could achieve very high accuracy simply by predicting:

SAFE

for almost every transaction.

Such a model would still be poor at detecting fraud.

Therefore, FraudLens focuses on:

PR-AUC

ROC-AUC

rather than relying only on accuracy.

20. Why SHAP Is Important

Traditional machine learning systems may only output:

Fraud

FraudLens additionally provides an explanation:

Fraud
+
Why was it classified as fraud?

SHAP helps identify the contribution of individual features to a prediction.

This makes the system more transparent and useful for analysts.

21. Future Scope

The current architecture can be extended in several ways.

Kafka-Based Transaction Streaming

The current transaction simulation can be replaced with a streaming architecture:

Kafka Producer
      ↓
Kafka Consumer
      ↓
Fraud Detection Model
      ↓
Risk Scoring
      ↓
Dashboard

Database Integration

Future versions can store:

Transactions

Fraud alerts

Analyst feedback

Risk scores

Prediction history

using a database.

Model Monitoring

The system can be extended with:

Model drift detection

Performance monitoring

False-positive tracking

Fraud detection rate monitoring

Periodic model retraining

Automated Retraining

Confirmed fraud and analyst feedback can be used to periodically retrain the model.

Docker Deployment

The application can be containerized using Docker for easier deployment across different environments.

22. Troubleshooting

Problem

Solution

ModuleNotFoundError

Activate the virtual environment and run pip install -r requirements.txt.

gunicorn: command not found

Make sure gunicorn exists in requirements.txt and redeploy.

Port 5000 already in use

Stop the process using port 5000 or change the Flask port.

Model loading error

Check that all files inside models/ are present.

Dashboard does not show transactions

Check browser console and Flask logs.

Render deployment fails

Check Render deployment logs for dependency or startup errors.

Python dependency compatibility error

Use the tested Python 3.12 environment.

23. Production Deployment

FraudLens is deployed using:

GitHub
   ↓
Render
   ↓
Gunicorn
   ↓
Flask

Build Command

pip install -r requirements.txt

Start Command

gunicorn src.app:app

Python Version

The deployed service uses Python 3.12.

24. Deployment Link

🌐 Live Application

https://ccfdp-1.onrender.com

The application is publicly accessible and can be used for demonstration purposes.

25. GitHub Repository

💻 Source Code

https://github.com/chanchalsaini576/ccfdp

26. Project Checklist

Synthetic transaction dataset

50,000 transaction records

Severe class imbalance

Human-readable transaction features

Stratified train/test split

Standard scaling

SMOTE

Logistic Regression

Random Forest

XGBoost

PR-AUC evaluation

ROC-AUC evaluation

Best-model selection

SHAP explainability

Saved model artifacts

Flask dashboard

Real-time transaction simulation

Risk scoring

SHAP feature explanations

Research & Methodology page

GitHub repository

Render deployment

Public live demo

27. Conclusion

FraudLens demonstrates an end-to-end approach to explainable credit card fraud detection by combining machine learning, imbalanced-data handling, SHAP explainability, and real-time risk monitoring.

The complete workflow is:

Data Generation
       ↓
Data Preprocessing
       ↓
Train/Test Split
       ↓
SMOTE
       ↓
Machine Learning
       ↓
Model Evaluation
       ↓
Best Model
       ↓
SHAP Explainability
       ↓
Real-Time Risk Scoring
       ↓
Flask Dashboard
       ↓
Cloud Deployment

The system demonstrates how machine learning can be used not only to identify potentially fraudulent transactions but also to provide interpretable explanations for those predictions.

👩‍💻 Project

FraudLens — Explainable AI-Driven Credit Card Fraud Detection System

Live Demo

https://ccfdp-1.onrender.com

GitHub

https://github.com/chanchalsaini576/ccfdp