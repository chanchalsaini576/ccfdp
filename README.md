FraudLens – Credit Card Fraud Detection & Risk Monitoring

FraudLens is a B.Tech project that explores how machine learning can be used to detect suspicious credit card transactions and show the reasons behind a prediction.

The project combines a machine learning pipeline with a Flask dashboard. The dashboard simulates incoming transactions, assigns a fraud-risk score, and shows feature-level explanations using SHAP.

Live Demo

Website: https://ccfdp-1.onrender.com

GitHub: https://github.com/chanchalsaini576/ccfdp

Note: The live application uses simulated transaction data for demonstration. It is not connected to any real bank or payment system.

1. What the project does

The project follows this basic flow:

Transaction Data
      ↓
Preprocessing
      ↓
Train/Test Split
      ↓
SMOTE for Class Imbalance
      ↓
Model Training
      ↓
Model Comparison
      ↓
Best Model
      ↓
SHAP Explanation
      ↓
Flask Dashboard

The main goal was not only to predict fraud, but also to make the prediction easier to understand.

2. Main Features

Fraud detection

The project trains and compares:

Logistic Regression

Random Forest

XGBoost

The best-performing model is saved and used by the Flask application.

Imbalanced data handling

Fraud is a minority class, so the training process uses SMOTE (Synthetic Minority Over-sampling Technique) on the training data.

Explainable predictions

The project uses SHAP to show which transaction features contributed to a prediction.

For example, the dashboard can show that factors such as:

High transaction amount

Large distance from home

Unusual transaction velocity

New merchant activity

contributed to a higher risk score.

Real-time-style dashboard

The Flask application simulates transactions arriving continuously and displays:

Transaction details

Risk score

Fraud alert status

Feature contributions

Recent transaction activity

3. Dataset

The project uses a synthetic dataset created specifically for this project.

The dataset contains around 50,000 transactions with a very small percentage of fraudulent records.

The generator is:

data/generate_data.py

The generated file is:

data/transactions.csv

The features are designed to be understandable instead of using anonymized columns such as V1, V2, etc.

Some examples include:

amount

hour_of_day

day_of_week

distance_from_home_km

distance_from_last_txn_km

txn_per_hour

velocity_last_hour

merchant_category

is_online

is_foreign_country

card_present

avg_amount_30d

account_age_days

is_new_merchant

4. Machine Learning Approach

The training code is in:

src/train_model.py

Step 1: Prepare the data

The generated transaction data is loaded and prepared for model training.

Step 2: Split the data

A stratified train/test split is used so that the class distribution is preserved as much as possible.

Step 3: Scale the features

Standard scaling is applied to the numeric model inputs.

Step 4: Handle class imbalance

SMOTE is applied to the training data.

The test set is kept separate so that evaluation is not performed on SMOTE-generated test samples.

Step 5: Train multiple models

The project trains:

Logistic Regression
Random Forest
XGBoost

Step 6: Compare the models

The models are compared using:

PR-AUC

ROC-AUC

Step 7: Save the selected model

The trained files are stored in:

models/

5. Why PR-AUC is used

Fraud detection is an imbalanced classification problem.

For that reason, accuracy alone can be misleading. A model could get high accuracy by predicting most transactions as legitimate.

PR-AUC is useful because it focuses on precision and recall for the positive/fraud class.

ROC-AUC is also calculated to compare the models' overall ability to separate the two classes.

6. Explainable AI with SHAP

After selecting the model, the application uses SHAP to explain individual predictions.

The dashboard shows a small set of the most important feature contributions for each transaction.

The idea is simple:

Feature contribution
        ↓
How much did this feature
affect this prediction?

This is useful for understanding why a transaction was flagged instead of only seeing a final fraud score.

7. Flask Dashboard

The web application is implemented in:

src/app.py

The frontend files are:

templates/
static/

The dashboard includes:

Live transaction feed

Risk score

Fraud alert indicator

SHAP explanation

Analyst feedback

Suspicious transaction simulation

The application loads the already-trained model artifacts when it starts.

Training is therefore done offline, while prediction happens during the live dashboard session.

8. Project Structure

ccfdp/
│
├── data/
│   ├── generate_data.py
│   └── transactions.csv
│
├── src/
│   ├── app.py
│   └── train_model.py
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── explainer.pkl
│   └── metadata.json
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
├── requirements.txt
└── README.md

9. How to run it locally

1. Clone the repository

git clone https://github.com/chanchalsaini576/ccfdp.git
cd ccfdp

2. Create a virtual environment

Windows

python -m venv venv
venv\Scripts\activate

macOS / Linux

python3 -m venv venv
source venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

4. Generate the dataset

The dataset is already included, but it can be regenerated with:

python data/generate_data.py

5. Train the models

python src/train_model.py

6. Start the application

python src/app.py

Open:

http://127.0.0.1:5000

10. Deployment

The project is deployed as a Flask web service on Render.

Build command

pip install -r requirements.txt

Start command

gunicorn src.app:app

The deployed application uses Python 3.12 because that is the tested environment for the pinned machine-learning dependencies.

11. Research / Methodology Page

The project also contains a separate research and methodology page available at:

/about

It is intended for the academic side of the project and covers topics such as:

Problem statement

Literature review

Research gap

Methodology

Architecture

Results

Timeline

References

12. Model Files

The models/ directory contains the files required by the Flask application.

best_model.pkl

Selected trained model.

scaler.pkl

Scaler used during preprocessing.

explainer.pkl

SHAP explainer used by the dashboard.

metadata.json

Stores model-related metadata and evaluation results.

13. Important Notes

This is a student project / academic demonstration.

The transaction data is synthetic.

The live dashboard does not process real banking transactions.

The model is intended for experimentation and demonstration, not for production banking decisions.

The live demo may generate suspicious transactions more frequently than the underlying training distribution so that alerts are visible during a short presentation.

14. Future Improvements

Possible next steps for Project-II include:

Kafka-based transaction streaming

Database integration

Model monitoring

Fraud feedback storage

Automated retraining

Docker deployment

Better alert management

User authentication

Model drift detection

Testing with real-world datasets where permitted

15. What I Learned from This Project

This project helped me work with several parts of an end-to-end machine learning application instead of only training a model.

Key areas included:

Data generation and preprocessing

Imbalanced classification

SMOTE

Model comparison

XGBoost

SHAP explainability

Flask

REST APIs

HTML/CSS/JavaScript integration

Git and GitHub

Cloud deployment using Render

16. Project Status

Current status:

Dataset generation

Preprocessing

SMOTE

Logistic Regression

Random Forest

XGBoost

Model evaluation

SHAP explanations

Flask dashboard

GitHub repository

Render deployment

Public live demo

17. Links

Live Demo

https://ccfdp-1.onrender.com

GitHub Repository

https://github.com/chanchalsaini576/ccfdp

18. Project Title

FraudLens – Credit Card Fraud Detection & Risk Monitoring

This project was developed as an academic machine learning and web application project focused on understanding fraud detection, explainable AI, and real-time risk monitoring.