FraudLens – Credit Card Fraud Detection & Risk Monitoring

FraudLens is a B.Tech project and also a ncc project that explores how machine learning can be used to detect suspicious credit card transactions and explain the factors behind a prediction.

The project combines a machine learning pipeline with a Flask-based dashboard. The dashboard simulates incoming transactions, calculates a fraud-risk score, and provides feature-level explanations using SHAP.

Note: The live application uses synthetic/simulated transaction data for demonstration. It is not connected to any real bank or payment system.

Live Demo

🌐 Website: https://ccfdp-1.onrender.com

💻 GitHub: https://github.com/chanchalsaini576/ccfdp

Screenshots

Analyst Console

The main dashboard shows simulated incoming transactions, fraud-risk scores, alert status, and the active model.



SHAP Explanation

The dashboard provides feature-level SHAP explanations to show which factors influenced the fraud-risk prediction.



Research & Methodology

The project also includes a research and methodology page covering the problem statement, methodology, architecture, results, timeline, and references.



1. What the Project Does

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

The main goal is not only to classify a transaction as potentially fraudulent, but also to make the prediction easier to understand.

2. Main Features

Fraud Detection

The project trains and compares:

Logistic Regression

Random Forest

XGBoost

The best-performing model is saved and used by the Flask application.

Imbalanced Data Handling

Fraud is a minority class, so the training process uses SMOTE (Synthetic Minority Over-sampling Technique) on the training data.

SMOTE is applied after the train/test split so that the test set remains separate from the oversampling process.

Explainable Predictions

The project uses SHAP to show which transaction features contributed to a prediction.

Examples of features that can influence the risk score include:

Transaction amount

Distance from home

Transaction velocity

Merchant category

New merchant activity

Online/foreign transaction indicators

The exact contribution depends on the trained model and the individual transaction.

Real-Time-Style Dashboard

The Flask application simulates transactions arriving continuously and displays:

Transaction details

Risk score

Fraud alert status

Feature contributions

Recent transaction activity

Analyst feedback

Suspicious transaction simulation



3. Dataset

The project uses a synthetic dataset created specifically for the project.

The dataset contains approximately 50,000 transactions with a very small percentage of fraudulent records.

The generator is:

data/generate_data.py

The generated dataset is:

data/transactions.csv

The features are designed to be understandable rather than anonymized columns such as V1, V2, etc.

Examples include:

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

The training code is located in:

src/train_model.py

Step 1: Prepare the Data

The generated transaction data is loaded and prepared for model training.

Step 2: Split the Data

A stratified train/test split is used so that the class distribution is preserved as much as possible between the two sets.

Step 3: Scale the Features

Feature scaling is applied before model training.

Step 4: Handle Class Imbalance

SMOTE is applied to the training data.

The test set is kept separate so that evaluation is not performed on SMOTE-generated test samples.

Step 5: Train Multiple Models

The project trains:

Logistic Regression
Random Forest
XGBoost

Step 6: Compare the Models

The models are compared using:

PR-AUC
ROC-AUC

Step 7: Save the Selected Model

The trained artifacts are stored in:

models/

For the currently deployed version, the dashboard reports Random Forest as the active model.



5. Model Evaluation

Fraud detection is an imbalanced classification problem, so accuracy alone can be misleading.

A model can get high accuracy by predicting most transactions as legitimate while still missing fraudulent transactions.

For this reason, FraudLens evaluates models using:

PR-AUC

Precision-Recall Area Under the Curve is useful for evaluating the minority/fraud class, especially in imbalanced classification problems.

ROC-AUC

ROC-AUC measures how well the model separates fraudulent and legitimate transactions across different thresholds.

Important Note About the Results

The very high evaluation scores shown in the current project are based on the synthetic dataset used for this academic demonstration.

The synthetic data contains intentionally learnable fraud patterns so that the project can clearly demonstrate model training, fraud detection, and explainability.

These results should not be interpreted as expected performance on real-world banking data.



6. Explainable AI with SHAP

After model selection, the application uses SHAP to explain individual predictions.

The dashboard displays the most important feature contributions for a transaction.

The idea is:

Feature contribution
        ↓
How much did this feature
affect this prediction?

This makes the prediction easier to understand instead of showing only a final fraud score.

For example, a transaction with unusual distance, a high amount, and unusual transaction velocity may receive stronger fraud-related contributions depending on the trained model.



7. Flask Dashboard

The web application is implemented in:

src/app.py

The frontend is located in:

templates/
static/

The dashboard includes:

Live transaction feed

Risk score

Fraud alert indicator

SHAP explanation

Analyst feedback

Suspicious transaction simulation

Recent transaction statistics

The application loads the trained model artifacts when it starts.

Training is performed offline, while prediction/inference happens during the live dashboard session.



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
├── screenshots/
│   ├── dashboard.png
│   ├── shap-explanation.png
│   └── methodology.png
│
├── requirements.txt
└── README.md

9. How to Run the Project Locally

1. Clone the Repository

git clone https://github.com/chanchalsaini576/ccfdp.git
cd ccfdp

2. Create a Virtual Environment

Windows

python -m venv venv
venv\Scripts\activate

macOS / Linux

python3 -m venv venv
source venv/bin/activate

3. Install Dependencies

pip install -r requirements.txt

4. Generate the Dataset

The dataset is already included, but it can be regenerated using:

python data/generate_data.py

5. Train the Models

python src/train_model.py

6. Start the Application

python src/app.py

Open:

http://127.0.0.1:5000

10. Deployment

The project is deployed as a Flask web service on Render.

Build Command

pip install -r requirements.txt

Start Command

gunicorn src.app:app

Python Version

The deployed application uses Python 3.12, which is the tested environment for the pinned machine-learning dependencies.

11. Research / Methodology Page

The project contains a separate research and methodology page available at:

/about

When running locally:

http://127.0.0.1:5000/about

The page covers:

Problem statement

Literature review

Research gap

Proposed methodology

Architecture

Results

Project timeline

References

This section is intended for the academic and viva side of the project.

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

13. How the Real-Time-Style Detection Works

The system separates training from prediction.

Offline Training

Training happens using:

python src/train_model.py

This creates the trained model artifacts.

Live Inference

When the Flask application starts, it loads the trained model and supporting files.



A simulated transaction then follows:



Incoming Simulated Transaction
            ↓
      Feature Processing
            ↓
      Trained ML Model
            ↓
         Risk Score
            ↓
     Fraud / Safe Status
            ↓
      SHAP Explanation
            ↓
         Dashboard

The dashboard therefore demonstrates a real-time-style inference workflow without retraining the model for every transaction.

14. Why the Project Uses Synthetic Data

The project uses synthetic transaction data instead of real banking transactions.

This makes it possible to:

Demonstrate the complete machine learning pipeline

Avoid exposing sensitive financial information

Control the fraud patterns used for the academic demonstration

Reproduce the same setup during development and testing

Because the data is synthetic, the model's evaluation results should not be treated as direct evidence of performance on production banking data.


15. Important Notes

This is a student/B.Tech academic project.

The dataset is synthetic.

The live dashboard does not process real banking transactions.

The project is intended for learning, experimentation, and demonstration.

The live demo may generate suspicious transactions more frequently than the training distribution so that alerts are visible during a short presentation.

The current deployment is a demonstration environment, not a production banking system.

16. Future Improvements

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

More advanced fraud detection features

Persistent transaction and feedback storage

17. What I Learned from This Project

This project helped me work with several parts of an end-to-end machine learning application instead of only training a model.

The main areas I worked with include:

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

18. Project Status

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

Analyst feedback

Suspicious transaction simulation

GitHub repository

Render deployment

Public live demo

Research & Methodology page

19. Troubleshooting

Problem

Solution

ModuleNotFoundError

Activate the virtual environment and run pip install -r requirements.txt.

gunicorn: command not found

Make sure gunicorn is present in requirements.txt and redeploy.

Port 5000 already in use

Stop the process using port 5000 or change the Flask port.

Model loading error

Check that all files inside models/ are present.

Dashboard does not show transactions

Check the browser console and Flask/Render logs.

Render deployment fails

Check the deployment logs for Python or dependency errors.

Python dependency compatibility error

Use the tested Python 3.12 environment.

20. Links

Live Demo

https://ccfdp-1.onrender.com

GitHub Repository

https://github.com/chanchalsaini576/ccfdp

21. Project Title

FraudLens – Credit Card Fraud Detection & Risk Monitoring

This project was developed as an academic machine learning and web application project focused on understanding fraud detection, explainable AI, and real-time-style risk monitoring.
