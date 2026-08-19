# 🚀 SmartStartup — Startup Success Prediction System

SmartStartup is a machine learning-based web application that predicts the probability of startup success using key business and founder-related parameters.

The application provides predictions using multiple machine learning classification algorithms and presents the results through an interactive Streamlit dashboard.

## 📌 Project Overview

Startup success depends on several factors such as funding, founder experience, team size, market conditions, innovation, competition, and revenue growth.

SmartStartup uses these parameters to estimate the likelihood of startup success and allows users to compare predictions from multiple machine learning models.

## ✨ Features

* 🔐 User Login & Signup
* 🤖 Startup Success Prediction
* 📊 Multiple Machine Learning Models
* 📈 Model Accuracy Comparison
* 🎯 Success Probability Gauge
* 🔍 Similar Startup Analysis using KNN
* 📄 PDF Prediction Report
* 💾 Prediction History
* 📊 Interactive Streamlit Dashboard

## 🧠 Machine Learning Models

The project implements four classification algorithms:

* Logistic Regression
* K-Nearest Neighbors (KNN)
* Random Forest Classifier
* Support Vector Machine (SVM)

## 📊 Model Performance

| Model               | Training Accuracy | Testing Accuracy |
| ------------------- | ----------------: | ---------------: |
| Logistic Regression |            64.81% |           64.25% |
| KNN                 |            73.94% |           57.00% |
| Random Forest       |           100.00% |           64.00% |
| SVM                 |            70.69% |           64.50% |

> Model performance depends on the dataset, preprocessing, train-test split, and model configuration.

## 📥 Input Features

The application uses the following startup parameters:

* Founder Experience
* Team Size
* Funding Amount
* Market Size
* Innovation Score
* Marketing Budget
* Competition Level
* Industry Type
* Founder Education
* Product Stage
* Revenue Growth

## 🛠️ Tech Stack

### Programming Language

* Python

### Machine Learning

* Scikit-learn
* Logistic Regression
* KNN
* Random Forest
* SVM

### Data Processing

* Pandas
* NumPy

### Visualization

* Plotly

### Web Application

* Streamlit

### Report Generation

* ReportLab

### Model Storage

* Pickle
* JSON

## 📁 Project Structure

```text
SmartStartup/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── Auth/
│   └── auth.py
│
├── Data/
│   └── startup_dataset.csv
│
├── Dataset/
│   └── Preprocessing.py
│
├── Models/
│   ├── Logistic_model.py
│   ├── Knn_model.py
│   ├── RandomForestClassifier.py
│   ├── SVM_model.py
│   ├── logistic_model.pkl
│   ├── knn_model.pkl
│   ├── random_forest_classifier.pkl
│   └── svm_model.pkl
│
└── Tabs/
    ├── Prediction_tab.py
    ├── Analytics_tab.py
    └── Downloads_tab.py
```

## 📊 Application Workflow

```text
User
  ↓
Login / Signup
  ↓
Enter Startup Parameters
  ↓
Preprocessed Input
  ↓
Multiple ML Models
  ↓
Success Probability
  ↓
Prediction Dashboard
  ├── Model Comparison
  ├── Success Gauge
  ├── Feature Importance
  ├── Similar Startups
  └── PDF Report
```

## 🎯 Objective

The objective of SmartStartup is to demonstrate how machine learning can be applied to startup-related data to generate predictive insights through an interactive web application.

## 👨‍💻 Author

**Prem Barot**
