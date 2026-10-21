# Loan Outcome Predictor

Predicting loan default risk on the LendingClub dataset (2.6M+ records) using a full SQL-based ETL pipeline, engineered credit risk features, and a comparison of Logistic Regression, Random Forest, and XGBoost models.

## Overview

This project builds an end-to-end pipeline for predicting loan default outcomes, from raw data ingestion through model evaluation. The goal is to model credit risk at scale using a production-style workflow: a relational database backend, reproducible feature engineering, and Scikit-Learn pipelines for preprocessing and modeling.

## Data

- **Source:** [LendingClub loan dataset](https://drive.google.com/drive/folders/1kOmr4qrjDjrZ1QNYQVrTvm3thhNP6a7H?usp=sharing) — 2.6M+ historical loan records
- Data was ingested via a chunked Python ETL script into a PostgreSQL database, allowing the full dataset to be loaded and queried without memory constraints
- Exploratory data analysis and cleaning were performed by querying the database directly via SQLAlchemy

## Tech Stack

- **Database:** PostgreSQL
- **ETL / Data Access:** Python, SQLAlchemy
- **Data Processing:** Pandas
- **Modeling:** Scikit-Learn, XGBoost

## Pipeline

**1. Database & ETL**
Built a scalable PostgreSQL database and a chunked Python ETL pipeline to ingest, clean, and load 2.6M+ LendingClub loan records without exceeding memory limits.

**2. EDA & Data Cleaning**
Queried the database via SQLAlchemy to explore loan characteristics, identify data quality issues, and inform cleaning and feature engineering decisions.

**3. Feature Engineering**
Engineered predictive credit risk metrics in Pandas to capture borrower leverage and repayment burden, including:
- Installment-to-income ratio
- Revolving-balance-to-income ratio
- Loan-to-income ratio

**4. Feature Selection & Preprocessing**
Conducted feature selection and built Scikit-Learn pipelines using `ColumnTransformer` to automate imputation, scaling, and one-hot encoding.

**5. Modeling**
Implemented and evaluated three models to predict loan default:
- Logistic Regression
- Random Forest
- XGBoost (via Scikit-Learn wrapper)

Class imbalance was addressed using weighted loss functions, and the final pipeline was exported via Joblib.

## Results

Model performance was evaluated using ROC-AUC:

| Model                 | ROC-AUC Score |
|-----------------------|---------------|
| [XGB trained on Colab](https://colab.research.google.com/drive/1RUBK-dV4890ye8sueWdcj5UBjl0-7iDo) | 0.7164 |
| XGBoost               | 0.6749        |
| Random Forest         | 0.6693        |
| Logistic Regression   | 0.6585        |

## Future Work

- **Model optimization:** Hyperparameter tuning across all three models to improve predictive performance
- **Scaling up:** Retraining on larger chunks (or the full 2.6M+ dataset) using a dedicated GPU on a local gaming PC, with the goal of improving accuracy beyond current sample-based results
- **Deployment:** Containerizing the final pipeline and deploying it as a served model

## Author

**Joshua Xu**
B.S./M.S. Statistical Computing, UC Riverside (4+1 program)
[LinkedIn](https://linkedin.com/in/joshuamxu) · joshuamxu@gmail.com
