# Loan Outcome Prediction Modeling

Predicting loan defaults on the LendingClub dataset (2.6M+ records) with Logistic Regression, Random Forest, and XGBoost. The final XGBoost model, trained on the full dataset and tuned with a halving search, reaches a ROC-AUC of **0.7171**.

## Overview

The project began on a MacBook Air (M2) with the data stored in a PostgreSQL database, which allowed SQL practice and left room for future deployment as a served system. Early models trained on smaller chunks of the data reached a ROC-AUC of 0.6749. After migrating to [Google Colab](https://drive.google.com/drive/u/1/folders/1mmzyHiMPlDfJ8tvbIFGacx4qsT-y56Ov) and adding a chunking script to load the data, the XGBoost model trained on the full dataset reached **0.7164**. Hyperparameter tuning with scikit-learn's halving search raised this to **0.7171** (+0.0007).

The script that loads the CSV into PostgreSQL and the chunking script used for full-data training were written with Claude Sonnet.

- **Data source:** [LendingClub loan dataset](https://drive.google.com/drive/folders/1kOmr4qrjDjrZ1QNYQVrTvm3thhNP6a7H?usp=sharing), 2.6M+ historical loan records
- **Code:** [Colab project folder](https://drive.google.com/drive/u/1/folders/1vwEo0yuNv4qWw0x6ePbr3YXOUlOzssPj)
- Data was ingested through a chunked Python ETL script (written with Claude Sonnet) into PostgreSQL, so the full dataset could be loaded and queried without hitting memory limits
- Exploratory analysis and cleaning were done by querying the database directly through SQLAlchemy

## Tech Stack

- **Database:** PostgreSQL
- **ETL / Data Access:** Python, SQLAlchemy
- **Data Processing:** Pandas
- **Modeling:** Scikit-Learn, XGBoost
- **Environment:** Google Colab

## Project Timeline

**1. Database & ETL**
Built a PostgreSQL database and a chunked Python ETL pipeline to ingest, clean, and load 2.6M+ loan records without exceeding memory limits. The CSV-to-PostgreSQL loading script was written with Claude Sonnet.

**2. EDA & Data Cleaning**
Queried the database through SQLAlchemy to explore loan characteristics, find data quality issues, and guide cleaning and feature engineering.

**3. Feature Engineering**
Engineered credit-risk features in Pandas that capture borrower leverage and repayment burden:
- Installment-to-income ratio
- Revolving-balance-to-income ratio
- Loan-to-income ratio

**4. Feature Selection & Preprocessing**
Selected features and built Scikit-Learn pipelines with `ColumnTransformer` to automate scaling, and one-hot encoding.

**5. Modeling (local, sample-based)**
Trained and evaluated three models on smaller chunks of the data to predict loan default:
- Logistic Regression
- Random Forest
- XGBoost (Scikit-Learn wrapper)

Class imbalance was handled with class weighting (`class_weight` for Logistic Regression and Random Forest, `scale_pos_weight` for XGBoost). The final pipeline was exported with Joblib.

**6. Migration to Google Colab**
Moved the project to Google Colab to train on the full dataset, using a chunking script written with Claude Sonnet to load the data. Reran the workflow end to end on the full data without feature engineering. The full-data XGBoost model reached a ROC-AUC of 0.7164.

[Link to Google Colab project folder](https://drive.google.com/drive/u/1/folders/1mmzyHiMPlDfJ8tvbIFGacx4qsT-y56Ov)

**7. Hyperparameter Tuning**
Tuned XGBoost with scikit-learn's halving search, using cross-validation on the training data only so the test set stayed untouched. The tuned model improved ROC-AUC from 0.7164 to 0.7171, a small gain that suggests the baseline settings were already close to optimal for these features.

## Results

Model performance was evaluated with ROC-AUC on a held-out test set.

| Model | Training data | ROC-AUC |
|---|---|---|
| **XGBoost (tuned)** | Full dataset | **0.7171** |
| XGBoost (baseline) | Full dataset | 0.7164 |
| Random Forest | Full dataset | 0.7109 |
| Logistic Regression | Full dataset | 0.7048 |
| XGBoost | Sample | 0.6749 |
| Random Forest | Sample | 0.6693 |
| Logistic Regression | Sample | 0.6585 |

Training on the full dataset gave the largest improvement (+0.04 AUC). Tuning added a smaller gain. The sample-based rows are not directly comparable to the full-data rows.

## Future Work

- **Deeper XGBoost tuning:** try a lower learning rate with early stopping to choose the number of trees
- **Decision threshold:** tune the classification threshold on validation data to reduce missed defaults (false negatives)
- **Feature Selection:** include a more quantitative approach to the selection of features
- **Feature engineering:** add further credit-history and utilization features from the whole dataset
- **Deployment:** containerize the final pipeline and serve it as an API

## Author

**Joshua Xu**
B.S./M.S. Statistical Computing, UC Riverside (4+1 program)
[LinkedIn](https://linkedin.com/in/joshuamxu) · joshuamxu@gmail.com
