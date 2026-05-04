# 🏥 Healthcare Cost Prediction (Top 10 Finish) - Softec 2k26 ML Hackathon

🏆 **Achievement:** Placed **9th out of 46 teams** on the Public Leaderboard.

## 📌 Project Overview
This repository contains our team's final predictive pipeline for the **Softec 2k26 Machine Learning Competition**. The objective was to identify high-risk healthcare members who are likely to incur over $30,000 in medical costs in the subsequent year. We utilized a comprehensive dataset of historical claims, ICD (diagnoses), and CPT (procedures) codes.

This was a 24-hour hackathon environment. Because high-cost patients represent a very small minority of the dataset (~11%), our solution heavily focuses on handling **severe class imbalance** and optimizing the **F1-Score** through explainable, human-driven logic.

## 🧠 Core Methodology & Human-Logic Engineering
To avoid the pitfalls of "black-box" AutoML and overfitting, we built a transparent and highly explainable pipeline:

1. **Robust Data Architecture:** - Cleaned and merged demographic, diagnosis, and procedure logs into a structured master table (`final_master_train.csv` / `final_master_test.csv`).
2. **Strict Leakage Prevention:** - Dropped future-looking variables (like `NEXT_YEAR_COST` and timestamp metadata) to ensure the model learned authentic behavioral patterns.
3. **Clinical Feature Engineering:** - Created intuitive, mathematical ratios based on real-world healthcare logic:
     - `ER_to_Total_Visits`: Flags patients relying heavily on emergency care instead of managed primary care.
     - `Cost_per_Inpatient`: Measures the severity and expense of a patient's hospital stays.
     - `Chronic_Burden`: An aggregated risk score of long-term conditions (Diabetes, Heart Failure, Asthma).

## ⚙️ The Modeling Pipeline
Our modeling strategy evolved from a simple baseline to a finely-tuned ensemble:

* **The Baseline (Logistic Regression):** Implemented with balanced class weights to establish our initial False Positive vs. False Negative trade-offs. 
* **The Final Model (XGBoost):** Utilized a tree-based XGBoost classifier with `scale_pos_weight` to naturally handle unscaled features and the heavy class imbalance.
* **Probability Threshold Tuning:** Standard classifiers default to a 0.5 probability cutoff. Because our positive class was rare, we manually tuned our decision threshold down to **0.3**. This allowed us to safely capture a significantly higher percentage of at-risk patients, drastically improving our primary metric (F1-score).

## 📂 Repository Contents
* `nano-gen.ipynb`: The final, complete Jupyter Notebook containing the end-to-end pipeline (ETL, Feature Engineering, XGBoost Training, and Submission Generation).
* *(Add any data or presentation files here if you plan to upload them)*

## 🛠️ Tech Stack
* **Language:** Python 3.12
* **Data Processing & EDA:** Pandas, NumPy, Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn (Logistic Regression, Stratified Splits), XGBoost
* **Evaluation Metrics:** F1-Score, Confusion Matrices
