# Tata Play Subscriber Retention & Support Copilot

## Overview

This project develops a data-driven subscriber retention and customer support system for Tata Play using Python, SQL, Machine Learning, Retrieval-Augmented Generation (RAG), and an offline mock LLM.

It uses synthetic subscriber, recharge, and support ticket data to predict churn, identify customer segments, estimate spending, classify support tickets, retrieve policy information, and generate retention recommendations.

The project was developed using Python 3.12.10 and SQLite.

## Reproduce

Run these commands in PowerShell from the project root:

1. `python -m venv venv`
2. `.\venv\Scripts\Activate.ps1`
3. `python -m pip install --upgrade pip`
4. `pip install -r requirements.txt`
5. `python generate_data.py`
6. `python clean_data.py`
7. `python audit_summary.py`
8. `python create_database.py`
9. `python sql/run_sql_checks.py`
10. `python prepare_data.py`
11. `python churn_model.py`
12. `python tune_models.py`
13. `python threshold_tuning.py`
14. `python evaluate_test.py`
15. `python save_final_model.py`
16. `python customer_segmentation.py`
17. `python spend_model.py`
18. `python revenue_at_risk.py`
19. `python ticket_classifier.py`
20. `python ticket_extractor.py`
21. `python rag_policy.py`
22. `python rag_answer_eval.py`
23. `python copilot.py`

The workflow generates synthetic data, cleans datasets, builds the SQLite database, trains and evaluates machine learning models, performs ticket processing and policy retrieval, and generates retention briefs.

The supplied `generate_data.py` and `mock_llm.py` files are used without modification.

## Part A - Data Generation, Cleaning and SQL

### 1. Data Generation

Generated synthetic datasets:

- Subscribers: 2,415 raw rows
- Recharges: 13,055 raw rows
- Support tickets: 150 rows
- Policy files: 5

### 2. Data Cleaning

**Subscribers**

- Removed 15 duplicate rows.
- Final cleaned subscribers: 2,400.
- Standardized city names and auto-renew values.
- Identified missing and invalid age values.
- Standardized payment mode and other data fields.
- Final churned subscribers: 514 (21.42%).

**Recharges**

- Removed 60 duplicate recharge records.
- Removed 10 records associated with unknown subscriber IDs.
- Final cleaned recharge records: 12,985.
- Rebuilt malformed recharge amounts using subscriber monthly recharge values.
- Standardized recharge status and date fields.

Final recharge status counts:

| Status | Records |
|---|---:|
| Success | 11,442 |
| Failed | 1,422 |
| Pending | 121 |

Total successful recharge amount: ₹6,457,573.

Missing values were retained where appropriate rather than artificially filled during Part A cleaning. Imputation was performed later within the machine learning preprocessing pipeline where required.

### 3. SQLite Database

Created `data/tataplay.db` with three required tables:

- `subscribers`: 2,400 rows
- `recharges`: 12,985 rows
- `plans`: 6 rows

### 4. SQL Analysis

Implemented and validated four SQL queries:

1. Revenue by plan using JOIN and aggregation.
2. Subscribers who never successfully recharged using LEFT JOIN.
3. City-wise subscriber ranking using RANK, DENSE_RANK and ROW_NUMBER.
4. Running recharge total for subscriber TP00010 using a window function.

Important findings:

- Revenue by plan was calculated using successful recharge records.
- 76 subscribers had no successful recharge records.
- Window functions were used to compare subscriber revenue rankings within cities.
- Subscriber TP00010 had five successful recharge records, with a final running total of ₹2,490.

All four query results were saved in `outputs/sql_query_results.txt`.

## Part B - Subscriber Churn Prediction

### 1. Objective

The objective is to predict which Tata Play subscribers are likely to churn using machine learning models.

### 2. Feature Engineering

Created three recharge-related features:

- `n_success_6m`
- `n_failed_6m`
- `recency_days`

Selected 12 numerical features and 4 categorical features.

Features were calculated using recharge information available up to 2026-03-31.

The columns `closure_request_logged` and `next_cycle_recharge_inr` were excluded from the final churn model because they contain future information.

### 3. Data Splitting

The dataset was divided using stratified splitting:

- Training: 1,440 rows (308 churners)
- Validation: 480 rows (103 churners)
- Testing: 480 rows (103 churners)

Random state: 42.

The test set was held out before model comparison and threshold selection.

### 4. Data Preprocessing

- Missing numerical values were filled using median.
- Missing categorical values were filled using most frequent values.
- Numerical features were standardized using StandardScaler.
- Categorical features were encoded using OneHotEncoder.
- Preprocessing was fitted only on training data.
- Total processed features: 31.
- Median age learned from training data: 38.0.
- Training mean tenure: 22.65.

### 5. Model Training

The following models were evaluated:

- Majority Class Baseline
- Logistic Regression
- Decision Tree
- Random Forest

Validation results:

- Logistic Regression F1 Score: approximately 0.557
- Decision Tree F1 Score: approximately 0.451
- Random Forest F1 Score: approximately 0.518

### 6. Hyperparameter Tuning

Used 5-fold Stratified Cross-Validation with F1 scoring.

Best Random Forest parameters:

- `max_depth`: 8
- `max_features`: 5
- `n_estimators`: 100

Best Random Forest CV F1 Score: approximately 0.435.

### 7. Threshold Tuning

Thresholds from 0.10 to 0.90 were evaluated using validation data.

Business costs:

- False Negative: ₹1,200
- False Positive: ₹300

Selected thresholds:

- Logistic Regression: 0.20
- Random Forest: 0.30

Validation costs:

- Logistic Regression: ₹56,700
- Random Forest: ₹51,600

Random Forest was selected because it achieved the lower validation cost.

### 8. Data Leakage Prevention

The columns `closure_request_logged` and `next_cycle_recharge_inr` were excluded from the final prediction model because they contain future information.

Leakage experiment:

- Without leakage: Accuracy approximately 0.833, F1 approximately 0.545.
- With leakage: Accuracy approximately 0.983, F1 approximately 0.961.

The model without leakage is more suitable for real-world prediction.

### 9. Final Test Evaluation

Random Forest at threshold 0.30:

- True Negatives: 313
- False Positives: 64
- False Negatives: 29
- True Positives: 74
- Accuracy: 0.806
- Precision: 0.536
- Recall: 0.718
- F1 Score: 0.614
- Total Cost: ₹54,000

The final model was selected using validation performance before test evaluation.

### 10. Feature Importance

Top five Random Forest features:

1. `support_calls_90d`
2. `recency_days`
3. `tenure_months`
4. `n_success_6m`
5. `hours_watched_per_week`

### 11. Final Model

The selected Random Forest pipeline was saved at:

`outputs/churn_model.joblib`

The saved model was reloaded and verified. Predictions were identical after reloading.

### 12. Test Data Protection

- Training data was used to fit preprocessing and train models.
- Validation data was used for model comparison and threshold selection.
- Test data was reserved for final evaluation after model selection.
- Test data was not used for preprocessing fitting, hyperparameter tuning, or threshold selection.

### 13. Output Files

- `outputs/churn_model.joblib`
- `outputs/test_scores.csv`
- `outputs/feature_importance.csv`
- `outputs/logistic_coefficients.csv`
- `outputs/best_thresholds.csv`

## Part C - Segments, Spend Model and Revenue at Risk

### 1. Customer Segmentation using K-Means

- Applied K-Means clustering with K values from 2 to 8.
- Used tenure, weekly viewing hours and monthly recharge.
- Selected K = 3 based on elbow method, silhouette score and business interpretation.

Identified three customer segments:

- Premium: 651 customers, 11.06% churn rate.
- Regular: 717 customers, 16.04% churn rate.
- At-Risk: 1,032 customers, 31.69% churn rate.

Saved customer assignments in `outputs/segments.csv`.

### 2. New Subscriber Assignment

- Assigned a new subscriber using the fitted StandardScaler and K-Means model.
- Input: 4 months tenure, 15 weekly viewing hours and ₹520 monthly recharge.
- Predicted segment: At-Risk.

### 3. Collinearity Analysis

Analyzed correlations among viewing-related features.

Identified highly correlated feature pairs with absolute correlation greater than 0.9, including:

- Weekly viewing hours and HD viewing hours.
- Weekly viewing hours and sports viewing hours.
- Weekly viewing hours and channels watched.
- HD viewing hours and sports viewing hours.
- HD viewing hours and channels watched.

The results were used to understand multicollinearity before spend prediction.

### 4. Next-Cycle Recharge Prediction

- Used only non-churned subscribers.
- Target: `next_cycle_recharge_inr`.
- Compared Linear Regression, Ridge and Lasso.
- Best Ridge alpha: 0.01.
- Best Lasso alpha: 0.10.
- Test R²: approximately 0.993.
- Best test RMSE: 24.649 using Lasso.
- Lasso reduced three coefficients to zero: `tenure_months`, `hours_watched_per_week`, and `channels_watched`.

### 5. Coefficient Stability

Compared Linear Regression and Ridge using five random 80% training samples.

- Linear Regression coefficient standard deviation: 1.9451.
- Ridge coefficient standard deviation: 0.8955.

Ridge produced more stable coefficients.

### 6. Revenue at Risk

- Predicted next-cycle recharge for test subscribers using the Ridge model.
- Combined predicted recharge with churn probability.
- Selected the top 15 subscribers based on revenue at risk.
- Total revenue at risk: ₹8,946.22.
- Actual churners in the top 15: 15.
- Saved results in `outputs/retention_priority.csv`.

Note: The retention priority list uses test subscribers whose churn outcomes are already known. It demonstrates the prioritization method and is illustrative, not a forward-looking evaluation.

## Part D - LLM and Retention Copilot

### Task 1 - Reliable LLM Client

Created `llm_client.py` with a `call_llm()` function.

- Used the offline `mock_llm.post()` API by default.
- Added Authorization Bearer and Content-Type headers.
- Configured model as `openai/gpt-4o-mini`.
- Implemented retry handling for HTTP 429 errors.
- Maximum retries: 3.
- Base delay: 0.05 seconds, with exponential backoff.
- Added error handling for HTTP 400, 401 and 404.
- Added a warning when `finish_reason` is `length`.

Test results included successful normal requests, HTTP 401 for missing authorization, HTTP 404 for an incorrect URL, and handling of truncated responses.

### Task 2 - Ticket Classification

Evaluated ticket classification using different prompting approaches.

Results:

- Weak prompting: 0 valid classifications.
- Zero-shot prompting: 123 out of 146 valid classifications (84.25%).
- Few-shot prompting: 142 out of 146 valid classifications (97.26%).

Saved results in `outputs/ticket_classification.csv`.

### Task 3 - Ticket Extraction

Processed 150 support tickets using structured extraction.

- 118 valid extractions on the first attempt.
- 28 additional valid extractions after one retry.
- 4 tickets required manual review.
- 23 rate-limit errors were recovered through retry handling.
- 31 tickets indicated `wants_refund = true`.
- 75 tickets had a null subscriber ID.

Saved structured extraction results in `outputs/ticket_extractions.jsonl`.

### Task 4 - RAG Policy Assistant

Implemented a Retrieval-Augmented Generation policy assistant using five policy documents:

- Cancellation
- Plan change
- Recharge and refund
- Retention offers
- Technical support

Implementation:

- Used SentenceTransformer `all-MiniLM-L6-v2` for embeddings.
- Used Chroma as the vector database.
- Used chunk size 400 and overlap 60.
- Generated 13 policy chunks.

Evaluation:

- 16 evaluation questions.
- 12 answerable questions.
- 4 unanswerable questions.
- 4 fallback responses.
- Mean similarity for answerable questions: approximately 0.546.
- Mean similarity for unanswerable questions: approximately 0.287.
- Top-1 and top-3 retrieval accuracy: 1.0 in the recorded evaluation.

The assistant uses fallback responses when the policy documents do not contain sufficient information.

Saved evaluation results in `outputs/rag_eval.csv`.

### Task 5 - Retention Copilot

The retention copilot combines subscriber information, churn predictions, customer segmentation, and policy retrieval to generate personalized retention recommendations.

The implementation uses a structured `RetentionBrief` Pydantic schema and the offline mock LLM client.

The copilot generates retention briefs for the top 15 priority subscribers and saves the results to `outputs/retention_briefs.jsonl`.

**Validation results:**
- Total subscribers processed: 15
- Successful retention briefs: 15
- Failed briefs: 0
- Churn predictions verified against Part B test scores.
- Policy retrieval and structured JSON output validated successfully.

The end-to-end runtime test completed successfully using the offline mock LLM.
## Limitations and Next Steps

- The project uses synthetic data and does not represent actual Tata Play customer records.
- Model performance may differ when applied to real subscriber data.
- Churn predictions depend on the quality and availability of historical recharge and support information.
- The retention priority analysis uses test records for demonstration and is not a live operational ranking.
- The offline mock LLM is used for reproducible testing; its responses are not equivalent to a production LLM.
- The RAG assistant is limited to the five supplied policy documents.
- Future improvements include testing on real anonymized data, monitoring model drift, integrating a production LLM, and validating the retention copilot end-to-end.
