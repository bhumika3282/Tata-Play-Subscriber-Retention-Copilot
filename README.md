
# Tata Play Subscriber Retention & Support Copilot

## Overview

This project develops a data-driven subscriber retention and customer support system for Tata Play using Python, SQL, Machine Learning, Retrieval-Augmented Generation (RAG), and an offline mock LLM.

It uses synthetic subscriber, recharge, and support ticket data to predict churn, identify customer segments, estimate spending, classify support tickets, retrieve policy information, and generate retention recommendations.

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
9. `Copy-Item .\data\tata_play.db .\data\tataplay.db -Force`
10. `python run_sql.py`
11. `python sql/run_sql_checks.py`
12. `New-Item -ItemType Directory -Force .\data\clean`
13. `Copy-Item .\data\cleaned\subscribers_clean.csv .\data\clean\subscribers.csv`
14. `Copy-Item .\data\cleaned\recharges_clean.csv .\data\clean\recharges.csv`
15. `Copy-Item .\data\raw\plans.csv .\data\clean\plans.csv`
16. `python prepare_data.py`
17. `python churn_model.py`
18. `python tune_models.py`
19. `python threshold_tuning.py`
20. `python evaluate_test.py`
21. `python save_final_model.py`
22. `python customer_segmentation.py`
23. `python spend_model.py`
24. `python revenue_at_risk.py`
25. `python ticket_classifier.py`
26. `python ticket_extractor.py`
27. `Copy-Item .\outputs\ticket_extraction.jsonl .\outputs\ticket_extractions.jsonl -Force`
28. `python rag_policy.py`
29. `python rag_answer_eval.py`
30. `python copilot.py`
The project was developed using Python 3.12.10.

Follow the commands in the project reproduction workflow to generate data, clean datasets, build the database, train models, evaluate results, and generate retention briefs.

## Part A - Data Generation, Cleaning and SQL

- Generated synthetic subscriber, recharge, plan, and support ticket data.
- Cleaned datasets and performed data quality checks.
- Created a SQLite database containing subscribers, recharges, plans, and tickets tables.
- Used SQL queries to analyze subscriber and support data.
### SQL Analysis

Implemented and validated four SQL queries:

1. Revenue by plan using JOIN and aggregation.
2. Subscribers who never successfully recharged using LEFT JOIN.
3. City-wise subscriber ranking using RANK, DENSE_RANK and ROW_NUMBER.
4. Running recharge total for subscriber TP00010 using a window function.

All four queries were executed and their results were saved in `outputs/sql_query_results.txt`.

## Part B - Subscriber Churn Prediction
### 1. Objective
The objective is to predict which Tata Play subscribers are likely to churn using machine learning models.

### 2. Feature Engineering
Created three recharge-related features:
- n_success_6m
- n_failed_6m
- recency_days

Selected 12 numerical features and 4 categorical features.

### 3. Data Splitting
The dataset was divided using stratified splitting:
- Training: 1440 rows (308 churners)
- Validation: 480 rows (103 churners)
- Testing: 480 rows (103 churners)

Random state: 42.

The test set was held out first, followed by the train-validation split.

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
- Logistic Regression F1 Score: 0.557
- Decision Tree F1 Score: 0.451
- Random Forest F1 Score: 0.518

### 6. Hyperparameter Tuning
Used 5-fold Stratified Cross-Validation with F1 scoring.

Best Random Forest parameters:
- max_depth: 8
- max_features: 5
- n_estimators: 100

Best Random Forest CV F1 Score: 0.435
CV Standard Deviation: 0.065

### 7. Threshold Tuning

Thresholds from 0.10 to 0.90 were evaluated using validation data.

Business costs:
- False Negative: Rs. 1200
- False Positive: Rs. 300

Best thresholds:
- Logistic Regression: 0.20
- Random Forest: 0.30

Validation costs:
- Logistic Regression: Rs. 56,700
- Random Forest: Rs. 51,600

Random Forest was selected because it achieved the lower validation cost.

### 8. Data Leakage Prevention
The columns closure_request_logged and next_cycle_recharge_inr were excluded from the final prediction model because they contain future information.

Leakage experiment:
- Without leakage: Accuracy 0.833, F1 0.545
- With leakage: Accuracy 0.983, F1 0.961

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
- Total Cost: Rs. 54,000

The final model was selected using validation performance before test evaluation.
### 10. Feature Importance
Top five Random Forest features:
1. support_calls_90d
2. recency_days
3. tenure_months
4. n_success_6m
5. hours_watched_per_week

### 11. Final Model
The selected Random Forest pipeline was saved at:

outputs/churn_model.joblib

The saved model was reloaded and verified. Predictions were identical after reloading.

### 12. Test Data Protection
- Training data was used to fit preprocessing and train models.
- Validation data was used for model comparison and threshold selection.
- Test data was reserved for final evaluation after model selection.
- Test data was not used for preprocessing fitting, hyperparameter tuning, or threshold selection.

### 13. Output Files
- outputs/churn_model.joblib
- outputs/test_scores.csv
- outputs/feature_importance.csv
- outputs/logistic_coefficients.csv
- outputs/best_thresholds.csv

## Part C – Segments, Spend Model and Revenue at Risk

### 1. Customer Segmentation using K-Means
- Applied K-Means clustering with K values from 2 to 8.
- Used tenure, weekly viewing hours and monthly recharge.
- Selected K = 3 based on elbow method, silhouette score and business interpretation.
- Identified three customer segments:
  - Premium: 651 customers, 11.06% churn rate.
  - Regular: 717 customers, 16.04% churn rate.
  - At-Risk: 1,032 customers, 31.69% churn rate.
- Saved customer assignments in `outputs/segments.csv`.

### 2. New Subscriber Assignment
- Assigned a new subscriber using the fitted StandardScaler and K-Means model.
- Input: 4 months tenure, 15 weekly viewing hours and ₹520 monthly recharge.
- Predicted segment: At-Risk.

### 3. Collinearity Analysis
- Analyzed correlations among viewing-related features.
- Identified highly correlated features with absolute correlation greater than 0.9.
- Used the results to understand multicollinearity before spend prediction.

### 4. Next-Cycle Recharge Prediction
- Used only non-churned subscribers.
- Target: `next_cycle_recharge_inr`.
- Compared Linear Regression, Ridge and Lasso.
- Best Ridge alpha: 0.01.
- Best Lasso alpha: 0.10.
- Test R²: approximately 0.993 for all three models.
- Best test RMSE: 24.649 using Lasso.
- Lasso selected useful features by reducing three coefficients to zero:
  `tenure_months`, `hours_watched_per_week`, and `channels_watched`.

### 5. Coefficient Stability
- Compared Linear Regression and Ridge using five random 80% training samples.
- Linear Regression coefficient standard deviation: 1.9451.
- Ridge coefficient standard deviation: 0.8955.
- Ridge produced more stable coefficients.

### 6. Revenue at Risk
- Predicted next-cycle recharge for all 480 test subscribers using the best Ridge model.
- Combined predicted recharge with churn probability.
- Selected the top 15 subscribers based on revenue at risk.
- Total revenue at risk: ₹8,946.22.
- Actual churners in the top 15: 15.
- Saved results in `outputs/retention_priority.csv`.

Note: The retention priority list uses test subscribers whose churn outcomes are already known. It demonstrates the prioritization method and is illustrative, not a forward-looking evaluation.

## Part D - LLM and Retention Copilot
### Task 1 - Reliable LLM Client
### Implementation
- Created `llm_client.py` with a `call_llm()` function.
- Used the offline `mock_llm.post()` API by default.
- Added Authorization Bearer and Content-Type headers.
- Configured model as `openai/gpt-4o-mini`.
- Implemented retry handling for HTTP 429 errors.
- Maximum retries: 3.
- Base delay: 0.05 seconds, with exponential backoff.
- Added error handling for HTTP 400, 401 and 404.
- Added a warning when `finish_reason` is `length`.

### Test Results

| Test | Result |
|---|---|
| Normal API request | Successful |
| Missing Authorization | HTTP 401 |
| Wrong URL | HTTP 404 |
| max_tokens = 3 | finish_reason = length |
| Asking name without history | I do not know your name. |
| Asking name with conversation history | Your name is Asha. |
| 30 calls with rate limiting | Successful |
| Total mock post calls | 33 |
| Recovered rate limits | 3 |

### Conversation Memory
The mock LLM does not remember previous conversations automatically. It can use earlier information when previous user and assistant messages are included in the same messages list.

### Live API Configuration
The client supports an optional live mode using environment variables:
- `LLM_MODE=live`
- `LLM_API_KEY` – API key stored in the environment.
- `LLM_URL` – live API endpoint.

When live mode is enabled, the client uses `requests.post()`. The API key is never stored in the source code. No live API call is required for this project demonstration.
### Task 2 - Ticket Classification
### Few-Shot Classification Errors
### Classification Results

| Method | Correct Predictions | Accuracy |
|---|---:|---:|
| Weak prompting | 0 valid | 0% |
| Zero-shot prompting | 123/146 | 84.25% |
| Few-shot prompting | 142/146 | 97.26% |

Four tickets were incorrectly classified because they contained overlapping keywords or multiple customer intents.

- T0041: Recharge-related words caused confusion with billing instead of plan change.
- T0094: Cancellation and signal-related words caused confusion.
- T0110 and T0136: The phrase "do not want to cancel" confused the classifier into predicting cancellation instead of signal.

**Proposed improvement:** Add more examples containing negation and multiple intents, and instruct the classifier to identify the customer's main request rather than simply matching keywords. This can improve classification accuracy for ambiguous tickets.
Chain-of-thought prompting can help with complex tickets that contain multiple issues or ambiguous customer requests because it encourages step-by-step reasoning. However, it is not necessary for this task because the classification uses four fixed labels and few-shot examples already provide strong guidance.
### Task 3 - Pydantic Structured Extraction

Implemented structured ticket information extraction using Pydantic and LangChain's PydanticOutputParser.

**TicketRecord fields:**
- subscriber_id: Optional customer ID.
- category: One of billing, signal, plan_change, cancellation, or other.
- urgency: Integer between 1 and 5.
- wants_refund: Boolean value.

**Validation tests:**
- String `"3"` successfully converted into integer `3`.
- Urgency value `9` rejected.
- Invalid category `"refund"` rejected.

**Extraction results:**

| Result | Tickets |
|---|---:|
| Valid on first attempt | 118 |
| Valid after one retry | 28 |
| Manual review after three attempts | 4 |
| Total processed | 150 |

The extraction process retries validation failures by sending the assistant's previous response and a `VALIDATION ERROR:` message back to the model. Tickets that still fail after two retries are marked for manual review.

**Output:** outputs/ticket_extractions.jsonl

**Additional observations:**
- 32 tickets failed validation on the first attempt.
- 16 failures were invalid JSON responses.
- 16 failures were schema validation errors.
- 31 valid records indicated a refund request.
- 75 valid records had a missing subscriber ID.
### Task 4 - RAG Policy Assistant

**Implementation:**
- Created a Retrieval-Augmented Generation (RAG) pipeline using LangChain concepts and ChromaDB.
- Loaded 5 Tata Play policy documents and divided them into 13 overlapping text chunks.
- Generated embeddings using the `all-MiniLM-L6-v2` Sentence Transformer model.
- Used ChromaDB with cosine similarity to retrieve the top 3 relevant policy chunks.
- Generated policy-based answers using retrieved context.
- Implemented a fallback response when the policy documents do not contain sufficient information.

**Evaluation Results:**

| Metric | Result |
|---|---:|
| Total questions | 16 |
| Answerable questions | 12 |
| Unanswerable questions | 4 |
| Top-1 retrieval accuracy | 100% |
| Top-3 retrieval accuracy | 100% |
| Grounded answer fallbacks | 4 |

**Conclusion:**

The RAG Policy Assistant successfully retrieves relevant policy information and generates answers based on the provided documents. It also avoids answering unsupported questions by returning a fallback response. All 12 answerable questions and all 4 unanswerable questions were handled correctly in the final evaluation.
### Task 5 - Retention Copilot

### 1. Objective
Developed an AI-powered Retention Copilot that generates personalized retention recommendations for high-risk Tata Play subscribers using churn predictions, customer segments, recharge behaviour, and company retention policies.

### 2. Implementation
- Retrieved subscriber and recharge information from SQLite.
- Reused the shared feature engineering function from Part B.
- Loaded the trained Random Forest churn model.
- Predicted churn probability and classified subscribers into High, Medium, and Low risk categories.
- Generated churn-risk predictions using the trained Part B model and subscriber features.
- Retrieved relevant retention policy information using the RAG system developed in Task 4.
- Used the LLM to generate structured retention briefs.
- Validated generated responses using Pydantic.
- Saved the final results in JSONL format.

### 3. Evaluation Results

| Metric | Result |
|---|---:|
| Priority subscribers | 15 |
| Successful briefs | 15 |
| Failed briefs | 0 |
| Success rate | 100% |

### 4. Risk Distribution

| Risk category | Subscribers |
|---|---:|
| High | 15 |
| Medium | 0 |
| Low | 0 |

### 5. Recommended Action Distribution

| Recommended action | Subscribers |
|---|---:|
| Auto-renew setup call + 7-day grace extension | 3 |
| 15% loyalty discount on next 3 recharges | 6 |
| Free add-on pack for 2 months | 6 |

### 6. Business Rules
- Retention offers are available only to eligible High-risk or closure-requested subscribers.
- High-risk subscribers with at least 3 failed recharges in the last 6 months receive an auto-renew setup call and a 7-day grace extension instead of a discount.
- Other eligible High-risk subscribers with at least 12 months of tenure receive a 15% loyalty discount on the next 3 recharges.
- High-risk subscribers with less than 12 months of tenure receive a free add-on pack for 2 months.
- Only one retention offer can be active at a time.
- Offers require retention desk approval and logging.
- Subscribers who accepted an offer in the previous 180 days are not eligible for another offer.

### 7. Output File
`outputs/retention_briefs.jsonl`

Each record contains:
- Subscriber ID
- Churn probability
- Risk category
- Tenure
- Failed recharge count
- Customer segment
- Recommended retention action
- Policy source

### 8. Limitations
- The project uses synthetic subscriber data.
- Evaluation is limited to 15 priority subscribers.
- The offline mock LLM provides simulated responses.
- The current system uses a fixed historical data cutoff.
- The recommendation quality depends on the available policy documents and retrieved context.
- Closure-request and previous-offer eligibility information should be integrated into the subscriber-level workflow before production deployment.

### 9. Future Enhancements
1. Integrate a live LLM API.
2. Connect the Copilot to real-time subscriber databases.
3. Add a dashboard to monitor churn risk and retention actions.
4. Track offer acceptance and actual churn reduction.
5. Add human approval and audit logging for retention offers.
6. Improve policy retrieval and add eligibility checks for previous offers and closure requests.

### 10. Conclusion
The Retention Copilot successfully generated validated retention briefs for all 15 priority subscribers with zero failures. It integrated churn prediction, customer segmentation, RAG-based policy retrieval, and LLM-generated recommendations into a single workflow.
## Limitations and Next Steps

- The project uses synthetic data and does not represent actual Tata Play customer records.
- The retention recommendations are generated using an offline mock LLM.
- Closure-request and previous-offer eligibility checks are not fully integrated into the subscriber-level workflow.
- Future improvements include testing with real-world data, integrating a live LLM API, and adding a customer support dashboard.