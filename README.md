# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data engineering, machine learning, and language-model pipeline built to curb monthly subscriber churn and assist retention and customer support teams. It cleans raw subscriber and recharge exports into a SQLite database (Part A), trains a leak-free churn classifier tuned to asymmetric retention costs (Part B), segments subscribers and ranks top revenue at risk using regularized spend models (Part C), and implements ticket classification, Pydantic-validated extraction, grounded policy retrieval, and retention brief generation (Part D).

All raw datasets and policy documents are generated deterministically by `generate_data.py`, and all language-model calls run offline via `mock_llm.py`. All metrics, tables, and notes are written directly in text with no external links or image assets.

## Reproduce

Run the numbered commands below from a clean clone on the `main` branch using Python 3.11 or 3.12:

1. Create and activate a virtual environment:
```bash
python -m venv venv
# Linux/macOS: source venv/bin/activate
# Windows PowerShell: .\venv\Scripts\Activate.ps1
```

2. Install dependencies from `requirements.txt`:
```bash
pip install -r requirements.txt
```

3. Generate the synthetic raw dataset and policy files:
```bash
python generate_data.py
```

4. Run Part A (audit, clean, store in SQLite, and execute SQL queries Q1–Q4):
```bash
python -m src.part_a_data
```

5. Run Part B (feature engineering, leakage check, preprocessing, model tuning, threshold selection, and test evaluation):
```bash
python -m src.part_b_churn
```

6. Run Part C (K-means clustering, Ridge/Lasso spend modeling, and revenue-at-risk ranking):
```bash
python -m src.part_c_segments_spend
```

7. Run Part D Tasks 1–4 (LLM client checks, ticket classification, structured extraction, and policy RAG evaluation):
```bash
python -m src.part_d_support
```

8. Run Part D Task 5 (generate and validate retention briefs for the top-15 priority subscribers):
```bash
python copilot.py
```

**Versions Used:** Python 3.12 (`pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `pydantic==2.14.4`, `langchain-core==1.8.4`, `chromadb==1.5.9` with built-in `ONNXMiniLM_L6_V2`, `joblib==1.6.0`, `requests==2.34.2`).

## Part A

### Raw Table Audit

| Table | Rows | Columns | Exact Duplicates | Key Audit Findings |
| :--- | :---: | :---: | :---: | :--- |
| `subscribers.csv` | 2,415 | 17 | 15 | 2,400 distinct `subscriber_id`; 99 blank `age`; 6 `age` values outside 10–100; 116 blank `payment_mode`; 22 distinct raw `city` spellings; 6 distinct raw `auto_renew` spellings; 516 blank `next_cycle_recharge_inr` |
| `recharges.csv` | 13,055 | 6 | 60 | 12,995 distinct `recharge_id`; 366 non-plain-numeric `amount_inr` entries; 6 distinct raw `status` spellings; 10 orphan `subscriber_id` rows |

#### Column Missingness — `subscribers.csv` (2,415 rows)

| Column | Data Type | Missing Count | Missing % |
| :--- | :--- | :---: | :---: |
| `subscriber_id` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `plan_id` | `str` | 0 | 0.00% |
| `tenure_months` | `int64` | 0 | 0.00% |
| `age` | `float64` | 99 | 4.10% |
| `payment_mode` | `str` | 116 | 4.80% |
| `auto_renew` | `str` | 0 | 0.00% |
| `add_on_count` | `int64` | 0 | 0.00% |
| `monthly_recharge_inr` | `int64` | 0 | 0.00% |
| `hours_watched_per_week` | `float64` | 0 | 0.00% |
| `hd_hours_per_week` | `float64` | 0 | 0.00% |
| `sports_hours_per_week` | `float64` | 0 | 0.00% |
| `channels_watched` | `int64` | 0 | 0.00% |
| `support_calls_90d` | `int64` | 0 | 0.00% |
| `closure_request_logged` | `str` | 0 | 0.00% |
| `next_cycle_recharge_inr` | `float64` | 516 | 21.37% |
| `churned` | `int64` | 0 | 0.00% |

#### Column Missingness — `recharges.csv` (13,055 rows)

| Column | Data Type | Missing Count | Missing % |
| :--- | :--- | :---: | :---: |
| `recharge_id` | `str` | 0 | 0.00% |
| `subscriber_id` | `str` | 0 | 0.00% |
| `recharge_date` | `str` | 0 | 0.00% |
| `amount_inr` | `str` | 0 | 0.00% |
| `status` | `str` | 0 | 0.00% |
| `channel` | `str` | 0 | 0.00% |

### Cleaning Rules and Counts

- **Exact duplicate removal (`subscribers.csv`):** Removed 15 exact duplicate rows, leaving **2,400** unique subscribers.
- **City standardization:** Stripped whitespace, lowercased, and mapped city variants (`Bangalore` -> `Bengaluru`, `Bombay` -> `Mumbai`, `Madras` -> `Chennai`, `Calcutta` -> `Kolkata`, `New Delhi` -> `Delhi`, `Hyd` -> `Hyderabad`). Clean city counts: **Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156**.
- **Auto-renew normalization:** Standardized to **No 1,355, Yes 1,045**.
- **Age bounds check:** Set out-of-range `age` values (`< 10` or `> 100`) to missing, leaving **104 missing `age`** values and **114 missing `payment_mode`** values across 2,400 subscribers. Churned count: **514 (21.42%)**.
- **Why no missing values were imputed in Part A:** Missing values were left un-imputed in Part A so imputers are fit strictly on training data after the split in Part B, preventing validation or test information from leaking into training.
- **Recharge row filtering (`recharges.csv`):** Removed **60** exact duplicate rows and **10** orphan `subscriber_id` rows, leaving **12,985** rows.
- **Status, amount rebuild, and date parsing:** Lowercased `status` (**success 11,442, failed 1,422, pending 121**), rebuilt **364** non-numeric `amount_inr` entries from `monthly_recharge_inr`, and formatted `recharge_date` as `YYYY-MM-DD`. Total successful recharge amount: **INR 6,457,573**.

### SQLite Database and Query Results (`sql/queries.sql`)

- **Q1 — Revenue by Plan (Successful Recharges):**

| `plan_name` | `total_revenue_inr` | `avg_recharge_inr` | `distinct_subscribers` |
| :--- | :---: | :---: | :---: |
| Premium | 1,471,199.0 | 860.35 | 339 |
| Standard | 1,323,622.0 | 492.60 | 559 |
| Standard HD | 1,283,471.0 | 645.61 | 407 |
| Premium Plus | 1,262,398.0 | 1,075.30 | 228 |
| Basic | 782,554.0 | 326.61 | 493 |
| Basic Lite | 334,329.0 | 224.83 | 298 |

  Confirmed via `pandas.groupby`: `Premium` has `sum=1471199`, `avg=860.35`, `distinct=339`.

- **Q2 — Subscribers Without Successful Recharges:** **76** total subscribers have no successful recharge records, including **68** with `tenure_months == 0`. An `INNER JOIN` drops subscribers without matching successful recharges silently rather than exposing missing recharge history.
- **Q3 — Within-City Spend Rankings:** `RANK() = 1` counts per city are **Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4**, while `ROW_NUMBER() = 1` is **1** per city. Kolkata's top four rows:
  1. `TP00074` — total `6,876.0` (`rnk=1`, `dense_rnk=1`, `row_num=1`)
  2. `TP00917` — total `6,876.0` (`rnk=1`, `dense_rnk=1`, `row_num=2`)
  3. `TP00143` — total `6,582.0` (`rnk=3`, `dense_rnk=2`, `row_num=3`)
  4. `TP01355` — total `6,582.0` (`rnk=3`, `dense_rnk=2`, `row_num=4`)

  `RANK()` should be used for "the top spender per city" because tied top spenders all receive rank `1`, whereas `ROW_NUMBER()` arbitrarily drops tied co-leaders and `DENSE_RANK()` compresses subsequent ranks without preserving true position gaps.

- **Q4 — Running Total for `TP00010`:** **5** successful recharge rows (`R000053` on `2025-10-15` for `498.0` -> `498.0`; `R000055` on `2025-12-15` -> `996.0`; `R000056` on `2026-01-15` -> `1494.0`; `R000057` on `2026-02-15` -> `1992.0`; `R000058` on `2026-03-13` -> `2490.0`), ending at **INR 2,490**.

## Part B

### Problem Framing

| Framing Question | Answer |
| :--- | :--- |
| **Decision driven** | Whether to extend a proactive retention offer to a subscriber ahead of the April 2026 billing cycle. |
| **Who acts & action taken** | Retention operations acts on high-risk subscribers with policy-compliant retention offers rather than taking no action. |
| **Target column** | `churned` (`1` = churned in April 2026, `0` = retained). |
| **Target type** | Binary classification target (`0` or `1`). |
| **Cost of wrong predictions** | False negative = **INR 1,200**; false positive = **INR 300**. |

- **Class balance:** **514 of 2,400 (21.42%)** subscribers churned.

### Feature Table, 3-Way Split, and Leakage Experiment

- **Recharge features (as of `2026-03-31`):** `n_success_6m`, `n_failed_6m`, and `recency_days` (`recency_days` missing for **76** subscribers).
- **Split sizes (`random_state=42`, stratified):** **1,440** train (`308` churn), **480** val (`103` churn), and **480** test (`103` churn). Train fits parameters, val tunes hyperparameters and thresholds, and test provides a final out-of-sample evaluation.
- **Leakage columns excluded:** `closure_request_logged` and `next_cycle_recharge_inr` leak post-cutoff or churn-window signals not available before churn occurs.
- **Leakage proof (`RandomForestClassifier(n_estimators=100, random_state=42)`):** With leakage -> val accuracy **0.9833**, val F1 **0.9612**; without leakage -> val accuracy **0.8229**, val F1 **0.5143**. Leaky features cannot ship because they are unavailable before prediction time.

### Preprocessing, Baselines, and Overfitting Sweep

- **ColumnTransformer:** Produces **31** output columns; learned median `age` on train is **38.0**; scaler mean `tenure_months` on train is **22.65** vs. full-data mean **22.46** because scaling parameters are fit strictly on training rows to avoid leakage. Zero missing values remain after preprocessing.
- **Baselines & tree comparison:**
  - Majority baseline (`0`): val accuracy **0.785**, val F1 **0.000**.
  - `LogisticRegression(max_iter=1000)`: val accuracy **0.833**, precision **0.646**, recall **0.495**, F1 **0.560**.
  - Unrestricted `DecisionTreeClassifier(random_state=42)`: train accuracy **1.000**, val F1 **0.459**.
  - Default `RandomForestClassifier(n_estimators=100, random_state=42)`: train accuracy **1.000**, val F1 **0.514**.

| `max_depth` | Train Accuracy | Validation Churn F1 |
| :---: | :---: | :---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

As tree depth increases, training accuracy approaches 1.000 while validation F1 peaks around depth 6 and drops at higher depths because deep trees overfit training noise rather than generalizing to unseen subscribers.

### Cross-Validation, Cost Thresholding, and Test Evaluation

- **5-fold Stratified GridSearchCV (`scoring="f1"`, training rows only):**
  - Logistic Regression (**5** combinations, **25** fits): `best_params={'clf__C': 100}`, CV F1 **0.507** (`std=0.035`).
  - Random Forest (**45** combinations, **225** fits): `best_params={'clf__max_depth': 8, 'clf__max_features': 5, 'clf__n_estimators': 100}`, CV F1 **0.439** (`std=0.061`).
  - Logistic Regression has lower fold-to-fold standard deviation (`0.035` vs. `0.061`), indicating steadier CV performance across splits.
- **Validation cost threshold sweep (`0.10` to `0.90`, step `0.05`, cost = `1200 * FN + 300 * FP`):**
  - Tuned Random Forest: `threshold=0.30`, val cost **INR 53,100**.
  - Tuned Logistic Regression: `threshold=0.20`, val cost **INR 56,400**.
- **Test set evaluation (480 rows):**

| Model / Policy | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| No Action | — | 377 | 0 | 103 | 0 | 0.000 | 0.000 | 0.000 | 123,600 |
| Offer Everybody | — | 0 | 377 | 0 | 103 | 0.215 | 1.000 | 0.353 | 113,100 |
| Tuned Random Forest | 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Tuned Logistic Regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |

- **Selected model & justification:** **Tuned Random Forest** (`threshold=0.30`) is selected and saved to `outputs/churn_model.joblib` based on lower validation cost (**INR 53,100** vs. **INR 56,400**). While Logistic Regression offers simpler linear weights and slightly lower fold variance, Random Forest captures non-linear interactions across usage, billing, and support features while ranking top drivers (`support_calls_90d`, `recency_days`, `tenure_months`), achieving test cost **INR 54,900** (below INR 74,160), recall **0.718** (>= 0.55), and F1 **0.607** (>= 0.50).

### Feature Importance, Coefficients, and Leakage Safeguards

- **Top 5 Random Forest features:**
  1. `num__support_calls_90d`: `0.1961` (high support call counts signal service friction ahead of cancellation)
  2. `num__recency_days`: `0.0906` (longer elapsed days since last successful recharge indicate stalled engagement)
  3. `num__tenure_months`: `0.0818` (shorter-tenure subscribers face higher early churn risk)
  4. `num__n_success_6m`: `0.0786` (repeat successful recharges reflect habitual retention)
  5. `num__hd_hours_per_week`: `0.0668` (HD viewing time reflects active content engagement)
- **Logistic Regression coefficients:** `num__support_calls_90d` (**+1.0747**, higher calls raise churn risk), `num__tenure_months` (**-0.5112**, longer tenure lowers churn risk), and `num__n_failed_6m` (**+0.2111**, failed recharges raise churn risk).
- **Persistence & set order:** Saved with `joblib.dump` to `outputs/churn_model.joblib`, verified with `joblib.load` to match test probabilities identically, and written to `outputs/test_scores.csv` (**480** rows). Test rows never entered fitting, hyperparameter tuning, or threshold selection (`train` -> `val` -> `test`).

## Part C

### K-Means Clustering (`K = 2..8`)

| `K` | Inertia | Silhouette Score |
| :---: | :---: | :---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

- **Chosen `K = 4`:** Inertia decreases monotonically with `K` (`3,728.2` to `1,191.4`) as additional cluster centers reduce point-to-centroid distances. While `K=2` has a higher silhouette (`0.420`), `K=4` captures the elbow while separating distinct subscriber archetypes.

### Segment Profiles (`K = 4`) and Hand Assignment

Cluster IDs (`0`, `1`, `2`, `3`) are nominal labels and do not imply ordering or priority.

| Segment ID | Segment Name | Size | Mean Tenure | Mean Hours | Mean Recharge | Churn Rate | Action |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | Budget Casual | 593 | 23.58 | 7.08 | 301.33 | 0.2243 | Offer affordable packs and light-viewer engagement nudges |
| 1 | Loyal Family | 543 | 34.16 | 22.24 | 559.73 | 0.1344 | Provide family/regional pack bundles and renewal reminders |
| 2 | Premium | 480 | 34.20 | 33.64 | 942.32 | 0.1063 | Deliver high-tier priority support and loyalty benefits |
| 3 | At-Risk | 784 | 6.32 | 14.85 | 513.51 | 0.3278 | Focus on early-tenure onboarding, auto-renew setup, and issue resolution |

- **Hand assignment (`tenure=4, hours=15, monthly_recharge=520`):** Euclidean distances to centroids are `Cluster 0 (Budget Casual): 1.7083`, `Cluster 1 (Loyal Family): 2.0937`, `Cluster 2 (Premium): 3.1170`, and `Cluster 3 (At-Risk): 0.1529`, matching `kmeans.predict`: `3` (`At-Risk`). Saved to `outputs/segments.csv` (**2,400** rows).

### Collinearity, Spend Regression, and Coefficient Stability

- **Pairs with `|r| > 0.90`:** `hours_watched_per_week`–`hd_hours_per_week` (**0.979**), `hours_watched_per_week`–`sports_hours_per_week` (**0.947**), `hours_watched_per_week`–`channels_watched` (**0.938**), `hd_hours_per_week`–`sports_hours_per_week` (**0.927**), and `hd_hours_per_week`–`channels_watched` (**0.921**).
- **Spend split (`churned==0`):** `train=1508`, `test=378`.

| Model | Best `alpha` | CV `R2` | Test `R2` | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LinearRegression` | `None` | `N/A` | 0.9930 | 20.16 | 24.70 |
| `Ridge` | `0.01` | 0.9941 | 0.9930 | 20.16 | 24.70 |
| `Lasso` | `0.1` | 0.9941 | 0.9930 | 20.11 | 24.65 |

- **Lasso exact zero coefficients:** `['tenure_months', 'hours_watched_per_week', 'channels_watched']` are set to `0.0` because correlated viewing metrics share redundant information with the direct spend drivers (`hd_hours_per_week`, `sports_hours_per_week`, etc.).
- **Stability std (`ddof=0`) of `hours_watched_per_week` coef:** `LinearRegression=1.945` vs. `Ridge(alpha=30)=0.896`. Collinearity amplifies coefficient variability across subsamples, so individual coefficient estimates should be interpreted with caution.

### Top-15 Revenue at Risk (`outputs/retention_priority.csv`)

- **Top-15 sum of `revenue_at_risk_inr`:** **INR 8,716.53**; **Top-15 actual churned count:** **12 of 15**.
- Because this list is built from test-set subscribers whose churn outcome is already known, it illustrates the prioritization method rather than serving as a forward-looking evaluation.

## Part D

### LLM Client (`llm_client.py`)

- **Live mode switch:** Setting `LLM_MODE=live` directs `call_llm` to use `requests.post` with `OPENROUTER_API_KEY` (and optional `LLM_BASE_URL`) from environment variables without hardcoding secrets.
- **Demonstrations (with `mock_llm.reset()` before each):**
  - **(a)** Missing auth raises `LLM API error 401: Missing or invalid Authorization header`, and a wrong URL raises `LLM API error 404: Not Found`, without retries.
  - **(b)** `max_tokens=3` returns `'I am'` with `finish_reason='length'` and a truncation warning.
  - **(c)** Without history: `'I do not know your name.'`; with history: `'Your name is Asha.'`.
  - **(d)** 30 completed calls make **33** `post()` calls and recover from **3** `429` responses.

### Ticket Classification (`outputs/ticket_classification.csv`)

| Prompt | Valid Labels | Accuracy | Recovered `429`s |
| :--- | :---: | :---: | :---: |
| `weak` | 0/146 | 0/146 (0.00%) | 18 |
| `zero_shot` | 146/146 | 123/146 (84.25%) | 18 |
| `few_shot` | 146/146 | 142/146 (97.26%) | 18 |

- **Remaining 4 few-shot errors & fix:** `T0041` (`plan_change` vs `billing`), `T0094` (`cancellation` vs `signal`), `T0110` (`signal` vs `cancellation`), and `T0136` (`signal` vs `cancellation`) contain dual intents or negate `"cancel"` while describing `"no signal"`. Adding explicit primary-intent rules and mixed/negated few-shot examples would address these cases. Chain-of-thought is helpful for multi-step reasoning, whereas direct classification already reaches 97.26% accuracy here.

### Structured Extraction (`outputs/ticket_extractions.jsonl`)

- **Pydantic validation checks:** `urgency='3'` coerces to `3` (`int`); `urgency=9` raises `ValidationError` (`less_than_equal`); `category='refund'` raises `ValidationError` (`literal_error`).
- **150-ticket run outcomes:** Valid on 1st attempt: **118**; valid after retry: **28**; manual review: **4**; 1st-attempt failures: **32** (`non-JSON=16`, `schema=16`); recovered `429`s: **23**. Among valid records: `wants_refund=True -> 31`, `subscriber_id=None -> 75`.
- In production, `manual_review` records route to a human support queue with the raw ticket text and validation errors for manual review.

### Policy RAG Evaluation (`outputs/rag_eval.csv`)

- **Chunking (`400/60`):** **13** total chunks (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2), indexed in an in-memory ChromaDB collection (`hnsw:space="cosine"`) using `ONNXMiniLM_L6_V2` (`similarity = 1 - distance`).
- **Retrieval evaluation:** Answerable top-3 hits **12/12**, top-1 hits **12/12**; answerable top-1 similarity range **0.334 to 0.637** (mean **0.514**); unanswerable top-1 similarities **[0.069, -0.047, 0.295, 0.304]**; keyword baseline top-1 accuracy **9/12**. Semantic retrieval handles paraphrases better than keyword matching, and `"Does the company offer a student discount?"` (`0.304`) scores highest among unanswerable queries due to discount/offer overlap.
- **Threshold, grounding, and chunk ablation:** At threshold **0.32** (`margin=0.030`), grounded answerable fact hits are **12/12** and unanswerable exact fallbacks are **4/4**, whereas an ungrounded prompt lacks context grounding and can hallucinate. With `200/30` (**25** chunks), fact in top-3 is **11/12** and grounded answer contains fact is **8/12** because smaller chunks can split policy conditions from their details.

### Retention Copilot (`copilot.py` & `outputs/retention_briefs.jsonl`)

- **Run summary:** Valid & consistent briefs: **15/15**; risk bands: **High: 14, Medium: 1**; recommended actions: **Offer a free add-on pack for 2 months.: 6**, **Offer an auto-renew setup call and a 7 day grace extension.: 4**, **Offer a loyalty discount of 15 percent on the next three recharges.: 4**, **No retention offer applies; keep monitoring the account.: 1**; policy sources used: **`retention_offers_policy.txt`**.

| Risk Band | Condition | Recommended Action | Policy Source |
| :--- | :--- | :--- | :--- |
| High (`>= 0.40`) | `failed_recharges_6m >= 3` | Offer an auto-renew setup call and a 7 day grace extension. | `retention_offers_policy.txt` |
| High (`>= 0.40`) | `tenure_months >= 12` (otherwise) | Offer a loyalty discount of 15 percent on the next three recharges. | `retention_offers_policy.txt` |
| High (`>= 0.40`) | `tenure_months < 12` (otherwise) | Offer a free add-on pack for 2 months. | `retention_offers_policy.txt` |
| Medium / Low (`< 0.40`) | Default | No retention offer applies; keep monitoring the account. | `retention_offers_policy.txt` |

## Limitations and Next Steps

- **Synthetic single-window data:** Generated over a single simulated window (`Oct 2025 – Mar 2026` with April 2026 churn), so multi-period shifts and live catalog/policy changes are not yet tested.
- **Mock LLM environment:** All LLM components ran against `mock_llm.py`, so live API testing is needed before production deployment to check real-world phrasing and edge cases.
- **Test-set priority ranking:** The top-15 list was evaluated on test rows with known churn labels; live rollouts should score active month-end subscribers and evaluate retention lift via controlled experiments.
- **Tight retrieval margin:** The `0.030` threshold gap (`0.304` vs. `0.334`) is narrow and should be re-calibrated if policy text or embedding models change.
