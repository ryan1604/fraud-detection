# IEEE-CIS Fraud Detection Project

## Introduction
This project builds a machine learning classifier to detect fraudulent transactions using merged transaction and identity data. The implementation in `training.ipynb` follows a full tabular ML workflow: data integration, cleaning, feature engineering, exploratory analysis, model training, threshold tuning, and test-set inference.

## Goal
The primary goal is to distinguish fraudulent (`is_fraud = 1`) from non-fraudulent (`is_fraud = 0`) transactions with:
- Strong ranking quality (ROC-AUC)
- Practical operating performance at a chosen threshold (F1, precision, recall)
- Clear interpretability through feature importance analysis

## Key Challenges
- Severe class imbalance, where fraudulent events are much rarer than legitimate transactions.
- High missingness across many identity and engineered variables, requiring careful handling to preserve signal.
- High-dimensional, correlated feature groups (especially `V*`, `C*`, and `D*`) that can introduce noise without aggregation.
- Temporal and behavior-driven fraud patterns that are hard to capture with static features alone.
- Threshold selection tradeoffs, since false positives and false negatives have different operational costs.

## Why This Project Is Important
Fraud detection directly impacts financial performance and customer trust. Missed fraud (false negatives) can be expensive, while excessive false alerts (false positives) can block legitimate customers. Because fraud data is usually imbalanced and behavior-driven, robust feature engineering and multi-metric evaluation are necessary.

## Project Pipeline

![Fraud Detection Pipeline](/figures/fraud-detection.png)

## Data Processing

### 1. Data Loading and Merging
Data sources:
- `data/train_transaction.csv`
- `data/train_identity.csv`
- `data/test_transaction.csv`
- `data/test_identity.csv`

Transaction and identity tables are merged on `TransactionID` using left joins for both train and test. This keeps all transactions and enriches them with identity attributes when available, avoiding accidental row loss.

### 2. Column Standardization
Column naming is standardized by:
- Renaming key fields to snake_case (`TransactionID` -> `transaction_id`, `isFraud` -> `is_fraud`)
- Fixing identity naming inconsistencies (`id-xx` vs `id_xx`)
- Lowercasing and trimming all column names

This normalization prevents train/test schema mismatches and keeps downstream feature logic deterministic.

### 3. Dtype Alignment and Memory Optimization
The pipeline defines categorical groups (cards, `m1-m9`, selected `id_*`, and product/email/device/address fields) and treats remaining columns as numeric. Numeric columns are downcast to smaller dtypes where possible.

This reduces memory footprint on a large dataset and keeps data types aligned with model expectations.

### 4. Missing Value Handling
Missingness and unique counts are inspected, then type-aware imputation is applied:
- Numeric columns are filled with `-999`
- Non-numeric columns are filled with `"missing"`
- Derived ratio fields (for example `m_true_ratio`) are explicitly repaired

This strategy preserves missingness as an informative signal while keeping all features usable by the model.

### 5. Time Feature Engineering
From `transaction_dt`, the pipeline derives:
- `transaction_hour`
- `transaction_day`
- `transaction_week`
- `transaction_is_weekend`

These features expose temporal behavior patterns that are common in fraud scenarios and are easier for tree-based models to use than a raw timestamp.

### 6. Domain Feature Engineering
Fraud-relevant features are added across several domains:

1. Transaction amount features
    - `transaction_amt_log`
    - cent-based features (`transaction_amt_cents`)
    - round-amount indicator (`transaction_is_round`)

This captures amount scale and transaction formatting behavior often associated with fraud.

2. Interaction features
    - Card-card combinations
    - Card-address combinations
    - Card-product combinations
    - Card-email combinations

These interactions are important because suspicious behavior often appears in combinations rather than isolated columns.

3. Email and address features
    - Sender-receiver email combinations
    - Domain-pattern indicators
    - Address combinations and missingness flags

These features model identity consistency and communication pattern anomalies.

4. Aggregated feature families
    - Aggregates for high-dimensional `V*` groups (sum/mean/std/missing counts and overall summaries)
    - Aggregates and log transforms for `C*` and `D*` groups
    - Summary ratios/counts for `M*` features

Aggregation compresses noisy correlated blocks into compact statistics that are easier for the model to learn from.

### 7. Velocity Features (Temporal Behavior)
Rolling count and amount features are built over time windows for keys such as card, email, and address combinations. They are computed on a combined train+test timeline ordered by transaction time, then split back.

This captures bursty, repeated patterns that are central to fraud detection and keeps temporal context consistent across datasets.

### 8. Train/Validation Split and Saved Artifacts
The data is split with stratification on `is_fraud` (`test_size=0.2`) to preserve minority-class proportions in both partitions.

Processed artifacts are saved as:
- `data/processed_train.pkl`
- `data/processed_val.pkl`
- `data/processed_df_test.pkl`

This makes experiments reproducible and avoids rerunning expensive preprocessing for every model iteration.

## Data Visualization

### Exploratory Data Analysis
EDA is used to validate assumptions, expose imbalance, and guide feature choices.

1. Class balance, time behavior, and amount distributions  
![EDA overview](figures/eda_overview_class_time_amount.png)

Fraud cases are a clear minority, which supports stratified splitting and imbalance-aware training. Fraud rate also varies by hour/day/week, validating the time-based feature engineering.

2. Fraud counts by `product_cd`  
![Fraud by product_cd](figures/eda_fraud_count_by_product_cd.png)

Fraud frequency differs across product categories, confirming that `product_cd` is a meaningful categorical signal.

3. Fraud composition by `card4` and `card6`  
![Fraud by card type](figures/eda_fraud_by_card4_card6.png)

Card-network and card-type groupings show different fraud profiles, supporting card interaction feature construction.

4. Fraud by top purchaser and receiver email domains  
![Fraud by top email domains](figures/eda_fraud_by_top_email_domains.png)

Email-domain distributions are not uniform between classes, which supports domain-based indicators and sender-receiver combinations.

5. `m2` vs fraud  
![Fraud by m2](figures/eda_fraud_by_m2.png)

The missing category carries visible signal, reinforcing the choice to encode missingness explicitly instead of dropping missing observations.

6. Fraud-rate ranking by selected categorical features  
![Fraud rates by categorical features](figures/eda_fraud_rate_by_categorical_features.png)

Fraud rates vary materially across categories, confirming that category-level patterns are useful model inputs.

## Model Training

### 1. LightGBM Training Setup
The model is a LightGBM binary classifier (`gbdt`).

Key setup:
- Exclude identifier and target fields (`transaction_id`, `is_fraud`) from inputs
- Cast categorical columns to pandas `category`
- Monitor validation performance during training
- Use early stopping
- Enable imbalance handling (`is_unbalance=True`)

LightGBM fits this use case well because it handles large mixed-type tabular data and non-linear interactions efficiently.

### 2. Parameter Choices and Tuning Strategy
A tuned parameter set is used (learning rate, tree size/depth, regularization, feature and bagging fractions, and binning), followed by threshold optimization on validation predictions.

Threshold optimization process:
- Evaluate thresholds from `0.01` to `0.99`
- Compute F1, precision, recall, and accuracy for each threshold
- Select the threshold with best F1

This separates ranking quality (AUC) from operational decision quality (threshold-dependent metrics).

### 3. Test Inference and Output
The final model predicts fraud probabilities on processed test features and writes:
- `data/submissions.csv`

Output schema:
- `TransactionID`
- `isFraud` (predicted probability)

Probability outputs allow flexible downstream thresholding for different business policies.

## Evaluation

### Model Performance Evaluation
Evaluation is multi-perspective because fraud modeling cannot be judged by accuracy alone.

1. ROC curve  
![ROC curve](figures/eval_roc_curve.png)

The ROC curves for both classes are around `0.97`, indicating that the model has high accuracy, but accuracy alone is not sufficient as the dataset is highly imbalanced. A dumb model that always predicts `is_fraud = 0` will also achieve a high accuracy score. Thus, other metrics are required.

2. Confusion matrix  
![Confusion matrix](figures/eval_confusion_matrix.png)

At the default threshold (`0.5`), the model predicts:
- True negatives: `113,798`
- False positives: `177`
- False negatives: `1,071`
- True positives: `3,062`
- Accuracy: `0.99`
- Precision (fraud class): `0.95`
- Recall (fraud class): `0.74`

This shows excellent control of false positives, with the main tradeoff being missed fraud cases.

3. Precision-recall curve  
![Precision-recall curve](figures/eval_precision_recall_curve.png)

The PR area for class 1 is `0.875`, which indicates strong minority-class performance across thresholds. In practice, this means the model can maintain high precision while recovering a large portion of fraud cases, depending on the chosen threshold.

4. Calibration curve  
![Calibration curve](figures/eval_calibration_curve.png)

The curve is reasonably close to the diagonal at higher probability ranges, but deviates in lower-mid ranges. This suggests score ordering is strong, while probability calibration could still be improved if exact risk probabilities are required.

5. Feature importance (gain)  
![Feature importance](figures/eval_feature_importance_gain.png)

Most of the top 20 features are engineered features (for example `card1_addr1`, `card2_addr1`, `card1_p_emaildomain`, `r_emaildomain_amt_mean_7d`, `d_sum`, `d2_log`, `m_missing_count`, `card1_card2`). This highlights that feature engineering is a primary driver of performance in this project.

### Top 10 Threshold Candidates (Validation)
| Threshold | F1 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|
| 0.25 | 0.837951 | 0.911054 | 0.775708 | 0.989501 |
| 0.24 | 0.837221 | 0.907345 | 0.777159 | 0.989425 |
| 0.27 | 0.837026 | 0.913566 | 0.772320 | 0.989476 |
| 0.26 | 0.836892 | 0.912571 | 0.772804 | 0.989459 |
| 0.20 | 0.836772 | 0.895667 | 0.785144 | 0.989281 |
| 0.21 | 0.836698 | 0.899305 | 0.782241 | 0.989315 |
| 0.22 | 0.836467 | 0.901342 | 0.780305 | 0.989323 |
| 0.31 | 0.836215 | 0.919861 | 0.766513 | 0.989493 |
| 0.33 | 0.836181 | 0.923640 | 0.763852 | 0.989527 |
| 0.32 | 0.836176 | 0.921866 | 0.765062 | 0.989510 |

The best F1 is achieved at threshold `0.25`, which improves fraud recall compared with the default `0.5` threshold while maintaining high precision.

### Classification Report at Best Threshold (`0.25`)
| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0.0 | 0.99 | 1.00 | 0.99 | 113975 |
| 1.0 | 0.91 | 0.78 | 0.84 | 4133 |
| Accuracy | - | - | 0.99 | 118108 |
| Macro avg | 0.95 | 0.89 | 0.92 | 118108 |
| Weighted avg | 0.99 | 0.99 | 0.99 | 118108 |

## Reproducibility Notes
- Main workflow is implemented in `training.ipynb`.
- Processed intermediate datasets are persisted in `data/*.pkl`.
- Final submission artifact is `data/submissions.csv`.
- Source datasets can be downloaded from the Kaggle IEEE-CIS competition page: https://www.kaggle.com/competitions/ieee-fraud-detection/overview

## Limitations and Next Steps
1. Replace the single split with time-aware cross-validation to get more stable estimates of model generalization.
2. Run systematic hyperparameter optimization (for example with Optuna) across a wider search space.
3. Compare additional gradient-boosting models (for example CatBoost, XGBoost) and test simple ensembles.
4. Improve imbalance handling with alternatives to `is_unbalance` (for example class weights tuning or focal-loss-style objectives if supported).
5. Expand feature engineering with targeted interaction discovery and selective pruning of weak engineered features.
6. Apply more rigorous feature selection using gain/SHAP stability across folds to reduce noise and overfitting.
7. Add stricter leakage checks for all time-derived and rolling-window features.
8. Improve probability calibration (Platt scaling or isotonic) and reassess threshold quality after calibration.
9. Optimize threshold selection against explicit business cost matrices, not only F1.
10. Run controlled ablation studies to quantify the contribution of each feature family (`V*`, velocity, email/card interactions, etc.).
