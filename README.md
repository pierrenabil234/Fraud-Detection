# Credit Card Fraud Detection

A Jupyter notebook that explores the well-known credit card fraud dataset and builds classifiers to detect fraudulent transactions. It covers data cleaning, exploratory analysis, preprocessing, handling extreme class imbalance, model tuning with Optuna, and decision-threshold selection.

## Dataset

The notebook uses the public Kaggle credit card fraud dataset (`creditcard.csv`, 284,807 transactions made by European cardholders), which is not included in this repository.

- `V1` to `V28`: anonymised features produced by PCA (no further detail is available for confidentiality reasons)
- `Time`: seconds elapsed since the first transaction in the dataset
- `Amount`: transaction amount
- `Class`: the target, `1` for fraud and `0` for legitimate

The data is highly imbalanced: only 492 transactions are fraud, about 0.17% of the total.

## What the notebook does

1. **Data checks**: looks for missing values and invalid entries, and finds and drops 1,081 exact duplicate rows.
2. **Exploratory analysis**
   - `Amount` is heavily right-skewed, and classes separate better on a log scale.
   - A new `Hour` feature (hour of day derived from `Time`) shows fraud is more common at night, with spikes around 2 am and 4 am.
   - `V14`, `V17`, `V12` and `V10` have the strongest negative correlation with fraud. Other `V` features are ranked by ROC-AUC separation.
   - IQR-based outlier analysis shows that unusual values in many `V` features are a strong fraud signal, so outliers are deliberately **not** removed or clipped.
3. **Preprocessing**: a scikit-learn `ColumnTransformer` that applies `log1p` + `StandardScaler` to `Amount`, cyclic sine/cosine encoding to `Hour`, and passes `V1` to `V28` through unchanged. `Time` is dropped. All transformers are fit on the training set only.
4. **Data split**: stratified 70% train, 15% validation, 15% test.
5. **Imbalance strategies compared** (on logistic regression): no sampling, balanced class weights, random undersampling and SMOTE.
6. **Models**
   - Logistic regression (baseline, then tuned with Optuna)
   - Random forest (base, then tuned with Optuna)
   - XGBoost, plus an XGBoost + random forest ensemble
7. **Threshold tuning**: precision, recall, F1 and F2 are swept across decision thresholds on the validation set, and the chosen threshold is applied once to the test set.
8. **Evaluation**: because of the imbalance, models are compared mainly with average precision (area under the precision-recall curve), alongside ROC-AUC, confusion matrices and classification reports.

## Key findings from the notebook

- Resampling and class weights greatly increased logistic regression recall but cost a lot of precision. Plain logistic regression with a tuned threshold was the better trade-off.
- The Optuna-tuned logistic regression did not beat the baseline.
- Random forest beat logistic regression, and the tuned and base forests performed very similarly.
- The top five random forest features (`V17`, `V12`, `V14`, `V11`, `V10`) account for about 56% of total feature importance, which matches the EDA.
- Random forest at the default 0.5 threshold had high precision but low recall. Lowering the threshold to around 0.4 gave the most balanced result, with a validation F1 of about 0.85 in the notebook's notes.

Run the notebook to reproduce the exact figures and plots.



## Notes

- Fraud is rare, so accuracy is misleading here. Judge models by precision, recall, F1 and average precision.
- The right threshold depends on the cost of missed fraud versus false alarms, so adjust it for your use case.
- The dataset is anonymised and from a single period, so these results are a demonstration and not a production-ready fraud system.
