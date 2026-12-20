# Model card: CardioCare AI heart disease risk model

## What it does
Predicts the probability that a patient has heart disease from 13 clinical features plus 2 engineered features. It is a screening aid for learning purposes, not a medical device.

## Data
Cleveland heart disease dataset, 303 patients. Stratified train/test split. All preprocessing (scaling, one-hot encoding) happens inside a scikit-learn ColumnTransformer pipeline fitted on training folds only, so there is no data leakage.

## Models compared
Five models were tuned with GridSearchCV and stratified 5-fold cross-validation. The champion saved in `heart_disease_pipeline.pkl` is Logistic Regression.

## Results
- Best ROC-AUC: 0.913.
- Decision threshold tuning: lowering the threshold from 0.50 to the screening threshold raised recall from 87.9% to 93.9%. The app offers a standard mode (0.50) and a screening mode (0.40).

## Explainability
SHAP values show which features push an individual prediction up or down.

## Limitations
- Small dataset (303 patients) from one hospital, so results may not generalise to other populations.
- Not validated clinically. Any output must be reviewed by a qualified doctor.
