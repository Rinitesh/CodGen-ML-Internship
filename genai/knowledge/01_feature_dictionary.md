# Feature dictionary: Cleveland heart disease dataset (303 patients)

Each row is one patient. The target column is `target` (1 = heart disease present, 0 = absent).

## Raw clinical features
- **age**: age in years.
- **sex**: 1 = male, 0 = female.
- **cp**: chest pain type, coded 0 to 3 (typical angina, atypical angina, non-anginal pain, asymptomatic; check the app's encoding).
- **trestbps**: resting blood pressure in mm Hg, measured on admission.
- **chol**: serum cholesterol in mg/dl.
- **fbs**: fasting blood sugar above 120 mg/dl (1 = yes, 0 = no).
- **restecg**: resting electrocardiogram result, coded 0 to 2.
- **thalach**: maximum heart rate achieved during the exercise test.
- **exang**: exercise-induced angina (1 = yes, 0 = no).
- **oldpeak**: ST depression induced by exercise relative to rest.
- **slope**: slope of the peak exercise ST segment, coded 0 to 2.
- **ca**: number of major vessels (0 to 3) coloured by fluoroscopy.
- **thal**: thallium stress test result (coded category).

## Engineered features (added in the final project)
- **max_hr_deficit**: (220 - age) - thalach. How far the patient's peak heart rate falls below the age-predicted maximum.
- **bp_chol_index**: (trestbps x chol) / 1000. A combined blood-pressure and cholesterol load indicator.
