# Exercise stress test markers
Sources: UCI Heart Disease dataset description, https://archive.ics.uci.edu/dataset/45/heart+disease ;
general cardiology references on exercise ECG testing.
(Summary written in my own words. Relates to `thalach`, `exang`, `oldpeak`, `slope` and `max_hr_deficit`.)

## The test
The patient walks on a treadmill with increasing effort while the ECG and heart rate are recorded. Reduced blood flow to the heart muscle (ischaemia) often shows only under exertion.

## Maximum heart rate and chronotropic incompetence
The age-predicted maximum heart rate is commonly estimated as 220 minus age. Failing to reach about 85% of it during a full-effort test is called chronotropic incompetence and is linked to higher cardiovascular risk. `thalach` is the peak rate achieved, and `max_hr_deficit` = (220 - age) - thalach measures how far short the patient fell.

## ST depression (oldpeak) and slope
- `oldpeak` is ST-segment depression during exercise compared with rest, in millimetres. Horizontal or downsloping depression of 1 mm or more is the classic sign of ischaemia; larger values suggest more severe disease.
- `slope` describes the ST segment at peak exercise. Upsloping is usually the least worrying; flat and downsloping are more suggestive of coronary artery disease.

## Exercise-induced angina (exang)
Chest pain brought on by the exercise test (`exang` = 1) is another sign that the heart muscle is not getting enough blood under load.

## Other dataset markers
- `ca`: number of major vessels (0 to 3) seen narrowed by fluoroscopy; more vessels means more disease.
- `thal`: result of the thallium stress scan (normal, fixed defect or reversible defect). A reversible defect means a region of muscle loses blood flow only under stress.

## About the dataset
The Cleveland subset of the UCI Heart Disease database (303 patients, collected at the Cleveland Clinic Foundation) is the version used in most machine learning studies. The original label measured the degree of narrowing; most work, including this project, turns it into a binary target (disease present or absent).
