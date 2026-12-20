# Blood pressure and cholesterol reference ranges
Sources: American Heart Association, https://www.heart.org/en/health-topics/high-blood-pressure/understanding-blood-pressure-readings ;
NHLBI / NCEP ATP III cholesterol guidelines, https://www.nhlbi.nih.gov/health/blood-cholesterol
(Summary written in my own words. Relates to the `trestbps` and `chol` features.)

## Blood pressure categories (adults, mm Hg)
- Normal: systolic below 120 and diastolic below 80.
- Elevated: systolic 120 to 129 and diastolic below 80.
- Hypertension stage 1: systolic 130 to 139 or diastolic 80 to 89.
- Hypertension stage 2: systolic 140 or higher or diastolic 90 or higher.
- Hypertensive crisis: systolic above 180 and/or diastolic above 120; needs urgent care.

The dataset's `trestbps` is the resting systolic pressure on admission, so a value of 145 falls in stage 2 hypertension.

## Total cholesterol (mg/dl)
- Desirable: below 200.
- Borderline high: 200 to 239.
- High: 240 and above.

The dataset's `chol` is total serum cholesterol in mg/dl. LDL ("bad") cholesterol below 100 mg/dl is considered optimal; HDL ("good") cholesterol below 40 mg/dl is a risk factor and 60 mg/dl or more is protective. The dataset does not separate LDL and HDL.

## Why they matter together
High blood pressure and high cholesterol both damage artery walls and speed up atherosclerosis. Their effects add up, which is the idea behind the engineered `bp_chol_index` feature.
