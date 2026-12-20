# CodGen Machine Learning Virtual Internship (Capstone Portfolio)

Repository containing the complete, end-to-end weekly projects, research notebooks, and the final capstone machine learning system developed during the **CodGen Machine Learning Virtual Internship Program** (October – November 2026).

---

## 📌 Internship Program Roadmap & Milestones

| Week | Milestone | Project Domain & Focus | Primary Deliverables | Status |
| :---: | :--- | :--- | :--- | :---: |
| **Week 1** | **Data Exploration & Preprocessing** | Titanic Survival: Missing data imputation, categorical encoding, EDA, Seaborn visualisations | [`Rinitesh_Week1_MLInternship.ipynb`](./Rinitesh_Week1_MLInternship.ipynb) | ✅ Completed |
| **Week 2** | **Supervised Learning — Classification** | Titanic Survival: Stratified train-test split, Logistic Regression, Decision Trees, Random Forests, Confusion Matrices | [`Rinitesh_Week2_MLInternship.ipynb`](./Rinitesh_Week2_MLInternship.ipynb) | ✅ Completed |
| **Week 3** | **Feature Engineering & Optimization** | Titanic Survival: Gini feature importance, StandardScaler, GridSearchCV tuning, 5-Fold Cross-Validation | [`Rinitesh_Week3_MLInternship.ipynb`](./Rinitesh_Week3_MLInternship.ipynb) | ✅ Completed |
| **Week 4** | **Final Capstone Project** | **Cardiovascular Disease Detection:** End-to-End Clinical ML Pipeline, Explainable AI (SHAP), Ensembling, Executive PDF Report & Streamlit Web Deployment | [`Rinitesh_FinalProject_MLInternship.ipynb`](./Rinitesh_FinalProject_MLInternship.ipynb)<br>[`Rinitesh_FinalProject_Report.pdf`](./Rinitesh_FinalProject_Report.pdf)<br>[`app.py`](./app.py) | 🏆 Completed |

---

## 🏆 Week 4 Final Project: Production-Grade Clinical ML Pipeline
### *Cardiovascular Disease Risk Stratification & Explainable AI (XAI) System*

### 1. Executive Summary & Problem Formulation
- **Clinical Motivation:** Cardiovascular disease (CVD) is the leading cause of global mortality (~17.9M deaths/year). Early detection using routine, non-invasive indicators allows physicians to intervene before irreversible cardiac damage occurs.
- **Dataset:** **UCI Heart Disease (Cleveland Clinical) Dataset** ($N = 303$ patients, 14 diagnostic clinical attributes including hemodynamic, electrocardiographic, and fluoroscopic metrics).
- **Core Optimization Objective:** In healthcare diagnostics, **Recall (Sensitivity)** is prioritized over raw precision—failing to detect an affected patient (**False Negative**) can be fatal, whereas a **False Positive** merely triggers non-invasive follow-up.

---

### 2. Domain-Driven Feature Engineering & Leakage-Free Pipelines
1. **Chronotropic Heart Rate Deficit (`max_hr_deficit`):**  
   $$\text{max\_hr\_deficit} = (220 - \text{age}) - \text{thalach}$$  
   Quantifies **chronotropic incompetence**—the inability of the heart to increase its rate commensurate with physical exertion.
2. **Vascular Arterial Stress Index (`bp_chol_index`):**  
   $$\text{bp\_chol\_index} = \frac{\text{trestbps} \times \text{chol}}{1000}$$  
   Reflects compounding hypertensive and hypercholesterolemic vascular strain.
3. **Leakage-Free Architecture:** Nominal features (`cp`, `restecg`, `slope`, `thal`) were One-Hot Encoded (`drop_first=True`). All transformations are encapsulated within Scikit-Learn `ColumnTransformer` and `Pipeline` objects, guaranteeing 100% prevention of data leakage during cross-validation.

---

### 3. Model Performance & Comparative Benchmark

| Model Architecture | Test Accuracy | Precision | Recall (Sensitivity) | F1-Score | ROC-AUC | Clinical Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** 🏆 | **83.61%** | **0.8108** | **0.9091** | **0.8571** | **0.8831** | **Clinical Champion (Lowest False Negatives)** |
| **Soft-Voting Ensemble (LR + RF + SVM)** 🌟 | **81.97%** | **0.8056** | **0.8788** | **0.8406** | **0.9058** | **Peak Discriminative Power (Top ROC-AUC)** |
| **Tuned Random Forest (GridSearchCV)** | 80.33% | 0.7838 | 0.8788 | 0.8286 | 0.9048 | Regularized Tree Ensemble |
| **Support Vector Machine (RBF)** | 83.61% | 0.8108 | 0.9091 | 0.8571 | 0.8918 | High Sensitivity Non-Linear Baseline |
| **Gradient Boosting Classifier** | 72.13% | 0.7105 | 0.8182 | 0.7606 | 0.8463 | Slower convergence on small clinical cohort |

- **Clinical Champion:** **Logistic Regression** correctly identified **30 out of 33 diseased patients (90.91% Recall)** with only 3 false negatives.
- **Top Discrimination:** **Soft-Voting Ensemble** achieved the peak **ROC-AUC of 0.9058** by blending linear log-odds, bagged tree splits, and RBF kernel margins.
- **Threshold Calibration:** Lowering the operational threshold to $p \ge 0.40$ raises Sensitivity from **90.9% to 93.9%** (detecting 31 of 33 diseased cases), saving lives in high-risk screening.

---

### 4. Explainable AI (XAI) with SHAP
- **Global Feature Impact:** SHAP beeswarm summary plots reveal that **exercise ST depression (`oldpeak`)**, **exercise-induced angina (`exang`)**, and **elevated chronotropic deficit (`max_hr_deficit`)** are the strongest positive contributors to cardiac disease probability.
- **Local Interpretability:** Patient-level SHAP waterfall breakdowns enable clinicians to explain exact physiological risk factors directly to individual patients.

---

### 5. Interactive Web Application (Streamlit Deployment — Bonus Task 6)

An interactive clinical web app was built in [`app.py`](./app.py) allowing doctors and patients to enter vitals and receive instantaneous risk stratification:

```bash
# Launch the Streamlit Web Application
streamlit run app.py
```

**Features included:**
- Dual screening modes: **Standard Clinical Mode ($p \ge 0.50$)** vs. **High-Sensitivity Screening Mode ($p \ge 0.40$, 93.9% Recall)**.
- Automated calculation of engineered metrics (`max_hr_deficit`, `bp_chol_index`).
- Quick-evaluation presets: *"Healthy Low-Risk Patient"* vs. *"High-Risk Cardiac Patient"*.
- Real-time probability gauge and personalized diagnostic factor breakdown.
- Built-in Enterprise Diagnostics tab displaying ROC curves, Precision-Recall curves, and SHAP summary plots in the browser.

---

## 📂 Complete Project Repository Structure

```
├── Rinitesh_FinalProject_MLInternship.ipynb # Week 4 Executed Capstone Notebook (All outputs & 8 charts embedded)
├── Rinitesh_FinalProject_Report.pdf        # Week 4 Publication-Quality 2-Page Executive PDF Report
├── app.py                                   # Week 4 Interactive Streamlit Diagnostic Web Application
├── heart_disease.csv                        # Week 4 UCI Cleveland Clinical Dataset
├── heart_disease_pipeline.pkl               # Serialized Production End-to-End Pipeline
├── heart_disease_model.pkl                  # Serialized Champion Model
├── heart_disease_scaler.pkl                 # Serialized ColumnTransformer
├── model_feature_names.pkl                  # Serialized Feature Schema
├── build_and_execute_final_project.py       # Week 4 Automated Generator & Verification Engine
├── generate_pdf_report.py                   # Week 4 ReportLab PDF Compilation Pipeline
│
├── Rinitesh_Week3_MLInternship.ipynb       # Week 3 Executed Notebook (Scaling, GridSearchCV, CV)
├── build_and_execute_week3_notebook.py     # Week 3 Pipeline Engine
│
├── Rinitesh_Week2_MLInternship.ipynb       # Week 2 Executed Notebook (Baseline Models & Heatmaps)
├── build_and_execute_week2_notebook.py     # Week 2 Pipeline Engine
│
├── Rinitesh_Week1_MLInternship.ipynb       # Week 1 Executed Notebook (EDA & Preprocessing)
├── build_and_execute_notebook.py           # Week 1 Pipeline Engine
├── titanic.csv                             # Weeks 1–3 Dataset
│
├── CodGen_Week1_ML_Task.pdf                # Official Internship Task Guidelines
├── .gitignore                              # Git exclusion rules
└── README.md                               # Capstone Portfolio Documentation
```

---

## 🛠️ Complete Tech Stack
- **Programming Language:** Python 3.12
- **Data Manipulation & Math:** Pandas, NumPy
- **Machine Learning & Ensembling:** Scikit-Learn (`Pipeline`, `ColumnTransformer`, `VotingClassifier`, `LogisticRegression`, `RandomForestClassifier`, `SVC`, `GridSearchCV`, `StratifiedKFold`, `StandardScaler`, `OneHotEncoder`)
- **Explainable AI (XAI):** SHAP (SHapley Additive exPlanations)
- **Model Evaluation:** Scikit-Learn Metrics (`roc_curve`, `precision_recall_curve`, `roc_auc_score`, `confusion_matrix`, `classification_report`)
- **Visualization:** Seaborn, Matplotlib
- **Document Engineering:** ReportLab (Clean 2-page publication PDF compilation)
- **Interactive Web App:** Streamlit, Joblib

---

## 👤 Author
- **Name:** Rinitesh Singh
- **Internship:** CodGen Virtual Internship Program — Machine Learning (October – November 2026)
- **GitHub:** [github.com/Rinitesh/CodGen-ML-Internship](https://github.com/Rinitesh/CodGen-ML-Internship)

---

## 🤖 GenAI Extension: RAG Pipeline + LangChain AI Agent

An "Ask CardioCare" assistant built on top of the trained model ([`genai/`](./genai), [`pages/2_Ask_CardioCare.py`](./pages/2_Ask_CardioCare.py)):

- **RAG pipeline:** 5 knowledge documents (feature dictionary, model card, WHO CVD facts, BP/cholesterol ranges, exercise stress test markers) → 500-character chunks → `all-MiniLM-L6-v2` embeddings → **FAISS** vector database → top-3 semantic search with source citations.
- **AI agent (LangChain + LangGraph):** a local LLM (Ollama `qwen2.5:7b`) that chooses between three tools (`predict_risk` calls the trained pipeline, `search_knowledge` runs the RAG search, `dataset_stats` summarises the training data) and keeps conversation memory.
- **Evaluation:** 20 labelled questions. **Retrieval hit@3 = 100% (16/16)**. Tool-selection accuracy: `python genai/evaluate.py --agent`.

```bash
pip install -r genai/requirements-genai.txt
ollama pull qwen2.5:7b
python genai/build_index.py
python genai/evaluate.py --agent
streamlit run app.py
```
See [`genai/README_GENAI.md`](./genai/README_GENAI.md) for details.
