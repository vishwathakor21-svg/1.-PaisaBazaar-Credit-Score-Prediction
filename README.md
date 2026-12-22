# Credit Score Prediction Using Machine Learning

**Labmentix Machine Learning Internship Capstone Project**  
**Author:** Vishwa Thakor  
**Project Type:** Multi-Class Classification (`Good`, `Standard`, `Poor`)  
**Dataset:** Paisabazaar Customer Credit Score Dataset (`dataset-2.csv`)

---

## Project Overview

This project builds an end-to-end, leak-free Machine Learning classification pipeline to predict customer credit score categories (**Good**, **Standard**, **Poor**) for financial risk assessment and credit underwriting at Paisabazaar.

### Key Highlights
- **Zero Data Leakage:** Uses `GroupShuffleSplit` (80:20) and `StratifiedGroupKFold` grouped by `Customer_ID` so that all 8 monthly records of a customer stay strictly in either train (10,000 customers) or test (2,500 customers).
- **Comprehensive EDA & Statistical Testing:** 15 univariate, bivariate, and multivariate visualizations plus 3 formal hypothesis tests (Chi-Square & Kruskal-Wallis H tests, all $p < 0.001$).
- **Feature Engineering:** Adds domain-specific ratios (`Debt_to_Income_Ratio`, `EMI_to_Salary_Ratio`, `Loan_Types_Count`), all of which rank in the Top 15 features by Permutation Importance.
- **Model Comparison & Tuning:** Compares Logistic Regression, Random Forest, and Decision Tree classifiers using `GridSearchCV`.

---

## Dataset Information

- **File:** `dataset-2.csv`
- **Size:** 100,000 records × 28 columns (12,500 unique customers across 8 months)
- **Target Variable (`Credit_Score`):**
  - `Standard`: 53,174 (53.17%)
  - `Poor`: 28,998 (29.00%)
  - `Good`: 17,828 (17.83%)
- **Missing Values / Duplicates:** 0 missing values, 0 exact duplicate rows.

---

## Model Performance Summary (Held-Out Test Set)

| Model | Accuracy (%) | Precision (%) | Recall (%) | Weighted F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (Tuned)** | **69.83%** | **72.09%** | **69.83%** | **70.17%** |
| Logistic Regression (Tuned) | 66.52% | 70.07% | 66.52% | 66.90% |
| Decision Tree (Tuned) | 66.41% | 70.96% | 66.41% | 66.60% |

- **Selected Final Model:** `Random Forest (Tuned)` (`n_estimators=150`, `max_depth=None`, `min_samples_split=5`, `class_weight='balanced'`)
- **Saved Model Artifact:** `credit_score_prediction_model.pkl` (full Scikit-learn `Pipeline` including preprocessing)
- **Top 5 Predictive Features (Permutation Importance):** `Credit_Mix`, `Delay_from_due_date`, `Outstanding_Debt`, `Interest_Rate`, `Changed_Credit_Limit`

---

## Libraries Used

- `pandas`, `numpy`
- `matplotlib`, `seaborn`
- `scikit-learn` (`ColumnTransformer`, `Pipeline`, `RobustScaler`, `OneHotEncoder`, `GroupShuffleSplit`, `StratifiedGroupKFold`, `GridSearchCV`, `LogisticRegression`, `RandomForestClassifier`, `DecisionTreeClassifier`, `permutation_importance`)
- `scipy` (`chi2_contingency`, `kruskal`)
- `joblib`

---

## How to Execute

1. Open `Credit_Score_Prediction.ipynb` in Jupyter Notebook / JupyterLab / VS Code.
2. Ensure `dataset-2.csv` is in the same directory as the notebook.
3. Run all cells from top to bottom (`Kernel -> Restart & Run All`), or execute via CLI:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace Credit_Score_Prediction.ipynb
   ```
4. To load and run inference with the saved model:
   ```python
   import joblib
   model = joblib.load("credit_score_prediction_model.pkl")
   predictions = model.predict(X_new)
   ```

---

## Project Deliverables

1. `Credit_Score_Prediction.ipynb` — Complete, executed end-to-end Jupyter Notebook.
2. `Credit_Score_Prediction_Report.pdf` — Executive project report with visualizations and results.
3. `credit_score_prediction_model.pkl` — Serialized best-performing Random Forest pipeline.
4. `README.md` — Project documentation.
