# Predicting Customer Churn in a Telecom Company Using Machine Learning

**Group 5 · Data Science (Senior B) · Final Project, Fall 2026**

We predict which telecom customers are likely to leave ("churn") so a retention team with a limited budget can contact the highest-risk customers first. The project follows the **OSEMN** workflow (Obtain, Scrub, Explore, Model, iNterpret) on the public IBM Telco Customer Churn dataset (7,043 customers, 21 columns).

## Key results

Three models were trained on an 80/20 stratified split and compared on the held-out test set (1,409 customers). Because missing a customer who is about to leave is the costliest mistake, the model was chosen by **recall on the churn class**.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression (selected)** | 0.738 | 0.504 | **0.783** | 0.614 | **0.841** |
| Decision Tree | 0.726 | 0.488 | 0.668 | 0.564 | 0.779 |
| Random Forest | 0.781 | 0.576 | 0.655 | 0.613 | 0.835 |

The selected Logistic Regression model finds about 78% of customers who actually churned. Month-to-month contracts, short tenure, fiber-optic internet and electronic-check payment are the strongest signals associated with churn.

## Repository contents

| Path | What it is |
|---|---|
| `Telecom_Churn_OSEMN.ipynb` | Main code: the full OSEMN notebook (load, clean, explore, train 3 models, evaluate, interpret) |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset: IBM Telco Customer Churn sample (7,043 rows) |
| `model/telecom_churn_best_pipeline.joblib` | Saved trained model (preprocessing + Logistic Regression) |
| `outputs/model_comparison_results.csv` | Test-set metrics for the three models |
| `outputs/ranked_churn_risk_test_set.csv` | 1,409 test customers ranked from highest to lowest churn risk |
| `prototype/churn_risk_scorer.html` | **Prototype app**: open in any web browser, enter a customer profile, get a churn-risk score and the factors behind it |
| `docs/Technical_Report.docx` | Technical report |
| `docs/paper_draft.docx` | Deliverable: conference-style paper |
| `docs/group_photo.jpeg` | Group photo |
| `Presentations/` | All presentations given during the semester (see below) |

### Presentations

| # | Presentation | Presenter |
|---|---|---|
| 1 | Project Pitch | Zulqarnain Syed Muhammad |
| 2 | Problem Definition | Machamasi Nirjala |
| 3 | Data Understanding | Ali Raza |
| 4 | Exploratory Analysis | Umer Adam |
| 5 | Data Preparation | Rabnawaz |
| 6 | Modeling Methodology | Nath Rashmi |
| 7 | Code Walkthrough | Chand Anup |
| 8 | Final Presentation | Bhat Bikram Singh |

## How to run

**Prototype:** download `prototype/churn_risk_scorer.html` and double-click it. It runs entirely in the browser; no installation needed.

**Notebook:**

```bash
git clone <this-repository-url>
cd Group5-Telecom-Churn-Prediction
pip install -r requirements.txt
jupyter notebook Telecom_Churn_OSEMN.ipynb
```

Then choose *Run All*. The notebook finds the dataset in `data/` automatically and rewrites the files in `outputs/` and `model/`.

**Using the saved model directly:**

```python
import joblib, pandas as pd
model = joblib.load("model/telecom_churn_best_pipeline.joblib")
customers = pd.read_csv("outputs/ranked_churn_risk_test_set.csv")
X = customers.drop(columns=["customerID", "Actual_Churn",
                            "Predicted_Churn_Probability", "Predicted_Churn"])
print(model.predict_proba(X)[:5, 1])   # churn probability of the first 5 customers
```

> The model was saved with **scikit-learn 1.7.2**. Other versions may fail to load it, so `requirements.txt` pins that version.

## Team (Group 5)

Bhat Bikram Singh (Leader-2317146) · Zulqarnain Syed Muhammad (2317463) · Ali Raza (2317462) · Chand Anup (2317173) · Machamasi Nirjala (2317137) · Nath Rashmi (2317127) · Umer Adam (2317464) · Rabnawaz (2317465)

## Data source and limitations

The dataset is IBM's public Telco Customer Churn teaching sample, not live company data. Results show association, not cause, and the model should be retrained on real, current data before any business use.
