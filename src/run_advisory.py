from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.append(str(Path(".").resolve()))
from src.advisory_scoring import assign_retention_tiers, simulate_campaign_roi

df = pd.read_csv("data/churn_data.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
y = (df["Churn"].str.strip() == "Yes").astype(int)
X = df.drop(columns=["Churn", "customerID"], errors="ignore")

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, recall_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    cat_cols = [c for c in X.columns if c not in num_cols]
    prep = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    pipe = Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.50).astype(int)
    print(f"Model: LogisticRegression | ROC-AUC: {roc_auc_score(y_test, probs):.3f} | Churn Recall: {recall_score(y_test, preds):.3f}")
    charges_eval = X_test["MonthlyCharges"]
except ModuleNotFoundError:
    # Transparent fallback heuristic when scikit-learn could not finish installing
    contract_risk = X["Contract"].map({"Month-to-month": 0.40, "One year": 0.12, "Two year": 0.03}).fillna(0.20)
    tenure_risk = np.clip((24 - X["tenure"]) / 24, 0, 1) * 0.25
    charges_risk = np.clip((X["MonthlyCharges"] - 30) / 90, 0, 1) * 0.15
    probs = np.clip(contract_risk + tenure_risk + charges_risk, 0.02, 0.95)
    print("Model: Explainable Heuristic Fallback (scikit-learn not installed due to disk space)")
    charges_eval = X["MonthlyCharges"]

scored = assign_retention_tiers(churn_prob=probs, monthly_charges=charges_eval, prob_threshold=0.50)
roi = simulate_campaign_roi(scored, cost_per_contact=10.0, save_rate=0.25, horizon_months=6)

print("\nTier counts:")
print(scored["advisory_tier"].value_counts().to_string())
print("\n6-Month ROI Simulation:", roi)
scored.to_csv("outputs/test_cohort_scored.csv", index=False)
print("Wrote outputs/test_cohort_scored.csv")
