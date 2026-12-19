from __future__ import annotations

import argparse
import html
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.advisory_scoring import assign_retention_tiers, simulate_campaign_roi
except ImportError:
    def assign_retention_tiers(
        churn_prob: np.ndarray,
        monthly_charges: pd.Series,
        prob_threshold: float = 0.50,
        high_value_quantile: float = 0.70,
    ) -> pd.DataFrame:
        charges = pd.Series(monthly_charges).reset_index(drop=True)
        probs = pd.Series(churn_prob, name="churn_probability").reset_index(drop=True)
        cutoff = float(charges.quantile(high_value_quantile))
        high_risk = probs >= prob_threshold
        high_value = charges >= cutoff
        tier = np.select(
            [high_risk & high_value, high_risk & ~high_value, ~high_risk & high_value],
            [
                "Tier 1: Immediate Outreach (High Risk / High Value)",
                "Tier 2: Automated Nudge (High Risk / Standard Value)",
                "Tier 3: Loyalty Maintenance (Low Risk / High Value)",
            ],
            default="Tier 4: Monitor Only (Low Risk / Low Value)",
        )
        action = np.select(
            [high_risk & high_value, high_risk & ~high_value, ~high_risk & high_value],
            [
                "Account manager call + targeted contract-upgrade credit",
                "Low-cost SMS/app bundle or billing reminder",
                "Light annual check-in; avoid discounting",
            ],
            default="No intervention; protect campaign budget",
        )
        return pd.DataFrame({
            "churn_probability": probs,
            "monthly_charges": charges,
            "expected_monthly_revenue_at_risk": probs * charges,
            "advisory_tier": tier,
            "recommended_action": action,
        })

    def simulate_campaign_roi(
        scored_df: pd.DataFrame,
        target_tiers: tuple[str, ...] = (
            "Tier 1: Immediate Outreach (High Risk / High Value)",
            "Tier 2: Automated Nudge (High Risk / Standard Value)",
        ),
        cost_per_contact: float = 10.0,
        save_rate: float = 0.25,
        horizon_months: int = 6,
    ) -> dict[str, float]:
        targeted = scored_df[scored_df["advisory_tier"].isin(target_tiers)]
        n_targeted = float(len(targeted))
        campaign_cost = n_targeted * cost_per_contact
        monthly_saved = float(targeted["expected_monthly_revenue_at_risk"].sum()) * save_rate
        horizon_saved = monthly_saved * horizon_months
        net_benefit = horizon_saved - campaign_cost
        roi_multiple = (net_benefit / campaign_cost) if campaign_cost > 0 else 0.0
        return {
            "targeted_customers": n_targeted,
            "campaign_cost": round(campaign_cost, 2),
            "monthly_revenue_saved": round(monthly_saved, 2),
            "horizon_revenue_saved": round(horizon_saved, 2),
            "net_benefit": round(net_benefit, 2),
            "roi_multiple": round(roi_multiple, 2),
        }


def load_portfolio_data() -> pd.DataFrame:
    for candidate in (ROOT / "data" / "churn_data.csv", ROOT / "WA_Fn-UseC_-Telco-Customer-Churn.csv"):
        if candidate.exists():
            df = pd.read_csv(candidate)
            df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
            df["Churn_Flag"] = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
            return df

    rng = np.random.default_rng(42)
    n = 600
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    tenure = rng.integers(0, 72, n)
    monthly = np.round(rng.uniform(25.0, 115.0, n), 2)
    prob = np.where(contract == "Month-to-month", 0.45, np.where(contract == "One year", 0.16, 0.06))
    churn_flag = (rng.random(n) < prob).astype(int)
    return pd.DataFrame({
        "customerID": [f"DEMO-{i:04d}" for i in range(n)],
        "Contract": contract,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": np.round(tenure * monthly, 2),
        "Churn_Flag": churn_flag,
    })


def score_cohort(
    df: pd.DataFrame,
    prob_threshold: float,
    high_value_quantile: float,
    cost_per_contact: float,
    save_rate: float,
    horizon_months: int,
) -> dict:
    contract_risk = (
        df["Contract"]
        .map({"Month-to-month": 0.42, "One year": 0.12, "Two year": 0.04})
        .fillna(0.20)
    )
    tenure_risk = np.clip((24.0 - df["tenure"]) / 24.0, 0.0, 1.0) * 0.25
    charges_risk = np.clip((df["MonthlyCharges"] - 30.0) / 90.0, 0.0, 1.0) * 0.15
    probs = np.clip(contract_risk + tenure_risk + charges_risk, 0.02, 0.95).to_numpy()

    scored = assign_retention_tiers(
        churn_prob=probs,
        monthly_charges=df["MonthlyCharges"],
        prob_threshold=prob_threshold,
        high_value_quantile=high_value_quantile,
    )
    scored["Contract"] = df["Contract"].reset_index(drop=True)
    scored["tenure"] = df["tenure"].reset_index(drop=True)

    roi = simulate_campaign_roi(
        scored,
        cost_per_contact=cost_per_contact,
        save_rate=save_rate,
        horizon_months=horizon_months,
    )
    return {
        "rows": int(len(df)),
        "baseline_churn_rate": round(float(df["Churn_Flag"].mean()) * 100, 2),
        "baseline_lost_mrr": round(float(df.loc[df["Churn_Flag"] == 1, "MonthlyCharges"].sum()), 2),
        "roi": roi,
        "tier_counts": scored["advisory_tier"].value_counts().to_dict(),
        "top_accounts": (
            scored.sort_values("expected_monthly_revenue_at_risk", ascending=False)
            .head(10)
            .to_dict(orient="records")
        ),
    }


def render_html(params: dict, payload: dict) -> str:
    roi = payload["roi"]
    tier_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td>{v}</td></tr>"
        for k, v in payload["tier_counts"].items()
    )
    top_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(r['Contract']))}</td>"
        f"<td>{int(r['tenure'])}m</td>"
        f"<td>{r['monthly_charges']:.2f}</td>"
        f"<td>{r['churn_probability']:.1%}</td>"
        f"<td>{r['expected_monthly_revenue_at_risk']:.2f}</td>"
        f"<td>{html.escape(r['advisory_tier'])}</td>"
        "</tr>"
        for r in payload["top_accounts"]
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Churn Advisory Simulator</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1rem; margin: 1rem 0; }}
    .card {{ background: #1e293b; padding: 1rem; border-radius: 10px; border: 1px solid #334155; }}
    .kpi {{ font-size: 1.4rem; font-weight: 700; color: #38bdf8; }}
    form {{ display: flex; flex-wrap: wrap; gap: 1rem; align-items: end; background: #1e293b; padding: 1rem; border-radius: 10px; }}
    label {{ display: flex; flex-direction: column; font-size: 0.85rem; gap: 0.25rem; }}
    input, button {{ padding: 0.45rem 0.7rem; border-radius: 6px; border: 1px solid #475569; }}
    button {{ background: #0284c7; color: #fff; font-weight: 600; cursor: pointer; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; font-size: 0.9rem; }}
    th, td {{ padding: 0.5rem; border-bottom: 1px solid #334155; text-align: left; }}
  </style>
</head>
<body>
  <h1>Customer Churn &amp; Revenue-at-Risk Advisory Demo</h1>
  <p>Rows: <strong>{payload['rows']:,}</strong> | Churn: <strong>{payload['baseline_churn_rate']}%</strong> | Lost MRR: <strong>{payload['baseline_lost_mrr']:,.2f}</strong></p>
  <form method="get" action="/">
    <label>Threshold<input name="threshold" type="number" step="0.05" value="{params['threshold']}"></label>
    <label>Quantile<input name="quantile" type="number" step="0.05" value="{params['quantile']}"></label>
    <label>Cost/Contact<input name="cost" type="number" step="1" value="{params['cost']}"></label>
    <label>Save Rate<input name="save_rate" type="number" step="0.05" value="{params['save_rate']}"></label>
    <label>Horizon<input name="horizon" type="number" step="1" value="{params['horizon']}"></label>
    <button type="submit">Simulate ROI</button>
  </form>
  <div class="grid">
    <div class="card"><div>Targeted</div><div class="kpi">{int(roi['targeted_customers']):,}</div></div>
    <div class="card"><div>Cost</div><div class="kpi">{roi['campaign_cost']:,.2f}</div></div>
    <div class="card"><div>Saved</div><div class="kpi">{roi['horizon_revenue_saved']:,.2f}</div></div>
    <div class="card"><div>Net</div><div class="kpi">{roi['net_benefit']:,.2f}</div></div>
    <div class="card"><div>ROI</div><div class="kpi">{roi['roi_multiple']}x</div></div>
  </div>
  <h2>Tier Distribution</h2>
  <table><thead><tr><th>Tier</th><th>Customers</th></tr></thead><tbody>{tier_rows}</tbody></table>
  <h2>