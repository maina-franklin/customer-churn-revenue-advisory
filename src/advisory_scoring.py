import numpy as np
import pandas as pd


def assign_retention_tiers(
    churn_prob: np.ndarray,
    monthly_charges: pd.Series,
    prob_threshold: float = 0.50,
    high_value_quantile: float = 0.70,
) -> pd.DataFrame:
    """Map churn probabilities and billing value into Big 4-style advisory tiers."""
    charges = pd.Series(monthly_charges).reset_index(drop=True)
    probs = pd.Series(churn_prob, name="churn_probability").reset_index(drop=True)
    value_cutoff = float(charges.quantile(high_value_quantile))

    high_risk = probs >= prob_threshold
    high_value = charges >= value_cutoff

    conditions = [
        high_risk & high_value,
        high_risk & ~high_value,
        ~high_risk & high_value,
    ]
    choices = [
        "Tier 1: Immediate Outreach (High Risk / High Value)",
        "Tier 2: Automated Nudge (High Risk / Standard Value)",
        "Tier 3: Loyalty Maintenance (Low Risk / High Value)",
    ]
    actions = [
        "Account manager call + targeted contract-upgrade credit",
        "Low-cost SMS/app bundle or billing reminder",
        "Light annual check-in; avoid discounting",
    ]

    tier = np.select(conditions, choices, default="Tier 4: Monitor Only (Low Risk / Low Value)")
    action = np.select(conditions, actions, default="No intervention; protect campaign budget")

    return pd.DataFrame(
        {
            "churn_probability": probs,
            "monthly_charges": charges,
            "expected_monthly_revenue_at_risk": probs * charges,
            "advisory_tier": tier,
            "recommended_action": action,
        }
    )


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
    """Estimate campaign cost, retained revenue, and net ROI over a fixed horizon."""
    targeted = scored_df[scored_df["advisory_tier"].isin(target_tiers)]
    n_targeted = float(len(targeted))
    campaign_cost = n_targeted * cost_per_contact
    monthly_revenue_saved = float(targeted["expected_monthly_revenue_at_risk"].sum()) * save_rate
    horizon_revenue_saved = monthly_revenue_saved * horizon_months
    net_benefit = horizon_revenue_saved - campaign_cost
    roi_ratio = (net_benefit / campaign_cost) if campaign_cost > 0 else 0.0

    return {
        "targeted_customers": n_targeted,
        "campaign_cost": round(campaign_cost, 2),
        "monthly_revenue_saved": round(monthly_revenue_saved, 2),
        "horizon_revenue_saved": round(horizon_revenue_saved, 2),
        "net_benefit": round(net_benefit, 2),
        "roi_multiple": round(roi_ratio, 2),
    }
