# Customer Churn & Revenue-at-Risk Advisory

**Advisory Focus:** Translating subscription churn probabilities into prioritized retention tiers and campaign ROI for telecom, ISP, and retail banking portfolios.

## Executive Summary
Rather than stopping at model accuracy, this project treats churn as a capital allocation problem. Customers are ranked into four Risk x Billing Value tiers so retention spend goes to high-value accounts most likely to leave.

## Key Visuals
- `outputs/churn_by_contract.png` - Month-to-month contracts drive the sharpest attrition.
- `outputs/churn_by_tenure.png` - Early-lifecycle customers (`0-6m`) carry the highest exit risk.
- `outputs/revenue_at_risk_by_contract.png` - Concentration of lost monthly recurring charges.

## Advisory Recommendations
1. **Contract migration incentives (Tier 1):** Offer targeted annual/multi-month migration perks to high-bill month-to-month accounts before renewal friction builds.
2. **First-180-day onboarding check-ins:** Pair automated usage checks with proactive support during months `0-6`.
3. **Budget discipline (Tiers 3-4):** Avoid blanket discounts on low-risk customers; reserve human outreach for Tier 1.

## Reproduce Locally
```bash
# Place WA_Fn-UseC_-Telco-Customer-Churn.csv at data/churn_data.csv
python src/run_advisory.py
python app.py --port 8501