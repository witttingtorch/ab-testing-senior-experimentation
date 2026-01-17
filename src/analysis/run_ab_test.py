
import pandas as pd
import numpy as np
from scipy import stats
import pymc as pm
import arviz as az

df = pd.read_csv("data/ab_data.csv")

control = df[df["variant"] == "A"]["converted"].values
treatment = df[df["variant"] == "B"]["converted"].values

# --------------------
# Frequentist Analysis
# --------------------
conv_control = control.mean()
conv_treatment = treatment.mean()
lift = conv_treatment - conv_control

z, p = stats.proportions_ztest(
    [treatment.sum(), control.sum()],
    [len(treatment), len(control)]
)

# --------------------
# Bayesian Analysis
# --------------------
with pm.Model() as model:
    theta_control = pm.Beta("theta_control", alpha=1, beta=1)
    theta_treatment = pm.Beta("theta_treatment", alpha=1, beta=1)

    pm.Binomial("obs_control", n=len(control), p=theta_control, observed=control.sum())
    pm.Binomial("obs_treatment", n=len(treatment), p=theta_treatment, observed=treatment.sum())

    delta = pm.Deterministic("delta", theta_treatment - theta_control)

    trace = pm.sample(2000, tune=1000, return_inferencedata=True, target_accept=0.95)

prob_b_beats_a = (trace.posterior["delta"] > 0).mean().item()

# --------------------
# Decision Summary
# --------------------
print("=== Frequentist Results ===")
print(f"Control CR: {conv_control:.3f}")
print(f"Treatment CR: {conv_treatment:.3f}")
print(f"Lift: {lift:.3f}")
print(f"P-value: {p:.4f}")

print("\n=== Bayesian Results ===")
print(f"P(Treatment > Control): {prob_b_beats_a:.3f}")
print(f"Expected Lift: {trace.posterior['delta'].mean().item():.4f}")

if prob_b_beats_a > 0.95:
    print("\nDecision: Ship treatment (high confidence).")
elif prob_b_beats_a > 0.8:
    print("\nDecision: Consider shipping with monitoring.")
else:
    print("\nDecision: Do not ship.")
