#!/usr/bin/env python3
"""
Demographic analysis: Age (t-test) and Sex distribution (chi-squared test)
for PD handwriting biomarker study

Participant data are not part of this repository. Pass a CSV file with one
row per participant and the following columns:

    group : CTL or PD
    sex   : M or F
    age   : age in years

Usage:
    python demographic_analysis.py --csv /path/to/demographics.csv
"""

import argparse
import csv

import numpy as np
from scipy import stats


def load_demographics(csv_path):
    """Read the participant table and return (ctl_sex, ctl_age, pd_sex, pd_age)."""
    sex = {"CTL": [], "PD": []}
    age = {"CTL": [], "PD": []}

    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = {(c or "").strip().lower() for c in (reader.fieldnames or [])}
        missing = {"group", "sex", "age"} - columns
        if missing:
            raise SystemExit(f"{csv_path}: missing column(s): {', '.join(sorted(missing))}")

        for line_no, row in enumerate(reader, start=2):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            group = row["group"].upper()
            s = row["sex"].upper()
            if group not in sex:
                raise SystemExit(f"{csv_path}:{line_no}: group must be CTL or PD, got '{row['group']}'")
            if s not in ("M", "F"):
                raise SystemExit(f"{csv_path}:{line_no}: sex must be M or F, got '{row['sex']}'")
            try:
                a = int(row["age"])
            except ValueError:
                try:
                    a = float(row["age"])
                except ValueError:
                    raise SystemExit(f"{csv_path}:{line_no}: age must be a number, got '{row['age']}'")
            sex[group].append(s)
            age[group].append(a)

    for group in sex:
        if not age[group]:
            raise SystemExit(f"{csv_path}: no rows found for group {group}")

    return sex["CTL"], age["CTL"], sex["PD"], age["PD"]


parser = argparse.ArgumentParser(description="Age and sex comparison between CTL and PD groups")
parser.add_argument("--csv", required=True, help="CSV file with the columns group, sex, age (one row per participant)")
args = parser.parse_args()

# ============================================================
# Data
# ============================================================
ctl_sex, ctl_age, pd_sex, pd_age = load_demographics(args.csv)

# ============================================================
# 1. Basic demographics
# ============================================================
print("=" * 60)
print("DEMOGRAPHIC SUMMARY")
print("=" * 60)

ctl_m = ctl_sex.count('M')
ctl_f = ctl_sex.count('F')
pd_m = pd_sex.count('M')
pd_f = pd_sex.count('F')

print(f"\nCTL (n={len(ctl_age)}): Male={ctl_m}, Female={ctl_f}")
print(f"  Age: mean={np.mean(ctl_age):.2f}, SD={np.std(ctl_age, ddof=1):.2f}, "
      f"range={np.min(ctl_age)}–{np.max(ctl_age)}")

print(f"\nPD  (n={len(pd_age)}): Male={pd_m}, Female={pd_f}")
print(f"  Age: mean={np.mean(pd_age):.2f}, SD={np.std(pd_age, ddof=1):.2f}, "
      f"range={np.min(pd_age)}–{np.max(pd_age)}")

# ============================================================
# 2. Age comparison: Independent-samples t-test
# ============================================================
print("\n" + "=" * 60)
print("AGE COMPARISON: Independent-samples t-test")
print("=" * 60)

# Check normality (Shapiro-Wilk)
sw_ctl, p_sw_ctl = stats.shapiro(ctl_age)
sw_pd, p_sw_pd = stats.shapiro(pd_age)
print(f"\nNormality check (Shapiro-Wilk):")
print(f"  CTL: W={sw_ctl:.4f}, p={p_sw_ctl:.4f} {'(normal)' if p_sw_ctl > 0.05 else '(non-normal)'}")
print(f"  PD:  W={sw_pd:.4f}, p={p_sw_pd:.4f} {'(normal)' if p_sw_pd > 0.05 else '(non-normal)'}")

# Check equal variance (Levene's test)
lev_stat, p_lev = stats.levene(ctl_age, pd_age)
print(f"\nEqual variance check (Levene's test):")
print(f"  F={lev_stat:.4f}, p={p_lev:.4f} {'(equal)' if p_lev > 0.05 else '(unequal)'}")

# t-test (equal variance assumed)
t_eq, p_t_eq = stats.ttest_ind(ctl_age, pd_age, equal_var=True)
print(f"\nt-test (equal variance assumed):")
print(f"  t = {t_eq:.4f}, df = {len(ctl_age)+len(pd_age)-2}, p = {p_t_eq:.4f}")

# t-test (Welch's, equal variance not assumed)
t_welch, p_t_welch = stats.ttest_ind(ctl_age, pd_age, equal_var=False)
print(f"\nt-test (Welch's):")
print(f"  t = {t_welch:.4f}, p = {p_t_welch:.4f}")

# Mann-Whitney U (non-parametric alternative)
u_stat, p_u = stats.mannwhitneyu(ctl_age, pd_age, alternative='two-sided')
print(f"\nMann-Whitney U test (non-parametric):")
print(f"  U = {u_stat:.1f}, p = {p_u:.4f}")

# ============================================================
# 3. Sex distribution: Chi-squared test
# ============================================================
print("\n" + "=" * 60)
print("SEX DISTRIBUTION: Chi-squared test")
print("=" * 60)

table = np.array([[ctl_m, ctl_f],
                  [pd_m,  pd_f]])

print(f"\nContingency table:")
print(f"         Male  Female")
print(f"  CTL     {ctl_m}     {ctl_f}")
print(f"  PD      {pd_m}     {pd_f}")

# Chi-squared (without Yates correction)
chi2, p_chi2, dof, expected = stats.chi2_contingency(table, correction=False)
print(f"\nChi-squared test (without Yates correction):")
print(f"  χ² = {chi2:.4f}, df = {dof}, p = {p_chi2:.4f}")

# Chi-squared (with Yates correction)
chi2_y, p_y, dof_y, _ = stats.chi2_contingency(table, correction=True)
print(f"\nChi-squared test (with Yates correction):")
print(f"  χ² = {chi2_y:.4f}, df = {dof_y}, p = {p_y:.4f}")

# Fisher's exact test
odds, p_fisher = stats.fisher_exact(table)
print(f"\nFisher's exact test:")
print(f"  Odds ratio = {odds:.4f}, p = {p_fisher:.4f}")

# ============================================================
# 4. Summary text
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY TEXT")
print("=" * 60)
print(f"""
Age: t = {t_eq:.2f}, p = {p_t_eq:.3f} (independent-samples t-test)
Sex distribution: χ² = {chi2:.2f}, p = {p_chi2:.3f} (chi-squared test)
""")
