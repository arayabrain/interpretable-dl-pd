#!/usr/bin/env python3
"""
Demographic analysis: Age (t-test) and Sex distribution (chi-squared test)
for PD handwriting biomarker study

Effect sizes are reported with 95% CIs, in the same direction as the tests
(CTL - PD): mean age difference, Cohen's d, difference in the proportion of
males and the odds ratio.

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


Z_95 = stats.norm.ppf(0.975)


def mean_diff_ci(x, y, equal_var=True, conf=0.95):
    """Mean difference x - y with its CI (Student or Welch), matching stats.ttest_ind(x, y)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    diff = np.mean(x) - np.mean(y)
    if equal_var:
        df = nx + ny - 2
        sp2 = ((nx - 1) * vx + (ny - 1) * vy) / df
        se = np.sqrt(sp2 * (1 / nx + 1 / ny))
    else:
        se = np.sqrt(vx / nx + vy / ny)
        df = (vx / nx + vy / ny) ** 2 / ((vx / nx) ** 2 / (nx - 1) + (vy / ny) ** 2 / (ny - 1))
    tcrit = stats.t.ppf(0.5 + conf / 2, df)
    return diff, diff - tcrit * se, diff + tcrit * se


def cohens_d_ci(x, y):
    """Cohen's d (x - y, pooled SD), Hedges' g, and a normal-approximation 95% CI for d."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    d = (np.mean(x) - np.mean(y)) / sp
    g = d * (1 - 3 / (4 * (nx + ny) - 9))
    se = np.sqrt((nx + ny) / (nx * ny) + d ** 2 / (2 * (nx + ny)))
    return d, g, d - Z_95 * se, d + Z_95 * se


def proportion_diff_ci(k1, n1, k2, n2):
    """Difference in proportions k1/n1 - k2/n2 with Wald and Newcombe (Wilson score) 95% CIs."""
    p1, p2 = k1 / n1, k2 / n2
    diff = p1 - p2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)

    def wilson(k, n):
        p = k / n
        centre = (p + Z_95 ** 2 / (2 * n)) / (1 + Z_95 ** 2 / n)
        half = Z_95 * np.sqrt(p * (1 - p) / n + Z_95 ** 2 / (4 * n ** 2)) / (1 + Z_95 ** 2 / n)
        return centre - half, centre + half

    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    newcombe = (diff - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2),
                diff + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return diff, (diff - Z_95 * se, diff + Z_95 * se), newcombe


def odds_ratio_ci(table):
    """Sample odds ratio of a 2x2 table (same as stats.fisher_exact) with Woolf (log) 95% CI."""
    (a, b), (c, d) = np.asarray(table, dtype=float)
    if 0 in (a, b, c, d):
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5  # Haldane-Anscombe correction
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return or_, np.exp(np.log(or_) - Z_95 * se), np.exp(np.log(or_) + Z_95 * se)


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

# Effect sizes and 95% CIs (same direction as the t-tests: CTL - PD)
diff_eq, lo_eq, hi_eq = mean_diff_ci(ctl_age, pd_age, equal_var=True)
diff_w, lo_w, hi_w = mean_diff_ci(ctl_age, pd_age, equal_var=False)
d, g, d_lo, d_hi = cohens_d_ci(ctl_age, pd_age)
r_rb = 2 * u_stat / (len(ctl_age) * len(pd_age)) - 1  # rank-biserial correlation, positive when CTL > PD
print(f"\nEffect size and 95% CI (CTL - PD):")
print(f"  Mean difference = {diff_eq:.2f} years, 95% CI {lo_eq:.2f} to {hi_eq:.2f} (pooled SD, as in the t-test)")
print(f"  Mean difference = {diff_w:.2f} years, 95% CI {lo_w:.2f} to {hi_w:.2f} (Welch)")
print(f"  Cohen's d = {d:.2f}, 95% CI {d_lo:.2f} to {d_hi:.2f}; Hedges' g = {g:.2f}")
print(f"  Rank-biserial correlation (Mann-Whitney) = {r_rb:.2f}")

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

# Effect sizes and 95% CIs (same direction as the table: CTL vs PD, outcome = male)
n_ctl, n_pd = ctl_m + ctl_f, pd_m + pd_f
p_diff, wald_ci, newcombe_ci = proportion_diff_ci(ctl_m, n_ctl, pd_m, n_pd)
or_, or_lo, or_hi = odds_ratio_ci(table)
cramers_v = np.sqrt(chi2 / table.sum())  # 2x2 table: Cramer's V = phi
print(f"\nEffect size and 95% CI (CTL vs PD, proportion of males):")
print(f"  Males: CTL {100 * ctl_m / n_ctl:.1f}%, PD {100 * pd_m / n_pd:.1f}%")
print(f"  Difference (CTL - PD) = {100 * p_diff:.1f} percentage points, "
      f"95% CI {100 * newcombe_ci[0]:.1f} to {100 * newcombe_ci[1]:.1f} (Newcombe), "
      f"{100 * wald_ci[0]:.1f} to {100 * wald_ci[1]:.1f} (Wald)")
print(f"  Odds ratio (male, CTL vs PD) = {or_:.2f}, 95% CI {or_lo:.2f} to {or_hi:.2f} (Woolf)")
print(f"  Cramer's V (phi) = {cramers_v:.2f}")

# ============================================================
# 4. Summary text
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY TEXT")
print("=" * 60)
print(f"""
Age: mean difference (CTL - PD) {diff_eq:.1f} years, 95% CI {lo_eq:.1f} to {hi_eq:.1f}; Cohen's d = {d:.2f} (95% CI {d_lo:.2f} to {d_hi:.2f}); t({len(ctl_age) + len(pd_age) - 2}) = {t_eq:.2f}, p = {p_t_eq:.3f} (independent-samples t-test)
Sex distribution: difference in proportion of males (CTL - PD) {100 * p_diff:.0f} percentage points, 95% CI {100 * newcombe_ci[0]:.0f} to {100 * newcombe_ci[1]:.0f}; odds ratio {or_:.2f} (95% CI {or_lo:.2f} to {or_hi:.2f}); χ²({dof}) = {chi2:.2f}, p = {p_chi2:.3f} (chi-squared test)
""")
