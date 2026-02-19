"""
Statistical calculations for geo-holdout test planning.

KEY INSIGHT: In a geo-holdout test, statistical power comes from BASELINE
conversions (organic volume in your markets), NOT from ad spend.

- MDE is determined by: baseline volume × duration × test/control split
- Budget is a separate media planning decision
- They are NOT directly linked mathematically
"""

import numpy as np
from scipy import stats
from typing import Tuple, Optional


def calculate_mde(
    baseline_conversions_per_week: float,
    n_weeks: int,
    test_share: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
    one_tailed: bool = True
) -> float:
    """
    Calculate Minimum Detectable Effect (MDE) for a geo-holdout test.

    MDE is determined by your TEST DESIGN (markets selected, duration),
    NOT by your ad budget.

    Args:
        baseline_conversions_per_week: Weekly conversions in TEST markets (from historical data)
        n_weeks: Test duration in weeks
        test_share: Proportion of total volume in test group (0-1)
        alpha: Significance level (default 0.05 for 95% confidence)
        power: Statistical power (default 0.80)
        one_tailed: Whether to use one-tailed test (default True for lift detection)

    Returns:
        MDE as a proportion (e.g., 0.08 for 8% lift)
    """
    # Total baseline conversions over the test period
    total_baseline = baseline_conversions_per_week * n_weeks

    if total_baseline <= 0:
        return float('inf')

    # Z-scores for alpha and power
    if one_tailed:
        z_alpha = stats.norm.ppf(1 - alpha)
    else:
        z_alpha = stats.norm.ppf(1 - alpha / 2)

    z_beta = stats.norm.ppf(power)

    # Standard error factor based on test/control split
    control_share = 1 - test_share
    se_factor = np.sqrt(1/test_share + 1/control_share)

    # MDE formula for count data (Poisson-like variance)
    # SE of the lift estimate ≈ sqrt(baseline) * se_factor / baseline = se_factor / sqrt(baseline)
    # MDE = (z_alpha + z_beta) * SE
    mde = (z_alpha + z_beta) * se_factor / np.sqrt(total_baseline)

    return mde


def calculate_power(
    baseline_conversions_per_week: float,
    n_weeks: int,
    target_lift: float,
    test_share: float = 0.5,
    alpha: float = 0.05,
    one_tailed: bool = True
) -> float:
    """
    Calculate statistical power for detecting a given lift.

    Args:
        baseline_conversions_per_week: Weekly conversions in TEST markets
        n_weeks: Test duration in weeks
        target_lift: The lift we want to detect (e.g., 0.10 for 10%)
        test_share: Proportion of total volume in test group (0-1)
        alpha: Significance level
        one_tailed: Whether to use one-tailed test

    Returns:
        Power as a proportion (0-1)
    """
    total_baseline = baseline_conversions_per_week * n_weeks

    if total_baseline <= 0 or target_lift <= 0:
        return 0.0

    if one_tailed:
        z_alpha = stats.norm.ppf(1 - alpha)
    else:
        z_alpha = stats.norm.ppf(1 - alpha / 2)

    control_share = 1 - test_share
    se_factor = np.sqrt(1/test_share + 1/control_share)

    # Standard error of the lift estimate
    se = se_factor / np.sqrt(total_baseline)

    # Z-score for the effect
    z_effect = target_lift / se

    # Power = P(Z > z_alpha - z_effect)
    power = 1 - stats.norm.cdf(z_alpha - z_effect)

    return min(max(power, 0), 1)


def calculate_required_duration(
    baseline_conversions_per_week: float,
    target_mde: float,
    test_share: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
    one_tailed: bool = True
) -> int:
    """
    Calculate how many weeks you need to run to detect a target MDE.

    This is the KEY relationship: to detect smaller lifts, run LONGER
    (not spend more money).

    Args:
        baseline_conversions_per_week: Weekly conversions in TEST markets
        target_mde: Minimum lift to detect (e.g., 0.10 for 10%)
        test_share: Proportion of total volume in test group
        alpha: Significance level
        power: Statistical power
        one_tailed: Whether to use one-tailed test

    Returns:
        Required number of weeks (rounded up)
    """
    if target_mde <= 0 or baseline_conversions_per_week <= 0:
        return float('inf')

    if one_tailed:
        z_alpha = stats.norm.ppf(1 - alpha)
    else:
        z_alpha = stats.norm.ppf(1 - alpha / 2)

    z_beta = stats.norm.ppf(power)

    control_share = 1 - test_share
    se_factor = np.sqrt(1/test_share + 1/control_share)

    # Rearranging MDE formula to solve for total_baseline:
    # MDE = (z_alpha + z_beta) * se_factor / sqrt(total_baseline)
    # sqrt(total_baseline) = (z_alpha + z_beta) * se_factor / MDE
    # total_baseline = ((z_alpha + z_beta) * se_factor / MDE)^2

    required_total_baseline = ((z_alpha + z_beta) * se_factor / target_mde) ** 2

    # Convert to weeks
    required_weeks = required_total_baseline / baseline_conversions_per_week

    return int(np.ceil(required_weeks))


def calculate_required_markets(
    avg_conversions_per_market_per_week: float,
    current_n_test_markets: int,
    target_mde: float,
    n_weeks: int,
    test_share: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
    one_tailed: bool = True
) -> int:
    """
    Calculate how many test markets you need to detect a target MDE.

    Alternative to running longer: add more markets to increase baseline volume.

    Args:
        avg_conversions_per_market_per_week: Average weekly conversions per test market
        current_n_test_markets: Current number of test markets
        target_mde: Minimum lift to detect
        n_weeks: Test duration in weeks
        test_share: Proportion of total volume in test group
        alpha: Significance level
        power: Statistical power
        one_tailed: Whether to use one-tailed test

    Returns:
        Required number of test markets (rounded up)
    """
    if target_mde <= 0 or avg_conversions_per_market_per_week <= 0:
        return float('inf')

    if one_tailed:
        z_alpha = stats.norm.ppf(1 - alpha)
    else:
        z_alpha = stats.norm.ppf(1 - alpha / 2)

    z_beta = stats.norm.ppf(power)

    control_share = 1 - test_share
    se_factor = np.sqrt(1/test_share + 1/control_share)

    # Required total baseline conversions
    required_total_baseline = ((z_alpha + z_beta) * se_factor / target_mde) ** 2

    # Required weekly baseline
    required_weekly_baseline = required_total_baseline / n_weeks

    # Required number of markets
    required_markets = required_weekly_baseline / avg_conversions_per_market_per_week

    return int(np.ceil(required_markets))


def estimate_media_budget(
    n_weeks: int,
    weekly_budget: float
) -> dict:
    """
    Simple budget calculation based on weekly spend.

    Budget is a MEDIA PLANNING decision, not a statistical one.
    You decide how much to spend based on:
    - What you can afford
    - What's needed to achieve meaningful reach/frequency
    - Historical benchmarks

    Args:
        n_weeks: Test duration
        weekly_budget: Planned weekly ad spend in test markets

    Returns:
        Dictionary with budget breakdown
    """
    total_budget = weekly_budget * n_weeks

    return {
        'weekly_budget': weekly_budget,
        'total_budget': total_budget,
        'n_weeks': n_weeks
    }


def calculate_incremental_metrics(
    baseline_conversions_per_week: float,
    n_weeks: int,
    expected_lift: float,
    total_budget: float
) -> dict:
    """
    Calculate expected incremental conversions and CPA given an expected lift.

    This helps you understand: "If my ads produce X% lift, what do I get?"

    Args:
        baseline_conversions_per_week: Weekly conversions in test markets
        n_weeks: Test duration
        expected_lift: Expected lift from advertising (e.g., 0.10 for 10%)
        total_budget: Total ad spend over test period

    Returns:
        Dictionary with incremental metrics
    """
    total_baseline = baseline_conversions_per_week * n_weeks
    incremental_conversions = total_baseline * expected_lift

    if incremental_conversions > 0:
        incremental_cpa = total_budget / incremental_conversions
    else:
        incremental_cpa = float('inf')

    return {
        'baseline_conversions': total_baseline,
        'incremental_conversions': incremental_conversions,
        'total_conversions_with_lift': total_baseline + incremental_conversions,
        'incremental_cpa': incremental_cpa,
        'total_budget': total_budget
    }


def generate_power_curve(
    baseline_conversions_per_week: float,
    n_weeks: int,
    test_share: float,
    alpha: float = 0.05,
    one_tailed: bool = True,
    lift_range: Tuple[float, float] = (0.01, 0.50),
    n_points: int = 50
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a power curve showing power vs lift level.

    X-axis: Lift level (what you're trying to detect)
    Y-axis: Probability of detecting it (power)

    Returns:
        Tuple of (lift_values, power_values) arrays
    """
    lift_values = np.linspace(lift_range[0], lift_range[1], n_points)
    power_values = np.array([
        calculate_power(baseline_conversions_per_week, n_weeks, lift, test_share, alpha, one_tailed)
        for lift in lift_values
    ])

    return lift_values, power_values


def generate_duration_curve(
    baseline_conversions_per_week: float,
    test_share: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80,
    one_tailed: bool = True,
    mde_range: Tuple[float, float] = (0.05, 0.30),
    n_points: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a curve showing required duration vs target MDE.

    X-axis: Target MDE (smaller = harder to detect)
    Y-axis: Weeks needed to detect it

    Returns:
        Tuple of (mde_values, weeks_values) arrays
    """
    mde_values = np.linspace(mde_range[0], mde_range[1], n_points)
    weeks_values = np.array([
        calculate_required_duration(
            baseline_conversions_per_week, mde, test_share, alpha, power, one_tailed
        )
        for mde in mde_values
    ])

    return mde_values, weeks_values


def calculate_required_budget_for_lift(
    baseline_conversions_per_week: float,
    n_weeks: int,
    expected_lift: float,
    conversion_rate_per_impression: float,
    cpm: float
) -> dict:
    """
    Calculate budget needed to GENERATE the expected lift.

    This is a media planning calculation, NOT a statistical power calculation.

    Logic: If you expect X% lift on Y baseline conversions,
    you need to generate Y * X% incremental conversions.
    At conversion rate R per impression, you need (Y * X%) / R impressions.
    Those impressions cost (impressions / 1000) * CPM.

    Args:
        baseline_conversions_per_week: Weekly conversions in test markets (organic)
        n_weeks: Test duration in weeks
        expected_lift: Expected lift from advertising (e.g., 0.15 for 15%)
        conversion_rate_per_impression: Conversions per impression (e.g., 0.001 = 1 per 1,000)
        cpm: Cost per 1,000 impressions

    Returns:
        Dictionary with budget breakdown and implied metrics
    """
    baseline_total = baseline_conversions_per_week * n_weeks
    incremental_needed = baseline_total * expected_lift

    if conversion_rate_per_impression <= 0:
        return {
            'total_budget': float('inf'),
            'weekly_budget': float('inf'),
            'impressions_needed': float('inf'),
            'incremental_conversions': incremental_needed,
            'baseline_conversions': baseline_total,
            'implied_cpa': float('inf')
        }

    # Impressions needed to generate those conversions
    impressions_needed = incremental_needed / conversion_rate_per_impression

    # Budget = (impressions / 1000) * CPM
    budget = (impressions_needed / 1000) * cpm
    weekly_budget = budget / n_weeks if n_weeks > 0 else float('inf')

    # Implied CPA
    implied_cpa = budget / incremental_needed if incremental_needed > 0 else float('inf')

    return {
        'total_budget': budget,
        'weekly_budget': weekly_budget,
        'impressions_needed': impressions_needed,
        'incremental_conversions': incremental_needed,
        'baseline_conversions': baseline_total,
        'implied_cpa': implied_cpa
    }


def can_detect_lift(
    baseline_conversions_per_week: float,
    n_weeks: int,
    target_lift: float,
    test_share: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.80
) -> dict:
    """
    Check if a test design can detect a target lift.

    Returns dict with:
        - can_detect: bool
        - actual_mde: float (what the test can actually detect)
        - target_lift: float (what user wants to detect)
        - margin: float (how much buffer, positive = good)
    """
    actual_mde = calculate_mde(
        baseline_conversions_per_week, n_weeks, test_share, alpha, power
    )

    can_detect = target_lift >= actual_mde
    margin = target_lift - actual_mde

    return {
        'can_detect': can_detect,
        'actual_mde': actual_mde,
        'target_lift': target_lift,
        'margin': margin,
        'margin_pct': (margin / target_lift * 100) if target_lift > 0 else 0
    }


def generate_budget_curve(
    baseline_conversions_per_week: float,
    n_weeks: int,
    conversion_rate_per_impression: float,
    cpm: float,
    lift_range: Tuple[float, float] = (0.05, 0.30),
    n_points: int = 20
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a curve showing budget required for various expected lift levels.

    This helps answer: "If I want to achieve X% lift, how much do I need to spend?"

    Args:
        baseline_conversions_per_week: Weekly conversions in test markets
        n_weeks: Test duration in weeks
        conversion_rate_per_impression: Conversions per impression
        cpm: Cost per 1,000 impressions
        lift_range: Range of lift values to plot (min, max)
        n_points: Number of points on the curve

    Returns:
        Tuple of (lift_values, budget_values) arrays
    """
    lift_values = np.linspace(lift_range[0], lift_range[1], n_points)
    budget_values = []

    for lift in lift_values:
        result = calculate_required_budget_for_lift(
            baseline_conversions_per_week, n_weeks, lift,
            conversion_rate_per_impression, cpm
        )
        budget_values.append(result['total_budget'])

    return lift_values, np.array(budget_values)
