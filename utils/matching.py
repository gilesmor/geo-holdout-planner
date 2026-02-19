"""
DMA matching algorithm for geo-holdout test planning.
Finds optimal test/control splits based on time series correlation.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from typing import List, Dict, Tuple, Optional
from itertools import combinations


def calculate_correlation_matrix(df: pd.DataFrame, metric_col: str = 'conversions') -> pd.DataFrame:
    """
    Calculate correlation matrix between all DMAs based on time series.

    Args:
        df: DataFrame with columns ['date', 'dma', metric_col]
        metric_col: Column name for the metric to correlate

    Returns:
        Correlation matrix DataFrame (DMA x DMA)
    """
    # Pivot to get time series per DMA
    pivot = df.pivot_table(
        index='date',
        columns='dma',
        values=metric_col,
        aggfunc='sum'
    ).fillna(0)

    # Calculate Pearson correlation
    corr_matrix = pivot.corr()

    return corr_matrix


def find_best_control_markets(
    df: pd.DataFrame,
    test_markets: List[str],
    metric_col: str = 'conversions',
    n_controls: int = 10,
    excluded_markets: Optional[List[str]] = None
) -> List[Tuple[str, float]]:
    """
    Find the best control markets for a given set of test markets.

    Calculates correlation of each candidate control market with the
    aggregated test bucket (not individual test markets).

    Args:
        df: DataFrame with columns ['date', 'dma', metric_col]
        test_markets: List of DMA names selected as test markets
        metric_col: Column name for the metric
        n_controls: Number of control markets to return
        excluded_markets: Markets to exclude from consideration

    Returns:
        List of (market_name, correlation_score) tuples sorted by correlation
    """
    if excluded_markets is None:
        excluded_markets = []

    # Pivot data to get time series
    pivot = df.pivot_table(
        index='date',
        columns='dma',
        values=metric_col,
        aggfunc='sum'
    ).fillna(0)

    # Calculate aggregated test bucket
    test_cols = [m for m in test_markets if m in pivot.columns]
    if not test_cols:
        return []

    test_bucket = pivot[test_cols].sum(axis=1)

    # Get available control candidates
    all_markets = set(pivot.columns)
    excluded = set(test_markets) | set(excluded_markets)
    candidates = list(all_markets - excluded)

    if not candidates:
        return []

    # Calculate correlation of each candidate with test bucket
    scores = []
    for candidate in candidates:
        if candidate in pivot.columns:
            corr = test_bucket.corr(pivot[candidate])
            if not np.isnan(corr):
                scores.append((candidate, corr))

    # Sort by correlation (descending)
    scores.sort(key=lambda x: x[1], reverse=True)

    return scores[:n_controls]


def recommend_test_control_split(
    df: pd.DataFrame,
    metric_col: str = 'conversions',
    n_test_markets: int = 10,
    n_control_markets: int = 10,
    target_test_share: Optional[float] = None,
    min_market_volume: Optional[float] = None,
    excluded_markets: Optional[List[str]] = None,
    max_iterations: int = 1000
) -> Dict:
    """
    Recommend an optimal test/control split based on bucket correlation optimization.

    Uses greedy search with local optimization (simulated annealing) to maximize
    the correlation between aggregated test bucket and aggregated control bucket.

    Args:
        df: DataFrame with columns ['date', 'dma', metric_col]
        metric_col: Column name for the metric
        n_test_markets: Number of test markets (default: 10)
        n_control_markets: Number of control markets (default: 10)
        target_test_share: Optional volume share constraint for test markets (0-1)
        min_market_volume: Minimum total volume for a market to be included
        excluded_markets: Markets to exclude from the analysis
        max_iterations: Maximum iterations for optimization

    Returns:
        Dictionary with test_markets, control_markets, and quality metrics
    """
    if excluded_markets is None:
        excluded_markets = []

    # Calculate market volumes
    market_volumes = df.groupby('dma')[metric_col].sum().to_dict()

    # Filter markets
    available_markets = [
        m for m in market_volumes.keys()
        if m not in excluded_markets
        and (min_market_volume is None or market_volumes[m] >= min_market_volume)
    ]

    total_needed = n_test_markets + n_control_markets
    if len(available_markets) < total_needed:
        return {
            'error': f'Not enough markets for analysis (need {total_needed}, have {len(available_markets)})',
            'test_markets': [],
            'control_markets': [],
            'match_quality': 0,
            'bucket_correlation': 0
        }

    # Pivot data to get time series per market
    pivot = df[df['dma'].isin(available_markets)].pivot_table(
        index='date',
        columns='dma',
        values=metric_col,
        aggfunc='sum'
    ).fillna(0)

    def calculate_bucket_correlation(test_mkts, control_mkts):
        """Calculate correlation between aggregated test and control buckets."""
        test_bucket = pivot[[m for m in test_mkts if m in pivot.columns]].sum(axis=1)
        control_bucket = pivot[[m for m in control_mkts if m in pivot.columns]].sum(axis=1)

        if test_bucket.std() == 0 or control_bucket.std() == 0:
            return 0

        return test_bucket.corr(control_bucket)

    # Initialize with volume-balanced split if target_test_share specified
    # Otherwise, initialize randomly
    np.random.seed(42)

    if target_test_share is not None:
        # Sort markets by volume
        sorted_markets = sorted(available_markets, key=lambda m: market_volumes.get(m, 0), reverse=True)

        # Greedily assign to reach target share
        test_markets = []
        test_volume = 0
        total_volume = sum(market_volumes.get(m, 0) for m in available_markets)
        target_volume = total_volume * target_test_share

        for market in sorted_markets:
            if len(test_markets) < n_test_markets and test_volume < target_volume:
                test_markets.append(market)
                test_volume += market_volumes.get(market, 0)

        # Fill up to n_test_markets if needed
        remaining = [m for m in available_markets if m not in test_markets]
        while len(test_markets) < n_test_markets and remaining:
            test_markets.append(remaining.pop(0))

        # Take top n_control_markets from remaining by volume
        remaining = [m for m in available_markets if m not in test_markets]
        remaining.sort(key=lambda m: market_volumes.get(m, 0), reverse=True)
        control_markets = remaining[:n_control_markets]
    else:
        # Random initialization weighted by volume (higher volume markets more likely to be selected)
        volumes = np.array([market_volumes.get(m, 0) for m in available_markets])
        probs = volumes / volumes.sum()

        selected = np.random.choice(
            available_markets,
            size=min(total_needed, len(available_markets)),
            replace=False,
            p=probs
        )
        test_markets = list(selected[:n_test_markets])
        control_markets = list(selected[n_test_markets:n_test_markets + n_control_markets])

    # Get remaining markets (not in test or control)
    remaining_markets = [
        m for m in available_markets
        if m not in test_markets and m not in control_markets
    ]

    # Calculate initial correlation
    best_correlation = calculate_bucket_correlation(test_markets, control_markets)
    best_test = test_markets.copy()
    best_control = control_markets.copy()

    # Track top 10 configurations for transparency
    top_configurations = [(test_markets.copy(), control_markets.copy(), best_correlation)]

    # Optimization: Iteratively swap markets to improve correlation
    temperature = 1.0
    cooling_rate = 0.995

    for iteration in range(max_iterations):
        # Decide what to try: swap within groups or swap between groups
        swap_type = np.random.choice(['test_swap', 'control_swap', 'between_swap'], p=[0.35, 0.35, 0.3])

        # Track what market is being swapped out (for updating remaining_markets)
        swapped_out_market = None
        swapped_in_market = None

        if swap_type == 'test_swap' and remaining_markets:
            # Swap a test market with a remaining market
            test_idx = np.random.randint(len(test_markets))
            remaining_idx = np.random.randint(len(remaining_markets))

            swapped_out_market = test_markets[test_idx]
            swapped_in_market = remaining_markets[remaining_idx]

            new_test = test_markets.copy()
            new_test[test_idx] = swapped_in_market
            new_control = control_markets.copy()

        elif swap_type == 'control_swap' and remaining_markets:
            # Swap a control market with a remaining market
            control_idx = np.random.randint(len(control_markets))
            remaining_idx = np.random.randint(len(remaining_markets))

            swapped_out_market = control_markets[control_idx]
            swapped_in_market = remaining_markets[remaining_idx]

            new_test = test_markets.copy()
            new_control = control_markets.copy()
            new_control[control_idx] = swapped_in_market

        else:  # between_swap
            # Swap a market between test and control
            test_idx = np.random.randint(len(test_markets))
            control_idx = np.random.randint(len(control_markets))

            new_test = test_markets.copy()
            new_control = control_markets.copy()
            new_test[test_idx], new_control[control_idx] = new_control[control_idx], new_test[test_idx]

        # CRITICAL: Validate no overlap between test and control
        if set(new_test) & set(new_control):
            continue  # Reject configurations with overlap

        # Check volume constraint if specified
        if target_test_share is not None:
            new_test_volume = sum(market_volumes.get(m, 0) for m in new_test)
            total_volume = new_test_volume + sum(market_volumes.get(m, 0) for m in new_control)
            new_test_share = new_test_volume / total_volume if total_volume > 0 else 0

            # Reject if too far from target (allow 10% deviation)
            if abs(new_test_share - target_test_share) > 0.10:
                continue

        # Calculate new correlation
        new_correlation = calculate_bucket_correlation(new_test, new_control)

        # Accept if better, or with probability based on temperature (simulated annealing)
        delta = new_correlation - best_correlation
        if delta > 0 or np.random.random() < np.exp(delta / temperature):
            test_markets = new_test
            control_markets = new_control

            # Update remaining_markets when swapping with remaining pool
            if swapped_out_market is not None and swapped_in_market is not None:
                remaining_markets = [m for m in remaining_markets if m != swapped_in_market]
                remaining_markets.append(swapped_out_market)

            # Update best if this is the best so far
            if new_correlation > best_correlation:
                best_correlation = new_correlation
                best_test = new_test.copy()
                best_control = new_control.copy()

            # Track top 10 configurations (avoid duplicates based on correlation similarity)
            config_tuple = (new_test.copy(), new_control.copy(), new_correlation)
            # Only add if significantly different from existing configs
            is_unique = all(abs(c[2] - new_correlation) > 0.001 for c in top_configurations)
            if is_unique:
                top_configurations.append(config_tuple)
                # Keep only top 10 sorted by correlation
                top_configurations.sort(key=lambda x: x[2], reverse=True)
                top_configurations = top_configurations[:10]

        # Cool down
        temperature *= cooling_rate

    # Use best found solution
    test_markets = best_test
    control_markets = best_control

    # Calculate final metrics
    test_total = sum(market_volumes.get(m, 0) for m in test_markets)
    control_total = sum(market_volumes.get(m, 0) for m in control_markets)
    actual_test_share = test_total / (test_total + control_total) if (test_total + control_total) > 0 else 0

    # Calculate individual market correlations for reporting (optional)
    corr_matrix = calculate_correlation_matrix(
        df[df['dma'].isin(available_markets)],
        metric_col
    )

    # Calculate average correlation of each control market with test bucket
    test_bucket = pivot[[m for m in test_markets if m in pivot.columns]].sum(axis=1)
    control_correlations = {}
    for control in control_markets:
        if control in pivot.columns:
            control_correlations[control] = test_bucket.corr(pivot[control])

    return {
        'test_markets': test_markets,
        'control_markets': control_markets,
        'bucket_correlation': best_correlation,  # KEY METRIC
        'match_quality': best_correlation,  # For backward compatibility
        'test_volume': test_total,
        'control_volume': control_total,
        'test_share': actual_test_share,
        'correlation_matrix': corr_matrix,
        'market_volumes': market_volumes,
        'control_correlations': control_correlations,
        'optimization_history': top_configurations  # Top 10 configurations tested
    }


def create_synthetic_control(
    df: pd.DataFrame,
    test_markets: List[str],
    control_markets: List[str],
    metric_col: str = 'conversions'
) -> pd.DataFrame:
    """
    Create a synthetic control by weighting control markets to match
    the pre-treatment trend of test markets.

    Uses simple correlation-based weighting.

    Args:
        df: DataFrame with columns ['date', 'dma', metric_col]
        test_markets: List of test market DMAs
        control_markets: List of control market DMAs
        metric_col: Column name for the metric

    Returns:
        DataFrame with date, test_value, synthetic_control, and individual controls
    """
    # Pivot data
    pivot = df.pivot_table(
        index='date',
        columns='dma',
        values=metric_col,
        aggfunc='sum'
    ).fillna(0)

    # Calculate test aggregate
    test_series = pivot[[m for m in test_markets if m in pivot.columns]].sum(axis=1)

    # Calculate correlation weights for controls
    control_correlations = {}
    for control in control_markets:
        if control in pivot.columns:
            corr = test_series.corr(pivot[control])
            control_correlations[control] = max(0, corr)  # Only positive correlations

    # Normalize weights
    total_weight = sum(control_correlations.values())
    if total_weight > 0:
        weights = {k: v/total_weight for k, v in control_correlations.items()}
    else:
        # Equal weights if no positive correlations
        weights = {k: 1/len(control_markets) for k in control_markets if k in pivot.columns}

    # Create synthetic control
    synthetic = pd.Series(0, index=pivot.index)
    for control, weight in weights.items():
        if control in pivot.columns:
            # Scale each control to match test market magnitude before weighting
            scale = test_series.mean() / pivot[control].mean() if pivot[control].mean() > 0 else 1
            synthetic += pivot[control] * weight * scale

    # Build result DataFrame
    result = pd.DataFrame({
        'date': pivot.index,
        'test_markets': test_series.values,
        'synthetic_control': synthetic.values
    })

    # Add top 3 individual controls
    top_controls = sorted(control_correlations.items(), key=lambda x: x[1], reverse=True)[:3]
    for i, (control, corr) in enumerate(top_controls, 1):
        if control in pivot.columns:
            # Scale to match test magnitude for visualization
            scale = test_series.mean() / pivot[control].mean() if pivot[control].mean() > 0 else 1
            result[f'control_{i}_{control}'] = pivot[control].values * scale
            result[f'control_{i}_corr'] = corr

    return result, weights
