"""
Data ingestion utilities for geo-holdout test planning.
Handles CSV upload and data validation.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List
from datetime import datetime


# Standard Nielsen DMA list (all 210 US DMAs)
STANDARD_DMAS = [
    # Top 50
    "New York", "Los Angeles", "Chicago", "Philadelphia", "Dallas-Ft. Worth",
    "San Francisco-Oakland-San Jose", "Boston", "Atlanta", "Washington DC",
    "Houston", "Detroit", "Phoenix", "Tampa-St. Petersburg", "Seattle-Tacoma",
    "Minneapolis-St. Paul", "Miami-Ft. Lauderdale", "Denver", "Cleveland-Akron",
    "Orlando-Daytona Beach", "Sacramento-Stockton", "St. Louis", "Portland OR",
    "Pittsburgh", "Charlotte", "Raleigh-Durham", "Indianapolis", "Baltimore",
    "San Diego", "Nashville", "Hartford-New Haven", "Kansas City", "Columbus OH",
    "Salt Lake City", "Milwaukee", "Cincinnati", "Greenville-Spartanburg",
    "San Antonio", "West Palm Beach", "Grand Rapids-Kalamazoo", "Austin",
    "Las Vegas", "Harrisburg-Lancaster", "Norfolk-Virginia Beach", "Birmingham",
    "Oklahoma City", "Greensboro-Winston Salem", "Jacksonville", "Louisville",
    "Memphis", "Richmond-Petersburg",
    # 51-100
    "New Orleans", "Buffalo", "Providence", "Wilkes Barre-Scranton", "Fresno-Visalia",
    "Albany-Schenectady-Troy", "Little Rock-Pine Bluff", "Knoxville", "Dayton",
    "Charleston-Huntington", "Tulsa", "Mobile-Pensacola", "Lexington", "Wichita-Hutchinson",
    "Des Moines-Ames", "Roanoke-Lynchburg", "Green Bay-Appleton", "Omaha", "Rochester NY",
    "Tucson", "Honolulu", "Spokane", "Toledo", "Springfield MO", "Paducah-Cape Girardeau",
    "Portland-Auburn ME", "Flint-Saginaw-Bay City", "Shreveport", "Ft. Myers-Naples",
    "Champaign-Springfield-Decatur", "Waco-Temple-Bryan", "Huntsville-Decatur",
    "Chattanooga", "Tri-Cities TN-VA", "Cedar Rapids-Waterloo", "Madison", "Jackson MS",
    "Burlington-Plattsburgh", "Evansville", "Syracuse", "Colorado Springs-Pueblo",
    "Savannah", "South Bend-Elkhart", "Davenport-Rock Island-Moline", "Youngstown",
    "Baton Rouge", "Charleston SC", "Johnstown-Altoona-State College", "Greenwood-Greenville MS",
    # 101-150
    "Springfield MA", "Fargo-Valley City", "Ft. Smith-Fayetteville-Springdale-Rogers",
    "Lincoln-Hastings-Kearney", "Traverse City-Cadillac", "Lansing", "Peoria-Bloomington",
    "Myrtle Beach-Florence", "Augusta GA", "Sioux Falls-Mitchell", "Columbia SC",
    "Tallahassee-Thomasville", "Eugene", "La Crosse-Eau Claire", "Ft. Wayne",
    "Corpus Christi", "Boise", "Amarillo", "Monterey-Salinas", "Columbia-Jefferson City",
    "Bakersfield", "Rockford", "Harlingen-Weslaco-Brownsville-McAllen", "Santa Barbara-Santa Maria-San Luis Obispo",
    "Monroe-El Dorado", "Wausau-Rhinelander", "El Paso", "Minot-Bismarck-Dickinson",
    "Lafayette LA", "Bluefield-Beckley-Oak Hill", "Yakima-Pasco-Richland-Kennewick",
    "Lubbock", "Duluth-Superior", "Reno", "Salisbury", "Anchorage", "Tyler-Longview",
    "Rochester-Mason City-Austin", "Topeka", "Sioux City", "Abilene-Sweetwater",
    "Beaumont-Port Arthur", "Wheeling-Steubenville", "Odessa-Midland", "Terre Haute",
    "Biloxi-Gulfport", "Chico-Redding", "Medford-Klamath Falls", "Idaho Falls-Pocatello",
    "Erie", "Elmira",
    # 151-210
    "Panama City", "Hattiesburg-Laurel", "Joplin-Pittsburg", "Columbus-Tupelo-West Point",
    "Palm Springs", "Bowling Green KY", "Quincy-Hannibal-Keokuk", "Bangor",
    "Billings", "Columbus GA", "Marquette MI", "Rapid City", "Gainesville",
    "Alexandria LA", "Meridian", "Missoula", "Lake Charles", "Dothan",
    "Jonesboro", "Laredo", "Clarksburg-Weston", "Utica NY", "Wilmington NC",
    "Grand Junction-Montrose", "Twin Falls", "Sherman-Ada", "Great Falls",
    "Greenville-New Bern-Jacksonville", "Albany GA", "Watertown NY", "Zanesville OH",
    "Lima", "Charlottesville", "Parkersburg WV", "Eureka", "Butte-Bozeman",
    "Yuma-El Centro", "San Angelo", "Lafayette IN", "Casper-Riverton",
    "Bend OR", "Mankato MN", "Cheyenne-Scottsbluff", "Ottumwa-Kirksville",
    "Presque Isle", "Victoria", "Helena", "Harrisonburg", "Juneau",
    "St. Joseph", "Glendive", "Alpena", "North Platte", "Springfield IL",
    "Wilmington DE", "Cedar Rapids IA", "Albuquerque-Santa Fe", "Ft. Collins-Greeley",
    "Wichita Falls-Lawton", "Tyler TX"
]


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, str, pd.DataFrame]:
    """
    Validate and clean uploaded data.

    Expected columns:
    - date: Date or datetime
    - dma: DMA/market identifier
    - At least one metric column (conversions, revenue, sessions, etc.)

    Returns:
        Tuple of (is_valid, message, cleaned_df)
    """
    if df is None or df.empty:
        return False, "DataFrame is empty", df

    # Check for required columns
    columns_lower = {c.lower(): c for c in df.columns}

    # Find date column
    date_col = None
    for candidate in ['date', 'day', 'week', 'period', 'time']:
        if candidate in columns_lower:
            date_col = columns_lower[candidate]
            break

    if date_col is None:
        return False, "No date column found. Expected: 'date', 'day', 'week', or 'period'", df

    # Find DMA column
    dma_col = None
    for candidate in ['dma', 'metro', 'market', 'geo', 'region', 'geography']:
        if candidate in columns_lower:
            dma_col = columns_lower[candidate]
            break

    if dma_col is None:
        return False, "No DMA/market column found. Expected: 'dma', 'metro', 'market', or 'geo'", df

    # Find metric columns
    metric_candidates = ['conversions', 'purchases', 'leads', 'visits', 'sessions',
                         'revenue', 'transactions', 'events', 'users']
    metric_cols = [columns_lower[c] for c in metric_candidates if c in columns_lower]

    if not metric_cols:
        # Try to find any numeric column that's not the date
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        metric_cols = [c for c in numeric_cols if c != date_col]

    if not metric_cols:
        return False, "No metric columns found. Expected numeric columns like 'conversions', 'revenue', etc.", df

    # Clean the data
    cleaned = df.copy()

    # Standardize column names
    cleaned = cleaned.rename(columns={date_col: 'date', dma_col: 'dma'})

    # Parse dates
    try:
        cleaned['date'] = pd.to_datetime(cleaned['date'])
    except Exception as e:
        return False, f"Could not parse date column: {str(e)}", df

    # Ensure metric columns are numeric
    for col in metric_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors='coerce').fillna(0)

    # Rename first metric column to 'conversions' if not already named
    if 'conversions' not in cleaned.columns and metric_cols:
        original_metric = metric_cols[0]
        if original_metric in cleaned.columns and original_metric != 'conversions':
            cleaned = cleaned.rename(columns={original_metric: 'conversions'})

    # Sort by date and DMA
    cleaned = cleaned.sort_values(['date', 'dma']).reset_index(drop=True)

    return True, f"Data validated. Found {cleaned['dma'].nunique()} markets, {len(metric_cols)} metric(s).", cleaned


def detect_metric_columns(df: pd.DataFrame) -> List[str]:
    """
    Detect available metric columns in the DataFrame.
    """
    if df is None:
        return []

    # Known metric names
    known_metrics = ['conversions', 'purchases', 'leads', 'visits', 'sessions',
                     'revenue', 'transactions', 'events', 'users', 'impressions']

    found = []
    for col in df.columns:
        col_lower = col.lower()
        if col_lower in known_metrics:
            found.append(col)
        elif df[col].dtype in [np.float64, np.int64, float, int]:
            if col.lower() not in ['date', 'dma', 'market', 'geo']:
                found.append(col)

    return found


def generate_sample_data(
    n_markets: int = 210,
    n_weeks: int = 104,
    base_conversions: float = 100,
    noise_level: float = 0.2
) -> pd.DataFrame:
    """
    Generate sample data for testing the app.

    Creates realistic-looking conversion data with:
    - Seasonal patterns
    - Market-specific trends
    - Correlated markets (some markets move together)

    Default: 210 markets (all US DMAs), 104 weeks (2 years of data)
    """
    np.random.seed(42)

    # Use subset of standard DMAs
    markets = STANDARD_DMAS[:min(n_markets, len(STANDARD_DMAS))]

    # Generate dates (weekly)
    dates = pd.date_range(end=datetime.now(), periods=n_weeks, freq='W')

    # Create base seasonal pattern (higher in Q4, lower in Q1)
    week_of_year = np.array([d.isocalendar()[1] for d in dates])
    seasonal = 1 + 0.3 * np.sin(2 * np.pi * (week_of_year - 13) / 52)

    # Create trend (slight growth)
    trend = 1 + 0.002 * np.arange(n_weeks)

    # Create market groups (markets in same group are correlated)
    # Scale number of groups with number of markets (roughly 10-15 markets per group)
    n_groups = max(4, n_markets // 12)
    market_groups = {m: i % n_groups for i, m in enumerate(markets)}

    # Group-level random walks (creates correlation within groups)
    group_factors = {}
    for g in range(n_groups):
        # Random walk for group-level variation
        walk = np.cumsum(np.random.normal(0, 0.02, n_weeks))
        group_factors[g] = 1 + walk

    # Generate data
    records = []
    for market in markets:
        # Market size (larger markets have more conversions)
        size_factor = np.random.uniform(0.5, 2.0)

        # Market's group
        group = market_groups[market]

        for i, date in enumerate(dates):
            base = base_conversions * size_factor
            value = base * seasonal[i] * trend[i] * group_factors[group][i]
            value *= (1 + np.random.normal(0, noise_level))
            value = max(0, int(value))

            records.append({
                'date': date,
                'dma': market,
                'conversions': value,
                'revenue': value * np.random.uniform(40, 60),  # $40-60 per conversion
                'sessions': value * np.random.uniform(80, 120)  # 80-120 sessions per conversion
            })

    df = pd.DataFrame(records)
    return df


def get_market_summary(df: pd.DataFrame, metric_col: str = 'conversions') -> pd.DataFrame:
    """
    Get summary statistics for each market.
    """
    summary = df.groupby('dma').agg({
        metric_col: ['sum', 'mean', 'std', 'count']
    }).round(2)

    summary.columns = ['total', 'avg_per_period', 'std_dev', 'n_periods']
    summary = summary.sort_values('total', ascending=False).reset_index()

    # Add share of total
    summary['share'] = (summary['total'] / summary['total'].sum() * 100).round(1)

    return summary
