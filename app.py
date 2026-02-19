"""
Geo-Holdout Test Planner
A tool for planning geo-holdout experiments to measure advertising incrementality.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from utils.data import (
    validate_dataframe,
    detect_metric_columns,
    generate_sample_data,
    get_market_summary,
    STANDARD_DMAS
)
from utils.matching import (
    calculate_correlation_matrix,
    find_best_control_markets,
    recommend_test_control_split,
    create_synthetic_control
)
from utils.stats import (
    calculate_mde,
    calculate_power,
    calculate_required_duration,
    calculate_incremental_metrics,
    generate_power_curve,
    generate_duration_curve,
    calculate_required_budget_for_lift,
    generate_budget_curve,
    can_detect_lift
)

# Page config
st.set_page_config(
    page_title="Geo-Holdout Planner",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Oxford Road branding
st.markdown("""
<style>
    /* Oxford Road color scheme - actual colors from oxfordroad.com */
    :root {
        --primary: #10b981;
        --secondary: #059669;
        --accent: #34d399;
        --background: #1f2937;
        --card-bg: #374151;
        --text: #f9fafb;
        --text-muted: #9ca3af;
        --border: #4b5563;
    }

    /* Force dark theme */
    .stApp {
        background-color: var(--background);
        color: var(--text);
    }

    /* Metric cards */
    .metric-card {
        background: var(--card-bg);
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        border: 1px solid var(--border);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: var(--primary);
        text-shadow: 0 0 20px rgba(16, 185, 129, 0.3);
    }

    .metric-label {
        font-size: 0.875rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Warning banner */
    .warning-banner {
        background: linear-gradient(90deg, #ef4444 0%, #f59e0b 100%);
        color: white;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        font-weight: 500;
    }

    /* Section headers */
    .section-header {
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid var(--primary);
        color: var(--primary);
    }

    /* Streamlit specific overrides */
    .stMetric {
        background-color: var(--card-bg);
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid var(--border);
    }

    .stMetric label {
        color: var(--text-muted) !important;
    }

    .stMetric [data-testid="stMetricValue"] {
        color: var(--primary) !important;
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Better tables */
    .dataframe {
        font-size: 0.875rem;
        background-color: var(--card-bg);
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.5rem 2rem;
        transition: all 0.3s ease;
    }

    .stButton > button:hover {
        box-shadow: 0 0 20px rgba(16, 185, 129, 0.5);
        transform: translateY(-2px);
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = None
    if 'excluded_markets' not in st.session_state:
        st.session_state.excluded_markets = set()
    if 'user_test_markets' not in st.session_state:
        st.session_state.user_test_markets = []
    if 'mode' not in st.session_state:
        st.session_state.mode = 'recommend'  # 'recommend' or 'find_controls'


def render_metric_card(label: str, value: str, help_text: str = None):
    """Render a styled metric card."""
    help_html = f'<span title="{help_text}">ⓘ</span>' if help_text else ''
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label} {help_html}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def render_time_series_chart(df: pd.DataFrame, test_markets: list, control_markets: list,
                            metric_col: str, show_individual_controls: bool = False,
                            mde: float = 0.15, test_duration: int = 8):
    """Render time series comparison chart with theoretical test period."""
    synth_df, weights = create_synthetic_control(df, test_markets, control_markets, metric_col)

    fig = go.Figure()

    # Test markets (aggregated) - GREEN
    fig.add_trace(go.Scatter(
        x=synth_df['date'],
        y=synth_df['test_markets'],
        name='Test Markets',
        line=dict(color='#10b981', width=2.5),
        mode='lines'
    ))

    # Synthetic control - ORANGE (contrasting color)
    fig.add_trace(go.Scatter(
        x=synth_df['date'],
        y=synth_df['synthetic_control'],
        name='Synthetic Control',
        line=dict(color='#f59e0b', width=2.5, dash='dash'),
        mode='lines'
    ))

    # Individual top controls (only if toggle is on)
    if show_individual_controls:
        colors = ['#6366f1', '#8b5cf6', '#a855f7']  # Purple shades for individual controls
        for i, col in enumerate([c for c in synth_df.columns if c.startswith('control_') and not c.endswith('_corr')]):
            corr_col = col + '_corr' if col + '_corr' in synth_df.columns else None
            corr_val = synth_df[corr_col].iloc[0] if corr_col and corr_col in synth_df.columns else 0
            market_name = col.replace(f'control_{i+1}_', '')

            fig.add_trace(go.Scatter(
                x=synth_df['date'],
                y=synth_df[col],
                name=f'{market_name} (r={corr_val:.2f})',
                line=dict(color=colors[i % len(colors)], width=1.5, dash='dot'),
                mode='lines',
                opacity=0.7
            ))

    # Add theoretical test period projection
    last_date = synth_df['date'].max()
    last_test_value = synth_df['test_markets'].iloc[-1]
    last_control_value = synth_df['synthetic_control'].iloc[-1]

    # Create projected dates (weekly for test_duration weeks)
    projected_dates = pd.date_range(start=last_date + pd.Timedelta(weeks=1), periods=test_duration, freq='W')

    # Project control continuing flat (or slight trend)
    projected_control = [last_control_value] * test_duration

    # Project test with MDE lift applied
    projected_test_with_lift = [last_test_value * (1 + mde)] * test_duration

    # Add shaded region for test period
    fig.add_vrect(
        x0=last_date,
        x1=projected_dates[-1],
        fillcolor="rgba(16, 185, 129, 0.1)",
        layer="below",
        line_width=0,
    )

    # Add projected control (continuing flat)
    fig.add_trace(go.Scatter(
        x=projected_dates,
        y=projected_control,
        name='Control (Projected)',
        line=dict(color='#f59e0b', width=2, dash='dot'),
        mode='lines',
        opacity=0.6
    ))

    # Add projected test with lift
    fig.add_trace(go.Scatter(
        x=projected_dates,
        y=projected_test_with_lift,
        name=f'Test with {mde*100:.0f}% Lift',
        line=dict(color='#10b981', width=2, dash='dot'),
        mode='lines',
        opacity=0.6
    ))

    # Add annotation for test period
    fig.add_annotation(
        x=projected_dates[len(projected_dates)//2],
        y=max(projected_test_with_lift) * 1.05,
        text=f"Projected Test Period ({test_duration} weeks)",
        showarrow=False,
        font=dict(size=11, color='#9ca3af')
    )

    fig.update_layout(
        title='Time Series: Test vs Control Markets',
        xaxis_title='Date',
        yaxis_title=metric_col.title(),
        template='plotly_dark',
        height=450,
        paper_bgcolor='#374151',
        plot_bgcolor='#1f2937',
        font=dict(color='#f9fafb'),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


def render_power_curve(baseline_conversions_per_week: float, n_weeks: int,
                       test_share: float, alpha: float):
    """Render power curve chart showing power vs lift level."""
    lift_values, power_values = generate_power_curve(
        baseline_conversions_per_week, n_weeks, test_share, alpha
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=lift_values * 100,
        y=power_values * 100,
        mode='lines',
        line=dict(color='#10b981', width=3),
        fill='tozeroy',
        fillcolor='rgba(16, 185, 129, 0.2)'
    ))

    # Add 80% power line
    fig.add_hline(y=80, line_dash="dash", line_color="#f59e0b",
                  annotation_text="80% Power", annotation_position="right")

    fig.update_layout(
        title='Power Curve: What Lifts Can You Detect?',
        xaxis_title='Lift Level (%)',
        yaxis_title='Probability of Detection (%)',
        template='plotly_dark',
        height=350,
        paper_bgcolor='#374151',
        plot_bgcolor='#1f2937',
        font=dict(color='#f9fafb'),
        yaxis_range=[0, 100],
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


def render_duration_curve(baseline_conversions_per_week: float, test_share: float,
                          alpha: float, power: float):
    """Render duration vs MDE curve - shows how long to run to detect various lifts."""
    mde_values, weeks_values = generate_duration_curve(
        baseline_conversions_per_week, test_share, alpha, power
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=mde_values * 100,
        y=weeks_values,
        mode='lines+markers',
        line=dict(color='#10b981', width=3),
        marker=dict(size=8, color='#34d399')
    ))

    fig.update_layout(
        title='Duration Required by Target MDE',
        xaxis_title='Target Minimum Detectable Lift (%)',
        yaxis_title='Weeks Required',
        template='plotly_dark',
        height=350,
        paper_bgcolor='#374151',
        plot_bgcolor='#1f2937',
        font=dict(color='#f9fafb'),
        margin=dict(l=40, r=40, t=60, b=40)
    )

    return fig


def render_budget_curve(baseline_conversions_per_week: float, n_weeks: int,
                        conversion_rate_per_impression: float, cpm: float,
                        expected_lift: float = None):
    """Render budget curve showing budget required for various expected lifts."""
    lift_values, budget_values = generate_budget_curve(
        baseline_conversions_per_week, n_weeks,
        conversion_rate_per_impression, cpm
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=lift_values * 100,
        y=budget_values,
        mode='lines',
        line=dict(color='#10b981', width=3),
        fill='tozeroy',
        fillcolor='rgba(16, 185, 129, 0.2)',
        name='Required Budget'
    ))

    # Add marker for MDE (or expected lift if provided)
    if expected_lift is not None:
        result = calculate_required_budget_for_lift(
            baseline_conversions_per_week, n_weeks, expected_lift,
            conversion_rate_per_impression, cpm
        )
        fig.add_trace(go.Scatter(
            x=[expected_lift * 100],
            y=[result['total_budget']],
            mode='markers+text',
            marker=dict(size=12, color='#f59e0b', symbol='diamond'),
            text=[f"${result['total_budget']:,.0f}"],
            textposition='top center',
            name=f'MDE ({expected_lift*100:.1f}%)'
        ))

    fig.update_layout(
        title='Budget Required to Generate Lift',
        xaxis_title='Expected Lift (%)',
        yaxis_title='Required Budget ($)',
        template='plotly_dark',
        height=350,
        paper_bgcolor='#374151',
        plot_bgcolor='#1f2937',
        font=dict(color='#f9fafb'),
        margin=dict(l=40, r=40, t=60, b=40),
        yaxis_tickformat='$,.0f'
    )

    return fig


def main():
    init_session_state()

    # Header
    st.title("📊 Geo-Holdout Test Planner")
    st.markdown("Plan geo-holdout experiments to measure advertising incrementality")

    # Unsaved work warning
    if st.session_state.analysis_results is not None:
        st.markdown("""
        <div class="warning-banner">
            ⚠️ Your analysis is not saved. Export results before closing this page.
        </div>
        """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # Data source
        st.subheader("Data Source")
        data_source = st.radio(
            "Select data source",
            ["Upload CSV", "Use Sample Data"],
            help="Upload your own data or use generated sample data for testing"
        )

        if data_source == "Upload CSV":
            uploaded_file = st.file_uploader(
                "Upload CSV",
                type=['csv'],
                help="Expected columns: date, dma/market, conversions (or other metric)"
            )

            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    is_valid, message, cleaned_df = validate_dataframe(df)

                    if is_valid:
                        st.session_state.data = cleaned_df
                        st.success(message)
                    else:
                        st.error(message)
                except Exception as e:
                    st.error(f"Error reading file: {str(e)}")

        else:
            if st.button("Generate Sample Data"):
                st.session_state.data = generate_sample_data()
                st.success("Sample data generated!")

        # Download sample data button
        if st.session_state.data is not None:
            csv_data = st.session_state.data.to_csv(index=False)
            st.download_button(
                "📥 Download Data (CSV)",
                csv_data,
                file_name="geo_holdout_data.csv",
                mime="text/csv",
                help="Download the current dataset to verify correlations"
            )

        # Metric selection
        if st.session_state.data is not None:
            available_metrics = detect_metric_columns(st.session_state.data)
            if available_metrics:
                selected_metric = st.selectbox(
                    "Select metric to analyze",
                    available_metrics,
                    help="Choose the conversion event to optimize for"
                )
            else:
                selected_metric = 'conversions'
        else:
            selected_metric = 'conversions'

        st.divider()

        # Test Design Settings
        st.subheader("Test Design")

        n_test_markets = st.slider(
            "Number of Test Markets",
            min_value=3,
            max_value=50,
            value=10,
            help="Markets where you will run ads"
        )

        n_control_markets = st.slider(
            "Number of Control Markets",
            min_value=3,
            max_value=50,
            value=10,
            help="Markets with no ads (holdout group)"
        )

        test_duration = st.slider(
            "Test Duration (weeks)",
            min_value=2,
            max_value=26,
            value=8,
            help="How long the test will run"
        )

        st.divider()

        # Media Assumptions (for budget calculation)
        st.subheader("Media Assumptions")
        st.caption("Used to calculate required budget")

        response_rate = st.number_input(
            "Response Rate (per 1,000 impressions)",
            min_value=0.001,
            max_value=10.0,
            value=0.1,
            step=0.01,
            format="%.3f",
            help="Expected conversions per 1,000 ad impressions. Typical range: 0.01-0.5 for display, 0.5-2.0 for search/direct response."
        )
        # Convert to per-impression rate
        conversion_rate_per_impression = response_rate / 1000

        cpm = st.number_input(
            "CPM ($)",
            min_value=1.0,
            max_value=100.0,
            value=15.0,
            step=1.0,
            format="%.2f",
            help="Cost per 1,000 impressions"
        )

        # Advanced statistical settings (hidden by default)
        with st.expander("Advanced Settings"):
            confidence_level = st.select_slider(
                "Confidence Level",
                options=[0.90, 0.95, 0.99],
                value=0.95,
                format_func=lambda x: f"{int(x*100)}%",
                help="Probability of avoiding false positives"
            )
            power = st.select_slider(
                "Statistical Power",
                options=[0.70, 0.80, 0.90],
                value=0.80,
                format_func=lambda x: f"{int(x*100)}%",
                help="Probability of detecting a real effect"
            )
        alpha = 1 - confidence_level

        st.divider()

        # Mode selection
        st.subheader("Analysis Mode")
        mode = st.radio(
            "Select mode",
            ["Recommend Test/Control Split", "Find Controls for My Test Markets"],
            help="Choose whether to get a full recommendation or find controls for markets you've selected"
        )
        st.session_state.mode = 'recommend' if 'Recommend' in mode else 'find_controls'

    # Main content area
    if st.session_state.data is None:
        st.info("👈 Upload your data or generate sample data using the sidebar to get started.")

        st.markdown("### Expected Data Format")
        st.markdown("""
        Your CSV should have these columns:
        - **date**: Date of the observation (daily or weekly)
        - **dma** or **market**: DMA/market identifier
        - **conversions** (or similar): The metric you want to measure

        Example:
        """)

        example_df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-01', '2024-01-08', '2024-01-08'],
            'dma': ['New York', 'Los Angeles', 'New York', 'Los Angeles'],
            'conversions': [150, 120, 165, 115]
        })
        st.dataframe(example_df, hide_index=True)

    else:
        df = st.session_state.data

        # Data overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Markets", df['dma'].nunique())
        with col2:
            st.metric("Time Periods", df['date'].nunique())
        with col3:
            st.metric("Date Range", f"{df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}")
        with col4:
            total_conversions = df[selected_metric].sum()
            st.metric(f"Total {selected_metric.title()}", f"{total_conversions:,.0f}")

        st.divider()

        # Market selection
        st.subheader("Market Selection")

        market_summary = get_market_summary(df, selected_metric)
        all_markets = market_summary['dma'].tolist()

        if st.session_state.mode == 'find_controls':
            st.markdown("**Select your test markets:**")
            selected_test = st.multiselect(
                "Test Markets",
                options=all_markets,
                default=st.session_state.user_test_markets if st.session_state.user_test_markets else all_markets[:3],
                help="Select the markets where you will run ads (treatment group)"
            )
            st.session_state.user_test_markets = selected_test
        else:
            selected_test = []

        # Excluded markets
        with st.expander("Exclude Markets from Analysis"):
            st.markdown("Deselect markets you want to exclude (for any reason):")

            # Create checkbox grid - sorted alphabetically
            cols = st.columns(4)
            excluded = set()
            sorted_markets = sorted(all_markets)

            for i, market in enumerate(sorted_markets):
                col_idx = i % 4
                with cols[col_idx]:
                    volume = market_summary[market_summary['dma'] == market]['total'].iloc[0]
                    share = market_summary[market_summary['dma'] == market]['share'].iloc[0]
                    is_included = st.checkbox(
                        f"{market} ({share:.1f}%)",
                        value=market not in st.session_state.excluded_markets,
                        key=f"mkt_{market}"
                    )
                    if not is_included:
                        excluded.add(market)

            st.session_state.excluded_markets = excluded

            # Add explanatory text
            st.markdown(f"<small>Percentages indicate each market's share of total {selected_metric}</small>",
                       unsafe_allow_html=True)

        st.divider()

        # Run analysis
        if st.button("🔍 Run Analysis", type="primary", use_container_width=True):
            with st.spinner("Analyzing market correlations and calculating optimal split..."):
                if st.session_state.mode == 'recommend':
                    results = recommend_test_control_split(
                        df,
                        metric_col=selected_metric,
                        n_test_markets=n_test_markets,
                        n_control_markets=n_control_markets,
                        excluded_markets=list(st.session_state.excluded_markets)
                    )
                else:
                    # Find controls mode
                    if not st.session_state.user_test_markets:
                        st.error("Please select at least one test market.")
                        st.stop()

                    best_controls = find_best_control_markets(
                        df,
                        st.session_state.user_test_markets,
                        metric_col=selected_metric,
                        n_controls=min(10, len(all_markets) - len(st.session_state.user_test_markets)),
                        excluded_markets=list(st.session_state.excluded_markets)
                    )

                    # Calculate bucket correlation
                    pivot = df.pivot_table(
                        index='date',
                        columns='dma',
                        values=selected_metric,
                        aggfunc='sum'
                    ).fillna(0)
                    test_bucket = pivot[[m for m in st.session_state.user_test_markets if m in pivot.columns]].sum(axis=1)
                    control_bucket = pivot[[m for m, _ in best_controls if m in pivot.columns]].sum(axis=1)
                    bucket_correlation = test_bucket.corr(control_bucket) if len(best_controls) > 0 else 0

                    corr_matrix = calculate_correlation_matrix(df, selected_metric)

                    results = {
                        'test_markets': st.session_state.user_test_markets,
                        'control_markets': [m for m, _ in best_controls],
                        'control_correlations': {m: c for m, c in best_controls},
                        'bucket_correlation': bucket_correlation,
                        'match_quality': bucket_correlation,  # Use bucket correlation as match quality
                        'correlation_matrix': corr_matrix
                    }

                    # Calculate volumes
                    market_volumes = df.groupby('dma')[selected_metric].sum().to_dict()
                    results['test_volume'] = sum(market_volumes.get(m, 0) for m in results['test_markets'])
                    results['control_volume'] = sum(market_volumes.get(m, 0) for m in results['control_markets'])
                    results['test_share'] = results['test_volume'] / (results['test_volume'] + results['control_volume'])
                    results['market_volumes'] = market_volumes

                st.session_state.analysis_results = results

        # Display results
        if st.session_state.analysis_results is not None:
            results = st.session_state.analysis_results

            if 'error' in results:
                st.error(results['error'])
            else:
                # Calculate key values
                n_weeks_in_data = df['date'].nunique()
                test_conversions_per_week = results['test_volume'] / n_weeks_in_data
                bucket_corr = results.get('bucket_correlation', results.get('match_quality', 0))

                # Calculate detectable lift from the data (MDE)
                # This is determined by variance in the data, not a user choice
                detectable_lift = calculate_mde(
                    baseline_conversions_per_week=test_conversions_per_week,
                    n_weeks=test_duration,
                    test_share=results['test_share'],
                    alpha=alpha,
                    power=power
                )
                detectable_lift_pct = detectable_lift * 100

                # Calculate budget needed to generate detectable lift
                budget_calc = calculate_required_budget_for_lift(
                    baseline_conversions_per_week=test_conversions_per_week,
                    n_weeks=test_duration,
                    expected_lift=detectable_lift,
                    conversion_rate_per_impression=conversion_rate_per_impression,
                    cpm=cpm
                )

                # ============ SECTION 1: DETECTABLE LIFT ============
                st.subheader("Detectable Lift")
                st.metric(
                    "Minimum Detectable Lift",
                    f"{detectable_lift_pct:.1f}%",
                    help="Based on variance in your data, this is the smallest lift distinguishable from noise"
                )
                st.caption(f"At {int(confidence_level*100)}% confidence, lifts smaller than {detectable_lift_pct:.1f}% cannot be reliably distinguished from random variation.")

                st.divider()

                # ============ SECTION 2: BUDGET REQUIRED ============
                st.subheader("Budget Required")
                st.caption(f"To generate {detectable_lift_pct:.1f}% lift (the minimum you can detect)")

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Budget", f"${budget_calc['total_budget']:,.0f}")
                with col2:
                    st.metric("Weekly Budget", f"${budget_calc['weekly_budget']:,.0f}")
                with col3:
                    st.metric("Incremental Conversions", f"{budget_calc['incremental_conversions']:,.0f}")

                with st.expander("Budget calculation details"):
                    st.markdown(f"""
                    - Baseline {selected_metric} over {test_duration} weeks: **{budget_calc['baseline_conversions']:,.0f}**
                    - To achieve {detectable_lift_pct:.1f}% lift: **{budget_calc['incremental_conversions']:,.0f}** incremental {selected_metric}
                    - At {response_rate:.2f} conversions per 1,000 impressions: **{budget_calc['impressions_needed']:,.0f}** impressions needed
                    - At ${cpm:.2f} CPM: **${budget_calc['total_budget']:,.0f}**
                    """)

                st.divider()

                # ============ SECTION 3: MARKET SPLIT ============
                st.subheader("Market Split")

                # Match quality
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.metric("Match Quality", f"{bucket_corr:.2f}", help="How well test and control markets move together (1.0 = perfect)")
                with col2:
                    if bucket_corr >= 0.9:
                        st.success("Excellent match - test and control markets are highly correlated")
                    elif bucket_corr >= 0.7:
                        st.info("Good match - test and control markets track reasonably well")
                    else:
                        st.warning("Fair match - consider different market selection")

                # Market tables
                volume_col_name = f"Volume"

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Test Markets** (advertise here)")
                    test_df = pd.DataFrame({
                        'Market': results['test_markets'],
                        volume_col_name: [results['market_volumes'].get(m, 0) for m in results['test_markets']]
                    }).sort_values(volume_col_name, ascending=False)
                    test_df[volume_col_name] = test_df[volume_col_name].apply(lambda x: f"{x:,.0f}")
                    st.dataframe(test_df, hide_index=True, use_container_width=True)

                with col2:
                    st.markdown("**Control Markets** (no advertising)")
                    control_df = pd.DataFrame({
                        'Market': results['control_markets'],
                        volume_col_name: [results['market_volumes'].get(m, 0) for m in results['control_markets']]
                    }).sort_values(volume_col_name, ascending=False)
                    control_df[volume_col_name] = control_df[volume_col_name].apply(lambda x: f"{x:,.0f}")
                    st.dataframe(control_df, hide_index=True, use_container_width=True)

                st.divider()

                # Time series visualization
                st.subheader("Historical Comparison")
                fig = render_time_series_chart(
                    df, results['test_markets'], results['control_markets'],
                    selected_metric, show_individual_controls=False,
                    mde=detectable_lift, test_duration=test_duration
                )
                st.plotly_chart(fig, use_container_width=True)

                st.divider()

                # Export
                st.subheader("Export")

                col1, col2 = st.columns(2)

                with col1:
                    export_str = f"""Geo-Holdout Test Plan
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}

=== TEST DESIGN ===
Test Markets: {len(results['test_markets'])}
Control Markets: {len(results['control_markets'])}
Test Duration: {test_duration} weeks
Match Quality: {bucket_corr:.2f}
Confidence Level: {int(confidence_level*100)}%

=== DETECTABLE LIFT ===
Minimum Detectable Lift: {detectable_lift_pct:.1f}%
(Lifts smaller than this cannot be reliably distinguished from noise)

=== REQUIRED BUDGET ===
Total Budget: ${budget_calc['total_budget']:,.0f}
Weekly Budget: ${budget_calc['weekly_budget']:,.0f}
Incremental {selected_metric.title()} Needed: {budget_calc['incremental_conversions']:,.0f}

=== MEDIA ASSUMPTIONS ===
Response Rate: {response_rate:.2f} per 1,000 impressions
CPM: ${cpm:.2f}

=== TEST MARKETS ===
{chr(10).join([f"- {m}" for m in results['test_markets']])}

=== CONTROL MARKETS ===
{chr(10).join([f"- {m}" for m in results['control_markets']])}
"""

                    st.download_button(
                        "Download Summary (TXT)",
                        export_str,
                        file_name="geo_holdout_plan.txt",
                        mime="text/plain"
                    )

                with col2:
                    # CSV export
                    csv_data = []
                    for m in results['test_markets']:
                        csv_data.append({
                            'market': m,
                            'group': 'test',
                            'volume': results['market_volumes'].get(m, 0)
                        })
                    for m in results['control_markets']:
                        csv_data.append({
                            'market': m,
                            'group': 'control',
                            'volume': results['market_volumes'].get(m, 0)
                        })

                    csv_df = pd.DataFrame(csv_data)

                    st.download_button(
                        "Download Markets (CSV)",
                        csv_df.to_csv(index=False),
                        file_name="geo_holdout_markets.csv",
                        mime="text/csv"
                    )


if __name__ == "__main__":
    main()
