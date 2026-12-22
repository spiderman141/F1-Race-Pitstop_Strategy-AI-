"""
app.py - Phase 9 Interactive Streamlit Dashboard for the F1 Race Strategy
Analysis & Pit-Stop Decision Support System.

Reuses src/model_prediction.py, src/strategy_simulator.py, and
src/dashboard_utils.py without retraining models or duplicating simulator logic.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard_utils import (
    GROUPED_METRICS_PATH,
    PROJECT_ROOT,
    build_context_defaults,
    get_dataset_statistics,
    load_dashboard_dataset,
    load_metrics_json,
    make_lap_progression_chart,
    make_pit_timeline_chart,
    make_strategy_bar_chart,
    make_tyre_age_chart,
    parse_pit_laps_text,
)
from src.model_prediction import load_v2_prediction_pipeline
from src.strategy_simulator import RaceContext, compare_v2_compound_strategies

COMPOUND_OPTIONS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
V2_METRICS_PATH = PROJECT_ROOT / "models" / "v2_chronological_metrics.json"

st.set_page_config(
    page_title="F1 Race Strategy AI",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark F1-inspired racing theme CSS
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0D10;
        color: #F5F7FA;
    }
    section[data-testid="stSidebar"] {
        background-color: #12161F;
        border-right: 2px solid #E10600;
    }
    .f1-header {
        background: linear-gradient(90deg, #151922 0%, #1F1215 100%);
        border-left: 5px solid #E10600;
        padding: 1.1rem 1.4rem;
        border-radius: 6px;
        margin-bottom: 1.2rem;
    }
    .f1-header h1 {
        margin: 0;
        font-size: 1.9rem;
        letter-spacing: 0.5px;
        color: #FFFFFF;
    }
    .f1-header p {
        margin: 0.35rem 0 0 0;
        color: #B8C1CE;
        font-size: 0.96rem;
    }
    div[data-testid="stMetric"] {
        background-color: #151922;
        border: 1px solid #262C3A;
        border-top: 3px solid #E10600;
        padding: 0.85rem 1rem;
        border-radius: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading V2 compound-aware Random Forest pipeline...")
def get_pipeline():
    return load_v2_prediction_pipeline()


@st.cache_data(show_spinner="Loading historical F1 dataset...")
def get_dataset() -> pd.DataFrame:
    return load_dashboard_dataset()


PAGES = [
    "Home",
    "Race Configuration",
    "Strategy Simulator",
    "Strategy Comparison",
    "Model Information",
]


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="f1-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def set_page(page_name: str) -> None:
    st.session_state.active_page = page_name


def main() -> None:
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"

    df = get_dataset()
    pipeline = get_pipeline()
    v2_metrics = load_metrics_json(V2_METRICS_PATH)
    chrono_metrics = load_metrics_json()
    grouped_metrics = load_metrics_json(GROUPED_METRICS_PATH)

    # Sidebar Navigation (bound directly via key="active_page")
    st.sidebar.markdown("## 🏎️ F1 Strategy AI")
    st.sidebar.caption("Pit-Stop Decision Support System")
    selected_page = st.sidebar.radio(
        "Navigation",
        PAGES,
        key="active_page",
    )
    st.sidebar.markdown("---")
    st.sidebar.info(
        "Model estimates use historical Kaggle F1 data. "
        "Tyre age is estimated from pit-stop records; missing weather/compound "
        "data is never fabricated."
    )

    # Ensure a default RaceContext exists in session_state
    if "race_context" not in st.session_state:
        defaults = build_context_defaults(df, year=2024, circuit_ref="bahrain", driver_ref="max_verstappen")
        st.session_state.race_context = RaceContext(**defaults)
        st.session_state.pit_loss_sec = 22.0

    # ------------------------------------------------------------------
    # A. HOME
    # ------------------------------------------------------------------
    if selected_page == "Home":
        render_header(
            "F1 Race Strategy Analysis & Pit-Stop Decision Support System",
            "Data-driven lap-time prediction and pit-stop strategy simulation powered by Scikit-learn and Streamlit.",
        )

        stats = get_dataset_statistics(df)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Valid Laps", f"{stats['total_laps']:,}")
        c2.metric("Seasons Covered", f"{stats['min_year']}–{stats['max_year']}")
        c3.metric("Unique Races", f"{stats['unique_races']:,}")
        c4.metric("Drivers / Circuits", f"{stats['unique_drivers']} / {stats['unique_circuits']}")

        st.subheader("Deployment Model Performance (V2 Compound-Aware, 2023–2024 Holdout)")
        rf_row = next(
            (r for r in v2_metrics.get("comparison", []) if r["model"] == "TunedRandomForest"),
            None,
        )
        if rf_row:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Selected Model", "Tuned Random Forest (V2)")
            m2.metric("MAE", f"{rf_row['mae']:.4f} s")
            m3.metric("RMSE", f"{rf_row['rmse']:.4f} s")
            m4.metric("R² Score", f"{rf_row['r2']:.4f}")

        st.markdown("### Quick Navigation")
        nav_cols = st.columns(4)
        nav_cols[0].button("Configure Race", width="stretch", on_click=set_page, args=("Race Configuration",))
        nav_cols[1].button("Run Strategy Simulator", width="stretch", on_click=set_page, args=("Strategy Simulator",))
        nav_cols[2].button("Compare Strategies", width="stretch", on_click=set_page, args=("Strategy Comparison",))
        nav_cols[3].button("View Model Info", width="stretch", on_click=set_page, args=("Model Information",))

    # ------------------------------------------------------------------
    # B. RACE CONFIGURATION
    # ------------------------------------------------------------------
    elif selected_page == "Race Configuration":
        render_header(
            "Race Configuration",
            "Select a historical season, circuit, driver, and current race state to seed the simulator.",
        )

        years = sorted(df["year"].unique().tolist(), reverse=True)
        col1, col2, col3 = st.columns(3)
        sel_year = col1.selectbox("Season (Year)", years, index=years.index(st.session_state.race_context.year))

        circuits = sorted(df[df["year"] == sel_year]["circuitRef"].unique().tolist())
        curr_circ = st.session_state.race_context.circuitRef
        circ_idx = circuits.index(curr_circ) if curr_circ in circuits else 0
        sel_circuit = col2.selectbox("Grand Prix / Circuit", circuits, index=circ_idx)

        drivers = sorted(
            df[(df["year"] == sel_year) & (df["circuitRef"] == sel_circuit)]["driverRef"].unique().tolist()
        )
        curr_drv = st.session_state.race_context.driverRef
        drv_idx = drivers.index(curr_drv) if curr_drv in drivers else 0
        sel_driver = col3.selectbox("Driver", drivers, index=drv_idx)

        defaults = build_context_defaults(df, sel_year, sel_circuit, sel_driver)
        constructors = sorted(df["constructorRef"].unique().tolist())
        const_idx = constructors.index(defaults["constructorRef"]) if defaults["constructorRef"] in constructors else 0

        with st.form("race_config_form"):
            c_a, c_b, c_c, c_d = st.columns(4)
            sel_constructor = c_a.selectbox("Constructor", constructors, index=const_idx)
            total_laps = c_b.number_input("Total Race Laps", min_value=5, max_value=100, value=int(defaults["total_laps"]))
            current_lap = c_c.number_input(
                "Current Lap",
                min_value=1,
                max_value=max(1, int(total_laps) - 1),
                value=min(int(defaults["current_lap"]), max(1, int(total_laps) - 1)),
            )
            current_tyre_age = c_d.number_input(
                "Current Estimated Tyre Age (laps)",
                min_value=1,
                max_value=80,
                value=int(defaults["current_tyre_age"]),
            )

            c_e, c_f, c_g, c_h = st.columns(4)
            prev_lap_time = c_e.number_input(
                "Previous Lap Time (s)",
                min_value=30.0,
                max_value=300.0,
                value=float(defaults["prev_lap_time"]),
                step=0.1,
            )
            recent_avg_lap_time = c_f.number_input(
                "Recent Average Lap Time (s)",
                min_value=30.0,
                max_value=300.0,
                value=float(defaults["recent_avg_lap_time"]),
                step=0.1,
            )
            pit_loss_sec = c_g.number_input(
                "Pit-Stop Time Loss (s)",
                min_value=0.0,
                max_value=60.0,
                value=float(st.session_state.get("pit_loss_sec", 22.0)),
                step=0.5,
            )
            curr_comp = st.session_state.race_context.current_tire_compound
            comp_idx = COMPOUND_OPTIONS.index(curr_comp) if curr_comp in COMPOUND_OPTIONS else 1
            current_compound = c_h.selectbox("Current Tyre Compound", COMPOUND_OPTIONS, index=comp_idx)

            submitted = st.form_submit_button("Save Race Configuration", type="primary")
            if submitted:
                st.session_state.race_context = RaceContext(
                    year=int(sel_year),
                    round=int(defaults["round"]),
                    circuitRef=sel_circuit,
                    driverRef=sel_driver,
                    constructorRef=sel_constructor,
                    grid=int(defaults["grid"]),
                    alt=int(defaults["alt"]),
                    current_lap=int(current_lap),
                    total_laps=int(total_laps),
                    current_stint_number=int(defaults["current_stint_number"]),
                    current_tyre_age=int(current_tyre_age),
                    prev_lap_time=float(prev_lap_time),
                    recent_avg_lap_time=float(recent_avg_lap_time),
                    air_temp_c=defaults["air_temp_c"],
                    track_temp_c=defaults["track_temp_c"],
                    humidity_pct=defaults["humidity_pct"],
                    wind_speed_kmh=defaults["wind_speed_kmh"],
                    has_weather_data=int(defaults["has_weather_data"]),
                    has_pit_stop_data=int(defaults["has_pit_stop_data"]),
                    current_tire_compound=current_compound,
                )
                st.session_state.pit_loss_sec = float(pit_loss_sec)
                st.success("Race configuration saved! Open Strategy Simulator or Strategy Comparison.")

    # ------------------------------------------------------------------
    # C. STRATEGY SIMULATOR
    # ------------------------------------------------------------------
    elif selected_page == "Strategy Simulator":
        ctx: RaceContext = st.session_state.race_context
        remaining = ctx.total_laps - ctx.current_lap
        render_header(
            "Pit-Stop Strategy Simulator",
            f"Active Context: {ctx.year} {ctx.circuitRef} | {ctx.driverRef} ({ctx.constructorRef}) | "
            f"Lap {ctx.current_lap}/{ctx.total_laps} ({remaining} remaining laps)",
        )

        if remaining < 4:
            st.error("At least 4 remaining laps are required to compare 1-stop and 2-stop strategies.")
            return

        col1, col2, col3, col4 = st.columns(4)
        pit_loss = col1.slider("Pit-Stop Time Loss (s)", 10.0, 40.0, float(st.session_state.get("pit_loss_sec", 22.0)), 0.5)
        one_stop_lap = col2.number_input(
            "1-Stop Pit Lap",
            min_value=ctx.current_lap + 1,
            max_value=ctx.total_laps - 1,
            value=ctx.current_lap + remaining // 2,
        )
        two_stop_1 = col3.number_input(
            "2-Stop: First Pit Lap",
            min_value=ctx.current_lap + 1,
            max_value=ctx.total_laps - 2,
            value=ctx.current_lap + max(1, remaining // 3),
        )
        two_stop_2 = col4.number_input(
            "2-Stop: Second Pit Lap",
            min_value=int(two_stop_1) + 1,
            max_value=ctx.total_laps - 1,
            value=max(int(two_stop_1) + 1, ctx.current_lap + (2 * remaining) // 3),
        )

        c_comp1, c_comp2, c_comp3 = st.columns(3)
        one_stop_comp = c_comp1.selectbox("1-Stop Next Compound", COMPOUND_OPTIONS, index=2)
        two_stop_comp1 = c_comp2.selectbox("2-Stop Stint 2 Compound", COMPOUND_OPTIONS, index=1)
        two_stop_comp2 = c_comp3.selectbox("2-Stop Stint 3 Compound", COMPOUND_OPTIONS, index=2)

        custom_text = st.text_input(
            "User-Defined Pit-Stop Laps (comma-separated, leave blank for none)",
            value=str(ctx.current_lap + max(2, remaining // 4)),
        )

        if st.button("Run Pit-Stop Simulation", type="primary") or "sim_summary" not in st.session_state:
            try:
                user_laps = parse_pit_laps_text(custom_text)
                summary_df, prog_map = compare_v2_compound_strategies(
                    pipeline,
                    ctx,
                    pit_loss_sec=float(pit_loss),
                    one_stop_lap=int(one_stop_lap),
                    one_stop_compound=one_stop_comp,
                    two_stop_laps=[int(two_stop_1), int(two_stop_2)],
                    two_stop_compounds=(two_stop_comp1, two_stop_comp2),
                    user_defined_laps=user_laps,
                    user_strategy_name="User-Defined Strategy",
                )
                st.session_state.sim_summary = summary_df
                st.session_state.sim_prog = prog_map
                st.session_state.pit_loss_sec = float(pit_loss)
            except ValueError as err:
                st.error(f"Invalid simulation input: {err}")
                return

        summary_df = st.session_state.sim_summary
        prog_map = st.session_state.sim_prog
        best_row = summary_df.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Fastest Simulated", str(best_row["strategy"]))
        k2.metric("Remaining Race Time", f"{best_row['predicted_remaining_race_time_sec']:.2f} s")
        k3.metric("Total Pit Loss", f"{best_row['total_pit_loss_sec']:.1f} s")
        k4.metric("Avg Predicted Lap", f"{best_row['average_predicted_lap_time_sec']:.3f} s")

        st.dataframe(summary_df, width="stretch", hide_index=True)
        st.plotly_chart(make_tyre_age_chart(prog_map), width="stretch")
        st.caption(
            "Disclaimer: All values are model-based estimates over the remaining laps only. "
            "Tyre age is estimated from pit-stop history and does not represent actual tyre compounds."
        )

    # ------------------------------------------------------------------
    # D. STRATEGY COMPARISON
    # ------------------------------------------------------------------
    elif selected_page == "Strategy Comparison":
        render_header(
            "Strategy Comparison & Visual Analytics",
            "Compare predicted remaining race times, lap-by-lap pace progression, and pit-stop timelines.",
        )

        if "sim_summary" not in st.session_state:
            st.warning("Run a simulation in the Strategy Simulator tab first.")
            return

        summary_df = st.session_state.sim_summary
        prog_map = st.session_state.sim_prog
        fastest = summary_df.iloc[0]

        st.success(
            f"Fastest Simulated Strategy: **{fastest['strategy']}** "
            f"({fastest['predicted_remaining_race_time_sec']:.2f} s over {int(fastest['remaining_laps'])} remaining laps) — "
            "model-based estimate, not a guaranteed real-world optimal strategy."
        )

        c1, c2 = st.columns(2)
        c1.plotly_chart(make_strategy_bar_chart(summary_df), width="stretch")
        c2.plotly_chart(make_lap_progression_chart(prog_map), width="stretch")

        st.plotly_chart(make_pit_timeline_chart(prog_map), width="stretch")
        st.subheader("Detailed Strategy Comparison Table")
        st.dataframe(summary_df, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # E. MODEL INFORMATION
    # ------------------------------------------------------------------
    elif selected_page == "Model Information":
        render_header(
            "Model Information & Data Provenance",
            "Architecture, chronological evaluation metrics, dataset lineage, and known limitations.",
        )

        st.subheader("Deployment Model (V2 Compound-Aware)")
        st.write(
            "- **Model**: `TunedRandomForest` (`n_estimators=120`, `max_depth=18`, `min_samples_leaf=5`) trained on `2018–2024` racing laps (`144,990` rows, pit-out laps excluded).\n"
            "- **Artifact**: `models/final_v2_compound_pipeline.joblib`\n"
            "- **Added V2 Features**: Real stint-level `tire_compound` (from `f1_pitstops_2018_2024.csv`), fuel-load proxy (`race_total_laps`, `laps_remaining`, `race_progress`), and `pace_trend`."
        )

        if v2_metrics:
            st.subheader(
                f"V2 Chronological Evaluation (Train: {v2_metrics.get('train_years')}, "
                f"Test: {v2_metrics.get('test_years')})"
            )
            st.dataframe(pd.DataFrame(v2_metrics.get("comparison", [])), width="stretch", hide_index=True)

        if chrono_metrics:
            st.subheader(
                f"Chronological Evaluation (Train: {chrono_metrics.get('train_years')}, "
                f"Test: {chrono_metrics.get('test_years')})"
            )
            st.dataframe(pd.DataFrame(chrono_metrics.get("comparison", [])), width="stretch", hide_index=True)

        if grouped_metrics:
            st.subheader(
                f"Race-Grouped Evaluation ({grouped_metrics.get('train_races')} Train Races / "
                f"{grouped_metrics.get('test_races')} Test Races)"
            )
            st.dataframe(pd.DataFrame(grouped_metrics.get("comparison", [])), width="stretch", hide_index=True)

        st.subheader("Data Provenance & Known Limitations")
        st.markdown(
            """
            - **Primary Dataset**: *Formula 1 World Championship (1950–2024)* by Rohan Rao on Kaggle (`data/raw/`).
            - **Supplementary Weather**: Race-level weather attributes (`2018–2024`) joined from `f1_pitstops_2018_2024.csv`; missing weather (`76.68%`) is preserved as `NaN`.
            - **Estimated Tyre Age**: `tyre_age` and `stint_number` are derived from `pit_stops.csv` (`2011+` only) and are not onboard tyre telemetry.
            - **No Tyre Compound Labels**: Primary Kaggle CSVs lack Soft/Medium/Hard compound labels, so compound-specific grip and tyre-cliff behavior are not modeled.
            - **No Safety Car / Traffic Modeling**: Random race disruptions and overtaking traffic are not simulated.
            """
        )


if __name__ == "__main__":
    main()
