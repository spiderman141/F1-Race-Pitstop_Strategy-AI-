"""
Unit tests for Phase 9 Streamlit dashboard utilities and integrations.
"""

from __future__ import annotations

import unittest

import plotly.graph_objects as go

from src.dashboard_utils import (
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
from src.model_prediction import load_prediction_pipeline
from src.strategy_simulator import RaceContext, compare_strategies


class TestDashboard(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_dashboard_dataset()
        cls.pipeline = load_prediction_pipeline()

    def test_dataset_and_statistics(self) -> None:
        stats = get_dataset_statistics(self.df)
        self.assertEqual(stats["total_laps"], 549241)
        self.assertGreater(stats["unique_races"], 500)
        self.assertGreater(stats["unique_drivers"], 100)

    def test_race_and_driver_selection_defaults(self) -> None:
        defaults = build_context_defaults(
            self.df, year=2024, circuit_ref="bahrain", driver_ref="max_verstappen", current_lap=15
        )
        ctx = RaceContext(**defaults)
        self.assertEqual(ctx.year, 2024)
        self.assertEqual(ctx.circuitRef, "bahrain")
        self.assertEqual(ctx.driverRef, "max_verstappen")
        self.assertGreater(ctx.prev_lap_time, 30.0)
        self.assertGreater(ctx.recent_avg_lap_time, 30.0)

    def test_invalid_inputs_handled(self) -> None:
        with self.assertRaises(ValueError):
            parse_pit_laps_text("24, abc")
        with self.assertRaises(ValueError):
            build_context_defaults(self.df, year=2024, circuit_ref="nonexistent", driver_ref="max_verstappen")

    def test_simulation_and_plotly_charts(self) -> None:
        defaults = build_context_defaults(
            self.df, year=2024, circuit_ref="bahrain", driver_ref="max_verstappen", current_lap=15
        )
        ctx = RaceContext(**defaults)
        summary_df, prog_map = compare_strategies(
            self.pipeline,
            ctx,
            pit_loss_sec=22.0,
            one_stop_lap=32,
            two_stop_laps=[24, 42],
            user_defined_laps=[28],
        )
        self.assertEqual(len(summary_df), 4)

        for fig in (
            make_strategy_bar_chart(summary_df),
            make_lap_progression_chart(prog_map),
            make_tyre_age_chart(prog_map),
            make_pit_timeline_chart(prog_map),
        ):
            self.assertIsInstance(fig, go.Figure)
            self.assertGreater(len(fig.data), 0)

    def test_metrics_json_loaded(self) -> None:
        chrono = load_metrics_json()
        self.assertEqual(chrono.get("split_type"), "chronological")


if __name__ == "__main__":
    unittest.main()
