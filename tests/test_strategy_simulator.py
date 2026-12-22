"""
Unit tests for Phase 8: Pit-Stop Strategy Simulator and final Random Forest pipeline.
"""

from __future__ import annotations

import math
import unittest

from src.model_prediction import load_prediction_pipeline, predict_lap_time
from src.strategy_simulator import RaceContext, compare_strategies, simulate_strategy


class TestStrategySimulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = load_prediction_pipeline()
        cls.base_context = RaceContext(
            year=2024,
            round=1,
            circuitRef="bahrain",
            driverRef="max_verstappen",
            constructorRef="red_bull",
            grid=1,
            alt=7,
            current_lap=15,
            total_laps=40,
            current_stint_number=1,
            current_tyre_age=15,
            prev_lap_time=95.2,
            recent_avg_lap_time=95.4,
            has_weather_data=0,
            has_pit_stop_data=1,
        )

    def test_1_predicted_lap_times_numeric_and_finite(self) -> None:
        res = simulate_strategy(self.pipeline, self.base_context, "No Stop", [], pit_loss_sec=22.0)
        laps = res["progression_df"]["predicted_lap_time_sec"]
        self.assertTrue(all(isinstance(v, float) and math.isfinite(v) and v > 0 for v in laps))

    def test_2_pit_stop_time_loss_added_correctly(self) -> None:
        res = simulate_strategy(self.pipeline, self.base_context, "1-Stop", [25], pit_loss_sec=23.5)
        self.assertAlmostEqual(res["total_pit_loss_sec"], 23.5, places=6)
        prog = res["progression_df"]
        pit_row = prog[prog["lap"] == 25].iloc[0]
        self.assertTrue(bool(pit_row["is_pit_stop"]))
        self.assertAlmostEqual(
            pit_row["total_lap_time_sec"],
            pit_row["predicted_lap_time_sec"] + 23.5,
            places=6,
        )

    def test_3_tyre_age_resets_after_simulated_pit_stop(self) -> None:
        res = simulate_strategy(self.pipeline, self.base_context, "1-Stop", [25], pit_loss_sec=22.0)
        prog = res["progression_df"].set_index("lap")
        # Before pit stop on lap 24: 15 + (24 - 15) = 24
        self.assertEqual(int(prog.loc[24, "tyre_age_estimated"]), 24)
        # On pit lap 25: resets to 1 and stint increments to 2
        self.assertEqual(int(prog.loc[25, "tyre_age_estimated"]), 1)
        self.assertEqual(int(prog.loc[25, "stint_number"]), 2)
        # Lap 26: increments to 2
        self.assertEqual(int(prog.loc[26, "tyre_age_estimated"]), 2)

    def test_4_no_future_actual_lap_time_data_used(self) -> None:
        # Simulator accepts only RaceContext (known at current_lap) and pipeline,
        # never reading final_f1_dataset.csv or any future actual lap times.
        res_a = simulate_strategy(self.pipeline, self.base_context, "No Stop", [], pit_loss_sec=22.0)
        self.assertEqual(len(res_a["progression_df"]), self.base_context.total_laps - self.base_context.current_lap)

    def test_5_strategies_with_different_pit_laps_compared_correctly(self) -> None:
        summary_df, _ = compare_strategies(
            self.pipeline,
            self.base_context,
            pit_loss_sec=22.0,
            one_stop_lap=26,
            two_stop_laps=[22, 32],
            user_defined_laps=[28],
        )
        self.assertEqual(len(summary_df), 4)
        self.assertAlmostEqual(float(summary_df.iloc[0]["delta_to_fastest_sec"]), 0.0, places=6)
        self.assertTrue((summary_df["delta_to_fastest_sec"] >= 0.0).all())

    def test_6_invalid_inputs_handled_safely(self) -> None:
        with self.assertRaises(ValueError):
            simulate_strategy(self.pipeline, self.base_context, "Invalid Lap", [10], pit_loss_sec=22.0)
        with self.assertRaises(ValueError):
            simulate_strategy(self.pipeline, self.base_context, "Negative Loss", [25], pit_loss_sec=-5.0)
        with self.assertRaises(ValueError):
            simulate_strategy(self.pipeline, self.base_context, "Duplicate Stop", [25, 25], pit_loss_sec=22.0)

    def test_7_works_with_final_saved_random_forest_pipeline(self) -> None:
        sample_row = {
            "year": 2024,
            "round": 1,
            "lap": 16,
            "grid": 1,
            "alt": 7,
            "stint_number": 1.0,
            "tyre_age": 16.0,
            "has_pit_stop_data": 1,
            "prev_lap_time": 95.2,
            "recent_avg_lap_time": 95.4,
            "air_temp_c": float("nan"),
            "track_temp_c": float("nan"),
            "humidity_pct": float("nan"),
            "wind_speed_kmh": float("nan"),
            "has_weather_data": 0,
            "circuitRef": "bahrain",
            "driverRef": "max_verstappen",
            "constructorRef": "red_bull",
        }
        pred = predict_lap_time(self.pipeline, sample_row)
        self.assertIsInstance(pred, float)
        self.assertTrue(math.isfinite(pred))

    def test_8_pit_stop_near_end_of_race(self) -> None:
        near_end_lap = self.base_context.total_laps - 1
        res = simulate_strategy(self.pipeline, self.base_context, "Late Stop", [near_end_lap], pit_loss_sec=22.0)
        prog = res["progression_df"].set_index("lap")
        self.assertTrue(bool(prog.loc[near_end_lap, "is_pit_stop"]))
        self.assertEqual(int(prog.loc[near_end_lap, "tyre_age_estimated"]), 1)
        self.assertEqual(int(prog.loc[self.base_context.total_laps, "tyre_age_estimated"]), 2)

    def test_9_multiple_pit_stops(self) -> None:
        stops = [20, 27, 34]
        res = simulate_strategy(self.pipeline, self.base_context, "3-Stop", stops, pit_loss_sec=20.0)
        self.assertEqual(res["number_of_stops"], 3)
        self.assertAlmostEqual(res["total_pit_loss_sec"], 60.0, places=6)
        prog = res["progression_df"].set_index("lap")
        self.assertEqual(int(prog.loc[self.base_context.total_laps, "stint_number"]), 4)

    def test_10_zero_remaining_laps_and_invalid_race_states(self) -> None:
        zero_rem = RaceContext(
            year=2024, round=1, circuitRef="bahrain", driverRef="max_verstappen",
            constructorRef="red_bull", grid=1, alt=7, current_lap=40, total_laps=40,
            current_stint_number=1, current_tyre_age=15, prev_lap_time=95.2, recent_avg_lap_time=95.4,
        )
        with self.assertRaises(ValueError):
            simulate_strategy(self.pipeline, zero_rem, "Zero Remaining", [], pit_loss_sec=22.0)

        bad_tyre = RaceContext(
            year=2024, round=1, circuitRef="bahrain", driverRef="max_verstappen",
            constructorRef="red_bull", grid=1, alt=7, current_lap=15, total_laps=40,
            current_stint_number=1, current_tyre_age=0, prev_lap_time=95.2, recent_avg_lap_time=95.4,
        )
        with self.assertRaises(ValueError):
            simulate_strategy(self.pipeline, bad_tyre, "Bad Tyre Age", [], pit_loss_sec=22.0)

        bad_pace = RaceContext(
            year=2024, round=1, circuitRef="bahrain", driverRef="max_verstappen",
            constructorRef="red_bull", grid=1, alt=7, current_lap=15, total_laps=40,
            current_stint_number=1, current_tyre_age=10, prev_lap_time=float("nan"), recent_avg_lap_time=95.4,
        )
        with self.assertRaises(ValueError):
            simulate_strategy(self.pipeline, bad_pace, "NaN Pace", [], pit_loss_sec=22.0)

    def test_11_equal_comparison_conditions_across_strategies(self) -> None:
        expected_rem = self.base_context.total_laps - self.base_context.current_lap
        summary_df, prog_map = compare_strategies(
            self.pipeline, self.base_context, pit_loss_sec=22.0,
            one_stop_lap=26, two_stop_laps=[22, 32], user_defined_laps=[28],
        )
        self.assertTrue((summary_df["remaining_laps"] == expected_rem).all())
        for prog in prog_map.values():
            self.assertEqual(len(prog), expected_rem)
            self.assertEqual(int(prog["lap"].iloc[0]), self.base_context.current_lap + 1)
            self.assertEqual(int(prog["lap"].iloc[-1]), self.base_context.total_laps)

    def test_12_remaining_race_time_calculation_exact(self) -> None:
        res = simulate_strategy(self.pipeline, self.base_context, "1-Stop", [25], pit_loss_sec=21.5)
        prog = res["progression_df"]
        expected_total = float(prog["predicted_lap_time_sec"].sum()) + 21.5
        self.assertAlmostEqual(res["predicted_remaining_race_time_sec"], expected_total, places=6)
        self.assertEqual(res["remaining_laps"], self.base_context.total_laps - self.base_context.current_lap)

    def test_13_no_double_counting_of_pit_stop_losses(self) -> None:
        res = simulate_strategy(self.pipeline, self.base_context, "2-Stop", [22, 32], pit_loss_sec=22.0)
        prog = res["progression_df"]
        self.assertEqual(int(prog["is_pit_stop"].sum()), 2)
        self.assertAlmostEqual(float(prog["pit_loss_sec"].sum()), 44.0, places=6)
        self.assertAlmostEqual(res["total_pit_loss_sec"], 44.0, places=6)
        non_pit = prog[~prog["is_pit_stop"]]
        self.assertTrue((non_pit["pit_loss_sec"] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
