import os
import tempfile
import unittest
from datetime import datetime, timedelta

import db
import model
import training


class SmartPlateAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_smartplate.db")
        self.bundle_path = os.path.join(self.tmp_dir.name, "test_champion.pkl")
        db.set_sqlite_override(self.db_path)
        db.init_database()
        self.records = db.load_logs_from_db()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_1_quantile_ordering_and_calibration(self):
        X = [training.encode_row(r) for r in self.records]
        y = [float(r["ActualMeals"]) for r in self.records]
        split = len(X) - 30
        q_models = training.train_quantile_suite(X[:split], y[:split])

        # Verify non-negativity and strict monotonic ordering q10 <= q25 <= q50 <= q75 <= q90
        preds = training.predict_quantiles_monotonic(q_models, X[split:])
        for p in preds:
            self.assertGreaterEqual(p["q10"], 0.0)
            self.assertLessEqual(p["q10"], p["q25"])
            self.assertLessEqual(p["q25"], p["q50"])
            self.assertLessEqual(p["q50"], p["q75"])
            self.assertLessEqual(p["q75"], p["q90"])

        # Verify out-of-sample chronological calibration metrics
        cal = training.evaluate_quantile_calibration(q_models, X[split:], y[split:])
        self.assertTrue(cal["monotonic_verified"])
        self.assertGreater(cal["coverage_80_pct"], 40.0)
        self.assertGreater(cal["mean_pinball_loss"], 0.0)

    def test_2_champion_promotion_and_rejection_retains_previous_champion(self):
        # Bootstrap initial champion
        champ1, reg1 = training.champion_challenger_evaluate(self.records, bundle_path=self.bundle_path)
        self.assertEqual(reg1["status"], "CHAMPION_ACTIVE")
        initial_version = champ1["version_id"]

        # Simulate a rejected challenger (worse validation MAE) -> must retain previous champion!
        retained_bundle, reg2 = training.champion_challenger_evaluate(
            self.records,
            bundle_path=self.bundle_path,
            force_reject_for_test=True,
        )
        self.assertEqual(reg2["status"], "CHALLENGER_REJECTED")
        self.assertFalse(retained_bundle["promoted"])
        self.assertEqual(retained_bundle["version_id"], initial_version)
        self.assertEqual(retained_bundle["status"], "CHAMPION_ACTIVE")

    def test_3_benchmark_prediction_consistency(self):
        bench = training.run_walk_forward_benchmark(self.records)
        best_algo = bench["best_algo"]
        self.assertEqual(bench["best_mae"], bench["mae_scores"][best_algo])
        for row in bench["val_rows"]:
            self.assertEqual(row["WinnerAlgo"], best_algo)

    def test_4_database_atomic_rollback_on_failure(self):
        before_canteen_cnt = len(db.load_logs_from_db())
        before_closing_cnt = len(db.load_closing_logs(limit=100))

        with self.assertRaises(RuntimeError):
            db.record_closing_with_linkage(
                service_date="2026-12-05",
                menu_type="Hyderabadi Veg Biryani",
                initial_prepared=500,
                replenished_meals=0,
                actual_consumed=480,
                forecast_id=None,
                attendance=1000,
                weather="Sunny",
                event="Normal Day",
                recorded_by="Test Runner",
                _simulate_second_write_failure=True,
            )

        # Verify BOTH closing_logs AND canteen_logs rolled back cleanly
        self.assertEqual(len(db.load_logs_from_db()), before_canteen_cnt)
        self.assertEqual(len(db.load_closing_logs(limit=100)), before_closing_cnt)

    def test_5_invalid_forecast_id_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            db.record_closing_with_linkage(
                service_date="2026-12-05",
                menu_type="Hyderabadi Veg Biryani",
                initial_prepared=500,
                replenished_meals=0,
                actual_consumed=480,
                forecast_id="FC-99999999-FAKE",
                attendance=1000,
                weather="Sunny",
                event="Normal Day",
                recorded_by="Test Runner",
            )
        self.assertIn("does not exist", str(ctx.exception))

    def test_6_forecast_date_and_menu_mismatch_rejected(self):
        # Issue valid forecast for 2026-12-05 (Saturday)
        fid = db.issue_forecast_record(
            service_date="2026-12-05",
            day_name="Sat",
            menu_type="Hyderabadi Veg Biryani",
            attendance=1000,
            weather="Sunny",
            event="Normal Day",
            q_preds={"q10": 450, "q25": 480, "q50": 510, "q75": 540, "q90": 570},
            rec_prep=535,
            crit_fractile=0.471,
            model_version="GradientBoosting-v365.0",
            issued_by="Canteen Manager",
        )

        # Mismatched day_name when issuing forecast must raise ValueError
        with self.assertRaises(ValueError):
            db.issue_forecast_record(
                service_date="2026-12-05",
                day_name="Mon",
                menu_type="Hyderabadi Veg Biryani",
                attendance=1000,
                weather="Sunny",
                event="Normal Day",
                q_preds={"q10": 450, "q25": 480, "q50": 510, "q75": 540, "q90": 570},
                rec_prep=535,
                crit_fractile=0.471,
                model_version="GradientBoosting-v365.0",
                issued_by="Canteen Manager",
            )

        # Mismatched date on closing log must raise ValueError
        with self.assertRaises(ValueError):
            db.record_closing_with_linkage(
                service_date="2026-12-06",
                menu_type="Hyderabadi Veg Biryani",
                initial_prepared=535,
                replenished_meals=0,
                actual_consumed=500,
                forecast_id=fid,
                attendance=1000,
                weather="Sunny",
                event="Normal Day",
                recorded_by="Kitchen Staff",
            )

        # Mismatched menu on closing log must raise ValueError
        with self.assertRaises(ValueError):
            db.record_closing_with_linkage(
                service_date="2026-12-05",
                menu_type="Masala Dosa & Idli Combo",
                initial_prepared=535,
                replenished_meals=0,
                actual_consumed=500,
                forecast_id=fid,
                attendance=1000,
                weather="Sunny",
                event="Normal Day",
                recorded_by="Kitchen Staff",
            )

    def test_7_csv_duplicate_and_actual_log_protection(self):
        # Record verified ACTUAL_KITCHEN_LOG for 2026-12-05
        db.record_closing_with_linkage(
            service_date="2026-12-05",
            menu_type="Hyderabadi Veg Biryani",
            initial_prepared=520,
            replenished_meals=0,
            actual_consumed=505,
            forecast_id=None,
            attendance=1000,
            weather="Sunny",
            event="Normal Day",
            recorded_by="Canteen Manager",
        )

        # Attempt to overwrite 2026-12-05 via CSV_IMPORT with duplicate rows
        csv_text = (
            "Date,DayOfWeek,ExpectedAttendance,Weather,CampusEvent,MenuType,ActualMeals,TraditionalPrep\n"
            "2026-12-05,5,1000,Sunny,Normal Day,Hyderabadi Veg Biryani,220,300\n"
            "2026-12-05,5,1000,Sunny,Normal Day,Hyderabadi Veg Biryani,220,300\n"
            "2026-12-06,6,500,Rainy,Normal Day,Masala Dosa & Idli Combo,260,300\n"
        )
        parsed = model.parse_uploaded_csv(csv_text)
        self.assertEqual(len(parsed), 2)  # Internal CSV duplicate deduplicated

        imp_res = db.insert_validated_logs(parsed, data_source="CSV_IMPORT", recorded_by="CSV Upload")
        self.assertEqual(imp_res["skipped_protected"], 1)

        # Verify ACTUAL_KITCHEN_LOG (505 meals) was NOT overwritten by CSV (220 meals)
        all_rows = db.load_logs_from_db()
        dec5 = [r for r in all_rows if r["Date"] == "2026-12-05" and r["MenuType"] == "Hyderabadi Veg Biryani"][0]
        self.assertEqual(dec5["ActualMeals"], 505)
        self.assertEqual(dec5["DataSource"], "ACTUAL_KITCHEN_LOG")

    def test_8_new_actual_kitchen_records_affect_subsequent_training(self):
        b_before, _, _ = model.train_and_evaluate(self.records, bundle_path=self.bundle_path)
        pred_before = model.predict_and_optimize(
            b_before, 0, 1000, "Sunny", "Normal Day", "Hyderabadi Veg Biryani"
        )["pred_meals"]

        # Insert 15 new actual kitchen logs reflecting higher Monday biryani consumption
        base_dt = datetime(2026, 12, 7)
        for i in range(15):
            d_str = (base_dt + timedelta(days=i * 7)).strftime("%Y-%m-%d")
            db.record_closing_with_linkage(
                service_date=d_str,
                menu_type="Hyderabadi Veg Biryani",
                initial_prepared=820,
                replenished_meals=0,
                actual_consumed=790,
                forecast_id=None,
                attendance=1000,
                weather="Sunny",
                event="Normal Day",
                recorded_by="Canteen Manager",
            )

        updated_records = db.load_logs_from_db()
        b_after, _, _ = model.train_and_evaluate(updated_records, bundle_path=self.bundle_path)
        pred_after = model.predict_and_optimize(
            b_after, 0, 1000, "Sunny", "Normal Day", "Hyderabadi Veg Biryani"
        )["pred_meals"]

        self.assertEqual(b_after["provenance"]["ACTUAL_KITCHEN_LOG"], 15)
        self.assertGreater(pred_after, pred_before)


if __name__ == "__main__":
    unittest.main()
