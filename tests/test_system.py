"""End-to-end automated tests for Slab-Guard PK (including Meter & Bill Photo Vision)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from slabguard.advisor import generate_slab_advice
from slabguard.database import SlabGuardDB
from slabguard.features import FEATURE_COLUMNS, engineer_features
from slabguard.ml.anomaly import EnergyAnomalyDetector
from slabguard.ml.data_generator import generate_pakistani_household_dataset
from slabguard.ml.forecaster import ElectricityForecaster
from slabguard.tariff import PakistanTariffEngine
from slabguard.vision.meter_reader import filter_meter_candidates, parse_kwh_from_qr, preprocess_meter_image
from slabguard.weather import _seasonal_fallback_forecast, compute_heat_index_c, decode_wmo_code


class TestSlabGuardSystem(unittest.TestCase):
    def test_tariff_200_unit_cliff_jump(self) -> None:
        engine = PakistanTariffEngine()
        bill_200 = engine.calculate_bill(200)
        bill_201 = engine.calculate_bill(201)
        self.assertEqual(bill_200.category, "Protected")
        self.assertEqual(bill_201.category, "Non-Protected")
        self.assertGreater(bill_201.total_bill_pkr - bill_200.total_bill_pkr, 2500.0)
        self.assertGreater(bill_201.effective_rate_per_unit, bill_200.effective_rate_per_unit * 1.8)

    def test_weather_helpers_and_fallback(self) -> None:
        self.assertEqual(decode_wmo_code(0, 42.0), "Heatwave")
        self.assertEqual(decode_wmo_code(63, 28.0), "Rain")
        hi = compute_heat_index_c(38.0, 65.0)
        self.assertGreater(hi, 42.0)
        df = _seasonal_fallback_forecast("Rawalpindi", days=10)
        self.assertEqual(len(df), 10)
        self.assertIn("heat_index_c", df.columns)

    def test_meter_photo_validation_rejects_date_time_voltage(self) -> None:
        raw_ocr = ["17-12-26", "14:32:05", "228.4", "10482.5", "kWh"]
        best, cands, note = filter_meter_candidates(raw_ocr, last_known_kwh=10475.0)
        self.assertAlmostEqual(best, 10482.5, places=1)
        self.assertIn(10482.5, cands)
        self.assertIn("Validated", note)

        # Verify QR parser
        self.assertAlmostEqual(parse_kwh_from_qr("REF:14123456789012;UNITS_CONSUMED:186;BILL:4100"), 186.0)

        # Verify OpenCV glare/contrast preprocessing runs cleanly
        dummy_img = np.full((600, 1600, 3), 180, dtype=np.uint8)
        out = preprocess_meter_image(dummy_img)
        self.assertLessEqual(out.shape[1], 640)

    def test_end_to_end_ml_and_advisor(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = SlabGuardDB(Path(tmpdir) / "test.db")
            df = generate_pakistani_household_dataset(days=365, seed=7)
            inserted = db.upsert_daily_usage_df(df)
            self.assertEqual(inserted, 365)

            feats = engineer_features(db.get_daily_usage_df())
            for col in FEATURE_COLUMNS:
                self.assertIn(col, feats.columns)

            forecaster = ElectricityForecaster(bundle_path=Path(tmpdir) / "model.pkl")
            metrics = forecaster.fit(db.get_daily_usage_df())
            self.assertLess(metrics.mae_kwh, 2.0)
            forecaster.save()

            loaded = ElectricityForecaster(bundle_path=Path(tmpdir) / "model.pkl").load()
            future_weather = _seasonal_fallback_forecast("Rawalpindi", days=12)
            pred_df = loaded.forecast_days(db.get_daily_usage_df(), future_weather)
            self.assertEqual(len(pred_df), 12)
            self.assertTrue((pred_df["pred_p10_kwh"] <= pred_df["pred_p50_kwh"]).all())
            self.assertTrue((pred_df["pred_p50_kwh"] <= pred_df["pred_p90_kwh"]).all())

            detector = EnergyAnomalyDetector(model_path=Path(tmpdir) / "anom.pkl")
            checked = detector.detect(db.get_daily_usage_df())
            self.assertIn("is_anomaly", checked.columns)

            tariff = PakistanTariffEngine()
            advice = generate_slab_advice(
                units_used_so_far=155.0,
                days_left=12,
                forecast_df=pred_df,
                tariff_engine=tariff,
                target_slab=200,
            )
            self.assertEqual(advice["mode"], "SLAB_DANGER")
            self.assertEqual(advice["recommended_usage_level"], "LOW")
            self.assertGreater(advice["bill_analysis"]["immediate_savings_pkr"], 2000.0)

    def test_meter_reading_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = SlabGuardDB(Path(tmpdir) / "meter.db")
            r1 = db.add_meter_reading(10100.0, source="esp32_pzem")
            r2 = db.add_meter_reading(10106.5, source="esp32_pzem")
            self.assertIsNone(r1["delta_kwh"])
            self.assertAlmostEqual(r2["delta_kwh"], 6.5, places=2)


    def test_video_units_extractor_ignores_non_kwh_screens(self) -> None:
        import cv2
        from slabguard.vision.video_units_extractor import _score_kwh_text, extract_kwh_units_frame

        # 1. Verify kWh / OBIS scoring rejects self-test & bare kW
        self.assertEqual(_score_kwh_text("88888888")[1], True)
        self.assertGreater(_score_kwh_text("15.8.0 T1 0000921 kWh")[0], 0)
        self.assertLess(_score_kwh_text("19.89.12 T1 0.994 kW")[0], 0)

        # 2. Synthesize a 4-second cycling meter video: 88888888 -> Serial -> 000921 kWh -> 0.99 kW
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = Path(tmpdir) / "cycle.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 5.0, (400, 240))
            screens = [
                ("88888888", ""),
                ("01112300", "ID"),
                ("0000921", "15.8.0 kWh"),
                ("0.994", "kW"),
            ]
            for big, sub in screens:
                frame = np.full((240, 400, 3), 230, dtype=np.uint8)
                cv2.rectangle(frame, (60, 55), (340, 155), (150, 160, 150), -1)
                cv2.rectangle(frame, (60, 55), (340, 155), (50, 55, 50), 3)
                cv2.putText(frame, big, (82, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (25, 25, 25), 3)
                if sub:
                    cv2.putText(frame, sub, (82, 144), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (25, 25, 25), 2)
                for _ in range(5):  # 1 second per screen
                    writer.write(frame)
            writer.release()

            extracted = extract_kwh_units_frame(vid_path, sample_fps=2.0)
            self.assertTrue(extracted.verified_kwh_screen)
            self.assertGreaterEqual(extracted.timestamp_s, 1.8)
            self.assertLessEqual(extracted.timestamp_s, 3.2)


if __name__ == "__main__":
    unittest.main()
