"""Minimal unit tests comparing existing CPU inference vs nvForest GPU inference."""
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy.sparse as sp

import predict
import predict_gpu
from data_preprocessing import FEATURES

SAMPLE_ROWS = [
    {
        "Delivery_person_Age": 28,
        "Delivery_person_Ratings": 4.6,
        "distance_km": 8.0,
        "Vehicle_condition": 1,
        "multiple_deliveries": 1,
        "prep_time_min": 10,
        "pickup_hour": 19,
        "day_of_week": 4,
        "is_weekend": 0,
        "Weather_conditions": "Sunny",
        "Road_traffic_density": "High",
        "Type_of_order": "Meal",
        "Type_of_vehicle": "motorcycle",
        "Festival": "No",
        "City": "Urban",
    },
    {
        "Delivery_person_Age": 34,
        "Delivery_person_Ratings": 4.9,
        "distance_km": 3.0,
        "Vehicle_condition": 2,
        "multiple_deliveries": 0,
        "prep_time_min": 15,
        "pickup_hour": 13,
        "day_of_week": 6,
        "is_weekend": 1,
        "Weather_conditions": "Cloudy",
        "Road_traffic_density": "Low",
        "Type_of_order": "Snack",
        "Type_of_vehicle": "scooter",
        "Festival": "No",
        "City": "Metropolitian",
    },
    {
        "Delivery_person_Age": 24,
        "Delivery_person_Ratings": 4.2,
        "distance_km": 12.5,
        "Vehicle_condition": 0,
        "multiple_deliveries": 2,
        "prep_time_min": 20,
        "pickup_hour": 21,
        "day_of_week": 5,
        "is_weekend": 1,
        "Weather_conditions": "Stormy",
        "Road_traffic_density": "Jam",
        "Type_of_order": "Buffet",
        "Type_of_vehicle": "motorcycle",
        "Festival": "Yes",
        "City": "Semi-Urban",
    },
    {
        "Delivery_person_Age": 31,
        "Delivery_person_Ratings": 4.7,
        "distance_km": 5.2,
        "Vehicle_condition": 2,
        "multiple_deliveries": 1,
        "prep_time_min": 5,
        "pickup_hour": 12,
        "day_of_week": 1,
        "is_weekend": 0,
        "Weather_conditions": "Fog",
        "Road_traffic_density": "Medium",
        "Type_of_order": "Drinks",
        "Type_of_vehicle": "electric_scooter",
        "Festival": "No",
        "City": "Urban",
    },
    {
        "Delivery_person_Age": np.nan,
        "Delivery_person_Ratings": 4.4,
        "distance_km": 6.8,
        "Vehicle_condition": 1,
        "multiple_deliveries": 0,
        "prep_time_min": np.nan,
        "pickup_hour": 18,
        "day_of_week": 2,
        "is_weekend": 0,
        "Weather_conditions": "Windy",
        "Road_traffic_density": "High",
        "Type_of_order": "Meal",
        "Type_of_vehicle": "bicycle",
        "Festival": "No",
        "City": "Metropolitian",
    },
]


class TestPredictGPU(unittest.TestCase):
    def test_lazy_model_reused(self):
        prep1, model1 = predict_gpu.load_gpu_model()
        prep2, model2 = predict_gpu.load_gpu_model()
        self.assertIs(prep1, prep2)
        self.assertIs(model1, model2)

    def test_single_prediction_matches_cpu(self):
        sample = SAMPLE_ROWS[0]
        cpu_pred = predict.predict_delivery_time(sample)
        gpu_pred = predict_gpu.predict_delivery_time_gpu(sample)

        self.assertIsInstance(gpu_pred, float)
        abs_err = abs(cpu_pred - gpu_pred)
        print(f"[single] CPU={cpu_pred:.8f} GPU={gpu_pred:.8f} abs_err={abs_err:.3e}")
        self.assertLess(abs_err, 1e-4)

    def test_batch_dicts_match_cpu(self):
        cpu_preds = np.array([predict.predict_delivery_time(r) for r in SAMPLE_ROWS], dtype=np.float64)
        gpu_preds = predict_gpu.predict_batch_gpu(SAMPLE_ROWS)

        self.assertIsInstance(gpu_preds, np.ndarray)
        self.assertEqual(gpu_preds.shape, (len(SAMPLE_ROWS),))
        max_err = float(np.max(np.abs(cpu_preds - gpu_preds)))
        print(f"[batch-dicts] n={len(SAMPLE_ROWS)} max_abs_err={max_err:.3e}")
        np.testing.assert_allclose(gpu_preds, cpu_preds, atol=1e-4, rtol=1e-5)

    def test_batch_dataframe_matches_cpu(self):
        df = pd.DataFrame(SAMPLE_ROWS).reindex(columns=FEATURES)
        cpu_preds = predict.load_model().predict(df)
        gpu_preds = predict_gpu.predict_batch_gpu(df)

        self.assertIsInstance(gpu_preds, np.ndarray)
        self.assertEqual(gpu_preds.shape, (len(df),))
        max_err = float(np.max(np.abs(cpu_preds - gpu_preds)))
        print(f"[batch-df] n={len(df)} max_abs_err={max_err:.3e}")
        np.testing.assert_allclose(gpu_preds, cpu_preds, atol=1e-4, rtol=1e-5)

    def test_empty_batch(self):
        out = predict_gpu.predict_batch_gpu([])
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (0,))

    def test_thread_safe_lazy_init(self):
        orig_prep, orig_model = predict_gpu._prep, predict_gpu._gpu_model
        results = []
        errors = []
        barrier = threading.Barrier(4)
        init_calls = 0
        count_lock = threading.Lock()

        import nvforest
        real_load = nvforest.load_from_sklearn

        def wrapped_load(*args, **kwargs):
            nonlocal init_calls
            with count_lock:
                init_calls += 1
            return real_load(*args, **kwargs)

        def worker():
            try:
                barrier.wait()
                results.append(predict_gpu.load_gpu_model())
            except Exception as exc:
                errors.append(exc)

        predict_gpu._prep, predict_gpu._gpu_model = None, None
        try:
            with patch("nvforest.load_from_sklearn", side_effect=wrapped_load):
                threads = [threading.Thread(target=worker) for _ in range(4)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
        finally:
            if not results:
                predict_gpu._prep, predict_gpu._gpu_model = orig_prep, orig_model

        self.assertEqual(errors, [])
        self.assertEqual(init_calls, 1)
        self.assertEqual(len(results), 4)
        for prep, model in results[1:]:
            self.assertIs(prep, results[0][0])
            self.assertIs(model, results[0][1])

    def test_input_type_validation(self):
        for bad in (SAMPLE_ROWS[0], "invalid", b"invalid", [SAMPLE_ROWS[0], "not-a-dict"]):
            with self.subTest(bad_type=type(bad).__name__):
                with self.assertRaises(TypeError):
                    predict_gpu.predict_batch_gpu(bad)

    def test_missing_feature_columns_rejected(self):
        bad_row = dict(SAMPLE_ROWS[0])
        del bad_row["distance_km"]
        bad_row["distnce_km"] = 8.0
        with self.assertRaises(ValueError) as ctx:
            predict_gpu.predict_batch_gpu([bad_row])
        self.assertIn("distance_km", str(ctx.exception))
        self.assertIn("distnce_km", str(ctx.exception))

        df_missing = pd.DataFrame(SAMPLE_ROWS).drop(columns=["City"])
        with self.assertRaises(ValueError) as ctx:
            predict_gpu.predict_batch_gpu(df_missing)
        self.assertIn("City", str(ctx.exception))

    def test_sparse_preprocessing_branch(self):
        prep, _ = predict_gpu.load_gpu_model()
        df = pd.DataFrame(SAMPLE_ROWS).reindex(columns=FEATURES)
        dense_expected = prep.transform(df)
        sparse_matrix = sp.csr_matrix(dense_expected)

        class SparsePrep:
            def transform(self, frame):
                return sparse_matrix

        out = predict_gpu._preprocess_to_float32(SparsePrep(), df)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        self.assertEqual(out.shape, dense_expected.shape)

        with patch.object(prep, "transform", return_value=sparse_matrix):
            gpu_preds = predict_gpu.predict_batch_gpu(df)
        cpu_preds = predict.load_model().predict(df)
        np.testing.assert_allclose(gpu_preds, cpu_preds, atol=1e-4, rtol=1e-5)

    def test_unseen_categories_match_cpu(self):
        unseen_row = dict(SAMPLE_ROWS[0])
        unseen_row.update(
            Weather_conditions="Blizzard",
            Road_traffic_density="Gridlock",
            Type_of_order="Dessert",
            Type_of_vehicle="hoverboard",
            Festival="Maybe",
            City="Rural",
        )
        cpu_pred = predict.predict_delivery_time(unseen_row)
        gpu_pred = predict_gpu.predict_delivery_time_gpu(unseen_row)
        abs_err = abs(cpu_pred - gpu_pred)
        print(f"[unseen] CPU={cpu_pred:.8f} GPU={gpu_pred:.8f} abs_err={abs_err:.3e}")
        self.assertLess(abs_err, 1e-4)

    def test_batch_chunking(self):
        df = pd.DataFrame(SAMPLE_ROWS).reindex(columns=FEATURES)
        cpu_preds = predict.load_model().predict(df)
        chunked_preds = predict_gpu.predict_batch_gpu(df, chunk_size=2)
        unchunked_preds = predict_gpu.predict_batch_gpu(df, chunk_size=None)
        np.testing.assert_array_equal(chunked_preds, unchunked_preds)
        np.testing.assert_allclose(chunked_preds, cpu_preds, atol=1e-4, rtol=1e-5)

        for bad_chunk in (0, -5, True):
            with self.assertRaises(ValueError):
                predict_gpu.predict_batch_gpu(df, chunk_size=bad_chunk)

    def test_gpu_init_failure_raises_without_fallback(self):
        orig_prep, orig_model = predict_gpu._prep, predict_gpu._gpu_model
        predict_gpu._prep, predict_gpu._gpu_model = None, None
        try:
            with patch("cupy.cuda.runtime.getDeviceCount", return_value=0):
                with self.assertRaises(RuntimeError) as ctx:
                    predict_gpu.load_gpu_model()
                self.assertIn("No CUDA-capable GPU", str(ctx.exception))
                self.assertIsNone(predict_gpu._gpu_model)

            with patch.object(predict_gpu, "MODEL_PATH", Path("models/does_not_exist.joblib")):
                with self.assertRaises(RuntimeError) as ctx:
                    predict_gpu.load_gpu_model()
                self.assertIn("Saved model not found", str(ctx.exception))
                self.assertIsNone(predict_gpu._gpu_model)

            with patch("nvforest.load_from_sklearn", side_effect=RuntimeError("kernel init boom")):
                with self.assertRaises(RuntimeError) as ctx:
                    predict_gpu.load_gpu_model()
                self.assertIn("Failed to initialize nvForest GPU model", str(ctx.exception))
                self.assertIsNone(predict_gpu._gpu_model)
        finally:
            predict_gpu._prep, predict_gpu._gpu_model = orig_prep, orig_model

    def test_gpu_inference_error_includes_context(self):
        prep, gpu_model = predict_gpu.load_gpu_model()
        with patch.object(gpu_model, "predict", side_effect=RuntimeError("OOM simulated")):
            with self.assertRaises(RuntimeError) as ctx:
                predict_gpu.predict_batch_gpu(SAMPLE_ROWS[:2])
        msg = str(ctx.exception)
        self.assertIn("shape=(2, 32)", msg)
        self.assertIn("dtype=float32", msg)
        self.assertIn("OOM simulated", msg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
