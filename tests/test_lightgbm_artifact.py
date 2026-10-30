"""Small CPU tests; no real experiment retraining is performed."""
import tempfile
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np

from lightgbm_artifact import (
    PREPROCESSOR_FIELDS, feature_code_sha256, flatten_inputs, flattened_feature_names,
    load_artifact, load_native, predict_prepared, save_artifact,
)


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(17)
        self.batch = {
            "X": rng.normal(size=(12, 2, 2)).astype(np.float32),
            "future_cal": rng.normal(size=(12, 3, 2)).astype(np.float32),
            "region_idx": np.arange(12), "province_idx": np.zeros(12, dtype=int),
            "count_scale": np.arange(12, dtype=np.float32) + 1,
            "static_cont": rng.normal(size=(12, 1)).astype(np.float32),
            "feature_names": ["a", "b"], "static_feature_names": ["static"],
        }
        flat = flatten_inputs(self.batch, np.arange(12), 0)
        self.model = lgb.LGBMRegressor(n_estimators=3, num_leaves=3, min_child_samples=1,
                                       verbosity=-1, n_jobs=1).fit(flat, np.arange(12) + 1)
        prep = dict.fromkeys(PREPROCESSOR_FIELDS)
        prep.update(region_to_idx={}, province_to_idx={}, count_scale_map={},
                    dynamic_median=np.zeros(2, dtype=np.float32), dynamic_std=np.ones(2, dtype=np.float32),
                    static_median=np.zeros(1, dtype=np.float32), static_std=np.ones(1, dtype=np.float32),
                    std_cols=[0, 1], static_std_cols=[0], feature_names=["a", "b"],
                    static_feature_names=["static"], fit_start=1, fit_end=2)
        self.artifact = {
            "format_version": 1, "schema": {"lookback": 2, "dynamic_features": ["a", "b"],
            "static_features": ["static"], "flat_features": flattened_feature_names(2, ["a", "b"], ["static"])},
            "quantile_levels": [.025, .1, .25, .5, .75, .9, .975], "preprocessor": prep,
            "horizons": [{"mean_model": self.model, "kappa": 2., "quantile_models": [self.model] * 7} for _ in range(3)],
        }

    def test_code_hash_ignores_only_line_endings(self):
        self.assertEqual(feature_code_sha256(b"a\r\nb\r\n"), feature_code_sha256(b"a\nb\n"))
        self.assertNotEqual(feature_code_sha256(b"a\nb\n"), feature_code_sha256(b"a\nc\n"))

    def test_flatten_matches_original_row_loop_exactly(self):
        for h in range(3):
            expected = np.stack([np.concatenate([
                self.batch["X"][i].ravel(), self.batch["future_cal"][i, h].ravel(),
                [self.batch["region_idx"][i], self.batch["province_idx"][i], np.log1p(self.batch["count_scale"][i])],
                self.batch["static_cont"][i].ravel(),
            ]) for i in [5, 1, 9]])
            # log1p must preserve the reference's scalar float32 arithmetic.
            np.testing.assert_array_equal(flatten_inputs(self.batch, [5, 1, 9], h), expected)

    def test_pickle_and_native_roundtrip(self):
        expected = predict_prepared(self.artifact, self.batch)
        with tempfile.TemporaryDirectory() as temp:
            path = save_artifact(self.artifact, temp)
            with self.assertRaisesRegex(ValueError, "trusted"):
                load_artifact(path)
            for loaded in (load_artifact(path, trusted=True), load_native(Path(temp) / "native")):
                for a, b in zip(expected, predict_prepared(loaded, self.batch)):
                    np.testing.assert_array_equal(a, b)
            self.assertEqual(len(list((Path(temp) / "native").glob("*.txt"))), 24)

    def test_schema_mismatch_rejected(self):
        wrong = dict(self.batch, feature_names=["b", "a"])
        with self.assertRaisesRegex(ValueError, "order"):
            predict_prepared(self.artifact, wrong)
        with self.assertRaisesRegex(ValueError, "shape"):
            predict_prepared(self.artifact, dict(self.batch, X=self.batch["X"][:, :1]))

    def test_partial_checkpoint_rejected(self):
        partial = dict(self.artifact, horizons=self.artifact["horizons"][:1])
        with self.assertRaisesRegex(ValueError, "partial"):
            predict_prepared(partial, self.batch)

    def test_empty_and_invalid_inputs(self):
        mu, size, quantiles = predict_prepared(self.artifact, self.batch, [])
        self.assertEqual(mu.shape, (0, 3))
        self.assertEqual(quantiles.shape, (0, 3, 7))
        bad = self.batch["X"].copy()
        bad[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            predict_prepared(self.artifact, dict(self.batch, X=bad))


if __name__ == "__main__":
    unittest.main()
