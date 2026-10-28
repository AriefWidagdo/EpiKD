"""CPU tests for the forecast clock, heads, validation boundaries and resumability."""
import contextlib
import io
import json
import shutil
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import astra  # noqa: E402
import astra_data as data  # noqa: E402
import astra_experiment as experiment  # noqa: E402
import astra_models as models  # noqa: E402
import epikd_base as base  # noqa: E402


def sample_model(head, backbone="kda"):
    return models.AstraModel(feature_dim=6, num_regions=4, num_provinces=3, static_cont_dim=0,
                             width=8, heads=2, layers=1, dropout=0.0, backbone=backbone,
                             lookback=12, head_type=head, persistence_floor=0.1)


def model_inputs():
    torch.manual_seed(7)
    x = torch.randn(2, 12, 6)
    static = {"region": torch.tensor([1, 2]), "province": torch.tensor([1, 2]), "cont": None}
    future = torch.randn(2, 3, 2)
    scale = torch.tensor([2.0, 5.0])
    baseline = torch.tensor([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0]])
    return x, static, future, scale, baseline


class ClockTests(unittest.TestCase):
    def test_center_and_publication_delay(self):
        p = pd.DataFrame({"ordinal": [100, 101, 102, 103, 104] * 2,
                          "region": ["a"] * 5 + ["b"] * 5,
                          "oni": [1., 2., 3., 4., 5.] * 2})
        actual = data.apply_oni_clock(p, 1)
        first = actual[actual.region == "a"].oni.to_numpy()
        np.testing.assert_allclose(first, [np.nan, np.nan, 1., 2., 3.], equal_nan=True)
        changed = p.copy()
        changed.loc[changed.ordinal > 102, "oni"] = 999.
        revised = data.apply_oni_clock(changed, 1)
        np.testing.assert_allclose(actual.loc[actual.ordinal <= 102, "oni"],
                                   revised.loc[revised.ordinal <= 102, "oni"], equal_nan=True)
        self.assertEqual(actual.attrs["oni_policy"]["lag_from_middle_months"], 2)
        self.assertTrue(np.isnan(data.apply_oni_clock(p, 0).iloc[0].oni))
        self.assertEqual(data.apply_oni_clock(p, 0).iloc[1].oni, 1.)
        with self.assertRaises(ValueError):
            data.apply_oni_clock(p, -1)

    def test_rejects_disagreeing_regional_oni(self):
        p = pd.DataFrame({"ordinal": [1, 1], "region": ["a", "b"], "oni": [0.1, 0.2]})
        with self.assertRaises(ValueError):
            data.apply_oni_clock(p, 1)

    def test_nested_fold_boundaries_and_masked_persistence(self):
        panel = data.apply_oni_clock(base.make_synthetic_panel(seed=17, n_regions=4, years=14), 1)
        cfg = base.apply_preset({"MODE": "synthetic", "SPATIAL": "on", "ADJACENCY_PATH": "",
                                 "CASE_DELAY_MONTHS": 1, "LOOKBACK": 24})
        outer_end = data.outer_ends(panel)[0]
        truncated, spec, bundle, masks, prep, thresholds = data.prepare_fold(panel, outer_end, 1.0, cfg)
        self.assertLessEqual(int(truncated.ordinal.max()), outer_end)
        self.assertEqual(spec.val_start, spec.fit_end + 1)
        self.assertEqual(spec.alarm_start, spec.val_end + 1)
        self.assertEqual(spec.test_start, spec.alarm_end + 1)
        self.assertTrue(np.all(bundle["target_ord"][masks["train"][1]] <= spec.fit_end - 1))
        self.assertTrue(np.all(bundle["target_ord"][masks["val"][1]] <= spec.val_end - 1))
        self.assertTrue(np.all(bundle["target_ord"][masks["alarm"][1]] <= spec.alarm_end - 1))
        self.assertTrue(np.all(bundle["origin_ord"][masks["alarm"][0]] >= spec.alarm_start - 1))
        self.assertTrue(np.all(bundle["origin_ord"][masks["test"][0]] >= spec.test_start - 1))
        self.assertTrue(np.all(bundle["target_ord"][masks["test"][1]] <= outer_end))
        for i in [0, min(30, len(bundle["hist_cases"]) - 1)]:
            valid = bundle["hist_cases"][i][np.isfinite(bundle["hist_cases"][i])]
            np.testing.assert_allclose(bundle["persistence"][i], valid[-1])

    def test_inspected_test_split_is_2023_2024(self):
        panel = pd.DataFrame({"ordinal": list(range(2004 * 12, 2025 * 12))})
        spec = data.rolling_spec(panel, 2024 * 12 + 11, 1.0, 0, outer_months=24)
        self.assertEqual(str(base.ordinal_to_month_start(spec.fit_end).date()), "2020-12-01")
        self.assertEqual(str(base.ordinal_to_month_start(spec.val_start).date()), "2021-01-01")
        self.assertEqual(str(base.ordinal_to_month_start(spec.alarm_start).date()), "2022-01-01")
        self.assertEqual(str(base.ordinal_to_month_start(spec.test_start).date()), "2023-01-01")
        self.assertEqual(str(base.ordinal_to_month_start(spec.test_end).date()), "2024-12-01")

    def test_zero_and_missing_are_distinct(self):
        prep = base.FrozenPreprocessor()
        prep.global_month_median = {1: 9., 2: 8., 3: 7.}
        b = {"hist_cases": np.array([[3., np.nan, 0.], [np.nan, np.nan, np.nan]], dtype=np.float32),
             "target_ord": np.array([[0, 1, 2], [0, 1, 2]]), "region_idx": np.array([0, 0])}
        result = models.add_persistence(b, prep)
        np.testing.assert_array_equal(result[0], [0., 0., 0.])
        np.testing.assert_array_equal(result[1], [9., 8., 7.])


class HeadTests(unittest.TestCase):
    def test_persistence_head_starts_at_baseline_for_kda_and_gru(self):
        for backbone in ("kda", "gru"):
            net = sample_model("persistence_nb", backbone).eval()
            x, static, future, scale, baseline = model_inputs()
            with torch.no_grad():
                out = net(x, static, future, scale, baseline)
            torch.testing.assert_close(out["mu"], baseline.clamp_min(0.1))
            self.assertTrue(torch.isfinite(out["kappa"]).all())
            self.assertTrue((out["kappa"] > 0).all())

    def test_persistence_checkpoint_reload(self):
        inputs = model_inputs()
        for backbone in ("kda", "gru"):
            original = sample_model("persistence_nb", backbone).eval()
            stream = io.BytesIO()
            torch.save(original.state_dict(), stream)
            stream.seek(0)
            loaded = sample_model("persistence_nb", backbone).eval()
            loaded.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
            with torch.no_grad():
                actual = original(*inputs)
                restored = loaded(*inputs)
                torch.testing.assert_close(restored["mu"], actual["mu"])
                torch.testing.assert_close(restored["kappa"], actual["kappa"])

    def test_population_offset_uses_finite_population_only(self):
        net = models.AstraModel(feature_dim=6, num_regions=4, num_provinces=3, static_cont_dim=0,
                                width=8, heads=2, layers=1, dropout=0.0, backbone="gru",
                                lookback=12, head_type="scale_nb", use_pop_offset=True).eval()
        x, static, future, scale, baseline = model_inputs()
        with torch.no_grad():
            out = net(x, static, future, scale, baseline, torch.tensor([500000., float("nan")]))
            ref = net(x, static, future, scale, baseline, None)
        torch.testing.assert_close((out["mu"][0] - 1e-6) / (ref["mu"][0] - 1e-6), torch.full((3,), 2.5))
        torch.testing.assert_close(out["mu"][1], ref["mu"][1])

    def test_quantiles_order_and_reload(self):
        net = sample_model("quantile").eval()
        inputs = model_inputs()
        with torch.no_grad():
            q = net(*inputs)["quantiles"]
        self.assertTrue((q >= 0).all())
        self.assertTrue((q[..., 1:] >= q[..., :-1]).all())
        stream = io.BytesIO()
        torch.save(net.state_dict(), stream)
        stream.seek(0)
        copy = sample_model("quantile").eval()
        copy.load_state_dict(torch.load(stream, map_location="cpu", weights_only=True))
        with torch.no_grad():
            torch.testing.assert_close(copy(*inputs)["quantiles"], q)

    def test_training_weights_balance_horizons_with_unequal_coverage(self):
        bundle = {"y": np.zeros((4, 2), dtype=np.float32),
                  "y_mask": np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=bool),
                  "region": np.array(["a", "b", "b", "c"])}
        mask = bundle["y_mask"].copy()
        weights = models.balanced_weights(bundle, np.arange(4), mask) / 4.0
        self.assertAlmostEqual(float(weights[:, 0].sum()), 0.5)
        self.assertAlmostEqual(float(weights[:, 1].sum()), 0.5)
        self.assertAlmostEqual(float(weights[0, 0]), 0.25)
        self.assertAlmostEqual(float(weights[1:3, 0].sum()), 0.25)
        self.assertAlmostEqual(float(weights[3, 1]), 0.5)

    def test_scaled_quantile_loss_matches_wis(self):
        q = torch.tensor([[[1., 2., 3., 4., 5., 6., 7.], [0., 1., 2., 3., 4., 5., 6.]],
                          [[1., 3., 4., 5., 7., 8., 9.], [1., 2., 4., 5., 6., 7., 8.]]], requires_grad=True)
        y = torch.tensor([[6., float("nan")], [3., 10.]])
        mask = torch.tensor([[True, False], [True, True]])
        scale = torch.tensor([2., 4.])
        w = torch.tensor([[1.5, 0.], [0.5, 2.]])
        loss = models.quantile_loss(y, q, mask, scale, w)
        expected = 0.
        for i, h in [(0, 0), (1, 0), (1, 1)]:
            wis = base.wis_per_row(float(y[i, h]), q.detach().numpy()[i, h])
            expected += float(wis) / float(scale[i]) * float(w[i, h]) / 2.
        self.assertAlmostEqual(float(loss.detach()), expected, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all())


class ProtocolTests(unittest.TestCase):
    def test_full_plan_is_deduplicated_and_contains_controls(self):
        jobs = astra.build_jobs("full")
        self.assertEqual(len(jobs), 828)
        self.assertEqual(len({astra.job_id(j) for j in jobs}), len(jobs))
        self.assertEqual(set(j["model"] for j in jobs), set(models.ALL_MODELS))
        self.assertEqual(set(j["fold"] for j in jobs), {1, 2, 3})
        self.assertEqual(set(j["fraction"] for j in jobs), {0.25, 0.5, 0.75, 1.0})

    def test_inspected_test_keeps_preselected_configuration(self):
        fixed = {"fraction": 0.5, "layers": 1, "lr": 0.0003, "dropout": 0.05}
        jobs = astra.build_jobs("inspected-test", ["tree", "kda_persistence"], fixed)
        self.assertEqual(len(jobs), 4)
        for job in jobs:
            self.assertEqual({k: job[k] for k in fixed}, fixed)

    def test_blend_uses_only_prior_folds(self):
        rows = []
        for fold in (1, 2, 3):
            for region in ("a", "b"):
                for model, seed, mu in (("tree", 0, 2.), ("kda", 17, 8.), ("kda", 42, 8.)):
                    rows.append({"fold": fold, "region": region, "origin_ord": fold * 100,
                                 "target_ord": fold * 100 + 1, "horizon": 1, "model": model,
                                 "seed": seed, "y": 8. if fold == 1 else 2., "mu": mu,
                                 "train_fraction": 1.0, "layers": 2, "lr": 0.001, "dropout": 0.1})
        f = pd.DataFrame(rows)
        weights, preds = experiment.point_blend(f)
        self.assertEqual(set(weights.fold), {2, 3})
        self.assertAlmostEqual(float(weights.loc[weights.fold == 2, "weight_kda"].iloc[0]), 1.)
        self.assertEqual(weights.loc[weights.fold == 2, "training_folds"].iloc[0], "1")
        f.loc[f.fold == 3, "y"] = 10000.
        revised, _ = experiment.point_blend(f)
        self.assertAlmostEqual(float(revised.loc[revised.fold == 2, "weight_kda"].iloc[0]), 1.)
        self.assertTrue((preds.fold > 1).all())

    def test_fast_cutoffs_equal_reference_with_ties(self):
        rng = np.random.default_rng(17)
        for _ in range(50):
            p = rng.choice([0., 0.2, 0.50000044, 0.50000046, 0.7, 1.], size=60)
            frame = pd.DataFrame({"horizon": rng.choice([1, 2, 3], size=60),
                                  "y": rng.integers(0, 10, size=60),
                                  "event_threshold": rng.integers(3, 8, size=60), "event_prob": p})
            for budget in (0., 0.5, 1., 3.):
                with contextlib.redirect_stdout(io.StringIO()):
                    actual = experiment.fit_alarm_cutoffs_fast(frame, budget)
                    reference = base.fit_alarm_cutoffs(frame, budget)
                self.assertEqual(actual, reference)

    def test_episode_denominator_excludes_onsets_without_forecasts(self):
        start = 2020 * 12
        panel = pd.DataFrame({"region": ["a"] * 9, "ordinal": range(start, start + 9),
                              "cases": [0., 0., 9., 0., 0., 10., 0., 0., 0.]})
        spec = base.SplitSpec(t_max=start + 8, fit_end=start - 1, val_start=start, val_end=start,
                              alarm_start=start, alarm_end=start, test_start=start + 1, test_end=start + 7)
        thresholds = {("a", m): 5. for m in range(1, 13)}
        prediction = pd.DataFrame([{"model": "kda", "seed": 17, "region": "a", "origin_ord": start + 1,
                                    "target_ord": start + 2, "horizon": 1, "alert": True, "y": 9., "mu": 9.}])
        episodes, _ = base.evaluate_episodes_and_peaks(prediction, panel, spec, thresholds)
        self.assertEqual(int(episodes.uncensored_episodes.iloc[0]), 1)
        self.assertEqual(int(episodes.episodes_detected_at_onset.iloc[0]), 1)

    def test_burden_cutoffs_use_one_training_scale_per_district(self):
        prep = base.FrozenPreprocessor()
        prep.region_to_idx = {str(i): i + 1 for i in range(6)}
        prep.count_scale_map = {str(i): v for i, v in enumerate([1., 1., 1., 10., 20., 30.])}
        low, high = experiment.training_burden_cutoffs(prep)
        np.testing.assert_allclose([low, high], np.quantile([1., 1., 1., 10., 20., 30.], [1/3, 2/3]))
        self.assertEqual(low, 1.)

    def test_resume_refuses_changed_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "out"
            astra.initialize_output(path, {"identity": 1}, False)
            astra.initialize_output(path, {"identity": 1}, True)
            with self.assertRaises(ValueError):
                astra.initialize_output(path, {"identity": 2}, True)
            with self.assertRaises(FileExistsError):
                astra.initialize_output(path, {"identity": 1}, False)

    @unittest.skipUnless(shutil.which("bash"), "Bash is required to validate the launcher")
    def test_complete_launcher_plan_dispatches_all_scenarios(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            shutil.copy(HERE / "run_complete_suite.sh", path / "run_complete_suite.sh")
            (path / "run_rocm.sh").write_text('#!/usr/bin/env bash\nprintf "FAKE_CONTAINER %s\\n" "$*"\n', encoding="utf-8")
            p = subprocess.run(["bash", str(path / "run_complete_suite.sh"),
                                "--oni-publication-delay-months", "1", "--plan"],
                               capture_output=True, text=True, check=True)
            calls = [line for line in p.stdout.splitlines() if line.startswith("FAKE_CONTAINER ")]
            self.assertEqual(len(calls), 10)
            self.assertTrue(all("--oni-publication-delay-months 1" in line and "--plan" in line for line in calls))
            self.assertTrue(any("--suite full" in line for line in calls))
            self.assertTrue(any("--aux-bce-weight 0.3" in line for line in calls))
            self.assertTrue(any("--lookback 36" in line for line in calls))
            for line in calls:
                args = shlex.split(line[len("FAKE_CONTAINER "):])
                self.assertEqual(args[:3], ["python", "-u", "astra.py"])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(astra.main(args[3:]), 0)

    def test_incomplete_or_corrupt_job_does_not_count_as_done(self):
        with tempfile.TemporaryDirectory() as d:
            job = {"model": "tree", "fold": 1}
            directory = Path(d)
            marker = directory / "done.json"
            marker.write_text(json.dumps({"job": job}), encoding="utf-8")
            self.assertFalse(experiment.job_is_complete(d, job))
            names = experiment.required_artifacts(job)
            for name in names:
                (directory / name).write_text("complete", encoding="utf-8")
            hashes = {name: experiment.artifact_hash(directory / name) for name in names}
            marker.write_text(json.dumps({"job": job, "sha256": hashes}), encoding="utf-8")
            self.assertTrue(experiment.job_is_complete(d, job))
            (directory / names[0]).write_text("corrupt", encoding="utf-8")
            self.assertFalse(experiment.job_is_complete(d, job))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
