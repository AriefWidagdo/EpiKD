"""As-of ONI policy and chronological validation splits for Astra."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

import epikd_base as base


def apply_oni_clock(panel, publication_delay_months):
    """Align midpoint-labelled centered ONI to a conservative assumed release month.

    At month-end t, a value labelled m contains data through m+1. It is assumed
    available at the end of month m+1+d, with d explicitly supplied by the user.
    This uses a final-data snapshot, not historical vintages. There is no filling
    across missing values and no fabricated value before the panel starts.
    """
    d = int(publication_delay_months)
    if d < 0 or d != publication_delay_months:
        raise ValueError("ONI publication delay must be a nonnegative integer")
    if "oni" not in panel.columns or "ordinal" not in panel.columns:
        raise ValueError("Panel must have oni and ordinal columns")
    # ONI is global. Inconsistent regional values indicate corrupt input.
    per_month = panel.groupby("ordinal", sort=True)["oni"]
    if (per_month.nunique(dropna=False) > 1).any():
        raise ValueError("ONI must have one common value per calendar month")
    source = per_month.first()
    lag = 1 + d
    aligned = source.reindex(panel["ordinal"].to_numpy(dtype=int) - lag).to_numpy(dtype=float)
    result = panel.copy()
    result.attrs = dict(panel.attrs)
    result["oni"] = aligned
    result.attrs["oni_policy"] = {
        "label": "retrospective_final_oni_with_assumed_month_end_release",
        "season": "three-month centered; source label is middle month",
        "assumed_publication_delay_after_season_end_months": d,
        "lag_from_middle_months": lag,
        "historical_vintages_available": False,
        "early_or_missing_values": "missing; no backfill",
    }
    return result


def rolling_spec(panel, outer_end, fraction=1.0, case_delay=0, outer_months=12):
    """Train -> 12-month inner validation -> 12-month alarm calibration -> outer year.

    The outer period is for selection, not a final test. We keep the last two
    pre-outer years separate from the model-fitting period.
    """
    if not 0 < float(fraction) <= 1:
        raise ValueError("Training fraction must be in (0, 1]")
    outer_end = int(outer_end)
    if outer_months not in (12, 24):
        raise ValueError("Outer period must be 12 or 24 months")
    outer_start = outer_end - (outer_months - 1)
    alarm_end = outer_start - 1
    alarm_start = alarm_end - 11
    val_end = alarm_start - 1
    val_start = val_end - 11
    fit_end = val_start - 1
    first = int(panel["ordinal"].min())
    fit_months = fit_end - first + 1
    if fit_months <= 0:
        raise ValueError("Not enough history for nested rolling validation")
    keep = max(1, int(round(fit_months * float(fraction))))
    fit_start = max(first, fit_end - keep + 1)
    return base.SplitSpec(
        t_max=outer_end, fit_start=fit_start, fit_end=fit_end,
        val_start=val_start, val_end=val_end,
        alarm_start=alarm_start, alarm_end=alarm_end,
        test_start=outer_start, test_end=outer_end,
        case_delay_months=int(case_delay),
    )


def outer_ends(panel, n_folds=3):
    """Three 12-month validation blocks ending at the original 2021 validation end."""
    original = base.make_time_splits(panel, release_policy={"CASE_DELAY_MONTHS": 0})
    return [original.val_end - 12 * i for i in range(n_folds - 1, -1, -1)]


def truncated_panel(panel, end_ordinal):
    out = panel.loc[panel["ordinal"] <= int(end_ordinal)].copy()
    out.attrs = dict(panel.attrs)
    if out.empty:
        raise ValueError("No observations before outer validation end")
    return out


def prepare_fold(panel, outer_end, fraction, cfg, outer_months=12):
    """Build a fold without reading rows after the outer evaluation period."""
    panel = truncated_panel(panel, outer_end)
    spec = rolling_spec(panel, outer_end, fraction, cfg["CASE_DELAY_MONTHS"], outer_months)
    if spec.fit_end - spec.fit_start + 1 < int(cfg["LOOKBACK"]) + 3:
        raise ValueError("Training history is too short for the lookback and three horizons")
    adj = base.load_or_build_adjacency(panel, cfg)
    bundle = base.make_windows(panel, spec, None, cfg, adjacency=adj)
    masks = base.split_horizon_masks(bundle, spec)
    # At each freeze date, the last d outcome months are not yet published.
    # They cannot select the checkpoint or the alarm cutoff.
    for split, latest_observed in (("val", spec.val_end - spec.case_delay_months),
                                   ("alarm", spec.alarm_end - spec.case_delay_months)):
        mh = masks[split][1] & (bundle["target_ord"] <= latest_observed)
        masks[split] = (np.flatnonzero(mh.any(axis=1)), mh)
    # The model is selected after inner validation; alarm cutoffs are frozen
    # after the alarm year. Exclude origins before each freeze date.
    for split, minimum_origin in (("alarm", spec.alarm_start - 1), ("test", spec.test_start - 1)):
        mh = masks[split][1] & (bundle["origin_ord"][:, None] >= minimum_origin)
        masks[split] = (np.flatnonzero(mh.any(axis=1)), mh)
    for split in ("train", "val", "alarm", "test"):
        if not len(masks[split][0]):
            raise ValueError(f"Fold has no eligible {split} windows")
    prep = base.fit_preprocessor(panel, cfg, bundle, masks, spec)
    base.transform_bundle(bundle, prep)
    thresholds = base.fit_event_thresholds(panel, cfg, spec)
    import astra_models
    astra_models.add_persistence(bundle, prep)
    return panel, spec, bundle, masks, prep, thresholds


def split_manifest(spec, masks, role="outer_validation_used_for_selection"):
    fields = ("fit_start", "fit_end", "val_start", "val_end", "alarm_start", "alarm_end", "test_start", "test_end")
    result = {k: str(base.ordinal_to_month_start(getattr(spec, k)).date()) for k in fields}
    result["case_delay_months"] = int(spec.case_delay_months)
    result["window_counts"] = {k: int(len(v[0])) for k, v in masks.items()}
    result["outer_role"] = role
    return result
