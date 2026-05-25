"""
Reusable pandas helpers for customer-inactivity feature engineering.

Design principles:
- Every function that touches event data takes an explicit `cutoff_date` and
  filters source rows by it internally. This makes leakage hard to introduce
  at the call site.
- Functions return new DataFrames/Series; no in-place mutation of inputs.
- NaN semantics are deliberate — see SKILL.md Step 5. Callers decide on
  imputation; these helpers don't silently fill.
- No framework lock-in: pure pandas + numpy.

Sections (search by header):
  1. Point-in-time joining               (as_of_join)
  2. RFM rolling windows                 (compute_rfm_window, compute_rfm_multi_window)
  3. Daily-series & trend                (build_daily_series, compute_usage_slope)
  4. Encoders                            (target_encode_oof, target_encode_time_aware,
                                          hash_encode)
  5. Validation                          (assert_no_future_leakage)
  6. Lifecycle milestones                (time_to_nth_event)
  7. Recency                             (days_since_last_event,
                                          days_since_last_event_from_top_group,
                                          recency_decay_score)
  8. Frequency & cadence                 (distinct_active_days_in_window, cadence_stats)
  9. Concentration & diversity           (concentration_hhi, shannon_entropy,
                                          top_group_share, categorical_distribution_shares)
 10. Cross-event attribution             (events_within_window_of_anchor)
 11. Support tickets                     (tickets_open_at_cutoff, resolution_rate)
 12. Feature filtering (Step 6b)         (filter_features_correlation_mi,
                                          apply_feature_filter)

Performance note: most helpers use a per-row loop over the panel. This is
intentional — clarity & correctness over speed for development. At scale
(>1M panel rows or >100M events) replace the inner loop with a join +
groupby pattern, or move the pipeline to a Spark / DuckDB implementation.
The semantics here document the right answer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Iterable


# ---------------------------------------------------------------------------
# Point-in-time joining
# ---------------------------------------------------------------------------

def as_of_join(
    panel: pd.DataFrame,
    scd: pd.DataFrame,
    key: str,
    cutoff_col: str = "cutoff_date",
    start_col: str = "start_ts",
    end_col: str = "end_ts",
    value_cols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """As-of join a slowly-changing dimension into a panel of (key, cutoff_date).

    For each row in `panel`, picks the row of `scd` with the same `key` where
    `start_col <= cutoff_date AND (end_col IS NULL OR end_col > cutoff_date)`.

    Returns `panel` with `value_cols` from `scd` merged in. Multiple matching
    rows are an error (overlapping SCD periods); zero matches yields NaN.
    """
    if value_cols is None:
        value_cols = [c for c in scd.columns if c not in {key, start_col, end_col}]
    value_cols = list(value_cols)

    panel = panel.copy()
    panel["_row_id"] = np.arange(len(panel))

    # Broadcast-join then filter — cheap for moderate panel sizes.
    # For large panels, partition by key first.
    joined = panel.merge(scd, on=key, how="left", suffixes=("", "_scd"))
    end_ok = joined[end_col].isna() | (joined[end_col] > joined[cutoff_col])
    start_ok = joined[start_col] <= joined[cutoff_col]
    joined = joined[start_ok & end_ok]

    dup = joined.groupby("_row_id").size()
    if (dup > 1).any():
        bad_keys = joined.loc[joined["_row_id"].isin(dup[dup > 1].index), key].unique()
        raise ValueError(
            f"as_of_join: overlapping SCD periods for keys {bad_keys[:5]}... "
            "Fix the SCD table before continuing."
        )

    out = panel.merge(
        joined[["_row_id", *value_cols]],
        on="_row_id",
        how="left",
    ).drop(columns="_row_id")
    return out


# ---------------------------------------------------------------------------
# RFM-style rolling windows
# ---------------------------------------------------------------------------

def compute_rfm_window(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    window_days: int,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
    amount_col: str | None = "quantity",
    event_type: str | None = None,
    type_col: str = "event_type",
    prefix: str | None = None,
) -> pd.DataFrame:
    """Compute recency / frequency / monetary aggregates over a rolling window
    ending at each row's cutoff_date.

    Returns the panel with three new columns:
      <prefix>_recency_days_{w}d
      <prefix>_frequency_{w}d
      <prefix>_monetary_{w}d   (only if amount_col is provided)

    NaN semantics:
      - recency NaN means no events in window (intentional — see Step 5)
      - frequency 0 means no events in window
      - monetary 0 means no events; NaN means amount_col was NaN
    """
    if event_type is not None:
        events = events[events[type_col] == event_type]

    pfx = prefix or (event_type or "event")

    out = panel.copy()
    out[f"{pfx}_recency_days_{window_days}d"] = np.nan
    out[f"{pfx}_frequency_{window_days}d"] = 0
    if amount_col is not None and amount_col in events.columns:
        out[f"{pfx}_monetary_{window_days}d"] = 0.0

    # For each row in panel, filter events to that customer + window
    # and aggregate. For scale, partition by key first.
    events_idx = events.set_index(key).sort_index()
    grouped_results = []

    for (cid, cutoff_date), idx in out.groupby([key, cutoff_col]).groups.items():
        if cid not in events_idx.index:
            continue
        window_start = pd.Timestamp(cutoff_date) - pd.Timedelta(days=window_days)
        sub = events_idx.loc[[cid]]
        sub = sub[(sub[ts_col] > window_start) & (sub[ts_col] <= cutoff_date)]
        if sub.empty:
            continue
        last_ts = sub[ts_col].max()
        recency = (pd.Timestamp(cutoff_date) - last_ts).days
        freq = len(sub)
        monetary = (
            sub[amount_col].sum()
            if amount_col is not None and amount_col in sub.columns
            else None
        )
        for row_idx in idx:
            out.at[row_idx, f"{pfx}_recency_days_{window_days}d"] = recency
            out.at[row_idx, f"{pfx}_frequency_{window_days}d"] = freq
            if monetary is not None:
                out.at[row_idx, f"{pfx}_monetary_{window_days}d"] = monetary

    return out


def compute_rfm_multi_window(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    windows: Iterable[int] = (7, 14, 30, 90, 180),
    **kwargs,
) -> pd.DataFrame:
    """Apply compute_rfm_window across multiple windows."""
    out = panel
    for w in windows:
        out = compute_rfm_window(events, out, window_days=w, **kwargs)
    return out


# ---------------------------------------------------------------------------
# Usage trend / slope features
# ---------------------------------------------------------------------------

def compute_usage_slope(daily_series: pd.Series) -> float:
    """Least-squares slope of a daily usage series.

    `daily_series` should be indexed by date and zero-filled (no gaps).
    Returns the slope in units-per-day. NaN if fewer than 2 non-NaN points.
    """
    y = daily_series.dropna().to_numpy(dtype="float64")
    if len(y) < 2:
        return float("nan")
    x = np.arange(len(y), dtype="float64")
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - x_mean) * (y - y_mean)).sum() / denom)


def build_daily_series(
    events: pd.DataFrame,
    customer_id,
    cutoff_date,
    window_days: int,
    ts_col: str = "event_ts",
    key: str = "customer_id",
    event_type: str | None = None,
    type_col: str = "event_type",
    amount_col: str | None = None,
) -> pd.Series:
    """Build a zero-filled daily series for one customer ending at cutoff_date.

    If amount_col is None, counts events per day; otherwise sums amount.
    """
    start = pd.Timestamp(cutoff_date) - pd.Timedelta(days=window_days)
    sub = events[events[key] == customer_id]
    if event_type is not None:
        sub = sub[sub[type_col] == event_type]
    sub = sub[(sub[ts_col] > start) & (sub[ts_col] <= cutoff_date)]

    full_index = pd.date_range(
        start + pd.Timedelta(days=1),
        cutoff_date,
        freq="D",
        name="date",
    )
    if sub.empty:
        return pd.Series(0.0, index=full_index)

    sub = sub.copy()
    sub["_date"] = sub[ts_col].dt.floor("D")
    if amount_col is None:
        daily = sub.groupby("_date").size().astype("float64")
    else:
        daily = sub.groupby("_date")[amount_col].sum()
    return daily.reindex(full_index, fill_value=0.0)


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

def target_encode_oof(
    df: pd.DataFrame,
    col: str,
    y: pd.Series,
    n_splits: int = 5,
    smoothing: float = 10.0,
    seed: int = 0,
) -> tuple[pd.Series, dict]:
    """Out-of-fold smoothed target encoding. See SKILL.md Step 4."""
    from sklearn.model_selection import KFold  # local import — sklearn optional

    global_mean = y.mean()
    encoded = pd.Series(index=df.index, dtype="float64")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fit_idx, apply_idx in kf.split(df):
        fold_y = y.iloc[fit_idx]
        fold_cat = df[col].iloc[fit_idx]
        agg = fold_y.groupby(fold_cat).agg(["mean", "count"])
        smoothed = (
            agg["mean"] * agg["count"] + global_mean * smoothing
        ) / (agg["count"] + smoothing)
        encoded.iloc[apply_idx] = (
            df[col].iloc[apply_idx].map(smoothed).fillna(global_mean)
        )

    agg_full = y.groupby(df[col]).agg(["mean", "count"])
    smoothed_full = (
        agg_full["mean"] * agg_full["count"] + global_mean * smoothing
    ) / (agg_full["count"] + smoothing)
    mapping = {
        "kind": "target_smooth",
        "global_mean": float(global_mean),
        "smoothing": smoothing,
        "category_to_value": smoothed_full.to_dict(),
    }
    return encoded, mapping


def target_encode_time_aware(
    df: pd.DataFrame,
    col: str,
    y: pd.Series,
    cutoff_col: str = "cutoff_date",
    smoothing: float = 10.0,
) -> pd.Series:
    """Time-aware target encoding for multi-cutoff training sets.

    For each row at cutoff T, the encoding comes from labels at cutoffs
    STRICTLY EARLIER than T. This avoids the multi-cutoff target-encoding
    leak (see leakage.md Trap 12) where a January row would otherwise be
    encoded using labels from July rows whose features include events from
    Jan-Oct.

    Returns the encoded series. The earliest cutoff gets the global mean
    (no history available). Trades statistical efficiency for correctness.
    """
    global_mean = float(y.mean())
    encoded = pd.Series(global_mean, index=df.index, dtype="float64")
    cutoffs = sorted(df[cutoff_col].unique())

    for current_cutoff in cutoffs:
        mask_current = df[cutoff_col] == current_cutoff
        mask_earlier = df[cutoff_col] < current_cutoff
        if not mask_earlier.any():
            continue  # already initialized to global_mean
        y_hist = y[mask_earlier]
        cat_hist = df.loc[mask_earlier, col]
        agg = y_hist.groupby(cat_hist).agg(["mean", "count"])
        smoothed = (
            agg["mean"] * agg["count"] + global_mean * smoothing
        ) / (agg["count"] + smoothing)
        encoded.loc[mask_current] = (
            df.loc[mask_current, col].map(smoothed).fillna(global_mean)
        )
    return encoded


def hash_encode(series: pd.Series, n_buckets: int = 256) -> pd.Series:
    """Hash a high-cardinality column to a fixed number of integer buckets.

    Use for restaurant_id (10k+), promotion_code, postcode, or any column
    where target encoding's artifact size is prohibitive.

    Uses hashlib.md5 — NOT the built-in hash() — because the built-in is
    salted per process and gives different values across runs (which WILL
    break inference in production).

    Returns an int Series in [0, n_buckets).
    """
    import hashlib

    def _h(x) -> int:
        return int(hashlib.md5(str(x).encode()).hexdigest(), 16) % n_buckets

    return series.astype("object").map(_h).astype("int64")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def assert_no_future_leakage(
    panel: pd.DataFrame,
    events: pd.DataFrame,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
) -> None:
    """For each (customer, cutoff_date) in panel, assert no source event used
    to compute its features has event_ts > cutoff_date.

    This is a *necessary* condition, not sufficient — it catches the common
    "filter after aggregate" bug but won't catch leaks via mutable columns
    or future-state dimension tables.
    """
    merged = panel[[key, cutoff_col]].merge(
        events[[key, ts_col]], on=key, how="left"
    )
    bad = merged[merged[ts_col] > merged[cutoff_col]]
    if len(bad) > 0:
        n_bad_customers = bad[key].nunique()
        # The check is over the join of all events, so finding "post-cutoff"
        # events just means events exist after cutoff — which is fine *unless*
        # they were aggregated into features. This helper is informational;
        # use it together with: rebuild features for a small sample, then
        # rebuild while artificially deleting post-cutoff events, and check
        # that feature values are identical.
        raise AssertionError(
            f"Found {len(bad)} events after cutoff across {n_bad_customers} "
            "customers. This is OK if those events weren't aggregated into "
            "features — confirm with the rebuild-and-compare check described "
            "in the docstring."
        )


# ---------------------------------------------------------------------------
# Lifecycle milestones (SKILL.md 3a)
# ---------------------------------------------------------------------------

def time_to_nth_event(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    n: int,
    anchor_col: str = "signup_ts",
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
    event_type: str | None = None,
    type_col: str = "event_type",
) -> pd.Series:
    """Days from each row's anchor (e.g., signup_ts) to the customer's Nth event.

    Only counts events with event_ts <= cutoff_date. Returns NaN if the
    customer has fewer than N qualifying events as of cutoff.

    Example: time_to_nth_event(orders, panel, n=2, anchor_col="signup_ts")
    gives the days between signup and second order — a strong onboarding signal.
    """
    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    src = events if event_type is None else events[events[type_col] == event_type]
    src = src.sort_values([key, ts_col])
    grouped = src.groupby(key)

    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in grouped.groups:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        anchor = pd.Timestamp(row[anchor_col])
        sub = grouped.get_group(cid)
        sub = sub[sub[ts_col] <= cutoff]
        if len(sub) < n:
            continue
        nth_ts = sub.iloc[n - 1][ts_col]
        out.at[i] = (nth_ts - anchor).total_seconds() / 86400.0

    return out


# ---------------------------------------------------------------------------
# Recency (SKILL.md 3b)
# ---------------------------------------------------------------------------

def days_since_last_event(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
    event_type: str | None = None,
    type_col: str = "event_type",
    filter_col: str | None = None,
    filter_value=None,
) -> pd.Series:
    """Days from the customer's last pre-cutoff event to cutoff_date.

    NaN if the customer has no qualifying events before cutoff (caller decides
    imputation — see Step 5 of SKILL.md).

    Supports optional filters:
      - event_type / type_col: restrict to one event type
      - filter_col / filter_value: generic column-equals-value filter
        (e.g., emails where open_status = True)
    """
    src = events
    if event_type is not None:
        src = src[src[type_col] == event_type]
    if filter_col is not None:
        src = src[src[filter_col] == filter_value]
    src_idx = src.set_index(key).sort_index()

    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        sub = src_idx.loc[[cid]]
        sub = sub[sub[ts_col] <= cutoff]
        if sub.empty:
            continue
        out.at[i] = (cutoff - sub[ts_col].max()).total_seconds() / 86400.0
    return out


def days_since_last_event_from_top_group(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    group_col: str,
    top_window_days: int = 180,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
) -> pd.Series:
    """Preference-anchored recency: days since the customer's last event from
    their *top* group, where "top" is the value of `group_col` with the most
    pre-cutoff events in the last `top_window_days`.

    Use for "days_since_last_order_from_top_restaurant", "...top_cuisine",
    "...primary_address". A jump in this feature signals the customer is
    drifting away from their established preference — strong inactivity cue.

    Returns NaN if no events in the top-window. Ties on count are broken by
    most recent event timestamp.
    """
    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    src_idx = events.set_index(key).sort_index()

    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        sub = src_idx.loc[[cid]]
        sub = sub[sub[ts_col] <= cutoff]
        window_start = cutoff - pd.Timedelta(days=top_window_days)
        sub_window = sub[sub[ts_col] > window_start]
        if sub_window.empty:
            continue
        counts = sub_window.groupby(group_col).agg(
            n=(ts_col, "count"),
            last=(ts_col, "max"),
        )
        counts = counts.sort_values(["n", "last"], ascending=False)
        top_value = counts.index[0]
        # Days since the last event with that top value, over full pre-cutoff
        # history (not just the top-window).
        last_from_top = sub[sub[group_col] == top_value][ts_col].max()
        out.at[i] = (cutoff - last_from_top).total_seconds() / 86400.0
    return out


def recency_decay_score(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    half_life_days: float = 30.0,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
) -> pd.Series:
    """Exponential-decay weighted recency score:

        score = sum(exp(-days_ago / half_life_days)) over all pre-cutoff events.

    A single-feature summary that weights recent events more than old ones.
    Half-life of 30 days is a sensible default for daily-ish activity (food
    delivery). Use 7 for very fast cycles, 90+ for slow.

    Returns 0.0 if the customer has no pre-cutoff events.
    """
    src_idx = events.set_index(key).sort_index()
    out = pd.Series(0.0, index=panel.index, dtype="float64")
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        sub = src_idx.loc[[cid]]
        sub = sub[sub[ts_col] <= cutoff]
        if sub.empty:
            continue
        days_ago = (cutoff - sub[ts_col]).dt.total_seconds().to_numpy() / 86400.0
        out.at[i] = float(np.exp(-days_ago / half_life_days).sum())
    return out


# ---------------------------------------------------------------------------
# Frequency & cadence (SKILL.md 3c)
# ---------------------------------------------------------------------------

def distinct_active_days_in_window(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    window_days: int,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
) -> pd.Series:
    """Count of distinct calendar dates with at least one event in the window.

    Distinct from raw frequency: 5 events on 5 different days is a stickier
    customer than 5 events on 1 day. Returns 0 when no events in window.
    """
    src_idx = events.set_index(key).sort_index()
    out = pd.Series(0, index=panel.index, dtype="int64")
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        window_start = cutoff - pd.Timedelta(days=window_days)
        sub = src_idx.loc[[cid]]
        sub = sub[(sub[ts_col] > window_start) & (sub[ts_col] <= cutoff)]
        out.at[i] = int(sub[ts_col].dt.floor("D").nunique())
    return out


def cadence_stats(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    window_days: int = 90,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
    prefix: str = "cadence",
) -> pd.DataFrame:
    """Cadence (regularity) statistics for consecutive events in the window.

    Returns the panel with 4 new columns:
      <prefix>_avg_days_between_{w}d
      <prefix>_median_days_between_{w}d
      <prefix>_std_days_between_{w}d
      <prefix>_events_per_week_{w}d

    The first three are NaN if fewer than 2 events in the window (no gaps
    defined). events_per_week is 0 when there are no events.
    """
    w = window_days
    src_idx = events.set_index(key).sort_index()
    out = panel.copy()
    out[f"{prefix}_avg_days_between_{w}d"] = np.nan
    out[f"{prefix}_median_days_between_{w}d"] = np.nan
    out[f"{prefix}_std_days_between_{w}d"] = np.nan
    out[f"{prefix}_events_per_week_{w}d"] = 0.0

    for i, row in out.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        window_start = cutoff - pd.Timedelta(days=w)
        sub = src_idx.loc[[cid]]
        sub = sub[(sub[ts_col] > window_start) & (sub[ts_col] <= cutoff)]
        if sub.empty:
            continue
        n = len(sub)
        out.at[i, f"{prefix}_events_per_week_{w}d"] = n / (w / 7.0)
        if n < 2:
            continue
        sorted_ts = sub[ts_col].sort_values()
        gaps = sorted_ts.diff().dropna().dt.total_seconds().to_numpy() / 86400.0
        out.at[i, f"{prefix}_avg_days_between_{w}d"] = float(gaps.mean())
        out.at[i, f"{prefix}_median_days_between_{w}d"] = float(np.median(gaps))
        out.at[i, f"{prefix}_std_days_between_{w}d"] = float(gaps.std(ddof=1))
    return out


# ---------------------------------------------------------------------------
# Concentration & diversity (SKILL.md 3f)
# ---------------------------------------------------------------------------

def concentration_hhi(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    group_col: str,
    window_days: int = 90,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
) -> pd.Series:
    """Herfindahl-Hirschman index over `group_col` in the customer's pre-cutoff
    window:

        hhi = sum(share_v ** 2 for v in group_col.unique())

    Range [1/k, 1] where k is the number of distinct values seen. Higher =
    more concentrated (loyal to one value); lower = more diverse.

    Examples:
      hhi over orders.restaurant_id   → restaurant loyalty
      hhi over orders.cuisine         → cuisine concentration

    Returns NaN if no events in window.
    """
    src_idx = events.set_index(key).sort_index()
    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        window_start = cutoff - pd.Timedelta(days=window_days)
        sub = src_idx.loc[[cid]]
        sub = sub[(sub[ts_col] > window_start) & (sub[ts_col] <= cutoff)]
        if sub.empty:
            continue
        shares = sub[group_col].value_counts(normalize=True).to_numpy()
        out.at[i] = float((shares ** 2).sum())
    return out


def shannon_entropy(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    group_col: str,
    window_days: int = 90,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
) -> pd.Series:
    """Shannon entropy of the `group_col` distribution per customer-window:

        H = -sum(p_v * log(p_v))

    High = explorer (diverse), low = habitual. Natural log used; convert to
    bits if needed. Use with cuisine, restaurant_id, meal_occasion, email_type.

    Returns NaN if no events in window.
    """
    src_idx = events.set_index(key).sort_index()
    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        window_start = cutoff - pd.Timedelta(days=window_days)
        sub = src_idx.loc[[cid]]
        sub = sub[(sub[ts_col] > window_start) & (sub[ts_col] <= cutoff)]
        if sub.empty:
            continue
        p = sub[group_col].value_counts(normalize=True).to_numpy()
        p = p[p > 0]  # defensive — value_counts(normalize=True) shouldn't yield zeros
        out.at[i] = float(-(p * np.log(p)).sum())
    return out


def top_group_share(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    group_col: str,
    window_days: int = 90,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
) -> pd.Series:
    """Share of pre-cutoff events in the window belonging to the customer's
    most-used value of `group_col`. Range [0, 1].

    E.g., share_orders_from_top_restaurant_last_90d. NaN if no events.
    """
    src_idx = events.set_index(key).sort_index()
    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        window_start = cutoff - pd.Timedelta(days=window_days)
        sub = src_idx.loc[[cid]]
        sub = sub[(sub[ts_col] > window_start) & (sub[ts_col] <= cutoff)]
        if sub.empty:
            continue
        shares = sub[group_col].value_counts(normalize=True)
        out.at[i] = float(shares.iloc[0])
    return out


def categorical_distribution_shares(
    events: pd.DataFrame,
    panel: pd.DataFrame,
    group_col: str,
    values: Iterable,
    window_days: int = 90,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    ts_col: str = "event_ts",
    prefix: str | None = None,
) -> pd.DataFrame:
    """For each value in `values`, add a column with the share of in-window
    events matching that value.

    Use for fixed-vocabulary categoricals where you want one share-column
    per category: issue_type, email_type, day_of_week, meal_occasion.

    Unseen values (not in `values`) are ignored; the shares are normalized
    over events that occurred in the window, not by the union with `values`.
    """
    p = prefix or group_col
    w = window_days
    out = panel.copy()
    for v in values:
        out[f"{p}_share_{v}_{w}d"] = 0.0

    src_idx = events.set_index(key).sort_index()
    for i, row in out.iterrows():
        cid = row[key]
        if cid not in src_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        window_start = cutoff - pd.Timedelta(days=w)
        sub = src_idx.loc[[cid]]
        sub = sub[(sub[ts_col] > window_start) & (sub[ts_col] <= cutoff)]
        if sub.empty:
            continue
        shares = sub[group_col].value_counts(normalize=True)
        for v in values:
            out.at[i, f"{p}_share_{v}_{w}d"] = float(shares.get(v, 0.0))
    return out


# ---------------------------------------------------------------------------
# Cross-event attribution (SKILL.md 3i — promo email → orders)
# ---------------------------------------------------------------------------

def events_within_window_of_anchor(
    anchor_events: pd.DataFrame,
    target_events: pd.DataFrame,
    panel: pd.DataFrame,
    anchor_window_days_back: int,
    attribution_days: int,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    anchor_ts_col: str = "event_ts",
    target_ts_col: str = "event_ts",
) -> pd.Series:
    """Count of `target_events` that fall within `attribution_days` after an
    `anchor_event`, where the anchor itself is in the customer's last
    `anchor_window_days_back` before cutoff.

    Both anchor and target events must have timestamps <= cutoff_date.

    Use case: count orders placed within 7 days of a promo email.
      anchor_events = emails[emails.email_type == "promo"]
      target_events = orders
      anchor_window_days_back = 90
      attribution_days = 7

    Notes:
      - Each target event may be attributed to multiple anchors if anchors
        are clustered (we count overlaps). For one-anchor-per-target semantics,
        filter targets first.
      - The attribution window is capped at cutoff_date so we never look ahead.
    """
    out = pd.Series(0, index=panel.index, dtype="int64")
    anc_idx = anchor_events.set_index(key).sort_index()
    tgt_idx = target_events.set_index(key).sort_index()

    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in anc_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        anchors = anc_idx.loc[[cid]]
        anchor_window_start = cutoff - pd.Timedelta(days=anchor_window_days_back)
        anchors = anchors[
            (anchors[anchor_ts_col] > anchor_window_start)
            & (anchors[anchor_ts_col] <= cutoff)
        ]
        if anchors.empty or cid not in tgt_idx.index:
            continue
        targets = tgt_idx.loc[[cid]]
        count = 0
        for a_ts in anchors[anchor_ts_col]:
            t_start = a_ts
            t_end = min(a_ts + pd.Timedelta(days=attribution_days), cutoff)
            in_window = targets[
                (targets[target_ts_col] > t_start)
                & (targets[target_ts_col] <= t_end)
            ]
            count += len(in_window)
        out.at[i] = count
    return out


# ---------------------------------------------------------------------------
# Support tickets (SKILL.md 3h)
# ---------------------------------------------------------------------------

def tickets_open_at_cutoff(
    tickets: pd.DataFrame,
    panel: pd.DataFrame,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    created_col: str = "created_ts",
    resolved_col: str = "resolved_ts",
) -> pd.Series:
    """Count of tickets that were open at cutoff:

        created_ts <= cutoff_date
        AND (resolved_ts IS NULL OR resolved_ts > cutoff_date)

    Does NOT use a snapshot `status = 'open'` column — that would leak (the
    snapshot reflects "now", not cutoff). See leakage.md Trap 5.
    """
    out = pd.Series(0, index=panel.index, dtype="int64")
    tkt_idx = tickets.set_index(key).sort_index()
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in tkt_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        sub = tkt_idx.loc[[cid]]
        created_ok = sub[created_col] <= cutoff
        resolved_after = sub[resolved_col].isna() | (sub[resolved_col] > cutoff)
        out.at[i] = int((created_ok & resolved_after).sum())
    return out


def resolution_rate(
    tickets: pd.DataFrame,
    panel: pd.DataFrame,
    window_days: int = 90,
    cutoff_col: str = "cutoff_date",
    key: str = "customer_id",
    created_col: str = "created_ts",
    resolved_col: str = "resolved_ts",
) -> pd.Series:
    """Share of tickets created in the window that were resolved by cutoff.

    Resolution is defined as `resolved_ts <= cutoff_date`. A ticket created
    one day before cutoff may legitimately still be open and is counted as
    unresolved — this is intentional. For SLA-aware resolution metrics
    (e.g., "resolved within 24h"), aggregate avg time-to-resolve separately.

    Returns NaN if no tickets created in the window for that customer.
    """
    out = pd.Series(np.nan, index=panel.index, dtype="float64")
    tkt_idx = tickets.set_index(key).sort_index()
    for i, row in panel.iterrows():
        cid = row[key]
        if cid not in tkt_idx.index:
            continue
        cutoff = pd.Timestamp(row[cutoff_col])
        window_start = cutoff - pd.Timedelta(days=window_days)
        sub = tkt_idx.loc[[cid]]
        sub = sub[
            (sub[created_col] > window_start) & (sub[created_col] <= cutoff)
        ]
        if sub.empty:
            continue
        n = len(sub)
        resolved = sub[resolved_col].notna() & (sub[resolved_col] <= cutoff)
        out.at[i] = float(resolved.sum() / n)
    return out


# ---------------------------------------------------------------------------
# Feature filtering — model-agnostic correlation + MI (SKILL.md Step 6b)
# ---------------------------------------------------------------------------

def filter_features_correlation_mi(
    X: pd.DataFrame,
    y: pd.Series,
    top_k: int = 50,
    max_corr: float = 0.95,
    corr_method: str = "spearman",
    task: str = "classification",
    random_state: int = 0,
    discrete_features="auto",
) -> tuple[pd.DataFrame, dict]:
    """Filter a feature matrix down to `top_k` columns via:

      (1) Drop near-duplicates: for each pair with |corr| > max_corr, drop the
          one with lower univariate MI vs y.
      (2) Rank survivors by mutual information against y and keep the top_k.

    Model-agnostic — no XGBoost / SHAP / model importance involved. Run before
    you commit to a model architecture.

    Parameters
    ----------
    X : pd.DataFrame
        Numeric feature matrix. Categoricals must already be encoded (see
        SKILL.md Step 4). NaNs are not allowed — impute first.
    y : pd.Series
        Label aligned with X.
    top_k : int
        How many features to keep. Default 50.
    max_corr : float
        Drop threshold for the |Spearman| correlation among pairs. Default 0.95.
    corr_method : {"spearman", "pearson", "kendall"}
        Passed to DataFrame.corr. Spearman is robust to the skewed counts /
        amounts typical of inactivity features — keep it as default unless
        you have a specific reason.
    task : {"classification", "regression"}
        Chooses mutual_info_classif vs mutual_info_regression.
    random_state : int
        Forwarded to sklearn for reproducible MI.
    discrete_features : "auto", bool, or array
        Forwarded to sklearn. "auto" works for mixed int/float matrices.

    Returns
    -------
    X_filtered : pd.DataFrame
        X restricted to the top_k columns, in MI-descending order.
    info : dict
        {
            "dropped_due_to_correlation": [...],     # cols dropped in step (1)
            "mi_ranking": pd.Series,                 # MI of survivors, sorted
            "top_features": [...],                   # final top_k column names
            "max_corr": float,
            "top_k": int,
            "corr_method": str,
            "task": str,
        }
        Persist `info` alongside the feature spec (Step 7) — the column list,
        threshold, and K are part of the model contract.

    Raises
    ------
    ValueError if X contains NaN, or if y is misaligned with X.
    """
    if X.isna().any().any():
        nan_cols = X.columns[X.isna().any()].tolist()
        raise ValueError(
            f"X contains NaN in {len(nan_cols)} columns: {nan_cols[:5]}... "
            "Impute per Step 5 (SKILL.md) before filtering."
        )
    if len(X) != len(y):
        raise ValueError(f"len(X)={len(X)} != len(y)={len(y)}")
    if task not in {"classification", "regression"}:
        raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")

    # Local imports — sklearn optional, only required when this function runs.
    from sklearn.feature_selection import (
        mutual_info_classif,
        mutual_info_regression,
    )

    mi_fn = mutual_info_classif if task == "classification" else mutual_info_regression

    # Initial MI ranking — used to break ties in the dedup pass below.
    mi_initial = pd.Series(
        mi_fn(X, y, random_state=random_state, discrete_features=discrete_features),
        index=X.columns,
        dtype="float64",
    )

    # --- (1) Drop near-duplicates by pairwise correlation.
    corr = X.corr(method=corr_method).abs()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = (
        upper.stack()
        .loc[lambda s: s > max_corr]
        .sort_values(ascending=False)
    )

    dropped: set[str] = set()
    for (a, b), _ in pairs.items():
        if a in dropped or b in dropped:
            continue
        # Drop the lower-MI one; tie-break by column name for determinism.
        if mi_initial[a] < mi_initial[b]:
            loser = a
        elif mi_initial[a] > mi_initial[b]:
            loser = b
        else:
            loser = max(a, b)
        dropped.add(loser)

    X_dedup = X.drop(columns=list(dropped))

    # --- (2) Re-rank survivors by MI and keep top_k.
    mi_final = pd.Series(
        mi_fn(
            X_dedup, y, random_state=random_state, discrete_features=discrete_features
        ),
        index=X_dedup.columns,
        dtype="float64",
    ).sort_values(ascending=False)

    k = min(top_k, len(mi_final))
    top_features = mi_final.head(k).index.tolist()
    X_filtered = X_dedup[top_features]

    info = {
        "dropped_due_to_correlation": sorted(dropped),
        "mi_ranking": mi_final,
        "top_features": top_features,
        "max_corr": max_corr,
        "top_k": top_k,
        "corr_method": corr_method,
        "task": task,
    }
    return X_filtered, info


def apply_feature_filter(X: pd.DataFrame, info: dict) -> pd.DataFrame:
    """Apply a previously-computed feature filter to new data (val / test /
    inference). Use the `info` dict returned by `filter_features_correlation_mi`.

    Missing columns (renamed / dropped upstream) raise — train/serve schema
    drift should be loud, not silent.
    """
    missing = [c for c in info["top_features"] if c not in X.columns]
    if missing:
        raise KeyError(
            f"X is missing {len(missing)} required column(s) from the saved "
            f"feature filter: {missing[:5]}..."
        )
    return X[info["top_features"]].copy()
