---
name: customer-inactivity
description: Build production-grade features for customer inactivity prediction models. Use this skill whenever the user is engineering features for predicting which customers will become inactive or stop using a product — SaaS, telco, subscription, consumer-app, or any context with a "will-they-stay" target. Covers tenure & lifecycle, RFM-style rolling windows, usage-trend slopes, engagement signals, billing/payment health, support/complaint signals, plan & pricing features, leakage-safe prediction cutoffs (as-of joins), categorical encoding with proper out-of-fold CV, and missing-value semantics. Trigger even when the user just says "inactivity model", "retention features", "predict cancellations", "build features for our customer-loss model", or "who's about to leave" — they don't need to say the words "feature engineering" for this skill to apply.
---

# Customer Inactivity Prediction

A prescriptive workflow for building features for a customer inactivity prediction model. The goal is a feature matrix where each row is `(customer_id, cutoff_date)` and **every column is computed strictly from data observable before `cutoff_date`**. Get that right and the rest is bookkeeping.

## Step 0 — Pin down the prediction problem

Before writing any code, get the user to commit to the following and write them at the top of the feature pipeline:

1. **Inactivity definition.** Notify the user that this skill defines "inactivity" as "the customer will place no orders and have no sessions on the platform within the next N days." If their definition differs, ask them to write out the exact rule for deciding a customer has become inactive. If they can't write this out, stop and clarify — a different inactivity definition can lead to irrelevant features.
2. **Cutoff date (a.k.a. observation date / as-of date).** The point in time until when we will be scoring a customer in the model. Features can only use data with timestamps `<= cutoff_date`. The label is computed from data in `(cutoff_date, cutoff_date + horizon]`.
3. **Performance window (a.k.a. inactivity horizon).** "Will the customer become inactive within the next N days." 7/14/30/60/90 are common. Longer horizons → easier labels but less actionable. You can decide on the horizon based on the industry they are in and the typical sales cycle. For example, in a fast-moving consumer app like food delivery - a 7-day or a 14-day horizon might be appropriate, while for a B2B SaaS product with longer sales cycles, a 90-day horizon could be more relevant. Ask for industry and typical sales cycle if they are unsure. **This horizon also determines the rolling-window lengths used throughout Step 3 — see the Step 3 preamble.**

If the user can't answer items 1–3, stop and clarify. Building features against an ambiguous inactivity definition wastes time and produces a model nobody trusts.

### Panel and label construction

With items 1–3 confirmed, build the `(customer_id, cutoff_date)` training rows before writing any feature code.

**Which customers:** include a customer at a cutoff `T` only if they had at least one order (or session) before `T`. Customers with zero pre-cutoff activity have nothing to predict and dilute the label distribution.

**Which cutoff dates:**

| Approach | When to use |
|---|---|
| Single cutoff | Initial experiment / prototype. Pick a date where at least `horizon` days of post-cutoff history exist in the orders table. |
| Monthly snapshots (recommended) | Production. One snapshot per month for the past 12+ months gives more training rows, temporal generalization, and is required for `target_encode_time_aware` and for the temporal stability check in Step 6a. |

For food delivery specifically, use at least 6 cutoffs spanning a full seasonal cycle — a model trained on a single quarter degrades when seasonal patterns shift.

**Right-censoring:** exclude rows where `cutoff_date + horizon > data_end_date`. Their label window hasn't closed yet — those rows would be incorrectly labelled inactive even if the customer orders the very next day.

```python
data_end_date = orders["order_ts"].max()
panel = panel[
    panel["cutoff_date"] + pd.Timedelta(days=horizon) <= data_end_date
]
```

**Label computation:** `y = 1` (inactive) if the customer placed no orders in `(cutoff_date, cutoff_date + horizon]`.

```python
horizon_td = pd.Timedelta(days=horizon)

merged = panel[["customer_id", "cutoff_date"]].merge(
    orders[["customer_id", "order_ts"]], on="customer_id", how="left"
)
in_window = (
    (merged["order_ts"] > merged["cutoff_date"]) &
    (merged["order_ts"] <= merged["cutoff_date"] + horizon_td)
)
active_pairs = (
    merged[in_window]
    .drop_duplicates(subset=["customer_id", "cutoff_date"])
    [["customer_id", "cutoff_date"]]
    .assign(had_order=True)
)
panel = panel.merge(active_pairs, on=["customer_id", "cutoff_date"], how="left")
panel["y"] = (~panel["had_order"].fillna(False)).astype(int)
panel = panel.drop(columns="had_order")
```

If the inactivity definition uses sessions instead of (or alongside) orders, apply the same join against `sessions.session_ts`.

**Sanity check:** `panel["y"].mean()` should be 10–30% for a 30-day horizon in food delivery. Outside this range — re-check the definition, join keys, or horizon before building any features.

## Step 1 — Map the schema

This skill assumes the following core tables as summarized below; full column list and dtypes are in [references/schema.md](references/schema.md).

| Table | Grain | Key columns |
|---|---|---|
| `customers` | one row per customer | `customer_id`, `signup_ts`, `acquisition_channel`, `cohort`, demographics|
| `orders` | one row per order | `customer_id`, `order_ts`, `order_id`, `order_value`, `restaurant_id` , `status`, `voucher_used`, `promotion_code`, `cuisine`, `support_ticket_id`, `rating`, `delivery_status`, `delivery_time`, `is_refunded`, `customer_address` |
| `sessions` | one row per session | `customer_id`, `session_ts`, `session_id`, `session_duration`, `session_type` , `status`, `marketing_channel` |
| `restaurants` | one row per restaurant | `restaurant_id`, `restaurant_name`, `cuisine`, `avg_rating`, `is_brg`, `city`, `opening_start_time`, `opening_end_time`, `restaurant_address` |
| `support_tickets` | one row per ticket | `ticket_id`, `customer_id`, `created_ts`, `resolved_ts`, `issue_type`, `severity`, `sentiment_score` |
|`emails`| one row per email sent | `customer_id`, `email_ts`, `email_type`, `subject_line`, `open_status`, `click_status` |
|`push_notifications`| one row per push sent | `customer_id`, `push_ts`, `push_type`, `content_summary`, `open_status` |

First produce a mapping table of the users tables to the above tables (their column → canonical column) and confirm with them before writing features. Don't silently rename — naming drift across pipelines is a common production bug.

## Step 2 — Apply leakage hygiene (the single most important step)

Every feature must be answerable from the perspective of someone standing at `cutoff_date` with no knowledge of the future. Three rules:

1. **Filter every source table by `timestamp <= cutoff_date` *before* aggregating.** Filtering after aggregation is the #1 leakage pattern. Apply this to `orders`, `sessions`, `support_tickets`, `emails`, and `push_notifications`.
2. **For attributes that change over time, reconstruct the value as-of `cutoff_date`** rather than reading the "current" snapshot. Watch out specifically for:
   - `restaurants` attributes — if restaurants change their opening hours, cuisine, or average rating, the current snapshot leaks future information. If you can't reconstruct a historical version - flag it to the user, drop these features or treat them as approximate.
3. **Treat in-place mutable fields on the `customers` table as radioactive.** Drop any column that gets updated in place by triggers (`last_seen_at`, `lifetime_orders`, `current_segment`, `is_active`). Reconstruct those at `cutoff_date` from the event logs using  the `orders`, `sessions`, or marketing event logs instead.

Read [references/leakage.md](references/leakage.md) before building features — it catalogues the subtler traps (the unresolved-ticket trap, the late-settling-refund trap, the seasonality-via-cohort trap, and others).

## Step 3 — Build feature families in the following order

The families are independent of each other — you can build them in any order. The discipline is to **validate leakage after completing each family** before adding the next. Bugs compound; catching a cutoff error in 3b before you build 3c saves hours. Use `assert_no_future_leakage` in [scripts/inactivity_features.py](scripts/inactivity_features.py) after each family.

### Step 3 preamble — choose rolling-window lengths from the horizon

**Do this before building any rolling-window feature in 3b–3e.** The window lengths must be tied to the inactivity horizon `N` committed in Step 0 #3 — windows that are too long for a short horizon miss the signal (last-7d behavior matters most for a 7-day prediction); windows that are too short for a long horizon are noisy and miss baseline patterns.

If the user hasn't been asked yet, confirm the horizon now and then choose windows from the table below:

| Horizon `N` | Suggested rolling-window lengths (days) |
|---|---|
| 7 | `[1, 3, 7, 14, 30, 60]` |
| 14 | `[3, 7, 14, 30, 60, 90]` |
| 30 | `[7, 14, 30, 60, 90, 180]`  ← canonical examples below use this |
| 60 | `[14, 30, 60, 90, 180, 365]` |
| 90 | `[30, 60, 90, 180, 365, 730]` |

General principle: six windows is a good default — three short (immediate engagement, ranging from ~1 day up to ~N/2) and three longer (baseline + trend reference, up to ~5×N). If the horizon doesn't match a row, interpolate roughly logarithmically and confirm with the user.

The bullet examples in 3b–3e below use the 30-day-horizon canonical set `[7, 14, 30, 60, 90, 180]`. **Substitute your chosen windows everywhere you see those numbers.** Record the chosen set in `feature_spec.yaml` (Step 7) — it's part of the model contract.

### 3a. Tenure & lifecycle (cheap, always useful)

- `tenure_days = (cutoff_date - signup_ts).days`
- `days_since_first_order` (NaN if no orders yet — see Step 5)
- `has_ever_ordered` flag — many signups never order; their inactivity dynamics differ
- `is_first_week`, `is_first_month`, `is_first_quarter` (binary lifecycle flags — early-tenure customers go inactive for very different reasons than long-tenured ones)
- `is_in_first_30d_window` — new-user cohort flag
- `n_distinct_active_months_lifetime` (months containing at least one order before cutoff)
- **Activation milestones** — speed-to-habit signals:
  - `time_to_first_order_days = first_order_ts - signup_ts`. Did they activate immediately or stall?
  - `time_to_second_order_days` — repeat-customer signal. The 1st→2nd gap is the strongest onboarding predictor.
  - `time_to_fifth_order_days` — habit-formation milestone. NaN if fewer than 5 orders.
  - `signup_to_last_order_days` — total engaged lifetime span

### 3b. Recency features

**How recently did the customer engage?** Recency is the single strongest signal of imminent inactivity — order/session recency typically dominate feature-importance plots.

- `days_since_last_order` — primary signal. NaN if `has_ever_ordered = False` (see Step 5).
- `days_since_last_session` — leading indicator; sessions typically drop before orders do.
- `days_since_last_email_open` (from `emails` where `open_status = True`)
- `days_since_last_push_open` (from `push_notifications` where `open_status = True`)
- `days_since_last_support_ticket`
- `days_since_last_refund` (from `orders` where `is_refunded = True` and order is settled — see Step 6)
- **Binary "active in window" flags** — these crisply encode the cliffs in the recency curve:
  - `active_in_last_7d`, `active_in_last_14d`, `active_in_last_30d`
- **Anchored-on-preferences recency** — captures abandonment of established behavior:
  - `days_since_last_order_from_top_restaurant` — `top_restaurant` = most-ordered-from restaurant in the last 180d before cutoff. Abandoning a favorite is a strong signal.
  - `days_since_last_order_of_top_cuisine` — same logic for cuisine.
  - `days_since_last_order_to_primary_address` — `primary_address` = most-used `orders.customer_address` in the last 180d. A jump indicates possible relocation.
- `recency_decay_score = sum(exp(-days_ago / 30))` across all pre-cutoff orders. A single-feature summary that weights recent orders more heavily than old ones. Useful as a robust headline number.

### 3c. Frequency & cadence features

**How often and how regularly does the customer engage?**

**Counts per rolling window** — for each window in `[7, 14, 30, 60, 90, 180]` days ending at cutoff:

- `orders_in_window`, `sessions_in_window`
- `distinct_active_days_in_window` — robust frequency. 5 days × 1 order is very different from 1 day × 5 orders.
- `email_opens_in_window`, `push_opens_in_window`

Always include multiple windows — short-window zeros against non-zero long-window counts carry distinct signal.

**Cadence / regularity** — does the customer order on a stable rhythm?

- `avg_days_between_orders_last_90d` — mean gap between consecutive orders.
- `median_days_between_orders_last_90d` — robust to outliers; often better than the mean.
- `std_days_between_orders_last_90d` — high std = sporadic, low = regular. Regular customers go inactive less.
- `orders_per_week_last_90d = orders_90d / 13` — habit-strength scalar.
- `is_overdue` = `days_since_last_order > 1.5 * median_days_between_orders` — binary; flags customers past their personal cadence.

**Loyalty depth**:

- `orders_from_top_restaurant_last_180d` — absolute count from the most-ordered-from restaurant. High depth = strong attachment.

### 3d. Monetary features

**How much does the customer spend?** Spend levels and trends — both matter.

**Levels** — per rolling window (`30d`, `90d`, `lifetime`):

- `avg_order_value_last_Nd` (AOV)
- `total_revenue_last_Nd`
- `median_order_value_last_90d` — robust AOV.
- `max_order_value_last_90d`, `min_order_value_last_90d` — spending range / capacity.
- `std_order_value_last_90d` — consistent vs erratic spender.
- `revenue_per_active_day_last_90d = total_revenue / distinct_active_days` — revenue efficiency, separates "many small orders" from "few big ones".

**Personal-baseline ratios** — heavy users have a different "normal", so compare against the customer's own history:

- `aov_last_30d / aov_lifetime`
- `n_orders_above_personal_avg_last_90d` — willingness to splurge above their own norm.

**Trends** — falling spend often precedes inactivity:

- `aov_trend_30d_vs_60_90d = (aov_last_30d - aov_60_90d) / aov_60_90d`
- `revenue_trend_30d_vs_90d` — same logic at the total-revenue level.

### 3e. Activity trend features (the "engagement is falling off" signals)

Trends complement levels and cadence — they capture the *direction* of change.

For order count and session count separately:

- Build the daily series for the 60 days before cutoff. Zero-fill missing days (do not skip).
- Fit a linear slope: `order_slope_60d`, `session_slope_60d`. Negative slope = declining engagement.
- Ratio features:
  - `orders_last_7d / orders_prev_7d` (week-over-week)
  - `orders_last_30d / orders_prev_30d` (month-over-month)
  - `orders_last_30d / orders_lifetime_avg_30d` (vs personal baseline)
- Volatility: `std(daily_orders_30d) / (mean(daily_orders_30d) + eps)`.
- `frequency_decline_pct_30d_vs_60_90d = (orders_60_90d_normalized - orders_30d) / orders_60_90d_normalized` — sharp declines bucket cleanly.

### 3f. Habit, breadth & location features

**Habit / temporal patterns** — derived from `orders.order_ts`:

- `weekend_order_share_last_90d`, `weekday_order_share_last_90d`
- `peak_hour_share_last_90d` — share of orders during lunch (12–14) or dinner (19–21) windows. Habitual time-of-day = sticky customer.
- `mealtime_share_last_90d` — derive breakfast / lunch / dinner / late-night buckets from `order_ts` hour; record the share of each. Strong predictor of habit type.
- `mealtime_diversity_last_90d` — count of distinct mealtimes used.
- `consistency_score_last_90d` — entropy of orders across day-of-week. Low entropy (same day every week) = strong habit.

**Variety / breadth** — explorers vs loyalists have different inactivity dynamics:

- `distinct_restaurants_last_30d`, `_90d`
- `distinct_cuisines_last_30d`, `_90d`
- `cuisine_entropy_last_90d` — Shannon entropy of cuisine distribution. High = explorer, low = habitual.
- `restaurant_concentration_last_90d` — share of orders from the top restaurant.
- `restaurant_hhi_last_90d` — Herfindahl: `sum((orders_per_restaurant / total_orders) ** 2)`. Higher = more concentrated.
- `top_restaurant_changed_30d_vs_60_90d` — did the most-ordered-from restaurant flip between windows? Preference shifts are an early signal.
- `n_new_restaurants_tried_last_30d` — restaurants the customer hadn't ordered from before, ordered from in the last 30d. Exploration behavior.

**Location stability** — from `orders.customer_address` (per-order, immutable):

- `n_distinct_delivery_addresses_last_180d` — mobility signal.
- `share_orders_to_primary_address_last_90d` — stability vs travel. `primary_address` = most-used address in 180d.
- `n_new_delivery_addresses_last_30d` — relocation / business-trip signal.

**Sessions** — browsing engagement:

- `avg_session_duration_last_30d`, `_90d`; trend in session duration.
- `session_to_order_conversion_rate_last_30d` — browsing without ordering = drifting interest.
- `n_distinct_marketing_channels_last_30d` (from `sessions.marketing_channel`) — narrowing channel mix indicates disengagement.

### 3g. Order & delivery experience health

The food-delivery analog of "billing health" — friction with the product itself.

- `refund_rate_last_90d = n_refunds_last_90d / n_orders_last_90d` (NaN if no orders — see Step 5). Use settlement-buffered refunds (Step 6).
- `on_time_rate_last_90d = mean(delivery_status == 'on_time')` over orders in window. The schema has no `is_on_time` column — derive from `delivery_status`.
- `late_delivery_share_last_90d` = share of `delivery_status in {'late', 'very_late'}`.
- `avg_delivery_time_last_90d`, `std_delivery_time_last_90d`
- `n_failed_orders_last_90d` — `status in {'cancelled', 'failed', 'undelivered'}`.
- `refund_rate_trend_30d_vs_60_90d` — deteriorating experience.

**Customer-given ratings** — the customer's *own* `orders.rating`:

- `avg_rating_given_last_90d` — aggregate ignoring NaN (see Step 5).
- `n_negative_ratings_last_90d` — count of `rating < 3`.
- `n_positive_ratings_last_90d` — count of `rating >= 4`.
- `rating_trend_30d_vs_lifetime = avg_rating_last_30d - avg_rating_lifetime`. Falling ratings predict drop-off.
- `n_orders_after_low_rating_last_180d` — recovery behavior. Reordering after a 1–2 star rating is a forgiveness signal.

### 3h. Support & complaint signals

- `n_tickets_last_30d`, `n_tickets_last_90d`, `n_tickets_last_180d`
- `n_high_severity_tickets_last_90d`
- `days_since_last_ticket` (also in 3b — keep in whichever family makes sense for your team)
- `avg_resolution_hours_last_90d` — long resolution times correlate with frustration.
- `support_resolution_rate_last_90d = n_resolved_tickets / n_tickets` over tickets created in window.
- `n_tickets_open_at_cutoff` — created before cutoff, `resolved_ts` after cutoff or still NULL. See leakage notes.
- `tickets_per_order_last_90d` — frustration normalized by usage volume.
- If `sentiment_score` is available: `min_sentiment_last_90d`, `share_negative_sentiment_last_90d`.
- Distribution across `issue_type` last 90d — delivery vs payment vs app issues drive different inactivity dynamics.

### 3i. Promotions & price-sensitivity features

The food-delivery analog of "plan & pricing" — does the customer engage organically or only when discounted?

- `voucher_usage_rate_last_90d` — share of orders with `voucher_used = True`.
- `n_voucherless_orders_last_30d` — organic engagement count.
- `share_orders_with_promotion_last_90d` — orders with `promotion_code` non-null.
- `n_distinct_promotion_codes_used_last_180d` — deal-hunter signal.
- `voucher_dependency_trend` — voucher usage rate last 30d vs prev 60d. Rising reliance on promos is a strong inactivity signal: the customer no longer values the product at full price.
- `avg_order_value_with_voucher_vs_without_last_90d` — price-sensitivity gap.
- `first_order_used_voucher` (binary) — was the activation order discounted? Customers who only ever ordered with a discount go inactive faster.
- `orders_within_7d_of_promo_email_last_90d` — marketing responsiveness. Join `emails` (where `email_type = 'promo'`) to subsequent `orders` within a 7-day attribution window.
- *Note*: the schema has no `discount_amount` column, so "average discount per order" can't be computed exactly. The voucher flag and promotion code identity are the only available proxies.

### 3j. Cohort & acquisition

- `acquisition_channel` (categorical)
- `signup_cohort_month` — use cautiously, can leak temporal trends; prefer relative cohort features below.
- Cohort-relative: `tenure_days_vs_cohort_median`, `orders_30d_vs_cohort_median`, `order_value_vs_cohort_median`.
- `signup_promo_flag` if derivable (signed up under a discount/trial).

### 3k. Marketing engagement features

Customers usually stop opening emails and pushes *before* they stop ordering — these are leading indicators.

- `n_emails_received_last_30d`, `n_emails_opened_last_30d`, `n_emails_clicked_last_30d` — raw counts.
- `email_open_rate_last_90d = n_emails_opened / n_emails_received` (NaN if no emails sent — see Step 5).
- `email_click_rate_last_90d`
- `n_pushes_received_last_30d`, `n_pushes_opened_last_30d`
- `push_open_rate_last_90d`
- Trend: `email_open_rate_last_30d / email_open_rate_prev_60d` — declining engagement.
- Distribution of `email_type` opened last 90d — which content resonates (promo vs transactional vs reactivation).

### 3l. Restaurant / merchant context

These features describe the *quality* of the customer's order history. **Be careful** — many `restaurants` columns are mutable; see Step 2.

- `avg_restaurant_rating_ordered_from_last_90d` — weighted by order count. **Caveat**: `restaurants.avg_rating` is dynamic. If you can't snapshot it at `cutoff_date`, drop this feature or use a historical version.
- `share_orders_from_brg_restaurants_last_90d` — same caveat for `is_brg`.
- `distinct_cities_ordered_in_last_180d` — travel / multi-location signal.
- If you have both `orders.customer_address` and `restaurants.restaurant_address`: approximate `avg_delivery_distance_last_90d`. Use a static geocoder; do not rely on a dynamic distance service.

## Step 4 — Categorical encoding

### Decision rules by cardinality

| Cardinality | Approach |
|---|---|
| 2 (binary) | Cast to `int` (0/1). No encoder. |
| 3–10 | One-hot. Tree models handle them fine; linear models need them. |
| 10–~50 | **Frequency encoding** (`value → count(value) / N`). Cheap, leakage-free, often as strong as target encoding. Implement as `series.value_counts(normalize=True)` on the train set; save the dict, apply via `.map(dict).fillna(0)` at inference. |
| 50+ | **Target encoding with out-of-fold CV + smoothing** (`target_encode_oof`). Use `target_encode_time_aware` if the training set has multiple cutoff dates. |
| ≥10k | **Hash encoding** (`hash_encode`) — fixed bucket count, no per-value artifact. |
| Free text (`subject_line`, `content_summary`) | Out of scope for tabular FE; treat with a separate NLP pipeline. |

### Per-column recommendations for this schema

| Column | Cardinality | Recommended |
|---|---|---|
| `voucher_used`, `is_refunded`, `open_status`, `click_status` | 2 | Cast to int |
| `severity` (low/med/high/critical) | 4 | Ordinal (low=0…critical=3) — levels are ordered |
| `delivery_status`, `acquisition_channel`, `email_type`, `push_type`, `session_type` | 5–10 | One-hot |
| `issue_type` | 10–20 | Frequency encoding + per-value share columns (`categorical_distribution_shares`) |
| `cuisine` | 30–60 | Frequency encoding (also: entropy, top-cuisine-share via helpers) |
| `marketing_channel` | 10–30 | Frequency encoding |
| `city` | 50–500 | Frequency encoding; target encoding on very large platforms |
| `promotion_code` | 100s–1000s | Target encoding (OOF, smoothed). Hash if >10k |
| `restaurant_id` | 10k+ | Target encoding (smoothing 50+) OR hash to 256–1024 buckets |
| `postcode` from `customer_address` | 1k+ | Target encoding OR hash |

When in doubt, frequency encoding is the safe default — never leaks, surprising signal.

### Smoothing strength for target encoding

`target_encode_oof` and `target_encode_time_aware` take a `smoothing` parameter. It pulls rare categories toward the global mean so a restaurant seen once with `y=1` doesn't get encoding `1.0`.

| Smoothing | Behavior |
|---|---|
| 0 | No shrinkage. Rare categories overfit. Avoid. |
| 1–5 | Light. Use when most categories have ≥20 rows. |
| **10** | **Default.** Good balance for typical food-delivery cardinality. |
| 50–100 | Heavy. Use for `restaurant_id` and other long-tailed columns where many values have <5 rows. |

### The biggest target-encoding bug

Computing `mean(y | x)` on the full training set and then training on the same set: every row sees its own label in the encoding and the model memorizes the encoding. `target_encode_oof` does the right thing (out-of-fold).

**Multi-cutoff training sets** add a second leak: OOF folds don't respect time, so a Jan row gets encoded using labels from July rows — and the July labels reflect events from Jan–Oct, leaking the future into the past. `target_encode_time_aware` fixes this by using only labels at strictly earlier cutoffs for each row. See leakage.md Trap 12.

### CatBoost / LightGBM native handling

Modern GBMs encode low-to-mid cardinality categoricals natively — pass `cuisine`, `marketing_channel`, `issue_type` directly. For high-cardinality columns (`restaurant_id`, `postcode`) and **any multi-cutoff training set**, use manual target/hash encoding — native encoders don't respect `cutoff_date` time semantics.

## Step 5 — Missing-value semantics

The right imputation depends on *why* a value is missing. Make the distinction explicit:

| Pattern | Meaning | Treatment |
|---|---|---|
| `n_orders_30d = NaN` | No orders found in window | Replace with `0`. Missing = no activity. |
| `days_since_last_order = NaN` | Customer has never ordered (`has_ever_ordered = False`) | Replace with a large sentinel (e.g., `9999`) **and** keep the `has_ever_ordered` flag. The sentinel + flag combination lets tree models distinguish "never ordered" from "ordered long ago" cleanly. |
| `refund_rate_last_90d = NaN` | No orders in window (denominator is 0) | Replace with `0` **and** carry the denominator `n_orders_last_90d` as a separate feature so the model can weight the rate appropriately. |
| `email_open_rate_last_90d = NaN` | No emails sent (denominator is 0) | Same treatment as above — `0` plus the denominator. |
| `sentiment_score = NaN` | Ticket exists but sentiment service didn't score it | True unknown. Median-impute **and** add a `sentiment_missing` flag. |
| `rating = NaN` on an order | Customer didn't rate that order | True unknown. Aggregations like `avg_rating_given_last_90d` should ignore NaNs at aggregation time; never impute zero (zero ≠ "no rating"). |
| `address = NaN` | Customer never entered one | Flag as `address_missing`; do not invent a value. |

Always add a `_missing` indicator column for true-unknown imputations. Tree models exploit them; linear models still benefit.

## Step 6 — Validate and filter the feature matrix

### 6a. Validation assertions

Before handing off to modeling, assert:

1. **No future timestamps.** For each row, the max timestamp of any event used to compute features is `<= cutoff_date`. Use `scripts/inactivity_features.py:assert_no_future_leakage`.
2. **Inactivity rate is sane.** Compute `mean(y)` and compare to the user's expected inactivity rate from product analytics. Off by an order of magnitude? Either the inactivity definition or the join is wrong — stop and debug.
3. **Feature distributions stable across cutoffs.** Food delivery has strong weekly and monthly seasonality (weekends, paydays, holidays). If the training set has multiple cutoff dates, plot key feature means by cutoff. Big jumps either reflect real seasonality (document and consider seasonality-adjusted features) or a data pipeline change (find and fix it).
4. **No constant columns.** Drop them.
5. **No columns perfectly correlated with the label.** If you find one, it is almost certainly leakage. Investigate before celebrating.
6. **Settlement-buffer check for refunds & delivery status.** Refunds and final delivery status sometimes settle days after the order. Confirm orders are fully settled as-of `cutoff_date` — e.g., only count orders with `order_ts <= cutoff_date - settlement_buffer_days`. Otherwise late-settling refunds sneak into "pre-cutoff" features.

### 6b. Filter to ~50 features (correlation + mutual info, model-agnostic)

After Step 3 the raw matrix typically has 100–300 columns. Many are redundant by construction — rolling-window twins like `orders_last_7d` and `orders_last_14d` are highly correlated, as are `aov_last_30d` and `aov_last_90d`. A long tail also has weak signal. Filter down to a model-agnostic shortlist (~50) before training: less wasted compute, cleaner feature-importance plots, easier debugging.

**Model-agnostic** means: no XGBoost importance, no SHAP, no LightGBM gain — nothing that requires having trained a model first. The 50 you pick should be defensible regardless of which model you train next.

**Three-step procedure (one call):**

1. Encode categoricals to numeric (use OOF / time-aware encoding from Step 4 — raw target-encoded values leak).
2. Drop near-duplicates: for each pair with `|spearman| > 0.95`, drop the lower-MI one.
3. Rank survivors by mutual information against `y` and keep the top K.

Use the helper from `scripts/inactivity_features.py`:

```python
from inactivity_features import filter_features_correlation_mi, apply_feature_filter

X_train_filtered, filter_info = filter_features_correlation_mi(
    X_train, y_train,
    top_k=50,
    max_corr=0.95,
    corr_method="spearman",     # robust to skewed counts / amounts
    task="classification",      # use "regression" for continuous outcomes
)

# Persist filter_info alongside the model. Apply at val/test/inference:
X_val_filtered = apply_feature_filter(X_val, filter_info)
```

`filter_info` contains the dropped columns, the MI ranking of survivors, the final top-K column list, and the thresholds used — persist it as part of the feature spec (Step 7).

**Sanity checks before locking in the 50:**

- **Family coverage.** The top-50 should include features from a healthy mix of families (3a–3l). All 50 from a single family usually means either leakage in that family (investigate!) or weak engineering in the others.
- **MI floor.** The 50th feature's MI shouldn't be near zero. If it is, the signal ceiling is lower than 50 — pick a smaller K (20–30).
- **Temporal stability.** Re-run the ranking on a held-out future cutoff. If the top-50 lists differ substantially between training and held-out cutoffs, the feature set is unstable — possibly leakage, possibly drift / seasonality. Investigate before shipping.

**Why MI instead of Pearson-with-label?** Mutual information captures non-linear dependence (U-shapes, thresholds, interactions with a small set of values) that tree models exploit. Pearson misses these and ranks them as noise.

**Continuous outcomes** (e.g., revenue rather than binary inactivity): swap `mutual_info_classif` → `mutual_info_regression`.

**Tuning K.** 50 is a reasonable default for inactivity on millions of customers. Drop to 20–30 if labels are scarce or you need a small interpretable model; raise to 100+ if you have abundant data and a GBM backend that handles wide inputs well. Persist the chosen `K`, the correlation threshold (`0.95`), and the surviving column names in the feature spec (Step 7) — these are part of the model contract.

### 6c. Class imbalance and evaluation metrics

Inactivity labels are structurally imbalanced — typically 10–30% positive for a 30-day food-delivery horizon. Standard accuracy is useless: a model predicting all zeros scores 70–90% accuracy while identifying nobody.

**Choose the right metrics:**

| Metric | When to use |
|---|---|
| **AUC-ROC** | Primary metric — threshold-free overall quality. Target > 0.75; > 0.85 is strong; > 0.95 → investigate leakage first. |
| **Precision@K** | When the model drives a fixed-capacity intervention (e.g., reach 1,000 customers/week). "Of the K flagged, what share actually go inactive?" |
| **Recall@K** | When missing inactive customers is costly. "Of all who go inactive, what share did we catch?" |
| **PR-AUC** | Prefer over ROC-AUC when positive rate < 5% — ROC is optimistic at very low positive rates. |
| Accuracy | Never. |

**Handle the imbalance:**

- **Class weights first.** In scikit-learn: `class_weight='balanced'`; in XGBoost/LightGBM: `scale_pos_weight = n_negatives / n_positives`. Reweights the loss without touching the data — do this before anything else.
- **Threshold calibration.** The 0.5 default threshold is wrong for imbalanced data. Sweep thresholds on a held-out validation set and choose based on your intervention capacity — e.g., "we can reach 1,000 customers/week; maximise recall at that volume." Use the precision-recall curve to select the threshold, not the ROC curve.
- **If oversampling (SMOTE):** apply within each cutoff cohort separately. Oversampling across cutoffs leaks — synthetic rows built from a June cutoff using July neighbours import July's label signal into June's training rows.

**Output:** the model produces a ranked score (propensity to go inactive), not a binary flag. Downstream teams select the top-K scores for intervention. Threshold selection is a business decision — intervention capacity and cost of false positives — not a model hyperparameter.

## Step 7 — Version and document the feature spec

For every feature pipeline:

- Save a `feature_spec.yaml` listing every feature, its source table, its rolling window (if any), and its as-of semantics.
- Hash the feature spec and include the hash in the model artifact name. Feature/model version drift is a top-three cause of production model regressions.
- Re-runs of the pipeline with the same `(cutoff_date, feature_spec_hash, raw_data_snapshot)` must produce identical output. If they don't, you have a determinism bug — usually an unordered groupby, a random sample, or a `datetime.now()` call sneaking in.

### Persist encoders alongside the model

Every encoder fit on train must be saved so it can be re-applied at inference. A single `encoders.json` or `.pkl` alongside the model is the standard pattern:

```python
encoders = {
    "acquisition_channel": {
        "kind": "frequency",
        "mapping": {"organic": 0.42, "paid_search": 0.31, "referral": 0.18, ...},
    },
    "restaurant_id": {
        "kind": "target_smooth",
        "global_mean": 0.07,
        "smoothing": 50.0,
        "category_to_value": {"r_001": 0.04, "r_002": 0.11, ...},
    },
    # hash encoder entries (e.g. promotion_code) store only n_buckets + algorithm — no per-value mapping.
}
```

Unseen-category fallbacks at inference:

| Encoder kind | Fallback when category not in mapping |
|---|---|
| `frequency` | `0.0` (never-seen → no signal) |
| `target_smooth` | `global_mean` |
| `time_aware_target` | `global_mean` for the relevant cutoff |
| `hash` | Works for any input — no fallback needed |
| one-hot | All zeros (add an explicit `unknown` column if unseen values are expected) |

Add a unit test: re-apply the encoders to a held-out customer at synthetic `cutoff_date = now`, compare against features produced by the training pipeline at the same cutoff. Mismatches mean train/serve skew.

### Persist the feature filter

The output of Step 6b (`filter_info` dict — `top_features`, `max_corr`, `top_k`, `mi_ranking`) is part of the model contract. Save it next to `encoders.json` and apply at inference via `apply_feature_filter(X, filter_info)`.

## Helpers

Reusable pandas helpers in [scripts/inactivity_features.py](scripts/inactivity_features.py). Use these instead of re-implementing — they handle edge cases (empty windows, ties on cutoff timestamps, single-row groups) that ad-hoc implementations get wrong.

**Joins & windows**: `as_of_join` · `compute_rfm_window` · `compute_rfm_multi_window`

**Lifecycle (3a)**: `time_to_nth_event`

**Recency (3b)**: `days_since_last_event` · `days_since_last_event_from_top_group` · `recency_decay_score`

**Frequency & cadence (3c)**: `distinct_active_days_in_window` · `cadence_stats`

**Trends (3e)**: `build_daily_series` · `compute_usage_slope`

**Concentration & diversity (3f)**: `concentration_hhi` · `shannon_entropy` · `top_group_share` · `categorical_distribution_shares`

**Support tickets (3h)**: `tickets_open_at_cutoff` · `resolution_rate`

**Cross-event attribution (3i)**: `events_within_window_of_anchor`

**Encoders (Step 4)**: `target_encode_oof` · `target_encode_time_aware` · `hash_encode`

**Validation (Step 6a)**: `assert_no_future_leakage`

**Feature filtering (Step 6b)**: `filter_features_correlation_mi` · `apply_feature_filter`

## Reference files

- [references/schema.md](references/schema.md) — canonical schema, column dtypes, mapping template
- [references/leakage.md](references/leakage.md) — catalogue of subtle leakage traps
- [scripts/inactivity_features.py](scripts/inactivity_features.py) — pandas helpers (including all encoders)
