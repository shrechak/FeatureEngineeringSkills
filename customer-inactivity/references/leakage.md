# Customer Inactivity — Leakage Trap Catalogue

Leakage is the single biggest source of "great validation AUC, terrible production performance" in inactivity modeling. Most leaks aren't dramatic — they're subtle artifacts of how production tables are structured. The food-delivery domain has its own collection of these (late-settling refunds, mutable restaurant ratings, NLP backfills, in-flight orders). Read this in full before building features.

The traps are grouped by source: (A) mutable / "current snapshot" fields, (B) late-settling event fields, (C) ML / scoring backfills, (D) construction-time bugs, (E) training-set design issues.

---

## A. Mutable / "current snapshot" fields

### Trap 1: Trigger-updated fields on `customers`

Pattern: using `customers.last_seen_at`, `customers.lifetime_orders`, `customers.current_segment`, `customers.is_active`, or any column maintained by a nightly job or DB trigger.

Why it's wrong: by the time you build training data, the value reflects *now*, not the historical `cutoff_date`. A customer who went inactive may have `is_active = false`; the column is then a perfect proxy for the label.

Fix: reconstruct from event logs.
- `last_seen_at` → `max(orders.order_ts WHERE order_ts <= cutoff_date)` combined with `max(sessions.session_ts WHERE session_ts <= cutoff_date)`.
- `lifetime_orders` → `count(orders WHERE order_ts <= cutoff_date)`.
- `is_active` → derived from whether any order or session happened in a recency window before `cutoff_date`.

### Trap 2: `customers.address` is mutable

Pattern: features derived from `customers.address` (zip code, city, distance to nearest hub, etc.) assuming the address is stable.

Why it's wrong: customers can update their address. The row reflects the most recent address, not the address at `cutoff_date`. For a customer who moved between cutoff and now, all address-derived features are wrong.

Fix: **prefer `orders.customer_address`** — it is the delivery address baked into each order at order time and is immutable after the order is placed. All location/mobility/distance features in family 3f should be built from `orders.customer_address`, not `customers.address`. If you only have `customers.address` and no address-history table, document the staleness risk in the feature spec and either drop address-derived features or accept they are approximate. At inference time `customers.address` features are correct (current = now), so the concern is purely train/serve mismatch.

### Trap 3: `restaurants.avg_rating` is continuously updated

Pattern: enriching orders with `restaurants.avg_rating` to build features like `avg_restaurant_rating_ordered_from_last_90d`.

Why it's wrong: `avg_rating` is recomputed as new reviews land. The "current" value includes reviews that happened *after* `cutoff_date`. A restaurant that has gone downhill since cutoff will show its degraded rating in features computed for old cutoffs — and that degradation correlates with users having stopped ordering from it (which correlates with going inactive).

Fix: snapshot historical `avg_rating` from a ratings event log (compute the rating using only `review_ts <= cutoff_date`). If you don't have such a log, drop the feature — it's better to be missing a signal than to overstate it during training and lose performance in production.

### Trap 4: `restaurants.is_brg` is a refreshed flag

Pattern: using the "best-regarded" / quality flag on restaurants directly.

Why it's wrong: same as Trap 3 — the flag is refreshed periodically and reflects current status. A restaurant that earned the flag last month wasn't flagged at `cutoff_date` six months ago.

Fix: if the flag has a history table, use the version valid at `cutoff_date`. Otherwise drop it or document.

### Trap 5: Snapshot `status = 'open'` on `support_tickets`

Pattern: counting open tickets at cutoff using a snapshot status column (`tickets.status = 'open'`).

Why it's wrong: the snapshot reflects *now*. A ticket open at `cutoff_date` but resolved next week now shows `status = 'closed'` — you undercount opens. Worse, a ticket that closed before cutoff and was reopened later now shows `open` — you overcount.

Fix: use the timestamps:

```python
open_at_cutoff = tickets[
    (tickets.created_ts <= cutoff_date)
    & (tickets.resolved_ts.isna() | (tickets.resolved_ts > cutoff_date))
]
```

---

## B. Late-settling event fields

These columns are populated *after* the event timestamp. Filtering by `event_ts <= cutoff_date` is not enough — the column's value at the time of cutoff was different from its value now.

### Trap 6: `orders.is_refunded` flips after the fact

Pattern: counting refunds via `orders[orders.is_refunded].groupby('customer_id').size()`.

Why it's wrong: refunds often settle days or weeks after `order_ts`. An order placed at `order_ts <= cutoff_date` may have had `is_refunded = False` at cutoff but `is_refunded = True` now. Using the current value over-counts refunds in the training set and inflates the apparent predictive power of refund-rate features.

Fix: apply a settlement buffer. Only treat an order as "settled" if `order_ts <= cutoff_date - settlement_buffer_days` (e.g., 7 days). Better: if a refund event log exists, use `refund_ts <= cutoff_date` to decide refund status directly.

### Trap 7: `orders.delivery_status` (and `is_on_time`, `delivery_time`) settle late

Pattern: same idea — final delivery status is sometimes written hours after the order, especially for failed/disputed deliveries.

Why it's wrong: an order with `order_ts` minutes before `cutoff_date` may have an undetermined `delivery_status` at cutoff but a final one now. Using the current value leaks future information.

Fix: apply a settlement buffer of at least a few hours (food delivery's natural settlement window is short — usually <24h). Confirm the actual buffer with the data team.

### Trap 8: `emails.open_status`, `click_status`, `push_notifications.open_status` settle late

Pattern: aggregating opens and clicks over a pre-cutoff window.

Why it's wrong: opens and clicks arrive asynchronously. An email sent at `email_ts <= cutoff_date` may have been opened *after* `cutoff_date` — but if you read the table now, the open flag is True, and you treat the open as pre-cutoff information.

Fix: apply a settlement buffer to the *send* timestamp (e.g., `email_ts <= cutoff_date - 48h`) so that all opens/clicks the model "sees" had time to actually arrive before cutoff. The Step 6 settlement-buffer YAML in `schema.md` documents the recommended defaults.

### Trap 9: `orders.support_ticket_id` linkage backfilled

Pattern: using whether an order has a linked ticket as a feature (`order_had_ticket = orders.support_ticket_id.notna()`).

Why it's wrong: the linkage is populated when a ticket is created, which can happen long after the order. An order placed before `cutoff_date` whose ticket was filed after cutoff will show as "had ticket" today, but it didn't have one at cutoff.

Fix: derive the linkage from the tickets side, joining `tickets` to `orders` only when `ticket.created_ts <= cutoff_date`. Don't trust the FK on orders blindly.

---

## C. ML / scoring backfills

### Trap 10: NLP backfill on `support_tickets.sentiment_score`

Pattern: NLP team reran their sentiment model last month with a better version; `sentiment_score` now reflects the v2 model for *all* historical tickets.

Why it's wrong: at the historical `cutoff_date`, the production model only had access to whatever scoring existed at that time (v1, or no score at all). Training with v2 scores introduces information the deployed scorer wouldn't have had.

Fix: ask the NLP / data team whether the column is append-only or backfilled. If backfilled, treat it as a "current snapshot" (Trap 1-style) and either drop it or use a versioned/temporal table.

The same logic applies to any other ML-produced column on any table — recommendation scores, propensity scores, fraud scores, embeddings. Audit each one.

---

## D. Construction-time bugs

### Trap 11: Aggregated-then-filtered (inverse-order)

Pattern:

```python
# WRONG
order_counts = orders.groupby("customer_id").size()
features = features.merge(order_counts, on="customer_id")
features = features[features.cutoff_date >= some_date]   # filter rows, but features were already polluted
```

Why it's wrong: the groupby ran over the full history including orders after `cutoff_date`.

Fix: filter source events by `order_ts <= cutoff_date` *before* the groupby. Use the helper `scripts/inactivity_features.py:compute_rfm_window`, which takes `cutoff_date` as an argument and does the filter internally.

### Trap 12: Multi-cutoff target encoding

Pattern: using a single global `target_encode(restaurant_id, y)` table for all training rows, where rows have different cutoff dates.

Why it's wrong: a row with `cutoff = Jan 1` gets a `restaurant_id` encoding computed using labels from rows with `cutoff = July 1`. The July labels are computed from events *after* January, leaking the future into the past via the encoding column.

Fix: time-aware target encoding. For each cutoff `T`, compute the encoding using only labels from cutoffs `< T`. See SKILL.md Step 4 and `target_encode_time_aware` in `scripts/inactivity_features.py`.

### Trap 13: Joining a future-state `restaurants` dimension

Pattern: a straightforward `orders.merge(restaurants, on='restaurant_id')` to enrich orders.

Why it's wrong: any dynamic columns on `restaurants` (`avg_rating`, `is_brg`, possibly `cuisine` if relabeled, `opening_*_time` if the restaurant changed hours) reflect *now*. Joining brings their current values into pre-cutoff features (Traps 3 and 4 in a different form).

Fix: only merge static columns (`restaurant_name`, `city` if stable) directly. For dynamic columns, use a historical/SCD version or drop them.

### Trap 14: In-flight orders at cutoff

Pattern: including all orders with `order_ts <= cutoff_date` regardless of fulfillment state.

Why it's wrong: an order placed 10 minutes before `cutoff_date` is in flight — its `delivery_status`, `is_on_time`, `delivery_time`, and `is_refunded` are not yet determined. The current values were filled in *after* cutoff and represent the future from cutoff's perspective.

Fix: define "settled order at cutoff" using a buffer (e.g., `order_ts <= cutoff_date - 24h` for delivery-status features, `cutoff_date - 7d` for refund features). For features that don't depend on settlement (raw counts, order value, voucher use), the buffer doesn't matter — but for status / outcome features it does.

### Trap 15: Status-of-cancellation features

Pattern: using `orders.status == 'cancelled'`, `delivery_status == 'undelivered'`, or related "this order failed" features as covariates without time discipline.

Why it's wrong: not leakage if the status is settled and pre-cutoff. But two failure modes:
1. The cancellation event happened *after* `cutoff_date` (the status field is mutable post-event).
2. The feature you build (e.g., "ever had a cancelled order") includes cancellations that happened after cutoff.

Fix: confirm with the data team that `status` is final by `order_ts + settlement_buffer`. Build cancellation features only over orders with `order_ts <= cutoff_date - buffer`. Never use cancellation-driven features that summarize a customer's full history without bounding by cutoff.

---

## E. Training-set design issues

### Trap 16: Survivorship in the training set

Pattern: training set built by sampling "all currently active customers" + "all customers who went inactive in the last year."

Why it's wrong: you've conditioned on surviving until *now*. Customers who would have gone inactive quickly are over-represented in the inactive class only if they happened to do so within your window. Right-censored customers (still active at training time but headed for inactivity) get the wrong label.

Fix: pick a fixed historical cutoff date `T`. Take **all customers active at `T`**. Compute the label from `(T, T + horizon]`. This is the standard "panel snapshot" construction. Build features anchored on `T`.

### Trap 17: Cohort columns as a temporal-trend leak

Pattern: including `signup_year_month` as a raw feature, then training with cutoffs concentrated in one part of the year.

Why it's wrong: the feature is collinear with `cutoff_date`, which is collinear with seasonal inactivity rate (food delivery has strong weekly and monthly patterns — paydays, holidays, weather), which is collinear with the label. The model "learns" a calendar effect that won't generalize once the next quarter's data hits production.

Fix: prefer **cohort-relative** features (`tenure_days_vs_cohort_median`, `orders_30d_vs_cohort_median`) and explicit seasonality features (`month_at_cutoff_sin`, `cos`, day-of-week, holiday flag). Use raw cohort columns only if training cutoffs span a full seasonal cycle.

### Trap 18: Label-window contamination via long-running tickets

Pattern: the inactivity label is "no order in (cutoff, cutoff + 30d]". The customer was *in* the middle of resolving a support ticket at cutoff, and resolution happened post-cutoff.

Why it's wrong: subtle one — the ticket's resolution might have been the thing that caused them to keep using the product. Features built at cutoff capture the open ticket; the resolution (which is the actionable intervention) is in the label window. This isn't strict leakage but it does mean the model can't directly learn "tickets that get resolved well prevent churn" — the resolution outcome isn't a feature.

Fix: this is more of a modeling limitation than a fix. Acknowledge it. If you want the model to learn resolution effects, you need a separate uplift model on resolution interventions (out of scope here).

---

## How to find leaks before production finds them

1. **Validation AUC > 0.95?** That's the smell. Investigate immediately; don't ship.
2. **Single feature > 0.05 mutual information with label?** Investigate that feature.
3. **Train a model holding out the most recent cutoff date.** If validation on the held-out cutoff is much worse than CV within the training period, you have a temporal leak.
4. **Use `assert_no_future_leakage` from `scripts/inactivity_features.py`.** It checks that for each row, no source event used to compute its features has `event_ts > cutoff_date`.
5. **Sanity-check label rate by cutoff.** Big swings across cutoffs = label-period contamination or settlement-buffer issues.
6. **Run the settlement-buffer check explicitly.** For each cutoff in the training set, recompute features using only data with `event_ts <= cutoff_date - buffer` and compare to the lazy version. Any column whose value changes is mutable / late-settling.

## When leakage is OK

For real-time scoring at inference time, "current" snapshots are *fine* — at inference, "now" is the cutoff. The issue is purely with **training-data construction**, where you simulate a past cutoff.

Document this dual-path clearly: features computed with as-of / settled-event logic for training, features computed from "now" snapshots at inference. Add a unit test that the two paths produce identical values for a held-out customer at a synthetic `cutoff_date = now`. If they don't match, you have a bug in one path.
