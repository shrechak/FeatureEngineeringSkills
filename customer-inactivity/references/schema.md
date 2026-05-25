# Customer Inactivity — Canonical Schema

This is the assumed schema the SKILL.md feature recipes target — a food-delivery / ordering platform. If the user's actual schema differs, build a mapping table first (their column → canonical column) and confirm before writing features.

## Table 1 — `customers`

One row per customer. Identity and immutable / slowly-changing demographics.

| Column | Type | Notes |
|---|---|---|
| `customer_id` | string / int | Primary key. Must be stable across systems. |
| `signup_ts` | timestamp (UTC) | First-touch / account creation timestamp. Used for start of lifetime. |
| `acquisition_channel` | string | "paid_search", "organic", "referral", "partner_app", etc. Treat as categorical. |
| `cohort` | string | Optional bucketing (e.g., "2024-Q1-NYC"). Use for cohort-relative features. |
| `address` | string / struct | Street / city / postcode. **Mutable** — see leakage note below. |
| `demographics` | struct / multiple cols | Age band, gender, household size, etc. Source-dependent. Treat each sub-field per its own type. |

**Don't use**: any column that gets updated in place by triggers (`last_seen_at`, `lifetime_orders`, `segment`, `is_active`). Reconstruct those at `cutoff_date` from the event logs. **`address` is mutable** if customers can update it — if no address-history table exists, document the staleness risk and either drop address-derived features or treat them as approximate.

## Table 2 — `orders`

One row per order placed by a customer.

| Column | Type | Notes |
|---|---|---|
| `order_id` | string / int | Primary key. |
| `customer_id` | string / int | Foreign key. |
| `order_ts` | timestamp | When the order was placed. |
| `order_value` | float | Order total, after discounts. Currency assumed consistent — confirm with user. |
| `restaurant_id` | string / int | Foreign key to `restaurants`. |
| `status` | string | "placed", "confirmed", "delivered", "cancelled", "failed", etc. |
| `voucher_used` | bool | Whether a voucher was applied. |
| `promotion_code` | string / NULL | Specific promo code if any. NULL = no promo. |
| `cuisine` | string | Cuisine of the order (denormalized from restaurant). Mid-cardinality categorical. |
| `support_ticket_id` | string / NULL | Linked ticket if the order generated one. |
| `rating` | float / NULL | Customer's rating of this order. NULL = not rated (true unknown — see Step 5). |
| `delivery_status` | string | "on_time", "late", "very_late", "undelivered", etc. |
| `delivery_time` | int / float | Actual delivery duration (minutes). |
| `is_refunded` | bool | **Late-settling**: refunds may flip from False to True days after `order_ts`. See settlement-buffer rule in SKILL.md Step 6. |
| `customer_address` | string / struct | Delivery address for **this specific order**. Immutable after the order is placed — safe to use for historical features. Prefer this over the mutable `customers.address` for any location/distance/mobility feature. |

Note: `on_time_rate` and related features derive from `delivery_status == 'on_time'`; there is no separate boolean `is_on_time` column.

Expected scale: millions to billions of rows. Always filter by `order_ts <= cutoff_date` *before* groupby. Apply the settlement-buffer cutoff to `is_refunded` and final `delivery_status`.

## Table 3 — `sessions`

One row per app/web session (a unit of browsing activity, may or may not result in an order).

| Column | Type | Notes |
|---|---|---|
| `session_id` | string / int | Primary key. |
| `customer_id` | string / int | Foreign key. |
| `session_ts` | timestamp | Session start. |
| `session_duration` | float | Seconds or minutes — confirm units with the user. |
| `session_type` | string | "browse", "search", "checkout_abandoned", "ordered", etc. |
| `status` | string | Final session status. |
| `marketing_channel` | string / NULL | Attributed marketing channel (e.g., "push_link", "email_link", "direct", "organic_search"). |

Sessions enable session-to-order conversion features and channel-attribution features. Always filter by `session_ts <= cutoff_date`.

## Table 4 — `restaurants`

One row per restaurant. **Several columns are mutable** — see leakage notes.

| Column | Type | Notes |
|---|---|---|
| `restaurant_id` | string / int | Primary key. High cardinality (10k+ for large platforms). |
| `restaurant_name` | string | Display name. |
| `cuisine` | string | Primary cuisine. |
| `avg_rating` | float | **Mutable / continuously updated.** Using "current" `avg_rating` at a historical cutoff leaks future reviews. Either snapshot it at `cutoff_date` from a ratings event log or drop the feature. |
| `is_brg` | bool | "Best-regarded" or similar quality flag. **Mutable** — refreshed periodically. Same caveat as `avg_rating`. |
| `city` | string | Mid-cardinality categorical. |
| `opening_start_time` | time | Daily opening time. Static-ish. |
| `opening_end_time` | time | Daily closing time. Static-ish. |
| `restaurant_address` | string / struct | Restaurant's physical address. Static. Combine with `orders.customer_address` to approximate delivery distance — but only with a *static* geocoder; do not call a live distance service that may reflect current network state. |

Used primarily as a dimension to enrich orders. Treat as join-only — do not aggregate over `restaurants` directly.

## Table 5 — `support_tickets`

One row per support ticket.

| Column | Type | Notes |
|---|---|---|
| `ticket_id` | string / int | Primary key. |
| `customer_id` | string / int | Foreign key. |
| `created_ts` | timestamp | When the ticket was opened. |
| `resolved_ts` | timestamp / NULL | NULL = still open. |
| `issue_type` | string | "delivery", "payment", "app_bug", "account_access", "missing_item", etc. Mid-cardinality categorical. |
| `severity` | string | "low" / "medium" / "high" / "critical". |
| `sentiment_score` | float / NULL | -1.0 to 1.0, if scored by an NLP service. NULL = not scored (true unknown — see Step 5). |

For "open at cutoff" features: a ticket is open at cutoff if `created_ts <= cutoff_date AND (resolved_ts IS NULL OR resolved_ts > cutoff_date)`. Do not use a snapshot `status = 'open'` column — it reflects *now*.

**`sentiment_score` backfill warning**: if the NLP team has rescored historical tickets with a newer model, the column reflects current scoring, not what production saw at `cutoff_date`. Treat it as a "current snapshot" column unless you've confirmed the column is append-only.

## Table 6 — `emails`

One row per marketing / transactional email sent to a customer.

| Column | Type | Notes |
|---|---|---|
| `customer_id` | string / int | Foreign key. |
| `email_ts` | timestamp | When the email was sent. |
| `email_type` | string | "promo", "reactivation", "transactional", "newsletter", etc. Low-to-mid cardinality. |
| `subject_line` | string | Free text. Useful only if the user wants subject-line NLP features (out of scope here). |
| `open_status` | bool / string | Whether the email was opened. **Late-settling**: opens often arrive hours-to-days after send. Apply a settlement buffer. |
| `click_status` | bool / string | Whether any link was clicked. Same late-settling caveat. |

`open_status` and `click_status` may be updated post-send for some period. Confirm the settlement window with the user before treating these as final.

## Table 7 — `push_notifications`

One row per push notification sent.

| Column | Type | Notes |
|---|---|---|
| `customer_id` | string / int | Foreign key. |
| `push_ts` | timestamp | When the push was sent. |
| `push_type` | string | "reactivation", "promo", "order_update", etc. |
| `content_summary` | string | Short description of payload. |
| `open_status` | bool / string | Whether the push was tapped / opened. Same late-settling caveat as email. |

## Schema mapping template

When working with a real schema, fill this in and confirm with the user before building features:

```yaml
mapping:
  customers:
    customer_id: <their column>
    signup_ts: <their column>
    acquisition_channel: <their column or null>
    address: <their column or null>
    # ...
  orders:
    order_id: <their column>
    customer_id: <their column>
    order_ts: <their column>
    order_value: <their column>
    restaurant_id: <their column>
    is_refunded: <their column or null>
    # ...
  sessions:
    session_id: <their column>
    customer_id: <their column>
    session_ts: <their column>
    marketing_channel: <their column or null>
    # ...
  restaurants:
    restaurant_id: <their column>
    avg_rating: <their column or null>   # flag mutability
    # ...
  support_tickets:
    ticket_id: <their column>
    sentiment_score: <their column or null>
    # ...
  emails:
    email_ts: <their column>
    open_status: <their column or null>
    # ...
  push_notifications:
    push_ts: <their column>
    open_status: <their column or null>
    # ...

# Document differences from canonical:
notes:
  - "Their `orders` table has no `is_on_time` column — derive from `delivery_status == 'on_time'`."
  - "They have no `push_notifications` table — skip the push-related features in family 3i."
  - "Their `restaurants.avg_rating` is recomputed nightly with no history — drop restaurant-quality features (3j) or accept the staleness."
  - "Their `support_tickets.sentiment_score` was backfilled with NLP v2 last quarter — treat as 'current snapshot', not append-only."

# Settlement buffers (Step 6 validation):
settlement_buffers:
  orders_is_refunded_days: 7   # confirm with user
  orders_delivery_status_hours: 24
  emails_open_status_hours: 48
  push_open_status_hours: 24
```

If a table is missing, **document it and skip the dependent feature family** rather than fabricating values. The feature families that depend on each table:

| Missing table | Skip these families |
|---|---|
| `orders` | Almost everything (3a partial, 3b, 3c, 3e, 3g) — orders are the spine of inactivity prediction. Stop and escalate. |
| `sessions` | 3b session windows, 3c session trends, 3d session-conversion features |
| `restaurants` | 3d restaurant/cuisine diversity, 3j restaurant context |
| `support_tickets` | 3f entirely |
| `emails` | 3i email features (push features still possible) |
| `push_notifications` | 3i push features (email features still possible) |
