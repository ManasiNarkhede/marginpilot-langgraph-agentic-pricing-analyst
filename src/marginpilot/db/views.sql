-- Latest load per (week, sku, region). Rows without a unit cost are held back until fixed.
CREATE VIEW v_sales_clean AS
SELECT DISTINCT ON (week, sku_id, region_id)
       week, sku_id, region_id, units, list_price_lc, discount_pct, net_price_lc, unit_cost_eur, promo_flag
FROM fact_sales
WHERE unit_cost_eur IS NOT NULL
ORDER BY week, sku_id, region_id, loaded_at DESC;

-- Sales in EUR. Uses the latest FX rate at or before the week, so stale rates are carried forward.
-- Materialized because the per-row FX lookup is too slow for the read-only role's 5 s query limit;
-- the loader rebuilds it whenever the data changes.
CREATE MATERIALIZED VIEW v_sales_eur AS
SELECT s.week, s.sku_id, s.region_id, p.segment, p.season_type, p.brand_tier,
       s.units, s.list_price_lc, s.discount_pct, s.net_price_lc, fx.eur_per_lc, s.unit_cost_eur, s.promo_flag,
       s.units * s.net_price_lc * fx.eur_per_lc                     AS net_revenue_eur,
       s.units * (s.net_price_lc * fx.eur_per_lc - s.unit_cost_eur) AS margin_eur
FROM v_sales_clean s
JOIN dim_product p USING (sku_id)
JOIN dim_region r USING (region_id)
CROSS JOIN LATERAL (
    SELECT f.eur_per_lc
    FROM fx_rates f
    WHERE f.currency = r.currency AND f.week <= s.week
    ORDER BY f.week DESC
    LIMIT 1
) fx;
CREATE UNIQUE INDEX v_sales_eur_key_idx ON v_sales_eur (week, sku_id, region_id);
CREATE INDEX v_sales_eur_region_segment_week_idx ON v_sales_eur (region_id, segment, week);

-- Viewer-safe aggregate: no unit cost or margin.
CREATE MATERIALIZED VIEW v_sales_summary AS
SELECT week, region_id, segment, brand_tier,
       SUM(units) AS units,
       SUM(net_revenue_eur) AS net_revenue_eur
FROM v_sales_eur
GROUP BY week, region_id, segment, brand_tier;
CREATE INDEX v_sales_summary_region_week_idx ON v_sales_summary (region_id, week);

ANALYZE v_sales_eur, v_sales_summary;
