-- CASCADE also drops the views built on these tables, whether plain or materialized.
DROP TABLE IF EXISTS fact_sales, promo_calendar, fx_rates, dim_product, dim_region CASCADE;

CREATE TABLE dim_region (
    region_id text PRIMARY KEY,
    name      text NOT NULL,
    currency  text NOT NULL
);

CREATE TABLE dim_product (
    sku_id      text PRIMARY KEY,
    segment     text NOT NULL,
    season_type text NOT NULL,
    brand_tier  text NOT NULL,
    rim_size    int  NOT NULL
);

CREATE TABLE fx_rates (
    currency   text             NOT NULL,
    week       date             NOT NULL,
    eur_per_lc double precision NOT NULL,
    PRIMARY KEY (currency, week)
);

-- Raw load table. No primary key on purpose: duplicate loads and NULL costs are data-quality findings.
CREATE TABLE fact_sales (
    week          date             NOT NULL,
    sku_id        text             NOT NULL,
    region_id     text             NOT NULL,
    units         int              NOT NULL,
    list_price_lc double precision NOT NULL,
    discount_pct  double precision NOT NULL,
    net_price_lc  double precision NOT NULL,
    unit_cost_eur double precision,
    promo_flag    boolean          NOT NULL,
    loaded_at     timestamptz      NOT NULL
);
CREATE INDEX fact_sales_key_idx ON fact_sales (week, sku_id, region_id);
CREATE INDEX fact_sales_region_week_idx ON fact_sales (region_id, week);

CREATE TABLE promo_calendar (
    week                 date             NOT NULL,
    sku_id               text             NOT NULL,
    region_id            text             NOT NULL,
    planned_discount_pct double precision NOT NULL,
    PRIMARY KEY (week, sku_id, region_id)
);
