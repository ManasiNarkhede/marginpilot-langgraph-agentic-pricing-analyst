-- Read-only role used by the agent's SQL tool. Password is set by the loader from READER_DATABASE_URL.
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'mp_reader') THEN
        CREATE ROLE mp_reader LOGIN;
    END IF;
END $$;

GRANT USAGE ON SCHEMA public TO mp_reader;
GRANT SELECT ON dim_region, dim_product, fx_rates, fact_sales, promo_calendar,
                v_sales_clean, v_sales_eur, v_sales_summary TO mp_reader;
ALTER ROLE mp_reader SET default_transaction_read_only = on;
ALTER ROLE mp_reader SET statement_timeout = '5s';
