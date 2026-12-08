"""Optional read-only Streamlit dashboard reading stored DuckDB/Parquet tables (Section 7.2)."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    import duckdb
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="HengSeng Sentiment Agent", layout="wide")
    db_path = Path("data/hsp.duckdb")
    if not db_path.exists():
        st.error("Missing data/hsp.duckdb. Run the CLI ingestion & modeling commands first.")
        return

    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        origins = [r[0] for r in conn.execute("SELECT DISTINCT data_origin FROM price_bars").fetchall()]
        if any(o in ("mock", "synthetic") for o in origins):
            st.error("NON-REAL / MOCK DATA BANNER: Synthetic or mock rows present in store.")

        st.title("HengSeng Sentiment Price-Prediction Dashboard (HKEX & KRX)")
        exchange = st.sidebar.selectbox("Exchange", ["ALL", "HKEX", "KRX"])
        where = "" if exchange == "ALL" else f"WHERE l.exchange = '{exchange}'"

        summary_df = conn.execute(
            f"""
            SELECT l.exchange, l.ticker, l.session_date, l.last_close, l.trend_regime,
                   l.nearest_support, l.nearest_resistance, p.stance,
                   pr.pred_price, pr.pred_logret, pr.lo_80, pr.hi_80, pr.p_up, pr.status
            FROM levels l
            LEFT JOIN position_signals p ON l.ticker = p.ticker AND l.session_date = p.session_date
            LEFT JOIN predictions pr ON l.ticker = pr.ticker
            {where}
            ORDER BY l.exchange, l.ticker
            """
        ).df()
        st.subheader("Ticker Snapshot, Support/Resistance & n+1 Conformal Forecasts")
        st.dataframe(summary_df, use_container_width=True)

        try:
            rc_df = conn.execute("SELECT * FROM realized_checks ORDER BY target_session DESC, exchange, ticker").df()
        except Exception:
            rc_df = pd.DataFrame()
        if not rc_df.empty:
            st.subheader("n+1 Live Verification (Finalized Close Audit)")
            if exchange != "ALL":
                rc_df = rc_df[rc_df["exchange"] == exchange]
            st.dataframe(rc_df, use_container_width=True)

        sb_df = conn.execute("SELECT * FROM sentiment_buckets ORDER BY session_date DESC, ticker").df()
        st.subheader("Bayesian-Shrunk Sentiment Buckets (Retail vs Institutional/News)")
        if not sb_df.empty:
            if exchange != "ALL":
                sb_df = sb_df[sb_df["exchange"] == exchange]
            st.dataframe(sb_df, use_container_width=True)
        else:
            st.info("Run `hsp score-sentiment` to populate sentiment buckets.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
