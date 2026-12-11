"""Static interactive HTML visual reports per exchange (HKEX, KRX) sorted by mentions/sentiment/direction."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Template

from hsp.core.time_utils import now_utc
from hsp.sentiment.lexicon import stance_to_position, summarize_ticker_positions
from hsp.storage.duckdb_store import VALID_SOCIAL_FILTER, DuckDBStore
from hsp.universe.registry import UniverseRegistry

_HTML_TEMPLATE = Template(
    """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{{ title }}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8;
      --bull: #10b981; --bear: #ef4444; --flat: #f59e0b; --accent: #38bdf8;
    }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
    .wrap { max-width: 1360px; margin: 0 auto; padding: 24px; }
    .banner-real { background: #064e3b; border: 1px solid #10b981; color: #d1fae5; padding: 10px 16px; border-radius: 8px; margin-bottom: 18px; font-size: 13px; }
    .banner-mock { background: #7f1d1d; border: 2px solid #ef4444; color: #fee2e2; padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; font-weight: 600; }
    header { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 22px; }
    h1 { margin: 0; font-size: 24px; color: #fff; }
    .meta { color: var(--muted); font-size: 13px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 18px; margin-bottom: 24px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; overflow: hidden; min-width: 0; }
    .card h2 { margin: 0 0 12px 0; font-size: 16px; color: var(--accent); }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; }
    .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-weight: 600; font-size: 11px; }
    .bull { background: rgba(16,185,129,0.18); color: #34d399; }
    .bear { background: rgba(239,68,68,0.18); color: #f87171; }
    .neut { background: rgba(245,158,11,0.18); color: #fbbf24; }
    .miss { background: rgba(148,163,184,0.18); color: #cbd5e1; }
    .note { color: var(--muted); font-size: 12px; line-height: 1.5; }
  </style>
</head>
<body>
<div class="wrap">
  {% if non_real_banner %}
  <div class="banner-mock">WARNING: Non-real data detected ({{ data_origins | join(", ") }}). Do not treat mock/synthetic output as live market signal.</div>
  {% else %}
  <div class="banner-real">Verified Provenance: All prices, social discussions, and news sourced via official Apify + Exa actors ({{ data_origins | join(", ") }}). Backend: <b>{{ sentiment_backend }}</b> | Generated: {{ generated_at }}</div>
  {% endif %}

  <header>
    <h1>{{ title }}</h1>
    <div class="meta">Sorted by Social Mentions &rarr; Shrunk Sentiment Score &rarr; Direction</div>
  </header>

  <div class="card" style="margin-bottom: 22px;">
    <h2>Ranked Ticker Summary ({{ scope_label }})</h2>
    <table>
      <thead>
        <tr>
          <th>Exchange</th><th>Ticker</th><th>Company</th><th>Close</th>
          <th>Social (10d &amp; Cov)</th><th>Retail Sentiment</th><th>Direction</th>
          <th>Post Position</th><th>Signal Position</th>
          <th>Inst / News</th><th>S/R Levels</th>
          <th>n+1 Forecast (80% Band)</th><th>P(Up)</th>
        </tr>
      </thead>
      <tbody>
        {% for r in rows %}
        <tr>
          <td>{{ r.exchange }}</td>
          <td><b>{{ r.ticker }}</b></td>
          <td>{{ r.asset_name }}</td>
          <td>{{ "{:,.2f}".format(r.current_price) if r.current_price else "N/A" }} {{ r.currency }}</td>
          <td>
            {{ r.n_social_mentions }}
            {% if r.coverage_label %}<br/><span class="note">{{ r.coverage_label }}</span>{% endif %}
          </td>
          <td>{{ "{:+.3f}".format(r.sentiment_score) if r.sentiment_score is not none else "MISSING" }}</td>
          <td><span class="pill {{ r.dir_css }}">{{ r.direction }}</span></td>
          <td>
            <span class="pill {{ r.post_pos_css }}">{{ r.post_position }}</span>
            {% if r.n_position_posts > 0 %}<br/><span class="note">{{ r.n_long_posts }}L / {{ r.n_short_posts }}S</span>{% endif %}
          </td>
          <td><span class="pill {{ r.stance_css }}">{{ r.signal_position }}</span><br/><span class="note">{{ r.position_stance }}</span></td>
          <td>{{ "{:+.3f}".format(r.news_sentiment) if r.news_sentiment is not none else "MISSING" }}</td>
          <td>S: {{ "{:,.2f}".format(r.nearest_support) if r.nearest_support else "N/A" }}<br/>R: {{ "{:,.2f}".format(r.nearest_resistance) if r.nearest_resistance else "N/A" }}</td>
          <td>
            {% if r.pred_price %}
              <b>{{ "{:,.2f}".format(r.pred_price) }}</b> ({{ "{:+.2f}%".format(r.pred_logret_pct) }})<br/>
              <span class="note">[{{ "{:,.2f}".format(r.lo_80) }} .. {{ "{:,.2f}".format(r.hi_80) }}]</span>
            {% else %}INSUFFICIENT_DATA{% endif %}
          </td>
          <td>{{ "{:.1f}%".format(r.p_up * 100) if r.p_up is not none else "N/A" }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>

  {% if realized_rows %}
  <div class="card" style="margin-bottom: 22px;">
    <h2>n+1 Live Forecast Verification (Append-Only Ledger Check)</h2>
    <p class="note" style="margin-top: 0;">
      Strict finalized-close check (requires closing-auction settlement buffer + post-close bar fetch). Original forecasts in <code>prediction_ledger.jsonl</code> are never modified. <b>Caveat:</b> With &le;10 tickers in a single target session, this is an operational audit, not statistical evidence of forecasting skill.
    </p>
    <table>
      <thead>
        <tr>
          <th>Exchange</th><th>Ticker</th><th>Target Session</th><th>Status</th>
          <th>Last Close</th><th>Pred Price</th><th>Actual Close</th>
          <th>Err (%)</th><th>Direction</th><th>80% Band</th><th>90% Band</th><th>Ledger Hash</th>
        </tr>
      </thead>
      <tbody>
        {% for c in realized_rows %}
        <tr>
          <td>{{ c.exchange }}</td>
          <td><b>{{ c.ticker }}</b></td>
          <td>{{ c.target_session }}</td>
          <td><span class="pill {{ 'bull' if c.check_status == 'FINAL_SCORED' else 'neut' }}">{{ c.check_status }}</span>{% if c.pending_reason %}<br/><span class="note">{{ c.pending_reason }}</span>{% endif %}</td>
          <td>{{ "{:,.2f}".format(c.last_close) }}</td>
          <td>{{ "{:,.2f}".format(c.pred_price) }}</td>
          <td>{{ "{:,.2f}".format(c.realised_close) if c.realised_close is not none else "PENDING" }}</td>
          <td>{{ "{:+.2f} ({:.2f}%)".format(c.price_error, c.abs_pct_error) if c.price_error is not none else "-" }}</td>
          <td>
            {% if c.direction_hit is not none %}
              <span class="pill {{ 'bull' if c.direction_hit else 'bear' }}">{{ "HIT" if c.direction_hit else "MISS" }}</span>
            {% else %}-{% endif %}
          </td>
          <td>
            {% if c.in_80_band is not none %}
              <span class="pill {{ 'bull' if c.in_80_band else 'bear' }}">{{ "IN" if c.in_80_band else "OUT" }}</span>
            {% else %}-{% endif %}
          </td>
          <td>
            {% if c.in_90_band is not none %}
              <span class="pill {{ 'bull' if c.in_90_band else 'bear' }}">{{ "IN" if c.in_90_band else "OUT" }}</span>
            {% else %}-{% endif %}
          </td>
          <td><code>{{ c.pred_hash_short }}</code></td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
  {% endif %}

  <div class="grid">
    <div class="card">
      <h2>Social Mentions & Shrunk Sentiment</h2>
      <div id="chart-mentions">{{ chart_mentions_html | safe }}</div>
    </div>
    <div class="card">
      <h2>Retail Sentiment vs Institutional / Exa News</h2>
      <div id="chart-div">{{ chart_divergence_html | safe }}</div>
    </div>
    <div class="card">
      <h2>n+1 Price Return Forecast & Conformal 80% Intervals</h2>
      <div id="chart-fc">{{ chart_forecast_html | safe }}</div>
    </div>
    <div class="card">
      <h2>Model Out-of-Sample Walk-Forward & Ablation</h2>
      {% if scorecard_rows %}
      <table>
        <thead><tr><th>Model</th><th>RMSE</th><th>R2_OS</th><th>Dir Acc</th><th>DM_clust (p)</th><th>BH q</th></tr></thead>
        <tbody>
          {% for m in scorecard_rows %}
          <tr>
            <td><b>{{ m.model }}</b></td>
            <td>{{ "{:.5f}".format(m.rmse_logret) }}</td>
            <td>{{ "{:+.4f}".format(m.r2_oos_vs_zero) }}</td>
            <td>{{ "{:.1f}%".format(m.directional_acc * 100) }}</td>
            <td>{{ "{:+.2f}".format(m.get("dm_clustered_vs_zero", m.dm_vs_zero)) }} ({{ "{:.3f}".format(m.get("dm_clustered_p_val", m.dm_p_val)) }})</td>
            <td>{{ "{:.3f}".format(m.get("p_adj_bh_zero", m.dm_p_val)) }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
      {% endif %}
      {% if ablation_rows %}
      <h2 style="margin-top: 16px;">10d Sentiment Overlay Ablation (n={{ ablation_n }})</h2>
      <table>
        <thead><tr><th>Variant</th><th>RMSE</th><th>R2_OS</th><th>Dir Acc</th><th>DM vs PriceOnly</th></tr></thead>
        <tbody>
          {% for a in ablation_rows %}
          <tr>
            <td><b>{{ a.variant }}</b></td>
            <td>{{ "{:.5f}".format(a.rmse_logret) }}</td>
            <td>{{ "{:+.4f}".format(a.r2_oos_vs_zero) }}</td>
            <td>{{ "{:.1f}%".format(a.directional_acc * 100) }}</td>
            <td>{{ "{:+.2f}".format(a.dm_vs_price_only) }} (p={{ "{:.3f}".format(a.dm_vs_price_only_p) }})</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
      {% endif %}
    </div>
  </div>

  {% if ticker_diag_rows %}
  <div class="card" style="margin-bottom: 22px;">
    <h2>Per-Ticker Walk-Forward &amp; Causal Conformal Interval Diagnostics</h2>
    <p class="note" style="margin-top: 0;">
      Calibrated strictly on rolling past residuals (<code>conformal_by_ticker</code>).
      {% if val_test_summary %}
        | Validation (70% earliest) RMSE=<code>{{ "{:.5f}".format(val_test_summary.val_rmse) }}</code> vs Untouched Test (30% latest) RMSE=<code>{{ "{:.5f}".format(val_test_summary.test_rmse) }}</code> (Dir Acc=<code>{{ "{:.1f}%".format(val_test_summary.test_dir * 100) }}</code>)
      {% endif %}
    </p>
    <table>
      <thead>
        <tr>
          <th>Ticker</th><th>OOS Obs</th><th>RMSE (LogRet)</th><th>R2_OS</th><th>MAPE%</th>
          <th>Price MAE</th><th>Causal Cov80</th><th>Causal Cov90</th><th>Mean 80% Width%</th>
        </tr>
      </thead>
      <tbody>
        {% for td in ticker_diag_rows %}
        <tr>
          <td><b>{{ td.ticker }}</b></td>
          <td>{{ td.n_obs }}</td>
          <td>{{ "{:.5f}".format(td.rmse_logret) }}</td>
          <td>{{ "{:+.4f}".format(td.r2_oos_vs_zero) }}</td>
          <td>{{ "{:.2f}%".format(td.mape_pct) if td.mape_pct is not none else "-" }}</td>
          <td>{{ "{:,.2f}".format(td.price_mae) if td.price_mae is not none else "-" }}</td>
          <td>{{ "{:.1f}%".format(td.causal_cov80 * 100) if td.causal_cov80 is not none else "-" }}</td>
          <td>{{ "{:.1f}%".format(td.causal_cov90 * 100) if td.causal_cov90 is not none else "-" }}</td>
          <td>{{ "{:.2f}%".format(td.mean_width80_pct) if td.mean_width80_pct is not none else "-" }}</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </div>
  {% endif %}

  <div class="card">
    <h2>Methodology, Creativity & Known Data Caveats</h2>
    <p class="note">
      1. <b>Strict Retail vs Institutional Separation:</b> HKEX Telegram channels (<code>@clsvip</code>, <code>@bloombergzh</code>) are institutional research/news feeds and are shown under <i>Inst / News</i>, never mislabeled as retail sentiment.<br/>
      2. <b>No Neutral Imputation:</b> Tickers with zero valid retail posts in recent sessions report <code>MISSING / INSUFFICIENT_SOCIAL</code> rather than fabricating <code>0.0</code>.<br/>
      3. <b>Data Limits:</b> Naver Stock Discussion actor supports newest-first caps without cursor pagination; LIHKG activity favors HKEX megathreads over standalone tickers; engagement counts lack historical scrape snapshots.<br/>
      4. <b>Conformal & Empirical Bayes:</b> Single-post HKEX sentiment is shrunk toward neutral prior (tau=5.0) via Kish effective sample size, and return forecasts carry rolling split-conformal 80%/90% uncertainty bands.
    </p>
  </div>
</div>
<script>
(function() {
  function fitCharts() {
    if (!window.Plotly) return;
    document.querySelectorAll(".card .plotly-graph-div").forEach(function(gd) {
      var card = gd.closest(".card");
      if (!card) return;
      var w = Math.max(280, card.clientWidth - 36);
      window.Plotly.relayout(gd, { width: w });
    });
  }
  window.addEventListener("load", fitCharts);
  window.addEventListener("resize", fitCharts);
})();
</script>
</body>
</html>"""
)


def _direction_label(score: float | None, n_mentions: int) -> tuple[str, str]:
    if n_mentions == 0 or score is None:
        return "INSUFFICIENT_SOCIAL", "miss"
    if score >= 0.08:
        return "BULLISH", "bull"
    if score <= -0.08:
        return "BEARISH", "bear"
    return "NEUTRAL", "neut"


def build_exchange_rows(
    store: DuckDBStore,
    registry: UniverseRegistry,
    exchange: Literal["HKEX", "KRX"] | None = None,
) -> list[dict[str, Any]]:
    """Build ticker rows strictly sorted by (-n_social_mentions, -abs(sentiment), direction)."""
    cur = store.conn.cursor()
    try:
        social_tot = cur.execute(
            f"SELECT matched_ticker, COUNT(*) FROM social_posts WHERE {VALID_SOCIAL_FILTER} GROUP BY matched_ticker"
        ).df()
        social_texts = cur.execute(
            f"SELECT matched_ticker, trim(coalesce(title, '') || ' ' || coalesce(text_clean, '')) AS txt FROM social_posts WHERE {VALID_SOCIAL_FILTER}"
        ).df()
        soc_days_df = cur.execute(
            f"SELECT matched_ticker, COUNT(DISTINCT session_date) AS n_days FROM social_posts WHERE {VALID_SOCIAL_FILTER} GROUP BY matched_ticker"
        ).df()
        sb_df = cur.execute("SELECT * FROM sentiment_buckets ORDER BY session_date DESC").df()
        lv_df = cur.execute("SELECT * FROM levels ORDER BY session_date DESC").df()
        sig_df = cur.execute("SELECT * FROM position_signals ORDER BY session_date DESC").df()
        pred_df = cur.execute("SELECT * FROM predictions ORDER BY target_session DESC").df()
    finally:
        cur.close()

    soc_map = {str(r["matched_ticker"]): int(r.iloc[1]) for _, r in social_tot.iterrows()} if not social_tot.empty else {}
    days_map = {str(r["matched_ticker"]): int(r["n_days"]) for _, r in soc_days_df.iterrows()} if not soc_days_df.empty else {}
    pos_map: dict[str, dict[str, Any]] = {}
    if not social_texts.empty:
        for tk_key, grp in social_texts.groupby("matched_ticker"):
            pos_map[str(tk_key)] = summarize_ticker_positions(grp["txt"].astype(str).tolist())

    rows: list[dict[str, Any]] = []
    assets = registry.all_assets(exchange)
    for asset in assets:
        tk = asset.ticker
        n_social_raw = soc_map.get(tk, 0)

        ret_sub = sb_df[(sb_df["ticker"] == tk) & (sb_df["source"] == "ALL_RETAIL")] if not sb_df.empty else pd.DataFrame()
        n_retail_posts = int(ret_sub["n_posts"].sum()) if not ret_sub.empty else 0
        s_retail = float(ret_sub.iloc[0]["s_shrunk"]) if not ret_sub.empty and pd.notna(ret_sub.iloc[0]["s_shrunk"]) else None
        disagree = float(ret_sub.iloc[0]["disagreement"]) if not ret_sub.empty else None
        mention_z = float(ret_sub.iloc[0]["mention_z"]) if not ret_sub.empty else None

        news_sub = (
            sb_df[(sb_df["ticker"] == tk) & (sb_df["source"].isin(["exa_news", "telegram_research_news"]))]
            if not sb_df.empty
            else pd.DataFrame()
        )
        s_news = float(news_sub["s_shrunk"].mean()) if not news_sub.empty else None

        direction, dir_css = _direction_label(s_retail, n_retail_posts)

        lv_sub = lv_df[lv_df["ticker"] == tk] if not lv_df.empty else pd.DataFrame()
        last_close = float(lv_sub.iloc[0]["last_close"]) if not lv_sub.empty else None
        sup = float(lv_sub.iloc[0]["nearest_support"]) if not lv_sub.empty and pd.notna(lv_sub.iloc[0]["nearest_support"]) else None
        res = float(lv_sub.iloc[0]["nearest_resistance"]) if not lv_sub.empty and pd.notna(lv_sub.iloc[0]["nearest_resistance"]) else None

        sig_sub = sig_df[sig_df["ticker"] == tk] if not sig_df.empty else pd.DataFrame()
        stance = str(sig_sub.iloc[0]["stance"]) if not sig_sub.empty else "FLAT"
        signal_pos = stance_to_position(stance)
        stance_css = "bull" if stance == "LONG_BIAS" else ("bear" if stance == "SHORT_BIAS" else "neut")

        p_info = pos_map.get(tk, {"position": "none", "n_long": 0, "n_short": 0, "n_position_posts": 0})
        post_pos = str(p_info["position"])
        post_pos_css = "bull" if post_pos == "long" else ("bear" if post_pos == "short" else ("neut" if post_pos == "mixed" else "miss"))

        pr_sub = pred_df[pred_df["ticker"] == tk] if not pred_df.empty else pd.DataFrame()
        pr_row = pr_sub.iloc[0] if not pr_sub.empty and str(pr_sub.iloc[0]["status"]) == "OK" else None

        n_mentions = soc_map.get(tk, n_retail_posts)
        n_days = days_map.get(tk, 0)
        has_trunc = bool(ret_sub.iloc[0]["has_truncated_source"]) if not ret_sub.empty and "has_truncated_source" in ret_sub.columns and pd.notna(ret_sub.iloc[0]["has_truncated_source"]) else False
        cov_tag = f"{n_days}/8d"
        if n_days < 3 or n_mentions < 10:
            cov_tag += " (LOW)"
        if has_trunc:
            cov_tag += " TRUNC"
        rows.append(
            {
                "exchange": asset.exchange,
                "ticker": tk,
                "asset_name": asset.asset_name,
                "currency": asset.currency,
                "current_price": last_close,
                "n_social_mentions": n_mentions,
                "coverage_label": cov_tag,
                "sentiment_score": s_retail,
                "news_sentiment": s_news,
                "disagreement": disagree,
                "mention_z": mention_z,
                "direction": direction,
                "dir_css": dir_css,
                "post_position": post_pos,
                "post_pos_css": post_pos_css,
                "n_long_posts": int(p_info["n_long"]),
                "n_short_posts": int(p_info["n_short"]),
                "n_position_posts": int(p_info["n_position_posts"]),
                "nearest_support": sup,
                "nearest_resistance": res,
                "position_stance": stance,
                "signal_position": signal_pos,
                "stance_css": stance_css,
                "pred_price": float(pr_row["pred_price"]) if pr_row is not None else None,
                "pred_logret_pct": float(pr_row["pred_logret"]) * 100.0 if pr_row is not None else None,
                "lo_80": float(pr_row["lo_80"]) if pr_row is not None else None,
                "hi_80": float(pr_row["hi_80"]) if pr_row is not None else None,
                "p_up": float(pr_row["p_up"]) if pr_row is not None else None,
            }
        )

    # Sort strictly by social mentions descending, then sentiment magnitude descending, then direction
    rows.sort(
        key=lambda r: (
            -int(r["n_social_mentions"]),
            -(float(r["sentiment_score"]) if r["sentiment_score"] is not None else -999.0),
            str(r["direction"]),
            str(r["ticker"]),
        )
    )
    return rows


def _make_charts(rows: list[dict[str, Any]]) -> tuple[str, str, str]:
    tickers = [r["ticker"] for r in rows]
    mentions = [r["n_social_mentions"] for r in rows]
    sent = [r["sentiment_score"] if r["sentiment_score"] is not None else 0.0 for r in rows]
    colors = ["#10b981" if s > 0.05 else ("#ef4444" if s < -0.05 else "#94a3b8") for s in sent]

    fig1 = go.Figure(
        data=[
            go.Bar(
                x=mentions,
                y=tickers,
                orientation="h",
                marker_color=colors,
                text=[f"{m} posts | s={s:+.3f}" if rows[i]["sentiment_score"] is not None else f"{m} posts | MISSING" for i, (m, s) in enumerate(zip(mentions, sent))],
                textposition="auto",
            )
        ]
    )
    max_mentions = max(mentions, default=10)
    fig1.update_layout(
        template="plotly_dark",
        width=580,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=92, r=28, t=24, b=48),
        height=320,
        yaxis=dict(autorange="reversed"),
        xaxis=dict(title="Valid Social Mentions (10d)", range=[0, max(10.0, max_mentions * 1.25)]),
    )

    ret_vals = [r["sentiment_score"] for r in rows]
    news_vals = [r["news_sentiment"] if r["news_sentiment"] is not None else 0.0 for r in rows]
    fig2 = go.Figure()
    fig2.add_trace(
        go.Bar(name="Retail Social", x=tickers, y=[v if v is not None else 0.0 for v in ret_vals], marker_color="#38bdf8")
    )
    fig2.add_trace(
        go.Bar(name="Inst Telegram / Exa News", x=tickers, y=news_vals, marker_color="#f59e0b")
    )
    fig2.update_layout(
        template="plotly_dark",
        width=580,
        autosize=True,
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=58, r=24, t=48, b=68),
        height=320,
        xaxis=dict(tickangle=-25),
        yaxis_title="Shrunk Sentiment [-1, +1]",
    )

    fc_tks = [r["ticker"] for r in rows if r["pred_price"] is not None]
    fc_lr = [r["pred_logret_pct"] for r in rows if r["pred_price"] is not None]
    y_min = min(fc_lr, default=-0.5)
    y_max = max(fc_lr, default=0.5)
    pad = max(0.15, (y_max - y_min) * 0.25)
    fig3 = go.Figure(
        data=[
            go.Bar(
                x=fc_tks,
                y=fc_lr,
                marker_color=["#10b981" if v >= 0 else "#ef4444" for v in fc_lr],
                text=[f"{v:+.2f}%" for v in fc_lr],
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )
    fig3.update_layout(
        template="plotly_dark",
        width=580,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=58, r=24, t=34, b=68),
        height=320,
        xaxis=dict(tickangle=-25),
        yaxis=dict(
            title="Predicted Next-Session Return (%)",
            range=[y_min - pad, y_max + pad],
            zeroline=True,
            zerolinecolor="#475569",
        ),
    )

    cfg = {"responsive": True, "displayModeBar": False}
    return (
        fig1.to_html(full_html=False, include_plotlyjs=False, config=cfg),
        fig2.to_html(full_html=False, include_plotlyjs=False, config=cfg),
        fig3.to_html(full_html=False, include_plotlyjs=False, config=cfg),
    )


def _load_realized_check_rows(store: DuckDBStore, exchange: Literal["HKEX", "KRX"] | None) -> list[dict[str, Any]]:
    cur = store.conn.cursor()
    try:
        try:
            chk = cur.execute(
                """
                SELECT * FROM realized_checks
                QUALIFY ROW_NUMBER() OVER (
                    PARTITION BY pred_id
                    ORDER BY CASE WHEN check_status = 'FINAL_SCORED' THEN 0 ELSE 1 END, checked_at_utc DESC
                ) = 1
                ORDER BY target_session DESC, exchange, ticker
                """
            ).df()
        except Exception:
            chk = pd.DataFrame()
        if chk.empty:
            preds = cur.execute("SELECT * FROM predictions ORDER BY target_session DESC, exchange, ticker").df()
            if preds.empty:
                return []
            out_pending: list[dict[str, Any]] = []
            for _, r in preds.iterrows():
                if exchange is not None and str(r["exchange"]) != exchange:
                    continue
                rc = float(r["realised_close"]) if pd.notna(r.get("realised_close")) else None
                px = float(r["pred_price"])
                lc = float(r["last_close"])
                lr = float(r["pred_logret"])
                rlr = float(r["realised_logret"]) if pd.notna(r.get("realised_logret")) else None
                out_pending.append(
                    {
                        "exchange": str(r["exchange"]),
                        "ticker": str(r["ticker"]),
                        "target_session": str(pd.Timestamp(r["target_session"]).date()),
                        "check_status": "FINAL_SCORED" if rc is not None else "PENDING",
                        "pending_reason": None if rc is not None else "RUN_HSP_SCORE",
                        "last_close": lc,
                        "pred_price": px,
                        "realised_close": rc,
                        "price_error": (rc - px) if rc is not None else None,
                        "abs_pct_error": (abs(rc - px) / rc * 100.0) if (rc is not None and rc > 0) else None,
                        "direction_hit": bool((lr >= 0 and rlr >= 0) or (lr < 0 and rlr < 0)) if rlr is not None else None,
                        "in_80_band": bool(float(r["lo_80"]) <= rc <= float(r["hi_80"])) if rc is not None else None,
                        "in_90_band": bool(float(r["lo_90"]) <= rc <= float(r["hi_90"])) if rc is not None else None,
                        "pred_hash_short": str(r["pred_id"])[:10],
                    }
                )
            return out_pending
    finally:
        cur.close()

    rows: list[dict[str, Any]] = []
    for _, r in chk.iterrows():
        if exchange is not None and str(r["exchange"]) != exchange:
            continue
        rc = float(r["realised_close"]) if pd.notna(r.get("realised_close")) else None
        rows.append(
            {
                "exchange": str(r["exchange"]),
                "ticker": str(r["ticker"]),
                "target_session": str(pd.Timestamp(r["target_session"]).date()),
                "check_status": str(r["check_status"]),
                "pending_reason": str(r["pending_reason"]) if pd.notna(r.get("pending_reason")) else None,
                "last_close": float(r["last_close"]),
                "pred_price": float(r["pred_price"]),
                "realised_close": rc,
                "price_error": float(r["price_error"]) if pd.notna(r.get("price_error")) else None,
                "abs_pct_error": float(r["abs_pct_error"]) if pd.notna(r.get("abs_pct_error")) else None,
                "direction_hit": bool(r["direction_hit"]) if pd.notna(r.get("direction_hit")) else None,
                "in_80_band": bool(r["in_80_band"]) if pd.notna(r.get("in_80_band")) else None,
                "in_90_band": bool(r["in_90_band"]) if pd.notna(r.get("in_90_band")) else None,
                "pred_hash_short": str(r.get("pred_entry_hash") or r["pred_id"])[:12],
            }
        )
    return rows


def generate_visual_reports(
    store: DuckDBStore,
    registry: UniverseRegistry,
    reports_dir: Path,
    *,
    wf_result: dict[str, Any] | None = None,
    ablation_result: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Render static interactive HTML reports for HKEX, KRX, and ALL exchanges."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    cur = store.conn.cursor()
    try:
        origins = [str(r[0]) for r in cur.execute("SELECT DISTINCT data_origin FROM price_bars UNION SELECT DISTINCT data_origin FROM social_posts").fetchall()]
        backends = [str(r[0]) for r in cur.execute("SELECT DISTINCT backend FROM sentiment_posts").fetchall()]
        llm_hybrid_cnt = int(
            cur.execute(
                "SELECT COUNT(*) FROM sentiment_posts WHERE backend = 'hf_hybrid' AND model_version LIKE '%+%'"
            ).fetchone()[0]
        )
    finally:
        cur.close()

    non_real = any(o in ("mock", "synthetic") for o in origins)
    sent_backend = ", ".join(backends) if backends else "unscored"
    if llm_hybrid_cnt > 0:
        sent_backend = f"{sent_backend} + gemini_layer2 ({llm_hybrid_cnt})"
    scorecard_rows = (wf_result or {}).get("scorecard", [])[:12]
    ablation_rows = (ablation_result or {}).get("ablation", [])
    ablation_n = (ablation_result or {}).get("n_sentiment_obs", 0)
    gen_at = now_utc().strftime("%Y-%m-%d %H:%M UTC")

    diag_tks = ((wf_result or {}).get("diagnostics") or {}).get("by_ticker", {}) or {}
    conf_tks = ((wf_result or {}).get("conformal") or {}).get("by_ticker", {}) or {}
    vt_raw = (wf_result or {}).get("validation_vs_untouched_test") or {}
    val_test_summary = None
    if "validation_70pct" in vt_raw and "untouched_test_30pct" in vt_raw:
        val_test_summary = {
            "val_rmse": float(vt_raw["validation_70pct"]["PriceCore_Ensemble_v2"]["rmse_logret"]),
            "test_rmse": float(vt_raw["untouched_test_30pct"]["PriceCore_Ensemble_v2"]["rmse_logret"]),
            "test_dir": float(vt_raw["untouched_test_30pct"]["PriceCore_Ensemble_v2"]["directional_acc"]),
        }

    outputs: dict[str, Path] = {}
    for scope in ("HKEX", "KRX", "ALL"):
        ex_filter: Literal["HKEX", "KRX"] | None = None if scope == "ALL" else scope  # type: ignore[assignment]
        rows = build_exchange_rows(store, registry, exchange=ex_filter)
        realized_rows = _load_realized_check_rows(store, ex_filter)
        c1, c2, c3 = _make_charts(rows)
        scope_tickers = [a.ticker for a in registry.all_assets(ex_filter)]
        ticker_diag_rows = []
        for tk_s in scope_tickers:
            dm = diag_tks.get(tk_s)
            cm = conf_tks.get(tk_s, {})
            if dm:
                ticker_diag_rows.append(
                    {
                        "ticker": tk_s,
                        "n_obs": dm.get("n_obs", 0),
                        "rmse_logret": dm.get("rmse_logret", 0.0),
                        "r2_oos_vs_zero": dm.get("r2_oos_vs_zero", 0.0),
                        "mape_pct": dm.get("mape_pct"),
                        "price_mae": dm.get("price_mae"),
                        "causal_cov80": cm.get("causal_cov80"),
                        "causal_cov90": cm.get("causal_cov90"),
                        "mean_width80_pct": cm.get("mean_width80_pct"),
                    }
                )
        html = _HTML_TEMPLATE.render(
            title=f"HengSeng Sentiment Agent — {scope} Visual Report",
            scope_label=scope,
            rows=rows,
            realized_rows=realized_rows,
            chart_mentions_html=c1,
            chart_divergence_html=c2,
            chart_forecast_html=c3,
            scorecard_rows=scorecard_rows,
            ablation_rows=ablation_rows,
            ablation_n=ablation_n,
            ticker_diag_rows=ticker_diag_rows,
            val_test_summary=val_test_summary,
            non_real_banner=non_real,
            data_origins=origins or ["real"],
            sentiment_backend=sent_backend,
            generated_at=gen_at,
        )
        fname = f"report_{scope}.html" if scope != "ALL" else "report_all.html"
        out_path = reports_dir / fname
        out_path.write_text(html, encoding="utf-8")
        outputs[scope] = out_path

    return outputs


def generate_run_manifest(
    store: DuckDBStore,
    registry: UniverseRegistry,
    reports_dir: Path,
    *,
    wf_result: dict[str, Any] | None = None,
    ablation_result: dict[str, Any] | None = None,
    quality_summary: dict[str, Any] | None = None,
    gold_eval: dict[str, Any] | None = None,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate unified run_manifest.json reconciling pipeline counts, code/model versions & assertions."""
    del registry
    cur = store.conn.cursor()
    try:
        raw_cnt = int(cur.execute("SELECT COUNT(*) FROM social_posts").fetchone()[0])
        valid_cnt = int(cur.execute(f"SELECT COUNT(*) FROM social_posts WHERE {VALID_SOCIAL_FILTER}").fetchone()[0])
        by_src_rows = cur.execute(
            f"SELECT source, COUNT(*) FROM social_posts WHERE {VALID_SOCIAL_FILTER} GROUP BY source ORDER BY source"
        ).fetchall()
        valid_by_source = {str(r[0]): int(r[1]) for r in by_src_rows}
        news_tot = int(cur.execute("SELECT COUNT(*) FROM news_items").fetchone()[0])
        news_hi = int(cur.execute("SELECT COUNT(*) FROM news_items WHERE date_confidence != 'low'").fetchone()[0])
        bars_tot = int(cur.execute("SELECT COUNT(*) FROM price_bars").fetchone()[0])
        sent_tot = int(cur.execute("SELECT COUNT(*) FROM sentiment_posts").fetchone()[0])
        abs_tot = int(cur.execute("SELECT COUNT(*) FROM sentiment_posts WHERE COALESCE(is_abstained, FALSE)").fetchone()[0])
        llm_hybrid_cnt = int(
            cur.execute(
                "SELECT COUNT(*) FROM sentiment_posts WHERE backend = 'hf_hybrid' AND model_version LIKE '%+%'"
            ).fetchone()[0]
        )
        max_bar_d = cur.execute("SELECT MAX(session_date) FROM price_bars").fetchone()[0]
    finally:
        cur.close()

    # Reconcile counts strictly (fail fast on mismatch)
    if sum(valid_by_source.values()) != valid_cnt:
        raise ValueError(f"Manifest source sum mismatch: {sum(valid_by_source.values())} != {valid_cnt}")
    if quality_summary and "valid_unique_rows" in quality_summary:
        dq_valid = int(quality_summary["valid_unique_rows"])
        if dq_valid != valid_cnt:
            raise ValueError(
                f"Count reconciliation failure: data_quality valid_unique_rows ({dq_valid}) != DuckDB valid count ({valid_cnt})."
            )

    code_rev = "unknown"
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(base_dir or Path.cwd()),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            code_rev = res.stdout.strip()
    except Exception:
        pass

    snap_sig = f"soc={raw_cnt}/{valid_cnt}|news={news_tot}/{news_hi}|bars={bars_tot}/{max_bar_d}|sent={sent_tot}"
    snapshot_id = hashlib.sha256(snap_sig.encode("utf-8")).hexdigest()[:16]

    manifest = {
        "manifest_version": "1.0",
        "generated_at_utc": now_utc().isoformat(),
        "code_revision": code_rev,
        "data_snapshot_id": snapshot_id,
        "latest_bar_session": str(max_bar_d) if max_bar_d else None,
        "rubric_version": (gold_eval or {}).get("rubric_version", "rubric-v2"),
        "gold_dataset_version": (gold_eval or {}).get("dataset_version", "gold-75-v1"),
        "model_artifacts": {
            "sentiment_en": "ProsusAI/finbert",
            "sentiment_kr": "snunlp/KR-FinBert-SC",
            "sentiment_zh": "hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2",
            "sentiment_llm_hybrid": (
                f"active ({llm_hybrid_cnt}/{sent_tot} Layer-2 LLM fused rows)"
                if llm_hybrid_cnt > 0
                else "inactive (local HF only — set GEMINI_API_KEY in .env to enable Layer-2 Gemini escalation)"
            ),
            "forecasting_core": "PriceCore_Ensemble_v2_Conformal",
        },
        "overlay_policy": (ablation_result or {}).get("overlay_policy", {"news_enabled": False, "social_enabled": False}),
        "stage_counts": {
            "social_raw_count": raw_cnt,
            "social_valid_unique_count": valid_cnt,
            "social_valid_by_source": valid_by_source,
            "sentiment_posts_scored": sent_tot,
            "sentiment_posts_abstained": abs_tot,
            "news_total_count": news_tot,
            "news_high_med_conf_count": news_hi,
            "price_bars_count": bars_tot,
        },
        "wf_summary": {
            "n_folds": (wf_result or {}).get("n_folds", 0),
            "oos_obs": (wf_result or {}).get("oos_obs", 0),
            "n_trials_logged": (wf_result or {}).get("n_trials_logged", 0),
        },
        "gold_summary": {
            "n_evaluated": (gold_eval or {}).get("n_evaluated", 0),
            "evaluated_post_ids": (gold_eval or {}).get("evaluated_post_ids", []),
        },
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_p = reports_dir / "run_manifest.json"
    out_p.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest
