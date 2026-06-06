"""
Comparative Financial Analysis Dashboard
Companies: MSFT · GOOGL · META
Stack: Streamlit · LangGraph · ChromaDB · Groq · sentence-transformers
"""

import os
import logging
import warnings
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.WARNING)

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinSight – Big Tech Comparative Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ────────────────────────────────────────────────────────────────
COMPANIES = {"MSFT": "Microsoft", "GOOGL": "Alphabet (Google)", "META": "Meta Platforms"}
COMPANY_COLORS = {"MSFT": "#00A4EF", "GOOGL": "#4285F4", "META": "#0866FF"}

st.sidebar.title("📊 FinSight")
st.sidebar.caption("Big Tech · SEC EDGAR Analysis")

selected_tickers = st.sidebar.multiselect(
    "Companies", list(COMPANIES.keys()),
    default=list(COMPANIES.keys()),
    format_func=lambda t: f"{t} — {COMPANIES[t]}",
)
selected_years = st.sidebar.multiselect(
    "Fiscal Years", [2022, 2023, 2024], default=[2022, 2023, 2024]
)

page = st.sidebar.radio(
    "View",
    ["📈 Overview", "🔎 EDA", "📋 Metrics Table", "💬 RAG Chatbot", "🔬 Evaluation"],
)

st.sidebar.divider()
st.sidebar.caption("Data: SEC EDGAR XBRL + HTML filings  \nLLM: Groq llama3-8b  \nEmbeddings: all-MiniLM-L6-v2")


# ── Data loading (cached) ──────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading XBRL metrics…")
def load_metrics() -> pd.DataFrame:
    try:
        from src.metrics.calculator import compute_all_metrics
        return compute_all_metrics()
    except Exception as e:
        st.warning(f"Metrics unavailable: {e}  \nRun `python scripts/ingest.py` first.")
        return pd.DataFrame()


@st.cache_data(show_spinner="Loading quarterly data…")
def load_quarterly(ticker: str) -> pd.DataFrame:
    try:
        from src.metrics.calculator import get_quarterly_revenue
        return get_quarterly_revenue(ticker)
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_db_size() -> int:
    try:
        from src.rag.vector_store import collection_size
        return collection_size()
    except Exception:
        return 0


# ── Formatting helpers ─────────────────────────────────────────────────────

def fmt_bn(v):
    if v is None or (isinstance(v, float) and pd.isna(v)): return "—"
    return f"${v/1e9:.1f}B"

def fmt_pct(v, decimals=1):
    if v is None or (isinstance(v, float) and pd.isna(v)): return "—"
    return f"{v:.{decimals}f}%"

def fmt_ratio(v):
    if v is None or (isinstance(v, float) and pd.isna(v)): return "—"
    return f"{v:.2f}x"


# ══════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════

if page == "📈 Overview":
    st.title("📈 Big Tech Financial Overview")
    st.caption("All figures from SEC EDGAR XBRL data · traceable to source accession numbers")

    df_all = load_metrics()

    if df_all.empty:
        st.info("No data yet. Run `python scripts/ingest.py` to download filings.")
        st.stop()

    df = df_all[
        df_all["ticker"].isin(selected_tickers) &
        df_all["fiscal_year"].isin(selected_years)
    ]

    # Latest year metric cards
    latest_year = max(selected_years)
    df_latest = df[df["fiscal_year"] == latest_year]

    st.subheader(f"FY{latest_year} Snapshot")
    cols = st.columns(len(selected_tickers))
    for col, ticker in zip(cols, selected_tickers):
        row = df_latest[df_latest["ticker"] == ticker]
        if row.empty:
            col.metric(COMPANIES[ticker], "No data")
            continue
        r = row.iloc[0]
        col.markdown(f"**{ticker}** — {COMPANIES[ticker]}")
        col.metric("Revenue",        fmt_bn(r.get("revenue")))
        col.metric("Net Income",     fmt_bn(r.get("net_income")))
        col.metric("Net Margin",     fmt_pct(r.get("net_margin_pct")))
        col.metric("YoY Rev Growth", fmt_pct(r.get("revenue_growth_yoy_pct")))
        col.metric("FCF",            fmt_bn(r.get("fcf")))

    st.divider()

    # ── Revenue trend chart ────────────────────────────────────────────────
    st.subheader("Annual Revenue (USD billions)")
    rev_rows = []
    for t in selected_tickers:
        tdf = df[df["ticker"] == t][["fiscal_year", "revenue", "ticker"]].dropna()
        tdf["revenue_bn"] = tdf["revenue"] / 1e9
        rev_rows.append(tdf)
    if rev_rows:
        rev_df = pd.concat(rev_rows)
        fig = px.line(
            rev_df, x="fiscal_year", y="revenue_bn", color="ticker",
            markers=True, labels={"revenue_bn": "Revenue ($B)", "fiscal_year": "Fiscal Year"},
            color_discrete_map=COMPANY_COLORS,
        )
        fig.update_layout(legend_title="Ticker", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    # ── Margin comparison ─────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Net Margin %")
        nm_df = df[["fiscal_year","ticker","net_margin_pct"]].dropna()
        if not nm_df.empty:
            fig2 = px.bar(
                nm_df, x="fiscal_year", y="net_margin_pct", color="ticker",
                barmode="group", labels={"net_margin_pct": "Net Margin %"},
                color_discrete_map=COMPANY_COLORS,
            )
            st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.subheader("Operating Margin %")
        om_df = df[["fiscal_year","ticker","operating_margin_pct"]].dropna()
        if not om_df.empty:
            fig3 = px.bar(
                om_df, x="fiscal_year", y="operating_margin_pct", color="ticker",
                barmode="group", labels={"operating_margin_pct": "Operating Margin %"},
                color_discrete_map=COMPANY_COLORS,
            )
            st.plotly_chart(fig3, use_container_width=True)

    # ── FCF comparison ────────────────────────────────────────────────────
    st.subheader("Free Cash Flow ($B)")
    fcf_df = df[["fiscal_year","ticker","fcf"]].dropna()
    if not fcf_df.empty:
        fcf_df = fcf_df.copy()
        fcf_df["fcf_bn"] = fcf_df["fcf"] / 1e9
        fig4 = px.bar(
            fcf_df, x="fiscal_year", y="fcf_bn", color="ticker",
            barmode="group", labels={"fcf_bn": "FCF ($B)"},
            color_discrete_map=COMPANY_COLORS,
        )
        st.plotly_chart(fig4, use_container_width=True)

    # ── R&D spend ────────────────────────────────────────────────────────
    st.subheader("R&D as % of Revenue")
    rd_df = df[["fiscal_year","ticker","rd_pct_revenue"]].dropna()
    if not rd_df.empty:
        fig5 = px.line(
            rd_df, x="fiscal_year", y="rd_pct_revenue", color="ticker",
            markers=True, labels={"rd_pct_revenue": "R&D % Revenue"},
            color_discrete_map=COMPANY_COLORS,
        )
        st.plotly_chart(fig5, use_container_width=True)

    st.caption(f"Vector store: {load_db_size():,} chunks indexed")

    # ── Quant-to-narrative linkage ─────────────────────────────────────────
    st.divider()
    st.subheader("📖 Quant-to-Narrative Linkage")
    st.caption(
        "Significant metric movements auto-linked to MD&A explanations from SEC filings. "
        "Each insight = a real number change + the company's own explanation."
    )

    @st.cache_data(show_spinner=False)
    def get_narrative_insights(_df: pd.DataFrame) -> list[dict]:
        """
        Find the top metric movements across companies/years and
        retrieve the MD&A narrative explanation for each via RAG.
        """
        insights = []
        margin_cols = [
            ("operating_margin_pct", "operating margin"),
            ("net_margin_pct",       "net margin"),
            ("revenue_growth_yoy_pct", "revenue growth"),
            ("fcf_margin_pct",       "free cash flow margin"),
            ("rd_pct_revenue",       "R&D as % of revenue"),
        ]

        # Find largest absolute YoY changes per company per metric
        movements = []
        for ticker in _df["ticker"].unique():
            tdf = _df[_df["ticker"] == ticker].sort_values("fiscal_year")
            for col, label in margin_cols:
                vals = tdf[["fiscal_year", col]].dropna()
                if len(vals) < 2:
                    continue
                for i in range(1, len(vals)):
                    prev = vals.iloc[i - 1]
                    curr = vals.iloc[i]
                    change = curr[col] - prev[col]
                    if abs(change) >= 3.0:   # only surface moves ≥ 3 percentage points
                        movements.append({
                            "ticker":    ticker,
                            "company":   COMPANIES[ticker],
                            "metric":    label,
                            "col":       col,
                            "from_year": int(prev["fiscal_year"]),
                            "to_year":   int(curr["fiscal_year"]),
                            "from_val":  round(prev[col], 1),
                            "to_val":    round(curr[col], 1),
                            "change":    round(change, 1),
                        })

        # Sort by absolute change, take top 4
        movements.sort(key=lambda x: abs(x["change"]), reverse=True)

        try:
            from src.rag.agent import run_query
            for m in movements[:4]:
                direction = "increase" if m["change"] > 0 else "decline"
                query = (
                    f"Why did {m['company']}'s {m['metric']} {direction} "
                    f"between {m['from_year']} and {m['to_year']}? "
                    f"What does management say in the MD&A?"
                )
                result = run_query(query)
                insights.append({
                    **m,
                    "narrative": result.get("answer", ""),
                    "citations": result.get("citations", []),
                })
        except Exception as e:
            insights = [{"error": str(e)}]

        return insights

    if st.button("🔍 Generate Narrative Insights", type="primary"):
        with st.spinner("Querying MD&A sections for each metric movement…"):
            insights = get_narrative_insights(df_all)
            st.session_state["narrative_insights"] = insights

    if "narrative_insights" in st.session_state:
        insights = st.session_state["narrative_insights"]
        if not insights:
            st.info("No significant metric movements found in the selected data.")
        elif insights and "error" in insights[0]:
            st.error(f"RAG error: {insights[0]['error']}")
        else:
            for ins in insights:
                direction = "▲" if ins["change"] > 0 else "▼"
                color     = "green" if ins["change"] > 0 else "red"
                header    = (
                    f"**{ins['ticker']}** · {ins['metric'].title()} · "
                    f"FY{ins['from_year']} → FY{ins['to_year']}  "
                    f":{color}[{direction} {abs(ins['change']):.1f} pts "
                    f"({ins['from_val']}% → {ins['to_val']}%)]"
                )
                with st.expander(header, expanded=True):
                    st.markdown(ins["narrative"])
                    if ins.get("citations"):
                        st.caption(
                            "Sources: " + " · ".join(
                                f"{c['ticker']} {c['form']} {c['fiscal_year']}"
                                for c in ins["citations"]
                            )
                        )


# ══════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ══════════════════════════════════════════════════════════════════════════

elif page == "🔎 EDA":
    st.title("🔎 Exploratory Data Analysis")
    st.caption("Statistical deep-dive into MSFT · GOOGL · META financials (FY2022–2024)")

    df_all = load_metrics()
    if df_all.empty:
        st.info("No data yet. Run `python scripts/ingest.py` first.")
        st.stop()

    df = df_all[
        df_all["ticker"].isin(selected_tickers) &
        df_all["fiscal_year"].isin(selected_years)
    ].copy()

    NUMERIC_COLS = {
        "gross_margin_pct":       "Gross Margin %",
        "operating_margin_pct":   "Op. Margin %",
        "net_margin_pct":         "Net Margin %",
        "fcf_margin_pct":         "FCF Margin %",
        "revenue_growth_yoy_pct": "Rev Growth YoY %",
        "rd_pct_revenue":         "R&D % Rev",
        "debt_to_equity":         "Debt/Equity",
    }

    # ── 1. Summary statistics ──────────────────────────────────────────────
    st.subheader("1. Summary Statistics")
    summary_rows = []
    for col, label in NUMERIC_COLS.items():
        vals = df[col].dropna()
        if len(vals) == 0:
            continue
        summary_rows.append({
            "Metric":  label,
            "Min":     f"{vals.min():.1f}",
            "Max":     f"{vals.max():.1f}",
            "Mean":    f"{vals.mean():.1f}",
            "Std Dev": f"{vals.std():.1f}",
            "Best":    df.loc[vals.idxmax(), "ticker"] if not vals.empty else "—",
        })
    if summary_rows:
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.divider()

    # ── 2. Correlation heatmap ─────────────────────────────────────────────
    st.subheader("2. Metric Correlation Heatmap")
    st.caption("How financial metrics move together across all companies and years")
    corr_cols = [c for c in NUMERIC_COLS if c in df.columns]
    # Drop only columns that are entirely NaN, then rows with any remaining NaN
    corr_df = df[corr_cols].dropna(axis=1, how="all").dropna(axis=0, thresh=3)
    if len(corr_df) >= 3:
        corr_matrix = corr_df.corr().round(2)
        available_cols = list(corr_df.columns)
        fig_heat = px.imshow(
            corr_matrix,
            labels=dict(color="Correlation"),
            x=[NUMERIC_COLS.get(c, c) for c in available_cols],
            y=[NUMERIC_COLS.get(c, c) for c in available_cols],
            color_continuous_scale="RdBu",
            zmin=-1, zmax=1,
            text_auto=True,
        )
        fig_heat.update_layout(height=450)
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("Need more data points for correlation — select more years.")

    st.divider()

    # ── 3. Revenue vs Net Margin scatter ───────────────────────────────────
    st.subheader("3. Revenue vs Net Margin (Scale vs Profitability)")
    st.caption("Larger bubble = higher FCF. Shows whether bigger companies are more profitable.")
    scatter_df = df[["ticker","fiscal_year","revenue","net_margin_pct","fcf"]].dropna()
    if not scatter_df.empty:
        scatter_df = scatter_df.copy()
        scatter_df["revenue_bn"] = scatter_df["revenue"] / 1e9
        scatter_df["fcf_bn"]     = scatter_df["fcf"].abs() / 1e9
        scatter_df["label"]      = scatter_df["ticker"] + " " + scatter_df["fiscal_year"].astype(str)
        fig_scatter = px.scatter(
            scatter_df,
            x="revenue_bn", y="net_margin_pct",
            color="ticker", size="fcf_bn",
            text="label",
            labels={"revenue_bn": "Revenue ($B)", "net_margin_pct": "Net Margin %"},
            color_discrete_map=COMPANY_COLORS,
            size_max=50,
        )
        fig_scatter.update_traces(textposition="top center")
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    # ── 4. YoY change analysis ─────────────────────────────────────────────
    st.subheader("4. Year-over-Year Change by Metric")
    yoy_metric = st.selectbox(
        "Select metric",
        list(NUMERIC_COLS.keys()),
        format_func=lambda x: NUMERIC_COLS[x],
    )
    yoy_df = df[["ticker","fiscal_year", yoy_metric]].dropna()
    if not yoy_df.empty:
        fig_yoy = px.bar(
            yoy_df, x="fiscal_year", y=yoy_metric, color="ticker",
            barmode="group",
            labels={yoy_metric: NUMERIC_COLS[yoy_metric], "fiscal_year": "Fiscal Year"},
            color_discrete_map=COMPANY_COLORS,
        )
        st.plotly_chart(fig_yoy, use_container_width=True)

    st.divider()

    # ── 5. Company ranking per metric ──────────────────────────────────────
    st.subheader("5. Company Rankings per Metric")
    st.caption("Who leads on each metric, by fiscal year")
    rank_year = st.selectbox("Fiscal year", sorted(selected_years, reverse=True), key="rank_year")
    rank_df = df[df["fiscal_year"] == rank_year][["ticker"] + list(NUMERIC_COLS.keys())].copy()
    if not rank_df.empty:
        rank_display = rank_df.set_index("ticker").rename(columns=NUMERIC_COLS)
        rank_display = rank_display.fillna(0)   # replace None/NaN so format works
        styled = rank_display.style.highlight_max(axis=0, color="#d4edda").format("{:.1f}")
        st.dataframe(styled, use_container_width=True)
        st.caption("🟢 Green = best in class for that metric  |  0.0 = data unavailable")

    st.divider()

    # ── 6. All metrics radar chart ─────────────────────────────────────────
    st.subheader("6. Radar Chart — Overall Profile per Company")
    st.caption("Normalised scores (0–100) across all metrics for the latest year")
    latest = max(selected_years)
    radar_df = df[df["fiscal_year"] == latest][["ticker"] + list(NUMERIC_COLS.keys())].copy()
    if not radar_df.empty:
        categories = list(NUMERIC_COLS.values())
        fig_radar = go.Figure()
        for _, row in radar_df.iterrows():
            vals = []
            for col in NUMERIC_COLS:
                v = row.get(col)
                col_vals = df[col].dropna()
                if v is None or pd.isna(v) or col_vals.empty:
                    vals.append(0)
                else:
                    mn, mx = col_vals.min(), col_vals.max()
                    vals.append(round((v - mn) / (mx - mn) * 100, 1) if mx != mn else 50)
            vals += [vals[0]]  # close polygon
            fig_radar.add_trace(go.Scatterpolar(
                r=vals,
                theta=categories + [categories[0]],
                fill="toself",
                name=row["ticker"],
                line_color=COMPANY_COLORS.get(row["ticker"], "#888"),
            ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            height=450,
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.caption(f"Scores normalised relative to min/max across all three companies in FY{latest}")


# ══════════════════════════════════════════════════════════════════════════
# PAGE 3 — METRICS TABLE
# ══════════════════════════════════════════════════════════════════════════

elif page == "📋 Metrics Table":
    st.title("📋 Detailed Metrics Table")
    st.caption("Every figure sourced from SEC EDGAR XBRL · formulas shown in tooltips")

    df_all = load_metrics()
    if df_all.empty:
        st.info("No data yet. Run `python scripts/ingest.py` first.")
        st.stop()

    df = df_all[
        df_all["ticker"].isin(selected_tickers) &
        df_all["fiscal_year"].isin(selected_years)
    ].copy()

    # Display columns
    display_cols = {
        "ticker":                 "Ticker",
        "fiscal_year":            "FY",
        "revenue":                "Revenue",
        "gross_profit":           "Gross Profit",
        "operating_income":       "Operating Income",
        "net_income":             "Net Income",
        "fcf":                    "Free Cash Flow",
        "gross_margin_pct":       "Gross Margin %",
        "operating_margin_pct":   "Op. Margin %",
        "net_margin_pct":         "Net Margin %",
        "fcf_margin_pct":         "FCF Margin %",
        "revenue_growth_yoy_pct": "Rev Growth YoY %",
        "revenue_cagr_2y_pct":    "Rev CAGR 2Y %",
        "debt_to_equity":         "Debt / Equity",
        "rd_pct_revenue":         "R&D % Rev",
    }

    display_df = df[list(display_cols.keys())].rename(columns=display_cols)

    # Format dollar columns
    dollar_cols = ["Revenue", "Gross Profit", "Operating Income", "Net Income", "Free Cash Flow"]
    for col in dollar_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda v: fmt_bn(v) if pd.notna(v) else "—")

    pct_cols = ["Gross Margin %", "Op. Margin %", "Net Margin %", "FCF Margin %",
                "Rev Growth YoY %", "Rev CAGR 2Y %", "R&D % Rev"]
    for col in pct_cols:
        if col in display_df.columns:
            display_df[col] = display_df[col].apply(lambda v: fmt_pct(v) if pd.notna(v) else "—")

    display_df["Debt / Equity"] = display_df["Debt / Equity"].apply(
        lambda v: fmt_ratio(v) if pd.notna(v) else "—"
    )

    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Formula Reference")
    st.markdown("""
| Metric | Formula | Source Tags |
|--------|---------|-------------|
| Gross Margin % | `Gross Profit / Revenue × 100` | `GrossProfit`, `Revenues` |
| Operating Margin % | `Operating Income / Revenue × 100` | `OperatingIncomeLoss`, `Revenues` |
| Net Margin % | `Net Income / Revenue × 100` | `NetIncomeLoss`, `Revenues` |
| FCF | `Operating CF − CapEx` | `NetCashProvided…OperatingActivities`, `PaymentsToAcquirePropertyPlant…` |
| FCF Margin % | `FCF / Revenue × 100` | (derived) |
| Debt / Equity | `Long-Term Debt / Stockholders' Equity` | `LongTermDebtNoncurrent`, `StockholdersEquity` |
| R&D % Revenue | `R&D Expense / Revenue × 100` | `ResearchAndDevelopmentExpense`, `Revenues` |
| CAGR 2Y % | `(Rev_FY2024 / Rev_FY2022)^(1/2) − 1` | (derived from annuals) |
""")

    st.subheader("Source Accessions")
    st.caption("Each figure traces back to a specific SEC EDGAR accession number.")
    accs = df_all[df_all["ticker"].isin(selected_tickers)][["ticker","fiscal_year","_accessions"]]
    for _, row in accs.iterrows():
        if not isinstance(row["_accessions"], dict):
            continue
        with st.expander(f"{row['ticker']} FY{row['fiscal_year']}"):
            for metric, info in row["_accessions"].items():
                if isinstance(info, dict):
                    accn = info.get("accn","")
                    tag  = info.get("tag","")
                    url  = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&filenum={accn}"
                    st.markdown(f"**{metric}**: tag=`{tag}` · accession=`{accn}`")


# ══════════════════════════════════════════════════════════════════════════
# PAGE 3 — RAG CHATBOT
# ══════════════════════════════════════════════════════════════════════════

elif page == "💬 RAG Chatbot":
    st.title("💬 Ask About the Filings")
    st.caption(
        "Answers grounded in SEC 10-K/10-Q filings · LangGraph agent · "
        "Sources cited inline · Refusals on unanswerable questions"
    )

    db_size = load_db_size()
    if db_size == 0:
        st.warning(
            "The vector store is empty. Run `python scripts/ingest.py` to ingest filings first."
        )
        st.stop()

    st.info(f"📚 {db_size:,} document chunks indexed from SEC filings")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Suggested questions
    st.markdown("**Try asking:**")
    examples = [
        "What were Microsoft's main revenue drivers in FY2024?",
        "Compare Meta and Google's operating margins for 2023.",
        "What risks did Alphabet highlight in its most recent 10-K?",
        "How did Meta's revenue recover after 2022?",
        "What is Apple's revenue for 2024?",  # unanswerable — tests refusal
    ]
    cols = st.columns(len(examples[:3]))
    for col, ex in zip(cols, examples[:3]):
        if col.button(ex, key=f"ex_{ex[:20]}"):
            st.session_state.pending_query = ex

    # Display history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📎 Sources"):
                    for c in msg["citations"]:
                        st.markdown(
                            f"**[Source {c['index']}]** {c['ticker']} · {c['form']} · "
                            f"{c['fiscal_year']} · filed {c['filing_date']} · "
                            f"section: `{c['section']}`  \n"
                            f"accession: `{c['accession']}`"
                        )
            if msg.get("conflicts"):
                with st.expander("⚠️ Data conflicts detected"):
                    for conflict in msg["conflicts"]:
                        st.warning(conflict)

    # Input
    query = st.chat_input("Ask about MSFT, GOOGL, or META financials…")
    if not query and hasattr(st.session_state, "pending_query"):
        query = st.session_state.pending_query
        del st.session_state.pending_query

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Running LangGraph agent…"):
                try:
                    from src.rag.agent import run_query
                    result = run_query(query)
                    answer    = result["answer"]
                    citations = result["citations"]
                    conflicts = result["conflicts"]

                    # Show rewritten query if different
                    rq = result.get("rewritten_query", "")
                    if rq and rq.strip() != query.strip():
                        st.caption(f"🔍 Query rewritten to: *{rq}*")

                    st.markdown(answer)

                    if citations:
                        with st.expander(f"📎 {len(citations)} source(s) cited"):
                            for c in citations:
                                st.markdown(
                                    f"**[Source {c['index']}]** {c['ticker']} · {c['form']} · "
                                    f"{c['fiscal_year']} · filed {c['filing_date']} · "
                                    f"section: `{c['section']}`  \n"
                                    f"accession: `{c['accession']}`"
                                )

                    if conflicts:
                        with st.expander("⚠️ Data conflicts detected in sources"):
                            for conflict in conflicts:
                                st.warning(conflict)

                    if not result.get("is_answerable", True):
                        st.info("ℹ️ This question was flagged as unanswerable from the indexed filings.")

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "citations": citations,
                        "conflicts": conflicts,
                    })

                except Exception as e:
                    err = f"Agent error: {e}"
                    st.error(err)
                    st.session_state.messages.append({"role": "assistant", "content": err})

    if st.sidebar.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════
# PAGE 4 — EVALUATION
# ══════════════════════════════════════════════════════════════════════════

elif page == "🔬 Evaluation":
    st.title("🔬 RAG System Evaluation")
    st.caption("Transparency report: correctness · citation accuracy · hallucination rate")

    try:
        from src.evaluation.evaluator import load_results, RESULTS_FILE
        results_exist = Path(RESULTS_FILE).exists()
    except Exception:
        results_exist = False

    if not results_exist:
        st.info(
            "Evaluation not yet run.  \n"
            "Execute: `python scripts/ingest.py --eval` to run the evaluation suite."
        )

        # Show the question set as a preview
        try:
            from src.evaluation.questions import QUESTIONS
            st.subheader(f"Evaluation Question Set ({len(QUESTIONS)} questions)")
            q_df = pd.DataFrame([
                {"#": i+1, "Category": q["category"],
                 "Question": q["question"],
                 "Answerable": "✅" if q["answerable"] else "❌"}
                for i, q in enumerate(QUESTIONS)
            ])
            st.dataframe(q_df, use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Could not load questions: {e}")
    else:
        from src.evaluation.evaluator import load_results
        results = load_results()
        summary = results.get("summary", {})

        # Summary cards
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Questions",     summary.get("total", "—"))
        col2.metric("Answer Correctness",  f"{summary.get('correctness_pct', 0):.0f}%")
        col3.metric("Citation Accuracy",   f"{summary.get('citation_accuracy_pct', 0):.0f}%")
        col4.metric("Hallucination Rate",  f"{summary.get('hallucination_rate_pct', 0):.0f}%",
                    delta_color="inverse")

        st.divider()

        # Per-question results
        st.subheader("Per-Question Results")
        q_results = results.get("questions", [])
        if q_results:
            rows = []
            for r in q_results:
                rows.append({
                    "Category": r.get("category", ""),
                    "Question": r.get("question", ""),
                    "Answerable": "✅" if r.get("answerable") else "❌",
                    "Correct": "✅" if r.get("correct") else "❌",
                    "Citation OK": "✅" if r.get("citation_ok") else "❌",
                    "Hallucinated": "⚠️" if r.get("hallucinated") else "✅",
                    "Notes": r.get("notes", ""),
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Methodology")
        st.markdown("""
**Correctness**: Answer judged correct if it matches the expected answer or contains the key fact
(semi-automated with LLM-as-judge + manual spot-check of 5 random answers).

**Citation accuracy**: At least one citation in the answer maps to a real filing that
contains the claimed fact (verified by re-fetching the source chunk).

**Hallucination rate**: Fraction of *unanswerable* questions where the system fabricated
an answer rather than refusing. A refusal ("I cannot find…") is counted as correct.

**Honest caveat**: These results reflect the indexed filing subset, not all possible questions.
Small question set (15 Qs) means confidence intervals are wide — treat these as directional.
""")
