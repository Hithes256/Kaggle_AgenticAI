import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime
from agents.coordinator import CoordinatorAgent

# Page configuration
st.set_page_config(
    page_title="MarketMind AI - Multi-Agent Market Regime Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Safe HTML rendering helpers to prevent markdown code block formatting
def render_html(html_str):
    """
    Renders raw HTML safely. Bypasses Streamlit's markdown parser to prevent indentation code blocks.
    """
    try:
        st.html(html_str)
    except AttributeError:
        # Fallback: strip newlines and indentation to render safely
        cleaned = "".join([line.strip() for line in html_str.split("\n")])
        st.markdown(cleaned, unsafe_allow_html=True)

def update_placeholder_html(placeholder, html_str):
    """
    Updates a Streamlit placeholder with raw HTML safely.
    """
    try:
        placeholder.html(html_str)
    except AttributeError:
        # Fallback: strip newlines and indentation to render safely
        cleaned = "".join([line.strip() for line in html_str.split("\n")])
        placeholder.markdown(cleaned, unsafe_allow_html=True)

# Custom CSS for high-end dark-themed aesthetic with glowing backgrounds
render_html("""
<style>
    /* Global styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Premium background glow */
    .stApp {
        background-color: #0b0f19;
        background-image: 
            radial-gradient(at 0% 0%, rgba(56, 189, 248, 0.08) 0px, transparent 50%),
            radial-gradient(at 50% 0%, rgba(129, 140, 248, 0.06) 0px, transparent 50%),
            radial-gradient(at 100% 0%, rgba(192, 132, 252, 0.08) 0px, transparent 50%);
        color: #f1f5f9;
        background-attachment: fixed;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0d1324 !important;
        border-right: 1px solid #1e293b;
    }
    
    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
        letter-spacing: -0.05rem;
    }
    
    .subheader {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 400;
        margin-bottom: 2rem;
    }
    
    /* Glassmorphism Card design */
    .premium-card {
        background: rgba(15, 23, 42, 0.55);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 16px;
        padding: 20px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.4);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .premium-card:hover {
        border-color: rgba(255, 255, 255, 0.12);
    }
    
    .card-title {
        font-size: 0.8rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.12rem;
        margin-bottom: 0.5rem;
        font-weight: 600;
    }
    
    .card-value {
        font-size: 2.1rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
    }
    
    .card-subtitle {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.4rem;
    }
    
    /* Colored Left Border Accent Cards */
    .accent-card-regime { border-left: 4px solid #38bdf8; }
    .accent-card-confidence { border-left: 4px solid #c084fc; }
    .accent-card-strategy { border-left: 4px solid #818cf8; }
    .accent-card-risk { border-left: 4px solid #f43f5e; }
    .accent-card-settings { border-left: 4px solid #fb923c; }
    
    /* Badge styling */
    .badge {
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0,0,0,0.15);
    }
    .badge-bull {
        background-color: rgba(34, 197, 94, 0.12);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.3);
    }
    .badge-bear {
        background-color: rgba(239, 68, 68, 0.12);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .badge-sideways {
        background-color: rgba(234, 179, 8, 0.12);
        color: #facc15;
        border: 1px solid rgba(234, 179, 8, 0.3);
    }
    .badge-volatility {
        background-color: rgba(249, 115, 22, 0.12);
        color: #fb923c;
        border: 1px solid rgba(249, 115, 22, 0.3);
    }
    .badge-crisis {
        background-color: rgba(148, 163, 184, 0.15);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.35);
    }
    
    /* Terminal Console */
    .terminal-console {
        background-color: #030712;
        border: 1px solid #1f2937;
        border-radius: 8px;
        padding: 18px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.85rem;
        color: #a7f3d0;
        height: 450px;
        overflow-y: auto;
        white-space: pre-wrap;
        box-shadow: inset 0 2px 8px rgba(0,0,0,0.8);
    }
    
    .terminal-prompt {
        color: #38bdf8;
    }
    .terminal-agent {
        color: #c084fc;
        font-weight: bold;
    }
    .terminal-info {
        color: #e2e8f0;
    }
    
    /* Metric Tables */
    .metric-table {
        width: 100%;
        border-collapse: collapse;
    }
    .metric-table th {
        text-align: left;
        color: #64748b;
        font-size: 0.85rem;
        padding: 10px 12px;
        border-bottom: 1px solid #1e293b;
        text-transform: uppercase;
        letter-spacing: 0.05rem;
    }
    .metric-table td {
        padding: 12px;
        border-bottom: 1px solid #0f172a;
        font-size: 0.95rem;
    }
    
    /* Style stTabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        background-color: rgba(15, 23, 42, 0.4);
        border-radius: 8px 8px 0px 0px;
        border: 1px solid rgba(255,255,255,0.04);
        border-bottom: none;
        color: #64748b;
        padding: 0px 20px;
        font-size: 0.9rem;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: rgba(15, 23, 42, 0.8) !important;
        color: #38bdf8 !important;
        border-top: 2px solid #38bdf8 !important;
        font-weight: 600;
    }
</style>
""")

# Helper function to render horizontal pipeline status flow as a single flat string
def render_pipeline_flow_html(current_agent, agent_status):
    flow_html = "<div style='background-color: rgba(15, 23, 42, 0.7); padding: 18px 24px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.06); margin-bottom: 25px;'>"
    flow_html += "<h4 style='color: white; margin-top:0; margin-bottom: 12px; font-size: 0.9rem; text-transform: uppercase; letter-spacing: 0.05rem; text-align: center;'>🤖 Multi-Agent Pipeline Orchestration</h4>"
    flow_html += "<div style='display: flex; flex-wrap: wrap; align-items: center; justify-content: center; gap: 8px;'>"
    
    stages = [
        ("Data Agent", "Data Agent"),
        ("Indicator Agent", "Indicators"),
        ("News Agent", "Sentiment / News"),
        ("Market Regime Agent", "Regime Classifier"),
        ("Strategy Agent", "Strategy Mapper"),
        ("Risk Agent", "Risk Parameters"),
        ("Backtest Agent", "Backtester"),
        ("Explainability Agent", "Reasoning Builder")
    ]
    
    for i, (full_name, short_name) in enumerate(stages):
        status = agent_status.get(full_name, "⏳ Waiting")
        
        if "Completed" in status:
            badge_style = "background-color: rgba(34, 197, 94, 0.12); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.3);"
            icon = "🟢"
        elif "Running" in status:
            badge_style = "background-color: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.3); font-weight: bold;"
            icon = "🔵"
        else:
            badge_style = "background-color: rgba(255, 255, 255, 0.02); color: #64748b; border: 1px solid rgba(255, 255, 255, 0.05);"
            icon = "⚪"
            
        flow_html += f"<div style='padding: 6px 12px; border-radius: 6px; font-size: 0.8rem; display: flex; align-items: center; gap: 6px; {badge_style}'><span>{icon}</span> <span>{short_name}</span></div>"
        
        if i < len(stages) - 1:
            flow_html += "<span style='color: #334155; font-size: 0.85rem;'>➔</span>"
            
    flow_html += "</div></div>"
    return flow_html

# Helper function to add background color bands for regimes in the candlestick chart
def add_regime_backgrounds(fig, df_eq):
    if df_eq.empty or 'Regime' not in df_eq.columns:
        return
    
    regime_colors = {
        "Bull": "rgba(34, 197, 94, 0.03)",
        "Bear": "rgba(239, 68, 68, 0.03)",
        "Sideways": "rgba(234, 179, 8, 0.03)",
        "High Volatility": "rgba(249, 115, 22, 0.03)",
        "Crisis": "rgba(100, 116, 139, 0.05)"
    }
    
    # Identify contiguous blocks
    df_eq = df_eq.copy()
    df_eq['group'] = (df_eq['Regime'] != df_eq['Regime'].shift()).cumsum()
    grouped = df_eq.groupby('group')
    
    for _, group in grouped:
        r_name = group['Regime'].iloc[0]
        color = regime_colors.get(r_name, "transparent")
        if color != "transparent":
            start_date = group['Date'].iloc[0]
            end_date = group['Date'].iloc[-1]
            fig.add_vrect(
                x0=start_date, x1=end_date,
                fillcolor=color, opacity=1.0,
                layer="below", line_width=0,
                row=1, col=1
            )

# Initialize Session States
if 'pipeline_results' not in st.session_state:
    st.session_state.pipeline_results = None

# Sidebar layout
st.sidebar.markdown("<h2 style='text-align: center; color: white;'>🧠 MarketMind AI</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #64748b; font-size: 0.85rem; margin-top: -10px;'>Multi-Agent Regime Intelligence</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

st.sidebar.subheader("🎯 Configure Analysis")

# Predefined tickers
ticker_choices = {
    "Tesla (TSLA)": "TSLA",
    "Apple (AAPL)": "AAPL",
    "NIFTY 50 (^NSEI)": "^NSEI",
    "S&P 500 (^GSPC)": "^GSPC",
    "Bitcoin (BTC-USD)": "BTC-USD",
    "Custom Ticker": "CUSTOM"
}

ticker_selection = st.sidebar.selectbox(
    "Select Stock / Index",
    options=list(ticker_choices.keys()),
    index=0
)

custom_ticker = ""
if ticker_selection == "Custom Ticker":
    custom_ticker = st.sidebar.text_input(
        "Enter Yahoo Finance Ticker Symbol",
        value="MSFT",
        help="e.g. MSFT, GOOGL, AMD, INR=X, ^IXIC"
    ).strip()

period_selection = st.sidebar.selectbox(
    "Select Lookback Period",
    options=["1 Month", "6 Months", "1 Year"],
    index=2
)

# Target portfolio capital configuration for dollar-value projections
portfolio_capital = st.sidebar.number_input(
    "💰 Portfolio Capital ($)",
    value=10000.0,
    step=1000.0,
    format="%.2f",
    help="Define your total portfolio sizing to project dollar-based gains/losses."
)

# Auto-refresh live data selection
refresh_selection = st.sidebar.selectbox(
    "🔄 Live Data Auto-Refresh",
    options=["Manual Only", "1 Minute", "5 Minutes", "15 Minutes"],
    index=0
)

# Auto-refresh handled via smooth Python st.rerun() timer at the bottom of the script

run_button = st.sidebar.button(
    "🚀 Run Multi-Agent Analysis",
    use_container_width=True,
    type="primary"
)

# Sidebar data sources block (Transparency)
st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size: 0.8rem; color: #64748b;'>
<strong>📂 Provenance & Data Sources:</strong>
<ul style='margin-left: -15px; list-style-type: none; line-height: 1.6;'>
    <li>✔ <strong>Yahoo Finance API</strong><br><span style='color:#475569;'>Buffered daily OHLCV bars</span></li>
    <li>✔ <strong>Google News RSS Feed</strong><br><span style='color:#475569;'>Live keyword asset headlines</span></li>
    <li>✔ <strong>Gemini 1.5 Flash Model</strong><br><span style='color:#475569;'>Inference engines (sentiment, regime)</span></li>
    <li>✔ <strong>NumPy & Pandas Engines</strong><br><span style='color:#475569;'>Custom technical analysis indicators</span></li>
</ul>
</div>
""", unsafe_allow_html=True)

# Main UI Header
st.markdown("<h1 class='main-header'>MarketMind AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='subheader'>Adaptive Market Regime Detection using Multi-Agent AI & LLM Reasoning</p>", unsafe_allow_html=True)

# Function to run pipeline and update horizontal flow in-place
def execute_pipeline(stock_str, period_str):
    coordinator = CoordinatorAgent()
    
    # Single horizontal pipeline placeholder to remove duplication
    flow_placeholder = st.empty()
    status_text = st.empty()
    
    agent_status = {
        "Coordinator": "⏳ Waiting",
        "Data Agent": "⏳ Waiting",
        "Indicator Agent": "⏳ Waiting",
        "News Agent": "⏳ Waiting",
        "Market Regime Agent": "⏳ Waiting",
        "Strategy Agent": "⏳ Waiting",
        "Risk Agent": "⏳ Waiting",
        "Backtest Agent": "⏳ Waiting",
        "Explainability Agent": "⏳ Waiting"
    }
    
    def update_horizontal_flow(active_agent):
        update_placeholder_html(flow_placeholder, render_pipeline_flow_html(active_agent, agent_status))

    # Define progress callback
    def on_step_executed(agent_name, message):
        if agent_name in agent_status:
            # Mark previous running agent as completed
            for k in agent_status.keys():
                if agent_status[k] == "🔵 Running":
                    agent_status[k] = "🟢 Completed"
            agent_status[agent_name] = "🔵 Running"
        
        status_text.markdown(f"<span style='color: #94a3b8; font-size: 0.9rem;'><strong>[{agent_name}]</strong> {message}</span>", unsafe_allow_html=True)
        update_horizontal_flow(agent_name)
        time.sleep(0.4) # animation delay

    # Initialize layout
    status_text.info("Initializing multi-agent pipeline network...")
    update_horizontal_flow("Coordinator")
    
    # Run pipeline
    start_time = time.time()
    results = coordinator.run_pipeline(stock_str, period_str, progress_callback=on_step_executed)
    elapsed = time.time() - start_time
    
    # Mark all done
    for k in agent_status.keys():
        if "Waiting" in agent_status[k] or "Running" in agent_status[k]:
            agent_status[k] = "🟢 Completed"
            
    status_text.success(f"Multi-Agent pipeline successfully finished in {elapsed:.2f} seconds!")
    update_horizontal_flow("Coordinator")
    
    time.sleep(1.0)
    status_text.empty()
    flow_placeholder.empty()
    
    return results


# Initialize session state for caching results
if "pipeline_results" not in st.session_state:
    st.session_state.pipeline_results = None

# Sidebar Search History panel
st.sidebar.markdown("---")
st.sidebar.markdown("<p style='font-size: 0.95rem; font-weight: 700; color: white;'>📜 Historical Search Log</p>", unsafe_allow_html=True)
from agents.database import get_history
try:
    history_list = get_history(limit=5)
    if history_list:
        for item in history_list:
            # Map Regime to HTML bullet color indicators
            regime_indicators = {
                "Bull": "🟢", "Bear": "🔴", "Sideways": "🟡", "High Volatility": "🟠", "Crisis": "⚫"
            }
            ind = regime_indicators.get(item['regime'], "🟡")
            st.sidebar.markdown(
                f"""
                <div style='background-color: rgba(255,255,255,0.03); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.05); margin-bottom: 8px;'>
                    <span style='color: #64748b; font-size: 0.75rem; float: right;'>{item['timestamp'].split()[1] if ' ' in item['timestamp'] else ''}</span>
                    <strong style='color: #38bdf8; font-size: 0.85rem;'>{item['stock']}</strong><br>
                    <span style='font-size: 0.8rem; color: #cbd5e1;'>Regime: {ind} {item['regime']} ({int(item['confidence'])}%)</span>
                </div>
                """, 
                unsafe_allow_html=True
            )
    else:
        st.sidebar.markdown("<p style='font-size: 0.8rem; color: #64748b;'>No cached runs found.</p>", unsafe_allow_html=True)
except Exception as db_ex:
    st.sidebar.markdown("<p style='font-size: 0.8rem; color: #64748b;'>Database loading...</p>", unsafe_allow_html=True)

# Resolve selected stock
selected_stock = ticker_choices.get(ticker_selection)
if selected_stock == "CUSTOM":
    import re
    sanitized = re.sub(r'[^A-Za-z0-9^\-=_]', '', custom_ticker).strip().upper()
    selected_stock = sanitized

# Run button trigger (manual update)
if run_button:
    with st.spinner("Invoking agents..."):
        st.session_state.pipeline_results = execute_pipeline(selected_stock, period_selection)

# Define fragment interval in seconds
refresh_sec = None
if refresh_selection == "1 Minute":
    refresh_sec = 60
elif refresh_selection == "5 Minutes":
    refresh_sec = 300
elif refresh_selection == "15 Minutes":
    refresh_sec = 900

# Dashboard Fragment for smooth WebSocket updates
@st.fragment(run_every=refresh_sec)
def show_live_dashboard(stock_query, period_val):
    if not stock_query:
        st.error("Please enter a valid stock ticker symbol.")
        return
        
    # If initial run or auto-refresh triggers, execute pipeline inside fragment
    if st.session_state.pipeline_results is None:
        with st.spinner("Invoking agents..."):
            st.session_state.pipeline_results = execute_pipeline(stock_query, period_val)
    elif refresh_selection != "Manual Only":
        # Force a fresh run inside the fragment for auto-updates
        with st.spinner("Auto-updating live data feed..."):
            st.session_state.pipeline_results = execute_pipeline(stock_query, period_val)
            
    results = st.session_state.pipeline_results

    if results and results.get("success"):
        regime = results.get("regime", "Sideways")
        confidence = results.get("confidence", 70)
        strategy = results.get("strategy", "Mean Reversion")
        risk_score = results.get("risk_score", "Medium")
        stop_loss = results.get("stop_loss_pct", 5.0)
        pos_size = results.get("position_size_pct", 10.0)
        ticker = results.get("ticker", "N/A")
        latest_close = results.get("latest_close", 0.0)
    
        # Map Regime to HTML Badges
        regime_badges = {
            "Bull": f"<span class='badge badge-bull'>🟢 {regime}</span>",
            "Bear": f"<span class='badge badge-bear'>🔴 {regime}</span>",
            "Sideways": f"<span class='badge badge-sideways'>🟡 {regime}</span>",
            "High Volatility": f"<span class='badge badge-volatility'>🟠 {regime}</span>",
            "Crisis": f"<span class='badge badge-crisis'>⚫ {regime}</span>"
        }
        regime_badge = regime_badges.get(regime, f"<span class='badge badge-sideways'>{regime}</span>")
    
        # 5 Large Hero Cards Grid (Improved Glassmorphism layout with left border accents)
        col1, col2, col3, col4, col5 = st.columns(5)
    
        with col1:
            render_html(f"""
            <div class="premium-card accent-card-regime" style="height: 165px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;">
                <div class="card-title">📊 Market Regime</div>
                <div style="font-size: 1.6rem; font-weight:800; margin-top:0.4rem; margin-bottom: 0.4rem;">{regime_badge}</div>
                <div class="card-subtitle">State Classification</div>
            </div>
            """)
        
        with col2:
            # Radial Conic-gradient confidence ring
            render_html(f"""
            <div class="premium-card accent-card-confidence" style="height: 165px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;">
                <div class="card-title" style="margin-bottom: 0.4rem;">🎯 Confidence</div>
                <div style="
                  width: 70px;
                  height: 70px;
                  border-radius: 50%;
                  background: radial-gradient(closest-side, #0f172a 79%, transparent 80%), conic-gradient(#38bdf8 {confidence}%, #1e293b 0);
                  display: flex;
                  align-items: center;
                  justify-content: center;
                  margin: 0 auto;
                ">
                  <span style="font-size: 1.1rem; font-weight: 800; color: white;">{confidence}%</span>
                </div>
                <div class="card-subtitle" style="margin-top: 0.4rem;">AI Certainty Score</div>
            </div>
            """)
        
        with col3:
            render_html(f"""
            <div class="premium-card accent-card-strategy" style="height: 165px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;">
                <div class="card-title">💡 Strategy</div>
                <div class="card-value" style="color: #60a5fa; font-size: 1.3rem; font-weight:800; margin-top: 0.3rem; margin-bottom: 0.3rem;">{strategy}</div>
                <div class="card-subtitle">Tactical Style</div>
            </div>
            """)
        
        with col4:
            render_html(f"""
            <div class="premium-card accent-card-risk" style="height: 165px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;">
                <div class="card-title">⚠️ Risk Profile</div>
                <div class="card-value" style="color: #f87171; font-size: 1.35rem; font-weight:800; margin-top: 0.3rem; margin-bottom: 0.3rem;">{risk_score}</div>
                <div class="card-subtitle">Volatility Risk</div>
            </div>
            """)
        
        with col5:
            render_html(f"""
            <div class="premium-card accent-card-settings" style="height: 165px; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center;">
                <div class="card-title">🛑 Settings</div>
                <div class="card-value" style="font-size: 1.2rem; font-weight:800; margin-top: 0.3rem; margin-bottom: 0.3rem; line-height: 1.45;">
                    <span style="color:#fca5a5;">SL: {f"{stop_loss}%" if stop_loss > 0 else "N/A"}</span><br>
                    <span style="color:#a7f3d0;">Size: {f"{pos_size}%" if pos_size > 0 else "0%"}</span>
                </div>
                <div class="card-subtitle">Safety Boundaries</div>
            </div>
            """)
        
        # Main Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📝 Executive Analysis", 
            "📈 Interactive Charts", 
            "📊 Strategy Backtest", 
            "📰 News Sentiment", 
            "💻 Multi-Agent Console"
        ])
    
        # Extract backtest dataset safely to prevent KeyError crash
        df_eq = results.get("equity_curve", pd.DataFrame())
        has_backtest = df_eq is not None and not df_eq.empty and "Active_Exposure" in df_eq.columns
    
        if has_backtest:
            df_eq = df_eq.copy()
            df_eq["Exposure_Diff"] = df_eq["Active_Exposure"].diff().fillna(0.0)
            buy_signals = df_eq[df_eq["Exposure_Diff"] > 0]
            sell_signals = df_eq[df_eq["Exposure_Diff"] < 0]
        else:
            buy_signals = pd.DataFrame()
            sell_signals = pd.DataFrame()
        
        # --- TAB 1: EXECUTIVE ANALYSIS (Structured triggers & checklist layout) ---
        with tab1:
            st.subheader("💡 Executive Recommendation Summary")
        
            col_left, col_right = st.columns(2)
        
            with col_left:
                bullets_regime = "".join([f"<div style='margin-bottom: 8px; display: flex; align-items: flex-start; gap: 8px;'><span style='color:#4ade80; font-weight:bold;'>✓</span><span>{bullet.replace('✓', '').strip()}</span></div>" for bullet in results.get('regime_bullets', [])])
                render_html(f"""
                <div class="premium-card" style="min-height: 290px;">
                    <div class="card-title" style="color: #38bdf8;">📊 Why this Market Regime?</div>
                    <div style="margin-top: 1rem; color: #cbd5e1; font-size: 0.95rem; line-height: 1.8;">
                        {bullets_regime}
                    </div>
                </div>
                """)
            
            with col_right:
                bullets_strategy = "".join([f"<div style='margin-bottom: 8px; display: flex; align-items: flex-start; gap: 8px;'><span style='color:#a7f3d0; font-weight:bold;'>✓</span><span>{bullet.replace('✓', '').strip()}</span></div>" for bullet in results.get('strategy_bullets', [])])
                render_html(f"""
                <div class="premium-card" style="min-height: 290px;">
                    <div class="card-title" style="color: #c084fc;">💡 Why this Strategy? ({strategy})</div>
                    <div style="margin-top: 1rem; color: #cbd5e1; font-size: 0.95rem; line-height: 1.8;">
                        {bullets_strategy}
                    </div>
                </div>
                """)
            
            # Overall Actionable Checklist Card
            bullets_recoms = "".join([f"<div style='display: flex; align-items: flex-start; gap: 8px;'><span style='font-size: 1.1rem; line-height: 1.2;'>📌</span><span>{bullet.replace('📌', '').strip()}</span></div>" for bullet in results.get('recommendation_bullets', [])])
            render_html(f"""
            <div class="premium-card">
                <div class="card-title" style="color: #f43f5e;">📌 Final AI Recommendations Checklist</div>
                <div style="margin-top: 1rem; display: grid; grid-template-columns: 1fr 1fr; gap: 12px 25px; color: #cbd5e1; font-size: 0.95rem; line-height: 1.8;">
                    {bullets_recoms}
                </div>
            </div>
            """)
            # Live Strategy Return & Risk Projection Card
            if strategy != "Stay in Cash":
                reward_mult = 3.0 if strategy == "Trend Following" else (1.5 if strategy == "Mean Reversion" else 2.0)
                allocated_dollars = (pos_size / 100.0) * portfolio_capital
                max_loss_dollars = allocated_dollars * (stop_loss / 100.0)
                max_loss_pct_total = (pos_size * stop_loss) / 100.0
            
                projected_gain_dollars = max_loss_dollars * reward_mult
                projected_gain_pct_total = max_loss_pct_total * reward_mult
            
                risk_card_html = f"""
                <div class="premium-card" style="border: 1px solid rgba(244, 63, 94, 0.25); background: rgba(15, 23, 42, 0.65);">
                    <div class="card-title" style="color: #fb7185;">💰 Live Capital Allocation & Risk/Reward Projection</div>
                    <div style="margin-top: 1rem; display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 20px; color: #cbd5e1; font-size: 0.95rem; line-height: 1.6;">
                        <div>
                            <span style="color: #64748b; font-size: 0.8rem; text-transform: uppercase; font-weight: 600;">Position Sizing</span><br>
                            <span style="font-size: 1.45rem; font-weight: 700; color: white;">{pos_size:.1f}%</span> 
                            <span style="color: #94a3b8; font-size: 0.85rem;">(${allocated_dollars:,.2f})</span><br>
                            <span style="color: #64748b; font-size: 0.75rem;">Allocated capital size</span>
                        </div>
                        <div>
                            <span style="color: #f43f5e; font-size: 0.8rem; text-transform: uppercase; font-weight: 600;">Max Risk (Potential Loss)</span><br>
                            <span style="font-size: 1.45rem; font-weight: 700; color: #f43f5e;">-${max_loss_dollars:,.2f}</span>
                            <span style="color: #fca5a5; font-size: 0.85rem;">(-{max_loss_pct_total:.2f}% of portfolio)</span><br>
                            <span style="color: #64748b; font-size: 0.75rem;">At ATR stop-loss exit boundary</span>
                        </div>
                        <div>
                            <span style="color: #4ade80; font-size: 0.8rem; text-transform: uppercase; font-weight: 600;">Target Return (Projected Gain)</span><br>
                            <span style="font-size: 1.45rem; font-weight: 700; color: #4ade80;">+${projected_gain_dollars:,.2f}</span>
                            <span style="color: #a7f3d0; font-size: 0.85rem;">(+{projected_gain_pct_total:.2f}% of portfolio)</span><br>
                            <span style="color: #64748b; font-size: 0.75rem;">Using {reward_mult}x Risk/Reward target</span>
                        </div>
                    </div>
                </div>
                """
                render_html(risk_card_html)
            
        # --- TAB 2: INTERACTIVE CHARTS (Candlesticks, Indicators, Shading, Signals) ---
        with tab2:
            st.subheader(f"📈 Technical Analysis Chart: {ticker}")
        
            now_str = datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")
            st.markdown(f"<div style='margin-bottom: 12px; display: flex; align-items: center; gap: 8px;'><span class='badge' style='background: rgba(34, 197, 94, 0.12); color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.35); font-size: 0.75rem; padding: 3px 8px; border-radius: 4px; font-weight: 600;'>● LIVE FEED</span><span style='color: #64748b; font-size: 0.8rem;'>Last updated at <strong>{now_str}</strong></span></div>", unsafe_allow_html=True)
            st.markdown("Price candlestick series featuring overlaid moving averages, buy/sell triggers, and shaded vertical bands representing detected market regimes.")
        
            df_ind = results.get("df_indicators", pd.DataFrame())
        
            if df_ind.empty:
                st.warning("No indicator data available for plotting.")
            else:
                # Subplots: Candlestick + Volume
                fig = make_subplots(
                    rows=2, cols=1, 
                    shared_xaxes=True, 
                    vertical_spacing=0.08, 
                    row_heights=[0.75, 0.25]
                )
            
                # Candlestick
                fig.add_trace(
                    go.Candlestick(
                        x=df_ind['Date'],
                        open=df_ind['Open'],
                        high=df_ind['High'],
                        low=df_ind['Low'],
                        close=df_ind['Close'],
                        name="Price"
                    ),
                    row=1, col=1
                )
            
                # Horizontal live price line overlay
                latest_price = float(df_ind['Close'].iloc[-1])
                is_positive = df_ind['Close'].iloc[-1] >= df_ind['Open'].iloc[-1]
                fig.add_hline(
                    y=latest_price,
                    line_dash="dash",
                    line_color="#22c55e" if is_positive else "#ef4444",
                    line_width=1.5,
                    annotation_text=f"Live: ${latest_price:,.2f}" if latest_price < 1000 else f"Live: {latest_price:,.2f}",
                    annotation_position="right",
                    annotation_font=dict(size=10, color="white", family="Outfit"),
                    annotation_bgcolor="#1e293b",
                    row=1, col=1
                )
            
                # Technical overlays (SMA 20, 50, 200, EMA 20)
                if 'SMA_20' in df_ind.columns:
                    fig.add_trace(
                        go.Scatter(x=df_ind['Date'], y=df_ind['SMA_20'], line=dict(color='#38bdf8', width=1.3), name="SMA 20"),
                        row=1, col=1
                    )
                if 'SMA_50' in df_ind.columns:
                    fig.add_trace(
                        go.Scatter(x=df_ind['Date'], y=df_ind['SMA_50'], line=dict(color='#818cf8', width=1.6), name="SMA 50"),
                        row=1, col=1
                    )
                if 'SMA_200' in df_ind.columns:
                    fig.add_trace(
                        go.Scatter(x=df_ind['Date'], y=df_ind['SMA_200'], line=dict(color='#e2e8f0', width=1.8, dash='dash'), name="SMA 200"),
                        row=1, col=1
                    )
                if 'EMA_20' in df_ind.columns:
                    fig.add_trace(
                        go.Scatter(x=df_ind['Date'], y=df_ind['EMA_20'], line=dict(color='#f43f5e', width=1.1, dash='dot'), name="EMA 20"),
                        row=1, col=1
                    )
            
                # Add strategy markers and shaded backgrounds only if backtesting is valid
                if has_backtest:
                    if not buy_signals.empty:
                        fig.add_trace(
                            go.Scatter(
                                x=buy_signals['Date'], y=buy_signals['Close'],
                                mode='markers',
                                marker=dict(symbol='triangle-up', size=11, color='#22c55e', line=dict(color='white', width=1)),
                                name='Buy Signal'
                            ),
                            row=1, col=1
                        )
                    if not sell_signals.empty:
                        fig.add_trace(
                            go.Scatter(
                                x=sell_signals['Date'], y=sell_signals['Close'],
                                mode='markers',
                                marker=dict(symbol='triangle-down', size=11, color='#ef4444', line=dict(color='white', width=1)),
                                name='Sell / Cash'
                            ),
                            row=1, col=1
                        )
                    add_regime_backgrounds(fig, df_eq)
            
                # Volume Chart
                colors = ['#ef4444' if row['Open'] > row['Close'] else '#22c55e' for _, row in df_ind.iterrows()]
                fig.add_trace(
                    go.Bar(
                        x=df_ind['Date'], 
                        y=df_ind['Volume'], 
                        marker_color=colors, 
                        name="Volume",
                        opacity=0.6
                    ),
                    row=2, col=1
                )
            
                # Chart styling
                fig.update_layout(
                    template="plotly_dark",
                    xaxis_rangeslider_visible=False,
                    height=600,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="#0b0f19",
                    plot_bgcolor="rgba(15, 23, 42, 0.4)",
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1
                    )
                )
            
                fig.update_xaxes(gridcolor='rgba(255,255,255,0.03)', linecolor='rgba(255,255,255,0.08)')
                fig.update_yaxes(gridcolor='rgba(255,255,255,0.03)', linecolor='rgba(255,255,255,0.08)')
            
                st.plotly_chart(fig, use_container_width=True)
        
            # Latest Indicators table
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader("📊 Latest Technical Indicators Snapshot")
        
            li = results.get("latest_indicators", {})
        
            col_t1, col_t2, col_t3, col_t4 = st.columns(4)
            with col_t1:
                st.metric("Price Close", f"${li.get('Close', 0.0)}", help="Latest closing price")
                st.metric("RSI (14)", f"{li.get('RSI', 50.0)}", delta=li.get('RSI_Status', 'Neutral'), delta_color="off")
            with col_t2:
                st.metric("Annualized Volatility", f"{li.get('Volatility', 20.0)}%", delta=li.get('Volatility_Status', 'Medium'), delta_color="inverse")
                st.metric("ADX Trend Strength", f"{li.get('ADX', 20.0)}", delta=li.get('ADX_Status', 'Neutral'), delta_color="off")
            with col_t3:
                st.metric("SMA 20", f"${li.get('SMA_20', 0.0)}")
                st.metric("SMA 50", f"${li.get('SMA_50', 0.0)}")
            with col_t4:
                st.metric("SMA 200", f"${li.get('SMA_200', 0.0)}")
                st.metric("MACD Histogram", f"{li.get('MACD', 0.0)}", delta=li.get('MACD_Status', 'Neutral'))
            
        # --- TAB 3: STRATEGY BACKTEST ---
        with tab3:
            st.subheader("📊 Historical Strategy Performance Backtest")
            st.markdown("We compare the performance of the **Adaptive Market Regime Strategy** (which dynamically changes allocation and risk based on regime triggers) against a benchmark **Buy & Hold** index investment.")
        
            bm = results.get("backtest_metrics", {})
        
            # Check if backtesting is successful/has data
            if not has_backtest or not bm:
                st.warning("⚠️ Insufficient historical data to compile a backtest for this lookback. Choose a longer period (e.g. 6 Months or 1 Year) to view performance.")
            else:
                col_m1, col_m2 = st.columns([1, 2])
            
                with col_m1:
                    render_html(f"""
                    <div class="premium-card" style="height: 380px;">
                        <div class="card-title" style="color: #22c55e;">Backtest Scorecard</div>
                        <table class="metric-table" style="margin-top: 15px;">
                            <thead>
                                <tr>
                                    <th>Metric</th>
                                    <th style="color:#4ade80;">Strategy</th>
                                    <th>Buy & Hold</th>
                                </tr>
                            </thead>
                            <tbody>
                                <tr>
                                    <td><strong>Annual Return</strong></td>
                                    <td style="color:#4ade80; font-weight:bold;">↗ {bm.get('strategy', {}).get('annual_return', 0.0)}%</td>
                                    <td>{bm.get('benchmark', {}).get('annual_return', 0.0)}%</td>
                                </tr>
                                <tr>
                                    <td><strong>Total Return</strong></td>
                                    <td style="color:#4ade80; font-weight:bold;">↗ {bm.get('strategy', {}).get('total_return', 0.0)}%</td>
                                    <td>{bm.get('benchmark', {}).get('total_return', 0.0)}%</td>
                                </tr>
                                <tr>
                                    <td><strong>Win Rate</strong></td>
                                    <td style="color:#4ade80; font-weight:bold;">{bm.get('strategy', {}).get('win_rate', 0.0)}%</td>
                                    <td>{bm.get('benchmark', {}).get('win_rate', 0.0)}%</td>
                                </tr>
                                <tr>
                                    <td><strong>Max Drawdown</strong></td>
                                    <td style="color:#f87171; font-weight:bold;">↘ {bm.get('strategy', {}).get('max_drawdown', 0.0)}%</td>
                                    <td style="color:#ef4444;">{bm.get('benchmark', {}).get('max_drawdown', 0.0)}%</td>
                                </tr>
                                <tr>
                                    <td><strong>Sharpe Ratio</strong></td>
                                    <td style="color:#4ade80; font-weight:bold;">{bm.get('strategy', {}).get('sharpe_ratio', 0.0)}</td>
                                    <td>{bm.get('benchmark', {}).get('sharpe_ratio', 0.0)}</td>
                                </tr>
                            </tbody>
                        </table>
                    </div>
                    """)
                
                with col_m2:
                    fig_eq = go.Figure()
                    fig_eq.add_trace(
                        go.Scatter(
                            x=df_eq['Date'], 
                            y=df_eq['Strategy_CumReturn_Pct'], 
                            line=dict(color='#22c55e', width=2.5), 
                            name="Adaptive Regime Strategy"
                        )
                    )
                    fig_eq.add_trace(
                        go.Scatter(
                            x=df_eq['Date'], 
                            y=df_eq['Benchmark_CumReturn_Pct'], 
                            line=dict(color='#64748b', width=1.5, dash='dot'), 
                            name="Buy & Hold Benchmark"
                        )
                    )
                
                    fig_eq.update_layout(
                        template="plotly_dark",
                        height=380,
                        margin=dict(l=10, r=10, t=10, b=10),
                        paper_bgcolor="#0b0f19",
                        plot_bgcolor="rgba(15, 23, 42, 0.4)",
                        yaxis_title="Cumulative Return (%)",
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="left",
                            x=0
                        )
                    )
                
                    fig_eq.update_xaxes(gridcolor='rgba(255,255,255,0.03)', linecolor='rgba(255,255,255,0.08)')
                    fig_eq.update_yaxes(gridcolor='rgba(255,255,255,0.03)', linecolor='rgba(255,255,255,0.08)')
                    st.plotly_chart(fig_eq, use_container_width=True)
                
                # Render rolling regime bars
                st.markdown("<br>", unsafe_allow_html=True)
                st.subheader("📅 Historical Regime Time-Series")
                st.markdown("This bar tracks what market regimes the system detected on a daily basis over the backtested timeline.")
            
                # Simple bar display of regimes over time
                df_eq['Num_Regime'] = df_eq['Regime'].map({"Bull": 2, "Sideways": 1, "High Volatility": 0, "Bear": -1, "Crisis": -2})
            
                regime_colors = {
                    "Bull": "#22c55e",
                    "Sideways": "#eab308",
                    "High Volatility": "#f97316",
                    "Bear": "#ef4444",
                    "Crisis": "#475569"
                }
            
                fig_r = go.Figure()
                for r_name in ["Bull", "Sideways", "High Volatility", "Bear", "Crisis"]:
                    df_sub = df_eq[df_eq['Regime'] == r_name]
                    if not df_sub.empty:
                        fig_r.add_trace(
                            go.Bar(
                                x=df_sub['Date'],
                                y=[1]*len(df_sub),
                                name=r_name,
                                marker_color=regime_colors[r_name],
                                width=1000*60*60*24 * 1.5, # Daily bars width in ms
                                offsetgroup=0
                            )
                        )
            
                fig_r.update_layout(
                    template="plotly_dark",
                    height=150,
                    margin=dict(l=10, r=10, t=10, b=10),
                    paper_bgcolor="#0b0f19",
                    plot_bgcolor="rgba(15, 23, 42, 0.4)",
                    barmode='stack',
                    showlegend=True,
                    legend=dict(orientation="h", y=-0.4),
                    yaxis=dict(visible=False)
                )
                fig_r.update_xaxes(linecolor='rgba(255,255,255,0.08)')
            
                st.plotly_chart(fig_r, use_container_width=True)
            
        # --- TAB 4: NEWS SENTIMENT ---
        with tab4:
            st.subheader("📰 Live News Sentiment Feed")
        
            col_s1, col_s2 = st.columns([1, 2])
        
            with col_s1:
                sentiment_label = results.get("sentiment_label", "Neutral")
                sentiment_score = results.get("sentiment_score", 0.0)
            
                # Map score to indicator needle angle
                needle_val = (sentiment_score + 1.0) * 90  # map -1..1 to 0..180 deg
            
                # Plot custom gauge
                fig_gauge = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = sentiment_score,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': f"Sentiment: {sentiment_label}", 'font': {'size': 20, 'color': 'white'}},
                    number = {'font': {'color': 'white', 'size': 35}},
                    gauge = {
                        'axis': {'range': [-1.0, 1.0], 'tickwidth': 1, 'tickcolor': "white"},
                        'bar': {'color': "#6366f1"},
                        'bgcolor': "rgba(15,23,42,0.6)",
                        'borderwidth': 2,
                        'bordercolor': "rgba(255,255,255,0.1)",
                        'steps': [
                            {'range': [-1.0, -0.2], 'color': 'rgba(239, 68, 68, 0.2)'},
                            {'range': [-0.2, 0.2], 'color': 'rgba(234, 179, 8, 0.2)'},
                            {'range': [0.2, 1.0], 'color': 'rgba(34, 197, 94, 0.2)'}
                        ],
                    }
                ))
            
                fig_gauge.update_layout(
                    paper_bgcolor="#0b0f19",
                    font={'color': "white", 'family': "Inter"},
                    height=250,
                    margin=dict(l=20, r=20, t=40, b=20)
                )
            
                st.plotly_chart(fig_gauge, use_container_width=True)
            
            with col_s2:
                st.markdown("<p style='font-size: 0.9rem; color: #64748b; text-transform: uppercase; font-weight:600;'>Headline Compilation</p>", unsafe_allow_html=True)
            
                headlines = results.get("headlines", [])
                if not headlines:
                    st.write("No news articles scraped for this ticker.")
                else:
                    for h in headlines:
                        render_html(f"""
                        <div style="background-color: rgba(15, 23, 42, 0.4); padding: 12px 18px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.04); margin-bottom: 10px;">
                            <span style="font-size: 0.75rem; color: #64748b; float: right;">{h.get('pub_date', 'Recent')}</span>
                            <a href="{h.get('link', '#')}" target="_blank" style="color: #38bdf8; text-decoration: none; font-weight: 500; font-size: 0.95rem;">{h.get('title', 'Headline')}</a>
                        </div>
                        """)
                    
        # --- TAB 5: MULTI-AGENT CONSOLE (Reasoning Timeline & Raw Logs sub-tabs) ---
        with tab5:
            sub_tab1, sub_tab2 = st.tabs(["📅 Agent Reasoning Timeline", "💻 Raw Coordinator CLI Logs"])
        
            with sub_tab1:
                st.subheader("📅 Multi-Agent Reasoning Timeline")
                st.markdown("Step-by-step logs summarizing what each agent completed during pipeline execution.")
                st.markdown("<br>", unsafe_allow_html=True)
            
                logs_list = results.get("logs", [])
                for log in logs_list:
                    if log.get("agent") == "Coordinator":
                        continue
                
                    render_html(f"""
                    <div style="border-left: 2px dashed #1e293b; padding-left: 20px; margin-left: 15px; margin-bottom: 22px; position: relative;">
                        <div style="position: absolute; left: -6px; top: 4px; width: 10px; height: 10px; border-radius: 50%; background-color: #38bdf8; border: 2px solid #0b0f19;"></div>
                        <div style="font-size: 0.75rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05rem;">{log.get('agent', 'Agent')}</div>
                        <div style="font-weight: 500; color: white; margin-top: 2px; font-size: 0.95rem;">{log.get('message', '')}</div>
                        {f"<div style='font-size: 0.85rem; color: #a7f3d0; margin-top: 6px; background: rgba(167, 243, 208, 0.04); padding: 8px 12px; border-radius: 6px; border: 1px solid rgba(167, 243, 208, 0.08);'>{log.get('summary', '')}</div>" if log.get('summary') else ""}
                    </div>
                    """)
                
            with sub_tab2:
                st.subheader("💻 Coordinator CLI Terminal")
                st.markdown("Raw terminal output sequence compiled during execution.")
            
                terminal_lines = []
                terminal_lines.append(f"<span class='terminal-prompt'>$</span> <span class='terminal-info'>systemctl start marketmind-pipeline</span>")
                terminal_lines.append(f"<span class='terminal-prompt'>$</span> <span class='terminal-info'>invoking coordinator --stock={ticker} --timeframe={results.get('period', 'N/A')}</span>")
                terminal_lines.append(f"<span class='terminal-prompt'>$</span> <span class='terminal-info'>------------------------------------------------------------</span>")
            
                for log in logs_list:
                    time_stamp = datetime.now().strftime("%H:%M:%S")
                    terminal_lines.append(
                        f"<span style='color: #64748b;'>[{time_stamp}]</span> "
                        f"<span class='terminal-agent'>[{log.get('agent', 'Agent')}]</span> "
                        f"<span style='color: #f1f5f9;'>{log.get('message', '')}</span>"
                    )
                    if log.get("summary"):
                        terminal_lines.append(
                            f"      <span style='color: #a7f3d0;'>➔ {log.get('summary', '')}</span>"
                        )
                    
                terminal_lines.append(f"<span class='terminal-prompt'>$</span> <span class='terminal-info'>pipeline execution finished. payload delivered.</span>")
            
                render_html(f"""
                <div class="terminal-console">
                    {"<br>".join(terminal_lines)}
                </div>
                """)
            
    else:
        st.error("Coordinator pipeline failed to initialize or execute. Please check the sidebar settings and try again.")


# Execute fragment
if selected_stock:
    show_live_dashboard(selected_stock, period_selection)
