import logging
import pandas as pd
import concurrent.futures
import time
from agents.data_agent import DataAgent, TICKER_MAP
from agents.indicator_agent import IndicatorAgent
from agents.news_agent import NewsAgent
from agents.regime_agent import RegimeAgent
from agents.strategy_agent import StrategyAgent
from agents.risk_agent import RiskAgent
from agents.backtest_agent import BacktestAgent
from agents.explainability_agent import ExplainabilityAgent
from agents.database import init_db, save_run

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CoordinatorAgent:
    """
    Coordinator Agent: Orchestrates the execution flow between all specialized agents.
    Features concurrent data ingestion and concurrent walk-forward parameter optimization.
    """
    def __init__(self):
        self.data_agent = DataAgent()
        self.indicator_agent = IndicatorAgent()
        self.news_agent = NewsAgent()
        self.regime_agent = RegimeAgent()
        self.strategy_agent = StrategyAgent()
        self.risk_agent = RiskAgent()
        self.backtest_agent = BacktestAgent()
        self.explainability_agent = ExplainabilityAgent()
        # Initialize SQLite database cache
        init_db()

    def run_pipeline(self, stock_input: str, period_input: str, progress_callback=None) -> dict:
        """
        Executes the entire multi-agent pipeline.
        
        Args:
            stock_input (str): The stock ticker or name (e.g. 'Tesla')
            period_input (str): The timeframe (e.g. '1 Year')
            progress_callback (callable, optional): Streamlit callback to update progress bar/status
            
        Returns:
            dict: Comprehensive results and execution logs of all agents
        """
        logs = []
        def log_step(agent_name: str, message: str, data_summary: str = ""):
            entry = {"agent": agent_name, "message": message, "summary": data_summary}
            logs.append(entry)
            logger.info(f"[{agent_name}] {message}")
            if progress_callback:
                progress_callback(agent_name, message)
        
        # --- Step 1: Start Pipeline ---
        clean_stock = str(stock_input).strip().upper()
        ticker_symbol = TICKER_MAP.get(clean_stock, clean_stock)
        
        log_step("Coordinator", f"Initializing multi-agent pipeline for Stock: {ticker_symbol}, Period: {period_input}")
        
        # --- Step 2: Spawn Parallel Data and News Workers ---
        log_step("Coordinator", f"Spawning parallel workers to fetch historical prices and news sentiment for {ticker_symbol}")
        
        start_ingest = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_data = executor.submit(self.data_agent.run, ticker_symbol, period_input)
            future_news = executor.submit(self.news_agent.run, ticker_symbol)
            
            data_res = future_data.result()
            news_res = future_news.result()
        elapsed_ingest = time.time() - start_ingest
        
        # Validate data response
        if not data_res["success"]:
            log_step("Data Agent", "Failed to retrieve stock data.", data_res["message"])
            return {"success": False, "error": data_res["message"], "logs": logs}
            
        df = data_res["data"]
        ticker_symbol = data_res["ticker"]
        log_step("Data Agent", "Successfully completed.", f"Downloaded {len(df)} price points in parallel ({elapsed_ingest:.1f}s).")
        
        # Validate news response
        sentiment_label = news_res.get("sentiment", "Neutral")
        sentiment_score = news_res.get("sentiment_score", 0.0)
        headlines_list = news_res.get("headlines", [])
        log_step("News Agent", "Successfully completed.", 
                 f"Analyzed sentiment: {sentiment_label} (Score: {sentiment_score:+.2f}). Reasoning: {news_res.get('reasoning')}")
        
        # --- Step 3: Indicator Agent (Single run on complete history for UI metrics) ---
        log_step("Indicator Agent", f"Calculating technical indicators and dynamic ATR on price data for {ticker_symbol}")
        ind_res = self.indicator_agent.run(df)
        if not ind_res["success"]:
            log_step("Indicator Agent", "Failed to calculate indicators.", ind_res["message"])
            return {"success": False, "error": ind_res["message"], "logs": logs}
            
        df_indicators = ind_res["data"]
        latest_indicators = ind_res["latest"]
        log_step("Indicator Agent", "Successfully completed.", 
                 f"Computed SMA, EMA, RSI (latest: {latest_indicators.get('RSI')}), Volatility ({latest_indicators.get('Volatility')}%), and ATR ({latest_indicators.get('ATR')}).")
        
        # --- Step 5: Market Regime Agent ---
        log_step("Market Regime Agent", f"Evaluating indicators and news sentiment to determine market state for {ticker_symbol}")
        regime_res = self.regime_agent.run(ticker_symbol, latest_indicators, news_res)
        if not regime_res["success"]:
            log_step("Market Regime Agent", "Failed to determine market regime.", regime_res["message"])
            return {"success": False, "error": regime_res["message"], "logs": logs}
            
        regime_label = regime_res["regime"]
        regime_confidence = regime_res["confidence"]
        log_step("Market Regime Agent", "Successfully completed.", 
                 f"Detected Market Regime: '{regime_label}' with confidence of {regime_confidence}%. Reasoning: {regime_res.get('reasoning')}")
        
        # --- Step 6: Strategy Agent ---
        log_step("Strategy Agent", f"Selecting optimal strategy for regime '{regime_label}'")
        strat_res = self.strategy_agent.run(regime_label)
        recommended_strategy = strat_res["strategy"]
        strategy_desc = strat_res["description"]
        strategy_guidelines = strat_res["guidelines"]
        log_step("Strategy Agent", "Successfully completed.", 
                 f"Recommended Strategy: '{recommended_strategy}'. Strategy profile: {strategy_desc}")
        
        # --- Step 7: Risk Management Agent ---
        log_step("Risk Agent", f"Determining position limits and safety parameters for strategy '{recommended_strategy}'")
        risk_res = self.risk_agent.run(
            regime_label, 
            latest_indicators.get("Volatility", 20.0),
            latest_indicators.get("ATR", 0.0),
            latest_indicators.get("Close", 0.0)
        )
        risk_score = risk_res["risk_score"]
        stop_loss_pct = risk_res["stop_loss_pct"]
        position_size_pct = risk_res["position_size_pct"]
        log_step("Risk Agent", "Successfully completed.", 
                 f"Assigned Risk: {risk_score} | Recommended Stop Loss: {stop_loss_pct}% | Recommended Position Size: {position_size_pct}%. Reasoning: {risk_res.get('risk_reasoning')}")
        
        # --- Step 8: Backtest Agent (Concurrent walk-forward grid search) ---
        log_step("Backtest Agent", f"Executing concurrent parameter search grid for {ticker_symbol}")
        
        # Define search candidates dynamically based on Risk Agent recommendation
        candidates = [
            {"size": position_size_pct, "stop": stop_loss_pct, "label": "Base Sizing"},
            {"size": max(2.0, round(position_size_pct * 0.7, 1)), "stop": max(1.5, round(stop_loss_pct * 0.85, 1)), "label": "Defensive Scaling"},
            {"size": min(20.0, round(position_size_pct * 1.2, 1)), "stop": max(2.0, round(stop_loss_pct * 1.1, 1)), "label": "Aggressive Scaling"},
            {"size": max(2.0, round(position_size_pct * 0.5, 1)), "stop": max(1.5, round(stop_loss_pct * 0.7, 1)), "label": "Ultra-Conservative"}
        ]
        
        futures = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            for cand in candidates:
                futures[executor.submit(
                    self.backtest_agent.run, 
                    df, 
                    position_size_pct=cand["size"], 
                    stop_loss_pct=cand["stop"], 
                    strategy=recommended_strategy,
                    lookback_period=period_input
                )] = cand
                
        best_sharpe = -99.0
        best_metrics = {}
        best_equity_curve = pd.DataFrame()
        best_candidate = candidates[0]
        
        for future, cand in futures.items():
            backtest_res = future.result()
            if backtest_res["success"]:
                metrics = backtest_res["metrics"]
                eq_curve = backtest_res["equity_curve"]
                strat_sharpe = metrics["strategy"]["sharpe_ratio"]
                
                log_step("Backtest Agent", 
                         f"Profile '{cand['label']}' (Size: {cand['size']}%, SL: {cand['stop']}%) completed successfully.",
                         f"Sharpe: {strat_sharpe} | Ann. Return: {metrics['strategy']['annual_return']}% | Max DD: {metrics['strategy']['max_drawdown']}%")
                
                if strat_sharpe > best_sharpe:
                    best_sharpe = strat_sharpe
                    best_metrics = metrics
                    best_equity_curve = eq_curve
                    best_candidate = cand
                    
        # Apply optimal candidate parameters
        backtest_metrics = best_metrics
        equity_curve_df = best_equity_curve
        position_size_pct = best_candidate["size"]
        stop_loss_pct = best_candidate["stop"]
        
        # Override risk reasoning to highlight the self-reflection grid search
        risk_res["position_size_pct"] = position_size_pct
        risk_res["stop_loss_pct"] = stop_loss_pct
        risk_res["risk_reasoning"] += f" [Optimized via parallel self-reflection grid search to maximize Sharpe ratio; selected profile '{best_candidate['label']}']."
        
        # --- Step 9: Explainability Agent ---
        log_step("Explainability Agent", f"Synthesizing technical findings and generating plain-language breakdown")
        explain_res = self.explainability_agent.run(
            ticker_symbol, regime_label, latest_indicators, news_res, strat_res, risk_res
        )
        explanation_summary = explain_res["summary"]
        regime_bullets = explain_res.get("regime_bullets", [])
        strategy_bullets = explain_res.get("strategy_bullets", [])
        rec_bullets = explain_res.get("recommendation_bullets", [])
        log_step("Explainability Agent", "Successfully completed.", 
                 f"Generated reasoning elements and final executive summary.")
        
        # --- Final Pipeline Wrap Up & SQL Database Caching ---
        log_step("Coordinator", f"Pipeline completed successfully. Caching results to SQLite database.")
        
        # Extract metrics safely for database storage
        strat_ann = backtest_metrics.get("strategy", {}).get("annual_return", 0.0)
        strat_sharpe_val = backtest_metrics.get("strategy", {}).get("sharpe_ratio", 0.0)
        bench_ann = backtest_metrics.get("benchmark", {}).get("annual_return", 0.0)
        
        save_run(
            stock=ticker_symbol,
            period=period_input,
            regime=regime_label,
            confidence=regime_confidence,
            strategy=recommended_strategy,
            position_size=position_size_pct,
            stop_loss=stop_loss_pct,
            annual_return=strat_ann,
            sharpe_ratio=strat_sharpe_val,
            benchmark_return=bench_ann
        )
        
        # Compile complete pipeline result
        payload = {
            "success": True,
            "ticker": ticker_symbol,
            "stock_input": stock_input,
            "period": period_input,
            "latest_close": latest_indicators.get("Close"),
            "regime": regime_label,
            "confidence": regime_confidence,
            "strategy": recommended_strategy,
            "strategy_description": strategy_desc,
            "strategy_guidelines": strategy_guidelines,
            "risk_score": risk_score,
            "stop_loss_pct": stop_loss_pct,
            "position_size_pct": position_size_pct,
            "explanation_summary": explanation_summary,
            "explanation_bullets": regime_bullets,
            "regime_bullets": regime_bullets,
            "strategy_bullets": strategy_bullets,
            "recommendation_bullets": rec_bullets,
            "latest_indicators": latest_indicators,
            "headlines": headlines_list,
            "sentiment_score": sentiment_score,
            "sentiment_label": sentiment_label,
            "backtest_metrics": backtest_metrics,
            "equity_curve": equity_curve_df,
            "df_indicators": df_indicators,
            "logs": logs
        }
        
        return payload
