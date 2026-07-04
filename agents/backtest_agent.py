import pandas as pd
import numpy as np
import logging
from agents.regime_agent import RegimeAgent
from agents.indicator_agent import IndicatorAgent
from agents.schemas import BacktestAgentOutput
from agents.data_agent import fetch_cached_prices

logger = logging.getLogger(__name__)

class BacktestAgent:
    """
    Backtesting Agent: Simulates daily execution of the Adaptive Market Regime Strategy.
    Upgraded with transaction friction models, rolling walk-forward indicators,
    and absolute alpha benchmarking.
    """
    def __init__(self):
        self.indicator_agent = IndicatorAgent()

    def run(self, df_raw_prices: pd.DataFrame, position_size_pct: float = 10.0, 
            stop_loss_pct: float = 5.0, strategy: str = "Mean Reversion", 
            lookback_period: str = "6 Months") -> dict:
        """
        Runs the walk-forward strategy backtest with custom risk parameters and trading costs.
        
        Args:
            df_raw_prices (pd.DataFrame): Raw price history dataframe (Date, Open, High, Low, Close, Volume)
            position_size_pct (float): Position sizing constraint (e.g. 10.0%)
            stop_loss_pct (float): Stop loss boundary (e.g. 5.0%)
            strategy (str): Strategy name for referencing
            lookback_period (str): The timeline to download S&P 500 benchmark data
            
        Returns:
            dict: validated dict of BacktestAgentOutput schema
        """
        logger.info(f"BacktestAgent: Starting Walk-Forward Backtest. Sizing: {position_size_pct}%, SL: {stop_loss_pct}%")
        if df_raw_prices is None or len(df_raw_prices) < 25:
            output = BacktestAgentOutput(
                success=False,
                message="Insufficient raw data for walk-forward backtest (minimum 25 trading days required).",
                metrics={},
                equity_curve=pd.DataFrame()
            )
            return output.dict()
            
        try:
            # Transaction friction variables (expressed in percent)
            slippage_pct = 0.05
            commission_pct = 0.05
            friction_fee = (slippage_pct + commission_pct) / 100.0
            
            df_bt = df_raw_prices.copy()
            df_bt["Asset_Return"] = df_bt["Close"].pct_change().fillna(0.0)
            
            # Start walk-forward simulation after 20 days (to allow initial indicator compilation)
            start_idx = 20
            
            regimes = [ "Sideways" ] * start_idx
            exposures = [ 0.0 ] * start_idx
            active_exposures = [ 0.0 ] * start_idx
            strategy_returns = [ 0.0 ] * start_idx
            
            in_mean_reversion_trade = False
            in_position = False
            entry_price = 0.0
            max_allocation = position_size_pct / 100.0
            
            for i in range(start_idx, len(df_bt)):
                # 1. Walk-forward indicator generation (No Data Leakage!)
                # Slice historical data up to today (index i)
                df_slice = df_bt.iloc[:i+1]
                
                # Compute indicators on this historical window only
                ind_res = self.indicator_agent.run(df_slice)
                if not ind_res["success"]:
                    # Fallback to previous values on calc failure
                    regimes.append(regimes[-1] if regimes else "Sideways")
                    exposures.append(exposures[-1] if exposures else 0.0)
                    active_exposures.append(active_exposures[-1] if active_exposures else 0.0)
                    strategy_returns.append(0.0)
                    continue
                    
                latest_metrics = ind_res["latest"]
                df_slice_calc = ind_res["data"]
                latest_row = df_slice_calc.iloc[-1]
                
                # 2. Determine market regime
                regime_res = RegimeAgent.classify_rules_based(latest_metrics)
                regime = regime_res["regime"]
                regimes.append(regime)
                
                # 3. Determine target exposure decided today (for tomorrow)
                target_exposure = 0.0
                if regime == "Bull":
                    target_exposure = max_allocation
                elif regime == "Bear" or regime == "Crisis":
                    target_exposure = 0.0
                elif regime == "Sideways":
                    rsi = latest_metrics.get("RSI", 50.0)
                    if rsi < 35:
                        in_mean_reversion_trade = True
                    elif rsi > 65:
                        in_mean_reversion_trade = False
                    target_exposure = max_allocation if in_mean_reversion_trade else 0.0
                elif regime == "High Volatility":
                    ema20 = latest_metrics.get("EMA_20", latest_row["Close"])
                    close = latest_row["Close"]
                    target_exposure = (max_allocation * 0.5) if close > ema20 else 0.0
                
                exposures.append(target_exposure)
                
                # 4. Active exposure held today (shifted target exposure from yesterday)
                active_exp = exposures[i-1]
                active_exposures.append(active_exp)
                
                # 5. Evaluate transition costs and entry/exits
                was_in_position = in_position
                asset_return = float(df_bt.iloc[i]["Asset_Return"])
                strat_ret = active_exp * asset_return
                
                # Check for position entry trigger
                if active_exp > 0.0 and not in_position:
                    in_position = True
                    entry_price = float(df_bt.iloc[i-1]['Close'])
                    # Deduct entry transaction costs (commission + slippage)
                    strat_ret -= (active_exp * friction_fee)
                    
                # Check if stop-loss is triggered during today's intraday Low
                if in_position and stop_loss_pct > 0.0:
                    low_val = float(df_bt.iloc[i]["Low"])
                    drawdown = ((entry_price - low_val) / entry_price) * 100.0
                    
                    if drawdown >= stop_loss_pct:
                        # Stop loss triggered! Liquidate at the stop price
                        stop_price = entry_price * (1.0 - stop_loss_pct / 100.0)
                        prev_close = float(df_bt.iloc[i-1]['Close'])
                        # Adjust today's return to reflect stop out
                        strat_ret = active_exp * ((stop_price - prev_close) / prev_close)
                        # Deduct exit transaction costs (slippage + commission)
                        strat_ret -= (active_exp * friction_fee)
                        # Exit position
                        in_position = False
                        entry_price = 0.0
                        exposures[i] = 0.0  # Force tomorrow's target exposure to 0
                
                # If we exited the position by normal strategy rule (target exposure drops to 0)
                if in_position and target_exposure == 0.0:
                    # Deduct exit transaction costs
                    strat_ret -= (active_exp * friction_fee)
                    in_position = False
                    entry_price = 0.0
                    
                strategy_returns.append(strat_ret)
                
            # Fill vector columns
            df_bt["Regime"] = regimes
            df_bt["Active_Exposure"] = active_exposures
            df_bt["Strategy_Return"] = strategy_returns
            
            # Cumulative returns
            df_bt["Benchmark_Equity"] = (1 + df_bt["Asset_Return"]).cumprod()
            df_bt["Strategy_Equity"] = (1 + df_bt["Strategy_Return"]).cumprod()
            
            df_bt["Benchmark_CumReturn_Pct"] = (df_bt["Benchmark_Equity"] - 1.0) * 100
            df_bt["Strategy_CumReturn_Pct"] = (df_bt["Strategy_Equity"] - 1.0) * 100
            
            # 6. Performance calculations
            num_trading_days = len(df_bt)
            years = num_trading_days / 252.0
            
            strat_final_equity = float(df_bt["Strategy_Equity"].iloc[-1])
            bench_final_equity = float(df_bt["Benchmark_Equity"].iloc[-1])
            
            strat_ann_return = (strat_final_equity ** (1.0 / years) - 1.0) * 100 if strat_final_equity > 0 and years > 0 else 0.0
            bench_ann_return = (bench_final_equity ** (1.0 / years) - 1.0) * 100 if bench_final_equity > 0 and years > 0 else 0.0
            
            # Win Rate
            active_days = df_bt[df_bt["Active_Exposure"] != 0.0]
            win_rate = (len(active_days[active_days["Strategy_Return"] > 0]) / len(active_days)) * 100 if len(active_days) > 0 else 0.0
            bench_win_rate = (len(df_bt[df_bt["Asset_Return"] > 0]) / len(df_bt)) * 100 if len(df_bt) > 0 else 0.0
            
            # Drawdowns
            peaks_strat = df_bt["Strategy_Equity"].cummax()
            strat_max_dd = float(((df_bt["Strategy_Equity"] - peaks_strat) / peaks_strat).min()) * 100
            
            peaks_bench = df_bt["Benchmark_Equity"].cummax()
            bench_max_dd = float(((df_bt["Benchmark_Equity"] - peaks_bench) / peaks_bench).min()) * 100
            
            # Sharpe Ratios
            def calc_sharpe(returns_series):
                mean_ret = returns_series.mean()
                std_ret = returns_series.std()
                return float((mean_ret / std_ret) * np.sqrt(252)) if std_ret > 0 else 0.0
                
            strat_sharpe = calc_sharpe(df_bt["Strategy_Return"])
            bench_sharpe = calc_sharpe(df_bt["Asset_Return"])
            
            # 7. Absolute Alpha against S&P 500 Index Benchmark
            sp500_ann_return = 0.0
            try:
                # Map timeframe to valid yfinance codes
                yfinance_periods = {
                    "1 Month": "3mo",
                    "6 Months": "1y",
                    "1 Year": "2y",
                    "1mo": "3mo",
                    "6mo": "1y",
                    "1y": "2y"
                }
                yf_period = yfinance_periods.get(lookback_period, "2y")
                sp500_df = fetch_cached_prices("^GSPC", yf_period)
                if not sp500_df.empty:
                    sp500_df = sp500_df.reset_index()
                    sp500_df["SP_Return"] = sp500_df["Close"].pct_change().fillna(0.0)
                    sp500_final = (1 + sp500_df["SP_Return"]).cumprod().iloc[-1]
                    sp_years = len(sp500_df) / 252.0
                    sp500_ann_return = (sp500_final ** (1.0 / sp_years) - 1.0) * 100 if sp500_final > 0 and sp_years > 0 else 0.0
            except Exception as ex:
                logger.warning(f"Failed to compile S&P 500 relative benchmark return: {ex}")
                
            absolute_alpha = strat_ann_return - sp500_ann_return
            
            # Risk-free rate comparison (Standard 4.0% cash yield)
            risk_free_rate = 4.0
            excess_return = strat_ann_return - risk_free_rate
            
            metrics = {
                "strategy": {
                    "annual_return": round(strat_ann_return, 1),
                    "win_rate": round(win_rate, 1),
                    "max_drawdown": round(strat_max_dd, 1),
                    "sharpe_ratio": round(strat_sharpe, 2),
                    "total_return": round((strat_final_equity - 1.0) * 100, 1),
                    "alpha_vs_sp500": round(absolute_alpha, 1),
                    "excess_vs_rf": round(excess_return, 1)
                },
                "benchmark": {
                    "annual_return": round(bench_ann_return, 1),
                    "win_rate": round(bench_win_rate, 1),
                    "max_drawdown": round(bench_max_dd, 1),
                    "sharpe_ratio": round(bench_sharpe, 2),
                    "total_return": round((bench_final_equity - 1.0) * 100, 1),
                    "alpha_vs_sp500": 0.0,
                    "excess_vs_rf": round(bench_ann_return - risk_free_rate, 1)
                }
            }
            
            equity_curve_df = df_bt[[
                "Date", "Close", "Regime", "Active_Exposure", 
                "Benchmark_CumReturn_Pct", "Strategy_CumReturn_Pct"
            ]].copy()
            
            output = BacktestAgentOutput(
                success=True,
                message="Walk-forward simulation successfully completed with transaction friction.",
                metrics=metrics,
                equity_curve=equity_curve_df
            )
            return output.dict()
            
        except Exception as e:
            logger.exception("Error during Walk-Forward Strategy Backtesting simulation.")
            output = BacktestAgentOutput(
                success=False,
                message=f"Backtesting error: {str(e)}",
                metrics={},
                equity_curve=pd.DataFrame()
            )
            return output.dict()
