import pandas as pd
import numpy as np
import logging
from agents.schemas import IndicatorAgentOutput

logger = logging.getLogger(__name__)

class IndicatorAgent:
    """
    Indicator Agent: Responsible for calculating technical indicators on stock data.
    Indicators: RSI, MACD, SMAs (20, 50, 200), EMAs (20, 50), ADX, Volatility, and ATR.
    """
    def __init__(self):
        pass

    def run(self, df: pd.DataFrame) -> dict:
        """
        Calculates all indicators on the input DataFrame.
        
        Args:
            df (pd.DataFrame): Dataframe with 'Open', 'High', 'Low', 'Close', 'Volume'
            
        Returns:
            dict: validated dict of IndicatorAgentOutput schema
        """
        logger.info("IndicatorAgent running on stock data.")
        if df is None or df.empty or len(df) < 5:
            output = IndicatorAgentOutput(
                success=False,
                message="Insufficient data to calculate indicators (minimum 5 periods required).",
                data=df,
                latest={}
            )
            return output.dict()
        
        try:
            df_calc = df.copy()
            close = df_calc['Close']
            high = df_calc['High']
            low = df_calc['Low']
            
            # --- 1. Moving Averages & EMAs ---
            df_calc['SMA_20'] = close.rolling(window=min(20, len(df_calc))).mean()
            df_calc['SMA_50'] = close.rolling(window=min(50, len(df_calc))).mean()
            df_calc['SMA_200'] = close.rolling(window=min(200, len(df_calc))).mean()
            
            df_calc['EMA_12'] = close.ewm(span=min(12, len(df_calc)), adjust=False).mean()
            df_calc['EMA_20'] = close.ewm(span=min(20, len(df_calc)), adjust=False).mean()
            df_calc['EMA_26'] = close.ewm(span=min(26, len(df_calc)), adjust=False).mean()
            df_calc['EMA_50'] = close.ewm(span=min(50, len(df_calc)), adjust=False).mean()
            
            # --- 2. RSI (14) ---
            delta = close.diff()
            gain = (delta.where(delta > 0, 0))
            loss = (-delta.where(delta < 0, 0))
            
            # Use Wilder's EMA for smoothing
            avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
            avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
            
            rs = avg_gain / avg_loss.replace(0, np.nan)
            df_calc['RSI_14'] = 100 - (100 / (1 + rs))
            # Fill first few rows where RSI is NaN with standard 50
            df_calc['RSI_14'] = df_calc['RSI_14'].fillna(50)
            
            # --- 3. MACD (12, 26, 9) ---
            df_calc['MACD_Line'] = df_calc['EMA_12'] - df_calc['EMA_26']
            df_calc['MACD_Signal'] = df_calc['MACD_Line'].ewm(span=min(9, len(df_calc)), adjust=False).mean()
            df_calc['MACD_Hist'] = df_calc['MACD_Line'] - df_calc['MACD_Signal']
            
            # --- 4. ADX (14) & ATR (14) ---
            # TR = max(H-L, |H-C_prev|, |L-C_prev|)
            prev_close = close.shift(1)
            tr1 = high - low
            tr2 = (high - prev_close).abs()
            tr3 = (low - prev_close).abs()
            tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            
            # Save ATR
            df_calc['ATR_14'] = tr.ewm(alpha=1/14, adjust=False).mean().fillna(high - low)
            df_calc['TR'] = tr
            
            # +DM, -DM
            up_move = high.diff()
            down_move = low.diff().multiply(-1)
            
            plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
            minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
            
            # Smooth DM and TR using Wilder's EMA
            tr_smoothed = tr.ewm(alpha=1/14, adjust=False).mean()
            plus_dm_smoothed = pd.Series(plus_dm).ewm(alpha=1/14, adjust=False).mean()
            minus_dm_smoothed = pd.Series(minus_dm).ewm(alpha=1/14, adjust=False).mean()
            
            plus_di = 100 * (plus_dm_smoothed / tr_smoothed.replace(0, np.nan))
            minus_di = 100 * (minus_dm_smoothed / tr_smoothed.replace(0, np.nan))
            
            dx = 100 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
            df_calc['ADX_14'] = dx.ewm(alpha=1/14, adjust=False).mean().fillna(20)
            
            # --- 5. Volatility (Annualized standard deviation of daily returns) ---
            # Annualized 20-day rolling volatility
            daily_returns = close.pct_change()
            df_calc['Daily_Return'] = daily_returns
            df_calc['Volatility_20d'] = daily_returns.rolling(window=20).std() * np.sqrt(252) * 100
            # Backfill initial NaN values with historical standard dev
            full_std = daily_returns.std() * np.sqrt(252) * 100
            df_calc['Volatility_20d'] = df_calc['Volatility_20d'].fillna(full_std if not np.isnan(full_std) else 0.0)
            
            # Clean up intermediate cols
            if 'TR' in df_calc.columns:
                df_calc = df_calc.drop(columns=['TR'])
                
            # --- 6. Extract Latest Metrics ---
            latest_idx = df_calc.index[-1]
            latest_row = df_calc.loc[latest_idx]
            
            latest_close = float(latest_row['Close'])
            latest_rsi = float(latest_row['RSI_14'])
            latest_macd = float(latest_row['MACD_Line'])
            latest_macd_sig = float(latest_row['MACD_Signal'])
            latest_macd_hist = float(latest_row['MACD_Hist'])
            latest_adx = float(latest_row['ADX_14'])
            latest_vol = float(latest_row['Volatility_20d'])
            latest_atr = float(latest_row['ATR_14']) if not np.isnan(latest_row['ATR_14']) else (latest_close * 0.02)
            
            # Moving averages comparisons
            sma20 = float(latest_row['SMA_20']) if not np.isnan(latest_row['SMA_20']) else latest_close
            sma50 = float(latest_row['SMA_50']) if not np.isnan(latest_row['SMA_50']) else latest_close
            sma200 = float(latest_row['SMA_200']) if not np.isnan(latest_row['SMA_200']) else latest_close
            
            ema20 = float(latest_row['EMA_20']) if not np.isnan(latest_row['EMA_20']) else latest_close
            ema50 = float(latest_row['EMA_50']) if not np.isnan(latest_row['EMA_50']) else latest_close
            
            # Interpret Volatility Category
            vol_label = "Medium"
            if latest_vol < 15.0:
                vol_label = "Low"
            elif latest_vol > 35.0:
                vol_label = "High"
                
            # Interpret MACD Sign
            macd_label = "Positive" if latest_macd_hist > 0 else "Negative"
            
            # Trend context
            trend_context = "Neutral"
            if latest_close > sma50 and sma50 > sma200:
                trend_context = "Strong Uptrend"
            elif latest_close > sma50:
                trend_context = "Uptrend"
            elif latest_close < sma50 and sma50 < sma200:
                trend_context = "Strong Downtrend"
            elif latest_close < sma50:
                trend_context = "Downtrend"
                
            latest_metrics = {
                "Close": round(latest_close, 2),
                "RSI": round(latest_rsi, 1),
                "RSI_Status": "Overbought" if latest_rsi > 70 else ("Oversold" if latest_rsi < 30 else "Neutral"),
                "MACD": round(latest_macd_hist, 4),
                "MACD_Status": macd_label,
                "ADX": round(latest_adx, 1),
                "ADX_Status": "Strong Trend" if latest_adx > 25 else "Weak/No Trend",
                "Volatility": round(latest_vol, 1),
                "Volatility_Status": vol_label,
                "SMA_20": round(sma20, 2),
                "SMA_50": round(sma50, 2),
                "SMA_200": round(sma200, 2),
                "EMA_20": round(ema20, 2),
                "EMA_50": round(ema50, 2),
                "ATR": round(latest_atr, 2),
                "Trend_Context": trend_context
            }
            
            output = IndicatorAgentOutput(
                success=True,
                message="Technical indicators computed successfully.",
                data=df_calc,
                latest=latest_metrics
            )
            return output.dict()
            
        except Exception as e:
            logger.exception("Error calculating technical indicators.")
            output = IndicatorAgentOutput(
                success=False,
                message=f"Failed to calculate indicators: {str(e)}",
                data=df,
                latest={}
            )
            return output.dict()
