import yfinance as yf
import pandas as pd
import logging
import streamlit as st
from agents.schemas import DataAgentOutput

logger = logging.getLogger(__name__)

# Dictionary to map user-friendly index/stock names to standard Yahoo Finance tickers
TICKER_MAP = {
    "TESLA": "TSLA",
    "APPLE": "AAPL",
    "NIFTY": "^NSEI",
    "NIFTY 50": "^NSEI",
    "S&P 500": "^GSPC",
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC",
    "DOW JONES": "^DJI",
    "BITCOIN": "BTC-USD",
    "BTC": "BTC-USD",
    "ETHER": "ETH-USD",
    "ETHEREUM": "ETH-USD",
    "ETH": "ETH-USD",
    "DOGECOIN": "DOGE-USD",
    "DOGE": "DOGE-USD",
    "SOLANA": "SOL-USD",
    "SOL": "SOL-USD",
    "XRP": "XRP-USD",
    "RIPPLE": "XRP-USD"
}

# Translate user selection to buffered yfinance periods to ensure indicators compile fully
PERIOD_MAP = {
    "1 Month": "3mo",
    "6 Months": "1y",
    "1 Year": "2y",
    "1mo": "3mo",
    "6mo": "1y",
    "1y": "2y"
}

@st.cache_data(ttl=30, show_spinner=False)
def fetch_cached_prices(ticker_symbol: str, period_symbol: str) -> pd.DataFrame:
    """
    Separate cached helper function to download history.
    """
    logger.info(f"DataAgent: Fetching yfinance data for {ticker_symbol} ({period_symbol}) - CACHE MISS")
    ticker = yf.Ticker(ticker_symbol)
    df = ticker.history(period=period_symbol)
    return df

class DataAgent:
    """
    Data Agent: Responsible for downloading historical stock/index price data.
    Downloads buffered historical data to allow indicator convergence, caching requests.
    """
    def __init__(self):
        pass

    def run(self, stock_input: str, period_input: str) -> dict:
        """
        Executes the data fetching process.
        
        Args:
            stock_input (str): The stock ticker or common name (e.g. 'Tesla')
            period_input (str): Timeframe (e.g. '1 Month', '6 Months', '1 Year')
            
        Returns:
            dict: validated dict of DataAgentOutput schema
        """
        logger.info(f"DataAgent triggered with stock_input: {stock_input}, period_input: {period_input}")
        
        # 1. Ticker translation
        clean_stock = str(stock_input).strip().upper()
        ticker_symbol = TICKER_MAP.get(clean_stock, clean_stock)
        
        # 2. Period translation (using buffered lookbacks)
        period_symbol = PERIOD_MAP.get(period_input, "2y")
        
        try:
            df = fetch_cached_prices(ticker_symbol, period_symbol)
            
            if df.empty:
                output = DataAgentOutput(
                    success=False,
                    message=f"No data found for ticker '{ticker_symbol}'. It might be invalid or delisted.",
                    ticker=ticker_symbol,
                    data=None
                )
                return output.dict()
            
            # Format and clean dataframe index
            df = df.reset_index()
            if df['Date'].dt.tz is not None:
                df['Date'] = df['Date'].dt.tz_localize(None)
            
            # Ensure standard OHLCV columns exist
            required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
            for col in required_cols:
                if col not in df.columns:
                    raise ValueError(f"Missing required column '{col}' from downloaded dataset.")
            
            df_cleaned = df[required_cols].copy()
            
            output = DataAgentOutput(
                success=True,
                message=f"Successfully downloaded {len(df_cleaned)} rows of buffered data for {ticker_symbol}.",
                ticker=ticker_symbol,
                data=df_cleaned
            )
            return output.dict()
            
        except Exception as e:
            logger.exception(f"Error downloading data for ticker {ticker_symbol}")
            output = DataAgentOutput(
                success=False,
                message=f"Error occurred during download: {str(e)}",
                ticker=ticker_symbol,
                data=None
            )
            return output.dict()
