import logging

logger = logging.getLogger(__name__)

STRATEGY_MAP = {
    "Bull": {
        "strategy": "Trend Following",
        "description": "Capitalizes on strong upward momentum. This strategy enters long positions on technical breakouts and structural uptrends, trailing stops behind the price to capture maximum gains.",
        "guidelines": [
            "Maintain full target position size (e.g., 100% allocation).",
            "Enter on breakout above 20-day highs or pullbacks to 20-day EMA.",
            "Use a trailing stop set at the 20-day SMA or 2.5x ATR (Average True Range).",
            "Avoid short-selling or hedging; maximize long exposure."
        ]
    },
    "Bear": {
        "strategy": "Defensive / Short",
        "description": "Designed for down-trending markets. Focuses on capital preservation by shorting weak sectors or maintaining defensive inverse positions while setting tight stop-losses.",
        "guidelines": [
            "Reduce standard equity exposure significantly.",
            "Utilize inverse ETFs or selective short positions on rallies back to the 50-day EMA.",
            "Set tight protective stop losses on shorts just above recent swing highs.",
            "Prioritize highly liquid, low-beta sector holdings (Utilities, Staples) if remaining long."
        ]
    },
    "Sideways": {
        "strategy": "Mean Reversion",
        "description": "Exploits range-bound trading behavior. It buys when the asset is oversold (near support levels / low RSI) and sells/shorts when the asset is overbought (near resistance / high RSI).",
        "guidelines": [
            "Identify clear horizontal support and resistance channels.",
            "Buy on RSI dips below 30; Sell or go short on RSI rallies above 70.",
            "Utilize Bollinger Bands: Buy at the lower band, sell at the upper band.",
            "Take profits quickly at the range midline; do not expect extended trends."
        ]
    },
    "High Volatility": {
        "strategy": "Scalping",
        "description": "Adapts to rapid, bi-directional price swings. Avoids overnight risk and prioritizes small, frequent gains using fast moving average crossovers and intraday indicators.",
        "guidelines": [
            "Use intraday charts (e.g., 5-minute or 15-minute) for execution.",
            "Trade small position sizes to manage risk against sudden news-driven spikes.",
            "Utilize fast EMA crossovers (e.g., 5 EMA crossing 13 EMA) for trade entries.",
            "Close all or most positions before the daily market close (strictly avoid overnight risk)."
        ]
    },
    "Crisis": {
        "strategy": "Stay in Cash",
        "description": "Prioritizes absolute capital preservation during market crashes. Liquidates active trading positions and waits in cash or ultra-safe short-term treasury bills until conditions stabilize.",
        "guidelines": [
            "Liquidate all long speculative holdings immediately.",
            "Hold 100% of the trading capital in cash, cash equivalents, or high-yield money market funds.",
            "Do not try to 'catch the falling knife' (buying during rapid cascades).",
            "Wait for a documented reduction in volatility (e.g. Volatility drops below 30%) before re-engaging."
        ]
    }
}

class StrategyAgent:
    """
    Strategy Agent: Maps detected market regimes to optimal trading strategies
    and provides detailed execution guidelines.
    """
    def __init__(self):
        pass

    def run(self, regime: str) -> dict:
        """
        Retrieves the recommended strategy and guidelines based on the market regime.
        
        Args:
            regime (str): The classified market regime (Bull, Bear, Sideways, High Volatility, Crisis)
            
        Returns:
            dict: {
                "success": bool,
                "strategy": str,
                "description": str,
                "guidelines": list
            }
        """
        logger.info(f"StrategyAgent selecting strategy for regime: {regime}")
        
        # Strip any formatting/emojis from the regime string
        clean_regime = regime.replace("🟢", "").replace("🔴", "").replace("🟡", "").replace("🟠", "").replace("⚫", "").strip()
        
        strat_details = STRATEGY_MAP.get(clean_regime)
        if not strat_details:
            # Safe fallback if regime is unknown
            logger.warning(f"StrategyAgent: Unknown regime '{regime}'. Falling back to Sideways strategy.")
            strat_details = STRATEGY_MAP["Sideways"]
            
        from agents.schemas import StrategyAgentOutput
        output = StrategyAgentOutput(
            success=True,
            regime=clean_regime,
            strategy=strat_details["strategy"],
            description=strat_details["description"],
            guidelines=strat_details["guidelines"]
        )
        return output.dict()
