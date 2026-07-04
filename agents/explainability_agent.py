import os
import logging
import google.generativeai as genai
import json

logger = logging.getLogger(__name__)

class ExplainabilityAgent:
    """
    Explainability Agent: Explains why the specific market regime, strategy,
    and risk parameters were selected. Outputs structured bullet points for
    regime triggers, strategy reasons, and final actionable recommendations.
    """
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY")
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model_name = "gemini-1.5-flash"
            logger.info("ExplainabilityAgent: Gemini API configured.")
        else:
            logger.warning("ExplainabilityAgent: GEMINI_API_KEY not found. Using rules-based generator.")

    def _generate_fallback_explainability(self, ticker: str, regime: str, indicators: dict, sentiment: dict, strategy: dict, risk: dict) -> dict:
        """
        Generates structured bullets based on technical indicator and sentiment data.
        Returns a dictionary with regime_bullets, strategy_bullets, and recommendation_bullets.
        """
        close = indicators.get("Close", 0.0)
        rsi = indicators.get("RSI", 50.0)
        adx = indicators.get("ADX", 20.0)
        vol = indicators.get("Volatility", 20.0)
        sma50 = indicators.get("SMA_50", 0.0)
        sma200 = indicators.get("SMA_200", 0.0)
        macd_status = indicators.get("MACD_Status", "Neutral")
        sentiment_label = sentiment.get("sentiment", "Neutral")
        sentiment_score = sentiment.get("sentiment_score", 0.0)
        
        stop_loss = risk.get("stop_loss_pct", 5.0)
        pos_size = risk.get("position_size_pct", 10.0)
        strategy_name = strategy.get("strategy", "Mean Reversion")
        
        regime_bullets = []
        strategy_bullets = []
        rec_bullets = []
        
        # 1. CRISIS
        if regime == "Crisis":
            regime_bullets = [
                f"✓ Extreme annualized volatility ({vol:.1f}%) matches historical panic states.",
                f"✓ Price trades far below SMA 50 (${close:.2f} < ${sma50:.2f}), confirming severe downtrend.",
                f"✓ News sentiment is heavily bearish ({sentiment_label}, Score: {sentiment_score:+.2f}).",
                "✓ Oversold technical indicators reflect panic liquidations."
            ]
            strategy_bullets = [
                "✓ Crash dynamics override standard technical indicator accuracy.",
                "✓ spec-buying during cascades ('catching the knife') presents unfavorable risk.",
                "✓ Capital preservation is the highest priority."
            ]
            rec_bullets = [
                "📌 Executive Recommendation: Liquidate speculative long positions immediately.",
                "📌 Risk Mandate: Hold 100% of trading capital in Cash/Short-term Bills.",
                "📌 Sizing limits: 0% speculative position exposure.",
                "📌 Re-entry: Wait for Volatility to fall below 30% before trading."
            ]
            
        # 2. HIGH VOLATILITY
        elif regime == "High Volatility":
            regime_bullets = [
                f"✓ Volatility is highly elevated at {vol:.1f}%, indicating massive daily price swings.",
                f"✓ Price is crossing SMA 50 frequently, indicating no structural trend direction.",
                f"✓ MACD is showing rapid crossover whip-saws, signaling trend instability.",
                f"✓ News sentiment is highly mixed and headline risk is elevated."
            ]
            strategy_bullets = [
                "✓ Massive ranges increase the likelihood of stop-outs on standard multi-day trades.",
                "✓ Rapid intraday reversals favor quick scalps over short-term trends.",
                "✓ Eliminating overnight risk shields capital from morning gap-downs."
            ]
            rec_bullets = [
                "📌 Executive Recommendation: Strictly avoid holding positions overnight.",
                f"📌 Position Sizing: Reduce standard size to {pos_size}% to absorb volatility.",
                f"📌 Stop Loss: Set wider protective stops at {stop_loss}% to prevent whip-saws.",
                "📌 Execution: Focus on fast EMA crossovers on 15-minute charts."
            ]
            
        # 3. BULL
        elif regime == "Bull":
            regime_bullets = [
                f"✓ Structural uptrend is intact with Price > SMA 50 > SMA 200 (${close:.2f} > ${sma50:.2f} > ${sma200:.2f}).",
                f"✓ RSI is in a constructive momentum zone ({rsi:.1f}), showing no immediate exhaustion.",
                f"✓ MACD Histogram is {macd_status}, indicating sustained buying pressure.",
                f"✓ News sentiment is supportive ({sentiment_label}, Score: {sentiment_score:+.2f})."
            ]
            strategy_bullets = [
                "✓ Stable uptrend dynamics favor buying breakouts and riding momentum.",
                "✓ Moderate volatility allows tight trailing stops to lock in profits.",
                "✓ Pullbacks to key moving averages offer high-probability entry setups."
            ]
            rec_bullets = [
                "📌 Executive Recommendation: Maintain long exposure with high conviction.",
                f"📌 Position Sizing: Allocate target sizing of {pos_size}% of total capital.",
                f"📌 Trade Safety: Trail a protective stop-loss at {stop_loss}% behind the price.",
                "📌 Setup: Buy breakouts above 20-day highs or touches of the 20-day EMA."
            ]
            
        # 4. BEAR
        elif regime == "Bear":
            regime_bullets = [
                f"✓ Structural downtrend confirmed with Price < SMA 50 < SMA 200 (${close:.2f} < ${sma50:.2f} < ${sma200:.2f}).",
                f"✓ RSI is weak at {rsi:.1f}, indicating dominant distribution over accumulation.",
                f"✓ MACD is bearish ({macd_status}), indicating accelerating downward momentum.",
                f"✓ News sentiment is net bearish ({sentiment_label}, Score: {sentiment_score:+.2f})."
            ]
            strategy_bullets = [
                "✓ Downtrend structures make standard buy-and-hold strategies unprofitable.",
                "✓ rallies are typically short-lived and prone to sudden selling pressure.",
                "✓ Selling short or buying inverse ETFs offers a positive mathematical edge."
            ]
            rec_bullets = [
                "📌 Executive Recommendation: Focus on capital preservation and defensive assets.",
                f"📌 Stop Loss: Set protective stop-losses at {stop_loss}% above entries.",
                f"📌 Sizing: Restrict long exposure to a defensive {pos_size}% allocation.",
                "📌 Setup: Sell short on rallies back to the declining 50-day SMA."
            ]
            
        # 5. SIDEWAYS (Mean Reverting)
        else:
            regime_bullets = [
                f"✓ Trend strength is weak with ADX at {adx:.1f}, indicating lack of direction.",
                f"✓ Price is consolidating near the flat 50-day moving average (${sma50:.2f}).",
                f"✓ RSI is neutral at {rsi:.1f}, reflecting a balanced supply/demand equilibrium.",
                f"✓ News sentiment is neutral/calm ({sentiment_label}, Score: {sentiment_score:+.2f})."
            ]
            strategy_bullets = [
                "✓ Trend-following signals generate false breakouts in range-bound markets.",
                "✓ clear support and resistance channels create predictable turning points.",
                "✓ Buying near horizontal support and selling near resistance offers high win-rates."
            ]
            rec_bullets = [
                "📌 Executive Recommendation: Buy the range boundaries; do not chase breakouts.",
                f"📌 Position Sizing: Allocate moderate sizing of {pos_size}% of capital.",
                f"📌 Stop Loss: Set tight stop-losses of {stop_loss}% just outside range extremes.",
                "📌 Strategy: Buy when RSI drops below 35; take profit when RSI exceeds 65."
            ]
            
        summary = f"MarketMind AI classified '{ticker}' in a {regime} Market Regime with {risk.get('risk_score')} risk parameters. This is driven by price trading {'above' if close > sma50 else 'below'} the 50-day SMA, volatility of {vol:.1f}%, and {sentiment_label} news sentiment. Under these conditions, the {strategy_name} strategy is recommended."
        
        return {
            "summary": summary,
            "regime_bullets": regime_bullets,
            "strategy_bullets": strategy_bullets,
            "recommendation_bullets": rec_bullets
        }

    def run(self, ticker: str, regime: str, indicators: dict, sentiment: dict, strategy: dict, risk: dict) -> dict:
        """
        Generates the explanation payload.
        
        Args:
            ticker (str): Ticker symbol
            regime (str): Classified market regime
            indicators (dict): Latest technical indicators
            sentiment (dict): News sentiment
            strategy (dict): Recommended strategy details
            risk (dict): Recommended risk parameters
            
        Returns:
            dict: {
                "success": bool,
                "summary": str (paragraph summary),
                "regime_bullets": list (why this regime),
                "strategy_bullets": list (why this strategy),
                "recommendation_bullets": list (actionable checklist)
            }
        """
        logger.info(f"ExplainabilityAgent running explanation for {ticker} - Regime: {regime}")
        
        # Clean regime name
        clean_regime = regime.replace("🟢", "").replace("🔴", "").replace("🟡", "").replace("🟠", "").replace("⚫", "").strip()
        
        # Generate the high-quality rules-based fallback first
        fallback = self._generate_fallback_explainability(ticker, clean_regime, indicators, sentiment, strategy, risk)
        
        if not self.api_key:
            return {
                "success": True,
                "summary": fallback["summary"],
                "regime_bullets": fallback["regime_bullets"],
                "strategy_bullets": fallback["strategy_bullets"],
                "recommendation_bullets": fallback["recommendation_bullets"]
            }
            
        try:
            # Let's ask Gemini to write a high-level summary and provide the exact three sets of bullets
            context = f"""
            Ticker: {ticker}
            Regime: {clean_regime}
            Strategy: {strategy.get('strategy')}
            Risk Rating: {risk.get('risk_score')}
            Stop Loss: {risk.get('stop_loss_pct')}%
            Position Size: {risk.get('position_size_pct')}%
            
            Technical Indicators:
            - Price: {indicators.get('Close')}
            - RSI: {indicators.get('RSI')} ({indicators.get('RSI_Status')})
            - MACD Hist: {indicators.get('MACD')} ({indicators.get('MACD_Status')})
            - ADX: {indicators.get('ADX')} ({indicators.get('ADX_Status')})
            - Volatility: {indicators.get('Volatility')}% ({indicators.get('Volatility_Status')})
            - SMA 50: {indicators.get('SMA_50')}
            - SMA 200: {indicators.get('SMA_200')}
            
            Sentiment:
            - Net Sentiment: {sentiment.get('sentiment')} (Score: {sentiment.get('sentiment_score')})
            - Sentiment Reason: {sentiment.get('reasoning')}
            """
            
            prompt = f"""
            You are an Explainability Agent for an AI trading system. 
            Explain why the '{clean_regime}' Market Regime and the '{strategy.get('strategy')}' strategy were selected for '{ticker}' based on the provided technical indicators and sentiment.
            
            Data Context:
            {context}
            
            Provide your response in JSON format with four fields:
            1. "summary": A professional, fluid 2-3 sentence paragraph summarizing the decision reasoning from a financial analyst's perspective.
            2. "regime_bullets": A list of exactly 4 key bullets (each starting with '✓') explaining "Why this market regime?". Detail how specific indicator thresholds support this regime classification.
            3. "strategy_bullets": A list of exactly 3-4 key bullets (each starting with '✓') explaining "Why this strategy?". Explain why this strategy is mathematically/tactically superior to other strategies under this regime.
            4. "recommendation_bullets": A list of exactly 4 actionable bullets (each starting with '📌') summarizing the overall AI allocation and risk guidance (e.g. Recommended stop-loss level, maximum capital sizing, holding timeline advice).
            
            Return ONLY the valid JSON object.
            """
            
            model = genai.GenerativeModel(self.model_name)
            response = model.generate_content(prompt)
            
            res_text = response.text.strip()
            if res_text.startswith("```json"):
                res_text = res_text[7:]
            if res_text.endswith("```"):
                res_text = res_text[:-3]
            res_text = res_text.strip()
            
            explanation = json.loads(res_text)
            
            return {
                "success": True,
                "summary": explanation.get("summary", fallback["summary"]),
                "regime_bullets": explanation.get("regime_bullets", fallback["regime_bullets"]),
                "strategy_bullets": explanation.get("strategy_bullets", fallback["strategy_bullets"]),
                "recommendation_bullets": explanation.get("recommendation_bullets", fallback["recommendation_bullets"])
            }
            
        except Exception as e:
            logger.exception("ExplainabilityAgent: Gemini failed to generate explanation. Falling back.")
            return {
                "success": True,
                "summary": fallback["summary"],
                "regime_bullets": fallback["regime_bullets"],
                "strategy_bullets": fallback["strategy_bullets"],
                "recommendation_bullets": fallback["recommendation_bullets"]
            }
