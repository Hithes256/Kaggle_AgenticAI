import os
import logging
import google.generativeai as genai
import json

logger = logging.getLogger(__name__)

class RegimeAgent:
    """
    Market Regime Agent: Responsible for classifying the current market regime
    (Bull, Bear, Sideways, High Volatility, Crisis) with confidence level.
    Uses Gemini API with technical indicators and sentiment, falling back to a rule-based classifier.
    """
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY")
        if self.api_key:
            genai.configure(api_key=self.api_key)
            self.model_name = "gemini-1.5-flash"
            logger.info("RegimeAgent: Gemini API configured successfully.")
        else:
            logger.warning("RegimeAgent: GEMINI_API_KEY not found. Using rule-based fallback.")

    @staticmethod
    def classify_rules_based(metrics: dict) -> dict:
        """
        Pure python rules-based regime classifier.
        Used as a fallback for the live agent AND as the primary engine for the Backtest Agent.
        
        Args:
            metrics (dict): Dictionary of latest indicators (Close, RSI, MACD, ADX, Volatility, SMA, EMA, etc.)
            
        Returns:
            dict: {
                "regime": str,
                "confidence": int (0-100),
                "reasoning": str
            }
        """
        close = metrics.get("Close", 0.0)
        rsi = metrics.get("RSI", 50.0)
        adx = metrics.get("ADX", 20.0)
        vol = metrics.get("Volatility", 20.0)
        sma50 = metrics.get("SMA_50", close)
        sma200 = metrics.get("SMA_200", close)
        macd_status = metrics.get("MACD_Status", "Neutral")
        sentiment_score = metrics.get("Sentiment_Score", 0.0) # from news agent, defaults to 0
        
        # 1. CRISIS
        # Extreme volatility, deep downtrend, highly negative sentiment or extreme overbought/oversold crash
        if vol > 45.0 and close < sma50 and (sentiment_score < -0.3 or rsi < 25):
            return {
                "regime": "Crisis",
                "confidence": min(100, int(70 + (vol - 45) + abs(sentiment_score)*30)),
                "reasoning": f"Crisis regime detected due to extreme annualized volatility ({vol:.1f}%), a deep price downtrend, and highly bearish market sentiment."
            }
            
        # 2. HIGH VOLATILITY
        # Very high volatility, but trend can be mixed
        if vol > 35.0:
            return {
                "regime": "High Volatility",
                "confidence": min(100, int(75 + (vol - 35) * 1.5)),
                "reasoning": f"High Volatility regime detected. Annualized price fluctuations are elevated ({vol:.1f}%), suggesting erratic swings and directionless noise."
            }
            
        # 3. BULL (Uptrend)
        # Price above MAs, positive sentiment, MACD positive, strong trend
        if close > sma50 and sma50 >= sma200:
            confidence = 65
            factors = []
            if sentiment_score > 0.1:
                confidence += 15
                factors.append("positive sentiment")
            if rsi > 50 and rsi < 70:
                confidence += 10
                factors.append("healthy RSI")
            if macd_status == "Positive":
                confidence += 10
                factors.append("bullish MACD histogram")
            
            return {
                "regime": "Bull",
                "confidence": min(95, confidence),
                "reasoning": f"Bull Market confirmed by structural uptrend (Price > SMA50 > SMA200) supported by " + (", ".join(factors) if factors else "general trend dynamics") + "."
            }
            
        # 4. BEAR (Downtrend)
        # Price below MAs, weak RSI, negative sentiment
        if close < sma50 and sma50 <= sma200:
            confidence = 65
            factors = []
            if sentiment_score < -0.1:
                confidence += 15
                factors.append("bearish news sentiment")
            if rsi < 45:
                confidence += 10
                factors.append("weak relative strength")
            if macd_status == "Negative":
                confidence += 10
                factors.append("bearish MACD momentum")
                
            return {
                "regime": "Bear",
                "confidence": min(95, confidence),
                "reasoning": f"Bear Market detected with structural downtrend (Price < SMA50 < SMA200) reinforced by " + (", ".join(factors) if factors else "bearish technical readings") + "."
            }
            
        # 5. SIDEWAYS (Mean Reverting / Range-bound)
        # Weak ADX, price crossing SMA50, neutral sentiment
        if adx < 22 or (sma50 * 0.95 <= close <= sma50 * 1.05):
            confidence = 60
            if adx < 18:
                confidence += 20
            if -0.1 <= sentiment_score <= 0.1:
                confidence += 10
                
            return {
                "regime": "Sideways",
                "confidence": min(90, confidence),
                "reasoning": f"Sideways/Range-bound regime detected. Trend strength is weak (ADX = {adx:.1f}) and price is consolidating near major moving averages."
            }
            
        # Fallback default: Bull or Bear based on price vs SMA50
        if close >= sma50:
            return {
                "regime": "Bull",
                "confidence": 55,
                "reasoning": "Slight upward bias based on price trading above the 50-day moving average."
            }
        else:
            return {
                "regime": "Bear",
                "confidence": 55,
                "reasoning": "Slight downward bias based on price trading below the 50-day moving average."
            }

    def run(self, ticker: str, indicators: dict, sentiment: dict) -> dict:
        """
        Executes regime classification combining indicators and sentiment.
        
        Args:
            ticker (str): Stock ticker
            indicators (dict): Latest technical indicators from IndicatorAgent
            sentiment (dict): News sentiment output from NewsAgent
            
        Returns:
            dict: {
                "success": bool,
                "regime": str (Bull/Bear/Sideways/High Volatility/Crisis),
                "confidence": int (0-100),
                "reasoning": str
            }
        """
        logger.info(f"RegimeAgent classifying for {ticker}")
        
        # Prepare inputs
        metrics = indicators.copy()
        metrics["Sentiment_Score"] = sentiment.get("sentiment_score", 0.0)
        metrics["Sentiment"] = sentiment.get("sentiment", "Neutral")
        metrics["News_Reasoning"] = sentiment.get("reasoning", "")
        
        # If Gemini API Key is not set, run local rule-based classifier immediately
        if not self.api_key:
            res = self.classify_rules_based(metrics)
            return {
                "success": True,
                "regime": res["regime"],
                "confidence": res["confidence"],
                "reasoning": res["reasoning"] + " (Calculated via rules-based agent)"
            }
            
        try:
            # Format a clear, detailed data block for the LLM
            data_context = f"""
            Stock Ticker: {ticker}
            Latest Price: {metrics.get('Close')}
            RSI (14): {metrics.get('RSI')} ({metrics.get('RSI_Status')})
            MACD Histogram: {metrics.get('MACD')} ({metrics.get('MACD_Status')})
            ADX (14): {metrics.get('ADX')} ({metrics.get('ADX_Status')})
            Annual Volatility: {metrics.get('Volatility')}% ({metrics.get('Volatility_Status')})
            SMA 20: {metrics.get('SMA_20')}
            SMA 50: {metrics.get('SMA_50')}
            SMA 200: {metrics.get('SMA_200')}
            Trend Context: {metrics.get('Trend_Context')}
            
            News Sentiment: {metrics.get('Sentiment')} (Score: {metrics.get('Sentiment_Score')})
            News Context Summary: {metrics.get('News_Reasoning')}
            """
            
            prompt = f"""
            You are a Senior Financial Market Regime Classification Agent.
            Your task is to analyze the technical indicators and news sentiment details, and classify the current market regime for '{ticker}'.
            
            Options for Market Regime:
            - "Bull" (Strong structural uptrend, positive indicator alignment, positive/neutral news)
            - "Bear" (Structural downtrend, weak indicator alignment, negative/neutral news)
            - "Sideways" (Consolidating, flat/ranging, low trend strength ADX, neutral indicators)
            - "High Volatility" (High price variance, conflicting indicators, whip-saw action)
            - "Crisis" (Severe downward acceleration, extreme volatility, heavily bearish news)
            
            Data Context:
            {data_context}
            
            Provide your response in JSON format with three fields:
            1. "regime": must be exactly one of "Bull", "Bear", "Sideways", "High Volatility", "Crisis"
            2. "confidence": an integer between 0 and 100 representing your degree of confidence.
            3. "reasoning": a concise explanation (1-2 sentences) of how you reached this decision from the indicators and sentiment.
            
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
            
            from agents.schemas import RegimeAgentOutput
            analysis = json.loads(res_text)
            
            output = RegimeAgentOutput(
                success=True,
                message="Market regime determined via Gemini model.",
                regime=analysis.get("regime", "Bull"),
                confidence=float(analysis.get("confidence", 70.0)),
                reasoning=analysis.get("reasoning", "Analyzed using Gemini API.")
            )
            return output.dict()
            
        except Exception as e:
            logger.exception("RegimeAgent: Gemini API regime detection failed. Falling back to rules-based classification.")
            res = self.classify_rules_based(metrics)
            from agents.schemas import RegimeAgentOutput
            output = RegimeAgentOutput(
                success=True,
                message="Market regime determined via rule-based fallback.",
                regime=res["regime"],
                confidence=float(res["confidence"]),
                reasoning=res["reasoning"]
            )
            return output.dict()
