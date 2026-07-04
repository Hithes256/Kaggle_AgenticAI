import logging
from agents.schemas import RiskAgentOutput

logger = logging.getLogger(__name__)

class RiskAgent:
    """
    Risk Management Agent: Responsible for calculating the Risk Score,
    recommending optimal Stop-Loss percentages, and determining Position Sizing.
    Uses dynamic volatility targeting and ATR metrics.
    """
    def __init__(self):
        pass

    def run(self, regime: str, volatility: float, atr: float = 0.0, close: float = 0.0) -> dict:
        """
        Calculates risk parameters based on quantitative volatility targeting and ATR metrics.
        
        Args:
            regime (str): Current market regime
            volatility (float): Annualized volatility in percentage (e.g. 24.5)
            atr (float, optional): Average True Range. If 0.0, a proxy is calculated.
            close (float, optional): Latest closing price.
            
        Returns:
            dict: validated dict of RiskAgentOutput schema
        """
        logger.info(f"RiskAgent evaluating risk for regime: {regime}, volatility: {volatility}%, ATR: {atr}, Close: {close}")
        
        clean_regime = regime.replace("🟢", "").replace("🔴", "").replace("🟡", "").replace("🟠", "").replace("⚫", "").strip()
        
        # 1. Base classification on Regime
        if clean_regime == "Crisis":
            output = RiskAgentOutput(
                success=True,
                risk_score="Extreme",
                stop_loss_pct=0.0,
                position_size_pct=0.0,
                risk_reasoning="Capital preservation mandate: 100% Cash allocation. Stop-loss is not applicable as all active positions are closed."
            )
            return output.dict()
            
        # Volatility Sizing Model (Target volatility level per regime)
        # Bull: higher risk tolerance (15%), Bear: defensive (8%), Sideways: medium (12%), High Vol: scaled back (10%)
        target_vols = {
            "Bull": 15.0,
            "Bear": 8.0,
            "Sideways": 12.0,
            "High Volatility": 10.0
        }
        target_vol = target_vols.get(clean_regime, 10.0)
        
        # Kelly-like Volatility-Scaled Position Size
        # Allocation is bounded between 2.0% and 20.0% of total capital
        vol_scaled_size = (target_vol / max(5.0, volatility)) * 10.0
        pos_size = max(2.0, min(20.0, vol_scaled_size))
        
        # ATR-Based Stop-Loss Percent
        # Multiplier scales by market state noise levels: Bull=2.5x, Bear=2.0x, Sideways=1.5x, High Vol=3.0x
        multipliers = {
            "Bull": 2.5,
            "Bear": 2.0,
            "Sideways": 1.5,
            "High Volatility": 3.0
        }
        mult = multipliers.get(clean_regime, 2.0)
        
        if atr > 0.0 and close > 0.0:
            stop_loss = (mult * atr / close) * 100.0
        else:
            # Fallback stop-loss based on standard volatility proxy
            stop_loss = volatility * 0.25
            
        # Bound stop-loss between 2.0% and 15.0%
        stop_loss = max(2.0, min(15.0, stop_loss))
        
        # Assign risk labels
        if clean_regime == "High Volatility" or volatility > 40.0:
            risk_score = "High"
        elif clean_regime == "Bear" or volatility > 25.0:
            risk_score = "Medium-High"
        elif clean_regime == "Sideways":
            risk_score = "Low-Medium"
        else:
            risk_score = "Low"
            
        reasoning = (
            f"Volatility targeting ({volatility:.1f}% volatility vs {target_vol:.1f}% target) scales position to {pos_size:.1f}%. "
            f"ATR-based stop-loss set at {mult}x ATR ({stop_loss:.1f}%) to buffer against noise."
        )
        
        output = RiskAgentOutput(
            success=True,
            risk_score=risk_score,
            stop_loss_pct=round(stop_loss, 1),
            position_size_pct=round(pos_size, 1),
            risk_reasoning=reasoning
        )
        return output.dict()

    def adapt_parameters(self, current_pos_size: float, current_stop_loss: float, strat_sharpe: float, bench_sharpe: float, volatility: float) -> dict:
        """
        Adapts position size and stop-loss targets dynamically based on performance feedback.
        Part of the Coordinator's self-reflection loop.
        """
        logger.info(f"RiskAgent: Adapting parameters. Current Size: {current_pos_size}%, SL: {current_stop_loss}%. Sharpe (Strat: {strat_sharpe}, Bench: {bench_sharpe})")
        
        if strat_sharpe < 0:
            # Underperforming/losing capital: tighten stops and reduce sizing aggressively
            new_pos_size = max(2.0, current_pos_size * 0.7)
            new_stop_loss = max(1.5, current_stop_loss * 0.85)
        elif strat_sharpe < bench_sharpe:
            # Positive return but underperforming benchmark:
            # If high volatility, widen stops slightly to prevent stop-outs, but scale down sizing
            if volatility > 25.0:
                new_pos_size = max(2.0, current_pos_size * 0.8)
                new_stop_loss = min(15.0, current_stop_loss * 1.1)
            else:
                # Low volatility: slightly scale up size to capture trend, or tighten stop
                new_pos_size = min(20.0, current_pos_size * 1.1)
                new_stop_loss = max(2.0, current_stop_loss * 0.9)
        else:
            new_pos_size = current_pos_size
            new_stop_loss = current_stop_loss
            
        return {
            "new_position_size": round(new_pos_size, 1),
            "new_stop_loss": round(new_stop_loss, 1)
        }
