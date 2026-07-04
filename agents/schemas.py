from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class DataAgentOutput(BaseModel):
    success: bool
    message: str
    ticker: str
    data: Optional[Any] = None  # Holds pandas DataFrame

class IndicatorAgentOutput(BaseModel):
    success: bool
    message: str
    data: Optional[Any] = None  # Holds pandas DataFrame with indicator columns
    latest: Dict[str, Any]      # Latest metrics dictionary

class NewsArticle(BaseModel):
    title: str
    link: str
    pub_date: str

class NewsAgentOutput(BaseModel):
    success: bool
    message: str
    headlines: List[NewsArticle]
    sentiment: str
    sentiment_score: float
    reasoning: str

class RegimeAgentOutput(BaseModel):
    success: bool
    message: str
    regime: str
    confidence: float
    reasoning: str

class StrategyAgentOutput(BaseModel):
    success: bool
    regime: str
    strategy: str
    description: str
    guidelines: List[str]

class RiskAgentOutput(BaseModel):
    success: bool
    risk_score: str
    stop_loss_pct: float
    position_size_pct: float
    risk_reasoning: str

class BacktestMetricsDetail(BaseModel):
    annual_return: float
    win_rate: float
    max_drawdown: float
    sharpe_ratio: float
    total_return: float

class BacktestMetrics(BaseModel):
    strategy: BacktestMetricsDetail
    benchmark: BacktestMetricsDetail

class BacktestAgentOutput(BaseModel):
    success: bool
    message: str
    metrics: Dict[str, Any]
    equity_curve: Optional[Any] = None  # Holds pandas DataFrame
