from pydantic import BaseModel
from typing import Dict, Any, Optional

class PredictionRequest(BaseModel):
    ticker: str
    date: Optional[str] = None
    
class PredictionResponse(BaseModel):
    ticker: str
    date: str
    signal: str
    confidence: float
    predicted_return: float
    fusion_weights: Dict[str, float]
    # Phase 2: Alt Data
    sentiment_score: float = 0.0
    put_call_ratio: float = 1.0
    max_pain_distance: float = 0.0
    # Phase 3 & 5
    ensemble_agreement: float = 1.0
    kelly_fraction: float = 0.0
    rationale: dict = {}

class MetricsResponse(BaseModel):
    ticker: str
    cagr: float
    sharpe: float
    max_drawdown: float
    accuracy: float
    # Phase 5: Risk
    var_95: float = 0.0
    cvar: float = 0.0
    
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

class SystemStatusResponse(BaseModel):
    drift_status: str
    online_learner: str
    k8s_replicas: int
    data_pipeline: str
