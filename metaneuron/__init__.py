"""metaneuron — interpretable feature-graph concept memory."""

from .evaluate import BaselineRow, EvaluationReport, QueryEvaluation, evaluate
from .memory import (
    ConceptMemory,
    ConstellationReport,
    ExplainResult,
    Hit,
    NextFeatureSuggestion,
    QueryResult,
)
from .metrics import GateDecision, Port, ScoreBreakdown, weighted_dice
from .model import (
    BudgetReport,
    ConfigError,
    FeatureSpace,
    GeometryError,
    MetaConfig,
    MetaNeuronError,
    Signature,
    UnknownFeatureError,
    World,
)

__version__ = "0.1.0"

__all__ = [
    "BaselineRow",
    "BudgetReport",
    "ConceptMemory",
    "ConfigError",
    "ConstellationReport",
    "EvaluationReport",
    "ExplainResult",
    "FeatureSpace",
    "GateDecision",
    "GeometryError",
    "Hit",
    "MetaConfig",
    "MetaNeuronError",
    "NextFeatureSuggestion",
    "Port",
    "QueryEvaluation",
    "QueryResult",
    "ScoreBreakdown",
    "Signature",
    "UnknownFeatureError",
    "World",
    "__version__",
    "evaluate",
    "weighted_dice",
]
