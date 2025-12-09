"""
FPL Tips v2.0 - Monte Carlo Stacked Ensemble

A complete redesign of the FPL prediction system featuring:
- Dixon-Coles match score modeling
- Hierarchical goal/assist prediction
- Correlated Monte Carlo simulation (50k iterations)
- Betting odds integration via logit blending
- Risk-aware captain selection and squad optimization
"""

__version__ = "2.0.0"

from .orchestrator import FPLOrchestrator, GameweekAnalysis
from .data import DataLoader, CacheManager
from .models.dixon_coles import DixonColesModel
from .simulator import MonteCarloSimulator
from .odds import OddsIntegrator
from .optimizer import CaptainSelector, SquadOptimizer, TransferRanker

__all__ = [
    "FPLOrchestrator",
    "GameweekAnalysis",
    "DataLoader",
    "CacheManager",
    "DixonColesModel",
    "MonteCarloSimulator",
    "OddsIntegrator",
    "CaptainSelector",
    "SquadOptimizer",
    "TransferRanker",
]
