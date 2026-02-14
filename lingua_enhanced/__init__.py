"""
Lingua Enhanced - Architecture Analysis, Config Library & Training Estimation

Enhanced version of Meta Lingua (lean, efficient LLM research codebase)
Original: https://github.com/facebookresearch/lingua

Modules:
    - analysis: Architecture analysis, FLOPs estimation, scaling laws
    - configs: Predefined LLM configs, config builder, comparator
    - training: LR schedule simulation, memory estimation, cost prediction
"""

__version__ = "1.0.0"

from .analysis import (
    LLMConfig,
    ParameterCounter,
    FLOPsEstimator,
    ScalingLawAnalyzer,
    ArchitectureComparator,
)
from .configs import (
    ModelZoo,
    ConfigBuilder,
    ConfigComparator,
    ScalingConfigGenerator,
)
from .training import (
    LRScheduleSimulator,
    MemoryEstimator,
    TrainingCostEstimator,
    HyperparameterAdvisor,
)
