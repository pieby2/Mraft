"""
MRAFT Decomposition Module
Provides CEEMDAN signal decomposition and HMM-based market regime detection.
"""
from .ceemd_decomposer import CEEMDDecomposer
from .regime_detector import RegimeDetector

__all__ = ["CEEMDDecomposer", "RegimeDetector"]
