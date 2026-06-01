# ═══════════════════════════════════════════════════════════════════════════════
# models/__init__.py
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
models package — Keras model builders.

Submodules
----------
bilstm : Parameterised Bidirectional-LSTM classifier for EfficientNet features.
"""

from models.bilstm import build_model, model_from_chromosome

__all__ = ["build_model", "model_from_chromosome"]
