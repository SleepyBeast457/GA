# ═══════════════════════════════════════════════════════════════════════════════
# models/bilstm.py
# Purpose : Parameterised Bidirectional-LSTM classifier builder.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
The BiLSTM takes pre-extracted EfficientNet feature sequences as input:
    Input shape : (SEQUENCE_LENGTH, EFFNET_FEATURE_DIM) = (30, 1280)
    Output shape: (NUM_CLASSES,)  — softmax probabilities

All architectural hyper-parameters are explicit function arguments so the
Genetic Algorithm (ga/fitness.py) can build and evaluate different
configurations without modifying any source code.

Architecture (default values match the original hand-tuned model)
-----------------------------------------------------------------
    Input  (30, 1280)
     └─ BiLSTM  lstm1_units × 2  → (30, lstm1_units×2)   return_sequences=True
     └─ BatchNorm  →  Dropout(dropout1)
     └─ BiLSTM  lstm2_units × 2  → (lstm2_units×2,)       return_sequences=False
     └─ BatchNorm  →  Dropout(dropout2)
     └─ Dense  dense_units  relu
     └─ BatchNorm  →  Dropout(dropout3)
     └─ Dense  num_classes  softmax
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Bidirectional, LSTM, Dense, Dropout, BatchNormalization, Input,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from config import (
    SEQUENCE_LENGTH, EFFNET_FEATURE_DIM, NUM_CLASSES,
    LSTM1_UNITS, LSTM2_UNITS, DENSE_UNITS,
    DROPOUT1, DROPOUT2, DROPOUT3, LEARNING_RATE,
    MIXED_PRECISION,
)


def build_model(
    lstm1_units   : int   = LSTM1_UNITS,
    lstm2_units   : int   = LSTM2_UNITS,
    dense_units   : int   = DENSE_UNITS,
    dropout1      : float = DROPOUT1,
    dropout2      : float = DROPOUT2,
    dropout3      : float = DROPOUT3,
    learning_rate : float = LEARNING_RATE,
    num_classes   : int   = NUM_CLASSES,
    mixed_precision: bool = MIXED_PRECISION,
) -> tf.keras.Model:
    """
    Build and compile a Bidirectional LSTM classifier.

    Args:
        lstm1_units:    Units in the first BiLSTM layer (forward + backward
                        are each this size, so output dim = 2 × lstm1_units).
        lstm2_units:    Units in the second BiLSTM layer.
        dense_units:    Units in the fully-connected classification head.
        dropout1:       Dropout rate after the first BiLSTM block.
        dropout2:       Dropout rate after the second BiLSTM block.
        dropout3:       Dropout rate in the dense head.
        learning_rate:  Adam optimiser initial learning rate.
        num_classes:    Number of output classes (50 for INCLUDE-50).
        mixed_precision: If True, enables float16 mixed precision globally.
                         Pass ``config.MIXED_PRECISION`` to keep GPU-profile
                         consistency.

    Returns:
        Compiled ``tf.keras.Model`` ready for training.

    Notes:
        BatchNormalization layers are placed after every LSTM block and
        after the dense layer to stabilise activations and speed convergence.

        The output Dense layer uses ``"softmax"`` activation.  When
        ``mixed_precision=True``, the final layer's dtype is forced to
        float32 to keep softmax numerically stable even with float16
        activations elsewhere.
    """
    if mixed_precision:
        from tensorflow.keras import mixed_precision as mp
        mp.set_global_policy("mixed_float16")

    # ── Input ─────────────────────────────────────────────────────────────────
    inputs = Input(shape=(SEQUENCE_LENGTH, EFFNET_FEATURE_DIM), name="feature_sequence")

    # ── First BiLSTM block ────────────────────────────────────────────────────
    x = Bidirectional(
        LSTM(lstm1_units, return_sequences=True, name="lstm1"),
        name="bilstm1",
    )(inputs)
    x = BatchNormalization(name="bn1")(x)
    x = Dropout(dropout1, name="drop1")(x)

    # ── Second BiLSTM block (aggregates temporal info) ────────────────────────
    x = Bidirectional(
        LSTM(lstm2_units, return_sequences=False, name="lstm2"),
        name="bilstm2",
    )(x)
    x = BatchNormalization(name="bn2")(x)
    x = Dropout(dropout2, name="drop2")(x)

    # ── Classification head ───────────────────────────────────────────────────
    x = Dense(dense_units, activation="relu", name="dense_head")(x)
    x = BatchNormalization(name="bn3")(x)
    x = Dropout(dropout3, name="drop3")(x)

    # Force output layer to float32 (critical when mixed precision is active)
    outputs = Dense(
        num_classes, activation="softmax", dtype="float32", name="predictions"
    )(x)

    # ── Assemble and compile ──────────────────────────────────────────────────
    model = Model(inputs=inputs, outputs=outputs, name="EfficientNet_BiLSTM")
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def model_from_chromosome(chromosome: dict) -> tf.keras.Model:
    """
    Convenience wrapper: build a model from a GA chromosome dictionary.

    Args:
        chromosome: Dictionary produced by ``ga.chromosome.random_chromosome``
                    or returned by the GA search.  Expected keys:
                    ``lstm1_units``, ``lstm2_units``, ``dense_units``,
                    ``dropout1``, ``dropout2``, ``learning_rate``.

    Returns:
        Compiled ``tf.keras.Model``.
    """
    return build_model(
        lstm1_units   = chromosome["lstm1_units"],
        lstm2_units   = chromosome["lstm2_units"],
        dense_units   = chromosome["dense_units"],
        dropout1      = chromosome["dropout1"],
        dropout2      = chromosome["dropout2"],
        dropout3      = chromosome.get("dropout3", DROPOUT3),   # backward compat
        learning_rate = chromosome["learning_rate"],
    )
