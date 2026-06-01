#!/usr/bin/env python3
# ═══════════════════════════════════════════════════════════════════════════════
# 01_explore.py
# Purpose : STEP 1 — Dataset exploration and EDA visualisation.
# Part of : ISL Recognition Pipeline  (EfficientNet + BiLSTM + GA)
# ═══════════════════════════════════════════════════════════════════════════════
"""
What this script does
---------------------
1. Loads the three INCLUDE-50 parquet splits (train / val / test).
2. Prints dataset statistics: split sizes, class counts, column schema.
3. Saves global EDA plots to outputs/exploration/:
       bar_split_sizes.png
       bar_class_distribution.png
       bar_category_distribution.png
       pie_category_split.png
       heatmap_class_split.png
       dataset_summary.csv
4. Saves per-class split bar charts (50 files) to outputs/exploration/per_class/.

Run
---
    python 01_explore.py

Prerequisites
-------------
    • Parquet files must exist at the paths in config.DATASET_ROOT.
    • Python packages: pandas, matplotlib, seaborn.
"""

import sys
import os

# Ensure project root is on the path (so `data`, `config`, etc. are importable)
sys.path.insert(0, os.path.dirname(__file__))

from data.exploration import run_exploration

if __name__ == "__main__":
    run_exploration()
