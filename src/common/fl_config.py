"""Shapes and paths shared by every module of the project.

Keeping them in one tiny module means the data code and the model code agree
on the numbers without importing each other.
"""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

N_FEATURES = 784          # 28 * 28 pixels
N_CLASSES = 10            # digits 0..9
THETA_LEN = N_FEATURES * N_CLASSES + N_CLASSES   # 7850
