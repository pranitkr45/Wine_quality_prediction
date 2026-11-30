"""Paths and constants used across the project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA = ROOT / "data" / "raw" / "WineQT.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_DIR = ROOT / "reports"

TARGET = "quality"
GOOD_THRESHOLD = 6      # quality >= 6 counts as a "good" wine
TEST_SIZE = 0.2
SEED = 42

for folder in (PROCESSED_DIR, MODEL_DIR, FIG_DIR):
    folder.mkdir(parents=True, exist_ok=True)
