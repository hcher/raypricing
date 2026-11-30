"""raypricing: parallel pricing-backtest platform for ride-hailing on Ray."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
FEATURES_DIR = ROOT / "data" / "features"
RESULTS_DIR = ROOT / "results"
