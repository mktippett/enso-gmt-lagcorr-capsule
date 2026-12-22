"""Paths and analysis constants shared by all scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SST_PATH = DATA_DIR / "ERSSTv6.nino34-region.nc"
TEMPERATURE_PATH = DATA_DIR / "NOAAGlobalTemp_v6.1.0_gridded_s185001_e202605_c20260608T115341.nc"

# Output locations; `make verify` redirects them to a scratch tree.
FIGURES_DIR = Path(os.environ.get("CAPSULE_FIGURES_DIR", ROOT / "figures"))
VALUES_DIR = Path(os.environ.get("CAPSULE_VALUES_DIR", ROOT / "values"))
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
VALUES_DIR.mkdir(parents=True, exist_ok=True)

PERIOD = slice("1979-06-01", "2026-05-01")   # 47 June–May years
LMAX = 17                                    # lags 0..16 months
