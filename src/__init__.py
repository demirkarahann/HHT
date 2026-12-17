"""Multi-Market Hilbert-Huang Transform (HHT) Trend-Alignment & Cash-Sweep Portfolio Framework."""

import os
from pathlib import Path

_mpl_dir = Path(__file__).resolve().parent.parent / ".tools" / "mplconfig"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))
