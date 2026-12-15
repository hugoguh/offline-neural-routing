"""Where the official OPTW code lives (https://github.com/mustelideos/optw_rl, MIT). It is imported, not copied."""

import os
import sys
from pathlib import Path

COMMIT = "a21f70183b6a92bbfa71fa67b8cbb36b59888dcf"
ROOT = Path(os.environ.get("OPTW_RL", Path(__file__).resolve().parents[2] / "optw_rl"))
AVAILABLE = (ROOT / "src" / "neural_net.py").exists()

if AVAILABLE and str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# region -> sampling type used in training (it names the weight folder)
REGIONS = {"pr01": "uni_samp", "t101": "corr_samp"}


def weights_path(region: str) -> Path:
    return ROOT / "results" / region / "model_w" / f"model_article_{REGIONS[region]}" / "model_500000.pkl"
