#!/usr/bin/env python3
"""Train the canonical CPM-sized single-lane junction with NOD task PPO."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_jetauto_junction import main

if __name__ == "__main__":
    if "--config" not in sys.argv:
        sys.argv.extend(["--config", str(ROOT / "configs/current/config_cpm_single_lane.json")])
    main()
