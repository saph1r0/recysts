"""
tests/make_fake_logs_v5.py · logs FALSOS de MF para probar 22_study5_evaluate.py. Nunca usar en el paper.
Uso: python tests/make_fake_logs_v5.py && python 22_study5_evaluate.py --logs-dir results/_fake_logs_v5
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, load_config

cfg = load_config(); E = cfg["training"]["max_epochs"]
out = ROOT / "results" / "_fake_logs_v5"; out.mkdir(parents=True, exist_ok=True)
for seed in cfg["study5"]["evaluation_seeds"]:
    r = np.random.default_rng(seed); ep = np.arange(1, E + 1)
    vn = 0.021 - 0.000004 * (ep - 45) ** 2 / 4 + r.normal(0, 0.0002, E)
    g = np.where(ep < 8, 0.55 + 0.06 * ep, 0.99 - 0.0003 * (ep - 8)) + r.normal(0, 0.0005, E)
    sec = np.cumsum(r.uniform(0.4, 0.5, E))
    pd.DataFrame({"epoch": ep, "loss": 1 / ep, "train_seconds": np.diff(sec, prepend=0), "cum_train_seconds": sec,
                  "val_ndcg": vn, "val_recall": vn, "val_gini": g, "val_aplt": 0.01, "val_arp": 0.5, "val_coverage": 0.1,
                  "test_ndcg": 0.6 - 0.0008 * ep, "test_recall": 0.5, "test_gini": g - 0.01, "test_aplt": 0.01,
                  "test_arp": 0.5, "test_coverage": 0.05 + 0.001 * ep, "spectral_ratio": 0.8,
                  "cum_energy_kwh": sec * 1e-6, "cum_emissions_kg": sec * 2e-7}).to_csv(out / f"mf_seed{seed}.csv", index=False)
print("logs falsos en", out)
