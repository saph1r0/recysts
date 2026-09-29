"""
tests/make_fake_logs.py · curvas FALSAS con la forma esperada (según Lin et al.)
para probar las fases 5 y 6 sin entrenar. Nunca usar en el paper.
Uso: python tests/make_fake_logs.py --epochs 80
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config

ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=80)
E = ap.parse_args().epochs
cfg = load_config(); P, T = cfg["paths"], cfg["training"]
d = np.load(P["processed_dir"] / "dataset.npz"); n_test = len(d["test_users"])
for model, speed, bias in (("mf", 12, 0.03), ("lightgcn", 20, 0.10)):
    for seed in T["calibration_seeds"] + T["evaluation_seeds"]:
        r = np.random.default_rng(seed + (0 if model == "mf" else 100))
        ep = np.arange(1, E + 1)
        acc = 0.30 * (1 - np.exp(-ep / speed)) + r.normal(0, 0.002, E)
        gini = 0.55 + bias * np.exp(-ep / (1.8 * speed)) + r.normal(0, 0.003, E)
        sec = np.cumsum(r.uniform(1.0, 1.2, E))
        df = pd.DataFrame({"epoch": ep, "loss": 1 / ep, "train_seconds": np.diff(sec, prepend=0),
            "cum_train_seconds": sec, "val_ndcg": acc, "val_recall": acc * 1.2,
            "val_gini": gini + 0.02, "val_aplt": 0.2 - (gini - 0.55), "val_arp": gini / 2,
            "val_coverage": 0.3, "test_ndcg": acc * 0.9 + r.normal(0, 0.002, E),
            "test_recall": acc, "test_gini": gini, "test_aplt": 0.2 - (gini - 0.55),
            "test_arp": gini / 2, "test_coverage": 0.3,
            "spectral_ratio": 0.2 + 0.5 * np.exp(-ep / speed),
            "cum_energy_kwh": sec * 1e-5, "cum_emissions_kg": sec * 1e-5 * 0.25})
        df.to_csv(P["logs_dir"] / f"{model}_seed{seed}.csv", index=False)
        user = np.clip(acc[:, None] * 0.9 + r.normal(0, 0.05, (E, n_test)), 0, 1)
        np.save(P["logs_dir"] / f"{model}_seed{seed}_test_ndcg.npy", user.astype(np.float32))
print("logs falsos listos en", P["logs_dir"])
