"""
00_make_synthetic.py · datos FALSOS con el mismo formato que KuaiRec.

Sirve solo para comprobar que todo el pipeline corre de punta a punta
en minutos, antes de gastar horas con los datos reales.
Nunca uses estos resultados en el paper.

Uso:  python 00_make_synthetic.py --out data/synthetic
      (luego apunta paths.raw_dir en config.yaml a data/synthetic)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--out", default="data/synthetic")
p.add_argument("--users", type=int, default=600)
p.add_argument("--items", type=int, default=900)
p.add_argument("--small-users", type=int, default=120)
p.add_argument("--small-items", type=int, default=300)
args = p.parse_args()

rng = np.random.default_rng(0)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

start = pd.Timestamp("2020-07-05")
n_days = 62
U, I, d = args.users, args.items, 8
user_f = rng.normal(size=(U, d))
item_f = rng.normal(size=(I, d))
pop = rng.zipf(1.6, size=I).clip(1, 400).astype(float)          # cola larga
upload = start + pd.to_timedelta(rng.integers(-20, n_days - 5, size=I), unit="D")
duration_ms = rng.integers(8_000, 60_000, size=I)


def interactions(users, items, n_per_user, exclude=None):
    rows = []
    probs = pop[items] / pop[items].sum()
    for u in users:
        chosen = rng.choice(items, size=min(n_per_user, len(items)), replace=False, p=probs)
        for i in chosen:
            if exclude is not None and (u, i) in exclude:
                continue
            day = max(0, (upload[i] - start).days) + rng.integers(0, 10)
            day = int(min(day, n_days - 1))
            age = max(0, day - (upload[i] - start).days)
            affinity = user_f[u] @ item_f[i] / np.sqrt(d)
            wr = np.exp(0.6 * affinity - 0.08 * age + rng.normal(0, 0.5)) * 1.3
            ts = (start + pd.Timedelta(days=day, seconds=int(rng.integers(0, 86400)))).timestamp()
            rows.append((u, i, wr * duration_ms[i], duration_ms[i], day, ts, wr))
    df = pd.DataFrame(rows, columns=["user_id", "video_id", "play_duration", "video_duration",
                                     "day", "timestamp", "watch_ratio"])
    dt = pd.to_datetime(df["timestamp"], unit="s")
    df["time"] = dt.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["date"] = dt.dt.strftime("%Y%m%d").astype(int)
    return df.drop(columns="day")


small_users = np.arange(args.small_users)
small_items = rng.choice(I, size=args.small_items, replace=False)
small = interactions(small_users, small_items, n_per_user=len(small_items))
small_pairs = set(zip(small.user_id, small.video_id))
big = interactions(np.arange(U), np.arange(I), n_per_user=120, exclude=small_pairs)
big.to_csv(out / "big_matrix.csv", index=False)
small.to_csv(out / "small_matrix.csv", index=False)

# item_daily_features: una fila por video y día desde la subida (o desde el inicio)
rows = []
for i in range(I):
    first = max(0, (upload[i] - start).days)
    peak = rng.integers(1, 7)
    for day in range(first, n_days):
        age = day - (upload[i] - start).days
        curve = np.exp(-((age - peak) ** 2) / 8) if age <= peak + 2 else np.exp(-(age - peak) / 4)
        plays = int(pop[i] * (0.2 + curve) * rng.uniform(0.8, 1.2)) + 1
        progress = float(np.clip(0.3 + 0.5 * curve + rng.normal(0, 0.03), 0.01, 1.5))
        rows.append((i, int((start + pd.Timedelta(days=day)).strftime("%Y%m%d")),
                     upload[i].strftime("%Y-%m-%d"), duration_ms[i], plays * 3, plays,
                     plays * progress * duration_ms[i]))
pd.DataFrame(rows, columns=["video_id", "date", "upload_dt", "video_duration",
                            "show_cnt", "play_cnt", "play_duration"]
             ).to_csv(out / "item_daily_features.csv", index=False)

print(f"Sintéticos en {out}: big={len(big):,} small={len(small):,} filas")
