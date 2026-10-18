"""
tests/make_fake_kuairand.py · KuaiRand-Pure FALSO, con los mismos archivos y columnas, para probar el
Estudio 4 sin descargar nada. Nunca usar en el paper.

Uso: python tests/make_fake_kuairand.py --out data/kuairand_fake [--ratio-scale 1.0]
     (imprime el md5 del .tar.gz falso, que hay que poner en study4.archive_md5 de una COPIA)
"""
import argparse, hashlib, tarfile
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/kuairand_fake")
ap.add_argument("--ratio-scale", type=float, default=1.0, help="<1 baja los positivos por ratio (prueba el respaldo)")
a = ap.parse_args()
r = np.random.default_rng(0)
out = Path(a.out); data = out / "KuaiRand-Pure" / "data"; data.mkdir(parents=True, exist_ok=True)
n_u, n_i = 400, 500
pop = r.zipf(1.6, n_i).clip(1, 200).astype(float); pop /= pop.sum()
taste = r.normal(size=(n_u, 8)); feat = r.normal(size=(n_i, 8))


def rows(n, users, rand, t0):
    u = r.choice(users, n); i = np.where(rand, r.integers(0, n_i, n), r.choice(n_i, n, p=pop))
    dur = r.integers(5_000, 60_000, n)
    aff = (taste[u] * feat[i]).sum(1) / 3
    ratio = np.exp(r.normal(-0.3 + 0.4 * aff, 0.8))
    long_view = (ratio * dur > 18_000).astype(int)          # no depende de --ratio-scale
    play = (ratio * a.ratio_scale * dur).astype(int)
    return pd.DataFrame({"user_id": u, "video_id": i, "date": 20220422, "hourmin": 1200,
                         "time_ms": t0 + np.sort(r.integers(0, 10**9, n)), "is_click": 1, "is_like": 0, "is_follow": 0,
                         "is_comment": 0, "is_forward": 0, "is_hate": 0, "long_view": long_view,
                         "play_time_ms": play, "duration_ms": dur, "profile_stay_time": 0, "comment_stay_time": 0,
                         "is_profile_enter": 0, "is_rand": int(rand), "tab": 1})


users = np.arange(n_u)
rows(30_000, users, False, 1_649_376_000_000).to_csv(data / "log_standard_4_08_to_4_21_pure.csv", index=False)
rows(20_000, users, False, 1_650_585_600_000).to_csv(data / "log_standard_4_22_to_5_08_pure.csv", index=False)
rows(16_000, users, True, 1_650_585_600_000).to_csv(data / "log_random_4_22_to_5_08_pure.csv", index=False)
arch = out / "KuaiRand-Pure.tar.gz"
with tarfile.open(arch, "w:gz") as t:
    t.add(out / "KuaiRand-Pure", arcname="KuaiRand-Pure")
print(hashlib.md5(arch.read_bytes()).hexdigest())
