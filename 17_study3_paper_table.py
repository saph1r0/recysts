"""
17_study3_paper_table.py · Estudio 3 · tabla para el artículo y sensibilidad de la energía.

ENTRA : results/15_tests.json, results/15_table.csv, results/15_frontier_per_seed.csv,
        results/logs_v3/ (oficiales) y results/logs_v3_energy_rerun/ (solo energía)
SALE  : results/paper/table_study3.csv / .md   tabla principal (en inglés, para JOIV)
        results/17_energy_sensitivity.csv      lo descriptivo de energía, en tres versiones

SOLO DESCRIPTIVO. No cambia ningún test: H8 y H9 son los de 15_tests.json.

Las corridas 49 (resn, semilla 39) y 50 (prism, semilla 39) se interrumpieron por reposo del
equipo. Sus métricas se mantienen (son las oficiales); su energía se volvió a medir en una
corrida separada (results/logs_v3_energy_rerun/). La energía descriptiva se reporta así:
  original      con la energía registrada en las corridas oficiales
  sin_s39       quitando la semilla 39 de todos los brazos
  re_medicion   sustituyendo la energía de esas dos corridas por la re-medida
Para resn la re-medición NO reproduce las métricas (ReSN no es determinista en la GPU), así que
en esa versión solo se sustituye la energía hasta la época usada, que no depende de la trayectoria.

Uso:  python 17_study3_paper_table.py
"""
import numpy as np
import pandas as pd

from common import load_config, load_json
from study3 import hp_tag, run_tag, value_at

cfg = load_config()
P, S3 = cfg["paths"], cfg["study3"]
OUT = P["results_dir"] / "paper"
OUT.mkdir(parents=True, exist_ok=True)
RERUN = P["results_dir"] / "logs_v3_energy_rerun"
tests = load_json(P["results_dir"] / "15_tests.json")
table = pd.read_csv(P["results_dir"] / "15_table.csv")
fr = pd.read_csv(P["results_dir"] / "15_frontier_per_seed.csv")
chosen = tests["chosen"]
AFFECTED = [("resn", 39), ("prism", 39)]

# ── energía descriptiva en tres versiones ─────────────────────
main = fr[(fr.reference == "bpr") & (fr.split == "test") & fr.arm.isin(S3["candidates"])].copy()


def energy_at(arm, seed, epoch, source):
    d = pd.read_csv((RERUN if source == "rerun" else P["logs_v3_dir"]) / f"{run_tag(arm, chosen.get(arm), seed)}.csv")
    return float(d.cum_energy_kwh.iloc[epoch - 1])


rows = []
for version in ("original", "sin_s39", "re_medicion"):
    m = main if version != "sin_s39" else main[main.seed != 39]
    m = m.copy()
    if version == "re_medicion":
        for arm, seed in AFFECTED:
            f = RERUN / f"{run_tag(arm, chosen.get(arm), seed)}.csv"
            if not f.exists():
                raise SystemExit(f"Falta la re-medición {f.name}")
            for ep in m.epoch.unique():
                k = (m.arm == arm) & (m.seed == seed) & (m.epoch == ep)
                m.loc[k, "energy_kwh"] = energy_at(arm, seed, int(ep), "rerun")
        m["energy_share_of_ref"] = m.energy_kwh / m.ref_energy_kwh
    for (arm, ep), g in m.groupby(["arm", "epoch"]):
        rows.append({"version": version, "arm": arm, "budget": "B" if ep == tests["budget_epochs"] else "B2",
                     "epoch": int(ep), "n_seeds": len(g),
                     "bpr_epoch_same_gini_mean": float(g.epoch_ref.mean()),
                     "method_energy_wh_mean": float(g.energy_kwh.mean() * 1000),
                     "bpr_energy_same_gini_wh_mean": float(g.ref_energy_kwh.mean() * 1000),
                     "energy_share_of_bpr_mean": float(g.energy_share_of_ref.mean())})
sens = pd.DataFrame(rows)
sens.to_csv(P["results_dir"] / "17_energy_sensitivity.csv", index=False)

# ── tabla para el artículo ────────────────────────────────────
NAME = {"bpr": "BPR (reference)", "bpr_nol2": "BPR, no L2 (control)", "popneg": "PopNeg",
        "resn": "ReSN", "prism": "PRISM"}
HPN = {"popneg": "β", "resn": "λ", "prism": "α"}


def pm(r, c, nd=3):
    return f"{r[c]:.{nd}f} ± {r[c + '_std']:.{nd}f}"


paper = []
for _, r in table.iterrows():
    arm, b = r.arm, r.budget
    row = {"Budget": f"{b} = {int(r.epoch)} epochs", "Method": NAME[arm],
           "Hyperparameter": f"{HPN[arm]} = {hp_tag(chosen[arm])}" if arm in HPN else "—",
           "NDCG@10": pm(r, "test_ndcg"), "Gini@10": pm(r, "test_gini", 4),
           "Coverage": pm(r, "test_coverage"), "APLT": pm(r, "test_aplt"),
           "Training energy (Wh)": f"{r.energy_kwh * 1000:.3f}"}
    if arm in S3["candidates"]:
        h8, h9 = tests[b]["H8"][arm], tests[b]["H9"][arm]
        s = sens[(sens.version == "original") & (sens.arm == arm) & (sens.budget == b)].iloc[0]
        s39 = sens[(sens.version == "sin_s39") & (sens.arm == arm) & (sens.budget == b)].iloc[0]
        rr = sens[(sens.version == "re_medicion") & (sens.arm == arm) & (sens.budget == b)].iloc[0]
        row.update({"ΔGini vs BPR (H8, p_Holm)": f"{h8['mean_diff']:+.4f} ({h8['p_holm']:.3f})",
                    "NDCG vs BPR at same Gini (H9, 95% CI)":
                        f"{h9['rel_diff_mean']:+.1%} [{h9['ci95'][0]:+.1%}, {h9['ci95'][1]:+.1%}]",
                    "Seeds beyond frontier": f"{h9['seeds_beyond_frontier']}/{len(tests['evaluation_seeds'])}",
                    "BPR epoch with same Gini": f"{s.bpr_epoch_same_gini_mean:.1f}",
                    "Energy vs BPR at same Gini (orig. / w/o s39 / re-measured)":
                        f"{s.energy_share_of_bpr_mean:.0%} / {s39.energy_share_of_bpr_mean:.0%} / "
                        f"{rr.energy_share_of_bpr_mean:.0%}",
                    "H8": "yes" if h8["supported"] else "no", "H9": "yes" if h9["pass"] else "no",
                    "Success": ("yes" if tests[b]["success"][arm] else "no") if b == "B" else "— (secondary)"})
    paper.append(row)
paper = pd.DataFrame(paper).fillna("—")
paper.to_csv(OUT / "table_study3.csv", index=False)
with open(OUT / "table_study3.md", "w") as f:
    f.write("| " + " | ".join(paper.columns) + " |\n|" + "---|" * len(paper.columns) + "\n")
    for _, r in paper.iterrows():
        f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
    f.write(f"\nMean ± SD over evaluation seeds {tests['evaluation_seeds'][0]}–{tests['evaluation_seeds'][-1]}. "
            "Success = H8 and H9 at the main budget B. Energy vs BPR: energy the method needs at the budget, "
            "divided by the energy BPR needs to reach the same test Gini; three versions because runs "
            "resn/seed 39 and prism/seed 39 were interrupted by system sleep (metrics kept, energy re-measured).\n")

print(paper.to_string(index=False))
print("\nEnergía descriptiva (método / bpr al mismo Gini), tres versiones:")
print(sens.pivot_table(index=["budget", "arm"], columns="version", values="energy_share_of_bpr_mean").round(3).to_string())
print(f"\n→ {OUT / 'table_study3.csv'} · {OUT / 'table_study3.md'} · results/17_energy_sensitivity.csv")
