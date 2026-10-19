"""
21_study4_paper_table.py · Estudio 4 · tabla para el artículo (en inglés, JOIV). SOLO DESCRIPTIVO.

ENTRA : results/20_tests.json, results/20_table.csv, results/18_data_report.json
SALE  : results/paper/table_study4.csv / .md

Uso:  python 21_study4_paper_table.py
"""
import pandas as pd

from common import load_config, load_json

cfg = load_config()
P = cfg["paths"]
OUT = P["results_dir"] / "paper"
OUT.mkdir(parents=True, exist_ok=True)
t = load_json(P["results_dir"] / "20_tests.json")
rep = load_json(P["results_dir"] / "18_data_report.json")
tab = pd.read_csv(P["results_dir"] / "20_table.csv", header=[0, 1], index_col=0)
h10, h11 = t["H10"], t["H11"]
rho = list(h10["rho_per_seed"].values())

hyp = pd.DataFrame([
    {"Hypothesis": "H10: Spearman ρ(epoch, test Gini@10) per seed, from the validation-Gini peak to epoch 200",
     "Estimate": f"median ρ = {h10['rho_median']:+.3f} (range {min(rho):+.3f} to {max(rho):+.3f})",
     "p (Wilcoxon)": f"{h10['p']:.4f}", "p_Holm": f"{h10['p_holm']:.4f}",
     "Result": "supported" if h10["supported"] else "not supported"},
    {"Hypothesis": "H11: test Gini@10, Patience − Full",
     "Estimate": f"{h11['mean_diff_patience_minus_full']:+.4f} [95% CI {h11['ci95'][0]:+.4f}, {h11['ci95'][1]:+.4f}]",
     "p (Wilcoxon)": f"{h11['p']:.4f}", "p_Holm": f"{h11['p_holm']:.4f}",
     "Result": "replicated" if h11["replicated"] else "not replicated"}])

ROWS = [("Epoch used", "used_epoch", 1, 1), ("Epochs trained", "trained_epochs", 1, 1),
        ("NDCG@10, random exposures", "test_ndcg", 3, 1), ("NDCG@10, full catalog (descriptive)", "test_ndcg_full_catalog", 4, 1),
        ("Gini@10", "test_gini", 4, 1), ("Catalog coverage", "test_coverage", 3, 1), ("APLT", "test_aplt", 3, 1),
        ("σ₁²/Σσₖ²", "spectral_ratio", 3, 1), ("Training time (s)", "train_seconds", 1, 1),
        ("Training energy (Wh)", "energy_kwh", 3, 1000)]
desc = pd.DataFrame([{"Metric": name,
                      **{rule.capitalize() if rule == "patience" else "Full (200)":
                         f"{tab.loc[rule, (col, 'mean')] * k:.{nd}f} ± {tab.loc[rule, (col, 'std')] * k:.{nd}f}"
                         for rule in ("patience", "full")}} for name, col, nd, k in ROWS])
hyp.to_csv(OUT / "table_study4_hypotheses.csv", index=False)
desc.to_csv(OUT / "table_study4_descriptive.csv", index=False)

s = rep["sizes"]
note = (f"KuaiRand-Pure, MF-BPR, evaluation seeds {t['evaluation_seeds'][0]}–{t['evaluation_seeds'][-1]} (mean ± SD). "
        f"Positive = long_view (fallback rule: with play/duration > 2 there were "
        f"{rep['positive']['primary_mean_test_pos_per_user']:.2f} test positives per user). "
        f"Gini, coverage and APLT over {s['test_users_with_history']:,} test users with training positives; "
        f"NDCG over the {s['test_users_with_positive']:,} with ≥ 1 test positive, ranking only each user's randomly exposed "
        f"videos. {rep['checks']['test_users_without_train_positives_excluded']:,} test users without training positives "
        f"were excluded; catalog = {s['n_items']:,} videos. Holm correction over H10 and H11.")
with open(OUT / "table_study4.md", "w") as f:
    for df in (hyp, desc):
        f.write("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for _, r in df.iterrows():
            f.write("| " + " | ".join(str(v) for v in r.values) + " |\n")
        f.write("\n")
    f.write(note + "\n")
print(hyp.to_string(index=False)); print(); print(desc.to_string(index=False)); print(); print(note)
