"""
jaccard_vs_popularity.py — Medición descriptiva (exploratoria, 01/12/2026): ¿cuánto se parecen los top-10 de cada
modelo a los de popularidad? Pregunta abierta de results/ml-1m/stage5/g3_context_control/analysis.md.

Para cada usuario de test y semilla: Jaccard@10 = |A∩P| / |A∪P| entre el top-10 del modelo (A) y el de popularidad
(P, excluyendo vistos), solapamiento@10 = |A∩P| / 10 y si el top-10 es idéntico como conjunto.
Se reporta la media por semilla (media ± desvío entre semillas) e IC95% bootstrap por usuarios del promedio sobre semillas.
Lectura fijada antes de mirar: si G3 tiene un Jaccard con popularidad claramente mayor que los discriminativos
(y cercano a 1), se apoya la hipótesis de que G3 aprende esencialmente popularidad; si es comparable al de los
discriminativos, no. Sin test de hipótesis: es descriptivo.

Fuentes: listas top-50 guardadas (results/ml-1m/stage5/recs/, results/stage5/recs/); popularidad de ml-latest-small
reconstruida como en analyze_ml1m_scale.py (ya verificada contra final_comparison.json).
Las listas de G3 con contexto 20 del control anterior no se guardaron: no se incluyen.
Salida: results/ml-1m/stage5/jaccard_popularity/{results.json, tables.md}.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import torch  # noqa: F401
import numpy as np

from recsys.datasets import load_movielens
from recsys.stage5.data_split import create_temporal_split
from scripts.analyze_ml1m_scale import popularity_lists

OUT = ROOT / "results/ml-1m/stage5/jaccard_popularity"
MODELS_1M = ["G3_beam", "G3_exact", "G1", "G2", "FP_Two-Tower_A", "FP_Two-Tower_C2", "FP_Two-Tower_D2",
             "FP_Two-Stage", "ES_Two-Tower_A", "ES_Two-Tower_C2"]
MODELS_SMALL = ["G3_beam", "G3_exact", "G1", "G2", "FP_Two-Tower_A", "FP_Two-Tower_C2", "FP_Two-Tower_D2",
                "FP_Two-Stage", "ES_Two-Tower_A", "ES_Two-Tower_C2"]


def load_top10(path, users):
    z = np.load(path); pos = {int(u): i for i, u in enumerate(z["users"])}
    return {u: set(int(x) for x in z["recs"][pos[u]][:10] if x >= 0) for u in users}


def stats(a, p, users):
    jac, ov, same = [], [], []
    for u in users:
        inter = len(a[u] & p[u]); union = len(a[u] | p[u])
        jac.append(inter / union if union else 1.0); ov.append(inter / 10); same.append(float(a[u] == p[u]))
    return np.array(jac), np.array(ov), np.array(same)


def run(dataset, seeds, recs_dir, models):
    ratings, movies = load_movielens(dataset, ROOT / "data")
    per = {m: {"jac": [], "ov": [], "same": []} for m in models}
    users_ref = None
    for s in seeds:
        b = create_temporal_split(ratings, movies, seed=s)
        users = [u for u in b.eval_users_test if b.test_relevant_by_user.get(u)]
        users_ref = users_ref or users
        assert users == users_ref
        if dataset == "ml-1m":
            pop = load_top10(recs_dir / f"Popularity_seed_{s}.npz", users)
        else:
            pl = popularity_lists(b); pop = {u: set(pl[u][:10]) for u in users}
        for m in models:
            j, o, sm = stats(load_top10(recs_dir / f"{m}_seed_{s}.npz", users), pop, users)
            per[m]["jac"].append(j); per[m]["ov"].append(o); per[m]["same"].append(sm)
        print(f"[{dataset}] semilla {s} ok", flush=True)
    rng = np.random.default_rng(0); out = {}
    for m, d in per.items():
        J = np.array(d["jac"]); u_mean = J.mean(axis=0); n = len(u_mean)
        boot = [u_mean[rng.integers(0, n, n)].mean() for _ in range(2000)]
        seed_means = J.mean(axis=1)
        out[m] = {"jaccard10_mean": float(J.mean()),
                  "jaccard10_seed_sd": float(seed_means.std(ddof=1)) if len(seeds) > 1 else None,
                  "jaccard10_per_seed": seed_means.tolist(),
                  "jaccard10_user_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                  "overlap10_mean": float(np.array(d["ov"]).mean()),
                  "identical_top10_frac": float(np.array(d["same"]).mean())}
    return len(users_ref), out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"definition": "Jaccard@10 = |A∩P|/|A∪P| entre top-10 del modelo y de popularidad (sin vistos); "
                         "overlap@10 = |A∩P|/10; identical = mismo conjunto top-10",
           "rng": "default_rng(0), bootstrap por usuarios B=2000, percentil"}
    n1, res["ml-1m"] = run("ml-1m", list(range(42, 47)), ROOT / "results/ml-1m/stage5/recs", MODELS_1M)
    ns, res["ml-latest-small"] = run("ml-latest-small", list(range(42, 52)), ROOT / "results/stage5/recs", MODELS_SMALL)
    res["n_users"] = {"ml-1m": n1, "ml-latest-small": ns}
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    L = ["# Jaccard@10 contra popularidad: tablas generadas", "",
         f"Generado por `scripts/jaccard_vs_popularity.py` desde las listas top-50 guardadas. "
         f"Usuarios: ml-1m {n1} (semillas 42-46), ml-latest-small {ns} (semillas 42-51).", ""]
    for ds in ("ml-1m", "ml-latest-small"):
        L += [f"## {ds}", "", "| Modelo | Jaccard@10 (media ± desvío entre semillas) | IC95 usuarios | Solapamiento@10 | Top-10 idéntico |",
              "|---|---|---|---|---|"]
        for m, v in sorted(res[ds].items(), key=lambda kv: -kv[1]["jaccard10_mean"]):
            sd = f" ± {v['jaccard10_seed_sd']:.4f}" if v["jaccard10_seed_sd"] is not None else ""
            L.append(f"| {m} | {v['jaccard10_mean']:.4f}{sd} | [{v['jaccard10_user_ci95'][0]:.4f}, "
                     f"{v['jaccard10_user_ci95'][1]:.4f}] | {v['overlap10_mean']:.4f} | {v['identical_top10_frac']:.4f} |")
        L.append("")
    (OUT / "tables.md").write_text("\n".join(L), encoding="utf-8")
    print("[ok]", OUT / "results.json")


if __name__ == "__main__":
    main()
