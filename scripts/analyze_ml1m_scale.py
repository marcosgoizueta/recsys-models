"""
analyze_ml1m_scale.py — Análisis preregistrado de la Etapa 5 en ml-1m (results/ml-1m/stage5/preregistration.md, v2).

Lee solo archivos en disco:
  ml-1m:            results/ml-1m/stage5/per_seed/*.json, recs/*.npz, random_baseline.json, epoch_selection*
  ml-latest-small:  results/stage5/per_seed*/ y results/stage5/recs/*.npz (10 semillas, 42-51)
y reconstruye los splits (deterministas por semilla) para obtener los relevantes de test por usuario.

Autochequeo: el NDCG@10 medio recalculado por usuario desde las listas guardadas tiene que coincidir con el
de cada JSON publicado (tolerancia 1e-12); si no, el script aborta.

Salida: results/ml-1m/stage5/scale_analysis.json y scale_analysis_tables.md (solo tablas generadas).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import torch  # noqa: F401  (orden de imports en Windows)
import numpy as np

from recsys.datasets import load_movielens
from recsys.stage5.data_split import create_temporal_split

OUT = ROOT / "results/ml-1m/stage5"
SEEDS = {"ml-1m": list(range(42, 47)), "ml-latest-small": list(range(42, 52))}
B_PERM, B_BOOT = 10_000, 2_000
MIN_EFFECT = -0.10   # reducción mínima relevante de r (preregistro)

# nombre en ml-1m -> (archivo de recs en ml-1m, archivo de recs en ml-latest-small, JSON publicado small)
MODELS = {
    "G1": ("G1", "G1", ("per_seed", "G1", None)),
    "G2": ("G2", "G2", ("per_seed", "G2", None)),
    "G3": ("G3_beam", "G3_beam", ("per_seed", "G3", "beam_50")),
    "C2_30ep": ("FP_Two-Tower_C2", "FP_Two-Tower_C2", ("per_seed_30ep", "Two-Tower_C2", None)),
    "C2_ES": ("ES_Two-Tower_C2", "ES_Two-Tower_C2", ("per_seed", "Two-Tower_C2", None)),
    "TwoStage_30ep": ("FP_Two-Stage", "FP_Two-Stage", ("per_seed_30ep", "Two-Stage", None)),
    "Popularity": ("Popularity", None, None),
}
PRIMARY = [("G1", "G3"), ("G1", "G2"), ("G1", "C2_30ep")]
SECONDARY = [("G1", "TwoStage_30ep"), ("G3", "TwoStage_30ep"),
             ("G1", "Popularity"), ("G2", "Popularity"), ("G3", "Popularity")]


def ndcg10_per_user(recs_row, rel):
    top = [int(i) for i in recs_row[:10] if i >= 0]
    dcg = sum(1.0 / np.log2(r + 2) for r, it in enumerate(top) if it in rel)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(min(len(rel), 10)))
    return dcg / idcg if idcg > 0 else 0.0


def popularity_lists(b):
    cands = np.argsort(b.item_popularity)[::-1]
    return {u: [i for i in cands if i not in b.user_seen_train.get(u, set())][:50]
            for u in b.eval_users_test}


def per_user_matrix(dataset):
    """Devuelve users (orden fijo) y {modelo: matriz semillas×usuarios de NDCG@10}, con autochequeo."""
    ratings, movies = load_movielens(dataset, ROOT / "data")
    recs_dir = OUT / "recs" if dataset == "ml-1m" else ROOT / "results/stage5/recs"
    users_ref, rel_ref, mats, checks = None, None, {}, []
    for s in SEEDS[dataset]:
        b = create_temporal_split(ratings, movies, seed=s)
        users = [u for u in b.eval_users_test if b.test_relevant_by_user.get(u)]
        if users_ref is None:
            users_ref, rel_ref = users, {u: b.test_relevant_by_user[u] for u in users}
        elif users != users_ref or any(b.test_relevant_by_user[u] != rel_ref[u] for u in users):
            raise SystemExit(f"[{dataset}] los usuarios o relevantes de test cambian con la semilla {s}")
        for name, (f1m, fsmall, pub) in MODELS.items():
            fname = f1m if dataset == "ml-1m" else fsmall
            if name == "Popularity" and dataset == "ml-latest-small":
                pl = popularity_lists(b)
                row = [ndcg10_per_user(pl[u], rel_ref[u]) for u in users]
                # Popularidad publicada (idéntica en las 10 semillas, seed_dependence_audit.json)
                published = json.loads((ROOT / "results/stage5/final_comparison.json").read_text())[
                    "references"]["popularity_seed42"]["ndcg@10"]
            else:
                z = np.load(recs_dir / f"{fname}_seed_{s}.npz")
                pos = {int(u): i for i, u in enumerate(z["users"])}
                row = [ndcg10_per_user(z["recs"][pos[u]], rel_ref[u]) for u in users]
                if dataset == "ml-1m":
                    published = json.loads((OUT / "per_seed" / f"{fname}_seed_{s}.json").read_text())["ndcg@10"]
                else:
                    d, pre, sub = pub
                    j = json.loads((ROOT / "results/stage5" / d / f"{pre}_seed_{s}.json").read_text())
                    published = (j[sub] if sub else j)["ndcg@10"]
            mats.setdefault(name, []).append(row)
            if published is not None:
                diff = float(np.mean(row) - published)
                checks.append({"dataset": dataset, "model": name, "seed": s, "diff": diff})
                if abs(diff) > 1e-12:
                    raise SystemExit(f"Autochequeo fallido {dataset} {name} {s}: diff {diff}")
        print(f"[{dataset}] semilla {s} ok ({len(users)} usuarios)", flush=True)
    return users_ref, {k: np.array(v) for k, v in mats.items()}, checks


def perm_test(d, rng):
    """Test de permutación de signo bilateral sobre la media de d (diferencias por usuario)."""
    obs = d.mean(); n = len(d); cnt = 0
    for start in range(0, B_PERM, 500):
        k = min(500, B_PERM - start)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(k, n))
        cnt += int((np.abs((signs * d).mean(axis=1)) >= abs(obs) - 1e-15).sum())
    return (1 + cnt) / (1 + B_PERM)


def holm(pvals):
    order = np.argsort(pvals); m = len(pvals); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i])); adj[i] = running
    return adj


def user_boot_ci(d, rng):
    n = len(d); means = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B_BOOT)])
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def r_stat(G, C):
    return 1.0 - G.mean() / C.mean()


def hier_boot_r(G, C, rng):
    S, U = G.shape; out = np.empty(B_BOOT)
    for b in range(B_BOOT):
        si = rng.integers(0, S, S); ui = rng.integers(0, U, U)
        out[b] = r_stat(G[si][:, ui], C[si][:, ui])
    return out


def describe_seeds(dataset_dir, names, seeds):
    keys = ["ndcg@10", "recall@10", "recall@50", "cov@10", "tail@10", "cold_recall@50"]
    rows = {}
    for n in names:
        vals = {k: [] for k in keys}
        for s in seeds:
            j = json.loads((dataset_dir / f"{n}_seed_{s}.json").read_text())
            for k in keys:
                if j.get(k) is not None:
                    vals[k].append(j[k])
        rows[n] = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "n": len(v)}
                   for k, v in vals.items() if v}
    return rows


def random_ndcg_expected():
    """NDCG@10 esperado de un top-10 al azar entre los no vistos (analítico): P(relevante en cada posición) = |rel|/|no vistos|."""
    ratings, movies = load_movielens("ml-1m", ROOT / "data")
    b = create_temporal_split(ratings, movies, seed=42)
    disc = np.array([1.0 / np.log2(r + 2) for r in range(10)])
    vals = []
    for u in b.eval_users_test:
        rel = b.test_relevant_by_user.get(u)
        if not rel:
            continue
        unseen = int((~b.seen_mask_np[u]).sum())
        n_rel_unseen = sum(1 for i in rel if not b.seen_mask_np[u, i])
        idcg = disc[: min(len(rel), 10)].sum()
        vals.append((n_rel_unseen / unseen) * disc.sum() / idcg)
    return float(np.mean(vals))


def g3_frequency_control():
    """Entropía cruzada en validación de un modelo de frecuencias (train_core, suavizado +1), mismas ventanas que G3."""
    ratings, movies = load_movielens("ml-1m", ROOT / "data")
    b = create_temporal_split(ratings, movies, seed=42)
    counts = np.zeros(b.n_items)
    for u in range(b.n_users):
        seq = b.user_train_seq[u][: len(b.user_train_seq[u]) - len(b.user_val_seq[u])]
        np.add.at(counts, seq, 1)
    p = (counts + 1) / (counts.sum() + b.n_items)
    targets = [t for u in b.eval_users_val for t in b.user_val_seq[u]]
    ce = float(-np.mean(np.log(p[targets])))
    sel = json.loads((OUT / "epoch_selection.json").read_text())
    return {"freq_model_val_ce": ce, "uniform_ce": float(np.log(b.n_items)),
            "G3_best_val_loss": sel["G3"]["best_val_loss"], "n_val_targets": len(targets),
            "note": "G3 predice un único token por película (encode_target_item), así que su pérdida es comparable"}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    users1m, M1m, chk1 = per_user_matrix("ml-1m")
    userssm, Msm, chk2 = per_user_matrix("ml-latest-small")
    import hashlib, platform, subprocess
    res = {"meta": {
               "git_commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
               "script_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
               "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
               "rng": "permutaciones y bootstrap por usuarios: un único default_rng(0) compartido en orden; "
                      "Δr: default_rng(1) re-sembrado en cada llamada (las tres Δr comparten índices de remuestreo)",
               "B_perm": B_PERM, "B_boot": B_BOOT, "ci": "percentil 2,5-97,5",
               "p_floor": f"1/(B_perm+1) = {1 / (B_PERM + 1):.6f}"},
           "n_users": {"ml-1m": len(users1m), "ml-latest-small": len(userssm)},
           "seeds": SEEDS, "self_check": {
               "n_checked": len(chk1) + len(chk2),
               "by_dataset": {"ml-1m": len(chk1), "ml-latest-small": len(chk2)},
               "models_checked": sorted({c["model"] for c in chk1 + chk2}),
               "max_abs_diff": max(abs(c["diff"]) for c in chk1 + chk2)}}
    res["random_ndcg10_expected_ml1m"] = random_ndcg_expected()

    # Descriptivo por semillas (ml-1m, todos los modelos)
    all1m = sorted({p.name.rsplit("_seed_", 1)[0] for p in (OUT / "per_seed").glob("*.json")})
    res["describe_ml1m"] = describe_seeds(OUT / "per_seed", all1m, SEEDS["ml-1m"])
    res["random_baseline_ml1m"] = json.loads((OUT / "random_baseline.json").read_text())

    # Diferencias pareadas por semilla (descriptivo) y test por usuario
    def compare(a, bname, M, rng):
        per_seed = M[a].mean(axis=1) - M[bname].mean(axis=1)
        d = M[a].mean(axis=0) - M[bname].mean(axis=0)
        return {"mean_diff": float(d.mean()), "per_seed_diffs": per_seed.tolist(),
                "seeds_favor_a": int((per_seed > 0).sum()), "n_seeds": len(per_seed),
                "perm_p": perm_test(d, rng), "user_ci95": user_boot_ci(d, rng)}

    rng = np.random.default_rng(0)
    prim = {f"{a}-{b}": compare(a, b, M1m, rng) for a, b in PRIMARY}
    adj = holm(np.array([v["perm_p"] for v in prim.values()]))
    for (k, v), p in zip(prim.items(), adj):
        v["holm_p"] = float(p); v["reject_0.05"] = bool(p < 0.05)
    res["primary_ml1m"] = prim
    res["secondary_ml1m"] = {f"{a}-{b}": compare(a, b, M1m, rng) for a, b in SECONDARY}

    # Hipótesis de escala: Δr con bootstrap jerárquico, más chequeos de consistencia
    def delta_r(gname, cname):
        r1, rs = r_stat(M1m[gname], M1m[cname]), r_stat(Msm[gname], Msm[cname])
        rng_r = np.random.default_rng(1)
        b1, bs = hier_boot_r(M1m[gname], M1m[cname], rng_r), hier_boot_r(Msm[gname], Msm[cname], rng_r)
        db = b1 - bs
        return {"r_ml1m": float(r1), "r_small": float(rs), "delta_r": float(r1 - rs),
                "ci95_delta": [float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                "ci95_r_ml1m": [float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))],
                "ci95_r_small": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}

    main_r = delta_r("G1", "C2_30ep")
    lo, hi = main_r["ci95_delta"]
    if hi < 0 and main_r["delta_r"] <= MIN_EFFECT:
        verdict = "apoya"
    elif lo >= 0:
        verdict = "en contra"
    else:
        verdict = "no concluyente"
    cons = {"C2_ES": delta_r("G1", "C2_ES"), "Popularity": delta_r("G1", "Popularity")}
    if any(np.sign(c["delta_r"]) != np.sign(main_r["delta_r"]) for c in cons.values()):
        verdict_final = "no concluyente (chequeo de consistencia con signo opuesto)"
    else:
        verdict_final = verdict
    res["scale_hypothesis"] = {"main_G1_vs_C2_30ep": main_r, "consistency": cons,
                               "rule": "apoya si IC95 sup(Δr)<0 y Δr<=-0.10; en contra si IC95 inf(Δr)>=0",
                               "verdict_main": verdict, "verdict_final": verdict_final,
                               "absolute_ndcg": {ds: {m: float(M[m].mean()) for m in ("G1", "C2_30ep", "C2_ES", "Popularity")}
                                                 for ds, M in (("ml-1m", M1m), ("ml-latest-small", Msm))}}
    res["g3_frequency_control"] = g3_frequency_control()
    res["epoch_selection"] = json.loads((OUT / "epoch_selection.json").read_text())
    for v in ("G1", "G2", "G3"):
        res["epoch_selection"][v] = {k: res["epoch_selection"][v][k] for k in ("E_star", "best_val_loss")}
    res["epoch_selection"].pop("meta", None)

    (OUT / "scale_analysis.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_tables(res)
    print(f"[ok] {OUT / 'scale_analysis.json'}")


def write_tables(res):
    f = lambda x: f"{x:.4f}"
    L = ["# Tablas generadas: Etapa 5 en ml-1m (5 semillas, 42-46)", "",
         f"Generado por `scripts/analyze_ml1m_scale.py` desde `results/ml-1m/stage5/` y `results/stage5/`. "
         f"Usuarios evaluados: ml-1m {res['n_users']['ml-1m']}, ml-latest-small {res['n_users']['ml-latest-small']}. "
         f"Autochequeo: {res['self_check']['n_checked']} NDCG@10 recalculados desde las listas guardadas "
         f"(ml-1m {res['self_check']['by_dataset']['ml-1m']}, ml-latest-small {res['self_check']['by_dataset']['ml-latest-small']}; "
         f"modelos {', '.join(res['self_check']['models_checked'])}), máx. |dif| = {res['self_check']['max_abs_diff']:.1e}. "
         f"Los demás modelos de ml-1m se toman de sus JSON sin recálculo.", "",
         "## Descriptivo por semillas (media ± desvío, K indicado en la métrica)", "",
         "| Modelo | NDCG@10 | Recall@10 | Recall@50 | Cob@10 | Cola@10 | Recall@50 frío |", "|---|---|---|---|---|---|---|"]
    for n, d in res["describe_ml1m"].items():
        cell = lambda k: f"{d[k]['mean']:.4f} ± {d[k]['sd']:.4f}" if k in d else "—"
        L.append(f"| {n} | {cell('ndcg@10')} | {cell('recall@10')} | {cell('recall@50')} | {cell('cov@10')} | {cell('tail@10')} | {cell('cold_recall@50')} |")
    rb = res["random_baseline_ml1m"]
    L += ["", f"Azar (ml-1m): NDCG@10 esperado {res['random_ndcg10_expected_ml1m']:.4f}, cobertura@10 {rb['cov@10_sim_mean']:.4f}, cola@10 {rb['tail@10_expected']:.4f}, "
              f"recall@50 en frío {rb['cold_recall@50_expected']}.", "",
          "## Comparaciones primarias (NDCG@10; test de permutación por usuario, Holm sobre 3)", "",
          "| Comparación | Dif. media | Semillas a favor | IC95 usuarios | p perm. | p Holm | Rechaza 0,05 |", "|---|---|---|---|---|---|---|"]
    for k, v in res["primary_ml1m"].items():
        L.append(f"| {k} | {v['mean_diff']:+.4f} | {v['seeds_favor_a']}/{v['n_seeds']} | [{v['user_ci95'][0]:+.4f}, {v['user_ci95'][1]:+.4f}] | {v['perm_p']:.4f} | {v['holm_p']:.4f} | {'sí' if v['reject_0.05'] else 'no'} |")
    L += ["", "## Secundarias (exploratorias, sin corrección)", "",
          "| Comparación | Dif. media | Semillas a favor | IC95 usuarios | p perm. |", "|---|---|---|---|---|"]
    for k, v in res["secondary_ml1m"].items():
        L.append(f"| {k} | {v['mean_diff']:+.4f} | {v['seeds_favor_a']}/{v['n_seeds']} | [{v['user_ci95'][0]:+.4f}, {v['user_ci95'][1]:+.4f}] | {v['perm_p']:.4f} |")
    sh = res["scale_hypothesis"]
    L += ["", "## Hipótesis de escala: r = 1 − media(G1)/media(referencia), bootstrap jerárquico (semillas × usuarios)", "",
          "| Referencia | r ml-latest-small | r ml-1m | Δr | IC95 Δr |", "|---|---|---|---|---|"]
    for lab, v in [("C2 30 épocas (principal)", sh["main_G1_vs_C2_30ep"])] + [(f"{k} (consistencia)", v) for k, v in sh["consistency"].items()]:
        L.append(f"| {lab} | {f(v['r_small'])} | {f(v['r_ml1m'])} | {v['delta_r']:+.4f} | [{v['ci95_delta'][0]:+.4f}, {v['ci95_delta'][1]:+.4f}] |")
    L += ["", f"Veredicto según la regla preregistrada: **{sh['verdict_final']}** (principal: {sh['verdict_main']}).", "",
          "NDCG@10 absoluto (media por usuario y semilla):", "", "| Dataset | G1 | C2 30 ép. | C2 ES | Popularidad |", "|---|---|---|---|---|"]
    for ds, a in sh["absolute_ndcg"].items():
        L.append(f"| {ds} | {f(a['G1'])} | {f(a['C2_30ep'])} | {f(a['C2_ES'])} | {f(a['Popularity'])} |")
    g = res["g3_frequency_control"]
    L += ["", "## Control de G3 contra un modelo de frecuencias (validación, ml-1m, semilla 42)", "",
          f"Entropía cruzada: frecuencias {g['freq_model_val_ce']:.4f}; G3 (mejor época) {g['G3_best_val_loss']:.4f}; "
          f"uniforme {g['uniform_ce']:.4f}; {g['n_val_targets']} objetivos de validación.", ""]
    (OUT / "scale_analysis_tables.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
