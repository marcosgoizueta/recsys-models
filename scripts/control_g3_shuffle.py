"""
control_g3_shuffle.py — Control exploratorio: G3 reentrenado con el historial de train_full de cada usuario mezclado
al azar (destruye orden y recencia). Diseño en results/ml-1m/stage5/g3_shuffle_control/design.md.

Misma configuración y épocas que G3 en la corrida principal (L=20, balanceado, lr 5e-4, dropout 0,2, E*=6), mismas
semillas del modelo (42-46), mismo split y relevantes. Evalúa con haz 50 y ranking exacto (contexto hasta 150 tokens)
usando el historial mezclado como contexto. Compara contra los G3 publicados (listas en results/ml-1m/stage5/recs/).
Salida: results/ml-1m/stage5/g3_shuffle_control/{per_seed/*.json, results.json, tables.md}.
"""
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import torch
import numpy as np

import scripts.run_stage5_grid as grid
from scripts.run_stage5_save_recs import train_gen, beam_recs
from scripts.run_stage5_dataset import g3_exact_recs_vectorized, balanced_total, file_sha
from scripts.analyze_ml1m_scale import ndcg10_per_user, perm_test, user_boot_ci
from recsys.datasets import load_movielens
from recsys.stage5.data_split import create_temporal_split
from recsys.stage5.tokenizer import GenerativeTokenizer

OUT = ROOT / "results/ml-1m/stage5/g3_shuffle_control"
SEEDS = list(range(42, 47))
CFG = (20, 5e-4, 0.2, 6)  # (max_len, lr, dropout, epochs) = G3 en ml-1m (epoch_selection.json)


def shuffled_bundle(b, seed):
    rng = np.random.RandomState(seed + 1000)
    seq = {u: [s[i] for i in rng.permutation(len(s))] for u, s in b.user_train_seq.items()}
    return dataclasses.replace(b, user_train_seq=seq)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (OUT / "per_seed").mkdir(parents=True, exist_ok=True)
    sel = json.loads((ROOT / "results/ml-1m/stage5/epoch_selection.json").read_text(encoding="utf-8"))
    assert sel["G3"]["E_star"] == CFG[3], "E* de G3 no coincide con epoch_selection.json"
    ratings, movies = load_movielens("ml-1m", ROOT / "data")
    M = {k: [] for k in ("shuf_beam", "shuf_exact", "pub_beam", "pub_exact", "pop")}
    users_ref = None
    for s in SEEDS:
        t0 = time.perf_counter()
        b = create_temporal_split(ratings, movies, seed=s)
        if s == SEEDS[0]:
            grid.BALANCED_TARGET_TOTAL = balanced_total(b)
            assert grid.BALANCED_TARGET_TOTAL == 386775
        users = [u for u in b.eval_users_test if b.test_relevant_by_user.get(u)]
        users_ref = users_ref or users
        assert users == users_ref
        rel = b.test_relevant_by_user
        bs = shuffled_bundle(b, s)
        assert all(sorted(bs.user_train_seq[u]) == sorted(b.user_train_seq[u]) for u in range(b.n_users))
        tok = GenerativeTokenizer("G3", n_items=b.n_items)
        model = train_gen(tok, bs, s, device, CFG)
        t_tr = time.perf_counter() - t0
        rb = beam_recs(model, tok, bs, device)
        re_ = g3_exact_recs_vectorized(model, tok, bs, device)
        torch.save({"model": model, "state_dict": model.state_dict(), "variant": "G3_shuffled", "cfg": CFG},
                   ROOT / "models/ml-1m" / f"seed_{s}" / "G3_shuffled.pt")
        nd = lambda recs: [ndcg10_per_user(list(recs[u]), rel[u]) for u in users]
        M["shuf_beam"].append(nd(rb)); M["shuf_exact"].append(nd(re_))
        for key, name in (("pub_beam", "G3_beam"), ("pub_exact", "G3_exact"), ("pop", "Popularity")):
            z = np.load(ROOT / "results/ml-1m/stage5/recs" / f"{name}_seed_{s}.npz")
            pos = {int(u): i for i, u in enumerate(z["users"])}
            M[key].append([ndcg10_per_user(z["recs"][pos[u]], rel[u]) for u in users])
        rec = {"seed": s, "train_time_s": t_tr, "cfg": dict(zip(("max_len", "lr", "dropout", "epochs"), CFG)),
               "shuffle_rng": f"RandomState({s}+1000) por usuario",
               **{k: float(np.mean(v[-1])) for k, v in M.items()},
               "meta": {"torch": torch.__version__, "device": str(device),
                        "script_sha256_16": file_sha(Path(__file__))}}
        (OUT / "per_seed" / f"G3_shuffled_seed_{s}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"semilla {s}: mezclado haz {rec['shuf_beam']:.4f} exacto {rec['shuf_exact']:.4f} | "
              f"publicado haz {rec['pub_beam']:.4f} exacto {rec['pub_exact']:.4f} "
              f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
        del model; torch.cuda.empty_cache()

    A = {k: np.array(v) for k, v in M.items()}
    rng = np.random.default_rng(0)

    def cmp(a, b):
        d = A[a].mean(axis=0) - A[b].mean(axis=0); ps = A[a].mean(axis=1) - A[b].mean(axis=1)
        return {"mean_diff": float(d.mean()), "seeds_favor_a": int((ps > 0).sum()), "per_seed_diffs": ps.tolist(),
                "user_ci95": user_boot_ci(d, rng), "perm_p": perm_test(d, rng)}

    res = {"n_users": len(users_ref), "seeds": SEEDS,
           "means": {k: {"mean": float(v.mean()), "per_seed": v.mean(axis=1).tolist()} for k, v in A.items()},
           "comparisons": {"shuf_beam - pub_beam": cmp("shuf_beam", "pub_beam"),
                           "shuf_exact - pub_exact": cmp("shuf_exact", "pub_exact"),
                           "shuf_beam - pop": cmp("shuf_beam", "pop"),
                           "shuf_exact - pop": cmp("shuf_exact", "pop")}}
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    L = ["# Control de orden mezclado de G3: tablas generadas", "",
         f"Generado por `scripts/control_g3_shuffle.py`. ml-1m, semillas 42-46, {res['n_users']} usuarios.", "",
         "| Variante | NDCG@10 medio | Por semilla |", "|---|---|---|"]
    for k, v in res["means"].items():
        L.append(f"| {k} | {v['mean']:.4f} | {', '.join(f'{x:.4f}' for x in v['per_seed'])} |")
    L += ["", "| Comparación (exploratoria) | Dif. media | Semillas a favor | IC95 usuarios | p perm. |", "|---|---|---|---|---|"]
    for k, v in res["comparisons"].items():
        L.append(f"| {k} | {v['mean_diff']:+.4f} | {v['seeds_favor_a']}/5 | "
                 f"[{v['user_ci95'][0]:+.4f}, {v['user_ci95'][1]:+.4f}] | {v['perm_p']:.4f} |")
    (OUT / "tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[ok]", OUT / "results.json")


if __name__ == "__main__":
    main()
