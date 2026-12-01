"""
control_g3_context.py — Control exploratorio: ¿el desajuste de contexto de G3 (entrena con L=20, se evalúa con
hasta 150 películas) explica su bajo rendimiento? Diseño en results/ml-1m/stage5/g3_context_control/design.md.

Evalúa los checkpoints de G3 ya entrenados (sin reentrenar) con el historial truncado a 20 tokens (= 20 películas),
con haz 50 y ranking exacto. Guardias: con max_tokens=150 el ranking exacto reproduce el NDCG@10 publicado de
G3_exact en todas las semillas, y el haz el de G3_beam en la semilla 42; si no, aborta.
Salida: results/ml-1m/stage5/g3_context_control/{results.json, tables.md}.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import torch
import numpy as np

from recsys.datasets import load_movielens
from recsys.stage5.data_split import create_temporal_split
from recsys.stage5.tokenizer import GenerativeTokenizer
from recsys.stage5.constrained_decoding import ItemTrie
from scripts.analyze_ml1m_scale import ndcg10_per_user, perm_test, user_boot_ci

OUT = ROOT / "results/ml-1m/stage5/g3_context_control"
CTX_TRAIN, CTX_PUB = 20, 150


def exact_recs(model, tok, b, users, device, max_tokens):
    model.eval(); out = {}
    tok_ids = np.array([tok.encode_target_item(i)[0] for i in range(b.n_items)])
    with torch.no_grad():
        for u in users:
            seen = b.user_seen_train.get(u, set())
            inp = torch.tensor([tok.encode_input_sequence(b.user_train_seq[u], max_tokens=max_tokens)],
                               dtype=torch.long, device=device)
            enc = model.model.encoder(input_ids=inp)
            bos = torch.tensor([[tok.BOS_TOKEN_ID]], dtype=torch.long, device=device)
            dec = model.model.decoder(input_ids=bos, encoder_hidden_states=enc.last_hidden_state)
            logits = model.model.lm_head(dec.last_hidden_state)[0, 0].cpu().numpy().copy()
            sc = logits[tok_ids].astype(np.float32)
            if seen:
                sc[np.fromiter(seen, dtype=np.int64)] = np.float32(-1e9)
            out[u] = list(np.argsort(sc)[::-1][:50])
    return out


def beam_recs(model, tok, b, users, device, max_tokens):
    model.eval(); trie = ItemTrie(tok)
    return {u: model.recommend_for_user(b.user_train_seq[u], trie, b.user_seen_train.get(u, set()), device,
                                        num_beams=50, top_k=50, max_context_tokens=max_tokens) for u in users}


def run_dataset(dataset, seeds, published_dir, pop_npz_dir, device):
    ratings, movies = load_movielens(dataset, ROOT / "data")
    rows = {k: [] for k in ("exact_20", "beam_20", "exact_150", "beam_150_pub", "pop")}
    guards, users_ref = [], None
    for s in seeds:
        t0 = time.perf_counter()
        b = create_temporal_split(ratings, movies, seed=s)
        users = [u for u in b.eval_users_test if b.test_relevant_by_user.get(u)]
        users_ref = users_ref or users
        assert users == users_ref
        rel = b.test_relevant_by_user
        tok = GenerativeTokenizer("G3", n_items=b.n_items)
        ck = torch.load(ROOT / "models" / dataset / f"seed_{s}" / "G3.pt", map_location=device, weights_only=False)
        model = ck["model"].to(device)
        nd = lambda recs: [ndcg10_per_user(recs[u], rel[u]) for u in users]

        def published(name):
            return json.loads((published_dir / f"{name}_seed_{s}.json").read_text())

        # Guardias de reproducción con contexto 150
        e150 = nd(exact_recs(model, tok, b, users, device, CTX_PUB))
        pub_e = published("G3_exact")["ndcg@10"] if dataset == "ml-1m" else published("G3")["exact"]["ndcg@10"]
        guards.append({"seed": s, "kind": "exact_150", "diff": float(np.mean(e150) - pub_e)})
        if s == seeds[0]:
            b150 = nd(beam_recs(model, tok, b, users, device, CTX_PUB))
            pub_b = published("G3_beam")["ndcg@10"] if dataset == "ml-1m" else published("G3")["beam_50"]["ndcg@10"]
            guards.append({"seed": s, "kind": "beam_150", "diff": float(np.mean(b150) - pub_b)})
        bad = [g for g in guards if abs(g["diff"]) > 1e-9]
        if bad:
            raise SystemExit(f"[{dataset}] guardia fallida: {bad}")

        rows["exact_150"].append(e150)
        rows["exact_20"].append(nd(exact_recs(model, tok, b, users, device, CTX_TRAIN)))
        rows["beam_20"].append(nd(beam_recs(model, tok, b, users, device, CTX_TRAIN)))
        z = np.load((pop_npz_dir / f"G3_beam_seed_{s}.npz"))
        pos = {int(u): i for i, u in enumerate(z["users"])}
        rows["beam_150_pub"].append([ndcg10_per_user(z["recs"][pos[u]], rel[u]) for u in users])
        if dataset == "ml-1m":
            zp = np.load(pop_npz_dir / f"Popularity_seed_{s}.npz")
            posp = {int(u): i for i, u in enumerate(zp["users"])}
            rows["pop"].append([ndcg10_per_user(zp["recs"][posp[u]], rel[u]) for u in users])
        print(f"[{dataset}] semilla {s}: exacto150 {np.mean(e150):.4f} exacto20 {np.mean(rows['exact_20'][-1]):.4f} "
              f"haz20 {np.mean(rows['beam_20'][-1]):.4f} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
        del model; torch.cuda.empty_cache()
    return users_ref, {k: np.array(v) for k, v in rows.items() if v}, guards


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"design": "design.md", "device": str(device), "torch": torch.__version__}

    users, M, guards = run_dataset("ml-1m", list(range(42, 47)), ROOT / "results/ml-1m/stage5/per_seed",
                                   ROOT / "results/ml-1m/stage5/recs", device)
    rng = np.random.default_rng(0)
    means = {k: {"mean": float(v.mean()), "per_seed": v.mean(axis=1).tolist()} for k, v in M.items()}

    def cmp(a, b):
        d = M[a].mean(axis=0) - M[b].mean(axis=0)
        ps = M[a].mean(axis=1) - M[b].mean(axis=1)
        return {"mean_diff": float(d.mean()), "seeds_favor_a": int((ps > 0).sum()), "n_seeds": len(ps),
                "per_seed_diffs": ps.tolist(), "user_ci95": user_boot_ci(d, rng), "perm_p": perm_test(d, rng)}

    res["ml-1m"] = {"n_users": len(users), "guards": guards, "means": means, "comparisons": {
        "exact_20 - exact_150": cmp("exact_20", "exact_150"),
        "beam_20 - beam_150_pub": cmp("beam_20", "beam_150_pub"),
        "exact_20 - pop": cmp("exact_20", "pop"),
        "beam_20 - pop": cmp("beam_20", "pop")}}

    users_s, Ms, guards_s = run_dataset("ml-latest-small", [42], ROOT / "results/stage5/per_seed",
                                        ROOT / "results/stage5/recs", device)
    res["ml-latest-small_seed42"] = {"n_users": len(users_s), "guards": guards_s,
                                     "means": {k: float(v.mean()) for k, v in Ms.items()}}
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    r = res["ml-1m"]; L = ["# Control de contexto de G3: tablas generadas", "",
        f"Generado por `scripts/control_g3_context.py`. ml-1m, semillas 42-46, {r['n_users']} usuarios. "
        f"Guardias (contexto 150 reproduce lo publicado): {len(r['guards'])} OK, máx. |dif| = {max(abs(g['diff']) for g in r['guards']):.1e}.", "",
        "| Variante | NDCG@10 medio | Por semilla |", "|---|---|---|"]
    for k, v in r["means"].items():
        L.append(f"| {k} | {v['mean']:.4f} | {', '.join(f'{x:.4f}' for x in v['per_seed'])} |")
    L += ["", "| Comparación (exploratoria) | Dif. media | Semillas a favor | IC95 usuarios | p perm. |", "|---|---|---|---|---|"]
    for k, v in r["comparisons"].items():
        L.append(f"| {k} | {v['mean_diff']:+.4f} | {v['seeds_favor_a']}/{v['n_seeds']} | "
                 f"[{v['user_ci95'][0]:+.4f}, {v['user_ci95'][1]:+.4f}] | {v['perm_p']:.4f} |")
    s = res["ml-latest-small_seed42"]
    L += ["", f"ml-latest-small, semilla 42 (descriptivo, {s['n_users']} usuarios): "
              + ", ".join(f"{k} {v:.4f}" for k, v in s["means"].items()), ""]
    (OUT / "tables.md").write_text("\n".join(L), encoding="utf-8")
    print("[ok]", OUT / "results.json")


if __name__ == "__main__":
    main()
