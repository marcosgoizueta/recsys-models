"""
audit_stage5_rqvae_encoder.py — ¿Cuánto afecta a los Semantic IDs que el RQ-VAE no se entrene?

En los experimentos publicados el RQ-VAE no se entrena por gradiente: los codebooks se ajustan con
K-means residual sobre los embeddings estandarizados x, y los códigos se asignan con RQVAE.quantize(),
que cuantiza x + encoder(x) con el encoder en sus pesos aleatorios iniciales (determinados por la semilla).
Este script compara, semilla por semilla (ml-latest-small, CPU, sin entrenar nada):
  - "publicado": códigos tal como los usan los experimentos (con el encoder aleatorio), y
  - "sin_encoder": cuantización residual directa de x (el espacio donde se ajustó K-means),
y mide la coherencia semántica de los ítems de train que comparten prefijo de código (niveles 1, 2 y 3):
coseno medio entre embeddings MiniLM y Jaccard medio de géneros, contra pares al azar.
Verifica además que el hash del mapa publicado coincide con results/stage5/seed_dependence_audit.json.

Salida: results/audits/rqvae_encoder_check.json
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from recsys.stage5.data_split import create_temporal_split
from recsys.stage5.rq_vae import RQVAE, SemanticIdManager

N_PAIRS = 20000


def pair_quality(codes, level, items, En, G, rng):
    """Pares de ítems que comparten los primeros `level` códigos (grupos ponderados por su cantidad de ítems)."""
    groups = {}
    for i in items:
        groups.setdefault(tuple(codes[i, :level]), []).append(i)
    multi = [g for g in groups.values() if len(g) > 1]
    w = np.array([len(g) for g in multi], float)
    w /= w.sum()
    pairs = [rng.choice(multi[k], 2, replace=False) for k in rng.choice(len(multi), N_PAIRS, p=w)]
    return {
        "cos_minilm": float(np.mean([En[a] @ En[b] for a, b in pairs])),
        "jaccard_generos": float(np.mean([len(G[a] & G[b]) / len(G[a] | G[b]) for a, b in pairs])),
        "items_en_grupos_de_2_o_mas": int(sum(len(g) for g in multi)),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ratings = pd.read_csv(ROOT / "data/ml-latest-small/ratings.csv")
    movies = pd.read_csv(ROOT / "data/ml-latest-small/movies.csv")
    E = np.load(ROOT / "data/cache/movie_embeddings_minilm.npy")
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    published = json.loads((ROOT / "results/stage5/seed_dependence_audit.json").read_text(encoding="utf-8"))
    genres = dict(zip(movies.movieId, movies.genres.str.split("|")))

    out = {"dataset": "ml-latest-small", "n_pairs": N_PAIRS, "seeds": {}}
    for seed in range(42, 52):
        b = create_temporal_split(ratings, movies, seed=seed)
        train = sorted(b.train_item_indices)
        cold = sorted(b.cold_item_indices)
        X = torch.tensor((E - E[train].mean(0)) / (E[train].std(0) + 1e-8), dtype=torch.float32)

        torch.manual_seed(seed)                      # mismo orden de operaciones que el orquestador
        rq = RQVAE().to("cpu")
        rq.rvq.init_from_kmeans(X[train], seed=seed)
        rq.eval()
        with torch.no_grad():
            ratio = float((rq.encoder(X).norm(dim=1) / X.norm(dim=1)).mean())
            codes = {"publicado": rq.quantize(X).numpy(), "sin_encoder": rq.rvq(X)[1].numpy()}

        mgr = SemanticIdManager(max_disambiguation=16)
        mgr.fit_train_items(train, codes["publicado"], b.train_full_df["item_idx"].value_counts().to_dict())
        mgr.assign_cold_items(cold, codes["publicado"])
        h = hashlib.sha256(json.dumps({str(k): list(v) for k, v in sorted(mgr.item_to_semantic_id.items())}).encode()).hexdigest()[:16]

        G = [None] * b.n_items
        for mid, i in b.item2idx.items():
            G[i] = set(genres[mid])
        rng = np.random.default_rng(0)
        rand = [rng.choice(train, 2, replace=False) for _ in range(N_PAIRS)]
        row = {
            "hash_mapa": h,
            "hash_coincide_con_publicado": h == published[str(seed)]["G1_hash"],
            "norma_encoder_sobre_norma_x": ratio,
            "coincidencia_por_prefijo": {str(L): float((codes["publicado"][:, :L] == codes["sin_encoder"][:, :L]).all(1).mean()) for L in (1, 2, 3)},
            "azar": {"cos_minilm": float(np.mean([En[a] @ En[c] for a, c in rand])),
                     "jaccard_generos": float(np.mean([len(G[a] & G[c]) / len(G[a] | G[c]) for a, c in rand]))},
        }
        for name, c in codes.items():
            row[name] = {str(L): pair_quality(c, L, train, En, G, rng) for L in (1, 2, 3)}
        out["seeds"][str(seed)] = row
        print(f"semilla {seed}: hash ok={row['hash_coincide_con_publicado']} | prefijo igual "
              + " ".join(f"L{L}={row['coincidencia_por_prefijo'][L]*100:.1f}%" for L in "123"), flush=True)

    S = out["seeds"].values()
    mean = lambda f: float(np.mean([f(r) for r in S]))
    out["resumen"] = {
        "hashes_coinciden": all(r["hash_coincide_con_publicado"] for r in S),
        "norma_encoder_sobre_norma_x": mean(lambda r: r["norma_encoder_sobre_norma_x"]),
        "coincidencia_por_prefijo": {L: mean(lambda r: r["coincidencia_por_prefijo"][L]) for L in "123"},
        "azar": {k: mean(lambda r: r["azar"][k]) for k in ("cos_minilm", "jaccard_generos")},
        **{n: {L: {k: mean(lambda r: r[n][L][k]) for k in ("cos_minilm", "jaccard_generos", "items_en_grupos_de_2_o_mas")} for L in "123"}
           for n in ("publicado", "sin_encoder")},
    }
    path = ROOT / "results" / "audits" / "rqvae_encoder_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out["resumen"], indent=1))
    print("Guardado:", path)


if __name__ == "__main__":
    main()
