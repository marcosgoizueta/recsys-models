"""
run_stage5_dataset.py — Orquestador de la Etapa 5 parametrizado por dataset (ml-latest-small, ml-1m).

Reproduce las recetas publicadas de la Etapa 5 (las mismas funciones que run_stage5_save_recs.py, que
reproduce los NDCG de results/stage5/ con diferencia 0) y agrega:
  * --dataset: carga con recsys.datasets (caché de embeddings separada por dataset);
  * selección de épocas de los generativos por pérdida de validación (--select-epochs), con el mismo
    procedimiento de la Fase 2c (train_core, eval. cada 2 épocas, paciencia 3, mejora mínima 0,005,
    semilla 42); G2 corre su propia parada con la config de G1, como en la Fase 2c;
  * guardado de checkpoints en models/<dataset>/seed_<s>/ (ignorado por git) para la demo;
  * JSON por modelo y semilla con métricas y metadatos, listas top-50 y líneas base (popularidad, azar).

Configuración heredada de ml-latest-small (decisión del 30/11/2026): L, política, lr y dropout de los
generativos; Two-Tower y ranker con la configuración de las Etapas 3 y 4. En ml-1m solo se eligen las
épocas de los generativos (en validación) y las de los Two-Tower ES (por semilla, como antes).

Guardia de regresión: con --dataset ml-latest-small los NDCG@10 se comparan contra results/stage5/per_seed*
y se escribe regression_check.json (PASS si todas las diferencias son 0).

Uso típico:
  py -3.11 scripts/run_stage5_dataset.py --dataset ml-latest-small --seeds 42            # guardia + checkpoints
  py -3.11 scripts/run_stage5_dataset.py --dataset ml-1m --select-epochs                # E* en validación
  py -3.11 scripts/run_stage5_dataset.py --dataset ml-1m --seeds 42 43 44 45 46         # corridas
  py -3.11 scripts/run_stage5_dataset.py --dataset ml-1m --quick                        # humo -> results/quick/
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import torch  # primero (conflicto de DLL en Windows)
import numpy as np
import pandas as pd

import scripts.run_stage5_grid as grid
from scripts.run_stage5_fase2c import compute_metrics_at_10_and_50, train_with_early_stopping_val_loss
from scripts.run_baselines_with_val_es import train_two_tower_with_early_stopping
from scripts.run_stage5_sensitivity_30ep import train_two_tower_fixed_epochs
from scripts.run_stage5_g1_exact import build_g1
from scripts.run_stage5_save_recs import train_gen, beam_recs, pad
from recsys.ranker import train_ranker
from recsys.evaluation import make_two_stage
from recsys.datasets import load_movielens, embeddings_cache_dir
from recsys.stage4.embeddings import generate_or_load_item_embeddings
from recsys.stage4.models import compute_retrieval_candidates_stage4
from recsys.stage5.data_split import create_temporal_split, generate_sliding_windows
from recsys.stage5.tokenizer import GenerativeTokenizer, build_random_id_map
from recsys.config import Stage3Config

# (max_len, lr, dropout) heredados de la selección en validación de ml-latest-small.
GEN_BASE = {"G1": (100, 1e-3, 0.1), "G2": (100, 1e-3, 0.1), "G3": (20, 5e-4, 0.2)}
# Épocas publicadas para ml-latest-small (Fase 2c). Para otros datasets salen de epoch_selection.json.
SMALL_EPOCHS = {"G1": 18, "G2": 18, "G3": 16}
TT_VARIANTS = [("A", "Two-Tower_A"), ("B", "Two-Tower_B"), ("C2", "Two-Tower_C2"), ("D2", "Two-Tower_D2")]
ALL_MODELS = ([f"FP_{p}" for _, p in TT_VARIANTS] + ["FP_Two-Stage"]
              + [f"ES_{p}" for _, p in TT_VARIANTS] + ["ES_Two-Stage"]
              + ["G1", "G2", "G3_beam", "G3_exact", "Popularity"])
PUBLISHED = {"ES": ROOT / "results/stage5/per_seed", "FP": ROOT / "results/stage5/per_seed_30ep"}


# ----------------------------------------------------------------------------- utilidades
def git_commit() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet"], cwd=ROOT) != 0
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "missing"


# Configuración heredada de las Etapas 3 y 4 (literal en run_baselines_with_val_es.py y
# run_stage5_sensitivity_30ep.py) y del ranker (Stage3Config); se registra para la regla 8.
TT_HPARAMS = {"embed_dim": 32, "batch": 256, "optimizer": "Adam", "lr": 5e-3, "weight_decay": 1e-6,
              "loss": "BCE", "n_neg_per_pos": 4, "relevance": "rating>=3.5",
              "es": {"patience": 3, "min_delta": 0.005, "max_epochs": 30, "eval": "ep1 y pares"}}
GEN_FIXED = {"d_model": 128, "d_ff": 1024, "heads": 6, "layers": "4+4", "batch": 128, "optimizer": "AdamW",
             "weight_decay": 1e-4, "precision": "bf16 autocast", "max_tokens": 150, "beam": 50}


def run_metadata(args, device, emb=None, out_dir: Path = None) -> dict:
    import transformers
    import sentence_transformers
    cfg = Stage3Config()
    meta = {
        "dataset": args.dataset, "git_commit": git_commit(), "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "torch": torch.__version__, "numpy": np.__version__, "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "python": platform.python_version(), "quick": bool(args.quick),
        "balanced_target_total": grid.BALANCED_TARGET_TOTAL,
        "code_sha256_16": {p: file_sha(ROOT / p) for p in (
            "scripts/run_stage5_dataset.py", "scripts/run_stage5_grid.py", "scripts/run_stage5_fase2c.py",
            "scripts/run_stage5_save_recs.py", "scripts/run_baselines_with_val_es.py",
            "scripts/run_stage5_sensitivity_30ep.py", "src/recsys/datasets.py", "src/recsys/stage5/models.py",
            "src/recsys/stage5/tokenizer.py", "src/recsys/stage5/data_split.py")},
        "two_tower_hparams": TT_HPARAMS,
        "ranker_hparams": {"embed_dim": cfg.embed_dim_ranker, "hidden": list(cfg.hidden_ranker),
                           "dropout": cfg.dropout_ranker, "lr": cfg.lr_ranker, "weight_decay": cfg.weight_decay_ranker,
                           "batch": cfg.batch_size_ranker, "epochs": cfg.n_epochs_ranker,
                           "negatives": "2 uniformes + 2 duros del top-100", "n_candidates": 50},
        "generative_fixed": GEN_FIXED,
    }
    if emb is not None:
        meta["embeddings_sha256_16"] = hashlib.sha256(emb.tobytes()).hexdigest()[:16]
    if out_dir is not None:
        meta["preregistration_sha256_16"] = file_sha(out_dir / "preregistration.md")
        meta["epoch_selection_sha256_16"] = file_sha(out_dir / "epoch_selection.json")
    return meta


def core_histories(bundle) -> dict:
    """Historial de train_core por usuario (train_full sin la cola de validación), como en la Fase 2c."""
    return {u: bundle.user_train_seq[u][: len(bundle.user_train_seq[u]) - len(bundle.user_val_seq[u])]
            for u in range(bundle.n_users)}


def balanced_total(bundle) -> int:
    """Misma definición que el 35.087 de ml-latest-small: tope de 100 ventanas por usuario sobre train_core."""
    return int(sum(len(generate_sliding_windows(s, max_len=100, max_windows_per_user=100))
                   for s in core_histories(bundle).values()))


def genre_matrix(movies, bundle):
    gd = dict(zip(movies["movieId"], movies["genres"].str.split("|")))
    genres = sorted({g for gl in gd.values() for g in gl if g != "(no genres listed)"})
    g2c = {g: c for c, g in enumerate(genres)}
    ig = np.zeros((bundle.n_items, len(genres)), dtype=np.float32)
    for mid, idx in bundle.item2idx.items():
        for g in gd.get(mid, []):
            if g in g2c:
                ig[idx, g2c[g]] = 1.0
    return ig


def g3_exact_recs_vectorized(model, tok, bundle, device):
    """Igual que run_stage5_save_recs.g3_exact_recs (mismos puntajes y desempates) pero sin el bucle por ítem."""
    model.eval(); out = {}
    tok_ids = np.array([tok.encode_target_item(i)[0] for i in range(bundle.n_items)])
    with torch.no_grad():
        for u in bundle.eval_users_test:
            seen = bundle.user_seen_train.get(u, set())
            inp = torch.tensor([tok.encode_input_sequence(bundle.user_train_seq[u], max_tokens=150)],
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


def two_stage_recs_with_ranker(model_a, bundle, item_genres_np, cfg, device, seed):
    """Copia literal de run_stage5_save_recs.two_stage_recs que además devuelve el ranker (para guardarlo)."""
    n_items = bundle.n_items
    top100 = compute_retrieval_candidates_stage4(model_a, bundle.n_users, n_items, bundle.seen_mask_np,
                                                 max_candidates=100, device=device)
    pos = bundle.train_full_df[bundle.train_full_df["rating"] >= 3.5]
    pu, pi = pos["user_idx"].values, pos["item_idx"].values
    up = np.zeros((bundle.n_users, n_items), dtype=np.float32); up[pu, pi] = 1.0
    ug = up @ item_genres_np
    ug = ug / np.maximum(ug.sum(axis=1, keepdims=True), 1.0)
    lp = np.log1p(bundle.item_popularity).astype(np.float32)
    ranker, _ = train_ranker(pos_users=pu, pos_items=pi, n_users=bundle.n_users, n_items=n_items,
                             user_genre_np=ug, item_genre_np=item_genres_np, item_logpop_np=lp,
                             seen_mask_np=bundle.seen_mask_np, retrieval_topk=top100,
                             n_uniform=2, n_hard=2, cfg=cfg, device=device, seed=seed)
    fn = make_two_stage(ranker, top100, n_candidates=50, device=device, top_k=50)
    return {u: list(fn(u)) for u in bundle.eval_users_test}, ranker, {"user_genre": ug, "item_logpop": lp}


def popularity_recs(bundle):
    cands = np.argsort(bundle.item_popularity)[::-1]
    out = {}
    for u in bundle.eval_users_test:
        seen = bundle.user_seen_train.get(u, set())
        out[u] = [i for i in cands if i not in seen][:50]
    return out


def random_baseline(bundle, n_sim: int = 20, seed: int = 42) -> dict:
    """Azar: cold_recall@50 y tail@10 analíticos (esperanza exacta); cov@10 por simulación."""
    users = [u for u in bundle.eval_users_test if bundle.test_relevant_by_user.get(u)]
    n_items = bundle.n_items
    tail = np.array([bundle.item_buckets.get(i, "0") in {"0", "1-5"} for i in range(n_items)])
    cold = set(bundle.cold_item_indices)
    cold_rec, tails, unseen_by_u = [], [], {}
    for u in users:
        mask = ~bundle.seen_mask_np[u]
        unseen = np.flatnonzero(mask)
        unseen_by_u[u] = unseen
        tails.append(tail[unseen].mean())
        if bundle.test_relevant_by_user[u] & cold:          # ítems fríos nunca están vistos en train
            cold_rec.append(min(50, len(unseen)) / len(unseen))
    rng = np.random.RandomState(seed)
    covs = []
    for _ in range(n_sim):
        rec = set()
        for u in users:
            rec.update(rng.choice(unseen_by_u[u], size=10, replace=False).tolist())
        covs.append(len(rec) / n_items)
    return {"cold_recall@50_expected": float(np.mean(cold_rec)) if cold_rec else None,
            "tail@10_expected": float(np.mean(tails)), "cov@10_sim_mean": float(np.mean(covs)),
            "cov@10_sim_std": float(np.std(covs)), "n_sim": n_sim, "n_eval_users": len(users)}


def save_ckpt(path: Path, **payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


# ----------------------------------------------------------------------------- fases
def select_epochs(args, device, ratings, movies, emb, out_dir: Path):
    """E* de G1, G2 y G3 por pérdida de validación (procedimiento de la Fase 2c), cada uno con su propia parada."""
    seed = args.seeds[0]
    b = create_temporal_split(ratings, movies, seed=seed)
    hist = core_histories(b)
    sel_dir = out_dir / "epoch_selection"; sel_dir.mkdir(parents=True, exist_ok=True)
    result = {"seed": seed, "procedure": "train_core, val loss cada 2 épocas, paciencia 3, min_delta 0.005",
              "meta": run_metadata(args, device, emb, out_dir)}
    tok1, code_hash = build_g1(b, emb, seed)
    toks = {"G1": tok1, "G3": GenerativeTokenizer("G3", n_items=b.n_items),
            "G2": GenerativeTokenizer("G2", n_items=b.n_items,
                                      random_id_map=build_random_id_map(tok1.id_map, seed=seed))}
    # Como en la Fase 2c (run_stage5_fase2c.py:389), G2 corre su propia parada temprana con la config de G1.
    for var in ("G1", "G3", "G2"):
        L, lr, drop = GEN_BASE[var]
        res = train_with_early_stopping_val_loss(
            variant=var, config_name=f"{args.dataset}_seed{seed}", tok=toks[var], max_len=L, policy="balanceado",
            lr=lr, dropout_rate=drop, user_core_histories=hist, bundle=b, seed=seed, device=device,
            max_epochs=args.max_epochs_select, eval_ndcg=False)
        (sel_dir / f"{var}_curve.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        result[var] = {"E_star": res["best_epoch"], "best_val_loss": res["best_val_loss"],
                       "duration_s": res["duration_s"]}
        print(f"[select] {var}: E*={res['best_epoch']} val_loss={res['best_val_loss']:.4f} "
              f"({res['duration_s']/60:.1f} min)", flush=True)
    result["G1"]["code_hash"] = code_hash
    (out_dir / "epoch_selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[select] guardado {out_dir / 'epoch_selection.json'}", flush=True)


def load_epochs(args, out_dir: Path) -> dict:
    if args.quick:
        return {"G1": 1, "G2": 1, "G3": 1}
    if args.dataset == "ml-latest-small":
        return dict(SMALL_EPOCHS)
    f = out_dir / "epoch_selection.json"
    if not f.exists():
        sys.exit(f"Falta {f}: corré primero con --select-epochs.")
    j = json.loads(f.read_text(encoding="utf-8"))
    return {v: int(j[v]["E_star"]) for v in ("G1", "G2", "G3")}


def run_seeds(args, device, ratings, movies, emb, out_dir: Path, models_dir: Path):
    epochs = load_epochs(args, out_dir)
    tt_fixed = 1 if args.quick else 30
    tt_es_max = 2 if args.quick else 30
    per_seed = out_dir / "per_seed"; recs_dir = out_dir / "recs"
    per_seed.mkdir(parents=True, exist_ok=True); recs_dir.mkdir(parents=True, exist_ok=True)
    sel = set(args.models) if args.models else set(ALL_MODELS)
    meta = run_metadata(args, device, emb, out_dir)
    reg_path = out_dir / "regression_check.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    check_regression = args.dataset == "ml-latest-small" and not args.quick

    for seed in args.seeds:
        t_seed = time.perf_counter()
        print(f"\n=== {args.dataset} | SEMILLA {seed} ===", flush=True)
        b = create_temporal_split(ratings, movies, seed=seed)
        users = b.eval_users_test
        ig = genre_matrix(movies, b)
        cold = np.zeros(b.n_items, dtype=bool); cold[list(b.cold_item_indices)] = True
        cfg = Stage3Config(data_dir=ROOT / "data", seed=seed, device="cuda" if device.type == "cuda" else "cpu")
        ckpt = models_dir / f"seed_{seed}"

        if seed == args.seeds[0]:
            maps = {"item_idx_to_movieId": {int(i): int(m) for i, m in b.idx2item.items()},
                    "user_idx_to_userId": {int(i): int(u) for u, i in b.user2idx.items()}}
            models_dir.mkdir(parents=True, exist_ok=True)
            (models_dir / "id_maps.json").write_text(json.dumps(maps), encoding="utf-8")
            rb = random_baseline(b)
            (out_dir / "random_baseline.json").write_text(json.dumps(rb, indent=2), encoding="utf-8")

        def todo(name):
            if name not in sel:
                return False
            f = per_seed / f"{name}_seed_{seed}.json"
            if not f.exists():
                return True
            # Reanudación: el JSON existente tiene que venir de la misma configuración.
            old = json.loads(f.read_text(encoding="utf-8"))
            om = old.get("meta", {})
            same = (om.get("balanced_target_total") == meta["balanced_target_total"]
                    and om.get("embeddings_sha256_16") == meta["embeddings_sha256_16"]
                    and om.get("epoch_selection_sha256_16") == meta["epoch_selection_sha256_16"]
                    and om.get("preregistration_sha256_16") == meta["preregistration_sha256_16"])
            if not same:
                sys.exit(f"{f} existe con otra configuración (meta distinta). Movelo o borralo a mano antes de reanudar.")
            return False

        def record(name, recs, extra=None, published=None):
            recs = {u: list(recs[u]) for u in users}
            np.savez_compressed(recs_dir / f"{name}_seed_{seed}.npz",
                                users=np.array(users, dtype=np.int32), recs=pad(recs, users))
            m = compute_metrics_at_10_and_50(recs, b.test_relevant_by_user, users, b.cold_item_indices,
                                             b.item_buckets, b.n_items, beam_size=50)
            m.update(extra or {}); m["seed"] = seed; m["model"] = name; m["meta"] = meta
            (per_seed / f"{name}_seed_{seed}.json").write_text(json.dumps(m, indent=2, default=float),
                                                               encoding="utf-8")
            msg = f"  {name} seed {seed}: NDCG@10={m['ndcg@10']:.6f}"
            if check_regression and published is not None:
                d = m["ndcg@10"] - published
                reg[f"{name}|{seed}"] = {"ndcg_new": m["ndcg@10"], "ndcg_published": published, "diff": d}
                reg_path.write_text(json.dumps(reg, indent=2), encoding="utf-8")
                msg += f" | publicado {published:.6f} | diff {d:+.2e}"
            print(msg, flush=True)

        def published(kind, pre, sub=None):
            p = PUBLISHED[kind] / f"{pre}_seed_{seed}.json"
            if not p.exists():
                return None
            j = json.loads(p.read_text()); return (j[sub] if sub else j)["ndcg@10"]

        if todo("Popularity"):
            record("Popularity", popularity_recs(b))

        # --- Two-Tower con 30 épocas fijas (+ Two-Stage sobre A) ---
        for v, pre in TT_VARIANTS:
            need_ts = v == "A" and todo("FP_Two-Stage")
            if todo(f"FP_{pre}") or need_ts:
                t0 = time.perf_counter()
                m = train_two_tower_fixed_epochs(v, b, emb, ig, cold, device, seed=seed, epochs=tt_fixed)
                tt = time.perf_counter() - t0
                if args.save_models:
                    save_ckpt(ckpt / f"FP_{pre}.pt", model=m, state_dict=m.state_dict(), variant=v, epochs=tt_fixed)
                if todo(f"FP_{pre}"):
                    top = compute_retrieval_candidates_stage4(m, b.n_users, b.n_items, b.seen_mask_np,
                                                              max_candidates=50, device=device)
                    record(f"FP_{pre}", {u: top[u] for u in users}, {"epochs": tt_fixed, "train_time_s": tt},
                           published("FP", pre))
                if need_ts:
                    r, ranker, feats = two_stage_recs_with_ranker(m, b, ig, cfg, device, seed)
                    if args.save_models:
                        save_ckpt(ckpt / "FP_Two-Stage_ranker.pt", model=ranker, state_dict=ranker.state_dict(),
                                  retrieval="FP_Two-Tower_A.pt", item_genre=ig, **feats)
                    record("FP_Two-Stage", r, {"retrieval_epochs": tt_fixed}, published("FP", "Two-Stage"))
        # --- Two-Tower con parada por pérdida de validación (+ Two-Stage sobre A) ---
        for v, pre in TT_VARIANTS:
            need_ts = v == "A" and todo("ES_Two-Stage")
            if todo(f"ES_{pre}") or need_ts:
                t0 = time.perf_counter()
                m, best_ep, best_loss, hist = train_two_tower_with_early_stopping(
                    v, b, emb, ig, cold, cfg, device, seed=seed, max_epochs=tt_es_max)
                tt = time.perf_counter() - t0
                if args.save_models:
                    save_ckpt(ckpt / f"ES_{pre}.pt", model=m, state_dict=m.state_dict(), variant=v, E_star=best_ep)
                extra = {"E_star": best_ep, "best_val_loss": float(best_loss), "train_time_s": tt, "history": hist}
                if todo(f"ES_{pre}"):
                    top = compute_retrieval_candidates_stage4(m, b.n_users, b.n_items, b.seen_mask_np,
                                                              max_candidates=50, device=device)
                    record(f"ES_{pre}", {u: top[u] for u in users}, extra, published("ES", pre))
                if need_ts:
                    r, ranker, feats = two_stage_recs_with_ranker(m, b, ig, cfg, device, seed)
                    if args.save_models:
                        save_ckpt(ckpt / "ES_Two-Stage_ranker.pt", model=ranker, state_dict=ranker.state_dict(),
                                  retrieval="ES_Two-Tower_A.pt", item_genre=ig, **feats)
                    record("ES_Two-Stage", r, {"retrieval_E_star": best_ep}, published("ES", "Two-Stage"))

        # --- Generativos ---
        if any(todo(n) for n in ("G1", "G2", "G3_beam", "G3_exact")):
            tok1, code_hash = build_g1(b, emb, seed)
            sid = tok1.id_map
            n_tuples = len({tuple(t) for t in sid.values()})
            sid_info = {"code_hash": code_hash, "n_items": b.n_items, "n_unique_semantic_ids": n_tuples}

            def gen(name, tok, var, decode):
                L, lr, drop = GEN_BASE[var]
                cfg_g = (L, lr, drop, epochs[var])
                t0 = time.perf_counter(); model = train_gen(tok, b, seed, device, cfg_g); t1 = time.perf_counter()
                if args.save_models:
                    save_ckpt(ckpt / f"{var}.pt", model=model, state_dict=model.state_dict(), variant=var,
                              id_map={int(k): list(map(int, v)) for k, v in (tok.id_map or {}).items()},
                              cfg={"max_len": L, "lr": lr, "dropout": drop, "epochs": epochs[var]})
                return model, {"max_len": L, "lr": lr, "dropout": drop, "epochs": epochs[var],
                               "policy": "balanceado", "train_time_s": t1 - t0}

            def timed(fn, *a):
                t0 = time.perf_counter(); r = fn(*a)
                return r, (time.perf_counter() - t0) / len(users) * 1000.0

            if todo("G1"):
                m, info = gen("G1", tok1, "G1", None)
                r, lat = timed(beam_recs, m, tok1, b, device)
                record("G1", r, {**info, **sid_info, "beam": 50, "latency_ms": lat}, published("ES", "G1"))
            if todo("G2"):
                tok2 = GenerativeTokenizer("G2", n_items=b.n_items, random_id_map=build_random_id_map(sid, seed=seed))
                m, info = gen("G2", tok2, "G2", None)
                r, lat = timed(beam_recs, m, tok2, b, device)
                rmap_hash = hashlib.sha256(json.dumps(
                    {str(k): list(map(int, v)) for k, v in sorted(tok2.id_map.items())}).encode()).hexdigest()[:16]
                record("G2", r, {**info, "beam": 50, "latency_ms": lat, "random_map_hash": rmap_hash},
                       published("ES", "G2"))
            if todo("G3_beam") or todo("G3_exact"):
                tok3 = GenerativeTokenizer("G3", n_items=b.n_items)
                m, info = gen("G3", tok3, "G3", None)
                if todo("G3_beam"):
                    r, lat = timed(beam_recs, m, tok3, b, device)
                    record("G3_beam", r, {**info, "beam": 50, "latency_ms": lat}, published("ES", "G3", "beam_50"))
                if todo("G3_exact"):
                    r, lat = timed(g3_exact_recs_vectorized, m, tok3, b, device)
                    record("G3_exact", r, {**info, "latency_ms": lat}, published("ES", "G3", "exact"))

        print(f"Semilla {seed} completa en {(time.perf_counter() - t_seed) / 60:.1f} min", flush=True)

    if check_regression and reg:
        bad = {k: v for k, v in reg.items() if v["diff"] != 0.0}
        print(f"\n[REGRESIÓN] {'PASS' if not bad else 'FAIL'}: {len(reg) - len(bad)}/{len(reg)} con diferencia 0", flush=True)
        for k, v in bad.items():
            print(f"  DIFERENCIA {k}: {v}", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ml-latest-small", "ml-1m"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--models", nargs="+", default=None, choices=ALL_MODELS)
    ap.add_argument("--select-epochs", action="store_true", help="Elige E* de G1/G3 en validación y termina.")
    ap.add_argument("--max-epochs-select", type=int, default=50)
    ap.add_argument("--no-save-models", dest="save_models", action="store_false")
    ap.add_argument("--quick", action="store_true", help="Humo: 1-2 épocas, salida en results/quick/.")
    args = ap.parse_args()
    if args.quick:
        args.max_epochs_select = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = ROOT / "results" / ("quick" if args.quick else "") / args.dataset / "stage5"
    if args.dataset == "ml-latest-small" and not args.quick:
        base = ROOT / "results" / "ml-latest-small" / "stage5_rerun"   # nunca escribe en results/stage5/
    models_dir = ROOT / "models" / ("quick" if args.quick else "") / args.dataset
    base.mkdir(parents=True, exist_ok=True)

    ratings, movies = load_movielens(args.dataset, ROOT / "data")
    b0 = create_temporal_split(ratings, movies, seed=args.seeds[0])
    emb, emb_meta = generate_or_load_item_embeddings(movies, b0.item2idx, embeddings_cache_dir(args.dataset, ROOT / "data"))
    if emb.shape[0] != b0.n_items:
        sys.exit(f"Embeddings con {emb.shape[0]} filas y catálogo de {b0.n_items} ítems.")
    total = balanced_total(b0)
    if args.dataset == "ml-latest-small" and total != 35087:
        sys.exit(f"Chequeo fallido: el total balanceado de ml-latest-small dio {total} (esperado 35087).")
    grid.BALANCED_TARGET_TOTAL = total
    print(f"[{args.dataset}] usuarios={b0.n_users} ítems={b0.n_items} ratings={len(ratings)} "
          f"ventanas_balanceado={total} dispositivo={device}", flush=True)
    emb_sha = hashlib.sha256(emb.tobytes()).hexdigest()[:16]
    (base / "dataset_info.json").write_text(json.dumps({
        "dataset": args.dataset, "n_users": b0.n_users, "n_items": b0.n_items, "n_ratings": len(ratings),
        "balanced_target_total": total, "embeddings_sha256_16": emb_sha,
        "embeddings_model": emb_meta.get("model_name"), "embeddings_revision": emb_meta.get("revision_commit"),
    }, indent=2), encoding="utf-8")

    if args.select_epochs:
        select_epochs(args, device, ratings, movies, emb, base)
    else:
        run_seeds(args, device, ratings, movies, emb, base, models_dir)


if __name__ == "__main__":
    main()
