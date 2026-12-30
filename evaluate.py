"""
evaluate.py - Évaluation du moteur (BM25 vs TF-IDF).

Étape 1 :  python evaluate.py --pool
    Affiche, pour chaque requête, l'union des 10 premiers résultats des deux modèles
    (méthode du "pooling"). Vous lisez ces articles et recopiez dans queries.json,
    champ "relevant", les titres jugés pertinents.

Étape 2 :  python evaluate.py
    Calcule P@5, P@10, R@10, MAP, nDCG@10, MRR et le temps de réponse moyen.
    Écrit results_par_requete.csv et affiche un tableau Markdown pour le rapport.

Option :  ajoutez  --corpus data/corpus_v2.jsonl  à n'importe quelle commande pour changer de corpus.
          ajoutez  --queries queries_v2.json  pour utiliser un autre fichier de requêtes et de jugements.

Étape 3 (bonus) :  python evaluate.py --perso
    Évalue la personnalisation par simulation : 1 ou 2 documents pertinents servent de
    "clics passés" pour construire le profil, et on mesure le classement des autres
    documents pertinents avec et sans personnalisation.
"""
import csv
import json
import math
import sys
import time

from engine import SearchEngine, load_corpus

MODELS = {"bm25": "BM25", "tfidf": "TF-IDF"}


def norm(title):
    return title.strip().casefold()


def metrics(ranked_titles, relevant):
    rel = {norm(t) for t in relevant}
    flags = [norm(t) in rel for t in ranked_titles]
    R = len(rel)

    def p_at(k):
        return sum(flags[:k]) / k

    ap, hits = 0.0, 0
    for i, f in enumerate(flags, start=1):
        if f:
            hits += 1
            ap += hits / i
    ap = ap / R if R else 0.0

    dcg = sum(1 / math.log2(i + 2) for i, f in enumerate(flags[:10]) if f)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(R, 10)))
    rr = next((1 / i for i, f in enumerate(flags, start=1) if f), 0.0)
    return {
        "P@5": p_at(5), "P@10": p_at(10),
        "R@10": sum(flags[:10]) / R if R else 0.0,
        "AP": ap, "nDCG@10": dcg / idcg if idcg else 0.0, "RR": rr,
    }


def run_perso(engine, queries):
    """Évaluation simulée de la personnalisation (collection résiduelle : les clics sont retirés)."""
    title2id = {norm(d["title"]): i for i, d in enumerate(engine.docs)}
    configs = {
        "Sans personnalisation": None,
        "Reclassement (alpha=0,7)": dict(alpha=0.7, expand=False),
        "Reclassement + expansion (beta=1)": dict(alpha=0.7, expand=True, beta=1.0),
        "Reclassement + expansion (beta=0,5)": dict(alpha=0.7, expand=True, beta=0.5),
        "Reclassement + expansion (beta=0,3)": dict(alpha=0.7, expand=True, beta=0.3),
        "Reclassement + expansion (beta=0,1)": dict(alpha=0.7, expand=True, beta=0.1),
    }
    rows = []
    for n_clicks in (1, 2):
        agg = {c: {} for c in configs}
        used = 0
        for q in queries:
            ids = [title2id[norm(t)] for t in q["relevant"] if norm(t) in title2id]
            if len(ids) < n_clicks + 2:  # il faut au moins 2 documents pertinents restants
                continue
            clicked = ids[:n_clicks]
            clicked_set = set(clicked)
            rest = [engine.docs[i]["title"] for i in ids[n_clicks:]]
            profile = engine.build_profile(clicked)
            used += 1
            for name, cfg in configs.items():
                if cfg is None:
                    res = engine.search(q["query"], "bm25", 100 + n_clicks)
                else:
                    res = engine.search_personalized(q["query"], profile, "bm25", 100 + n_clicks, **cfg)
                ranked = [engine.docs[i]["title"] for i, _ in res if i not in clicked_set][:100]
                m_ = metrics(ranked, rest)
                rows.append({"clics": n_clicks, "requete": q["id"], "configuration": name,
                             **{k_: round(v_, 4) for k_, v_ in m_.items()}})
                for key, v in m_.items():
                    agg[name][key] = agg[name].get(key, 0) + v
        print(f"\n### {n_clicks} clic(s) simulé(s) - {used} requêtes évaluables\n")
        if not used:
            print("Aucune requête avec assez de documents pertinents.")
            continue
        print("| Configuration | P@10 | R@10 | MAP | nDCG@10 |")
        print("|---|---|---|---|---|")
        for name in configs:
            a = {k: v / used for k, v in agg[name].items()}
            print(f"| {name} | {a['P@10']:.3f} | {a['R@10']:.3f} | {a['AP']:.3f} | {a['nDCG@10']:.3f} |")

    if rows:
        with open("results_perso_par_requete.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("\nDétail par requête : results_perso_par_requete.csv")


def main():
    corpus_path = sys.argv[sys.argv.index("--corpus") + 1] if "--corpus" in sys.argv else "data/corpus.jsonl"
    engine = SearchEngine(load_corpus(corpus_path))
    print(f"Corpus : {corpus_path} ({len(engine.docs)} documents)")
    queries_path = sys.argv[sys.argv.index("--queries") + 1] if "--queries" in sys.argv else "queries.json"
    with open(queries_path, encoding="utf-8") as f:
        queries = json.load(f)
    titles_in_corpus = {norm(d["title"]) for d in engine.docs}

    if "--perso" in sys.argv:
        run_perso(engine, queries)
        return

    if "--pool" in sys.argv:
        for q in queries:
            pool = []
            for m in MODELS:
                for doc_id, _ in engine.search(q["query"], m, 10):
                    t = engine.docs[doc_id]["title"]
                    if t not in pool:
                        pool.append(t)
            print(f"\n=== {q['id']} : {q['query']}")
            for t in pool:
                print("   -", t)
        return

    rows, agg = [], {m: {} for m in MODELS}
    used = 0
    for q in queries:
        if not q["relevant"]:
            print(f"[!] {q['id']} ignorée : aucun document pertinent renseigné")
            continue
        for t in q["relevant"]:
            if norm(t) not in titles_in_corpus:
                print(f"[!] {q['id']} : titre pertinent absent du corpus -> {t}")
        used += 1
        for m in MODELS:
            t0 = time.perf_counter()
            res = engine.search(q["query"], m, 100)
            ms = (time.perf_counter() - t0) * 1000
            ranked = [engine.docs[i]["title"] for i, _ in res]
            r = metrics(ranked, q["relevant"])
            r["ms"] = ms
            rows.append({"requete": q["id"], "modele": MODELS[m], **{k: round(v, 4) for k, v in r.items()}})
            for k, v in r.items():
                agg[m][k] = agg[m].get(k, 0) + v

    if not used:
        print("Aucune requête évaluable : remplissez 'relevant' dans queries.json (voir --pool).")
        return

    with open("results_par_requete.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nRésultats moyens sur {used} requêtes\n")
    print("| Modèle | P@5 | P@10 | R@10 | MAP | nDCG@10 | MRR | Temps (ms) |")
    print("|---|---|---|---|---|---|---|---|")
    for m, name in MODELS.items():
        a = {k: v / used for k, v in agg[m].items()}
        print(f"| {name} | {a['P@5']:.3f} | {a['P@10']:.3f} | {a['R@10']:.3f} | {a['AP']:.3f} "
              f"| {a['nDCG@10']:.3f} | {a['RR']:.3f} | {a['ms']:.1f} |")


if __name__ == "__main__":
    main()
