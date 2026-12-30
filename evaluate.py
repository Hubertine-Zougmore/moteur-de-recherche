"""
evaluate.py - Évaluation du moteur (BM25 vs TF-IDF).

Étape 1 :  python evaluate.py --pool
    Affiche, pour chaque requête, l'union des 10 premiers résultats des deux modèles
    (méthode du "pooling"). Vous lisez ces articles et recopiez dans queries.json,
    champ "relevant", les titres jugés pertinents.

Étape 2 :  python evaluate.py
    Calcule P@5, P@10, R@10, MAP, nDCG@10, MRR et le temps de réponse moyen.
    Écrit results_par_requete.csv et affiche un tableau Markdown pour le rapport.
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


def main():
    engine = SearchEngine(load_corpus("data/corpus.jsonl"))
    with open("queries.json", encoding="utf-8") as f:
        queries = json.load(f)
    titles_in_corpus = {norm(d["title"]) for d in engine.docs}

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
