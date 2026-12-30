"""
significance.py - Tests statistiques appariés sur les scores par requête.

  python significance.py            compare BM25 et TF-IDF (lit results_par_requete.csv)
  python significance.py --perso    compare chaque configuration de personnalisation à
                                    "Sans personnalisation" (lit results_perso_par_requete.csv)

Pour chaque comparaison : écart moyen, intervalle de confiance à 95 % (bootstrap) et valeur p d'un test de
permutation exact par retournement des signes. Aucune correction pour comparaisons multiples : avec
quelques requêtes seulement, la puissance est faible, il faut interpréter les p avec prudence.
"""
import csv
import itertools
import random
import sys
from collections import defaultdict


def read(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def paired(a, b, n_boot=10000, seed=42):
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    wins = sum(x > 1e-9 for x in d)
    losses = sum(x < -1e-9 for x in d)
    ties = n - wins - losses
    obs = abs(mean) - 1e-12
    if n <= 16:  # test exact : toutes les combinaisons de signes
        total = 2 ** n
        count = sum(1 for s in itertools.product((1, -1), repeat=n)
                    if abs(sum(si * x for si, x in zip(s, d)) / n) >= obs)
        p = count / total
    else:
        rng = random.Random(seed)
        total = 20000
        count = sum(1 for _ in range(total)
                    if abs(sum(rng.choice((1, -1)) * x for x in d) / n) >= obs)
        p = (count + 1) / (total + 1)
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in range(n)) / n for _ in range(n_boot))
    return mean, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1], p, wins, ties, losses


def fp(p):
    return "< 0,001" if p < 0.001 else f"{p:.3f}"


def qkey(q):
    return (len(q), q)


def base_report(path="results_par_requete.csv"):
    data = defaultdict(dict)
    for r in read(path):
        data[r["modele"]][r["requete"]] = r
    queries = sorted(set(data["BM25"]) & set(data["TF-IDF"]), key=qkey)
    labels = {"P@5": "P@5", "P@10": "P@10", "R@10": "R@10", "AP": "MAP", "nDCG@10": "nDCG@10", "RR": "MRR"}
    print(f"\nBM25 contre TF-IDF sur {len(queries)} requêtes (écart = BM25 - TF-IDF)\n")
    print("| Métrique | BM25 | TF-IDF | Écart | IC 95 % | p | BM25 > / = / < |")
    print("|---|---|---|---|---|---|---|")
    for key, label in labels.items():
        a = [float(data["BM25"][q][key]) for q in queries]
        b = [float(data["TF-IDF"][q][key]) for q in queries]
        mean, lo, hi, p, w, t, l = paired(a, b)
        print(f"| {label} | {sum(a)/len(a):.3f} | {sum(b)/len(b):.3f} | {mean:+.3f} | "
              f"[{lo:+.3f} ; {hi:+.3f}] | {fp(p)} | {w} / {t} / {l} |")


def perso_report(path="results_perso_par_requete.csv"):
    data = defaultdict(lambda: defaultdict(dict))  # clics -> configuration -> requête -> ligne
    order = []
    for r in read(path):
        data[r["clics"]][r["configuration"]][r["requete"]] = r
        if r["configuration"] not in order:
            order.append(r["configuration"])
    base = "Sans personnalisation"
    for clics in sorted(data):
        print(f"\n### {clics} clic(s) simulé(s) - écart par rapport à « {base} »\n")
        print("| Configuration | Écart MAP | IC 95 % | p | Écart nDCG@10 | IC 95 % | p |")
        print("|---|---|---|---|---|---|---|")
        for conf in order:
            if conf == base or conf not in data[clics]:
                continue
            qs = sorted(set(data[clics][conf]) & set(data[clics][base]), key=qkey)
            cells = []
            for key in ("AP", "nDCG@10"):
                a = [float(data[clics][conf][q][key]) for q in qs]
                b = [float(data[clics][base][q][key]) for q in qs]
                mean, lo, hi, p, *_ = paired(a, b)
                cells.append(f"{mean:+.3f} | [{lo:+.3f} ; {hi:+.3f}] | {fp(p)}")
            print(f"| {conf} | " + " | ".join(cells) + f" |  ({len(qs)} requêtes)")


if __name__ == "__main__":
    perso_report() if "--perso" in sys.argv else base_report()
