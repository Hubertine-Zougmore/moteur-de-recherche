"""
collect.py - Collecte d'un corpus d'articles Wikipédia (français) sur le Burkina Faso.

Usage :
  python collect.py                  -> 600 articles, écrit data/corpus.jsonl
  python collect.py 800              -> nombre d'articles souhaité
  python collect.py 1000 --extend    -> part de data/corpus.jsonl (laissé intact), ajoute de nouveaux
                                        articles (éducation, santé, culture...) et écrit data/corpus_v2.jsonl
                                        Les identifiants et titres existants sont conservés : vos jugements
                                        de pertinence restent valables.

Résultat : un document JSON par ligne (id, title, url, text).
"""
import json
import os
import sys
import time
from urllib.parse import quote

import requests

API = "https://fr.wikipedia.org/w/api.php"
# Wikipédia demande un User-Agent identifiable : mettez votre adresse e-mail.
HEADERS = {"User-Agent": "MoteurRI-UJKZ/1.0 (projet universitaire Master SIR; contact: votre.email@exemple.bf)"}

SEEDS = [
    "Burkina Faso", "histoire du Burkina Faso", "Haute-Volta", "Thomas Sankara", "Blaise Compaoré",
    "Ouagadougou", "Bobo-Dioulasso", "Koudougou", "Ouahigouya", "régions du Burkina Faso",
    "provinces du Burkina Faso", "géographie du Burkina Faso", "climat Sahel", "parc national Burkina Faso",
    "économie du Burkina Faso", "coton Burkina Faso", "mines d'or Burkina Faso", "agriculture Burkina Faso",
    "élevage Burkina Faso", "culture du Burkina Faso", "FESPACO cinéma africain", "cinéma burkinabè",
    "musique burkinabè", "littérature burkinabè", "artisanat Burkina Faso", "langues du Burkina Faso",
    "mooré", "dioula", "Mossis", "Bobos peuple", "religion au Burkina Faso", "éducation au Burkina Faso",
    "université Ouagadougou", "santé au Burkina Faso", "paludisme", "sport Burkina Faso",
    "football Burkina Faso Étalons", "politique du Burkina Faso", "armée Burkina Faso", "Sahel",
    "Afrique de l'Ouest", "Union économique et monétaire ouest-africaine", "CEDEAO",
    "énergie Burkina Faso", "eau et assainissement Burkina Faso", "démographie du Burkina Faso",
    "personnalité burkinabè", "écrivain burkinabè", "musicien burkinabè", "réalisateur burkinabè",
]

# Thèmes peu couverts par le premier corpus (utilisés avec --extend)
SEEDS_EXTRA = [
    "enseignement primaire Burkina Faso", "enseignement secondaire Burkina Faso",
    "enseignement supérieur Burkina Faso", "alphabétisation Burkina Faso", "école Burkina Faso",
    "lycée Ouagadougou", "formation professionnelle Burkina Faso", "université Burkina Faso",
    "paludisme Burkina Faso", "santé publique Burkina Faso", "vaccination Burkina Faso",
    "VIH sida Burkina Faso", "méningite ceinture africaine", "hôpital Ouagadougou",
    "centre hospitalier universitaire Burkina Faso", "mortalité infantile Afrique de l'Ouest",
    "nutrition Sahel", "harmattan", "saison des pluies Burkina Faso", "sécheresse Sahel",
    "Tour du Faso cyclisme", "athlétisme Burkina Faso", "football burkinabè championnat",
    "Semaine nationale de la culture Bobo-Dioulasso", "Salon international de l'artisanat de Ouagadougou",
    "masques Burkina Faso", "islam au Burkina Faso", "fulfulde", "gourmantchema",
]


def search_titles(query, wanted=60):
    """Retourne jusqu'à `wanted` titres d'articles pour une requête."""
    titles, offset = [], 0
    while len(titles) < wanted:
        params = {
            "action": "query", "list": "search", "srsearch": query, "srlimit": 50,
            "sroffset": offset, "srnamespace": 0, "format": "json",
        }
        r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
        hits = data.get("query", {}).get("search", [])
        if not hits:
            break
        titles += [h["title"] for h in hits]
        if "continue" not in data:
            break
        offset = data["continue"]["sroffset"]
    return titles[:wanted]


def fetch_text(title):
    """Texte intégral (sans balises) d'un article."""
    params = {
        "action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "plain",
        "titles": title, "redirects": 1, "format": "json",
    }
    r = requests.get(API, params=params, headers=HEADERS, timeout=30)
    r.raise_for_status()
    pages = r.json().get("query", {}).get("pages", {})
    for page in pages.values():
        return page.get("extract", "") or ""
    return ""


def main(target=600, extend=False):
    os.makedirs("data", exist_ok=True)
    docs, seen = [], set()
    out, seeds, per_seed = "data/corpus.jsonl", SEEDS, 60
    if extend:
        with open("data/corpus.jsonl", encoding="utf-8") as f:
            docs = [json.loads(line) for line in f if line.strip()]
        seen = {d["title"] for d in docs}
        out, seeds, per_seed = "data/corpus_v2.jsonl", SEEDS_EXTRA + SEEDS, 25
        print(f"{len(docs)} articles existants conservés ; objectif : {target}")
        if len(docs) >= target:
            print("L'objectif est déjà atteint : augmentez le nombre d'articles.")
            return

    for seed in seeds:
        if len(docs) >= target:
            break
        try:
            titles = search_titles(seed, per_seed)
        except Exception as e:  # réseau instable : on passe à la requête suivante
            print(f"[!] recherche '{seed}' échouée : {e}")
            continue
        for title in titles:
            if title in seen:
                continue
            seen.add(title)
            try:
                text = fetch_text(title)
            except Exception as e:
                print(f"[!] article '{title}' échoué : {e}")
                continue
            if len(text) < 800:  # on ignore les articles trop courts
                continue
            docs.append({
                "id": len(docs),
                "title": title,
                "url": "https://fr.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
                "text": text[:20000],
            })
            if len(docs) % 25 == 0:
                print(f"{len(docs)} articles collectés...")
            time.sleep(0.1)  # politesse envers le serveur
            if len(docs) >= target:
                break

    with open(out, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Terminé : {len(docs)} articles enregistrés dans {out}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ext = "--extend" in sys.argv
    main(int(args[0]) if args else (1000 if ext else 600), ext)
