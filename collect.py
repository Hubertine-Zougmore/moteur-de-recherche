"""
collect.py - Collecte d'un corpus d'articles Wikipédia (français) sur le Burkina Faso.

Usage :  python collect.py            (600 articles par défaut)
         python collect.py 800        (nombre d'articles souhaité)

Résultat : data/corpus.jsonl  (un document JSON par ligne : id, title, url, text)
"""
import json
import os
import sys
import time
from urllib.parse import quote

import requests

API = "https://fr.wikipedia.org/w/api.php"
# Wikipédia demande un User-Agent identifiable : mettez votre adresse e-mail.
HEADERS = {"User-Agent": "MoteurRI-UJKZ/1.0 (projet universitaire Master SIR; contact: hubertinezougmore09@gmail.com)"}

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


def main(target=600):
    os.makedirs("data", exist_ok=True)
    seen, docs = set(), []
    for seed in SEEDS:
        if len(docs) >= target:
            break
        try:
            titles = search_titles(seed)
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

    with open("data/corpus.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Terminé : {len(docs)} articles enregistrés dans data/corpus.jsonl")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
