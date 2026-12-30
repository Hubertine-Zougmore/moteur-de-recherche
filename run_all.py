"""
run_all.py - Lance toute l'évaluation sur le corpus v2 avec les jugements complétés, en une seule commande.

  python run_all.py                       (corpus : data/corpus_v2.jsonl)
  python run_all.py data/autre_corpus.jsonl

Étapes : 1) complète vos jugements (queries.json -> queries_v2.json) ; 2) évaluation de base ;
3) évaluation de la personnalisation ; 4) tests statistiques. Tout est aussi enregistré dans
resultats_v2.txt : envoyez-moi ce fichier.

Avant de lancer : fermez results_par_requete.csv et results_perso_par_requete.csv s'ils sont ouverts
dans Excel (sinon Windows refuse l'écriture : PermissionError).
"""
import json
import os
import subprocess
import sys

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "data/corpus_v2.jsonl"

# Nouveaux titres jugés pertinents d'après le pooling sur le corpus v2 (jugés d'après le titre).
AJOUTS = {
    "q2": ["Pionniers de la révolution"],
    "q5": ["Mooré", "Gourmantché (langue)", "Bissa (langue)", "Dagaari dioula"],
    "q6": ["Université virtuelle du Burkina Faso"],
    "q9": ["Liste du patrimoine culturel immatériel de l'humanité au Burkina Faso"],
    "q10": ["Éducation inclusive au Burkina Faso",
            "Ministère de l'Enseignement de Base, de l'Alphabétisation et de la Promotion des Langues Nationales (Burkina Faso)"],
    "q11": ["Paludisme", "Vaccin contre le paludisme", "Halidou Tinto", "Malaria Consortium",
            "Abdoulaye Diabaté (scientifique)",
            "Fonds mondial de lutte contre le sida, la tuberculose et le paludisme",
            "Ministère de la Santé et de l’Hygiène Publique (Burkina Faso)"],
    "q12": ["Edmond Tapsoba", "Jonathan Pitroipa"],
}

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def say(out, text):
    out.write(text + "\n")
    print(text)


def merge(out):
    with open("queries.json", encoding="utf-8") as f:
        queries = json.load(f)
    n_new = 0
    for q in queries:
        deja = {t.strip().casefold() for t in q["relevant"]}
        for t in AJOUTS.get(q["id"], []):
            if t.strip().casefold() not in deja:
                q["relevant"].append(t)
                n_new += 1
    with open("queries_v2.json", "w", encoding="utf-8") as f:
        json.dump(queries, f, ensure_ascii=False, indent=2)
    total = sum(len(q["relevant"]) for q in queries)
    say(out, f"queries_v2.json écrit : {n_new} titres ajoutés, {total} jugements au total")


def run(out, args):
    say(out, "\n$ python " + " ".join(args))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True, encoding="utf-8", env=env)
    say(out, p.stdout.rstrip())
    if p.returncode != 0:
        say(out, "ERREUR :\n" + p.stderr.rstrip())
        if "PermissionError" in p.stderr:
            say(out, ">>> Fermez les fichiers .csv ouverts dans Excel puis relancez.")
        return False
    return True


if __name__ == "__main__":
    for needed in ("queries.json", "evaluate.py", "significance.py", CORPUS):
        if not os.path.exists(needed):
            sys.exit(f"Fichier introuvable : {needed} (lancez la commande depuis le dossier du projet)")
    with open("resultats_v2.txt", "w", encoding="utf-8") as out:
        merge(out)
        common = ["--corpus", CORPUS, "--queries", "queries_v2.json"]
        ok = run(out, ["evaluate.py"] + common)
        ok = ok and run(out, ["evaluate.py", "--perso"] + common)
        ok = ok and run(out, ["significance.py"])
        ok = ok and run(out, ["significance.py", "--perso"])
        say(out, "\nTerminé." if ok else "\nTerminé avec des erreurs (voir ci-dessus).")
    print("\nRésultats enregistrés dans resultats_v2.txt")
