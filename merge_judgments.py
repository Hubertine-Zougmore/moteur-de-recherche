"""
merge_judgments.py - Complète vos jugements de pertinence avec les nouveaux articles du corpus v2.

  python merge_judgments.py     lit queries.json (vos jugements actuels, conservés tels quels)
                                et écrit queries_v2.json (jugements actuels + nouveaux titres)

Les nouveaux titres viennent du pooling sur le corpus v2 et sont jugés d'après leur titre :
ouvrez quelques articles pour vérifier, puis retirez de queries_v2.json ceux que vous contestez.
"""
import json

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
print(f"queries_v2.json écrit : {n_new} titres ajoutés, {sum(len(q['relevant']) for q in queries)} jugements au total")
