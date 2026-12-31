"""
engine.py - Cœur du moteur de recherche : prétraitement, index inversé, BM25 et TF-IDF (cosinus),
avec une extension de personnalisation par profil utilisateur (retour de pertinence de type Rocchio).
"""
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

from nltk.stem.snowball import FrenchStemmer

STOPWORDS = set("""
a à au aux avec ce ces cet cette ceux celle celles dans de des du elle elles en et eux il ils je la le les
leur leurs lui ma mais me même mes moi mon ne nos notre nous on ou où par pas pour qu que qui sa se ses son
sur ta te tes toi ton tu un une vos votre vous c d j l m n s t y été être est sont était étaient fut sera
ont avait avoir ai as avons avez eu fait plus comme aussi ainsi entre après avant sous lors dont si ni car
donc or sans très tout tous toute toutes bien peut peuvent depuis alors encore ensuite selon vers chez
""".split())

_stemmer = FrenchStemmer()
_TOKEN = re.compile(r"[0-9a-zàâäçéèêëîïôöùûüÿœæ]+")


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


@lru_cache(maxsize=200000)
def _normalize_token(tok):
    return strip_accents(_stemmer.stem(tok))


def tokenize(text):
    """minuscules -> découpage -> suppression des mots vides -> racinisation -> sans accents."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        out.append(_normalize_token(tok))
    return out


def load_corpus(path="data/corpus_v2.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SearchEngine:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.index = defaultdict(dict)  # index inversé : terme -> {id_doc: fréquence}
        self.doc_len = []
        for i, d in enumerate(docs):
            # le titre est compté deux fois : il pèse davantage dans le classement
            tokens = tokenize(d["title"] + " " + d["title"] + " " + d["text"])
            self.doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                self.index[term][i] = tf
        self.avgdl = sum(self.doc_len) / max(self.N, 1)

        # normes des documents pour le cosinus TF-IDF
        sq = [0.0] * self.N
        for term, postings in self.index.items():
            idf = math.log(self.N / len(postings))
            for i, tf in postings.items():
                sq[i] += ((1 + math.log(tf)) * idf) ** 2
        self.norms = [math.sqrt(x) or 1.0 for x in sq]

        # vecteurs TF-IDF normalisés (utilisés pour construire les profils utilisateur)
        self.vectors = [dict() for _ in range(self.N)]
        for term, postings in self.index.items():
            idf = math.log(self.N / len(postings))
            for i, tf in postings.items():
                self.vectors[i][term] = (1 + math.log(tf)) * idf / self.norms[i]

    @property
    def vocab_size(self):
        return len(self.index)

    # ------------------------------------------------------------------ recherche de base
    def _score(self, terms, model, extra=None):
        """
        terms : Counter {terme racinisé: fréquence dans la requête}
        extra : dict {terme: poids} des termes d'expansion (poids 1 = autant que les termes de la requête)
        -> dict {id_doc: score}
        """
        extra = extra or {}
        all_terms = list(terms) + [t for t in extra if t not in terms]
        scores = defaultdict(float)
        for term in all_terms:
            qtf = terms.get(term, 0)
            w_extra = extra.get(term, 0.0)
            postings = self.index.get(term)
            if not postings:
                continue
            df = len(postings)
            if model == "bm25":
                w = (1.0 if qtf else 0.0) + w_extra
                idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
                for i, tf in postings.items():
                    norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                    scores[i] += w * idf * tf * (self.k1 + 1) / (tf + norm)
            else:  # TF-IDF avec similarité cosinus
                idf = math.log(self.N / df)
                wq = ((1 + math.log(qtf)) if qtf else 0.0) * idf + w_extra * idf
                for i, tf in postings.items():
                    scores[i] += wq * (1 + math.log(tf)) * idf / self.norms[i]
        return scores

    def search(self, query, model="bm25", k=10):
        scores = self._score(Counter(tokenize(query)), model)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]  # [(id_doc, score)]

    # ------------------------------------------------------------------ personnalisation
    def build_profile(self, doc_ids):
        """Profil utilisateur = centre (moyenne normalisée) des vecteurs TF-IDF des documents retenus."""
        prof = defaultdict(float)
        for i in doc_ids:
            for t, w in self.vectors[i].items():
                prof[t] += w
        n = math.sqrt(sum(w * w for w in prof.values())) or 1.0
        return {t: w / n for t, w in prof.items()}

    def profile_terms(self, profile, n=8):
        """Les n termes (racines) les plus pondérés du profil."""
        return [t for t, _ in sorted(profile.items(), key=lambda x: x[1], reverse=True)[:n]]

    def search_personalized(self, query, profile, model="bm25", k=10, alpha=0.7,
                            expand=False, n_expand=3, beta=0.3, pool=200):
        """
        1) (option) expansion : les n_expand premiers termes du profil absents de la requête sont ajoutés
           avec le poids beta (beta=1 : autant que les termes de la requête ; beta<1 : moins) ;
        2) classement de base (BM25 ou TF-IDF) sur les `pool` meilleurs documents ;
        3) reclassement : score = alpha * score_base_normalisé + (1 - alpha) * cosinus(profil, document).
        Sans profil, le résultat est identique à la recherche non personnalisée.
        """
        terms = Counter(tokenize(query))
        extra = None
        if profile and expand:
            extra = {t: beta for t in self.profile_terms(profile, n_expand) if t not in terms}
        scores = self._score(terms, model, extra)
        base = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:pool]
        if not profile or not base:
            return base[:k]
        top = base[0][1] or 1.0
        cos = {i: sum(w * profile.get(t, 0.0) for t, w in self.vectors[i].items()) for i, _ in base}
        cmax = max(cos.values()) or 1.0
        fused = [(i, alpha * s / top + (1 - alpha) * cos[i] / cmax) for i, s in base]
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused[:k]


def snippet(text, query, width=300):
    """Extrait du texte autour du premier mot de la requête trouvé."""
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 3 and w not in STOPWORDS]
    low, pos = text.lower(), -1
    for w in words:
        p = low.find(w[: max(4, len(w) - 2)])
        if p != -1 and (pos == -1 or p < pos):
            pos = p
    start = max(0, pos - 60) if pos != -1 else 0
    piece = text[start:start + width].replace("\n", " ")
    return ("…" if start > 0 else "") + piece + "…"
