"""
engine.py - Cœur du moteur de recherche : prétraitement, index inversé, BM25 et TF-IDF (cosinus).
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


def load_corpus(path="data/corpus.jsonl"):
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

    @property
    def vocab_size(self):
        return len(self.index)

    def search(self, query, model="bm25", k=10):
        terms = Counter(tokenize(query))
        scores = defaultdict(float)
        for term, qtf in terms.items():
            postings = self.index.get(term)
            if not postings:
                continue
            df = len(postings)
            if model == "bm25":
                idf = math.log(1 + (self.N - df + 0.5) / (df + 0.5))
                for i, tf in postings.items():
                    norm = self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avgdl)
                    scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
            else:  # TF-IDF avec similarité cosinus
                idf = math.log(self.N / df)
                wq = (1 + math.log(qtf)) * idf
                for i, tf in postings.items():
                    scores[i] += wq * (1 + math.log(tf)) * idf / self.norms[i]
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]
        return ranked  # liste de (id_doc, score)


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
