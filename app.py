"""
app.py - Interface web (Streamlit) du moteur de recherche.
Lancer en local :  streamlit run app.py
"""
import time

import streamlit as st

from engine import SearchEngine, load_corpus, snippet

st.set_page_config(page_title="Moteur de recherche - Burkina Faso", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Construction de l'index...")
def get_engine():
    return SearchEngine(load_corpus("data/corpus.jsonl"))


engine = get_engine()

st.title("🔎 Moteur de recherche sur le Burkina Faso")
st.caption("Projet de Recherche d'Information - Master SIR, UJKZ. Corpus : articles de Wikipédia en français.")

with st.sidebar:
    st.header("Paramètres")
    model_label = st.selectbox("Modèle de classement", ["BM25", "TF-IDF (cosinus)"])
    model = "bm25" if model_label == "BM25" else "tfidf"
    k = st.slider("Nombre de résultats", 5, 30, 10)
    st.divider()
    st.metric("Documents indexés", len(engine.docs))
    st.metric("Termes dans l'index", engine.vocab_size)

query = st.text_input("Votre recherche", placeholder="Ex. : Thomas Sankara révolution, culture du coton...")

if query.strip():
    t0 = time.perf_counter()
    results = engine.search(query, model=model, k=k)
    elapsed = (time.perf_counter() - t0) * 1000
    if not results:
        st.warning("Aucun résultat. Essayez d'autres mots-clés.")
    else:
        st.write(f"**{len(results)} résultats** en {elapsed:.1f} ms ({model_label})")
        for rank, (doc_id, score) in enumerate(results, start=1):
            d = engine.docs[doc_id]
            st.markdown(f"### {rank}. [{d['title']}]({d['url']})")
            st.caption(f"Score : {score:.3f}")
            st.write(snippet(d["text"], query))
            st.divider()
else:
    st.info("Saisissez une requête pour lancer la recherche.")
