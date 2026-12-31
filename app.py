"""
app.py - Interface web (Streamlit) du moteur de recherche, avec personnalisation optionnelle.
Lancer en local :  streamlit run app.py
"""
import time

import streamlit as st

from engine import SearchEngine, load_corpus, snippet

st.set_page_config(page_title="Moteur de recherche - Burkina Faso", page_icon="🔎", layout="centered")


@st.cache_resource(show_spinner="Construction de l'index...")
def get_engine():
    return SearchEngine(load_corpus("data/corpus_v2.jsonl"))


engine = get_engine()

if "profile" not in st.session_state:
    st.session_state.profile = []  # identifiants des documents marqués « intéressant »


def add_to_profile(doc_id):
    if doc_id not in st.session_state.profile:
        st.session_state.profile.append(doc_id)


def reset_profile():
    st.session_state.profile = []


st.title(" Moteur de recherche sur le Burkina Faso")
st.caption("Projet de Recherche d'Information - Master SIR, UJKZ. Corpus : articles de Wikipédia en français.")

with st.sidebar:
    st.header("Paramètres")
    model_label = st.selectbox("Modèle de classement", ["BM25", "TF-IDF (cosinus)"])
    model = "bm25" if model_label == "BM25" else "tfidf"
    k = st.slider("Nombre de résultats", 5, 30, 10)

    st.divider()
    st.header("Personnalisation")
    perso = st.checkbox("Activer la personnalisation", value=False)
    alpha = st.slider("Poids de la requête (α)", 0.3, 1.0, 0.7, 0.05, disabled=not perso,
                      help="Score final = α × score de la requête + (1 − α) × similarité avec votre profil")
    expand = st.checkbox("Étendre la requête avec le profil", value=False, disabled=not perso)
    beta = st.slider("Poids des termes ajoutés (β)", 0.1, 1.0, 0.3, 0.05, disabled=not (perso and expand),
                     help="Les termes du profil ajoutés à la requête comptent β fois un terme de la requête")
    st.caption("Cliquez sur « Intéressant » sous un résultat pour construire votre profil.")
    if st.session_state.profile:
        st.write("**Votre profil :**")
        for i in st.session_state.profile:
            st.write("• " + engine.docs[i]["title"])
        st.caption("Termes dominants (racines) : " + ", ".join(
            engine.profile_terms(engine.build_profile(st.session_state.profile), 8)))
    st.button("Réinitialiser le profil", on_click=reset_profile)

    st.divider()
    st.metric("Documents indexés", len(engine.docs))
    st.metric("Termes dans l'index", engine.vocab_size)

query = st.text_input("Votre recherche", placeholder="Ex. : Thomas Sankara révolution, culture du coton...")

if query.strip():
    profile = engine.build_profile(st.session_state.profile) if (perso and st.session_state.profile) else None
    t0 = time.perf_counter()
    if profile:
        results = engine.search_personalized(query, profile, model, k, alpha=alpha, expand=expand, beta=beta)
    else:
        results = engine.search(query, model=model, k=k)
    elapsed = (time.perf_counter() - t0) * 1000
    base_rank = {}
    if profile:  # classement sans personnalisation, pour montrer l'effet du profil
        base_rank = {i: r for r, (i, _) in enumerate(engine.search(query, model, 300), start=1)}

    if perso and not profile:
        st.info("Personnalisation active mais profil vide : marquez des résultats comme intéressants.")
    if not results:
        st.warning("Aucun résultat. Essayez d'autres mots-clés.")
    else:
        label = model_label + (" + profil" if profile else "")
        st.write(f"**{len(results)} résultats** en {elapsed:.1f} ms ({label})")
        for rank, (doc_id, score) in enumerate(results, start=1):
            d = engine.docs[doc_id]
            st.markdown(f"### {rank}. [{d['title']}]({d['url']})")
            caption = f"Score : {score:.3f}"
            if profile:
                caption += f" · rang sans personnalisation : {base_rank.get(doc_id, '>300')}"
            st.caption(caption)
            st.write(snippet(d["text"], query))
            in_profile = doc_id in st.session_state.profile
            st.button("✔ Dans votre profil" if in_profile else "⭐ Intéressant", key=f"fav_{doc_id}",
                      on_click=add_to_profile, args=(doc_id,), disabled=in_profile)
            st.divider()
else:
    st.info("Saisissez une requête pour lancer la recherche.")
