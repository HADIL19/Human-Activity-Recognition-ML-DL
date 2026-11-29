"""
app.py : interface Streamlit (affichage uniquement).
Lancer avec :  streamlit run app.py
"""

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="DataPrep ML Lab",
    page_icon=":material/database:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==========================================
# CHARGEMENT ROBUSTE DE fonctions.py
# (chargé depuis le dossier de app.py : pas de cache périmé, pas de conflit de nom)
# ==========================================

def charger_fonctions():
    chemin = Path(__file__).resolve().parent / "fonctions.py"

    if not chemin.exists():
        st.error(f"Le fichier `fonctions.py` est introuvable. Placez-le dans : `{chemin.parent}`")
        st.stop()

    spec = importlib.util.spec_from_file_location("fonctions_locales", chemin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    requises = [
        "charger_csv", "statistiques", "informations_colonnes", "trouver_doublons",
        "supprimer_colonnes", "supprimer_lignes", "supprimer_doublons",
        "remplacer_cellule", "normaliser", "encoder", "encoder_label", "correspondance_labels",
        "encoder_ordinal", "remplacer_manquantes",
        "reperer_symboles", "marquer_manquantes",
        "vectoriser", "diviser_donnees",
        "knn_balayage", "naive_bayes", "c45", "cart", "mlp", "figure_perte_mlp", "regression",
        "figure_correlation", "figure_nuages", "figure_droite_simple", "figure_multiple",
    ]
    manquantes = [n for n in requises if not hasattr(module, n)]
    if manquantes:
        st.error(
            f"Le fichier `{chemin}` ne contient pas les fonctions : {', '.join(manquantes)}. "
            "Remplacez-le par la dernière version de `fonctions.py`."
        )
        st.stop()

    return module


f = charger_fonctions()


# ==========================================
# STYLE
# ==========================================

st.markdown(
    """
    <style>
    :root {
        --marine: #0f2a47;
        --marine-clair: #1d4a7a;
        --accent: #2563eb;
        --accent-fonce: #1d4ed8;
        --bordure: rgba(100, 116, 139, 0.28);
    }

    .block-container { padding-top: 1.6rem; max-width: 1400px; }
    #MainMenu, footer { visibility: hidden; }

    /* ---- Bandeau ---- */
    .hero {
        background: linear-gradient(120deg, var(--marine) 0%, var(--marine-clair) 100%);
        padding: 1.6rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.4rem;
        border-bottom: 3px solid var(--accent);
        box-shadow: 0 6px 20px rgba(15, 42, 71, 0.22);
    }
    .hero h1 {
        margin: 0; padding: 0; line-height: 1.25; font-size: 1.7rem; font-weight: 650;
        color: #ffffff; letter-spacing: .2px;
    }
    .hero p { margin: .35rem 0 0 0; font-size: .98rem; color: #cbd8e8; }

    /* ---- Cartes de chiffres ---- */
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.09);
        border: 1px solid var(--bordure);
        border-top: 3px solid var(--accent);
        padding: 14px 18px;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: .78rem; text-transform: uppercase;
        letter-spacing: .6px; opacity: .75;
    }
    div[data-testid="stMetricValue"] { font-weight: 700; }

    /* ---- Onglets ---- */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--bordure); }
    .stTabs [data-baseweb="tab"] { padding: 10px 20px; font-weight: 600; }
    .stTabs [role="tab"][aria-selected="true"],
    .stTabs [role="tab"][aria-selected="true"] *,
    .stTabs [role="tab"][aria-selected="true"] p { color: #3b82f6 !important; }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-highlight"] div,
    div[data-baseweb="tab-highlight"] {
        background: #3b82f6 !important; background-color: #3b82f6 !important;
    }

    /* ---- Titres de section ---- */
    .section-titre {
        font-size: 1.05rem; font-weight: 650; margin: .2rem 0 .7rem 0;
        padding: 0 0 .35rem 0; border-bottom: 2px solid var(--accent);
        text-transform: uppercase; letter-spacing: .7px;
    }

    /* ---- Boutons ---- */
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px; font-weight: 600;
    }
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background: var(--accent) !important;
        border: 1px solid var(--accent-fonce) !important;
        color: #ffffff !important;
    }
    button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        background: var(--accent-fonce) !important;
        box-shadow: 0 3px 10px rgba(37, 99, 235, 0.35);
    }

    /* ---- Blocs dépliables, conteneurs, tableaux ---- */
    div[data-testid="stExpander"] {
        border: 1px solid var(--bordure) !important;
        border-radius: 10px !important;
    }
    div[data-testid="stExpander"] summary { font-weight: 600; }
    div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 10px; }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--bordure); border-radius: 8px; overflow: hidden;
    }
    span[data-baseweb="tag"] { background-color: var(--marine-clair) !important; color: #ffffff !important; }

    /* Pas de menu latéral : tout est dans la même page */
    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"] { display: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def titre_section(texte):
    st.markdown(f'<div class="section-titre">{texte}</div>', unsafe_allow_html=True)


st.markdown(
    """
    <div class="hero">
        <h1>DataPrep ML Lab</h1>
        <p>Importez un CSV, explorez vos données et appliquez vos traitements de prétraitement en quelques clics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# GESTION DE L'ETAT (dataset + historique)
# ==========================================

def appliquer(nouveau_df, message, nouveau_nettoye=None):
    """Enregistre le nouveau dataset, garde l'ancien état pour 'Annuler', puis recharge la page."""
    ss = st.session_state
    ss.historique.append((ss.df, ss.df_nettoye))
    ss.df = nouveau_df
    if nouveau_nettoye is not None:
        ss.df_nettoye = nouveau_nettoye
    ss.pop("split", None)
    ss.message = message
    st.rerun()


def executer(operation, message, nettoyage=None):
    """
    Exécute une opération de f.* et affiche l'erreur proprement si elle échoue.
    nettoyage : à fournir pour une opération de NETTOYAGE. Elle est alors aussi appliquée
    à la version « nettoyée sans transformation » : nettoyage(base, nouveau_df) -> nouvelle base.
    """
    try:
        nouveau_df = operation()
        nouveau_nettoye = None
        if nettoyage is not None:
            nouveau_nettoye = nettoyage(st.session_state.df_nettoye, nouveau_df)
    except Exception as e:
        st.error(str(e))
        return
    appliquer(nouveau_df, message, nouveau_nettoye)


# ---------- Le même nettoyage, appliqué aux données non transformées ----------

def nettoyer_colonnes(base, colonnes):
    # Les colonnes créées par une transformation n'existent pas dans la base
    presentes = [c for c in colonnes if c in base.columns]
    return f.supprimer_colonnes(base, presentes) if presentes else base


def nettoyer_lignes(base, nouveau_df):
    # On garde exactement les mêmes lignes que dans le dataset actuel
    return base.loc[base.index.isin(nouveau_df.index)]


def nettoyer_cellule(base, colonne, numero_ligne):
    if colonne not in base.columns:
        return base
    return f.remplacer_cellule(base, colonne, numero_ligne)


def nettoyer_symboles(base, symboles, colonnes):
    presentes = [c for c in colonnes if c in base.columns]
    if not presentes or not f.reperer_symboles(base[presentes], symboles).to_numpy().any():
        return base
    return f.marquer_manquantes(base, symboles, presentes)


def nettoyer_manquantes(base):
    return f.remplacer_manquantes(base) if base.isnull().any().any() else base


def annuler():
    if st.session_state.historique:
        st.session_state.df, st.session_state.df_nettoye = st.session_state.historique.pop()
        st.session_state.pop("split", None)
        st.session_state.message = "Dernière opération annulée."
        st.rerun()


def reinitialiser():
    """Retour complet au fichier importé (nettoyage compris)."""
    st.session_state.df = st.session_state.df_original.copy()
    st.session_state.df_nettoye = st.session_state.df_original.copy()
    st.session_state.pop("split", None)
    st.session_state.historique = []
    st.session_state.message = "Dataset réinitialisé."
    st.rerun()


# ==========================================
# 1. IMPORTATION
# ==========================================

with st.container(border=True):
    titre_section("Importer un fichier")
    fichier = st.file_uploader("Choisir un fichier CSV", type=["csv"], label_visibility="collapsed")

if fichier is None:
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### :material/upload_file: Importer")
            st.write("Chargez votre fichier CSV depuis le menu de gauche.")
    with c2:
        with st.container(border=True):
            st.markdown("#### :material/analytics: Explorer")
            st.write("Statistiques, valeurs manquantes et doublons en un coup d'œil.")
    with c3:
        with st.container(border=True):
            st.markdown("#### :material/tune: Transformer")
            st.write("Nettoyez, normalisez, encodez, vectorisez puis exportez.")
    st.stop()

# Nouveau fichier : on (ré)initialise tout l'état
identifiant = (fichier.name, fichier.size)
if st.session_state.get("identifiant_fichier") != identifiant:
    try:
        df_charge = f.charger_csv(fichier)
    except Exception as e:
        st.error(f"Erreur lors de la lecture du fichier : {e}")
        st.stop()

    st.session_state.df_original = df_charge
    st.session_state.df = df_charge.copy()
    st.session_state.df_nettoye = df_charge.copy()
    st.session_state.historique = []
    st.session_state.pop("split", None)
    st.session_state.identifiant_fichier = identifiant
    st.session_state.message = "Fichier importé avec succès !"

df = st.session_state.df

if df.empty or len(df.columns) == 0:
    st.warning("Le fichier CSV ne contient aucune donnée exploitable.")
    st.stop()

# Message de la dernière opération (survit au rerun)
if st.session_state.get("message"):
    st.toast(st.session_state.pop("message"), icon=":material/check_circle:")

# Barre du haut : résumé du fichier + annuler / réinitialiser
barre1, barre2, barre3 = st.columns([4, 1, 1], vertical_alignment="center")

barre1.success(
    f"**{fichier.name}** · {df.shape[0]} lignes × {df.shape[1]} colonnes · "
    f"{len(st.session_state.historique)} opération(s) effectuée(s)"
)

if barre2.button(
    ":material/undo: Annuler",
    disabled=not st.session_state.historique,
    width="stretch",
):
    annuler()

if barre3.button(":material/restart_alt: Réinitialiser", width="stretch"):
    reinitialiser()


# ==========================================
# ALGORITHMES : fonctions d'affichage de l'onglet « Algorithmes »
# ==========================================

ALGOS = [
    ("knn", "k-NN"),
    ("nb", "Naive Bayes"),
    ("c45", "Arbre C4.5"),
    ("cart", "Arbre CART"),
    ("mlp", "Réseau de neurones"),
    ("reg", "Régression linéaire"),
]


# ==========================================
# OUTILS D'AFFICHAGE
# ==========================================

def _montrer(fig):
    st.pyplot(fig)
    plt.close(fig)


def _resultats(algo, reference):
    """Résultats mémorisés, seulement s'ils correspondent à l'algo ET aux données actuelles."""
    res = st.session_state.get("resultats")
    if res and res["algo"] == algo and res["ref"] is reference:
        return res
    return None


def _numeros(df, y):
    """N° de ligne (à partir de 1) des échantillons dans le dataset actuel."""
    if df.index.is_unique:
        pos = df.index.get_indexer(y.index)
        if (pos >= 0).all():
            return pos + 1
    return None


def _evaluation(df, y_reel, y_pred, classes, titre=None):
    """Évaluation complète : mesures, matrice de confusion, rapport, classes réelles vs prédites."""
    ev = f.evaluer(y_reel, y_pred, classes)

    if titre:
        st.markdown(f"**{titre}**")
    c = st.columns(len(ev["mesures"]))
    for col, (nom, val) in zip(c, ev["mesures"].items()):
        col.metric(nom, f"{val:.4g}" if nom in ("MSE",) else f"{val:.4f}")
    st.caption(f"Précision / rappel / F1 : moyenne {ev['moyenne']}.")

    g, d = st.columns([1, 1], gap="large")
    with g:
        _montrer(f.figure_matrice_confusion(ev["matrice"], ev["classes"], "Matrice de confusion"))
    with d:
        st.markdown("**Rapport par classe**")
        st.dataframe(ev["rapport"], width="stretch")

    st.markdown("**Classes réelles et prédites (jeu de test)**")
    t = f.tableau_reel_predit(y_reel, y_pred, _numeros(df, y_reel))
    nb_err = int((t["Résultat"] == "✘").sum())
    st.caption(f"{len(t) - nb_err} bonnes prédictions, {nb_err} erreur(s) (lignes en rouge).")
    st.dataframe(
        t.style.apply(
            lambda r: ["background-color: rgba(239,68,68,.25)"] * len(r) if r["Résultat"] == "✘" else [""] * len(r),
            axis=1,
        ),
        width="stretch", height=300,
    )


# ==========================================
# PAGES PAR ALGORITHME
# ==========================================

def _page_knn(df, split, titre_section):
    xa, xt, ya, yt = split["xa"], split["xt"], split["ya"], split["yt"]
    classes = sorted(ya.unique())
    n_max = len(xa)

    titre_section("2. k-NN : courbe du coude et choix de k")
    c_k, c_d = st.columns(2)
    k_max = c_k.number_input(
        "k maximum à tester (k de 1 à …)", min_value=2, max_value=min(100, n_max),
        value=min(20, n_max), step=1,
        help="Le k optimal peut dépasser 10 : augmentez cette valeur pour tester plus de k.",
    )
    distance = c_d.selectbox(
        "Distance", ["Euclidienne", "Manhattan"],
        help="Le choix de la distance peut changer la forme de la courbe.",
    )
    metrique = "euclidean" if distance == "Euclidienne" else "manhattan"

    with st.expander("Comment lire la courbe de précision en fonction de k ?"):
        st.markdown(
            "- **Petit k** : la précision peut être élevée si les classes sont bien séparées, mais le modèle est "
            "sensible au bruit et aux valeurs aberrantes (risque de surapprentissage).\n"
            "- **k intermédiaire** : la précision atteint souvent son maximum : bon équilibre entre voisins proches "
            "et réduction de l'impact du bruit.\n"
            "- **Grand k** : la précision tend à baisser, le modèle devient trop général et ignore les "
            "caractéristiques locales.\n\n"
            "**Facteurs qui influencent la courbe** : taille et qualité des données, distance utilisée "
            "(euclidienne, Manhattan…), méthode de départage en cas d'égalité entre voisins."
        )

    if st.button("Tracer la courbe du coude et trouver le k optimal", type="primary"):
        try:
            f.verifier_donnees(xa, xt)
            tableau, meilleur_k = f.knn_balayage(xa, ya, xt, yt, classes, int(k_max), metrique)
        except Exception as e:
            st.error(str(e))
            return
        st.session_state.resultats = {"algo": "knn", "ref": split, "tableau": tableau,
                                      "meilleur_k": meilleur_k, "metrique": metrique}
        st.session_state.k_choisi = meilleur_k

    res = _resultats("knn", split)
    if res is None:
        return
    tableau, meilleur_k = res["tableau"], res["meilleur_k"]
    k_teste_max = int(tableau["k"].max())

    ligne = tableau.loc[tableau["k"] == meilleur_k].iloc[0]
    st.success(f"**k optimal (meilleur cas) = {meilleur_k}** (parmi k = 1 à {k_teste_max}) · "
               f"précision = {ligne['Precision']:.4f}")
    if meilleur_k == k_teste_max and k_teste_max < n_max:
        st.warning("Le k optimal est au bord de la plage testée : augmentez « k maximum » pour voir si un k plus grand fait mieux.")

    # Choix libre de k : même au-delà de la plage testée
    k_choisi = st.number_input(
        "Choisir k soi-même (par défaut : le k optimal)",
        min_value=1, max_value=n_max, step=1, key="k_choisi",
        help=f"Tout k de 1 à {n_max} (taille de l'apprentissage) est possible, même au-delà de k = {k_teste_max}.",
    )
    k_choisi = int(k_choisi)

    _montrer(f.figure_courbes_knn(tableau, meilleur_k, k_choisi))
    if k_choisi > k_teste_max:
        st.info(f"k = {k_choisi} est au-delà de la plage tracée (1 à {k_teste_max}) : il est quand même évalué ci-dessous.")

    with st.expander("Résultats pour chaque k"):
        st.dataframe(tableau.round(4), width="stretch", hide_index=True)

    titre_section(f"3. Évaluation avec k = {k_choisi}")
    pred = f.knn_predire(xa, ya, xt, k_choisi, res["metrique"])
    _evaluation(df, yt, pred, classes)

    titre_section("4. Visualisation")
    try:
        _montrer(f.figure_visualisation_knn(xa, xt, yt, pred, k_choisi))
        st.caption("Projection 2D (ACP) du jeu de test : couleur = classe prédite, croix rouge = erreur.")
    except Exception as e:
        st.caption(f"Visualisation indisponible : {e}")


def _page_nb(df, split, titre_section):
    xa, xt, ya, yt = split["xa"], split["xt"], split["ya"], split["yt"]
    classes = sorted(ya.unique())

    titre_section("2. Naive Bayes")
    choix = st.selectbox("Variante", ["GaussianNB", "MultinomialNB", "Les deux (comparaison)"])
    st.caption(
        "Aucune transformation automatique : préparez les données dans l'onglet Prétraitement. "
        "MultinomialNB exige des valeurs positives ou nulles (idéalement des comptes ou des fréquences)."
    )

    if st.button("Lancer Naive Bayes", type="primary"):
        variantes = ["GaussianNB", "MultinomialNB"] if choix.startswith("Les deux") else [choix]
        try:
            f.verifier_donnees(xa, xt)
            preds = {v: f.naive_bayes(xa, ya, xt, v) for v in variantes}
        except Exception as e:
            st.error(str(e))
            return
        st.session_state.resultats = {"algo": "nb", "ref": split, "preds": preds}

    res = _resultats("nb", split)
    if res is None:
        return
    preds = res["preds"]

    titre_section("3. Évaluation")
    if len(preds) == 2:
        comp = pd.DataFrame({v: f.evaluer(yt, p, classes)["mesures"] for v, p in preds.items()}).round(4)
        st.markdown("**Tableau comparatif**")
        st.dataframe(comp, width="stretch")
        st.bar_chart(comp)
    onglets = st.tabs(list(preds))
    for onglet, (v, p) in zip(onglets, preds.items()):
        with onglet:
            _evaluation(df, yt, p, classes)


def _page_c45(df, split, titre_section):
    xa, xt, ya, yt = split["xa"], split["xt"], split["ya"], split["yt"]
    classes = sorted(ya.unique())

    titre_section("2. Arbre de décision C4.5 (Gain Ratio)")
    prof = st.slider("Profondeur maximale", 1, 15, 10, key="prof_c45")
    st.caption("Implémentation du TP3 (écrite à la main) : peut prendre quelques secondes sur un gros dataset.")

    if st.button("Lancer C4.5", type="primary"):
        try:
            f.verifier_donnees(xa, xt, exiger_numerique=False)
            with st.spinner("Construction de l'arbre C4.5…"):
                arbre, pred = f.c45(xa, ya, xt, max_profondeur=prof)
        except Exception as e:
            st.error(str(e))
            return
        st.session_state.resultats = {"algo": "c45", "ref": split, "arbre": arbre, "pred": pred}

    res = _resultats("c45", split)
    if res is None:
        return

    titre_section("3. Arbre obtenu")
    with st.expander("Arbre en texte", expanded=False):
        st.code("\n".join(f.arbre_C45_texte(res["arbre"])), language="text")
    _montrer(f.figure_arbre_C45(res["arbre"]))

    titre_section("4. Évaluation")
    _evaluation(df, yt, res["pred"], classes)


def _page_cart(df, split, titre_section):
    xa, xt, ya, yt = split["xa"], split["xt"], split["ya"], split["yt"]
    classes = sorted(ya.unique())

    titre_section("2. Arbre de décision CART (Gini)")
    prof = st.slider("Profondeur maximale", 1, 15, 10, key="prof_cart")
    st.caption("Paramètres du TP3 : min_samples_leaf = 2, ccp_alpha = 0.001, random_state = 42.")

    if st.button("Lancer CART", type="primary"):
        try:
            f.verifier_donnees(xa, xt, exiger_numerique=False)
            _, pred, fig = f.cart(xa, ya, xt, max_profondeur=prof)
        except Exception as e:
            st.error(str(e))
            return
        st.session_state.resultats = {"algo": "cart", "ref": split, "pred": pred, "fig": fig}

    res = _resultats("cart", split)
    if res is None:
        return

    titre_section("3. Arbre obtenu")
    st.pyplot(res["fig"])          # figure gardée en mémoire : on ne la ferme pas ici

    titre_section("4. Évaluation")
    _evaluation(df, yt, res["pred"], classes)


def _page_mlp(df, split, titre_section):
    xa, xt, ya, yt = split["xa"], split["xt"], split["ya"], split["yt"]
    classes = sorted(ya.unique())

    titre_section("2. Réseau de neurones (MLP)")
    c1, c2, c3 = st.columns(3)
    nb_couches = c1.number_input("Nombre de couches cachées", min_value=1, max_value=4, value=2, step=1, key="mlp_nb_couches")
    activation = c2.selectbox("Fonction d'activation", ["relu", "tanh", "logistic"], key="mlp_activation")
    max_iter = c3.number_input("Itérations maximum", min_value=100, max_value=5000, value=1000, step=100, key="mlp_iter")

    defauts = [16, 8, 8, 8]
    colonnes_n = st.columns(int(nb_couches))
    couches = [
        int(col.number_input(f"Neurones couche {i + 1}", min_value=1, max_value=256, value=defauts[i], step=1, key=f"mlp_n_{i}"))
        for i, col in enumerate(colonnes_n)
    ]
    normaliser = st.checkbox("Normaliser les caractéristiques (StandardScaler)", value=True, key="mlp_norm")
    st.caption(
        "Paramètres du TP5 par défaut : couches (16, 8), activation ReLU, 1000 itérations, random_state = 42. "
        "La normalisation est ajustée sur l'apprentissage seulement, puis appliquée au test."
    )

    if st.button("Lancer le réseau de neurones", type="primary"):
        try:
            f.verifier_donnees(xa, xt)
            with st.spinner("Entraînement du réseau de neurones…"):
                modele, pred, probas = f.mlp(xa, ya, xt, couches, activation, int(max_iter), normaliser)
        except Exception as e:
            st.error(str(e))
            return
        st.session_state.resultats = {"algo": "mlp", "ref": split, "pred": pred, "probas": probas,
                                      "fig": f.figure_perte_mlp(modele), "n_iter": modele.n_iter_,
                                      "max_iter": int(max_iter)}

    res = _resultats("mlp", split)
    if res is None:
        return

    if res["n_iter"] >= res["max_iter"]:
        st.warning("Le réseau n'a pas convergé avant le maximum d'itérations : augmentez-le ou normalisez les données.")
    else:
        st.success(f"Convergence atteinte en {res['n_iter']} itérations.")

    titre_section("3. Apprentissage")
    st.pyplot(res["fig"])          # figure gardée en mémoire : on ne la ferme pas ici

    titre_section("4. Évaluation")
    _evaluation(df, yt, res["pred"], classes)

    with st.expander("Probabilités prédites (jeu de test)"):
        probas = res["probas"].round(4)
        n = _numeros(df, yt)
        if n is not None:
            probas.insert(0, "N° ligne", n)
        st.dataframe(probas, width="stretch", height=300)


def _page_reg(df, titre_section):
    titre_section("2. Choisir y et les variables X")
    numeriques = f.colonnes_numeriques(df)
    if len(numeriques) < 2:
        st.error("Il faut au moins deux colonnes numériques (une pour y, une pour X). Encodez si nécessaire.")
        return

    cible_division = st.session_state.get("variable_cible")
    defaut_y = numeriques.index(cible_division) if cible_division in numeriques else len(numeriques) - 1
    cible = st.selectbox("Variable y (à prédire)", numeriques, index=defaut_y, key="reg_y")

    candidates = [c for c in numeriques if c != cible]
    variables = st.multiselect(
        "Variables explicatives X (matrice, nuages de points et régression multiple)",
        candidates, default=candidates, key=f"reg_vars_{cible}",
    )
    if not variables:
        st.warning("Choisissez au moins une variable X.")
        return

    # Par défaut : la variable la plus corrélée à y
    defaut_x = 0
    try:
        meilleure = f.meilleure_variable_simple(df[variables + [cible]], cible)
        defaut_x = variables.index(meilleure)
    except Exception:
        pass
    variable = st.selectbox("Variable x pour la régression simple", variables, index=defaut_x,
                            key=f"reg_x_{cible}",
                            help="Par défaut : la variable la plus corrélée à y.")
    st.caption(
        "N'utilisez pas d'identifiant ni de colonne dérivée de y dans X. "
        "La régression fait sa propre division 80 % / 20 % (aléatoire, graine 42)."
    )

    if st.button("Lancer la régression", type="primary"):
        try:
            resultat = f.regression(df, cible, variable, variables)
        except Exception as e:
            st.error(str(e))
            return
        st.session_state.resultats = {"algo": "reg", "ref": df, "res": resultat}

    res = _resultats("reg", df)
    if res is None:
        return
    r = res["res"]
    # La sélection a changé : il faut relancer
    if (r["cible"], r["variables"], r["variable"]) != (cible, list(variables), variable):
        st.info("La sélection a changé : cliquez sur « Lancer la régression ».")
        return

    titre_section("3. Matrice de corrélation")
    fig, corr = f.figure_correlation(df, variables, cible)
    st.dataframe(corr.round(2), width="stretch")
    _montrer(fig)

    titre_section(f"4. Nuages de points : variables X vs {cible}")
    if len(variables) > 30:
        st.warning("Plus de 30 variables : seuls les 30 premiers nuages de points sont affichés.")
    _montrer(f.figure_nuages(df, variables[:30], cible))

    titre_section(f"5. Régression linéaire simple : {variable} → {cible}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Moyenne de x", f"{r['moyenne_X']:.4g}")
    c2.metric("Moyenne de y", f"{r['moyenne_Y']:.4g}")
    c3.metric("Pente a", f"{r['a']:.4g}")
    c4.metric("Ordonnée à l'origine b", f"{r['b']:.4g}")
    st.markdown(f"**Équation :** `{r['equation_simple']}`")
    _montrer(f.figure_droite_simple(r))

    titre_section("6. Régression linéaire multiple")
    st.metric("Constante b0", f"{r['b0']:.4g}")
    st.markdown("**Coefficients et influence de chaque variable**")
    st.dataframe(r["influence"], width="stretch", hide_index=True)
    st.markdown("**Équation :**")
    st.code(r["equation_multiple"], language="text", wrap_lines=True)
    _montrer(f.figure_multiple(r))

    titre_section("7. Valeurs réelles et prédites (jeu de test)")
    tab = pd.DataFrame({
        "Valeur réelle": r["yt"],
        "Prédite (simple)": r["pred_simple"],
        "Prédite (multiple)": r["pred_multiple"],
    }).round(2)
    num = _numeros(df, r["yt"])
    if num is not None:
        tab.index = num
    tab.index.name = "N° ligne"
    st.dataframe(tab, width="stretch", height=300)

    titre_section("8. Évaluation")
    st.caption(
        f"Seuil = médiane de y d'apprentissage ({r['seuil']:.2f}) : classe 1 si valeur > seuil. "
        "Accuracy, Precision, Recall et F1 portent sur ces classes ; MSE et R² sur les valeurs continues."
    )
    comp = pd.DataFrame({nom: ev["mesures"] for nom, ev in r["evals"].items()})
    st.dataframe(comp.round(4), width="stretch")
    onglets = st.tabs(list(r["evals"]))
    for onglet, (nom, ev) in zip(onglets, r["evals"].items()):
        with onglet:
            _evaluation(df, ev["y_classe"], ev["pred_classe"], [0, 1])


# ==========================================
# POINT D'ENTRÉE
# ==========================================

def _reinitialiser_transformations():
    """Annule les transformations et la division ; le nettoyage est conservé."""
    ss = st.session_state
    ss.historique.append((ss.df, ss.df_nettoye))      # « Annuler » reste possible
    ss.df = ss.df_nettoye.copy()
    for cle in list(ss.keys()):
        if cle in ("split", "resultats", "algo", "k_choisi", "variable_cible",
                   "cols_norm", "cols_disc", "cols_enc", "cols_ord", "cols_label",
                   "cols_vect") or str(cle).startswith(("ordre_", "reg_", "mlp_")):
            del ss[cle]
    ss.message = "Transformations et division réinitialisées. Le nettoyage est conservé."
    st.rerun()


def afficher(df, titre_section):
    ss = st.session_state

    st.info(
        "Choisissez un algorithme. Les algorithmes de classification utilisent la division "
        "apprentissage / test de l'onglet « Division des données » ; la régression fait sa propre division."
    )

    titre_section("1. Choisir l'algorithme")
    cols = st.columns(len(ALGOS))
    for col, (cle, nom) in zip(cols, ALGOS):
        if col.button(nom, key=f"algo_{cle}", type="primary" if ss.get("algo") == cle else "secondary",
                      width="stretch"):
            ss.algo = cle
            ss.pop("resultats", None)
            ss.pop("k_choisi", None)
            st.rerun()

    algo = ss.get("algo")
    if algo is None:
        st.caption("Aucun algorithme sélectionné.")
    elif algo == "reg":
        _page_reg(df, titre_section)
    else:
        split = ss.get("split")
        if not split:
            st.warning("Faites d'abord la division apprentissage / test dans l'onglet « Division des données ».")
        else:
            {"knn": _page_knn, "nb": _page_nb, "c45": _page_c45, "cart": _page_cart, "mlp": _page_mlp}[algo](df, split, titre_section)

    st.write("")
    st.divider()
    titre_section("Essayer un autre prétraitement")
    st.caption(
        "Annule les transformations, la division et les résultats. Le nettoyage est conservé "
        "(valeurs manquantes, cellules remplacées, colonnes, lignes et doublons supprimés). "
        "Pour revenir au fichier importé, utilisez « Réinitialiser » en haut de la page."
    )
    if st.button("Reset transformations et division", icon=":material/restart_alt:", key="reset_dataset_algos"):
        _reinitialiser_transformations()


# ==========================================
# 2. ONGLETS
# ==========================================

tab1, tab2, tab_split, tab_algos, tab3 = st.tabs([
    ":material/table_view: Exploration",
    ":material/build: Prétraitement",
    ":material/call_split: Division des données",
    ":material/psychology: Algorithmes",
    ":material/download: Exportation",
])


# ==========================================
# ONGLET 1 : EXPLORATION
# ==========================================

with tab1:

    stats = f.statistiques(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes", f"{stats['Nombre de lignes']:,}".replace(",", " "))
    c2.metric("Colonnes", stats["Nombre de colonnes"])
    c3.metric("Valeurs manquantes", stats["Nombre total de valeurs manquantes"])
    c4.metric("Doublons", stats["Nombre de doublons"])

    st.write("")
    titre_section("Aperçu complet du dataset")
    st.dataframe(f.avec_numeros(df), width="stretch", height=400)

    st.write("")
    left, right = st.columns([3, 2], gap="large")

    with left:
        titre_section("Informations sur les colonnes")
        st.dataframe(f.informations_colonnes(df), width="stretch", hide_index=True)

    with right:
        titre_section("Valeurs manquantes par colonne")
        manquants = df.isnull().sum()
        if manquants.sum() == 0:
            st.success("Aucune valeur manquante.")
        else:
            st.bar_chart(manquants, color="#2563eb")

    st.write("")
    titre_section("Détection des doublons")

    doublons, numeros = f.trouver_doublons(df)

    if numeros:
        st.warning(f"{len(numeros)} ligne(s) appartiennent à des groupes de doublons.")
        st.write("**Numéros des lignes concernées :**", numeros)
        st.dataframe(doublons, width="stretch", hide_index=True)
    else:
        st.success("Aucun doublon détecté.")

    st.write("")
    titre_section("Statistiques descriptives")
    st.dataframe(df.describe(include="all").T, width="stretch")


# ==========================================
# ONGLET 2 : PRETRAITEMENT
# ==========================================

with tab2:

    st.info(
        "Chaque opération s'applique au dataset actuel. "
        "Utilisez **Annuler** (en haut de la page) pour revenir en arrière."
    )

    colonnes = df.columns.tolist()

    col_gauche, col_droite = st.columns(2, gap="large")

    # ---------- COLONNE GAUCHE : nettoyage ----------
    with col_gauche:
        titre_section("Nettoyage")

        # A. Supprimer des colonnes
        with st.expander(":material/view_column: Supprimer une ou plusieurs colonnes"):
            cols_sup = st.multiselect("Colonnes à supprimer", colonnes, key="cols_sup")

            if st.button("Supprimer les colonnes", type="primary"):
                executer(
                    lambda: f.supprimer_colonnes(df, cols_sup),
                    f"Colonne(s) supprimée(s) : {', '.join(cols_sup)}",
                    nettoyage=lambda base, _: nettoyer_colonnes(base, cols_sup),
                )

        # B. Supprimer des lignes
        with st.expander(":material/table_rows: Supprimer une ou plusieurs lignes"):
            nums_sup = st.multiselect(
                "Numéros des lignes à supprimer (à partir de 1)",
                list(range(1, len(df) + 1)),
                key="nums_sup",
            )

            if st.button("Supprimer les lignes", type="primary"):
                executer(
                    lambda: f.supprimer_lignes(df, nums_sup),
                    f"{len(nums_sup)} ligne(s) supprimée(s).",
                    nettoyage=nettoyer_lignes,
                )

        # C. Supprimer les doublons
        with st.expander(":material/content_copy: Supprimer les doublons"):
            nb_doublons = int(df.duplicated().sum())
            st.write(f"Lignes en double (hors première occurrence) : **{nb_doublons}**")

            if st.button("Supprimer les doublons", type="primary", disabled=nb_doublons == 0):
                executer(
                    lambda: f.supprimer_doublons(df),
                    f"{nb_doublons} doublon(s) supprimé(s).",
                    nettoyage=nettoyer_lignes,
                )

        # D. Remplacer une cellule
        with st.expander(":material/edit: Remplacer une cellule (moyenne / mode)"):
            colonne_remp = st.selectbox("Colonne", colonnes, key="colonne_remp")
            numero_remp = st.number_input(
                "Numéro de la ligne", min_value=1, max_value=len(df), step=1, key="numero_remp"
            )

            methode = f.methode_pour_colonne(df, colonne_remp)
            if methode == "Moyenne":
                st.info("Colonne numérique : remplacement par la **moyenne** de la colonne.")
            else:
                st.info("Colonne catégorielle / textuelle : remplacement par le **mode** de la colonne.")

            valeur_actuelle = df.iloc[int(numero_remp) - 1][colonne_remp]
            st.caption(f"Valeur actuelle de la cellule : `{valeur_actuelle}`")

            if st.button("Remplacer la valeur", type="primary"):
                executer(
                    lambda: f.remplacer_cellule(df, colonne_remp, int(numero_remp), methode),
                    f"Cellule ({colonne_remp}, ligne {int(numero_remp)}) remplacée.",
                    nettoyage=lambda base, _: nettoyer_cellule(base, colonne_remp, int(numero_remp)),
                )

        # D bis. Symboles qui signifient « valeur manquante »
        with st.expander(":material/help: Déclarer les symboles de valeurs manquantes (?, -1...)"):
            st.caption(
                "À faire avant le remplacement automatique. Séparez les symboles par un point-virgule. "
                "Vérifiez leur sens : 0 ou -1 peuvent être de vraies valeurs."
            )
            texte_symboles = st.text_input("Symboles", value="?", key="symboles")
            symboles = [s.strip() for s in texte_symboles.split(";") if s.strip()]
            cols_symb = st.multiselect(
                "Colonnes concernées (vide = toutes)", colonnes, key="cols_symb"
            ) or colonnes

            comptes = f.reperer_symboles(df[cols_symb], symboles).sum()
            comptes = comptes[comptes > 0]

            if comptes.empty:
                st.info("Aucune cellule ne contient ces symboles.")
            else:
                st.dataframe(
                    pd.DataFrame({"Colonne": comptes.index, "Cellules trouvées": comptes.values}),
                    hide_index=True,
                )
                if st.button("Déclarer comme valeurs manquantes", type="primary"):
                    executer(
                        lambda: f.marquer_manquantes(df, symboles, cols_symb),
                        f"{int(comptes.sum())} cellule(s) déclarée(s) manquante(s).",
                        nettoyage=lambda base, _: nettoyer_symboles(base, symboles, cols_symb),
                    )

        # E0. Remplacer toutes les valeurs manquantes
        with st.expander(":material/healing: Remplacer toutes les valeurs manquantes (automatique)"):
            manquantes = df.isnull().sum()
            manquantes = manquantes[manquantes > 0]

            if manquantes.empty:
                st.success("Aucune valeur manquante.")
            else:
                st.dataframe(
                    pd.DataFrame({
                        "Colonne": manquantes.index,
                        "Valeurs manquantes": manquantes.values,
                        "Méthode": [f.methode_pour_colonne(df, c) for c in manquantes.index],
                    }),
                    hide_index=True,
                )
                st.caption(
                    "Numérique : moyenne. Catégorielle : mode. La variable cible est aussi concernée : "
                    "si elle a des valeurs manquantes, supprimez plutôt ces lignes avant."
                )
                if st.button("Remplacer toutes les valeurs manquantes", type="primary"):
                    executer(
                        lambda: f.remplacer_manquantes(df),
                        f"{int(manquantes.sum())} valeur(s) manquante(s) remplacée(s).",
                        nettoyage=lambda base, _: nettoyer_manquantes(base),
                    )

    # ---------- COLONNE DROITE : transformation ----------
    with col_droite:
        titre_section("Transformation")

        # E. Normalisation
        with st.expander(":material/straighten: Normalisation des données"):
            cols_num = f.colonnes_numeriques(df)

            if cols_num:
                cols_norm = st.multiselect("Colonnes numériques à normaliser", cols_num, key="cols_norm")
                methode_norm = st.selectbox("Méthode", ["Min-Max", "StandardScaler"], key="methode_norm")

                if st.button("Appliquer la normalisation", type="primary"):
                    executer(
                        lambda: f.normaliser(df, cols_norm, methode_norm),
                        f"Normalisation {methode_norm} effectuée.",
                    )
            else:
                st.warning("Aucune colonne numérique disponible.")

        # E2. Discrétisation
        with st.expander(":material/stacked_bar_chart: Discrétisation de colonnes numériques"):
            cols_num_disc = f.colonnes_numeriques(df)

            if cols_num_disc:
                cols_disc = st.multiselect(
                    "Colonnes numériques à discrétiser", cols_num_disc, key="cols_disc"
                )
                nb_classes = st.slider("Nombre de classes", min_value=2, max_value=20, value=5, key="nb_classes")
                strat_label = st.radio(
                    "Méthode de découpage",
                    ["Quantiles (même effectif par classe)", "Intervalles égaux (même largeur)"],
                    key="strat_disc",
                )
                enc_label = st.radio(
                    "Format du résultat",
                    ["One-Hot (une colonne 0/1 par classe)", "Ordinal (un seul numéro de classe)"],
                    key="enc_disc",
                )
                remplacer_disc = st.checkbox(
                    "Remplacer les colonnes d'origine",
                    value=True,
                    help="Décochée : les colonnes d'origine sont conservées à côté des nouvelles.",
                    key="remplacer_disc",
                )

                strategie = "quantile" if strat_label.startswith("Quantiles") else "uniform"
                encodage = "onehot" if enc_label.startswith("One-Hot") else "ordinal"

                if cols_disc and encodage == "onehot":
                    st.caption(f"≈ {len(cols_disc) * nb_classes} nouvelles colonnes seront créées.")

                if st.button("Appliquer la discrétisation", type="primary"):
                    executer(
                        lambda: f.discretiser(df, cols_disc, nb_classes, strategie, encodage, remplacer_disc),
                        f"{len(cols_disc)} colonne(s) discrétisée(s) en {nb_classes} classes.",
                    )
            else:
                st.warning("Aucune colonne numérique disponible.")

        # F. Encodage
        with st.expander(":material/pin: One-Hot Encoding (variables nominales)"):
            cols_cat = f.colonnes_categorielles(df)

            if cols_cat:
                cols_enc = st.multiselect("Colonnes catégorielles", cols_cat, key="cols_enc")
                drop_first = st.checkbox(
                    "Supprimer la première modalité (drop_first)",
                    help="Évite la redondance entre colonnes (utile pour les modèles linéaires).",
                    key="drop_first",
                )

                if cols_enc:
                    nb_nouvelles = int(sum(df[c].nunique() for c in cols_enc))
                    st.caption(f"≈ {nb_nouvelles} nouvelles colonnes seront créées.")

                if st.button("Appliquer l'encodage", type="primary"):
                    executer(lambda: f.encoder(df, cols_enc, drop_first), "Encodage effectué.")
            else:
                st.warning("Aucune colonne catégorielle disponible.")

        # F ter. Encodage ordinal
        with st.expander(":material/format_list_numbered: Ordinal Encoding (variables ordinales)"):
            cols_cat_ord = f.colonnes_categorielles(df)

            if cols_cat_ord:
                cols_ord = st.multiselect("Colonnes ordinales", cols_cat_ord, key="cols_ord")
                st.caption(
                    "Pour chaque colonne, cliquez sur les valeurs une par une, "
                    "de la plus petite à la plus grande."
                )
                ordres, complet = {}, bool(cols_ord)

                for col in cols_ord:
                    valeurs = sorted(df[col].dropna().astype(str).unique())
                    ordre = st.multiselect(
                        f"Ordre de « {col} »", valeurs, key=f"ordre_{col}_{'|'.join(valeurs)}"
                    )
                    ordres[col] = ordre

                    if ordre:
                        st.dataframe(
                            pd.DataFrame({"Valeur": ordre, "Code": range(len(ordre))}),
                            hide_index=True,
                        )
                    if len(ordre) < len(valeurs):
                        complet = False
                        st.info(f"{len(ordre)} / {len(valeurs)} valeurs classées.")

                if st.button("Appliquer l'Ordinal Encoding", type="primary", disabled=not complet):
                    executer(
                        lambda: f.encoder_ordinal(df, ordres),
                        f"Ordinal Encoding effectué : {', '.join(map(str, cols_ord))}.",
                    )
            else:
                st.warning("Aucune colonne catégorielle disponible.")

        # F bis. Label Encoding
        with st.expander(":material/label: Label Encoding"):
            cols_cat_le = f.colonnes_categorielles(df)

            if cols_cat_le:
                cols_label = st.multiselect("Colonnes à encoder", cols_cat_le, key="cols_label")
                st.caption(
                    "Conseillé surtout pour la variable cible. Les codes suivent l'ordre alphabétique : "
                    "pour des caractéristiques sans ordre (pays, genre…), préférez le One-Hot, "
                    "en particulier avec k-NN."
                )
                for col in cols_label:
                    st.markdown(f"**{col}**")
                    st.dataframe(f.correspondance_labels(df[col]), hide_index=True)

                if st.button("Appliquer le Label Encoding", type="primary"):
                    executer(
                        lambda: f.encoder_label(df, cols_label),
                        f"Label Encoding effectué : {', '.join(map(str, cols_label))}.",
                    )
            else:
                st.warning("Aucune colonne catégorielle disponible.")

        # G. Vectorisation
        with st.expander(":material/text_fields: Vectorisation des colonnes textuelles"):
            cols_txt = f.colonnes_textuelles(df)

            if cols_txt:
                cols_vect = st.multiselect("Colonnes textuelles à vectoriser", cols_txt, key="cols_vect")
                limiter = st.checkbox("Limiter le nombre de mots par variable", value=True, key="limiter")
                max_mots = (
                    st.number_input("Nombre maximum de mots", min_value=1, value=50, step=10, key="max_mots")
                    if limiter else None
                )

                if st.button("Appliquer la vectorisation", type="primary"):
                    executer(
                        lambda: f.vectoriser(df, cols_vect, int(max_mots) if max_mots else None),
                        "Vectorisation effectuée.",
                    )
            else:
                st.warning("Aucune colonne textuelle disponible.")

    # ---------- Résultat ----------
    st.write("")
    titre_section("Résultat après prétraitement")
    st.caption(f"{df.shape[0]} lignes × {df.shape[1]} colonnes")
    st.dataframe(f.avec_numeros(df), width="stretch")


# ==========================================
# ONGLET : DIVISION APPRENTISSAGE / TEST
# ==========================================

with tab_split:

    st.info(
        "La variable cible choisie est d'abord séparée des caractéristiques, "
        "puis les données sont divisées avec stratification : chaque partie garde les mêmes proportions de classes."
    )

    titre_section("1. Classe et caractéristiques")
    colonne_classe = st.selectbox(
        "Variable cible (classe)",
        df.columns.tolist(),
        index=len(df.columns) - 1,           # par défaut : la dernière colonne
        key="variable_cible",
    )
    st.caption(
        "Toutes les autres colonnes deviennent des caractéristiques : supprimez d'abord, "
        "dans « Prétraitement », celles à exclure (identifiant, autres variables cibles…)."
    )

    # La cible a changé : l'ancienne division et ses résultats ne sont plus valables
    ancienne = st.session_state.get("split")
    if ancienne and ancienne["classe"] != colonne_classe:
        for cle in ("split", "resultats", "k_choisi"):
            st.session_state.pop(cle, None)

    i1, i2, i3 = st.columns(3)
    i1.metric("Variable cible", str(colonne_classe))
    i2.metric("Caractéristiques", df.shape[1] - 1)
    i3.metric("Classes distinctes", df[colonne_classe].nunique())

    st.write("")
    titre_section("2. Choisir la répartition")

    repartitions = [("90 / 10", 0.10), ("80 / 20", 0.20), ("70 / 30", 0.30), ("60 / 40", 0.40), ("50 / 50", 0.50)]
    cols_rep = st.columns(len(repartitions))
    lancer = False

    for col, (nom, taux) in zip(cols_rep, repartitions):
        disponible = abs(taux - 0.20) < 1e-9
        if col.button(
            nom,
            key=f"split_{nom}",
            type="primary" if disponible else "secondary",
            disabled=not disponible,
            width="stretch",
        ):
            lancer = True

    st.caption("Apprentissage / Test. Seule la répartition 80 % / 20 % est disponible pour le moment (graine aléatoire fixée à 42).")

    if lancer:
        try:
            xa, xt, ya, yt = f.diviser_donnees(df, colonne_classe, test_size=0.20, random_state=42)
        except Exception as e:
            st.error(str(e))
        else:
            st.session_state.split = {
                "classe": colonne_classe,
                "xa": xa, "xt": xt, "ya": ya, "yt": yt,
            }
            st.toast("Division effectuée.", icon=":material/check_circle:")

    resultat = st.session_state.get("split")

    if resultat:
        xa, xt, ya, yt = resultat["xa"], resultat["xt"], resultat["ya"], resultat["yt"]

        st.write("")
        titre_section("3. Résultat")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Lignes apprentissage", len(xa))
        m2.metric("Lignes test", len(xt))
        m3.metric("Caractéristiques", xa.shape[1])
        m4.metric("Classe", resultat["classe"])

        st.write("")
        st.markdown("**Répartition de la classe (%)** : la stratification garde des proportions proches.")
        repartition = pd.DataFrame({
            "Dataset complet": df[resultat["classe"]].value_counts(normalize=True) * 100,
            "Apprentissage": ya.value_counts(normalize=True) * 100,
            "Test": yt.value_counts(normalize=True) * 100,
        }).round(2)
        repartition.index.name = resultat["classe"]
        st.dataframe(repartition, width="stretch")

        st.write("")
        sous1, sous2, sous3, sous4 = st.tabs([
            "Caract. apprentissage", "Caract. test", "Classe apprentissage", "Classe test",
        ])
        with sous1:
            st.dataframe(xa, width="stretch", height=300)
        with sous2:
            st.dataframe(xt, width="stretch", height=300)
        with sous3:
            st.dataframe(ya.to_frame(), width="stretch", height=300)
        with sous4:
            st.dataframe(yt.to_frame(), width="stretch", height=300)

        st.write("")
        titre_section("4. Télécharger")
        d1, d2, d3, d4 = st.columns(4)
        for colonne_ui, contenu, nom_fichier, libelle in [
            (d1, xa, "caracteristiques_apprentissage.csv", "Caract. apprentissage"),
            (d2, xt, "caracteristiques_test.csv", "Caract. test"),
            (d3, ya.to_frame(), "classe_apprentissage.csv", "Classe apprentissage"),
            (d4, yt.to_frame(), "classe_test.csv", "Classe test"),
        ]:
            colonne_ui.download_button(
                libelle,
                data=contenu.to_csv(index=False).encode("utf-8-sig"),
                file_name=nom_fichier,
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )


# ==========================================
# ONGLET : ALGORITHMES
# ==========================================

with tab_algos:
    afficher(df, titre_section)


# ==========================================
# ONGLET 3 : EXPORTATION
# ==========================================

with tab3:

    titre_section("Télécharger les données traitées")

    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes", df.shape[0])
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Valeurs manquantes", int(df.isnull().sum().sum()))

    st.write("")
    st.dataframe(f.avec_numeros(df).head(10), width="stretch")
    st.caption("Aperçu des 10 premières lignes.")

    csv = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label="Télécharger le fichier CSV", icon=":material/download:",
        data=csv,
        file_name="dataset_pretraite.csv",
        mime="text/csv",
        type="primary",
    )