# pyright: basic, reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false, reportOperatorIssue=false, reportOptionalMemberAccess=false, reportOptionalOperand=false, reportIndexIssue=false, reportGeneralTypeIssues=false
"""
fonctions.py : toute la logique de traitement des données.
Aucune instruction Streamlit ici : ces fonctions peuvent être testées seules.
Chaque fonction de modification retourne un NOUVEAU DataFrame (l'original n'est jamais modifié).
"""

from math import log2

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, KBinsDiscretizer, LabelEncoder, OrdinalEncoder
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    mean_squared_error, precision_score, r2_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree


# ==========================================
# OUTILS
# ==========================================

def est_numerique(serie):
    """True pour les colonnes numériques (les booléens sont traités comme catégoriels)."""
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)


def colonnes_numeriques(df):
    return [c for c in df.columns if est_numerique(df[c])]


def colonnes_categorielles(df):
    return [c for c in df.columns if not est_numerique(df[c])]


def colonnes_textuelles(df):
    return df.select_dtypes(include=["object", "string"]).columns.tolist()


def avec_numeros(df):
    """Copie du DataFrame dont l'index affiché commence à 1 (cohérent avec les numéros de ligne de l'interface)."""
    affichage = df.copy()
    affichage.index = range(1, len(affichage) + 1)
    affichage.index.name = "N° ligne"
    return affichage


# ==========================================
# 1. CHARGEMENT ET EXPLORATION
# ==========================================

def charger_csv(fichier):
    """Lit un CSV en détectant automatiquement le séparateur (, ; tab) et l'encodage."""
    derniere_erreur = None

    for encodage in ("utf-8-sig", "latin-1"):
        try:
            fichier.seek(0)
            return pd.read_csv(fichier, sep=None, engine="python", encoding=encodage)
        except UnicodeDecodeError as e:
            derniere_erreur = e

    raise ValueError(f"Impossible de décoder le fichier : {derniere_erreur}")


def statistiques(df):
    return {
        "Nombre de lignes": df.shape[0],
        "Nombre de colonnes": df.shape[1],
        "Nombre total de valeurs manquantes": int(df.isnull().sum().sum()),
        "Nombre de doublons": int(df.duplicated().sum()),
    }


def informations_colonnes(df):
    """Nom, type, valeurs manquantes (nombre et %) et valeurs uniques de chaque colonne."""
    nb = len(df)
    manquants = df.isnull().sum()

    return pd.DataFrame({
        "Nom colonne": df.columns,
        "Type": df.dtypes.astype(str).values,
        "Valeurs manquantes": manquants.values,
        "% manquantes": (manquants.values / nb * 100).round(2) if nb else 0,
        "Valeurs uniques": df.nunique().values,
    })


def trouver_doublons(df):
    """
    Retourne (lignes_doublons, numeros).
    - lignes_doublons : toutes les lignes appartenant à un groupe de doublons,
      avec leur numéro de ligne (à partir de 1).
    - numeros : liste de ces numéros.
    """
    masque = df.duplicated(keep=False).to_numpy()
    numeros = (np.where(masque)[0] + 1).tolist()

    lignes = df.loc[masque].copy()
    lignes.insert(0, "N° ligne", numeros)

    # Tri pour que les doublons identiques soient côte à côte
    if len(lignes) > 0:
        lignes = lignes.sort_values(by=df.columns.tolist(), kind="stable")

    return lignes, numeros


# ==========================================
# 2. SUPPRESSION
# ==========================================

def supprimer_colonnes(df, colonnes):
    if not colonnes:
        raise ValueError("Aucune colonne sélectionnée.")
    if len(colonnes) >= df.shape[1]:
        raise ValueError("Impossible de supprimer toutes les colonnes.")
    return df.drop(columns=list(colonnes))


def supprimer_lignes(df, numeros):
    """Supprime une ou plusieurs lignes à partir de leurs numéros (commençant à 1)."""
    numeros = sorted({int(n) for n in numeros})

    if not numeros:
        raise ValueError("Aucune ligne sélectionnée.")
    if numeros[0] < 1 or numeros[-1] > len(df):
        raise ValueError(f"Numéro de ligne invalide (valeurs possibles : 1 à {len(df)}).")

    masque = np.ones(len(df), dtype=bool)
    masque[[n - 1 for n in numeros]] = False
    return df.loc[masque]


def supprimer_doublons(df):
    """Supprime les doublons en gardant la première occurrence."""
    return df.drop_duplicates()


# ==========================================
# 3. REMPLACEMENT D'UNE CELLULE (moyenne / mode)
# ==========================================

def methode_pour_colonne(df, colonne):
    return "Moyenne" if est_numerique(df[colonne]) else "Mode"


def remplacer_cellule(df, colonne, numero_ligne, methode=None):
    """
    Remplace la cellule (colonne, numero_ligne) par :
      - la moyenne de la colonne si elle est numérique,
      - le mode si elle est catégorielle / textuelle.
    """
    if numero_ligne < 1 or numero_ligne > len(df):
        raise ValueError(f"Numéro de ligne invalide (valeurs possibles : 1 à {len(df)}).")

    attendu = methode_pour_colonne(df, colonne)
    if methode is not None and methode != attendu:
        raise ValueError(f"Cette colonne doit utiliser : {attendu}.")

    df = df.copy()

    if attendu == "Moyenne":
        valeur = df[colonne].mean()
        # Une moyenne n'est pas forcément entière : on passe la colonne en float
        if pd.api.types.is_integer_dtype(df[colonne]):
            df[colonne] = df[colonne].astype(float)
    else:
        modes = df[colonne].mode(dropna=True)
        if modes.empty:
            raise ValueError("Impossible de calculer le mode (colonne vide).")
        valeur = modes.iloc[0]

    if pd.isna(valeur):
        raise ValueError("Aucune valeur disponible pour le remplacement.")

    df.iat[numero_ligne - 1, df.columns.get_loc(colonne)] = valeur
    return df


# ==========================================
# SYMBOLES QUI REPRÉSENTENT UNE VALEUR MANQUANTE
# ==========================================

def reperer_symboles(df, symboles):
    """Masque True/False des cellules texte vides ou égales à l'un des symboles (ex. « ? »)."""
    cherches = {str(s).strip().lower() for s in symboles} | {""}
    masque = pd.DataFrame(False, index=df.index, columns=df.columns)
    for col in df.columns:
        textes = df[col].astype(str).str.strip().str.lower()
        masque[col] = textes.isin(cherches) & df[col].notna()
    return masque


def marquer_manquantes(df, symboles, colonnes):
    """
    Transforme les symboles choisis en vraies valeurs manquantes, dans les colonnes choisies.
    Une colonne texte qui ne contient ensuite que des nombres redevient numérique.
    """
    if not colonnes:
        raise ValueError("Aucune colonne sélectionnée.")

    masque = reperer_symboles(df[list(colonnes)], symboles)
    if not masque.to_numpy().any():
        raise ValueError("Aucune cellule ne contient ces symboles dans les colonnes choisies.")

    df = df.copy()
    for col in colonnes:
        if not masque[col].any():
            continue
        serie = df[col].mask(masque[col])
        if not est_numerique(serie) and serie.notna().any():
            nombres = pd.to_numeric(serie, errors="coerce")
            if nombres.notna().sum() == serie.notna().sum():
                serie = nombres
        df[col] = serie
    return df


# ==========================================
# 3 bis. REMPLACEMENT AUTOMATIQUE DES VALEURS MANQUANTES
# ==========================================

def remplacer_manquantes(df):
    """
    Remplace TOUTES les valeurs manquantes, colonne par colonne :
      - colonne numérique -> moyenne,
      - sinon             -> mode (le premier en cas d'égalité).
    """
    colonnes = [c for c in df.columns if df[c].isnull().any()]
    if not colonnes:
        raise ValueError("Aucune valeur manquante dans le dataset.")

    vides = [c for c in colonnes if df[c].isnull().all()]
    if vides:
        raise ValueError(
            f"Colonnes entièrement vides : {', '.join(map(str, vides))}. Supprimez-les d'abord."
        )

    df = df.copy()
    for col in colonnes:
        if est_numerique(df[col]):
            if pd.api.types.is_integer_dtype(df[col]):
                df[col] = df[col].astype(float)      # la moyenne n'est pas forcément entière
            valeur = df[col].mean()
        else:
            valeur = df[col].mode(dropna=True).iloc[0]
        df[col] = df[col].fillna(valeur)
    return df


# ==========================================
# 4. NORMALISATION
# ==========================================

def normaliser(df, colonnes, methode):
    """Normalise les colonnes numériques choisies ('Min-Max' ou 'StandardScaler')."""
    if not colonnes:
        raise ValueError("Aucune colonne sélectionnée.")

    df = df.copy()
    scaler = MinMaxScaler() if methode == "Min-Max" else StandardScaler()
    df[colonnes] = scaler.fit_transform(df[colonnes].astype(float))
    return df


# ==========================================
# 5. ENCODAGE (One-Hot)
# ==========================================

def encoder(df, colonnes, supprimer_premiere=False):
    """One-Hot Encoding des colonnes catégorielles (valeurs 0/1)."""
    if not colonnes:
        raise ValueError("Aucune colonne sélectionnée.")

    return pd.get_dummies(
        df,
        columns=list(colonnes),
        drop_first=supprimer_premiere,
        dtype=int,
    )


# ==========================================
# 5 bis. ENCODAGE (Label Encoding)
# ==========================================

def correspondance_labels(serie):
    """Tableau « valeur d'origine -> code » que LabelEncoder produira (ordre trié)."""
    le = LabelEncoder().fit(serie.dropna().astype(str))
    return pd.DataFrame({"Valeur d'origine": le.classes_, "Code": range(len(le.classes_))})


def encoder_label(df, colonnes):
    """
    Label Encoding : chaque valeur est remplacée par un entier (0, 1, 2...),
    attribué selon l'ordre alphabétique. Un encodeur différent par colonne.
    """
    if not colonnes:
        raise ValueError("Aucune colonne sélectionnée.")

    manquantes = [c for c in colonnes if df[c].isnull().any()]
    if manquantes:
        raise ValueError(
            f"Valeurs manquantes dans : {', '.join(map(str, manquantes))}. "
            "Traitez-les avant l'encodage."
        )

    df = df.copy()
    for col in colonnes:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))
    return df


# ==========================================
# 5 ter. ENCODAGE ORDINAL (ordre donné par l'utilisateur)
# ==========================================

def encoder_ordinal(df, ordres):
    """
    ordres : {colonne: [valeurs de la plus petite à la plus grande]}.
    La première valeur reçoit le code 0, la suivante 1, etc.
    """
    if not ordres:
        raise ValueError("Aucune colonne sélectionnée.")

    df = df.copy()
    for col, ordre in ordres.items():
        if df[col].isnull().any():
            raise ValueError(f"« {col} » contient des valeurs manquantes : remplacez-les d'abord.")

        valeurs = df[col].astype(str)
        ordre = [str(v) for v in ordre]
        if len(ordre) != len(set(ordre)):
            raise ValueError(f"« {col} » : une valeur apparaît deux fois dans l'ordre.")

        oubliees = sorted(set(valeurs) - set(ordre))
        if oubliees:
            raise ValueError(f"« {col} » : valeurs absentes de l'ordre : {', '.join(oubliees)}.")

        df[col] = OrdinalEncoder(categories=[ordre]).fit_transform(
            valeurs.to_frame()
        ).ravel().astype(int)
    return df


# ==========================================
# 6. VECTORISATION (Bag of Words)
# ==========================================

def vectoriser(df, colonnes, max_mots=None):
    """
    Remplace chaque colonne textuelle par une colonne par mot (nombre d'occurrences).
    max_mots limite le vocabulaire aux mots les plus fréquents (évite d'avoir des milliers de colonnes).
    """
    if not colonnes:
        raise ValueError("Aucune colonne sélectionnée.")

    df = df.copy()

    for col in colonnes:
        textes = df[col].fillna("").astype(str)

        vectorizer = CountVectorizer(max_features=max_mots)
        matrice = vectorizer.fit_transform(textes).toarray()
        mots = vectorizer.get_feature_names_out()

        noms = [f"{col}_{mot}" for mot in mots]
        # Éviter les collisions avec des colonnes existantes
        noms = [n if n not in df.columns else f"{n}_vect" for n in noms]

        df_mots = pd.DataFrame(matrice, columns=noms, index=df.index)
        df = pd.concat([df.drop(columns=[col]), df_mots], axis=1)

    return df


# ==========================================
# 7. DISCRETISATION (KBinsDiscretizer)
# ==========================================

def discretiser(df, colonnes, nb_classes=5, strategie="quantile", encodage="onehot", remplacer=True):
    """
    Discrétise une ou plusieurs colonnes numériques avec KBinsDiscretizer.

    - nb_classes : nombre de classes (n_bins)
    - strategie  : "quantile" (même effectif par classe) ou "uniform" (même largeur)
    - encodage   : "onehot"  -> une colonne 0/1 par classe (ex. age_classe_1, age_classe_2...)
                   "ordinal" -> une seule colonne avec le numéro de classe (1, 2, 3...)
    - remplacer  : True  -> les colonnes d'origine sont supprimées
                   False -> elles sont conservées à côté des nouvelles colonnes
    """
    colonnes = list(colonnes)
    if not colonnes:
        raise ValueError("Aucune colonne sélectionnée.")

    non_num = [c for c in colonnes if not est_numerique(df[c])]
    if non_num:
        raise ValueError(f"Colonnes non numériques : {', '.join(map(str, non_num))}.")

    if df[colonnes].isnull().any().any():
        raise ValueError(
            "Ces colonnes contiennent des valeurs manquantes. "
            "Remplacez-les d'abord (moyenne / mode) ou supprimez les lignes concernées."
        )

    nb_classes = int(nb_classes)
    if nb_classes < 2:
        raise ValueError("Il faut au moins 2 classes.")

    constantes = [c for c in colonnes if df[c].nunique() < 2]
    if constantes:
        raise ValueError(f"Colonnes constantes (une seule valeur) : {', '.join(map(str, constantes))}.")

    discretiseur = KBinsDiscretizer(
        n_bins=nb_classes,
        encode="ordinal" if encodage == "ordinal" else "onehot-dense",
        strategy=strategie,
    )
    matrice = discretiseur.fit_transform(df[colonnes].astype(float))

    # Noms des nouvelles colonnes
    if encodage == "ordinal":
        noms = [f"{c}_classe" if not remplacer else c for c in colonnes]
        matrice = matrice.astype(int) + 1          # classes numérotées à partir de 1
    else:
        noms = [
            f"{c}_classe_{k + 1}"
            for c, nb in zip(colonnes, discretiseur.n_bins_)
            for k in range(int(nb))
        ]
        matrice = matrice.astype(int)

    df = df.copy()
    nouveau = pd.DataFrame(matrice, columns=noms, index=df.index)

    if remplacer:
        df = df.drop(columns=colonnes)
    else:
        # éviter toute collision de noms
        nouveau.columns = [n if n not in df.columns else f"{n}_discret" for n in nouveau.columns]

    return pd.concat([df, nouveau], axis=1)


# ==========================================
# 8. DIVISION APPRENTISSAGE / TEST
# ==========================================

def diviser_donnees(df, colonne_classe, test_size=0.2, random_state=42):
    """
    Sépare la classe (cible) des caractéristiques, puis divise en apprentissage / test
    avec stratification sur la classe (mêmes proportions de classes dans les deux parties).

    Retourne : caracteristiques_apprentissage, caracteristiques_test, classe_apprentissage, classe_test
    """
    from sklearn.model_selection import train_test_split

    if colonne_classe not in df.columns:
        raise ValueError("La colonne de classe est introuvable.")
    if df.shape[1] < 2:
        raise ValueError("Il faut au moins une colonne de caractéristiques en plus de la classe.")

    classe = df[colonne_classe]
    caracteristiques = df.drop(columns=[colonne_classe])

    if classe.isnull().any():
        raise ValueError(
            "La colonne de classe contient des valeurs manquantes. "
            "Supprimez ces lignes avant de diviser les données."
        )

    
    return train_test_split(
        caracteristiques,
        classe,
        test_size=test_size,
        random_state=random_state,
        stratify=classe,
    )


# ##########################################
# ALGORITHMES (TP1 k-NN, TP2 Naive Bayes, TP3 C4.5 / CART, TP4 Régression)
# ##########################################

# ==========================================
# OUTILS COMMUNS
# ==========================================

def verifier_donnees(xa, xt, exiger_numerique=True):
    """Vérifie que les données sont utilisables par l'algorithme."""
    if xa.isnull().any().any() or xt.isnull().any().any():
        raise ValueError(
            "Le dataset contient des valeurs manquantes : "
            "remplacez-les d'abord dans l'onglet Prétraitement."
        )
    if exiger_numerique:
        non_num = [c for c in xa.columns if not pd.api.types.is_numeric_dtype(xa[c])]
        if non_num:
            raise ValueError(
                f"Colonnes non numériques : {', '.join(map(str, non_num))}. "
                "Encodez-les d'abord (One-Hot) ou vectorisez-les dans l'onglet Prétraitement."
            )


def evaluer(y_reel, y_pred, classes):
    """
    Mesures de performance (TP1/TP3/TP4).
    2 classes -> moyenne 'binary' (classe positive = la plus grande valeur, ex. 1)
    3 classes ou plus -> moyenne 'macro'.
    """
    classes = list(classes)
    if len(classes) == 2:
        pos = classes[-1]
        kw = dict(average="binary", pos_label=pos, zero_division=0)
        moyenne = f"binaire (classe positive = {pos})"
    else:
        kw = dict(average="macro", zero_division=0)
        moyenne = "macro (même poids pour chaque classe)"

    mesures = {
        "Accuracy": accuracy_score(y_reel, y_pred),
        "Precision": precision_score(y_reel, y_pred, **kw),
        "Recall": recall_score(y_reel, y_pred, **kw),
        "F1-score": f1_score(y_reel, y_pred, **kw),
    }
    matrice = confusion_matrix(y_reel, y_pred, labels=classes)
    rapport = pd.DataFrame(
        classification_report(y_reel, y_pred, labels=classes, output_dict=True, zero_division=0)
    ).T.round(3)
    return {"mesures": mesures, "matrice": matrice, "classes": classes,
            "moyenne": moyenne, "rapport": rapport}


def tableau_reel_predit(y_reel, y_pred, numeros=None):
    """Classes réelles et prédites côte à côte, avec ✔ / ✘."""
    reel = pd.Series(np.asarray(y_reel))
    pred = pd.Series(np.asarray(y_pred))
    t = pd.DataFrame({
        "Classe réelle": reel,
        "Classe prédite": pred,
        "Résultat": np.where(reel == pred, "✔", "✘"),
    })
    t.index = numeros if numeros is not None else range(1, len(t) + 1)
    t.index.name = "N° ligne"
    return t


def figure_matrice_confusion(matrice, classes, titre):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(matrice, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels([str(c) for c in classes])
    ax.set_yticklabels([str(c) for c in classes])
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(titre)
    seuil = matrice.max() / 2 if matrice.size else 0
    for i in range(matrice.shape[0]):
        for j in range(matrice.shape[1]):
            ax.text(j, i, int(matrice[i, j]), ha="center", va="center",
                    color="white" if matrice[i, j] > seuil else "black")
    fig.tight_layout()
    return fig


# ==========================================
# 1. k-NN (TP1)
# ==========================================

def knn_predire(xa, ya, xt, k, metrique="euclidean"):
    knn = KNeighborsClassifier(n_neighbors=int(k), metric=metrique)
    knn.fit(xa, ya)
    return pd.Series(knn.predict(xt), index=xt.index)


def knn_balayage(xa, ya, xt, yt, classes, k_max=10, metrique="euclidean"):
    """
    Teste k = 1 .. k_max (comme le TP1). Retourne (tableau, meilleur_k).
    Meilleur k = celui qui maximise la précision (en cas d'égalité : le plus petit k).
    """
    k_max = int(min(k_max, len(xa)))
    lignes = []
    for k in range(1, k_max + 1):
        ev = evaluer(yt, knn_predire(xa, ya, xt, k, metrique), classes)["mesures"]
        lignes.append({
            "k": k,
            "Accuracy": ev["Accuracy"],
            "Precision": ev["Precision"],
            "Recall": ev["Recall"],
            "F1-score": ev["F1-score"],
            "Taux d'erreur": 1 - ev["Accuracy"],
        })
    tableau = pd.DataFrame(lignes)
    meilleur_k = int(tableau.loc[tableau["Precision"].idxmax(), "k"])
    return tableau, meilleur_k


def figure_courbes_knn(tableau, meilleur_k, k_choisi=None):
    """Courbe de précision (critère du TP) + courbe du coude (taux d'erreur)."""
    ks = list(tableau["k"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, col, titre in [
        (axes[0], "Precision", "Précision en fonction de k"),
        (axes[1], "Taux d'erreur", "Courbe du coude (taux d'erreur)"),
    ]:
        ax.plot(ks, tableau[col], marker="o", markersize=4)
        ax.axvline(meilleur_k, color="green", linestyle="--", label=f"k optimal = {meilleur_k}")
        if k_choisi is not None and k_choisi != meilleur_k and k_choisi <= max(ks):
            ax.axvline(k_choisi, color="red", linestyle=":", label=f"k choisi = {k_choisi}")
        ax.set_xlabel("Valeur de k")
        ax.set_ylabel(col)
        ax.set_title(titre)
        pas = 1 if len(ks) <= 20 else 5
        ax.set_xticks([k for k in ks if k % pas == 0 or k == 1])
        ax.grid(True, alpha=.4)
        ax.legend()
    fig.tight_layout()
    return fig


def figure_visualisation_knn(xa, xt, yt, pred, k):
    """
    Visualisation 2D du jeu de test (projection ACP calculée sur l'apprentissage).
    Couleur = classe prédite ; croix rouge = erreur de prédiction.
    """
    acp = PCA(n_components=2).fit(xa)
    p = acp.transform(xt)
    yt_arr, pred_arr = np.asarray(yt), np.asarray(pred)
    erreurs = yt_arr != pred_arr

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for i, c in enumerate(sorted(pd.unique(pred_arr))):
        masque = pred_arr == c
        ax.scatter(p[masque, 0], p[masque, 1], s=40, alpha=.75, label=f"prédit : {c}", color=f"C{i}")
    ax.scatter(p[erreurs, 0], p[erreurs, 1], marker="x", s=80, color="red", linewidths=2,
               label=f"erreurs ({int(erreurs.sum())})")
    ax.set_xlabel("Composante 1 (ACP)")
    ax.set_ylabel("Composante 2 (ACP)")
    ax.set_title(f"Jeu de test, k = {k}")
    ax.grid(True, alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ==========================================
# 2. NAIVE BAYES (TP2)
# ==========================================

def naive_bayes(xa, ya, xt, variante):
    """
    variante : 'GaussianNB' ou 'MultinomialNB'.
    Aucune transformation ici : les données sont utilisées telles qu'elles sortent
    de l'onglet Prétraitement.
    """
    if variante == "GaussianNB":
        modele = GaussianNB().fit(xa, ya)
        return pd.Series(modele.predict(xt), index=xt.index)

    if xa.min().min() < 0 or xt.min().min() < 0:
        negatives = [str(c) for c in xa.columns if xa[c].min() < 0 or xt[c].min() < 0]
        raise ValueError(
            f"MultinomialNB exige des valeurs positives ou nulles. Colonnes avec des valeurs négatives : "
            f"{', '.join(negatives)}. Transformez-les dans l'onglet Prétraitement "
            "(Min-Max ou discrétisation), puis refaites la division."
        )

    modele = MultinomialNB().fit(xa, ya)
    return pd.Series(modele.predict(xt), index=xt.index)


# ==========================================
# 3. ARBRE C4.5 (TP3) : implémenté de zéro, Gain Ratio
# ==========================================

def calculer_entropie(classe):
    effectifs = classe.value_counts()
    total = len(classe)
    entropie = 0
    for effectif in effectifs:
        p = effectif / total
        entropie -= p * log2(p)
    return entropie


def calculer_mesures(partitions, classe):
    total = len(classe)
    info_D = calculer_entropie(classe)
    info_apres, split_info = 0, 0

    for indices in partitions.values():
        proportion = len(indices) / total
        if proportion == 0:
            continue
        info_apres += proportion * calculer_entropie(classe.loc[indices])
        split_info -= proportion * log2(proportion)

    gain = info_D - info_apres
    gain_ratio = 0 if split_info == 0 else gain / split_info
    return gain, split_info, gain_ratio


def _entropie_vectorisee(effectifs):
    """Entropie de plusieurs partitions à la fois (effectifs : lignes = partitions, colonnes = classes)."""
    total = effectifs.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(total > 0, effectifs / total, 0.0)
        logs = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logs).sum(axis=1)


def chercher_meilleur_seuil(colonne, classe):
    """
    Même résultat que le calcul seuil par seuil du TP, mais vectorisé (beaucoup plus rapide) :
    on trie les valeurs, on cumule les effectifs par classe, puis on calcule Gain / SplitInfo / Gain Ratio
    pour tous les seuils (milieux entre valeurs consécutives) en une seule fois.
    """
    valeurs = np.sort(colonne.unique())
    if len(valeurs) < 2:
        return None

    seuils = (valeurs[:-1] + valeurs[1:]) / 2
    codes = pd.factorize(classe.loc[colonne.index])[0]
    nb_classes = codes.max() + 1
    x = colonne.to_numpy(dtype=float)

    ordre = np.argsort(x, kind="stable")
    x_tri = x[ordre]
    un_hot = np.zeros((len(x), nb_classes))
    un_hot[np.arange(len(x)), codes[ordre]] = 1
    cumul = np.cumsum(un_hot, axis=0)

    # nombre de valeurs <= seuil, pour chaque seuil
    n_gauche = np.searchsorted(x_tri, seuils, side="right")
    gauche = cumul[n_gauche - 1]
    droite = cumul[-1] - gauche
    n = len(x)

    info_D = calculer_entropie(classe.loc[colonne.index])
    pg, pd_ = n_gauche / n, (n - n_gauche) / n
    info_apres = pg * _entropie_vectorisee(gauche) + pd_ * _entropie_vectorisee(droite)
    gain = info_D - info_apres
    with np.errstate(divide="ignore", invalid="ignore"):
        split_info = -(pg * np.log2(pg) + pd_ * np.log2(pd_))
        gain_ratio = np.where(split_info > 0, gain / split_info, 0.0)

    i = int(np.argmax(gain_ratio))            # premier maximum (comme le "strictement supérieur" du TP)
    seuil = seuils[i]
    partitions = {
        "gauche": colonne[colonne <= seuil].index,
        "droite": colonne[colonne > seuil].index,
    }
    return seuil, float(gain[i]), float(split_info[i]), float(gain_ratio[i]), partitions


def chercher_meilleur_attribut(caracteristiques, classe):
    best = dict(attribut=None, type=None, seuil=None, gain=0, split=0, gr=-1, partitions=None)

    for col in caracteristiques.columns:
        if pd.api.types.is_numeric_dtype(caracteristiques[col]):
            res = chercher_meilleur_seuil(caracteristiques[col], classe)
            if res is None:          # colonne constante
                continue
            seuil, gain, split_info, gr, partitions = res
            type_attr = "numerique"
        else:
            partitions = {v: caracteristiques[caracteristiques[col] == v].index
                          for v in caracteristiques[col].unique()}
            gain, split_info, gr = calculer_mesures(partitions, classe)
            seuil, type_attr = None, "nominal"

        if gr > best["gr"]:
            best = dict(attribut=col, type=type_attr, seuil=seuil, gain=gain,
                        split=split_info, gr=gr, partitions=partitions)

    return (best["attribut"], best["type"], best["seuil"], best["gain"],
            best["split"], best["gr"], best["partitions"])


def construire_arbre_C45(caracteristiques, classe, profondeur=0, max_profondeur=10, min_echantillons=2):
    if classe.nunique() == 1:
        return {"classe": classe.iloc[0]}

    majoritaire = classe.mode()[0]

    if caracteristiques.empty or profondeur >= max_profondeur or len(classe) < min_echantillons:
        return {"classe": majoritaire}

    attribut, type_attr, seuil, gain, split_info, gr, partitions = \
        chercher_meilleur_attribut(caracteristiques, classe)

    if attribut is None or partitions is None or gr is None or gr <= 0:
        return {"classe": majoritaire}

    arbre = {"attribut": attribut, "type": type_attr, "seuil": seuil,
             "classe_majoritaire": majoritaire, "enfants": {}}

    if type_attr == "nominal":
        suite = caracteristiques.drop(columns=[attribut])
    else:
        suite = caracteristiques

    for branche, indices in partitions.items():
        if len(indices) == 0:
            arbre["enfants"][branche] = {"classe": majoritaire}
            continue
        arbre["enfants"][branche] = construire_arbre_C45(
            suite.loc[indices], classe.loc[indices],
            profondeur + 1, max_profondeur, min_echantillons,
        )
    return arbre


def arbre_C45_texte(arbre, niveau=0):
    """Arbre C4.5 sous forme de texte indenté."""
    ind = "    " * niveau
    if "classe" in arbre:
        return [f"{ind}Classe : {arbre['classe']}"]

    a = arbre["attribut"]
    lignes = []
    if arbre["type"] == "numerique":
        lignes.append(f"{ind}Attribut : {a} (seuil = {arbre['seuil']:.3f})")
        for branche, sous in arbre["enfants"].items():
            op = "<=" if branche == "gauche" else ">"
            lignes.append(f"{ind}  {a} {op} {arbre['seuil']:.3f}")
            lignes += arbre_C45_texte(sous, niveau + 2)
    else:
        lignes.append(f"{ind}Attribut : {a}")
        for valeur, sous in arbre["enfants"].items():
            lignes.append(f"{ind}  {a} = {valeur}")
            lignes += arbre_C45_texte(sous, niveau + 2)
    return lignes


def predire_C45(arbre, exemple):
    if "classe" in arbre:
        return arbre["classe"]

    valeur = exemple[arbre["attribut"]]
    if arbre["type"] == "numerique":
        branche = "gauche" if valeur <= arbre["seuil"] else "droite"
    else:
        branche = valeur

    if branche not in arbre["enfants"]:      # valeur jamais vue à l'apprentissage
        return arbre["classe_majoritaire"]
    return predire_C45(arbre["enfants"][branche], exemple)


def c45(xa, ya, xt, max_profondeur=10, min_echantillons=2):
    """Construit l'arbre C4.5 sur l'apprentissage et prédit le test. Retourne (arbre, prédictions)."""
    arbre = construire_arbre_C45(xa, ya, 0, max_profondeur, min_echantillons)
    pred = [predire_C45(arbre, xt.iloc[i]) for i in range(len(xt))]
    return arbre, pd.Series(pred, index=xt.index)


def figure_arbre_C45(arbre):
    positions, connexions, compteur = {}, [], [0]

    def calculer_positions(noeud, profondeur=0):
        if "classe" in noeud:
            x = compteur[0]
            compteur[0] += 1
            positions[id(noeud)] = (x, -profondeur)
            return x
        xs = [calculer_positions(e, profondeur + 1) for e in noeud["enfants"].values()]
        x_parent = sum(xs) / len(xs)
        positions[id(noeud)] = (x_parent, -profondeur)
        for branche, enfant in noeud["enfants"].items():
            connexions.append((noeud, enfant, branche))
        return x_parent

    calculer_positions(arbre)

    noeuds = []

    def recuperer(noeud):
        noeuds.append(noeud)
        for e in noeud.get("enfants", {}).values():
            recuperer(e)

    recuperer(arbre)

    largeur = max(8, compteur[0] * 2)
    hauteur = max(5, (max(-y for _, y in positions.values()) + 1) * 2)
    fig, ax = plt.subplots(figsize=(largeur, hauteur))

    for parent, enfant, branche in connexions:
        x1, y1 = positions[id(parent)]
        x2, y2 = positions[id(enfant)]
        ax.plot([x1, x2], [y1, y2], color="black")
        if parent["type"] == "numerique":
            texte = f"<= {parent['seuil']:.2f}" if branche == "gauche" else f"> {parent['seuil']:.2f}"
        else:
            texte = str(branche)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, texte, ha="center", va="center",
                fontsize=9, bbox=dict(facecolor="white", edgecolor="none"))

    for noeud in noeuds:
        x, y = positions[id(noeud)]
        if "classe" in noeud:
            texte, couleur = str(noeud["classe"]), "lightgreen"
        else:
            texte = (f"{noeud['attribut']}\nSeuil : {noeud['seuil']:.2f}"
                     if noeud["type"] == "numerique" else str(noeud["attribut"]))
            couleur = "lightblue"
        ax.text(x, y, texte, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.5", facecolor=couleur, edgecolor="black"))

    ax.set_title("Arbre de décision C4.5")
    ax.axis("off")
    fig.tight_layout()
    return fig


# ==========================================
# 4. ARBRE CART (TP3) : DecisionTreeClassifier, Gini
# ==========================================

def cart(xa, ya, xt, max_profondeur=10):
    """Retourne (modèle, prédictions, figure de l'arbre)."""
    xa_c = pd.get_dummies(xa)
    xt_c = pd.get_dummies(xt).reindex(columns=xa_c.columns, fill_value=0)

    modele = DecisionTreeClassifier(
        criterion="gini",
        max_depth=int(max_profondeur),
        min_samples_leaf=2,
        random_state=42,
        ccp_alpha=0.001,
    ).fit(xa_c, ya)

    fig, ax = plt.subplots(figsize=(18, 10))
    plot_tree(modele, feature_names=[str(c) for c in xa_c.columns],
              class_names=[str(c) for c in modele.classes_],
              filled=True, rounded=True, fontsize=9, ax=ax)
    ax.set_title("Arbre de décision CART")
    return modele, pd.Series(modele.predict(xt_c), index=xt.index), fig


# ==========================================
# 4 bis. RÉSEAU DE NEURONES MLP (TP5)
# ==========================================

def mlp(xa, ya, xt, couches=(16, 8), activation="relu", max_iter=1000, normaliser=True):
    """
    Perceptron multicouche (TP5). Retourne (modèle, prédictions, probabilités).
    normaliser=True : StandardScaler ajusté sur l'apprentissage uniquement, appliqué au test (comme le TP5).
    """
    if normaliser:
        scaler = StandardScaler()
        xa_n = scaler.fit_transform(xa)
        xt_n = scaler.transform(xt)
    else:
        xa_n, xt_n = xa.to_numpy(), xt.to_numpy()

    modele = MLPClassifier(
        hidden_layer_sizes=tuple(int(c) for c in couches),
        activation=activation,
        max_iter=int(max_iter),
        random_state=42,
    ).fit(xa_n, ya)

    pred = pd.Series(modele.predict(xt_n), index=xt.index)
    probas = pd.DataFrame(modele.predict_proba(xt_n), index=xt.index,
                          columns=[f"P({c})" for c in modele.classes_])
    return modele, pred, probas


def figure_perte_mlp(modele):
    """Courbe de la fonction de perte pendant l'apprentissage."""
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(range(1, len(modele.loss_curve_) + 1), modele.loss_curve_)
    ax.set_xlabel("Itération")
    ax.set_ylabel("Perte (loss)")
    ax.set_title("Courbe de perte du réseau de neurones")
    ax.grid(alpha=.3)
    return fig


# ==========================================
# 5. RÉGRESSION LINÉAIRE (TP4)
# ==========================================

def meilleure_variable_simple(df, cible):
    """Variable explicative la plus corrélée (en valeur absolue) à la cible."""
    corr = df.drop(columns=[cible]).corrwith(df[cible]).abs()
    return corr.idxmax()


def regression(df, cible, variable_simple, variables=None, test_size=0.2, random_state=42):
    """
    Régression linéaire simple (formules du cours) et multiple (LinearRegression).
      - cible           : variable y choisie par l'utilisateur
      - variables       : variables explicatives X (régression multiple)
      - variable_simple : variable x de la régression simple (une des variables X)
    Découpage 80/20 aléatoire (pas de stratification : la cible est continue).
    Évaluation : métriques de classification après binarisation avec la médiane
    de y_apprentissage, plus MSE et R².
    """
    if cible not in df.columns:
        raise ValueError("Colonne cible introuvable.")
    if variables is None:
        variables = [c for c in colonnes_numeriques(df) if c != cible]
    variables = list(variables)

    if not variables:
        raise ValueError("Choisissez au moins une variable explicative X.")
    if cible in variables:
        raise ValueError("La variable y ne peut pas faire partie des variables X.")
    if variable_simple not in variables:
        raise ValueError("La variable x de la régression simple doit faire partie des variables X.")

    donnees = df[variables + [cible]]
    non_num = [c for c in donnees.columns if not est_numerique(donnees[c])]
    if non_num:
        raise ValueError(f"Colonnes non numériques : {', '.join(map(str, non_num))}.")
    if donnees.isnull().any().any():
        raise ValueError("Les colonnes choisies contiennent des valeurs manquantes : remplacez-les d'abord.")

    X, y = donnees[variables], donnees[cible]
    X_apprentissage, X_test, y_apprentissage, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # --- Régression linéaire simple : Y = a X + b
    X_app_simple = X_apprentissage[variable_simple]
    X_test_simple = X_test[variable_simple]

    moyenne_X = X_app_simple.mean()
    moyenne_Y = y_apprentissage.mean()

    denominateur = ((X_app_simple - moyenne_X) ** 2).sum()
    if denominateur == 0:
        raise ValueError(f"La variable « {variable_simple} » est constante : régression impossible.")

    a = ((X_app_simple - moyenne_X) * (y_apprentissage - moyenne_Y)).sum() / denominateur
    b = moyenne_Y - a * moyenne_X
    y_prediction_test = a * X_test_simple + b

    # --- Régression linéaire multiple
    modele_multiple = LinearRegression()
    modele_multiple.fit(X_apprentissage, y_apprentissage)
    b0 = modele_multiple.intercept_
    coefficients = modele_multiple.coef_

    equation = f"{cible} = {b0:.2f}"
    for colonne, coefficient in zip(X.columns, coefficients):
        signe = "+" if coefficient >= 0 else "-"
        equation += f" {signe} {abs(coefficient):.2f} * {colonne}"

    influence = pd.DataFrame({
        "Variable": X.columns,
        "Coefficient": coefficients,
        "Influence": [
            "positive" if c > 0 else "négative" if c < 0 else "nulle" for c in coefficients
        ],
    })

    # y = b0 + b1·X1 + b2·X2 + ... (quel que soit le nombre de variables)
    y_prediction_multiple = b0 + sum(
        coefficients[i] * X_test[colonne] for i, colonne in enumerate(X.columns)
    )

    # --- Évaluation
    seuil = y_apprentissage.median()
    y_test_classe = (y_test > seuil).astype(int)

    evals = {}
    for nom, prediction in [("Régression simple", y_prediction_test),
                            ("Régression multiple", y_prediction_multiple)]:
        prediction_classe = (prediction > seuil).astype(int)
        ev = evaluer(y_test_classe, prediction_classe, [0, 1])
        ev["mesures"]["MSE"] = mean_squared_error(y_test, prediction)
        ev["mesures"]["R²"] = r2_score(y_test, prediction)
        ev["y_classe"] = y_test_classe
        ev["pred_classe"] = prediction_classe
        evals[nom] = ev

    return {
        "cible": cible, "variables": variables, "variable": variable_simple,
        "moyenne_X": moyenne_X, "moyenne_Y": moyenne_Y, "a": a, "b": b,
        "equation_simple": f"{cible} = {a:.2f} * {variable_simple} {'+' if b >= 0 else '-'} {abs(b):.2f}",
        "b0": b0, "equation_multiple": equation, "influence": influence,
        "yt": y_test, "ya": y_apprentissage, "xs_a": X_app_simple,
        "pred_simple": y_prediction_test, "pred_multiple": y_prediction_multiple,
        "seuil": seuil, "evals": evals,
    }


def figure_correlation(df, variables, cible):
    """Matrice de corrélation des variables X et de y."""
    corr = df[list(variables) + [cible]].corr()
    n = len(corr)
    fig, ax = plt.subplots(figsize=(max(10, n * 0.6), max(8, n * 0.5)))
    sns.heatmap(corr, annot=n <= 25, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax)
    ax.set_title("Matrice de corrélation")
    fig.tight_layout()
    return fig, corr


def figure_nuages(df, variables, cible):
    """Un nuage de points « variable X vs y » pour chaque variable explicative."""
    colonnes = min(5, len(variables))
    lignes = (len(variables) + colonnes - 1) // colonnes
    fig, axes = plt.subplots(lignes, colonnes, figsize=(4.4 * colonnes, 4 * lignes), squeeze=False)
    axes = axes.ravel()
    for ax, colonne in zip(axes, variables):
        ax.scatter(df[colonne], df[cible])
        ax.set_xlabel(colonne)
        ax.set_ylabel(cible)
        ax.set_title(f"{colonne} vs {cible}")
    for ax in axes[len(variables):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


def figure_droite_simple(res):
    """Données d'apprentissage et droite de régression simple."""
    fig, ax = plt.subplots(figsize=(8, 5))
    x = res["xs_a"]
    ax.scatter(x, res["ya"], label="Données réelles")
    ax.plot(x, res["a"] * x + res["b"], color="red", label="Droite de régression")
    ax.set_xlabel(res["variable"])
    ax.set_ylabel(res["cible"])
    ax.set_title("Régression linéaire simple")
    ax.legend()
    fig.tight_layout()
    return fig


def figure_multiple(res):
    """Valeurs réelles contre valeurs prédites, avec la ligne de prédiction parfaite."""
    y_test, prediction = res["yt"], res["pred_multiple"]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, prediction)
    minimum = min(y_test.min(), prediction.min())
    maximum = max(y_test.max(), prediction.max())
    ax.plot([minimum, maximum], [minimum, maximum], color="red", label="Prédiction parfaite")
    ax.set_xlabel("Valeurs réelles")
    ax.set_ylabel("Valeurs prédites")
    ax.set_title("Régression linéaire multiple")
    ax.legend()
    fig.tight_layout()
    return fig
