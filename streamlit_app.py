"""Dashboard du projet : filtrage ESG et conformité charia de 396 entreprises cotées.

Lancer en local :  python -m streamlit run streamlit_app.py

L'application ne recalcule pas les embeddings : elle lit des résultats déjà calculés (dossier data/).
Elle réapplique seulement la règle de décision, ce qui permet de changer un seuil en direct.
"""
from pathlib import Path
from textwrap import wrap

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "data"

# ------------------------------------------------------------------------------------------
# Constantes du projet
# ------------------------------------------------------------------------------------------
SEUIL_PROJET = 1.26          # seuil sur le z-score (1,257 appris sur le corpus synthétique, affiché 1,26)

CATEGORIES = {
    "alcool": "Alcool",
    "armement": "Armement",
    "finance_a_interet": "Finance à intérêt",
    "jeux_de_hasard": "Jeux de hasard",
    "tabac": "Tabac",
}
COLS_Z = [f"z_{c}" for c in CATEGORIES]

VARIANTES = {
    "AAOIFI_SS21": "AAOIFI n° 21 : 30 / 30 / 5 %, sur la capitalisation (choix du projet)",
    "AAOIFI_actifs": "Seuils AAOIFI : 30 / 30 / 5 %, sur l'actif total",
    "MSCI_FTSE_actifs": "Type MSCI / FTSE : 33,33 / 33,33 / 5 %, sur l'actif total",
    "DJIM_SP_cap": "Type Dow Jones / S&P : dette 33 %, revenus 5 %, sur la capitalisation",
}

SITUATIONS = {
    "S1": "Aucune activité exclue et ratios conformes",
    "S2": "Activité exclue, ratios conformes",
    "S3": "Ratios non conformes, aucune activité exclue",
    "S4": "Activité exclue et ratios non conformes",
    "S5": "Aucune activité exclue, données financières incomplètes",
    "S6": "Activité exclue, données financières incomplètes",
}

# Mot affiché, couleur des graphiques, nom de couleur Streamlit, fond clair des tableaux.
# La décision est toujours écrite en toutes lettres, jamais donnée par la couleur seule.
DECISIONS = {
    "CONFORME": ("Conforme", "#0aac23", "green", "#e3f6e6"),
    "EXCLUE": ("Exclue", "#dc3c3d", "red", "#fde8e8"),
    "À VÉRIFIER": ("À vérifier", "#fbb315", "orange", "#fff3d6"),
}
RATIOS_FR = {"conforme": "Conformes", "non_conforme": "Non conformes", "indetermine": "Données manquantes"}

# Noms donnés à la main, en lisant les mots caractéristiques et les entreprises de chaque groupe.
GROUPES = {
    -1: "Hors groupe", 0: "Énergie et mines", 1: "Biotechnologie", 2: "Sociétés d'acquisition et coquilles",
    3: "Services de santé", 4: "Dispositifs médicaux", 5: "Diagnostic et outils de laboratoire",
    6: "Immobilier et hôtels", 7: "Casinos et parcs", 8: "Divers", 9: "Assurance", 10: "Banques et crédit",
    11: "Marchés financiers et paiements", 12: "Services informatiques et logiciels", 13: "Spatial et défense",
    14: "Tabac et compléments", 15: "Alimentation et restauration", 16: "Boissons", 17: "Transport et chantiers",
    18: "Bois et matériaux de construction", 19: "Mode et distribution", 20: "Médias et spectacles",
    21: "Éducation", 22: "Équipements industriels et emballage", 23: "Métaux et eau",
    24: "Électronique et composants",
}

# Les cinq cas de la démonstration orale. La lecture est l'avis de l'équipe, pas une sortie du modèle.
DEMO = {
    14693: ("Brown-Forman", "Juste : producteur de spiritueux, invisible dans les ratios."),
    921738: ("PENN Entertainment", "Juste : exploitant de casinos."),
    21344: ("Coca-Cola", "À trancher : quelques boissons alcoolisées, activité secondaire."),
    789019: ("Microsoft", "Fausse alerte : « gaming » désigne ici des jeux vidéo."),
    36104: ("US Bancorp", "Banque non repérée par le texte, écartée par ses ratios."),
}

BLEU, GRIS, ENCRE, ENCRE_2, GRILLE = "#257de0", "#c9ced6", "#191919", "#666666", "#e7e7e7"


# ------------------------------------------------------------------------------------------
# Données et règle de décision
# ------------------------------------------------------------------------------------------
@st.cache_data
def charger():
    d = pd.read_parquet(DATA / "entreprises.parquet")
    d["libelle"] = d["entreprise"] + " (" + d["ticker"] + ")"
    d["groupe"] = d["cluster"].map(GROUPES)
    passages = pd.read_parquet(DATA / "passages.parquet")
    return d, passages, pd.read_csv(DATA / "groupes.csv"), pd.read_csv(DATA / "requetes.csv")


def decider(d: pd.DataFrame, seuil: float, variante: str) -> pd.DataFrame:
    """Applique la règle du projet : conforme seulement si les DEUX filtres disent oui.

    1. Filtre d'activité : exclue si le plus grand z-score atteint le seuil.
    2. Filtre financier  : verdict de la variante choisie (déjà calculé).
    Une donnée manquante ne vaut jamais « conforme » : l'entreprise est « à vérifier ».
    """
    r = d.copy()
    r["z_max"] = r[COLS_Z].max(axis=1)
    r["categorie_max"] = r[COLS_Z].idxmax(axis=1).str.removeprefix("z_")
    exclue = r["z_max"] >= seuil
    r["activite"] = r["categorie_max"].map(CATEGORIES).where(exclue, "Aucune")
    r["ratios"] = r[f"v_{variante}"].fillna("indetermine")

    table = {(False, "conforme"): "S1", (True, "conforme"): "S2",
             (False, "non_conforme"): "S3", (True, "non_conforme"): "S4",
             (False, "indetermine"): "S5", (True, "indetermine"): "S6"}
    r["situation"] = [table[(bool(e), f)] for e, f in zip(exclue, r["ratios"])]
    r["decision"] = r["situation"].map({"S1": "CONFORME", "S5": "À VÉRIFIER"}).fillna("EXCLUE")
    return r


# ------------------------------------------------------------------------------------------
# Petites fonctions d'affichage
# ------------------------------------------------------------------------------------------
def nombre(x, decimales=0):
    """1234.5 -> « 1 234,5 » (écriture française)."""
    return f"{x:,.{decimales}f}".replace(",", " ").replace(".", ",")


def pourcent(x):
    return "n. d." if pd.isna(x) else nombre(100 * x, 1) + " %"


def millions(x):
    return "n. d." if pd.isna(x) else nombre(x / 1e6, 1 if abs(x) < 1e8 else 0) + " M$"


def mot(decision):
    return DECISIONS[decision][0]


def etiquette(decision, texte=None):
    """Étiquette colorée (syntaxe Markdown de Streamlit)."""
    return f":{DECISIONS[decision][2]}-badge[{texte or mot(decision)}]"


def colorer(t, colonnes):
    """Fond clair derrière la décision dans les tableaux."""
    fonds = {d[0]: f"background-color: {d[3]}" for d in DECISIONS.values()}
    return t.style.map(lambda v: fonds.get(v, ""), subset=colonnes)


def mise_en_forme(fig, hauteur, **options):
    fig.update_xaxes(tickfont=dict(size=14))
    fig.update_yaxes(tickfont=dict(size=14))
    fig.update_layout(height=hauteur, margin=dict(l=8, r=8, t=8, b=8), plot_bgcolor="white",
                      font=dict(color=ENCRE, size=14), showlegend=False,
                      hoverlabel=dict(bgcolor="white", font_color=ENCRE), **options)
    return fig


def afficher(fig, cle):
    st.plotly_chart(fig, width="stretch", key=cle, config={"displayModeBar": False})


def barres(noms, valeurs, couleurs, cle, survol=None):
    """Barres horizontales triées telles que fournies, valeur écrite au bout."""
    etiquettes = ["<br>".join(wrap(n, 34)) for n in noms]     # noms longs sur deux lignes : place pour les barres
    fig = go.Figure(go.Bar(
        x=valeurs, y=etiquettes, orientation="h", marker=dict(color=couleurs, cornerradius=4), width=0.6,
        text=[nombre(v) for v in valeurs], textposition="outside", cliponaxis=False,
        customdata=survol if survol is not None else noms, hovertemplate="%{customdata}<extra></extra>"))
    fig.update_xaxes(visible=False, range=[0, max(max(valeurs), 1) * 1.25], fixedrange=True)
    fig.update_yaxes(autorange="reversed", automargin=True, title=None, fixedrange=True, ticksuffix="  ")
    afficher(mise_en_forme(fig, 46 * len(noms) + 20), cle)


def tableau(r, cle):
    t = pd.DataFrame({
        "Entreprise": r["entreprise"], "Ticker": r["ticker"], "Décision": r["decision"].map(mot),
        "Activité détectée": r["activite"], "Ratios": r["ratios"].map(RATIOS_FR),
        "Dette / capi.": 100 * r["r1"], "Trésorerie / capi.": 100 * r["r2"],
        "Intérêts / CA": 100 * r["r3"], "Groupe d'activité": r["groupe"]})
    pct = st.column_config.NumberColumn(format="%.1f %%")
    st.dataframe(colorer(t, ["Décision"]), hide_index=True, width="stretch", key=cle, placeholder="n. d.",
                 column_config={c: pct for c in ["Dette / capi.", "Trésorerie / capi.", "Intérêts / CA"]})


def note_provisoire():
    st.caption("Résultat **provisoire** : le seuil du filtre d'activité vient d'un corpus de test synthétique, "
               "il reste à le régler sur de vraies entreprises annotées à la main.")


# ------------------------------------------------------------------------------------------
# Page 1 : vue d'ensemble
# ------------------------------------------------------------------------------------------
def page_ensemble():
    r = decider(D, SEUIL_PROJET, "AAOIFI_SS21")
    n = r["decision"].value_counts()

    st.title("Quelles entreprises passent le filtre ?")
    st.markdown("On lit le rapport annuel de chaque entreprise pour repérer une **activité interdite**, on contrôle "
                "ses **ratios financiers**, puis on ne garde que celles qui passent **les deux filtres**.")

    c = st.columns(4)
    c[0].metric("Entreprises analysées", len(r), border=True)
    c[1].metric(etiquette("CONFORME", "Conformes"), int(n["CONFORME"]), border=True)
    c[2].metric(etiquette("EXCLUE", "Exclues"), int(n["EXCLUE"]), border=True)
    c[3].metric(etiquette("À VÉRIFIER"), int(n["À VÉRIFIER"]), border=True)
    note_provisoire()

    gauche, droite = st.columns([3, 2], gap="large")
    with gauche:
        st.subheader("Pourquoi cette décision ?")
        ordre = ["S1", "S3", "S4", "S6", "S2", "S5"]
        dec = r.drop_duplicates("situation").set_index("situation")["decision"]
        vc = r["situation"].value_counts()
        noms = [SITUATIONS[s] for s in ordre]
        barres(noms, [int(vc[s]) for s in ordre], [DECISIONS[dec[s]][1] for s in ordre], "situations",
               [f"{DECISIONS[dec[s]][0]} : {vc[s]} entreprises<br>{SITUATIONS[s]}" for s in ordre])
        st.markdown(" ".join(etiquette(d) for d in DECISIONS))
    with droite:
        st.subheader("Activités détectées")
        a = r.loc[r["activite"] != "Aucune", "activite"].value_counts()
        barres(list(a.index), [int(v) for v in a], BLEU, "activites",
               [f"{k} : {v} entreprises signalées" for k, v in a.items()])
        st.caption(f"{int(a.sum())} entreprises signalées, chacune comptée dans sa catégorie la plus forte. "
                   "Certaines sont de fausses alertes.")

    passe = int((r["ratios"] == "conforme").sum())
    st.info(f"**Ce que le texte apporte :** {passe} entreprises ont de bons ratios, mais seulement "
            f"{n['CONFORME']} restent après la lecture de leur activité. Les ratios seuls auraient laissé passer "
            f"{passe - n['CONFORME']} entreprises signalées, comme Brown-Forman (spiritueux).")

    st.subheader("Toutes les entreprises")
    choix = st.pills("Décision", list(DECISIONS), format_func=mot, default="CONFORME", key="filtre_decision")
    vue = r if choix is None else r[r["decision"] == choix]
    st.caption(f"{len(vue)} entreprises. Clique sur un titre de colonne pour trier.")
    tableau(vue, "table_ensemble")


# ------------------------------------------------------------------------------------------
# Page 2 : une entreprise
# ------------------------------------------------------------------------------------------
def choisir_demo(cik):
    st.session_state["entreprise"] = cik


def carte_ratio(col, titre, formule, valeur, plafond, passe):
    with col.container(border=True):
        st.markdown(f"**{titre}**")
        st.markdown(f"## {pourcent(valeur)}")
        if pd.isna(valeur):
            verdict = ":orange-badge[Non calculable] donnée absente"
        else:
            verdict = (":green-badge[Respecté]" if passe else ":red-badge[Dépassé]") + f" plafond de {plafond} %"
        st.markdown(verdict)
        st.caption(formule)


def page_entreprise():
    r = decider(D, SEUIL_PROJET, "AAOIFI_SS21").set_index("cik")
    st.title("Pourquoi cette entreprise ?")
    st.session_state.setdefault("entreprise", 14693)

    st.caption("Les cinq exemples de la présentation")
    for col, (cik, (nom, _)) in zip(st.columns(5), DEMO.items()):
        col.button(nom, key=f"demo_{cik}", on_click=choisir_demo, args=(cik,), width="stretch",
                   type="primary" if st.session_state["entreprise"] == cik else "secondary")
    cik = st.selectbox("Ou cherche une entreprise (nom ou ticker)", sorted(r.index, key=lambda i: r.at[i, "libelle"].upper()),
                       format_func=lambda i: r.at[i, "libelle"], key="entreprise")
    e = r.loc[cik]

    boite = {"CONFORME": st.success, "EXCLUE": st.error, "À VÉRIFIER": st.warning}[e["decision"]]
    boite(f"**{e['entreprise']} : {mot(e['decision']).lower()}.** {SITUATIONS[e['situation']]}.")
    if cik in DEMO:
        st.markdown(f"**Notre lecture :** {DEMO[cik][1]} *(avis de l'équipe, pas une sortie du modèle)*")

    st.subheader("Filtre 1 · L'activité, lue dans le rapport annuel")
    gauche, droite = st.columns(2, gap="large")
    with gauche:
        z = pd.Series({nom: e[f"z_{c}"] for c, nom in CATEGORIES.items()}).sort_values()
        couleurs = [DECISIONS["EXCLUE"][1] if v >= SEUIL_PROJET else GRIS for v in z]
        fig = go.Figure(go.Bar(
            x=z.values, y=list(z.index), orientation="h", width=0.55, marker=dict(color=couleurs, cornerradius=4),
            text=[nombre(v, 2) for v in z], textposition="outside", cliponaxis=False,
            hovertemplate="%{y} : z = %{text}<extra></extra>"))
        fig.add_vline(x=SEUIL_PROJET, line=dict(color=ENCRE, width=2, dash="dot"),
                      annotation_text="seuil 1,26", annotation_position="top")
        fig.update_xaxes(range=[min(z.min(), 0) - 0.7, max(z.max() * 1.2, 1.9)], title="Score (z-score)",
                         gridcolor=GRILLE, zerolinecolor="#c2c2c2", fixedrange=True)
        fig.update_yaxes(automargin=True, fixedrange=True, ticksuffix="  ")
        mise_en_forme(fig, 320).update_layout(margin=dict(t=30))
        afficher(fig, "scores")
        st.caption("0 = ressemblance moyenne avec cette catégorie parmi les 396 entreprises. En rouge : une barre qui "
                   "atteint le seuil, donc une activité signalée.")
    with droite:
        cat = e["categorie_max"]
        p = PASSAGES[(PASSAGES["cik"] == cik) & (PASSAGES["categorie"] == cat)].iloc[0]
        signale = e["z_max"] >= SEUIL_PROJET
        st.markdown(f"**Le passage le plus proche de « {CATEGORIES[cat].lower()} »** "
                    + ("(il déclenche l'alerte)" if signale else "(pas assez proche pour déclencher l'alerte)"))
        with st.container(border=True, height=260):
            st.text(p["texte"])
        dossier = str(e["accession"]).replace("-", "")
        st.caption(f"Extrait original en anglais, passage n° {p['passage']} de l'Item 1. "
                   f"[Rapport complet sur le site de la SEC](https://www.sec.gov/Archives/edgar/data/{cik}/{dossier}/)")

    st.subheader("Filtre 2 · Les ratios financiers (AAOIFI n° 21)")
    if pd.isna(e["market_cap"]) and pd.isna(e["total_assets"]):
        st.warning("Aucune donnée financière exploitable pour cette entreprise : les ratios ne sont pas calculables.")
        return
    c = st.columns(3)
    capi = millions(e["market_cap"])
    carte_ratio(c[0], "R1 · Dette", f"{millions(e['debt'])} de dette / {capi} de capitalisation", e["r1"], 30, e["pass_r1"])
    carte_ratio(c[1], "R2 · Trésorerie et placements", f"{millions(e['cash_inv'])} / {capi} de capitalisation",
                e["r2"], 30, e["pass_r2"])
    carte_ratio(c[2], "R3 · Revenus d'intérêts",
                f"{millions(e['interest_income'])} d'intérêts / {millions(e['revenue'])} de chiffre d'affaires",
                e["r3"], 5, e["pass_r3"])
    st.caption("Il suffit d'un plafond dépassé pour être non conforme. R3 ne compte que les intérêts : les autres "
               "revenus non permis ne sont pas publiés, c'est le filtre d'activité qui les surveille.")


# ------------------------------------------------------------------------------------------
# Page 3 : groupes d'activité
# ------------------------------------------------------------------------------------------
def page_groupes():
    r = decider(D, SEUIL_PROJET, "AAOIFI_SS21")
    st.title("25 groupes d'activité, trouvés sans étiquette")
    st.markdown("Chaque point est une entreprise. Deux points proches décrivent leur activité avec des **mots de sens "
                "proche**. L'algorithme (UMAP + HDBSCAN) n'a reçu aucun nom de secteur.")

    c1, c2 = st.columns([1, 2])
    mode = c1.selectbox("Mettre en avant", ["Un groupe", "Une décision", "Une activité détectée"])
    if mode == "Un groupe":
        tailles = r["cluster"].value_counts()
        valeur = c2.selectbox("Groupe", sorted(GROUPES, key=lambda g: (g == -1, GROUPES[g])),
                              index=sorted(GROUPES, key=lambda g: (g == -1, GROUPES[g])).index(16),
                              format_func=lambda g: f"{GROUPES[g]} ({tailles[g]})")
        actif, nom = r["cluster"] == valeur, GROUPES[valeur]
    elif mode == "Une décision":
        valeur = c2.selectbox("Décision", list(DECISIONS), format_func=mot)
        actif, nom = r["decision"] == valeur, DECISIONS[valeur][0]
    else:
        nom = c2.selectbox("Activité", list(CATEGORIES.values()))
        actif = r["activite"] == nom

    fig = go.Figure()
    for masque, couleur, taille, opacite in [(~actif, GRIS, 8, 0.7), (actif, BLEU, 12, 1)]:
        s = r[masque]
        fig.add_scatter(x=s["x"], y=s["y"], mode="markers", text=s["entreprise"],
                        customdata=s[["groupe", "activite"]].assign(d=s["decision"].map(mot)).to_numpy(),
                        marker=dict(color=couleur, size=taille, opacity=opacite, line=dict(color="white", width=1.5)),
                        hovertemplate="<b>%{text}</b><br>%{customdata[0]}<br>%{customdata[2]}"
                                      "<br>Activité détectée : %{customdata[1]}<extra></extra>")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.markdown(f":blue[●] **{nom}** : {int(actif.sum())} entreprises · :gray[●] les autres")
    afficher(mise_en_forme(fig, 540), "carte")
    st.caption("Survole un point pour voir l'entreprise. Les axes n'ont pas d'unité : seule la proximité compte.")

    if mode == "Un groupe" and valeur != -1:
        mots = SUJETS.set_index("cluster").at[valeur, "mots_cles"]
        st.markdown(f"**Mots caractéristiques :** {mots}")
    tableau(r[actif], "table_groupe")
    st.info("**Un groupe décrit une activité, pas un verdict.** Coca-Cola et Brown-Forman (spiritueux) sont dans le "
            "même groupe « Boissons ». C'est pour cela qu'on cherche ensuite l'activité interdite elle-même.")
    st.caption("7,6 % des entreprises (30) restent hors groupe. Selon les réglages, on obtient de 6 à 29 groupes. "
               "Noms des groupes donnés à la main.")


# ------------------------------------------------------------------------------------------
# Page 4 : changer les règles
# ------------------------------------------------------------------------------------------
def page_regles():
    st.title("Et si on changeait les règles ?")
    st.markdown("Déplace le seuil ou change de norme : la décision des 396 entreprises est recalculée en direct.")
    c1, c2 = st.columns(2, gap="large")
    seuil = c1.slider("Seuil du filtre d'activité (z-score)", 0.5, 3.0, SEUIL_PROJET, 0.01,
                      help="Plus il est bas, plus le filtre est sévère : il signale davantage d'entreprises.")
    c1.caption("Bas : on signale beaucoup, avec plus de fausses alertes. Haut : on risque de laisser passer "
               "une activité interdite. Choix du projet : 1,26.")
    variante = c2.selectbox("Norme pour les ratios financiers", list(VARIANTES), format_func=lambda v: VARIANTES[v])

    ref, r = decider(D, SEUIL_PROJET, "AAOIFI_SS21"), decider(D, seuil, variante)
    for col, d in zip(st.columns(3), DECISIONS):
        n, n0 = int((r["decision"] == d).sum()), int((ref["decision"] == d).sum())
        ecart = "identique au projet" if n == n0 else f"{n - n0:+d} par rapport au projet"
        col.metric(etiquette(d), n, ecart, delta_color="off", delta_arrow="off" if n == n0 else "auto", border=True)

    change = r["decision"] != ref["decision"]
    st.subheader(f"{int(change.sum())} décisions changent")
    if change.any():
        t = r[change]
        avant, apres = "Avec les règles du projet", "Avec tes règles"
        st.dataframe(colorer(pd.DataFrame({
            "Entreprise": t["entreprise"], avant: ref.loc[change, "decision"].map(mot),
            apres: t["decision"].map(mot), "Activité détectée": t["activite"],
            "Ratios": t["ratios"].map(RATIOS_FR), "Score maximal": t["z_max"]}), [avant, apres]),
            hide_index=True, width="stretch",
            column_config={"Score maximal": st.column_config.NumberColumn(format="%.2f")})
    else:
        st.caption("Tu es sur les règles du projet. Essaie un seuil de 2, ou la norme calculée sur l'actif total.")
    st.info("**À retenir :** la décision dépend de choix humains (seuil, norme). L'outil les rend visibles, "
            "il ne remplace pas un comité d'experts.")


# ------------------------------------------------------------------------------------------
# Page 5 : méthode et limites
# ------------------------------------------------------------------------------------------
def page_methode():
    st.title("Comment ça marche, et jusqu'où s'y fier")
    st.subheader("Le chemin d'une entreprise")
    etapes = [("1 · Lire", "Rapport annuel 10-K déposé à la SEC, section « Item 1 » : 29 396 passages pour 396 entreprises."),
              ("2 · Encoder", "Le modèle E5 multilingue transforme chaque passage en 768 nombres. Deux sens proches "
                              "donnent deux vecteurs proches."),
              ("3 · Comparer", "On compare chaque passage à des phrases décrivant l'activité interdite. On garde le "
                               "passage le plus proche."),
              ("4 · Calculer", "Trois ratios financiers face aux plafonds AAOIFI : 30 %, 30 % et 5 %."),
              ("5 · Décider", "Conforme seulement si les deux filtres disent oui. Donnée manquante : à vérifier.")]
    for col, (titre, texte) in zip(st.columns(5), etapes):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{titre}**")
            st.markdown(texte)

    st.subheader("Les phrases de recherche")
    cat = st.segmented_control("Catégorie", list(CATEGORIES), format_func=lambda c: CATEGORIES[c], default="alcool")
    for q in REQUETES.loc[REQUETES["categorie"] == (cat or "alcool"), "requete"]:
        st.markdown(f"- {q}")

    gauche, droite = st.columns(2, gap="large")
    with gauche:
        st.subheader("Le test, sur un corpus synthétique")
        st.markdown("390 entreprises **fictives**, dont on connaît la bonne réponse. Score F1 en validation croisée "
                    "sur 80 entreprises annotées (1 = parfait) :")
        st.table(pd.DataFrame({
            "Méthode": ["Hasard", "Requêtes + seuil", "Régression, E5", "Régression, TF-IDF", "SVM, E5"],
            "F1": ["0,64 ± 0,05", "0,95 ± 0,05", "0,94 ± 0,04", "0,94 ± 0,04", "0,95 ± 0,04"]}).set_index("Méthode"))
        st.caption("Les écarts entre les quatre méthodes sont plus petits que l'incertitude : pas de vainqueur. "
                   "Ces scores ne valent pas pour les vraies entreprises.")
    with droite:
        st.subheader("Les limites à connaître")
        r = decider(D, SEUIL_PROJET, "AAOIFI_SS21")
        verif = r[r["decision"] == "À VÉRIFIER"]
        r3 = int((verif["r1"].notna() & verif["r2"].notna() & verif["r3"].isna()).sum())
        sic = r[r["sic"] == "finance_a_interet"]
        ratees = int((sic["z_max"] < SEUIL_PROJET).sum())
        st.markdown(
            "- **Seuil provisoire.** Aucun score n'est encore mesuré sur de vraies entreprises : 80 restent à annoter.\n"
            f"- **Données manquantes.** Sur {len(verif)} dossiers à vérifier, {r3} le sont seulement parce que "
            "les revenus d'intérêts ou le chiffre d'affaires manquent.\n"
            "- **Fausses alertes.** « Gaming » désigne les casinos et les jeux vidéo : Microsoft est signalée à tort.\n"
            f"- **Oublis.** {ratees} des {len(sic)} banques de l'échantillon ne sont pas repérées par leur texte.\n"
            "- **Item 1 seul.** Les risques (Item 1A) et l'analyse de la direction (Item 7) ne sont pas lus.")

    st.divider()
    st.caption("Projet de Machine Learning · Mohamed Choukri et Abdellah Karrouchi · Décembre 2026. Sources : rapports "
               "10-K et données financières de la SEC, exercice 2025 ; capitalisation au 31/12/2025. Travail d'étudiants : "
               "ni un avis religieux, ni un conseil en investissement.")


# ------------------------------------------------------------------------------------------
# Navigation
# ------------------------------------------------------------------------------------------
st.set_page_config(page_title="Filtrage ESG et charia", layout="wide")
st.html("<style>.block-container {padding-top: 4.5rem;}</style>")   # moins de vide en haut, utile au projecteur
D, PASSAGES, SUJETS, REQUETES = charger()

st.navigation([
    st.Page(page_ensemble, title="Vue d'ensemble", default=True),
    st.Page(page_entreprise, title="Une entreprise", url_path="entreprise"),
    st.Page(page_groupes, title="Groupes d'activité", url_path="groupes"),
    st.Page(page_regles, title="Changer les règles", url_path="regles"),
    st.Page(page_methode, title="Méthode et limites", url_path="methode"),
], position="top").run()
