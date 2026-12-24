# Filtrage ESG et conformité charia : le dashboard

Tableau de bord Streamlit du projet de Machine Learning de Mohamed Choukri et Abdellah Karrouchi.
Il montre, pour 396 entreprises cotées, la décision de deux filtres : l'**activité** lue dans le rapport
annuel 10-K, et les **ratios financiers** de la norme AAOIFI n° 21.

Résultats **provisoires** : le seuil du filtre d'activité vient d'un corpus de test synthétique. Travail
d'étudiants, ni avis religieux ni conseil en investissement.

## Lancer dans PyCharm

1. Ouvrir ce dossier dans PyCharm (**File > Open**).
2. Ouvrir le terminal intégré (**Alt + F12**) et installer les bibliothèques, une seule fois :

   ```
   python -m pip install streamlit plotly pandas pyarrow
   ```

3. Lancer l'application :

   ```
   python -m streamlit run streamlit_app.py
   ```

Le navigateur s'ouvre sur http://localhost:8501. Aucune connexion Internet n'est nécessaire une fois les
bibliothèques installées. Pour arrêter : **Ctrl + C** dans le terminal.

Le bouton vert **Run** de PyCharm ne convient pas ici : Streamlit se lance avec la commande ci-dessus.

## Les cinq pages

| Page | Ce qu'elle montre |
|---|---|
| Vue d'ensemble | Les décisions, leurs raisons et la liste des entreprises |
| Une entreprise | Le passage du rapport et les ratios qui expliquent une décision |
| Groupes d'activité | La carte des 25 groupes trouvés sans étiquette |
| Changer les règles | Les décisions recalculées avec un autre seuil ou une autre norme |
| Méthode et limites | Les étapes, le test sur corpus synthétique et les limites |

## Les données (`data/`)

- `entreprises.parquet` : une ligne par entreprise (scores, ratios, groupe, position sur la carte).
- `passages.parquet` : pour chaque entreprise et chaque catégorie, le passage le plus proche.
- `groupes.csv` : mots caractéristiques des groupes.
- `requetes.csv` : phrases qui décrivent les activités recherchées.

Sources : rapports 10-K et données financières publiées par la SEC, exercice 2025 ; capitalisation au 31/12/2025.
