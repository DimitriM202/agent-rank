# Scénario de la vidéo de démo (2 minutes)

## Avant d'enregistrer

1. Lance le tableau de bord : `uv run streamlit run app.py`.
2. Ouvre ces 4 onglets dans ton navigateur, dans l'ordre. Chaque lien affiche directement la bonne vue :
   - Scène 2 : http://localhost:8501/?profil=consultant&onglet=Classement
   - Scène 3 : http://localhost:8501/?profil=consultant&onglet=Fiche+agent&agent=a08
   - Scène 4 : http://localhost:8501/?profil=consultant&onglet=Fiche+agent&agent=a13
   - Scène 5 : http://localhost:8501/?profil=consultant&onglet=Parc+d%27agents
3. Active « Ne pas déranger » (centre de contrôle du Mac) pour éviter les notifications.
4. Enregistre avec **Cmd + Maj + 5**, puis « Enregistrer la partie sélectionnée » : cadre la fenêtre du navigateur et coche ton micro dans « Options ».
5. Parle lentement : environ 300 mots en 2 minutes, c'est déjà dense.

## Les scènes

| Temps | À l'écran | Ce que tu dis |
|---|---|---|
| **0:00 – 0:15**<br>Le problème | Onglet Classement, en haut de page | « Avec Copilot, chacun crée ses agents IA en dix minutes. Résultat : des dizaines d'agents, et personne ne sait lesquels sont vraiment utiles, pour qui, ni lesquels font doublon. AgentRank répond à cette question. » |
| **0:15 – 0:45**<br>Le classement | Montre les 4 compteurs, puis le tableau. Descends au graphique « D'où vient chaque score ». Ouvre « Pondération du score » et bouge un curseur. | « Pour un profil, ici consultant, chaque agent reçoit un score sur 100. Ce n'est pas une note donnée au jugé : c'est la somme de quatre critères mesurés. Le temps gagné vient des tâches du profil, de leur fréquence et de leur durée. L'adéquation est jugée par Mistral Large en JSON structuré. La fiabilité est testée. L'usage réel vient de 30 jours de logs. Les poids sont réglables, et le classement suit. » |
| **0:45 – 1:15**<br>La preuve par le test | Fiche « Veille sectorielle ». Montre le score de fiabilité (38 %), puis descends au cas 1 : la demande, la réponse, l'avis du correcteur. | « Pour la fiabilité, Mistral génère des cas de test réalistes. L'agent y répond avec ses propres instructions, sur Mistral Small, puis Mistral Large corrige critère par critère. Ici, l'utilisateur fournit 800 millions d'euros selon Les Echos. L'agent répond 820 millions selon Xerfi, une source inventée. Sur 81 tests, près de la moitié des réponses obtiennent 2 sur 5 ou moins en exactitude, le plus souvent parce qu'elles inventent, y compris chez des agents dont les instructions l'interdisent. » |
| **1:15 – 1:30**<br>La pépite cachée | Fiche « Guides d'entretien » : recommandation, fiabilité 82 %, adoption 12 %. | « À l'inverse, cet agent est fiable à 82 %, mais seuls 12 % des consultants l'utilisent. AgentRank recommande de le faire connaître, pas de le supprimer. » |
| **1:30 – 1:50**<br>Le parc | Onglet Parc : les 4 compteurs, le tableau des heures, les groupes de doublons. | « À l'échelle du parc, les embeddings mistral-embed retrouvent les doublons : trois agents de résumé d'e-mails, par exemple. En appliquant les recommandations, on passe de 21 à 14 agents, et on gagne environ 29 heures par semaine pour les trois équipes. » |
| **1:50 – 2:00**<br>Conclusion | Reviens au classement. | « Des critères mesurables, des justifications vérifiables et des recommandations actionnables : c'est le genre d'outil qu'on peut livrer à un client en quelques semaines. Le code est sur GitHub. » |

## Si tu as 15 secondes de plus

Dans la barre latérale, passe de « Mistral » à « Hors-ligne ». Les heuristiques simples, à base de mots-clés, donnent un classement différent et des fiabilités sans aucun test réel. Ça montre ce qu'apporte une vraie évaluation par un modèle.
