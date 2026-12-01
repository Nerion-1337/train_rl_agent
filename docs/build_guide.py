"""Génère docs/guide_complet_eagle1.pdf : guide pédagogique de tout le projet.

Chaque exercice et la mission sont présentés avec leurs fichiers, les notions vulgarisées et des exemples chiffrés.
Lancement (dans le container, après build_report.py qui produit les figures de résultats) :
    python docs/build_guide.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pdf_style import BLUE, ORANGE, P, bullets, code, figure, footer, table
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import CondPageBreak, PageBreak, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIG = ROOT / "results", ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "guide_complet_eagle1.pdf"

# --- Données (relues dans results/ : le guide suit un éventuel réentraînement) -------------------------------
exps = {}
for f in sorted((RESULTS / "experiments").glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    exps[d["name"]] = d
prod = json.loads((ROOT / "models" / "eagle1_best.json").read_text(encoding="utf-8"))
final_eval = json.loads((RESULTS / "final_evaluation.json").read_text(encoding="utf-8"))
nominal, windy = np.array(final_eval["nominal_rewards"]), np.array(final_eval["wind_rewards"])


def r(name, key="mean_reward"):
    return f"{exps[name][key]:.0f}"


def rs(name):
    return f"{exps[name]['mean_reward']:.0f} ± {exps[name]['std_reward']:.0f}"


# --- Schémas pédagogiques --------------------------------------------------------------------------------
def box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="#1f3a68",
                                lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, text="", rad=0.0, fs=8, offset=(0, 0)):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#1f3a68",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, ha="center", va="center",
                fontsize=fs, color="#1f3a68")


fig, ax = plt.subplots(figsize=(7.5, 2.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 3.2); ax.axis("off")
box(ax, 0.3, 1.0, 2.6, 1.2, "AGENT\n(le pilote)\npolitique π", "#eef3fb", 10)
box(ax, 7.1, 1.0, 2.6, 1.2, "ENVIRONNEMENT\n(la Lune, la physique)", "#fdf0e6", 10)
arrow(ax, (2.9, 1.95), (7.1, 1.95), "action aₜ  (ex. « moteur principal »)", rad=-0.25, offset=(0, 0.75))
arrow(ax, (7.1, 1.25), (2.9, 1.25), "nouvel état sₜ₊₁ (8 mesures) + récompense rₜ₊₁ (ex. +2,4)", rad=-0.25,
      offset=(0, -0.75))
fig.tight_layout(); fig.savefig(FIG / "guide_boucle.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.set_xlim(0, 12); ax.set_ylim(0, 5.4); ax.axis("off")
box(ax, 0.2, 4.0, 2.6, 1.0, "Navigateur\n(vous)", "#f4f4f5")
box(ax, 3.6, 4.2, 3.0, 0.9, "GUI Streamlit :8501\ngui.py", "#eef3fb", 8)
box(ax, 3.6, 3.0, 3.0, 0.9, "Tableau de bord :8502\ndashboard.py", "#eef3fb", 8)
box(ax, 7.8, 3.4, 3.8, 1.3, "API FastAPI :8000\napi.py — TOUTE la logique RL", "#fdf0e6", 8)
box(ax, 7.8, 1.6, 1.8, 1.0, "Modèle\neagle1_best.zip", "#e9f5ec", 7.5)
box(ax, 9.8, 1.6, 1.8, 1.0, "SQLite\neagle1.db", "#e9f5ec", 7.5)
box(ax, 0.2, 0.2, 3.4, 1.2, "JupyterLab :8888\nnotebooks + train.py", "#eef3fb", 8)
box(ax, 4.4, 0.2, 2.8, 1.2, "TensorBoard :6006\ncourbes", "#eef3fb", 8)
arrow(ax, (2.8, 4.6), (3.6, 4.65)); arrow(ax, (2.8, 4.3), (3.6, 3.45))
arrow(ax, (6.6, 4.65), (7.8, 4.25), "HTTP", offset=(0, 0.25)); arrow(ax, (6.6, 3.45), (7.8, 3.8))
arrow(ax, (8.7, 3.4), (8.7, 2.6)); arrow(ax, (10.7, 3.4), (10.7, 2.6))
arrow(ax, (1.9, 1.4), (7.8, 2.1), "entraînement → models/", offset=(0.3, 0.25))
arrow(ax, (3.6, 0.8), (4.4, 0.8), "logs/", offset=(0, 0.2))
ax.text(6.0, 5.25, "Un seul container Docker (image eagle1-autopilot), 5 services lancés par docker compose",
        ha="center", fontsize=8.5, style="italic", color="#6b7280")
fig.tight_layout(); fig.savefig(FIG / "guide_architecture.png"); plt.close(fig)

ep = np.arange(20_000)
fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.6))
axes[0].plot(ep, 0.01 + 0.99 * np.exp(-0.0005 * ep), c=ORANGE)
axes[0].set_title("ε au fil des épisodes (exercice 2)"); axes[0].set_xlabel("épisode"); axes[0].set_ylabel("ε")
for e, lab, dx, dy in ((0, "début : 100 % de hasard", 2500, -0.1), (2000, "épisode 2 000 : 38 %", 2500, 0.12),
                       (10000, "épisode 10 000 : 1 %", 1000, 0.25)):
    v = 0.01 + 0.99 * np.exp(-0.0005 * e)
    axes[0].annotate(lab, (e, v), xytext=(e + dx, v + dy), fontsize=7, arrowprops=dict(arrowstyle="-", lw=.6))
k = np.arange(0, 60)
for g, c in ((0.9, BLUE), (0.99, ORANGE), (0.999, "#55a868")):
    axes[1].plot(k, g ** k, label=f"γ = {g}", c=c)
axes[1].set_title("Poids d'une récompense reçue dans k pas"); axes[1].set_xlabel("k (pas dans le futur)")
axes[1].set_ylabel("γ^k"); axes[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "guide_epsilon_gamma.png"); plt.close(fig)

# --- Contenu ---------------------------------------------------------------------------------------------
story = []
A = story.append

# Page de titre
A(Spacer(1, 3.2 * cm))
A(P("Eagle-1", "title"))
A(P("Guide complet du projet", "subtitle"))
A(P("Les trois exercices, la mission finale, chaque fichier du dépôt et les notions de l'apprentissage par "
    "renforcement expliquées simplement, avec des exemples concrets", "subtitle"))
A(Spacer(1, 1 * cm))
if (FIG / "lunar.png").exists():
    A(figure(FIG / "lunar.png", 10))
A(Spacer(1, 0.8 * cm))
A(table([["Partie", "Contenu"],
         ["1. L'apprentissage par renforcement en 10 minutes", "Les idées de base, avec des analogies du quotidien"],
         ["2. L'organisation du projet", "Docker, uv, l'arborescence, à quoi sert chaque fichier"],
         ["3. Exercice 1 — CartPole", "La boucle observation → action → récompense"],
         ["4. Exercice 2 — FrozenLake", "Le Q-learning et sa table de décision"],
         ["5. Exercice 3 — DQN", "Remplacer la table par un réseau de neurones"],
         ["6. La mission Eagle-1", "Choisir, régler, évaluer et déployer un pilote automatique"],
         ["7. Le prototype logiciel", "API, GUI, tableau de bord, vidéo, tests, intégration continue"],
         ["8. Lire et interpréter les résultats", "Les indicateurs, les pièges, les résultats qui comptent"],
         ["9. Glossaire illustré", "Tous les termes techniques, avec un exemple pour chacun"],
         ["10. Aide-mémoire", "Les commandes pour tout relancer"]], [6.5, 9.5]))
A(PageBreak())

# ============================== 1. RL en 10 minutes ==============================
A(P("1. L'apprentissage par renforcement en 10 minutes", "h1"))
A(P("L'idée en une phrase", "h2"))
A(P("L'<b>apprentissage par renforcement</b> (en anglais <i>Reinforcement Learning</i>, RL) consiste à apprendre "
    "à un programme à prendre des décisions <b>par essais et erreurs</b>, en le récompensant quand il fait bien et "
    "en le pénalisant quand il fait mal. Personne ne lui montre la bonne réponse : il doit la découvrir."))
A(P("<b>Analogie</b> : c'est ainsi qu'on dresse un chien. On ne lui explique pas comment s'asseoir ; on lui donne "
    "une friandise quand il s'assoit. Après des dizaines d'essais, il a compris quel comportement rapporte. Notre "
    "pilote automatique a fait la même chose… en 2 millions d'essais, et avec des points au lieu de friandises.",
    "box"))
A(P("La boucle fondamentale", "h2"))
A(figure(FIG / "guide_boucle.png", 14))
A(P("À chaque instant (un <b>pas</b>, ou <i>timestep</i>), l'<b>agent</b> regarde l'<b>état</b> du monde, choisit "
    "une <b>action</b>, et l'<b>environnement</b> lui renvoie le nouvel état et une <b>récompense</b> (un nombre). "
    "Une partie complète, du départ jusqu'à la fin, s'appelle un <b>épisode</b>. Tout le projet — exercices et "
    "mission — repose sur cette boucle."))
A(table([["Mot", "Signification simple", "Exemple dans la mission Eagle-1"],
         ["Agent", "Celui qui décide", "Le pilote automatique (un réseau de neurones)"],
         ["Environnement", "Le monde dans lequel il agit", "Le simulateur LunarLander : gravité, terrain, moteurs"],
         ["État (observation)", "Ce que l'agent voit à un instant", "8 nombres : position, vitesse, angle, jambes posées…"],
         ["Action", "Ce que l'agent peut faire", "4 choix : rien, moteur gauche, moteur principal, moteur droit"],
         ["Récompense", "La note immédiate de l'action", "+10 quand une jambe touche le sol, −0,3 par pas de moteur principal"],
         ["Épisode", "Une partie complète", "De l'apparition du module jusqu'à l'atterrissage ou au crash"],
         ["Politique", "La stratégie : quoi faire dans chaque situation", "« Si je tombe vite, j'allume le moteur principal »"]],
        [3, 5.5, 7.5]))
A(P("Trois idées qui reviennent partout", "h2"))
A(P("<b>1. Le futur compte, mais un peu moins que le présent (γ, « gamma »).</b> L'agent ne cherche pas la meilleure "
    "récompense immédiate, mais le meilleur <b>total</b> sur toute la partie, appelé le <b>retour</b>. Les "
    "récompenses lointaines sont multipliées par γ à chaque pas d'éloignement. <i>Exemple</i> : avec γ = 0,9, un "
    "bonus de 100 points obtenu dans 3 pas ne « vaut » aujourd'hui que 100 × 0,9 × 0,9 × 0,9 = <b>72,9</b>. "
    "Avec γ = 0,999, il vaut encore 99,7 : l'agent est très prévoyant. C'est pour cela que la mission utilise "
    "γ = 0,999 : le gros bonus (+100) de l'atterrissage arrive à la toute fin de la partie."))
A(P("<b>2. Explorer ou exploiter ?</b> Pour découvrir de bonnes actions, l'agent doit parfois en essayer de "
    "nouvelles (<b>explorer</b>) ; pour marquer des points, il doit utiliser ce qu'il sait déjà (<b>exploiter</b>). "
    "<i>Exemple du quotidien</i> : retourner dans votre restaurant préféré (exploiter) ou tester le nouveau "
    "(explorer) ? Si vous n'explorez jamais, vous ne trouverez pas mieux ; si vous explorez toujours, vous mangez "
    "souvent mal. La stratégie <b>ε-greedy</b> tranche au hasard : avec une probabilité ε (« epsilon ») on explore, "
    "sinon on exploite ; ε diminue au fil de l'apprentissage."))
A(figure(FIG / "guide_epsilon_gamma.png", 16, "À gauche : l'exploration diminue au fil de l'entraînement. À droite : "
                                              "plus γ est proche de 1, plus les récompenses lointaines comptent."))
A(P("<b>3. Apprendre la valeur des choses.</b> Beaucoup d'algorithmes apprennent une <b>fonction de valeur</b> "
    "Q(s, a) : « combien de points vais-je gagner au total si je fais l'action a dans la situation s, puis que je "
    "joue bien ? ». Une fois Q connue, décider est facile : on choisit l'action de plus grande valeur. Toute la "
    "difficulté est d'estimer Q à partir de l'expérience — c'est le sujet des exercices 2 et 3."))
A(P("RL, apprentissage supervisé : quelle différence ?", "h2"))
A(table([["", "Apprentissage supervisé", "Apprentissage par renforcement"],
         ["Données", "Des exemples avec la bonne réponse (photo → « chat »)", "Aucune bonne réponse : seulement une note"],
         ["Retour", "Immédiat et exact", "Souvent retardé (le +100 arrive en fin de partie)"],
         ["Qui crée les données ?", "Un humain, à l'avance", "L'agent lui-même, en jouant"],
         ["Exemple", "Reconnaître un chiffre manuscrit", "Apprendre à poser un module lunaire"]], [3, 6.5, 6.5]))
A(CondPageBreak(9 * cm))

# ============================== 2. Organisation ==============================
A(P("2. L'organisation du projet", "h1"))
A(P("Pourquoi Docker et uv ?", "h2"))
A(P("<b>Docker</b> fabrique une « boîte » (un <b>container</b>) qui contient Python, toutes les bibliothèques et "
    "le code, toujours dans les mêmes versions. <i>Analogie</i> : au lieu de donner une recette en espérant que "
    "chacun ait les mêmes ingrédients, on livre la cuisine entière. Le projet fonctionne donc à l'identique sur "
    "n'importe quel ordinateur, et sur les serveurs de GitHub."))
story += bullets([
    "<b>Dockerfile</b> : la recette de la boîte (Python 3.11, outils système pour Box2D et la vidéo, puis "
    "installation des bibliothèques).",
    "<b>docker-compose.yml</b> : lance 5 <b>services</b> à partir de la même image — JupyterLab, TensorBoard, l'API, "
    "le GUI et le tableau de bord — avec <font name='DejaVuMono'>restart: unless-stopped</font> pour qu'ils "
    "redémarrent tout seuls avec Docker.",
    "<b>uv</b> : le gestionnaire de paquets Python (un « pip » très rapide). Il lit <b>pyproject.toml</b> (la liste "
    "des bibliothèques voulues) et <b>uv.lock</b> (les versions exactes figées) pour créer un <b>environnement "
    "virtuel</b> (venv) dans <font name='DejaVuMono'>/opt/venv</font>, à l'intérieur du container.",
    "<b>.env</b> : les réglages modifiables (ports, mot de passe de JupyterLab). <b>.dockerignore</b> / "
    "<b>.gitignore</b> : ce qu'il ne faut pas copier dans l'image / dans Git (logs, fichiers temporaires).",
])
A(P("Le dossier, fichier par fichier", "h2"))
A(table([["Dossier / fichier", "Rôle"],
         ["contexte/", "L'énoncé : consignes des 3 exercices, de la mission et des livrables, brief PDF"],
         ["notebooks/exercice_1_cartpole_bases.ipynb", "Exercice 1 : découvrir un environnement et un agent aléatoire"],
         ["notebooks/exercice_2_qlearning_frozenlake.ipynb", "Exercice 2 : Q-learning avec une table"],
         ["notebooks/exercice_3_dqn_cartpole.ipynb", "Exercice 3 : DQN codé à la main puis avec Stable-Baselines3"],
         ["notebooks/mission_eagle1_lunarlander.ipynb", "La mission : démarche complète, résultats, analyses"],
         ["notebooks/rl_viz.py", "Outils d'aperçu visuel partagés : animations GIF et graphiques 3D"],
         ["eagle1/core.py", "Briques communes : créer l'environnement, charger le modèle, jouer et enregistrer une partie"],
         ["eagle1/train.py", "Les 16 expériences d'entraînement, leur évaluation et le choix du modèle"],
         ["eagle1/api.py", "L'API web : le pilote répond aux requêtes (toute la logique RL est ici)"],
         ["eagle1/gui.py", "Interface graphique : regarder une partie jouée par le pilote"],
         ["eagle1/dashboard.py", "Tableau de bord : performances, décisions de l'IA, expériences"],
         ["eagle1/video.py", "Fabrique la vidéo de démonstration de 25 s (et un GIF)"],
         ["eagle1/package.py", "Prépare le zip de dépôt avec les noms de fichiers demandés"],
         ["tests/test_api.py", "Tests automatiques de l'API, dont le critère « moyenne ≥ 200 »"],
         [".github/workflows/ci.yml", "Intégration continue : GitHub rejoue tests et notebooks à chaque envoi"],
         ["models/", "Modèles entraînés (.zip) : dqn_cartpole (ex. 3), eagle1_best (production), experiments/"],
         ["results/", "Résultats chiffrés : une fiche JSON par expérience, courbes, évaluation finale, base SQLite"],
         ["media/", "Animations GIF, graphiques 3D interactifs (.html) et vidéo .mp4"],
         ["docs/", "Rapport, ce guide, et les scripts qui les génèrent (build_report.py, build_guide.py)"],
         ["logs/", "Journaux TensorBoard des entraînements (non versionnés : trop volumineux)"],
         ["graphify-out/", "Graphe de connaissances du code produit par graphify (250 nœuds)"]], [6.8, 9.2]))
A(P("<b>Où mettre les mains ?</b> Pour comprendre, lisez les notebooks dans l'ordre. Pour rejouer ou modifier "
    "l'entraînement, c'est <font name='DejaVuMono'>eagle1/train.py</font>. Pour utiliser le pilote, ouvrez le GUI ou "
    "le tableau de bord dans le navigateur.", "box"))
A(CondPageBreak(9 * cm))

# ============================== 3. Exercice 1 ==============================
A(P("3. Exercice 1 — Les blocs de construction (CartPole)", "h1"))
A(Table([[figure(FIG / "cartpole.png", 5.5),
          P("<b>Le jeu</b> : un chariot porte un bâton dressé à la verticale. On peut pousser le chariot à gauche ou "
            "à droite ; il faut empêcher le bâton de tomber. Chaque pas où il tient debout rapporte +1, et la "
            "partie s'arrête au bout de 500 pas au maximum.<br/><br/><b>Objectif de l'exercice</b> : apprendre à "
            "manipuler un environnement Gymnasium et écrire la boucle d'interaction, avec un agent qui joue "
            "<b>au hasard</b>.<br/><br/><b>Fichiers</b> : <font name='DejaVuMono'>notebooks/exercice_1_cartpole_bases"
            ".ipynb</font>, aperçus produits par <font name='DejaVuMono'>rl_viz.py</font> dans "
            "<font name='DejaVuMono'>media/ex1_*</font>.")]],
        colWidths=[6 * cm, 10 * cm], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]))
A(P("Étape 1 — Ce que l'agent voit et ce qu'il peut faire", "h2"))
A(P("Gymnasium décrit chaque environnement par deux <b>espaces</b> :"))
A(table([["Espace", "Type", "Contenu", "Exemple tiré avec .sample()"],
         ["Observation", "Box(4) : 4 nombres réels (continu)", "position du chariot, sa vitesse, angle du bâton, "
                                                                "vitesse de rotation", "[0,02 ; −0,15 ; 0,03 ; 0,21]"],
         ["Action", "Discrete(2) : 2 choix (discret)", "0 = pousser à gauche, 1 = pousser à droite", "1"]],
        [2.4, 4.2, 5.6, 3.8]))
A(P("<b>Pourquoi c'est important</b> : <i>Box</i> veut dire « continu » (une infinité de valeurs possibles, comme "
    "un thermomètre), <i>Discrete</i> veut dire « un nombre fini de choix » (comme les boutons d'un ascenseur). Cette "
    "distinction décide des algorithmes utilisables : une table ne peut pas lister une infinité d'états "
    "(exercice 3), et DQN ne sait choisir que parmi des actions discrètes (mission)."))
A(P("Étape 2 — La boucle d'interaction", "h2"))
A(code("""
for episode in range(10):                      # 10 parties
    observation, info = env.reset()            # remise à zéro : premier état
    total_reward, terminated, truncated = 0, False, False
    while not (terminated or truncated):       # tant que la partie n'est pas finie
        action = env.action_space.sample()     # agent aléatoire
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward                 # on cumule les points
    print(episode, total_reward)
env.close()
"""))
story += bullets([
    "<b>reset()</b> remet le jeu au départ et renvoie la première observation.",
    "<b>step(action)</b> fait avancer le monde d'un pas et renvoie 5 valeurs : nouvel état, récompense, "
    "<b>terminated</b> (fin « naturelle » : le bâton est tombé), <b>truncated</b> (fin « administrative » : la "
    "limite de 500 pas est atteinte), et des informations annexes.",
    "Il faut remettre <font name='DejaVuMono'>total_reward</font> à zéro <b>à chaque épisode</b>, sinon les scores "
    "s'additionnent d'une partie à l'autre (piège signalé par l'énoncé).",
])
A(P("Résultat et interprétation", "h2"))
A(P("L'agent aléatoire tient en moyenne <b>22,7 ± 10,5 pas sur 500</b>. C'est le <b>point zéro</b> : toute "
    "méthode d'apprentissage devra faire mieux. Les <b>trajectoires 3D</b> "
    "(<font name='DejaVuMono'>media/ex1_trajectoires_3d.html</font>, à faire pivoter à la souris) montrent chaque "
    "partie comme une courbe dans l'espace position / angle / vitesse angulaire : elles s'échappent toutes très vite "
    "le long de l'axe de l'angle — personne ne corrige la chute."))
A(P("<b>À retenir</b> : on sait maintenant dialoguer avec un environnement. Il manque l'essentiel : un agent qui "
    "<b>apprend</b> de ses récompenses.", "box"))
A(CondPageBreak(9 * cm))

# ============================== 4. Exercice 2 ==============================
A(P("4. Exercice 2 — Le Q-learning et sa table de décision (FrozenLake)", "h1"))
A(Table([[figure(FIG / "frozenlake.png", 4.5),
          P("<b>Le jeu</b> : un lac gelé de 4 × 4 cases. Le personnage part en haut à gauche (S) et doit atteindre le "
            "cadeau (G) en bas à droite sans tomber dans un trou (H). Il ne reçoit <b>qu'une seule récompense</b> : "
            "1 s'il atteint le cadeau, 0 sinon. Et la glace est <b>glissante</b> : l'action voulue n'est exécutée "
            "qu'une fois sur trois ; sinon le personnage glisse sur le côté.<br/><br/><b>Objectif</b> : "
            "programmer de zéro le Q-learning.<br/><br/><b>Fichiers</b> : "
            "<font name='DejaVuMono'>notebooks/exercice_2_qlearning_frozenlake.ipynb</font>, "
            "<font name='DejaVuMono'>media/ex2_frozenlake_agent.gif</font> et "
            "<font name='DejaVuMono'>media/ex2_valeurs_3d.html</font>.")]],
        colWidths=[5 * cm, 11 * cm], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]))
A(P("La Q-table : un carnet de notes", "h2"))
A(P("Il y a 16 cases (états) et 4 actions (gauche, bas, droite, haut). La <b>Q-table</b> est un tableau de "
    "16 lignes × 4 colonnes : la case [s, a] contient la note de l'action a dans l'état s, c'est-à-dire l'estimation "
    "de « mes chances d'arriver au cadeau si je fais a ici ». Au départ, on ne sait rien : tout vaut 0 "
    "(<font name='DejaVuMono'>np.zeros((16, 4))</font>). Pour décider, l'agent lit la ligne de sa case et prend la "
    "meilleure note."))
A(P("L'équation de Bellman, pas à pas", "h2"))
A(P("Après chaque action, on corrige la note avec la formule du Q-learning :"))
A(code("Q[s, a]  ←  Q[s, a]  +  α × ( r  +  γ × max Q[s', ·]  −  Q[s, a] )"))
A(P("En français : « nouvelle note = ancienne note + un petit pas (α) vers ce que je viens d'observer ». Ce que "
    "j'observe, c'est la récompense immédiate r, plus la meilleure note de la case où j'arrive (s'), un peu "
    "dévaluée par γ. <b>Exemple chiffré</b> : je suis sur la case 14, juste à gauche du cadeau, et Q[14, droite] "
    "vaut 0,50. Je vais à droite, j'atteins le cadeau : r = 1, et la partie s'arrête (pas de futur). Avec α = 0,1 :"))
A(code("Q[14, droite] ← 0,50 + 0,1 × (1 + 0 − 0,50) = 0,55"))
A(P("La note monte un peu. Plus tard, depuis la case 13, aller à droite mène à la case 14, dont la meilleure note "
    "est 0,55 : Q[13, droite] monte à son tour. Ainsi, <b>la valeur du cadeau se propage en arrière</b>, case par "
    "case, jusqu'au départ. C'est le <b>bootstrapping</b> : une estimation s'appuie sur une autre estimation."))
A(table([["Hyperparamètre", "Valeur", "Rôle, en clair"],
         ["Épisodes", "20 000", "Nombre de parties d'entraînement"],
         ["α (learning rate)", "0,1", "Taille du pas de correction : 10 % de l'écart à chaque fois"],
         ["γ (discount factor)", "0,99", "Le cadeau n'arrive qu'à la fin : on valorise fortement le futur"],
         ["ε (epsilon)", "1 → 0,01", "Décroissance exponentielle : 100 % de hasard au début, 1 % à la fin"],
         ["Pas max par épisode", "100", "Évite les parties infinies"]], [4, 2.5, 9.5]))
A(P("Résultat et interprétation", "h2"))
A(P("Évaluée sur 100 parties <b>sans exploration</b> (toujours la meilleure note) et sur des graines jamais vues, "
    "la politique apprise réussit <b>66 %</b> du temps. Cela peut sembler faible, mais à cause de la glace "
    "glissante, <b>même la politique parfaite ne dépasse pas environ 74 %</b> : on est proche de l'optimum. La "
    "politique trouvée est prudente : elle longe les bords et « pousse contre les murs », car un mur empêche de "
    "glisser dans un trou. Le <b>paysage de valeur 3D</b> (<font name='DejaVuMono'>media/ex2_valeurs_3d.html</font>) "
    "montre la note maximale de chaque case : elle grimpe en approchant du cadeau et tombe à zéro sur les trous."))
A(P("<b>À retenir</b> : un agent peut apprendre une bonne stratégie à partir d'un signal rare (une seule case "
    "gratifiante). <b>Limite</b> : il faut une ligne par état. 16 lignes, c'est facile ; mais pour CartPole, dont "
    "l'état est fait de nombres réels, il faudrait une infinité de lignes.", "box"))
A(CondPageBreak(9 * cm))

# ============================== 5. Exercice 3 ==============================
A(P("5. Exercice 3 — Remplacer la table par un cerveau neuronal (DQN)", "h1"))
A(P("<b>Le problème</b> : dans CartPole, l'angle peut valoir 0,031 ou 0,0312 ou 0,03125… On ne peut pas faire une "
    "ligne par état. <b>L'idée</b> : remplacer la table par une <b>fonction</b> qui calcule les notes à partir de "
    "l'état — un <b>réseau de neurones</b>. On lui donne les 4 nombres de l'état, il renvoie 2 notes, une par "
    "action. Deux états proches donnent des notes proches : le réseau <b>généralise</b> à des situations jamais "
    "vues. C'est le <b>Deep Q-Network</b> (DQN), l'algorithme qui a appris à jouer aux jeux Atari en 2015."))
A(P("<b>Fichiers</b> : <font name='DejaVuMono'>notebooks/exercice_3_dqn_cartpole.ipynb</font> ; modèle sauvegardé "
    "<font name='DejaVuMono'>models/dqn_cartpole.zip</font> ; aperçus <font name='DejaVuMono'>media/ex3_*</font> "
    "(GIF de l'agent, trajectoires 3D, paysage des Q-values en 3D)."))
A(P("Les pièces du DQN « fait main » (PyTorch)", "h2"))
A(table([["Pièce", "Ce que c'est", "Analogie"],
         ["Réseau DQN", "4 entrées → 128 → 128 neurones → 2 sorties (une note par action), activations ReLU",
          "La Q-table, mais « compressée » en une formule"],
         ["Replay buffer", "Mémoire des 10 000 dernières transitions (état, action, récompense, état suivant) ; on "
                           "apprend sur des lots de 64 tirés au hasard",
          "Réviser ses fiches mélangées plutôt que relire le cours dans l'ordre : on évite de n'apprendre que le "
          "dernier chapitre"],
         ["Target network", "Copie figée du réseau, mise à jour tous les 10 épisodes, qui calcule la cible",
          "Viser une cible fixe plutôt qu'une cible qui bouge à chaque tir"],
         ["ε-greedy", "Exploration décroissante, comme dans l'exercice 2", "Le restaurant : tester, puis s'en tenir au meilleur"]],
        [2.8, 7.2, 6]))
A(P("Comment le réseau apprend : la fonction de perte", "h2"))
A(P("Pour chaque transition du lot, on compare la note prédite Q(s, a) à une <b>cible</b> calculée avec "
    "l'équation de Bellman : cible = r + γ × max Q<sub>cible</sub>(s', ·). L'erreur au carré (MSE) indique "
    "au réseau dans quelle direction ajuster ses poids. <b>Exemple</b> : le réseau prédit 40 pour « pousser à "
    "droite » ; la récompense vaut 1 et le target network estime 45 pour l'état suivant ; avec γ = 0,99, la cible "
    "vaut 1 + 0,99 × 45 = 45,55. L'erreur est de 5,55 : on pousse la prédiction vers le haut."))
A(code("""
q_pred  = policy_net(states).gather(1, actions)            # notes des actions réellement jouées
q_next  = target_net(next_states).max(1)[0]                # meilleure note de l'état suivant
target  = rewards + GAMMA * q_next * (1 - dones)           # pas de futur si la partie est finie
loss    = F.mse_loss(q_pred, target)                       # erreur au carré
"""))
A(P("Puis la même chose avec Stable-Baselines3", "h2"))
A(P("<b>Stable-Baselines3</b> (SB3) est une bibliothèque qui fournit ces algorithmes déjà écrits et testés : "
    "les ~80 lignes précédentes tiennent en une : <font name='DejaVuMono'>DQN(\"MlpPolicy\", env)</font>. "
    "Attention, son budget se compte en <b>timesteps</b> (interactions), pas en épisodes."))
A(table([["Variante", "Résultat (sur 500)", "Lecture"],
         ["Agent aléatoire (rappel ex. 1)", "≈ 23", "Point zéro"],
         ["DQN fait main, 400 épisodes", "≈ 257", "Il apprend, mais la courbe monte et redescend : instabilité typique"],
         ["SB3, réglages par défaut, 25 000 pas", "22,5", "Échec : ces réglages sont pensés pour les jeux Atari "
                                                         "(cible mise à jour tous les 10 000 pas, beaucoup trop lent ici)"],
         ["SB3, réglages RL Zoo, 50 000 pas", "<b>500 ± 0</b>", "Parfait sur toutes les parties : le réglage fait tout"]],
        [5, 3, 8]))
A(P("Le <b>paysage des Q-values en 3D</b> (<font name='DejaVuMono'>media/ex3_q_values_3d.html</font>) montre ce que "
    "le réseau a compris : selon l'angle et la vitesse de rotation du bâton, il pousse du côté où le bâton tombe. "
    "La frontière entre « gauche » et « droite » est une diagonale : si le bâton penche à droite <i>mais</i> revient "
    "déjà vite vers la gauche, inutile de pousser à droite."))
A(P("<b>À retenir</b> : un réseau de neurones permet de traiter des états continus. Et surtout : <b>le même "
    "algorithme passe de 22 à 500 points selon ses hyperparamètres</b>. Cette leçon est le cœur de la mission.",
    "box"))
A(CondPageBreak(9 * cm))

# ============================== 6. Mission ==============================
A(P("6. La mission Eagle-1 : un pilote automatique pour atterrir sur la Lune", "h1"))
A(P("Le cahier des charges", "h2"))
A(P("Concevoir un agent qui pose le module lunaire Eagle-1 <b>en douceur, précisément entre les deux drapeaux, et en "
    "économisant le carburant</b>. Critère de réussite : une récompense moyenne <b>d'au moins 200</b>, stable "
    "(faible écart-type) sur au moins 100 épisodes. Il faut aussi livrer un notebook, une vidéo, une API, un GUI "
    "et un tableau de bord."))
A(P("6.1 Comprendre l'environnement LunarLander-v3", "h2"))
A(table([["Les 8 mesures de l'état", "Les 4 actions"],
         ["x, y : position (0 = centre de la cible, y = 0 au sol)<br/>vx, vy : vitesses horizontale et verticale<br/>"
          "angle et vitesse de rotation<br/>jambe gauche / droite au sol (0 ou 1)",
          "0 : ne rien faire<br/>1 : moteur latéral gauche (pousse vers la droite et fait tourner)<br/>"
          "2 : moteur principal (freine la chute)<br/>3 : moteur latéral droit"]], [8, 8]))
A(Spacer(1, 6))
A(P("La récompense est <b>façonnée</b> (<i>reward shaping</i>) : au lieu d'une simple note finale, chaque pas est "
    "noté pour guider l'apprentissage. <b>Exemple d'une bonne partie</b> : se rapprocher de la cible, ralentir et "
    "rester droit rapportent environ +140 au fil de la descente ; les deux jambes posées +20 ; l'arrêt complet +100 ; "
    "environ 106 pas de moteur principal (× −0,3) et 27 de moteurs latéraux (× −0,03) coûtent environ −32 de "
    "carburant. Total ≈ 230 : un atterrissage réussi. Un crash coûte −100 d'un coup. "
    "<b>Le carburant est donc directement pénalisé</b>, ce qui répond à l'exigence d'économie du cahier des charges."))
A(P("<b>Note</b> : le brief cite LunarLander-v2, retiré de Gymnasium 1.x ; nous utilisons LunarLander-v3, même "
    "tâche avec des corrections de bugs. L'agent aléatoire y obtient environ −210 : il faut donc gagner environ "
    "410 points pour atteindre 200.", "small"))
A(P("6.2 Choisir l'algorithme : DQN ou PPO ?", "h2"))
A(P("Les actions étant discrètes, DQN (exercice 3) convient. Le brief cite aussi <b>PPO</b> (<i>Proximal Policy "
    "Optimization</i>), d'une autre famille. Plutôt que de choisir à l'aveugle, nous avons <b>entraîné les deux</b>."))
A(table([["", "DQN", "PPO"],
         ["Ce qu'il apprend", "La note de chaque action, Q(s, a) ; il choisit la meilleure",
          "Directement la stratégie : la probabilité de chaque action (l'« acteur »), aidé d'un « critique » qui "
          "estime la valeur de l'état"],
         ["Analogie", "Un joueur qui tient un carnet de notes de chaque coup",
          "Un joueur qui ajuste ses habitudes petit à petit, avec un coach qui lui dit si la situation est bonne"],
         ["Données", "Réutilise ses vieilles expériences (replay buffer) : <i>off-policy</i>",
          "N'utilise que des expériences récentes, puis les jette : <i>on-policy</i>"],
         ["Garde-fou", "Target network", "<b>Clipping</b> : interdit de trop changer la stratégie d'un coup "
                                         "(au plus ±20 % sur la probabilité d'une action)"],
         ["Parallélisme", "Un seul environnement", "8 à 16 copies du simulateur en parallèle : plus rapide"]],
        [2.8, 6.2, 7]))
A(P("6.3 La démarche expérimentale", "h2"))
A(P("Toutes les expériences sont décrites dans <font name='DejaVuMono'>eagle1/train.py</font> (une ligne par "
    "expérience) et évaluées de la même manière : <b>100 parties sur des graines jamais vues</b>, politique "
    "<b>déterministe</b> (sans exploration). Chaque résultat est enregistré dans "
    "<font name='DejaVuMono'>results/experiments/&lt;nom&gt;.json</font>, la courbe d'apprentissage dans "
    "<font name='DejaVuMono'>results/curves/</font>, le modèle dans <font name='DejaVuMono'>models/experiments/</font>."))
A(table([["Étape", "Ce qu'on fait", "Pourquoi"],
         ["1. Baselines", "DQN et PPO avec leurs réglages par défaut", "Avoir un point de comparaison"],
         ["2. Un paramètre à la fois", "12 expériences : chacune change <b>un seul</b> réglage",
          "Savoir quel changement produit quel effet (sinon, impossible d'attribuer la cause)"],
         ["3. Configuration finale", "On combine les gains, 2 M de pas, <b>3 graines</b>",
          "Vérifier que la combinaison marche et que ce n'est pas un coup de chance"],
         ["4. Évaluation finale", "100 nouvelles parties dans le notebook, analyse de la précision et du carburant",
          "Mesure indépendante du modèle retenu"],
         ["5. Robustesse", "Toutes les expériences rejouées <b>avec vent et turbulences</b>",
          "Tester le comportement dans des conditions jamais vues"]], [3.3, 6.5, 6.2]))
A(CondPageBreak(9 * cm))
A(P("6.4 Les hyperparamètres, expliqués simplement", "h2"))
A(P("Un <b>hyperparamètre</b> est un réglage choisi par l'humain avant l'entraînement (contrairement aux "
    "<b>paramètres</b>, les poids du réseau, que l'algorithme apprend seul)."))
A(table([["Réglage", "En clair", "Analogie / effet observé"],
         ["learning_rate", "Taille des corrections à chaque mise à jour",
          f"Pas trop petits : on n'avance pas ; trop grands : on dépasse. PPO 3e-4 → 1e-3 : {rs('ppo_baseline')} → "
          f"<b>{rs('ppo_lr_1e-3')}</b>"],
         ["gamma (γ)", "Horizon : jusqu'où l'agent regarde dans le futur",
          f"0,99 → 0,999 pour mieux valoriser le +100 final : {rs('ppo_gamma_0.999')}"],
         ["ent_coef", "Bonus de « curiosité » (entropie) : garde un peu de hasard",
          f"Évite de se figer trop tôt sur une habitude moyenne : {rs('ppo_ent_0.01')}"],
         ["gae_lambda", "Comment PPO répartit le mérite d'un résultat entre les actions passées",
          f"0,95 → 0,98 : on regarde plus loin pour juger une action : {rs('ppo_gae_0.98')}"],
         ["n_steps × n_envs", "Taille du lot d'expérience collecté avant chaque mise à jour",
          f"Lots deux fois plus petits (n_steps 1024, 8 envs) → apprentissage bruité : {rs('ppo_nsteps_1024')}"],
         ["n_epochs", "Nombre de relectures de chaque lot",
          f"10 → 4 : moins de relectures, apprentissage plus lent à budget égal : {rs('ppo_epochs_4')}"],
         ["buffer_size (DQN)", "Taille de la mémoire d'expériences",
          f"1 M → 50 000 : on oublie plus vite les mauvaises expériences du début : {rs('dqn_buffer_50k')}"],
         ["target_update_interval (DQN)", "Tous les combien de pas la cible est mise à jour",
          f"10 000 → 250 seul : {rs('dqn_target_250')}, insuffisant sans le reste"],
         ["timesteps", "Budget total d'entraînement, en pas de simulation",
          "1 M pour les essais PPO, 300 000 pour DQN, 2 M pour la version finale"]], [3.3, 5.2, 7.5]))
A(P("6.5 Ce que montrent les expériences", "h2"))
A(figure(FIG / "experiences.png", 15, "Chaque barre : moyenne de 100 parties jamais vues ; le trait noir montre "
                                      "l'écart-type ; la ligne pointillée marque le seuil de 200."))
story += bullets([
    f"<b>DQN par défaut échoue ({r('dqn_baseline')})</b> : ses parties durent "
    f"{exps['dqn_baseline']['mean_length']:.0f} pas en moyenne, presque la limite de 1 000. L'agent a appris à "
    "<b>planer</b> indéfiniment pour éviter le −100 du crash, sans jamais oser se poser : un <b>optimum local</b>, "
    "comme un élève qui ne rend jamais sa copie pour ne pas avoir de mauvaise note.",
    f"<b>DQN réglé atteint {rs('dqn_tuned')}</b>, mais seulement avec la combinaison complète de réglages RL Zoo : "
    "aucun changement isolé ne suffit. DQN peut réussir, mais il est capricieux.",
    f"<b>PPO par défaut passe déjà le seuil ({rs('ppo_baseline')})</b>, avec un écart-type élevé : certaines parties "
    "ratent. Quatre réglages isolés l'améliorent nettement. <b>PPO est retenu</b> : meilleur, plus stable, moins "
    "dépendant d'un réglage fin.",
])
A(figure(FIG / "courbes.png", 16, "Courbes d'apprentissage : score moyen de 10 parties de test toutes les 25 000 "
                                  "étapes. On lit la tendance, pas chaque point."))
A(P("6.6 La configuration finale et le choix du modèle", "h2"))
finals = [exps[f"ppo_final_s{s}"] for s in range(3) if f"ppo_final_s{s}" in exps]
A(P("La version finale combine γ = 0,999, gae_lambda = 0,98, ent_coef = 0,01, n_epochs = 4 et n_steps = 1024 "
    "avec 16 simulateurs en parallèle (lots de 16 384 expériences), pendant 2 millions de pas (environ 45 min). "
    "Elle est entraînée trois fois, avec trois <b>graines</b> (le point de départ du hasard) différentes :"))
A(table([["Modèle", "Moyenne ± écart-type", "Pire partie", "Parties ≥ 200"]] +
        [[f["name"], f"{f['mean_reward']:.1f} ± {f['std_reward']:.1f}", f"{f['min_reward']:.1f}",
          f"{f['success_rate']:.0%}"] for f in finals], [5, 4, 3.5, 3.5]))
A(Spacer(1, 6))
A(P(f"Les trois résultats sont quasi identiques : la performance est <b>reproductible</b>. Nous avons mis en "
    f"production <b>{prod['name']}</b> parce que <b>sa pire partie est la meilleure des trois</b> : pour un "
    "atterrisseur, le pire cas compte plus que quelques dixièmes de moyenne. Le modèle est copié dans "
    "<font name='DejaVuMono'>models/eagle1_best.zip</font> (avec sa fiche <font name='DejaVuMono'>.json</font>) par "
    "<font name='DejaVuMono'>python -m eagle1.train --promote ppo_final_s0</font>."))
A(P("<b>Subtilité</b> : n_steps = 1024 et n_epochs = 4 dégradaient le score quand on les changeait <i>seuls</i>. Ils "
    "ne nuisent plus dans la version finale, car on double le nombre de simulateurs (le lot garde la même taille) et "
    "le budget. <b>L'effet d'un réglage dépend des autres</b> : c'est pourquoi on valide la combinaison par une "
    "nouvelle expérience au lieu d'additionner les gains.", "box"))
A(CondPageBreak(9 * cm))
A(P("6.7 Évaluation finale : le cahier des charges est-il rempli ?", "h2"))
A(P(f"Sur 100 nouvelles parties : <b>{nominal.mean():.1f} ± {nominal.std():.1f}</b>, pire partie "
    f"{nominal.min():.1f}, <b>{(nominal >= 200).mean():.0%} des parties au-dessus de 200</b>. La moyenne cumulée "
    "se stabilise dès une vingtaine de parties : la mesure est fiable. <b>Précision</b> : le module se pose en "
    "moyenne à 0,025 du centre, alors que la zone cible s'étend de −0,2 à +0,2 : les 100 poses sont dans la zone. "
    "<b>Carburant</b> : environ 32 unités de pénalité par atterrissage, pour environ 5 secondes de vol."))
A(figure(FIG / "evaluation_finale.png", 16))
A(P("6.8 Robustesse : et s'il y a du vent ?", "h2"))
w = exps.get("ppo_final_wind")
A(P(f"LunarLander peut ajouter <b>vent et turbulences</b>, que le modèle n'a jamais connus. Résultat : "
    f"<b>{windy.mean():.0f} de moyenne, {(windy >= 200).mean():.0%} de réussite</b>. Le pilote n'a pas appris à "
    "compenser une poussée extérieure. Fait instructif : des variantes entraînées moins longtemps résistent mieux au "
    "vent ; un entraînement prolongé <b>spécialise</b> la politique sur les conditions vues. C'est une forme de "
    "<b>surapprentissage</b>, comme un élève qui connaît par cœur les annales mais panique devant un sujet "
    "nouveau." + (f" Entraîner directement avec du vent (ppo_final_wind) donne {w['mean_reward']:.0f} sans vent et "
                  f"{w['wind_mean_reward']:.0f} avec : avec le même budget, la tâche plus difficile n'est pas "
                  "maîtrisée. Il faudrait un entraînement plus long : c'est la principale piste d'amélioration."
                  if w else "")))
A(figure(FIG / "robustesse.png", 11.5, "Chaque point est un modèle : en haut à droite, performant et robuste."))
A(P("6.9 Ce que le pilote a appris", "h2"))
A(P("Le tableau de bord classe chaque décision selon la situation du module. La stratégie est lisible, presque "
    "humaine : en <b>chute rapide</b>, moteur principal dans environ 77 % des cas ; quand le module <b>penche</b>, "
    "moteur latéral du côté qui le redresse ; une fois <b>quasi immobile</b>, « ne rien faire » dans environ 89 % "
    "des cas pour économiser le carburant. Personne ne lui a appris ces règles : elles émergent des récompenses."))
A(CondPageBreak(9 * cm))

# ============================== 7. Prototype ==============================
A(P("7. Le prototype logiciel", "h1"))
A(figure(FIG / "guide_architecture.png", 16))
A(P("Le cahier des charges impose que <b>toute la logique d'apprentissage soit dans l'API</b> : le GUI et le "
    "tableau de bord ne font qu'afficher ce qu'elle renvoie. <i>Analogie</i> : l'API est la cuisine du "
    "restaurant, les interfaces sont la salle ; la salle ne cuisine jamais."))
A(P("eagle1/core.py — les briques communes", "h2"))
A(table([["Fonction", "Ce qu'elle fait"],
         ["make_env(wind=False)", "Crée le simulateur LunarLander-v3, avec ou sans vent"],
         ["load_model()", "Charge le modèle de production et lit dans sa fiche .json s'il s'agit de PPO ou DQN"],
         ["play_episode(model, seed)", "Joue une partie complète, enregistre chaque pas (état, action, récompense) et "
                                       "calcule l'issue (atterrissage, crash, temps écoulé), le carburant, etc."],
         ["fuel_cost(actions)", "Carburant consommé : 0,3 par pas de moteur principal, 0,03 par pas latéral"],
         ["save_episode / load_table", "Écrit et relit les parties dans la base SQLite results/eagle1.db"],
         ["load_experiments()", "Rassemble toutes les fiches JSON des expériences dans un tableau"]], [5, 11]))
A(P("eagle1/train.py — l'atelier d'entraînement", "h2"))
A(P("Chaque expérience est un objet <font name='DejaVuMono'>Experiment</font> (nom, algorithme, réglage changé, "
    "budget, nombre de simulateurs, graine, vent). La fonction <font name='DejaVuMono'>run</font> entraîne le "
    "modèle (avec un <font name='DejaVuMono'>EvalCallback</font> qui mesure 10 parties tous les 25 000 pas pour "
    "tracer la courbe), puis l'évalue sur 100 parties et écrit la fiche JSON. Options utiles :"))
A(code("""
python -m eagle1.train --list                       # liste des 16 expériences
python -m eagle1.train --only ppo_baseline          # en lancer une seule
python -m eagle1.train --round 1 --workers 12       # toute une étape, 12 en parallèle
python -m eagle1.train --wind-eval                  # rejouer toutes les expériences avec vent
python -m eagle1.train --promote ppo_final_s0       # mettre un modèle en production
"""))
A(P("eagle1/api.py — l'API FastAPI", "h2"))
A(P("Une <b>API web</b> est un programme qui répond à des requêtes envoyées par d'autres programmes, ici en JSON "
    "sur le port 8000. Sa documentation interactive (<font name='DejaVuMono'>localhost:8000/docs</font>) permet de "
    "tester chaque route dans le navigateur."))
A(table([["Route", "Rôle"],
         ["GET /health", "Vérifie que l'API fonctionne (utilisé par Docker pour démarrer le GUI au bon moment)"],
         ["GET /model", "Décrit le modèle en production (nom, algorithme, réglages, score)"],
         ["POST /play", "Le cœur du pilote : reçoit un état (8 nombres), renvoie l'action et la confiance du modèle"],
         ["POST /episode", "Joue une partie complète côté serveur : résumé, télémétrie pas à pas, animation GIF"],
         ["POST /evaluate", "Joue N parties et renvoie moyenne, écart-type, taux de réussite"],
         ["GET /episodes, /decisions", "Historique des parties et de toutes les décisions (pour le tableau de bord)"],
         ["GET /experiments, /experiments/curves", "Résultats et courbes des 16 expériences d'entraînement"]], [5.3, 10.7]))
A(P("<b>Exemple concret</b> : le module est à 1,4 au-dessus de la cible et tombe à la vitesse 0,5. On demande au "
    "pilote quoi faire :"))
A(code("""
POST /play   {"state": [0.0, 1.4, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0]}
réponse      {"action": 2, "action_name": "Moteur principal",
              "scores": {"Rien": 0.131, "Moteur gauche": 0.028,
                         "Moteur principal": 0.812, "Moteur droit": 0.028}}
"""))
A(P("Les « scores » sont les probabilités de chaque action selon PPO : ici, le pilote estime à 81 % qu'il faut "
    "freiner (réponse réelle du modèle en production)."))
A(P("Les interfaces (Streamlit)", "h2"))
A(P("<b>Streamlit</b> transforme un script Python en page web interactive. <b>gui.py</b> (port 8501) : on choisit "
    "une graine et le vent, on clique, l'API joue la partie ; la page montre l'animation, le score, l'issue, le "
    "carburant, et des courbes de télémétrie (altitude, vitesse, angle, actions). <b>dashboard.py</b> (port 8502) "
    "propose trois vues : <i>Performances</i> (récompense par partie, moyenne, écart-type, distribution), "
    "<i>Décisions de l'IA</i> (quelle action dans quelle situation : altitude, inclinaison, position, vitesse) et "
    "<i>Entraînement</i> (comparaison des expériences et courbes d'apprentissage)."))
A(P("Vidéo, packaging, tests et intégration continue", "h2"))
story += bullets([
    "<b>eagle1/video.py</b> : choisit des graines où le pilote réussit, filme les parties avec le "
    "<font name='DejaVuMono'>RecordVideo</font> de Gymnasium et assemble 25 s de vidéo "
    "(<font name='DejaVuMono'>media/eagle1_atterrissage.mp4</font>) plus un GIF pour le README.",
    "<b>eagle1/package.py</b> : construit le zip de dépôt avec les noms imposés "
    "(<font name='DejaVuMono'>Nom_Prenom_n°_livrable_mmaaaa</font>) et le code source complet.",
    "<b>tests/test_api.py</b> (pytest) : 5 tests automatiques — l'API répond, /play renvoie une action valide, "
    "refuse un état mal formé, joue et enregistre une partie, et <b>le modèle atteint ≥ 200 de moyenne</b> sur "
    "20 parties. Si un futur changement casse le pilote, le test échoue.",
    "<b>.github/workflows/ci.yml</b> (GitHub Actions) : à chaque envoi de code, les serveurs de GitHub vérifient "
    "le fichier uv.lock, construisent l'image Docker, lancent les tests et <b>ré-exécutent les 4 notebooks</b>. "
    "C'est l'<b>intégration continue</b> : une coche verte garantit que tout fonctionne encore.",
    "<b>notebooks/rl_viz.py</b> : <font name='DejaVuMono'>rollout</font> (jouer une partie et garder les images), "
    "<font name='DejaVuMono'>save_gif</font>, <font name='DejaVuMono'>trajectories_3d</font> et "
    "<font name='DejaVuMono'>surface_3d</font> (graphiques Plotly 3D qu'on fait tourner à la souris).",
    "<b>docs/build_report.py</b> et <b>docs/build_guide.py</b> : génèrent le rapport et ce guide en relisant les "
    "résultats ; <b>docs/pdf_style.py</b> contient leur mise en forme commune.",
])
A(CondPageBreak(9 * cm))

# ============================== 8. Interpréter ==============================
A(P("8. Lire et interpréter les résultats", "h1"))
A(table([["Indicateur", "Ce qu'il dit", "Piège à éviter"],
         ["Récompense moyenne", "Le niveau global du pilote", "Seule, elle cache les échecs : la lire avec l'écart-type"],
         ["Écart-type", "La régularité : petit = prévisible", "222 ± 73 passe le seuil mais rate des parties"],
         ["Pire partie, % ≥ 200", "La sécurité, le pire cas", "Le plus parlant pour un système critique"],
         ["Courbe d'apprentissage", "La vitesse et la stabilité de l'apprentissage",
          "Bruitée par nature : regarder la tendance"],
         ["Durée d'une partie", "Le style de vol", "1 000 pas = l'agent plane sans se poser"],
         ["Score avec vent", "La robustesse hors conditions connues", "Excellent en test ≠ fiable dans la vraie vie"],
         ["Plusieurs graines", "La fiabilité d'une conclusion", "Un seul entraînement peut être un coup de chance"]],
        [3.6, 5, 7.4]))
A(P("Les règles d'une évaluation honnête", "h2"))
story += bullets([
    "<b>Ne pas évaluer sur l'entraînement</b> : on teste sur des graines (terrains, positions de départ) jamais "
    "vues, comme un examen avec des sujets inédits.",
    "<b>Couper l'exploration</b> : pendant le test, l'agent joue toujours sa meilleure action (politique "
    "déterministe).",
    "<b>Assez de parties</b> : 10 parties peuvent donner ±20 points d'écart par hasard ; 100 parties stabilisent "
    "la moyenne.",
    "<b>Un changement à la fois</b> pour attribuer un effet à une cause, puis <b>valider la combinaison</b>.",
])
A(P("<b>Les résultats les plus pertinents du projet</b><br/>"
    f"1. Le pilote final atteint <b>{nominal.mean():.0f} ± {nominal.std():.0f}</b>, avec 100 % de réussite sur des "
    "parties inédites : le cahier des charges est rempli avec une marge confortable.<br/>"
    "2. Trois graines donnent le même résultat : il est <b>reproductible</b>.<br/>"
    "3. Le même algorithme passe de l'échec au succès selon ses réglages (DQN : −63 → 268 ; ex. 3 : 22 → 500) : "
    "<b>les hyperparamètres comptent autant que l'algorithme</b>.<br/>"
    "4. Un bon score en conditions connues ne garantit pas la <b>robustesse</b> : le vent révèle la principale "
    "limite.", "box"))
A(P("Limites et pistes d'amélioration", "h2"))
story += bullets([
    "<b>Robustesse au vent</b> : entraîner avec vent plus longtemps, ou faire varier les conditions pendant "
    "l'entraînement (<i>randomisation de domaine</i>).",
    "<b>Réglage automatique</b> des hyperparamètres (Optuna), avec plusieurs graines par essai.",
    "<b>Poussée dosée</b> : la version continue (LunarLanderContinuous-v3) permettrait de moduler les moteurs et "
    "d'économiser du carburant.",
])
A(CondPageBreak(9 * cm))

# ============================== 9. Glossaire ==============================
A(P("9. Glossaire illustré", "h1"))
A(table([["Terme", "Définition simple", "Exemple concret"],
         ["Action", "Ce que l'agent décide de faire à un pas", "« moteur principal »"],
         ["Agent", "Le programme qui apprend et décide", "Le pilote Eagle-1"],
         ["Avantage", "À quel point une action fait mieux que la moyenne dans cette situation",
          "Allumer le moteur en chute rapide : avantage positif"],
         ["Baseline", "Résultat de référence, sans optimisation", "PPO par défaut : 222"],
         ["Batch (lot)", "Groupe d'exemples traités ensemble pour une mise à jour", "64 transitions tirées du buffer"],
         ["Bootstrapping", "Estimer une valeur à partir d'une autre estimation", "Q[13] s'appuie sur Q[14] (ex. 2)"],
         ["Box / Discrete", "Espace continu / nombre fini de choix", "Angle du bâton / gauche-droite"],
         ["Clipping (PPO)", "Limite les changements de stratégie à chaque mise à jour", "±20 % au maximum"],
         ["Container (Docker)", "Boîte isolée contenant le programme et ses dépendances", "L'image eagle1-autopilot"],
         ["Critique (critic)", "Partie de PPO qui estime la valeur d'un état", "« cette situation vaut ~150 points »"],
         ["Déterministe", "Toujours la même action dans la même situation (sans hasard)", "Mode évaluation"],
         ["DQN", "Q-learning avec un réseau de neurones", "Exercice 3"],
         ["Entropie", "Mesure du hasard dans la stratégie", "ent_coef = 0,01 : un peu de curiosité"],
         ["Environnement", "Le monde simulé où l'agent agit", "LunarLander-v3"],
         ["Épisode", "Une partie, du départ à la fin", "Un atterrissage (≈ 250 pas)"],
         ["ε-greedy", "Explorer au hasard avec la probabilité ε, sinon exploiter", "ε = 0,05 : 1 coup sur 20 au hasard"],
         ["Écart-type", "Dispersion des résultats autour de la moyenne", "± 19 : résultats très réguliers"],
         ["γ (gamma)", "Poids du futur dans le retour", "0,999 : très prévoyant"],
         ["GAE (gae_lambda)", "Méthode de PPO pour attribuer le mérite aux actions passées", "λ = 0,98"],
         ["Généralisation", "Bien faire dans des situations jamais vues", "Nouveaux terrains : OK ; vent : non"],
         ["Graine (seed)", "Nombre qui fixe le hasard, pour pouvoir rejouer à l'identique", "seed = 42"],
         ["Hyperparamètre", "Réglage choisi avant l'entraînement", "learning_rate = 1e-3"],
         ["Learning rate (α)", "Taille des corrections à chaque mise à jour", "0,1 dans la Q-table"],
         ["Off-policy / on-policy", "Apprend de vieilles expériences / seulement des récentes", "DQN / PPO"],
         ["Optimum local", "Solution « correcte » dont l'agent n'ose plus sortir", "DQN qui plane sans se poser"],
         ["Politique (π)", "La stratégie : quelle action dans quelle situation", "Le réseau de PPO"],
         ["PPO", "Algorithme qui améliore directement la stratégie, par petits pas", "Le modèle de production"],
         ["Q-table / Q-value", "Tableau de notes / note d'une action dans un état", "Table 16 × 4 de FrozenLake"],
         ["Récompense", "Note immédiate renvoyée par l'environnement", "+10 jambe posée, −100 crash"],
         ["Replay buffer", "Mémoire d'expériences rejouées au hasard", "50 000 transitions"],
         ["Retour", "Somme des récompenses futures, pondérées par γ", "≈ 280 pour un bon atterrissage"],
         ["Reward shaping", "Récompenses intermédiaires qui guident l'apprentissage",
          "Points pour se rapprocher de la cible"],
         ["Stable-Baselines3", "Bibliothèque d'algorithmes RL prêts à l'emploi", "PPO(\"MlpPolicy\", env)"],
         ["Surapprentissage", "Trop spécialisé dans les conditions d'entraînement", "Le pilote face au vent"],
         ["Target network", "Copie figée du réseau qui calcule la cible du DQN", "Mise à jour tous les 250 pas"],
         ["Timestep (pas)", "Une interaction agent-environnement", "2 M de pas d'entraînement"],
         ["Transition", "Un pas enregistré : (état, action, récompense, état suivant)", "Une ligne du buffer"],
         ["VecEnv", "Plusieurs simulateurs en parallèle", "16 environnements pour PPO"]], [3.4, 7, 5.6]))
A(CondPageBreak(9 * cm))

# ============================== 10. Aide-mémoire ==============================
A(P("10. Aide-mémoire : tout relancer", "h1"))
A(table([["Service", "Adresse", "À quoi ça sert"],
         ["JupyterLab", "http://localhost:8888 (jeton : eagle1)", "Lire et exécuter les notebooks"],
         ["TensorBoard", "http://localhost:6006", "Courbes détaillées des entraînements"],
         ["API (documentation)", "http://localhost:8000/docs", "Tester le pilote route par route"],
         ["GUI", "http://localhost:8501", "Regarder une partie"],
         ["Tableau de bord", "http://localhost:8502", "Analyser performances et décisions"]], [3.5, 6.3, 6.2]))
A(Spacer(1, 8))
A(code("""
docker compose up -d --build        # construire l'image et lancer les 5 services
docker compose exec jupyter uv run --no-sync python -m eagle1.train --list
docker compose exec jupyter uv run --no-sync python -m eagle1.train --round 1 --workers 12
docker compose exec jupyter uv run --no-sync python -m eagle1.video
docker compose exec jupyter uv run --no-sync pytest -q
docker compose exec jupyter uv run --no-sync python docs/build_report.py
docker compose exec jupyter uv run --no-sync python docs/build_guide.py
"""))
A(P("Ordre conseillé pour découvrir le projet : ce guide → les notebooks d'exercices 1, 2, 3 → le notebook de "
    "mission → le GUI → le tableau de bord → le code de <font name='DejaVuMono'>eagle1/</font>."))

SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                  bottomMargin=1.8 * cm, title="Eagle-1 — guide complet", author="Projet Eagle-1").build(
    story, onFirstPage=footer("Eagle-1 — guide complet du projet"),
    onLaterPages=footer("Eagle-1 — guide complet du projet"))
print("écrit :", OUT)
