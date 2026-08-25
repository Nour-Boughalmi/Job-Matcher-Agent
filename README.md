# 🤖 JobMatcher AI — Agent IA Autonome de Recrutement & Matching de CV

**JobMatcher AI** est un **agent d'intelligence artificielle autonome** conçu pour analyser en profondeur les profils candidats, explorer le marché de l'emploi en temps réel, évaluer l'adéquation technique et stratégique des offres, et fournir des recommandations sur-mesure pour maximiser l'impact des candidatures.

Propulsé par **LangGraph (architecture ReAct)**, **LangChain** et **FastAPI**, cet agent combine perception multimodale, raisonnement pas-à-pas et utilisation d'outils spécialisés.

---

## 🎯 Ce que fait l'Agent IA

L'agent agit comme un **chasseur de têtes et coach de carrière virtuel** à votre service :

```
                        ┌────────────────────────────────────┐
                        │        🤖 Agent IA (LangGraph)      │
                        │    Raisonnement & Prise de décision │
                        └─────────────────┬──────────────────┘
                                          │
            ┌─────────────────────────────┼─────────────────────────────┐
            ▼                             ▼                             ▼
   🛠️ Outil 1 : Perception        🛠️ Outil 2 : Marché        🛠️ Outil 3 : Décision
   [Extraction & Parsing CV]     [Recherche & Sourcing]     [Scoring Multi-Critères]
            │                             │                             │
            └─────────────────────────────┼─────────────────────────────┘
                                          │
                                          ▼
                              💡 Outil 4 : Conseil Stratégique
                             [Recommandations & Optimisation CV]
                                          │
                                          ▼
                                🚀 Candidature Directe
                           [Liens directs vers sites recruteurs]
```

---

## 🧠 Capacités de l'Agent IA

| Capacité de l'Agent | Rôle & Action Autonome |
|---|---|
| 👁️ **Perception & Ingestion** | Lit et comprend n'importe quel CV (PDF natif, scans/images via OCR Tesseract, texte brut). |
| 🧩 **Compréhension & Extraction** | Structure le profil candidat (compétences techniques/soft skills, historique d'expérience, diplômes, niveaux de langues). |
| 🌐 **Sourcing & Exploration Marché** | Recherche et sélectionne les offres pertinentes en fonction du poste cible et de la localisation via l'API JSearch ou les plateformes partenaires. |
| ⚖️ **Évaluation & Scoring Fin** | Compare le profil aux exigences réelles de chaque poste avec une granularité continue (alignement compétences, différentiel de séniorité, exigences linguistiques). |
| 🔗 **Passerelle Postulation** | Fournit des accès directs aux plateformes de postulation recruteurs (Welcome to the Jungle, LinkedIn Jobs, Indeed, HelloWork, Apec, portails ATS). |
| 💡 **Conseil & Plan d'Action** | Analyse les lacunes du profil vis-à-vis des attentes du marché et formule un plan d'amélioration personnalisé priorisé. |

---

## 🔄 Cycle de Raisonnement de l'Agent (ReAct Pattern)

L'agent exécute un cycle itératif **Thought (Pensée) → Action (Outil) → Observation (Résultat)** :

```
1. 📥 PERCEPTION INITIALE
   L'agent reçoit le document CV, le titre de poste et la zone géographique cible.

2. 💭 THOUGHT : "Je dois extraire et structurer les données clés du candidat."
   🛠️ ACTION : tool_parse_cv
   👁️ OBSERVATION : Extraction réussie (compétences, 6 ans d'expérience, langues, formation).

3. 💭 THOUGHT : "Je dois trouver les opportunités de marché correspondantes."
   🛠️ ACTION : tool_fetch_jobs
   👁️ OBSERVATION : Récupération des offres actives et des prérequis employeurs.

4. 💭 THOUGHT : "Je dois évaluer l'adéquation technique et l'expérience pour chaque poste."
   🛠️ ACTION : tool_score_matches (Pré-filtrage vectoriel TF-IDF + scoring multi-axes)
   👁️ OBSERVATION : Classement continu et personnalisé sans redondance.

5. 💭 THOUGHT : "Je dois identifier les points faibles du candidat et proposer des leviers d'amélioration."
   🛠️ ACTION : tool_recommend
   👁️ OBSERVATION : Génération de 5-7 conseils d'optimisation actionnables.

6. 🎯 SYNTHÈSE & RESTITUTION
   L'agent présente les résultats classés, avec accès direct aux candidatures et plan d'action.
```

---

## 🏗️ Architecture du Système

```
agent/
├── app/
│   ├── main.py                # Point d'entrée de l'agent (FastAPI : /api/agent & /api/match)
│   ├── config.py              # Configuration et paramétrage du modèle IA
│   ├── models/
│   │   ├── cv.py              # Représentation structurée du CV (CVData)
│   │   ├── job.py             # Représentation des offres d'emploi (JobOffer)
│   │   └── match.py           # Modèle de décision de l'agent (MatchResult, Recommendation)
│   ├── services/
│   │   ├── agent.py           # 🤖 Cœur de l'Agent LangGraph (Graphe d'état & ReAct)
│   │   ├── cv_parser.py       # Module de perception (PyMuPDF, OCR, LCEL Chain)
│   │   ├── job_fetcher.py     # Module de sourcing (JSearch API / Catalogues d'offres)
│   │   ├── embeddings.py      # Mémoire vectorielle TF-IDF (NumPy) pour pré-sélection rapide
│   │   ├── matcher.py         # Moteur de scoring décisionnel (Heuristique fine + LLM)
│   │   ├── recommendations.py # Moteur de conseil stratégique
│   │   └── cache.py           # Mémoire persistante de l'agent (Cache TTL)
│   └── web/
│       ├── templates/
│       │   └── index.html     # Dashboard interactif de l'Agent IA
│       └── static/
│           └── style.css      # Interface moderne & responsive
├── samples/
│   └── cv_sample.txt          # CV exemple pour tester l'agent
├── run.py                     # Lancement direct de l'agent
├── start.ps1                  # Script de démarrage rapide PowerShell
└── requirements.txt           # Dépendances de l'Agent
```

---

## 🛠️ Installation & Démarrage de l'Agent

### 1. Prérequis
- **Python 3.11+**
- **Tesseract OCR** *(optionnel, uniquement pour les CV images/scannés)*
- **Clé API OpenAI** *(optionnel — l'agent dispose d'un mode de raisonnement heuristique autonome sans quota)*

### 2. Installation

```bash
# 1. Accéder au répertoire
cd agent

# 2. Créer et activer l'environnement virtuel
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS

# 3. Installer les dépendances de l'agent
pip install -r requirements.txt

# 4. Configurer les clés d'accès
copy .env.example .env       # Windows
# cp .env.example .env       # Linux / macOS
```

### 3. Lancement de l'Agent

```bash
# Lancement direct via Python (Recommandé)
python run.py
```

*Alternative PowerShell :*
```powershell
.\start.ps1
```

Accédez à l'interface de l'agent sur **[http://localhost:8000](http://localhost:8000)**.

---

## ⚙️ Configuration de l'Agent (`.env`)

| Variable | Rôle dans l'Agent | Valeur par défaut |
|---|---|---|
| `OPENAI_API_KEY` | Cerveau LLM (Parsing avancé, raisonnement complexe) | *Optionnel* |
| `RAPIDAPI_KEY` | Passerelle de sourcing en direct (JSearch) | *Optionnel (Fallback catalogue)* |
| `TESSERACT_CMD` | Moteur OCR pour perception visuelle de documents | `""` |
| `EMBEDDING_THRESHOLD` | Seuil d'attention pour la présélection vectorielle | `0.05` |
| `EMBEDDING_TOP_K` | Nombre maximal d'offres soumises à l'analyse fine | `10` |
| `CACHE_TTL` | Durée de rétention de la mémoire cache (secondes) | `86400` (24h) |

---

## 📡 Interfaces de Communication (API)

- **`POST /api/agent`** : Déclenche le cycle complet de l'agent autonome LangGraph ReAct avec journalisation des étapes de pensée (`agent_steps`).
- **`POST /api/match`** : Déclenche le pipeline direct de scoring et recommandations.
- **`GET /health`** : Vérifie l'état opérationnel de l'agent et de ses composants.

---

## ⚡ Performance & Sobriété

- **Zéro coût obligatoire** : L'agent intègre une logique de scoring continu et de filtrage vectoriel local NumPy capable de fonctionner hors-ligne à 100%.
- **Mémoire cache persistante** : L'agent ne recalcule jamais inutilement une extraction ou un scoring déjà mémorisé.
