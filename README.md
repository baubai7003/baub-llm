# Baub LLM

Une application simple et modulaire pour utiliser des modèles d'IA **locaux** (Ollama, LM Studio, llama.cpp...) et sur **serveur distant** (API compatibles OpenAI), avec un **mode Agent** capable d'exécuter des tâches et un **système de plugins** en Python.

## Structure du projet

- `app.py` — Serveur FastAPI principal et routes API
- `storage.py` — Gestion simple des fichiers JSON (`data/`)
- `providers.py` — Connexion aux modèles locaux (Ollama) et serveurs distants (OpenAI-compatible) + mode Démo hors-ligne
- `model_downloader.py` — Recherche et téléchargement de modèles (Hugging Face / GitHub) dans `models_locaux/`
- `model_compat.py` — Vérification de compatibilité d'un modèle avec ce PC (RAM, GPU, disque, en-tête GGUF, moteur `llama-cpp-python`) avant téléchargement
- `plugin_manager.py` — Chargement dynamique des plugins depuis `plugins/` (seuls les plugins activés sont exécutés)
- `agent.py` — Boucle d'agent simple (raisonnement + appel d'outils des plugins)
- `plugins/` — Dossier des plugins Python (ex: calculatrice, notes/tâches, fichiers locaux, web, documents)
- `documents/` — Vos documents pour le plugin de recherche (PDF, Word, texte)
- `usage.py` — Comptage des tokens et agrégation des statistiques d'usage
- `secret_store.py` — Chiffrement Windows (DPAPI) des clés API enregistrées
- `doc_reader.py` / `attachments.py` — Lecture des documents et pièces jointes (texte et images)
- `voice.py` — Dictée vocale hors-ligne : capture du microphone (`sounddevice`) et transcription locale (`pywhispercpp` / whisper.cpp), téléchargement des modèles Whisper GGML dans `data/voice/`
- `memory_store.py` — Mémoire à long terme (`data/memory.json`)
- `backup.py` — Export / restauration des données utilisateur (archive `.zip` dans `data/sauvegardes/`, sauvegardes automatiques avant mise à jour et restauration)
- `journal.py` — Journal des actions de l'agent (`data/agent_journal.json`) avec annulation des actions annulables
- `context_summary.py` — Résumé automatique du contexte : compacte les anciens messages d'une longue discussion en un résumé conservé
- `static/` — Interface web basique (HTML / CSS / JS sans build)
- `installer/BaubLLM.iss` — Script Inno Setup de l'installateur Windows (installation par utilisateur, désinstallateur)
- `build_exe.ps1` / `build_installer.ps1` — Construction de `BaubLLM.exe` et de l'installateur `dist\BaubLLM-Setup-<version>.exe`
- `workspace_agent/` — Dossier sécurisé dans lequel l'agent peut lire/écrire des fichiers
- `models_locaux/` — Modèles GGUF téléchargés
- `tests/` — Tests automatiques (`python -m pytest`)
- `data/` — Configuration, conversations (les textes et images des pièces jointes sont stockés à part dans `data/attachments/`), modèles de dictée vocale (`data/voice/`), statistiques d'usage (`data/usage_stats.json`), journal de l'agent (`data/agent_journal.json`) et journal `baub.log`

## Télécharger et installer (Windows)

Téléchargez le fichier unique **`BaubLLM-Setup-<version>.exe`** sur la page [Releases](https://github.com/baubai7003/baub-llm/releases/latest), puis double-cliquez dessus.

- Installation **par utilisateur** (sans droits administrateur) dans `%LOCALAPPDATA%\Programs\BaubLLM`, avec raccourci dans le menu Démarrer (et sur le Bureau en option).
- Vos données (discussions, réglages, plugins, modèles GGUF dans `models_locaux/`) sont enregistrées dans ce dossier d'installation.
- Désinstallation depuis **Paramètres Windows → Applications → Baub LLM** (ou le raccourci « Désinstaller Baub LLM ») : l'application et ses raccourcis sont retirés, mais vos discussions, plugins et modèles locaux sont **conservés** (à supprimer manuellement si vous ne les utilisez plus).
- L'installateur n'est pas signé numériquement : au premier lancement, Windows SmartScreen peut afficher « Windows a protégé votre ordinateur » → **Informations complémentaires → Exécuter quand même**.
- Le moteur GGUF intégré (`llama-cpp-python`) est compilé pour les processeurs x64 avec AVX2 ; avec un modèle sans GGUF direct (ou sur un PC plus ancien), passez par Ollama ou un serveur `llama-server` (API compatible OpenAI).

## Lancement rapide

```powershell
python app.py
```

Puis ouvrir dans votre navigateur : `http://127.0.0.1:8000`

## Ajouter un plugin

Créez un fichier `.py` dans `plugins/` (ex: `plugins/mon_plugin.py`) avec :

```python
PLUGIN_INFO = {
    "id": "mon_plugin",
    "name": "Mon Plugin",
    "description": "Ce que fait mon plugin",
    "version": "1.0.0",
}

def ma_fonction(arguments: dict) -> str:
    texte = arguments.get("texte", "")
    return f"Résultat : {texte}"

TOOLS = [
    {
        "name": "mon_outil",
        "description": "Décrit quand l'agent doit utiliser cet outil",
        "parameters": {
            "type": "object",
            "properties": {
                "texte": {"type": "string", "description": "Le texte à traiter"}
            },
            "required": ["texte"],
        },
        "handler": ma_fonction,
    }
]
```

Cliquez ensuite sur **Recharger** dans l'onglet **Plugins** de l'interface.

## Sécurité

- Le serveur écoute uniquement sur `127.0.0.1` et refuse les requêtes dont l'hôte ou l'origine ne sont pas locaux (variable `BAUB_ALLOWED_HOSTS` pour ajouter des hôtes autorisés).
- Un plugin désactivé n'est jamais exécuté ; un plugin activé a accès à tout votre PC : n'activez que des plugins de confiance.
- Les outils marqués `"dangerous": True` dans leur plugin (écriture de fichier, lecture web, suppression de note) demandent une confirmation dans le chat avant de s'exécuter. Chaque plugin et chaque outil disposent de leur propre permission dans **Plugins** : **Demander** (confirmation pour les outils sensibles), **Autoriser sans confirmation** ou **Bloquer** (outils masqués et refusés). La permission d'un outil est prioritaire sur celle de son plugin, elle-même prioritaire sur le réglage global de **Tâches & Réglages**. Les actions annulables (écriture de fichier, notes, mémoire) sont consultables et annulables depuis le **Journal des actions de l'agent**. Ajoutez `"dangerous": True` à tout outil de plugin sensible.
- Les arguments des outils sont vérifiés (champs obligatoires, types), chaque outil a un délai maximum de 30 s et ses résultats sont limités à 8000 caractères.
- Les clés API enregistrées (`models.json`, `brave_api_key` dans `config.json`) sont chiffrées avec Windows DPAPI : illisibles pour un autre compte Windows ou sur un autre PC. Les anciennes clés en clair restent lisibles et sont chiffrées au prochain enregistrement des réglages.
- La vérification des mises à jour (au démarrage) envoie une requête à l'API GitHub (`api.github.com`) sans aucune donnée personnelle ; elle peut être désactivée dans **Tâches & Réglages** (case « Vérifier au démarrage si une nouvelle version est disponible »).

## Développement

```powershell
pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest
```

Le workflow GitHub Actions (`.github/workflows/ci.yml`) lance `ruff` et les tests sur Windows et Linux (Python 3.12 et 3.13).

## Créer BaubLLM.exe

Double-cliquez sur `Construire_exe.bat` (installe PyInstaller, lance les tests, puis construit `BaubLLM.exe` dans ce dossier).

## Créer l'installateur Windows

```powershell
.\build_installer.ps1            # reconstruit BaubLLM.exe (tests + PyInstaller) puis l'installateur
.\build_installer.ps1 -SkipExe   # réutilise dist\BaubLLM.exe déjà construit
```

Prérequis : [Inno Setup](https://jrsoftware.org/isdl.php) 6 ou 7 (`ISCC.exe` dans le PATH, dans `%LOCALAPPDATA%\Programs\Inno Setup 6`, dans `C:\Program Files (x86)\Inno Setup 6`, ou dossier indiqué par `INNO_SETUP_HOME`). Le résultat est `dist\BaubLLM-Setup-<version>.exe` (version lue dans `app.py`, script `installer\BaubLLM.iss`).

## Publier une release GitHub

Pousser un tag de version déclenche `.github/workflows/release.yml` : construction de `BaubLLM.exe` (tests + PyInstaller, moteur GGUF `llama-cpp-python` avec backend Vulkan pour les GPU NVIDIA, AMD et Intel — repli automatique sur le processeur — et replis compilation AVX2 / roue CPU), compilation de l'installateur Inno Setup, puis création de la release GitHub avec le fichier unique `BaubLLM-Setup-<version>.exe` :

```powershell
git tag v1.12.0
git push origin v1.12.0
```

## Vérifier la compatibilité avant de télécharger un modèle

Dans **Modèles & Serveurs → Télécharger un modèle**, la ligne « Ce PC : … » rappelle la RAM, la carte graphique (nom et mémoire), l'espace disque, la version du moteur GGUF intégré (`llama-cpp-python`) et son éventuelle accélération GPU.

- **Lister les fichiers** d'un dépôt Hugging Face / GitHub affiche pour chaque fichier un badge de compatibilité selon sa taille (✅ compatible, ⚠️ limite, ❌ trop gros pour la RAM ou le disque).
- Le bouton **🧪 Tester la compatibilité avec ce PC** (ou **🧪 Vérifier** sur un fichier déjà présent dans `models_locaux/`, ou **🧪** sur un fichier listé) lit l'en-tête du GGUF — localement, ou à distance par requêtes HTTP `Range` sans télécharger le fichier — et vérifie : espace disque, RAM, GPU (le modèle tient-il dans la mémoire de la carte graphique, et le moteur est-il compilé avec accélération GPU), architecture du modèle (`general.architecture`) et types de quantification par rapport au moteur `llama-cpp-python` installé. Le rapport détaille chaque point (✅ / ⚠️ / ❌).
- **Accélération GPU** : dans **Tâches & Réglages**, « Accélération GPU des modèles GGUF locaux » règle le nombre de couches déchargées sur la carte graphique (`-1` = toutes si le moteur le permet, `0` = processeur uniquement). Elle n'a d'effet que si le moteur `llama-cpp-python` installé est compilé avec un backend GPU (CUDA, Vulkan, Metal…) ; sinon le modèle s'exécute sur le processeur et la RAM, et le rapport de compatibilité l'indique clairement.
- Si le fichier est hébergé sur un serveur sans lecture partielle (`Range`), seule la taille est vérifiée.
- Les fichiers incomplets ou auxiliaires sont signalés : un module MTP/draft (ex. `mtp-...gguf`) ne contient que la couche de prédiction supplémentaire et ne peut pas être chargé seul ; un modèle découpé en plusieurs fichiers (`-00001-of-00002.gguf`) est signalé comme nécessitant toutes ses parties.

## Dictée vocale hors-ligne

Le bouton micro (à côté de 📎 dans la zone de saisie) permet de dicter un message : cliquez pour commencer à parler, puis cliquez à nouveau sur le micro pour arrêter et transcrire. Le texte reconnu est inséré **à la position du curseur** dans le champ de saisie, sans être envoyé automatiquement : vous pouvez le relire ou le corriger avant d'appuyer sur **Envoyer**. Pendant l'enregistrement, un bandeau rouge indique la durée ; **Échap** ou **Annuler** interrompt sans transcrire.

- **Fonctionnement 100 % local** : le microphone est capté par le PC qui exécute Baub LLM (`sounddevice`) et l'audio est transcrit sur place par whisper.cpp (`pywhispercpp`). L'audio reste en mémoire le temps de la transcription (jamais écrit sur disque, jamais envoyé au modèle ni à Internet). Durée maximale d'un enregistrement : 2 minutes ; un silence trop court ou sans parole est ignoré avec un message clair.
- **Modèle de dictée** : au premier usage, un bandeau propose de télécharger le modèle Whisper GGML depuis Hugging Face (`ggerganov/whisper.cpp`), avec barre de progression, reprise après interruption (`.part` + requête `Range`) et vérification d'empreinte SHA256. Deux modèles sont proposés dans **Tâches & Réglages → Dictée vocale** : **Small** (≈ 181 Mo, plus précis, par défaut) et **Base** (≈ 57 Mo, plus rapide). Les fichiers sont enregistrés dans `data/voice/` (hors archives de sauvegarde : ils sont retéléchargeables). Le téléchargement est aussi possible depuis les réglages, sans attendre le premier clic sur le micro.
- **Réglages** : **Modèle de dictée vocale hors-ligne** (`small` ou `base`, clé `voice_model` dans `config.json`) et **Langue de la dictée** (français par défaut, anglais ou détection automatique, clé `voice_language`). La langue guide whisper.cpp et améliore nettement la précision.
- **Prérequis microphone (Windows)** : vérifiez qu'un microphone est branché et que **Paramètres Windows → Confidentialité et sécurité → Microphone → Autoriser les applications de bureau à accéder à votre microphone** est activé. La disponibilité du micro est indiquée dans les réglages de dictée ; sinon un message explique le problème au clic sur le micro.
- **Hors-ligne** : après le téléchargement du modèle, la dictée fonctionne sans connexion Internet. La transcription prend généralement quelques secondes selon la longueur de l'enregistrement et la puissance du processeur.

## Dépannage : « Impossible de charger le modèle GGUF »

Un modèle récent (nouvelle architecture ou nouveau type de quantification, ex. Inkling 2) peut être refusé par le moteur `llama-cpp-python` installé dans `.venv` s'il est trop ancien. Deux solutions :

- Mettre à jour `llama-cpp-python` dans le venv (`pip install -U llama-cpp-python`), puis reconstruire `BaubLLM.exe` si vous l'utilisez ;
- ou lancer le modèle avec un `llama-server` récent (`winget install llama.cpp`, puis `llama serve -m <fichier.gguf>`) et l'ajouter dans **Modèles & Serveurs** avec le fournisseur « API compatible OpenAI » et l'URL `http://127.0.0.1:8080/v1`.

Sur ce PC (Ryzen 5 7430U), la roue officielle `llama-cpp-python 0.3.38` pour Windows compilée pour le processeur uniquement plante au démarrage (`0xc000001d`, instruction illégale). En revanche, la roue officielle **Vulkan** 0.3.38 fonctionne, accélère le GPU et retombe automatiquement sur le processeur si aucun GPU Vulkan n'est disponible. Elle est conservée dans `wheels\vulkan\` ; pour l'installer dans le venv :

```powershell
.venv\Scripts\python -m pip install --force-reinstall --no-deps wheels\vulkan\llama_cpp_python-0.3.38-py3-none-win_amd64.whl
```

La roue CPU compilée localement reste dans `wheels\` en secours (réinstallation : `.venv\Scripts\python -m pip install --force-reinstall --no-deps wheels\llama_cpp_python-0.3.38-py3-none-win_amd64.whl`). La roue Vulkan couvre les cartes NVIDIA, AMD et Intel ; c'est elle que l'installateur Windows publié embarque. Après avoir changé de roue, reconstruisez `BaubLLM.exe` (`.\build_exe.ps1`).

En cas d'échec de chargement d'un modèle GGUF, le message d'erreur affiché dans le chat inclut automatiquement le diagnostic du fichier (en-tête GGUF lu localement : architecture, nombre de couches, quantification, fichier incomplet ou module MTP, compatibilité avec le moteur installé, RAM et disque).

## Nouveautés de la version 1.12

- **Dictée vocale hors-ligne** : un bouton micro à côté de 📎 permet de dicter un message (cliquez pour parler, recliquez pour arrêter). La transcription est insérée dans le champ de saisie sans envoi automatique, pour relecture. Bandeau d'enregistrement avec chronomètre, annulation par **Échap**, détection des silences et durée maximale de 2 minutes.
- **Confidentialité** : la capture du microphone et la transcription Whisper s'exécutent entièrement sur le PC (sounddevice + pywhispercpp) ; l'audio n'est jamais écrit sur disque ni envoyé au modèle ou à Internet.
- **Modèles Whisper à la demande** : téléchargement depuis Hugging Face avec reprise, progression et vérification SHA256 dans `data/voice/` — **Small** (≈ 181 Mo, précis, par défaut) ou **Base** (≈ 57 Mo, rapide). Un bandeau guide le premier téléchargement et les réglages **Dictée vocale** permettent de choisir le modèle, la langue (français, anglais, automatique) et de voir l'état du micro.
- **Application Windows** : les moteurs de dictée (`pywhispercpp`, `sounddevice`) sont embarqués dans `BaubLLM.exe` et l'installateur ; les modèles de langue restent téléchargés à la demande.

## Nouveautés de la version 1.11

- **Prise en compte du GPU (carte graphique)** : Baub LLM détecte la carte graphique du PC (nom, mémoire, pilote) et l'affiche dans la ligne « Ce PC » de **Modèles & Serveurs**. Le test de compatibilité et le diagnostic des fichiers GGUF signalent si le modèle tient dans la mémoire du GPU et si le moteur `llama-cpp-python` installé est compilé avec accélération GPU ; sinon, la mention indique explicitement que le modèle s'exécutera sur le processeur et la RAM.
- **Accélération GPU des modèles GGUF locaux** : nouveau réglage **Accélération GPU des modèles GGUF locaux** dans **Tâches & Réglages** (nombre de couches déchargées sur la carte graphique : `-1` = toutes si le moteur le permet, `0` = processeur uniquement ; `-1` par défaut). Le moteur n'utilise le GPU que si la roue `llama-cpp-python` installée le permet (CUDA, Vulkan, Metal…) ; le réglage est alors appliqué au prochain chargement du modèle.
- **Moteur GGUF Vulkan dans l'installateur** : l'installateur Windows publié embarque `llama-cpp-python` avec le backend Vulkan, qui accélère les cartes NVIDIA, AMD et Intel sur n'importe quel PC équipé, avec repli automatique sur le processeur si aucune carte compatible (ou aucun pilote Vulkan) n'est présente. La ligne « Ce PC » et le test de compatibilité reflètent la situation réelle de chaque machine.

## Nouveautés de la version 1.10

- **Résumé automatique du contexte** : lorsqu'une discussion devient longue par rapport au budget d'historique (limite du modèle GGUF/Ollama ou « Contexte max »), les anciens messages sont résumés par le modèle (faits, décisions, préférences, chiffres, tâches et questions ouvertes) et remplacés dans l'envoi par un résumé conservé avec les 6 derniers messages. Le résumé est mis à jour de façon incrémentale à chaque compactage, découpé en plusieurs passages pour les petits modèles locaux, et affiché dans le chat sous la carte dépliable **Contexte compacté**. Il est invalidé automatiquement si l'on modifie un message résumé ou change de branche/variante, réutilisé par le **Comparateur** sans régénération, et une erreur du modèle de résumé ne bloque jamais la discussion. Case **Résumé automatique du contexte** dans **Tâches & Réglages** (activée par défaut) ; le mode Démo hors-ligne ne lance pas de résumé.
- **Jauge de contexte** : une jauge **Contexte** dans la barre supérieure du chat indique l'occupation estimée du budget d'historique (messages récents + résumé compacté, ≈ 3,3 caractères par token, hors invite système et outils). Elle passe en orange à partir de 72 % (**Compactage automatique proche**) et en rouge au-delà de 100 % (**Budget de contexte atteint**). Un clic ouvre le détail : caractères/tokens utilisés et budget, part du résumé et des messages récents, fenêtre du modèle et état du résumé automatique.

## Nouveautés de la version 1.9

- **Comparateur côte à côte** : le bouton **Comparer** (barre supérieure ou menu **⋯**) envoie la même question à deux modèles différents en parallèle, avec streaming des réponses, étapes d'agent et consommation. Le bouton **Arrêter** interrompt les deux générations, et **Garder cette réponse** enregistre la réponse choisie dans la discussion active (ou une nouvelle discussion).
- **Variantes et branches** : **Régénérer** conserve les réponses précédentes sous forme de variantes navigables (`‹ 1/2 ›`) ; **Modifier** un message utilisateur crée une branche avec sa propre réponse et ses pièces jointes. On bascule entre branches ou variantes sans rien perdre, et les exports incluent les versions alternatives.
- **Permissions par outil et journal de l'agent** : dans **Plugins**, chaque outil dispose de sa propre permission (**Hériter du plugin**, **Demander**, **Autoriser** ou **Bloquer**), prioritaire sur celle du plugin puis sur le réglage global ; les badges **sensible** et **annulable** ainsi que la permission effective sont affichés. Le **Journal des actions de l'agent** conserve les 200 dernières actions d'outils (arguments, résultat, statut) : les écritures de fichiers, modifications de notes et de mémoire peuvent y être annulées en un clic.
- **Sauvegardes automatiques** : une sauvegarde `.zip` est créée automatiquement au démarrage avant chaque changement de version de l'application, et une copie de sécurité de l'état courant est créée avant chaque restauration. Le journal de l'agent est inclus dans les archives.
- **Filtres et exports enrichis** : la barre latérale filtre les discussions par date (**Aujourd'hui**, **7 derniers jours**, **30 derniers jours**) et par modèle utilisé, en combinaison avec la recherche. L'export **Markdown (.md)** inclut les métadonnées, dates, modèles, pièces jointes, étapes d'agent et versions alternatives ; **Exporter en PDF** ouvre une version HTML imprimable (impression du navigateur), et **Exporter en JSON** fournit la discussion complète.

## Nouveautés de la version 1.8

- **Barre supérieure allégée** : le sélecteur de modèle, l'interrupteur du mode Agent et le bouton de nouvelle discussion restent visibles ; les profils, badges, tâches rapides et l'export sont regroupés dans le menu **⋯** en haut à droite (fermeture au clic extérieur, avec Échap ou après une action).
- **Recherche, épinglage et archivage des discussions** : la recherche porte sur les titres et le contenu des messages (insensible aux accents et à la casse) avec extraits surlignés, y compris dans les archives. Les discussions peuvent être épinglées (remontées en tête de liste), renommées ou archivées dans une section repliable, puis restaurées à tout moment.
- **Raccourcis clavier** : `Ctrl+K` place le curseur dans la recherche, `Ctrl+N` ouvre une nouvelle discussion.
- **Contrôle de l'agent** : le bouton **Arrêter** interrompt réellement la génération en cours et conserve la réponse partielle avec la mention « Génération interrompue ». Chaque plugin dispose aussi de sa propre permission (**Demander** pour les outils sensibles, **Autoriser sans confirmation** ou **Bloquer**) dans la page **Plugins** ; un plugin bloqué est masqué de l'agent et refusé même s'il est appelé directement.

## Nouveautés de la version 1.7

- **Interface rafraîchie** : thème clair et thème sombre repensés (palette neutre, accent unique, boutons et champs homogènes, icônes vectorielles à la place des émojis, bascule d'agent en interrupteur, meilleure lisibilité mobile et indicateur de focus clavier) ; la bascule clair/sombre existante est conservée.
- **Apparence personnalisable** (Tâches & Réglages → Apparence) : thème **Clair**, **Sombre** ou **Système** (suit le mode de Windows), couleur d'accent (sarcelle, bleu, ambre, violet), style **Calme** ou **Profond** (fond dégradé discret et panneaux translucides), densité **Confortable** ou **Compacte** et **contraste renforcé**. Les réglages s'appliquent immédiatement et sont mémorisés dans `config.json` (donc inclus dans la sauvegarde).
- **Finitions et accueil** : barre latérale repliable (état mémorisé sur ce PC), transitions plus douces entre thèmes et vues, états vides soignés ; l'écran d'accueil présente les modes IA locale, serveur distant et agent/plugins avec des actions rapides vers la configuration et les réglages. Icône de l'application, du `.exe` et de l'installateur assortie à la nouvelle palette.
- **Étapes de l'agent en direct** : en mode agent, chaque appel d'outil apparaît dans le chat dès qu'il démarre (outil, arguments, puis statut : en cours, en attente de confirmation, terminé, erreur ou refusé) avec son résultat ; la carte « Actions de l'agent » reste repliable (ouverte pendant la génération et en cas d'erreur) et indique le nombre d'étapes en échec.
- **Vision : images dans le chat** : joignez des images PNG, JPG ou WEBP (bouton 📎 ou glisser-déposer) à vos messages. Elles sont envoyées aux modèles multimodaux via Ollama (`llava`, `qwen2.5-vl`...) et les serveurs compatibles OpenAI (`gpt-4o`...), affichées en vignettes dans la zone de saisie et en aperçu dans la discussion (clic pour ouvrir en grand), stockées dans `data/attachments/` avec les autres pièces jointes (jamais en base64 dans `conversations.json`, incluses dans la sauvegarde/restauration). Les 6 images les plus récentes de la discussion (message courant prioritaire) sont transmises au modèle ; avec un modèle GGUF local direct, l'envoi d'une image est refusé avec un message explicite ; en Mode Démo, la réponse indique les images reçues. « Modifier » et « Régénérer » conservent l'image du message.

## Nouveautés de la version 1.6.1

- **Alerte de mise à jour** : au démarrage, l'application interroge la dernière release GitHub et affiche un bandeau « Version X disponible » avec le lien vers l'installateur (masquable pour cette version ; case « Vérifier au démarrage si une nouvelle version est disponible » dans **Tâches & Réglages**, activée par défaut).

## Nouveautés de la version 1.6

- **Clés API chiffrées** : les clés enregistrées (`models.json`, `brave_api_key` dans `config.json`) sont protégées par Windows DPAPI (illisibles depuis un autre compte Windows ou un autre PC).
- **Statistiques d'usage** : tokens envoyés/générés par modèle, nombre de réponses et temps passé, conservés dans `data/usage_stats.json` et consultables dans **Tâches & Réglages → Statistiques d'usage** (500 dernières réponses, réinitialisables).
- **Contexte Ollama automatique** : la taille du contexte d'un modèle Ollama est lue via `/api/show` (et mise en cache) pour adapter l'historique, les pièces jointes et l'indicateur de contexte.
- **Compatibilité avant téléchargement** : affichage de la RAM, du disque et du moteur GGUF de ce PC ; badge de compatibilité par fichier lors du listage d'un dépôt ; test détaillé (en-tête GGUF lu à distance par requêtes `Range`, architecture, quantification, RAM, disque, moteur) avant de télécharger un modèle ou sur un fichier local.
- **Gestionnaire de modèles locaux** : dans **Modèles & Serveurs**, la liste des fichiers de `models_locaux/` affiche le nombre de fichiers et la taille totale, le vrai verdict de compatibilité GGUF (en-tête lu localement, avec cache : fichier incomplet/MTP, architecture, quantification, RAM, disque), l'état « Configuré : … » / « Chargé en mémoire », la vérification détaillée, la configuration en GGUF et la suppression en deux clics (message explicite si le fichier est verrouillé par un modèle chargé).
- **Titres automatiques des discussions** : après la première réponse d'une nouvelle discussion, le modèle propose un titre court (2 à 6 mots) qui remplace le début du message ; il reste renommable à tout moment avec ✎ et un titre changé à la main n'est jamais écrasé.
- **Installateur Windows** : un fichier unique `BaubLLM-Setup-<version>.exe` publié sur les releases GitHub (Inno Setup) installe l'application par utilisateur avec raccourcis et désinstallateur ; les discussions et modèles locaux sont conservés à la désinstallation.
- **Détection des modèles** : dans le formulaire d'un modèle Ollama ou compatible OpenAI (LM Studio, vLLM, llama-server...), le bouton « 🔎 Détecter les modèles » interroge le serveur (`{URL}/api/tags` pour Ollama, `http://localhost:11434` par défaut ; `{URL}/models` pour compatible OpenAI, avec la clé API du formulaire ou la clé enregistrée) et liste les modèles disponibles ; un clic sur un modèle renseigne son nom technique.
- **Reprise et suivi des téléchargements** : un téléchargement de modèle interrompu (coupure réseau, annulation ou fermeture de l'application) conserve sa partie cachée `.part` et ses métadonnées (`data/downloads.json`). Il apparaît dans **Téléchargements incomplets** avec les boutons **▶ Reprendre** (reprise via l'en-tête HTTP `Range` ; si le serveur refuse `Range`, le téléchargement redémarre proprement) et **Supprimer**. Seuls les `.part` orphelins sans métadonnées sont supprimés au démarrage. Pendant le téléchargement, la vitesse (Mo/s) et le temps restant estimé sont affichés.
- **Sauvegarde & restauration** : dans **Tâches & Réglages**, exportez réglages, modèles configurés, discussions, pièces jointes, mémoire, profils, tâches et statistiques dans un `.zip` (`data/sauvegardes/`, 10 dernières conservées) et restaurez-le (confirmation en deux clics, sauvegarde de sécurité automatique de l'état courant avant remplacement). Les clés API chiffrées par DPAPI ne sont lisibles que sur le même PC et le même compte Windows.
- **Fiabilité** : une discussion renommée ou créée pendant une génération n'est plus écrasée ; « Régénérer » / « Modifier » ne détruit plus l'historique si le modèle échoue ; « Arrêter » enregistre la réponse partielle (« Génération interrompue ») ; message explicite si un modèle GGUF récent n'est pas pris en charge par le moteur `llama-cpp-python` installé (voir Dépannage).
- **Streaming GGUF réel** : les modèles GGUF locaux répondent token par token ; une seule instance du modèle est chargée et partagée.
- **Qualité** : `ruff` + intégration continue GitHub Actions (`.github/workflows/ci.yml`).

## Nouveautés de la version 1.5

- **Pièces jointes** : bouton 📎 (ou glisser-déposer) pour joindre PDF, Word et fichiers texte à un message. Le texte est transmis au modèle (tronqué si la fenêtre de contexte est petite) et reste disponible pour la suite de la discussion. Les images ne sont pas prises en charge (voir version 1.6.1 pour la vision).
- **Régénérer** la dernière réponse et **modifier** un message déjà envoyé (la suite est alors refaite).
- **Recherche** dans toutes les discussions (titre et contenu), au-dessus de la liste.
- **Profils de comportement** (Traducteur, Développeur, Professeur, Rédacteur, Réponses courtes) et profils personnalisés, choisis en haut du chat.
- **Tableaux Markdown** affichés correctement.

## Nouveautés de la version 1.4

- **Mémoire entre discussions** : l'assistant retient des informations sur vous (préférences, projets). Elles sont ajoutées automatiquement à chaque discussion. L'agent peut en enregistrer avec l'outil `remember` (validation demandée à chaque fois) ; vous les gérez dans **Tâches & Réglages → Mémoire de l'assistant** (`data/memory.json`). Désactivable d'une case à cocher.
- **Recherche web** : plugin « Recherche Web » (DuckDuckGo sans clé ; Brave Search si vous définissez `BRAVE_API_KEY` ou `brave_api_key` dans `data/config.json`). La requête est envoyée à un service externe : confirmation demandée avant chaque recherche.

## Nouveautés de la version 1.3

- **Appel d'outils natif** : avec Ollama et les serveurs compatibles OpenAI, l'agent utilise le mécanisme officiel d'appel d'outils (bien plus fiable que le texte). Si le modèle ne le gère pas, l'application repasse automatiquement sur l'ancien mode texte. Les modèles GGUF directs restent en mode texte.
- **Documents locaux (RAG)** : déposez vos PDF, fichiers Word et textes dans le dossier `documents/` ; l'agent les retrouve avec le plugin « Documents locaux » (à activer dans l'onglet Plugins). Recherche par mots-clés BM25, 100 % hors-ligne. Avec un modèle sur serveur distant, les extraits trouvés sont envoyés à ce serveur.
- **Compteur de tokens** : tokens réels (↑ envoyés, ↓ générés), vitesse et durée sous chaque réponse, compteur en direct pendant la génération, et indicateur de contexte en haut du chat.
- **Taille du contexte GGUF** réglable (Tâches & Réglages) ; l'historique envoyé s'adapte à la fenêtre du modèle.

## Nouveautés de la version 1.2

- Streaming réel en mode agent (les appels d'outils ne s'affichent plus, la réponse finale arrive token par token).
- Historique limité par taille (`max_context_chars`, 24 000 caractères par défaut) au lieu d'un simple nombre de messages.
- Détection des appels d'outils répétés ou mal formés, validation des arguments, timeout.
- Export d'une discussion : `GET /api/conversations/{id}/export?format=md|json`.
- Journal d'activité dans `data/baub.log`.
