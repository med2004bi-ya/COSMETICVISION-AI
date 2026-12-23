# Guide d’utilisation de CosmeticVision AI

## Rôle de l’application

CosmeticVision AI analyse une vidéo de flacons sur convoyeur. Elle produit un lot d’inspection, suit les bouteilles détectées, analyse un crop par bouteille quand il est admissible et présente un verdict accompagné de scores. L’analyse des défauts utilise Gemini. Le système peut aussi fonctionner en mode simulé pour les démonstrations et essais techniques.

## Démarrage local (développeur)

Les commandes ci-dessous sont adaptées au dépôt du projet. Installer les dépendances backend depuis `backend/requirements.txt`, configurer `backend/.env` à partir de `.env.example`, puis démarrer l’API avec `python -m uvicorn app.main:app --reload --port 8000` depuis le dossier `backend`. Installer les dépendances frontend avec `npm install`, puis lancer `npm run dev` depuis `frontend`.

Le frontend de développement est servi par Vite, généralement sur `http://localhost:5173`. L’API est disponible sur le port 8000 et la documentation technique interactive sur `/docs`.

## Lancer une inspection

1. Ouvrir la page de dépôt de vidéo.
2. Sélectionner une vidéo compatible et respecter la taille maximale configurée (200 Mo par défaut).
3. Envoyer la vidéo. L’API crée un lot et retourne son identifiant ; le traitement est asynchrone.
4. Suivre l’état et la progression sur la page de lot.
5. À la fin, consulter la liste des produits et leurs verdicts.
6. Ouvrir les détails d’un produit pour consulter les scores et informations disponibles.
7. Si disponible, consulter la vidéo annotée et le crop du produit.
8. Exporter le rapport CSV ou JSON pour un lot terminé.

## Comprendre les statuts

- Lot `PENDING` : en attente du worker.
- Lot `PROCESSING` : analyse en cours.
- Lot `COMPLETED` : traitement terminé ; consulter les résultats, y compris les produits à vérifier.
- Lot `FAILED` : traitement du lot échoué ; lire le message d’erreur et corriger le problème avant de relancer.
- Produit `CONFORME` : tous les scores de défaut sont sous le seuil de vérification et l’image a passé le contrôle de clarté.
- Produit `NON_CONFORME` : au moins un score de défaut atteint le seuil de non-conformité et l’image a passé le contrôle de clarté.
- Produit `A_VERIFIER` : image inexploitable, réponse incomplète/erreur ou score nécessitant une revue humaine.

## Mode simulé

Lorsque `GEMINI_MOCK_MODE=true`, aucun appel réel à Gemini n’est effectué. Les résultats sont simulés et doivent être identifiés comme tels (`is_mock`). Ne pas utiliser les résultats simulés pour libérer ou rejeter une production.

## API utile

- `GET /api/health` : santé de l’application.
- `POST /api/inspections` : envoyer une vidéo et créer un lot.
- `GET /api/inspections/{batch_id}` : état du lot.
- `GET /api/inspections/{batch_id}/progress` : progression.
- `GET /api/inspections/{batch_id}/results` : résultats du lot et produits.
- `GET /api/inspections/{batch_id}/video` : vidéo annotée pour un lot terminé.
- `GET /api/inspections/{batch_id}/products/{track_id}/crop` : crop d’un produit, si disponible.
- `GET /api/inspections/{batch_id}/report/csv` et `/report/json` : rapports d’un lot terminé.
- `GET /api/history` : historique paginé des lots.
- `GET/POST /api/settings` : lecture et mise à jour de réglages autorisés.

## Bonnes pratiques

Traiter `A_VERIFIER` comme une demande de revue, vérifier que le lot n’est pas en mode simulé, ne pas interpréter les probabilités comme des mesures certifiées, et suivre la procédure qualité approuvée du site pour toute décision de libération.
