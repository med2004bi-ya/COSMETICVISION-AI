import { useEffect, useRef, useState } from 'react';
import { ApiError, isAbortError, toApiError, uploadInspection } from '../api/client';
import { UploadDropzone } from '../components/UploadDropzone';
import { Notice, Spinner } from '../components/States';
import { formatBytes } from '../lib/format';
import { inspectionHref } from '../lib/router';
import { useAppContext } from '../state/AppContext';

function fileExtension(name: string): string {
  const index = name.lastIndexOf('.');
  return index >= 0 ? name.slice(index + 1).toLowerCase() : '';
}

export function UploadPage() {
  const { settings, settingsError, refreshSettings } = useAppContext();
  // Limits come exclusively from GET /api/settings. When they are not loaded
  // (backend unreachable), no hardcoded values are shown: the backend remains
  // the source of truth and validates the file when it is uploaded.
  const extensions: readonly string[] | null = settings?.allowed_video_extensions ?? null;
  const maxSizeMb: number | null = settings?.max_upload_size_mb ?? null;

  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<ApiError | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    // Refresh limits once in case the backend settings changed since app load.
    void refreshSettings();
  }, [refreshSettings]);

  const selectFile = (candidate: File) => {
    setError(null);
    const ext = fileExtension(candidate.name);
    if (candidate.size === 0) {
      setFile(null);
      setFileError('Le fichier sélectionné est vide.');
      return;
    }
    if (extensions && !extensions.includes(ext)) {
      setFile(null);
      setFileError(
        `Format « ${ext ? `.${ext}` : 'inconnu'} » non pris en charge. Formats acceptés : ${extensions
          .map((item) => `.${item}`)
          .join(', ')}.`,
      );
      return;
    }
    if (maxSizeMb !== null && candidate.size > maxSizeMb * 1024 * 1024) {
      setFile(null);
      setFileError(
        `Le fichier dépasse la taille maximale autorisée de ${maxSizeMb} Mo (${formatBytes(candidate.size)}).`,
      );
      return;
    }
    setFileError(null);
    setProgress(0);
    setFile(candidate);
  };

  const startUpload = async () => {
    if (!file || uploading) return;
    setError(null);
    setUploading(true);
    setProgress(0);
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const batch = await uploadInspection(file, {
        onUploadProgress: (percent) => setProgress(percent),
        signal: controller.signal,
      });
      window.location.hash = inspectionHref(batch.id);
    } catch (err) {
      if (isAbortError(err)) {
        setProgress(0);
      } else {
        setError(toApiError(err));
      }
    } finally {
      setUploading(false);
      abortRef.current = null;
    }
  };

  const cancelUpload = () => {
    abortRef.current?.abort();
  };

  const resetFile = () => {
    setFile(null);
    setFileError(null);
    setError(null);
    setProgress(0);
  };

  return (
    <div className="page-stack">
      <header className="page-header">
        <div>
          <p className="eyebrow">Nouvelle inspection</p>
          <h1>Analyser une vidéo de convoyage</h1>
          <p className="page-header__subtitle">
            Déposez une vidéo de flacons cosmétiques. Les flacons sont détectés et suivis localement
            (YOLOv8n + ByteTrack), puis chaque flacon est évalué par l’API Gemini Decisions à partir
            de son meilleur crop.
          </p>
        </div>
      </header>

      {settings?.gemini.mode === 'mock' ? (
        <Notice tone="mock" title="Mode simulation actif">
          L’inspection se déroulera sans appeler l’API Gemini&nbsp;: les résultats seront marqués
          « SIMULÉ » et ne constituent pas de vraies prédictions.
        </Notice>
      ) : null}
      {settings?.gemini.mode === 'unconfigured' ? (
        <Notice tone="warning" title="Analyse Gemini non configurée">
          Aucune clé API n’est configurée côté backend et le mode simulation est désactivé. Les
          flacons seront classés <strong>A_VERIFIER</strong> par repli sécurisé.
        </Notice>
      ) : null}
      {settingsError && !settings ? (
        <Notice tone="warning" title="Paramètres du backend indisponibles">
          Les formats acceptés et la taille maximale n’ont pas pu être chargés depuis le backend
          ({settingsError.message}). Aucune valeur par défaut n’est affichée&nbsp;: le fichier sera
          validé par le backend au moment de l’envoi.
        </Notice>
      ) : null}

      <section className="card">
        <UploadDropzone
          onFile={selectFile}
          disabled={uploading}
          extensions={extensions}
          maxSizeMb={maxSizeMb}
        />

        {fileError ? (
          <div className="inline-error" role="alert">
            {fileError}
          </div>
        ) : null}

        {file ? (
          <div className="selected-file">
            <div className="selected-file__info">
              <span className="selected-file__icon" aria-hidden="true">
                ▶
              </span>
              <div>
                <p className="selected-file__name">{file.name}</p>
                <p className="selected-file__meta">
                  {formatBytes(file.size)} · {file.type || 'type inconnu'}
                </p>
              </div>
            </div>
            {!uploading ? (
              <button type="button" className="btn btn--small btn--ghost" onClick={resetFile}>
                Retirer
              </button>
            ) : null}
          </div>
        ) : null}

        {uploading ? (
          <div className="upload-progress" aria-live="polite">
            <div className="upload-progress__head">
              <span>
                <Spinner label={progress >= 100 ? 'Traitement de la réponse du serveur…' : 'Téléversement en cours…'} />
              </span>
              <strong>{progress} %</strong>
            </div>
            <div
              className="progress__track progress__track--info"
              role="progressbar"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={progress}
              aria-label="Progression du téléversement"
            >
              <div className="progress__fill progress__fill--animated" style={{ width: `${progress}%` }} />
            </div>
            <button type="button" className="btn btn--small btn--ghost" onClick={cancelUpload}>
              Annuler l’envoi
            </button>
          </div>
        ) : null}

        {error ? (
          <Notice tone="danger" title="Le téléversement a échoué">
            <p>{error.message}</p>
            <p className="notice__meta">
              Code&nbsp;: <code>{error.code}</code>
              {error.status > 0 ? (
                <>
                  {' '}
                  · HTTP <code>{error.status}</code>
                </>
              ) : null}
            </p>
          </Notice>
        ) : null}

        <div className="upload-actions">
          <button
            type="button"
            className="btn btn--primary btn--large"
            onClick={startUpload}
            disabled={!file || uploading}
          >
            {uploading ? 'Envoi en cours…' : 'Lancer l’inspection'}
          </button>
          {settings ? (
            <span className="muted">
              Seuils actuels&nbsp;: non-conformité ≥{' '}
              {Math.round(settings.defect_non_conforme_threshold * 100)} %, vérification ≥{' '}
              {Math.round(settings.defect_verifier_threshold * 100)} %
            </span>
          ) : null}
        </div>
      </section>

      <section className="steps-grid" aria-label="Étapes du traitement">
        <div className="step-card">
          <span className="step-card__num">1</span>
          <h2>Dépôt et mise en file</h2>
          <p>La vidéo est envoyée au backend et une inspection est créée immédiatement (statut « En attente »).</p>
        </div>
        <div className="step-card">
          <span className="step-card__num">2</span>
          <h2>Détection et suivi</h2>
          <p>YOLOv8n localise les flacons image par image et ByteTrack les suit pour retenir le meilleur crop de chacun.</p>
        </div>
        <div className="step-card">
          <span className="step-card__num">3</span>
          <h2>Décision IA</h2>
          <p>Pour chaque flacon, une requête Gemini Decisions évalue 7 questions (6 défauts + netteté) et le moteur de décision applique les seuils.</p>
        </div>
        <div className="step-card">
          <span className="step-card__num">4</span>
          <h2>Résultats et rapports</h2>
          <p>Verdicts, vidéo annotée, crops, rapports CSV et JSON sont disponibles dans la page de l’inspection.</p>
        </div>
      </section>
    </div>
  );
}
