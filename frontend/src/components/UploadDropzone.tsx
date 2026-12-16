import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { classNames } from '../lib/format';

export function UploadDropzone({
  onFile,
  disabled = false,
  extensions,
  maxSizeMb,
}: {
  onFile: (file: File) => void;
  disabled?: boolean;
  /** Accepted extensions from GET /api/settings, or null while unknown. */
  extensions: readonly string[] | null;
  /** Maximum upload size in MB from GET /api/settings, or null while unknown. */
  maxSizeMb: number | null;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const accept = extensions ? extensions.map((ext) => `.${ext}`).join(',') : undefined;
  let hint: string;
  if (extensions && maxSizeMb !== null) {
    hint = `Formats acceptés\u00a0: ${extensions.map((ext) => `.${ext}`).join(', ')} · Taille maximale\u00a0: ${maxSizeMb}\u00a0Mo`;
  } else if (extensions) {
    hint = `Formats acceptés\u00a0: ${extensions.map((ext) => `.${ext}`).join(', ')}`;
  } else if (maxSizeMb !== null) {
    hint = `Taille maximale\u00a0: ${maxSizeMb}\u00a0Mo`;
  } else {
    hint = 'Formats et taille maximale vérifiés par le backend.';
  }

  const handleDrop = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    setDragging(false);
    if (disabled) return;
    const file = event.dataTransfer.files?.[0];
    if (file) onFile(file);
  };

  const handleDragOver = (event: DragEvent<HTMLButtonElement>) => {
    event.preventDefault();
    if (!disabled) setDragging(true);
  };

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) onFile(file);
    // Allow selecting the same file again after an error.
    event.target.value = '';
  };

  return (
    <div className={classNames('dropzone-wrap', disabled && 'dropzone-wrap--disabled')}>
      <input
        ref={inputRef}
        className="visually-hidden"
        type="file"
        accept={accept}
        onChange={handleChange}
        disabled={disabled}
        tabIndex={-1}
        aria-hidden="true"
      />
      <button
        type="button"
        className={classNames('dropzone', dragging && 'dropzone--dragging')}
        onClick={() => inputRef.current?.click()}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={() => setDragging(false)}
        disabled={disabled}
      >
        <span className="dropzone__icon" aria-hidden="true">
          <svg viewBox="0 0 48 48">
            <rect x="6" y="9" width="36" height="30" rx="5" fill="none" strokeWidth="2" />
            <path d="M24 31V17m0 0-5.5 5.5M24 17l5.5 5.5" fill="none" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            <circle cx="36" cy="14" r="1.6" />
          </svg>
        </span>
        <span className="dropzone__title">
          {dragging ? 'Relâchez la vidéo pour la sélectionner' : 'Glissez-déposez une vidéo ici'}
        </span>
        <span className="dropzone__subtitle">ou cliquez pour parcourir vos fichiers</span>
        <span className="dropzone__hint">{hint}</span>
      </button>
    </div>
  );
}
