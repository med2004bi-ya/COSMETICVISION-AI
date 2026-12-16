import type { BatchSummary, ErrorEnvelope } from './types';

/** API base, e.g. "/api" in development (Vite proxy) or "https://host/api". */
export const API_BASE = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '') || '/api';

const API_ORIGIN = /^https?:\/\//i.test(API_BASE) ? new URL(API_BASE).origin : '';

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details?: unknown;

  constructor(message: string, status: number, code: string, details?: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

/**
 * Turn a backend path ("/api/inspections/1/video") into a browser URL.
 * In dev the Vite proxy serves /api; with an absolute API base we reuse its origin.
 */
export function assetUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  if (/^https?:\/\//i.test(path)) return path;
  if (API_ORIGIN) return `${API_ORIGIN}${path}`;
  return path;
}

/** Normalise any thrown value into an ApiError (keeps AbortError semantics). */
export function toApiError(error: unknown): ApiError {
  if (error instanceof ApiError) return error;
  if (error instanceof DOMException && error.name === 'AbortError') {
    return new ApiError('Requête annulée.', 0, 'aborted');
  }
  if (error instanceof Error) {
    return new ApiError(error.message || 'Erreur inattendue.', 0, 'client_error');
  }
  return new ApiError('Erreur inattendue.', 0, 'client_error');
}

export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError';
}

function errorMessage(status: number): string {
  switch (status) {
    case 404:
      return 'La ressource demandée est introuvable.';
    case 409:
      return "Cette action n'est pas disponible dans l'état actuel de l'inspection.";
    case 413:
      return 'Le fichier est trop volumineux.';
    case 415:
      return 'Ce format de vidéo n’est pas pris en charge.';
    case 422:
      return 'Les données envoyées sont invalides.';
    case 503:
      return "Le service d'inspection est momentanément indisponible.";
    default:
      return 'Le serveur a renvoyé une erreur inattendue.';
  }
}

// Backend error messages are English; these codes have a stable French
// wording matching what the UI shows for the same errors detected client-side.
const CODE_MESSAGES: Record<string, string> = {
  unsupported_media_type: 'Ce format de fichier vidéo n’est pas pris en charge.',
  file_too_large: 'Le fichier dépasse la taille maximale autorisée par le backend.',
  empty_file: 'Le fichier sélectionné est vide.',
  missing_filename: 'Le fichier envoyé n’a pas de nom.',
  upload_failed: 'La vidéo n’a pas pu être enregistrée par le backend.',
};

function toApiErrorFromResponse(status: number, payload: unknown): ApiError {
  const envelope = payload as ErrorEnvelope | null;
  const code = envelope?.error?.code ?? (status === 0 ? 'network_error' : 'http_error');
  const message = CODE_MESSAGES[code] ?? envelope?.error?.message?.trim() ?? errorMessage(status);
  return new ApiError(message, status, code, envelope?.error?.details);
}

export async function request<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init.headers ?? {}),
      },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') throw error;
    throw new ApiError(
      'Le serveur CosmeticVision est injoignable. Vérifiez que le backend est démarré.',
      0,
      'network_error',
    );
  }

  const text = await response.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text) as unknown;
    } catch {
      payload = null;
    }
  }

  if (!response.ok) {
    throw toApiErrorFromResponse(response.status, payload);
  }
  return payload as T;
}

export interface UploadOptions {
  onUploadProgress?: (percent: number) => void;
  signal?: AbortSignal;
}

/** Upload a video with real upload-progress events (XHR is required for that). */
export function uploadInspection(file: File, options: UploadOptions = {}): Promise<BatchSummary> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/inspections`);
    xhr.setRequestHeader('Accept', 'application/json');
    xhr.responseType = 'text';

    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable && event.total > 0) {
        options.onUploadProgress?.(Math.round((event.loaded / event.total) * 100));
      }
    };

    xhr.onload = () => {
      let payload: unknown = null;
      if (xhr.responseText) {
        try {
          payload = JSON.parse(xhr.responseText) as unknown;
        } catch {
          payload = null;
        }
      }
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(payload as BatchSummary);
        return;
      }
      reject(toApiErrorFromResponse(xhr.status, payload));
    };

    xhr.onerror = () => {
      reject(
        new ApiError(
          'Le téléversement a échoué : le serveur est injoignable.',
          0,
          'network_error',
        ),
      );
    };
    xhr.onabort = () => {
      reject(new DOMException('Upload annulé', 'AbortError'));
    };

    const abort = () => xhr.abort();
    options.signal?.addEventListener('abort', abort, { once: true });

    const form = new FormData();
    form.append('file', file);
    xhr.send(form);
  });
}
