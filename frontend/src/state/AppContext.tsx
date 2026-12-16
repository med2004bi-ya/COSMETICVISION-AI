import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react';
import { getHealth, getSettings } from '../api/endpoints';
import type { HealthResponse, SettingsResponse } from '../api/types';
import { toApiError, type ApiError } from '../api/client';
import type { ThresholdValues } from '../lib/thresholds';

interface AppContextValue {
  settings: SettingsResponse | null;
  settingsLoading: boolean;
  settingsError: ApiError | null;
  refreshSettings: () => Promise<void>;
  applySettings: (next: SettingsResponse) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: ApiError | null;
  refreshHealth: () => Promise<void>;
}

const AppContext = createContext<AppContextValue | null>(null);

export const HEALTH_REFRESH_MS = 30_000;

export function AppProvider({ children }: { children: ReactNode }) {
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [settingsLoading, setSettingsLoading] = useState(true);
  const [settingsError, setSettingsError] = useState<ApiError | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<ApiError | null>(null);

  const refreshSettings = useCallback(async () => {
    try {
      const next = await getSettings();
      setSettings(next);
      setSettingsError(null);
    } catch (error) {
      setSettingsError(toApiError(error));
    } finally {
      setSettingsLoading(false);
    }
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      const next = await getHealth();
      setHealth(next);
      setHealthError(null);
    } catch (error) {
      setHealth(null);
      setHealthError(toApiError(error));
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const applySettings = useCallback((next: SettingsResponse) => {
    setSettings(next);
    setSettingsError(null);
    setSettingsLoading(false);
  }, []);

  useEffect(() => {
    void refreshSettings();
    void refreshHealth();
  }, [refreshSettings, refreshHealth]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void refreshHealth();
    }, HEALTH_REFRESH_MS);
    return () => window.clearInterval(timer);
  }, [refreshHealth]);

  const value = useMemo<AppContextValue>(
    () => ({
      settings,
      settingsLoading,
      settingsError,
      refreshSettings,
      applySettings,
      health,
      healthLoading,
      healthError,
      refreshHealth,
    }),
    [
      settings,
      settingsLoading,
      settingsError,
      refreshSettings,
      applySettings,
      health,
      healthLoading,
      healthError,
      refreshHealth,
    ],
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
}

export function useAppContext(): AppContextValue {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error('useAppContext must be used inside <AppProvider>');
  }
  return context;
}

/**
 * Thresholds currently in effect, exactly as returned by GET /api/settings.
 * Returns null until the backend settings have been loaded: the UI never
 * substitutes hardcoded values for them.
 */
export function useThresholds(): ThresholdValues | null {
  const { settings } = useAppContext();
  if (!settings) return null;
  return {
    defect_non_conforme_threshold: settings.defect_non_conforme_threshold,
    defect_verifier_threshold: settings.defect_verifier_threshold,
    clarity_insufficient_threshold: settings.clarity_insufficient_threshold,
  };
}
