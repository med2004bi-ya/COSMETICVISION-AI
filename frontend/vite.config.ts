import { defineConfig, loadEnv } from 'vite';

// No React plugin is required: Vite's built-in esbuild transform compiles
// TSX with the automatic JSX runtime (see tsconfig "jsx": "react-jsx").
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '');
  const proxyTarget = env.VITE_DEV_PROXY_TARGET || 'http://127.0.0.1:8000';

  return {
    server: {
      port: 5173,
      strictPort: true,
      proxy: {
        '/api': {
          target: proxyTarget,
          changeOrigin: true,
        },
      },
    },
    preview: {
      port: 4173,
      strictPort: true,
    },
    esbuild: {
      jsx: 'automatic',
    },
    build: {
      outDir: 'dist',
      sourcemap: false,
    },
  };
});
