import { defineConfig } from 'vite';

// In development the API runs on :8000 (uvicorn app.server:app); in production FastAPI serves web/dist itself.
export default defineConfig({
  server: { port: 5173, proxy: { '/api': 'http://127.0.0.1:8000' } },
  build: { outDir: 'dist', chunkSizeWarningLimit: 1500 },
});
