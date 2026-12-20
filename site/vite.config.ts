import { defineConfig } from 'vite';

// The built site is committed to ../docs, which GitHub Pages serves.
export default defineConfig({
  base: './',
  build: {
    outDir: '../docs',
    emptyOutDir: true,
    assetsDir: 'app',
    chunkSizeWarningLimit: 900,
  },
  server: { port: 5183, host: '127.0.0.1' },
  preview: { port: 5184, host: '127.0.0.1' },
});
