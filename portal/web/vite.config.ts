import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': process.env.PORTAL_DEV_API ?? 'http://127.0.0.1:18782' } },
  build: { rollupOptions: { output: { manualChunks: id => id.includes('/node_modules/echarts/') || id.includes('/node_modules/zrender/') ? 'charts' : undefined } } },
});
