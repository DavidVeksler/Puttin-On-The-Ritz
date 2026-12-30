import { defineConfig } from 'vite';
export default defineConfig({ server: { watch: { ignored: ['**/inputs/**', '**/out/**'] }, hmr: false }, optimizeDeps: { include: ['three'] } });
