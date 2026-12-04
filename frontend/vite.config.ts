import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const backend = loadEnv(mode, process.cwd(), '').ECOSORT_BACKEND || 'http://127.0.0.1:8000'
  const proxy = { '/api': backend, '/media': backend }
  return { plugins: [react(), tailwindcss()], server: { proxy }, preview: { proxy } }
})
