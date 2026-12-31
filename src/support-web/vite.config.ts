import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import ui from '@nuxt/ui/vite'

export default defineConfig({
  plugins: [
    vue(),
    ui({
      colorMode: false,
      ui: { colors: { primary: 'blue', neutral: 'slate' } },
      icon: { clientBundle: { scan: true } },
    }),
  ],
  server: { proxy: { '/agent/api': 'http://127.0.0.1:8000' } },
})
