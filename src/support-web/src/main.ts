import { createApp } from 'vue'
import { createRouter, createWebHistory } from 'vue-router'
import ui from '@nuxt/ui/vue-plugin'
import App from './App.vue'
import './style.css'
import './desktop.css'

const router = createRouter({
  history: createWebHistory(),
  routes: [{ path: '/', component: App }],
})
createApp(App).use(router).use(ui).mount('#app')
