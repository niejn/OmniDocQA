<script setup lang="ts">
import { computed, defineAsyncComponent, nextTick, ref } from 'vue'
import { useWorkspace } from './useWorkspace'
import { productLabel, type Query } from './support'
import ScopePicker from './ScopePicker.vue'
import Composer from './Composer.vue'

import { zh_cn } from '@nuxt/ui/locale'
import manual from './manual-illustration.svg'

const Sidebar = defineAsyncComponent(() => import('./Sidebar.vue'))
const Results = defineAsyncComponent(() => import('./Results.vue'))
const { products, product, releases, release, mode, draft, result, submitted, history, error, loading,
  fetching, notice, home, reset, changeMode, cancel, filter, loadProducts, submit } = useWorkspace()
const help = ref(false)
const menu = ref(false)
const shell = ref<HTMLElement>()
const scope = computed(() => ({ products: products.value, product: product.value, release: release.value,
  releases: releases.value, fetching: fetching.value }))
const composer = computed(() => ({ mode: mode.value, loading: loading.value, disabled: !products.value.length }))
const search = computed(() => mode.value === 'search')
const examples = computed(() => [
  ['PowerStore', '操作指南', '如何创建卷？', 'create volumes'],
  ['PowerStore', '版本核对', 'MDT-272231 属于已解决的问题吗？', 'MDT-272231'],
  ['MSA 2070/2072', '事件对照', '创建磁盘组失败，事件 6.3 和 6.4 有什么区别？', '6.3 6.4'],
  ['Prometheus', '采集配置', '如何设置 fallback_scrape_protocol？', 'fallback_scrape_protocol'],
].filter(([name]) => products.value.some(p => p.name === name)))
const steps = [
  ['选择资料范围', '按产品和手册版本筛选。跨版本比较请分别查询。'],
  ['提问或搜索', '技术问答生成带引用的回答，产品手册只搜索原文。'],
  ['核实引用', '点击编号查看条目和原文。设备变更前先核实适用条件。'],
]
function focus(selector = 'textarea') {
  nextTick(() => shell.value?.querySelector<HTMLElement>(selector)?.focus())
}
let focusAfterHistory = false
function historyClosed(event: Event) {
  if (!focusAfterHistory) return
  event.preventDefault()
  focusAfterHistory = false
  focus()
}
function fresh(ask = false) {
  focusAfterHistory = menu.value
  menu.value = false
  reset()
  if (ask) changeMode('ask')
  draft.value = ''
  focus()
}
function selectHistory(q: Query) {
  menu.value = false
  submit(q)
}
function example([name,,question,keyword]: string[]) {
  submit({ product: name, release: name === product.value ? release.value || null : null,
    question: search.value ? keyword : question, mode: mode.value })
}
</script>
<template>
  <UApp :locale="zh_cn">
    <div ref="shell" class="od-web">
      <header class="site-header">
        <div class="site-inner">
          <button class="site-logo" aria-label="OmniDocQA 首页" @click="fresh(true)"><UIcon name="i-lucide-layers" />OmniDocQA</button>
          <span class="site-name">产品技术支持</span>
          <nav class="site-modes" aria-label="查询方式">
            <button data-testid="mode-ask" :aria-pressed="!search" @click="changeMode('ask')">技术问答</button>
            <button data-testid="mode-search" :aria-pressed="search" @click="changeMode('search')">产品手册</button>
          </nav>
          <nav class="site-tools" aria-label="工作台工具">
            <USlideover v-model:open="menu" title="本次记录" description="仅保留在当前页面，刷新后清空。" :content="{ onCloseAutoFocus: historyClosed }"
              :ui="{ overlay: 'od-scrim', content: 'od-history', body: 'p-0 sm:p-0 overflow-hidden' }">
              <button data-testid="history-open" aria-label="本次记录"><UIcon name="i-lucide-history" /><span>本次记录</span></button>
              <template #body><Sidebar :history="history" :current="submitted" @fresh="fresh(true)" @clear="history=[]" @select="selectHistory" /></template>
            </USlideover>
            <UModal v-model:open="help" :ui="{ overlay: 'od-scrim', content: 'od-help' }" title="使用说明">
              <button data-testid="help-open" aria-label="使用说明"><UIcon name="i-lucide-circle-help" /><span>使用说明</span></button>
              <template #body>
                <ol class="help-steps">
                  <li v-for="([title, body], i) in steps" :key="title"><span>{{ i + 1 }}</span><div><strong>{{ title }}</strong><p>{{ body }}</p></div></li>
                </ol>
                <p class="help-note">每轮提问相互独立，仅在本次页面保留历史。<br>请勿粘贴密码、密钥或其他敏感信息。</p>
                <UButton class="od-primary mt-5 float-right" @click="help=false">知道了</UButton>
              </template>
            </UModal>
          </nav>
        </div>
      </header>
      <main v-if="home" class="landing-scroll">
        <div class="landing">
          <div class="intro">
            <div>
              <h1>{{ search ? '搜索产品手册' : '查手册，定位产品故障' }}</h1>
              <p>{{ search ? '检索技术文档、发行说明与事件手册，仅展示原文。' : '选择产品和版本，输入故障现象、事件编号或报错原文。' }}</p>
            </div>
            <img :src="manual" alt="" />
          </div>
          <Composer v-model="draft" v-bind="composer" home @submit="submit()">
            <ScopePicker v-bind="scope" @filter="filter" />
          </Composer>
          <p class="od-notice" role="status">{{ notice || (fetching ? '正在读取产品目录…' : '') }}</p>
          <section v-if="examples.length" class="od-examples">
            <h2>{{ search ? '示例搜索' : '示例问题' }}</h2>
            <div>
              <button v-for="item in examples" :key="item[2]" @click="example(item)">
                <small>{{ item[1] }}</small><span>{{ search ? item[3] : item[2] }}</span>
                <span class="example-product">{{ productLabel(item[0]) }}</span><UIcon name="i-lucide-arrow-up-right" />
              </button>
            </div>
          </section>
        </div>
      </main>
      <main v-else class="work-area">
        <div v-if="products.length" class="work-toolbar">
          <ScopePicker v-bind="scope" @filter="filter" />
          <UButton icon="i-lucide-plus" data-testid="fresh" :aria-label="search ? '重新搜索' : '新建问答'" variant="outline" color="neutral" class="bg-white" @click="fresh()">
            {{ search ? '重新搜索' : '新建问答' }}
          </UButton>
        </div>
        <Results @cancel="cancel(); focus()" v-if="submitted && result && result.status !== 'no_evidence' && result.evidence.length" :result="result" :submitted="submitted">
          <Composer v-model="draft" v-bind="composer" @submit="submit()" />
        </Results>
        <div v-else class="od-state-scroll">
          <div class="od-state-card">
            <h1 v-if="submitted">{{ submitted.question }}</h1>
            <section class="od-state" :class="{ 'od-failed': error }" :data-testid="result ? 'answer' : undefined" aria-live="polite">
              <template v-if="loading">
                <UIcon name="i-lucide-loader-circle" class="animate-spin" />
                <h2>{{ search ? '正在搜索手册' : '正在核对手册与版本' }}</h2>
                <p>{{ search ? '正在检索所选范围的产品资料。' : '正在检索资料并核对引用，请稍候。' }}</p>
                <UButton data-testid="cancel" variant="outline" color="neutral" @click="cancel(); focus()">取消查询</UButton>
              </template>
              <template v-else-if="error">
                <UIcon name="i-lucide-triangle-alert" />
                <h2>暂时无法查询</h2><p role="alert">{{ error }}</p>
                <UButton data-testid="retry" class="od-primary" @click="products.length ? submit() : loadProducts()" :disabled="!!products.length && !draft.trim()">
                  {{ submitted && draft.trim() !== submitted.question ? '提交修改后的问题' : '重试' }}
                </UButton>
              </template>
              <template v-else>
                <UIcon name="i-lucide-search" />
                <h2>{{ release ? '当前版本未找到匹配条目' : '当前范围未找到匹配条目' }}</h2>
                <p>{{ result?.answer }}</p>
                <UButton class="od-primary" @click="reset(); focus('[data-testid=product]')">修改筛选</UButton>
              </template>
            </section>
            <Composer v-if="products.length" v-model="draft" v-bind="composer" @submit="submit()" />
          </div>
        </div>
      </main>
    </div>
  </UApp>
</template>
