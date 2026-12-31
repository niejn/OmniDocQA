<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import Sources from './Sources.vue'
import { eventRecords, severity } from './manualEvents'
import { pageLabel, productLabel, type Answer, type Query } from './support'
import './results.css'

const props = defineProps<{ result: Answer; submitted: Query }>()
const emit = defineEmits<{ cancel: [] }>()
const search = computed(() => props.submitted.mode === 'search')
const items = computed(() => props.result.evidence)
// Keep a stable key across streamed snapshots, including two events on the
// same page. The occurrence suffix also handles duplicate search results.
const itemKeys = computed(() => {
  const counts = new Map<string, number>()
  return items.value.map(item => {
    const id = JSON.stringify([item.file, item.page, item.issue_id, item.excerpt])
    const occurrence = counts.get(id) ?? 0
    counts.set(id, occurrence + 1)
    return id + occurrence
  })
})
const retrieval = computed(() => props.result.retrieval)
const pending = computed(() => props.result.pending)
const phase = computed(() => pending.value === 'verifying' ? '正在对照原文复核' : '正在生成回答')
const answered = computed(() => !pending.value && !search.value && props.result.verification !== 'rejected'
  && props.result.status === 'answered' && ['llm', 'fact'].includes(props.result.mode)
  && items.value.length > 0 && !!props.result.answer.trim())
const generated = computed(() => answered.value && props.result.mode === 'llm')
const fact = computed(() => answered.value && props.result.mode === 'fact')
const timings = computed(() => {
  const ms = retrieval.value?.timing_ms
  if (!ms) return []
  return Object.entries({ retrieval: '检索', generation: '生成', verification: '复核', total: '总计' })
    .filter(([key]) => Number.isFinite(ms[key]) && ms[key] >= 0)
    .map(([key, label]) => ({ key, label, value: ms[key].toLocaleString('zh-CN', { maximumFractionDigits: 2 }) }))
})
const cited = computed(() => {
  if (!answered.value) return []
  const ids = Array.from(props.result.answer.matchAll(/\[(\d+)\]/g), match => Number(match[1]) - 1)
  return [...new Set(ids.filter(id => items.value[id]))]
})
// Emphasize only a short, complete opening sentence supplied by the model.
const parts = computed(() => props.result.answer.split(/(\[\d+\])/g).map((text, i) => {
  const index = Number(text.match(/^\[(\d+)\]$/)?.[1]) - 1
  const lead = i === 0 && generated.value && !events.value.length
    ? text.match(/^[^。！？\n]{1,40}[。！？]/)?.[0] || '' : ''
  return { lead, text: text.slice(lead.length), index: cited.value.includes(index) ? index : -1 }
}))
const selected = ref(0)
const current = computed(() => items.value[selected.value])
// Keep a leading ticket number in the scope line when it unambiguously
// identifies the only source. The full question remains in the submitted query.
const questionTitle = computed(() => {
  const question = props.submitted.question
  const id = current.value?.issue_id
  if (!generated.value || items.value.length !== 1 || !id || !/^[A-Z]+-\d+$/i.test(id)) return question
  const tail = question.slice(id.length)
  return question.startsWith(id) && /^\s+\S/.test(tail) ? tail.trimStart() : question
})
const events = computed(() => {
  const { question, product } = props.submitted
  if (!product.startsWith('MSA') || search.value) return []
  const ids = [...new Set(question.match(/\d+(?:\.\d+)+/g))]
  if (ids.length < 2) return []
  const found = new Map<string, { code: string; index: number; level: keyof typeof severity; description: string }>()
  for (const [index, item] of items.value.entries()) {
    for (const { code, level, details: raw } of eventRecords(item.excerpt)) {
      if (!ids.includes(code) || (found.has(code) && item.issue_id !== code)) continue
      const details = raw.split(/<serial number>\)\s*/i).pop() || raw
      const description = details.split(/Recommended action:|\.\s/i)[0].trim()
      found.set(code, { code, index, level, description })
    }
  }
  return found.size > 1 ? [...found.values()].sort((a,b) => ids.indexOf(a.code) - ids.indexOf(b.code)) : []
})
const stages = computed(() => {
  const r = retrieval.value
  return r ? [
    { name: '向量', count: r.dense }, { name: '关键词', count: r.sparse },
    { name: '融合', count: r.fused }, { name: '重排', count: r.reranked },
  ] : []
})
const maximum = computed(() => Math.max(1, ...stages.value.map(stage => stage.count)))
const reviewed = computed(() => props.result.verification === 'verified' && generated.value)
const rejected = computed(() => !pending.value && props.result.verification === 'rejected')
const scopeLabel = computed(() => [
  productLabel(props.submitted.product), props.submitted.release || '不限版本',
  !events.value.length && current.value?.issue_id,
].filter(Boolean).join(' / '))

const root = ref<HTMLElement>()
const body = ref<HTMLElement>()
const resultsList = ref<HTMLElement>()
const panel = ref<InstanceType<typeof Sources>>()
const drawerPanel = ref<InstanceType<typeof Sources>>()
const eventCode = ref<string>()
const activeEvent = computed(() => {
  const candidates = events.value.filter(item => item.index === selected.value)
  return candidates.find(item => item.code === eventCode.value)?.code
    ?? candidates.find(item => item.code === current.value?.issue_id)?.code
    ?? candidates[0]?.code
})
const reopen = ref<HTMLButtonElement>()
const small = ref(false)
const collapsed = ref(false)
const drawer = ref(false)
const trace = ref(false)
const sideBySide = computed(() => !small.value && !collapsed.value)
let trigger: HTMLElement | null = null
let observer: ResizeObserver | undefined
onMounted(() => {
  observer = new ResizeObserver(([entry]) => {
    small.value = entry.contentRect.width < 1056
    if (!small.value && drawer.value) {
      collapsed.value = false
      drawer.value = false
    }
  })
  if (root.value) observer.observe(root.value)
})
onUnmounted(() => observer?.disconnect())
watch(() => [props.result, pending.value, itemKeys.value] as const, (_, old) => {
  // A stage update may replace every object in the response. Keep the same
  // manual entry open even when the final response ranks it differently.
  if (old?.[1]) {
    const index = itemKeys.value.indexOf(old[2][selected.value])
    selected.value = index >= 0 ? index : cited.value[0] ?? 0
    if (index < 0) eventCode.value = undefined
    const focused = document.activeElement
    if (focused && resultsList.value?.contains(focused)) {
      nextTick(() => {
        if (!focused.isConnected && document.activeElement === document.body && !drawer.value && !trace.value)
          resultsList.value?.querySelector<HTMLElement>('[data-testid="answer"]')?.focus({ preventScroll: true })
      })
    }
    return
  }
  eventCode.value = undefined
  selected.value = cited.value[0] ?? 0
  trace.value = drawer.value = false
  if (body.value) body.value.scrollTop = 0
  if (resultsList.value) resultsList.value.scrollTop = 0
}, { immediate: true })

function reveal() {
  const target = sideBySide.value ? panel.value : drawerPanel.value
  target?.reveal()
}
function choose(index: number, event: Event, code?: string) {
  if (code || index !== selected.value) eventCode.value = code
  selected.value = index
  if (small.value) {
    trigger = event.currentTarget as HTMLElement
    drawer.value = true
  } else {
    collapsed.value = false
    nextTick(() => {
      reveal()
      if (!answered.value && !search.value) root.value?.querySelector<HTMLElement>('.od-source-copy')?.focus({ preventScroll: true })
    })
  }
}
async function selectSource(index: number) {
  if (index !== selected.value) eventCode.value = undefined
  selected.value = index
  await nextTick()
  reveal()
  // Keep the corresponding result in view without moving focus out of the source panel.
  if (!search.value || !sideBySide.value || !body.value) return
  const list = resultsList.value
  const hit = list?.querySelector<HTMLElement>('.od-hit[aria-pressed=true]')
  if (!hit) return
  const scroller = list && list.scrollHeight > list.clientHeight ? list : body.value
  const bounds = scroller.getBoundingClientRect()
  const rect = hit.getBoundingClientRect()
  if (rect.top < bounds.top || rect.height > bounds.height) scroller.scrollTop += rect.top - bounds.top - 12
  else if (rect.bottom > bounds.bottom) scroller.scrollTop += rect.bottom - bounds.bottom + 12
}
function collapse() {
  collapsed.value = true
  nextTick(() => reopen.value?.focus())
}
function openTrace(event: Event) {
  trigger = event.currentTarget as HTMLElement
  trace.value = true
}
function restoreFocus() {
  if (!drawer.value && !trace.value) (trigger?.isConnected ? trigger : reopen.value)?.focus()
}
</script>

<template>
  <section ref="root" class="od-results" :class="{ 'od-results-single': !sideBySide }" aria-label="查询结果">
    <div ref="body" class="od-report" :class="{ 'od-manual': search, 'od-fallback': rejected, 'od-comparison': events.length && answered }">
      <div class="od-result-head">
        <div class="od-meta">
          <span v-if="!rejected">{{ search ? '搜索产品手册' : events.length ? '事件对照' : '技术问答' }}</span>
          <button v-if="!sideBySide" ref="reopen" type="button" data-testid="open-evidence"
            @click="choose(selected, $event)">
            <UIcon name="i-lucide-book-open" />资料依据 {{ items.length }}
          </button>
        </div>
        <h1 :aria-label="submitted.question">{{ questionTitle }}</h1>
        <div class="od-context">
          <span v-if="!search && !rejected">{{ scopeLabel }}</span>
          <button v-if="retrieval" type="button" data-testid="open-retrieval" aria-haspopup="dialog"
            :aria-expanded="trace" @click="openTrace">
            <UIcon name="i-lucide-list-filter" />检索过程
          </button>
        </div>
      </div>
      <div v-if="search" class="od-result-form"><slot /></div>
      <div ref="resultsList" class="od-result-content">
        <div v-if="pending" class="od-pending" data-testid="pending" :data-stage="pending">
          <div role="status" aria-atomic="true">
            <h2><UIcon name="i-lucide-loader-circle" class="motion-safe:animate-spin" />{{ phase }}</h2>
            <p>已找到 {{ items.length }} 条资料，可先查看手册原文。</p>
          </div>
          <UButton data-testid="cancel" type="button" variant="outline" color="neutral" @click="emit('cancel')">取消查询</UButton>
        </div>
        <div v-else-if="rejected" class="answer od-rejected-state" data-testid="answer" tabindex="-1">
          <span class="od-rejected"><UIcon name="i-lucide-file-text" /></span>
          <h2>仅找到相关原文</h2>
          <div><span>回答未通过复核</span>，请查看{{ sideBySide ? '右侧' : '' }}手册条目。</div>
          <button type="button" class="od-view" @click="choose(selected, $event)">查看原文</button>
        </div>
        <div v-else-if="!search" class="answer" data-testid="answer" tabindex="-1">
          <div class="od-answer-label">
            <h2 :data-testid="fact ? 'fact' : undefined">{{ fact ? '手册事实' : generated ? '手册结论' : '仅找到相关原文' }}</h2>
            <small v-if="result.cached && answered" class="od-cached">来自缓存</small>
            <span v-if="reviewed" class="od-verified" data-testid="verification">
              <UIcon name="i-lucide-circle-check" />模型已对照引用复核
            </span>
          </div>
          <p><template v-for="(part, i) in parts" :key="i"><button
            v-if="part.index >= 0" class="od-cite" type="button"
            :aria-label="'查看引用 ' + (part.index + 1)" :aria-pressed="part.index === selected"
            :title="items[part.index].title + ' · ' + pageLabel(items[part.index])"
            @click="choose(part.index, $event)"
          >{{ part.index + 1 }}</button><template v-else><strong v-if="part.lead" :class="{ 'od-lead': part.text.trim() }">{{ part.lead }}</strong>{{ part.text }}</template></template></p>
          <button v-if="!answered" type="button" class="od-view" @click="choose(selected, $event)">
            <UIcon name="i-lucide-book-open" />查看原文
          </button>
        </div>
        <div v-if="!rejected && events.length" class="event-grid" aria-label="事件对照">
          <button v-for="item in events" :key="item.code" type="button" :aria-pressed="activeEvent === item.code" @click="choose(item.index, $event, item.code)">
            <strong>{{ item.code }} <span :class="{ 'od-warning': ['Critical', 'Error', 'Warning'].includes(item.level) }">
              {{ severity[item.level] }} {{ item.level }}</span></strong>
            <span class="hit-text">{{ item.description }}</span>
            <span class="od-open-ref">查看资料 {{ item.index + 1 }} <UIcon name="i-lucide-chevron-right" /></span>
          </button>
        </div>
        <div v-else-if="!rejected" class="od-hits">
          <div v-if="search" class="od-search-info">
            <strong>{{ items.length }} 条结果</strong><span>仅检索原文，不生成回答</span>
          </div>
          <button v-for="(item, index) in items" :key="itemKeys[index]" type="button" class="od-hit"
            :aria-pressed="selected === index" @click="choose(index, $event)">
            <span v-if="search" class="od-number">{{ index + 1 }}</span>
            <UIcon v-else name="i-lucide-file-text" />
            <span class="od-hit-copy">
              <strong>{{ item.title }}</strong>
              <span v-if="search" class="hit-text">{{ item.excerpt }}</span>
              <small>{{ search ? item.file.split('/').pop() : '资料 ' + (index + 1) }} · {{ pageLabel(item) }}<template v-if="/\.pdf$/i.test(item.file)"> · PDF</template><template v-if="item.issue_id"> · {{ item.issue_id }}</template><template v-if="cited.includes(index)"> · 已引用</template></small>
            </span>
            <UIcon name="i-lucide-chevron-right" />
          </button>
        </div>
        <small v-if="generated && result.model" data-testid="answer-model">{{ result.model }}</small>
      </div>
      <div v-if="!search" class="od-result-form">
        <slot />
        <small v-if="answered">请按现场设备版本核对手册，涉及变更时请遵循审批流程。</small>
      </div>
    </div>
    <Sources v-if="sideBySide" ref="panel" :items="items" :item-keys="itemKeys" :selected="selected" :cited="cited" :search="search"
      :question="submitted.question" :event-code="activeEvent" @select="selectSource" @collapse="collapse" />
    <USlideover v-model:open="drawer" title="资料依据" :ui="{ overlay: 'od-sheet-mask', content: 'od-sheet', body: 'p-0 sm:p-0 min-h-0' }"
      @after:enter="reveal" @after:leave="restoreFocus">
      <template #body>
        <Sources v-if="!sideBySide" ref="drawerPanel" :items="items" :item-keys="itemKeys" :selected="selected" :cited="cited" :search="search"
          :question="submitted.question" :event-code="activeEvent" in-drawer @select="selectSource" @collapse="drawer = false" />
      </template>
    </USlideover>
    <USlideover v-model:open="trace" title="检索过程" :description="scopeLabel"
      :ui="{ overlay: 'od-sheet-mask', content: 'od-sheet od-trace-sheet' }" @after:leave="restoreFocus">
      <template #body>
        <section v-if="retrieval" class="od-trace" data-testid="retrieval">
          <h2>{{ retrieval.unit === 'issue' ? '候选条目' : '候选页面' }}<small>检索引擎 · {{ retrieval.engine }}</small></h2>
          <ul>
            <li v-for="stage in stages" :key="stage.name">
              <span>{{ stage.name }} <strong>{{ stage.count }} 条</strong></span>
              <div aria-hidden="true"><div :style="{ width: (stage.count / maximum * 100) + '%' }" /></div>
            </li>
          </ul>
          <template v-if="timings.length">
            <h2>{{ result.cached ? '缓存记录耗时' : '处理耗时' }}</h2>
            <dl class="od-timings" data-testid="retrieval-timing">
              <template v-for="time in timings" :key="time.key">
                <dt>{{ time.label }}</dt><dd>{{ time.value }} 毫秒</dd>
              </template>
            </dl>
          </template>
          <h2>本次使用的模型</h2>
          <dl>
            <template v-if="retrieval.embedding_model"><dt>向量模型</dt><dd>{{ retrieval.embedding_model }}</dd></template>
            <template v-if="retrieval.reranker_model"><dt>重排模型</dt><dd>{{ retrieval.reranker_model }}</dd></template>
            <template v-if="fact"><dt>回答来源</dt><dd>手册结构化事实</dd></template>
            <template v-else><dt>{{ reviewed ? '回答与复核' : '回答模型' }}</dt><dd>{{ pending ? phase : generated ? result.model || '未返回名称' : rejected ? '回答未通过复核' : '未使用模型回答' }}</dd></template>
          </dl>
          <div v-if="reviewed || rejected" class="od-review" :class="{ 'od-review-failed': rejected }">
            <strong><UIcon :name="reviewed ? 'i-lucide-check' : 'i-lucide-triangle-alert'" />{{ reviewed ? '模型已对照引用复核' : '回答未通过复核' }}</strong>
            <p>{{ reviewed ? '生成和复核使用同一模型，请结合厂商原文核实。' : '未展示未经核实的答复，请查阅手册原文。' }}</p>
          </div>
        </section>
      </template>
    </USlideover>
  </section>
</template>
