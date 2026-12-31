<script setup lang="ts">
import { computed, nextTick, onMounted, ref, watch, watchPostEffect } from 'vue'
import { eventRecords } from './manualEvents'
import { pageLabel, scores, sourceLink, type Evidence } from './support'

const props = defineProps<{
  items: Evidence[]
  itemKeys: string[]
  cited: number[]
  selected: number
  search: boolean
  question: string
  inDrawer?: boolean
  eventCode?: string
}>()
const emit = defineEmits<{ select: [index: number]; collapse: [] }>()
const tab = ref('all')
const tabs = computed(() => [
  { label: '已引用 ' + props.cited.length, value: 'cited' },
  { label: '检索结果', value: 'all' },
])
const shown = computed(() => props.items.map((item, index) => ({ item, index }))
  .filter(({ index }) => tab.value === 'all' || props.cited.includes(index)))
const current = computed(() => props.items[props.selected])
const singleDrawer = computed(() => props.inDrawer && props.items.length === 1)
const sharedPage = computed(() => shown.value.length > 1 && shown.value.every(({ item }) =>
  item.file === current.value?.file && item.page === current.value?.page && item.issue_id))
const compact = computed(() => sharedPage.value || (props.search && shown.value.length > 1))
// Use event headers, not references in the preceding event's instructions,
// to delimit a record when multiple incidents share a page.
const record = computed(() => {
  const body = current.value?.excerpt || ''
  const id = props.eventCode || current.value?.issue_id
  const entries = eventRecords(body)
  const match = entries.find(entry => entry.code === id)
  return { id, start: match?.start ?? 0, text: match?.text ?? body, severity: match?.level, otherEvents: !match && entries.length > 0 }
})
const excerptHeading = computed(() => {
  const item = current.value
  if (!item) return ''
  if (record.value.severity) return record.value.id + ' ' + record.value.severity
  if (item.issue_id) return item.issue_id
  const term = props.question.trim()
  return props.search && term && item.excerpt.toLowerCase().includes(term.toLowerCase()) ? term : item.title
})
const sheet = ref<HTMLElement>()
const highlight = ref<HTMLElement>()
const options = ref<HTMLElement>()
// Keep the full list open if the reader was already browsing before the
// citations arrived. Filtering it automatically could remove a focused row.
tab.value = !props.search && props.cited.includes(props.selected) ? 'cited' : 'all'
watch([() => props.selected, () => props.cited], () => {
  if (!props.cited.includes(props.selected)) tab.value = 'all'
})
// The drawer can mount with a selection already made on the results page.
watchPostEffect(() => {
  const position = shown.value.findIndex(({ index }) => index === props.selected)
  const list = options.value
  const selected = list?.children[position] as HTMLElement | undefined
  if (selected && list) {
    const top = selected.offsetTop
    if (top < list.scrollTop || top + selected.offsetHeight > list.scrollTop + list.clientHeight)
      list.scrollTop = top
  }
})
function switchTab(value: string | number) {
  tab.value = String(value)
  if (tab.value === 'cited' && !props.cited.includes(props.selected)) emit('select', props.cited[0])
}

// Match on the original string so case folding can never change slice offsets.
const excerpt = computed(() => {
  const body = current.value?.excerpt || ''
  const { text, start, id, otherEvents } = record.value
  const question = props.question.trim()
  const literal = (term: string) => term.replace(/[.*+?^$()|[\]{}\\]/g, '\\$&')
  const query = question && new RegExp(literal(question), 'iu').exec(text)
  const action = !otherEvents && !props.search &&
    /(?:Recommended action|Workaround(?:\/(?:Solution|Resolution))?):\s*(?:[^\n]{1,240}?(?:[.!?](?=\s|$)|(?=\n|$)))?/i.exec(text)
  const number = id && new RegExp('(?<![\\w.-])' + literal(id) + '(?![\\w.-])', 'i').exec(text)
  const hit = query || action || number
  if (!hit) return { before: body, match: '', after: '' }
  const offset = start + hit.index
  return { before: body.slice(0, offset), match: hit[0], after: body.slice(offset + hit[0].length) }
})

// Only explicit selections and mounting may reposition the excerpt. Avoid
// scrollIntoView: it would also move the surrounding drawer, list or page.
async function reveal() {
  await nextTick()
  const viewport = sheet.value
  const mark = highlight.value
  if (!viewport || !mark || !viewport.clientHeight) return
  const bounds = mark.getBoundingClientRect()
  const top = bounds.top - viewport.getBoundingClientRect().top
  const height = viewport.clientHeight
  if (top >= 0 && top + bounds.height <= height) return
  viewport.scrollTop += top - Math.max(12, (height - bounds.height) / 3)
}
defineExpose({ reveal })
onMounted(() => reveal())
watch([() => current.value?.file, () => current.value?.page,
  () => current.value?.issue_id, () => current.value?.excerpt], () => {
  if (sheet.value) sheet.value.scrollTop = 0
})
</script>

<template>
  <section class="od-sources" data-testid="evidence-panel" aria-label="资料依据" :class="{ 'od-source-sheet': inDrawer }">
    <header v-if="!inDrawer">
      <h2><UIcon name="i-lucide-book-open" />资料依据</h2>
      <button type="button" aria-label="收起资料依据" @click="emit('collapse')"><UIcon name="i-lucide-panel-right-close" /></button>
    </header>
    <UTabs v-if="!singleDrawer && !search && cited.length" :model-value="tab" :items="tabs" :content="false" variant="link" class="od-tabs" @update:model-value="switchTab" />
    <div v-else-if="!singleDrawer" class="od-source-count">检索结果 · {{ items.length }}</div>
    <template v-if="current">
      <div v-if="compact || singleDrawer" class="od-active-document" :class="{ 'od-single-document': singleDrawer }">
        <UIcon v-if="!singleDrawer" name="i-lucide-file-text" />
        <div aria-live="polite">
          <strong>{{ current.title }}</strong>
          <small>{{ pageLabel(current) }} · {{ current.file.split('/').pop() }}</small>
        </div>
      </div>
      <div v-if="compact" ref="options" class="od-source-switch" role="group" aria-label="切换原文">
        <button v-for="{ item, index } in shown" :key="itemKeys[index]" type="button" :aria-pressed="selected === index"
          :aria-label="'资料 ' + (index + 1) + ' · ' + item.title + ' ' + (item.issue_id || '')"
          :title="item.title + ' · ' + (item.issue_id || item.file.split('/').pop())" @click="emit('select', index)">
          {{ sharedPage ? item.issue_id : '资料 ' + (index + 1) }}
        </button>
      </div>
      <div v-else-if="!singleDrawer" ref="options" class="od-source-list" :class="{ 'od-source-pair': shown.length === 2 }">
        <button v-for="{ item, index } in shown" :key="itemKeys[index]" type="button"
          :aria-pressed="selected === index" @click="emit('select', index)">
          <UIcon name="i-lucide-file-text" />
          <span><strong>{{ item.title }}</strong>
            <small>资料 {{ index + 1 }} · {{ pageLabel(item) }}{{ /\.pdf$/i.test(item.file) ? ' · PDF' : '' }}<template v-if="item.issue_id"> · {{ item.issue_id }}</template></small>
          </span>
          <UIcon v-if="selected === index" name="i-lucide-check" />
        </button>
      </div>
      <div ref="sheet" class="od-source-copy" tabindex="0" role="region" aria-label="原文节选">
        <article>
          <div v-if="!singleDrawer" class="od-excerpt-label">原文节选</div>
          <h3 aria-live="polite">{{ excerptHeading }}</h3>
          <blockquote>{{ excerpt.before }}<mark v-if="excerpt.match" ref="highlight">{{ excerpt.match }}</mark>{{ excerpt.after }}</blockquote>
          <footer><span>{{ current.file.split('/').pop() }}</span> · {{ pageLabel(current) }}</footer>
          <small v-if="scores(current)">{{ scores(current) }}</small>
        </article>
      </div>
      <div class="od-source-actions">
        <a v-if="sourceLink(current)" data-testid="source-link" class="od-source-link" target="_blank" rel="noopener noreferrer" :href="sourceLink(current)">
          <UIcon name="i-lucide-external-link" />打开手册原文
        </a>
        <a v-if="current.source_url && sourceLink(current, true)" target="_blank" rel="noopener noreferrer" :href="sourceLink(current, true)">
          查看官方来源 <UIcon name="i-lucide-arrow-up-right" />
        </a>
      </div>
      <small v-if="!inDrawer" class="od-source-note">请以厂商原文为准。</small>
    </template>
  </section>
</template>
