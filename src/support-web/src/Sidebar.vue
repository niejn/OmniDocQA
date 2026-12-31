<script setup lang="ts">
import { computed, nextTick, ref } from 'vue'
import { productLabel, type Query } from './support'
const props = defineProps<{ history: Query[]; current?: Query }>()
const emit = defineEmits<{ fresh: []; select: [query: Query]; clear: [] }>()
const term = ref('')
const confirming = ref(false)
const panel = ref<HTMLElement>()
function confirmClear(show: boolean) {
  confirming.value = show
  // Keep keyboard focus on a safe action when replacing the footer controls.
  nextTick(() => panel.value?.querySelector<HTMLButtonElement>(
    show ? '[data-testid=history-cancel]' : '[data-testid=history-clear]'
  )?.focus())
}
function clearHistory() {
  confirming.value = false
  term.value = ''
  emit('clear')
  nextTick(() => panel.value?.querySelector('input')?.focus())
}
const filtered = computed(() => props.history.filter(q =>
  [q.question, productLabel(q.product), q.release ?? ''].join(' ').toLowerCase().includes(term.value.trim().toLowerCase())
))
</script>
<template>
  <nav ref="panel" class="history-view" aria-label="历史问题">
    <UInput v-model="term" icon="i-lucide-search" data-testid="history-filter" aria-label="筛选历史问题" placeholder="筛选历史问题" size="lg" />
    <div class="history-list">
      <p role="status" :class="{ 'sr-only': filtered.length }">{{ filtered.length ? '找到 ' + filtered.length + ' 条记录' : history.length ? '没有符合筛选的记录' : '本次尚无查询记录' }}</p>
      <button v-for="q in filtered" :key="JSON.stringify(q)" class="history-entry" @click="emit('select', q)"
        :aria-current="current === q ? 'true' : undefined">
        <UIcon :name="q.mode === 'ask' ? 'i-lucide-message-square' : 'i-lucide-book-open'" />
        <span>{{ q.question }}<small>{{ productLabel(q.product) }} · {{ q.release || '不限版本' }}</small></span>
        <UIcon name="i-lucide-chevron-right" />
      </button>
    </div>
    <div class="history-footer">
      <template v-if="confirming">
        <UButton color="error" @click="clearHistory">确认清空</UButton>
        <UButton color="neutral" variant="outline" data-testid="history-cancel" @click="confirmClear(false)">取消</UButton>
      </template>
      <template v-else>
        <UButton variant="ghost" color="neutral" icon="i-lucide-trash-2" data-testid="history-clear" :disabled="!history.length" @click="confirmClear(true)">清空本次历史</UButton>
        <UButton class="od-primary" icon="i-lucide-plus" @click="emit('fresh')">新建问答</UButton>
      </template>
    </div>
  </nav>
</template>
