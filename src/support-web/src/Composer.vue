<script setup lang="ts">
import type { Mode } from './support'
const draft = defineModel<string>({ required: true })
const props = defineProps<{ mode: Mode; loading: boolean; disabled: boolean; home?: boolean }>()
const emit = defineEmits<{ submit: [] }>()
function keydown(event: KeyboardEvent) {
  if (event.key !== 'Enter' || event.isComposing || event.keyCode === 229 || props.disabled || props.loading) return
  if (event.ctrlKey || event.metaKey || (props.mode === 'search' && !event.shiftKey)) {
    event.preventDefault()
    emit('submit')
  }
}
</script>
<template>
  <form class="od-compose" :class="{ 'od-large': home, 'od-search': !home && mode === 'search' }" @submit.prevent="emit('submit')">
    <slot />
    <div data-testid="question" class="od-writing">
      <UIcon v-if="!home && mode === 'search'" name="i-lucide-search" />
      <UTextarea v-model="draft" :rows="home ? 2 : 1" class="w-full" variant="none" :maxlength="2000" aria-label="问题"
        :autoresize="!home" :maxrows="4" :readonly="loading"
        :placeholder="mode === 'search' ? '输入关键词、错误码或事件号' : home ? '例如，上传支持材料时找不到数据收集路径，该怎么办？' : '输入新问题，补充设备环境和报错…'" @keydown="keydown" />
    </div>
    <div class="od-actions">
      <span v-if="home" class="od-hint"><UIcon name="i-lucide-shield-check" />请勿输入密码、密钥或个人信息</span>
      <span v-else-if="mode === 'ask'" class="od-hint">每次查询独立</span>
      <span v-if="draft.length >= 1800" class="od-limit" role="status">{{ draft.length }} / 2000{{ draft.length === 2000 ? '，已达上限' : '' }}</span>
      <span v-else-if="home || mode === 'ask'" class="od-hotkey">{{ mode === 'search' ? 'Enter' : 'Ctrl + Enter' }}</span>
      <UButton type="submit" data-testid="send" class="od-primary" :disabled="disabled || loading || !draft.trim()"
        :icon="mode === 'ask' ? 'i-lucide-arrow-up' : 'i-lucide-search'" :label="mode === 'search' ? '搜索' : home ? '提交问题' : '发送'" />
    </div>
  </form>
</template>
