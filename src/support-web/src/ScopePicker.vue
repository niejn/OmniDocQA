<script setup lang="ts">
import { computed } from 'vue'
import { productLabel, type Product } from './support'
const props = defineProps<{ products: Product[]; product: string; release: string; releases: string[]; fetching: boolean }>()
const emit = defineEmits<{ filter: [name: string, version?: string] }>()
const options = computed(() => props.products.map(p => ({ label: productLabel(p.name), value: p.name })))
const allVersions = '__all__'
const searchField = (label: string) => ({ placeholder: label, 'aria-label': label, icon: 'i-lucide-search' })
const productSearch = searchField('查找产品')
const versionSearch = searchField('查找版本')
const versions = computed(() => [{ label: '不限版本', value: allVersions }, ...props.releases.map(value => ({ value, label: value }))])
</script>
<template>
  <div class="scope-picker">
    <USelectMenu :ui="{ content: 'od-options' }" :content="{ align: 'start', sideOffset: 8 }" :model-value="product" :items="options" value-key="value" aria-label="产品" data-testid="product"
      class="product-picker" :loading="fetching" :disabled="!options.length" :search-input="productSearch"
      placeholder="选择产品" @update:model-value="v => v !== product && emit('filter', v)">
      <template #leading><UIcon name="i-lucide-server" /></template><template #empty>未找到产品</template>
    </USelectMenu>
    <USelectMenu :ui="{ content: 'od-options' }" :content="{ align: 'start', sideOffset: 8 }" :model-value="release || allVersions" :items="versions" value-key="value" aria-label="系统版本" data-testid="release"
      class="version-picker" :disabled="!releases.length" :search-input="versionSearch" placeholder="不限版本"
      @update:model-value="emit('filter', product, $event === allVersions ? '' : $event)">
      <template #leading><span class="version-label">版本</span></template>
      <template #empty>版本不在当前目录中，请修正版本号</template>
    </USelectMenu>
    <button type="button" data-testid="clear-scope" class="clear-scope" :disabled="!release" @click="emit('filter', product)">清除筛选</button>
  </div>
</template>
