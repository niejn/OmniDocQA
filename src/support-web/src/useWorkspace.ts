import { computed, onMounted, onUnmounted, ref } from 'vue'
import { request, type Product, type Answer, type Query, type Mode } from './support'

export function useWorkspace() {
  const products = ref<Product[]>([])
  const product = ref('')
  const release = ref('')
  const mode = ref<Mode>('ask')
  const draft = ref('')
  const submitted = ref<Query>()
  const history = ref<Query[]>([])
  const result = ref<Answer>()
  const error = ref('')
  const notice = ref('')
  const fetching = ref(false)
  const loading = ref(false)
  const home = computed(() => !submitted.value && !error.value)
  let active: AbortController | undefined
  let directory: AbortController | undefined
  const releases = computed(() => products.value.find(p => p.name === product.value)?.releases ?? [])
  onMounted(loadProducts)
  onUnmounted(() => { reset(); directory?.abort() })

  async function loadProducts() {
    if (fetching.value) return
    // A timed-out signal stays aborted. Each retry needs its own controller.
    directory = new AbortController()
    fetching.value = true
    error.value = ''
    try {
      const data = await request<{ products: Product[] }>('products', directory)
      if (!data.products?.length) throw new Error('当前没有已索引的产品，请先导入手册。')
      products.value = data.products
      product.value = data.products.find(p => p.name === 'PowerStore')?.name || data.products[0].name
    } catch (e) { error.value = (e as Error).message }
    finally {
      directory = undefined
      fetching.value = false
    }
  }
  function reset() {
    active?.abort()
    active = undefined
    loading.value = false
    result.value = undefined
    submitted.value = undefined
    notice.value = ''
    if (products.value.length) error.value = ''
  }
  function filter(name: string, version = '') {
    if (product.value === name && release.value === version) return
    if (!draft.value.trim() && submitted.value) draft.value = submitted.value.question
    reset()
    product.value = name
    release.value = version
    notice.value = '已更改资料范围，请重新提交。'
  }
  function changeMode(value: Mode) {
    if (mode.value === value) return
    if (!draft.value.trim() && submitted.value) draft.value = submitted.value.question
    reset()
    mode.value = value
  }
  function cancel() {
    reset()
    notice.value = '已取消本次查询，输入内容已保留。'
  }
  async function submit(query?: Query) {
    if (!products.value.length || (loading.value && !query)) return
    const q = query ?? { product: product.value, release: release.value || null, question: draft.value.trim(), mode: mode.value }
    if (!q.question || q.question.length > 2000) return
    reset()
    submitted.value = q
    product.value = q.product
    release.value = q.release || ''
    mode.value = q.mode
    draft.value = q.question
    if (!products.value.some(p => p.name === q.product) || (q.release && !releases.value.includes(q.release))) {
      error.value = '该产品或版本已不在目录中，请重新选择。'
      return
    }
    const ctrl = new AbortController()
    active = ctrl
    loading.value = true
    try {
      const answer = await request<Answer>('ask', ctrl, q, partial => {
        if (active === ctrl) result.value = partial
      })
      // A late response must never replace a newer question or scope.
      if (active !== ctrl) return
      if (answer.pending || !Array.isArray(answer.evidence) || typeof answer.answer !== 'string' ||
          !['answered', 'evidence_only', 'no_evidence'].includes(answer.status)) {
        throw new Error('返回的资料格式异常，请重试。')
      }
      result.value = answer
      if (q.mode === 'ask' && answer.evidence.length && answer.verification !== 'rejected') draft.value = ''
      history.value = [q, ...history.value.filter(h => h.mode !== q.mode || h.question !== q.question ||
        h.product !== q.product || h.release !== q.release)].slice(0, 20)
    } catch (e) {
      if (active === ctrl) {
        result.value = undefined
        error.value = (e as Error).message
      }
    } finally {
      if (active === ctrl) {
        active = undefined
        loading.value = false
      }
    }
  }
  return { products, releases, product, release, mode, draft, submitted, history, result, error, notice,
    home, fetching, loading, loadProducts, reset, filter, changeMode, cancel, submit }
}
