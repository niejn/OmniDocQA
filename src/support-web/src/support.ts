export type Mode = 'ask' | 'search'
export interface Product { name: string; releases: string[] }
export interface Query { product: string; release: string | null; question: string; mode: Mode }
export interface Evidence {
  issue_id?: string | null
  title: string
  file: string
  page: string
  url: string
  source_url?: string | null
  excerpt: string
  dense_score?: number | null
  rerank_score?: number | null
}
interface Retrieval {
  timing_ms?: Record<string, number>
  unit?: 'page' | 'issue'
  dense: number
  sparse: number
  fused: number
  reranked: number
  embedding_model: string
  reranker_model: string
  engine: string
  query: string
}
export interface Answer {
  verification?: 'verified' | 'rejected' | 'not_run'
  answer: string
  status: 'answered' | 'evidence_only' | 'no_evidence'
  mode: 'local' | 'llm' | 'fact'
  pending?: 'generating' | 'verifying' | null
  cached?: boolean
  model?: string | null
  retrieval?: Retrieval | null
  evidence: Evidence[]
}

export function productLabel(name: string) {
  if (name === 'PowerStore') return 'Dell PowerStore'
  if (/^(MSA|Alletra|Storage File Controller|MR Storage)/.test(name)) return 'HPE ' + name
  if (name === 'ONTAP') return 'NetApp ONTAP'
  if (name === 'MDS 9000') return 'Cisco MDS 9000'
  return name
}

export function pageLabel(item: Evidence) {
  if (/\.(?:md|mdown|markdown)$/i.test(item.file)) return 'Markdown'
  if (/\.html?$/i.test(item.file)) return '网页'
  return /^\d+$/.test(item.page) ? '第 ' + item.page + ' 页' : item.page || '文档'
}

export function scores(item: Evidence) {
  return [
    item.dense_score != null ? '向量分 ' + item.dense_score.toFixed(3) : '',
    item.rerank_score != null ? '重排分 ' + item.rerank_score.toFixed(3) : '',
  ].filter(Boolean).join(' · ')
}

export function sourceLink(item: Evidence, external = false) {
  const local = item.source_url
  const url = (!external && local?.startsWith('/agent/api/') ? local : item.url) || ''
  if (!/^https?:\/\//i.test(url) && !url.startsWith('/agent/api/')) return ''
  if (/^\d+$/.test(item.page) && /\.pdf$/i.test(item.file)) {
    return url.split('#')[0] + '#page=' + item.page
  }
  return url
}

async function readAnswers(body: ReadableStream<Uint8Array>, progress: (answer: Answer) => void) {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let final: Answer | undefined
  try {
    while (true) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const lines = buffer.split('\n')
      buffer = done ? '' : lines.pop()!
      for (const line of lines) {
        if (!line.trim()) continue
        const item: Answer = JSON.parse(line)
        if (final) throw new Error('回答包含重复的结束记录，请重试。')
        if (!item.pending) {
          final = item
          continue
        }
        if (!['generating', 'verifying'].includes(item.pending) || item.answer !== '' ||
            item.status !== 'evidence_only' || !Array.isArray(item.evidence)) {
          throw new Error('返回的资料格式异常，请重试。')
        }
        progress(item)
      }
      if (done) {
        if (!final) throw new Error('回答传输中断，已保留问题，请重试。')
        return final
      }
    }
  } finally {
    reader.releaseLock()
  }
}

export async function request<T>(path: string, abort: AbortController, data?: Query, progress?: (answer: Answer) => void): Promise<T> {
  const stream = data?.mode === 'ask' && progress
  const deadline = () => window.setTimeout(() => abort.abort('timeout'), data?.mode === 'ask' ? 130000 : 35000)
  let timer = deadline()
  try {
    const response = await fetch('/agent/api/support/' + path, {
      signal: abort.signal,
      ...(data && {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: stream ? 'application/x-ndjson' : 'application/json' },
        body: JSON.stringify(data),
      }),
    })
    if (response.ok && stream && response.body && response.headers.get('content-type')?.includes('application/x-ndjson')) {
      return await readAnswers(response.body, item => {
        window.clearTimeout(timer)
        timer = deadline()
        stream(item)
      }) as T
    }
    const payload = await response.json().catch(() => null)
    if (!response.ok) {
      if (typeof payload?.detail === 'string') throw new Error(payload.detail)
      if (response.status === 422) throw new Error('请检查产品、版本和问题，问题不能超过 2,000 个字符。')
      throw new Error('手册服务暂不可用（' + response.status + '），请稍后重试。')
    }
    if (!payload) throw new Error('未收到有效的手册数据，请重试。')
    return payload as T
  } catch (error) {
    if (abort.signal.reason === 'timeout') throw new Error('查询超时，已保留问题，请重试。')
    if (error instanceof TypeError) throw new Error('无法连接手册服务，请检查连接后重试。')
    throw error
  } finally {
    window.clearTimeout(timer)
  }
}
