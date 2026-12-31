import assert from 'node:assert/strict'
import { capture, choose, closeDrawer, source, submit } from './workspace.mjs'

// 中文：下列判分条件由查阅本地 PDF 的测试人员独立确定，仅在测试进程中使用。发给网页的只有用户问题、
// 产品及所选版本，不能把文档名、目标页码、匹配规则或答案当成提示词。每个判断允许多种自然表述。
// English: These expectations were derived independently from the local PDFs. They stay in the
// runner. Only the question, product and version go through the UI. Neither the answer key nor
// the expected document or page is provided to the service. Accept equivalent factual wording.
const cases = [
  {
    id: 'support bundle', product: 'PowerStore', release: '4.0.1.3',
    question: 'MDT-345741：上传支持材料时提示找不到数据收集路径，需要等多久再试？',
    file: 'Dell/PowerStoreOS-4.0.1.3.pdf', page: '15', marker: /MDT-345741/i,
    facts: [/(?<![\d.零一二三四五六七八九十百千万])(?:5|五|\bfive)\s*(?:分钟|分鐘|min\b|minutes?)/i, /重试|再试|再尝试|重新|再次|retry|try again/i],
  },
  {
    id: 'browser labels', product: 'PowerStore', release: '3.6.1.3',
    question: 'MDT-261523：升级后 Firefox 里的按钮被显示成对象名，怎么恢复正常？',
    file: 'Dell/PowerStoreOS-3.6.1.3.pdf', page: '12', marker: /MDT-261523/i,
    facts: [/缓存|cache/i, /清(?:理|除|空)|换用|改用|其他浏览器|Chrome|Edge|clear/i],
  },
  {
    id: 'partner failover', product: 'MSA 2070/2072', release: null,
    question: '事件 84.1 报 Killed partner controller，应该收集什么并联系谁？',
    file: 'HPE/dp00005399en_us.pdf', page: '60', marker: /84\.1\b/,
    facts: [/(?:调试|debug)\s*(?:日志|logs?)/i, /技术支持|技术服务|支持团队|technical support/i],
  },
  {
    id: 'symptom without ID', product: 'PowerStore', release: '2.0.0.0',
    question: 'SMB clients cannot connect to a NAS server，怀疑是服务器名字太长，允许多长？',
    file: 'Dell/pwrstr-2.0_rn_en-us.pdf', page: '34', marker: /SMB clients/i,
    // 中文：长度可表述为“或更短”。第二项仍要求上界，第一项单独核对数值，不能只提数字。
    // English: Accept equivalent upper-bound wording for length. The value and
    // the direction of the limit must both match. This is a UI regression only.
    facts: [/(?<![\d.零一二三四五六七八九十百千万])(?:15|十五|\bfifteen)\s*(?:个?字符|characters?)/i, /不超过|不能超过|不得超过|最多|上限|最长|至多|以内|以下|或更少|或更短|≤|or less|at most|maximum/i],
  },
]

// 中文：同时验证接口计数和展开后的检索面板。配置开关或仅声明模型名称不足以证明本次有候选经过各阶段。
// 这些是本地服务提供的遥测值，不能单凭浏览器结果推断底层模型质量或与外部云服务的互通性。
// English: Verify nonzero work at every stage and the expanded UI, not just feature flags.
// These are local service measurements, not independent profiling of the inference engine.
async function pipeline(page, answer) {
  const retrieval = answer.retrieval
  assert.ok(retrieval?.query?.trim())
  assert.equal(retrieval.engine, 'hybrid')
  assert.equal(retrieval.embedding_model, 'Xenova/multilingual-e5-small')
  assert.equal(retrieval.reranker_model, 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')
  assert.equal(retrieval.unit, 'issue')
  for (const key of ['dense', 'sparse', 'fused', 'reranked']) {
    assert.ok(Number.isInteger(retrieval[key]) && retrieval[key] > 0, key)
  }
  assert.ok(retrieval.reranked <= retrieval.fused)
  assert.ok(retrieval.fused <= retrieval.dense + retrieval.sparse)
  // 中文：精确编号有时只由关键词命中，不要求每一条最终证据都有向量分。所有返回项都必须有融合与重排分。
  // English: An exact code can be a sparse-only hit. Every final hit still needs both
  // reciprocal rank fusion and reranking scores, and must be returned in reranked order.
  assert.ok(answer.evidence.length > 0 && answer.evidence.length <= retrieval.reranked)
  let previous = Infinity
  for (const hit of answer.evidence) {
    assert.ok(Number.isFinite(hit.rrf_score) && hit.rrf_score > 0)
    assert.ok(Number.isFinite(hit.rerank_score) && hit.rerank_score <= previous)
    previous = hit.rerank_score
  }
  const details = page.getByTestId('retrieval')
  const trigger = page.getByTestId('open-retrieval')
  await trigger.click()
  await details.waitFor()
  const text = await details.innerText()
  for (const key of ['embedding_model', 'reranker_model', 'engine']) {
    assert.ok(text.includes(retrieval[key]))
  }
  for (const [label, key] of [['向量', 'dense'], ['关键词', 'sparse'], ['融合', 'fused'], ['重排', 'reranked']]) {
    assert.match(text, new RegExp(label + '\\s+' + retrieval[key] + '(?!\\d)'))
  }
  // 中文：按接口毫秒值核对抽屉各阶段。命中缓存时只发生检索，不展示未发生的生成或复核计时。
  // English: Compare displayed milliseconds with local stage measurements. Cached answers
  // must not invent fresh generation or verification timings. No document text is persisted.
  const timing = details.getByTestId('retrieval-timing')
  await timing.waitFor()
  const stages = [['retrieval', '检索'], ['generation', '生成'], ['verification', '复核'], ['total', '总计']]
    .filter(([key]) => !answer.cached || ['retrieval', 'total'].includes(key))
  assert.deepEqual(await timing.locator('dt').allTextContents(), stages.map(([, label]) => label))
  assert.deepEqual(await timing.locator('dd').allTextContents(), stages.map(([key]) => {
    const value = retrieval.timing_ms[key]
    assert.ok(Number.isFinite(value) && value >= 0)
    return value.toLocaleString('zh-CN', { maximumFractionDigits: 2 }) + ' 毫秒'
  }))
  // 中文：检索详情改为抽屉，先确认计数，再检查返回键盘焦点，防止后续点击隐藏焦点问题。
  // English: After validating the drawer counts, check focus before another interaction can hide a failure.
  await capture(page, 'retrieval')
  await closeDrawer(page, details, trigger)
}

// 中文：每题重新打开页面，防止历史记录或上题选项带入当前请求。每次请求的 JSON 精确匹配由 submit 检查。
// 问错版本时必须没有证据和引用；正常回答须由指定模型生成，并且引用的 PDF 真的可读取。
// English: Reload for each question so no previous selection or history can leak into the next.
// The shared submit helper checks exact request JSON. The wrong release must not return evidence.
// Positive answers require both the expected model and a readable original PDF at the cited page.
async function scenario(page, origin, item, step) {
  step.phase = 'scope'
  await page.goto(origin, { waitUntil: 'domcontentloaded', timeout: 25000 })
  await choose(page, 'product', item.product === 'PowerStore' ? 'Dell PowerStore' : 'HPE ' + item.product)
  if (item.release) await choose(page, 'release', item.release)
  step.phase = 'request'
  const before = performance.now()
  const answer = await submit(page, origin, item.product, item.release, item.question)
  step.submitToRenderMs = Math.round(performance.now() - before)
  if (item.negative) {
    step.phase = 'wrong version'
    assert.equal(answer.status, 'no_evidence')
    assert.equal(answer.evidence.length, 0)
    assert.ok(answer.mode !== 'llm' && answer.mode !== 'fact')
    assert.equal(await page.getByTestId('fact').count(), 0)
    assert.ok(!answer.model)
    assert.equal(await page.getByTestId('source-link').count(), 0)
    assert.equal(await page.getByTestId('answer-model').count(), 0)
    return
  }
  step.phase = 'retrieval stages'
  await pipeline(page, answer)
  step.phase = 'answer model'
  // 中文：命中缓存的已复核回答也必须保留模型名与事实证据，报告标明复用，不能据此推断新推理耗时。
  // English: A verified cache hit must retain the model, facts and citation checks. Flag reuse
  // so its duration is never interpreted as a fresh model inference time.
  step.cached = answer.cached === true
  assert.equal(await page.getByTestId('fact').count(), 0)
  assert.equal(answer.mode, 'llm')
  assert.equal(answer.status, 'answered')
  assert.equal(answer.model, process.env.OMNIDOC_EXPECT_MODEL || 'Qwen3.5-9B-IQ4_XS')
  assert.equal(answer.verification, 'verified')
  await page.getByTestId('verification').waitFor()
  assert.equal((await page.getByTestId('answer-model').innerText()).trim(), answer.model)
  step.phase = 'facts'
  const visible = await page.getByTestId('answer').locator('p').innerText()
  // 中文：只统计可见回答内的汉字，不将按钮标题、用户问题或原文摘录误算成中文回答。
  // English: Count Han characters in the visible answer only, excluding labels, queries and sources.
  step.chineseAnswer = (visible.match(/\p{Script=Han}/gu) ?? []).length >= 4
  assert.equal(step.chineseAnswer, true)
  for (const fact of item.facts) {
    assert.match(answer.answer, fact)
    assert.match(visible, fact)
  }
  step.phase = 'citation'
  const cited = Array.from(answer.answer.matchAll(/\[(\d+)\]/g), m => Number(m[1]))
  assert.ok(cited.length && cited.every(n => n >= 1 && n <= answer.evidence.length))
  const number = cited.find(n => {
    const hit = answer.evidence[n - 1]
    return hit.file === item.file && hit.page === item.page && item.marker.test(hit.excerpt)
  })
  assert.ok(number)
  const hit = answer.evidence[number - 1]
  await page.getByRole('button', { name: '查看引用 ' + number, exact: true }).first().click()
  const panel = page.getByTestId('evidence-panel')
  await panel.locator('blockquote').filter({ hasText: item.marker }).waitFor()
  assert.ok(hit.source_url.endsWith('#page=' + item.page))
  await source(page, origin, hit, 'application/pdf')
  step.verifiedPage = item.page
  step.phase = 'complete'
}

// 中文：独立运行每个案例，某一题失败也保留其余题的实际结果。失败阶段和断言行号写进本地报告，
// 不写原文和模型输出。任意一项失败都由主程序返回非零退出码，不把失败改写成跳过。
// English: Execute all independent cases even after failures. Keep stage and assertion line only.
// No manual excerpts or model text are persisted. The runner fails if any step failed.
export async function verifyBlindCases(page, origin, check) {
  const wrong = { ...cases[0], id: 'wrong release', release: '2.0.0.0', negative: true }
  for (const item of [...cases, wrong]) {
    try {
      await check(item.id, async step => {
        try {
          await scenario(page, origin, item, step)
        } catch (error) {
          step.error = error.name
          step.location = error.stack?.match(/(?:blind|workspace)\.mjs:\d+:\d+/)?.[0]
          throw error
        }
      })
    } catch {
      if (page.isClosed()) throw new Error('Browser closed')
    }
  }
}
