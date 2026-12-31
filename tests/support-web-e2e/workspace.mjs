import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'

// 中文：默认不留图。仅在明确指定本地输出目录时保存隔离网页的布局，遮罩模型回复和厂商文档正文。
// 只使用本次人工输入，未连接用户浏览器。截图失败使当前步骤失败，可检查目录写权限后重跑。
// English: Screenshots are off by default. An explicit local directory opts in to layout-only
// captures of this headless page. Mask model replies and vendor excerpts; only synthetic questions
// remain visible. If capture fails, check directory permissions and rerun the failed scenario.
export async function capture(page, state) {
  const dir = process.env.OMNIDOC_LAYOUT_DIR
  if (!dir) return
  await mkdir(dir, { recursive: true })
  await page.screenshot({
    path: join(dir, state + '-' + Date.now() + '.png'), animations: 'disabled',
    // 中文：只在截图时隐藏回答与原文。背景色随内容滚动裁剪，避免矩形遮住浮层、事件级别和底栏。
    // English: Redact text only for this capture. Native clipping keeps overlays, severity labels
    // and footer controls visible. Playwright removes the temporary styles after the screenshot.
    style: `
      :is([data-testid="answer"] p, .hit-text, blockquote) {
        background: #d6dde8 !important;
        border-radius: 4px;
        overflow: hidden !important;
      }
      :is([data-testid="answer"] p, .hit-text, blockquote),
      :is([data-testid="answer"] p, .hit-text, blockquote) * {
        color: transparent !important;
        -webkit-text-fill-color: transparent !important;
        text-shadow: none !important;
      }
      :is([data-testid="answer"] p, .hit-text, blockquote) * { visibility: hidden !important; }
    `,
  })
}

// 中文：焦点指键盘下一次输入会到达的元素。等待抽屉离场后验证焦点，避免固定等待或主动移动焦点造成误判。
// English: Keyboard focus is the destination of the next keystroke. Wait for the drawer to leave
// and verify the application restores it. Never fix the focus from the test or rely on a sleep.
export async function closeDrawer(page, contents, trigger) {
  await page.keyboard.press('Escape')
  await contents.waitFor({ state: 'hidden' })
  await page.waitForFunction(el => el === document.activeElement, await trigger.elementHandle(), { timeout: 5000 })
}

// 中文：菜单通过页面内的角色和名称选择，不使用系统键盘、剪贴板或固定延时。若目标版本缺失则失败，
// 不自动扩大到不限版本，避免让其他版本的文档意外通过。
// English: Select accessible options inside this test page only. Do not use OS input, clipboard
// or sleeps. A missing version must fail the check instead of silently widening the scope.
export async function choose(page, field, label) {
  await page.getByTestId(field).click()
  await page.getByRole('option', { name: label, exact: true }).click()
  await page.getByRole('listbox').waitFor({ state: 'hidden' })
}

// 中文：NDJSON 指每行一个完整 JSON 对象。读取本次响应的完整数据再逐行验证，
// 既允许直接命中最终结果，也允许先返回证据。生成和复核期间禁止泄露草稿，缺少最终行即失败。
// 普通 JSON 仅用于检索和独立模拟测试。正文只在内存中处理，报告不记录这些内容。
// English: NDJSON carries a complete JSON object per line. Inspect the full response in memory.
// A direct final answer is valid, as are evidence-only updates followed by a final answer.
// Reject draft leaks and truncated streams. Search and synthetic fixtures may return plain JSON.
const answers = new WeakMap()
export function readAnswer(response) {
  // 中文：报告和业务断言共用一次正文读取，避免同时向浏览器索取同一条流。弱引用随响应释放。
  // English: Share the same read between assertions and telemetry. The weak key allows collection
  // when the response is discarded, without preserving bodies in the report.
  if (!answers.has(response)) answers.set(response, parseAnswer(response))
  return answers.get(response)
}

async function parseAnswer(response) {
  const type = response.headers()['content-type']?.split(';')[0].trim()
  const streamed = type === 'application/x-ndjson'
  assert.ok(streamed || type === 'application/json')
  // 中文：记录浏览器传输失败的类别，不写可能包含内部信息的原始报错或资料正文。
  // English: Distinguish transport errors without logging raw browser errors or vendor content.
  const body = await response.text().catch(error => {
    const reason = response.request().failure()?.errorText || ''
    if (/ERR_ABORTED/.test(reason)) error.name = 'RequestAborted'
    else if (/No resource|No data|evicted/i.test(error.message)) error.name = 'BodyUnavailable'
    else error.name = 'ResponseReadError'
    throw error
  })
  const rows = streamed
    ? body.split(/\r?\n/).filter(line => line.trim()).map(line => JSON.parse(line))
    : [JSON.parse(body)]
  const final = rows.pop()
  assert.ok(final && final.pending == null && typeof final.answer === 'string')
  assert.ok(Array.isArray(final.evidence))
  if (final.cached != null) assert.equal(typeof final.cached, 'boolean')
  const phases = []
  for (const row of rows) {
    assert.ok(['generating', 'verifying'].includes(row.pending))
    assert.ok(!(row.pending === 'generating' && phases.includes('verifying')))
    assert.equal(row.answer, '')
    assert.equal(row.status, 'evidence_only')
    assert.ok(Array.isArray(row.evidence) && row.evidence.length > 0)
    phases.push(row.pending)
  }
  return { final, streamed, phases }
}

// 中文：发问前监听实际请求，检查选中的范围和模式确实发送到了本地接口，拒绝只验证页面文案。
// 接口返回的证据仅在内存中核对，报告中不保存文档。失败时直接交给主程序记录本步骤并停止。
// English: Observe the real request before submission and check scope and mode at the API.
// Retain evidence in memory only. Let the runner record the failed step without response data.
export async function submit(page, origin, product, release, question, mode = 'ask') {
  await page.getByTestId('question').locator('textarea').fill(question)
  // 中文：先监听本次页面更新，不改接口、时间或页面内容。只记录真正渲染的阶段和控件是否齐全。
  // 缓存或快速响应可能在一次渲染内完成，不强求中间画面。验证完成后解除监听，失败由隔离页面清理。
  // English: Observe rendered transitions without changing the clock, requests or UI. A fast or
  // cached result may skip rendering intermediate frames. Disconnect on completion or page teardown.
  const monitor = mode === 'ask' && await page.evaluateHandle(() => {
    const seen = new Set()
    const observer = new MutationObserver(() => {
      const state = document.querySelector('[data-testid="pending"]')
      if (!state) return
      const ready = state.querySelector('[data-testid="cancel"]') &&
        document.querySelector('[data-testid="evidence-panel"] blockquote') &&
        !document.querySelector('[data-testid="answer"]')
      seen.add(ready ? state.dataset.stage : 'invalid')
    })
    observer.observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['data-stage'] })
    return () => { observer.disconnect(); return [...seen] }
  })
  const [response] = await Promise.all([
    page.waitForResponse(r => r.url() === origin + '/agent/api/support/ask'
      && r.request().method() === 'POST', { timeout: mode === 'ask' ? 135000 : 40000 }),
    page.getByTestId('send').click(),
  ])
  assert.equal(response.status(), 200)
  assert.deepEqual(response.request().postDataJSON(), { product, release, question, mode })
  // 中文：检查真实网页协商的返回格式，避免把回退的 JSON 误算为流式通过。等待结束后再读取界面。
  // English: Confirm the real page negotiates the expected format. A plain JSON fallback must
  // not count as streaming. Wait for completion before validating the rendered answer.
  const { final: answer, streamed, phases } = await readAnswer(response)
  assert.equal(streamed, mode === 'ask')
  if (mode === 'ask') {
    assert.match(response.request().headers().accept, /application\/x-ndjson/i)
    await page.getByTestId('cancel').waitFor({ state: 'hidden' })
    await page.getByTestId('answer').waitFor()
    await page.getByTestId('pending').waitFor({ state: 'hidden' })
    const seen = await monitor.evaluate(stop => stop())
    await monitor.dispose()
    for (const stage of seen) assert.ok(phases.includes(stage))
    if (answer.cached) {
      assert.equal(answer.mode, 'llm')
      assert.equal(answer.verification, 'verified')
      await page.getByTestId('answer').getByText('来自缓存').waitFor()
    }
  }
  return answer
}

// 中文：先确认链接与选中的证据一致，再读取同源原文，不启动外部阅读器。禁止重定向到厂商外站。
// English: Match the selected evidence to its link. Read the local source without opening
// external viewers. Disable redirects so the check cannot follow a link to a third party.
export async function source(page, origin, item, type) {
  const link = page.getByTestId('source-link')
  await link.waitFor()
  const href = await link.getAttribute('href')
  assert.equal(href, item.source_url)
  assert.match(href, /^\/agent\/api\/support\/sources\/[a-f0-9]{64}(?:#page=\d+)?$/)
  const response = await page.request.get(origin + href, { maxRedirects: 0 })
  assert.equal(response.status(), 200)
  assert.ok(response.headers()['content-type'].startsWith(type))
  const data = await response.body()
  assert.ok(data.length > 0)
  if (type === 'application/pdf') assert.equal(data.subarray(0, 5).toString(), '%PDF-')
}

export async function verifyWorkspace(page, origin, check) {
  // 中文：从其他产品切回 PowerStore，以免默认选择掩盖失效的菜单。用已知问题和相邻版本验证原文页码、
  // 空结果及旧答案清除。测试只读本地目录中的手册，不修改任何设备。
  // English: Change products explicitly. A default selection must not hide a broken menu.
  // Validate the known entry, original page and empty adjacent release using read-only manuals.
  const question = '请核对 MDT-272231 在这个版本是否已解决？'
  const panel = page.getByTestId('evidence-panel')
  let freeForm
  await check('product and version', async () => {
    await page.goto(origin, { waitUntil: 'domcontentloaded', timeout: 25000 })
    await page.locator('[data-testid="product"]:enabled').waitFor()
    await capture(page, 'home')
    // 中文：宽屏验证可见的“知道了”按钮。手机场景另用 Escape 验证独立的键盘退出路径。
    // English: Exercise the explicit dismissal button on desktop and the Escape path on mobile.
    await page.getByTestId('help-open').click()
    const done = page.getByRole('button', { name: '知道了' })
    await done.waitFor()
    await capture(page, 'help')
    await done.click()
    await done.waitFor({ state: 'hidden' })
    await choose(page, 'product', 'Prometheus')
    await choose(page, 'product', 'Dell PowerStore')
    await page.getByTestId('release').click()
    await page.getByRole('option', { name: '2.0.0.0', exact: true }).waitFor()
    await capture(page, 'release')
    await page.keyboard.press('Escape')
    await page.getByRole('listbox').waitFor({ state: 'hidden' })
    await choose(page, 'release', '2.0.0.0')
  })
  await check('Chinese question and PDF citation', async () => {
    const result = await submit(page, origin, 'PowerStore', '2.0.0.0', question)
    assert.equal(result.evidence[0].page, '16')
    // 中文：状态题直接依据当前发行说明，不能显示模型复核成功。检查事实、引用与实际原文。
    // English: A release-status lookup must be grounded directly in the selected release notes.
    // Require a citation and correct status, without implying that a model verified it.
    assert.equal(result.mode, 'fact')
    assert.equal(result.status, 'answered')
    assert.equal(result.verification, 'not_run')
    await page.getByTestId('fact').waitFor()
    assert.ok(!result.model)
    assert.equal(await page.getByTestId('verification').count(), 0)
    assert.equal(await page.getByTestId('answer-model').count(), 0)
    assert.match(result.evidence[0].excerpt, /MDT-272231/i)
    assert.match(result.evidence[0].excerpt, /^\s*Resolved Issues\s+MDT-272231\b/i)
    assert.match(result.answer, /\[1\]/)
    for (const text of [result.answer, await page.getByTestId('answer').innerText()]) {
      assert.match(text, /已解决|已修复|Resolved Issues/i)
    }
    await page.getByRole('button', { name: '查看引用 1', exact: true }).first().click()
    await panel.locator('blockquote').filter({ hasText: 'MDT-272231' }).waitFor()
    assert.match(result.evidence[0].source_url, /#page=16$/)
    await source(page, origin, result.evidence[0], 'application/pdf')
    await capture(page, 'answered-wide')
    // 中文：复用已验证的真实回答，在 960 × 780 宽度核对第 15 张设计稿的资料抽屉。
    // 不再向模型提交。退出后恢复原视口和并排资料，以免影响下一步的版本切换。
    // English: Reuse this verified response at 960 × 780 to review the evidence drawer in design 15.
    // No second model call is needed. Restore the desktop viewport and evidence before changing release.
    const desktop = page.viewportSize()
    await page.setViewportSize({ width: 960, height: 780 })
    const trigger = page.getByTestId('open-evidence')
    await trigger.click()
    await panel.locator('blockquote').filter({ hasText: 'MDT-272231' }).waitFor()
    await capture(page, 'compact-answer')
    await closeDrawer(page, panel, trigger)
    await page.setViewportSize(desktop)
    await panel.waitFor()
  })
  await check('clear stale evidence on scope change', async () => {
    await choose(page, 'release', '2.0.1.1')
    await page.getByTestId('source-link').waitFor({ state: 'hidden' })
    assert.equal(await page.getByTestId('question').locator('textarea').inputValue(), question)
    const result = await submit(page, origin, 'PowerStore', '2.0.1.1', question)
    assert.equal(result.status, 'no_evidence')
    assert.equal(result.evidence.length, 0)
    assert.ok(!result.model && result.mode !== 'fact' && result.mode !== 'llm')
    assert.equal(await page.getByTestId('fact').count(), 0)
    assert.equal(await page.getByTestId('source-link').count(), 0)
    assert.equal(await page.getByTestId('question').locator('textarea').inputValue(), question)
    await capture(page, 'no-evidence')
    // 中文：按“修改筛选”后直接用键盘继续选择，原问题仍应可用。
    // English: The scope action must return keyboard focus to the picker and preserve the question.
    await page.getByRole('button', { name: '修改筛选' }).click()
    await page.locator('[data-testid="product"]:focus').waitFor()
    assert.equal(await page.getByTestId('question').locator('textarea').inputValue(), question)
  })
  await check('free-form Chinese question', async () => {
    await choose(page, 'release', '5.x')
    const result = await submit(page, origin, 'PowerStore', '5.x', '什么是精简配置？')
    assert.ok(result.evidence.some(item => item.page === '20'))
    await panel.locator('blockquote').filter({ hasText: /thin provisioning/i }).waitFor()
    freeForm = { mode: result.mode, status: result.status, model: result.model }
  })

  // 中文：切换至无系统版本的 MSA，核实上一次的 5.x 未混入请求。比较两个相邻事件号的严重性，
  // 分别点击对应卡片，并核对引文仍在同一页，不依据同一个问题描述推定处理方法相同。
  // English: Switching to MSA must drop the stale 5.x release. Assert distinct severities
  // for adjacent event IDs. Check both clickable cards against their shared source page.
  await check('MSA event severity comparison', async () => {
    await choose(page, 'product', 'HPE MSA 2070/2072')
    const result = await submit(page, origin, 'MSA 2070/2072', null, '事件 6.3 和 6.4 有什么区别？')
    assert.ok(result.evidence.some(item => item.page === '16'))
    const cards = page.locator('.event-grid button')
    await cards.nth(1).waitFor()
    assert.equal(await cards.count(), 2)
    for (const label of [/6\.3\s*警告 Warning/, /6\.4\s*信息 Info/]) {
      await cards.filter({ hasText: label }).click()
      await panel.locator('article footer').filter({ hasText: '第 16 页' }).waitFor()
    }
    await capture(page, 'events')
  })

  // 中文：用同一版本下多篇手册验证搜索与问答分离。切到第二条后核对节选和链接均随选择更新，
  // 防止只换了高亮样式。搜索结果不会发布到外部或提交反馈。
  // English: Search a multi-document release. The second selection must change both the
  // displayed excerpt and the original source, not just the highlight. No feedback is sent.
  await check('search, second evidence and Markdown source', async () => {
    await page.getByTestId('mode-search').click()
    await choose(page, 'product', 'Prometheus')
    await choose(page, 'release', '3.0.1')
    const result = await submit(page, origin, 'Prometheus', '3.0.1', 'fallback_scrape_protocol', 'search')
    assert.equal(result.status, 'evidence_only')
    assert.ok(result.evidence.length >= 2)
    await panel.getByRole('button', { name: /资料 2 ·/ }).click()
    const item = result.evidence[1]
    assert.notEqual(item.source_url, result.evidence[0].source_url)
    assert.equal((await panel.locator('blockquote').textContent()).trim(), item.excerpt.trim())
    await source(page, origin, item, 'text/plain')
    await capture(page, 'manual')
    // 中文：先收起再展开宽屏资料，核实选择没有丢失，不重新请求模型。
    // English: Collapse and restore desktop references, verifying selection without invoking the model again.
    await panel.getByRole('button', { name: '收起资料依据' }).click()
    await page.locator('[data-testid="open-evidence"]:focus').waitFor()
    await page.getByTestId('open-evidence').click()
    await panel.waitFor()
    assert.equal((await panel.locator('blockquote').textContent()).trim(), item.excerpt.trim())
  })

  // 中文：历史数据只来自本次隔离浏览器。验证筛选不串入其他问题，按 Escape 退出后恢复焦点。
  // English: Filter only this isolated session's own history. Escape must restore keyboard focus.
  await check('history filter and focus return', async () => {
    const history = page.getByTestId('history-open')
    await history.click()
    const filter = page.getByTestId('history-filter')
    await filter.fill('精简配置')
    const entries = page.locator('.history-entry:visible')
    await entries.filter({ hasText: '什么是精简配置？' }).waitFor()
    assert.equal(await entries.count(), 1)
    await capture(page, 'history')
    await filter.fill('NO_MATCH_000000')
    assert.equal(await entries.count(), 0)
    await closeDrawer(page, filter, history)
  })

  // 中文：在同一无头页面缩小到手机宽度，检查无横向溢出、引用抽屉可打开和关闭、输入框可再次访问。
  // English: Resize only the headless viewport. Verify no horizontal overflow, open and close
  // the sources drawer, then check that the question can receive input again.
  await check('mobile evidence drawer', async () => {
    const trigger = page.getByTestId('open-evidence')
    await page.setViewportSize({ width: 900, height: 540 })
    await trigger.waitFor()
    await capture(page, 'compact')
    await page.setViewportSize({ width: 320, height: 640 })
    await trigger.waitFor()
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1))
    await capture(page, 'narrow')
    await trigger.click()
    await panel.locator('blockquote').filter({ hasText: 'fallback_scrape_protocol' }).waitFor()
    // 中文：试点模式只检查链接能否点到，不打开新页或访问外部站点。
    // English: The trial checks that the link is reachable without navigating or opening a viewer.
    await panel.getByTestId('source-link').click({ trial: true })
    await capture(page, 'narrow-drawer')
    await closeDrawer(page, panel, trigger)
    const input = page.getByTestId('question').locator('textarea')
    await input.fill('核对采集配置')
    assert.equal(await input.inputValue(), '核对采集配置')
  })
  // 中文：在手机宽度打开帮助，验证说明可以关闭，草稿不会丢失。清除操作只作用于临时浏览器。
  // English: Open help on mobile and preserve the draft. Confirm deletion only in the temporary browser.
  await check('mobile help, mode switch and clear history', async () => {
    const help = page.getByTestId('help-open')
    await help.click()
    const done = page.getByRole('button', { name: '知道了' })
    await done.waitFor()
    await capture(page, 'help-mobile')
    await closeDrawer(page, done, help)
    assert.equal(await page.getByTestId('question').locator('textarea').inputValue(), '核对采集配置')
    await page.getByTestId('mode-ask').click()
    await page.getByTestId('history-open').click()
    await page.getByTestId('history-clear').click()
    const confirm = page.getByRole('button', { name: '确认清空', exact: true })
    await confirm.waitFor()
    assert.ok(await page.locator('.history-entry:visible').count() > 0)
    await confirm.click()
    await confirm.waitFor({ state: 'hidden' })
    assert.equal(await page.locator('.history-entry').count(), 0)
  })

  // 中文：另行验收本机模型时必须确认模型确实作答，不能将检索降级结果计为生成成功。
  // English: In explicit local-model acceptance, evidence-only fallback cannot count as generation.
  if (process.env.OMNIDOC_REQUIRE_LLM === '1') {
    await check('local model answered thin provisioning', async () => {
      assert.equal(freeForm.mode, 'llm')
      assert.equal(freeForm.status, 'answered')
      assert.ok(freeForm.model?.trim())
    })
  }
}
