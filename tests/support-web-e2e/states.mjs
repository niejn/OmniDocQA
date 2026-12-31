import assert from 'node:assert/strict'
import { capture, choose, closeDrawer } from './workspace.mjs'

// 中文：只在 test:states 运行。浏览器使用本地网页，产品目录和问答全部由内存提供。
// 数据故意不含设备处理建议。任何失败都由 run.mjs 写入 reports/states-*.json，关闭浏览器即撤销拦截。
// English: Only test:states loads these synthetic API fixtures over the local Web UI. They contain
// no device instructions. The runner records failures in reports/states-*.json and closes the
// isolated browser to remove all interception. No backend data or model settings are changed.
export async function verifyStates(page, origin, check) {
  const api = origin + '/agent/api/support/'
  const calls = []
  const question = '测试问题，如何查阅设备状态？'
  const input = page.getByTestId('question').locator('textarea')
  const send = page.getByTestId('send')
  const answer = page.getByTestId('answer')
  const panel = page.getByTestId('evidence-panel')
  const fallback = {
    mode: 'local', status: 'evidence_only', verification: 'rejected',
    answer: '仅供核对测试资料 [1]。',
    evidence: [{
      title: '测试手册', file: 'sample.pdf', page: '3', url: '',
      excerpt: '用于测试滚动的模拟原文。'.repeat(100) + '节选结束',
    }],
  }

  // 中文：首次请求暂不返回，等待点击取消。第二次模拟服务不可用，第三次返回仅有原文的结果。
  // 第四次为独立桌面流程，停在加载态，测试主动返回 503 后仅允许一次重试，使用短节选检查桌面排版。
  // 未计划的请求全部阻止，避免误触真实服务。请求体只在本次测试内比较，报告不保存正文。
  // English: Hold the first query for cancellation, simulate HTTP 503 (service unavailable) on
  // the second and respond with evidence only on retry. Block unexpected API calls. Compare
  // payloads in memory without recording questions in the report. Hold the fourth request for
  // the desktop loading view. After a controlled 503, allow one retry with a short excerpt.
  let pending
  await page.route(api + '**', async route => {
    const request = route.request()
    if (request.url() === api + 'products' && request.method() === 'GET') {
      return route.fulfill({ json: { products: [{ name: 'PowerStore', releases: ['2.0.0.0'] }] } })
    }
    if (request.url() !== api + 'ask' || request.method() !== 'POST') return route.abort()
    calls.push(request.postDataJSON())
    if (calls.length === 1 || calls.length === 4) {
      pending = route
      return
    }
    if (calls.length === 2) return route.fulfill({ status: 503, json: {} })
    if (calls.length === 3) return route.fulfill({ json: fallback })
    if (calls.length === 5) return route.fulfill({ json: {
      ...fallback, evidence: [{ ...fallback.evidence[0], excerpt: '用于桌面布局检查的模拟原文。' }],
    } })
    return route.abort()
  })

  // 中文：在矮窗先清除版本，再使用网页快捷键提交。取消后检查草稿和焦点，未完成的请求不得留下答案。
  // English: Clear release in a short viewport, then submit via the page shortcut. A cancelled
  // request must leave a focused draft, no answer, and a working send button.
  await check('mock short window, pending request and cancellation', async () => {
    await page.setViewportSize({ width: 840, height: 520 })
    await page.goto(origin, { waitUntil: 'domcontentloaded' })
    await choose(page, 'release', '2.0.0.0')
    await page.getByTestId('clear-scope').click()
    await input.fill(question)
    const sent = page.waitForRequest(api + 'ask')
    await input.press('Control+Enter')
    await sent
    const cancel = page.getByTestId('cancel')
    await cancel.waitFor()
    assert.equal(await send.isDisabled(), true)
    await capture(page, 'mock-loading')
    assert.deepEqual(calls, [{ product: 'PowerStore', release: null, question, mode: 'ask' }])
    await cancel.click()
    await cancel.waitFor({ state: 'hidden' })
    await pending.abort()
    assert.equal(await input.inputValue(), question)
    await page.waitForFunction(el => el === document.activeElement, await input.elementHandle(), { timeout: 5000 })
    assert.equal(await answer.count(), 0)
    assert.equal(await send.isEnabled(), true)
  })

  // 中文：缩至手机宽度后模拟服务异常，检查重试成功且范围不变。核验被拒时只可查阅原文。
  // English: Retry a simulated service failure at mobile width without changing scope. A rejected
  // verification may expose original sources, but never a verified badge or model identity.
  await check('mock mobile error, retry and rejected verification', async () => {
    await page.setViewportSize({ width: 320, height: 640 })
    await send.click()
    const retry = page.getByTestId('retry')
    await retry.waitFor()
    assert.equal(await input.inputValue(), question)
    await capture(page, 'mock-error')
    await retry.click()
    await answer.getByText('回答未通过复核').waitFor()
    assert.equal(calls.length, 3)
    assert.deepEqual(calls[2], calls[1])
    assert.deepEqual(calls[1], calls[0])
    assert.equal(await page.getByTestId('answer-model').count(), 0)
    assert.equal(await page.getByTestId('verification').count(), 0)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1))
    await capture(page, 'mock-rejected')
  })

  // 中文：使用键盘滚到长节选末尾，关闭抽屉后焦点应回到原按钮。最后新建查询以验证清空状态。
  // English: Scroll to the end of a long excerpt using the keyboard, check focus return on
  // dismissal, and start a fresh query. Only the temporary page's draft is cleared.
  await check('mock long mobile evidence, keyboard and reset', async () => {
    const trigger = answer.getByRole('button', { name: '查看原文' })
    await trigger.click()
    const excerpt = panel.getByRole('region', { name: '原文节选' })
    await excerpt.waitFor()
    assert.ok(await excerpt.evaluate(el => el.scrollHeight > el.clientHeight))
    await excerpt.press('End')
    await page.waitForFunction(el => el.scrollHeight - el.clientHeight - el.scrollTop < 2,
      await excerpt.elementHandle(), { timeout: 5000 })
    await closeDrawer(page, panel, trigger)
    await page.getByTestId('fresh').click()
    await answer.waitFor({ state: 'hidden' })
    assert.equal(await input.inputValue(), '')
    assert.equal(await send.isDisabled(), true)
    await capture(page, 'mock-mobile-home')
  })

  // 中文：重新载入页面，确保桌面流程从 1440 × 960 首页开始，旧查询和抽屉状态不会影响截图。
  // 表单提交后等到拦截器收到请求才留图，不依赖网络速度或固定延时。目录由 OMNIDOC_LAYOUT_DIR 指定。
  // English: Reload at 1440 × 960 so mobile history and drawer state cannot affect desktop evidence.
  // Wait for the intercepted request instead of using sleeps. Optional images go to OMNIDOC_LAYOUT_DIR.
  await check('mock desktop loading at 1440x960', async () => {
    await page.setViewportSize({ width: 1440, height: 960 })
    await page.goto(origin, { waitUntil: 'domcontentloaded' })
    await choose(page, 'release', '2.0.0.0')
    await input.fill(question)
    await Promise.all([page.waitForRequest(api + 'ask'), send.click()])
    await page.getByTestId('cancel').waitFor()
    assert.equal(await send.isDisabled(), true)
    assert.deepEqual(calls[3], { product: 'PowerStore', release: '2.0.0.0', question, mode: 'ask' })
    await capture(page, 'mock-desktop-loading')
  })

  // 中文：原请求由测试返回 503，确认保留草稿后才能重试。重试必须使用相同版本，复核失败必须明确标识。
  // 桌面资料栏应直接可见。判定失败时停止并保存阶段报告，不触发真实推理。
  // English: Resolve the pending request with 503. Check draft preservation before retrying the
  // exact scope. Expect an explicit rejection and visible desktop evidence. Any failure stops
  // the suite with a stage report. The real inference service is never contacted.
  await check('mock desktop error, retry and rejection at 1440x960', async () => {
    await pending.fulfill({ status: 503, json: {} })
    const retry = page.getByTestId('retry')
    await retry.waitFor()
    assert.equal(await input.inputValue(), question)
    await capture(page, 'mock-desktop-error')
    await retry.click()
    await answer.getByText('回答未通过复核').waitFor()
    await panel.locator('blockquote').filter({ hasText: '模拟原文' }).waitFor()
    assert.equal(calls.length, 5)
    assert.deepEqual(calls[4], calls[3])
    assert.equal(await page.getByTestId('answer-model').count(), 0)
    assert.equal(await page.getByTestId('verification').count(), 0)
    // 中文：复核失败后用户需要补充原问题。检查实际输入框仍可编辑且原文未丢失，不能只核对标题。
    // English: After rejection, the user must be able to refine the original draft. Verify the
    // editable control itself, since a preserved heading alone cannot be edited.
    assert.equal(await input.inputValue(), question)
    assert.equal(await input.isEditable(), true)
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1))
    await capture(page, 'mock-desktop-rejected')
  })

  // 中文：在已有一条测试记录的页面检查键盘操作。取消清空不得删除记录，新建问答后焦点应回到输入框。
  // English: Use the existing synthetic history. Cancelling deletion must retain the entry.
  // Start a fresh question and check the focus after the drawer has actually closed.
  await check('short desktop history cancellation and fresh question focus', async () => {
    await page.setViewportSize({ width: 1024, height: 540 })
    await page.getByTestId('history-open').click()
    const clear = page.getByTestId('history-clear')
    await clear.click()
    await page.locator('[data-testid="history-cancel"]:focus').waitFor()
    await page.keyboard.press('Enter')
    await page.locator('[data-testid="history-clear"]:focus').waitFor()
    assert.equal(await page.locator('.history-entry').count(), 1)
    await page.locator('.history-footer').getByRole('button', { name: '新建问答' }).click()
    await clear.waitFor({ state: 'hidden' })
    await page.locator('[data-testid="question"] textarea:focus').waitFor()
    assert.equal(await input.inputValue(), '')
  })

  // 中文：用一次性路由隔离桌面证据测试，三段均为内存中的虚构手册，仅前两段被引用。
  // 页面重新载入以清除上一个场景的历史。意外请求仍被公共路由阻止，不调用模型或下载原文。
  // English: Serve three synthetic excerpts for one request only, citing the first two.
  // Reload to isolate history. The existing guard blocks extra requests, so no model or file is needed.
  await check('mock desktop source switching and long excerpt navigation', async () => {
    await page.setViewportSize({ width: 1440, height: 960 })
    await page.goto(origin, { waitUntil: 'domcontentloaded' })
    await page.locator('[data-testid="product"]:enabled').waitFor()
    const padding = 'Sample manual paragraph for testing the local scroll position. '.repeat(110)
    const evidence = ['First example.', padding + 'Workaround: Example marker only.', padding + 'End of text.']
      .map((excerpt, i) => ({ title: '模拟资料 ' + (i + 1), file: 'mock.pdf', page: String(i + 1), url: '', excerpt }))
    await page.route(api + 'ask', route => route.fulfill({ json: {
      mode: 'llm', model: 'mock', status: 'answered', verification: 'not_run',
      answer: '仅测试引文切换 [1] [2]。', evidence,
    } }), { times: 1 })
    await input.fill('模拟手册的两个引用在哪里？')
    await send.click()
    const region = panel.getByRole('region', { name: '原文节选' })
    await region.locator('blockquote').filter({ hasText: 'First example.' }).waitFor()
    const source = n => panel.getByRole('button', { name: new RegExp('资料 ' + n + ' ·') })
    const outer = () => page.evaluate(() => [window.scrollX, window.scrollY,
      document.querySelector('.od-report').scrollTop, document.querySelector('.od-sources').scrollTop])
    const initial = await outer()

    // 中文：仅检查文字存在会漏掉高亮在屏外的情况。等待真实布局把标记移入节选范围，
    // 同时检查外页位置不变。按 Home 返回顶部后再次点击已选项，仍应定位到同一标记。
    // English: Text presence alone would miss an off-screen highlight. Require the mark inside
    // the excerpt with no outer scroll. Return to the top and click the selected source again.
    const visibleMark = async () => {
      await region.locator('mark').filter({ hasText: 'Example marker only' }).waitFor()
      await page.waitForFunction(el => {
        const bounds = el.getBoundingClientRect()
        const mark = el.querySelector('mark').getBoundingClientRect()
        return el.scrollTop > 0 && mark.top >= bounds.top && mark.bottom <= bounds.bottom
      }, await region.elementHandle(), { timeout: 5000 })
      assert.deepEqual(await outer(), initial)
    }
    await source(2).press('Enter')
    await visibleMark()
    await region.press('Home')
    await page.waitForFunction(el => el.scrollTop === 0, await region.elementHandle(), { timeout: 5000 })
    assert.equal(await source(2).getAttribute('aria-pressed'), 'true')
    await source(2).click()
    await visibleMark()
    await capture(page, 'mock-desktop-highlight')

    // 中文：键盘打开未引用资料，没有匹配词时从顶部读起，End 能读到末尾。
    // 失败记录到 reports/states-*.json，关闭浏览器即清理测试数据，最后才允许推进虚拟时间。
    // English: Use the keyboard to open an uncited source without a match. It should start at
    // the top and allow End to reach the bottom. The runner reports failures in reports/states-*.json
    // and discards test data on close. Keep the clock simulation last.
    await panel.getByRole('tab', { name: /检索结果/ }).press('Enter')
    await source(3).press('Enter')
    await region.locator('blockquote').filter({ hasText: 'End of text.' }).waitFor()
    assert.equal(await region.locator('mark').count(), 0)
    await page.waitForFunction(el => el.scrollTop === 0, await region.elementHandle(), { timeout: 5000 })
    await region.press('End')
    await page.waitForFunction(el => el.scrollTop > 0 && el.scrollHeight - el.clientHeight - el.scrollTop < 2,
      await region.elementHandle(), { timeout: 5000 })
    assert.deepEqual(await outer(), initial)
  })

  // 中文：仅这次重新加载提供模拟 MSA 目录和一条包含两事件的节选。第一段故意提到第二个编号，
  // 检查定位依据为事件标题，不能根据文件或编号首次出现处猜测。路由仅生效一次，不影响后续目录重试。
  // English: Override the directory and query once for one synthetic MSA excerpt containing two
  // events. A cross-reference before the second heading must not redirect the highlight.
  // These one-shot fixtures expire before the final directory retry and never contact a model.
  await check('mock two MSA events sharing one unmodified excerpt', async () => {
    const text = '6.3 Warning Sample A mentions 6.4. Recommended action: Alpha example.\n' +
      '6.4 Info Sample B. Recommended action: Beta example.'
    await page.route(api + 'products', route => route.fulfill({ json: {
      products: [{ name: 'MSA 2070/2072', releases: [] }],
    } }), { times: 1 })
    await page.route(api + 'ask', route => route.fulfill({ json: {
      mode: 'llm', model: 'mock', status: 'answered', verification: 'not_run',
      answer: '模拟两条事件共用一个引文 [1]。',
      evidence: [{ title: '模拟事件', file: 'events.pdf', page: '1', url: '', excerpt: text }],
    } }), { times: 1 })
    await page.goto(origin, { waitUntil: 'domcontentloaded' })
    await page.locator('[data-testid="product"]:enabled').waitFor()
    await input.fill('事件 6.3 与 6.4 的区别？')
    await send.click()
    const cards = page.locator('.event-grid button')
    const quote = panel.locator('blockquote')
    // 中文：往返选择两次，验证每次只选中一张卡片，高亮对应段落，原文和换行保持不变。
    // English: Switch both ways. Require one pressed card, the matching action and unchanged line breaks.
    for (const [code, action] of [['6.3', 'Alpha example.'], ['6.4', 'Beta example.'], ['6.3', 'Alpha example.']]) {
      const card = cards.filter({ has: page.locator('strong').filter({ hasText: code }) })
      await card.click()
      assert.equal(await cards.count(), 2)
      assert.equal(await page.locator('.event-grid button[aria-pressed=true]').count(), 1)
      assert.equal(await card.getAttribute('aria-pressed'), 'true')
      await quote.locator('mark').filter({ hasText: action }).waitFor()
      assert.equal(await quote.locator('mark').count(), 1)
      assert.equal(await quote.textContent(), text)
    }
    await capture(page, 'mock-shared-events')
  })

  // 中文：仅最后一步推进隔离网页的虚拟时间，模拟目录超时。第二次请求交回上方模拟路由，
  // 不能再用第一次已取消的信号。关闭浏览器即恢复时钟，失败记录见 reports/states-*.json。
  // English: Advance the isolated page clock only in the final step. Hold one directory request
  // through its timeout and let the existing mock answer the retry. Browser teardown discards
  // the virtual clock. Failures stay in reports/states-*.json, with no change to real clocks or data.
  await check('directory retry after timeout', async () => {
    await page.clock.install()
    let stalled
    await page.route(api + 'products', route => { stalled = route }, { times: 1 })
    const requested = page.waitForRequest(api + 'products')
    await page.reload({ waitUntil: 'domcontentloaded' })
    await requested
    await page.clock.fastForward(36000)
    await page.getByTestId('retry').waitFor()
    await stalled.abort()
    await page.getByTestId('retry').click()
    await page.locator('[data-testid="product"]:enabled').waitFor()
    assert.match(await page.getByTestId('product').innerText(), /PowerStore/)
  })
}
