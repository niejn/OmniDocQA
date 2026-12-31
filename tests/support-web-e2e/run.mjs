import assert from 'node:assert/strict'
import { join } from 'node:path'
import { chromium } from 'playwright'
import {
  cleanTestEnvironment, createTempWorkspace, runHiddenProcess, writeTestReport,
} from '@langton/playwright-kit'
import { readAnswer, verifyWorkspace } from './workspace.mjs'
import { verifyBlindCases } from './blind.mjs'
import { verifyStates } from './states.mjs'

// 中文：先固定仅限本机的入口，建立逐项记录。测试只连接已启动的开发站，不安装或重启任何服务。
// English: Scope the run to the local development site. Start with an empty record of checks.
// The caller owns the server. No install, restart or production credentials are required.
const port = Number(process.env.OMNIDOC_TEST_PORT ?? 18763)
assert.ok(Number.isInteger(port) && port > 0 && port < 65536)
const origin = 'http://127.0.0.1:' + port
const blind = process.argv.includes('--blind')
// 中文：模拟与真实调用不可混用。只有 --states 启用人工响应，报告和图片单独命名。
// English: Reject mixed modes before launch. Only --states uses synthetic API data and distinct report names.
const states = process.argv.includes('--states')
assert.ok(!(states && blind))
const report = {
  suite: states ? 'states' : blind ? 'blind' : 'workspace',
  evidenceLevel: states ? 'renderer-mock' : 'real-service', origin, toolkit: '@langton/playwright-kit@1.1.0',
  playwright: '1.65.2', headless: true,
  service: states ? 'synthetic products and query responses' : 'local support API and local document index',
  started: new Date().toISOString(), passed: false, checks: [], windowViolations: [], responses: [],
  unverified: ['external sites', 'cloud models', 'production access', 'physical hardware'],
}
let browser, temp, context, deadline
const errors = []
const responseChecks = []
async function check(name, fn) {
  const step = { name, status: 'failed' }
  report.checks.push(step)
  // 中文：每个步骤单独计时，失败也保留耗时，便于区分检索延迟和浏览器等待。
  // English: Measure wall time per step even on failure; do not confuse it with model latency.
  const start = performance.now()
  try {
    await fn(step)
    step.status = 'passed'
  } finally {
    step.elapsedMs = Math.round(performance.now() - start)
  }
}

try {
  // 中文：记录当前代码版本与有无未提交文件，避免将本地结果误记为已发布版本。只记录状态，不保存路径列表。
  // English: Capture commit and dirty state before launching the isolated test. Discard file lists.
  await check('revision', async () => {
    const git = (...args) => runHiddenProcess('git', args, { timeoutMs: 45000 })
    report.commit = (await git('rev-parse', 'HEAD')).stdout.trim()
    report.dirty = Boolean((await git('status', '--porcelain')).stdout.trim())
  })

  // 中文：使用独立的无头浏览器和临时下载区。仅传递系统必需的环境变量，不传递密钥。
  // 阻止外站和额外标签，限制单步与总时长，超时只关闭本轮新建的浏览器。
  // English: Use a fresh headless browser and temporary download area. Allow only OS essentials.
  // Block remote traffic and unexpected pages. Timeouts close only this run's browser.
  let page
  await check('isolated browser', async () => {
    temp = createTempWorkspace('omnidoc-support-')
    const env = cleanTestEnvironment(Object.fromEntries(Object.entries(process.env)
      .filter(([key]) => /^(path|systemroot|windir|localappdata|home|userprofile|lang)$/i.test(key))))
    browser = await chromium.launch({
      headless: true, timeout: 60000, downloadsPath: temp.path,
      env: { ...env, TMP: temp.path, TEMP: temp.path, TMPDIR: temp.path },
    })
    deadline = setTimeout(() => {
      errors.push('overall_timeout')
      void browser.close().catch(() => {})
    }, 1000000)
    context = await browser.newContext({
      viewport: { width: 1440, height: 960 }, locale: 'zh-CN', acceptDownloads: false,
      permissions: [], serviceWorkers: 'block',
    })
    context.setDefaultTimeout(30000)
    await context.route('**/*', route => new URL(route.request().url()).origin === origin
      ? route.continue() : route.abort())
    page = await context.newPage()
    // 中文：仓库处于开发中，运行中换包可能使按需加载的脚本或样式失效。只记录本机文件类别和状态。
    // English: A rebuild can invalidate lazy chunks. Log only the kind and status of failed local
    // scripts or styles. A failed dependency invalidates the run; rerun after a stable build.
    function checkAsset(request, status) {
      const kind = request.resourceType()
      if (new URL(request.url()).origin !== origin || !['script', 'stylesheet'].includes(kind)) return
      report.assetFailures ??= []
      report.assetFailures.push({ kind, status })
      errors.push('asset_load_failure')
    }
    page.on('requestfailed', request => checkAsset(request, 'failed'))
    page.on('response', response => {
      if (response.status() >= 400) checkAsset(response.request(), response.status())
    })
    // 中文：仅保留模型标识、检索各阶段的条数和模式。检索关键词可能含隐私，故不直接记录 query。
    // English: Keep model identity, stage counts and answer mode. Exclude query text and excerpts.
    // 中文：流的响应头先到，末行可能迟很多。等待每个解析任务完成再写报告，避免漏报失败。
    // English: Streaming headers can arrive well before the final line. Await all parsing tasks
    // before reporting, retaining only phase names and cache status in addition to existing metadata.
    async function recordAnswer(response) {
      try {
        const { final, phases, streamed } = await readAnswer(response)
        const { mode, status, model, evidence, retrieval, verification, cached } = final
        const { dense, sparse, fused, reranked, engine, embedding_model, reranker_model } = retrieval ?? {}
        report.responses.push({ mode, status, model, count: evidence.length, verification, cached, phases, streamed,
          dense, sparse, fused, reranked, engine, embedding_model, reranker_model })
      } catch {
        errors.push('response_metadata_missing')
      }
    }
    page.on('response', response => {
      if (response.url() === origin + '/agent/api/support/ask' && response.status() === 200) {
        responseChecks.push(recordAnswer(response))
      }
    })
    context.on('page', extra => {
      report.windowViolations.push('unexpected_page')
      void extra.close().catch(() => {})
    })
    page.on('pageerror', () => errors.push('uncaught_page_error'))
  })

  // 中文：仅状态测试替换接口，其余两组访问真实本机服务。页面错误或弹窗均使本次失败。
  // English: Intercept API traffic only for state testing. Page errors or popups fail all suites.
  if (states) await verifyStates(page, origin, check)
  else if (blind) await verifyBlindCases(page, origin, check)
  else await verifyWorkspace(page, origin, check)
  await check('page integrity', async () => {
    await Promise.all(responseChecks)
    assert.deepEqual(errors, [])
    assert.deepEqual(report.windowViolations, [])
  })
  report.passed = report.checks.every(step => step.status === 'passed')
} catch (error) {
  // 中文：失败时只写阶段与错误种类，避免把用户文档、问题或接口正文写入日志。
  // English: Keep only stage and error class. Never log assertions containing document content.
  report.failure = {
    stage: report.checks.at(-1)?.name, error: error.name, code: error.code,
    location: error.stack?.match(/(?:blind|workspace|states|run)\.mjs:\d+:\d+/)?.[0],
  }
} finally {
  // 中文：按创建顺序的逆序清理，只删除工具包校验过的临时目录。每次都保留独立报告用于重跑对照。
  // English: Close resources in reverse order and let the kit check the temporary directory
  // before removal. Every attempt keeps its own report. Cleanup failures also fail the process.
  clearTimeout(deadline)
  report.cleanup = []
  for (const [resource, close] of [
    ['context', () => context?.close()], ['browser', () => browser?.close()],
    ['workspace', () => temp?.cleanup()],
  ]) {
    try {
      await close()
      report.cleanup.push({ resource, ok: true })
    } catch {
      report.cleanup.push({ resource, ok: false })
      report.passed = false
    }
  }
  report.finished = new Date().toISOString()
  const output = join('reports', (states ? 'states-' : blind ? 'blind-' : 'support-') + Date.now() + '.json')
  writeTestReport(output, report)
  console.log(output, report.passed ? 'PASS' : 'FAIL', report.failure ?? '')
  if (!report.passed) process.exitCode = 1
}
