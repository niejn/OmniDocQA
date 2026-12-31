# OmniDocQA 企业产品故障查询与版本适用性设计 v01

基线为 df6bfbc，本文是重构提案。首个场景为 Dell PowerStore，通过 HPE、Cisco、NetApp 检验通用性。首版只读，不连接设备执行命令。按最新决定，正式入口只提供产品手册问答，财报不再提供服务。下表记录改造前基线。

## 1　现在能做什么

|入口|源码与已实现能力|迁移边界|
|---|---|---|
|财报首页 /|src/frontend/src/app/page.tsx 展示中英文结果、证据、财务事实与历史。src/agent/tools/rag_service.py 的 answer_question 组合 SEC 数值 SQL 和叙述检索，支持可选证据摘录、评测入队。报告为本地 JSON。|下线 /agent/api/ask/generate，流式接口目前只发阶段与整份结果。财务路由与查询计划留在 finance。|
|文本入库与搜索|tools/ingestion_service.py、document_parser.py 处理 HTML、TXT、DOCX、PDF 和专用 EDGAR/Company Facts。章节和叶子块存 PostgreSQL，Milvus 做向量和 BM25。llamaindex_retrieval.py 有融合、重排、相邻块扩展与上下文预算。|提取检索公共组件，移出财报字段推断、申报期筛选与章节偏好。|
|文档库 /documents|tools/documents/document_service.py 支持集合、筛选、章节、保存范围、删除、证据和可选生成。文本走混合检索，图文走独立向量召回。multimodal_ingest.py 支持 OCR、fitz 回退、图片描述和本地或 MinIO 资产。|网页上传限 PDF。回答阶段读文本预览与图片描述，不能据此宣称模型看过原图。扫描件回退后无正文须标记待复核。|
|评测与运维|evaluation_pipeline.py、scripts/run_multimodal_eval.py 有文本指标、命中率、召回、MRR 和范围检查。Langfuse、LangGraph、RAGAS 默认关闭。另有独立线索提取与文档图接口。|文档库任务在进程内，重启会丢状态。tests/integration_tests/test_placeholder.py 只是占位，未证明端到端可用。|

## 2　用户任务与行为

- 一线工程师可粘贴错误码、英文日志短句或中文现象。先对序列号、地址、凭据做脱敏预览。产品、型号、当前版本、目标版本、组件和近期动作均可手工纠正。识别值与手选值冲突时先确认。
- 支持按错误码定位、同症状辨因、查询已知缺陷、比较升级前后、查找临时措施与永久修复。先给最有区分度的问题，例如“是升级到 3.0.0 后第二个节点重启时发生的吗？”。
- 每项结论显示适用条件、缺失条件、只读核查、影响、临时措施、永久修复、验证、回退或转厂商，以及对应原文。未给出回退方法就明确缺失。厂商限定由支持人员操作时只提供转交信息。未经证据支持不生成命令。
- 知识管理员导入授权来源，预览分段与版本规则差异，核准、撤回或重新发布。支持人员标记误匹配、过期、有效或未解决。反馈进入人工复核，不能直接改生产答案。

### 一个必须通过的反例

输入 PowerStoreOS 2.0.1.1 和 0xE04040010004。即使错误码完全一致，也要排除仅覆盖 1.0.4.0.5.006 及以前的 [Dell 189069](https://www.dell.com/support/kbdoc/en-us/000189069/powerstore-unable-to-load-system-configuration-data)。[194865](https://www.dell.com/support/kbdoc/en-us/000194865/gui-unavailable-appears-related-to-oom-and-blocked-thread-events-on-2-0-1-1) 仅作待核实候选，追问远程日志连接、内存与阻塞线程证据。不能仅靠版本和报错判定根因。

[220830](https://www.dell.com/support/kbdoc/en-us/000220830/powerstore-powerstore-manger-ui-may-become-inaccessible-due-to-accumulated-telemetry-records) 列出两个修复点 3.6.1.3 和 4.0.0.0，要求联系支持核实恢复。不能据此反推所有低版本均受影响，也不能直接推荐升级目标。

## 3　建议架构

```mermaid
flowchart LR
  S[官方 KB / 发行说明 / 手册] --> W[采集与解析 Worker]
  W --> R[修订快照和页图]
  W --> P[PostgreSQL 产品目录 / 规则 / 错误码 / 权限]
  W --> M[Milvus 文本混合索引与图文索引]
  V[Vue 3 + Vite + Nuxt UI] --> G[同源网关] --> A[FastAPI support]
  A --> F[身份与版本范围求交]
  P --> F
  F --> Q[精确查找 + BM25 + 语义召回]
  M --> Q
  Q --> C[规则复核 / 融合重排 / 引用检查]
  C --> O[回答或追问或转交]
  R --> C
```

首选在 src/agent/tools/support/ 增加独立模块和后台任务进程。复用现有数据库和向量服务，先用关系表表达修复与替代关系。只有多跳查询实测不足再考虑图数据库。按嵌入模型、维度与索引代际隔离集合，产品与版本通过字段过滤，避免每个补丁建一个集合。

### 数据契约

|实体|关键字段与约束|
|---|---|
|product / release|厂商、产品族、型号、组件、版本原文、分支、厂商排序键、别名。保留前导零、多段 build 和 Cisco 8.4(1) 等格式，未识别版本返回 unknown。|
|source_revision|原始 URL、文号、语言、资料修订号、抓取与发布日期、摘要、访问策略、替代关系、发布状态。修订号与软件版本独立。|
|issue / applicability|每条问题分配稳定 ID。记录 affected、excluded、fixed_in、升级来源与目标、触发条件及证据 ID。同一发行说明按问题行单独建规则。条件组内同时满足，组间任选，显式排除优先。|
|evidence / action|原文、章节路径、页码、表行、错误码原文及规范键、图片锚点、措施类型、风险、所需角色、核验与回退引用。生成摘要单独存储，不能充当原文。|
|job / publication / feedback|任务幂等键、重试次数、失败原因、发布批次、当前可见指针、问答追踪号和反馈。|

采集只接受允许的来源。原件按哈希去重，保留原 URL 和历史修订。HTML 按症状、原因、处理分节，PDF 发行表跨页续行保留表头和问题号，步骤与警告一起切分。低置信度规则人工确认。新修订用新 ID 写入，核对页数、块数、向量维度和抽样查询后事务切换指针。失败继续使用旧批次，撤回立即排除原文、图片与缓存，回滚不能恢复已撤销权限。

### 查询过程

1. 从服务器登录态取权限。先做产品、型号、可见修订和权限交集。明确空集直接结束，禁止复用 document_service.py 中空列表回退全库的语义。未知版本允许展示授权的候选标题和澄清问题。
2. 精确解析 KB、事件码和问题 ID，保留标点及前导零。中文症状可扩展英文别名，代码不翻译。规则按问题行判断适用、不适用、未知、冲突。修复点不等同于受影响范围或受支持升级路径。
3. 受限范围内并行精确检索、BM25、语义检索，必要时单独召回图文。按问题去重，以 RRF 合并排名并重排。精确命中也不能绕过范围。邻块、图片、上下文与最终引用再次过滤。
4. 先返回证据，再生成有逐项引用的结论。后端检查引用存在、同一修订、权限与条件，关键步骤无依据则移除。跨文档冲突展示差异，转人工。模型不可用时保留检索结果。记录命中与排除原因，日志只保留脱敏内容。

## 4　前端与接口

采用 [Nuxt UI 的 Vue/Vite 接入方式](https://ui.nuxt.com/)，Vue 3、TypeScript、Vue Router、Pinia。新应用建议放 src/support-web，开发用 Vite 代理，生产用同源网关将 /agent/api 转给 FastAPI。现有 Next.js 的 src/app/api 代理随旧前端退役才移除。密钥只在服务端。图标本地打包。

- /support 为工作台。顶栏选择产品、型号、版本，左侧按资料类型和组件筛选，中间展示结论与分步核查，右侧打开原文并定位页码。窄屏用 USlideover，切换版本后中止旧请求并清空旧结论。使用 USelectMenu、UTextarea、UBadge、UAccordion、UTable。状态配文字，关闭抽屉恢复键盘焦点。
- /knowledge 展示来源、修订差异、导入错误和发布状态。/evaluation 展示同题不同版本对比与失败样例。新前端只对接产品支持接口。
- GET /agent/api/support/products 和 /releases 提供联动目录。POST /agent/api/support/ask 接收 question、product_id、model、current_release、target_release、event_codes、context 和 mode。返回 trace_id、resolved_scope、status、missing_fields、candidates、actions、citations、revision_ids。状态为 answered、clarify、no_evidence、conflict 或 escalate。每条 action 必须带 evidence_ids。
- GET /agent/api/support/evidence/{id} 逐次鉴权。POST /agent/api/support/feedback 收集纠错。管理员通过 /agent/api/support/imports 创建任务，返回 202 及 job_id 后轮询。目录、证据、任务与反馈皆按权限隔离。

## 5　实验与交付顺序

[IBM TechQA](https://arxiv.org/abs/1911.02984) 将真实支持问题与技术说明配对。借鉴其问法，人工核准标准证据，按问题族分隔开发集和盲测集，不能把同一 KB 改写后分到两边。[微软过滤设计](https://learn.microsoft.com/azure/search/vector-search-filters) 提供预过滤对照。[Anthropic 实验](https://www.anthropic.com/research/contextual-retrieval) 在其数据上把前 20 块检索失败率从 5.7% 降到 1.9%。本项目需独立测量。

1. 先选一批有原文的 PowerStore 发行说明，逐行核准问题与版本，建立 100 题盲测目标。25 题精确码、25 题中文现象、20 题跨版本或升级路径、10 题跨型号、10 题信息不足、10 题权限或撤回。另用 HPE、Cisco、NetApp 做跨厂商留出测试。缺原文的摘要只供选题。
2. 固定数据快照、模型、提示词与候选数，比较 A 现有向量检索，B 加范围与精确索引，C 加 BM25 和融合，D 加产品章节上下文与重排，E 加图文。所有组强制鉴权。记录每组 Recall@5、MRR、错误适用率、追问正确率、逐项引用支持率、P95、费用与失败样例。
3. 首版建议门槛为盲测集适用证据 Recall@5 至少 90%，无权限泄露、无明确跨版本修复、无缺依据的高风险步骤。分别统计应答题覆盖率和拒答，防止全部拒答获得高分。数值是目标，尚未实测。
4. 先交付只读证据搜索和 Vue 工作台，再开引用式回答与纠错，最后扩展多厂商同步和管理台。保留索引历史修订。回归覆盖财报接口已下线、原文鉴权、任务重启、撤回和发布失败。
