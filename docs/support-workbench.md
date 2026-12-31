# 产品手册支持工作台

## 第一期网页范围

桌面浏览器优先。Vue 3、Vite 和 Nuxt UI 实现 [设计稿](../design/support-v02/) 中的 01、03–15。02 为独立插件概念稿，本期未接入宿主。手机沿用响应式网页。

- 首页可切换技术问答和产品手册。示例会切换到标注的产品并实时提交。更换产品或版本时保留问题，清除旧结果后需要重新提交。
- 宽屏并排展示回答与资料依据。点击引用定位原文节选，打开手册可核对页码。结果区宽度不足 1056 像素时，资料依据转入抽屉。检索过程展示向量、关键词、融合和重排各阶段的数量。
- 本次记录最多保留 20 条不同查询，选择记录会重新查询，刷新即清空。取消查询会停止网页等待并忽略迟到的结果，服务端已启动的推理可能继续运行。
- 检索出多份手册时，可在右侧按资料编号切换。若多个事件来自同一手册的同一页，则共用页码和手册名，按事件号切换节选。窄窗口只有一条资料时，直接显示原文。
- 点击回答中的引用编号或事件卡片，原文节选会定位到匹配处。问答模式优先查找原文中的问题文本，其次查找手册明确标注的建议操作或变通办法，再查找完整编号。多事件共用节选时只在所选事件的段落内查找。高亮用来辅助阅读，不能代替核实原文。
- 在产品手册模式中，右栏切换资料会同步定位左栏结果，键盘焦点仍保留在资料按钮。长节选可用 Home、End 阅读，重复选择同一条资料可以回到匹配处。
- 在本次记录里选择新建问答会将焦点移到输入框。按 Esc 关闭抽屉则返回打开抽屉的按钮。清空记录需要二次确认，默认聚焦取消。
- 查询失败后，保持原问题可直接重试。修改文字后再提交使用当前输入内容。输入接近 2000 字符时显示剩余容量提示。

## 本地使用

安装 Python 3.11+、Node.js 22.12+ 和 npm。在仓库根目录运行以下命令。前端构建输出到 src/support-web/dist，FastAPI 启动时挂载该目录。生产资产可由同一个进程提供，Vite 开发服务器仅用于调试。

```powershell
python -m pip install -r requirements-support.txt
npm --prefix src/support-web ci
npm --prefix src/support-web run build
python src/start_fastapi.py
```

打开 http://127.0.0.1:8000/ 。只调试前端时保持上述 API 运行，执行 npm --prefix src/support-web run dev，使用 Vite 打印的本机地址。旧 Next.js 不参与新工作台。接口说明在 /docs。

结果区和历史记录按需加载。浏览器验收期间请固定同一份构建。在正在服务的 dist 目录重新构建会删除旧版脚本，已打开的网页可能收到回答却无法渲染，刷新网页后需要重新提交。部署时先在单独目录构建，先发布新资源再切换入口，旧页面仍活跃时保留原来的带哈希文件名的资源。

资料目录默认为仓库同级 reference/OmniDocQA。可用 SUPPORT_REFERENCE_DIR 指向自有资料根目录。首次使用按 [原始清单格式](SUPPORT_REFERENCE.md) 准备原件和文本导出，再运行 python src/agent/scripts/search_support_reference.py <资料目录> --build。开源仓库不附带第三方手册、私有索引和任何模型权重。原文接口只服务受信任清单与活动索引均有的文件，PDF 指向相应页，HTML 与 Markdown 以纯文本打开。资料访问尚未按用户隔离，请保持绑定本机。

## 问答与搜索

- 搜索只找原文，不调用生成模型。技术问答按产品和所选文档版本检索。单个 PowerStore 故障编号的状态问题可直接引用发行说明中的已解决或已知问题表，返回 `fact`，不推断最早修复版本。复杂问题由模型生成带编号的中文回复，未启用模型或核验失败时仅展示证据。引用序号与右侧卡片对应。历史仅在当前页面内存中保留。
- 版本选择指资料标签。5.x 操作手册和 5.1.0.0 发行说明分开查。未指定版本时可跨版本找候选，需核对标题与适用条件。跨版本比对请分两次查询。页面中出现错误码不证明设备正受该问题影响。
- 检索使用 SQLite FTS5 和中英文词表。识别错误码和事件号后再核对标点，避免 6.3 误命中 6-3 或 6.3.1。无结果的短中文问句可在开启模型后改写一次，限英文词组，保留产品和版本。模型无法替代对资料语义、厂商限制和真实环境的判断。

## 等待时间和缓存

- 默认启动命令会在监听端口前读取本地目录、加载向量与重排模型。缺失文件不会自动下载。设置 SUPPORT_PREWARM=false 可将加载推迟至首次检索。
- POST /agent/api/support/ask 默认返回单个 JSON 对象。技术问答请求带 Accept 为 application/x-ndjson 时，每行都是独立的 JSON 对象。pending 为 generating 或 verifying 时可先看原文，answer 始终为空。仅 pending 为空时接收最终结果。事实查询和命中缓存时可能只有一行。反向代理需关闭响应缓冲。
- 检索过程的 retrieval.timing_ms 给出服务端各阶段毫秒数。检索时间包含可能触发的中文症状翻译。浏览器渲染和网络耗时另计。
- 启用本机模型后，服务进程在内存中复用通过格式检查的检索译词和通过复核的回答，合计最多 128 条，每条自写入起有效 5 分钟。每次仍重新检索，问题、产品、版本、证据顺序或内容、模型配置改变均会重新生成。cached 为 true 表示复用了已核验回答。远端模型不使用此缓存。共享机器可设 SUPPORT_ANSWER_CACHE=false 后重启，重启会清空缓存。

## 建立本地混合索引

先建好页面库，再执行以下命令。第一条从 Hugging Face 下载两个固定版本的 ONNX 模型与分词器并检查 SHA-256。默认目录为仓库同级 reference/OmniDocQA-models/encoders，可用 SUPPORT_ENCODER_DIR 调整。第二条仅从本地读取手册，按产品、版本生成向量分区，重跑时复用完整分区。自定义资料目录时替换最后一个参数。

```powershell
python src/agent/support_encoders.py --download
python src/agent/support_vectors.py ../reference/OmniDocQA
python src/agent/support_issues.py ../reference/OmniDocQA
```

工作台使用 SQLite FTS5 的 BM25 排名和本地 multilingual-e5-small 的 384 维余弦检索，两路分别取前 32 页。复用原项目的倒数排名融合（RRF），核对指定编号，再由 cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 对至多 16 个候选重排并返回前 5 个。向量文件保存在资料库下的 support-vectors，适合单机运行，无需 Milvus。E5 直接编码原始中文问题，问题和手册分别使用 query: 和 passage: 前缀。技术问答可使用本地大模型把无编号的中文现象译成英文，辅助全文检索，重排使用原问题。向量索引与旧模型不兼容，升级后需重建。页面库更新后重新构建向量，否则对应范围回退到全文检索。响应中的 retrieval 给出实际阶段和候选数。dense_score、rrf_score、rerank_score 只用于比较检索相关性，不能当成答案正确率。

第三条命令在 support-issues 生成独立 SQLite 故障条目库。按版本筛选的 PowerStore 发行说明及 MSA 事件手册优先用它，其他手册继续按页查询。故障编号只匹配条目标识。跨页记录显示起始页，必要时需翻页核对。条目级检索最多重排 12 条，展示前 5 条，最多 3 条进入生成模型。接口 retrieval.unit 标明 issue 或 page。原始资料变化时按上述顺序重建。

初稿先核对引用与数值，再由相同模型的新请求复核所引用的证据，核对操作、对象、条件、数值边界及完整性。修订最多一次且须重新通过检查。verification 为 verified 表示模型同意发布，rejected 表示复核未通过，not_run 表示没有初稿可供复核或仅查原文。复核与生成共享模型，仍可能同时出错，不等于厂商审核。

## 可选本地大模型

默认不开模型。若本机已有提供 OpenAI 兼容 /v1/chat/completions 的服务，例如 llama.cpp，在启动 Python 前在同一 PowerShell 会话配置。模型名应与本机服务对外提供的别名相同。下面的示例不下载权重。

```powershell
$env:SUPPORT_ENABLE_LLM = 'true'
$env:SUPPORT_LLM_BASE_URL = 'http://127.0.0.1:18765/v1'
$env:SUPPORT_LLM_MODEL = 'Qwen3.5-9B-IQ4_XS'
$env:SUPPORT_LLM_CONTEXT_CHARS = '6800'
$env:SUPPORT_LLM_TIMEOUT_SECONDS = '120'
python src/start_fastapi.py
```

本次评测机器的独显编号为 Vulkan1，其他机器先运行 llama-server.exe --list-devices，按实际设备替换编号，显存不足时降低 GPU 层数。先在另一个终端用本机 llama.cpp 和 [Qwen3.5-9B IQ4_XS](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) 启动模型。把下方路径替换为本机已有文件。只监听回环地址，使用完毕后按 Ctrl+C 退出。若端口已有模型服务，请使用已有服务并核对别名。

```powershell
llama-server.exe -m "path/to/Qwen3.5-9B-IQ4_XS.gguf" --host 127.0.0.1 --port 18765 --alias Qwen3.5-9B-IQ4_XS -c 4096 -np 1 --device Vulkan1 -ngl 29 -fa on -b 256 -ub 128 --threads 6 --no-webui --reasoning off
```

本机推理使用逐行编号，远端默认要求结构化引文，兼容逐行编号。服务校验来源编号、数字和版本，结构化引文还需与原文逐字相符。不能把通过校验理解为每项推理都已证实。中英文混合提问若得到纯英文回复，可在本地再翻译一次并核对数字和引用。仅在取得文档与问题外发授权的环境配置远端，必须另行设置 SUPPORT_ALLOW_EXTERNAL=true、HTTPS 基址和 SUPPORT_LLM_API_KEY。当前本机测试没有启用外发。禁用时将 SUPPORT_ENABLE_LLM 改为 false 并重启。停止工作台时在启动终端按 Ctrl+C，独立模型服务按其自身方式停止。

## 复核

在 PowerShell 中设置 $env:PYTHONPATH='src/agent'。执行 python -m unittest discover -s tests/unit_tests -p 'test_support*.py' 与 python -m unittest discover -s tests/unit_tests -p 'test_search_support_reference.py'。浏览器联调见 [自动化测试](automation-testing.md)。

|产品与资料版本|问题|预期|
|---|---|---|
|PowerStore 5.x|什么是精简配置？|Monitoring Your System 第 20 页，核对按需分配的含义|
|PowerStore 5.x|回收站的保留时间？|Configuring Volumes 第 21 页，默认 7 天，可调整|
|PowerStore 2.0.0.0|MDT-272231 是否已解决？|发行说明第 16 页，已解决章节|
|PowerStore 2.0.1.1|MDT-272231|不回退到 2.0.0.0|
|MSA 2070/2072|事件 6.3 和 6.4 有什么区别？|第 16 页，区分警告和信息|
|Prometheus 3.0.1|fallback_scrape_protocol|搜索可核对配置参考、迁移说明和变更记录|

