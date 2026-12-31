# OmniDocQA 企业产品支持调研 v01

## 推荐方向

以厂商、产品、型号、当前版本和操作目标为检索条件。用户可以直接搜手册，也可以问中文问题。答案必须能定位到手册原文，区分已解决问题与仍需处理的事件。继续使用 Vue 3、Vite、Nuxt UI 和现有 Python 服务，先验证真实用户任务，再决定是否引入检索平台。

## 参考产品

|产品与官方入口|参考的具体行为|对 OmniDocQA 的决定|
|---|---|---|
|[Onyx](https://docs.onyx.app/overview/core_features/chat) · 开放核心|查看来源面板、筛选来源并区分引用结果。|优先用于工程师工作台。右侧显示引用与其他检索结果，禁止将所有候选都作为答案证据。|
|[RAGFlow](https://ragflow.io/docs/v1.1.0/retrieval_testing) · 开源|用真实问题检查召回块、内容和排序。|知识管理员查看原 PDF 与解析块；测试跨页表头、问题号、严重程度和处置列是否错位。|
|[Dify](https://docs.dify.ai/en/self-host/use-dify/knowledge/test-retrieval) · 源码可用|在知识库中模拟提问并调整检索配置。|用同题不同版本比较召回，检索测试独立于生成。注意其[附加许可条件](https://github.com/langgenius/dify)。|
|[Kapa](https://docs.kapa.ai/integrations/website-widget/features/search) · 商业|搜索与 AI 问答可以切换，来源分组。|面向手册用户的默认入口。切换时保留问题和产品版本，证据不足直接显示检索结果。|
|[Glean](https://docs.glean.com/user-guide/assistant/glean-chat/glean-chat-citations/glean-citations) · 商业|行内引用和错误引用反馈，与[可见范围](https://docs.glean.com/user-guide/assistant/how-glean-accesses-info)联动。|每个步骤能回到对应页，并对单条引用报告版本错误或过期。|
|[Inkeep](https://docs.inkeep.com/talk-to-your-agents) · 开放组件与服务|嵌入聊天组件并传入页面上下文。|后续可把帮助入口嵌入产品，用户确认自动识别的版本。前端维持 Vue，不直接移植 React 组件。|

这些资料支持界面和行为比较，没有证明各产品能严格判断版本适用性。这里未安装这六套产品做性能或权限实测。Onyx 的 [企业目录与其他目录许可不同](https://github.com/onyx-dot-app/onyx/blob/main/LICENSE)，不直接复制源码或视觉资产。

## 设计评审

A 证据工作台作为主方向，适合把回答与手册并排核对。B 事件诊断作为事件号命中后的专门视图，突出严重度和关联事件。C 知识检索可作首次进入或嵌入帮助中心的轻量入口。三者共用产品范围和引用对象。用户选定前不替换成正式 Vue 客户端。

让评审者分别完成以下任务，记录找到第一条正确依据的时间、错误版本操作次数、追问次数和原文打开成功率。

1. PowerStore 5.x 创建卷，定位《Configuring Volumes》第 10 页，检查应用类别和主机前提。
2. PowerStoreOS 2.0.0.0 查询 MDT-272231，指出其在已解决列表中。
3. HPE MSA 2070/2072 对比 6.3、6.4，确保两条建议不串行。
4. Prometheus 3.0.1 查询 fallback_scrape_protocol，切换到 2.55.1 时不沿用旧结论。
5. 查询缺少产品型号或版本的问题，允许追问和查看授权范围内的候选资料。

## 本地资料与运行

本地图库位于 D:/code/reference/OmniDocQA-UX/index.html。manifest.json 记录官方页面与配图来源。范围是本轮选中的相关页面，未获得商业产品内部设计源文件，不能作为公开发行素材。原始网页可能依赖在线脚本，离线优先用图库与 TXT。

安装 requirements-support.txt 后在仓库根目录运行 python src/start_fastapi.py，通过 http://127.0.0.1:8000/docs 试用产品目录和手册问答接口。离线检索说明见 [SUPPORT_REFERENCE.md](SUPPORT_REFERENCE.md)。当前问答仅对有人工核对规则的少数问题生成固定中文指导，其余优先展示证据。可选外部模型默认关闭。当前没有账号权限系统，不要开放到公网。

