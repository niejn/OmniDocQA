# OmniDocQA · 逐屏评审 v02

请在 [Figma 在线评审](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=2-2) 对应画板上评论。第一期优先评审桌面网页，02 插件概念稿保留备查，14 手机稿为低优先级。

[本地画廊](review.html) 供离线对照，意见仅存在当前浏览器，请及时导出。PNG 为本地预览，SVG 可编辑，Figma 在线版采用 Noto Sans SC，文字宽度可能略有差异。

## 设计决策

建议独立网页采用 A，宿主内采用 B。两者共享范围、问题、回答、原文与检索状态。独立页面保留 IDSP 白色顶栏、深蓝主操作和金色选中线。嵌入时以宿主现有侧栏承载历史，不再重复品牌栏。这里仅讨论设计，未交付 Hermes 安装包。

- **任务优先**　把产品、版本和问题放在同一视区。切换范围时保留草稿，撤下旧答案和证据。
- **让原文可查**　桌面把约六成宽度留给回答，剩余空间给原文。每条操作都应能跳转至对应证据。长手册在自己的面板内滚动，保留提问位置。
- **收起机器信息**　模型名和相关性分数放进检索详情。参考 [Dify 检索测试](https://docs.dify.ai/en/cloud/use-dify/knowledge/test-retrieval) 和 [Flowise 文档库](https://docs.flowiseai.com/tutorials/rag)，将排障阅读与检索调试分开。模型复核只表示工作流已执行，不是厂商背书。落地时建议把绿色复核标签调整为中性文字，危险操作需显示适用条件。
- **按可用宽度适配**　优先收起历史，再把证据移入抽屉，关闭后恢复原焦点。手机操作热区至少 44 像素。03 为并列状态比较，实际一次仅展开一个菜单。取消、原文定位高亮及插件集成需单独验收。

## 画板与评审问题

- [01 A · IDSP 独立问答首页](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-28) · [预览](01-IDSP.png)　首屏应先看到提问框还是手册入口？注意示例问题会切换产品范围。
- [02 B · Hermes 嵌入式首页](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-348) · [预览](02-Hermes.png)　左侧历史是否值得常驻？嵌入时复用宿主导航，避免两套侧栏。
- [03 产品与版本筛选](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-447) · [预览](03-Scope.png)　两个下拉状态并排展示用于比较。实际一次只展开一个，产品变更后重新选版本。
- [04 故障回答与原文核对](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-742) · [预览](04-Answer.png)　读完第一句能否直接找到支持它的原文？模型复核不等于厂商确认。
- [05 事件严重程度对照](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-897) · [预览](05-Compare.png)　两种事件的严重程度、处理顺序和选中来源是否足够清晰？
- [06 手册检索与原文预览](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-203) · [预览](06-Search.png)　能否在不离开结果列表的情况下核对页码和正文？
- [07 检索过程与模型复核](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-371) · [预览](07-Retrieval.png)　检索分数是相关性指标，不是回答置信度。检查这些信息是否应默认折叠。
- [08 本次记录与历史筛选](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-538) · [预览](08-History.png)　记录仅保存在本次页面会话。筛选和清空是否容易区分？
- [09 使用说明与隐私提醒](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-727) · [预览](09-Help.png)　隐私和引用提示是否足够简短？
- [10 查询中与取消](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1010) · [预览](10-Loading.png)　等待时是否清楚正在查什么？取消操作需要单独确认实现范围。
- [11 服务异常与重试](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1071) · [预览](11-Error.png)　重试需要保留原问题和版本。错误提示是否便于行动？
- [12 版本未命中](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1132) · [预览](12-Unmatched.png)　能否区分版本不匹配和服务异常？不跨版本自动找答案。
- [13 未通过复核与仅原文](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1211) · [预览](13-Rejected.png)　未得到答复时，能否从证据继续调查？是否需要更明显的风险提醒？
- [14 移动端提问、回答、原文抽屉](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1316) · [预览](14-Mobile.png)　从提问、阅读到原文抽屉，关闭时应回到原来的引用位置。
- [15 窄栏工作台与证据侧拉](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1451) · [预览](15-Compact.png)　在插件窄栏里查证时，能否快速返回问题？
