# 桌面网页与 Figma 逐页核对

[Figma 桌面并排评审 03](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-519) 左侧为已整理样式的可编辑副本，右侧为原尺寸实测截图。原始画板和评论保留在 02 页。

[01 技术问答首页](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-522) · [03 产品与版本](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-776) · [04 回答与引用](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-1010) · [05 事件对照](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-1087) · [06 手册搜索](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-1170) · [07 检索过程](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-1426) · [08 本次记录](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-1542) · [09 使用说明](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-1670) · [10 正在查询](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-1895) · [11 服务异常](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-2094) · [12 版本未命中](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-2123) · [13 复核未通过](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-2153) · [15 窄窗口](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=12-2220)

### 设计检查

使用 figma-lint 0.1.0（lazy-ants/figma-lint，b0f0920），通过 Figma 连接器提取评审页的图层和样式，转换为工具读取的 JSON 后在本机执行默认规则。检查范围仅含 03 评审页的图层，不读取 PNG 内部文字。

初检 27 项错误、2873 项警告。调整占位文字对比度、主按钮容器、自动布局、命名和样式后，复检 4 项错误、234 项警告。保留原始报告。四项错误均来自共享输入组件的“发送”，工具未识别同级背景矩形。逐项核对实色白字与 #163C84 蓝底，对比度 10.43∶1。警告涉及组件实例内 221 个默认图层名称和 13 个固定版式设计副本。未改动原组件。

[线上评审文件](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=2-2) · [浏览器验收方法](automation-testing.md)

本期核对 13 个桌面画板及状态。02 是插件概念稿，14 是手机专用稿，均不属于桌面改版。画板使用 Noto Sans SC，网页使用系统字体回退。文字换行随操作系统、内容和可用空间而变。

|画板|设计对应项与实际调整|
|---|---|
|[01 技术问答首页](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-28)|恢复手册插画的原始比例、卡片底影和分隔线，调整示例列宽。默认不限版本，未填写问题时禁用提交。 |
|[03 产品与版本](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-447)|增加搜索图标、选中行和勾选提示。版本菜单扩至 205 像素，实际操作时每次只展开一个菜单。 |
|[04 回答与引用](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-742)|突出模型给出的简短首句，增补设备版本核对提示。结论随模型原文变化。 |
|[05 事件对照](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=3-897)|加强警告、信息及选中条目的区别，压缩右栏列表给原文留出更多空间。 |
|[06 手册搜索](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-203)|搜索标题前置，保持结果序号完整，显示来源文件名。 |
|[07 检索过程](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-371)|阶段、条形图与数量对齐，调整标题层级、复核框和背景遮罩。 |
|[08 本次记录](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-538)|桌面抽屉从 448 加宽至 584 像素，放大标题、筛选框和列表行，底部操作分区。 |
|[09 使用说明](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-727)|弹窗从 512 加宽至 622 像素，分清步骤和隐私提示，恢复深色遮罩。 |
|[10 正在查询](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1010)|蓝色圆形加载提示和中性取消按钮。桌面模拟等待状态。 |
|[11 服务异常](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1071)|橙色三角警告和深色重试按钮，保留真实错误消息的显示位置。模拟服务异常。 |
|[12 版本未命中](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1132)|突出修改筛选入口，保留问题，切换时焦点回到选择框。 |
|[13 复核未通过](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1211)|居中提示和原文入口，隐藏未通过复核的回答。模拟复核拒绝。 |
|[15 窄窗口](https://www.figma.com/design/Ux1Hq58biyCXPSl9HOD1aP?node-id=4-1451)|调整资料抽屉标题和链接，自动滚动到当前条目。 |

## 核对依据

- 在 1440 × 920 的网页视口，首页输入卡左上角为 (188, 272)，宽 1064、高 209。插画左边界 966，宽 268。1280 × 720 时缩短标题区和示例行间距，仍可见四个示例。
- 1440、1280 宽时，回答与资料并排。1024、900 宽时资料转入抽屉，关闭后焦点应返回触发按钮。宽度依据结果容器判断，分界值为 1056 像素。
- 真实问答、版本隔离、事件对照、搜索、检索过程和历史操作由本机服务验证。10、11、13 通过独立模拟请求稳定触发，分别检查取消、重试及拒绝后原问题仍可编辑。模拟结果不计入模型准确率。
- 运行截图隐藏回答和厂商文档节选。比对时检查层级、间距、按钮及滚动范围，不依据遮罩判断正文内容。模型、产品、版本与来源均来自请求或服务响应，不用设计稿中的固定数值填充。
