# 多版本离线资料检索

使用 Python 3.11+ 和带 FTS5 的 SQLite。脚本只读取可信的本地资料及清单，索引放在资料目录，不需要服务器、密钥或模型。仅在有相应使用权的场景使用数据。不要把第三方原文、索引和带有客户信息的问题推入代码仓库。

## 复现

在仓库根目录执行。路径可替换。首次建库需要资料目录写权限，已建库可直接查询。

```powershell
$root = 'D:/code/reference/OmniDocQA'
$tool = 'src/agent/scripts/search_support_reference.py'
python $tool $root --build
python $tool $root --product Prometheus --release 3.0.1 --query fallback_scrape_protocol
python $tool $root --product Prometheus --release 2.55.1 --query fallback_scrape_protocol
python $tool $root --product PowerStore --release 2.0.0.0 --query MDT-272231
python $tool $root --product "MSA 2070/2072" --query 6.3
```

## 数据格式与解释

manifest.json 是数组。每项记录 product、release（未知为空字符串）、file（相对路径）、url、sha256、text_sha256、pages。原件旁为原文件名加 .txt 的 UTF-8 文本。PDF 以单独一行 [Page 1] 等标记分隔，HTML 和 Markdown 各计一个检索单元。哈希为对应文件的 SHA-256 十六进制小写值。失败时数据库事务回滚，错误显示在终端。文件和摘要都要来自可信入口，摘要不验证来源。

结果是关键词候选。按产品和文档发行版本过滤，未指定版本会查该产品全部资料。输入原文关键词，多个词要求同一检索单元同时包含。带数字和点或短横的编号再检查原文。索引不做中文翻译、版本区间推断和修复建议。命中已解决章节不能直接判定设备受影响。长文档需回查小节和表行。

## 开源验证路线

首选 [Prometheus](https://github.com/prometheus/prometheus)，按 Git tag 获取 docs 目录的 Markdown、README、CHANGELOG，以及 LICENSE、NOTICE，保留提交号。公开问题只保存标题、编号和链接等元数据，作为提问线索。依据以对应版本配置参考、迁移说明、修复记录为准。对外服务前独立核对内容授权和署名义务。

- 对照 [2.55.1 配置](https://github.com/prometheus/prometheus/blob/v2.55.1/docs/configuration/configuration.md)、[3.0.1 配置](https://github.com/prometheus/prometheus/blob/v3.0.1/docs/configuration/configuration.md)和[迁移说明](https://prometheus.io/docs/prometheus/latest/migration/)。同一个采集目标在升级前后可能表现不同。
- [Issue 15830](https://github.com/prometheus/prometheus/issues/15830) 用于检查任务级配置与全局配置的区别。关闭状态不代表已修复，需检查具体版本证据。
- [PowerStore 官方目录](https://www.dell.com/support/kbdoc/en-us/000130110/powerstore-info-hub-product-documentation-videos) 用于核验版本覆盖。补丁系列、版本号、文档修订和问题作用范围分别记录。
- 后续接入见 [企业支持架构](PRODUCT_SUPPORT_ARCHITECTURE_v01.md)。本原型没有接入网页或生产问答。
