# 阶段验证记录

## 2026-11-30

| 项目 | 证据 |
|---|---|
| Windows Python 3.11 离线单测 | [12 项通过](pytest-acceptance-win-final.log)。覆盖索引重启恢复、排序分数、证据缺口、终止、预算、重试、无效引用、工具白名单、API 轨迹和评测指标 |
| WSL2 Ubuntu 22.04 离线单测 | [环境确认](wsl-final-bootstrap.log) · [12 项通过](pytest-acceptance-wsl-final.log)。项目运行时为 Python 3.11.16 |
| 浏览器离线流程 | [Playwright 日志](browser-offline-verified.log)。真实打开工作台并上传公开 RAG 论文，运行离线 Mock，查看报告、候选、引用，下载实际轨迹 |
| 浏览器真实生成流程 | [Playwright 日志](browser-real.log) · [报告截图](demo-real/02-report.png) · [检索截图](demo-real/03-evidence.png) · 真实轨迹（本地保存） · [实际录屏](demo-real/page@d4d7c264aab0b1da378e84a77f935161.webm)。Windows CPU 的 Dense E5 与 DeepSeek 一轮工作流耗时 3.906 秒，计量 1,276 输入、371 输出 Token |
| 浏览器自适应真实演示 | [Playwright 日志](browser-adaptive.log) · [报告截图](demo-adaptive/02-report.png) · [检索截图](demo-adaptive/03-evidence.png) · [实验图表](demo-adaptive/06-score-charts.png) · 真实轨迹（本地保存） · [实际录屏](demo-adaptive/page@e9f508c37e998aa199b8359675026067.webm)。3 轮检索耗时 34.00 秒，计量 5,980 输入、741 输出 Token。系统补查 SciFact 消融实验的问题后，在报告里保留了证据不足的说明 |
| DeepSeek 生成接口 | [实际响应记录](deepseek-provider-smoke.json)。使用真实 API 和公开论文第一页文本单独验证结构化报告，供应商计量 424 输入、207 输出 Token |
| arXiv 搜索与 PDF 阅读 | [工具实测日志](arxiv-smoke.log)。通过 arXiv HTTP API 找到版本化论文 ID，再下载和读取 PDF 原文 |
| 五组开发集 Mock 流水线 | [命令输出](eval-offline-final.log)。2 题 × 5 组，覆盖运行排序、汇总和逐题日志生成 |
| 评测快照 | [数据审计](dataset-audit.json)。9 篇开发文献与 27 篇测试文献互不重叠，分别含 20、80 题。页码证据锚点和 PDF 哈希全部通过校验 |
| BGE 权重与真实开发试跑 | [权重 SHA-256 校验](bge-ranges.log) · [五组试跑汇总](../workspace/evaluations/real-development-pilot/summary.json)。5 次运行消耗 10,806 输入、1,267 输出 Token |
| 真实正式评测 | [冻结文件](../evaluation/frozen.json) · [初次日志](formal-run.log) · [续跑日志](formal-resume.log) · [正式报告](formal-results.md)。评测使用固定的 Windows CPU 配置，留存全部 400 条轨迹和打分覆盖率 |

网页测试发现填写文本后按钮未生效。将输入和提交放入同一个 Streamlit form，再次执行浏览器上传、提交和下载流程通过。

跨平台复验发现 Windows 的默认 pytest 发现路径扫描了 WSL 留下的临时目录链接。将测试发现限制在 `tests/`，原始评测冻结输入保持一致。Windows 与 WSL 各重跑通过 12 项。

五组 Mock 指标只用于测试运行和指标管线。真实开发试跑用于验证成本与控制流，一道开发题不足以判断方法优劣。该题的固定多轮和自适应均在候选池找到一半 gold 锚点。固定多轮的最终上下文未保留这些锚点，自适应仍未通过覆盖检查并走满三轮。轨迹显示拆题把一个数据量问题展开成多个相近要求，后续可在新开发样本比较去重后的拆题策略。
