# ScholarAgent 评测协议

## 数据集

采用 QASPER v0.3 的官方开发、测试分割建立候选池。按 arXiv 论文 ID 去重，使用固定的 v1 PDF，以 SHA-256 记录实际文件。QASPER 原始证据转为至少连续 12 个单词可在实际 PDF 分块中复查的锚点。阅卷使用 QASPER 的人工答案作为参考。原始标注分歧、证据无法定位、问题长度超过工作台上限等情况在构建时排除。选择流程使用固定随机种子，与模型运行结果无关。跨论文题配对两个不同来源的已有问题，多证据题保留多个对齐锚点。不可答题使用 QASPER 注释一致标为不可答的样本。

目标为开发集 9 篇、20 题，测试集 27 篇、80 题。论文族不能跨分割。QASPER 已公开且可能出现在模型的既有训练数据中。这里的隔离指开发与测试互不共享文献和问题。跨论文配对检验从两个来源同时找证据的能力，对自然跨文献研究问题的代表性有限。

数据来源为 Dasigi 等人的 QASPER，许可 CC BY 4.0。PDF 从 arXiv 下载并保留本地快照，原文按各文献授权处理。评测程序不向生成模型提供题库参考答案或 gold 锚点。[论文与引文](https://aclanthology.org/2021.naacl-main.365/) · [数据集](https://huggingface.co/datasets/allenai/qasper)

## 对照与预算

| 方案 | 召回与控制 |
|---|---|
| Dense | 单轮 FAISS Dense |
| Hybrid | 单轮 Dense 与 BM25，RRF 融合 |
| Hybrid + Reranker | 单轮混合检索与 BGE 重排 |
| 固定多轮 | 共用重排和查询生成，预算允许时固定走完规定轮次 |
| 自适应 | 共用多轮组件，利用缺口更新查询并根据证据停止 |

五组共享切分、生成模型、报告模板、候选深度、最终证据上下文上限和 Token/时限预算。评测限定本地检索，以控制来源。实验前保存依赖锁、代码哈希、文献及题目哈希、配置文件、设备和运行顺序。Windows CPU 配置固定四个并发工作，所有方法依同一随机序列调度。时延为同机并发条件下的单运行耗时。云模型别名可能发生服务端更新，因此保留运行时间、供应商返回的模型名，模型逐字结果可能变化。

## 指标和阅卷

自动统计文献和证据 Recall@1/3/5/8，统计每轮前 K 候选的并集。单轮和多轮的统一最终证据窗口同时单报覆盖率，避免把额外轮次的候选池扩大当成证据被提交给模型。引用可解析率检查是否能回到本次运行的证据，引用正确性检查证据是否支持每条主张。

阅卷使用去掉方法名的 `blind-review.json`。每个答案要点同权，按可核查的正确要点占比打分。不可答题正确保留证据不足状态记 1，给出无依据结论记 0。引用正确性按支持对应结论的引用数量除以引用总数计算，无引用留空。争议记录在 `notes`。可选择用 DeepSeek 完成方法盲评，结果标为 `model-assisted`。它与生成模型同源，可能出现同源评分偏差。人工复核结果可独立填写并导入。

保留失败结果、运行时间中位数与 P95、轮次、模型计量和用量估算标记。逐题对齐计算自适应减对照的差值及百分位 bootstrap 区间。题目共享论文时，逐题区间仅供探索，正式推断应按论文族进行聚类重采样。

## 复现

下列命令在根目录运行。数据来源压缩包放在 `workspace/public`，压缩包版本为 `qasper-train-dev-v0.3.tgz` 和 `qasper-test-and-evaluator-v0.3.tgz`。

```powershell
New-Item -ItemType Directory -Force workspace/public | Out-Null
curl.exe --fail --location https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz --output workspace/public/qasper-train-dev-v0.3.tgz
curl.exe --fail --location https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz --output workspace/public/qasper-test-and-evaluator-v0.3.tgz
```

```text
python scripts/prepare_qasper.py --split dev
python scripts/prepare_qasper.py --split test --out workspace/benchmark-release
python -m scholaragent.evaluate run --snapshot workspace/benchmark/dev/snapshot.json --config evaluation/cpu.json --limit 2 --out workspace/evaluations/dev-smoke
python -m scholaragent.evaluate freeze --snapshot workspace/benchmark-release/test/snapshot.json --dev-snapshot workspace/benchmark/dev/snapshot.json --config evaluation/cpu.json --out evaluation/frozen-copy.json
python -m scholaragent.evaluate run --snapshot workspace/benchmark-release/test/snapshot.json --dev-snapshot workspace/benchmark/dev/snapshot.json --config evaluation/cpu.json --freeze evaluation/frozen-copy.json --approved-test-calls --out workspace/evaluations/test-001
python -m scholaragent.evaluate score --out workspace/evaluations/test-001 --review workspace/evaluations/test-001/reviewed.json
```

正式命令需要真实模型模式和明确获批的调用范围。输出目录使用新路径。中断后以原配置和 `--resume` 恢复，已完成的运行不会重发，开始后中断的请求保留可能用量。开发集 Mock 输出用于核验指标流水线、字段和日志结构。此次 400 次正式运行与可选模型盲评共用 6 美元上限，Token 用量与保守估算保存在报告中。
