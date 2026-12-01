# ScholarAgent 正式评测

运行模式为 real，生成模型为 `deepseek-flash`，设备为 `cpu`，并发工作数为 4。共记录 400/400 次流程，其中 4 次是暂停时保留的中断记录。

答案与引用语义评分来源为 **model-assisted**。模型辅助阅卷盲去方法名，使用与生成相同的供应商模型。

| 方案 | 运行数 | 证据 Recall@8 | 上下文覆盖 | 答案准确性 | 引用正确性 | 平均轮次 | 平均 Token | P50 秒 | P95 秒 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense RAG | 80 | 31.6% | 17.8% | 31.9% | 96.2% | 1.00 | 1243 | 6.89 | 19.22 |
| Hybrid RAG | 80 | 32.4% | 17.7% | 36.9% | 97.8% | 1.00 | 1150 | 8.20 | 16.27 |
| Hybrid + Reranker | 80 | 33.8% | 14.7% | 43.1% | 96.6% | 0.99 | 1128 | 11.66 | 22.03 |
| 固定多轮 | 80 | 46.2% | 13.8% | 42.9% | 99.0% | 2.95 | 2422 | 34.88 | 64.78 |
| 自适应 Agent | 80 | 38.8% | 13.3% | 42.2% | 99.3% | 2.40 | 4206 | 31.65 | 59.73 |

答案与引用语义评分分别覆盖 395 和 346 次运行。没有引用的报告不计入引用正确性分母。

| 方案 | 答案评分数 | 引用评分数 | 超时数 | 暂停中断数 |
|---|---:|---:|---:|---:|
| Dense RAG | 79 | 68 | 0 | 0 |
| Hybrid RAG | 79 | 67 | 0 | 0 |
| Hybrid + Reranker | 79 | 68 | 0 | 1 |
| 固定多轮 | 79 | 73 | 2 | 1 |
| 自适应 Agent | 79 | 70 | 2 | 2 |

## 自适应策略的配对差值

| 对照 | 答案准确性 | 上下文覆盖 | 证据 Recall@8 | 轮次 |
|---|---:|---:|---:|---:|
| Dense RAG | +10.30 百分点（95% 区间 -1.46 至 +21.69），n=79 | -4.56 百分点（95% 区间 -15.62 至 +7.29），n=64 | +7.13 百分点（95% 区间 -6.34 至 +19.77），n=64 | +1.40 轮（95% 区间 +1.21 至 +1.57），n=80 |
| Hybrid RAG | +5.25 百分点（95% 区间 -6.46 至 +16.65），n=79 | -4.44 百分点（95% 区间 -15.77 至 +7.13），n=64 | +6.34 百分点（95% 区间 -6.00 至 +18.87），n=64 | +1.40 轮（95% 区间 +1.20 至 +1.57），n=80 |
| Hybrid + Reranker | -0.99 百分点（95% 区间 -11.01 至 +9.09），n=79 | -1.43 百分点（95% 区间 -10.68 至 +7.81），n=64 | +4.92 百分点（95% 区间 -7.68 至 +17.24），n=64 | +1.41 轮（95% 区间 +1.23 至 +1.59），n=80 |
| 固定多轮 | -0.76 百分点（95% 区间 -10.04 至 +8.10），n=79 | -0.53 百分点（95% 区间 -10.69 至 +9.89），n=64 | -7.42 百分点（95% 区间 -16.41 至 +0.52），n=64 | -0.55 轮（95% 区间 -0.74 至 -0.36），n=80 |

配对单位是题目。同一论文可能对应多题，区间用于描述本批次波动。语义评分与生成共享模型供应商，抽样人工核验有助于判断同源评分偏差。

敏感性检查仅排除暂停中断时，自适应相对固定多轮的答案准确性差值为 -2.11 百分点（95% 区间 -11.01 至 +6.67），配对题数 76。

## 题型与失败归因

不可答题含有结构化主张时触发 `answered_unanswerable` 规则预警。语义评分另行判断报告是否说明证据不足，以及是否实际断言了未获支持的答案。

| 题型 | 方案 | 答案准确性 | 证据 Recall@8 | 失败归因（次数） |
|---|---|---:|---:|---|
| fact | Dense RAG | 35.8% | 39.5% | retrieval_miss 23、context_selection 6、runtime_or_generation 2、citation_grounding_error 1、semantic_answer_error 1 |
| fact | Hybrid RAG | 37.6% | 34.2% | retrieval_miss 24、context_selection 5、runtime_or_generation 2、semantic_answer_error 1 |
| fact | Hybrid + Reranker | 42.8% | 44.7% | retrieval_miss 21、context_selection 10、runtime_or_generation 1 |
| fact | 固定多轮 | 36.7% | 52.6% | retrieval_miss 17、context_selection 14、semantic_answer_error 2、runtime_or_generation 1 |
| fact | 自适应 Agent | 42.7% | 42.1% | retrieval_miss 20、context_selection 11、runtime_or_generation 2 |
| comparison | Dense RAG | 20.3% | 13.5% | retrieval_miss 9、runtime_or_generation 4、semantic_answer_error 2、context_selection 1 |
| comparison | Hybrid RAG | 26.6% | 26.0% | runtime_or_generation 6、retrieval_miss 4、semantic_answer_error 3、context_selection 2 |
| comparison | Hybrid + Reranker | 26.6% | 18.8% | retrieval_miss 8、context_selection 3、runtime_or_generation 3、semantic_answer_error 2 |
| comparison | 固定多轮 | 37.5% | 33.8% | context_selection 8、retrieval_miss 4、semantic_answer_error 2、runtime_or_generation 1 |
| comparison | 自适应 Agent | 34.4% | 32.2% | context_selection 7、semantic_answer_error 3、retrieval_miss 3、runtime_or_generation 2 |
| synthesis | Dense RAG | 16.7% | 30.8% | retrieval_miss 4、semantic_answer_error 2、context_selection 2、runtime_or_generation 1 |
| synthesis | Hybrid RAG | 20.0% | 35.8% | retrieval_miss 3、runtime_or_generation 2、context_selection 2、semantic_answer_error 1 |
| synthesis | Hybrid + Reranker | 10.0% | 16.5% | retrieval_miss 5、runtime_or_generation 2、context_selection 1、semantic_answer_error 1 |
| synthesis | 固定多轮 | 13.3% | 41.5% | context_selection 6、retrieval_miss 4 |
| synthesis | 自适应 Agent | 10.0% | 36.5% | retrieval_miss 4、context_selection 3、runtime_or_generation 1、semantic_answer_error 1 |
| unanswerable | Dense RAG | 43.8% | — | answered_unanswerable 14、runtime_or_generation 1 |
| unanswerable | Hybrid RAG | 56.2% | — | answered_unanswerable 15 |
| unanswerable | Hybrid + Reranker | 81.2% | — | answered_unanswerable 14 |
| unanswerable | 固定多轮 | 81.2% | — | answered_unanswerable 14、runtime_or_generation 1 |
| unanswerable | 自适应 Agent | 68.8% | — | answered_unanswerable 12、runtime_or_generation 3 |

## 可复查的失败示例

- `b012df09fa2a3d6b` · retrieval_miss · 证据 Recall@8 0.0%，最终上下文覆盖 0.0%。 原始轨迹（本地轨迹）
- `c5221bb28e58a4f1` · context_selection · 证据 Recall@8 100.0%，最终上下文覆盖 0.0%。 原始轨迹（本地轨迹）
- `f1e70b63c45ab0fc` · answered_unanswerable · 证据 Recall@8 —，最终上下文覆盖 —。 原始轨迹（本地轨迹）
- `paired-16edc21a6abc89ee-2974237446d04da3` · semantic_answer_error · 证据 Recall@8 33.3%，最终上下文覆盖 33.3%。 原始轨迹（本地轨迹）
- `d5d4504f41986227` · runtime_or_generation · 证据 Recall@8 —，最终上下文覆盖 —。 原始轨迹（本地轨迹）

## 用量与复现

生成记录 700,845 输入 Token、99,076 输出 Token，失败请求另保留 204,294 Token 预算。按峰时无缓存估算生成费上界约 0.5743 美元。
合并评分请求的保守预留后共约 1.0464 美元，批准上限为 6 美元。

生成接口在轨迹中记录的模型标识为 deepseek-flash。

原始运行以 `trace-*.json` 保存，逐题统计在 `rows*.json`，模型辅助评分原始记录在 `model-review/`。
