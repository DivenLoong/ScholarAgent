"""Render a human-readable report from an actual completed evaluation directory."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scholaragent.evaluate import aggregate, paired_differences
from scholaragent.judge import PEAK_INPUT, PEAK_OUTPUT

METHODS = {"dense": "Dense RAG", "hybrid": "Hybrid RAG", "rerank": "Hybrid + Reranker",
           "fixed": "固定多轮", "adaptive": "自适应 Agent"}


def numeral(value: float | None, suffix: str = "", digits: int = 2) -> str:
    return f"{value:.{digits}f}{suffix}" if value is not None else "—"


def percent(value: float | None) -> str:
    return numeral(100 * value if value is not None else None, "%", 1)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def show_delta(item: dict, factor: float, unit: str) -> str:
    value = item["adaptive_minus_baseline"]
    interval = item["bootstrap_95pct"]
    if value is None:
        return "—"
    result = f"{factor * value:+.2f} {unit}"
    if interval:
        result += f"（95% 区间 {factor * interval[0]:+.2f} 至 {factor * interval[1]:+.2f}）"
    return result


def render(run: Path, destination: Path) -> str:
    summary = load(run / "summary.json")
    source = summary["provenance"]
    if source["mode"] != "real" or summary["completed"] != summary["planned"]:
        raise ValueError("Formal report requires the full real experiment")
    rows = load(run / ("rows-reviewed.json" if summary.get("review_source") else "rows.json"))
    plan = {(item["id"], item["strategy"]): index
            for index, item in enumerate(load(run / "order.json"), 1)}
    trace_paths = {}
    interrupted = set()
    provider_models = set()
    for path in sorted(run.glob("trace-*.json")):
        trace = load(path)
        key = (trace["question_id"], trace["strategy"])
        if key in trace_paths or trace["sequence"] != plan.get(key):
            raise ValueError(f"Trace does not match its planned item: {path.name}")
        trace_paths[key] = path
        provider_models.update(event["provider_model"] for event in trace["events"]
                               if event.get("provider_model"))
        if any(event.get("kind") == "interrupted_possible_billing" for event in trace["events"]):
            interrupted.add(key)
    if (len(trace_paths) != summary["planned"] or len(rows) != len(plan)
            or trace_paths.keys() != plan.keys()
            or {(row["id"], row["strategy"]) for row in rows} != plan.keys()):
        raise ValueError("Formal summary differs from durable trace count")
    paired = {(item["baseline"], item["metric"]): item for item in summary["paired_differences"]}
    content = [
        "# ScholarAgent 正式评测", "",
        f"运行模式为 {source['mode']}，生成模型为 `{source['model']}`，"
        f"设备为 `{source['device']}`，并发工作数为 {source['jobs']}。"
        f"共记录 {summary['completed']}/{summary['planned']} 次流程，其中 {len(interrupted)} 次是暂停时保留的中断记录。", "",
        f"答案与引用语义评分来源为 **{summary.get('review_source', '待评分')}**。"
        "模型辅助阅卷盲去方法名，使用与生成相同的供应商模型。", "",
        "| 方案 | 运行数 | 证据 Recall@8 | 上下文覆盖 | 答案准确性 | 引用正确性 | 平均轮次 | 平均 Token | P50 秒 | P95 秒 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["strategies"]:
        values = [METHODS[row["strategy"]], str(row["n"]), percent(row.get("evidence_recall_at_8")),
                  percent(row.get("context_evidence_coverage")), percent(row.get("answer_accuracy")),
                  percent(row.get("citation_correctness")), numeral(row.get("rounds")),
                  numeral(row.get("tokens"), digits=0),
                  numeral(row["p50_ms"] / 1_000 if "p50_ms" in row else None),
                  numeral(row["p95_ms"] / 1_000 if "p95_ms" in row else None)]
        content.append("| " + " | ".join(values) + " |")
    coverage = summary.get("review_coverage", {})
    content.extend(["", f"答案与引用语义评分分别覆盖 {coverage.get('answer_accuracy', 0)} 和 "
                    f"{coverage.get('citation_correctness', 0)} 次运行。没有引用的报告不计入引用正确性分母。", "",
                    "| 方案 | 答案评分数 | 引用评分数 | 超时数 | 暂停中断数 |",
                    "|---|---:|---:|---:|---:|"])
    for method, name in METHODS.items():
        selected = [row for row in rows if row["strategy"] == method]
        answer_n = sum(row.get("answer_accuracy") is not None for row in selected)
        citation_n = sum(row.get("citation_correctness") is not None for row in selected)
        timeouts = sum(row["termination"] == "timeout" for row in selected)
        pauses = sum((row["id"], method) in interrupted for row in selected)
        content.append(f"| {name} | {answer_n} | {citation_n} | {timeouts} | {pauses} |")
    content.extend(["",
                    "## 自适应策略的配对差值", "",
                    "| 对照 | 答案准确性 | 上下文覆盖 | 证据 Recall@8 | 轮次 |",
                    "|---|---:|---:|---:|---:|"])
    paired_metrics = (("answer_accuracy", 100, "百分点"), ("context_evidence_coverage", 100, "百分点"),
                      ("evidence_recall_at_8", 100, "百分点"), ("rounds", 1, "轮"))
    for method in ("dense", "hybrid", "rerank", "fixed"):
        values = [METHODS[method]]
        for metric, factor, unit in paired_metrics:
            item = paired[(method, metric)]
            values.append(f"{show_delta(item, factor, unit)}，n={item['n']}")
        content.append("| " + " | ".join(values) + " |")
    content.extend(["", "配对单位是题目。同一论文可能对应多题，区间用于描述本批次波动。"
                    "语义评分与生成共享模型供应商，抽样人工核验有助于判断同源评分偏差。"])
    if interrupted:
        sensitivity = paired_differences(
            [row for row in rows if (row["id"], row["strategy"]) not in interrupted]
        )
        delta = next(item for item in sensitivity
                     if item["baseline"] == "fixed" and item["metric"] == "answer_accuracy")
        content.extend(["", f"敏感性检查仅排除暂停中断时，自适应相对固定多轮的答案准确性差值为 "
                        f"{show_delta(delta, 100, '百分点')}，配对题数 {delta['n']}。"])
    content.extend(["", "## 题型与失败归因", "",
                    "不可答题含有结构化主张时触发 `answered_unanswerable` 规则预警。"
                    "语义评分另行判断报告是否说明证据不足，以及是否实际断言了未获支持的答案。", "",
                    "| 题型 | 方案 | 答案准确性 | 证据 Recall@8 | 失败归因（次数） |",
                    "|---|---|---:|---:|---|"])
    for kind in ("fact", "comparison", "synthesis", "unanswerable"):
        selected = [row for row in rows if row["kind"] == kind]
        for item in aggregate(selected):
            counts = Counter(row["failure"] for row in selected if row["strategy"] == item["strategy"] and row["failure"])
            entries = "、".join(f"{name} {count}" for name, count in counts.most_common()) or "—"
            content.append(f"| {kind} | {METHODS[item['strategy']]} | {percent(item.get('answer_accuracy'))} | "
                           f"{percent(item.get('evidence_recall_at_8'))} | {entries} |")
    usage = summary["usage"]
    cost = usage["prompt_tokens"] * PEAK_INPUT + (usage["output_tokens"] + usage["failed_call_reservations"]) * PEAK_OUTPUT
    content.extend(["", "## 可复查的失败示例", ""])
    for cause in ("retrieval_miss", "context_selection", "no_supported_claims", "answered_unanswerable",
                  "semantic_answer_error", "citation_grounding_error", "runtime_or_generation"):
        case = next((row for row in rows if row["strategy"] == "adaptive" and row["failure"] == cause), None)
        if case:
            path = trace_paths[(case["id"], case["strategy"])]
            relative = Path(os.path.relpath(path, destination.parent)).as_posix()
            content.append(f"- `{case['id']}` · {cause} · 证据 Recall@8 {percent(case['evidence_recall_at_8'])}，"
                           f"最终上下文覆盖 {percent(case['context_evidence_coverage'])}。 [原始轨迹]({relative})")
    judge_usage_path = run / "model-review" / "usage.json"
    judge_usage = load(judge_usage_path) if judge_usage_path.is_file() else None
    content.extend(["", "## 用量与复现", "",
                    f"生成记录 {usage['prompt_tokens']:,} 输入 Token、{usage['output_tokens']:,} 输出 Token，"
                    f"失败请求另保留 {usage['failed_call_reservations']:,} Token 预算。"
                    f"按峰时无缓存估算生成费上界约 {cost:.4f} 美元。"])
    if judge_usage:
        combined = judge_usage["generation_upper_usd"] + judge_usage["judge_reservations_usd"]
        content.append(f"合并评分请求的保守预留后共约 {combined:.4f} 美元，批准上限为 {judge_usage['cap_usd']:g} 美元。")
    content.extend(["",
                    f"生成接口在轨迹中记录的模型标识为 {', '.join(sorted(provider_models)) or '未返回'}。", "",
                    "原始运行以 `trace-*.json` 保存，逐题统计在 `rows*.json`，"
                    "模型辅助评分原始记录在 `model-review/`。",
                    ""])
    return "\n".join(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("docs/formal-results.md"))
    args = parser.parse_args()
    args.out.write_text(render(args.run, args.out), encoding="utf-8")
