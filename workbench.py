from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import streamlit as st

API = os.environ.get("SCHOLAR_SERVICE_URL", "http://127.0.0.1:8000")
STRATEGIES = {
    "自适应 Agent RAG": "adaptive", "固定多轮 RAG": "fixed",
    "Hybrid + Reranker": "rerank", "Hybrid RAG": "hybrid", "Dense RAG": "dense",
}
MODES = {"real": "真实运行", "mock": "离线 Mock", "local-smoke": "真实检索 · Mock 生成"}
EVENTS = {"started": "运行开始", "plan": "拆解问题", "llm": "模型响应", "tool_started": "调用工具",
          "retrieval": "检索完成", "coverage": "检查证据覆盖", "result": "运行结束", "error": "异常"}


def response_error(error: httpx.HTTPError) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        return f"服务返回 HTTP {error.response.status_code}。请检查输入与服务配置。"
    return "无法连接本地服务，请检查 FastAPI 是否已启动。"


def trace_lines(events: list[dict]) -> list[str]:
    lines = []
    for event in events:
        name = EVENTS.get(event["event"], event["event"])
        action = event.get("action") or {}
        detail = action.get("query") or action.get("doc_id") or event.get("stage") or event.get("reason", "")
        lines.append(f"{event.get('elapsed_ms', 0) / 1000:7.2f} s  {name}  {detail}")
    return lines


def show_evidence(key: str, evidence: dict) -> None:
    with st.expander(f"[{key}] {evidence['title']} · 第 {evidence['page']} 页"):
        st.text(evidence["text"])
        if evidence.get("source"):
            if evidence["source"].startswith("https://arxiv.org/"):
                st.link_button("打开 arXiv PDF", f"{evidence['source']}#page={evidence['page']}")
        else:
            st.link_button("下载原始 PDF", f"{API}/documents/{evidence['doc_id']}/pdf")


def show_report(result: dict) -> None:
    st.subheader("研究报告")
    report = result["report"]
    evidence = result["evidence"]
    if report["claims"]:
        for claim in report["claims"]:
            citations = " ".join(f"[{key}]" for key in claim["evidence_ids"])
            st.text(f"{claim['text']}  {citations}")
    else:
        st.warning("本次运行未得到可报告的结论。")
    if report["limitations"]:
        st.markdown("**证据缺口与局限**")
        for limitation in report["limitations"]:
            st.text(limitation)
    cited = list(dict.fromkeys(key for claim in report["claims"] for key in claim["evidence_ids"]))
    for key in cited:
        show_evidence(key, evidence[key])
    st.caption(
        f"{result['rounds']} 轮检索 · {result['elapsed_ms'] / 1000:.2f} 秒 · "
        f"{result['prompt_tokens'] + result['output_tokens']:,} Token"
        + ("（预算估算，非供应商计量）" if result["estimated_calls"] else "")
        + f" · 终止原因 {result['reason']}"
    )


def show_candidates(events: list[dict], mock: bool = False) -> None:
    retrievals = [event for event in events if event["event"] == "retrieval"]
    if not retrievals:
        st.info("运行后可查看每轮检索候选。")
        return
    for event in retrievals:
        with st.expander(f"第 {event['round']} 轮 · {event['action']['tool']}", expanded=True):
            candidates = event["candidates"]
            if candidates:
                dense_name = "Dense（Mock）" if mock else "Dense"
                ranker_name = "重排（Mock）" if mock else "BGE"
                rows = [{"排名": item.get("rank"), "文献": item["evidence"]["title"],
                         "页码": item["evidence"]["page"], dense_name: item.get("dense_score"),
                         "BM25": item.get("bm25_score"), "RRF": item.get("rrf_score"),
                         ranker_name: item.get("reranker_score"), "入选": item.get("selected")}
                        for item in candidates]
                st.dataframe(rows, hide_index=True, width="stretch", height=320)
                options = range(len(candidates))
                idx = st.selectbox("候选原文", options, key=f"candidate_{event['round']}",
                                   format_func=lambda i: f"{i+1}. {rows[i]['文献']} · 第 {rows[i]['页码']} 页")
                st.text(candidates[idx]["evidence"]["text"])
            elif event["papers"]:
                st.dataframe(event["papers"], hide_index=True, width="stretch")
            else:
                st.info("这一轮没有返回候选。")


def workbench(status: dict) -> None:
    left, right = st.columns([2, 1], gap="large")
    with right:
        st.subheader("运行配置")
        strategy = st.selectbox("检索策略", list(STRATEGIES))
        limit = st.number_input("最大检索轮数", min_value=1, max_value=6, value=3)
        online = st.toggle("允许搜索 arXiv", disabled=status.get("mode") == "mock")
        with st.expander("模型与预算"):
            st.text(status.get("model", "未连接"))
            st.caption(f"设备 {status.get('device', '未连接')} · 生成端点由服务端环境变量配置")
            tokens = st.number_input("Token 上限", min_value=500, max_value=64000, value=12000, step=500)
            seconds = st.number_input("超时（秒）", min_value=1, max_value=300, value=120)
    with left:
        with st.form("research"):
            question = st.text_area("研究问题", max_chars=320, height=112,
                                    placeholder="例如：原始 RAG 论文的两种生成方式在检索依赖上有何区别？")
            submit = st.form_submit_button("开始研究", type="primary", disabled=not status)
        if submit and len(question.strip()) < 3:
            st.warning("请输入至少 3 个字符的研究问题。")
        elif submit:
            st.session_state.events = []
            payload = {"question": question.strip(), "strategy": STRATEGIES[strategy], "max_rounds": limit,
                       "online": online, "token_limit": tokens, "time_limit": float(seconds)}
            try:
                with st.status("研究执行中", expanded=True) as progress:
                    output = st.empty()
                    with httpx.stream("POST", f"{API}/runs", json=payload, timeout=seconds + 10) as res:
                        res.raise_for_status()
                        for line in res.iter_lines():
                            if line:
                                st.session_state.events.append(json.loads(line))
                                output.code("\n".join(trace_lines(st.session_state.events)[-8:]),
                                            language=None, wrap_lines=True)
                    complete = any(e["event"] == "result" for e in st.session_state.events)
                    progress.update(label="研究完成" if complete else "运行提前结束",
                                    state="complete" if complete else "error", expanded=False)
            except httpx.HTTPError as error:
                st.error(response_error(error))

    events = st.session_state.get("events", [])
    report_tab, candidates_tab, trace_tab = st.tabs(["研究报告", "检索与证据", "执行轨迹"])
    with report_tab:
        result = next((event for event in reversed(events) if event["event"] == "result"), None)
        if result:
            show_report(result)
        else:
            st.info("提交研究问题后，带来源的报告会显示在这里。")
    with candidates_tab:
        show_candidates(events, mock=status.get("mode") == "mock")
    with trace_tab:
        if events:
            st.code("\n".join(trace_lines(events)), language=None, wrap_lines=True)
            st.download_button("下载完整轨迹", "\n".join(json.dumps(e, ensure_ascii=False) for e in events),
                               file_name="scholaragent-run.jsonl", mime="application/x-ndjson")
        else:
            st.info("运行后可查看节点耗时、工具调用与异常。")


def library() -> None:
    st.header("文献库")
    with st.form("upload"):
        pdf = st.file_uploader("上传 PDF（最大 25 MiB）", type="pdf")
        upload = st.form_submit_button("解析并建立索引")
    try:
        if upload and pdf is None:
            st.warning("请先选择 PDF 文件。")
        elif upload:
            with st.spinner("正在解析和更新索引"):
                res = httpx.post(f"{API}/documents", files={
                    "file": (pdf.name, pdf.getvalue(), "application/pdf")}, timeout=300)
            if res.status_code == 422:
                st.error(res.json().get("detail", "PDF 无法索引"))
            else:
                res.raise_for_status()
                data = res.json()
                st.success(f"已索引 {data['chunks']} 个片段" if data["inserted"] else "此文献已存在。")
        res = httpx.get(f"{API}/documents", timeout=5)
        res.raise_for_status()
        docs = res.json()
        st.subheader(f"已索引文献（{len(docs)}）")
        if docs:
            st.dataframe([{"文献": d["title"], "SHA-256": d["id"]} for d in docs],
                         hide_index=True, width="stretch")
        else:
            st.info("上传一篇带文本层的 PDF 开始建立知识库。")
    except httpx.HTTPError as error:
        st.error(response_error(error))


def experiments() -> None:
    st.header("实验对照")
    folders = [p for p in Path("workspace/evaluations").glob("*/summary.json")]
    if not folders:
        st.info("完成真实评测后，汇总结果会出现在这里。")
        return
    report = st.selectbox("运行批次", sorted(folders), format_func=lambda path: path.parent.name)
    result = json.loads(report.read_text(encoding="utf-8"))
    st.caption(f"{MODES.get(result['provenance']['mode'], result['provenance']['mode'])} · "
               f"{result['provenance']['model']}")
    if result["provenance"]["mode"] != "real":
        st.info("此批次用于验证评测流程。")
    elif result.get("review_source") == "model-assisted":
        st.caption("语义指标来自方法盲评，阅卷模型与生成模型同源。")
    if "planned" in result:
        st.caption(f"已记录 {result['completed']} / {result['planned']} 次流程")
    method_names = {value: name for name, value in STRATEGIES.items()}
    rows = [{**row, "strategy": method_names.get(row["strategy"], row["strategy"])}
            for row in result["strategies"]]
    percent_columns = ("evidence_recall_at_8", "context_evidence_coverage", "answer_accuracy",
                       "citation_correctness")
    columns = {
        "strategy": "方案", "n": "记录数", "evidence_recall_at_8": "证据 Recall@8",
        "context_evidence_coverage": "上下文覆盖", "answer_accuracy": "答案准确性",
        "citation_correctness": "引用正确性", "rounds": "平均轮次", "tokens": "平均 Token",
        "p50_ms": "P50 毫秒", "p95_ms": "P95 毫秒",
    }
    table = [{label: (f"{row[key]:.1%}" if key in percent_columns and row.get(key) is not None
                     else row.get(key)) for key, label in columns.items()} for row in rows]
    st.dataframe(table, hide_index=True, width="stretch")
    if any(row.get("answer_accuracy") is not None for row in rows):
        st.subheader("答案准确性与证据覆盖")
        st.bar_chart(rows, x="strategy", y=["answer_accuracy", "context_evidence_coverage"], stack=False)
    if rows and all(row.get("p95_ms") is not None for row in rows):
        st.subheader("运行时延（毫秒）")
        st.bar_chart(rows, x="strategy", y=["p50_ms", "p95_ms"], stack=False)
    st.download_button("下载指标 JSON", report.read_bytes(), file_name="summary.json", mime="application/json")


st.set_page_config(page_title="ScholarAgent", layout="wide")
st.title("ScholarAgent")
try:
    response = httpx.get(f"{API}/health", timeout=3)
    response.raise_for_status()
    status = response.json()
    st.caption(MODES[status["mode"]])
except httpx.HTTPError as error:
    status = {}
    st.warning(response_error(error))

page = st.segmented_control("工作区", ["研究", "文献库", "实验对照"], default="研究",
                            label_visibility="collapsed")
if page == "文献库":
    library()
elif page == "实验对照":
    experiments()
else:
    workbench(status)
