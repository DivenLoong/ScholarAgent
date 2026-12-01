"""Exercise the running workbench and capture what the browser actually displays."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8766")
    parser.add_argument("--out", type=Path, default=Path("docs/demo-mock"))
    parser.add_argument("--mode-label", default="离线 Mock")
    parser.add_argument("--pdf", type=Path, default=Path("workspace/public/rag-2005.11401v4.pdf"))
    parser.add_argument("--channel", default="chrome")
    parser.add_argument("--strategy", default="自适应 Agent RAG")
    parser.add_argument("--question", default="What distinguishes RAG-Sequence from RAG-Token in the original RAG paper?")
    parser.add_argument("--batch", help="Capture the scored experiment after the demo run")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        context = browser.new_context(viewport={"width": 1440, "height": 1040},
                                      record_video_dir=str(args.out), record_video_size={"width": 1440, "height": 1040})
        page = context.new_page()
        page.set_default_timeout(30_000)
        page.goto(args.url, wait_until="networkidle")
        expect(page.get_by_text(args.mode_label, exact=True)).to_be_visible()
        page.get_by_text("文献库", exact=True).click()
        page.locator("input[type=file]").set_input_files(str(args.pdf))
        page.get_by_role("button", name="解析并建立索引").click()
        expect(page.get_by_text("已索引文献（1）")).to_be_visible(timeout=180_000)
        page.screenshot(path=str(args.out / "01-library.png"))
        page.get_by_text("研究", exact=True).click()
        if args.strategy != "自适应 Agent RAG":
            page.get_by_role("combobox", name="检索策略").click()
            page.get_by_text(args.strategy, exact=True).last.click()
        page.get_by_role("textbox", name="研究问题").fill(args.question)
        page.get_by_role("button", name="开始研究").click()
        expect(page.get_by_text("研究完成", exact=True)).to_be_visible(timeout=130_000)
        evidence = page.locator("details").filter(has_text="[E")
        expect(evidence.first).to_be_visible()
        evidence.first.locator("summary").click()
        expect(evidence.first.get_by_role("link")).to_be_visible()
        page.screenshot(path=str(args.out / "02-report.png"), full_page=True)
        page.get_by_role("tab", name="检索与证据").click()
        expect(page.get_by_text("候选原文", exact=True).first).to_be_visible()
        page.screenshot(path=str(args.out / "03-evidence.png"), full_page=True)
        page.get_by_role("tab", name="执行轨迹").click()
        expect(page.get_by_role("button", name="下载完整轨迹")).to_be_visible()
        page.screenshot(path=str(args.out / "04-trace.png"), full_page=True)
        with page.expect_download() as download:
            page.get_by_role("button", name="下载完整轨迹").click()
        download.value.save_as(str(args.out / "actual-run.jsonl"))
        if args.batch:
            page.get_by_text("实验对照", exact=True).click()
            batch = page.get_by_role("combobox", name="运行批次")
            expect(batch).to_be_visible()
            if args.batch not in batch.inner_text():
                batch.click()
                page.get_by_text(args.batch, exact=True).last.click()
            expect(page.get_by_role("heading", name="答案准确性与证据覆盖")).to_be_visible()
            page.screenshot(path=str(args.out / "05-evaluation.png"), full_page=True)
        video = page.video
        context.close()
        if video:
            print(f"Recorded browser session: {video.path()}")
        browser.close()
        print(f"PASS: upload, request, report, evidence, trace and download ({args.mode_label})")
