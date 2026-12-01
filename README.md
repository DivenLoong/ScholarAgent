# ScholarAgent

ScholarAgent 是面向公开科研文献的研究工作台。它把问题拆成可核查的证据需求，在有限预算内选择检索或阅读工具，再基于定位到页码和原文片段的证据生成报告。

## 架构

```mermaid
flowchart LR
    UI[Streamlit 工作台] --> API[FastAPI]
    API -->|导入 PDF| PDF[PyMuPDF 分页切分]
    PDF --> DB[(SQLite 文献与 FAISS 快照)]
    API -->|运行请求| PLAN[LangGraph 拆题]
    PLAN --> ACT[选择查询与工具]
    ACT --> RET[本地检索或 arXiv 搜索和读取]
    DB --> RET
    RET --> CHECK[更新证据与检查覆盖]
    CHECK -->|存在缺口且预算允许| ACT
    CHECK -->|覆盖充分或达到停止条件| REPORT[生成并校验引用]
    REPORT --> API
    RET --> TRACE[(JSONL 运行轨迹)]
    REPORT --> TRACE
    API -->|流式事件| UI
    EVAL[冻结快照与五组评测] --> PLAN
```

本地检索依次运行归一化 E5 向量的 FAISS 内积检索、BM25、RRF 和 BGE Cross-Encoder。Dense、BM25、RRF、重排分数与候选一并保存。RRF 使用两路名次之和 `Σ 1/(60 + rank)`，只对融合靠前的候选运行重排。原始 PDF、分块和 FAISS 二进制快照在同一个 SQLite 事务提交。文献 ID 是 PDF 的 SHA-256，片段 ID 由文献 ID、PDF 页序号和分块起点组成。

## 快速运行

### Windows PowerShell

需要 Python 3.11、uv 和两个终端，从项目目录运行：

```powershell
uv sync --locked --python 3.11
$env:SCHOLAR_MODE = 'mock'
$env:OMP_NUM_THREADS = '1'
uv run --locked --python 3.11 uvicorn scholaragent.api:app --host 127.0.0.1 --port 8000
```

第二个终端运行：

```powershell
uv run --locked --python 3.11 streamlit run workbench.py --server.address 127.0.0.1 --server.port 8501
```

打开 [本地工作台](http://127.0.0.1:8501)。在「文献库」上传带文本层的 PDF，回到「研究」输入问题。报告面板展开引用可读原文，执行轨迹面板可下载完整 JSONL。

### WSL2 Ubuntu

```bash
bash scripts/bootstrap_wsl.sh
export SCHOLAR_MODE=mock OMP_NUM_THREADS=1
scholar_python="${SCHOLAR_WSL_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/scholaragent}/venv/bin/python"
"$scholar_python" -m uvicorn scholaragent.api:app --host 127.0.0.1 --port 8000
```

另开一个 WSL 终端，从同一项目目录运行：

```bash
scholar_python="${SCHOLAR_WSL_RUNTIME:-${XDG_DATA_HOME:-$HOME/.local/share}/scholaragent}/venv/bin/python"
"$scholar_python" -m streamlit run workbench.py --server.address 127.0.0.1 --server.port 8501
```

### 本地模型与真实生成

Windows 使用 `uv sync --locked --python 3.11 --extra models`，WSL 使用 `bash scripts/bootstrap_wsl.sh --extra models`。用该环境的 Python 运行 `scripts/download_models.py`。已缓存权重可以通过 `SCHOLAR_MODELS_DIR` 指定，目录下需要有 `embedding/` 和 `reranker/` 两个完整子目录。若 Hub 大文件传输不稳定，可以执行 `scripts/download_bge_ranges.py`，脚本合并分段后校验固定 SHA-256。

| 环境变量 | 作用 |
|---|---|
| `SCHOLAR_MODE` | `real` 使用本地模型和生成 API，`local-smoke` 使用本地模型和 Mock 生成，`mock` 独立离线 |
| `SCHOLAR_API_KEY` | OpenAI 兼容端点的密钥，仅供服务端读取 |
| `SCHOLAR_API_BASE` | 默认为 `https://api.deepseek.com` |
| `SCHOLAR_MODEL` | 默认为 `deepseek-flash` |
| `SCHOLAR_DEVICE` | 默认 `cpu`。确认 PyTorch 可见 CUDA 后可设为 `cuda` |
| `SCHOLAR_MODELS_DIR` | 设置后从本地目录加载权重，示例 `workspace/models` |
| `SCHOLAR_HOME` | 数据和日志的根目录，默认 `workspace` |
| `SCHOLAR_SERVICE_URL` | 工作台连接的 FastAPI 地址 |

Windows 安装可选模型依赖后，使用虚拟环境的 Python 启动，保留已安装的模型依赖。以下命令在项目根目录执行，已有密钥环境变量时会直接启动，否则提示在终端隐藏输入。

```powershell
uv sync --locked --python 3.11 --extra models
.\.venv\Scripts\python.exe scripts/download_models.py
$env:SCHOLAR_MODELS_DIR = 'workspace/models'
$env:OMP_NUM_THREADS = '4'
.\.venv\Scripts\python.exe scripts/serve_real.py --port 8000
```

在第二个终端运行：

```powershell
.\.venv\Scripts\python.exe -m streamlit run workbench.py --server.address 127.0.0.1 --server.port 8501
```

WSL 使用上节的 `$scholar_python` 运行同样的 Python 脚本和模块。`.env.example` 是变量模板，可以由 shell 注入。真实模式默认向配置的端点提交问题和选中的证据文本。服务绑定回环地址，三种模式各自保存知识库。

## 验证与评测

浏览器验证的默认文献为 Lewis 等人的原始 RAG 论文。使用下列命令放到示例路径，或以 `--pdf` 指定自己的公开文献。正式运行和离线模式均可使用同一浏览器脚本，见 `--help`。[原始 RAG 论文](https://arxiv.org/abs/2005.11401v4)

```powershell
New-Item -ItemType Directory -Force workspace/public | Out-Null
curl.exe --fail --location https://arxiv.org/pdf/2005.11401v4 --output workspace/public/rag-2005.11401v4.pdf
```

```text
python -m pytest -q
python scripts/smoke_arxiv.py
uv tool run --from playwright python scripts/browser_demo.py --channel chrome --url http://127.0.0.1:8501
```

评测入口、冻结流程、评分规则和复现命令见 [实验协议](evaluation/PROTOCOL.md)。正式实验数据见 [五方案评测报告](docs/formal-results.md) 和 [结果解读及原文复核](docs/evaluation-analysis.md)。实际验证见 [阶段验收](docs/verification.md)，核心文件和面试讲解见 [核心代码](docs/core-code.md)。

仓库包含评测快照清单、逐题指标和评分结果，原文片段及逐题轨迹保存在本地。PDF 与模型权重需要按实验协议下载，文件哈希通过清单验证。

## 局限

- PyMuPDF 首版依赖 PDF 文本层。双栏或公式可能出现阅读顺序和符号错误。原文页码取 PDF 文件页序。
- E5 首轮面向英文语料。中文问题进入多轮模式后可由生成模型改写为英文，中文检索质量尚需独立评测。
- 证据检查和生成使用同一个模型。结构校验可以排除失效引用，语义支持仍须人工评判，连续多轮也可能累积误判。
- 有超时与用量上限的请求可提前终止。供应商缺失 Token 计量时按 UTF-8 内容加封装余量保守规划。已经发送的超时请求可能由供应商计费，日志单独记录这部分预算。
- 索引使用精确内积搜索，适合个人文献库。GPU 后端、长文档解析质量、通用中英跨语检索和大规模知识库属于下一轮优化。
