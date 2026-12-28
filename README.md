# skills-introduction-to-github-hrf
Exercise: Introduction to GitHub
# arXiv 高级 RAG 论文问答系统

> 基于「查询改写 → 向量+BM25 双路召回 → RRF 融合 → CrossEncoder 重排序 → 大模型生成 → LLM 裁判评估」的 arXiv 论文问答系统。本工程由单文件版本重构而来，结构更清晰，并配套流式前端与质量评估。

---

## 一、项目说明

### 1. 它解决什么问题
在本地已构建好的 arXiv AI 论文向量库上，用「高级 RAG」管线回答研究问题，并通过检索端/生成端评估量化回答质量，同时把整个链路以**流式、可视化**的方式呈现给用户(思考过程 → 检索来源 → 逐字答案 → 质量指标)，体验接近主流 AI 对话产品。

### 2. 技术栈
- **检索**：LangChain `HuggingFaceEmbeddings`(bge-base-zh-v1.5)+ Chroma 向量库；`rank_bm25`(BM25)；RRF 倒数排名融合；`sentence-transformers` CrossEncoder 重排序(bge-reranker-v2-m3)
- **生成**：`langchain-openai` 封装 DeepSeek(`deepseek-chat`)，流式输出
- **评估**：以 DeepSeek 为裁判(LLM-as-Judge)，检索端算 P@K / MRR / 相关率，生成端算忠实度 / 答案相关性
- **服务**：FastAPI(`/api/chat` 走 SSE 流式，`/api/evaluate` 批量评估)
- **前端**：单文件 HTML(流式思考过程 + 来源卡片 + 评估仪表盘)，无需打包构建，原生 `fetch` 解析 SSE

### 3. 目录结构
```
arxiv_advanced_rag/
├── config.yaml            # 全部配置(路径/参数/模型/评估/服务)
├── main.py                # 唯一入口：FastAPI 应用 + 流式接口
├── requirements.txt       # 依赖清单
├── README.md              # 本文件(项目说明 + 操作手册)
├── src/
│   ├── config.py          # 读取 YAML、补全环境变量(含上级 .env 密钥)
│   ├── clients.py         # 全局 LLM 单例 + 懒加载重排序模型(get_reranker)
│   ├── pipeline.py        # 数据流水线：下载/切片/双索引；就绪则直接加载
│   ├── retrieval.py       # 查询改写、混合检索、RRF、重排序
│   ├── generation.py      # 答案生成链(保留 answer_chain)+ 流式输出
│   └── evaluation.py      # 检索端 / 生成端评估(LLM 裁判)
└── frontend/
    └── index.html         # 炫酷流式前端页面
```
> 注：本项目代码位于 `项目/arxiv_advanced_rag/`，**运行产物(评估报告等)统一写到 `项目/output/` 目录**(通过 `config.yaml` 的 `output_dir: "../output"` 指向)，与代码分离、不污染项目目录。检索所需的模型/`chroma_db_advanced` 向量库/`papers` 论文/`papers_meta.json` 元数据默认**复用上一级目录 `项目/` 已有的**(通过 `config.yaml` 的 `../` 相对路径指向)，首次运行若这些产物齐全则**跳过下载/切片/入库**。

### 4. 关键设计点(对应原始约束)
- 保留原有变量名：`multi_query_chain`、`answer_chain`、`get_reranker`、`bm25`、`vectorstore`、`chunks` 等
- 不新增类、不写冗余封装；每个函数/声明都有必要
- 配置统一走 `config.yaml`(路径在 `src/config.py` 中解析为绝对路径)
- 代码每行上方均有中文注释
- 跳过重建：`src/pipeline.py` 的 `index_ready()` 判定三件套齐全即只 `load_index()`

---

## 二、操作手册(操作手册)

### 1.启动服务(唯一入口)
```bash
# 方式一：直接运行(内部用 uvicorn 起服务)
python main.py
# 方式二：用 uvicorn 显式启动(可自定义端口)
uvicorn main:app --host 0.0.0.0 --port 8000
```
启动后看到 `Application startup complete` 即成功；首次若索引不存在会先下载论文并构建双索引(耗时较长)，之后运行直接加载。

### 2. 使用前端
浏览器打开：`http://localhost:8000`
- 在底部输入框输入问题，**Enter 发送**，Shift+Enter 换行
- 也可直接点首页的示例问题胶囊
- 页面会从「🧠 深度思考过程(含多视角改写查询)→ 检索来源卡片 → 逐字答案 → 📊 质量评估仪表盘」逐步呈现
- 思考面板可点标题折叠/展开

### 3. 接口说明
| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 返回前端页面 |
| POST | `/api/chat?question=xxx` | SSE 流式问答；事件：`thinking` / `queries` / `retrieval_start` / `retrieval_done` / `rerank_done` / `sources` / `answer_start` / `answer` / `eval_start` / `eval` / `error`(链路异常时推送，如密钥无效)/ `done` |
| POST | `/api/evaluate` | 对 `config.yaml` 中 `eval.test_questions` 批量评估，返回每条问题的检索/生成评估报告，**同时把报告落盘到 `output_dir`(即 `项目/output/evaluation_report_时间戳.json`)** |

> 想单独跑评估(不依赖前端)：用任意 HTTP 工具 `POST /api/evaluate` 即可，返回 JSON 报告。

### 4. 常见问题
- **Q：启动报 `ModuleNotFoundError: No module named 'fastapi'`？**  
  A：在运行环境里 `pip install fastapi "uvicorn[standard]" pyyaml`。
- **Q：想从头重建索引？**  
  A：删除上级 `项目/chroma_db_advanced`、`项目/chroma_db_advanced/bm25_index.pkl`、`项目/papers_meta.json` 再启动即可重新下载/切片/入库。
- **Q：答案很久不出 / 卡在思考？**  
  A：答案依赖 DeepSeek 联网；请确认 `.env` 密钥正确且网络可达。
- **Q：前端样式出不来 / 答案不渲染 Markdown？**  
  A：前端 Markdown 渲染依赖 jsDelivr CDN 的 `marked`，断网会自动降级为纯文本；样式为本地 CSS，不受影响。

### 5. 二次开发提示
- 调检索参数(top-k、RRF 常数、改写条数、最终保留数)：改 `config.yaml` 的 `retrieval:` 段
- 改提示词 / 评估口径：见 `src/retrieval.py`(改写模板)、`src/generation.py`(答案模板)、`src/evaluation.py`(裁判模板)
- 加新评估指标：在 `src/evaluation.py` 的 `evaluate_retrieval` / `evaluate_generation` 中扩展，并在前端 `index.html` 的 `eval()` 中增加展示
