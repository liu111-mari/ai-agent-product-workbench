# AI Agent 产品研发工作台

面向 AI 产品、AI Agent、RAG 和评测岗位的产品需求与研发效能项目。
系统接收中文用户反馈、PRD、接口文档和事故复盘，输出结构化需求卡、
来源证据、任务、风险、测试用例和 PRD 草稿。

## 当前能力

- 中文需求与多材料输入。
- TXT、Markdown、PDF、DOCX 文本解析。
- Pydantic 结构化需求分析。
- 字段置信度、来源证据和待确认问题。
- 本地演示模式与 OpenAI-compatible 真实模型。
- 中文本地检索、任务拆解、tool-call 轨迹和 evaluation-ready 文档产物。

## 安装

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python scripts/seed_data.py
```

## 启动

```powershell
streamlit run app/产品工作台.py
```

打开 `http://localhost:8501`。

## 模型模式

### 本地演示模式

默认模式使用确定性规则生成符合 Schema 的中文结果，可离线运行。
该模式用于演示交互和数据结构，不能代表真实模型效果。

### OpenAI-compatible 模型

```powershell
$env:OPENAI_API_KEY="..."
$env:OPENAI_BASE_URL="https://api.openai.com/v1"
$env:OPENAI_MODEL="gpt-4o-mini"
streamlit run app/产品工作台.py
```

真实模型模式缺少密钥或调用失败时会明确报错，不会静默切换到 Mock。

## 文件限制

- 支持 TXT、Markdown、PDF、DOCX。
- 一次最多上传 5 个文件。
- 单文件最大 10MB。
- PDF 仅支持可提取文本的文件。
- 扫描 PDF 暂不支持 OCR。

## 项目结构

- `src/workbench/ingestion`：文档解析。
- `src/workbench/core`：领域模型、需求分析和工作流。
- `src/workbench/llm`：Mock 与真实模型 Provider。
- `src/workbench/rag`：本地检索。
- `src/workbench/tools`：文档与测试产物。
- `src/workbench/evaluation`：评测维度和 Bad Case 标签。
- `app`：Streamlit 工作台。

## 阶段边界

阶段 A 解决中文真实输入、结构化分析、来源证据和模式透明度。
混合 RAG、状态化 Agent、Benchmark、自动评测和 Bad Case 回归将在后续阶段实现。

## 测试

```powershell
pytest -q
```
