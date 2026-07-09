# Stage A Chinese Input and Structured Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将现有英文规则 Demo 改造成支持中文多文档输入、透明模型模式、结构化分析和证据追溯的可运行工作台。

**Architecture:** 新增独立 `ingestion` 文档解析边界，扩展 Pydantic 领域模型承载来源与证据，保留 `LLMProvider.complete()` 接口并让 Mock/真实 Provider 都返回同一 JSON Schema。Streamlit 只负责收集输入、选择模式和展示已验证结果，现有工作流消费稳定的 `RequirementInput` 与 `RequirementAnalysis`。

**Tech Stack:** Python 3.11、Pydantic 2、Streamlit、requests、pypdf、python-docx、pytest、SQLite、scikit-learn。

---

## 文件结构

### 新建

- `src/workbench/exceptions.py`：用户可展示的领域异常。
- `src/workbench/ingestion/__init__.py`：公开文档解析 API。
- `src/workbench/ingestion/parsers.py`：TXT、Markdown、PDF、DOCX 解析与限制。
- `tests/test_ingestion.py`：四类文件和错误场景。
- `tests/test_providers.py`：真实 Provider 配置、成功与失败。
- `tests/test_ui_copy.py`：中文页面、模式选择和上传控件契约。

### 修改

- `src/workbench/core/models.py`：来源文档、证据、分析模式和输入校验。
- `src/workbench/core/analyzer.py`：中文 Prompt、JSON 提取、Schema 与证据校验。
- `src/workbench/llm/providers.py`：中文 Mock JSON 与环境化真实 Provider。
- `src/workbench/core/workflow.py`：中文、输入相关的任务和风险。
- `src/workbench/tools/catalog.py`：中文 PRD、测试用例、周报和工具摘要。
- `src/workbench/rag/retriever.py`：支持中文字符 n-gram。
- `app/Home.py`：模式选择、多文件上传和中文结构化结果。
- `app/pages/1_Knowledge_Base.py`：中文知识库页面。
- `app/pages/2_Evaluation.py`：中文评测页面和标签映射。
- `app/pages/3_Reports.py`：中文项目报告页面。
- `data/seed/knowledge_documents.json`：中文知识文档。
- `data/seed/evaluation_cases.json`：中文评测案例。
- `tests/test_models.py`：新模型契约。
- `tests/test_analyzer.py`：中文结构化分析与证据。
- `tests/test_retriever.py`：中文检索。
- `tests/test_tools.py`：中文产物。
- `tests/test_workflow.py`：中文端到端工作流。
- `tests/test_streamlit_imports.py`：页面导入回归。
- `pyproject.toml`：文档解析依赖。
- `README.md`：中文启动、模式和限制说明。

## Task 1: 领域模型和异常契约

**Files:**
- Create: `src/workbench/exceptions.py`
- Modify: `src/workbench/core/models.py`
- Test: `tests/test_models.py`

- [ ] **Step 1: 写来源文档和分析字段的失败测试**

在 `tests/test_models.py` 增加：

```python
from workbench.core.models import EvidenceSpan, SourceDocument


def test_requirement_input_accepts_uploaded_documents_without_pasted_text():
    document = SourceDocument(
        filename="feedback.md",
        source_type="user_feedback",
        content="运营人员反馈需求整理耗时较长。",
    )

    item = RequirementInput(
        title="需求整理助手",
        source_type="user_feedback",
        content="",
        source_documents=[document],
    )

    assert item.source_documents[0].filename == "feedback.md"
    assert "运营人员" in item.combined_content


def test_requirement_input_rejects_empty_text_and_empty_documents():
    with pytest.raises(ValidationError):
        RequirementInput(
            title="空需求",
            source_type="user_feedback",
            content="",
        )


def test_requirement_analysis_requires_confidence_evidence_and_mode():
    evidence = EvidenceSpan(
        field_name="user_role",
        source_name="用户直接输入",
        quote="运营人员",
    )
    analysis = RequirementAnalysis(
        category="new_feature",
        user_role="运营人员",
        scenario="需求整理",
        pain_point="人工整理耗时",
        expected_outcome="缩短需求整理时间",
        success_metric="平均整理时长下降",
        acceptance_criteria=["生成结构化需求卡"],
        open_questions=["当前平均耗时是多少？"],
        confidence=0.86,
        evidence_spans=[evidence],
        inference_notes=["成功指标需要业务确认"],
        analysis_mode="mock",
    )

    assert analysis.confidence == 0.86
    assert analysis.analysis_mode == "mock"
```

- [ ] **Step 2: 运行模型测试并确认因类型缺失而失败**

Run:

```powershell
pytest tests/test_models.py -q
```

Expected: FAIL，提示无法导入 `EvidenceSpan` 或 `SourceDocument`。

- [ ] **Step 3: 添加领域异常**

创建 `src/workbench/exceptions.py`：

```python
class WorkbenchError(RuntimeError):
    """Base error that can be shown safely in the UI."""


class DocumentParseError(WorkbenchError):
    """Raised when an uploaded document cannot be parsed."""


class ProviderError(WorkbenchError):
    """Raised when an LLM provider cannot return a usable response."""


class AnalysisError(WorkbenchError):
    """Raised when model output cannot be validated as requirement analysis."""
```

- [ ] **Step 4: 实现来源文档、证据和输入校验**

在 `src/workbench/core/models.py` 增加 `uuid`、`model_validator` 导入和以下模型：

```python
import uuid

from pydantic import BaseModel, Field, model_validator

SourceType = Literal["user_feedback", "prd", "api_document", "postmortem"]
AnalysisMode = Literal["mock", "llm"]


class SourceDocument(BaseModel):
    document_id: str = Field(default_factory=lambda: f"src-{uuid.uuid4().hex[:8]}")
    filename: str = Field(min_length=1)
    source_type: SourceType
    content: str = Field(min_length=1)


class EvidenceSpan(BaseModel):
    field_name: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    location: str | None = None
```

替换 `RequirementInput`：

```python
class RequirementInput(BaseModel):
    title: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    content: str = ""
    source_documents: list[SourceDocument] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_content_or_documents(self) -> "RequirementInput":
        if not self.content.strip() and not self.source_documents:
            raise ValueError("需求正文和上传材料不能同时为空")
        return self

    @property
    def combined_content(self) -> str:
        parts = []
        if self.content.strip():
            parts.append(f"[来源: 用户直接输入]\n{self.content.strip()}")
        parts.extend(
            f"[来源: {document.filename}]\n{document.content.strip()}"
            for document in self.source_documents
        )
        return "\n\n".join(parts)
```

为 `RequirementAnalysis` 增加必填字段：

```python
    confidence: float = Field(ge=0, le=1)
    evidence_spans: list[EvidenceSpan]
    inference_notes: list[str]
    analysis_mode: AnalysisMode
```

更新 `tests/test_models.py` 中旧的 `RequirementAnalysis` 构造，补齐这些字段。

- [ ] **Step 5: 运行模型测试**

Run:

```powershell
pytest tests/test_models.py -q
```

Expected: PASS。

- [ ] **Step 6: 提交模型契约**

```powershell
git add src/workbench/exceptions.py src/workbench/core/models.py tests/test_models.py
git commit -m "feat: add source and evidence models"
```

## Task 2: 四类文档解析

**Files:**
- Create: `src/workbench/ingestion/__init__.py`
- Create: `src/workbench/ingestion/parsers.py`
- Create: `tests/test_ingestion.py`
- Modify: `pyproject.toml`

- [ ] **Step 1: 增加解析依赖**

在 `pyproject.toml` 运行依赖加入：

```toml
  "pypdf>=5.0",
  "python-docx>=1.1",
```

安装当前分支：

```powershell
pip install -e ".[dev]"
```

- [ ] **Step 2: 写 TXT、Markdown 和限制的失败测试**

创建 `tests/test_ingestion.py`：

```python
import io

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from workbench.exceptions import DocumentParseError
from workbench.ingestion.parsers import (
    MAX_FILE_BYTES,
    parse_document,
    validate_document_batch,
)


def test_parse_utf8_text_and_markdown():
    text = parse_document(
        "feedback.txt",
        "运营人员反馈整理需求耗时。".encode(),
        "user_feedback",
    )
    markdown = parse_document(
        "prd.md",
        "# 目标\n缩短需求整理时间".encode(),
        "prd",
    )

    assert text.content == "运营人员反馈整理需求耗时。"
    assert markdown.content.startswith("# 目标")


def test_reject_unsupported_empty_and_oversized_files():
    with pytest.raises(DocumentParseError, match="不支持"):
        parse_document("sheet.xlsx", b"data", "prd")
    with pytest.raises(DocumentParseError, match="为空"):
        parse_document("empty.txt", b"", "user_feedback")
    with pytest.raises(DocumentParseError, match="10MB"):
        parse_document("large.txt", b"x" * (MAX_FILE_BYTES + 1), "user_feedback")


def test_validate_document_batch_rejects_more_than_five_files():
    documents = [
        parse_document(f"{index}.txt", b"content", "user_feedback")
        for index in range(6)
    ]

    with pytest.raises(DocumentParseError, match="最多上传 5 个文件"):
        validate_document_batch(documents)
```

- [ ] **Step 3: 运行解析测试并确认模块缺失**

Run:

```powershell
pytest tests/test_ingestion.py -q
```

Expected: FAIL，提示 `workbench.ingestion` 不存在。

- [ ] **Step 4: 实现文本解析和限制**

创建 `src/workbench/ingestion/parsers.py`：

```python
from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from pypdf import PdfReader

from workbench.core.models import SourceDocument, SourceType
from workbench.exceptions import DocumentParseError


MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_FILE_COUNT = 5
SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx"}


def parse_document(
    filename: str,
    data: bytes,
    source_type: SourceType,
) -> SourceDocument:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentParseError(
            f"{filename} 格式不支持，仅支持 TXT、Markdown、PDF 和 DOCX"
        )
    if not data:
        raise DocumentParseError(f"{filename} 为空")
    if len(data) > MAX_FILE_BYTES:
        raise DocumentParseError(f"{filename} 超过单文件 10MB 限制")

    if extension in {".txt", ".md"}:
        content = _parse_text(filename, data)
    elif extension == ".pdf":
        content = _parse_pdf(filename, data)
    else:
        content = _parse_docx(filename, data)

    normalized = "\n".join(line.rstrip() for line in content.splitlines()).strip()
    if not normalized:
        raise DocumentParseError(f"{filename} 未提取到文本")
    return SourceDocument(
        filename=filename,
        source_type=source_type,
        content=normalized,
    )


def validate_document_batch(documents: list[SourceDocument]) -> None:
    if len(documents) > MAX_FILE_COUNT:
        raise DocumentParseError("最多上传 5 个文件")


def _parse_text(filename: str, data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DocumentParseError(f"{filename} 不是有效的 UTF-8 文本") from exc


def _parse_pdf(filename: str, data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for index, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[第 {index} 页]\n{text}")
        if not pages:
            raise DocumentParseError(
                f"{filename} 未提取到文本，可能是扫描 PDF；阶段 A 不支持 OCR"
            )
        return "\n\n".join(pages)
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"{filename} PDF 解析失败") from exc


def _parse_docx(filename: str, data: bytes) -> str:
    try:
        document = Document(io.BytesIO(data))
        return "\n".join(
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )
    except Exception as exc:
        raise DocumentParseError(f"{filename} DOCX 解析失败") from exc
```

创建 `src/workbench/ingestion/__init__.py`：

```python
from workbench.ingestion.parsers import (
    MAX_FILE_BYTES,
    MAX_FILE_COUNT,
    SUPPORTED_EXTENSIONS,
    parse_document,
    validate_document_batch,
)

__all__ = [
    "MAX_FILE_BYTES",
    "MAX_FILE_COUNT",
    "SUPPORTED_EXTENSIONS",
    "parse_document",
    "validate_document_batch",
]
```

- [ ] **Step 5: 写 DOCX 和 PDF 的失败测试**

在 `tests/test_ingestion.py` 增加：

```python
def _docx_bytes(text: str) -> bytes:
    document = Document()
    document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_bytes(text: str) -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {
            NameObject("/Font"): DictionaryObject(
                {NameObject("/F1"): writer._add_object(font)}
            )
        }
    )
    stream = DecodedStreamObject()
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode())
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_parse_docx_and_text_pdf():
    docx = parse_document(
        "prd.docx",
        _docx_bytes("需求目标：缩短整理时间"),
        "prd",
    )
    pdf = parse_document(
        "api.pdf",
        _pdf_bytes("POST /requirements returns 201"),
        "api_document",
    )

    assert "缩短整理时间" in docx.content
    assert "POST /requirements" in pdf.content
    assert "[第 1 页]" in pdf.content


def test_reject_pdf_without_text():
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentParseError, match="不支持 OCR"):
        parse_document("scan.pdf", buffer.getvalue(), "prd")
```

- [ ] **Step 6: 运行全部解析测试**

Run:

```powershell
pytest tests/test_ingestion.py -q
```

Expected: PASS。

- [ ] **Step 7: 提交文档解析**

```powershell
git add pyproject.toml src/workbench/ingestion tests/test_ingestion.py
git commit -m "feat: parse uploaded product documents"
```

## Task 3: 结构化中文 Mock 分析

**Files:**
- Modify: `src/workbench/llm/providers.py`
- Modify: `src/workbench/core/analyzer.py`
- Modify: `tests/test_analyzer.py`

- [ ] **Step 1: 用中文结构化行为替换旧分析测试**

将 `tests/test_analyzer.py` 的核心测试改为：

```python
import json

import pytest

from workbench.core.analyzer import RequirementAnalyzer
from workbench.core.models import RequirementInput, SourceDocument
from workbench.exceptions import AnalysisError
from workbench.llm.providers import MockLLMProvider


def test_mock_analyzer_understands_chinese_and_returns_evidence():
    analyzer = RequirementAnalyzer(MockLLMProvider())
    requirement = RequirementInput(
        title="需求材料整理",
        source_type="user_feedback",
        content="运营人员希望上传需求文档，自动整理风险和测试用例。",
    )

    analysis = analyzer.analyze(requirement)

    assert analysis.category == "new_feature"
    assert analysis.user_role == "运营人员"
    assert analysis.scenario == "需求材料整理"
    assert analysis.analysis_mode == "mock"
    assert analysis.confidence > 0
    assert analysis.evidence_spans[0].source_name == "用户直接输入"
    assert analysis.evidence_spans[0].quote in requirement.content


def test_analyzer_includes_uploaded_sources_in_prompt():
    provider = RecordingProvider()
    analyzer = RequirementAnalyzer(provider)
    requirement = RequirementInput(
        title="接口风险识别",
        source_type="requirement",
        content="识别上线风险。",
        source_documents=[
            SourceDocument(
                filename="api.md",
                source_type="api_document",
                content="POST /orders 可能返回 ORDER_LOCKED。",
            )
        ],
    )

    analyzer.analyze(requirement)

    assert "[来源: api.md]" in provider.prompt
    assert "ORDER_LOCKED" in provider.prompt
```

在同一文件定义测试数据和 Provider：

```python
def valid_payload(
    source_name: str = "用户直接输入",
    quote: str = "真实输入",
) -> dict[str, object]:
    return {
        "category": "risk_or_compliance",
        "user_role": "产品经理",
        "scenario": "接口风险识别",
        "pain_point": "接口错误码可能遗漏",
        "expected_outcome": "覆盖接口异常",
        "success_metric": "接口异常覆盖率提升",
        "acceptance_criteria": ["识别接口错误码"],
        "open_questions": ["是否还有其他错误码？"],
        "confidence": 0.9,
        "evidence_spans": [
            {
                "field_name": "pain_point",
                "source_name": source_name,
                "quote": quote,
            }
        ],
        "inference_notes": [],
        "analysis_mode": "llm",
    }


class RecordingProvider:
    def __init__(self) -> None:
        self.prompt = ""

    def complete(self, prompt: str) -> str:
        self.prompt = prompt
        return json.dumps(
            valid_payload("api.md", "ORDER_LOCKED"),
            ensure_ascii=False,
        )
```

- [ ] **Step 2: 运行分析测试并确认旧 Provider 输出不符合 JSON**

Run:

```powershell
pytest tests/test_analyzer.py -q
```

Expected: FAIL，旧 Mock 只返回分类字符串。

- [ ] **Step 3: 实现 JSON 提取和证据验证**

用以下结构改写 `src/workbench/core/analyzer.py`：

```python
from __future__ import annotations

import json
import re

from pydantic import ValidationError

from workbench.core.models import RequirementAnalysis, RequirementInput
from workbench.exceptions import AnalysisError
from workbench.llm.providers import LLMProvider


class RequirementAnalyzer:
    def __init__(self, llm_provider: LLMProvider) -> None:
        self.llm_provider = llm_provider

    def analyze(self, requirement: RequirementInput) -> RequirementAnalysis:
        prompt = self._build_prompt(requirement)
        raw = self.llm_provider.complete(prompt)
        payload = self._extract_payload(raw)
        try:
            analysis = RequirementAnalysis.model_validate(payload)
        except ValidationError as exc:
            raise AnalysisError(f"模型输出字段校验失败：{exc.errors()}") from exc
        self._validate_evidence(requirement, analysis)
        return analysis

    def _build_prompt(self, requirement: RequirementInput) -> str:
        schema = json.dumps(
            RequirementAnalysis.model_json_schema(),
            ensure_ascii=False,
        )
        source_types = "\n".join(
            f"- {document.filename}: {document.source_type}"
            for document in requirement.source_documents
        ) or "- 用户直接输入: user_feedback"
        return f"""你是产品需求分析助手。请仅返回 JSON，不要添加解释。
内部枚举 category 只能是：
new_feature, experience_optimization, bug_fix, data_request,
operations_campaign, risk_or_compliance。
analysis_mode 必须是 llm。
所有面向用户的文本字段使用中文。
每条 evidence_spans 必须逐字引用下方来源，source_name 必须匹配来源名称。

JSON Schema：
{schema}

来源类型：
{source_types}

需求标题：{requirement.title}

{requirement.combined_content}
"""

    def _extract_payload(self, raw: str) -> dict[str, object]:
        text = raw.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
        if fenced:
            text = fenced.group(1)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AnalysisError("模型未返回合法 JSON") from exc
        if not isinstance(payload, dict):
            raise AnalysisError("模型 JSON 顶层必须是对象")
        return payload

    def _validate_evidence(
        self,
        requirement: RequirementInput,
        analysis: RequirementAnalysis,
    ) -> None:
        sources = {"用户直接输入": requirement.content}
        sources.update(
            {document.filename: document.content for document in requirement.source_documents}
        )
        for evidence in analysis.evidence_spans:
            source = sources.get(evidence.source_name)
            if source is None:
                raise AnalysisError(f"证据来源不存在：{evidence.source_name}")
            if evidence.quote not in source:
                raise AnalysisError(
                    f"证据未在来源中找到：{evidence.source_name} / {evidence.quote}"
                )
```

- [ ] **Step 4: 实现确定性中文 Mock JSON**

将 `MockLLMProvider.complete()` 改为：

```python
class MockLLMProvider:
    def complete(self, prompt: str) -> str:
        sources = dict(
            re.findall(r"\[来源: (.+?)\]\n(.*?)(?=\n\n\[来源: |\Z)", prompt, re.DOTALL)
        )
        source_name, source_text = next(iter(sources.items()))
        compact = " ".join(source_text.split())
        lower = prompt.lower()

        if "bug" in lower or "报错" in prompt or "崩溃" in prompt:
            category = "bug_fix"
        elif "指标" in prompt or "看板" in prompt or "数据分析" in prompt:
            category = "data_request"
        elif "权限" in prompt or "合规" in prompt or "风险" in prompt:
            category = "risk_or_compliance"
        elif "优化" in prompt or "不清晰" in prompt or "耗时" in prompt:
            category = "experience_optimization"
        else:
            category = "new_feature"

        if "运营" in prompt:
            user_role = "运营人员"
        elif "测试" in prompt or "QA" in prompt:
            user_role = "测试工程师"
        elif "研发" in prompt or "开发" in prompt:
            user_role = "研发工程师"
        else:
            user_role = "产品经理"

        quote = compact[: min(60, len(compact))]
        payload = {
            "category": category,
            "user_role": user_role,
            "scenario": "需求材料整理",
            "pain_point": quote,
            "expected_outcome": "将分散材料转为可执行的结构化需求",
            "success_metric": "需求整理平均耗时下降",
            "acceptance_criteria": [
                "生成包含角色、场景、痛点和指标的需求卡",
                "关键结论能够追溯到输入来源",
            ],
            "open_questions": [
                "当前需求整理平均耗时是多少？",
                "哪些字段必须经过人工确认？",
            ],
            "confidence": 0.78,
            "evidence_spans": [
                {
                    "field_name": "pain_point",
                    "source_name": source_name,
                    "quote": quote,
                }
            ],
            "inference_notes": ["成功指标为演示推断，需要业务确认"],
            "analysis_mode": "mock",
        }
        return json.dumps(payload, ensure_ascii=False)
```

在文件顶部增加：

```python
import json
import re
```

- [ ] **Step 5: 增加非法 JSON、Schema 和证据失败测试**

在 `tests/test_analyzer.py` 增加：

```python
class StaticProvider:
    def __init__(self, output: str) -> None:
        self.output = output

    def complete(self, prompt: str) -> str:
        return self.output


def test_analyzer_accepts_json_code_fence():
    raw = "```json\n" + json.dumps(
        valid_payload("用户直接输入", "真实输入"),
        ensure_ascii=False,
    ) + "\n```"
    analysis = RequirementAnalyzer(StaticProvider(raw)).analyze(
        RequirementInput(
            title="接口风险",
            source_type="requirement",
            content="真实输入",
        )
    )
    assert analysis.analysis_mode == "llm"


def test_analyzer_rejects_invalid_json_and_unknown_evidence():
    requirement = RequirementInput(
        title="需求",
        source_type="requirement",
        content="真实输入",
    )
    with pytest.raises(AnalysisError, match="合法 JSON"):
        RequirementAnalyzer(StaticProvider("not-json")).analyze(requirement)

    payload = valid_payload()
    payload["evidence_spans"][0]["source_name"] = "不存在.md"
    with pytest.raises(AnalysisError, match="证据来源不存在"):
        RequirementAnalyzer(
            StaticProvider(json.dumps(payload, ensure_ascii=False))
        ).analyze(requirement)
```

- [ ] **Step 6: 运行分析测试和模型测试**

Run:

```powershell
pytest tests/test_analyzer.py tests/test_models.py -q
```

Expected: PASS。

- [ ] **Step 7: 提交结构化分析**

```powershell
git add src/workbench/core/analyzer.py src/workbench/llm/providers.py tests/test_analyzer.py
git commit -m "feat: add structured Chinese requirement analysis"
```

## Task 4: OpenAI-compatible Provider 的透明配置与错误

**Files:**
- Modify: `src/workbench/llm/providers.py`
- Create: `tests/test_providers.py`

- [ ] **Step 1: 写缺少密钥、环境模型和错误脱敏测试**

创建 `tests/test_providers.py`：

```python
import pytest

from workbench.exceptions import ProviderError
from workbench.llm.providers import OpenAICompatibleProvider


def test_provider_reads_model_from_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    provider = OpenAICompatibleProvider()

    assert provider.model == "test-model"
    assert provider.base_url == "https://example.test/v1"


def test_provider_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAICompatibleProvider().complete("prompt")


def test_provider_returns_content_and_sends_json_request(monkeypatch):
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    def fake_post(url, headers, json, timeout):
        captured.update(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        return Response()

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr("workbench.llm.providers.requests.post", fake_post)

    result = OpenAICompatibleProvider(model="demo-model").complete("中文提示")

    assert result == '{"ok": true}'
    assert captured["json"]["model"] == "demo-model"
    assert captured["timeout"] == 30
```

- [ ] **Step 2: 运行 Provider 测试并确认旧异常类型失败**

Run:

```powershell
pytest tests/test_providers.py -q
```

Expected: FAIL，缺少密钥时得到 `RuntimeError`，且模型不读取环境变量。

- [ ] **Step 3: 实现环境模型和安全错误转换**

将 `OpenAICompatibleProvider` 改为：

```python
class OpenAICompatibleProvider:
    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.api_key = os.getenv("OPENAI_API_KEY", "")
        self.base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    def complete(self, prompt: str) -> str:
        if not self.api_key:
            raise ProviderError("真实模型模式需要设置 OPENAI_API_KEY")
        try:
            response = requests.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                },
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            content = payload["choices"][0]["message"]["content"]
        except requests.Timeout as exc:
            raise ProviderError("真实模型请求超时，请稍后重试") from exc
        except requests.RequestException as exc:
            raise ProviderError("真实模型请求失败，请检查地址、模型和网络") from exc
        except (IndexError, KeyError, TypeError, ValueError) as exc:
            raise ProviderError("真实模型响应结构不符合预期") from exc
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("真实模型返回了空内容")
        return content
```

在顶部导入：

```python
from workbench.exceptions import ProviderError
```

- [ ] **Step 4: 增加超时和响应结构测试**

```python
def test_provider_converts_timeout_and_invalid_payload(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    def timeout_post(*args, **kwargs):
        raise requests.Timeout()

    monkeypatch.setattr("workbench.llm.providers.requests.post", timeout_post)
    with pytest.raises(ProviderError, match="超时"):
        OpenAICompatibleProvider().complete("prompt")

    class InvalidResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"choices": []}

    monkeypatch.setattr(
        "workbench.llm.providers.requests.post",
        lambda *args, **kwargs: InvalidResponse(),
    )
    with pytest.raises(ProviderError, match="响应结构"):
        OpenAICompatibleProvider().complete("prompt")
```

并在测试顶部导入 `requests`。

- [ ] **Step 5: 运行 Provider 测试**

Run:

```powershell
pytest tests/test_providers.py -q
```

Expected: PASS。

- [ ] **Step 6: 提交 Provider**

```powershell
git add src/workbench/llm/providers.py tests/test_providers.py
git commit -m "feat: make real model mode explicit"
```

## Task 5: 中文、输入相关的工作流和产物

**Files:**
- Modify: `src/workbench/core/workflow.py`
- Modify: `src/workbench/tools/catalog.py`
- Modify: `tests/test_workflow.py`
- Modify: `tests/test_tools.py`

- [ ] **Step 1: 写中文工作流失败测试**

将 `tests/test_workflow.py` 主测试输入改为中文，并增加：

```python
from workbench.core.models import RequirementInput, SourceDocument


def _build_chinese_workflow() -> ProductWorkbenchWorkflow:
    retriever = LocalTfidfRetriever(
        [
            {
                "document_id": "doc-prd-requirement",
                "title": "需求整理 PRD",
                "doc_type": "prd",
                "content": "需求整理流程需要记录角色、场景、痛点和验收条件。",
            },
            {
                "document_id": "doc-api-requirement",
                "title": "需求创建接口",
                "doc_type": "api",
                "content": "POST /requirements 返回 INVALID_SOURCE。",
            },
            {
                "document_id": "doc-metric-efficiency",
                "title": "需求整理指标",
                "doc_type": "metric",
                "content": "需求整理平均耗时用于衡量工作台效率。",
            },
            {
                "document_id": "doc-postmortem-evidence",
                "title": "接口幻觉复盘",
                "doc_type": "postmortem",
                "content": "历史版本未绑定接口证据，生成了不存在的错误码。",
            },
        ]
    )
    return ProductWorkbenchWorkflow(
        analyzer=RequirementAnalyzer(MockLLMProvider()),
        tools=WorkbenchTools(retriever),
    )


def test_workflow_uses_uploaded_api_document_for_query_and_risk():
    workflow = _build_chinese_workflow()
    requirement = RequirementInput(
        title="需求材料整理",
        source_type="user_feedback",
        content="运营人员希望自动整理需求和测试用例。",
        source_documents=[
            SourceDocument(
                filename="api.md",
                source_type="api_document",
                content="POST /requirements 返回 INVALID_SOURCE。",
            )
        ],
    )

    result = workflow.run(requirement)

    assert result.analysis.user_role == "运营人员"
    assert any("接口" in risk for risk in result.task_breakdown.risks)
    assert all(
        any("\u4e00" <= char <= "\u9fff" for char in task)
        for task in result.task_breakdown.product_tasks
    )
    assert all(
        any("\u4e00" <= char <= "\u9fff" for char in artifact.content)
        for artifact in result.artifacts
    )
```

- [ ] **Step 2: 运行工作流测试并确认英文模板失败**

Run:

```powershell
pytest tests/test_workflow.py tests/test_tools.py -q
```

Expected: FAIL，任务、风险和产物仍为英文。

- [ ] **Step 3: 让工作流查询包含上传材料**

在 `src/workbench/core/workflow.py` 使用：

```python
query = (
    f"{requirement.title} {requirement.combined_content} "
    f"{analysis.scenario} {analysis.success_metric}"
)
```

新增动态风险：

```python
risks = [f"需确认指标基线与统计口径：{analysis.success_metric}"]
if any(doc.source_type == "api_document" for doc in requirement.source_documents):
    risks.append("需核对接口字段、错误码和前后端提示的一致性")
else:
    risks.append("尚未提供接口文档，研发拆解前需确认接口依赖")
if analysis.open_questions:
    risks.append(f"待澄清问题：{analysis.open_questions[0]}")
```

将任务替换为中文：

```python
task_breakdown = TaskBreakdown(
    product_tasks=[
        f"确认{analysis.user_role}在“{analysis.scenario}”中的目标与范围",
        f"确认成功指标及验收条件：{analysis.success_metric}",
    ],
    engineering_tasks=[
        "梳理相关接口、依赖系统和异常状态",
        "记录可供测试验证的状态、错误码和日志",
    ],
    qa_tasks=[
        f"覆盖“{analysis.scenario}”的正常、异常和边界流程",
        "验证历史事故和接口异常场景",
    ],
    risks=risks,
)
```

- [ ] **Step 4: 中文化工具产物**

在 `src/workbench/tools/catalog.py`：

```python
def generate_test_cases(self, scenario: str, risks: list[str]) -> tuple[Artifact, ToolCall]:
    risk_lines = "\n".join(f"- 验证：{risk}" for risk in risks)
    content = (
        f"## {scenario}测试用例\n"
        f"- 正常流程：用户完成{scenario}。\n"
        "- 异常流程：输入为空、格式错误或依赖失败。\n"
        "- 边界流程：重复提交、权限不足和超时。\n"
        f"{risk_lines}"
    )
    artifact = Artifact(kind="test_cases", title=f"{scenario}测试用例", content=content)
    return artifact, ToolCall(
        tool_name="generate_test_cases",
        input_summary=scenario,
        output_summary=artifact.title,
        status="success",
    )
```

`generate_prd_draft()` 内容改为：

```python
content = (
    f"# {title}\n\n"
    "## 使用场景\n"
    f"{scenario}\n\n"
    "## 成功指标\n"
    f"{metric}\n\n"
    "## 验收要求\n"
    "- 产品、研发和测试共同评审任务、风险与验收条件。"
)
artifact = Artifact(kind="prd_draft", title=f"{title} PRD 草稿", content=content)
```

`generate_weekly_summary()` 改为：

```python
def generate_weekly_summary(
    self,
    title: str,
    risks: list[str],
) -> tuple[Artifact, ToolCall]:
    risk_text = "；".join(risks) if risks else "暂未发现关键风险"
    content = f"## 项目周报\n- 当前需求：{title}\n- 主要风险：{risk_text}"
    artifact = Artifact(
        kind="weekly_summary",
        title=f"{title}项目周报",
        content=content,
    )
    return artifact, ToolCall(
        tool_name="generate_weekly_summary",
        input_summary=title,
        output_summary=artifact.title,
        status="success",
    )
```

`_search()` 的 `output_summary` 改为：

```python
output_summary=f"找到 {len(results)} 篇 {doc_type} 文档"
```

- [ ] **Step 5: 更新工具测试并运行**

在 `tests/test_tools.py` 断言：

```python
assert "测试用例" in test_cases.title
assert "正常流程" in test_cases.content
assert "PRD 草稿" in prd.title
```

Run:

```powershell
pytest tests/test_workflow.py tests/test_tools.py -q
```

Expected: PASS。

- [ ] **Step 6: 提交中文工作流**

```powershell
git add src/workbench/core/workflow.py src/workbench/tools/catalog.py tests/test_workflow.py tests/test_tools.py
git commit -m "feat: generate Chinese workflow artifacts"
```

## Task 6: 中文知识数据和检索

**Files:**
- Modify: `src/workbench/rag/retriever.py`
- Modify: `data/seed/knowledge_documents.json`
- Modify: `data/seed/evaluation_cases.json`
- Modify: `tests/test_retriever.py`

- [ ] **Step 1: 写中文检索失败测试**

在 `tests/test_retriever.py` 增加：

```python
def test_retriever_matches_chinese_requirement_text():
    documents = [
        {
            "document_id": "doc-api-requirement",
            "title": "需求创建接口",
            "doc_type": "api",
            "content": "创建需求接口会校验来源类型，并返回 INVALID_SOURCE 错误码。",
        },
        {
            "document_id": "doc-metric-campaign",
            "title": "活动转化指标",
            "doc_type": "metric",
            "content": "活动转化率等于支付用户数除以访问用户数。",
        },
    ]

    results = LocalTfidfRetriever(documents).search(
        "需求来源错误码",
        top_k=1,
    )

    assert results[0].document_id == "doc-api-requirement"
```

- [ ] **Step 2: 运行检索测试并确认英文分词不稳定**

Run:

```powershell
pytest tests/test_retriever.py -q
```

Expected: FAIL，查询结果为空并触发 `IndexError`，或首条结果不是 `doc-api-requirement`。

- [ ] **Step 3: 使用字符 n-gram 支持中英文**

在 `src/workbench/rag/retriever.py`：

```python
self.vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(2, 4),
    lowercase=True,
)
```

- [ ] **Step 4: 中文化种子知识**

将 `data/seed/knowledge_documents.json` 替换为 5 篇中文文档：

```json
[
  {
    "document_id": "doc-prd-requirement-intake",
    "title": "需求收集与结构化 PRD",
    "doc_type": "prd",
    "content": "历史方案将用户反馈按角色、场景、痛点和目标拆分。主要风险是来源混杂、重复反馈和验收口径不清。"
  },
  {
    "document_id": "doc-api-requirement",
    "title": "需求创建接口",
    "doc_type": "api",
    "content": "POST /requirements 创建需求，来源类型不合法时返回 INVALID_SOURCE，正文为空时返回 EMPTY_CONTENT。"
  },
  {
    "document_id": "doc-metric-efficiency",
    "title": "需求整理效率指标",
    "doc_type": "metric",
    "content": "需求整理平均耗时等于需求从录入到完成结构化评审的总时长。一次通过率用于衡量需求卡无需返工的比例。"
  },
  {
    "document_id": "doc-postmortem-requirement",
    "title": "需求助手上线复盘",
    "doc_type": "postmortem",
    "content": "历史版本未区分接口事实和模型推断，导致生成了不存在的错误码。修复要求所有接口结论绑定来源证据。"
  },
  {
    "document_id": "doc-faq-agent-evaluation",
    "title": "Agent 评测 FAQ",
    "doc_type": "faq",
    "content": "评测维度包括需求理解、检索相关性、任务拆解、风险识别、测试完整性、引用正确性和 PRD 可用性。"
  }
]
```

将 `data/seed/evaluation_cases.json` 替换为：

```json
[
  {
    "case_id": "case-001",
    "title": "多来源需求整理",
    "input_text": "运营人员每天需要合并多份用户反馈，希望自动生成结构化需求卡。",
    "expected_focus": "识别运营角色和需求整理场景，提出耗时基线问题，并引用用户反馈。"
  },
  {
    "case_id": "case-002",
    "title": "接口错误码风险",
    "input_text": "需求涉及创建接口，需要核对 INVALID_SOURCE 和 EMPTY_CONTENT 错误码。",
    "expected_focus": "检索接口文档，识别错误码一致性风险，并生成异常与边界测试。"
  }
]
```

- [ ] **Step 5: 运行检索和数据测试**

Run:

```powershell
pytest tests/test_retriever.py tests/test_docs.py -q
```

Expected: PASS。

- [ ] **Step 6: 提交中文数据与检索**

```powershell
git add src/workbench/rag/retriever.py data/seed/knowledge_documents.json data/seed/evaluation_cases.json tests/test_retriever.py
git commit -m "feat: support Chinese local retrieval"
```

## Task 7: 首页模式选择、文件上传和中文结果

**Files:**
- Modify: `app/Home.py`
- Create: `tests/test_ui_copy.py`

- [ ] **Step 1: 写首页中文控件契约失败测试**

创建 `tests/test_ui_copy.py`：

```python
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_home_exposes_chinese_mode_and_file_controls():
    source = (ROOT / "app" / "Home.py").read_text(encoding="utf-8")

    assert 'st.title("AI Agent 产品研发工作台")' in source
    assert "st.file_uploader" in source
    assert "模型模式" in source
    assert "本地演示模式" in source
    assert "OpenAI-compatible 模型" in source
    assert "材料类型" in source
    assert "当前结果来自" in source
```

- [ ] **Step 2: 运行 UI 文案测试并确认失败**

Run:

```powershell
pytest tests/test_ui_copy.py -q
```

Expected: FAIL，当前页面为英文且没有上传控件。

- [ ] **Step 3: 让工作流按模式构建**

在 `app/Home.py` 导入：

```python
from workbench.core.models import RequirementInput
from workbench.exceptions import WorkbenchError
from workbench.ingestion import parse_document, validate_document_batch
from workbench.llm.providers import MockLLMProvider, OpenAICompatibleProvider
```

将构建函数改为：

```python
@st.cache_resource
def build_workflow(mode: str) -> ProductWorkbenchWorkflow:
    documents = json.loads(
        (ROOT / "data" / "seed" / "knowledge_documents.json").read_text(
            encoding="utf-8"
        )
    )
    provider = (
        MockLLMProvider()
        if mode == "mock"
        else OpenAICompatibleProvider()
    )
    return ProductWorkbenchWorkflow(
        analyzer=RequirementAnalyzer(provider),
        tools=WorkbenchTools(LocalTfidfRetriever(documents)),
    )
```

- [ ] **Step 4: 实现中文输入和文件解析控件**

首页配置：

```python
st.set_page_config(page_title="AI Agent 产品研发工作台", layout="wide")
st.title("AI Agent 产品研发工作台")

mode_label = st.segmented_control(
    "模型模式",
    ["本地演示模式", "OpenAI-compatible 模型"],
    default="本地演示模式",
)
mode = "mock" if mode_label == "本地演示模式" else "llm"
st.caption(
    "本地演示模式使用确定性规则，不代表真实模型效果。"
    if mode == "mock"
    else "真实模型模式读取 OPENAI_API_KEY、OPENAI_BASE_URL 和 OPENAI_MODEL。"
)

title = st.text_input("需求标题", value="产品需求与研发效能工作台")
content = st.text_area(
    "需求或用户反馈",
    value="运营人员希望上传需求文档和接口文档，自动整理风险并生成测试用例。",
    height=180,
)
uploaded_files = st.file_uploader(
    "上传产品材料",
    type=["txt", "md", "pdf", "docx"],
    accept_multiple_files=True,
)
```

对每个上传文件使用 `st.selectbox` 选择中文材料类型，并映射到内部值：

```python
SOURCE_TYPE_OPTIONS = {
    "用户反馈": "user_feedback",
    "PRD": "prd",
    "接口文档": "api_document",
    "事故复盘": "postmortem",
}

source_documents = []
upload_error = None
try:
    for index, uploaded in enumerate(uploaded_files):
        label = st.selectbox(
            f"{uploaded.name} 材料类型",
            list(SOURCE_TYPE_OPTIONS),
            key=f"source-type-{index}-{uploaded.name}",
        )
        source_documents.append(
            parse_document(
                uploaded.name,
                uploaded.getvalue(),
                SOURCE_TYPE_OPTIONS[label],
            )
        )
    validate_document_batch(source_documents)
except WorkbenchError as exc:
    upload_error = str(exc)
    st.error(upload_error)

if source_documents:
    st.dataframe(
        [
            {
                "文件名": document.filename,
                "材料类型": next(
                    label
                    for label, value in SOURCE_TYPE_OPTIONS.items()
                    if value == document.source_type
                ),
                "字符数": len(document.content),
            }
            for document in source_documents
        ],
        use_container_width=True,
    )
```

解析失败时 `upload_error` 非空，运行按钮禁用。

- [ ] **Step 5: 实现失败不覆盖上次结果**

按钮逻辑：

```python
run_clicked = st.button(
    "运行工作流",
    type="primary",
    disabled=upload_error is not None,
)
if run_clicked:
    try:
        workflow = build_workflow(mode)
        result = workflow.run(
            RequirementInput(
                title=title,
                source_type="user_feedback",
                content=content,
                source_documents=source_documents,
            )
        )
    except WorkbenchError as exc:
        st.error(str(exc))
    except ValueError as exc:
        st.error(f"输入校验失败：{exc}")
    else:
        st.session_state["latest_result"] = result.model_dump()
```

只有 `else` 分支写入 `latest_result`。

- [ ] **Step 6: 中文化结果区**

定义映射：

```python
CATEGORY_LABELS = {
    "new_feature": "新功能",
    "experience_optimization": "体验优化",
    "bug_fix": "缺陷修复",
    "data_request": "数据需求",
    "operations_campaign": "运营活动",
    "risk_or_compliance": "风险与合规",
}
MODE_LABELS = {"mock": "本地演示模式", "llm": "真实 LLM"}
```

显示：

```python
analysis = result["analysis"]
st.info(f"当前结果来自：{MODE_LABELS[analysis['analysis_mode']]}")
st.subheader("需求分析卡")
st.write(
    {
        "需求类型": CATEGORY_LABELS[analysis["category"]],
        "用户角色": analysis["user_role"],
        "使用场景": analysis["scenario"],
        "用户痛点": analysis["pain_point"],
        "期望结果": analysis["expected_outcome"],
        "成功指标": analysis["success_metric"],
        "置信度": f"{analysis['confidence']:.0%}",
    }
)
st.subheader("来源证据")
st.dataframe(analysis["evidence_spans"], use_container_width=True)
```

任务、检索、工具和产物使用以下中文展示：

```python
st.subheader("任务拆解")
product_col, engineering_col, qa_col = st.columns(3)
with product_col:
    st.markdown("**产品任务**")
    for item in result["task_breakdown"]["product_tasks"]:
        st.write(f"- {item}")
with engineering_col:
    st.markdown("**研发任务**")
    for item in result["task_breakdown"]["engineering_tasks"]:
        st.write(f"- {item}")
with qa_col:
    st.markdown("**测试任务**")
    for item in result["task_breakdown"]["qa_tasks"]:
        st.write(f"- {item}")

st.markdown("**风险**")
for item in result["task_breakdown"]["risks"]:
    st.write(f"- {item}")

st.subheader("检索证据")
st.dataframe(
    [
        {
            "文档": item["title"],
            "类型": item["doc_type"],
            "片段": item["snippet"],
            "相关分": item["score"],
        }
        for item in result["retrieved_documents"]
    ],
    use_container_width=True,
)

st.subheader("工具调用")
st.dataframe(
    [
        {
            "工具": item["tool_name"],
            "输入摘要": item["input_summary"],
            "输出摘要": item["output_summary"],
            "状态": "成功" if item["status"] == "success" else "失败",
        }
        for item in result["tool_calls"]
    ],
    use_container_width=True,
)

st.subheader("生成产物")
for artifact in result["artifacts"]:
    with st.expander(
        artifact["title"],
        expanded=artifact["kind"] == "prd_draft",
    ):
        st.markdown(artifact["content"])
```

- [ ] **Step 7: 运行首页文案与页面存在测试**

Run:

```powershell
pytest tests/test_ui_copy.py tests/test_streamlit_imports.py -q
```

Expected: PASS。

- [ ] **Step 8: 仅运行首页契约并提交**

Run:

```powershell
pytest tests/test_ui_copy.py::test_home_exposes_chinese_mode_and_file_controls -q
```

Expected: PASS。

```powershell
git add app/Home.py tests/test_ui_copy.py
git commit -m "feat: add Chinese multi-document workbench input"
```

## Task 8: 其他页面和标签中文化

**Files:**
- Modify: `app/pages/1_Knowledge_Base.py`
- Modify: `app/pages/2_Evaluation.py`
- Modify: `app/pages/3_Reports.py`
- Modify: `src/workbench/evaluation/scoring.py`
- Modify: `tests/test_ui_copy.py`
- Modify: `tests/test_evaluation.py`

- [ ] **Step 1: 写其他页面中文标题的失败测试**

在 `tests/test_ui_copy.py` 增加：

```python
def test_supporting_streamlit_pages_have_chinese_titles():
    expected = {
        "1_Knowledge_Base.py": "知识库",
        "2_Evaluation.py": "Agent 评测",
        "3_Reports.py": "项目报告",
    }
    for filename, title in expected.items():
        source = (ROOT / "app" / "pages" / filename).read_text(encoding="utf-8")
        assert title in source
```

Run:

```powershell
pytest tests/test_ui_copy.py::test_supporting_streamlit_pages_have_chinese_titles -q
```

Expected: FAIL，三个辅助页面标题仍为英文。

- [ ] **Step 2: 中文化知识库页面**

将标题改为：

```python
st.set_page_config(page_title="知识库", layout="wide")
st.title("知识库")
```

DataFrame 列重命名：

```python
display = pd.DataFrame(documents).rename(
    columns={
        "document_id": "文档 ID",
        "title": "标题",
        "doc_type": "类型",
        "content": "正文",
    }
)
st.dataframe(display, use_container_width=True)
```

- [ ] **Step 3: 中文化评测标签和页面**

在 `src/workbench/evaluation/scoring.py` 增加：

```python
BAD_CASE_LABEL_NAMES = {
    "retrieval_miss": "检索遗漏",
    "wrong_requirement_classification": "需求分类错误",
    "hallucinated_interface": "接口幻觉",
    "missing_boundary_case": "遗漏边界场景",
    "overly_coarse_task_breakdown": "任务拆解过粗",
    "weak_success_metric": "成功指标薄弱",
    "unsupported_assumption": "无依据假设",
}
```

将 `app/pages/2_Evaluation.py` 的页面控件改为：

```python
st.set_page_config(page_title="Agent 评测", layout="wide")
st.title("Agent 评测")
case = st.selectbox(
    "评测案例",
    cases,
    format_func=lambda item: item["title"],
)
st.caption(case["expected_focus"])

scores = {
    "requirement_understanding": st.slider("需求理解", 1, 5, 4),
    "retrieval_relevance": st.slider("检索相关性", 1, 5, 4),
    "task_decomposition_quality": st.slider("任务拆解质量", 1, 5, 4),
    "risk_identification": st.slider("风险识别", 1, 5, 4),
    "test_case_completeness": st.slider("测试用例完整性", 1, 5, 4),
    "prd_usefulness": st.slider("PRD 可用性", 1, 5, 4),
}
bad_cases = st.multiselect(
    "Bad Case 标签",
    BAD_CASE_LABELS,
    format_func=lambda label: BAD_CASE_LABEL_NAMES[label],
)
notes = st.text_area(
    "评测备注",
    value="记录下一版本需要完成的一项具体改进。",
)

if st.button("预览评分"):
    score = EvaluationScore(
        case_id=case["case_id"],
        workflow_version="v1",
        bad_case_labels=bad_cases,
        notes=notes,
        **scores,
    )
    st.json(score.model_dump())
    st.json(summarize_scores([score]))
```

内部标签继续保存英文值。

- [ ] **Step 4: 中文化报告页**

将 `app/pages/3_Reports.py` 改为：

```python
from __future__ import annotations

import streamlit as st


st.set_page_config(page_title="项目报告", layout="wide")
st.title("项目报告")

st.subheader("当前已实现")
st.markdown(
    """
- 支持中文需求与多份产品材料输入。
- 使用统一 Schema 输出需求卡、置信度和来源证据。
- 区分本地演示模式与 OpenAI-compatible 真实模型。
- 生成产品、研发、测试任务及中文 PRD 草稿。
"""
)

st.subheader("后续建设")
st.markdown(
    """
- 混合 RAG、重排、引用和检索评测。
- 状态化 Agent、失败恢复和人工确认。
- Benchmark、自动评测和 Bad Case 回归。
"""
)

st.subheader("面试叙事")
st.markdown(
    """
项目重点不是生成一段流畅文本，而是把真实产品材料转为有来源、
可校验、可继续评测的结构化输入。阶段 A 先解决中文输入、模型透明度
和证据契约，再用后续阶段验证 RAG 与 Agent 的效果。
"""
)
```

- [ ] **Step 5: 补充标签映射测试**

在 `tests/test_evaluation.py` 增加：

```python
from workbench.evaluation.scoring import BAD_CASE_LABEL_NAMES


def test_all_bad_case_labels_have_chinese_names():
    assert set(BAD_CASE_LABEL_NAMES) == set(BAD_CASE_LABELS)
    assert BAD_CASE_LABEL_NAMES["hallucinated_interface"] == "接口幻觉"
```

- [ ] **Step 6: 运行页面和评测测试**

Run:

```powershell
pytest tests/test_ui_copy.py tests/test_evaluation.py tests/test_streamlit_imports.py -q
```

Expected: PASS。

- [ ] **Step 7: 提交页面中文化**

```powershell
git add app/pages src/workbench/evaluation/scoring.py tests/test_ui_copy.py tests/test_evaluation.py
git commit -m "feat: localize supporting workbench pages"
```

## Task 9: README、运行配置和完整回归

**Files:**
- Modify: `README.md`
- Modify: `tests/test_docs.py`

- [ ] **Step 1: 写 README 中文模式说明失败测试**

在 `tests/test_docs.py` 增加：

```python
def test_readme_documents_model_modes_and_file_limits():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")

    assert "本地演示模式" in readme
    assert "OpenAI-compatible" in readme
    assert "OPENAI_API_KEY" in readme
    assert "TXT、Markdown、PDF、DOCX" in readme
    assert "单文件最大 10MB" in readme
    assert "扫描 PDF" in readme
```

- [ ] **Step 2: 运行文档测试并确认失败**

Run:

```powershell
pytest tests/test_docs.py -q
```

Expected: FAIL，README 仍为英文且缺少限制。

- [ ] **Step 3: 重写中文 README**

将 `README.md` 替换为：

````markdown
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
- 中文本地检索、任务拆解和文档产物。

## 安装

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python scripts/seed_data.py
```

## 启动

```powershell
streamlit run app/Home.py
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
streamlit run app/Home.py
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
````

- [ ] **Step 4: 运行文档测试和全量测试**

Run:

```powershell
pytest tests/test_docs.py -q
pytest -q
```

Expected: 全部 PASS。

- [ ] **Step 5: 检查依赖和差异**

Run:

```powershell
python -m compileall -q src app
git diff --check
git status --short
```

Expected: 编译成功；无空白错误；仅有阶段 A 文件和之前未提交的 `docs/jd_gap_analysis.md`。

- [ ] **Step 6: 提交 README**

```powershell
git add README.md tests/test_docs.py
git commit -m "docs: explain Chinese input and model modes"
```

## Task 10: Streamlit 浏览器验收

**Files:**
- No production file changes expected.
- Temporary screenshots must be stored outside the repository.

- [ ] **Step 1: 启动或复用 Streamlit**

检查 8501：

```powershell
Get-NetTCPConnection -LocalPort 8501 -State Listen -ErrorAction SilentlyContinue
```

若未运行：

```powershell
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS="false"
streamlit run app/Home.py --server.headless true --browser.gatherUsageStats false
```

若旧服务器仍运行，重启以加载新依赖和代码。

- [ ] **Step 2: 验证首页身份和基础健康**

使用 Browser 插件访问 `http://localhost:8501/`，检查：

- URL 和标题正确。
- 页面包含“AI Agent 产品研发工作台”。
- 无 Streamlit 异常覆盖层。
- 控制台无相关错误。
- 首屏无重叠、截断和空白。

- [ ] **Step 3: 执行中文纯文本流程**

操作：

1. 选择“本地演示模式”。
2. 输入标题“需求材料整理”。
3. 输入“运营人员希望上传需求文档，自动整理风险并生成测试用例。”
4. 点击“运行工作流”。

验证：

- 显示“当前结果来自：本地演示模式”。
- 用户角色为“运营人员”。
- 场景和指标为中文。
- 有来源证据、任务、风险和中文产物。

- [ ] **Step 4: 执行文件上传流程**

在仓库外创建临时 `feedback.md`：

```markdown
# 用户反馈
运营人员每天需要手动合并多个需求来源，平均耗时两小时。
```

上传后选择“用户反馈”，验证页面显示文件名、类型和字符数。运行工作流并确认来源证据包含 `feedback.md`。

- [ ] **Step 5: 验证错误不会覆盖成功结果**

1. 保留上一步成功结果。
2. 切换“OpenAI-compatible 模型”。
3. 在未设置 `OPENAI_API_KEY` 的环境点击运行。

验证：

- 显示需要 API Key 的中文错误。
- 上一次成功结果仍然存在。
- 页面不显示新的伪造 LLM 结果。

- [ ] **Step 6: 验证其他页面**

依次打开：

- 知识库
- Agent 评测
- 项目报告

检查页面标题、核心字段和内容均为中文，无异常。

- [ ] **Step 7: 最终验证**

Run:

```powershell
pytest -q
python -m compileall -q src app
git diff --check
git status --short
```

Expected:

- 所有测试通过。
- Python 编译通过。
- 无差异格式错误。
- 工作区只包含预期改动。

- [ ] **Step 8: 提交必要的浏览器修复**

如果浏览器验收发现问题，先写失败测试，再修复并提交：

```powershell
git add tests/test_ui_copy.py app/Home.py app/pages
git commit -m "fix: address stage A browser regression"
```

若无问题，不创建空提交。
