# 阶段 A：中文真实输入与结构化分析设计

日期：2026-07-09

## 目标

把当前英文规则 Demo 改造成可处理真实中文产品材料的基础工作流，为后续混合 RAG、状态化 Agent 和自动评测提供稳定输入与数据契约。

阶段 A 完成后，用户应能：

1. 粘贴中文需求或上传多份产品材料。
2. 明确标记材料类型。
3. 选择本地演示模式或 OpenAI-compatible 真实模型。
4. 获得中文结构化需求分析。
5. 查看字段置信度、来源证据和待确认问题。
6. 清楚区分真实模型结果和规则降级结果。

## 范围

### 包含

- Streamlit 全页面中文化。
- TXT、Markdown、PDF、DOCX 文本解析。
- 多材料输入与来源元数据。
- 中文 Mock 分析。
- OpenAI-compatible 模型调用。
- Pydantic 结构化输出和校验。
- 置信度、证据片段、事实/推断标记。
- 明确的模型模式和错误状态。
- 中文种子知识与中文评测样例。
- 对新增行为的自动化测试。

### 不包含

- OCR 或扫描 PDF 识别。
- Embedding、混合检索和重排。
- LangGraph、MCP、Memory 或 Multi-Agent。
- 自动评测与 Benchmark。
- 用户登录、权限、多租户和云部署。

这些能力分别属于后续 RAG、Agent 和评测阶段。

## 设计原则

1. **来源优先**：每个关键字段尽量绑定原文证据。
2. **模式透明**：Mock 与真实模型不能混淆。
3. **结构稳定**：后续模块只依赖 Pydantic 模型，不解析自由文本。
4. **失败可见**：缺少密钥、解析失败和模型格式错误必须明确展示。
5. **向后兼容**：保留纯文本输入，现有工作流仍可通过 `RequirementInput.content` 使用。
6. **控制范围**：阶段 A 不提前引入 Agent 编排和向量库。

## 用户流程

1. 用户进入首页。
2. 选择模型模式：
   - 本地演示模式
   - OpenAI-compatible 模型
3. 输入需求标题。
4. 粘贴需求正文，可选上传最多 5 个文件。
5. 为每个上传文件选择材料类型：
   - 用户反馈
   - PRD
   - 接口文档
   - 事故复盘
6. 系统解析文件并展示文件名、类型和字符数。
7. 用户运行分析。
8. 系统展示：
   - 分析模式
   - 需求类型
   - 用户角色
   - 使用场景
   - 痛点
   - 期望结果
   - 成功指标
   - 验收条件
   - 待确认问题
   - 总体置信度
   - 字段证据
9. 解析或模型调用失败时，页面展示具体错误和处理建议，不生成伪结果。

## 架构

### 文档解析层

新增 `workbench.ingestion` 包：

```text
src/workbench/ingestion/
  __init__.py
  parsers.py
```

职责：

- 根据扩展名选择解析器。
- 将上传字节转换为纯文本。
- 清理空白和不可见字符。
- 验证文件数量、大小和解析结果。
- 返回统一的 `SourceDocument`。

解析实现：

- TXT/Markdown：UTF-8 优先，必要时尝试 UTF-8 BOM。
- PDF：`pypdf`，按页提取文本并保留页码来源。
- DOCX：`python-docx`，按段落提取文本。

限制：

- 最多 5 个文件。
- 单文件最大 10MB。
- 空文件、无文本 PDF、损坏文件和不支持格式返回中文错误。

### 领域模型

新增：

```python
class SourceDocument(BaseModel):
    document_id: str
    filename: str
    source_type: Literal[
        "user_feedback",
        "prd",
        "api_document",
        "postmortem",
    ]
    content: str


class EvidenceSpan(BaseModel):
    field_name: str
    source_name: str
    quote: str
    location: str | None = None


class RequirementAnalysis(BaseModel):
    ...
    confidence: float
    evidence_spans: list[EvidenceSpan]
    inference_notes: list[str]
    analysis_mode: Literal["mock", "llm"]
```

`RequirementInput` 增加：

```python
source_documents: list[SourceDocument] = Field(default_factory=list)
```

`content` 继续作为用户直接粘贴的主输入。分析器将主输入与上传材料组合成有明确来源标签的上下文。

### LLM Provider

保留 `LLMProvider.complete(prompt) -> str`，避免阶段 A 扩大接口。

调整：

- `MockLLMProvider` 返回符合 Schema 的中文 JSON。
- `OpenAICompatibleProvider` 使用环境变量：
  - `OPENAI_API_KEY`
  - `OPENAI_BASE_URL`
  - `OPENAI_MODEL`
- 请求明确要求仅输出 JSON。
- HTTP 超时默认 30 秒。
- 非 2xx、超时或响应结构错误转换为可展示的领域错误。

不进行静默自动降级。用户选择真实模型后，失败即展示错误；用户可主动切换回本地演示模式。

JSON 中面向用户的文本字段使用中文；`category`、`source_type` 和
`analysis_mode` 等内部枚举继续使用既有英文稳定值，页面通过映射显示中文。

### 需求分析器

`RequirementAnalyzer` 负责：

1. 构建中文结构化 Prompt。
2. 调用 Provider。
3. 从 Markdown 代码块或纯文本中提取 JSON。
4. 使用 `RequirementAnalysis` 校验。
5. 验证证据引用：
   - 引用不能为空。
   - `source_name` 必须来自输入来源。
   - 引用必须能在对应正文中找到。
6. 校验失败时返回明确错误，不补造字段。

Mock 模式使用确定性中文规则生成同一 Schema，保证离线演示和测试稳定。

### Streamlit 页面

首页使用紧凑的工作台布局：

- 顶部：标题、模型模式、当前模式状态。
- 左侧：标题、正文、文件上传、材料类型。
- 右侧：已解析文件列表和解析状态。
- 主结果区：需求卡、证据、任务、检索、工具调用和产物。

其他页面：

- `知识库`
- `评测`
- `项目报告`

内部枚举继续使用英文值以保持代码稳定，页面显示使用中文映射。

## 数据流

```text
粘贴文本/上传文件
        |
        v
文档解析与验证
        |
        v
SourceDocument[]
        |
        v
RequirementInput
        |
        v
中文结构化 Prompt
        |
        v
Mock 或真实 LLM
        |
        v
JSON 提取与 Pydantic 校验
        |
        v
证据引用验证
        |
        v
RequirementAnalysis
        |
        v
现有工作流与中文结果展示
```

## 错误处理

### 文件错误

- 不支持格式：显示支持的扩展名。
- 超过 10MB：拒绝该文件。
- 超过 5 个文件：拒绝运行。
- PDF 无文本：提示可能是扫描件，阶段 A 不支持 OCR。
- DOCX/PDF 损坏：显示文件名和解析失败原因。

### 模型错误

- 未设置 API Key：阻止真实模型运行。
- 超时：显示超时，不切换到 Mock。
- HTTP 错误：显示状态类别，不展示密钥和完整响应。
- JSON 不合法：尝试一次代码块提取；仍失败则报错。
- Schema 不合法：展示缺失或非法字段。
- 证据不合法：拒绝该分析结果。

### UI 状态

- 运行期间禁用重复提交。
- 失败不覆盖上一次成功结果。
- 页面明确显示结果来自 Mock 或真实 LLM。

## 中文化

需要中文化：

- 四个 Streamlit 页面。
- 默认示例。
- 需求分析、任务、风险和产物。
- 知识库种子数据。
- 评测案例和标签显示。
- README 快速开始与演示流程。

内部标识、枚举和数据库字段保持英文，避免无收益迁移。

## 测试设计

使用 TDD，新增测试先失败再实现。

### 文档解析

- TXT UTF-8 正常解析。
- Markdown 正常解析。
- DOCX 正常解析。
- 文本 PDF 正常解析。
- 无文本 PDF 返回明确错误。
- 不支持格式、空文件、超限文件返回明确错误。

### 结构化分析

- 中文反馈抽取正确角色、场景和指标。
- 多来源输入进入 Prompt。
- Mock 返回有效 `RequirementAnalysis`。
- 代码块 JSON 可解析。
- 非法 JSON 和非法 Schema 报错。
- 不存在于来源中的证据被拒绝。
- 真实模式缺少密钥时报错。

### UI 与回归

- 所有页面文件可导入。
- 关键中文文案存在。
- 模式选择和文件上传控件存在。
- 现有工作流测试保持通过。

### 浏览器验收

目标流程：

```text
首页加载
-> 选择本地演示模式
-> 输入中文需求并上传文件
-> 运行工作流
-> 显示中文需求卡、证据和 Mock 模式标识
```

检查：

- 页面不是空白。
- 无 Streamlit 异常。
- 控件无重叠和文本截断。
- 上传文件状态清晰。
- 结果区中文可读。
- 控制台无相关错误。

## 依赖

新增运行依赖：

- `pypdf`
- `python-docx`

不新增 LangChain、LangGraph、向量数据库或前端框架。

## 验收标准

1. 全部页面和默认结果为中文。
2. TXT、Markdown、PDF、DOCX 均有自动化解析测试。
3. 最多 5 个文件、单文件 10MB 限制生效。
4. 中文输入不再默认识别为 `buyer / product workflow`。
5. 分析结果包含置信度、证据和推断说明。
6. Mock 与真实模型模式在页面明确标识。
7. 真实模型缺少密钥时不运行、不静默降级。
8. 失败不覆盖上一次成功结果。
9. 所有新增测试和现有 13 个测试通过。
10. 通过浏览器完成一次中文输入和文件上传流程。

## 后续兼容

阶段 B 的 RAG 可直接消费 `SourceDocument`。

阶段 C 的状态化 Agent 可直接消费 `RequirementInput` 和 `RequirementAnalysis`，无需重新设计输入和分析契约。

阶段 D 的 Benchmark 可使用本阶段的 Schema、证据和错误类型作为金标与自动指标基础。
