class WorkbenchError(RuntimeError):
    """Base error that can be shown safely in the UI."""


class DocumentParseError(WorkbenchError):
    """Raised when an uploaded document cannot be parsed."""


class ProviderError(WorkbenchError):
    """Raised when an LLM provider cannot return a usable response."""


class AnalysisError(WorkbenchError):
    """Raised when model output cannot be validated as requirement analysis."""
