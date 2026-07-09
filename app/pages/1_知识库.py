from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
documents = json.loads((ROOT / "data" / "seed" / "knowledge_documents.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="知识库", layout="wide")
st.title("知识库")
display = pd.DataFrame(documents).rename(
    columns={
        "document_id": "文档 ID",
        "title": "标题",
        "doc_type": "类型",
        "content": "正文",
    }
)
st.dataframe(display, use_container_width=True)
