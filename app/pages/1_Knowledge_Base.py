from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
documents = json.loads((ROOT / "data" / "seed" / "knowledge_documents.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Knowledge Base", layout="wide")
st.title("Knowledge Base")
st.dataframe(pd.DataFrame(documents), use_container_width=True)
