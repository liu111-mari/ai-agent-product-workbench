from __future__ import annotations

import json
from pathlib import Path

from workbench.storage.database import connect, initialize_database


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "workbench.db"


def load_json(path: Path) -> list[dict[str, str]]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    initialize_database(DB_PATH)
    documents = load_json(ROOT / "data" / "seed" / "knowledge_documents.json")
    cases = load_json(ROOT / "data" / "seed" / "evaluation_cases.json")
    with connect(DB_PATH) as connection:
        connection.executemany(
            """
            INSERT OR REPLACE INTO knowledge_documents (document_id, title, doc_type, content)
            VALUES (:document_id, :title, :doc_type, :content)
            """,
            documents,
        )
        connection.executemany(
            """
            INSERT OR REPLACE INTO evaluation_cases (case_id, title, input_text, expected_focus)
            VALUES (:case_id, :title, :input_text, :expected_focus)
            """,
            cases,
        )
    print(f"Seeded {len(documents)} documents and {len(cases)} evaluation cases into {DB_PATH}")


if __name__ == "__main__":
    main()
