from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.core import Retriever, Store, parse_document, split_text
from app.main import create_app
from evaluation.benchmark import run


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / "test.sqlite")
        self.store.add("backup.txt", b"Database backups run every hour. Recovery target is four hours.")
        self.store.add("expenses.txt", b"Expense claims require a signed manager approval.")

    def tearDown(self):
        self.temp.cleanup()

    def test_split_overlap(self):
        self.assertEqual(list(split_text("one two three four five six", 4, 2)),
                         ["one two three four", "three four five six"])

    def test_duplicate_detection(self):
        result = self.store.add("copy.txt", b"Database backups run every hour. Recovery target is four hours.")
        self.assertTrue(result["duplicate"])
        self.assertEqual(len(self.store.documents()), 2)

    def test_all_retrieval_modes(self):
        for mode in ("keyword", "vector", "hybrid"):
            with self.subTest(mode=mode):
                hits = Retriever().search("When do backups run?", self.store.chunks(), mode, 2)
                self.assertEqual(hits[0]["filename"], "backup.txt")

    def test_cited_extractive_answer(self):
        result = Retriever().answer("What is the backup recovery target?", self.store.chunks())
        self.assertEqual(result["status"], "answered")
        self.assertIn("[1]", result["answer"])
        self.assertIn("four hours", result["answer"])

    def test_abstention(self):
        result = Retriever().answer("Jupiter orbital eccentricity", self.store.chunks())
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["sources"], [])

    def test_scope(self):
        doc_id = next(d["id"] for d in self.store.documents() if d["filename"] == "expenses.txt")
        self.assertEqual(self.store.chunks([doc_id])[0].filename, "expenses.txt")
        self.assertEqual(self.store.chunks([]), [])

    def test_delete_cascades(self):
        did = self.store.documents()[0]["id"]
        self.assertTrue(self.store.delete(did))
        self.assertFalse(self.store.delete(did))
        self.assertFalse(self.store.chunks([did]))

    def test_docx_parse(self):
        doc = Document()
        doc.add_paragraph("A sample Word document.")
        buffer = io.BytesIO()
        doc.save(buffer)
        self.assertIn("sample Word", parse_document("file.docx", buffer.getvalue())[0][1])

    def test_pdf_no_text(self):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        buffer = io.BytesIO()
        writer.write(buffer)
        with self.assertRaisesRegex(ValueError, "No readable text"):
            parse_document("empty.pdf", buffer.getvalue())

    def test_unsupported_document(self):
        with self.assertRaisesRegex(ValueError, "Supported files"):
            parse_document("bad.exe", b"Hello")

    def test_llm_valid_citations(self):
        from unittest.mock import Mock
        ollama = Mock()
        ollama.chat.return_value = "Backups run every hour [1]."
        result = Retriever(ollama, answer_mode="ollama").answer("backups", self.store.chunks())
        self.assertEqual(result["status"], "answered")
        self.assertIn("[1]", result["answer"])

    def test_ollama_embedding_adapter(self):
        from unittest.mock import Mock, patch
        from app.core import Ollama
        response = Mock()
        response.json.return_value = {"embeddings": [[1.0, 0.0], [0.0, 1.0]]}
        client = Ollama("http://localhost:11434", "test-embedding", "test-chat")
        with patch("app.core.httpx.post", return_value=response) as post:
            vectors = client.embed(["alpha", "beta"])
            self.assertEqual(vectors.shape, (2, 2))
            self.assertEqual(client.embed(["alpha"]).tolist(), [[1.0, 0.0]])
            self.assertEqual(post.call_count, 1)

    def test_weak_overlap_abstains(self):
        result = Retriever().answer("What is the teleportation mechanism for database?", self.store.chunks())
        self.assertEqual(result["status"], "insufficient_evidence")

    def test_llm_invalid_citations_abstain(self):
        from unittest.mock import Mock
        ollama = Mock()
        ollama.chat.return_value = "Unsupported answer [99]"
        result = Retriever(ollama, answer_mode="ollama").answer("backups", self.store.chunks())
        self.assertEqual(result["status"], "insufficient_evidence")


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.client = TestClient(create_app(Path(self.temp.name) / "api.sqlite", Retriever()))

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def test_home_and_status(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/status").json()["documents"], 0)

    def test_api_ingest_query_delete(self):
        r = self.client.post("/api/documents", files={"file": ("policy.txt", b"Travel reimbursement limit is 800 rupees.", "text/plain")})
        self.assertEqual(r.status_code, 201)
        did = r.json()["id"]
        result = self.client.post("/api/query", json={"question":"What is the travel reimbursement limit?", "document_ids":[did]}).json()
        self.assertIn("800 rupees", result["answer"])
        self.assertEqual(result["sources"][0]["doc_id"], did)
        self.assertEqual(self.client.delete("/api/documents/" + did).status_code, 200)
        self.assertEqual(self.client.get("/api/documents").json(), [])

    def test_reject_unsupported_upload_and_empty_query(self):
        self.assertEqual(self.client.post("/api/documents", files={"file": ("script.exe", b"hello")}).status_code, 400)
        self.assertEqual(self.client.post("/api/query", json={"question":"  "}).status_code, 400)

    def test_demo_idempotent(self):
        self.assertEqual(self.client.post("/api/demo").status_code, 200)
        self.assertEqual(self.client.get("/api/status").json()["documents"], 12)
        result = self.client.post("/api/demo").json()
        self.assertTrue(all(row["duplicate"] for row in result))


class EvaluationTests(unittest.TestCase):
    def test_dataset_and_metrics(self):
        result = run()
        self.assertEqual(result["documents"], 12)
        self.assertEqual(result["strategies"]["hybrid"]["metrics"]["queries"], 42)
        for strategy in result["strategies"].values():
            self.assertGreaterEqual(strategy["metrics"]["recall_at_k"], 0)
            self.assertLessEqual(strategy["metrics"]["recall_at_k"], 1)


if __name__ == "__main__":
    unittest.main()
