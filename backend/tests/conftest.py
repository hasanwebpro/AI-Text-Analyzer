"""Shared fixtures. Synthetic texts are generated so tests are fast and independent of the Kaggle file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SHORT_WORDS = ["the", "and", "cat", "run", "big", "red", "sun", "day", "old", "man", "see", "now", "but", "get"]
LONG_WORDS = ["comprehensive", "significant", "furthermore", "demonstrates", "methodology", "approximately"]


def make_text(rng: np.random.Generator, n_sentences: int, sent_len: tuple[int, int], long_p: float, comma_p: float) -> str:
    sentences = []
    for _ in range(n_sentences):
        length = int(rng.integers(sent_len[0], sent_len[1] + 1))
        words = [
            str(rng.choice(LONG_WORDS)) if rng.random() < long_p else str(rng.choice(SHORT_WORDS)) + str(rng.integers(0, 40))
            for _ in range(length)
        ]
        for i in range(1, len(words) - 1):
            if rng.random() < comma_p:
                words[i] += ","
        sentences.append(" ".join(words).capitalize() + ".")
    return " ".join(sentences)


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    """120 'human' texts (uneven sentences, more commas) and 120 'AI' texts (steady, longer words)."""
    rng = np.random.default_rng(2026)
    rows = []
    for _ in range(120):
        rows.append({"Text": make_text(rng, 6, (3, 25), 0.05, 0.25), "Author": "Human"})
    for _ in range(120):
        rows.append({"Text": make_text(rng, 6, (11, 15), 0.30, 0.05), "Author": "AI"})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=1).reset_index(drop=True)


@pytest.fixture(scope="session")
def model_file(tmp_path_factory, synthetic_df) -> Path:
    """A real model.json (with its model.joblib next to it) trained on the synthetic corpus: fast and deterministic."""
    from app.training.runner import run_training

    root = tmp_path_factory.mktemp("model")
    csv = root / "corpus.csv"
    synthetic_df.to_csv(csv, index=False)
    out = root / "model.json"
    run_training(csv, out, seed=42, test_size=0.2, min_words=20, boost_iterations=60)
    return out


@pytest.fixture(scope="session")
def llmgen_file(tmp_path_factory) -> Path:
    """A small parquet file shaped like the llm-generated-texts dataset: three kinds of writing, 60 prompts each, texts of about 50 words."""
    models = ["GPT4 Turbo 2024-04-09", "GPT4 Omni", "Claude 3 Opus", "Llama3 70B", "Command R+", "YandexGPT 3 Pro", "GigaChat Pro"]
    rng = np.random.default_rng(7)
    rows = []
    for domain in ("essay", "reuters", "wp"):
        for i in range(60):
            human = make_text(rng, 4, (3, 25), 0.05, 0.25)
            row = {"dataset_name": domain, "id": i + 1, "prompt": f"Write about {domain} {i}", "human": human}
            row.update({model: make_text(rng, 4, (11, 15), 0.30, 0.05) for model in models})
            rows.append(row)
    path = tmp_path_factory.mktemp("llmgen") / "train-00000-of-00001.parquet"
    pd.DataFrame(rows).to_parquet(path)
    return path


@pytest.fixture(scope="session")
def human_like_text() -> str:
    return make_text(np.random.default_rng(101), 6, (3, 25), 0.05, 0.25)


@pytest.fixture(scope="session")
def ai_like_text() -> str:
    return make_text(np.random.default_rng(202), 6, (11, 15), 0.30, 0.05)


def _build_pdf(pages: list[str]) -> bytes:
    """A minimal, valid PDF with one line of text per page (empty string = a page with no text, like a scan)."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode() if text else b""
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {5 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 3 0 R >> >> >>".encode()
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return bytes(out)


def _build_docx(paragraphs: list[str], table: list[list[str]] | None = None) -> bytes:
    import io

    from docx import Document

    doc = Document()
    for text in paragraphs[:1]:
        doc.add_paragraph(text)
    if table:
        t = doc.add_table(rows=len(table), cols=len(table[0]))
        for r, row in enumerate(table):
            for c, cell in enumerate(row):
                t.cell(r, c).text = cell
    for text in paragraphs[1:]:
        doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def make_pdf():
    return _build_pdf


@pytest.fixture(scope="session")
def make_docx():
    return _build_docx
