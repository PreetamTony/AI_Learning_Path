from __future__ import annotations

import cgi
import html
import json
import math
import mimetypes
import os
import re
import socketserver
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
STORAGE_DIR = ROOT / "storage"
INDEX_PATH = STORAGE_DIR / "index.json"
STATIC_DIR = ROOT / "static"
DOCS_DIR = STORAGE_DIR / "documents"
ENV_PATH = ROOT / ".env"

DEFAULT_MODEL = "llama-3.3-70b-versatile"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

CHUNK_WORDS = 260
CHUNK_OVERLAP = 55
TOP_K = 5

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-']*")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "more", "not", "of", "on", "or", "our", "she", "should", "so", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "was", "we", "were", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your",
}


@dataclass
class Chunk:
    id: str
    source: str
    chunk_index: int
    text: str
    tokens: list[str]
    term_freq: dict[str, int]
    created_at: float


class RagIndex:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self.doc_freq: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.norms: dict[str, float] = {}

    def load(self) -> None:
        if not INDEX_PATH.exists():
            self.rebuild_stats()
            return
        data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        self.chunks = [Chunk(**chunk) for chunk in data.get("chunks", [])]
        self.rebuild_stats()

    def save(self) -> None:
        STORAGE_DIR.mkdir(exist_ok=True)
        payload = {"chunks": [asdict(chunk) for chunk in self.chunks]}
        INDEX_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_document(self, source: str, text: str) -> int:
        clean = normalize_text(text)
        pieces = split_chunks(clean)
        timestamp = time.time()
        safe_source = source.strip() or "Untitled"
        existing = [chunk for chunk in self.chunks if chunk.source == safe_source]
        start = max((chunk.chunk_index for chunk in existing), default=-1) + 1
        new_chunks: list[Chunk] = []

        for offset, piece in enumerate(pieces):
            tokens = tokenize(piece)
            if len(tokens) < 8:
                continue
            chunk_index = start + offset
            chunk_id = f"{slugify(safe_source)}-{chunk_index}-{int(timestamp)}"
            new_chunks.append(
                Chunk(
                    id=chunk_id,
                    source=safe_source,
                    chunk_index=chunk_index,
                    text=piece,
                    tokens=tokens,
                    term_freq=dict(Counter(tokens)),
                    created_at=timestamp,
                )
            )

        self.chunks.extend(new_chunks)
        self.rebuild_stats()
        self.save()
        return len(new_chunks)

    def clear(self) -> None:
        self.chunks = []
        self.rebuild_stats()
        self.save()

    def rebuild_stats(self) -> None:
        df: dict[str, int] = defaultdict(int)
        for chunk in self.chunks:
            for token in set(chunk.tokens):
                df[token] += 1
        self.doc_freq = dict(df)
        total = max(len(self.chunks), 1)
        self.idf = {term: math.log((total + 1) / (freq + 1)) + 1 for term, freq in self.doc_freq.items()}
        self.norms = {chunk.id: vector_norm(chunk.term_freq, self.idf) for chunk in self.chunks}

    def search(self, query: str, top_k: int = TOP_K) -> list[dict[str, Any]]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        q_tf = Counter(q_tokens)
        q_norm = vector_norm(q_tf, self.idf)
        results: list[tuple[float, Chunk]] = []
        q_set = set(q_tokens)

        for chunk in self.chunks:
            cosine = cosine_similarity(q_tf, q_norm, chunk.term_freq, self.norms.get(chunk.id, 0.0), self.idf)
            overlap = len(q_set & set(chunk.tokens)) / max(len(q_set), 1)
            score = (0.82 * cosine) + (0.18 * overlap)
            if score > 0:
                results.append((score, chunk))

        results.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "score": round(score, 4),
                "id": chunk.id,
                "source": chunk.source,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "snippet": make_snippet(chunk.text, q_tokens),
            }
            for score, chunk in results[:top_k]
        ]


INDEX = RagIndex()


def load_env() -> None:
    if not ENV_PATH.exists():
        return
    for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text) if token.lower() not in STOPWORDS and len(token) > 1]


def normalize_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<script[\s\S]*?</script>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_chunks(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(CHUNK_WORDS - CHUNK_OVERLAP, 1)
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + CHUNK_WORDS]).strip()
        if piece:
            chunks.append(piece)
        if start + CHUNK_WORDS >= len(words):
            break
    return chunks


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug[:60] or "doc"


def vector_norm(tf: dict[str, int] | Counter[str], idf: dict[str, float]) -> float:
    total = 0.0
    for term, freq in tf.items():
        weight = (1 + math.log(freq)) * idf.get(term, 1.0)
        total += weight * weight
    return math.sqrt(total)


def cosine_similarity(
    q_tf: dict[str, int] | Counter[str],
    q_norm: float,
    d_tf: dict[str, int],
    d_norm: float,
    idf: dict[str, float],
) -> float:
    if q_norm == 0 or d_norm == 0:
        return 0.0
    dot = 0.0
    for term, q_freq in q_tf.items():
        d_freq = d_tf.get(term)
        if not d_freq:
            continue
        q_weight = (1 + math.log(q_freq)) * idf.get(term, 1.0)
        d_weight = (1 + math.log(d_freq)) * idf.get(term, 1.0)
        dot += q_weight * d_weight
    return dot / (q_norm * d_norm)


def make_snippet(text: str, q_tokens: list[str], radius: int = 180) -> str:
    lowered = text.lower()
    positions = [lowered.find(token) for token in q_tokens if lowered.find(token) >= 0]
    if not positions:
        return text[:360] + ("..." if len(text) > 360 else "")
    center = min(positions)
    start = max(center - radius, 0)
    end = min(center + radius, len(text))
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def read_text_upload(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise ValueError("PDF support needs pypdf. Run: python3 -m pip install pypdf") from exc
        temp = DOCS_DIR / f"upload-{int(time.time() * 1000)}.pdf"
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        temp.write_bytes(content)
        reader = PdfReader(str(temp))
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def call_groq(messages: list[dict[str, str]], temperature: float = 0.2) -> dict[str, Any]:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to .env or your shell environment.")

    payload = {
        "model": os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": 900,
    }
    request = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "RAGChatbot/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Groq API error {exc.code}: {body}") from exc


def build_answer(question: str, history: list[dict[str, str]]) -> dict[str, Any]:

    results = INDEX.search(question, TOP_K)
    trimmed_history = history[-8:] if isinstance(history, list) else []
    if not results:
        # No knowledge base, fallback to LLM only
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful AI assistant. Answer the user's question as best as you can. "
                    "If you don't know, say so."
                ),
            }
        ]
        for item in trimmed_history:
            role = item.get("role")
            content = item.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content[:1800]})
        messages.append({"role": "user", "content": question})
        response = call_groq(messages)
        answer = response["choices"][0]["message"]["content"].strip()
        return {"answer": answer, "sources": []}

    context = "\n\n".join(
        f"[Source {i + 1}: {item['source']} | chunk {item['chunk_index']} | score {item['score']}]\n{item['text']}"
        for i, item in enumerate(results)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise RAG chatbot. Answer only from the provided context. "
                "If the context is insufficient, say what is missing. Cite sources inline as "
                "[Source 1], [Source 2], etc. Be clear, helpful, and concise."
            ),
        }
    ]
    for item in trimmed_history:
        role = item.get("role")
        content = item.get("content", "")
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:1800]})
    messages.append(
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        }
    )

    response = call_groq(messages)
    answer = response["choices"][0]["message"]["content"].strip()
    return {"answer": answer, "sources": results}


class Handler(BaseHTTPRequestHandler):
    server_version = "RAGChatbot/1.0"

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            self.serve_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return
        if self.path.startswith("/api/status"):
            self.send_json(
                {
                    "chunks": len(INDEX.chunks),
                    "documents": sorted({chunk.source for chunk in INDEX.chunks}),
                    "model": os.getenv("GROQ_MODEL", DEFAULT_MODEL),
                    "has_key": bool(os.getenv("GROQ_API_KEY")),
                }
            )
            return
        if self.path.startswith("/static/"):
            target = STATIC_DIR / self.path.removeprefix("/static/")
            self.serve_file(target)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        try:
            if self.path == "/api/chat":
                payload = self.read_json()
                question = str(payload.get("question", "")).strip()
                if not question:
                    self.send_json({"error": "Question is required."}, HTTPStatus.BAD_REQUEST)
                    return
                result = build_answer(question, payload.get("history", []))
                self.send_json(result)
                return

            if self.path == "/api/ingest-text":
                payload = self.read_json()
                title = str(payload.get("title", "Pasted note")).strip() or "Pasted note"
                text = str(payload.get("text", "")).strip()
                if not text:
                    self.send_json({"error": "Text is required."}, HTTPStatus.BAD_REQUEST)
                    return
                count = INDEX.add_document(title, text)
                self.send_json({"chunks_added": count, "chunks_total": len(INDEX.chunks)})
                return

            if self.path == "/api/upload":
                self.handle_upload()
                return

            if self.path == "/api/clear":
                INDEX.clear()
                self.send_json({"ok": True, "chunks_total": 0})
                return

            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            traceback.print_exc()
            self.send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def handle_upload(self) -> None:
        ctype, pdict = cgi.parse_header(self.headers.get("content-type", ""))
        if ctype != "multipart/form-data":
            self.send_json({"error": "multipart/form-data is required."}, HTTPStatus.BAD_REQUEST)
            return
        pdict["boundary"] = bytes(pdict["boundary"], "utf-8")
        form = cgi.FieldStorage(fp=self.rfile, headers=self.headers, environ={"REQUEST_METHOD": "POST"})
        field = form["file"] if "file" in form else None
        if field is None or not getattr(field, "filename", ""):
            self.send_json({"error": "File is required."}, HTTPStatus.BAD_REQUEST)
            return
        content = field.file.read()
        filename = Path(field.filename).name
        text = read_text_upload(filename, content)
        count = INDEX.add_document(filename, text)
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        (DOCS_DIR / filename).write_bytes(content)
        self.send_json({"filename": filename, "chunks_added": count, "chunks_total": len(INDEX.chunks)})

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8") or "{}")

    def serve_file(self, path: Path, content_type: str | None = None) -> None:
        if not path.exists() or not path.is_file() or ROOT not in path.resolve().parents:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        if content_type is None:
            content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def main() -> None:
    load_env()
    STORAGE_DIR.mkdir(exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX.load()

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    with socketserver.ThreadingTCPServer((host, port), Handler) as httpd:
        httpd.allow_reuse_address = True
        print(f"RAG chatbot running at http://{host}:{port}")
        print(f"Indexed chunks: {len(INDEX.chunks)}")
        httpd.serve_forever()


if __name__ == "__main__":
    main()
static/app.js
