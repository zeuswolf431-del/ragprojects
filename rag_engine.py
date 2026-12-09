"""
RAG Engine - From Scratch Implementation
========================================
- PDF text extraction with pypdf
- Recursive character text splitting
- Embeddings with sentence-transformers (all-MiniLM-L6-v2)
- Vector store with pure NumPy (cosine similarity)  ← no FAISS needed
- Generation via Groq (API) or Ollama (local)
"""

import os
import re
import numpy as np
from typing import List, Tuple, Optional
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import requests
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
CHUNK_SIZE = 800          # characters
CHUNK_OVERLAP = 150
TOP_K = 4                 # number of chunks to retrieve
MAX_CONTEXT_CHARS = 3500  # limit context sent to LLM


class RAGEngine:
    def __init__(self):
        print("Loading embedding model... (first time may take a minute)")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.dimension = self.embedder.get_sentence_embedding_dimension()
        self.embeddings: Optional[np.ndarray] = None   # shape (n_chunks, dim)
        self.chunks: List[str] = []
        self.metadata: List[dict] = []                 # page numbers etc.
        self.pdf_name: str = ""

    # ------------------------------------------------------------------
    # 1. PDF Loading
    # ------------------------------------------------------------------
    def load_pdf(self, file_path: str) -> List[Tuple[int, str]]:
        """Extract text from every page of a PDF."""
        reader = PdfReader(file_path)
        pages_text = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            # Clean excessive whitespace
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                pages_text.append((i + 1, text))  # 1-based page number
        self.pdf_name = os.path.basename(file_path)
        return pages_text

    # ------------------------------------------------------------------
    # 2. Chunking (simple recursive character splitter)
    # ------------------------------------------------------------------
    def chunk_text(self, pages_text: List[Tuple[int, str]]) -> None:
        """Split pages into overlapping chunks and keep page metadata."""
        self.chunks = []
        self.metadata = []

        for page_num, text in pages_text:
            start = 0
            while start < len(text):
                end = start + CHUNK_SIZE
                chunk = text[start:end].strip()
                if len(chunk) > 50:  # ignore tiny fragments
                    self.chunks.append(chunk)
                    self.metadata.append({"page": page_num, "source": self.pdf_name})
                start += CHUNK_SIZE - CHUNK_OVERLAP

        print(f"Created {len(self.chunks)} chunks from {self.pdf_name}")

    # ------------------------------------------------------------------
    # 3. Embeddings (pure NumPy – no FAISS)
    # ------------------------------------------------------------------
    def build_index(self) -> None:
        """Embed all chunks and store the matrix for cosine similarity."""
        if not self.chunks:
            raise ValueError("No chunks to index. Load a PDF first.")

        embeddings = self.embedder.encode(
            self.chunks,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2-normalized → cosine = dot product
        )
        self.embeddings = embeddings.astype("float32")
        print(f"Embedded {len(self.chunks)} chunks  (shape {self.embeddings.shape})")

    def process_pdf(self, file_path: str) -> dict:
        """Full pipeline: load → chunk → embed."""
        pages = self.load_pdf(file_path)
        if not pages:
            return {"success": False, "error": "No extractable text found in PDF."}

        self.chunk_text(pages)
        self.build_index()
        return {
            "success": True,
            "pages": len(pages),
            "chunks": len(self.chunks),
            "filename": self.pdf_name,
        }

    # ------------------------------------------------------------------
    # 4. Retrieval with pure NumPy cosine similarity
    # ------------------------------------------------------------------
    def retrieve(self, query: str, top_k: int = TOP_K) -> List[Tuple[str, dict, float]]:
        """Return top-k most similar chunks with metadata and score."""
        if self.embeddings is None or len(self.chunks) == 0:
            return []

        q_emb = self.embedder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")                                          # (1, dim)

        # Cosine similarity = dot product of normalized vectors
        scores = np.dot(self.embeddings, q_emb.T).flatten()          # (n_chunks,)

        # Get top-k indices (highest scores first)
        top_indices = np.argsort(scores)[::-1][: min(top_k, len(scores))]

        results = []
        for idx in top_indices:
            results.append((self.chunks[idx], self.metadata[idx], float(scores[idx])))
        return results

    # ------------------------------------------------------------------
    # 5. Generation (Groq or Ollama)
    # ------------------------------------------------------------------
    def _call_groq(self, prompt: str) -> str:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set")

        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": "llama-3.1-8b-instant",
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant that answers questions strictly "
                        "based on the provided context from a PDF document. "
                        "If the answer is not in the context, say so clearly. "
                        "Cite page numbers when possible. Be concise and accurate."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1024,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def _call_ollama(self, prompt: str) -> str:
        base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3.2")
        url = f"{base}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2, "num_predict": 1024},
        }
        resp = requests.post(url, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    def generate_answer(self, query: str) -> dict:
        """Retrieve relevant chunks and generate an answer."""
        retrieved = self.retrieve(query)
        if not retrieved:
            return {
                "answer": "No document has been loaded yet, or no relevant information was found.",
                "sources": [],
            }

        # Build context
        context_parts = []
        sources = []
        total_chars = 0
        for chunk, meta, score in retrieved:
            if total_chars + len(chunk) > MAX_CONTEXT_CHARS:
                break
            page = meta.get("page", "?")
            context_parts.append(f"[Page {page}]\n{chunk}")
            sources.append(
                {
                    "page": page,
                    "score": round(score, 3),
                    "preview": chunk[:180] + ("..." if len(chunk) > 180 else ""),
                }
            )
            total_chars += len(chunk)

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""Use the following context extracted from a PDF to answer the question.
If the answer cannot be found in the context, reply: "I could not find this information in the document."

CONTEXT:
{context}

QUESTION: {query}

ANSWER:"""

        # Prefer Groq if key exists, otherwise try Ollama
        try:
            if os.getenv("GROQ_API_KEY"):
                answer = self._call_groq(prompt)
                backend = "groq"
            else:
                answer = self._call_ollama(prompt)
                backend = "ollama"
        except Exception as e:
            # Fallback: just return the retrieved chunks
            answer = (
                "LLM backend unavailable. Here are the most relevant excerpts:\n\n"
                + "\n\n".join(
                    f"**Page {s['page']}** (score {s['score']}):\n{s['preview']}"
                    for s in sources
                )
            )
            backend = "retrieval-only"
            print(f"Generation error: {e}")

        return {
            "answer": answer,
            "sources": sources,
            "backend": backend,
        }


# Singleton instance used by the Flask app
rag = RAGEngine()
