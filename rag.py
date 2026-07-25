import sys
import os
import re
from dotenv import load_dotenv
from groq import Groq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from config import ProjectConfig
from utils import detect_region, is_broad_query

load_dotenv()

# ---------------------------------------------------------------------------
# Groq model
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# System prompt — answer only, no explanation
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a precise question-answering assistant for the Capria Ventures Annual Report 2024.

ANSWER RULES:
1. Answer ONLY what is asked. Do not explain, justify, or provide background.
2. Reproduce every number, dollar amount, and percentage EXACTLY as it appears in the context. Never round or paraphrase figures.
3. If the answer is not in the provided context, say exactly: "This information is not available in the document."
4. Do not add introductory phrases like "Based on the document..." or "According to the report..."
5. Keep your answer to 1-3 sentences maximum unless the question explicitly asks for a list."""




# ---------------------------------------------------------------------------
# Retriever — embedded directly, no separate file
# ---------------------------------------------------------------------------

class RAGSystem:
    def __init__(self):
        print("\n=== Initializing Capria RAG System ===")

        # ── Vector store (BGE-M3) ─────────────────────────────────────────
        print(f"[RETRIEVER] Loading BGE-M3 on {ProjectConfig.EMBEDDING_DEVICE}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=ProjectConfig.EMBEDDING_MODEL_NAME,
            model_kwargs={"device": ProjectConfig.EMBEDDING_DEVICE},
            encode_kwargs=ProjectConfig.ENCODE_KWARGS
        )
        self.vector_store = Chroma(
            persist_directory=ProjectConfig.CHROMA_DB_DIR,
            embedding_function=self.embeddings
        )
        print(f"[RETRIEVER] Vector store loaded.")

        # ── Groq LLM ─────────────────────────────────────────────────────
        print(f"[LLM] Initializing Groq ({ProjectConfig.GROQ_MODEL})...")
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY not set. "
                "Add GROQ_API_KEY=your_key to your .env file. "
                "Get a free key at console.groq.com"
            )
        self.groq = Groq(api_key=api_key)
        print("[LLM] Groq client ready.")
        print("=== System Ready ===\n")

    # ── Retrieval ─────────────────────────────────────────────────────────
    def retrieve(self, query: str) -> list:
        """
        Metadata-aware retrieval using MMR for diversity.

        Strategy:
        - If query mentions a region → pull from that region AND Global
          so both region-specific and cross-regional facts are available
        - If broad/comparison query → larger k to cover all sections
        - MMR ensures diverse chunks, not near-duplicates from same page
        """
        region_hit = detect_region(query)
        regions    = [region_hit] if region_hit else []
        broad      = is_broad_query(query)

        k        = ProjectConfig.RETRIEVAL_K * 3 if broad else ProjectConfig.RETRIEVAL_K
        fetch_k  = max(k * 4, k + 10)

        chunks = []
        seen   = set()

        def add_docs(docs):
            for d in docs:
                if d.page_content not in seen:
                    chunks.append(d)
                    seen.add(d.page_content)

        # ── Pass 1: Region-specific retrieval ────────────────────────────
        if regions:
            for region in regions:
                try:
                    docs = self.vector_store.max_marginal_relevance_search(
                        query,
                        k=k,
                        fetch_k=fetch_k,
                        lambda_mult=0.5,
                        filter={"region": region}
                    )
                    add_docs(docs)
                except Exception:
                    pass

            # ── Pass 2: Global section retrieval (always for region queries)
            # Ensures cross-regional totals and global context are included
            try:
                global_docs = self.vector_store.max_marginal_relevance_search(
                    query,
                    k=k,
                    fetch_k=fetch_k,
                    lambda_mult=0.5,
                    filter={"region": "Global"}
                )
                add_docs(global_docs)
            except Exception:
                pass

        else:
            # No region detected — single unfiltered MMR pass
            try:
                add_docs(self.vector_store.max_marginal_relevance_search(
                    query, k=k, fetch_k=fetch_k, lambda_mult=0.5
                ))
            except Exception:
                pass

        # ── Score and sort ────────────────────────────────────────────────
        try:
            scored = self.vector_store.similarity_search_with_relevance_scores(
                query, k=fetch_k
            )
            score_map = {doc.page_content: score for doc, score in scored}
        except Exception:
            score_map = {}

        results = []
        for doc in chunks:
            results.append({
                "payload":  doc.page_content,
                "metadata": doc.metadata,
                "score":    score_map.get(doc.page_content, 0.0)
            })

        # Sort by relevance score descending, take top k
        results.sort(key=lambda x: x["score"], reverse=True)
        final = results[:k]

        return final

    # ── Generation ────────────────────────────────────────────────────────
    def generate(self, query: str, chunks: list) -> str:
        """
        Send retrieved chunks + query to Groq LLaMA.
        Context is built with page number and section metadata
        so the model can cite sources accurately.
        """
        if not chunks:
            return "This information is not available in the document."

        # Build context with metadata headers per chunk
        context_parts = []
        for i, chunk in enumerate(chunks):
            meta    = chunk["metadata"]
            page    = meta.get("page_source", "?")
            region  = meta.get("region", "")
            section = meta.get("section", "")

            # Metadata header — gives model full context for each chunk
            header = f"[Page {page}"
            if section:
                header += f" | {section}"
            if region and region != "Global":
                header += f" | {region}"
            header += "]"

            context_parts.append(f"{header}\n{chunk['payload']}")

        context = "\n\n---\n\n".join(context_parts)

        response = self.groq.chat.completions.create(
            model=ProjectConfig.GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": (
                        f"Context from Capria Annual Report 2024:\n\n"
                        f"{context}\n\n"
                        f"Question: {query}"
                    )
                }
            ],
            temperature=0.0,
            max_tokens=512,
        )

        content = response.choices[0].message.content
        if not content:
            return "This information is not available in the document."
        return content.strip()

    # ── Full pipeline ─────────────────────────────────────────────────────
    def answer(self, query: str) -> str:
        """Retrieve → Generate → Return answer string."""
        chunks = self.retrieve(query)
        return self.generate(query, chunks)

    # ── Terminal loop ─────────────────────────────────────────────────────
    def run(self):
        print("=" * 60)
        print("  Capria Annual Report 2024 — Q&A System")
        print("  Type 'exit' or 'quit' to stop.")
        print("=" * 60)

        while True:
            try:
                query = input("\nPlease ask a question:\n> ").strip()

                if not query:
                    continue

                if query.lower() in ("exit", "quit"):
                    print("Goodbye.")
                    break

                response = self.answer(query)

                print(f"\nResponse:\n{response}")

            except KeyboardInterrupt:
                print("\nSession ended.")
                break
            except Exception as e:
                print(f"\n[ERROR]: {str(e)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Guard: ensure index exists before starting
    if (not os.path.exists(ProjectConfig.CHROMA_DB_DIR)
            or not os.listdir(ProjectConfig.CHROMA_DB_DIR)):
        print("[ERROR] Vector database not found or empty.")
        print("Run `python ingestion.py` first to build the index.")
        sys.exit(1)

    rag = RAGSystem()
    rag.run()