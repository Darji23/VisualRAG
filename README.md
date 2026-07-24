# VisualRAG — Intelligent Document Intelligence for Visually Complex PDFs

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![BGE-M3](https://img.shields.io/badge/Embeddings-BGE--M3-green.svg)](https://huggingface.co/BAAI/bge-m3)
[![LLaMA 3.3](https://img.shields.io/badge/LLM-LLaMA%203.3%2070B-orange.svg)](https://groq.com)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple.svg)](https://chromadb.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

**VisualRAG** is a production-grade document intelligence system that solves a fundamental limitation of traditional RAG pipelines — the inability to extract structured information from visually designed PDFs.

Standard text extraction tools (pdfplumber, pypdf) retrieve only the raw text layer of a PDF, which in designed documents such as annual reports, financial filings, and infographic-heavy publications is broken and contextually meaningless. Numbers and their labels are spatially separated, tables lose their structure, and charts become invisible. VisualRAG addresses this at the extraction layer using a Vision Language Model (VLM) pipeline, ensuring that every metric, table, and infographic is correctly parsed before retrieval even begins.

The system is designed for deployment in resource-constrained environments — using open-source embeddings that run locally, free-tier inference APIs, and a lightweight vector store — making it production-ready for organizations that cannot afford expensive proprietary APIs at scale.

---

## The Core Problem

Consider a financial annual report where metrics are displayed as colored infographic blocks:

```
┌─────────────────────────────────────────────────────┐
│   41.4M          13,571            $1.3B            │
│ Cumulative    Active Jobs       Revenue              │
│   Lives        Created         Generated            │
└─────────────────────────────────────────────────────┘
```

Standard text extraction produces:

```
41.4M    13,571    $1.3B
Cumulative Lives    Active Jobs created    Revenue generated
```

Numbers and labels land on separate lines with no syntactic connection. A naive RAG system indexes the data but cannot retrieve it — asking *"What revenue was generated?"* returns the label but not the number, or vice versa.

**VisualRAG solves this at ingestion time** by converting each page to an image and passing it to a VLM that reads spatial context the way a human reader would — associating `$1.3B` with `Revenue Generated` and the correct regional context in a single coherent extraction.

---

## Architecture

```
PDF Document
     │
     ▼
┌─────────────────────────────────────────────────────┐
│              STAGE 1 — Visual Extraction             │
│  pdf2image → page images (150 DPI)                  │
│  Kimi-k2p6 VLM via Fireworks API                    │
│  Structured output markers for clean extraction      │
│  Handles: text, tables, charts, infographics         │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│              STAGE 2 — Refinement                    │
│  LLaMA 3.1 8B via Groq API (temp=0.0)               │
│  Deduplication and noise removal                     │
│  Preserves every exact figure and named entity       │
│  Outputs clean flowing paragraph prose               │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│              INDEXING LAYER                          │
│  RecursiveCharacterTextSplitter (900 tokens/150 OL)  │
│  Rich metadata: page, region, section, content_type  │
│  Natural language region prefix per chunk            │
│  BGE-M3 embeddings (BAAI/bge-m3, self-hosted)       │
│  ChromaDB persistent vector store                    │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│              RETRIEVAL LAYER                         │
│  Region-aware query detection (utils.py)             │
│  Pass 1: Strict region-filtered MMR retrieval        │
│  Pass 2: Global section complement                   │
│  Unfiltered MMR for non-region queries               │
│  Relevance scoring + diversity via MMR               │
└─────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────┐
│              SYNTHESIS LAYER                         │
│  LLaMA 3.3 70B Versatile via Groq (temp=0.0)        │
│  Strict system prompt: exact figures, no paraphrase  │
│  Context built with page + section + region headers  │
│  Clean terminal Q&A interface                        │
└─────────────────────────────────────────────────────┘
```

---

## Key Technical Decisions

### Why page-as-image over text extraction?

Visually designed PDFs — annual reports, financial presentations, infographic-heavy publications — are not machine-readable through their text layer. The text exists only to render visual content. Treating the page as an image and using a VLM to read it captures the semantic relationships that spatial layout encodes. This is the same approach used by Google Document AI, AWS Textract, and LlamaParse for complex documents.

### Why a two-prompt chain?

VLM outputs on complex visual pages are noisy — reasoning models leak deliberation tokens, content gets repeated, and formatting is inconsistent. A second refinement pass with a lightweight LLM cleans this noise while preserving all factual content. The critical constraint: **clean and structure, never summarize** — summarization risks losing exact figures.

### Why BGE-M3 over OpenAI embeddings?

BGE-M3 (BAAI) runs locally with no per-call API cost, supports 100+ languages making it suitable for multilingual document corpora, and achieves state-of-the-art retrieval performance on mixed-content documents. For production systems deployed in cost-sensitive or low-connectivity environments, self-hosted embeddings eliminate a critical point of API dependency.

### Why region-aware two-pass retrieval?

Early testing showed that narrative-dense document sections (e.g., Latin America company stories) scored higher in semantic similarity than metric pages for revenue queries — causing incorrect regional cross-contamination. The solution: strict metadata-filtered retrieval for region-specific queries, supplemented by a global context pass to capture cross-regional summaries. This eliminates contamination without sacrificing recall.

---

## Model Selection

| Component | Model | Rationale | Better Alternative | Trade-off |
|-----------|-------|-----------|-------------------|-----------|
| Visual extraction | Kimi-k2p6 (Fireworks) | Strong visual understanding, free tier | GPT-4o Vision | ~$0.01/page; expensive at scale |
| Refinement | LLaMA 3.1 8B (Groq) | Free, deterministic at temp=0.0, fast | LLaMA 3.3 70B | Higher cost for a formatting task |
| Embeddings | BGE-M3 (BAAI) | Self-hosted, multilingual, no API cost | text-embedding-3-large | Per-call cost at ingestion + query time |
| Synthesis | LLaMA 3.3 70B (Groq) | Best open-source on Groq free tier | Claude 3.5 Sonnet | API cost; assignment required open-source |
| Vector store | ChromaDB | Zero setup, metadata filtering, local | Pinecone | Managed overhead unjustified at this scale |

---

## What Was Deliberately Cut

| Feature | Reason |
|---------|--------|
| Reranker (cross-encoder) | Adds 200-400ms latency; MMR + metadata filtering achieves sufficient precision |
| Hybrid BM25 + dense | Natural language region prefix achieves similar gains without a separate index |
| Query rewriting | LLaMA 3.3 70B at temp=0.0 handles queries directly; extra round-trip adds latency |
| LangGraph / agents | Single-document Q&A is a linear pipeline; orchestration adds complexity with no benefit |
| Web interface | Clean separation of concerns; terminal interface matches production CLI tooling patterns |

---

## Project Structure

```
VisualRAG/
├── rag.py                   # Main entry point — retrieval + synthesis + terminal loop
├── ingestion.py             # 2-stage VLM extraction pipeline + ChromaDB indexing
├── config.py                # Centralized model names, paths, and parameters
├── utils.py                 # Region detection, section mapping, metadata helpers
├── requirements.txt         # Dependencies
└── chroma_db_storage/       # Persisted vector index (built by ingestion.py)
```

**Design principle:** All shared logic (region mapping, query understanding, metadata tagging) lives in `utils.py` and is imported by both `ingestion.py` and `rag.py`. This ensures the region tags written at ingestion time and the region detection logic used at retrieval time are always in sync — a mismatch between these two was an early source of incorrect answers.

---

## Performance

Evaluated against 21 questions spanning all content types in a 42-page mixed-content annual report:

| Category | Questions | Accuracy |
|----------|-----------|----------|
| Regional metric questions | 8 | 87.5% |
| Narrative company stories | 6 | 100% |
| Global / cross-regional | 4 | 75% |
| Appendix / fund data | 3 | 67% |
| **Overall** | **21** | **~86%** |

Primary failure modes:
- **Appendix metadata edge cases:** Company rows with page-level region assignments that don't match company geography
- **Ambiguous statistics:** Figures that exist in two valid forms in the document (e.g., total lives vs LMI lives)

---

## Setup

### Prerequisites

```bash
pip install -r requirements.txt
```

### Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
FIREWORKS_API_KEY=your_fireworks_api_key_here
```

Free API keys:
- **Groq:** [console.groq.com](https://console.groq.com) — 14,400 requests/day free
- **Fireworks:** [fireworks.ai](https://fireworks.ai) — free tier available

### Build the index

```bash
python ingestion.py
```

Processes the source PDF through the 2-stage VLM pipeline and builds the ChromaDB index. Run once — index persists to `chroma_db_storage/`.

> **Note:** First run downloads BGE-M3 (~500MB) from HuggingFace. Subsequent runs load from cache.

### Query the system

```bash
python rag.py
```

```
============================================================
  VisualRAG — Intelligent Document Intelligence
  Type 'exit' or 'quit' to stop.
============================================================

Please ask a question:
> What revenue was generated in Latin America in 2024?

Response:
$1.3B USD in revenue was generated by portfolio companies in Latin America in 2024.
```

---

## Future Improvements

1. **Hallucination prevention in Stage 2** — Add REFINE_PROMPT instruction prohibiting figures not present in Stage 1 output; post-ingestion validation pass cross-checking stored metrics against pdfplumber raw text extraction as ground truth.

2. **Hybrid BM25 + dense retrieval with RRF** — Improve precision on exact numerical queries that dense embeddings handle less precisely than keyword matching (`$251.4M`, `77,562 jobs`).

3. **Upgrade Stage 2 to LLaMA 3.3 70B** — Stronger reasoning produces cleaner structured output and reduces hallucination risk during refinement.

4. **Appendix metadata correction** — Post-processing pass detecting company names and correcting region tags mis-assigned during page-level region mapping.

5. **Multilingual support** — Switch from `all-MiniLM-L6-v2` to `intfloat/multilingual-e5-large` for documents in Hindi, Portuguese, Spanish, or other languages. One-line change in `config.py`.

6. **Streaming responses** — Add Groq streaming for interactive use cases where latency matters.

---

## Use Cases

VisualRAG is particularly well-suited for:

- **Financial annual reports** — Extract metrics from infographic-heavy investor documents
- **Impact reports** — Query regional statistics, ESG metrics, and portfolio data
- **Regulatory filings** — Navigate SEC filings, 10-Ks, and structured compliance documents
- **Healthcare publications** — Extract clinical data from visually designed medical literature
- **Multilingual document corpora** — Query across documents in multiple languages with a single embedding model

---

## Tech Stack

`Python 3.10+` · `BGE-M3` · `ChromaDB` · `LangChain` · `Groq` · `Fireworks AI` · `pdf2image` · `pdfplumber` · `sentence-transformers` · `python-dotenv`

---

*Built by Abhishek Darji
