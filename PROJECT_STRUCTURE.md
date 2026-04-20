# 📚 Multi-modal RAG Chatbot - Project Structure

## 🎯 Project Overview

A comprehensive **Retrieval-Augmented Generation (RAG) system** with multi-modal support for indexing, searching, and generating answers from multiple document types including PDFs, videos, and images.

**Key Features:**
- 🎬 Multi-modal document support (PDF text, PDF images, video transcripts, video frames)
- 🧠 Agentic RAG with intelligent query routing and iterative retrieval
- 🔎 Hybrid search combining semantic search and BM25
- 📊 Comprehensive evaluation framework (faithfulness, relevance, completeness)
- 📈 Real-time system monitoring and metrics tracking
- 💬 Interactive Streamlit web interface

---

## 📁 Project Structure

### Root Level Files

```
├── app.py                      # Streamlit web UI (main entry point)
├── requirements.txt            # Python dependencies
├── API_REFERENCE.md           # Complete API documentation
├── PROJECT_STRUCTURE.md       # This file
└── chroma_db/                 # Vector database (ChromaDB)
```

### Core RAG Module (`rag/`)

| File | Purpose |
|------|---------|
| `__init__.py` | Package exports and main components |
| `config.py` | Global configuration constants |
| `indexer.py` | Document indexing (PDF + video processing) |
| `retriever.py` | Vector-based retrieval and context formatting |
| `generator.py` | LLM-based response generation |
| `extractors.py` | PDFExtractor & VideoExtractor classes |
| `agent.py` | Agentic RAG with query analysis & tool use |
| `hybrid_search.py` | Hybrid search (semantic + BM25) |
| `evaluator.py` | Batch evaluation & quality metrics |
| `monitor.py` | Metrics logging & system monitoring |

### Data Directories

| Directory | Contents |
|-----------|----------|
| `knowledge_base/` | PDF documents for indexing |
| `data/` | Ground truth evaluation data (groundtrue.json) |
| `temp_data/` | Temporary files (video transcripts, extracted frames/images) |
| `chroma_db/` | Vector database storage |
| `eval_results/` | Evaluation reports (JSON) |
| `logs/` | System logs & metrics |

---

## 🔄 System Architecture

```
┌──────────────────────────────────────────────────────────┐
│              STREAMLIT UI (app.py)                       │
│  ├─ Chart Tab: Interactive Q&A with sources             │
│  ├─ Evaluation Tab: Quality assessment                  │
│  └─ System Health Tab: Real-time metrics                │
└──────────────────┬───────────────────────────────────────┘
                   │
        ┌──────────┼──────────┬────────────────┐
        │          │          │                │
        ▼          ▼          ▼                ▼
    ┌────────┐ ┌────────┐ ┌────────┐ ┌──────────────┐
    │ Agent  │ │Hybrid  │ │Evaluator│ │  Monitor     │
    │ RAG    │ │Search  │ │         │ │ (Metrics)    │
    └────┬───┘ └───┬────┘ └────┬────┘ └──────────────┘
         │         │           │
         └─────────┼───────────┘
                   ▼
        ┌──────────────────────┐
        │    Retriever         │
        │  (Vector DB Query)   │
        └──────────┬───────────┘
                   │
         ┌─────────┴─────────┐
         ▼                   ▼
    ┌─────────────┐    ┌──────────────┐
    │ ChromaDB    │    │ BM25 Index   │
    │ (Semantic)  │    │ (Lexical)    │
    └─────────────┘    └──────────────┘
         │
    ┌────┴──────────────────┐
    │   Indexer Pipeline    │
    ├─ PDFExtractor         │
    ├─ VideoExtractor       │
    ├─ Chunking (800 chars) │
    └─ Embedding (Gemini)   │
```

---

## 🔑 Key Components

### 1. **Indexer** (`indexer.py`)
- Processes PDF documents (text + images)
- Extracts video transcripts and key frames
- Splits text into chunks (800 chars, 150 overlap)
- Generates embeddings and stores in ChromaDB

**Usage:**
```python
indexer = Indexer()
summary = indexer.index_all()  # Index all PDFs in knowledge_base/
result = indexer.index_video("path/to/video.mp4")
```

### 2. **Retriever** (`retriever.py`)
- Semantic search using embeddings
- Filters by source type (PDF_TEXT, PDF_IMAGE, VIDEO_TRANSCRIPT, VIDEO_FRAME)
- Formats context for LLM

**Usage:**
```python
retriever = Retriever()
results = retriever.retrieve(
    query="What is attention?",
    filter_source_type="PDF_TEXT",
    top_k=5
)
```

### 3. **Hybrid Search** (`hybrid_search.py`)
- **RRF Fusion**: Reciprocal Rank Fusion combining semantic + BM25
- **Alpha Blending**: Weighted combination (α ∈ [0,1])
- **Search Modes**: hybrid, dense, sparse, alpha

**Usage:**
```python
searcher = get_hybrid_searcher()
results = searcher.search(
    query="neural networks",
    search_mode="hybrid",
    alpha=0.7,
    top_k=5
)
```

### 4. **Generator** (`generator.py`)
- Uses Google Gemini 2.5 Flash LLM
- Maintains chat history for context awareness
- Temperature-controlled generation

**Usage:**
```python
generator = Generator()
response = generator.generate(
    query=user_question,
    context=retrieved_context,
    chat_history=conversation_history
)
```

### 5. **Agent RAG** (`agent.py`)
- **Intent Classification**: Factual, Conceptual, Calculation, Comparison
- **Tool Integration**: Document lookup, web search, calculator
- **Iterative Retrieval**: Refines results based on agent analysis
- **Structured Reasoning**: Step-by-step thinking process

**Usage:**
```python
agent = AgentRAG(retriever=retriever, generator=generator)
result = agent.run(
    query="How do transformers work?",
    chat_history=[]
)
# Returns: response, sources, reasoning_steps, tools_used
```

### 6. **Evaluator** (`evaluator.py`)
- **Metrics**: Faithfulness, Answer Relevance, Context Relevance, Context Coverage, Completeness
- **Batch Processing**: Evaluate multiple Q&A pairs
- **Report Generation**: Automatic JSON output with aggregated stats

**Usage:**
```python
evaluator = get_evaluator()
result = evaluator.evaluate_single(
    query="What is overfitting?",
    response="Overfitting occurs when...",
    retrieved_docs=[...]
)
print(result['overall_score'])
```

### 7. **Monitor** (`monitor.py`)
- Logs request metrics to SQLite database
- Tracks: latency, token usage, retrieval stats, error rates
- Provides aggregated statistics and hourly breakdown

**Usage:**
```python
monitor = get_monitor()
monitor.log_request(
    query_length=50,
    retrieval_latency_ms=250,
    generation_latency_ms=150,
    num_docs_retrieved=5,
    tokens_used=120
)
stats = monitor.get_stats(last_n_hours=24)
```

---

## 🎯 Data Flow Examples

### Example 1: Standard RAG Query
```
User Query 
  → Retriever (Semantic Search) 
  → Top-5 Documents 
  → Generator (LLM Response) 
  → Chat History Updated 
  → Monitor Logs Metrics
```

### Example 2: Hybrid Search Query
```
User Query 
  → HybridSearcher (RRF Fusion)
  ├─ Dense: Semantic similarity
  ├─ Sparse: BM25 keyword matching
  → Combined ranking via RRF
  → Generator 
  → Response with source scores
```

### Example 3: Agentic RAG Query
```
User Query 
  → Agent Intent Classification 
  → Tool Selection (document_lookup, web_search, etc.)
  → Iterative Retrieval 
  → Reasoning Steps Generated 
  → Final Response 
  → Evaluation & Monitoring
```

---

## ⚙️ Configuration (`config.py`)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `CHUNK_SIZE` | 800 | Characters per document chunk |
| `CHUNK_OVERLAP` | 150 | Overlap between chunks |
| `TOP_K_TEXT` | 5 | Retrieved text documents |
| `TOP_K_IMAGE` | 3 | Retrieved image documents |
| `GEMINI_MODEL` | "gemini-2.5-flash" | LLM model |
| `EMBEDDING_MODEL` | "models/embedding-001" | Embedding model |
| `WHISPER_MODEL` | "base" | Speech-to-text model |

---

## 📊 Database Schema

### ChromaDB Collections
- `pdf_text`: PDF text chunks with metadata
- `pdf_images`: Extracted images from PDFs
- `video_transcripts`: Video transcript chunks
- `video_frames`: Extracted key frames

### Metadata Structure
```python
{
    "source_type": "PDF_TEXT|PDF_IMAGE|VIDEO_TRANSCRIPT|VIDEO_FRAME",
    "filename": "document_name.pdf",
    "page": 5,  # For PDF
    "timestamp": "00:15:30",  # For video
    "chunk_index": 0
}
```

---

## 🚀 Workflow: How to Use

### 1. **Index Documents**
```bash
python -c "from rag import Indexer; i = Indexer(); i.index_all()"
```

### 2. **Launch Web UI**
```bash
streamlit run app.py
```

### 3. **Ask Questions**
- Chat tab: Interactive Q&A with sources displayed
- Choose search mode: Semantic, Hybrid, or BM25
- Apply filters by source type or filename

### 4. **Evaluate Quality**
- Evaluation tab: Test evaluation on ground truth data
- Batch evaluation of multiple queries
- View aggregate metrics report

### 5. **Monitor Performance**
- System Health tab: Real-time metrics
- Latency distribution (p50, p95, p99)
- Success rates and error breakdown

---

## 📦 Dependencies

**Core Libraries:**
- `chromadb>=0.4.22` - Vector database
- `google-generativeai` - Gemini LLM & embeddings
- `langgraph` - Agentic framework
- `langchain-google-genai` - LangChain integration
- `rank-bm25` - BM25 search algorithm
- `streamlit` - Web UI framework
- `pdf2image`, `PyPDF2` - PDF processing
- `moviepy`, `openai-whisper` - Video processing
- `sentence-transformers` - Embeddings (fallback)

**Data Processing:**
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `Pillow` - Image processing

**NLP:**
- `underthesea` - Vietnamese NLP
- `langdetect` - Language detection

---

## 📝 Common Tasks

### Add New PDF to Knowledge Base
```bash
# Place PDF in ./knowledge_base/
# Then index:
python -c "from rag import Indexer; Indexer().index_all()"
```

### Upload Video Transcript
```bash
# Use Streamlit UI → Video Upload section
# Or programmatically:
from rag import Indexer
indexer = Indexer()
result = indexer.index_video("path/to/video.mp4")
```

### Evaluate System Performance
```python
from rag.evaluator import RAGEvaluator
evaluator = RAGEvaluator()
report = evaluator.evaluate_batch(test_samples)
print(report['avg_scores'])  # See all metrics
```

### Monitor Metrics
```python
from rag.monitor import get_monitor
monitor = get_monitor()
stats = monitor.get_stats(last_n_hours=24)
print(f"P95 Latency: {stats.p95_latency_ms}ms")
```

---

## 🔗 Important Files to Know

| File | Why Important |
|------|---------------|
| `app.py` | Entry point, UI logic, session management |
| `rag/config.py` | Global settings that affect all modules |
| `rag/agent.py` | Advanced reasoning and tool use |
| `rag/evaluator.py` | Quality assessment and benchmarking |
| `rag/monitor.py` | Performance tracking and alerts |
| `requirements.txt` | Dependency versions |

---

## 🎓 Learning Path

1. **Start with**: `app.py` → Understand UI flow
2. **Then read**: `rag/__init__.py` → See available components
3. **Deep dive**: `rag/indexer.py` → Document processing pipeline
4. **Explore**: `rag/retriever.py` → Search mechanisms
5. **Advanced**: `rag/agent.py` → Agentic reasoning

---

## 📚 API Reference

See **API_REFERENCE.md** for:
- Complete function signatures
- Input/output specifications
- Code examples
- Error handling patterns
- Integration examples

---

**Last Updated:** April 4, 2026  
**System Version:** Multi-modal RAG with Agentic Support  
**Primary Language:** Python 3.9+
