"""
Streamlit UI for Multi-modal RAG Chat System.
Provides an interactive interface for Q&A on ML/DL documents.
"""

import streamlit as st
import os
from pathlib import Path
from typing import Optional, List

# Configure page
st.set_page_config(
    page_title="📚 ML/DL Knowledge Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
        .source-box {
            background-color: #e7f3ff;
            color: #000000;G
            padding: 12px;
            border-radius: 8px;
            margin: 8px 0;
            font-size: 14px;
            border-left: 4px solid #0066cc;
        }
        .thinking-step {
            background-color: #f9f9f9;
            padding: 10px;
            border-left: 4px solid #1f77b4;
            margin: 8px 0;
        }
    </style>
""", unsafe_allow_html=True)

# Import RAG components
try:
    from rag import Indexer, Retriever, Generator
    from rag.agent import AgentRAG, get_agent
    from rag.evaluator import RAGEvaluator, get_evaluator
    from rag.monitor import SystemMonitor, get_monitor, get_aggregator
    from rag.hybrid_search import HybridSearcher, get_hybrid_searcher
    COMPONENTS_AVAILABLE = True
except Exception as e:
    st.error(f"Error loading RAG components: {e}")
    COMPONENTS_AVAILABLE = False

import time
import json
from datetime import datetime


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "generator" not in st.session_state:
    st.session_state.generator = None

if "indexer" not in st.session_state:
    st.session_state.indexer = None

if "filter_source_type" not in st.session_state:
    st.session_state.filter_source_type = "All"

if "filter_filename" not in st.session_state:
    st.session_state.filter_filename = "All"

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "thinking_enabled" not in st.session_state:
    st.session_state.thinking_enabled = False

if "agent_mode" not in st.session_state:
    st.session_state.agent_mode = False

if "search_mode" not in st.session_state:
    st.session_state.search_mode = "Semantic Only"

if "hybrid_alpha" not in st.session_state:
    st.session_state.hybrid_alpha = 0.5

if "agent" not in st.session_state:
    st.session_state.agent = None

if "evaluator" not in st.session_state:
    st.session_state.evaluator = None

if "monitor" not in st.session_state:
    st.session_state.monitor = None

if "hybrid_searcher" not in st.session_state:
    st.session_state.hybrid_searcher = None

if "feedback_history" not in st.session_state:
    st.session_state.feedback_history = []

if "last_query" not in st.session_state:
    st.session_state.last_query = None

if "last_response" not in st.session_state:
    st.session_state.last_response = None

if "last_retrieved_docs" not in st.session_state:
    st.session_state.last_retrieved_docs = []

if "last_eval_result" not in st.session_state:
    st.session_state.last_eval_result = None


# ============================================================================
# FUNCTIONS
# ============================================================================

@st.cache_resource
def load_retriever():
    """Load or create Retriever instance (cached)."""
    try:
        return Retriever()
    except Exception as e:
        st.error(f"Error loading Retriever: {e}")
        return None


@st.cache_resource
def load_generator():
    """Load or create Generator instance (cached)."""
    try:
        return Generator()
    except Exception as e:
        st.error(f"Error loading Generator: {e}")
        return None


@st.cache_resource
def load_agent():
    """Load or create AgentRAG instance (cached)."""
    try:
        retriever = load_retriever()
        generator = load_generator()
        return AgentRAG(retriever=retriever, generator=generator)
    except Exception as e:
        st.error(f"Error loading Agent: {e}")
        return None


@st.cache_resource
def load_evaluator():
    """Load or create RAGEvaluator instance (cached)."""
    try:
        return get_evaluator(output_dir="./eval_results")
    except Exception as e:
        st.error(f"Error loading Evaluator: {e}")
        return None


@st.cache_resource
def load_monitor():
    """Load or create SystemMonitor instance (cached)."""
    try:
        return get_monitor()
    except Exception as e:
        st.error(f"Error loading Monitor: {e}")
        return None


@st.cache_resource
def load_hybrid_searcher():
    """Load or create HybridSearcher instance (cached)."""
    try:
        retriever = load_retriever()
        return get_hybrid_searcher(retriever=retriever)
    except Exception as e:
        st.error(f"Error loading Hybrid Searcher: {e}")
        return None


def get_indexer():
    """Get Indexer instance (not cached because it modifies state)."""
    try:
        if st.session_state.indexer is None:
            st.session_state.indexer = Indexer()
        return st.session_state.indexer
    except Exception as e:
        st.error(f"Error loading Indexer: {e}")
        return None


def get_available_pdfs() -> List[str]:
    """Get list of available PDF files in knowledge_base."""
    kb_path = "./knowledge_base"
    if os.path.exists(kb_path):
        pdf_files = [f.name for f in Path(kb_path).glob("*.pdf")]
        return sorted(pdf_files)
    return []


def format_file_reference(result: dict) -> str:
    """Format a single result for display."""
    source_type = result.get("source_type", "Unknown")
    filename = result.get("filename", "Unknown")
    
    ref = f"📄 {filename}"
    
    if source_type == "PDF_TEXT":
        page = result.get("page", "?")
        ref += f" (Page {page})"
    elif source_type == "PDF_IMAGE":
        page = result.get("page", "?")
        ref += f" (Page {page} - Image)"
    elif source_type == "VIDEO_TRANSCRIPT":
        timestamp = result.get("timestamp", "00:00")
        ref += f" (Timestamp {timestamp})"
    elif source_type == "VIDEO_FRAME":
        timestamp = result.get("timestamp", "00:00")
        ref += f" (Frame at {timestamp})"
    
    return ref


def process_chat(query: str) -> tuple:
    """Process user query and generate response with sources."""
    request_start = time.time()
    
    # Agent mode
    if st.session_state.agent_mode:
        try:
            agent = load_agent()
            if not agent:
                return "Error: Agent not available", [], {}
            
            # Run agent
            result = agent.run(query=query, chat_history=st.session_state.chat_history)
            
            retrieved_results = [
                {
                    "text": source.get("filename", "Unknown"),
                    "source_type": source.get("source_type"),
                    "filename": source.get("filename"),
                    "page": source.get("page"),
                    "timestamp": source.get("timestamp")
                }
                for source in result.get("sources", [])
            ]
            
            agent_metadata = {
                "intent": result.get("intent"),
                "reasoning_steps": result.get("reasoning_steps", []),
                "tools_used": result.get("tools_used", [])
            }
            
            # Log metrics
            monitor = load_monitor()
            if monitor:
                latency_ms = (time.time() - request_start) * 1000
                monitor.log_request(
                    query_length=len(query),
                    retrieval_latency_ms=latency_ms * 0.3,
                    generation_latency_ms=latency_ms * 0.7,
                    num_docs_retrieved=len(retrieved_results),
                    avg_relevance_score=0.75,
                    tokens_used=len(result.get("response", "")) // 4,
                    model_used="gemini-2.5-flash"
                )
            
            # Store for evaluation
            response = result.get("response", "")
            st.session_state.last_query = query
            st.session_state.last_response = response
            st.session_state.last_retrieved_docs = retrieved_results
            
            return response, retrieved_results, agent_metadata
        except Exception as e:
            st.error(f"Agent error: {str(e)}")
            return f"Error: {str(e)}", [], {}
    
    # Standard mode
    retriever = load_retriever()
    if not retriever:
        return "Error: Retriever not available", [], {}
    
    # Build filter
    filter_source = None
    if st.session_state.filter_source_type != "All":
        filter_source = st.session_state.filter_source_type
    
    filter_file = None
    if st.session_state.filter_filename != "All":
        filter_file = st.session_state.filter_filename
    
    # Retrieve based on search mode
    if st.session_state.search_mode == "Hybrid Search":
        hybrid_searcher = load_hybrid_searcher()
        if hybrid_searcher:
            search_results = hybrid_searcher.search(
                query=query,
                top_k=5,
                filter_source_type=filter_source,
                filter_filename=filter_file,
                alpha=st.session_state.hybrid_alpha,
                search_mode="hybrid"
            )
            retrieved_results = [
                {
                    "text": r.text,
                    "source_type": r.metadata.get("source_type"),
                    "filename": r.metadata.get("filename"),
                    "page": r.metadata.get("page"),
                    "timestamp": r.metadata.get("timestamp"),
                    "dense_score": r.dense_score,
                    "sparse_score": r.sparse_score,
                    "rrf_score": r.rrf_score
                }
                for r in search_results
            ]
        else:
            # Fallback to semantic
            retrieved_results = retriever.retrieve(
                query=query,
                filter_source_type=filter_source,
                filter_filename=filter_file
            )
    elif st.session_state.search_mode == "BM25 Only":
        hybrid_searcher = load_hybrid_searcher()
        if hybrid_searcher:
            search_results = hybrid_searcher.search(
                query=query,
                top_k=5,
                filter_source_type=filter_source,
                filter_filename=filter_file,
                search_mode="sparse"
            )
            retrieved_results = [
                {
                    "text": r.text,
                    "source_type": r.metadata.get("source_type"),
                    "filename": r.metadata.get("filename"),
                    "page": r.metadata.get("page"),
                    "timestamp": r.metadata.get("timestamp"),
                    "sparse_score": r.sparse_score
                }
                for r in search_results
            ]
        else:
            retrieved_results = retriever.retrieve(
                query=query,
                filter_source_type=filter_source,
                filter_filename=filter_file
            )
    else:  # Semantic Only
        retrieved_results = retriever.retrieve(
            query=query,
            filter_source_type=filter_source,
            filter_filename=filter_file
        )
    
    # Format context
    context = retriever.format_context(retrieved_results)
    
    # Generate response
    generator = load_generator()
    if not generator:
        return "Error: Generator not available", retrieved_results, {}
    
    response = generator.generate(
        query=query,
        context=context,
        chat_history=st.session_state.chat_history
    )
    
    # Log metrics
    monitor = load_monitor()
    if monitor:
        latency_ms = (time.time() - request_start) * 1000
        monitor.log_request(
            query_length=len(query),
            retrieval_latency_ms=latency_ms * 0.3,
            generation_latency_ms=latency_ms * 0.7,
            num_docs_retrieved=len(retrieved_results),
            avg_relevance_score=0.75,
            tokens_used=len(response) // 4,
            model_used="gemini-2.5-flash"
        )
    
    # Store for evaluation
    st.session_state.last_query = query
    st.session_state.last_response = response
    st.session_state.last_retrieved_docs = retrieved_results
    
    return response, retrieved_results, {}


# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.title("📚 ML/DL Knowledge Assistant")
    st.markdown("---")
    
    # Info section
    st.info(
        "🔍 **How to use:**\n\n"
        "1. Click 'Index Documents' to load PDFs\n"
        "2. Upload videos to index transcripts\n"
        "3. Ask questions in the main chat\n"
        "4. View sources for each answer"
    )
    
    # Indexing section
    st.markdown("### 📑 Document Management")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        if st.button("🔄 Index Documents", use_container_width=True, key="index_btn"):
            with st.spinner("Indexing documents..."):
                indexer = get_indexer()
                if indexer:
                    summary = indexer.index_all()
                    st.session_state.indexed_files = get_available_pdfs()
                    
                    st.success(f"✓ Indexed {summary['total_pdfs']} PDFs")
                    st.toast(f"Text chunks: {summary['total_text_chunks']}", icon="✅")
                    st.toast(f"Image chunks: {summary['total_image_chunks']}", icon="✅")
    
    # Display indexed PDFs
    pdf_files = get_available_pdfs()
    if pdf_files:
        st.markdown(f"**Available PDFs ({len(pdf_files)})**")
        for pdf in pdf_files[:5]:  # Show first 5
            st.caption(f"✓ {pdf}")
        if len(pdf_files) > 5:
            st.caption(f"... and {len(pdf_files) - 5} more")
    
    # Video upload section
    st.markdown("### 🎬 Video Upload")
    uploaded_video = st.file_uploader(
        "Upload MP4 video for transcription",
        type=["mp4"],
        key="video_upload"
    )
    
    if uploaded_video:
        if st.button("Index Video", use_container_width=True):
            with st.spinner("Transcribing video..."):
                # Save video temporarily
                temp_video_path = f"./temp_data/{uploaded_video.name}"
                os.makedirs("./temp_data", exist_ok=True)
                
                with open(temp_video_path, "wb") as f:
                    f.write(uploaded_video.getbuffer())
                
                # Index video
                indexer = get_indexer()
                if indexer:
                    result = indexer.index_video(temp_video_path)
                    if result["status"] == "success":
                        st.success(f"✓ Indexed {result['transcript_chunks']} transcript chunks")
                    else:
                        st.error(f"Error: {result['error']}")
    
    st.markdown("---")
    
    # Agent and Search Mode Settings
    st.markdown("### 🧠 Agent Mode")
    st.session_state.agent_mode = st.checkbox(
        "Enable Agent Mode",
        value=st.session_state.agent_mode,
        help="Uses advanced reasoning with query analysis and iterative retrieval"
    )
    
    st.markdown("### 🔎 Search Mode")
    st.session_state.search_mode = st.radio(
        "Search Type",
        ["Semantic Only", "Hybrid Search", "BM25 Only"],
        horizontal=False
    )
    
    if st.session_state.search_mode == "Hybrid Search":
        st.session_state.hybrid_alpha = st.slider(
            "Dense vs Sparse Weight (α)",
            min_value=0.0,
            max_value=1.0,
            value=st.session_state.hybrid_alpha,
            step=0.1,
            help="0 = BM25 only, 0.5 = balanced, 1 = semantic only"
        )
    
    st.markdown("---")
    
    # Filter section
    st.markdown("### 🔍 Filters")
    
    st.session_state.filter_source_type = st.selectbox(
        "Source Type",
        ["All", "PDF_TEXT", "PDF_IMAGE", "VIDEO_TRANSCRIPT"],
        key="filter_source"
    )
    
    st.session_state.filter_filename = st.selectbox(
        "File",
        ["All"] + pdf_files,
        key="filter_file"
    )
    
    st.markdown("---")
    
    # Utilities
    st.markdown("### ⚙️ Utilities")
    
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.chat_history = []
        st.success("Chat history cleared")
        st.rerun()
    
    # Settings
    st.session_state.thinking_enabled = st.checkbox(
        "Show thinking process",
        value=st.session_state.thinking_enabled
    )


# ============================================================================
# MAIN INTERFACE WITH TABS
# ============================================================================

tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Evaluation", "📈 System Health"])

with tab1:
    st.title("💬 ML/DL Knowledge Assistant")
    st.markdown("Ask questions about ML/DL topics.")  
    st.markdown("---")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Display agent reasoning if available
                if message.get("reasoning_steps"):
                    with st.expander("🧠 Agent Reasoning"):
                        for step in message["reasoning_steps"]:
                            st.caption(step)
                
                # Display sources if available
                if "sources" in message and message["sources"]:
                    with st.expander("📎 View References"):
                        for source in message["sources"]:
                            ref_text = format_file_reference(source)
                            st.markdown(f"<div class='source-box'>{ref_text}</div>", unsafe_allow_html=True)
    
    # Chat input
    if prompt := st.chat_input("Ask about Machine Learning and Deep Learning..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response, sources, agent_metadata = process_chat(prompt)
                response_placeholder = st.empty()
                response_placeholder.markdown(response)
                
                msg_data = {"role": "assistant", "content": response, "sources": sources}
                if agent_metadata and agent_metadata.get("reasoning_steps"):
                    msg_data["reasoning_steps"] = agent_metadata.get("reasoning_steps", [])
                
                st.session_state.chat_history.append(msg_data)
                
                if sources:
                    st.markdown("---")
                    with st.expander("📎 View References", expanded=False):
                        for source in sources:
                            ref_text = format_file_reference(source)
                            st.markdown(f"<div class='source-box'>{ref_text}</div>", unsafe_allow_html=True)
                
                # Feedback
                st.markdown("---")
                st.markdown("**Rate this response**")
                f_col1, f_col2 = st.columns(2)
                with f_col1:
                    if st.button("👍 Helpful", key=f"fb_up_{len(st.session_state.chat_history)}"):
                        st.success("Thanks for feedback!")
                with f_col2:
                    if st.button("👎 Not Helpful", key=f"fb_down_{len(st.session_state.chat_history)}"):
                        st.info("We'll improve!")

with tab2:
    st.title("📊 RAG Evaluation")
    st.markdown("Evaluate response quality on metrics like faithfulness and relevance.")
    st.markdown("---")
    
    if st.session_state.chat_history and st.session_state.last_response:
        if st.button("Evaluate Latest Response", use_container_width=True):
            with st.spinner("Evaluating response quality..."):
                try:
                    evaluator = load_evaluator()
                    if not evaluator:
                        st.error("Evaluator not available")
                    else:
                        # Prepare docs for evaluator
                        eval_docs = [
                            {
                                "text": doc.get("text", ""),
                                "source_type": doc.get("source_type"),
                                "filename": doc.get("filename")
                            }
                            for doc in st.session_state.last_retrieved_docs
                        ]
                        
                        # Run evaluation
                        eval_result = evaluator.evaluate_single(
                            query=st.session_state.last_query,
                            response=st.session_state.last_response,
                            retrieved_docs=eval_docs
                        )
                        
                        # Store result
                        st.session_state.last_eval_result = eval_result
                        st.success("Evaluation complete!")
                except Exception as e:
                    st.error(f"Evaluation failed: {str(e)}")
        
        # Display latest evaluation if available
        if st.session_state.last_eval_result:
            st.markdown("---")
            st.markdown("### Latest Evaluation Results")
            
            eval_result = st.session_state.last_eval_result
            
            # Overall score
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Overall Score", f"{eval_result['overall_score']:.2%}")
            with col2:
                st.metric("Evaluation Time", f"{eval_result['latency_ms']:.0f}ms")
            with col3:
                st.metric("Timestamp", eval_result['timestamp'][:10])
            
            # Detailed metrics
            st.markdown("#### Metric Breakdown")
            metrics = eval_result["metric_breakdown"]
            
            col_metrics = st.columns(5)
            metric_names = ["Faithfulness", "Answer Relevance", "Context Relevance", "Context Coverage", "Completeness"]
            metric_keys = ["faithfulness", "answer_relevance", "context_relevance", "context_coverage", "completeness"]
            
            for i, (col, name, key) in enumerate(zip(col_metrics, metric_names, metric_keys)):
                with col:
                    score = metrics.get(key, 0)
                    st.metric(name, f"{score:.2%}")
            
            # Detailed reasoning
            st.markdown("#### Detailed Analysis")
            
            tabs = st.tabs(["Faithfulness", "Answer Relevance", "Context Relevance", "Context Coverage", "Completeness"])
            
            detailed_metrics = [
                eval_result.get("faithfulness"),
                eval_result.get("answer_relevance"),
                eval_result.get("context_relevance"),
                eval_result.get("context_coverage"),
                eval_result.get("completeness")
            ]
            
            for tab, metric in zip(tabs, detailed_metrics):
                with tab:
                    if metric:
                        st.write(f"**Score:** {metric['score']:.2%}")
                        st.write(f"**Reasoning:** {metric['reasoning']}")
                        if metric.get('details'):
                            st.write("**Details:**")
                            st.json(metric['details'])
    else:
        st.info("💡 Start chatting to enable evaluation.")

with tab3:
    st.title("📈 System Monitoring")
    st.markdown("Track system performance and request metrics.")
    st.markdown("---")
    
    try:
        monitor = load_monitor()
        if monitor:
            stats = monitor.get_stats(last_n_hours=24)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Requests", stats.total_requests)
            with col2:
                st.metric("Success Rate", f"{stats.success_rate*100:.1f}%")
            with col3:
                st.metric("Avg Latency", f"{stats.avg_latency_ms:.0f}ms")
            with col4:
                st.metric("Avg Docs", f"{stats.avg_docs_retrieved:.1f}")
            
            st.markdown("---")
            st.markdown("### Latency Percentiles")
            col_p1, col_p2, col_p3 = st.columns(3)
            with col_p1:
                st.metric("P50", f"{stats.p50_latency_ms:.0f}ms")
            with col_p2:
                st.metric("P95", f"{stats.p95_latency_ms:.0f}ms")
            with col_p3:
                st.metric("P99", f"{stats.p99_latency_ms:.0f}ms")
    except Exception as e:
        st.info(f"Monitoring not available: {str(e)}")

st.markdown("---")
st.caption("🔐 All data processed locally.")