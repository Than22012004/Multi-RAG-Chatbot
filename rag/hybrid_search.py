"""
Hybrid Search module combining dense and sparse retrieval.
Implements BM25 (sparse) + Dense vectors with Reciprocal Rank Fusion (RRF).

Features:
    - BM25 sparse search for keyword matching
    - Dense semantic search via existing Retriever
    - RRF fusion for combining rankings
    - Language-aware tokenization (Vietnamese + English)
    - Configurable alpha parameter for hybrid weighting
"""

import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
import math

try: 
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False

try:
    import langdetect
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False

try:
    from underthesea import word_tokenize
    HAS_UNDERTHESEA = True
except ImportError:
    HAS_UNDERTHESEA = False

from .retriever import Retriever

# ============================================================================
# LOGGING SETUP
# ============================================================================

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    handler = logging.FileHandler("hybrid_search.log")
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# ============================================================================
# TYPE DEFINITIONS
# ============================================================================

@dataclass
class SearchResult:
    """Result from hybrid search."""
    text: str
    metadata: Dict[str, Any]
    dense_score: float  # 0-1, based on embedding similarity
    sparse_score: float  # 0-1, BM25 normalized score
    rrf_score: float  # Final RRF score
    dense_rank: int
    sparse_rank: int
    final_rank: int


# ============================================================================
# BM25 IMPLEMENTATION
# ============================================================================

class BM25Index:
    """
    BM25 sparse search index with language-aware tokenization.
    """
    
    def __init__(self):
        """Initialize BM25 index."""
        self.logger = logging.getLogger(f"{__name__}.BM25Index")
        self.documents: List[str] = []
        self.bm25: Optional[BM25Okapi] = None
        self.logger.info("BM25Index initialized")
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text with language detection.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        # Detect language
        try:
            if HAS_LANGDETECT:
                lang = langdetect.detect(text)
            else:
                lang = "en"
        except Exception:
            lang = "en"
        
        # Tokenize based on language
        if lang == "vi" and HAS_UNDERTHESEA:
            try:
                tokens = word_tokenize(text)
                return [t.lower() for t in tokens if t.strip()]
            except Exception:
                self.logger.warning("Underthesea tokenization failed, falling back to split")
        
        # Fallback: simple whitespace tokenization
        tokens = text.lower().split()
        return [t for t in tokens if t.strip()]
    
    def index_documents(self, documents: List[str]):
        """
        Build BM25 index from documents.
        
        Args:
            documents: List of document texts
        """
        self.logger.info(f"Indexing {len(documents)} documents")
        
        self.documents = documents
        
        # Tokenize all documents
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        
        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_docs)
        
        self.logger.info("BM25 index built successfully")
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Search using BM25.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            List of (document_index, score) tuples
        """
        if not self.bm25 or not self.documents:
            self.logger.warning("BM25 index not initialized")
            return []
        
        query_tokens = self._tokenize(query)
        
        if not query_tokens:
            return []
        
        self.logger.debug(f"BM25 search for: {query}")
        
        # Get scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k results
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        
        return [(idx, score) for idx, score in ranked]


# ============================================================================
# HYBRID SEARCHER
# ============================================================================

class HybridSearcher:
    """
    Hybrid search combining BM25 (sparse) and dense (semantic) retrieval.
    Uses Reciprocal Rank Fusion (RRF) to combine rankings.
    """
    
    def __init__(self, retriever: Optional[Retriever] = None):
        """
        Initialize hybrid searcher.
        
        Args:
            retriever: Existing Retriever instance (or creates new one)
        """
        self.logger = logging.getLogger(f"{__name__}.HybridSearcher")
        
        self.retriever = retriever or Retriever()
        self.bm25_index = BM25Index()
        
        self._index_built = False
        self.logger.info("HybridSearcher initialized")
    
    def _refresh_bm25_index(self):
        """
        Refresh BM25 index from ChromaDB.
        Should be called after indexing new documents.
        """
        self.logger.info("Refreshing BM25 index from ChromaDB")
        
        try:
            # Get all documents from text collection
            if not self.retriever.text_collection:
                self.logger.warning("Text collection not available")
                return
            
            # Query all documents (this is a workaround, ideally you'd get all)
            all_docs = self.retriever.text_collection.get()
            
            if not all_docs or not all_docs.get("documents"):
                self.logger.warning("No documents in collection")
                return
            
            # Index documents
            documents = all_docs["documents"]
            self.bm25_index.index_documents(documents)
            self._index_built = True
            
            self.logger.info(f"BM25 index refreshed with {len(documents)} documents")
        except Exception as e:
            self.logger.error(f"Failed to refresh BM25 index: {str(e)}")
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to 0-1 range.
        
        Args:
            scores: List of scores
            
        Returns:
            Normalized scores
        """
        if not scores:
            return []
        
        max_score = max(scores)
        min_score = min(scores)
        
        if max_score == min_score:
            return [0.5] * len(scores)
        
        return [(s - min_score) / (max_score - min_score) for s in scores]
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[Tuple[int, float]],
        sparse_results: List[Tuple[int, float]],
        k: int = 60
    ) -> Dict[int, float]:
        """
        Apply Reciprocal Rank Fusion to combine two rankings.
        
        Formula: score(d) = Σ 1/(k + rank(d))
        
        Args:
            dense_results: Dense search results (doc_idx, score)
            sparse_results: Sparse search results (doc_idx, score)
            k: RRF parameter (default 60)
            
        Returns:
            Dictionary {doc_idx: rrf_score}
        """
        rrf_scores: Dict[int, float] = {}
        
        # Add dense results
        for rank, (doc_idx, _) in enumerate(dense_results, 1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + 1.0 / (k + rank)
        
        # Add sparse results
        for rank, (doc_idx, _) in enumerate(sparse_results, 1):
            rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0) + 1.0 / (k + rank)
        
        return rrf_scores
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_source_type: Optional[str] = None,
        filter_filename: Optional[str] = None,
        alpha: float = 0.5,
        search_mode: str = "hybrid"
    ) -> List[SearchResult]:
        """
        Perform hybrid search.
        
        Args:
            query: Search query
            top_k: Number of results
            filter_source_type: Filter by source type
            filter_filename: Filter by filename
            alpha: Weight for dense vs sparse (0=sparse only, 1=dense only)
                  Only used if search_mode="alpha"
            search_mode: "hybrid" (RRF), "dense", "sparse", or "alpha"
            
        Returns:
            List of SearchResult objects
        """
        self.logger.info(f"Hybrid search: {query[:50]} (mode={search_mode})")
        
        # Build BM25 index if not already done
        if not self._index_built:
            self._refresh_bm25_index()
        
        # Get dense results
        dense_docs = self.retriever.retrieve(
            query=query,
            top_k_text=top_k * 2,  # Get more to compensate for filtering
            filter_source_type=filter_source_type,
            filter_filename=filter_filename
        )
        
        # Convert to format needed for hybrid search
        # We need to track indices in the original collection
        dense_results_raw = [
            (i, 1.0 - doc.get("distance", 0))
            for i, doc in enumerate(dense_docs[:top_k])
        ]
        
        results: List[SearchResult] = []
        
        if search_mode == "dense":
            # Dense only
            self.logger.debug("Using dense search only")
            for idx, doc in enumerate(dense_docs[:top_k]):
                results.append(SearchResult(
                    text=doc.get("text", ""),
                    metadata=self._extract_metadata(doc),
                    dense_score=1.0 - doc.get("distance", 0),
                    sparse_score=0.0,
                    rrf_score=1.0 - doc.get("distance", 0),
                    dense_rank=idx + 1,
                    sparse_rank=-1,
                    final_rank=idx + 1
                ))
        
        elif search_mode == "sparse":
            # Sparse (BM25) only
            self.logger.debug("Using sparse search only")
            if not self.bm25_index.bm25:
                self.logger.warning("BM25 index not available, using dense fallback")
                return self.search(query, top_k, filter_source_type, filter_filename, alpha, "dense")
            
            sparse_results = self.bm25_index.search(query, top_k=top_k * 2)
            
            for rank, (doc_idx, score) in enumerate(sparse_results[:top_k], 1):
                if doc_idx < len(self.retriever.text_collection.get()["documents"]):
                    doc = self.retriever.text_collection.get()
                    doc_text = doc["documents"][doc_idx]
                    doc_meta = doc["metadatas"][doc_idx] if "metadatas" in doc else {}
                    
                    results.append(SearchResult(
                        text=doc_text,
                        metadata=doc_meta,
                        dense_score=0.0,
                        sparse_score=score,
                        rrf_score=score,
                        dense_rank=-1,
                        sparse_rank=rank,
                        final_rank=rank
                    ))
        
        elif search_mode == "alpha":
            # Weighted combination
            self.logger.debug(f"Using alpha blend (alpha={alpha})")
            if not self.bm25_index.bm25:
                return self.search(query, top_k, filter_source_type, filter_filename, alpha, "dense")
            
            sparse_results = self.bm25_index.search(query, top_k=top_k * 2)
            
            # Normalize scores
            dense_scores = [s for _, s in dense_results_raw]
            sparse_scores = [s for _, s in sparse_results]
            
            dense_scores_norm = self._normalize_scores(dense_scores)
            sparse_scores_norm = self._normalize_scores(sparse_scores)
            
            # Combine with alpha
            combined = {}
            for rank, (doc_idx, _) in enumerate(dense_results_raw):
                dense_score = dense_scores_norm[min(rank, len(dense_scores_norm) - 1)]
                combined[doc_idx] = (dense_score * alpha, rank + 1, dense_score)
            
            for rank, (doc_idx, _) in enumerate(sparse_results):
                if doc_idx in combined:
                    dense_score, dense_rank, _ = combined[doc_idx]
                    combined[doc_idx] = (
                        dense_score + sparse_scores_norm[min(rank, len(sparse_scores_norm) - 1)] * (1 - alpha),
                        dense_rank,
                        dense_score,
                        rank + 1
                    )
                else:
                    combined[doc_idx] = (
                        sparse_scores_norm[min(rank, len(sparse_scores_norm) - 1)] * (1 - alpha),
                        -1,
                        0.0,
                        rank + 1
                    )
            
            # Sort by combined score
            ranked = sorted(combined.items(), key=lambda x: x[1][0], reverse=True)[:top_k]
            
            for final_rank, (doc_idx, scores) in enumerate(ranked, 1):
                combined_score = scores[0]
                dense_rank = scores[1]
                dense_score = scores[2]
                sparse_rank = scores[3] if len(scores) > 3 else -1
                sparse_score = combined_score - dense_score if len(scores) > 3 else 0
                
                if doc_idx < len(dense_docs):
                    results.append(SearchResult(
                        text=dense_docs[doc_idx].get("text", ""),
                        metadata=self._extract_metadata(dense_docs[doc_idx]),
                        dense_score=dense_score,
                        sparse_score=sparse_score,
                        rrf_score=combined_score,
                        dense_rank=dense_rank,
                        sparse_rank=sparse_rank,
                        final_rank=final_rank
                    ))
        
        else:  # Default: RRF fusion
            self.logger.debug("Using Reciprocal Rank Fusion")
            if not self.bm25_index.bm25:
                return self.search(query, top_k, filter_source_type, filter_filename, alpha, "dense")
            
            sparse_results = self.bm25_index.search(query, top_k=top_k * 2)
            
            # Apply RRF
            rrf_scores = self._reciprocal_rank_fusion(dense_results_raw, sparse_results)
            
            # Sort by RRF score
            ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
            
            # Build result list
            for final_rank, (doc_idx, rrf_score) in enumerate(ranked, 1):
                if doc_idx < len(dense_docs):
                    dense_score = 1.0 - dense_docs[doc_idx].get("distance", 0)
                    
                    # Find sparse rank and score
                    sparse_rank = -1
                    sparse_score = 0.0
                    for sr, (sidx, sscore) in enumerate(sparse_results, 1):
                        if sidx == doc_idx:
                            sparse_rank = sr
                            sparse_score = sscore
                            break
                    
                    dense_rank_val = -1
                    for dr, (didx, _) in enumerate(dense_results_raw, 1):
                        if didx == doc_idx:
                            dense_rank_val = dr
                            break
                    
                    results.append(SearchResult(
                        text=dense_docs[doc_idx].get("text", ""),
                        metadata=self._extract_metadata(dense_docs[doc_idx]),
                        dense_score=dense_score,
                        sparse_score=sparse_score,
                        rrf_score=rrf_score,
                        dense_rank=dense_rank_val,
                        sparse_rank=sparse_rank,
                        final_rank=final_rank
                    ))
        
        self.logger.info(f"Hybrid search returned {len(results)} results")
        return results
    
    def _extract_metadata(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """Extract metadata from retriever result."""
        return {
            "source_type": doc.get("source_type"),
            "filename": doc.get("filename"),
            "page": doc.get("page"),
            "timestamp": doc.get("timestamp"),
            "distance": doc.get("distance")
        }


# ============================================================================
# INITIALIZATION HELPER
# ============================================================================

_searcher_instance: Optional[HybridSearcher] = None


def get_hybrid_searcher(retriever: Optional[Retriever] = None) -> HybridSearcher:
    """
    Get or create singleton HybridSearcher instance.
    
    Args:
        retriever: Optional Retriever instance
        
    Returns:
        HybridSearcher instance
    """
    global _searcher_instance
    
    if _searcher_instance is None:
        _searcher_instance = HybridSearcher(retriever=retriever)
    
    return _searcher_instance
