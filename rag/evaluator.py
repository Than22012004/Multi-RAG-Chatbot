"""
RAG Evaluation Framework for automatic quality assessment.
Reference-free metrics using LLM-as-judge pattern.

Metrics:
    - context_relevance: Does each chunk relate to the query?
    - context_coverage: Is context sufficient to answer the query?
    - faithfulness: Are claims in response supported by context?
    - answer_relevance: Does response directly answer the query?
    - completeness: Are important context details included in response?
    - overall_score: Weighted combination of all metrics
"""

import logging
import json
import re
import sqlite3
from typing import TypedDict, List, Dict, Optional, Any
from datetime import datetime
from pathlib import Path
from dataclasses import asdict, dataclass
import time

try:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
except ImportError:
    raise ImportError(
        "LangChain Google dependencies not installed. "
        "Install with: pip install langchain-google-genai"
    )

from .config import GOOGLE_API_KEY, GEMINI_MODEL

# ============================================================================
# LOGGING SETUP
# ============================================================================
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    handler = logging.FileHandler("rag_evaluator.log")
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# ============================================================================
# TYPE DEFINITIONS
# ============================================================================

class EvalSample(TypedDict):
    """Input sample for evaluation."""
    query: str
    response: str
    retrieved_docs: List[Dict[str, Any]]


class MetricScore(TypedDict):
    """Score for a single metric."""
    score: float  # 0-1
    reasoning: str
    details: Optional[Dict[str, Any]]


class EvalResult(TypedDict):
    """Complete evaluation result for a single sample."""
    query: str
    response: str
    timestamp: str
    latency_ms: float
    
    # Retrieval metrics
    context_relevance: MetricScore
    context_coverage: MetricScore
    
    # Generation metrics
    faithfulness: MetricScore
    answer_relevance: MetricScore
    completeness: MetricScore
    
    # Summary
    overall_score: float
    metric_breakdown: Dict[str, float]


class EvalReport(TypedDict):
    """Report for batch evaluation."""
    num_samples: int
    timestamp: str
    total_latency_ms: float
    
    # Average scores
    avg_scores: Dict[str, float]
    p50_scores: Dict[str, float]
    p95_scores: Dict[str, float]
    
    # Results
    results: List[EvalResult]


# ============================================================================
# EVALUATOR IMPLEMENTATION
# ============================================================================

class RAGEvaluator:
    """
    Comprehensive RAG evaluation framework using LLM-as-judge.
    
    Evaluates both retrieval and generation quality using reference-free metrics.
    Supports batch evaluation and result persistence.
    """
    
    def __init__(self, output_dir: str = "./eval_results"):
        """
        Initialize RAG evaluator.
        
        Args:
            output_dir: Directory to save evaluation results
        """
        self.logger = logging.getLogger(f"{__name__}.RAGEvaluator")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialize LLM
        try:
            self.llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GOOGLE_API_KEY,
                temperature=0.1
            )
        except Exception as e:
            self.logger.error(f"Failed to initialize LLM: {str(e)}")
            raise
        
        # Initialize embeddings for answer relevance
        try:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model="models/text-embedding-004",
                google_api_key=GOOGLE_API_KEY
            )
        except Exception as e:
            self.logger.warning(f"Embeddings not available: {str(e)}")
            self.embeddings = None
        
        self.logger.info("RAGEvaluator initialized")
    
    # ========================================================================
    # RETRIEVAL METRICS
    # ========================================================================
    
    def _evaluate_context_relevance(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> MetricScore:
        """
        Evaluate if each chunk is relevant to the query.
        
        Args:
            query: User query
            retrieved_docs: Retrieved document chunks
            
        Returns:
            MetricScore with relevance evaluation
        """
        self.logger.info("Evaluating context relevance")
        
        if not retrieved_docs:
            return {
                "score": 0.0,
                "reasoning": "No documents retrieved",
                "details": {"chunk_scores": []}
            }
        
        # Evaluate each chunk
        doc_texts = [doc.get("text", "")[:300] for doc in retrieved_docs]
        
        prompt = f"""Evaluate the relevance of each document chunk to the query.
A chunk is relevant if it contains information that could help answer the query.

Query: "{query}"

Chunks:
{chr(10).join([f"Chunk {i+1}: {doc}" for i, doc in enumerate(doc_texts[:5])])}

For each chunk, rate relevance (0=irrelevant, 1=highly relevant).
Respond in JSON format ONLY:
{{
    "chunk_scores": [0.9, 0.7, 0.3, ...],
    "average_score": 0.65,
    "reasoning": "brief explanation"
}}
"""
        
        try:
            response = self.llm.invoke(prompt)
            json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
            
            if json_match:
                result = json.loads(json_match.group())
                avg_score = float(result.get("average_score", 0.5))
                scores = result.get("chunk_scores", [])
                
                return {
                    "score": max(0.0, min(1.0, avg_score)),
                    "reasoning": result.get("reasoning", ""),
                    "details": {"chunk_scores": scores}
                }
            else:
                return {
                    "score": 0.5,
                    "reasoning": "Could not parse response",
                    "details": {"chunk_scores": []}
                }
        except Exception as e:
            self.logger.error(f"Context relevance evaluation failed: {str(e)}")
            return {
                "score": 0.5,
                "reasoning": f"Error: {str(e)}",
                "details": None
            }
    
    def _evaluate_context_coverage(
        self,
        query: str,
        context: str
    ) -> MetricScore:
        """
        Evaluate if context is sufficient to answer the query.
        
        Args:
            query: User query
            context: Combined context from retrieved documents
            
        Returns:
            MetricScore with coverage evaluation
        """
        self.logger.info("Evaluating context coverage")
        
        prompt = f"""Evaluate if the following context contains sufficient information to answer the query.
Consider both direct answers and information that could be combined to answer the query.

Query: "{query}"

Context:
{context[:1500]}

Does the context have enough information to answer the query?
- 0.0: No information available
- 0.3: Very limited, mostly irrelevant
- 0.5: Some information but significant gaps
- 0.7: Most information available, minor gaps
- 1.0: Complete information to fully answer

Respond in JSON format ONLY:
{{
    "score": 0.75,
    "missing_aspects": ["aspect1", "aspect2"],
    "reasoning": "explanation"
}}
"""
        
        try:
            response = self.llm.invoke(prompt)
            json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
            
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("score", 0.5))
                
                return {
                    "score": max(0.0, min(1.0, score)),
                    "reasoning": result.get("reasoning", ""),
                    "details": {"missing_aspects": result.get("missing_aspects", [])}
                }
            else:
                return {
                    "score": 0.5,
                    "reasoning": "Could not parse response",
                    "details": None
                }
        except Exception as e:
            self.logger.error(f"Context coverage evaluation failed: {str(e)}")
            return {
                "score": 0.5,
                "reasoning": f"Error: {str(e)}",
                "details": None
            }
    
    # ========================================================================
    # GENERATION METRICS
    # ========================================================================
    
    def _evaluate_faithfulness(
        self,
        response: str,
        context: str
    ) -> MetricScore:
        """
        Evaluate if response claims are grounded in context.
        Decomposes response into atomic facts and checks each.
        
        Args:
            response: Generated response
            context: Retrieved context
            
        Returns:
            MetricScore with faithfulness evaluation
        """
        self.logger.info("Evaluating faithfulness")
        
        prompt = f"""Decompose the response into atomic facts (simple, self-contained claims).
Then evaluate if each fact is supported by the context.

Context:
{context[:1500]}

Response:
{response}

Respond in JSON format ONLY:
{{
    "atomic_facts": [
        {{"claim": "fact1", "supported": true}},
        {{"claim": "fact2", "supported": false}}
    ],
    "total_facts": 5,
    "supported_facts": 4,
    "faithfulness_score": 0.8,
    "reasoning": "explanation"
}}

faithfulness_score = supported_facts / total_facts
"""
        
        try:
            response_obj = self.llm.invoke(prompt)
            json_match = re.search(r'\{.*\}', response_obj.content, re.DOTALL)
            
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("faithfulness_score", 0.5))
                
                unsupported = [
                    f["claim"] for f in result.get("atomic_facts", [])
                    if not f.get("supported", True)
                ]
                
                return {
                    "score": max(0.0, min(1.0, score)),
                    "reasoning": result.get("reasoning", ""),
                    "details": {
                        "total_facts": result.get("total_facts", 0),
                        "supported_facts": result.get("supported_facts", 0),
                        "unsupported_claims": unsupported
                    }
                }
            else:
                return {
                    "score": 0.5,
                    "reasoning": "Could not parse response",
                    "details": None
                }
        except Exception as e:
            self.logger.error(f"Faithfulness evaluation failed: {str(e)}")
            return {
                "score": 0.5,
                "reasoning": f"Error: {str(e)}",
                "details": None
            }
    
    def _evaluate_answer_relevance(
        self,
        query: str,
        response: str
    ) -> MetricScore:
        """
        Evaluate if response directly answers the query.
        Uses embedding similarity: regenerate question from response.
        
        Args:
            query: Original query
            response: Generated response
            
        Returns:
            MetricScore with relevance evaluation
        """
        self.logger.info("Evaluating answer relevance")
        
        if not self.embeddings:
            self.logger.warning("Embeddings not available, using LLM fallback")
            return self._evaluate_answer_relevance_llm(query, response)
        
        try:
            # Generate hypothetical question from response
            prompt = f"""Generate a question that the following response would answer.
The question should be specific and single-focused.

Response: "{response}"

Question:"""
            
            regen_question = self.llm.invoke(prompt).content.strip()
            
            # Compute similarity
            query_embed = self.embeddings.embed_query(query)
            regen_embed = self.embeddings.embed_query(regen_question)
            
            # Cosine similarity
            dot_product = sum(a * b for a, b in zip(query_embed, regen_embed))
            norm_a = sum(a ** 2 for a in query_embed) ** 0.5
            norm_b = sum(b ** 2 for b in regen_embed) ** 0.5
            
            if norm_a == 0 or norm_b == 0:
                similarity = 0.0
            else:
                similarity = dot_product / (norm_a * norm_b)
            
            # Convert to 0-1 range (-1 to 1 becomes 0 to 1)
            score = (similarity + 1) / 2
            
            return {
                "score": max(0.0, min(1.0, score)),
                "reasoning": f"Regenerated question: '{regen_question}', similarity: {similarity:.2f}",
                "details": {"similarity": similarity, "regenerated_question": regen_question}
            }
        except Exception as e:
            self.logger.error(f"Answer relevance evaluation failed: {str(e)}")
            return self._evaluate_answer_relevance_llm(query, response)
    
    def _evaluate_answer_relevance_llm(
        self,
        query: str,
        response: str
    ) -> MetricScore:
        """LLM-based fallback for answer relevance."""
        prompt = f"""Evaluate how directly and completely the response answers the query.

Query: "{query}"
Response: "{response}"

Does the response address the query?
- 0.0: Completely off-topic
- 0.3: Tangentially related
- 0.5: Partially answers the query
- 0.7: Mostly answers, some gaps
- 1.0: Directly and fully answers

Respond in JSON format ONLY:
{{
    "score": 0.8,
    "reasoning": "explanation"
}}
"""
        
        try:
            response_obj = self.llm.invoke(prompt)
            json_match = re.search(r'\{.*\}', response_obj.content, re.DOTALL)
            
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("score", 0.5))
                return {
                    "score": max(0.0, min(1.0, score)),
                    "reasoning": result.get("reasoning", ""),
                    "details": None
                }
            else:
                return {
                    "score": 0.5,
                    "reasoning": "Could not parse response",
                    "details": None
                }
        except Exception as e:
            self.logger.error(f"LLM answer relevance failed: {str(e)}")
            return {
                "score": 0.5,
                "reasoning": f"Error: {str(e)}",
                "details": None
            }
    
    def _evaluate_completeness(
        self,
        response: str,
        context: str
    ) -> MetricScore:
        """
        Evaluate if response covers important information in context.
        
        Args:
            response: Generated response
            context: Retrieved context
            
        Returns:
            MetricScore with completeness evaluation
        """
        self.logger.info("Evaluating completeness")
        
        prompt = f"""Identify key information points in the context that are important for answering the query.
Then check if the response covers these points adequately.

Context:
{context[:1500]}

Response:
{response}

Respond in JSON format ONLY:
{{
    "key_points": ["point1", "point2", "point3"],
    "covered_points": ["point1", "point3"],
    "missing_points": ["point2"],
    "completeness_score": 0.67,
    "reasoning": "explanation"
}}

completeness_score = covered_points / key_points
"""
        
        try:
            response_obj = self.llm.invoke(prompt)
            json_match = re.search(r'\{.*\}', response_obj.content, re.DOTALL)
            
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("completeness_score", 0.5))
                
                return {
                    "score": max(0.0, min(1.0, score)),
                    "reasoning": result.get("reasoning", ""),
                    "details": {
                        "key_points": result.get("key_points", []),
                        "missing_points": result.get("missing_points", [])
                    }
                }
            else:
                return {
                    "score": 0.5,
                    "reasoning": "Could not parse response",
                    "details": None
                }
        except Exception as e:
            self.logger.error(f"Completeness evaluation failed: {str(e)}")
            return {
                "score": 0.5,
                "reasoning": f"Error: {str(e)}",
                "details": None
            }
    
    # ========================================================================
    # EVALUATION ORCHESTRATION
    # ========================================================================
    
    def evaluate_single(
        self,
        query: str,
        response: str,
        retrieved_docs: List[Dict[str, Any]]
    ) -> EvalResult:
        """
        Evaluate a single query-response pair.
        
        Args:
            query: User query
            response: Generated response
            retrieved_docs: Retrieved documents
            
        Returns:
            Complete evaluation result
        """
        self.logger.info(f"Evaluating single sample: {query[:50]}...")
        start_time = time.time()
        
        # Build context
        context_parts = []
        for doc in retrieved_docs[:5]:
            text = doc.get("text", "")[:300]
            context_parts.append(text)
        context = "\n\n".join(context_parts)
        
        # Evaluate retrieval metrics
        context_relevance = self._evaluate_context_relevance(query, retrieved_docs)
        context_coverage = self._evaluate_context_coverage(query, context)
        
        # Evaluate generation metrics
        faithfulness = self._evaluate_faithfulness(response, context)
        answer_relevance = self._evaluate_answer_relevance(query, response)
        completeness = self._evaluate_completeness(response, context)
        
        # Calculate overall score (weighted average)
        overall_score = (
            faithfulness["score"] * 0.35 +
            answer_relevance["score"] * 0.25 +
            context_relevance["score"] * 0.25 +
            completeness["score"] * 0.15
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        result: EvalResult = {
            "query": query,
            "response": response,
            "timestamp": datetime.now().isoformat(),
            "latency_ms": latency_ms,
            "context_relevance": context_relevance,
            "context_coverage": context_coverage,
            "faithfulness": faithfulness,
            "answer_relevance": answer_relevance,
            "completeness": completeness,
            "overall_score": overall_score,
            "metric_breakdown": {
                "faithfulness": faithfulness["score"],
                "answer_relevance": answer_relevance["score"],
                "context_relevance": context_relevance["score"],
                "context_coverage": context_coverage["score"],
                "completeness": completeness["score"]
            }
        }
        
        self.logger.info(f"Evaluation complete. Overall score: {overall_score:.2f}")
        return result
    
    def evaluate_batch(self, samples: List[EvalSample]) -> EvalReport:
        """
        Evaluate multiple samples in batch.
        
        Args:
            samples: List of evaluation samples
            
        Returns:
            Batch evaluation report
        """
        self.logger.info(f"Starting batch evaluation of {len(samples)} samples")
        start_time = time.time()
        
        results = []
        for i, sample in enumerate(samples):
            self.logger.info(f"Evaluating sample {i+1}/{len(samples)}")
            result = self.evaluate_single(
                query=sample["query"],
                response=sample["response"],
                retrieved_docs=sample["retrieved_docs"]
            )
            results.append(result)
        
        total_latency_ms = (time.time() - start_time) * 1000
        
        # Calculate statistics
        all_scores = {
            "faithfulness": [],
            "answer_relevance": [],
            "context_relevance": [],
            "context_coverage": [],
            "completeness": [],
            "overall": []
        }
        
        for result in results:
            breakdown = result["metric_breakdown"]
            all_scores["faithfulness"].append(breakdown["faithfulness"])
            all_scores["answer_relevance"].append(breakdown["answer_relevance"])
            all_scores["context_relevance"].append(breakdown["context_relevance"])
            all_scores["context_coverage"].append(breakdown["context_coverage"])
            all_scores["completeness"].append(breakdown["completeness"])
            all_scores["overall"].append(result["overall_score"])
        
        # Calculate percentiles
        def calc_percentile(scores: List[float], p: int) -> float:
            if not scores:
                return 0.0
            sorted_scores = sorted(scores)
            idx = int((p / 100) * len(sorted_scores))
            return sorted_scores[min(idx, len(sorted_scores) - 1)]
        
        avg_scores = {k: sum(v) / len(v) if v else 0.0 for k, v in all_scores.items()}
        p50_scores = {k: calc_percentile(v, 50) for k, v in all_scores.items()}
        p95_scores = {k: calc_percentile(v, 95) for k, v in all_scores.items()}
        
        report: EvalReport = {
            "num_samples": len(samples),
            "timestamp": datetime.now().isoformat(),
            "total_latency_ms": total_latency_ms,
            "avg_scores": avg_scores,
            "p50_scores": p50_scores,
            "p95_scores": p95_scores,
            "results": results
        }
        
        # Save report
        self._save_report(report)
        
        self.logger.info(
            f"Batch evaluation complete. "
            f"Avg overall score: {avg_scores['overall']:.2f}, "
            f"Total time: {total_latency_ms:.0f}ms"
        )
        
        return report
    
    # ========================================================================
    # PERSISTENCE
    # ========================================================================
    
    def _save_report(self, report: EvalReport) -> Path:
        """
        Save evaluation report to JSON file.
        
        Args:
            report: Evaluation report
            
        Returns:
            Path to saved file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = self.output_dir / f"eval_{timestamp}.json"
        
        try:
            with open(filepath, "w") as f:
                json.dump(report, f, indent=2, default=str)
            
            self.logger.info(f"Report saved to {filepath}")
            return filepath
        except Exception as e:
            self.logger.error(f"Failed to save report: {str(e)}")
            raise
    
    def load_report(self, filepath: str) -> EvalReport:
        """
        Load evaluation report from JSON file.
        
        Args:
            filepath: Path to report file
            
        Returns:
            Loaded report
        """
        try:
            with open(filepath, "r") as f:
                report = json.load(f)
            
            self.logger.info(f"Report loaded from {filepath}")
            return report
        except Exception as e:
            self.logger.error(f"Failed to load report: {str(e)}")
            raise
    
    def get_recent_evaluations(self, limit: int = 10) -> List[Path]:
        """
        Get recent evaluation report files.
        
        Args:
            limit: Maximum number of files to return
            
        Returns:
            List of file paths sorted by modification time
        """
        files = sorted(
            self.output_dir.glob("eval_*.json"),
            key=lambda x: x.stat().st_mtime,
            reverse=True
        )
        return files[:limit]


# ============================================================================
# INITIALIZATION HELPER
# ============================================================================

_evaluator_instance: Optional[RAGEvaluator] = None


def get_evaluator(output_dir: str = "./eval_results") -> RAGEvaluator:
    """
    Get or create singleton RAGEvaluator instance.
    
    Args:
        output_dir: Directory for evaluation results
        
    Returns:
        RAGEvaluator instance
    """
    global _evaluator_instance
    
    if _evaluator_instance is None:
        _evaluator_instance = RAGEvaluator(output_dir=output_dir)
    
    return _evaluator_instance
