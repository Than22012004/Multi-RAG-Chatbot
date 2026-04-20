"""
Agentic RAG module using LangGraph.
Implements self-planning agent with query analysis, iterative retrieval, 
relevance checking, query rewriting, and hallucination detection.

Key Features:
    - Dynamic query analysis and intent classification
    - Iterative retrieval with relevance feedback
    - Query rewriting for improved retrieval
    - LLM-based hallucination detection
    - Tool integration (web search, calculator, document lookup)
    - Comprehensive logging and error handling
"""

import logging
import json
import time
import re
from typing import TypedDict, List, Dict, Optional, Any
from datetime import datetime
from uuid import uuid4
import math

try:
    from langgraph.graph import StateGraph, END
    from langchain_google_genai import ChatGoogleGenerativeAI
except ImportError:
    raise ImportError(
        "LangGraph and/or LangChain Google dependencies not installed. "
        "Install with: pip install langgraph langchain-google-genai"
    )

try:
    from duckduckgo_search import DDGS
    HAS_DUCKDUCKGO = True
except ImportError:
    HAS_DUCKDUCKGO = False

try:
    import numexpr
    HAS_NUMEXPR = True
except ImportError:
    HAS_NUMEXPR = False

try:
    import langdetect
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False

from .config import GOOGLE_API_KEY, GEMINI_MODEL
from .retriever import Retriever
from .generator import Generator

# ============================================================================
# LOGGING SETUP
# ============================================================================
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    handler = logging.FileHandler("rag_agent.log")
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

# ============================================================================
# TYPE DEFINITIONS
# ============================================================================

class SearchResult(TypedDict):
    """Result from search tools."""
    text: str
    source: str
    title: Optional[str]
    url: Optional[str]


class RetrievedDoc(TypedDict):
    """Retrieved document chunk."""
    text: str
    metadata: Dict[str, Any]
    relevance_score: float


class AgentState(TypedDict, total=False):
    """State for the agent StateGraph."""
    # Input/Output
    query: str
    response: str
    chat_history: List[Dict[str, str]]
    
    # Analysis
    intent: str  # factual / conceptual / calculation / comparison
    sub_questions: List[str]
    rewritten_query: Optional[str]
    rewrite_count: int
    
    # Retrieval
    retrieved_docs: List[RetrievedDoc]
    context: str
    
    # Evaluation scores
    relevance_score: float
    hallucination_score: float
    
    # Tracking
    iteration_count: int
    tool_calls: List[Dict[str, Any]]
    should_continue_rewriting: bool
    should_continue_regenerating: bool
    
    # Metadata
    request_id: str
    start_time: float


class AgentResult(TypedDict):
    """Final output from agent."""
    response: str
    sources: List[Dict[str, str]]
    reasoning_steps: List[str]
    tools_used: List[str]
    total_latency_ms: float
    intent: str
    request_id: str


class ToolResult(TypedDict):
    """Result from a tool call."""
    tool_name: str
    success: bool
    result: Any
    error: Optional[str]


# ============================================================================
# TOOL IMPLEMENTATIONS
# ============================================================================

class ToolExecutor:
    """Executes tools available to the agent."""
    
    def __init__(self):
        """Initialize tool executor."""
        self.logger = logging.getLogger(f"{__name__}.ToolExecutor")
    
    def web_search(self, query: str, max_results: int = 5) -> ToolResult:
        """
        Search the web using DuckDuckGo.
        
        Args:
            query: Search query
            max_results: Maximum results to return
            
        Returns:
            ToolResult with search results
        """
        if not HAS_DUCKDUCKGO:
            return {
                "tool_name": "web_search",
                "success": False,
                "result": None,
                "error": "duckduckgo_search not installed"
            }
        
        try:
            self.logger.info(f"Web search initiated for: {query}")
            ddgs = DDGS()
            results = ddgs.text(query, max_results=max_results)
            
            formatted_results = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", "")
                }
                for r in results
            ]
            
            self.logger.info(f"Web search returned {len(formatted_results)} results")
            return {
                "tool_name": "web_search",
                "success": True,
                "result": formatted_results,
                "error": None
            }
        except Exception as e:
            self.logger.error(f"Web search failed: {str(e)}")
            return {
                "tool_name": "web_search",
                "success": False,
                "result": None,
                "error": str(e)
            }
    
    def calculator(self, expression: str) -> ToolResult:
        """
        Evaluate mathematical expression safely.
        
        Args:
            expression: Mathematical expression (e.g., "2 * 3 + 4")
            
        Returns:
            ToolResult with calculation result
        """
        if not HAS_NUMEXPR:
            return {
                "tool_name": "calculator",
                "success": False,
                "result": None,
                "error": "numexpr not installed"
            }
        
        try:
            # Sanitize expression: only allow numbers and basic operators
            if not re.match(r'^[\d\.\s\+\-\*/\(\)]+$', expression):
                return {
                    "tool_name": "calculator",
                    "success": False,
                    "result": None,
                    "error": "Invalid expression format"
                }
            
            self.logger.info(f"Calculator evaluating: {expression}")
            result = numexpr.evaluate(expression)
            
            self.logger.info(f"Calculator result: {result}")
            return {
                "tool_name": "calculator",
                "success": True,
                "result": float(result) if isinstance(result, (int, float)) else result,
                "error": None
            }
        except Exception as e:
            self.logger.error(f"Calculator failed: {str(e)}")
            return {
                "tool_name": "calculator",
                "success": False,
                "result": None,
                "error": str(e)
            }
    
    def document_lookup(self, query: str, retriever: Retriever) -> ToolResult:
        """
        Look up documents in knowledge base by metadata.
        
        Args:
            query: Search query
            retriever: Retriever instance
            
        Returns:
            ToolResult with matching documents
        """
        try:
            self.logger.info(f"Document lookup for: {query}")
            results = retriever.retrieve(query, top_k_text=3, top_k_image=1)
            
            # Extract metadata
            doc_info = [
                {
                    "filename": r.get("filename", "Unknown"),
                    "source_type": r.get("source_type", "Unknown"),
                    "page": r.get("page"),
                    "timestamp": r.get("timestamp"),
                }
                for r in results[:3]
            ]
            
            self.logger.info(f"Document lookup returned {len(doc_info)} documents")
            return {
                "tool_name": "document_lookup",
                "success": True,
                "result": doc_info,
                "error": None
            }
        except Exception as e:
            self.logger.error(f"Document lookup failed: {str(e)}")
            return {
                "tool_name": "document_lookup",
                "success": False,
                "result": None,
                "error": str(e)
            }


# ============================================================================
# QUERY ANALYZER
# ============================================================================

class QueryAnalyzer:
    """Analyzes user queries to determine intent and break down complex queries."""
    
    def __init__(self, llm: ChatGoogleGenerativeAI):
        """
        Initialize query analyzer.
        
        Args:
            llm: Language model for analysis
        """
        self.llm = llm
        self.logger = logging.getLogger(f"{__name__}.QueryAnalyzer")
    
    def analyze(self, query: str) -> tuple[str, List[str]]:
        """
        Analyze query intent and decompose into sub-questions.
        
        Args:
            query: User query
            
        Returns:
            Tuple of (intent, sub_questions)
        """
        self.logger.info(f"Analyzing query: {query}")
        
        prompt = f"""Analyze the following query and provide:
1. Intent classification (one of: factual, conceptual, calculation, comparison)
2. Sub-questions if the query is complex (break it down into simpler parts)

Query: "{query}"

Respond in JSON format ONLY:
{{
    "intent": "factual|conceptual|calculation|comparison",
    "sub_questions": ["question1", "question2", ...],
    "reasoning": "brief explanation"
}}

If the query is simple, sub_questions can be an empty list.
"""
        
        try:
            response = self.llm.invoke(prompt)
            response_text = response.content
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                analysis = json.loads(json_match.group())
                intent = analysis.get("intent", "factual")
                sub_questions = analysis.get("sub_questions", [])
                
                self.logger.info(f"Query analysis result - Intent: {intent}, Sub-questions: {len(sub_questions)}")
                return intent, sub_questions
            else:
                self.logger.warning("Could not extract JSON from analysis response")
                return "factual", []
        except Exception as e:
            self.logger.error(f"Query analysis failed: {str(e)}")
            return "factual", []


# ============================================================================
# RELEVANCE CHECKER
# ============================================================================

class RelevanceChecker:
    """Evaluates relevance of retrieved context to the query."""
    
    def __init__(self, llm: ChatGoogleGenerativeAI):
        """
        Initialize relevance checker.
        
        Args:
            llm: Language model for evaluation
        """
        self.llm = llm
        self.logger = logging.getLogger(f"{__name__}.RelevanceChecker")
    
    def check(self, query: str, docs: List[RetrievedDoc]) -> float:
        """
        Check relevance of retrieved documents to query.
        
        Args:
            query: Original query
            docs: Retrieved documents
            
        Returns:
            Relevance score (0-1)
        """
        if not docs:
            self.logger.warning("No documents to check")
            return 0.0
        
        self.logger.info(f"Checking relevance for {len(docs)} documents")
        
        # Concatenate document texts
        doc_text = "\n\n".join([f"Doc {i+1}: {doc['text'][:300]}" for i, doc in enumerate(docs[:3])])
        
        prompt = f"""Evaluate if the following retrieved documents are relevant to answer this query.
Only consider relevance - not completeness.
A document is relevant even if it's partially relevant or requires combination with other docs.

Query: "{query}"

Retrieved documents:
{doc_text}

Rate on a scale of 0 to 1:
- 0.0: Completely irrelevant
- 0.3: Marginally relevant (some connection but mostly off-topic)
- 0.5: Moderately relevant (contains some useful information)
- 0.7: Relevant (contains useful information but may lack depth)
- 1.0: Highly relevant (directly addresses the query)

Respond with ONLY a number (e.g., 0.75) and a brief explanation:
"""
        
        try:
            response = self.llm.invoke(prompt)
            response_text = response.content.strip()
            
            # Extract score
            numbers = re.findall(r'0\.\d+|1\.0|1|0', response_text)
            if numbers:
                score = float(numbers[0])
                score = max(0.0, min(1.0, score))  # Clamp to [0, 1]
                self.logger.info(f"Relevance score: {score}")
                return score
            else:
                self.logger.warning("Could not extract score from relevance response")
                return 0.5
        except Exception as e:
            self.logger.error(f"Relevance check failed: {str(e)}")
            return 0.5


# ============================================================================
# HALLUCINATION CHECKER
# ============================================================================

class HallucinationChecker:
    """Detects hallucinations in generated responses."""
    
    def __init__(self, llm: ChatGoogleGenerativeAI):
        """
        Initialize hallucination checker.
        
        Args:
            llm: Language model for checking
        """
        self.llm = llm
        self.logger = logging.getLogger(f"{__name__}.HallucinationChecker")
    
    def check(self, response: str, context: str) -> tuple[float, List[str]]:
        """
        Check if response is grounded in the context.
        
        Args:
            response: Generated response
            context: Retrieved context
            
        Returns:
            Tuple of (hallucination_score, unsupported_claims)
            where score is 0 (all grounded) to 1 (all hallucinated)
        """
        self.logger.info("Checking response for hallucinations")
        
        prompt = f"""Evaluate if the following response is grounded in the provided context.
Decompose the response into atomic facts and check each against the context.

Context:
{context[:1500]}

Response:
{response}

For each claim in the response:
1. Is it explicitly stated or strongly implied in the context?
2. If not, it's a hallucination.

Respond in JSON format ONLY:
{{
    "total_claims": 5,
    "supported_claims": 4,
    "unsupported_claims": ["claim1", "claim2"],
    "hallucination_score": 0.2,
    "reasoning": "brief explanation"
}}

hallucination_score = unsupported_claims / total_claims
"""
        
        try:
            response_obj = self.llm.invoke(prompt)
            response_text = response_obj.content
            
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                score = float(result.get("hallucination_score", 0.5))
                score = max(0.0, min(1.0, score))
                unsupported = result.get("unsupported_claims", [])
                
                self.logger.info(f"Hallucination score: {score}")
                return score, unsupported
            else:
                self.logger.warning("Could not extract JSON from hallucination check")
                return 0.5, []
        except Exception as e:
            self.logger.error(f"Hallucination check failed: {str(e)}")
            return 0.5, []


# ============================================================================
# AGENT GRAPH IMPLEMENTATION
# ============================================================================

class AgentRAG:
    """
    Agentic RAG system using LangGraph.
    
    Implements a multi-step reasoning pipeline with:
    - Query analysis and intent classification
    - Iterative retrieval with relevance feedback
    - Query rewriting for improvement
    - Hallucination detection
    - Tool integration (web search, calculator, document lookup)
    """
    
    def __init__(self, retriever: Optional[Retriever] = None, 
                 generator: Optional[Generator] = None):
        """
        Initialize Agentic RAG.
        
        Args:
            retriever: Retriever instance (default: new instance)
            generator: Generator instance (default: new instance)
        """
        self.logger = logging.getLogger(f"{__name__}.AgentRAG")
        self.logger.info("Initializing AgentRAG")
        
        # Initialize components
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()
        
        # Initialize LLM for agent reasoning
        try:
            self.llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=GOOGLE_API_KEY,
                temperature=0.3
            )
        except Exception as e:
            self.logger.error(f"Failed to initialize ChatGoogleGenerativeAI: {str(e)}")
            raise
        
        # Initialize tool executor and processors
        self.tool_executor = ToolExecutor()
        self.query_analyzer = QueryAnalyzer(self.llm)
        self.relevance_checker = RelevanceChecker(self.llm)
        self.hallucination_checker = HallucinationChecker(self.llm)
        
        # Build the agent graph
        self._build_graph()
        self.logger.info("AgentRAG initialization complete")
    
    def _build_graph(self):
        """Build the LangGraph StateGraph."""
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("query_analyzer", self._node_query_analyzer)
        graph.add_node("retriever_node", self._node_retriever)
        graph.add_node("relevance_checker", self._node_relevance_checker)
        graph.add_node("query_rewriter", self._node_query_rewriter)
        graph.add_node("generator_node", self._node_generator)
        graph.add_node("hallucination_checker", self._node_hallucination_checker)
        
        # Add edges
        graph.add_edge("query_analyzer", "retriever_node")
        graph.add_edge("retriever_node", "relevance_checker")
        
        # From relevance checker, route based on score
        graph.add_conditional_edges(
            "relevance_checker",
            self._route_relevance,
            {
                "rewrite": "query_rewriter",
                "generate": "generator_node"
            }
        )
        
        # From query rewriter back to retriever or generator
        graph.add_edge("query_rewriter", "retriever_node")
        
        # From generator to hallucination checker
        graph.add_edge("generator_node", "hallucination_checker")
        
        # From hallucination checker, route based on score
        graph.add_conditional_edges(
            "hallucination_checker",
            self._route_hallucination,
            {
                "regenerate": "generator_node",
                "end": END
            }
        )
        
        # Set entry point
        graph.set_entry_point("query_analyzer")
        
        self.graph = graph.compile()
        self.logger.info("Agent graph built successfully")
    
    def _node_query_analyzer(self, state: AgentState) -> AgentState:
        """Analyze query intent and decompose if needed."""
        self.logger.info(f"Query analyzer node: {state['query']}")
        
        intent, sub_questions = self.query_analyzer.analyze(state["query"])
        
        state["intent"] = intent
        state["sub_questions"] = sub_questions
        state["iteration_count"] = 0
        state["rewrite_count"] = 0
        state["tool_calls"] = []
        state["request_id"] = str(uuid4())
        state["start_time"] = time.time()
        
        return state
    
    def _node_retriever(self, state: AgentState) -> AgentState:
        """Retrieve relevant documents."""
        self.logger.info(f"Retriever node: {state.get('rewritten_query') or state['query']}")
        
        query = state.get("rewritten_query") or state["query"]
        
        try:
            results = self.retriever.retrieve(query, top_k_text=5, top_k_image=2)
            
            # Convert to RetrievedDoc format
            retrieved_docs: List[RetrievedDoc] = [
                {
                    "text": r.get("text", ""),
                    "metadata": {
                        "source_type": r.get("source_type"),
                        "filename": r.get("filename"),
                        "page": r.get("page"),
                        "timestamp": r.get("timestamp")
                    },
                    "relevance_score": 1.0 - r.get("distance", 0)
                }
                for r in results
            ]
            
            state["retrieved_docs"] = retrieved_docs
            
            # Build context string
            context_parts = []
            for i, doc in enumerate(retrieved_docs[:3]):
                meta = doc["metadata"]
                source_ref = f"[{meta.get('source_type', 'Unknown')} | {meta.get('filename', 'Unknown')}"
                if meta.get("page"):
                    source_ref += f" | Page {meta['page']}"
                elif meta.get("timestamp"):
                    source_ref += f" | {meta['timestamp']}"
                source_ref += "]"
                context_parts.append(f"{source_ref}\n{doc['text'][:500]}")
            
            state["context"] = "\n\n".join(context_parts)
            
            self.logger.info(f"Retrieved {len(retrieved_docs)} documents")
        except Exception as e:
            self.logger.error(f"Retriever failed: {str(e)}")
            state["context"] = ""
            state["retrieved_docs"] = []
        
        return state
    
    def _node_relevance_checker(self, state: AgentState) -> AgentState:
        """Check relevance of retrieved documents."""
        self.logger.info("Relevance checker node")
        
        if not state.get("retrieved_docs"):
            state["relevance_score"] = 0.3
            return state
        
        score = self.relevance_checker.check(
            state["query"],
            state["retrieved_docs"]
        )
        state["relevance_score"] = score
        
        return state
    
    def _node_query_rewriter(self, state: AgentState) -> AgentState:
        """Rewrite query to improve retrieval."""
        self.logger.info("Query rewriter node")
        
        state["rewrite_count"] = state.get("rewrite_count", 0) + 1
        
        if state["rewrite_count"] >= 2:
            self.logger.info("Max rewrites reached, continuing to generation")
            state["should_continue_rewriting"] = False
            return state
        
        prompt = f"""The retrieved documents are not sufficiently relevant to answer this query.
Rewrite the query to be clearer, more specific, or decompose it to improve retrieval.

Original query: "{state['query']}"

Rewritten query:"""
        
        try:
            response = self.llm.invoke(prompt)
            state["rewritten_query"] = response.content.strip()
            self.logger.info(f"Rewritten query: {state['rewritten_query']}")
        except Exception as e:
            self.logger.error(f"Query rewriting failed: {str(e)}")
            state["rewritten_query"] = state["query"]
        
        return state
    
    def _node_generator(self, state: AgentState) -> AgentState:
        """Generate final response."""
        self.logger.info(f"Generator node (iteration {state.get('iteration_count', 0)})")
        
        # Increment iteration count for regeneration tracking
        state["iteration_count"] = state.get("iteration_count", 0) + 1
        
        try:
            context = state.get("context", "No relevant documents found.")
            query = state.get("query", "")
            chat_history = state.get("chat_history", [])
            
            # Use the existing generator
            response = self.generator.generate(
                query=query,
                context=context,
                chat_history=chat_history
            )
            
            state["response"] = response
            self.logger.info(f"Response generated successfully (length: {len(response)})")
        except Exception as e:
            self.logger.error(f"Generation failed: {str(e)}")
            state["response"] = f"Error generating response: {str(e)}"
        
        return state
    
    def _node_hallucination_checker(self, state: AgentState) -> AgentState:
        """Check for hallucinations in the response."""
        self.logger.info("Hallucination checker node")
        
        if not state.get("context"):
            state["hallucination_score"] = 0.0
            return state
        
        score, unsupported = self.hallucination_checker.check(
            state["response"],
            state["context"]
        )
        state["hallucination_score"] = score
        
        return state
    
    def _route_relevance(self, state: AgentState) -> str:
        """Route based on relevance score."""
        score = state.get("relevance_score", 0.5)
        rewrite_count = state.get("rewrite_count", 0)
        
        # If max rewrites reached, force generation
        if rewrite_count >= 2:
            self.logger.info(f"Max rewrites ({rewrite_count}) reached, forcing generation")
            return "generate"
        
        if score < 0.5:
            self.logger.info(f"Low relevance ({score}), routing to rewriting")
            return "rewrite"
        else:
            self.logger.info(f"Sufficient relevance ({score}), routing to generation")
            return "generate"
    
    def _route_hallucination(self, state: AgentState) -> str:
        """Route based on hallucination score."""
        score = state.get("hallucination_score", 0.0)
        iteration_count = state.get("iteration_count", 0)
        
        # If max regenerations reached, force end
        if iteration_count >= 2:
            self.logger.info(f"Max regenerations ({iteration_count}) reached, forcing END")
            return "end"
        
        if score > 0.3:  # If > 30% hallucinated
            self.logger.info(f"High hallucination ({score}), regenerating (attempt {iteration_count})")
            return "regenerate"
        else:
            self.logger.info(f"Low hallucination ({score}), ending")
            return "end"
    
    def run(
        self,
        query: str,
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> AgentResult:
        """
        Run the agent on a query.
        
        Args:
            query: User query
            chat_history: Previous conversation history
            
        Returns:
            AgentResult with response, sources, and metadata
        """
        self.logger.info(f"Agent run started for query: {query}")
        start_time = time.time()
        
        # Initialize state
        state: AgentState = {
            "query": query,
            "chat_history": chat_history or [],
            "response": "",
            "context": "",
            "retrieved_docs": [],
            "intent": "factual",
            "sub_questions": [],
            "rewritten_query": None,
            "rewrite_count": 0,
            "relevance_score": 0.0,
            "hallucination_score": 0.0,
            "iteration_count": 0,
            "tool_calls": [],
            "should_continue_rewriting": True,
            "should_continue_regenerating": True
        }
        
        try:
            # Run the graph
            final_state = self.graph.invoke(state, timeout=30)  # 30 second timeout
            
            # Extract sources
            sources = [
                {
                    "filename": doc["metadata"].get("filename", "Unknown"),
                    "source_type": doc["metadata"].get("source_type", "Unknown"),
                    "page": str(doc["metadata"].get("page", "")),
                    "timestamp": doc["metadata"].get("timestamp", "")
                }
                for doc in final_state.get("retrieved_docs", [])[:5]
            ]
            
            # Extract response, with fallback if empty
            response = final_state.get("response", "").strip()
            if not response and final_state.get("retrieved_docs"):
                # If no response but we have docs, build a minimal response
                doc_summary = " ".join([
                    doc["text"][:100] for doc in final_state.get("retrieved_docs", [])[:2]
                ])
                response = f"Based on the retrieved documents: {doc_summary}"
                self.logger.warning("Response was empty, generated fallback from docs")
            elif not response:
                response = "Unable to generate a response for your query."
                self.logger.warning("Response was empty and no documents retrieved")
            
            # Build reasoning steps
            reasoning_steps = [
                f"Intent: {final_state.get('intent', 'unknown')}",
                f"Retrieved {len(final_state.get('retrieved_docs', []))} documents",
                f"Relevance score: {final_state.get('relevance_score', 0):.2f}",
                f"Hallucination score: {final_state.get('hallucination_score', 0):.2f}"
            ]
            
            if final_state.get("rewritten_query"):
                reasoning_steps.insert(2, f"Query rewritten: {final_state['rewritten_query']}")
            
            latency_ms = (time.time() - start_time) * 1000
            
            result: AgentResult = {
                "response": response,
                "sources": sources,
                "reasoning_steps": reasoning_steps,
                "tools_used": [tool["tool_name"] for tool in final_state.get("tool_calls", [])],
                "total_latency_ms": latency_ms,
                "intent": final_state.get("intent", "factual"),
                "request_id": final_state.get("request_id", "")
            }
            
            self.logger.info(f"Agent run completed in {latency_ms:.0f}ms")
            return result
            
        except Exception as e:
            self.logger.error(f"Agent run failed: {str(e)}")
            latency_ms = (time.time() - start_time) * 1000
            
            return {
                "response": f"Error: {str(e)}",
                "sources": [],
                "reasoning_steps": [f"Error: {str(e)}"],
                "tools_used": [],
                "total_latency_ms": latency_ms,
                "intent": "error",
                "request_id": ""
            }


# ============================================================================
# INITIALIZATION HELPERS
# ============================================================================

_agent_instance: Optional[AgentRAG] = None


def get_agent(retriever: Optional[Retriever] = None,
              generator: Optional[Generator] = None) -> AgentRAG:
    """
    Get or create singleton AgentRAG instance.
    
    Args:
        retriever: Optional Retriever instance
        generator: Optional Generator instance
        
    Returns:
        AgentRAG instance
    """
    global _agent_instance
    
    if _agent_instance is None:
        _agent_instance = AgentRAG(retriever=retriever, generator=generator)
    
    return _agent_instance
