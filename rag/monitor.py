"""
System Monitoring and Logging module.
Tracks request metrics, latencies, token usage, and system health.

Features:
    - Structured JSON logging to disk
    - Latency tracking with @monitor_latency decorator
    - Request-level metrics aggregation
    - SQLite-based persistence for metrics
    - Dashboard data export for Streamlit
"""

import logging
import json
import sqlite3
import functools
import time
import uuid
from typing import Dict, List, Optional, Any, Callable
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, asdict
import statistics

# ============================================================================
# SETUP
# ============================================================================

# Create logs directory relative to this module (absolute path)
MODULE_DIR = Path(__file__).parent.parent  # Go to project root
LOG_DIR = MODULE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True, parents=True)

METRICS_DB = LOG_DIR / "metrics.db"

# ============================================================================
# TYPE DEFINITIONS
# ============================================================================

@dataclass
class RequestMetrics:
    """Metrics for a single request."""
    request_id: str
    timestamp: str
    query_length: int
    
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    
    num_docs_retrieved: int
    avg_relevance_score: float
    
    tokens_used: int
    model_used: str
    
    error: Optional[str] = None
    error_type: Optional[str] = None
    status: str = "success"


class AggregatedStats:
    """Aggregated statistics for a time period."""
    
    def __init__(self):
        self.p50_latency_ms: float = 0.0
        self.p95_latency_ms: float = 0.0
        self.p99_latency_ms: float = 0.0
        self.avg_latency_ms: float = 0.0
        
        self.success_rate: float = 0.0
        self.total_requests: int = 0
        self.success_count: int = 0
        self.error_count: int = 0
        
        self.avg_docs_retrieved: float = 0.0
        self.avg_tokens_used: float = 0.0
        
        self.error_breakdown: Dict[str, int] = {}
        self.hourly_breakdown: List[Dict[str, Any]] = []


# ============================================================================
# STRUCTURED LOGGER
# ============================================================================

class StructuredLogger:
    """JSON structured logging for requests."""
    
    def __init__(self, log_name: str = "rag_system"):
        """Initialize structured logger."""
        self.log_file = LOG_DIR / f"{log_name}_{datetime.now().strftime('%Y%m%d')}.log"
        self.logger = logging.getLogger(log_name)
        self.logger.setLevel(logging.DEBUG)
        
        # File handler with JSON formatting
        if not self.logger.handlers:
            file_handler = logging.FileHandler(self.log_file)
            file_handler.setLevel(logging.DEBUG)
            
            # Simple text formatter, we'll add JSON in log_event
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            file_handler.setFormatter(formatter)
            self.logger.addHandler(file_handler)
    
    def log_request(self, metrics: RequestMetrics):
        """Log request metrics in JSON format."""
        log_entry = {
            "timestamp": metrics.timestamp,
            "request_id": metrics.request_id,
            "type": "request_metrics",
            **asdict(metrics)
        }
        
        with open(self.log_file.with_suffix(".jsonl"), "a") as f:
            f.write(json.dumps(log_entry) + "\n")
        
        self.logger.info(f"Request {metrics.request_id}: {metrics.status}")


# ============================================================================
# DECORATOR FOR LATENCY TRACKING
# ============================================================================

def monitor_latency(func: Callable) -> Callable:
    """
    Decorator to measure function execution latency.
    
    Usage:
        @monitor_latency
        def my_function():
            pass
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            latency_ms = (time.time() - start_time) * 1000
            
            # Log latency
            logger = logging.getLogger(__name__)
            logger.debug(f"{func.__name__} executed in {latency_ms:.1f}ms")
            
            return result
        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            logger = logging.getLogger(__name__)
            logger.error(f"{func.__name__} failed after {latency_ms:.1f}ms: {str(e)}")
            raise
    
    return wrapper


# ============================================================================
# SYSTEM MONITOR
# ============================================================================

class SystemMonitor:
    """
    Comprehensive system monitoring and metrics tracking.
    
    Tracks:
    - Request-level latencies and performance
    - Document retrieval metrics
    - Token usage
    - Error rates and types
    - Hourly/daily aggregations
    """
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize system monitor.
        
        Args:
            db_path: Path to SQLite metrics database
        """
        self.db_path = db_path or str(METRICS_DB)
        self.structured_logger = StructuredLogger()
        self.logger = logging.getLogger(f"{__name__}.SystemMonitor")
        
        # Initialize database
        self._init_db()
        self.logger.info("SystemMonitor initialized")
    
    def _init_db(self):
        """Initialize SQLite database for metrics."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create requests table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS requests (
                    request_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    query_length INTEGER,
                    
                    retrieval_latency_ms REAL,
                    generation_latency_ms REAL,
                    total_latency_ms REAL,
                    
                    num_docs_retrieved INTEGER,
                    avg_relevance_score REAL,
                    
                    tokens_used INTEGER,
                    model_used TEXT,
                    
                    error TEXT,
                    error_type TEXT,
                    status TEXT,
                    
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create hourly aggregates table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS hourly_metrics (
                    hour_key TEXT PRIMARY KEY,
                    total_requests INTEGER,
                    success_count INTEGER,
                    error_count INTEGER,
                    
                    p50_latency_ms REAL,
                    p95_latency_ms REAL,
                    p99_latency_ms REAL,
                    avg_latency_ms REAL,
                    
                    avg_docs_retrieved REAL,
                    avg_tokens_used REAL,
                    
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            conn.commit()
            conn.close()
            self.logger.info(f"Database initialized: {self.db_path}")
        except Exception as e:
            self.logger.error(f"Failed to initialize database: {str(e)}")
    
    def log_request(
        self,
        query_length: int,
        retrieval_latency_ms: float,
        generation_latency_ms: float,
        num_docs_retrieved: int,
        avg_relevance_score: float,
        tokens_used: int,
        model_used: str,
        error: Optional[str] = None
    ) -> str:
        """
        Log a request with its metrics.
        
        Args:
            query_length: Length of query in characters
            retrieval_latency_ms: Time spent retrieving documents
            generation_latency_ms: Time spent generating response
            num_docs_retrieved: Number of documents retrieved
            avg_relevance_score: Average relevance score of documents
            tokens_used: Tokens used in generation
            model_used: Model name used
            error: Error message if request failed
            
        Returns:
            Request ID
        """
        request_id = str(uuid.uuid4())
        timestamp = datetime.now().isoformat()
        total_latency_ms = retrieval_latency_ms + generation_latency_ms
        
        status = "error" if error else "success"
        error_type = None
        if error:
            error_type = type(error).__name__ if isinstance(error, Exception) else "Unknown"
        
        metrics = RequestMetrics(
            request_id=request_id,
            timestamp=timestamp,
            query_length=query_length,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            total_latency_ms=total_latency_ms,
            num_docs_retrieved=num_docs_retrieved,
            avg_relevance_score=avg_relevance_score,
            tokens_used=tokens_used,
            model_used=model_used,
            error=str(error) if error else None,
            error_type=error_type,
            status=status
        )
        
        # Log to structured logger
        self.structured_logger.log_request(metrics)
        
        # Store in database
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("""
                INSERT INTO requests (
                    request_id, timestamp, query_length,
                    retrieval_latency_ms, generation_latency_ms, total_latency_ms,
                    num_docs_retrieved, avg_relevance_score,
                    tokens_used, model_used,
                    error, error_type, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                request_id, timestamp, query_length,
                retrieval_latency_ms, generation_latency_ms, total_latency_ms,
                num_docs_retrieved, avg_relevance_score,
                tokens_used, model_used,
                metrics.error, error_type, status
            ))
            
            conn.commit()
            conn.close()
            
            self.logger.info(f"Logged request {request_id}: {total_latency_ms:.0f}ms")
        except Exception as e:
            self.logger.error(f"Failed to log request to database: {str(e)}")
        
        
        return request_id
    
    def get_stats(self, last_n_hours: int = 24) -> AggregatedStats:
        """
        Get aggregated statistics for the last N hours.
        
        Args:
            last_n_hours: Number of hours to look back
            
        Returns:
            AggregatedStats object
        """
        stats = AggregatedStats()
        
        try:
            cutoff_time = (datetime.now() - timedelta(hours=last_n_hours)).isoformat()
            
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Get all requests in time window
            cursor.execute("""
                SELECT total_latency_ms, status, error_type, num_docs_retrieved, tokens_used
                FROM requests
                WHERE timestamp >= ?
                ORDER BY timestamp
            """, (cutoff_time,))
            
            rows = cursor.fetchall()
            conn.close()
            
            if not rows:
                return stats
            
            latencies = []
            error_counts = {}
            doc_counts = []
            token_counts = []
            
            for latency, status, error_type, num_docs, tokens in rows:
                latencies.append(latency)
                doc_counts.append(num_docs or 0)
                token_counts.append(tokens or 0)
                
                if status == "success":
                    stats.success_count += 1
                else:
                    stats.error_count += 1
                    if error_type:
                        error_counts[error_type] = error_counts.get(error_type, 0) + 1
            
            stats.total_requests = len(rows)
            stats.success_rate = stats.success_count / stats.total_requests if stats.total_requests > 0 else 0
            stats.error_breakdown = error_counts
            
            if latencies:
                sorted_latencies = sorted(latencies)
                stats.avg_latency_ms = statistics.mean(latencies)
                stats.p50_latency_ms = sorted_latencies[len(sorted_latencies) // 2]
                stats.p95_latency_ms = sorted_latencies[int(len(sorted_latencies) * 0.95)]
                stats.p99_latency_ms = sorted_latencies[int(len(sorted_latencies) * 0.99)]
            
            if doc_counts:
                stats.avg_docs_retrieved = statistics.mean(doc_counts)
            
            if token_counts:
                stats.avg_tokens_used = statistics.mean(token_counts)
            
            self.logger.info(f"Stats computed for last {last_n_hours}h: {stats.total_requests} requests")
        except Exception as e:
            self.logger.error(f"Failed to compute stats: {str(e)}")
        
        return stats
    
    def get_hourly_breakdown(self) -> List[Dict[str, Any]]:
        """
        Get hourly breakdown of metrics.
        
        Returns:
            List of hourly metric dictionaries
        """
        breakdown = []
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Group by hour
            cursor.execute("""
                SELECT 
                    strftime('%Y-%m-%d %H:00:00', timestamp) as hour_key,
                    COUNT(*) as total,
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) as success_count,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) as error_count,
                    AVG(total_latency_ms) as avg_latency,
                    AVG(num_docs_retrieved) as avg_docs,
                    AVG(tokens_used) as avg_tokens
                FROM requests
                WHERE timestamp >= datetime('now', '-24 hours')
                GROUP BY hour_key
                ORDER BY hour_key
            """)
            
            rows = cursor.fetchall()
            conn.close()
            
            breakdown = [
                {
                    "hour": row[0],
                    "total_requests": row[1],
                    "success_count": row[2],
                    "error_count": row[3],
                    "avg_latency_ms": row[4],
                    "avg_docs_retrieved": row[5],
                    "avg_tokens_used": row[6]
                }
                for row in rows
            ]
        except Exception as e:
            self.logger.error(f"Failed to get hourly breakdown: {str(e)}")
        
        return breakdown
    
    def export_dashboard_data(self) -> Dict[str, Any]:
        """
        Export aggregated data for Streamlit dashboard.
        
        Returns:
            Dictionary with dashboard-ready data
        """
        stats_24h = self.get_stats(last_n_hours=24)
        stats_1h = self.get_stats(last_n_hours=1)
        hourly = self.get_hourly_breakdown()
        
        return {
            "last_24h": {
                "total_requests": stats_24h.total_requests,
                "success_rate": stats_24h.success_rate,
                "p50_latency_ms": stats_24h.p50_latency_ms,
                "p95_latency_ms": stats_24h.p95_latency_ms,
                "p99_latency_ms": stats_24h.p99_latency_ms,
                "avg_latency_ms": stats_24h.avg_latency_ms,
                "avg_docs_retrieved": stats_24h.avg_docs_retrieved,
                "avg_tokens_used": stats_24h.avg_tokens_used,
                "error_breakdown": stats_24h.error_breakdown
            },
            "last_1h": {
                "total_requests": stats_1h.total_requests,
                "success_rate": stats_1h.success_rate,
                "p50_latency_ms": stats_1h.p50_latency_ms,
                "p95_latency_ms": stats_1h.p95_latency_ms,
                "avg_latency_ms": stats_1h.avg_latency_ms,
                "avg_docs_retrieved": stats_1h.avg_docs_retrieved
            },
            "hourly_breakdown": hourly
        }


# ============================================================================
# METRICS AGGREGATOR
# ============================================================================

class MetricsAggregator:
    """
    Helper class for computing aggregated metrics.
    """
    
    def __init__(self, monitor: SystemMonitor):
        """
        Initialize aggregator.
        
        Args:
            monitor: SystemMonitor instance
        """
        self.monitor = monitor
    
    def get_stats(self, last_n_hours: int = 24) -> AggregatedStats:
        """Get aggregated stats. See SystemMonitor.get_stats()."""
        return self.monitor.get_stats(last_n_hours=last_n_hours)
    
    def get_hourly_breakdown(self) -> List[Dict[str, Any]]:
        """Get hourly breakdown. See SystemMonitor.get_hourly_breakdown()."""
        return self.monitor.get_hourly_breakdown()
    
    def export_dashboard_data(self) -> Dict[str, Any]:
        """Export dashboard data. See SystemMonitor.export_dashboard_data()."""
        return self.monitor.export_dashboard_data()


# ============================================================================
# INITIALIZATION HELPERS
# ============================================================================

_monitor_instance: Optional[SystemMonitor] = None
_aggregator_instance: Optional[MetricsAggregator] = None


def get_monitor(db_path: Optional[str] = None) -> SystemMonitor:
    """Get or create singleton SystemMonitor instance."""
    global _monitor_instance
    
    if _monitor_instance is None:
        if db_path is None:
            db_path = str(METRICS_DB)
        _monitor_instance = SystemMonitor(db_path=db_path)
    
    return _monitor_instance


def get_aggregator() -> MetricsAggregator:
    """Get or create singleton MetricsAggregator instance."""
    global _aggregator_instance
    
    if _aggregator_instance is None:
        monitor = get_monitor()
        _aggregator_instance = MetricsAggregator(monitor)
    
    return _aggregator_instance
