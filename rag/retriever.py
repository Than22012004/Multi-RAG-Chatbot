"""
Retrieval module for searching ChromaDB collections.
Handles text and image queries with optional filtering.
"""

import chromadb
from typing import List, Optional, Dict
from .config import (
    CHROMA_DB_PATH, COLLECTION_TEXT, COLLECTION_IMAGES,
    TOP_K_TEXT, TOP_K_IMAGE,
    META_SOURCE_TYPE, META_FILENAME, META_PAGE, META_TIMESTAMP, META_IMAGE_PATH,
    SOURCE_PDF_TEXT, SOURCE_PDF_IMAGE, SOURCE_VIDEO_TRANSCRIPT
)

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    HAS_GOOGLE_EMBEDDINGS = True
except ImportError:
    HAS_GOOGLE_EMBEDDINGS = False


class Retriever:
    """Retrieve relevant context from ChromaDB."""
    
    def __init__(self):
        """Initialize retriever with ChromaDB client."""
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        
        # Get collections
        try:
            self.text_collection = self.client.get_collection(name=COLLECTION_TEXT)
        except Exception as e:
            print(f"Warning: Could not load text collection: {e}")
            self.text_collection = None
        
        try:
            self.image_collection = self.client.get_collection(name=COLLECTION_IMAGES)
        except Exception as e:
            print(f"Warning: Could not load image collection: {e}")
            self.image_collection = None
        
        # Initialize embedding function for queries
        if HAS_GOOGLE_EMBEDDINGS:
            self.embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        else:
            self.embeddings = None
        
        print("Retriever initialized")
    
    def retrieve(
        self,
        query: str,
        top_k_text: int = TOP_K_TEXT,
        top_k_image: int = TOP_K_IMAGE,
        filter_source_type: Optional[str] = None,
        filter_filename: Optional[str] = None
    ) -> List[Dict]:
        """
        Retrieve relevant chunks from database.
        
        Args:
            query: Search query
            top_k_text: Number of text results to return
            top_k_image: Number of image results to return
            filter_source_type: Filter by source type (PDF_TEXT, PDF_IMAGE, VIDEO_TRANSCRIPT)
            filter_filename: Filter by filename
            
        Returns:
            List of result dicts with text, metadata, and distance
        """
        results = []
        
        # Build where filter
        where_filter = None
        if filter_source_type or filter_filename:
            conditions = []
            if filter_source_type:
                conditions.append({META_SOURCE_TYPE: {"$eq": filter_source_type}})
            if filter_filename:
                conditions.append({META_FILENAME: {"$eq": filter_filename}})
            
            if len(conditions) == 1:
                where_filter = conditions[0]
            elif len(conditions) > 1:
                where_filter = {"$and": conditions}
        
        # Query text collection
        if self.text_collection:
            try:
                text_results = self.text_collection.query(
                    query_texts=[query],
                    n_results=top_k_text,
                    where=where_filter if not filter_source_type or "TEXT" in (filter_source_type or "") else None
                )
                
                if text_results["documents"] and text_results["documents"][0]:
                    for i, doc in enumerate(text_results["documents"][0]):
                        metadata = text_results["metadatas"][0][i]
                        distance = text_results["distances"][0][i] if text_results.get("distances") else 0
                        
                        result_dict = {
                            "text": doc,
                            "source_type": metadata.get(META_SOURCE_TYPE),
                            "filename": metadata.get(META_FILENAME),
                            "page": metadata.get(META_PAGE),
                            "timestamp": metadata.get(META_TIMESTAMP),
                            "language": metadata.get("language"),
                            "image_path": metadata.get(META_IMAGE_PATH),
                            "distance": distance
                        }
                        results.append(result_dict)
            except Exception as e:
                print(f"Error querying text collection: {e}")
        
        # Query image collection
        if self.image_collection:
            try:
                image_results = self.image_collection.query(
                    query_texts=[query],
                    n_results=top_k_image,
                    where=where_filter if not filter_source_type or "IMAGE" in (filter_source_type or "") else None
                )
                
                if image_results["documents"] and image_results["documents"][0]:
                    for i, doc in enumerate(image_results["documents"][0]):
                        metadata = image_results["metadatas"][0][i]
                        distance = image_results["distances"][0][i] if image_results.get("distances") else 0
                        
                        result_dict = {
                            "text": doc,
                            "source_type": metadata.get(META_SOURCE_TYPE),
                            "filename": metadata.get(META_FILENAME),
                            "page": metadata.get(META_PAGE),
                            "timestamp": metadata.get(META_TIMESTAMP),
                            "image_path": metadata.get(META_IMAGE_PATH),
                            "language": metadata.get("language"),
                            "distance": distance
                        }
                        results.append(result_dict)
            except Exception as e:
                print(f"Error querying image collection: {e}")
        
        # Sort by distance (lower is better) and return unique
        results.sort(key=lambda x: x.get("distance", float("inf")))
        
        # Remove duplicates based on text content
        seen = set()
        unique_results = []
        for result in results:
            text_hash = hash(result["text"][:100])
            if text_hash not in seen:
                seen.add(text_hash)
                unique_results.append(result)
        
        return unique_results[:max(top_k_text, top_k_image)]
    
    def format_context(self, results: List[Dict]) -> str:
        """
        Format retrieval results into context string for prompt.
        
        Args:
            results: List of result dicts from retrieve()
            
        Returns:
            Formatted context string
        """
        if not results:
            return "Không tìm thấy tài liệu liên quan."
        
        context_parts = []
        context_parts.append("=== CONTEXT VỪA LẤY ===\n")
        
        for i, result in enumerate(results, 1):
            source_type = result.get("source_type", "Unknown")
            filename = result.get("filename", "Unknown")
            
            # Format source reference
            ref_str = ""
            if source_type == SOURCE_PDF_TEXT:
                page = result.get("page", "?")
                ref_str = f" | Page: {page}"
            elif source_type == SOURCE_PDF_IMAGE:
                page = result.get("page", "?")
                ref_str = f" | Page: {page} (Hình ảnh)"
            elif source_type == SOURCE_VIDEO_TRANSCRIPT:
                timestamp = result.get("timestamp", "00:00")
                ref_str = f" | Timestamp: {timestamp}"
            
            source_line = f"[SOURCE: {source_type} | File: {filename}{ref_str}]"
            text_content = result.get("text", "")
            
            context_parts.append(source_line)
            context_parts.append(text_content)
            context_parts.append("---\n")
        
        return "\n".join(context_parts)
