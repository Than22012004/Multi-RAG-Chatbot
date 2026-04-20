"""
Indexing module for loading data into ChromaDB.
Handles PDF and video indexing with idempotency.
"""

import os
import uuid
import hashlib
from pathlib import Path
from typing import List, Optional
import chromadb
from chromadb.utils import embedding_functions
try:
    from huggingface_hub import login as hf_login
except Exception:
    hf_login = None

from .config import (
    CHROMA_DB_PATH, COLLECTION_TEXT, COLLECTION_IMAGES,
    KNOWLEDGE_BASE_PATH, TEMP_DATA_PATH,
    META_SOURCE_TYPE, META_FILENAME, META_IMAGE_PATH,
    SOURCE_PDF_IMAGE,
    HF_TOKEN, IMAGE_EXTRACTION_LIMIT
)
from .extractors import PDFExtractor, VideoExtractor


class Indexer:
    """Index documents into ChromaDB collections."""
    
    def __init__(self):
        """Initialize ChromaDB client and collections."""
        os.makedirs(CHROMA_DB_PATH, exist_ok=True)
        os.makedirs(TEMP_DATA_PATH, exist_ok=True)
        
        # Initialize ChromaDB PersistentClient
        self.client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        
        # Get or create collections
        # Text collection uses Google embedding function
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            google_ef = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
            self.text_collection = self.client.get_or_create_collection(
                name=COLLECTION_TEXT,
                embedding_function=google_ef,
                metadata={"description": "Text chunks from PDFs and video transcripts"}
            )
        except Exception as e:
            print(f"Warning: Google embedding function not available: {e}")
            print("Using default embedding function")
            self.text_collection = self.client.get_or_create_collection(
                name=COLLECTION_TEXT,
                metadata={"description": "Text chunks from PDFs and video transcripts"}
            )
        
        # Image collection uses OpenCLIP
        try:
            clip_ef = embedding_functions.OpenCLIPEmbeddingFunction()
            self.image_collection = self.client.get_or_create_collection(
                name=COLLECTION_IMAGES,
                embedding_function=clip_ef,
                metadata={"description": "Image chunks extracted from PDFs"}
            )
        except Exception as e:
            print(f"Warning: CLIP embedding function not available: {e}")
            self.image_collection = self.client.get_or_create_collection(
                name=COLLECTION_IMAGES,
                metadata={"description": "Image chunks extracted from PDFs"}
            )
        # If HF token provided, login to HF hub to avoid unauthenticated warnings
        if HF_TOKEN and hf_login is not None:
            try:
                hf_login(HF_TOKEN)
                print("Logged in to Hugging Face Hub via HF_TOKEN")
            except Exception as e:
                print(f"Warning: failed to login to HF Hub: {e}")
        
        self.pdf_extractor = PDFExtractor()
        self.video_extractor = VideoExtractor()
        print(f"Indexer initialized with DB at {CHROMA_DB_PATH}")
    
    def _make_id(self, filename: str, chunk_idx: int) -> str:
        """
        Create unique ID for a chunk.
        
        Args:
            filename: Source filename
            chunk_idx: Chunk index
            
        Returns:
            Unique ID string
        """
        file_hash = hashlib.sha256(filename.encode()).hexdigest()[:8]
        return f"{file_hash}_{chunk_idx}"
    
    def _clean_metadata(self, metadata: dict) -> dict:
        """
        Clean metadata for ChromaDB compatibility.
        Removes None values and converts to valid types.
        
        Args:
            metadata: Raw metadata dict
            
        Returns:
            Cleaned metadata dict with only valid ChromaDB values
        """
        cleaned = {}
        for key, value in metadata.items():
            # Skip None values
            if value is None:
                continue
            # Skip empty strings
            if isinstance(value, str) and not value.strip():
                continue
            # Keep basic types as-is
            if isinstance(value, (str, int, float, bool)):
                cleaned[key] = value
            else:
                # Convert any other type to string
                try:
                    str_val = str(value)
                    if str_val.strip():  # Only add if non-empty
                        cleaned[key] = str_val
                except Exception:
                    # Skip if conversion fails
                    continue
        return cleaned
    
    def _document_exists(self, doc_id: str, collection) -> bool:
        """
        Check if document ID already exists in collection.
        
        Args:
            doc_id: Document ID to check
            collection: ChromaDB collection
            
        Returns:
            True if document exists
        """
        try:
            result = collection.get(ids=[doc_id])
            return len(result["ids"]) > 0
        except Exception:
            return False
    
    def index_pdf(self, pdf_path: str, skip_existing: bool = True) -> dict:
        """
        Index a PDF file into both text and image collections.
        
        Args:
            pdf_path: Path to PDF file
            skip_existing: Skip if chunks already exist
            
        Returns:
            Dict with status and counts
        """
        result = {
            "filename": Path(pdf_path).name,
            "text_chunks": 0,
            "image_chunks": 0,
            "status": "success",
            "error": None
        }
        
        try:
            # Extract and index text
            print(f"Extracting text from {result['filename']}...")
            text_chunks = self.pdf_extractor.extract_text_chunks(pdf_path)
            
            for chunk_idx, chunk_dict in enumerate(text_chunks):
                doc_id = self._make_id(result['filename'], chunk_idx)
                
                if skip_existing and self._document_exists(doc_id, self.text_collection):
                    continue
                
                try:
                    cleaned_meta = self._clean_metadata(chunk_dict["metadata"])
                    self.text_collection.add(
                        ids=[doc_id],
                        documents=[chunk_dict["text"]],
                        metadatas=[cleaned_meta]
                    )
                    result["text_chunks"] += 1
                except Exception as e:
                    print(f"Error adding text chunk {chunk_idx}: {e}")
                    continue
            
            # Extract and index images
            print(f"Extracting images from {result['filename']}...")
            image_chunks = self.pdf_extractor.extract_images(pdf_path)
            # Apply optional limit to avoid indexing thousands of images
            if IMAGE_EXTRACTION_LIMIT:
                image_chunks = image_chunks[:IMAGE_EXTRACTION_LIMIT]
            
            for img_idx, img_dict in enumerate(image_chunks):
                doc_id = self._make_id(result['filename'], len(text_chunks) + img_idx)
                
                if skip_existing and self._document_exists(doc_id, self.image_collection):
                    continue
                
                try:
                    cleaned_meta = self._clean_metadata(img_dict["metadata"])
                    self.image_collection.add(
                        ids=[doc_id],
                        documents=[img_dict["text"]],
                        metadatas=[cleaned_meta]
                    )
                    result["image_chunks"] += 1
                except Exception as e:
                    print(f"Error adding image chunk {img_idx}: {e}")
                    continue
            
            print(f"✓ Indexed {result['filename']}: {result['text_chunks']} text chunks, {result['image_chunks']} image chunks")
            
        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)
            print(f"✗ Error indexing {result['filename']}: {e}")
        
        return result
    
    def index_video(self, video_path: str, skip_existing: bool = True) -> dict:
        """
        Index a video file into both text (transcript) and image (frames) collections.
        
        Args:
            video_path: Path to video file
            skip_existing: Skip if chunks already exist
            
        Returns:
            Dict with status and counts
        """
        result = {
            "filename": Path(video_path).name,
            "transcript_chunks": 0,
            "image_chunks": 0,
            "status": "success",
            "error": None
        }
        
        try:
            print(f"Transcribing {result['filename']}...")
            transcript_chunks = self.video_extractor.transcribe(video_path)
            
            for chunk_idx, chunk_dict in enumerate(transcript_chunks):
                doc_id = self._make_id(result['filename'], chunk_idx)
                
                if skip_existing and self._document_exists(doc_id, self.text_collection):
                    continue
                
                try:
                    cleaned_meta = self._clean_metadata(chunk_dict["metadata"])
                    self.text_collection.add(
                        ids=[doc_id],
                        documents=[chunk_dict["text"]],
                        metadatas=[cleaned_meta]
                    )
                    result["transcript_chunks"] += 1
                except Exception as e:
                    print(f"Error adding transcript chunk {chunk_idx}: {e}")
                    continue
            
            # Extract and index frames
            print(f"Extracting frames from {result['filename']}...")
            frame_chunks = self.video_extractor.extract_frames(video_path)
            
            for frame_idx, frame_dict in enumerate(frame_chunks):
                doc_id = self._make_id(result['filename'], len(transcript_chunks) + frame_idx)
                
                if skip_existing and self._document_exists(doc_id, self.image_collection):
                    continue
                
                try:
                    cleaned_meta = self._clean_metadata(frame_dict["metadata"])
                    self.image_collection.add(
                        ids=[doc_id],
                        documents=[frame_dict["text"]],
                        metadatas=[cleaned_meta]
                    )
                    result["image_chunks"] += 1
                except Exception as e:
                    print(f"Error adding frame {frame_idx}: {e}")
                    continue
            
            print(f"✓ Indexed {result['filename']}: {result['transcript_chunks']} transcript chunks, {result['image_chunks']} frames")
            
        except Exception as e:
            result["status"] = "error"
            result["error"] = str(e)
            print(f"✗ Error indexing {result['filename']}: {e}")
        
        return result
    
    def index_all(self, video_paths: Optional[List[str]] = None) -> dict:
        """
        Index all PDFs in knowledge base and specified videos.
        
        Args:
            video_paths: List of video file paths to index
            
        Returns:
            Summary dict with all results
        """
        summary = {
            "total_pdfs": 0,
            "total_videos": 0,
            "total_text_chunks": 0,
            "total_image_chunks": 0,
            "total_transcript_chunks": 0,
            "results": []
        }
        
        print("=" * 70)
        print("Starting indexing process...")
        print("=" * 70)
        
        # Index all PDFs
        if os.path.exists(KNOWLEDGE_BASE_PATH):
            pdf_files = list(Path(KNOWLEDGE_BASE_PATH).glob("*.pdf"))
            print(f"Found {len(pdf_files)} PDF files")
            
            for pdf_path in pdf_files:
                result = self.index_pdf(str(pdf_path))
                summary["results"].append(result)
                summary["total_pdfs"] += 1
                summary["total_text_chunks"] += result["text_chunks"]
                summary["total_image_chunks"] += result["image_chunks"]
        
        # Index videos if provided
        if video_paths:
            for video_path in video_paths:
                if os.path.exists(video_path):
                    result = self.index_video(video_path)
                    summary["results"].append(result)
                    summary["total_videos"] += 1
                    summary["total_transcript_chunks"] += result["transcript_chunks"]
                    summary["total_image_chunks"] += result["image_chunks"]
        
        # Print summary
        print("\n" + "=" * 70)
        print("INDEXING SUMMARY")
        print("=" * 70)
        print(f"Total PDFs indexed: {summary['total_pdfs']}")
        print(f"Total videos indexed: {summary['total_videos']}")
        print(f"Text chunks: {summary['total_text_chunks']}")
        print(f"Image chunks: {summary['total_image_chunks']}")
        print(f"Transcript chunks: {summary['total_transcript_chunks']}")
        print("=" * 70)
        
        return summary
