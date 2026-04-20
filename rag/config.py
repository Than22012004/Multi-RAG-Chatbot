"""
Configuration file for Multi-modal RAG System.
Centralized settings for all modules.
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ============================================================================
# ENVIRONMENT VARIABLES
# ============================================================================
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
KNOWLEDGE_BASE_PATH = os.getenv("KNOWLEDGE_BASE_PATH", "./knowledge_base")
TEMP_DATA_PATH = os.getenv("TEMP_DATA_PATH", "./temp_data")

# ============================================================================
# CHROMADB COLLECTIONS
# ============================================================================
COLLECTION_TEXT = "text_chunks"
COLLECTION_IMAGES = "image_chunks"

# ============================================================================
# CHUNKING PARAMETERS
# ============================================================================
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# ============================================================================
# VIDEO FRAME EXTRACTION PARAMETERS
# ============================================================================
VIDEO_FRAME_INTERVAL = 10  # Extract 1 frame every 10 seconds

# ============================================================================
# RETRIEVAL PARAMETERS
# ============================================================================
TOP_K_TEXT = 5
TOP_K_IMAGE = 3

# ============================================================================
# MODEL CONFIGURATIONS
# ============================================================================
GEMINI_MODEL = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/text-embedding-004"
WHISPER_MODEL = "medium"  # tiny, base, small, medium, large

# ============================================================================
# METADATA KEYS (used consistently across project)
# ============================================================================
META_SOURCE_TYPE = "source_type"      # PDF_TEXT | PDF_IMAGE | VIDEO_TRANSCRIPT | VIDEO_FRAME
META_FILENAME = "filename"
META_PAGE = "page"                     # page number for PDF, None for video
META_TIMESTAMP = "timestamp"           # "MM:SS" for video, None for PDF
META_LANGUAGE = "language"             # "vi" or "en"
META_IMAGE_PATH = "image_path"         # Path to image file (for PDF_IMAGE and VIDEO_FRAME)

# ============================================================================
# SOURCE TYPE CONSTANTS
# ============================================================================
SOURCE_PDF_TEXT = "PDF_TEXT"
SOURCE_PDF_IMAGE = "PDF_IMAGE"
SOURCE_VIDEO_TRANSCRIPT = "VIDEO_TRANSCRIPT"
SOURCE_VIDEO_FRAME = "VIDEO_FRAME"

# ============================================================================
# LANGUAGE DETECTION
# ============================================================================
LANGUAGE_DETECTION_ENABLED = True

# Optional: Hugging Face token to avoid unauthenticated download warnings and increase rate limits
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Optional: limit number of images to extract/index per PDF (None = no limit)
_img_limit = os.getenv("IMAGE_EXTRACTION_LIMIT", None)
IMAGE_EXTRACTION_LIMIT = int(_img_limit) if _img_limit and _img_limit.isdigit() else None