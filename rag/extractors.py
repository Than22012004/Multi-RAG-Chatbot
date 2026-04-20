"""
Extractors for PDF and Video content.
Handles text extraction, image extraction, OCR, captions, and transcription.
"""

import os
import json
import fitz  # PyMuPDF
import pytesseract
import cv2
from pathlib import Path
from PIL import Image
from typing import Optional, List, Dict
import whisper
from langdetect import detect, LangDetectException

from .config import (
    CHUNK_SIZE, CHUNK_OVERLAP, TEMP_DATA_PATH, WHISPER_MODEL,
    META_SOURCE_TYPE, META_FILENAME, META_PAGE, META_TIMESTAMP,
    META_LANGUAGE, META_IMAGE_PATH,
    SOURCE_PDF_TEXT, SOURCE_PDF_IMAGE, SOURCE_VIDEO_TRANSCRIPT, SOURCE_VIDEO_FRAME,
    VIDEO_FRAME_INTERVAL
)

# Configure tesseract path (Windows)
try:
    import pytesseract
    # Uncomment below and set path if needed
    # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
except:
    pass


class PDFExtractor:
    """Extract text and images from PDF files."""
    
    def __init__(self):
        """Initialize PDF extractor."""
        pass
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Full text to chunk
            
        Returns:
            List of text chunks
        """
        chunks = []
        if len(text) <= CHUNK_SIZE:
            return [text]
        
        for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
            chunk = text[i:i + CHUNK_SIZE]
            if chunk.strip():
                chunks.append(chunk)
        
        return chunks
    
    def _detect_language(self, text: str) -> str:
        """
        Detect language of text.
        
        Args:
            text: Text to detect
            
        Returns:
            Language code: 'vi' for Vietnamese, 'en' for English
        """
        try:
            if len(text.strip()) < 10:
                return "en"
            detected = detect(text)
            # Map language codes
            if detected.startswith("vi"):
                return "vi"
            elif detected.startswith("en"):
                return "en"
            else:
                return detected
        except LangDetectException:
            return "en"
    
    def extract_text_chunks(self, pdf_path: str) -> List[Dict]:
        """
        Extract text from PDF and return chunks with metadata.
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            List of dicts with keys: text, metadata
        """
        chunks_result = []
        
        try:
            pdf_document = fitz.open(pdf_path)
            filename = Path(pdf_path).name
            
            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                text = page.get_text()
                
                if not text.strip():
                    continue
                
                # Detect language
                language = self._detect_language(text)
                
                # Split into chunks
                page_chunks = self._chunk_text(text)
                
                for chunk_idx, chunk_text in enumerate(page_chunks):
                    chunk_dict = {
                        "text": chunk_text,
                        "metadata": {
                            META_SOURCE_TYPE: SOURCE_PDF_TEXT,
                            META_FILENAME: filename,
                            META_PAGE: page_num + 1,
                            META_TIMESTAMP: None,
                            META_LANGUAGE: language,
                        }
                    }
                    chunks_result.append(chunk_dict)
            
            pdf_document.close()
            return chunks_result
            
        except Exception as e:
            print(f"Error extracting text from {pdf_path}: {e}")
            return []
    
    def extract_images(self, pdf_path: str, output_dir: Optional[str] = None) -> List[Dict]:
        """
        Extract images from PDF with OCR and captions.
        
        Args:
            pdf_path: Path to PDF file
            output_dir: Directory to save extracted images
            
        Returns:
            List of dicts with keys: image_path, text, metadata
        """
        images_result = []
        
        if output_dir is None:
            output_dir = os.path.join(TEMP_DATA_PATH, "extracted_images")
        
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            pdf_document = fitz.open(pdf_path)
            filename = Path(pdf_path).name
            language = self._detect_language(pdf_document[0].get_text()) if len(pdf_document) > 0 else "en"
            image_count = 0
            
            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                images = page.get_images(full=True)
                
                for image_idx, img in enumerate(images):
                    try:
                        xref = img[0]
                        pix = fitz.Pixmap(pdf_document, xref)
                        
                        # Save image
                        image_filename = f"{Path(filename).stem}_p{page_num + 1}_img{image_idx}.png"
                        image_path = os.path.join(output_dir, image_filename)
                        
                        if pix.n - pix.alpha < 4:  # GRAY or RGB
                            pix.save(image_path)
                        else:  # CMYK
                            pix_rgb = fitz.Pixmap(fitz.csRGB, pix)
                            pix_rgb.save(image_path)
                        
                        # Extract text via OCR
                        ocr_text = ""
                        try:
                            ocr_text = pytesseract.image_to_string(image_path, lang='vie+eng')
                        except Exception:
                            # Silently skip OCR if tesseract is not installed
                            # This is optional and the image will still be indexed with caption
                            pass
                        
                        # Generate caption (simple - could use BLIP)
                        caption = f"Image on page {page_num + 1}"
                        
                        # Combine OCR and caption
                        full_text = f"{caption}. {ocr_text}" if ocr_text else caption
                        
                        image_dict = {
                            "image_path": image_path,
                            "text": full_text,
                            "metadata": {
                                META_SOURCE_TYPE: SOURCE_PDF_IMAGE,
                                META_FILENAME: filename,
                                META_PAGE: page_num + 1,
                                META_TIMESTAMP: None,
                                META_LANGUAGE: language,
                                META_IMAGE_PATH: image_path,
                            }
                        }
                        images_result.append(image_dict)
                        image_count += 1
                        
                    except Exception as e:
                        print(f"Error processing image {image_idx} on page {page_num}: {e}")
                        continue
            
            pdf_document.close()
            print(f"Extracted {image_count} images from {filename}")
            return images_result
            
        except Exception as e:
            print(f"Error extracting images from {pdf_path}: {e}")
            return []


class VideoExtractor:
    """Extract transcript and frames from video files."""
    
    def __init__(self):
        """Initialize video extractor with Whisper model."""
        print(f"Loading Whisper model: {WHISPER_MODEL}")
        self.whisper_model = whisper.load_model(WHISPER_MODEL)
    
    def _seconds_to_timestamp(self, seconds: float) -> str:
        """
        Convert seconds to MM:SS format.
        
        Args:
            seconds: Time in seconds
            
        Returns:
            Formatted timestamp string
        """
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def _chunk_transcript(self, transcript_text: str) -> List[Dict]:
        """
        Split transcript into overlapping chunks.
        Uses sentence boundaries when possible.
        
        Args:
            transcript_text: Full transcript text
            
        Returns:
            List of chunk dicts with timestamp
        """
        chunks = []
        
        if len(transcript_text) <= CHUNK_SIZE:
            return [{"text": transcript_text, "timestamp": "00:00"}]
        
        # Split by sentences for better chunking
        sentences = transcript_text.replace(".", ".\n").replace("!", "!\n").replace("?", "?\n").split("\n")
        
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= CHUNK_SIZE:
                current_chunk += " " + sentence
            else:
                if current_chunk.strip():
                    chunks.append({"text": current_chunk.strip(), "timestamp": "00:00"})
                current_chunk = sentence
        
        if current_chunk.strip():
            chunks.append({"text": current_chunk.strip(), "timestamp": "00:00"})
        
        return chunks
    
    def transcribe(self, video_path: str) -> List[Dict]:
        """
        Transcribe video using Whisper.
        
        Args:
            video_path: Path to video file
            
        Returns:
            List of chunk dicts with metadata
        """
        chunks_result = []
        
        try:
            filename = Path(video_path).name
            
            # Transcribe video
            print(f"Transcribing {filename}...")
            result = self.whisper_model.transcribe(video_path, language="vi")
            
            # Save raw transcript
            os.makedirs(TEMP_DATA_PATH, exist_ok=True)
            transcript_path = os.path.join(TEMP_DATA_PATH, f"{Path(filename).stem}_transcript.json")
            with open(transcript_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            
            # Extract segments with timestamps
            full_transcript = result.get("text", "")
            segments = result.get("segments", [])
            
            # Detect language
            language = "vi"  # Whisper was configured for Vietnamese
            
            # Create chunks
            if segments:
                # Use segment boundaries
                current_chunk = ""
                chunk_start_time = 0
                
                for seg_idx, segment in enumerate(segments):
                    seg_text = segment.get("text", "").strip()
                    timestamp = segment.get("start", 0)
                    
                    if len(current_chunk) + len(seg_text) <= CHUNK_SIZE:
                        current_chunk += " " + seg_text
                    else:
                        if current_chunk.strip():
                            chunk_dict = {
                                "text": current_chunk.strip(),
                                "metadata": {
                                    META_SOURCE_TYPE: SOURCE_VIDEO_TRANSCRIPT,
                                    META_FILENAME: filename,
                                    META_PAGE: None,
                                    META_TIMESTAMP: self._seconds_to_timestamp(chunk_start_time),
                                    META_LANGUAGE: language,
                                }
                            }
                            chunks_result.append(chunk_dict)
                        
                        current_chunk = seg_text
                        chunk_start_time = timestamp
                
                if current_chunk.strip():
                    chunk_dict = {
                        "text": current_chunk.strip(),
                        "metadata": {
                            META_SOURCE_TYPE: SOURCE_VIDEO_TRANSCRIPT,
                            META_FILENAME: filename,
                            META_PAGE: None,
                            META_TIMESTAMP: self._seconds_to_timestamp(chunk_start_time),
                            META_LANGUAGE: language,
                        }
                    }
                    chunks_result.append(chunk_dict)
            else:
                # Fallback: chunk full transcript
                transcript_chunks = self._chunk_transcript(full_transcript)
                for chunk_dict in transcript_chunks:
                    chunk_dict["metadata"] = {
                        META_SOURCE_TYPE: SOURCE_VIDEO_TRANSCRIPT,
                        META_FILENAME: filename,
                        META_PAGE: None,
                        META_TIMESTAMP: chunk_dict.pop("timestamp"),
                        META_LANGUAGE: language,
                    }
                    chunks_result.append(chunk_dict)
            
            return chunks_result
            
        except Exception as e:
            print(f"Error transcribing {video_path}: {e}")
            return []
    
    def extract_frames(self, video_path: str, output_dir: Optional[str] = None) -> List[Dict]:
        """
        Extract frames from video at specified intervals.
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save extracted frames. If None, uses temp_data/extracted_frames
            
        Returns:
            List of dicts with keys: image_path, text, metadata
        """
        frames_result = []
        
        if output_dir is None:
            output_dir = os.path.join(TEMP_DATA_PATH, "extracted_frames")
        
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            filename = Path(video_path).name
            
            # Open video file
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                print(f"Error: Could not open video file {video_path}")
                return []
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if fps == 0:
                print(f"Error: Could not determine FPS for {video_path}")
                cap.release()
                return []
            
            # Calculate frame interval
            frame_interval = int(fps * VIDEO_FRAME_INTERVAL)  # Every VIDEO_FRAME_INTERVAL seconds
            
            frame_count = 0
            extracted_count = 0
            
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Check if we should extract this frame
                if frame_count % frame_interval == 0:
                    # Calculate timestamp
                    timestamp_seconds = frame_count / fps
                    timestamp_str = self._seconds_to_timestamp(timestamp_seconds)
                    
                    # Save frame as PNG
                    frame_filename = f"{Path(filename).stem}_frame_{frame_count:06d}.png"
                    frame_path = os.path.join(output_dir, frame_filename)
                    
                    success = cv2.imwrite(frame_path, frame)
                    
                    if success:
                        # Create caption
                        caption = f"Hình ảnh trích xuất từ video lúc {timestamp_str}"
                        
                        # Create frame dict
                        frame_dict = {
                            "image_path": frame_path,
                            "text": caption,
                            "metadata": {
                                META_SOURCE_TYPE: SOURCE_VIDEO_FRAME,
                                META_FILENAME: filename,
                                META_PAGE: None,
                                META_TIMESTAMP: timestamp_str,
                                META_LANGUAGE: "vi",
                                META_IMAGE_PATH: frame_path,
                            }
                        }
                        frames_result.append(frame_dict)
                        extracted_count += 1
                
                frame_count += 1
            
            cap.release()
            print(f"Extracted {extracted_count} frames from {filename}")
            return frames_result
            
        except Exception as e:
            print(f"Error extracting frames from {video_path}: {e}")
            return []
