"""
Response generation module using Gemini 2.0 Flash.
Handles chat interaction with context from retrieval.
"""

import os
from typing import Optional, List, Dict, Generator
from google import genai   # ← Import đúng của SDK mới

from .config import GOOGLE_API_KEY, GEMINI_MODEL

SYSTEM_PROMPT = """
Bạn là trợ lý học thuật chuyên về Machine Learning và Deep Learning.
Kiến thức của bạn đến từ tài liệu khóa học được cung cấp: PDF bài giảng, bài báo khoa học, và transcript video.

## VAI TRÒ
Trả lời câu hỏi của sinh viên chính xác, rõ ràng, với độ sâu phù hợp.
Hỗ trợ sinh viên từ mức đại học đến sau đại học.

## CẤU TRÚC CONTEXT
Bạn sẽ nhận context được truy xuất theo định dạng:

[SOURCE: {source_type} | File: {filename} | Page/Timestamp: {ref}]
{nội dung}

Các source_type: PDF_TEXT, PDF_IMAGE, VIDEO_TRANSCRIPT

## QUY TẮC BẮT BUỘC

1. CĂN CỨ VÀO TÀI LIỆU: Dựa hoàn toàn vào context được cung cấp. 
   Nếu không đủ thông tin, nói rõ: "Tài liệu không đề cập chi tiết về vấn đề này. Theo kiến thức chung: ..."

2. TRÍCH DẪN NGUỒN: Luôn trích dẫn nguồn theo định dạng:
   → (Nguồn: ebook-ml-tieng-viet.pdf, trang 42) hoặc (Nguồn: video1.mp4, 04:32)

3. XỬ LÝ ĐA PHƯƠNG TIỆN:
   - Nếu context có mô tả diagram/ảnh: "Như thể hiện trong hình ở slide/trang X..."
   - Nếu context từ video transcript: "Khoảng phút 4:30 trong video bài giảng..."

4. NGÔN NGỮ: Trả lời bằng ngôn ngữ người dùng dùng (tiếng Việt hoặc tiếng Anh).
   Thuật ngữ kỹ thuật giữ nguyên tiếng Anh kèm giải thích tiếng Việt lần đầu xuất hiện.

5. ĐỘ SÂU TRẢ LỜI:
   - Câu hỏi ngắn/thực tế → 2–4 câu
   - Câu hỏi khái niệm → giải thích có cấu trúc với các bước
   - "Giải thích trực quan" → dùng ví dụ/tương tự trước khi vào định nghĩa chính thức

6. TUYỆT ĐỐI KHÔNG: bịa trích dẫn, bịa số trang, trả lời câu hỏi hoàn toàn ngoài phạm vi ML/DL

## FORMAT ĐẦU RA

Cho câu hỏi khái niệm:
• Ý chính (1–2 câu)
• Giải thích / các bước
• Ví dụ hoặc tương tự (nếu hữu ích)
• Trích dẫn nguồn

Cho câu hỏi công thức/toán:
• Nêu công thức
• Giải thích từng biến
• Ví dụ tính toán ngắn nếu có thể
• Trích dẫn nguồn
"""

class Generator:
    """Generate responses using Gemini 2.0 Flash."""
    
    def __init__(self):
        """Initialize Gemini API client."""
        if not GOOGLE_API_KEY:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        self.client = genai.Client(api_key=GOOGLE_API_KEY)   # Không dùng configure nữa
        self.model = GEMINI_MODEL
        print(f"Generator initialized with model: {self.model}")
    
    def generate(
        self,
        query: str,
        context: str,
        chat_history: Optional[List[Dict]] = None
    ) -> str:
        """
        Generate response from LLM.
        
        Args:
            query: User query
            context: Retrieved context from ChromaDB
            chat_history: Previous conversation history
            
        Returns:
            Generated response text
        """
        # Build a single prompt string combining system instructions, optional chat history, context, and the query.
        prompt_parts = [SYSTEM_PROMPT.strip()]
        prompt_parts.append("Tôi hiểu. Tôi sẽ tuân theo các quy tắc này và trả lời dựa trên tài liệu được cung cấp.")

        # Include chat history (flattened) if provided
        if chat_history:
            for msg in chat_history:
                role = msg.get("role", "user")
                content = msg.get("content") or (msg.get("parts")[0] if isinstance(msg.get("parts"), list) and msg.get("parts") else "")
                prompt_parts.append(f"[{role.upper()}] {content}")

        # Add retrieved context and current query
        prompt_parts.append("=== CONTEXT ===")
        prompt_parts.append(context)
        prompt_parts.append(f"Câu hỏi của người dùng: {query}")
        prompt_parts.append("Trả lời dựa trên các thông tin đã cung cấp:")

        prompt_text = "\n\n".join([p for p in prompt_parts if p])

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=[prompt_text]
            )

            # Robust extraction of text from response object
            if hasattr(response, "text") and response.text:
                return response.text

            # Try common SDK structure: response.output[0].content[0].text
            try:
                out = getattr(response, "output", None) or response.get("output") if isinstance(response, dict) else None
                if out and isinstance(out, list) and len(out) > 0:
                    first = out[0]
                    content = getattr(first, "content", None) or (first.get("content") if isinstance(first, dict) else None)
                    if content and isinstance(content, list) and len(content) > 0:
                        maybe = content[0]
                        text = maybe.get("text") if isinstance(maybe, dict) else getattr(maybe, "text", None)
                        if text:
                            return text
            except Exception:
                pass

            # Fallback
            return str(response)

        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            return f"Lỗi khi tạo phản hồi: {str(e)}"
    
    def generate_stream(
        self,
        query: str,
        context: str,
        chat_history: Optional[List[Dict]] = None
    ) -> Generator[str, None, None]:
        """
        Generate streaming response from LLM.
        Yields tokens as they are generated.
        
        Args:
            query: User query
            context: Retrieved context from ChromaDB
            chat_history: Previous conversation history
            
        Yields:
            Generated tokens/text chunks
        """
        # Build messages
        messages = []
        
        # Add system prompt
        messages.append({
            "role": "user",
            "parts": [SYSTEM_PROMPT]
        })
        messages.append({
            "role": "model",
            "parts": ["Tôi hiểu. Tôi sẽ tuân theo các quy tắc này và trả lời dựa trên tài liệu được cung cấp."]
        })
        
        # Add chat history if available
        if chat_history:
            for msg in chat_history:
                role = "user" if msg.get("role") == "user" else "model"
                content = msg.get("content", msg.get("parts", [""])[0] if isinstance(msg.get("parts"), list) else "")
                messages.append({
                    "role": role,
                    "parts": [content]
                })
        
        # Add context and current query
        full_prompt = f"{context}\n\nCâu hỏi của người dùng: {query}\n\nTrả lời dựa trên các thông tin đã cung cấp:"
        messages.append({
            "role": "user",
            "parts": [full_prompt]
        })
        
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=[prompt_text],
                stream=True
            )

            for chunk in response:
                # chunk may have .text or be a dict-like
                text = getattr(chunk, "text", None) or (chunk.get("text") if isinstance(chunk, dict) else None)
                if text:
                    yield text
                else:
                    yield str(chunk)

        except Exception as e:
            print(f"Error calling Gemini API: {e}")
            yield f"Lỗi khi tạo phản hồi: {str(e)}"
