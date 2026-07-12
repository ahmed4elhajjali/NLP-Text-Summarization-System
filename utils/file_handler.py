"""utils/file_handler.py — Extract text from PDF, TXT, DOCX."""
from __future__ import annotations


def extract_text_from_file(file_obj) -> str:
    name = file_obj.name
    ext  = name.rsplit(".", 1)[-1].lower()

    if ext == "txt":
        return file_obj.read().decode("utf-8", errors="ignore")

    if ext == "pdf":
        try:
            import pdfplumber
            with pdfplumber.open(file_obj) as pdf:
                return "\n".join(p.extract_text() or "" for p in pdf.pages)
        except ImportError:
            return file_obj.read().decode("utf-8", errors="ignore")
        except Exception as e:
            return f"Error reading PDF: {e}"

    if ext == "docx":
        try:
            from docx import Document
            doc = Document(file_obj)
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except ImportError:
            return ""
        except Exception as e:
            return f"Error reading DOCX: {e}"

    return ""
