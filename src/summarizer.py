"""
src/summarizer.py
4 summarization methods:
  1. TF-IDF Extractive
  2. TextRank Extractive
  3. Abstractive (LLM)
  4. Hybrid (Extract + Abstractive)
"""
from __future__ import annotations
import math
import re
from collections import defaultdict
from typing import List


class Summarizer:

    # ── 1. TF-IDF Extractive ─────────────────────────────────────────────────
    def tfidf_summarize(self, sentences: List[str], clean_text: str,
                        n: int = 3) -> str:
        """Score sentences by TF-IDF importance and return top-N."""
        if not sentences:
            return ""
        n = min(n, len(sentences))

        # Build vocab and TF per sentence
        words      = clean_text.lower().split()
        vocab      = list(set(words))
        n_sents    = len(sentences)

        # IDF
        idf: dict = {}
        for word in vocab:
            df = sum(1 for s in sentences if word in s.lower())
            idf[word] = math.log((n_sents + 1) / (df + 1)) + 1

        # Score each sentence
        scores: dict = {}
        for i, sent in enumerate(sentences):
            sent_words = sent.lower().split()
            if not sent_words:
                continue
            tf = defaultdict(float)
            for w in sent_words:
                tf[w] += 1 / len(sent_words)
            scores[i] = sum(tf[w] * idf.get(w, 0) for w in sent_words)

        # Pick top-N by score, preserve original order
        top_indices = sorted(
            sorted(scores, key=scores.get, reverse=True)[:n]
        )
        return " ".join(sentences[i] for i in top_indices)

    # ── 2. TextRank Extractive ────────────────────────────────────────────────
    def textrank_summarize(self, sentences: List[str], n: int = 3,
                           damping: float = 0.85, iterations: int = 30) -> str:
        """Graph-based ranking (PageRank on sentence similarity matrix)."""
        if not sentences:
            return ""
        n = min(n, len(sentences))
        ns = len(sentences)

        # Build similarity matrix
        def sim(s1, s2):
            w1 = set(s1.lower().split())
            w2 = set(s2.lower().split())
            if not w1 or not w2:
                return 0.0
            return len(w1 & w2) / (math.log(len(w1) + 1) + math.log(len(w2) + 1) + 1e-9)

        mat = [[sim(sentences[i], sentences[j]) if i != j else 0.0
                for j in range(ns)] for i in range(ns)]

        # Normalize rows
        for i in range(ns):
            row_sum = sum(mat[i]) or 1
            mat[i]  = [x / row_sum for x in mat[i]]

        # PageRank iterations
        scores = [1.0 / ns] * ns
        for _ in range(iterations):
            new_scores = [(1 - damping) / ns + damping * sum(mat[j][i] * scores[j]
                          for j in range(ns)) for i in range(ns)]
            scores = new_scores

        top = sorted(sorted(range(ns), key=lambda i: scores[i], reverse=True)[:n])
        return " ".join(sentences[i] for i in top)

    # ── 3. Abstractive (LLM) ─────────────────────────────────────────────────
    def abstractive_summarize(self, text: str, ratio: int = 25,
                               language: str = "Auto-detect") -> str:
        """Use LLM to generate a fresh abstractive summary."""
        try:
            from tools.llm_client import chat_completion
        except ImportError:
            from src.llm_client import chat_completion

        lang_instr = ""
        if language == "Arabic":
            lang_instr = "Respond entirely in formal Arabic (العربية الفصحى)."
        elif language == "English":
            lang_instr = "Respond in English."
        else:
            lang_instr = "Respond in the same language as the input text."

        target_words = max(30, int(len(text.split()) * ratio / 100))

        system = (
            f"You are an expert NLP summarization system. {lang_instr}\n"
            f"Generate a coherent, fluent, and informative summary in approximately "
            f"{target_words} words. Capture the main ideas, key facts, and conclusions. "
            "Do not include phrases like 'This text discusses' or 'The article says'. "
            "Write the summary directly."
        )
        return chat_completion(
            [{"role": "user", "content": f"Summarize this text:\n\n{text}"}],
            system=system,
            max_tokens=600,
        )

    # ── 4. Hybrid ─────────────────────────────────────────────────────────────
    def hybrid_summarize(self, sentences: List[str], clean_text: str,
                          original: str, n: int = 3,
                          language: str = "Auto-detect") -> str:
        """Extract top sentences → feed to LLM for refinement."""
        # Step 1: extractive
        extracted = self.tfidf_summarize(sentences, clean_text, n * 2)

        # Step 2: abstractive refinement of extracted content
        try:
            from tools.llm_client import chat_completion
        except ImportError:
            from src.llm_client import chat_completion

        lang_instr = ""
        if language == "Arabic":
            lang_instr = "Respond in formal Arabic."
        elif language == "English":
            lang_instr = "Respond in English."
        else:
            lang_instr = "Use the same language as the input."

        system = (
            f"You are an expert summarization assistant. {lang_instr}\n"
            "Below are the most important sentences extracted from a document. "
            "Rewrite them into a cohesive, fluent, and concise summary paragraph. "
            "Eliminate redundancy. Keep it factual and well-structured."
        )
        return chat_completion(
            [{"role": "user", "content": f"Key sentences:\n{extracted}"}],
            system=system,
            max_tokens=500,
        )
