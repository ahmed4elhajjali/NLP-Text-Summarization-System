"""
src/preprocessor.py
Text cleaning, sentence tokenization, keyword extraction.
"""
from __future__ import annotations
import re
import math
from collections import Counter
from typing import List, Tuple


# Common English + Arabic stopwords
EN_STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "by","from","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "this","that","these","those","it","its","i","we","you","he","she",
    "they","them","their","our","your","my","his","her","not","no","as",
    "if","so","up","out","about","into","than","then","there","when","which",
    "who","how","what","where","while","also","just","more","some","can",
    "all","any","one","two","three","each","such","other","after","before",
}

AR_STOPWORDS = {
    "في","من","إلى","على","عن","مع","هذا","هذه","ذلك","تلك","التي","الذي",
    "كان","كانت","يكون","تكون","هو","هي","هم","نحن","أنت","أنا","لا","لم",
    "قد","أن","إن","حتى","بعد","قبل","ثم","أو","و","بل","لكن","مما","مما",
    "ما","ماذا","كيف","أين","متى","لماذا","الذين","التي","لأن","بين","حول",
}


class Preprocessor:
    def __init__(self, remove_stopwords: bool = True):
        self.remove_sw = remove_stopwords
        self._stopwords = EN_STOPWORDS | AR_STOPWORDS

    def clean(self, text: str) -> str:
        """Basic text cleaning."""
        text = re.sub(r"http\S+|www\S+", " ", text)        # URLs
        text = re.sub(r"<[^>]+>", " ", text)               # HTML tags
        text = re.sub(r"[^\w\s\u0600-\u06FF\.\!\?]", " ", text)  # special chars
        text = re.sub(r"\s+", " ", text).strip()
        if self.remove_sw:
            words = text.split()
            words = [w for w in words if w.lower() not in self._stopwords and len(w) > 1]
            text  = " ".join(words)
        return text

    def tokenize_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Handle abbreviations and preserve sentence structure
        text = re.sub(r"([.!?])\s+([A-ZА-Яأ-ي])", r"\1<SPLIT>\2", text)
        parts = text.split("<SPLIT>")
        sentences = []
        for p in parts:
            p = p.strip()
            if p and len(p.split()) >= 3:
                sentences.append(p)
        return sentences if sentences else [text]

    def extract_keywords(self, clean_text: str, top_n: int = 15) -> List[Tuple[str, float]]:
        """Extract keywords using TF-IDF approximation on single document."""
        words = clean_text.lower().split()
        words = [w for w in words if len(w) > 3 and not w.isdigit()]

        # Term frequency
        tf = Counter(words)
        total = max(len(words), 1)

        # Score: TF × word_length_bonus (longer words often more meaningful)
        scores = {}
        for word, freq in tf.items():
            scores[word] = (freq / total) * math.log(len(word) + 1)

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
