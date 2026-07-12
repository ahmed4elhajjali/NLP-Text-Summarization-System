"""
src/evaluator.py
ROUGE-1, ROUGE-2, ROUGE-L evaluation (pure Python, no external deps).
"""
from __future__ import annotations
from typing import Dict


class Evaluator:

    def evaluate(self, reference: str, hypothesis: str) -> Dict[str, float]:
        return {
            "rouge1": self.rouge_n(reference, hypothesis, n=1),
            "rouge2": self.rouge_n(reference, hypothesis, n=2),
            "rougeL": self.rouge_l(reference, hypothesis),
        }

    # ── ROUGE-N ───────────────────────────────────────────────────────────────
    def rouge_n(self, ref: str, hyp: str, n: int = 1) -> float:
        ref_ngrams = self._ngrams(ref.lower().split(), n)
        hyp_ngrams = self._ngrams(hyp.lower().split(), n)
        if not ref_ngrams or not hyp_ngrams:
            return 0.0
        overlap  = sum((ref_ngrams & hyp_ngrams).values())
        recall   = overlap / max(sum(ref_ngrams.values()), 1)
        precision = overlap / max(sum(hyp_ngrams.values()), 1)
        return self._f1(precision, recall)

    # ── ROUGE-L ───────────────────────────────────────────────────────────────
    def rouge_l(self, ref: str, hyp: str) -> float:
        r_tokens = ref.lower().split()
        h_tokens = hyp.lower().split()
        lcs      = self._lcs(r_tokens, h_tokens)
        if not r_tokens or not h_tokens:
            return 0.0
        precision = lcs / max(len(h_tokens), 1)
        recall    = lcs / max(len(r_tokens), 1)
        return self._f1(precision, recall)

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _ngrams(self, tokens, n):
        from collections import Counter
        return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))

    def _lcs(self, x, y):
        m, n = len(x), len(y)
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(1, m+1):
            for j in range(1, n+1):
                dp[i][j] = dp[i-1][j-1]+1 if x[i-1]==y[j-1] else max(dp[i-1][j], dp[i][j-1])
        return dp[m][n]

    def _f1(self, p, r, beta=1.0):
        if p + r == 0:
            return 0.0
        return (1 + beta**2) * p * r / (beta**2 * p + r)
