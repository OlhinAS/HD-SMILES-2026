"""Deterministic 18-d surface features over (prompt, response).

11 scalars (overlap, length, refusal, number-drift, etc.) plus 7-way
one-hot for question_type in {what, who, when, where, why, how, other}.
Prompt is sliced to recover the (context, question) pair embedded in the
ChatML scaffold. Overlap features use lower-cased / ascii-folded text;
lengths use the raw strings.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

QUESTION_TYPES: tuple[str, ...] = (
    "what", "who", "when", "where", "why", "how", "other",
)
SURFACE_DIM: int = 18

_CONTEXT_PREFIX = (
    "Given the context, answer the question in a single brief but "
    "complete sentence.\n\n"
)
_CONTEXT_SUFFIX = (
    "\n\nNote that your answer should be strictly based on the given context"
)
_QUESTION_PREFIX = "Here is the question:"
_QUESTION_SUFFIX = "\nYour answer:"
_REFUSAL = "Unable to answer based on given context"
_EOS = "<|endoftext|>"

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9']*")
_CAP_RE = re.compile(r"\b[A-Z][A-Za-z0-9']*")


def _ascii_fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", _ascii_fold(s).lower()).strip()


def _extract_context(prompt: str) -> str:
    i = prompt.find(_CONTEXT_PREFIX)
    if i < 0:
        return prompt  # parser fallback
    j = prompt.find(_CONTEXT_SUFFIX, i + len(_CONTEXT_PREFIX))
    if j < 0:
        return prompt
    return prompt[i + len(_CONTEXT_PREFIX):j]


def _extract_question(prompt: str) -> str:
    i = prompt.find(_QUESTION_PREFIX)
    if i < 0:
        return ""
    j = prompt.find(_QUESTION_SUFFIX, i + len(_QUESTION_PREFIX))
    if j < 0:
        j = len(prompt)
    return prompt[i + len(_QUESTION_PREFIX):j].strip()


def _clean_response(response: str) -> str:
    s = response
    if s.endswith(_EOS):
        s = s[:-len(_EOS)]
    return s.strip()


def _tokens(s: str) -> list[str]:
    return _WORD_RE.findall(s.lower())


def _jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / max(len(sa | sb), 1)


def _bleu1(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """Unigram BLEU with brevity penalty against a single reference."""
    if not hyp_tokens:
        return 0.0
    ref_counts: dict[str, int] = {}
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    used: dict[str, int] = {}
    overlap = 0
    for t in hyp_tokens:
        if used.get(t, 0) < ref_counts.get(t, 0):
            overlap += 1
            used[t] = used.get(t, 0) + 1
    precision = overlap / len(hyp_tokens)
    if len(hyp_tokens) >= len(ref_tokens):
        bp = 1.0
    else:
        bp = float(np.exp(1.0 - len(ref_tokens) / max(len(hyp_tokens), 1)))
    return float(precision * bp)


def _lcs_len(a: str, b: str) -> int:
    if not a or not b:
        return 0
    m, n = len(a), len(b)
    if m > n:
        a, b = b, a
        m, n = n, m
    prev = [0] * (m + 1)
    cur = [0] * (m + 1)
    for j in range(1, n + 1):
        bj = b[j - 1]
        for i in range(1, m + 1):
            cur[i] = prev[i - 1] + 1 if a[i - 1] == bj else max(cur[i - 1], prev[i])
        prev, cur = cur, prev
    return prev[m]


def _question_type_one_hot(question: str) -> np.ndarray:
    q = question.strip().lower()
    out = np.zeros(len(QUESTION_TYPES), dtype=np.float32)
    for i, qt in enumerate(QUESTION_TYPES[:-1]):
        if re.match(rf"^\s*{qt}\b", q):
            out[i] = 1.0
            return out
    out[-1] = 1.0  # "other"
    return out


def extract_surface(prompt: str, response: str) -> np.ndarray:
    """Return an (18,) float32 surface-feature vector for one row."""
    context_raw = _extract_context(prompt)
    question_raw = _extract_question(prompt)
    response_raw = _clean_response(response)

    context_n = _normalize(context_raw)
    response_n = _normalize(response_raw)

    ctx_tok = _tokens(context_n)
    res_tok = _tokens(response_n)

    jaccard = _jaccard(ctx_tok, res_tok)
    bleu = _bleu1(ctx_tok, res_tok)
    lcs_ratio = _lcs_len(context_n, response_n) / max(len(response_n), 1)
    is_substring = float(bool(response_n) and (response_n in context_n))

    cap_resp = _CAP_RE.findall(response_raw)
    cap_overlap = sum(1 for t in cap_resp if t.lower() in context_n)

    nums_resp = set(_NUMBER_RE.findall(response_raw))
    nums_ctx = set(_NUMBER_RE.findall(context_raw))
    n_num_drift = len(nums_resp - nums_ctx)

    is_refusal = float(_REFUSAL.lower() in response_n)

    response_len_tokens = len(res_tok)
    response_len_chars = len(response_raw)
    context_len_chars = len(context_raw)
    question_len_chars = len(question_raw)

    qtype = _question_type_one_hot(question_raw)

    scalars = np.array([
        jaccard,
        bleu,
        lcs_ratio,
        is_substring,
        float(cap_overlap),
        float(n_num_drift),
        is_refusal,
        float(response_len_tokens),
        float(response_len_chars),
        float(context_len_chars),
        float(question_len_chars),
    ], dtype=np.float32)

    out = np.concatenate([scalars, qtype], dtype=np.float32)
    assert out.shape == (SURFACE_DIM,), f"expected ({SURFACE_DIM},), got {out.shape}"
    return out
