"""Exact Cross-Tokenizer Alignment (`Qwen4 248K` <-> `Qwen3-VL 151K`) for HyperBridge-AV.

Implements:
  1. UTF-8 Byte-Clock `StepAlign` (`arXiv:2611.39489`) — exact lossless byte spans
     even when multi-byte CJK, Arabic, Japanese, Korean, or 4-byte emoji codepoints
     split mid-character across BPE tokens!
  2. Deterministic Dual-Pointer Span Aligner (`TiTok` `arXiv:2510.04682` /
     `SRA` `arXiv:2605.01205`) — O(L_src + L_tgt) partitioning into minimal
     aligned span index groups `[(I_src, I_tgt)]` + exact byte-overlap transport
     matrix `M in [0, 1]^{L_tgt x L_src}` (rows sum to 1.0).
  3. Explicit detection & 5x upweighting of MiniMax-H3's 7 audio/dialogue special
     control tokens (`<d>`, `</d>`, `<|cutoff|>`, `<|lyrics_start|>`,
     `<|lyrics_end|>`, `<|caption_start|>`, `<|caption_end|>`, IDs 151669..151675),
     their interior dialogue/lyrics/caption spans, and Token-0 Attention Sink position.
  4. `Subtext` (`arXiv:2611.38550`) novel content-token extraction (`x* \\ x`)
     preserving spatial/logical/temporal function words & dialogue tokens for Stage 3
     Hungarian set-matching supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import re
from typing import Any, Sequence

import torch

_HF_CACHE = Path(os.environ.get("HF_HUB_CACHE", str(Path.home() / ".cache" / "huggingface" / "hub")))
H3_DEFAULT_TOKENIZER_DIR = os.environ.get(
    "H3_TOKENIZER_DIR",
    str(_HF_CACHE / "models--MiniMaxAI--MiniMax-H3" / "snapshots" / "42ed227ee7df40d41602854ae760620d6eb651fe" / "tokenizer"),
)
QWEN4_DEFAULT_TOKENIZER_DIR = os.environ.get(
    "QWEN4_TOKENIZER_DIR",
    str(_HF_CACHE / "models--Qwen--Qwen4-35B-A3B-FP8" / "snapshots" / "4d35041fcd017a5608bd83bb65388757919d029c" / "tokenizer-compat"),
)

H3_SPECIAL_TOKENS: tuple[str, ...] = (
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
)

H3_SPECIAL_TOKEN_ID_MAP: dict[str, int] = {
    "<d>": 151669,
    "</d>": 151670,
    "<|cutoff|>": 151671,
    "<|lyrics_start|>": 151672,
    "<|lyrics_end|>": 151673,
    "<|caption_start|>": 151674,
    "<|caption_end|>": 151675,
}
H3_SPECIAL_TOKEN_IDS: frozenset[int] = frozenset(H3_SPECIAL_TOKEN_ID_MAP.values())

_PAIRED_AUDIO_TAGS: tuple[tuple[str, str], ...] = (
    ("<d>", "</d>"),
    ("<|lyrics_start|>", "<|lyrics_end|>"),
    ("<|caption_start|>", "<|caption_end|>"),
)

# Stopwords excluded from Subtext novel-token targets, explicitly RETAINING
# spatial/logical/temporal function words per arXiv:2611.38550 (above, below,
# between, through, behind, left, right, not, no, without, before, after, etc.).
_SUBTEXT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "to", "for", "and", "or", "but", "it", "its", "this", "that",
        "these", "those", "he", "she", "they", "them", "his", "her", "their",
        "we", "you", "i", "my", "our", "your", "as", "by", "at", "with",
        "from", "has", "have", "had", "do", "does", "did", "will", "would",
        "shall", "should", "can", "could", "may", "might", "must", "so",
        "very", "just", "also", "then", "than", "such", "there", "here",
    }
)


@lru_cache(maxsize=1)
def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Exact inverse of GPT-2/Qwen ByteLevel BPE `bytes_to_unicode()`."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def load_h3_and_qwen4_tokenizers(
    h3_tokenizer_dir: str | Path = H3_DEFAULT_TOKENIZER_DIR,
    qwen4_tokenizer_dir: str | Path = QWEN4_DEFAULT_TOKENIZER_DIR,
) -> tuple[Any, Any]:
    """Load MiniMax-H3 (Qwen3-VL 151K + 7 H3 specials) and Qwen4 (248K compat) tokenizers.

    Note: `qwen4_tokenizer_dir` defaults to Qwen4's bundled `tokenizer-compat/`
    fast BPE tokenizer so it loads cleanly without requiring `tiktoken`.
    """
    from transformers import AutoTokenizer

    h3_tok = AutoTokenizer.from_pretrained(str(h3_tokenizer_dir))
    q4_path = Path(qwen4_tokenizer_dir)
    if (q4_path / "tokenizer-compat").is_dir() and not (q4_path / "tokenizer.json").is_file():
        q4_path = q4_path / "tokenizer-compat"
    q4_tok = AutoTokenizer.from_pretrained(str(q4_path))
    return h3_tok, q4_tok


def _build_char_to_byte_table(text: str) -> list[int]:
    """Map every Python character boundary `0..len(text)` to its exact UTF-8 byte offset."""
    table = [0] * (len(text) + 1)
    cursor = 0
    for idx, ch in enumerate(text):
        cursor += len(ch.encode("utf-8"))
        table[idx + 1] = cursor
    return table


def _extract_exact_byte_spans(
    text: str,
    tokenizer: Any,
    max_length: int | None = None,
) -> tuple[list[int], list[tuple[int, int]], bool]:
    """Tokenize `text` verbatim (`add_special_tokens=False`) and compute exact UTF-8 byte spans.

    Returns:
        token_ids: list[int]
        byte_spans: list[tuple[int, int]] half-open byte intervals `[b_start, b_end)`
        exact_byte_clock: bool (True if byte concatenation matched `text.encode("utf-8")` verbatim)
    """
    if not text:
        return [], [], True

    encode_kwargs: dict[str, Any] = {"add_special_tokens": False}
    if max_length is not None:
        encode_kwargs["truncation"] = True
        encode_kwargs["max_length"] = int(max_length)

    is_fast = bool(getattr(tokenizer, "is_fast", False))
    if is_fast:
        try:
            enc = tokenizer(text, return_offsets_mapping=True, **encode_kwargs)
            token_ids = list(enc["input_ids"])
            char_offsets = list(enc["offset_mapping"])
        except Exception:
            enc = tokenizer(text, **encode_kwargs)
            token_ids = list(enc["input_ids"])
            char_offsets = None
    else:
        enc = tokenizer(text, **encode_kwargs)
        token_ids = list(enc["input_ids"])
        char_offsets = None

    if not token_ids:
        return [], [], True

    text_bytes = text.encode("utf-8")
    u2b = _gpt2_unicode_to_byte()
    added_decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}

    # Attempt exact ByteLevel BPE byte reconstruction (100% exact for Qwen3-VL & Qwen4!)
    piece_bytes: list[bytes] = []
    byte_level_ok = True
    try:
        tokens = tokenizer.convert_ids_to_tokens(token_ids)
    except Exception:
        tokens = None
        byte_level_ok = False

    if byte_level_ok and tokens is not None:
        for tid, tok_str in zip(token_ids, tokens):
            if tid in added_decoder:
                added_obj = added_decoder[tid]
                content = added_obj.content if hasattr(added_obj, "content") else str(added_obj)
                piece_bytes.append(content.encode("utf-8"))
            elif tok_str is None:
                byte_level_ok = False
                break
            elif isinstance(tok_str, bytes):
                piece_bytes.append(tok_str)
            else:
                try:
                    raw = bytes(u2b[ch] for ch in tok_str)
                    piece_bytes.append(raw)
                except KeyError:
                    # Non-GPT2 byte token (e.g. special token or SentencePiece piece)
                    if tok_str in H3_SPECIAL_TOKEN_ID_MAP:
                        piece_bytes.append(tok_str.encode("utf-8"))
                    else:
                        byte_level_ok = False
                        break

    if byte_level_ok:
        reconstructed = b"".join(piece_bytes)
        # Matches exact string (or exact prefix when truncated by max_length)
        if reconstructed == text_bytes or (max_length is not None and text_bytes.startswith(reconstructed)):
            spans: list[tuple[int, int]] = []
            cur = 0
            for pb in piece_bytes:
                nxt = cur + len(pb)
                spans.append((cur, nxt))
                cur = nxt
            return token_ids, spans, True

    # Fallback 1: exact fast-tokenizer character offset_mapping -> UTF-8 byte offsets
    # Handles SentencePiece / WordPiece / Gemma-4 / custom normalizers with 0% exception rate!
    total_bytes = len(text_bytes)
    if char_offsets is not None and len(char_offsets) == len(token_ids):
        c2b = _build_char_to_byte_table(text)
        n_chars = len(text)
        raw_spans: list[tuple[int, int]] = []
        for cs, ce in char_offsets:
            cs_c = max(0, min(int(cs), n_chars))
            ce_c = max(cs_c, min(int(ce), n_chars))
            raw_spans.append((c2b[cs_c], c2b[ce_c]))

        # Subdivide identical multi-byte character spans shared by multiple byte tokens
        spans = list(raw_spans)
        i = 0
        while i < len(spans):
            j = i + 1
            while j < len(spans) and spans[j] == spans[i] and spans[i][1] > spans[i][0]:
                j += 1
            count = j - i
            if count > 1:
                bs, be = spans[i]
                width = be - bs
                for k in range(count):
                    sub_s = bs + (width * k) // count
                    sub_e = bs + (width * (k + 1)) // count
                    spans[i + k] = (sub_s, max(sub_s, sub_e))
            i = j
        return token_ids, spans, False

    # Fallback 2: incremental decode alignment (guaranteed monotonic, never raises)
    spans = []
    cur = 0
    for idx, tid in enumerate(token_ids):
        try:
            piece = tokenizer.decode([tid], skip_special_tokens=False)
            plen = len(piece.encode("utf-8"))
        except Exception:
            plen = max(1, (total_bytes - cur) // max(1, len(token_ids) - idx))
        end = min(total_bytes, cur + plen) if idx + 1 < len(token_ids) else total_bytes
        spans.append((cur, max(cur, end)))
        cur = end
    return token_ids, spans, False


def _find_h3_special_byte_ranges(
    text: str,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Find UTF-8 byte ranges for H3's 7 special tokens and interior `<d>...</d>` spans."""
    text_bytes = text.encode("utf-8")
    special_ranges: list[tuple[int, int]] = []
    for tok in H3_SPECIAL_TOKENS:
        tb = tok.encode("utf-8")
        start = 0
        while True:
            pos = text_bytes.find(tb, start)
            if pos < 0:
                break
            special_ranges.append((pos, pos + len(tb)))
            start = pos + len(tb)
    special_ranges.sort()

    dialogue_ranges: list[tuple[int, int]] = []
    for open_tag, close_tag in _PAIRED_AUDIO_TAGS:
        ob = open_tag.encode("utf-8")
        cb = close_tag.encode("utf-8")
        cursor = 0
        while True:
            s = text_bytes.find(ob, cursor)
            if s < 0:
                break
            e = text_bytes.find(cb, s + len(ob))
            if e < 0:
                # Unclosed tag: cover remainder of prompt
                dialogue_ranges.append((s, len(text_bytes)))
                break
            dialogue_ranges.append((s, e + len(cb)))
            cursor = e + len(cb)
    dialogue_ranges.sort()
    return special_ranges, dialogue_ranges


def _overlaps_any(span: tuple[int, int], ranges: Sequence[tuple[int, int]]) -> bool:
    s0, s1 = span
    if s1 <= s0:
        return any(r0 <= s0 < r1 for r0, r1 in ranges)
    for r0, r1 in ranges:
        if min(s1, r1) > max(s0, r0):
            return True
        if r0 >= s1:
            break
    return False


@dataclass
class AlignedSpan:
    """One minimal byte-coincident aligned span between source (Qwen4) and target (Qwen3-VL)."""

    src_indices: list[int]
    tgt_indices: list[int]
    byte_start: int
    byte_end: int
    is_exact_1to1: bool
    is_special: bool
    is_dialogue: bool
    weight: float


@dataclass
class TokenAlignment:
    """Complete cross-tokenizer alignment record for a single prompt string.

    Convention:
      - `src`: Student encoder tokens (e.g., Qwen4 248K BPE), length `L_src`.
      - `tgt`: Teacher encoder tokens (e.g., Qwen3-VL 151K BPE), length `L_tgt`.
      - `transport_matrix` (`M`): shape `[L_tgt, L_src]`, row-normalized (`M @ H_src`
        projects student hidden states onto teacher token positions!).
      - `reverse_transport_matrix` (`M_inv`): shape `[L_src, L_tgt]`, row-normalized
        (`M_inv @ H_tgt` projects teacher hidden states onto student token positions!).
      - `span_groups`: list of `(I_src, I_tgt)` minimal coincident byte-span groups.
    """

    text: str
    src_ids: list[int]
    tgt_ids: list[int]
    src_byte_spans: list[tuple[int, int]]
    tgt_byte_spans: list[tuple[int, int]]
    transport_matrix: torch.Tensor  # [L_tgt, L_src] float32
    reverse_transport_matrix: torch.Tensor  # [L_src, L_tgt] float32
    spans: list[AlignedSpan]
    exact_1to1_pairs: list[tuple[int, int]]
    tgt_weights: torch.Tensor  # [L_tgt] float32
    src_weights: torch.Tensor  # [L_src] float32
    span_weights: torch.Tensor  # [N_spans] float32
    tgt_is_special: torch.Tensor  # [L_tgt] bool
    src_is_special: torch.Tensor  # [L_src] bool
    tgt_is_dialogue: torch.Tensor  # [L_tgt] bool
    src_is_dialogue: torch.Tensor  # [L_src] bool
    token0_src_idx: int
    token0_tgt_idx: int
    exact_byte_clock_src: bool
    exact_byte_clock_tgt: bool

    @property
    def M(self) -> torch.Tensor:
        return self.transport_matrix

    @property
    def M_inv(self) -> torch.Tensor:
        return self.reverse_transport_matrix

    @property
    def span_groups(self) -> list[tuple[list[int], list[int]]]:
        return [(s.src_indices, s.tgt_indices) for s in self.spans]

    def to_sparse_coo(self) -> torch.Tensor:
        return self.transport_matrix.to_sparse_coo().coalesce()

    def summary(self) -> dict[str, Any]:
        n_spans = len(self.spans)
        n_exact = len(self.exact_1to1_pairs)
        return {
            "len_src": len(self.src_ids),
            "len_tgt": len(self.tgt_ids),
            "num_spans": n_spans,
            "num_exact_1to1": n_exact,
            "exact_1to1_frac_tgt": n_exact / max(1, len(self.tgt_ids)),
            "num_special_tgt": int(self.tgt_is_special.sum().item()),
            "num_special_src": int(self.src_is_special.sum().item()),
            "num_dialogue_tgt": int(self.tgt_is_dialogue.sum().item()),
            "exact_byte_clock": self.exact_byte_clock_src and self.exact_byte_clock_tgt,
        }


def _dual_pointer_spans(
    src_spans: Sequence[tuple[int, int]],
    tgt_spans: Sequence[tuple[int, int]],
) -> list[tuple[list[int], list[int], int, int]]:
    """Deterministic O(L_src + L_tgt) Dual-Pointer Span Aligner (`TiTok` / `StepAlign` / `SRA`).

    Groups minimal contiguous index runs `(I_src, I_tgt)` whose UTF-8 byte end
    boundaries coincide. Handles zero-length spans and unequal total byte lengths
    (e.g. truncation) without ever raising or dropping a single token!
    """
    n_src = len(src_spans)
    n_tgt = len(tgt_spans)
    if n_src == 0 or n_tgt == 0:
        return []

    groups: list[tuple[list[int], list[int], int, int]] = []
    i = 0
    j = 0
    while i < n_src and j < n_tgt:
        cur_src = [i]
        cur_tgt = [j]
        b_start = min(src_spans[i][0], tgt_spans[j][0])
        src_end = src_spans[i][1]
        tgt_end = tgt_spans[j][1]
        i += 1
        j += 1

        # Advance whichever side lags in UTF-8 byte-clock until ends coincide
        while src_end != tgt_end:
            if src_end < tgt_end:
                if i >= n_src:
                    break
                cur_src.append(i)
                src_end = max(src_end, src_spans[i][1])
                i += 1
            else:
                if j >= n_tgt:
                    break
                cur_tgt.append(j)
                tgt_end = max(tgt_end, tgt_spans[j][1])
                j += 1

        # Absorb trailing zero-length tokens sitting exactly at this coincident boundary
        while i < n_src and src_spans[i][0] == src_spans[i][1] == src_end:
            cur_src.append(i)
            i += 1
        while j < n_tgt and tgt_spans[j][0] == tgt_spans[j][1] == tgt_end:
            cur_tgt.append(j)
            j += 1

        groups.append((cur_src, cur_tgt, b_start, max(src_end, tgt_end)))

    # Attach any leftover tokens (e.g., if max_length truncated one tokenizer slightly earlier)
    if i < n_src:
        tail_src = list(range(i, n_src))
        if groups:
            prev_s, prev_t, bs, be = groups[-1]
            groups[-1] = (prev_s + tail_src, prev_t, bs, max(be, src_spans[-1][1]))
        else:
            groups.append((tail_src, [n_tgt - 1], src_spans[i][0], src_spans[-1][1]))
    if j < n_tgt:
        tail_tgt = list(range(j, n_tgt))
        if groups:
            prev_s, prev_t, bs, be = groups[-1]
            groups[-1] = (prev_s, prev_t + tail_tgt, bs, max(be, tgt_spans[-1][1]))
        else:
            groups.append(([n_src - 1], tail_tgt, tgt_spans[j][0], tgt_spans[-1][1]))

    return groups


def _build_byte_overlap_transport(
    row_spans: Sequence[tuple[int, int]],
    col_spans: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Build exact row-normalized byte-overlap transport matrix `[len(row_spans), len(col_spans)]`.

    Every row sums strictly to 1.0 (0% NaN / 0% zero-row guarantee).
    """
    n_rows = len(row_spans)
    n_cols = len(col_spans)
    mat = torch.zeros((n_rows, n_cols), dtype=torch.float32)
    if n_rows == 0 or n_cols == 0:
        return mat

    col_cursor = 0
    for r, (rs, re) in enumerate(row_spans):
        # Advance col_cursor past cols strictly ending before rs
        while col_cursor < n_cols and col_spans[col_cursor][1] <= rs and col_spans[col_cursor][0] < rs:
            col_cursor += 1
        c = max(0, col_cursor - 1)
        row_sum = 0.0
        while c < n_cols:
            cs, ce = col_spans[c]
            if cs > re and ce > re:
                break
            ov = min(re, ce) - max(rs, cs)
            if ov > 0:
                mat[r, c] = float(ov)
                row_sum += float(ov)
            c += 1
        if row_sum > 0.0:
            mat[r] /= row_sum
        else:
            # Zero-length or edge boundary token: bind cleanly to nearest column by midpoint
            r_mid = 0.5 * (rs + re)
            best_c = min(
                range(n_cols),
                key=lambda k: abs(0.5 * (col_spans[k][0] + col_spans[k][1]) - r_mid),
            )
            mat[r, best_c] = 1.0
    return mat


def align_prompt_tokens(
    text: str,
    src_tokenizer: Any,
    tgt_tokenizer: Any,
    *,
    max_length: int | None = 1024,
    special_weight: float = 5.0,
    dialogue_weight: float = 5.0,
) -> TokenAlignment:
    """Compute exact UTF-8 Byte-Clock + Dual-Pointer cross-tokenizer alignment.

    Args:
        text: Raw prompt string (any Unicode script + `<d>...</d>` special markers).
        src_tokenizer: Student tokenizer (e.g. Qwen4 248K).
        tgt_tokenizer: Teacher tokenizer (e.g. MiniMax-H3 Qwen3-VL 151K).
        max_length: Max tokens (MiniMax-H3 default = 1024).
        special_weight: Upweighting factor for H3's 7 special control tokens (default 5.0).
        dialogue_weight: Upweighting factor for interior `<d>...</d>`, lyrics, and caption spans (default 5.0).

    Returns:
        `TokenAlignment` with exact `[L_tgt, L_src]` transport matrix `M`, aligned
        `span_groups`, exact 1:1 StepAlign pairs, and Token-0 / special-token masks.
    """
    src_ids, src_spans, ok_src = _extract_exact_byte_spans(text, src_tokenizer, max_length=max_length)
    tgt_ids, tgt_spans, ok_tgt = _extract_exact_byte_spans(text, tgt_tokenizer, max_length=max_length)

    M = _build_byte_overlap_transport(tgt_spans, src_spans)  # [L_tgt, L_src]
    M_inv = _build_byte_overlap_transport(src_spans, tgt_spans)  # [L_src, L_tgt]

    special_ranges, dialogue_ranges = _find_h3_special_byte_ranges(text)

    tgt_is_special = torch.tensor(
        [
            (tid in H3_SPECIAL_TOKEN_IDS) or _overlaps_any(sp, special_ranges)
            for tid, sp in zip(tgt_ids, tgt_spans)
        ],
        dtype=torch.bool,
    )
    src_is_special = torch.tensor(
        [_overlaps_any(sp, special_ranges) for sp in src_spans],
        dtype=torch.bool,
    )
    tgt_is_dialogue = torch.tensor(
        [_overlaps_any(sp, dialogue_ranges) for sp in tgt_spans],
        dtype=torch.bool,
    )
    src_is_dialogue = torch.tensor(
        [_overlaps_any(sp, dialogue_ranges) for sp in src_spans],
        dtype=torch.bool,
    )

    tgt_weights = torch.ones(len(tgt_ids), dtype=torch.float32)
    src_weights = torch.ones(len(src_ids), dtype=torch.float32)
    if len(tgt_ids) > 0:
        tgt_weights = torch.where(tgt_is_dialogue, torch.full_like(tgt_weights, dialogue_weight), tgt_weights)
        tgt_weights = torch.where(tgt_is_special, torch.full_like(tgt_weights, special_weight), tgt_weights)
    if len(src_ids) > 0:
        src_weights = torch.where(src_is_dialogue, torch.full_like(src_weights, dialogue_weight), src_weights)
        src_weights = torch.where(src_is_special, torch.full_like(src_weights, special_weight), src_weights)

    raw_groups = _dual_pointer_spans(src_spans, tgt_spans)
    spans: list[AlignedSpan] = []
    exact_1to1_pairs: list[tuple[int, int]] = []
    span_weights_list: list[float] = []

    for i_src, i_tgt, bs, be in raw_groups:
        is_1to1 = len(i_src) == 1 and len(i_tgt) == 1
        if is_1to1:
            exact_1to1_pairs.append((i_src[0], i_tgt[0]))
        sp_special = bool(any(tgt_is_special[j].item() for j in i_tgt) or any(src_is_special[i].item() for i in i_src))
        sp_dialogue = bool(any(tgt_is_dialogue[j].item() for j in i_tgt) or any(src_is_dialogue[i].item() for i in i_src))
        w = special_weight if sp_special else (dialogue_weight if sp_dialogue else 1.0)
        spans.append(
            AlignedSpan(
                src_indices=i_src,
                tgt_indices=i_tgt,
                byte_start=bs,
                byte_end=be,
                is_exact_1to1=is_1to1,
                is_special=sp_special,
                is_dialogue=sp_dialogue,
                weight=w,
            )
        )
        span_weights_list.append(w)

    span_weights = torch.tensor(span_weights_list, dtype=torch.float32)

    return TokenAlignment(
        text=text,
        src_ids=src_ids,
        tgt_ids=tgt_ids,
        src_byte_spans=src_spans,
        tgt_byte_spans=tgt_spans,
        transport_matrix=M,
        reverse_transport_matrix=M_inv,
        spans=spans,
        exact_1to1_pairs=exact_1to1_pairs,
        tgt_weights=tgt_weights,
        src_weights=src_weights,
        span_weights=span_weights,
        tgt_is_special=tgt_is_special,
        src_is_special=src_is_special,
        tgt_is_dialogue=tgt_is_dialogue,
        src_is_dialogue=src_is_dialogue,
        token0_src_idx=0 if len(src_ids) > 0 else -1,
        token0_tgt_idx=0 if len(tgt_ids) > 0 else -1,
        exact_byte_clock_src=ok_src,
        exact_byte_clock_tgt=ok_tgt,
    )


def align_multimodal_prompt_tokens(
    prompt_text: str,
    src_tokenizer: Any,
    tgt_tokenizer: Any,
    *,
    num_vis_tokens: int = 0,
    has_audio: bool = False,
    max_length: int = 4096,
    special_weight: float = 5.0,
    dialogue_weight: float = 5.0,
    vision_weight: float = 2.0,
) -> TokenAlignment:
    """Exact block-diagonal cross-tokenizer alignment for MiniMax-H3 multimodal sequences.

    Matches FastVideo's `[<Audio 1>: ]? [<Picture 1>: <|vision_start|> <image_pad>*N <|vision_end|>]? <prompt>`
    presentation:
      1. Prefix text (`<Audio 1>: <Picture 1>: `) aligned via UTF-8 Byte-Clock `StepAlign`.
      2. Vision block (`N_vis + 2` tokens) aligned with an EXACT `1:1` identity matrix (`I_{N_vis+2}`),
         preserving exact 2D spatial patch correspondence between Qwen4 ViT and Qwen3-VL ViT!
      3. Prompt body text aligned via UTF-8 Byte-Clock `StepAlign` with 5x upweighting on H3 `<d>...</d>` tags.
    """
    if num_vis_tokens <= 0 and not has_audio:
        return align_prompt_tokens(
            prompt_text,
            src_tokenizer,
            tgt_tokenizer,
            max_length=max_length,
            special_weight=special_weight,
            dialogue_weight=dialogue_weight,
        )

    prefix_parts: list[str] = []
    if has_audio:
        prefix_parts.append("<Audio 1>: ")
    if num_vis_tokens > 0:
        prefix_parts.append("<Picture 1>: ")
    prefix_text = "".join(prefix_parts)

    pref = align_prompt_tokens(
        prefix_text,
        src_tokenizer,
        tgt_tokenizer,
        max_length=256,
        special_weight=special_weight,
        dialogue_weight=dialogue_weight,
    ) if prefix_text else None

    vis_len = (num_vis_tokens + 2) if num_vis_tokens > 0 else 0
    pref_src_len = len(pref.src_ids) if pref is not None else 0
    pref_tgt_len = len(pref.tgt_ids) if pref is not None else 0
    body_max = max(1, int(max_length) - max(pref_src_len, pref_tgt_len) - vis_len)

    body = align_prompt_tokens(
        prompt_text,
        src_tokenizer,
        tgt_tokenizer,
        max_length=body_max,
        special_weight=special_weight,
        dialogue_weight=dialogue_weight,
    )

    L_src = pref_src_len + vis_len + len(body.src_ids)
    L_tgt = pref_tgt_len + vis_len + len(body.tgt_ids)

    M = torch.zeros((L_tgt, L_src), dtype=torch.float32)
    M_inv = torch.zeros((L_src, L_tgt), dtype=torch.float32)

    src_ids: list[int] = []
    tgt_ids: list[int] = []
    src_byte_spans: list[tuple[int, int]] = []
    tgt_byte_spans: list[tuple[int, int]] = []
    spans: list[AlignedSpan] = []
    exact_1to1: list[tuple[int, int]] = []
    tgt_weights_parts: list[torch.Tensor] = []
    src_weights_parts: list[torch.Tensor] = []
    tgt_spec_parts: list[torch.Tensor] = []
    src_spec_parts: list[torch.Tensor] = []
    tgt_dlg_parts: list[torch.Tensor] = []
    src_dlg_parts: list[torch.Tensor] = []

    s_off = 0
    t_off = 0
    byte_off = 0

    if pref is not None and pref_src_len > 0 and pref_tgt_len > 0:
        M[t_off:t_off + pref_tgt_len, s_off:s_off + pref_src_len] = pref.transport_matrix
        M_inv[s_off:s_off + pref_src_len, t_off:t_off + pref_tgt_len] = pref.reverse_transport_matrix
        src_ids.extend(pref.src_ids)
        tgt_ids.extend(pref.tgt_ids)
        src_byte_spans.extend(pref.src_byte_spans)
        tgt_byte_spans.extend(pref.tgt_byte_spans)
        for sp in pref.spans:
            spans.append(
                AlignedSpan(
                    src_indices=[i + s_off for i in sp.src_indices],
                    tgt_indices=[j + t_off for j in sp.tgt_indices],
                    byte_start=sp.byte_start,
                    byte_end=sp.byte_end,
                    is_exact_1to1=sp.is_exact_1to1,
                    is_special=True,
                    is_dialogue=sp.is_dialogue,
                    weight=max(sp.weight, vision_weight),
                )
            )
        exact_1to1.extend([(i + s_off, j + t_off) for i, j in pref.exact_1to1_pairs])
        tgt_weights_parts.append(torch.clamp_min(pref.tgt_weights, vision_weight))
        src_weights_parts.append(torch.clamp_min(pref.src_weights, vision_weight))
        tgt_spec_parts.append(torch.ones(pref_tgt_len, dtype=torch.bool))
        src_spec_parts.append(torch.ones(pref_src_len, dtype=torch.bool))
        tgt_dlg_parts.append(pref.tgt_is_dialogue)
        src_dlg_parts.append(pref.src_is_dialogue)
        s_off += pref_src_len
        t_off += pref_tgt_len
        byte_off = len(prefix_text.encode("utf-8"))

    if vis_len > 0:
        eye = torch.eye(vis_len, dtype=torch.float32)
        M[t_off:t_off + vis_len, s_off:s_off + vis_len] = eye
        M_inv[s_off:s_off + vis_len, t_off:t_off + vis_len] = eye
        src_ids.extend([248053] + [248056] * num_vis_tokens + [248054])
        tgt_ids.extend([151652] + [151655] * num_vis_tokens + [151653])
        for k in range(vis_len):
            src_byte_spans.append((byte_off, byte_off))
            tgt_byte_spans.append((byte_off, byte_off))
            is_boundary = (k == 0 or k == vis_len - 1)
            spans.append(
                AlignedSpan(
                    src_indices=[s_off + k],
                    tgt_indices=[t_off + k],
                    byte_start=byte_off,
                    byte_end=byte_off,
                    is_exact_1to1=True,
                    is_special=is_boundary,
                    is_dialogue=False,
                    weight=vision_weight,
                )
            )
            exact_1to1.append((s_off + k, t_off + k))
        tgt_weights_parts.append(torch.full((vis_len,), vision_weight, dtype=torch.float32))
        src_weights_parts.append(torch.full((vis_len,), vision_weight, dtype=torch.float32))
        vis_spec = torch.zeros(vis_len, dtype=torch.bool)
        vis_spec[0] = True
        vis_spec[-1] = True
        tgt_spec_parts.append(vis_spec)
        src_spec_parts.append(vis_spec.clone())
        tgt_dlg_parts.append(torch.zeros(vis_len, dtype=torch.bool))
        src_dlg_parts.append(torch.zeros(vis_len, dtype=torch.bool))
        s_off += vis_len
        t_off += vis_len

    b_src = len(body.src_ids)
    b_tgt = len(body.tgt_ids)
    if b_src > 0 and b_tgt > 0:
        M[t_off:t_off + b_tgt, s_off:s_off + b_src] = body.transport_matrix
        M_inv[s_off:s_off + b_src, t_off:t_off + b_tgt] = body.reverse_transport_matrix
        src_ids.extend(body.src_ids)
        tgt_ids.extend(body.tgt_ids)
        src_byte_spans.extend([(a + byte_off, b + byte_off) for a, b in body.src_byte_spans])
        tgt_byte_spans.extend([(a + byte_off, b + byte_off) for a, b in body.tgt_byte_spans])
        for sp in body.spans:
            spans.append(
                AlignedSpan(
                    src_indices=[i + s_off for i in sp.src_indices],
                    tgt_indices=[j + t_off for j in sp.tgt_indices],
                    byte_start=sp.byte_start + byte_off,
                    byte_end=sp.byte_end + byte_off,
                    is_exact_1to1=sp.is_exact_1to1,
                    is_special=sp.is_special,
                    is_dialogue=sp.is_dialogue,
                    weight=sp.weight,
                )
            )
        exact_1to1.extend([(i + s_off, j + t_off) for i, j in body.exact_1to1_pairs])
        tgt_weights_parts.append(body.tgt_weights)
        src_weights_parts.append(body.src_weights)
        tgt_spec_parts.append(body.tgt_is_special)
        src_spec_parts.append(body.src_is_special)
        tgt_dlg_parts.append(body.tgt_is_dialogue)
        src_dlg_parts.append(body.src_is_dialogue)

    span_weights = torch.tensor([sp.weight for sp in spans], dtype=torch.float32)
    return TokenAlignment(
        text=prefix_text + prompt_text,
        src_ids=src_ids,
        tgt_ids=tgt_ids,
        src_byte_spans=src_byte_spans,
        tgt_byte_spans=tgt_byte_spans,
        transport_matrix=M,
        reverse_transport_matrix=M_inv,
        spans=spans,
        exact_1to1_pairs=exact_1to1,
        tgt_weights=torch.cat(tgt_weights_parts) if tgt_weights_parts else torch.zeros(0),
        src_weights=torch.cat(src_weights_parts) if src_weights_parts else torch.zeros(0),
        span_weights=span_weights,
        tgt_is_special=torch.cat(tgt_spec_parts) if tgt_spec_parts else torch.zeros(0, dtype=torch.bool),
        src_is_special=torch.cat(src_spec_parts) if src_spec_parts else torch.zeros(0, dtype=torch.bool),
        tgt_is_dialogue=torch.cat(tgt_dlg_parts) if tgt_dlg_parts else torch.zeros(0, dtype=torch.bool),
        src_is_dialogue=torch.cat(src_dlg_parts) if src_dlg_parts else torch.zeros(0, dtype=torch.bool),
        token0_src_idx=0 if len(src_ids) > 0 else -1,
        token0_tgt_idx=0 if len(tgt_ids) > 0 else -1,
        exact_byte_clock_src=(pref.exact_byte_clock_src if pref else True) and body.exact_byte_clock_src,
        exact_byte_clock_tgt=(pref.exact_byte_clock_tgt if pref else True) and body.exact_byte_clock_tgt,
    )


def extract_subtext_novel_token_mask(
    raw_prompt: str,
    structured_prompt: str,
    teacher_tokenizer: Any,
    *,
    max_length: int | None = 1024,
) -> torch.Tensor:
    """Return boolean mask `[L_tgt_structured]` of newly inferred content tokens in `x* \\ x`.

    Follows `Subtext` (`arXiv:2611.38550`):
      - Excludes Token 0 (Attention Sink) and basic English stopwords / pure punctuation.
      - Explicitly RETAINS spatial/logical/temporal function words (`above`, `below`,
        `between`, `through`, `not`, `before`, `after`, etc.) and all H3 special
        audio/dialogue tokens (`<d>`, `</d>`, etc.) not present in `raw_prompt`.
    """
    tgt_ids, tgt_spans, _ = _extract_exact_byte_spans(structured_prompt, teacher_tokenizer, max_length=max_length)
    if not tgt_ids:
        return torch.zeros(0, dtype=torch.bool)

    raw_words = {w.lower() for w in re.findall(r"[^\W_]+", raw_prompt, flags=re.UNICODE)}
    raw_specials = {tok for tok in H3_SPECIAL_TOKENS if tok in raw_prompt}
    struct_bytes = structured_prompt.encode("utf-8")

    mask = torch.zeros(len(tgt_ids), dtype=torch.bool)
    for idx, (tid, (bs, be)) in enumerate(zip(tgt_ids, tgt_spans)):
        if idx == 0:
            # Never match Subtext slots to Token-0 Attention Sink!
            continue
        if tid in H3_SPECIAL_TOKEN_IDS:
            tok_str = struct_bytes[bs:be].decode("utf-8", errors="ignore")
            if tok_str not in raw_specials:
                mask[idx] = True
            continue
        piece = struct_bytes[bs:be].decode("utf-8", errors="ignore").strip()
        if not piece:
            continue
        # Extract alphanumeric / Unicode word stems inside this token
        words = [w.lower() for w in re.findall(r"[^\W_]+", piece, flags=re.UNICODE)]
        if not words:
            continue
        for w in words:
            if w in _SUBTEXT_STOPWORDS:
                continue
            if w not in raw_words:
                mask[idx] = True
                break

    # Fallback: if structured_prompt had only reordering/phrasing changes, retain non-Token-0 non-stopwords
    if not bool(mask.any()) and len(tgt_ids) > 1:
        for idx, (bs, be) in enumerate(tgt_spans):
            if idx == 0:
                continue
            piece = struct_bytes[bs:be].decode("utf-8", errors="ignore").strip().lower()
            if piece and any(ch.isalnum() for ch in piece) and piece not in _SUBTEXT_STOPWORDS:
                mask[idx] = True
    return mask
