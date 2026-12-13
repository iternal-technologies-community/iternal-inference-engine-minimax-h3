#!/usr/bin/env python3
"""
build_iie_tokenizer.py - Build pure-C binary tokenizer (.iie_tok) for Qwen4-35B-A3B.

Exact binary format (matches IIE_TOK_MAGIC / Q4TOK_MAGIC = 0x4B4F5434514E5751):
  Header:   <QIII (magic, vocab_size, pool_bytes, num_special)
  Offsets:  <vocab_size I (uint32 byte offsets into string pool)
  Lengths:  <vocab_size I (uint32 byte lengths of each token)
  Pool:     pool_bytes raw UTF-8/byte token payloads
  Specials: num_special records of (<iI token_id, byte_len) + raw UTF-8 bytes

Supports Qwen4 HuggingFace snapshots containing `tiktoken.model` + `tokenizer_config.json`
(with fallback to `tokenizer-compat/tokenizer.json` if `tiktoken.model` is absent).
"""
import argparse
import base64
import json
import os
import struct
import sys

IIE_TOK_MAGIC = 0x4B4F5434514E5751
DEFAULT_MIN_VOCAB = 248320


def load_from_tiktoken(model_dir: str):
    tik_path = os.path.join(model_dir, "tiktoken.model")
    tc_path = os.path.join(model_dir, "tokenizer_config.json")
    if not os.path.isfile(tik_path) or not os.path.isfile(tc_path):
        return None

    vocab: dict[int, bytes] = {}
    with open(tik_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, rank_s = line.split()
            vocab[int(rank_s)] = base64.b64decode(b64)

    with open(tc_path, "r", encoding="utf-8") as f:
        tc = json.load(f)

    specials: list[tuple[int, bytes]] = []
    atd = tc.get("added_tokens_decoder", {})
    for k in sorted(atd.keys(), key=int):
        tid = int(k)
        content = atd[k]["content"]
        b = content.encode("utf-8")
        vocab[tid] = b
        specials.append((tid, b))

    return vocab, specials, f"{tik_path} + {tc_path}"


def gpt2_bytes_to_unicode():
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


def load_from_tokenizer_json(model_dir: str):
    candidates = [
        os.path.join(model_dir, "tokenizer.json"),
        os.path.join(model_dir, "tokenizer-compat", "tokenizer.json"),
    ]
    tok_json = next((p for p in candidates if os.path.isfile(p)), None)
    if tok_json is None:
        return None

    with open(tok_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    u2b = gpt2_bytes_to_unicode()
    vocab: dict[int, bytes] = {}
    for tok_str, tid in data["model"]["vocab"].items():
        vocab[int(tid)] = bytes(u2b[ch] for ch in tok_str)

    specials: list[tuple[int, bytes]] = []
    for entry in sorted(data.get("added_tokens", []), key=lambda x: int(x["id"])):
        tid = int(entry["id"])
        b = entry["content"].encode("utf-8")
        vocab[tid] = b
        specials.append((tid, b))

    return vocab, specials, tok_json


def verify_tokenizer_bin(path: str):
    with open(path, "rb") as f:
        magic, vocab_size, pool_bytes, num_special = struct.unpack("<QIII", f.read(20))
        assert magic == IIE_TOK_MAGIC, f"Bad magic: {hex(magic)}"
        offsets = struct.unpack(f"<{vocab_size}I", f.read(4 * vocab_size))
        lengths = struct.unpack(f"<{vocab_size}I", f.read(4 * vocab_size))
        pool = f.read(pool_bytes)
        assert len(pool) == pool_bytes, "Truncated string pool"

        found_specials = {}
        for _ in range(num_special):
            tid, slen = struct.unpack("<iI", f.read(8))
            text = f.read(slen).decode("utf-8")
            found_specials[text] = tid
            # Verify vocab table entry matches special text
            vo = offsets[tid]
            vl = lengths[tid]
            assert pool[vo : vo + vl].decode("utf-8") == text, f"Mismatch at special {tid}"

        extra = f.read()
        assert len(extra) == 0, f"Unexpected trailing bytes: {len(extra)}"

    # Verify all 256 single-byte tokens exist in vocab
    single_bytes = set()
    for tid in range(vocab_size):
        if lengths[tid] == 1:
            single_bytes.add(pool[offsets[tid]])
    assert len(single_bytes) == 256, f"Expected 256 single-byte tokens, got {len(single_bytes)}"

    # Verify key Qwen4 special tokens
    expected_keys = {
        "<|endoftext|>": 248044,
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<think>": 248068,
        "</think>": 248069,
    }
    for tok_str, exp_id in expected_keys.items():
        got = found_specials.get(tok_str)
        assert got == exp_id, f"Special {tok_str}: expected {exp_id}, got {got}"

    return {
        "vocab_size": vocab_size,
        "pool_bytes": pool_bytes,
        "num_special": num_special,
        "key_specials": expected_keys,
        "file_bytes": os.path.getsize(path),
    }


def main():
    ap = argparse.ArgumentParser(description="Build Qwen4-35B-A3B .iie_tok binary tokenizer.")
    ap.add_argument("model_dir", help="HuggingFace Qwen4 snapshot directory")
    ap.add_argument("out_path", help="Output .iie_tok file path")
    ap.add_argument("--min-vocab-size", type=int, default=DEFAULT_MIN_VOCAB)
    args = ap.parse_args()

    loaded = load_from_tiktoken(args.model_dir)
    if loaded is None:
        loaded = load_from_tokenizer_json(args.model_dir)
    if loaded is None:
        sys.exit(f"ERROR: Could not find tiktoken.model or tokenizer.json in {args.model_dir}")

    vocab, specials, src_desc = loaded
    vocab_size = max(max(vocab.keys()) + 1, args.min_vocab_size)

    offsets = []
    lengths = []
    pool = bytearray()
    for tid in range(vocab_size):
        b = vocab.get(tid, b"")
        offsets.append(len(pool))
        lengths.append(len(b))
        pool.extend(b)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    tmp_path = args.out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<QIII", IIE_TOK_MAGIC, vocab_size, len(pool), len(specials)))
        f.write(struct.pack(f"<{vocab_size}I", *offsets))
        f.write(struct.pack(f"<{vocab_size}I", *lengths))
        f.write(pool)
        for tid, b in specials:
            f.write(struct.pack("<iI", tid, len(b)))
            f.write(b)
    os.replace(tmp_path, args.out_path)

    info = verify_tokenizer_bin(args.out_path)
    print(f"[iie_tok] Source: {src_desc}")
    print(
        f"[iie_tok] Wrote {os.path.abspath(args.out_path)} "
        f"({info['file_bytes']:,} B / {info['file_bytes'] / (1024*1024):.2f} MiB) | "
        f"vocab_size={info['vocab_size']} | pool={info['pool_bytes']:,} B | "
        f"specials={info['num_special']}"
    )
    print(f"[iie_tok] Verified key special IDs: {info['key_specials']}")


if __name__ == "__main__":
    main()
