import json
import regex as re

from pathlib import Path


# ==========================================
# 1. Regex patterns
# ==========================================

gpt2pat = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

gpt4pat = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s"""

gpt2_pattern = re.compile(gpt2pat)

gpt4_pattern = re.compile(gpt4pat)


# ==========================================
# 2. Regex chunking
# ==========================================

def split_text(text, pattern=gpt2_pattern):

    text_chunks = pattern.findall(text)

    return text_chunks


# ==========================================
# 3. Initial byte vocabulary
# ==========================================

def initial_vocab():

    vocab = {
        idx: bytes([idx])
        for idx in range(256)
    }

    return vocab


# ==========================================
# 4. Pair frequency counting
# ==========================================

def get_stats(ids, counts=None):

    counts = {} if counts is None else counts

    for pair in zip(ids, ids[1:]):

        counts[pair] = counts.get(pair, 0) + 1

    return counts


# ==========================================
# 5. Merge adjacent token pairs
# ==========================================

def merge(ids, pair, idx):

    newids = []

    i = 0

    while i < len(ids):

        if (
            i < len(ids) - 1
            and ids[i] == pair[0]
            and ids[i + 1] == pair[1]
        ):

            newids.append(idx)

            i += 2

        else:

            newids.append(ids[i])

            i += 1

    return newids


# ==========================================
# 6. Register special tokens
# ==========================================

EOT = "<|endoftext|>"


def register_special_tokens(vocab_size):

    if vocab_size < 257:
        raise ValueError("Vocabulary size must be at least 257")

    special_tokens = {
        EOT: vocab_size - 1
    }

    return special_tokens


# ==========================================
# 7. Build final vocabulary
# ==========================================

def build_vocab(merges, special_tokens=None):

    vocab = initial_vocab()

    # Add learned BPE tokens

    for (p0, p1), idx in merges.items():

        if idx != len(vocab):
            raise ValueError("Invalid merge ID order")

        vocab[idx] = vocab[p0] + vocab[p1]

    # Add special tokens

    for token, idx in (special_tokens or {}).items():

        if idx in vocab:
            raise ValueError("Special token ID collision")

        vocab[idx] = token.encode("utf-8")

    return vocab


# ==========================================
# 8. Encode a single chunk
# ==========================================

def encode_chunk(text_bytes, merges):

    tokens = list(text_bytes)

    while len(tokens) >= 2:

        counts = get_stats(tokens)

        pair = min(
            counts,
            key=lambda p: merges.get(p, float("inf"))
        )

        if pair not in merges:

            break

        idx = merges[pair]

        tokens = merge(tokens, pair, idx)

    return tokens


# ==========================================
# 9. Encode ordinary text
# ==========================================

def encode_ordinary(text, merges, pattern=gpt2_pattern):

    text_chunks = split_text(text, pattern)

    ids = []

    for chunk in text_chunks:

        chunk_bytes = chunk.encode("utf-8")

        chunk_ids = encode_chunk(chunk_bytes, merges)

        ids.extend(chunk_ids)

    return ids


# ==========================================
# 10. Encode with special tokens
# ==========================================

def encode(
    text,
    merges,
    special_tokens,
    pattern=gpt2_pattern,
    allowed_special=False
):

    # Ordinary text

    if EOT not in special_tokens or EOT not in text:

        return encode_ordinary(text, merges, pattern)

    # Prevent accidental special token encoding

    if not allowed_special:

        raise ValueError("Special token found in input")

    # Split text around special token

    parts = text.split(EOT)

    ids = []

    for i, part in enumerate(parts):

        chunk_ids = encode_ordinary(
            part,
            merges,
            pattern
        )

        ids.extend(chunk_ids)

        if i < len(parts) - 1:

            ids.append(special_tokens[EOT])

    return ids


# ==========================================
# 11. Decode token IDs
# ==========================================

def decode(ids, vocab, errors="replace"):

    text_bytes = b"".join(
        vocab[idx] for idx in ids
    )

    text = text_bytes.decode(
        "utf-8",
        errors=errors
    )

    return text


# ==========================================
# 12. Save trained tokenizer
# ==========================================

def save(path, pattern, merges, special_tokens):

    model = {

        "format": "gptbpe",

        "version": 1,

        "pattern": pattern,

        "merges": [
            [p0, p1, idx]
            for (p0, p1), idx in merges.items()
        ],

        "special_tokens": special_tokens
    }

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open("w", encoding="utf-8") as f:

        json.dump(model, f, indent=2)


# ==========================================
# 13. Load trained tokenizer
# ==========================================

def load(path):

    with open(path, "r", encoding="utf-8") as f:

        model = json.load(f)

    if (
        model.get("format") != "gptbpe"
        or model.get("version") != 1
    ):

        raise ValueError("Unsupported tokenizer format")

    pattern = model["pattern"]

    merges = {
        (p0, p1): idx
        for p0, p1, idx in model["merges"]
    }

    special_tokens = model["special_tokens"]

    # Validate vocabulary

    build_vocab(merges, special_tokens)

    return pattern, merges, special_tokens