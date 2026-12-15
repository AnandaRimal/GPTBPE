import json
import random
import regex as re

from pathlib import Path

from core import (
    load,
    build_vocab,
    encode,
    encode_ordinary,
    decode,
    get_stats,
    merge
)

from trainer import train


# ==========================================
# 1. Load trained tokenizer
# ==========================================

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "models"
    / "gptbpe_50257.json"
)

pattern, merges, special_tokens = load(MODEL_PATH)

vocab = build_vocab(merges, special_tokens)

compiled_pattern = re.compile(pattern)

EOT = "<|endoftext|>"


# ==========================================
# 2. Test vocabulary size
# ==========================================

assert len(vocab) == 50257

assert len(merges) == 50000

assert set(vocab) == set(range(50257))

print("[PASS] Vocabulary size and token IDs")


# ==========================================
# 3. Test initial 256 bytes
# ==========================================

for idx in range(256):

    assert vocab[idx] == bytes([idx])

print("[PASS] All 256 initial byte tokens")


# ==========================================
# 4. Test every learned merge rule
# ==========================================

with open(MODEL_PATH, encoding="utf-8") as f:

    model = json.load(f)

assert len(model["merges"]) == 50000

for expected_id, rule in enumerate(
    model["merges"], start=256
):

    p0, p1, idx = rule

    assert idx == expected_id

    assert 0 <= p0 < idx

    assert 0 <= p1 < idx

    assert merges[(p0, p1)] == idx

    assert vocab[idx] == vocab[p0] + vocab[p1]

print("[PASS] All 50,000 merge rules")


# ==========================================
# 5. Test known encoding
# ==========================================

ids = encode(
    "Hello world!",
    merges,
    special_tokens,
    compiled_pattern
)

assert ids == [33011, 906, 33]

assert decode(ids, vocab) == "Hello world!"

print("[PASS] Known encoding result")


# ==========================================
# 6. Test different types of text
# ==========================================

test_cases = [

    # English
    "Hello world!",
    "Artificial intelligence is amazing.",

    # Nepali
    "नमस्ते नेपाल",
    "म कृत्रिम बुद्धिमत्ता सिक्दै छु।",

    # Hindi
    "नमस्ते दुनिया",

    # Chinese
    "你好世界",

    # Korean
    "안녕하세요",

    # Japanese
    "こんにちは世界",

    # Emojis
    "😀🚀🔥🤖",

    # Numbers
    "1234567890",
    "3.14159265359",

    # Programming
    "def hello():\n    return 42",

    # Unknown words
    "xyzqwertyabcdef",

    # Spaces and tabs
    "   Hello    world   ",
    "Hello\tworld\n",

    # Empty text
    "",

    # Mixed languages
    "Hello नेपाल 世界 🚀",

    # Special characters
    "!@#$%^&*()_+-=[]{}",

    # Unicode combining characters
    "e\u0301",

    # Null character
    "Hello\x00World"
]


for text in test_cases:

    ids = encode(
        text,
        merges,
        special_tokens,
        compiled_pattern
    )

    decoded = decode(
        ids,
        vocab,
        errors="strict"
    )

    assert decoded == text, f"Failed: {text!r}"

    assert all(idx in vocab for idx in ids)

    assert b"".join(
        vocab[idx] for idx in ids
    ) == text.encode("utf-8")

    print(f"[PASS] {text!r}")


# ==========================================
# 7. Test special tokens
# ==========================================

assert special_tokens[EOT] == 50256

assert vocab[50256] == EOT.encode("utf-8")

ids = encode(
    EOT,
    merges,
    special_tokens,
    compiled_pattern,
    allowed_special=True
)

assert ids == [50256]

assert decode(ids, vocab) == EOT

assert 50256 not in encode_ordinary(
    EOT,
    merges,
    compiled_pattern
)

try:

    encode(
        EOT,
        merges,
        special_tokens,
        compiled_pattern
    )

except ValueError:

    pass

else:

    raise AssertionError(
        "Special token should be rejected by default"
    )

print("[PASS] Special token handling")


# ==========================================
# 8. Test core BPE operations
# ==========================================

assert get_stats([97, 98, 97, 98]) == {
    (97, 98): 2,
    (98, 97): 1
}

assert merge(
    [97, 98, 97, 98],
    (97, 98),
    256
) == [256, 256]

# Overlapping pair test

assert merge(
    [97, 97, 97],
    (97, 97),
    256
) == [256, 97]

print("[PASS] Core BPE operations")


# ==========================================
# 9. Test training algorithm
# ==========================================

documents = [
    "abab",
    "abab",
    "abac"
]

learned_merges = train(
    documents,
    vocab_size=259,
    verbose=False
)

expected_merges = {
    (97, 98): 256,
    (256, 256): 257
}

assert learned_merges == expected_merges

print("[PASS] Training algorithm")


# ==========================================
# 10. Randomized Unicode testing
# ==========================================

rng = random.Random(42)

characters = (
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "नमस्तेनेपाल"
    "你好世界"
    "안녕하세요"
    "😀🚀🔥🤖"
    "!@#$%^&*()"
    " \n\t"
)

for i in range(1000):

    text = "".join(
        rng.choice(characters)
        for _ in range(rng.randint(0, 500))
    )

    ids = encode(
        text,
        merges,
        special_tokens,
        compiled_pattern
    )

    decoded = decode(
        ids,
        vocab,
        errors="strict"
    )

    assert text == decoded, f"Random test {i} failed"

print("[PASS] 1,000 randomized round-trip tests")


# ==========================================
# Final result
# ==========================================

print("\n" + "=" * 50)

print("ALL TOKENIZER TESTS PASSED")

print("Vocabulary size:", len(vocab))

print("Learned merges:", len(merges))

print("Special tokens:", special_tokens)

print("=" * 50)