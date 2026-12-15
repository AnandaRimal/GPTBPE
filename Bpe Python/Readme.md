# GPTBPE

A GPT-2-inspired byte-level Byte Pair Encoding (BPE) tokenizer built from scratch in Python.

GPTBPE is an open-source tokenizer library designed to explore, implement, and optimize the tokenization algorithms used in modern Large Language Models (LLMs).

## Features

- Byte-level BPE implementation from scratch
- GPT-2-style regex pre-tokenization
- 256 initial byte tokens
- 50,000 learned BPE merge rules
- 50,257-token vocabulary
- Optimized BPE training algorithm
- Unicode, multilingual, and emoji support
- Special-token handling
- Vocabulary and merge-rule inspection
- Tokenizer serialization and loading
- Simple Python API

## Installation

```bash
pip install gptbpe
```

## Quick Start

```python
import gptbpe

tokenizer = gptbpe.get_encoding("gptbpe_50257")

# Encode text
tokens = tokenizer.encode("Hello world!")
print(tokens)

# Decode tokens
text = tokenizer.decode(tokens)
print(text)
```

Output:

```text
[33011, 906, 33]
Hello world!
```

## Vocabulary

```python
# Vocabulary size
tokenizer.vocab_size

# Complete vocabulary
tokenizer.vocab

# Learned merge rules
tokenizer.merges

# Individual token bytes
tokenizer.decode_single_token_bytes(33011)

# Special tokens
tokenizer.special_tokens
```

## Multilingual Support

```python
text = "Hello नेपाल 🚀"

tokens = tokenizer.encode(text)

assert tokenizer.decode(tokens) == text
```

## Tokenizer Specifications

| Property | Value |
|---|---|
| Algorithm | Byte Pair Encoding (BPE) |
| Implementation | Python |
| Initial byte tokens | 256 |
| Learned merges | 50,000 |
| Special tokens | 1 |
| Vocabulary size | 50,257 |
| Training dataset | FineWeb-Edu |
| Training data size | 299.95 MiB |
| Reported local training time | 127.06 seconds |
| Model format | JSON |

The reported training time is from a local training run and is not a comparative performance benchmark.

## Training Algorithm

GPTBPE uses several optimization techniques during BPE training:

- Weighted token-chunk frequencies
- Incremental pair-frequency updates
- Inverted indexing
- Priority queues
- Heap-based pair selection

## Testing

The tokenizer implementation has passed tests covering:

- Vocabulary integrity
- Merge-rule validation
- Encoding and decoding
- Multilingual text
- Unicode and emojis
- Special tokens
- Empty strings and whitespace
- 1,000 randomized round-trip tests

## Compatibility

GPTBPE is inspired by the GPT-2 tokenizer but uses an independently trained vocabulary.

Its token IDs are not directly compatible with the original pretrained GPT-2 model.

## Development Roadmap

| Component | Status |
|---|---|
| Python implementation | Completed |
| Optimized BPE training | Completed |
| Pretrained tokenizer | Completed |
| Python package | Completed |
| Rust implementation | Planned |
| C++ implementation | Planned |
| CUDA acceleration research | Planned |
| Comparative benchmarking | Planned |
| Memory optimization | Planned |

## Source Code

GitHub: https://github.com/AnandaRimal/GPTBPE

## Acknowledgments

This project draws inspiration from:

- [Andrej Karpathy's minbpe](https://github.com/karpathy/minbpe)
- [OpenAI tiktoken](https://github.com/openai/tiktoken)
- [OpenAI GPT-2](https://github.com/openai/gpt-2)
- [Hugging Face FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

FineWeb-Edu is distributed under the ODC-By 1.0 license.

## Author

Ananda Rimal

GitHub: https://github.com/AnandaRimal

## License

This project's original software is released under the MIT License.
Third-party code retains its applicable copyright and license notices.

## Project Status

GPTBPE is currently in early development (v0.1.0).
Future releases will explore high-performance tokenizer implementations
using Rust, C++, parallel processing, and CUDA.