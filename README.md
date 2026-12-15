# GPTBPE — Byte Pair Encoding Tokenizer from Scratch

[![PyPI](https://img.shields.io/pypi/v/gptbpe)](https://pypi.org/project/gptbpe/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active%20Development-orange)](https://github.com/AnandaRimal/GPTBPE)

GPTBPE is an open-source, GPT-2-inspired byte-level Byte Pair Encoding (BPE) tokenizer library built from scratch.

The project aims to explore the internal algorithms, mathematical foundations, data structures, and performance optimization techniques behind tokenization in modern Large Language Models (LLMs).

The initial Python implementation is available on PyPI, with future development planned for Rust, C++, and CUDA.

## Installation

Install GPTBPE directly from PyPI:

```bash
pip install gptbpe
```

PyPI: https://pypi.org/project/gptbpe/

## Quick Start

```python
import gptbpe

tokenizer = gptbpe.get_encoding("gptbpe_50257")

text = "Hello world!"

tokens = tokenizer.encode(text)
print(tokens)

decoded = tokenizer.decode(tokens)
print(decoded)
```

Output:

```text
[33011, 906, 33]
Hello world!
```

## Features

- Byte-level BPE implementation from scratch
- GPT-2-style regex pre-tokenization
- UTF-8 byte-level vocabulary
- 256 initial byte tokens
- 50,000 learned BPE merge rules
- 50,257-token vocabulary
- Optimized BPE training algorithm
- Multilingual text tokenization
- Unicode and emoji support
- Special-token handling
- Vocabulary inspection
- Merge-rule inspection
- Tokenizer serialization and loading
- Simple Python API
- Pretrained tokenizer distributed with the package

## Tokenizer Architecture

```text
Input Text
    |
    v
Regex Pre-tokenization
    |
    v
UTF-8 Byte Encoding
    |
    v
Initial Byte Token IDs
    |
    v
Ranked BPE Merge Operations
    |
    v
Final Token IDs
```

Decoding reconstructs the original byte sequences from the token IDs and converts them back into UTF-8 text.

## Tokenizer Specifications

| Property | Value |
|---|---|
| Algorithm | Byte Pair Encoding |
| Current implementation | Python |
| Encoding | UTF-8 |
| Initial vocabulary | 256 bytes |
| Learned BPE merges | 50,000 |
| Special tokens | 1 |
| Total vocabulary | 50,257 |
| Training dataset | FineWeb-Edu |
| Training data size | 299.95 MiB |
| Reported local training time | 127.06 seconds |
| Model format | JSON |
| Current release | v0.1.0 |

The reported training time is from a local training run and does not represent a comparative performance benchmark.

## Vocabulary Construction

The vocabulary begins with all 256 possible byte values.

```python
vocab = {
    idx: bytes([idx])
    for idx in range(256)
}
```

Each BPE merge introduces a new token representing the concatenation of two existing tokens.

The final vocabulary consists of:

```text
256 initial byte tokens
+ 50,000 learned BPE tokens
+ 1 special token
--------------------------
50,257 total tokens
```

Unlike the original GPT-2 tokenizer, GPTBPE uses identical byte values and token IDs for its first 256 tokens.

## Public API

### Load the tokenizer

```python
import gptbpe

tokenizer = gptbpe.get_encoding()
```

### Encode text

```python
tokenizer.encode("Hello world!")
```

```text
[33011, 906, 33]
```

### Decode token IDs

```python
tokenizer.decode([33011, 906, 33])
```

```text
Hello world!
```

### Inspect vocabulary size

```python
tokenizer.vocab_size
```

```text
50257
```

### Access the complete vocabulary

```python
tokenizer.vocab
```

### Inspect individual tokens

```python
tokenizer.decode_single_token_bytes(33011)
```

```text
b'Hello'
```

### Access learned merge rules

```python
tokenizer.get_merges()
```

### Access special tokens

```python
tokenizer.special_tokens
```

```text
{'<|endoftext|>': 50256}
```

### Save the tokenizer

```python
tokenizer.save("my_tokenizer.json")
```

### Load a saved tokenizer

```python
from gptbpe import Tokenizer

tokenizer = Tokenizer("my_tokenizer.json")
```

## Multilingual Support

GPTBPE operates on UTF-8 bytes, allowing arbitrary valid Unicode text to be encoded and decoded.

```python
texts = [
    "Hello world!",
    "नमस्ते नेपाल",
    "こんにちは",
    "안녕하세요",
    "你好世界",
    "Artificial Intelligence 🚀"
]

for text in texts:
    tokens = tokenizer.encode(text)
    assert tokenizer.decode(tokens) == text
```

## Training Algorithm

The Python implementation uses several optimization techniques to improve BPE training efficiency:

- Regex-based pre-tokenization
- Weighted frequencies of unique text chunks
- Adjacent byte-pair frequency counting
- Incremental pair-frequency updates
- Inverted indexing
- Priority queues
- Heap-based pair selection
- Deterministic merge selection

Instead of recomputing every pair frequency across the entire training corpus after every merge, the trainer updates affected chunks and pair statistics.

## Training from Scratch

Clone the repository:

```bash
git clone https://github.com/AnandaRimal/GPTBPE.git
cd GPTBPE
cd "Bpe Python"
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Download approximately 300 MiB of FineWeb-Edu training data:

```bash
python download.py --mib 300
```

Train the tokenizer:

```bash
python main.py --vocab-size 50257
```

The trained tokenizer model is saved as:

```text
gptbpe/models/gptbpe_50257.json
```

The training dataset is not included in the GitHub repository or PyPI distribution.

## Correctness Testing

Run the tokenizer tests:

```bash
python test_tokenizer.py
```

The initial implementation has been tested for:

- Initial byte vocabulary integrity
- Learned merge-rule validation
- Token ID correctness
- Encoding and decoding
- Multilingual text
- Unicode and emoji support
- Special-token handling
- Empty strings
- Whitespace handling
- Known BPE training examples
- 1,000 randomized round-trip tests

The distributable Python wheel was also installed and tested in a separate virtual environment before publication.

## Repository Structure

```text
GPTBPE/
├── Bpe Python/
│   ├── gptbpe/
│   │   ├── models/
│   │   │   └── gptbpe_50257.json
│   │   ├── __init__.py
│   │   ├── core.py
│   │   ├── tokenizer.py
│   │   └── trainer.py
│   ├── download.py
│   ├── main.py
│   ├── test_tokenizer.py
│   ├── requirements.txt
│   ├── pyproject.toml
│   └── README.md
├── Notebook/
├── LICENSE
├── .gitignore
└── README.md
```

The Notebook directory contains educational implementations and experiments exploring the fundamentals of BPE tokenization.

## Development Roadmap

### Phase 1 — Python

- [x] Byte-level BPE implementation
- [x] Regex pre-tokenization
- [x] Optimized training algorithm
- [x] Train a 50,257-token vocabulary
- [x] Tokenizer serialization
- [x] Correctness testing
- [x] Python package development
- [x] PyPI publication

### Phase 2 — Rust

- [ ] Native Rust implementation
- [ ] Efficient byte processing
- [ ] Optimized encoding and decoding
- [ ] Parallel tokenization
- [ ] Python bindings
- [ ] Shared tokenizer model compatibility

### Phase 3 — C++

- [ ] Native C++ implementation
- [ ] Memory-efficient data structures
- [ ] SIMD optimization experiments
- [ ] Multithreaded tokenization
- [ ] Python bindings

### Phase 4 — CUDA and GPU Research

- [ ] Investigate GPU-based tokenization
- [ ] Batch tokenization experiments
- [ ] CUDA kernel development
- [ ] CPU versus GPU performance analysis
- [ ] Evaluate memory-transfer overhead

### Phase 5 — Comparative Benchmarking

- [ ] Encoding throughput
- [ ] Decoding throughput
- [ ] Training performance
- [ ] Memory consumption
- [ ] Compression efficiency
- [ ] Multilingual tokenization quality
- [ ] Comparison against OpenAI tiktoken
- [ ] Comparison against Hugging Face Tokenizers
- [ ] Comparison across Python, Rust, C++, and CUDA implementations

## Planned Architecture

```text
                  GPTBPE
                     |
             Unified Python API
                     |
       +------+------+------+------+
       |             |             |
     Python         Rust          C++
   Reference       Backend       Backend
       |             |             |
       +-------------+-------------+
                     |
           Shared Tokenizer Model

      CUDA acceleration experiments
               (Planned)
```

All future backends aim to preserve vocabulary compatibility and consistent token IDs for the same GPTBPE model.

## Compatibility

GPTBPE is inspired by the original GPT-2 tokenizer but uses an independently trained vocabulary.

Although GPTBPE and GPT-2 have the same vocabulary size of 50,257, their token mappings and learned merge rules are different.

GPTBPE is therefore not a drop-in tokenizer replacement for pretrained GPT-2 model weights.

## Performance

GPTBPE is currently in its initial development stage.

Comparative benchmarks will be published after the implementation and evaluation of additional backends. No performance superiority over existing tokenizer libraries is currently claimed.

## Contributing

Contributions, bug reports, optimization suggestions, and technical discussions are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Add or update relevant tests.
5. Submit a pull request.

## Acknowledgments

This project draws inspiration from:

- [Andrej Karpathy — minbpe](https://github.com/karpathy/minbpe)
- [OpenAI — tiktoken](https://github.com/openai/tiktoken)
- [OpenAI — GPT-2](https://github.com/openai/gpt-2)
- [Hugging Face — Tokenizers](https://github.com/huggingface/tokenizers)
- [Hugging Face — FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)

FineWeb-Edu is distributed under the Open Data Commons Attribution License (ODC-By 1.0).

Third-party code retains its applicable copyright and license notices.

## Author

**Ananda Rimal**

- GitHub: https://github.com/AnandaRimal
- PyPI: https://pypi.org/project/gptbpe/

## License

The original software in this project is released under the MIT License.

See the LICENSE file for details.