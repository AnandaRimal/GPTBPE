import regex as re

from .core import (
    load,
    save,
    build_vocab,
    encode,
    encode_ordinary,
    decode
)


class Tokenizer:

    def __init__(self, model_path):

        self.pattern, self.merges, self.special_tokens = load(
            model_path
        )

        self.compiled_pattern = re.compile(self.pattern)

        self.vocab = build_vocab(
            self.merges,
            self.special_tokens
        )

    @property
    def vocab_size(self):

        return len(self.vocab)

    @property
    def eot_token(self):

        return self.special_tokens["<|endoftext|>"]

    def encode(self, text, allowed_special=False):

        return encode(
            text,
            self.merges,
            self.special_tokens,
            self.compiled_pattern,
            allowed_special
        )

    def encode_ordinary(self, text):

        return encode_ordinary(
            text,
            self.merges,
            self.compiled_pattern
        )

    def decode(self, ids, errors="replace"):

        return decode(ids, self.vocab, errors)

    def get_vocab(self):

        return self.vocab.copy()

    def get_merges(self):

        return self.merges.copy()

    def decode_single_token_bytes(self, token_id):

        return self.vocab[token_id]

    def save(self, path):

        save(
            path,
            self.pattern,
            self.merges,
            self.special_tokens
        )