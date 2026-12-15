from importlib.resources import files, as_file

from .tokenizer import Tokenizer


__version__ = "0.1.0"


def get_encoding(name="gptbpe_50257"):

    if name != "gptbpe_50257":

        raise ValueError(f"Unknown tokenizer: {name}")

    model = files("gptbpe").joinpath(
        "models",
        f"{name}.json"
    )

    with as_file(model) as path:

        return Tokenizer(path)