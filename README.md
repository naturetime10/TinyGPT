# TinyGPT

A small GPT-style language model built from scratch in Python.

## Requirements

- Python 3.13+
- [uv](https://docs.astral.sh/uv/)

## Usage

```sh
uv sync                                          # install dependencies
uv run python examples/01_simple_tokenizer.py     # run the simple tokenizer demo
uv run python examples/02_bpe_tokenizer.py        # run the GPT-2 BPE demo
uv run pytest                                    # run tests
```

The simple tokenizer demo downloads *The Verdict* into `data/`, builds a vocabulary from it, and
encodes/decodes sample text with `SimpleTokenizerV1`.

## License

[MIT](LICENSE)
