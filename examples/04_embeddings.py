from pathlib import Path

import torch

from tinygpt.data_sampling import create_dataloader_v1
from torch.nn import Embedding


def main():
    torch.manual_seed(1234)

    data_path = Path(__file__).resolve().parents[1] / "data" / "the-verdict.txt"
    raw_text = data_path.read_text(encoding="utf-8")
    max_length = 4
    dataloader = create_dataloader_v1(
        raw_text, batch_size=8, max_length=max_length, stride=max_length, shuffle=False
    )
    data_iter = iter(dataloader)
    inputs, _ = next(data_iter)
    print("Token IDs:\n", inputs)
    print("\nInputs shape:\n", inputs.shape)

    vocab_size = 50257
    output_dim = 256

    token_embedding_layer = Embedding(vocab_size, output_dim)
    token_embeddings = token_embedding_layer(inputs)
    print("\nToken embeddings shape:\n", token_embeddings.shape)

    context_len = max_length
    pos_embedding_layer = Embedding(context_len, output_dim)
    pos_embeddings = pos_embedding_layer(torch.arange(context_len))
    print("\nPositional embeddings shape:\n", pos_embeddings.shape)

    input_embeddings = token_embeddings + pos_embeddings
    print("\nInput embeddings shape:\n", input_embeddings.shape)


if __name__ == "__main__":
    main()
