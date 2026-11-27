import torch
import tiktoken

from model import Transformer
from config import (
    embedding_dim,
    num_heads,
    num_layers,
    block_size,
    dropout,
    model_path,
    device,
    prompt,
    max_new_tokens,
    temperature,
)


def main():
    tokenizer = tiktoken.get_encoding("gpt2")
    vocab_size = tokenizer.n_vocab

    model = Transformer(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        block_size=block_size,
        dropout=dropout
    ).to(device)

    print("Device:", device)
    print("Vocabulary size:", vocab_size)
    print(f"Total model parameters: {sum(p.numel() for p in model.parameters()):,}")

    if not model_path.is_file():
        raise FileNotFoundError(
            f"{model_path} not found. Run python train.py first."
        )

    saved_weights = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(saved_weights)
    print("Trained model successfully loaded from:", model_path)

    model.eval()

    context = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device
    )

    if context.shape[1] == 0:
        raise ValueError("Prompt must contain at least one token.")

    generated = model.generate(
        context,
        max_new_tokens=max_new_tokens,
        temperature=temperature
    )

    generated_text = tokenizer.decode(generated[0].tolist())

    print("\nPrompt:", prompt)
    print("Temperature:", temperature)
    print("New tokens:", generated.shape[1] - context.shape[1])
    print("\nGenerated story:")
    print(generated_text)


if __name__ == "__main__":
    main()
