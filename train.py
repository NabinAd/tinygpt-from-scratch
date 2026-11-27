from pathlib import Path
import torch
import tiktoken

from model import Transformer
from config import (
    batch_size,
    learning_rate,
    max_iters,
    eval_interval,
    eval_iters,
    weight_decay,
    embedding_dim,
    num_heads,
    num_layers,
    block_size,
    dropout,
    model_path,
    device,
)


def get_batch(source):
    ix = torch.randint(len(source) - block_size, (batch_size,))

    x = torch.stack([source[i:i + block_size] for i in ix])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in ix])

    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    results = {}
    was_training = model.training
    model.eval()

    for split, source in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            x, y = get_batch(source)
            _, loss = model(x, y)
            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train(was_training)
    return results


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

    text = Path("data/sample.txt").read_text(encoding="utf-8")
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

    n = int(0.9 * len(data))
    train_data = data[:n]
    val_data = data[n:]

    if len(train_data) <= block_size or len(val_data) <= block_size:
        raise ValueError("Both dataset splits must contain more tokens than block_size.")

    print("Total tokens:", len(data))
    print("Training tokens:", len(train_data))
    print("Validation tokens:", len(val_data))
    print("Training steps:", max_iters)
    print("Learning rate:", learning_rate)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    losses = estimate_loss(model, train_data, val_data)
    print(f"Step 0: Train loss = {losses['train']:.4f}, "
          f"Validation loss = {losses['val']:.4f}")

    model.train()

    for step in range(max_iters):
        x, y = get_batch(train_data)

        optimizer.zero_grad(set_to_none=True)
        logits, loss = model(x, y)
        loss.backward()
        optimizer.step()

        if (step + 1) % eval_interval == 0:
            losses = estimate_loss(model, train_data, val_data)
            print(f"Step {step + 1}: Train loss = {losses['train']:.4f}, "
                  f"Validation loss = {losses['val']:.4f}")

    losses = estimate_loss(model, train_data, val_data)
    print("\nTraining completed.")
    print(f"Final training loss: {losses['train']:.4f}")
    print(f"Final validation loss: {losses['val']:.4f}")

    torch.save(model.state_dict(), model_path)
    print("Model saved to:", model_path)


if __name__ == "__main__":
    main()
