import torch
from torch import nn
from torch.nn import functional as F


class Head(nn.Module):

    def __init__(self, embedding_dim, head_size, block_size, dropout):
        super().__init__()

        self.query = nn.Linear(embedding_dim, head_size, bias=False)
        self.key = nn.Linear(embedding_dim, head_size, bias=False)
        self.value = nn.Linear(embedding_dim, head_size, bias=False)

        self.head_size = head_size

        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_size ** 0.5)

        scores = scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        return weights @ v


class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, block_size, dropout):
        super().__init__()

        assert embedding_dim % num_heads == 0

        head_size = embedding_dim // num_heads

        self.heads = nn.ModuleList(
            [Head(embedding_dim, head_size, block_size, dropout)
             for _ in range(num_heads)]
        )

        self.projection = nn.Linear(
            embedding_dim, embedding_dim, bias=False
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        outputs = [head(x) for head in self.heads]
        combined = torch.cat(outputs, dim=-1)
        output = self.projection(combined)

        return self.dropout(output)


class FeedForward(nn.Module):

    def __init__(self, embedding_dim, dropout):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):

    def __init__(self, embedding_dim, num_heads, block_size, dropout):
        super().__init__()

        self.attention = MultiHeadAttention(
            embedding_dim, num_heads, block_size, dropout
        )

        self.ffn = FeedForward(embedding_dim, dropout)

        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))

        return x


class Transformer(nn.Module):

    def __init__(self, vocab_size, embedding_dim, num_heads,
                 num_layers, block_size, dropout):
        super().__init__()

        self.block_size = block_size

        self.token_embedding_table = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding_table = nn.Embedding(
            block_size, embedding_dim
        )

        self.blocks = nn.Sequential(
            *[Block(embedding_dim, num_heads, block_size, dropout)
              for _ in range(num_layers)]
        )

        self.ln_f = nn.LayerNorm(embedding_dim)

        self.lm_head = nn.Linear(
            embedding_dim, vocab_size, bias=False
        )

    def forward(self, idx, targets=None):
        B, T = idx.shape

        token_embeddings = self.token_embedding_table(idx)
        positions = torch.arange(T, device=idx.device)
        position_embeddings = self.position_embedding_table(positions)

        x = token_embeddings + position_embeddings
        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, V = logits.shape

            flat_logits = logits.reshape(B * T, V)
            flat_targets = targets.reshape(B * T)

            loss = F.cross_entropy(flat_logits, flat_targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero.")

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            logits = logits / temperature

            probabilities = torch.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

            idx = torch.cat([idx, next_token], dim=1)

        return idx
