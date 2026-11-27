from pathlib import Path
import torch

batch_size = 4
block_size = 8
embedding_dim = 16
num_heads = 2
num_layers = 4
dropout = 0.1

learning_rate = 1e-3
max_iters = 1000
eval_interval = 100
eval_iters = 20
weight_decay = 0.01

prompt = "Once upon a time"
max_new_tokens = 100
temperature = 0.8

model_path = Path("checkpoints/tinystories_gpt.pth")

torch.manual_seed(42)

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
