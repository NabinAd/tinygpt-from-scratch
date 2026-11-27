# TinyGPT — Building an LLM from Scratch

## Project overview

I built this GPT from scratch to understand Transformer architecture, attention
mechanisms, backpropagation and language model training. As a Wirtschaftsinformatik
student pursuing an AI/software internship in Germany, I implemented a decoder-only
Transformer using fundamental PyTorch components. This educational proof of concept
trains randomly initialized weights and reuses GPT-2 tokenization through `tiktoken`.

## Project highlights

1.62M parameters; explicit causal multi-head attention; learned embeddings;
pre-LayerNorm residual blocks; GELU networks; cross-entropy/backpropagation; AdamW;
training/validation; temperature-based generation; weight persistence; CPU, Apple
MPS and NVIDIA CUDA device selection.

## Architecture

```mermaid
flowchart TD
    A[Input Text] --> B[GPT-2 Tokenizer] --> C[Token IDs]
    C --> D[Token + Positional Embeddings]
    D --> E[Transformer Block × 4]
    E --> F[Final LayerNorm] --> G[Language Model Head]
    G --> H[Vocabulary Logits]
    H --> I[Training: Cross-Entropy → Backpropagation → AdamW]
    H --> J[Inference: Temperature → Softmax → Token Sampling]
    subgraph BLOCK[Inside each block]
        K[LayerNorm] --> L[Causal Multi-Head Self-Attention]
        L --> M[Residual Connection] --> N[LayerNorm]
        N --> O[Feed-Forward Network + GELU] --> P[Residual Connection]
    end
    E -. contains .-> K
```

Embeddings encode identity/position; attention mixes context; residuals preserve
information; LayerNorm stabilizes features; FFNs transform them. The head maps
`(4,8,16)` features to `(4,8,50257)` logits. See [mathematics](docs/architecture.md).

## Model configuration and engineering decisions

These educational settings are not claimed to be optimal.

| Hyperparameter | Value | Reason |
|---|---:|---|
| Vocabulary size | 50,257 | Existing GPT-2 tokenizer |
| Batch size | 4 | Low activation memory; debuggable batches |
| Context length | 8 | Inspectable, inexpensive attention |
| Embedding dimension | 16 | Lightweight representations |
| Attention heads | 2 | Independent contextual transformations |
| Head dimension | 8 | Equal width partition |
| Transformer blocks | 4 | Sequential representation refinement |
| Feed-forward dimension | 64 | Fourfold nonlinear expansion |
| Dropout | 0.1 | Regularization; disabled during evaluation |
| Learning rate | 0.001 | Simple starting update scale |
| Weight decay | 0.01 | Decoupled parameter shrinkage |
| Optimizer | AdamW | Adaptive updates |
| Training iterations | 1,000 | Verify pipeline before scaling |
| Evaluation interval | 100 | Periodic progress checks |
| Evaluation batches | 20 | Average noisy estimates |
| Training/validation split | 90%/10% | Contiguous token holdout |
| Trainable parameters | 1,621,248 | Audited architecture |
| Seed | 42 | Controlled comparisons |

Small dimensions simplify arithmetic; eight-token context severely limits long-range
understanding. GELU provides smooth GPT-style nonlinearity. AdamW uses gradient
moments and decoupled decay.

## Dataset and data preparation

[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) provides synthetic
short stories for studying small language models. Using 1,000 stories enables fast,
low-resource debugging on an M1 Pro/16 GB. The original preparation script streams
the first 1,000 training stories and saves them in `data/sample.txt`.

Random windows produce `4 × 8 × 1,000 = 32,000` next-token training predictions,
not unique tokens or a guaranteed dataset pass. Scaling needs efficient
tokenization/storage, longer contexts and larger batches. Data is excluded from
Git. TinyStories is provided by Ronen Eldan and Yuanzhi Li under
[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Redistributed data must retain
attribution and the same license, with notices for modifications.

## Parameter distribution and limitations

| Component | Parameters |
|---|---:|
| Token embeddings | 804,112 |
| Positional embeddings | 128 |
| Four Transformer blocks | 12,864 |
| Final LayerNorm | 32 |
| Language model head | 804,112 |
| **Total** | **1,621,248** |

Vocabulary matrices consume **99.2%** of parameters; total size overstates contextual
capacity. Smaller vocabularies, wider blocks and weight tying are planned allocation experiments.

## Getting started

Python 3.13, from the repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Both platforms:

```bash
python -m pip install -r requirements.txt
python prepare_data.py
python train.py
python generate.py
```

Training saves `checkpoints/tinystories_gpt.pth`; generation loads it.
Edit the original settings in `config.py` to change the prompt, temperature or
training configuration. Device selection automatically prefers MPS, then CUDA,
then CPU. Run commands from the repository directory; preparation and first
tokenization need internet. Training overwrites the selected weight file;
optimizer resume is unsupported.

The five original model classes remain together in `model.py`. `train.py` and
`generate.py` contain the original training and loading/generation branches,
respectively. The code keeps the original names, operations and hyperparameters;
only comments and the imports/paths needed for modular organization were adjusted.

## Training results and demonstration

An earlier measured M1 Pro CPU run with the same model and training defaults
produced training loss **11.0047 → 5.9689** and validation loss
**11.0022 → 5.7407**. Its **11.25 s** timing included evaluations and excluded
setup/saving. This single run is not a hardware benchmark. Generated text lacked
coherence; an eight-token context and limited training severely restrict quality.
CUDA execution remains untested.

## What I learned

I practiced Transformer architecture, tensor algebra, tokenization/embeddings,
scaled attention, causal masking, multi-head projections, optimization,
automatic differentiation/backpropagation, validation, autoregressive modeling,
GPU execution, serialization and reproducible Python development.

## Future roadmap

- **V1, completed:** decoder-only Transformer, training/validation, generation,
  weight save/load.
- **V2, planned:** custom BPE (1,000–4,000 tokens), wider/longer-context models,
  parameter efficiency/weight tying, larger subsets, training optimization,
  perplexity/quality evaluation, Top-K/Top-P sampling.
- **V3, planned:** 50–80M parameters, RTX 3060 Ti experiments, mixed precision,
  gradient accumulation, learning-rate scheduling, efficient attention,
  memory-mapped data, resumable checkpoints, systematic hyperparameter experiments.
- **V4, planned:** pretrained-model adaptation, supervised fine-tuning,
  LoRA/parameter-efficient fine-tuning, transfer-learning comparisons,
  domain specialization.
- **Long-term:** Nepali data collection/cleaning, Unicode normalization,
  language-specific tokenization, pretraining/fine-tuning and evaluation.

## References and acknowledgments

AI-assisted learning followed established research and educational patterns,
including Karpathy's work. No architectural/algorithmic invention is claimed.

1. Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
2. Eldan & Li (2023), [TinyStories](https://arxiv.org/abs/2305.07759).
3. [Official TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories).
4. Karpathy, [Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY).
5. Karpathy, [ng-video-lecture](https://github.com/karpathy/ng-video-lecture).
6. Loshchilov & Hutter (2019), [Decoupled Weight Decay](https://arxiv.org/abs/1711.05101).
7. [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html).
8. [OpenAI tiktoken](https://github.com/openai/tiktoken).
9. [Hugging Face Datasets](https://huggingface.co/docs/datasets/).

No project-wide source license has been selected; see [LICENSE](LICENSE).
Dependencies retain their upstream licenses:
[PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE),
[tiktoken](https://github.com/openai/tiktoken/blob/main/LICENSE), and
[Datasets](https://github.com/huggingface/datasets/blob/main/LICENSE).
