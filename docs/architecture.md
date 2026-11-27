# Architecture and engineering decisions

TinyGPT preserves the decoder-only, pre-LayerNorm Transformer in the original
educational `GPT.py`. It uses fundamental PyTorch layers and explicit attention
operations, with PyTorch Autograd for differentiation. No pretrained model weights
are loaded. GPT-2's existing tokenizer is reused through `tiktoken`.

## Complete data flow

```mermaid
flowchart TD
    A[Input text] --> B[GPT-2 tokenizer]
    B --> C[Token IDs: B × T]
    C --> D[Learned token embeddings + positional embeddings]
    D --> E[Representations: B × T × 16]
    subgraph STACK[Transformer block repeated four times]
        E --> F[LayerNorm over 16 features]
        F --> G[Causal multi-head attention: 2 heads]
        G --> H[Residual addition]
        E --> H
        H --> I[LayerNorm over 16 features]
        I --> J[Linear 16 → 64 → GELU → Linear 64 → 16 → Dropout]
        J --> K[Residual addition]
        H --> K
    end
    K --> L[Final LayerNorm]
    L --> M[Bias-free language model head: 16 → 50257]
    M --> N[Vocabulary logits: B × T × 50257]
    N --> O[Training: cross-entropy → backward → AdamW]
    N --> P[Inference: last logits / temperature → softmax → sample]
    P --> Q[Append next ID and repeat with last 8 IDs]
```

The stack repeats the entire residual block sequentially; each block has its own
weights. Attention heads run independently on the same normalized input and are
then concatenated. This is a decoder without encoder or cross-attention layers.
The 2017 Transformer paper provides the attention foundation, but its original
encoder-decoder and normalization layout differ from this decoder-only pre-LN model.

## Tensor shapes

Let `B` be batch size, `T` the current sequence length, `C` the embedding width,
`H` the head count, `d = C/H` the head width, and `V` vocabulary size.
Defaults are `B=4`, `T≤8`, `C=16`, `H=2`, `d=8`, `V=50,257`.

| Operation | Shape at the default training size |
|---|---|
| Input and shifted target IDs | `(4, 8)` each |
| Token embedding lookup | `(4, 8, 16)` |
| Position IDs and lookup | `(8,)` → `(8, 16)` |
| Broadcast addition | `(4, 8, 16)` |
| Q, K, V per head | `(4, 8, 8)` each |
| Attention scores and weights per head | `(4, 8, 8)` |
| Weighted values per head | `(4, 8, 8)` |
| Concatenation and output projection | `(4, 8, 16)` |
| FFN expansion and GELU | `(4, 8, 64)` |
| FFN reduction and each block output | `(4, 8, 16)` |
| Final normalization | `(4, 8, 16)` |
| Language model logits | `(4, 8, 50257)` |
| Flattened logits and targets for loss | `(32, 50257)` and `(32,)` |
| Mean cross-entropy | scalar |

The score matrix and value tensor happen to have the same shape because `T=d=8`;
they represent different axes. In general, scores are `(B,T,T)` and values are
`(B,T,d)`. Token IDs index rows in the vocabulary, rather than positions in the corpus.

## Embeddings and attention

For IDs `i[b,t]`, the initial representation is

$$X_{b,t,:}=E_{i[b,t],:}+P_{t,:}.$$

`E` has shape `(V,C)` and `P` has shape `(8,C)`. Position vectors broadcast across
the batch. Both tables are learned from random initialization; tokenizer vocabulary
and merge rules are fixed. Learned positions restart at zero in every cropped window.

For each `Head`, PyTorch stores bias-free projection weights of shape `(d,C)`:

$$Q=XW_Q^\top,\qquad K=XW_K^\top,\qquad V_h=XW_V^\top.$$

Queries and keys determine routing similarities; values supply the representations
being combined. Heads are not assigned fixed grammatical roles. With head width
eight, each projection has `8×16=128` trainable values.

Scaled dot-product attention is

$$S=\frac{QK^\top}{\sqrt{d}},\qquad
  A=\operatorname{softmax}(S+M),\qquad O=\operatorname{Dropout}(A)V_h.$$

Under independent, zero-mean, unit-variance Q/K coordinates, unscaled dot products
have variance proportional to `d`; dividing by its square root moderates softmax
saturation. Actual learned features need not satisfy those simplifying assumptions.
Softmax normalizes over the key/time axis.

The additive causal mask has `M[i,j]=0` for `j≤i` and negative infinity otherwise.
The implementation stores a lower-triangular **ones/zeros buffer**, slices it to
`(T,T)`, and uses `masked_fill` to assign negative infinity to forbidden scores.
The buffer is not trained, moves with the model, and is included in `state_dict`.
It prevents future-token leakage during parallel next-token training.

`MultiHeadAttention` concatenates two independent head outputs along the feature
axis and applies a bias-free `16→16` projection followed by dropout. Attention-weight
dropout can make individual training rows stop summing to one; evaluation disables it.

## Residual blocks, LayerNorm and feed-forward networks

Each `Block` applies

$$X'=X+\operatorname{MHA}(\operatorname{LN}_1(X)),\qquad
  X''=X'+\operatorname{FFN}(\operatorname{LN}_2(X')).$$

Residual additions retain a direct information and gradient path without changing
shape. Pre-LayerNorm normalizes each token before each learned transformation.
For one token vector, LayerNorm computes

$$\operatorname{LN}(x)_j=\gamma_j
  \frac{x_j-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_j.$$

Mean and biased variance are computed over the last 16 features, not over the batch
or time axis. Learned scale and bias contribute 32 parameters per LayerNorm.
The final LayerNorm follows all four blocks.

The position-wise FFN is

$$\operatorname{FFN}(x)=\operatorname{Dropout}
  \left(\operatorname{GELU}(xW_1^\top+b_1)W_2^\top+b_2\right).$$

It expands 16 features to 64 and projects back to 16. The fourfold expansion
provides space for nonlinear feature transformations. GELU, `xΦ(x)`, smoothly
weights inputs using the standard normal CDF and is established in GPT-style
architectures. The FFN shares weights across positions and does not directly mix them.

## Objective, backpropagation and AdamW

`get_batch` samples random starting positions with replacement from a flattened
CPU token tensor. Each input window has eight IDs; targets use the same slice
shifted forward by one token. A contiguous 90%/10% token split is made **before**
sampling. Windows never cross that split, but stories can cross it: this is not
a story-disjoint benchmark or the dataset's official validation split.

The language model head maps features to raw vocabulary logits. Given target ID
`y[b,t]`, training minimizes

$$\mathcal L=-\frac{1}{BT}\sum_{b,t}\log
  \operatorname{softmax}(z_{b,t,:})_{y[b,t]}.$$

`F.cross_entropy` receives raw logits reshaped to `(BT,V)` and integer targets
reshaped to `(BT,)`. It combines log-softmax and negative log-likelihood stably;
there is no additional softmax before this loss. All 32 positions contribute.
Uniform probabilities would give `ln(50,257)≈10.825`; this is a mathematical
baseline, not a claim about measured initial loss.

Every step clears gradients with `zero_grad(set_to_none=True)`, runs the forward
pass, differentiates with `loss.backward()`, and updates with `optimizer.step()`.
Autograd applies the chain rule to learned parameters; the causal masks receive
no gradients. `backward()` calculates gradients and does not itself change weights.

AdamW tracks first and second gradient moments with bias correction. In simplified
elementwise notation:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
  v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$

$$\hat m_t=m_t/(1-\beta_1^t),\quad
  \hat v_t=v_t/(1-\beta_2^t),$$

$$w_t=(1-\eta\lambda)w_{t-1}
  -\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

Here `η=0.001` and `λ=0.01`; PyTorch's defaults supply the moment coefficients
and epsilon. Decay is separate from the adaptive gradient moments. As in the
original, decay applies to every parameter, including normalization parameters
and biases. Separate no-decay groups are a possible later experiment.

Evaluation uses `model.eval()` to disable dropout and `torch.no_grad()` to disable
gradient recording, averages 20 random batches per split, and restores the previous
model mode. These two mechanisms serve different purposes. Evaluation occurs at
step zero, every 100 steps, and once more after training; the repeated step-1,000
estimate intentionally uses fresh batches to preserve the original RNG sequence.

## Why these defaults?

These are learning-oriented choices, not tuned or optimal hyperparameters.

| Setting | Engineering reason and tradeoff |
|---|---|
| GPT-2 vocabulary: 50,257 | Reuses a reliable BPE tokenizer; disproportionately large for this narrow network. |
| Batch size: 4 | Limits activation memory and makes batched operations easy to debug. |
| Context length: 8 | Keeps quadratic attention cheap and manually inspectable; severely limits long-range modeling. |
| Embedding width: 16 | Keeps both vocabulary matrices manageable and feature arithmetic transparent. |
| Heads: 2; head width: 8 | Demonstrates independent contextual projections while dividing width evenly. |
| Blocks: 4 | Demonstrates sequential representation refinement in a small stack. |
| FFN width: 64 | Fourfold expansion enables nonlinear transformations before returning to residual width. |
| GELU | Smooth nonlinearity used in GPT-style architectures. |
| Dropout: 0.1 | Moderate regularization of attention weights and projected outputs; inactive during evaluation. |
| AdamW; learning rate: 0.001 | Adaptive updates provide a straightforward starting point, without a scheduler. |
| Weight decay: 0.01 | Decoupled parameter shrinkage supplies regularization. |
| Iterations: 1,000 | Verifies the complete pipeline before expensive training experiments. |
| Evaluation interval: 100; batches: 20 | Samples progress at manageable cost; estimates remain noisy. |
| Train/validation: 90%/10% | Simple held-out token split; not a rigorous story-separated evaluation. |
| Seed: 42 | Enables controlled comparisons within the same software/device environment. |

The first 1,000 stories allow fast local iteration, lower resource requirements,
and inspection of shape and training behavior on an Apple M1 Pro with 16 GB unified
memory. `4×8×1,000=32,000` next-token training predictions are processed, excluding
evaluation. These are not unique token positions or a guaranteed pass over the sample.
The full corpus needs efficient tokenization and storage, useful context lengths,
and appropriately sized batches before scaling is practical.

## Generation and weight persistence

`generate.py` constructs the same architecture, loads a weight-only state dictionary
with `map_location="cpu"` and `weights_only=True`, and copies it into the selected
device's model. Only trusted weight files should be loaded. The architecture and
tokenizer must still match; the file does not store their configuration or optimizer
state and cannot resume training exactly.

For each next token, `Transformer.generate` uses only the last eight IDs, obtains
the last position's logits, and samples from

$$p_i(\tau)=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)},\qquad \tau>0.$$

Lower temperatures concentrate probability; higher ones flatten it. Temperature
does not affect training loss. `torch.multinomial` samples one ID per sequence and
appends it to the full history. Context cropping retains that history for decoding
while restricting direct model context. The model recomputes the context at every
step; there is no KV cache, Top-K/Top-P filter, or end-of-story stopping rule.
The caller selects evaluation mode; `generate` disables gradient recording.

Device selection preserves the original MPS → CUDA → CPU priority. Seeds do
not guarantee identical results across hardware or library versions.

## Parameter calculation and limitations

For vocabulary `V`, width `C`, position capacity `Tmax` and block count `L`,

$$N=2VC+T_{max}C+L(12C^2+9C)+2C.$$

| Component | Calculation | Parameters |
|---|---|---:|
| Token embeddings | `50,257×16` | 804,112 |
| Positional embeddings | `8×16` | 128 |
| Q/K/V across two heads, per block | `2×3×8×16` | 768 |
| Attention output projection, per block | `16×16` | 256 |
| FFN expansion including bias, per block | `16×64+64` | 1,088 |
| FFN reduction including bias, per block | `64×16+16` | 1,040 |
| Two LayerNorms, per block | `2×(16+16)` | 64 |
| Four complete blocks | `4×3,216` | 12,864 |
| Final LayerNorm | `16+16` | 32 |
| Independent, bias-free LM head | `16×50,257` | 804,112 |
| **Total** | | **1,621,248** |

The two vocabulary matrices hold `1,608,224 / 1,621,248 ≈ 99.20%` of all parameters.
Only 12,864 are in the Transformer blocks. Total parameter count therefore overstates
the model's contextual processing capacity. Tying input/output weights could remove
804,112 parameters but would constrain their roles; it is not implemented. A smaller
custom BPE vocabulary and wider blocks could shift capacity toward contextual
computation. These changes require new training and evaluation.

Eight `(8,8)` causal masks add 512 nontrainable FP32 values. Raw FP32 trainable
weights occupy 6,484,992 bytes; gradients and two AdamW moments bring those tensors
to about 25.94 MB before buffers, activations and allocator overhead. Training logits
alone occupy `4×8×50,257×4=6,432,896` bytes. These are analytical storage estimates,
not measured peak memory. Attention scores grow as `O(BHT²)`, while the large
vocabulary projection also costs `O(BTCV)` work.

Small width, short context, a limited random-sampling budget, and a simple token
split restrict output quality and evaluation strength. Stories are concatenated
with blank lines without explicit boundary tokens. The current weights support
inference persistence, not optimizer resume. Future work includes tokenizer design,
longer contexts, weight-tying experiments, corpus storage, mixed precision,
gradient accumulation and systematic quality evaluation. See the README roadmap.

## Source organization

`model.py` contains the original five model classes. `config.py` contains the
original settings, random seed and device selection. `train.py` contains the
original batching, evaluation and training code. `generate.py` loads saved weights
and runs the original generation code. `prepare_data.py` is the original data loader
with its comments removed.

The original variable names, mathematical operations and default hyperparameters
are preserved. The training and inference branches are separate commands; the
weight path points to `checkpoints/tinystories_gpt.pth`. Run scripts from the
repository directory. Configure prompts and sampling settings in `config.py`.

Research and API references are linked in the
[README](../README.md#references-and-acknowledgments).
