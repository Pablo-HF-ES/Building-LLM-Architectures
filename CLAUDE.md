# Project Context

This is a **self-learning project**. The goal is for me to understand deep learning architectures
by building them myself, step by step: starting from the most basic ones (perceptron, multi-layer
perceptron) and progressing up to the architectures behind modern open-source LLMs (Llama,
Mistral, Qwen, DeepSeek, etc.).

The output that matters is **my understanding**, not just working code. Every implementation
should make the theory visible: what each component does, why it exists, and how tensors flow
through it.

## How Claude should help

- **Teach, don't just solve.** Explain the *why* behind each design choice (the math, the
  intuition, the historical problem it fixed). Prefer guiding me to an implementation over
  dropping a finished one, unless I ask for the full solution.
- **Readability over cleverness.** Explicit loops or step-by-step tensor ops are fine when they
  make the idea clearer. Optimised versions can come after, side by side with the simple one.
- **Build from scratch first.** Implement components with basic PyTorch ops (`torch.matmul`,
  `nn.Parameter`, etc.) before using high-level modules (`nn.MultiheadAttention`,
  `nn.TransformerEncoder`, Hugging Face). Use the built-in version afterwards to validate the
  from-scratch one.
- **Ask clarifying questions** before making architectural changes or restructuring folders.
- **Cite sources**: reference the original paper (title, authors, year) for each architecture.
- **Write code like an ML engineer or data scientist**: simple, idiomatic, well-named, one
  statement per line. Nothing more complicated than the lesson needs.
- **Check for newer models online** before describing anything as the latest.
- Follow the procedures in [SKILLS.md](SKILLS.md) for recurring tasks.

@SKILLS.md

## Learning Roadmap

Each stage builds on the previous one. Every item has a notebook; tick an item once I have
studied and understood that notebook (not just when the notebook exists).

1. **Foundations**
   - [x] Perceptron (Rosenblatt, 1958) — `01-perceptron`
   - [x] Multi-layer perceptron + backpropagation — `02-multi-layer-perceptron`
   - [ ] Autograd from scratch (micrograd-style) — `03-autograd-from-scratch`
   - [ ] Losses, optimisers (SGD, Momentum, RMSProp, Adam, AdamW), LR schedules, dropout,
         batch norm / layer norm — `04-optimizers-and-regularization`
2. **Classic architectures**
   - [ ] CNNs (LeNet-5, AlexNet) — `05-cnn`
   - [ ] RNNs — `06-rnn`; LSTM, GRU — `07-lstm-gru`
   - [ ] Seq2seq with attention (Bahdanau) — `09-seq2seq-attention`
   - [ ] ResNet and residual connections — `10-resnet`
3. **Language modelling basics**
   - [ ] Embeddings, n-gram models, perplexity (Bengio 2003) — `08-neural-language-model`
   - [ ] Tokenisation (byte-level BPE) — `11-bpe-tokenizer`
4. **The Transformer**
   - [ ] Attention, multi-head, masking, sinusoidal positions, encoder-decoder — `12-transformer`
   - [ ] Decoder-only GPT-2, sampling (temperature, top-k, top-p) — `13-gpt-2`
5. **Modern LLM components**
   - [ ] RMSNorm, RoPE, SwiGLU, GQA, KV cache (Llama) — `16-llama`
   - [ ] Sliding-window attention, rolling KV cache (Mistral) — `17-mistral`
   - [ ] Mixture of Experts (Mixtral) — `18-mixtral-moe`
   - [ ] QKV bias, QK-Norm (Qwen2 / Qwen2.5 / Qwen3) — `19-qwen`
   - [ ] Multi-head latent attention, DeepSeekMoE, MTP (DeepSeek-V3) — `20-deepseek-v3`
6. **Training & adaptation**
   - [ ] Fine-tuning, LoRA / QLoRA — `14-lora`
   - [ ] Pre-training at scale: scaling laws, FineWeb-Edu pipeline, training loop —
         `15-pretraining-at-scale`
   - [ ] Loading real open-source weights into my own implementation and matching outputs —
         `LOAD_PRETRAINED` flags in `13`, `16`, `19`
7. **The 2025–2026 frontier**
   - [ ] Local/global attention, attention sinks (gpt-oss, Gemma 4) — `21-gpt-oss`
   - [ ] Gated linear attention (Qwen3-Next → Qwen3.8) — `22-qwen3-next-hybrid`
   - [ ] DeepSeek Sparse Attention (V3.2, GLM-5.x, Mistral Large 4) — `23-sparse-attention`
   - [ ] Delta attention, Attention Residuals, LatentMoE (Kimi K3) — `24-kimi`
   - [ ] Compressed attention, mHC (DeepSeek-V4) — `25-deepseek-v4`
   - [ ] Gated residuals, squared ReLU (Amazon Ergo) — `26-ergo`

## Repository Structure

- `Building-LLM-Architectures/` - one Jupyter notebook per architecture, numbered in
  historical / learning order (`01-perceptron.ipynb` … `26-ergo.ipynb`), plus
  `README.md` (index of notebooks), `CLAUDE.md` and `SKILLS.md`.
- `Building-LLM-Architectures/data/` - datasets: MNIST (downloaded by torchvision),
  `tinyshakespeare.txt`, `perceptron_toydata.txt`, and the FineWeb-Edu sample + token shard
  created by notebook 15. Notebooks use paths relative to the notebook folder (`data/...`).
- `Building-LLM-Architectures/checkpoints/` - model checkpoints written by notebook 15.
- `.venv/` - local Python virtual environment (do not edit or commit).

Every LLM notebook (13, 16–26) checks its from-scratch code against the Hugging Face
`transformers` reference implementation (tiny random config): whole-model logits in 13, 16–22 and
26, individual layers in 23–25.

Notebooks 01 and 02 are adapted from Sebastian Raschka's
[deeplearning-models](https://github.com/rasbt/deeplearning-models) repository; keep the
attribution when modifying them.

## Environment

- Python 3.12, virtual environment in `.venv/` (Windows).
- Main libraries: PyTorch, torchvision, NumPy, Matplotlib, scikit-learn, `regex`.
- Hugging Face `transformers` (v5, at least 5.25) and `datasets`: used only to validate implementations, load
  real weights (optional flags) and stream large datasets. In v5 MoE experts are stored as fused
  `gate_up_proj` / `down_proj` tensors and RoPE settings live in `config.rope_parameters`.
- Activate: `.venv\Scripts\activate` (PowerShell) or `source .venv/Scripts/activate` (Git Bash).
- Install a package: `.venv\Scripts\python -m pip install <package>`.
- Run on CPU by default; use GPU when available via
  `device = "cuda" if torch.cuda.is_available() else "cpu"`.

## Code Standards

- Type hints on all functions and `forward` methods.
- PEP 8 with 100-character lines.
- Comment tensor shapes on non-trivial operations, e.g. `# (batch, seq_len, d_model)`.
- Fix random seeds (`torch.manual_seed`) so results are reproducible.
- Keep models small enough to train on a laptop CPU in minutes (toy datasets, small configs), but show me also using the big datasets that these companies use to pretrain the models.
