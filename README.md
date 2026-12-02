# Building-LLM-Architectures
This repository documents my self-taught journey into the inner workings of Large Language Models. Here, I build different LLM architectures from the ground up to bridge the gap between theoretical concepts and practical implementation, focusing on clean code and deep architectural understanding.

## Notebooks

The notebooks follow the historical evolution of deep learning, from the perceptron to today's open-source LLMs. Each one explains the theory (with the original papers), implements the architecture from scratch in PyTorch, checks it against a reference implementation, and trains a small version on a laptop CPU.

| # | Notebook | Architecture / topic | Key paper(s) |
|---|---|---|---|
| 01 | [01-perceptron](01-perceptron.ipynb) | Rosenblatt perceptron | Rosenblatt (1958) |
| 02 | [02-multi-layer-perceptron](02-multi-layer-perceptron.ipynb) | Multi-layer perceptron on MNIST | Rumelhart, Hinton & Williams (1986) |
| 03 | [03-autograd-from-scratch](03-autograd-from-scratch.ipynb) | Backpropagation engine (micrograd-style) | Rumelhart et al. (1986), Linnainmaa (1970) |
| 04 | [04-optimizers-and-regularization](04-optimizers-and-regularization.ipynb) | Cross-entropy, SGD/Momentum/RMSProp/Adam/AdamW, LR schedules, dropout, BatchNorm, LayerNorm | Kingma & Ba (2014), Loshchilov & Hutter (2017), Ioffe & Szegedy (2015), Ba et al. (2016) |
| 05 | [05-cnn](05-cnn.ipynb) | Convolutions, LeNet-5, AlexNet | LeCun et al. (1998), Krizhevsky et al. (2012) |
| 06 | [06-rnn](06-rnn.ipynb) | Elman RNN, BPTT, vanishing gradients, char-level LM | Elman (1990), Bengio et al. (1994) |
| 07 | [07-lstm-gru](07-lstm-gru.ipynb) | LSTM and GRU | Hochreiter & Schmidhuber (1997), Cho et al. (2014) |
| 08 | [08-neural-language-model](08-neural-language-model.ipynb) | N-grams, perplexity, embeddings, neural LM | Bengio et al. (2003) |
| 09 | [09-seq2seq-attention](09-seq2seq-attention.ipynb) | Encoder–decoder with additive attention | Sutskever et al. (2014), Bahdanau et al. (2015) |
| 10 | [10-resnet](10-resnet.ipynb) | Residual connections, ResNet-18/50 | He et al. (2015) |
| 11 | [11-bpe-tokenizer](11-bpe-tokenizer.ipynb) | Byte-level BPE tokenizer | Sennrich et al. (2016), Radford et al. (2019) |
| 12 | [12-transformer](12-transformer.ipynb) | The original encoder–decoder Transformer | Vaswani et al. (2017) |
| 13 | [13-gpt-2](13-gpt-2.ipynb) | Decoder-only GPT-2, sampling strategies | Radford et al. (2018, 2019) |
| 14 | [14-lora](14-lora.ipynb) | LoRA fine-tuning, QLoRA quantisation | Hu et al. (2021), Dettmers et al. (2023) |
| 15 | [15-pretraining-at-scale](15-pretraining-at-scale.ipynb) | Scaling laws, FineWeb-Edu data pipeline, MinHash dedup, production training loop | Kaplan et al. (2020), Hoffmann et al. (2022), Penedo et al. (2024) |
| 16 | [16-llama](16-llama.ipynb) | Llama 2/3: RMSNorm, RoPE, SwiGLU, GQA, KV cache | Touvron et al. (2023), Llama Team (2024) |
| 17 | [17-mistral](17-mistral.ipynb) | Mistral 7B: sliding-window attention, rolling KV cache | Jiang et al. (2023) |
| 18 | [18-mixtral-moe](18-mixtral-moe.ipynb) | Mixtral 8×7B: sparse mixture of experts | Shazeer et al. (2017), Jiang et al. (2024) |
| 19 | [19-qwen](19-qwen.ipynb) | Qwen2 / Qwen2.5 / Qwen3: QKV bias, QK-Norm | Qwen Team (2024, 2025) |
| 20 | [20-deepseek-v3](20-deepseek-v3.ipynb) | DeepSeek-V3: multi-head latent attention, DeepSeekMoE, aux-loss-free balancing, multi-token prediction | DeepSeek-AI (2024) |
| 21 | [21-gpt-oss](21-gpt-oss.ipynb) | gpt-oss: alternating local/global attention, attention sinks, clamped SwiGLU | OpenAI (2025), Xiao et al. (2023) |
| 22 | [22-qwen3-next-hybrid](22-qwen3-next-hybrid.ipynb) | Qwen3-Next → Qwen3.8: Gated DeltaNet linear attention, gated attention | Yang et al. (2024), Qiu et al. (2025) |
| 23 | [23-sparse-attention](23-sparse-attention.ipynb) | DeepSeek Sparse Attention (also GLM-5.x, Mistral Large 4) | DeepSeek-AI (2025) |
| 24 | [24-kimi](24-kimi.ipynb) | Kimi Linear → K3: Kimi Delta Attention, Attention Residuals, LatentMoE | Kimi Team (2025, 2026) |
| 25 | [25-deepseek-v4](25-deepseek-v4.ipynb) | DeepSeek-V4: compressed attention, manifold-constrained hyper-connections | Xie et al. (2025), DeepSeek-AI (2026) |
| 26 | [26-ergo](26-ergo.ipynb) | Amazon Ergo: local/global attention, squared ReLU, gated residuals | Amazon (2026) |

The LLM notebooks (13, 16–22, 26) produce **identical logits** to the Hugging Face `transformers` reference implementations on small random configurations. Notebooks 23–25 check individual layers against the reference (Attention Residuals and LatentMoE in 24 are checked by their properties only). Some notebooks can load real pretrained weights (GPT-2, TinyLlama, Qwen3-0.6B) via `LOAD_PRETRAINED` flags.

## Open-weight models, 2025–2026

Compiled on 2 December 2026; the newest entries were checked against the labs' Hugging Face repositories and announcements. Parameter counts are total / active per token; this list moves quickly and is not exhaustive.

| Released | Model | Lab | Size | What to study |
|---|---|---|---|---|
| Jan 2025 | DeepSeek-R1 | DeepSeek | 671B / 37B | 20 (same architecture as V3) |
| Apr 2025 | Llama 4 | Meta | 109B / 17B (Scout) | 16, 18 |
| Apr 2025 | Qwen3 | Alibaba | up to 235B / 22B | 19 |
| Jul 2025 | Kimi K2 | Moonshot AI | 1T / 32B | 20 |
| Aug 2025 | gpt-oss | OpenAI | 117B / 5B and 21B / 4B | 21 |
| Sep 2025 | Qwen3-Next | Alibaba | 80B / 3B | 22 |
| Dec 2025 | DeepSeek-V3.2 | DeepSeek | 671B class | 23 |
| Dec 2025 | Mistral Large 3 | Mistral AI | 675B / 41B | 20 |
| Feb 2026 | Qwen3.5 | Alibaba | up to 397B / 17B | 22 |
| Feb 2026 | GLM-5 | Z.ai | 744B / 40B | 23 |
| Apr 2026 | Gemma 4 | Google | 31B dense, 26B / 4B | 21 |
| Apr 2026 | DeepSeek-V4 | DeepSeek | 1.6T / 49B (Pro) | 25 |
| Jun 2026 | Nemotron 3 Ultra | NVIDIA | 550B / 55B | not covered (Mamba hybrid) |
| Jun 2026 | MiniMax-M3 | MiniMax | — | not covered |
| Jul 2026 | Kimi K3 | Moonshot AI | 2.8T / 104B | 24 |
| Jul 2026 | Inkling | Thinking Machines | — | not covered |
| Aug 2026 | Qwen3.8 | Alibaba | 2.4T / 95B and 27B dense | 22 |
| Aug 2026 | GLM-5.3 | Z.ai | 743B base | 23 |
| Sep 2026 | DeepSeek-V4.1-Flash | DeepSeek | — | 25 |
| Oct 2026 | Mistral Large 4 | Mistral AI | 1T / 52B | 23 |
| Oct 2026 | Muse Spark Open | Meta | 816B / 42B | not covered |
| 1 Dec 2026 | **Ergo** | Amazon | 1.1T / 55B | 26 |

Still missing from these notebooks: state-space (Mamba) hybrids such as Nemotron, and the post-training side of the 2025–2026 models (reasoning with reinforcement learning, the Muon optimiser).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell)
pip install torch torchvision numpy matplotlib scikit-learn regex "transformers>=5.25" datasets jupyter
```

Datasets live in `data/`: MNIST is downloaded automatically by torchvision, `tinyshakespeare.txt` comes from [karpathy/char-rnn](https://github.com/karpathy/char-rnn), and notebook 15 streams a sample of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) from the Hugging Face Hub.

Notebooks 01 and 02 are adapted from Sebastian Raschka's [deeplearning-models](https://github.com/rasbt/deeplearning-models).
