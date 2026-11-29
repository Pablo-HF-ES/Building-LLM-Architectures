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

The LLM notebooks (13, 16–20) produce **identical logits** to the Hugging Face `transformers` reference implementations, and some can load real pretrained weights (GPT-2, TinyLlama, Qwen3-0.6B) into the from-scratch code via `LOAD_PRETRAINED` flags.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (PowerShell)
pip install torch torchvision numpy matplotlib scikit-learn regex transformers datasets jupyter
```

Datasets live in `data/`: MNIST is downloaded automatically by torchvision, `tinyshakespeare.txt` comes from [karpathy/char-rnn](https://github.com/karpathy/char-rnn), and notebook 15 streams a sample of [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) from the Hugging Face Hub.

Notebooks 01 and 02 are adapted from Sebastian Raschka's [deeplearning-models](https://github.com/rasbt/deeplearning-models).
