# Skills

Reusable procedures for the recurring tasks in this project. Each skill says **when** to use it
and **how** to carry it out.

---

## 1. Implement a new architecture

**When:** I ask to build a new model or component (e.g. "let's implement an LSTM", "add RoPE").

**Steps:**
1. **Context first.** Briefly explain the problem the architecture solves, what came before it,
   and cite the original paper (title, authors, year).
2. **Math before code.** Write the key equations in LaTeX inside a Markdown cell
   (e.g. $\text{Attention}(Q,K,V) = \text{softmax}(QK^\top / \sqrt{d_k})\,V$).
3. **Build bottom-up.** Implement the smallest components first (e.g. one attention head),
   test each in isolation, then compose them into the full model.
4. **From scratch, then validate.** Use basic tensor ops. If PyTorch has an equivalent module,
   compare outputs with `torch.allclose` to confirm correctness.
5. **Train on a toy task.** Use a small dataset that trains in minutes on CPU and plot the loss.
6. **Wrap up.** End with a "Key takeaways" cell and suggested experiments to try.

---

## 2. Notebook structure

**When:** creating a new notebook in `Building-LLM-Architectures/`.

Use this section order:

1. Title + one-paragraph summary + paper reference
2. Imports and settings (seed, device, hyperparameters in one cell)
3. Theory (intuition + equations, a diagram if helpful)
4. Dataset
5. Model implementation (one cell per component)
6. Sanity checks (shapes, parameter count, overfit a single batch)
7. Training loop
8. Evaluation and visualisation
9. Key takeaways and next steps

File naming: lowercase, descriptive, consistent with existing notebooks
(e.g. `lstm.ipynb`, `gpt-from-scratch.ipynb`). Ask before renaming existing files.

---

## 3. Sanity-check a model

**When:** after implementing a model, or when something "doesn't learn".

Run these checks in order:
- **Shape check:** pass a dummy batch and assert the output shape.
- **Parameter count:** print `sum(p.numel() for p in model.parameters())` and compare with
  the expected value computed by hand.
- **Initial loss:** for classification over `C` classes, the initial loss should be close to
  `ln(C)`. A very different value suggests bad initialisation or a bug.
- **Overfit one batch:** the model must reach near-zero loss on a single small batch. If it
  can't, there is a bug in the model or the training loop.
- **Gradient flow:** check that all parameters get non-`None`, non-zero gradients.

---

## 4. Debug training

**When:** loss is `NaN`, explodes, plateaus, or the model doesn't improve.

Checklist:
- Learning rate too high/low → try a quick LR sweep (e.g. `1e-4` to `1e-1`).
- Forgot `optimizer.zero_grad()`, `model.train()` / `model.eval()`, or `torch.no_grad()` at eval.
- Wrong loss input: `nn.CrossEntropyLoss` expects raw logits, not softmax outputs.
- Wrong mask (causal attention) or label shift (language modelling targets = inputs shifted by 1).
- Exploding gradients → gradient clipping (`torch.nn.utils.clip_grad_norm_`), normalisation.
- Data issues → visualise a few samples and labels before blaming the model.

Explain the root cause of the bug, not just the fix.

---

## 5. Explain a concept

**When:** I ask "why", "how does X work", or "what's the difference between X and Y".

- Start with the intuition in plain language, then the math, then a minimal code example.
- Use a tiny concrete example with real numbers (e.g. a 3x4 matrix) when it helps.
- Relate it to what I've already built in earlier notebooks.
- For comparisons, use a short table (what changes, why, which models use it).
- Answer in the language I used to ask.

---

## 6. Compare with a reference implementation

**When:** implementing a component from a real open-source LLM (Llama, Mistral, Qwen, DeepSeek).

- Name the exact model version and the official source (paper, technical report, or the
  model's reference code / Hugging Face `modeling_*.py`).
- Highlight differences from the previous architecture in the roadmap
  (e.g. "Llama vs GPT-2: RMSNorm instead of LayerNorm, RoPE instead of learned positions,
  SwiGLU instead of GELU").
- When feasible, load small real weights and check my implementation produces the same
  logits as the reference.

---

## 7. Visualise

**When:** a plot would make behaviour clearer.

Useful visualisations for this project:
- Training / validation loss curves (always).
- Decision boundaries for small classifiers (perceptron, MLP).
- Activation and gradient histograms per layer (to spot vanishing/exploding gradients).
- Attention maps (heatmap of attention weights over tokens).
- Embedding projections (PCA / t-SNE) for learned embeddings.

Use Matplotlib, label axes, and add a title explaining what to look for.

---

## 8. Track progress

**When:** an architecture from the roadmap is finished.

- Tick the corresponding item in the **Learning Roadmap** in `CLAUDE.md`.
- Add a one-line entry for the new notebook to `Building-LLM-Architectures/README.md`.
- Suggest the next logical step in the roadmap.
