# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Gemma is a JAX library by Google DeepMind for using and fine-tuning the Gemma family of open-weight LLMs (Gemma 2, 3, 3n, 4). The package is published on PyPI as `gemma`.

## Build / test / lint

```sh
# Install editable with dev deps (pytest, pylint, pyink)
pip install -e .[dev]

# Run all tests in parallel (excludes heavy e2e tests and legacy samplers)
pytest -vv -n auto \
  --ignore=gemma/gm/tests/ \
  --ignore=gemma/peft/_interceptors_test.py

# Run a single test file
pytest -vv gemma/gm/nn/_modules_test.py

# Run a single test by name
pytest -vv gemma/gm/nn/_modules_test.py -k "test_embedder"

# Format code (Google style: 80-char lines, 2-space indent)
pyink gemma/ examples/

# Lint
pylint gemma/
```

## Core architecture

The public API is accessed through `from gemma import gm`. The `gm` namespace is a flat facade that lazy-imports submodules (`nn`, `text`, `ckpts`, `data`, `losses`, `tools`, `sharding`, `peft`). **Never** use `import gemma as gm` — the `__init__.py` explicitly raises on that.

```
gemma/
├── gm/          # Main API (the "Kauldron" namespace, following kd patterns)
│   ├── nn/      # Neural network: model definitions, layers, transformer blocks
│   │   ├── _transformer.py   # Base Transformer class with vision encoder, kv-cache
│   │   ├── _transformer_like.py  # TransformerLike Protocol — the interface samplers expect
│   │   ├── _config.py        # TransformerConfig dataclass, Cache type
│   │   ├── _modules.py       # Embedder, Attention, Block, FeedForward, AttentionType
│   │   ├── _layers.py        # Einsum, RMSNorm (Flax primitives)
│   │   ├── _lora.py          # LoRA wrapper (module surgery via gemma.peft)
│   │   ├── _quantization.py  # QAT wrapper
│   │   ├── _gemma.py         # Gemma 2 & 3 model presets
│   │   ├── gemma3n/          # Gemma 3n variant (different layers/modules)
│   │   ├── gemma4/           # Gemma 4: different transformer + MoE + audio/vision encoders
│   │   └── vision/           # SigLiP vision encoder, image preprocessing
│   ├── text/     # Tokenizers (v2/v3/v3n/v4), Sampler, ChatSampler, Gemma4Sampler, ToolSampler
│   ├── ckpts/    # Checkpoint loading/saving via Orbax, LoRA-aware loading, quantization
│   ├── data/     # Data pipeline: Parquet source, Seq2Seq/Contrastive tasks, transforms
│   ├── losses/   # DPO and NPO loss functions
│   ├── math/     # RoPE positional embeddings, misc math utilities
│   ├── tools/    # Tool-use abstractions (MCP support via fastmcp)
│   ├── sharding/ # Model sharding utilities
│   ├── testing/  # Shared test fixtures (dummy models, tokenizers)
│   └── utils/    # Attention mask builders, KV-cache helpers, JAX utils
├── peft/         # Parameter-Efficient Fine-Tuning primitives
│   ├── _lora.py              # LoRA adapters for Dense/Einsum/DenseGeneral
│   ├── _interceptors.py      # Module surgery: intercept and replace submodules
│   ├── _quantization.py      # Quantized layer implementations
│   ├── _quantization_utils.py# QuantizationMethod enum, quantize function
│   └── _tree_utils.py        # fuse/split/merge LoRA params
├── diffusion/    # DiffusionGemma — a separate diffusion-based text generation model
└── research/     # Research projects (T5Gemma — encoder-decoder Gemma)
```

## Model hierarchy

All model classes are defined as dataclass-configured subclasses of `Transformer`:

- **`Transformer`** (base, in `_transformer.py`) — owns `config: TransformerConfig`, `INFO: ModelInfo`, builds embedder, vision encoder, N× Block layers, and final RMSNorm. Forward pass handles embedding, vision token injection, cache-aware decoding.
- **`TransformerLike`** (`_transformer_like.py`) — the Protocol that `Sampler` and `ChatSampler` accept. Any model implementing `__call__`, `apply`, `init_cache`, and having `config`/`INFO` works.
- **Pre-configured models** (e.g., `Gemma2_2B`, `Gemma3_4B`, `Gemma4_E4B`) are thin subclasses that set `config = TransformerConfig(...)` with the right dimensions, attention patterns, and vision encoder.

**Attention patterns**: Models interleave `LOCAL_SLIDING` and `GLOBAL` attention layers in a repeating 5:1 ratio for Gemma 3, configurable per-model.

## Key patterns

### Lazy imports
All `__init__.py` files use `etils.epy.lazy_api_imports(globals())` to avoid loading heavy dependencies upfront. Do not add eager imports to `__init__.py` — follow the existing `with _epy.lazy_api_imports(globals()):` pattern.

### Module surgery for LoRA / quantization
The `peft` package provides `ModuleInterceptor` which walks a Flax module tree and replaces submodules (e.g., `nn.Dense` → `LoRADense`). The `gm.nn.LoRA` wrapper uses this to add adapters, then `gm.ckpts.SkipLoRA` skips LoRA params when loading pretrained weights.

### Training with Kauldron
Training configs live in `examples/` and are run via Kauldron's config system:
```sh
python -m kauldron.main --cfg=examples/lora.py --cfg.workdir=/tmp/workdir
```
Each example defines a `get_config()` returning a `kd.train.Trainer` config. Key concepts:
- `model=` — the Gemma model or wrapped model (LoRA, quantization)
- `init_transform=` — checkpoint loading (`gm.ckpts.LoadCheckpoint`, `gm.ckpts.SkipLoRA`)
- `ds=` — data pipeline (Parquet source → tokenize → task transform → pad)
- `losses=` — SFT, DPO, or NPO loss
- `optimizer=` — Optax optimizer (optionally wrapped with `kd.optim.partial_updates` for LoRA)

### ChatSampler
The unified `gm.text.ChatSampler` works across all Gemma versions. It auto-detects the correct tokenizer and prompt format from `model.INFO.tokenizer_version`, and delegates to version-specific internal samplers. Supports multi-turn conversation, multimodal inputs (images), and tool use.

### Gemma 4 specifics
Gemma 4 (`gemma/gm/nn/gemma4/`) has its own transformer implementation with:
- A different layer/block structure (separate `_layers.py`, `_modules.py`)
- Mixture-of-Experts (`_moe.py`) for the A4B variant
- Built-in audio encoder (`audio/_model.py`)
- Built-in vision encoder (`vision/_encoder.py`) with preprocessing

## Testing conventions

- Tests are **colocated** with source: `_foo_test.py` next to `_foo.py`
- Use pytest with `gm.testing` fixtures for dummy models and tokenizers
- E2E tests (`gemma/gm/tests/`) are too large for CI and run separately
- Legacy sampler and transformer tests are explicitly ignored in CI
- Test imports use the public API: `from gemma import gm`, then `gm.nn.Embedder`, etc.
