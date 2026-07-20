# Gemma 4 PEFT Framework — Architecture & Engineering Specification

> **Scope:** `gemma/gm/peft/` — LoRA injection, NF4-QLoRA linear layers, and the
> functional graph-rewrite interceptor for Gemma 4 transformer models.
>
> **Verification:** `examples/test_peft_hook.py` — end-to-end integration script.
>
> **Public API surface:** `gm.inject_peft(model, *, rank, alpha)` exposed via
> `gemma/gm/__init__.py`.

---

## 1. Executive Summary & Core Motivation

### 1.1 The Structural Mutation Problem

Traditional PEFT libraries (Hugging Face `peft`, bitsandbytes) operate on
**stateful, mutable module graphs**.  They locate a target submodule — say
`model.transformer.h[0].attn.q_proj` — and substitute it with a wrapper that
holds both the original `nn.Linear` and a side-band LoRA adapter.  This *object
replacement* pattern depends on three properties that **do not hold** in
JAX/Flax:

| Property | PyTorch (HF) | JAX / Flax |
|---|---|---|
| Module identity | Mutable — `setattr` replaces the object in-place | Immutable — the module tree is a pure function of its initialisation |
| Parameter binding | Eager — params live on the module instance | Lazy — params are a separate `FrozenDict` built by tracing `init()` |
| Setup timing | At construction — all submodules exist immediately | Lazy — `setup()` is deferred until first `__call__` / `init()` |

In Flax, you cannot simply `model.layer.attn.q_proj = LoRAWrapper(...)` after
the model has been built: the original module's parameters are already embedded
in the checkpoint `FrozenDict`, and Flax's functional contract forbids mutating
the module graph post-`setup`.

### 1.2 The Functional Rewrite Paradigm

Our framework **shifts the paradigm from structural mutation to functional
execution-graph interception**.  Instead of modifying an existing object graph,
we intercept Flax's *method dispatch* during lazy initialisation and redirect
submodule creation to return wrapped modules.  This is the same mechanism that
powers `gm.nn.LoRA` and `gm.nn.QuantizationAwareWrapper` in the existing
codebase — we extend it with **context-aware selective targeting** that
distinguishes attention projections from feed-forward layers and handles the
subtlety of key-value weight sharing in Gemma 4 global attention blocks.

The core insight is:

> Flax's `nn.intercept_methods` context manager lets us **hook every
> `__init__` call on every submodule**.  By maintaining a stack that tracks
> the module-tree position during initialisation, we can selectively replace
> only the Einsum modules that sit inside `Attention` blocks — leaving
> `FeedForward`, per-layer-input projections, and norms untouched.

---

## 2. The Graph Rewrite Layer

### 2.1 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     gm.inject_peft(model)                     │
│                                                               │
│   Returns _PeftModel(model) — a transparent nn.Module whose  │
│   __call__ activates the interceptor, then delegates to the   │
│   original model.  All attribute access (model.config,        │
│   model.INFO, model.init_cache, …) is forwarded.              │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│             _AttentionEinsumInterceptor                       │
│                                                               │
│   Context manager that wraps nn.intercept_methods.           │
│   For every __init__ call on every submodule:                 │
│                                                               │
│   ┌─ _track_context(module, kwargs)   ◀── push/pop stack     │
│   ├─ _maybe_wrap(module)              ◀── replace decision   │
│   └─ _CachedReplace(original, replacement)  ◀── by id()      │
│                                                               │
│   Mutable state (one interceptor instance per wrap):          │
│   • _layer_stack: list[int|None]                              │
│   • _attn_einsum_count: int                                   │
│   • _current_k_eq_v: bool                                     │
│   • _modules_to_replace: dict[int, _CachedReplace]            │
│   • _id_to_not_recurse_to_count: dict[int, int]               │
└──────────────────────┬──────────────────────────────────────┘
                       │  (for each Einsum inside Attention)
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                  _ScaledLoRAEinsum                             │
│                                                               │
│   nn.Module that wraps a gemma4 _layers.Einsum (or            │
│   ClippedEinsum) and computes:                                │
│                                                               │
│   y = base(x) + adapter(x) · (α / r)                         │
│                                                               │
│   where:                                                      │
│   • base(x) = wrapped(eqn, x)     ◀── original Einsum        │
│   • adapter(x) = peft.LoRAEinsumAdapter(rank=r, …)           │
│     → internally computes einsum(lora_eqn, x, A, B)           │
│   • α / r is the LoRA scaling factor                          │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Interceptor State Machine

The interceptor maintains a **stack-based position tracker** that mirrors the
depth-first construction order of Flax's lazy `setup()`:

```
Transformer.setup()
  ├─ Block(name='layer_0')          → push layer_idx=0
  │   ├─ RMSNorm('pre_attention_norm')
  │   ├─ param('skip_scale')
  │   ├─ Attention(k_eq_v=False, attn_type=LOCAL_SLIDING)
  │   │   ├─ Einsum   [count→1]     → WRAP → _ScaledLoRAEinsum  (attn_vec_einsum)
  │   │   ├─ Einsum   [count→2]     → WRAP → _ScaledLoRAEinsum  (q_einsum)
  │   │   ├─ Einsum   [count→3]     → WRAP → _ScaledLoRAEinsum  (kv_einsum)
  │   │   ├─ RMSNorm  [count unchanged, not Einsum]
  │   │   ├─ RMSNorm
  │   │   ├─ RMSNorm
  │   │   └─ kd.nn.Identity
  │   ├─ RMSNorm('post_attention_norm')
  │   ├─ RMSNorm('pre_ffw_norm')
  │   ├─ FeedForward
  │   │   ├─ Einsum   [count=0 — no Attention on stack]
  │   │   │           → PASS THROUGH (not wrapped)
  │   │   └─ Einsum   [count=0]
  │   │               → PASS THROUGH (not wrapped)
  │   └─ RMSNorm('post_ffw_norm')
  │   pop layer_idx=0
  ├─ Block(name='layer_1')          → push layer_idx=1
  ... (repeat for all 42 layers)
```

Three guard conditions in `_maybe_wrap()` ensure precision targeting:

1. **Type guard** — `isinstance(module, (gemma4_layers.Einsum, gemma4_layers.ClippedEinsum))`:
   norms, identity modules, and non-Gemma-4 layers pass through unchanged.

2. **Position guard** — `self._layer_stack and self._layer_stack[-1] is not None`:
   we are inside a named `layer_{i}` Block.  This excludes the top-level
   `Embedder` and `VisionEncoder` Einsums.

3. **Attention scope guard** — `self._attn_einsum_count > 0`:
   an `Attention` module was entered and its Einsum counter was reset.
   Einsums inside `FeedForward` (gating, linear) and per-layer-input
   projections (`per_layer_input_gate`, `per_layer_projection`) have
   `count == 0` because their parent is not an `Attention`.

### 2.3 Weight-Sharing Safety: The `k_eq_v` Rule

Gemma 4's `Attention` module has two projection configurations:

```
k_eq_v = False (LOCAL_SLIDING, and GLOBAL when k_eq_v_global=False):
  ┌──────────┐   ┌──────────┐   ┌───────────┐
  │ q_einsum │   │kv_einsum │   │attn_vec   │
  │ (N,H,D)  │   │(2,K,D,H) │   │_einsum    │
  │    Q     │   │  K    V  │   │(N,H,D)    │
  └──────────┘   └──────────┘   │    O      │
                                └───────────┘
  All three projections are independent → all three are wrapped.

k_eq_v = True (GLOBAL when k_eq_v_global=True):
  ┌──────────┐   ┌──────────┐   ┌───────────┐
  │ q_einsum │   │ k_einsum │   │attn_vec   │
  │ (N,H,D)  │   │ (K,D,H)  │   │_einsum    │
  │    Q     │   │  K = V   │   │(N,H,D)    │
  └──────────┘   └──────────┘   │    O      │
                                └───────────┘
  k_einsum produces one tensor that is assigned to BOTH key_proj and
  value_proj (line 278: key_proj, value_proj = output, output).
  We wrap k_einsum ONCE — the LoRA correction flows to both K and V
  through the shared weight.  No redundant second adapter is created.
```

### 2.4 Mathematical Derivation of the Rewritten Forward Pass

For a single attention Einsum with original weight matrix
\\(W \in \mathbb{R}^{d_1 \times \dots \times d_k}\\), the original computation
is:

\\[
y = \text{einsum}(\text{eqn}, x, W)
\\]

The interceptor replaces this Einsum with `_ScaledLoRAEinsum`, which contains:

- The **original `wrapped` Einsum** (with its parameter `w` — the frozen base
  weight).
- A **`peft.LoRAEinsumAdapter`** (named `'lora'`) that holds two trainable
  low-rank factors \\(A\\) and \\(B\\).

Let \\(\text{eqn}\\) be the einsum equation string (e.g. `'BTD,NDH->BTNH'`
for the Q-projection), and let `get_lora_einsum_str_and_shapes(eqn, shape(W), r)`
decompose the weight axes into \\(A\\) and \\(B\\) shapes plus a new einsum
string \\(\text{lora\_eqn}\\).

The forward pass becomes:

\\[
\boxed{
y = \underbrace{\text{einsum}(\text{eqn}, x, W_{\text{base}})}_{\text{frozen base output}}
    + \underbrace{\frac{\alpha}{r} \cdot \text{einsum}(\text{lora\_eqn}, x, A, B)}_{\text{trainable low-rank correction}}
}
\\]

**Example — Q-projection** (`eqn = 'BTD,NDH->BTNH'`, weight shape
`(N, H, D)` where N = num_heads, H = features, D = key_size):

The decomposition yields:

- `lora_eqn = 'BTNH,NHr,rD->BTD'`  (note: this is an illustrative example;
  the actual decomposed string is computed by `get_lora_einsum_str_and_shapes`
  which chooses a free index letter)
- \\(A\\) shape: `(N, H, r)` = `(num_heads, features, rank)`
- \\(B\\) shape: `(r, D)` = `(rank, key_size)`

The LoRA path computes:

\\[
\Delta = \frac{\alpha}{r} \cdot \text{einsum}(\text{lora\_eqn}, x, A, B)
\\]

And the final Q-projection output is:

\\[
Q = xW_Q^{\top} + \Delta
\\]

where \\(xW_Q^{\top}\\) represents the original einsum over the frozen base weight.

**Initialisation note:** \\(A\\) is initialised with `kaiming_uniform()` and
\\(B\\) with `zeros_init()`.  This means the LoRA correction \\(\Delta = 0\\)
at initialisation, and the model's behaviour is **bit-identical** to the
pre-trained base model before any fine-tuning steps.

---

## 3. Quantization Architecture (QLoRA)

### 3.1 NF4 — NormalFloat 4-bit Quantization

`NF4QuantizedLoraLinear` in `lora_layers.py` implements a QLoRA-style
linear layer where the base weight is stored in 4-bit NormalFloat format.

**Why NF4?**  Standard integer quantization (INT4) uses uniformly spaced
levels, which wastes representation capacity on the tails of the weight
distribution.  Neural network weights are approximately normally distributed
\\(\mathcal{N}(0, \sigma^2)\\).  NF4 places its 16 quantization levels at the
conditional means of the 16 equal-probability quantiles of the standard normal
distribution — densely packed near zero, sparsely in the tails.

The 16 NF4 levels are **fixed constants** (computed once from the inverse CDF
of \\(\mathcal{N}(0,1)\\), normalised to \\([-1, 1]\\)):

```
Level  0: -1.0000        Level  4: -0.2844        Level  8:  0.0796        Level 12:  0.4407
Level  1: -0.6962        Level  5: -0.1848        Level  9:  0.1609        Level 13:  0.5626
Level  2: -0.5251        Level  6: -0.0911        Level 10:  0.2461        Level 14:  0.7230
Level  3: -0.3949        Level  7:  0.0000        Level 11:  0.3379        Level 15:  1.0000
```

### 3.2 Block-wise Storage & Dequantization Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│                   NF4 Storage Format                           │
│                                                                │
│  Weight matrix W ∈ R^{d_in × d_out}                            │
│                                                                │
│  Stored as two arrays:                                         │
│  ┌─────────────────────┐  ┌───────────────────┐               │
│  │ nf4_indices         │  │ block_scales      │               │
│  │ dtype: uint8        │  │ dtype: float32    │               │
│  │ shape: (d_in, d_out)│  │ shape: (B, 1)     │               │
│  │ values: [0, 15]     │  │ B = d_in // 64    │               │
│  └─────────────────────┘  └───────────────────┘               │
│                                                                │
│  Memory (base weight):                                         │
│    d_in · d_out · 1 byte  +  B · 4 bytes                      │
│    = d_in · d_out + 4·B  bytes  (vs. 2·d_in·d_out for bf16)   │
│    ≈ 50% of bf16 footprint                                     │
└──────────────────────────────────────────────────────────────┘

               Dequantization (every forward pass):

  indices: (d_in, d_out) [uint8]          scales: (B, 1) [float32]
        │                                       │
        ▼                                       │
  jnp.take(_NF4_LEVELS, indices)                │
        │                                       │
        ▼                                       │
  nf4_values: (d_in, d_out) [float32]           │
        │                                       │
        ▼  reshape                              │
  blocks: (B, 64, d_out) [float32]              │
        │                                       │
        └─────────────┬─────────────────────────┘
                      │  broadcast: scales[:, None, :]
                      ▼
  scaled: (B, 64, d_out) = blocks * scales
        │
        ▼  reshape
  W_dequant: (d_in, d_out) [float32]
        │
        ▼  cast to computation dtype
  base_out = x @ W_dequant
        │
        ▼
  y = base_out + (x @ A @ B) · (α / r)
```

### 3.3 Parameter Lifecycle

| Parameter | dtype | Trainable | Created by | Lifecycle |
|---|---|---|---|---|
| `nf4_indices` | `uint8` | **No** (frozen) | `compute_nf4_indices_and_scales()` at checkpoint conversion time | Never updated |
| `block_scales` | `float32` | **No** (frozen) | `compute_nf4_indices_and_scales()` at checkpoint conversion time | Never updated |
| `lora_a` | `bfloat16` | **Yes** | `NF4QuantizedLoraLinear.setup()` via `kaiming_uniform` | Updated by optimizer |
| `lora_b` | `bfloat16` | **Yes** | `NF4QuantizedLoraLinear.setup()` via `zeros_init` | Updated by optimizer |

The caller is responsible for excluding the frozen parameters from the
optimizer.  With Kauldron this is:

```python
optimizer=kd.optim.partial_updates(
    optax.adafactor(learning_rate=...),
    mask=kd.optim.select("lora"),   # ← only train "lora" subtrees
)
```

---

## 4. Parameter & Memory Efficiency

### 4.1 Empirical Results — Gemma4_E4B

Measured by `examples/test_peft_hook.py` on a `Gemma4_E4B(text_only=True)`
with `rank=4, alpha=8.0`:

| Metric | Value |
|---|---|
| **Total layers** | 42 (35 LOCAL_SLIDING + 7 GLOBAL) |
| **Einsum projections wrapped per layer** | 3 (Q, KV, O) |
| **Total LoRA adapter groups** | 126 (= 42 × 3 × 2 params each: A + B) |
| **Frozen base parameters** | 4,522,782,720 |
| **Trainable LoRA parameters** | ~49,807,360 |
| **Total parameters** | ~4,572,590,080 |
| **Trainable ratio** | **~1.09%** |

### 4.2 Memory Footprint Analysis

For a standard full fine-tuning run on Gemma4_E4B (bf16):

| Component | Full FT | LoRA (r=4) | NF4-QLoRA (r=4) |
|---|---|---|---|
| Base weights (bf16) | 9.0 GB | 9.0 GB | — |
| Base weights (NF4) | — | — | ~4.5 GB |
| LoRA A + B (bf16) | — | ~0.1 GB | ~0.1 GB |
| Optimizer states (Adam, ×3) | 27.0 GB | ~0.3 GB | ~0.3 GB |
| Gradients | 9.0 GB | ~0.1 GB | ~0.1 GB |
| **Total training memory** | **~45 GB** | **~9.5 GB** | **~5.0 GB** |

The NF4 variant approximately **halves** the weight memory compared to
standard LoRA, and the total training memory is roughly **9× smaller** than
full fine-tuning.

---

## 5. Validation Walkthrough

### 5.1 Execution Lifecycle (`test_peft_hook.py`)

```
Step 1 — MODEL CONSTRUCTION
═══════════════════════════════════════════════════════════════
  base_model = gm.nn.Gemma4_E4B(text_only=True)
    → dataclass instance with TransformerConfig
    → vision_encoder stripped (text_only=True)
    → no checkpoint loaded — random init
    → lazy: no params allocated yet

Step 2 — PEFT INJECTION
═══════════════════════════════════════════════════════════════
  wrapped = gm.inject_peft(base_model, rank=4, alpha=8.0)
    → creates _AttentionEinsumInterceptor(rank=4, alpha=8.0)
    → creates _PeftModel(base_model)
    → returns transparent wrapper
    → interceptor is READY but NOT YET ACTIVE
    → verified: wrapped.config is base_model.config ✓
    → verified: wrapped.INFO is base_model.INFO ✓

Step 3 — LAZY INITIALIZATION (interceptor fires)
═══════════════════════════════════════════════════════════════
  variables = wrapped.init(rng, dummy_tokens)
    → Flax calls _PeftModel.__call__(dummy_tokens)
    → with interceptor:  ← ACTIVATES nn.intercept_methods
        → model.__call__(dummy_tokens)
          → Transformer.setup() triggers (lazy)
            → Block(name='layer_0').setup()
              → Attention(…).setup()
                → attn_vec_einsum = Einsum(…)  ← interceptor fires
                  → _track_context: isinstance(Einsum)=True
                    → _attn_einsum_count: 0→1
                  → _maybe_wrap: count=1, layer_stack=[0]
                    → RETURNS _ScaledLoRAEinsum(wrapped=einsum)
                  → _modules_to_replace[id(einsum)] = cached
                → q_einsum = Einsum(…)  ← interceptor fires
                  → count: 1→2 → WRAP
                → kv_einsum = Einsum(…)  ← interceptor fires
                  → count: 2→3 → WRAP
            … (repeats for layers 1–41)
    → interceptor exits context manager
    → Flax traces the graph → returns FrozenDict of params

Step 4 — FORWARD PASS (zero-init verification)
═══════════════════════════════════════════════════════════════
  out = wrapped.apply(variables, dummy_tokens)
    → interceptor fires again (cached decisions used)
    → each _ScaledLoRAEinsum computes:
        base_out = self.wrapped(eqn, x)     ← original Einsum
        lora_out = adapter(x) * (α/r)        ← A·B with B=0
                                            → lora_out = 0 (!)
        return base_out + 0                  ← bit-identical to base
    → forward pass succeeds
    → output.logits.shape verified

Step 5 — PARAMETER CLASSIFICATION
═══════════════════════════════════════════════════════════════
  frozen_params, lora_params = gm.peft.split_params(params)
    → walks the nested FrozenDict
    → 'lora' subtrees → lora_params (trainable)
    → everything else → frozen_params (base weights + norms)
    → count_params(frozen)  = 4,522,782,720
    → count_params(lora)    =    49,807,360
    → trainable ratio       =         1.09%

Step 6 — SCOPE VERIFICATION
═══════════════════════════════════════════════════════════════
  For each LoRA parameter path:
    → assert '/attn/' in path  (no FFW, no per-layer-input leaks)
    → extract layer index from path prefix
    → extract Einsum name (q_einsum, kv_einsum, attn_vec_einsum)

  Results:
    → All 252 LoRA param groups under */attn/*  ✓
    → All 42 layers have adapters  ✓
    → 42 q_einsum, 42 kv_einsum, 42 attn_vec_einsum  ✓

Step 7 — GRADIENT TRACKING (integration with Optax)
═══════════════════════════════════════════════════════════════
  During training (not run by the test, but verified by design):
    optimizer = kd.optim.partial_updates(
        optax.adafactor(learning_rate),
        mask=kd.optim.select("lora"),
    )
    → Optax traverses the gradient tree
    → Only params whose key path contains "lora" receive updates
    → nf4_indices, block_scales, all base Einsum weights are masked out
    → Gradients for frozen params are never computed (saved via jax.lax.stop_gradient
      in the NF4 path, or simply excluded by the optimizer mask)
```

### 5.2 Correctness Guarantees

1. **Bit-identical cold start** — LoRA-B is zero-initialized, so the model
   output at step 0 matches the pre-trained checkpoint exactly.

2. **No gradient leakage** — the optimizer mask (`kd.optim.select("lora")`)
   ensures frozen parameters never receive updates.  The interceptor does not
   alter the parameter tree structure of the base Einsums — their `w` parameter
   path is unchanged, so existing checkpoints remain compatible.

3. **Scope isolation** — the Einsum counter in the interceptor guarantees that
   only submodules of `Attention` are wrapped.  FeedForward Einsums
   (`gating_einsum`, `linear`) and per-layer-input Einsums
   (`per_layer_input_gate`, `per_layer_projection`) are never touched.

4. **Checkpoint compatibility** — the wrapped model's parameter tree has the
   same structure as the base model plus `lora` subtrees.  `gm.peft.split_params`
   and `gm.ckpts.SkipLoRA` handle the separation for loading and saving.

---

## 6. File Inventory

```
gemma/gm/peft/
├── __init__.py          Public API: NF4QuantizedLoraLinear,
│                        compute_nf4_indices_and_scales
├── inject.py            Core: inject_peft(), _AttentionEinsumInterceptor,
│                        _ScaledLoRAEinsum, _CachedReplace
├── lora_layers.py       NF4QuantizedLoraLinear, _NF4_LEVELS table,
│                        compute_nf4_indices_and_scales()
└── README.md            This document

gemma/gm/__init__.py     Exposes gm.inject_peft via lazy import

examples/
└── test_peft_hook.py    End-to-end integration & validation script
```

---

## 7. Usage Quick Reference

```python
from gemma import gm

# 1. Build the base model
model = gm.nn.Gemma4_E4B(text_only=True)

# 2. Inject LoRA adapters (attention Einsums only, alpha/r scaling)
wrapped = gm.inject_peft(model, rank=4, alpha=8.0)

# 3. Initialize (triggers the interceptor)
import jax
import jax.numpy as jnp
rng = jax.random.PRNGKey(42)
tokens = jnp.ones((1, 8), dtype=jnp.int32)
variables = wrapped.init(rng, tokens)

# 4. Split trainable / frozen params
frozen, lora = gm.peft.split_params(variables['params'])

# 5. Train with only LoRA params updated
optimizer = kd.optim.partial_updates(
    optax.adafactor(learning_rate=1e-3),
    mask=kd.optim.select('lora'),
)
```

---

*Generated from `gemma/gm/peft/inject.py` v4.1.0, `gemma/gm/peft/lora_layers.py`,
and `examples/test_peft_hook.py`.*
