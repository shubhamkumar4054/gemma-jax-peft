# Copyright 2026 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NF4-quantized LoRA layers for Gemma 4.

Provides:

* ``NF4QuantizedLoraLinear`` — a dense linear layer whose frozen base weights
  are stored in 4-bit NormalFloat (NF4) format and are dequantized on the fly.
* ``NF4QuantizedLoraEinsum`` — the Einsum counterpart for attention projections,
  supporting arbitrary-dimensional weight tensors with block-wise NF4
  quantization.
* ``compute_nf4_indices_and_scales`` — one-shot utility to convert a
  pre-trained float weight into NF4 storage format.
* ``compute_nf4_einsum_indices_and_scales`` — same, for arbitrary-shape Einsum
  weight tensors.

A standard LoRA adapter supplies the trainable correction in both cases.
"""

from __future__ import annotations

import dataclasses

from flax import linen as nn
from gemma import peft
import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# NF4 lookup table
# ---------------------------------------------------------------------------
# The 16 NormalFloat4 quantization levels are optimised for data drawn from
# a standard normal distribution.  They are the conditional means of the
# 16 equal-probability quantiles of N(0, 1), normalised so that
# max(abs(level)) == 1.0.
#
# Reference: QLoRA (Dettmers et al., 2023), Section 3.1 / Appendix A.
# ---------------------------------------------------------------------------
_NF4_LEVELS = jnp.array(
    [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ],
    dtype=jnp.float32,
)

_DEFAULT_BLOCK_SIZE = 64


# ===========================================================================
# Public module
# ===========================================================================


class NF4QuantizedLoraLinear(nn.Module):
  r"""Linear layer with NF4-quantized frozen base weight and LoRA adapter.

  The base weight :math:`W \in \mathbb{R}^{d_{\text{in}} \times
  d_{\text{out}}}` is stored in NF4 format:

  * **indices** — ``uint8`` array of shape ``(in_features, out_features)``,
    each entry in ``[0, 15]``, indexing into the fixed NF4 lookup table.
  * **block scales** — ``float32`` array of shape ``(num_blocks, 1)``,
    one per-block absolute-maximum scale (blocks partition ``in_features``
    into groups of ``block_size``).

  At each forward pass the base weight is dequantised from these two
  parameter arrays, the input is projected through it, and a LoRA
  correction is added:

  .. math::

      y = x @ \text{dequantize}(indices, scales)
          + (x @ A @ B) \times \frac{\alpha}{r}

  The base-weight parameters (``nf4_indices``, ``block_scales``) are
  **frozen** — the caller is responsible for excluding them from the
  optimizer (e.g. via ``optax.multi_transform`` or Kauldron's
  ``kd.optim.partial_updates``).  Only the LoRA matrices ``A`` and ``B``
  receive gradient updates.

  Attributes:
    in_features: Input dimensionality.
    out_features: Output dimensionality.
    rank: LoRA rank ``r``.
    alpha: LoRA scaling factor.  The adapter output is multiplied by
      ``alpha / rank`` before being added to the base output.
    block_size: Number of rows in each NF4 quantisation block.
      Must evenly divide ``in_features``.  Default 64.
    dtype: Computation dtype for the forward pass and LoRA parameters.
      Default ``jnp.bfloat16``.
    lora_a_init: Initializer for the LoRA ``A`` matrix
      ``(in_features, rank)``.  Default: ``kaiming_uniform``.
    lora_b_init: Initializer for the LoRA ``B`` matrix
      ``(rank, out_features)``.  Default: ``zeros`` (so the adapter
      starts as a no-op).
  """

  _: dataclasses.KW_ONLY

  in_features: int
  out_features: int

  # LoRA ----------------------------------------------------------------
  rank: int
  alpha: float

  # NF4 -----------------------------------------------------------------
  block_size: int = _DEFAULT_BLOCK_SIZE

  # Dtype / init --------------------------------------------------------
  dtype: jnp.dtype = jnp.bfloat16
  lora_a_init: nn.initializers.Initializer = nn.initializers.kaiming_uniform()
  lora_b_init: nn.initializers.Initializer = nn.initializers.zeros_init()

  # --------------------------------------------------------------------
  # Setup
  # --------------------------------------------------------------------

  def setup(self):
    """Validates dimensions and registers all parameters."""
    if self.in_features % self.block_size != 0:
      raise ValueError(
          f'``in_features`` ({self.in_features}) must be divisible by '
          f'``block_size`` ({self.block_size}).'
      )

    num_blocks = self.in_features // self.block_size

    # --- Frozen NF4 base-weight parameters --------------------------------
    # Indices into the fixed _NF4_LEVELS table (0 … 15).
    self._nf4_indices = self.param(
        'nf4_indices',
        nn.initializers.zeros_init(),
        (self.in_features, self.out_features),
        jnp.uint8,
    )

    # Per-block absolute-maximum scale.  Shape (num_blocks, 1) broadcasts
    # across both ``block_size`` rows and all output columns.
    self._block_scales = self.param(
        'block_scales',
        nn.initializers.ones_init(),
        (num_blocks, 1),
        jnp.float32,
    )

    # --- Trainable LoRA parameters ----------------------------------------
    self._lora_a = self.param(
        'lora_a',
        self.lora_a_init,
        (self.in_features, self.rank),
        self.dtype,
    )
    self._lora_b = self.param(
        'lora_b',
        self.lora_b_init,
        (self.rank, self.out_features),
        self.dtype,
    )

  # --------------------------------------------------------------------
  # Dequantisation helper
  # --------------------------------------------------------------------

  def _dequantize_weight(self) -> jax.Array:
    """Dequantise the NF4 base weight.

    Returns:
      A ``float32`` array of shape ``(in_features, out_features)``.
    """
    # 1.  Look up each index in the NF4 table.
    #     _nf4_indices:  (in_features, out_features)  [uint8]
    #     → nf4_values:  (in_features, out_features)  [float32]
    nf4_values = jnp.take(_NF4_LEVELS, self._nf4_indices.astype(jnp.int32))

    # 2.  Reshape into blocks: (num_blocks, block_size, out_features).
    num_blocks = self.in_features // self.block_size
    nf4_blocks = nf4_values.reshape(
        (num_blocks, self.block_size, self.out_features)
    )

    # 3.  Broadcast per-block scales.
    #     _block_scales:  (num_blocks, 1)            → (num_blocks, 1, 1)
    #     nf4_blocks:     (num_blocks, block_size, out_features)
    scaled_blocks = nf4_blocks * self._block_scales[:, None, :]

    # 4.  Flatten back to (in_features, out_features).
    return scaled_blocks.reshape((self.in_features, self.out_features))

  # --------------------------------------------------------------------
  # Forward pass
  # --------------------------------------------------------------------

  def __call__(self, x: jax.Array) -> jax.Array:
    """Forward pass.

    Args:
      x: Input array of shape ``(..., in_features)``.

    Returns:
      Output array of shape ``(..., out_features)``.
    """
    x = x.astype(self.dtype)

    # ---- base path (frozen, NF4-dequantised) -------------------------
    weight = self._dequantize_weight().astype(self.dtype)
    base_out = x @ weight  # (..., in) @ (in, out) → (..., out)

    # ---- LoRA path (trainable) ---------------------------------------
    # (x @ A) has shape (..., rank); then @ B → (..., out).
    lora_out = (x @ self._lora_a) @ self._lora_b
    lora_out = lora_out * (self.alpha / self.rank)

    return base_out + lora_out


# ===========================================================================
# Utility: convert a pre-trained float weight → NF4 storage format
# ===========================================================================


def compute_nf4_indices_and_scales(
    weight: jax.Array,
    block_size: int = _DEFAULT_BLOCK_SIZE,
) -> tuple[jax.Array, jax.Array]:
  """Quantize a float32 weight matrix into NF4 ``(indices, scales)``.

  This is a **one-shot pre-processing** helper.  Given a trained weight
  matrix it produces the ``nf4_indices`` and ``block_scales`` arrays that
  should be stored in the checkpoint for later use by
  :class:`NF4QuantizedLoraLinear`.

  Args:
    weight: Float weight matrix of shape ``(in_features, out_features)``.
    block_size: Number of rows per quantisation block.  Must evenly
      divide ``in_features``.

  Returns:
    A tuple ``(indices, scales)`` where:

    * ``indices`` — ``uint8`` array of shape ``(in_features, out_features)``,
      each entry in ``[0, 15]``.
    * ``scales`` — ``float32`` array of shape ``(num_blocks, 1)``.
  """
  in_features, out_features = weight.shape
  if in_features % block_size != 0:
    raise ValueError(
        f'``in_features`` ({in_features}) must be divisible by '
        f'``block_size`` ({block_size}).'
    )

  num_blocks = in_features // block_size

  # 1.  Reshape to blocks: (num_blocks, block_size, out_features).
  blocks = weight.reshape((num_blocks, block_size, out_features))

  # 2.  Per-block absolute-maximum scale.  Keep dims for broadcasting.
  block_scales = jnp.max(
      jnp.abs(blocks), axis=(1, 2), keepdims=True
  )  # (num_blocks, 1, 1)
  block_scales = jnp.maximum(block_scales, 1e-8)  # guard against div-by-zero

  # 3.  Normalise each block to [-1, 1].
  normalized = blocks / block_scales  # (num_blocks, block_size, out_features)

  # 4.  Nearest-neighbour quantisation against the NF4 table.
  #     normalized[..., None]:  (num_blocks, block_size, out_features, 1)
  #     _NF4_LEVELS:            (16,)  → broadcast to last axis
  diff = jnp.abs(normalized[..., None] - _NF4_LEVELS)
  indices = jnp.argmin(diff, axis=-1).astype(jnp.uint8)
  # indices: (num_blocks, block_size, out_features)

  # 5.  Flatten back to the original shape.
  indices = indices.reshape((in_features, out_features))
  block_scales = block_scales.reshape((num_blocks, 1)).astype(jnp.float32)

  return indices, block_scales


# ===========================================================================
# NF4-quantized Einsum with LoRA
# ===========================================================================


class NF4QuantizedLoraEinsum(nn.Module):
  r"""Einsum with NF4-quantized frozen base weight and LoRA adapter.

  The base weight tensor :math:`W` of arbitrary shape is flattened to 1-D,
  partitioned into blocks of ``block_size`` elements, and each block is
  independently quantized to 4-bit NormalFloat.  This makes the module a
  drop-in replacement for a ``gemma4_layers.Einsum`` (or ``ClippedEinsum``)
  inside an attention block.

  At each forward pass the base weight is dequantised, the input is
  projected via the given einsum equation, and a LoRA correction is added:

  .. math::

      y = \text{einsum}(\text{eqn}, x, W_{\text{dequant}})
          + \frac{\alpha}{r} \cdot
            \text{einsum}(\text{lora\_eqn}, x, A, B)

  The base-weight parameters (``nf4_indices``, ``block_scales``) are
  **frozen**.  Only the LoRA matrices receive gradient updates.

  Attributes:
    weight_shape: Shape of the original Einsum weight tensor (e.g.
      ``(num_heads, features, key_size)`` for a Q-projection).
    rank: LoRA rank ``r``.
    alpha: LoRA scaling factor.
    block_size: Number of elements per NF4 quantisation block.  The total
      number of elements in the weight must be divisible by this value.
      Default 64.
    dtype: Computation dtype.  Default ``jnp.bfloat16``.
    lora_a_init: Initializer for the LoRA ``A`` matrix.  Default
      ``kaiming_uniform``.
    lora_b_init: Initializer for the LoRA ``B`` matrix.  Default ``zeros``.
  """

  _: dataclasses.KW_ONLY

  weight_shape: tuple[int, ...]

  # LoRA ----------------------------------------------------------------
  rank: int
  alpha: float

  # NF4 -----------------------------------------------------------------
  block_size: int = _DEFAULT_BLOCK_SIZE

  # Dtype / init --------------------------------------------------------
  dtype: jnp.dtype = jnp.bfloat16
  lora_a_init: nn.initializers.Initializer = nn.initializers.kaiming_uniform()
  lora_b_init: nn.initializers.Initializer = nn.initializers.zeros_init()

  # --------------------------------------------------------------------
  # Setup
  # --------------------------------------------------------------------

  def setup(self):
    """Validates dimensions and registers NF4 base-weight parameters."""
    total_elements = _prod(self.weight_shape)
    if total_elements % self.block_size != 0:
      raise ValueError(
          f'Total elements in weight_shape {self.weight_shape} '
          f'({total_elements}) must be divisible by '
          f'block_size ({self.block_size}).'
      )

    num_blocks = total_elements // self.block_size

    # --- Frozen NF4 base-weight parameters --------------------------------
    self._nf4_indices = self.param(
        'nf4_indices',
        nn.initializers.zeros_init(),
        self.weight_shape,
        jnp.uint8,
    )

    self._block_scales = self.param(
        'block_scales',
        nn.initializers.ones_init(),
        (num_blocks, 1),
        jnp.float32,
    )

  # --------------------------------------------------------------------
  # Dequantisation
  # --------------------------------------------------------------------

  def _dequantize_weight(self) -> jax.Array:
    """Dequantise the NF4 base weight to its original shape.

    Returns:
      A ``float32`` array of shape ``self.weight_shape``.
    """
    # 1.  Look up each index in the NF4 table.
    nf4_values = jnp.take(_NF4_LEVELS, self._nf4_indices.astype(jnp.int32))

    # 2.  Flatten → (num_blocks, block_size).
    total_elements = nf4_values.size
    num_blocks = total_elements // self.block_size
    flat = nf4_values.reshape((num_blocks, self.block_size))

    # 3.  Broadcast per-block scales: (num_blocks, block_size) * (num_blocks, 1).
    scaled = flat * self._block_scales

    # 4.  Reshape back to the original weight shape.
    return scaled.reshape(self.weight_shape)

  # --------------------------------------------------------------------
  # Forward pass
  # --------------------------------------------------------------------

  @nn.compact
  def __call__(self, eqn: str, x: jax.Array) -> jax.Array:
    """Forward pass.

    Args:
      eqn: Einsum equation string (e.g. ``'BTD,NDH->BTNH'``).
      x: Input array.

    Returns:
      Output array from the einsum operation with LoRA correction added.
    """
    x = x.astype(self.dtype)

    # ---- base path (frozen, NF4-dequantised) -------------------------
    weight = self._dequantize_weight().astype(self.dtype)
    base_out = jnp.einsum(eqn, x, weight)

    # ---- LoRA path (trainable) ---------------------------------------
    adapter = peft.LoRAEinsumAdapter(
        name='lora',
        rank=self.rank,
        dtype=self.dtype,
        einsum_str=eqn,
        shape=self.weight_shape,
    )
    scale = self.alpha / self.rank
    return base_out + adapter(x) * scale


# ===========================================================================
# Utility: convert a pre-trained Einsum weight → NF4 storage format
# ===========================================================================


def compute_nf4_einsum_indices_and_scales(
    weight: jax.Array,
    block_size: int = _DEFAULT_BLOCK_SIZE,
) -> tuple[jax.Array, jax.Array]:
  """Quantize an Einsum weight tensor (any shape) into NF4 format.

  This is a **one-shot pre-processing** helper for Einsum weights.  The
  weight is flattened, partitioned into blocks along the leading (flattened)
  dimension, and each block is independently quantized.

  Args:
    weight: Float weight tensor of arbitrary shape (e.g. ``(N, H, D)``).
    block_size: Number of elements per quantisation block.  The total
      number of elements must be divisible by ``block_size``.

  Returns:
    A tuple ``(indices, scales)`` where:

    * ``indices`` — ``uint8`` array of the same shape as ``weight``.
    * ``scales`` — ``float32`` array of shape ``(num_blocks, 1)``.
  """
  original_shape = weight.shape
  total_elements = _prod(original_shape)
  if total_elements % block_size != 0:
    raise ValueError(
        f'Total elements in weight shape {original_shape} '
        f'({total_elements}) must be divisible by '
        f'block_size ({block_size}).'
    )

  num_blocks = total_elements // block_size

  # 1.  Flatten and reshape to blocks: (num_blocks, block_size).
  flat = weight.reshape((num_blocks, block_size))

  # 2.  Per-block absolute-maximum scale.
  block_scales = jnp.max(
      jnp.abs(flat), axis=1, keepdims=True
  )  # (num_blocks, 1)
  block_scales = jnp.maximum(block_scales, 1e-8)

  # 3.  Normalise each block to [-1, 1].
  normalized = flat / block_scales  # (num_blocks, block_size)

  # 4.  Nearest-neighbour quantisation against the NF4 table.
  diff = jnp.abs(normalized[..., None] - _NF4_LEVELS)  # (num_blocks, block_size, 16)
  indices = jnp.argmin(diff, axis=-1).astype(jnp.uint8)  # (num_blocks, block_size)

  # 5.  Reshape indices back to the original weight shape.
  indices = indices.reshape(original_shape)
  block_scales = block_scales.astype(jnp.float32)

  return indices, block_scales


# ===========================================================================
# Internal helpers
# ===========================================================================


def _prod(shape: tuple[int, ...]) -> int:
  """Return the product of a tuple of integers."""
  result = 1
  for s in shape:
    result *= s
  return result
