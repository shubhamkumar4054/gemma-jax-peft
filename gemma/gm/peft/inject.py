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

"""PEFT injection for Gemma 4 models.

Provides two graph-rewrite entry points:

* ``inject_peft`` — wraps attention Einsum projections with float-LoRA
  adapters (standard LoRA with ``alpha / rank`` scaling).
* ``inject_qlora`` — wraps attention Einsum projections with NF4-quantized
  base weights and LoRA adapters (QLoRA-style weight-only quantization).
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
from typing import Any, Callable, Iterable

from etils import epy
from flax import linen as nn
from gemma import peft
from gemma.gm.nn.gemma4 import _layers as gemma4_layers
from gemma.gm.nn.gemma4 import _modules as gemma4_modules
from gemma.gm.peft.lora_layers import NF4QuantizedLoraEinsum
import jax
import jax.numpy as jnp
import numpy as np


# ===========================================================================
# Public entry point
# ===========================================================================


def inject_peft(
    model: nn.Module,
    *,
    rank: int,
    alpha: float,
    dtype: jnp.dtype = jnp.bfloat16,
) -> nn.Module:
  """Inject LoRA adapters into a Gemma 4 model's attention projections.

  Traverses the model's submodule tree and wraps every Einsum inside an
  ``Attention`` block with a LoRA adapter.  The adapter contribution is scaled
  by ``alpha / rank`` before being added to the base output.

  **Wrapping rules per attention block type:**

  * **LOCAL_SLIDING** — all three independent projections are wrapped:
    ``q_einsum``, ``kv_einsum``, ``attn_vec_einsum``.
  * **GLOBAL** (``k_eq_v=False``) — same as local: Q, joint-KV, O.
  * **GLOBAL** (``k_eq_v=True``) — K and V share a single weight
    (``k_einsum``).  Only the independent routes are wrapped:
    ``q_einsum``, ``k_einsum``, ``attn_vec_einsum``.  V inherits the LoRA
    correction through the shared K weight — no separate V adapter is created.

  Einsum layers *outside* of attention (FeedForward gating/linear,
  per-layer-input projections, …) are left unchanged.

  Args:
    model: A Gemma 4 model instance.
    rank: LoRA rank ``r``.
    alpha: LoRA scaling factor.  The adapter output is multiplied by
      ``alpha / rank``.
    dtype: LoRA parameter dtype.  Default ``jnp.bfloat16``.

  Returns:
    A wrapped ``nn.Module``.  On first ``__call__`` the interceptor runs
    during lazy ``setup()``, replacing the targeted Einsum submodules with
    their LoRA equivalents.  The returned module delegates attribute access
    to the original model so that ``.config``, ``.INFO``, ``init_cache``, …
    all work transparently.
  """

  def _wrapper_factory(module: nn.Module) -> nn.Module:
    return _ScaledLoRAEinsum(
        rank=rank,
        alpha=alpha,
        dtype=dtype,
        wrapped=module,
    )

  return _build_injected_model(model, _wrapper_factory)


def inject_qlora(
    model: nn.Module,
    *,
    rank: int,
    alpha: float,
    block_size: int = 64,
    dtype: jnp.dtype = jnp.bfloat16,
) -> nn.Module:
  """Inject NF4-quantized LoRA (QLoRA) into a Gemma 4 model's attention.

  Like :func:`inject_peft`, but replaces each attention Einsum with an
  :class:`NF4QuantizedLoraEinsum` whose **base weight is stored in 4-bit
  NormalFloat format** and dequantized on the fly.  A standard LoRA adapter
  supplies the trainable correction.

  The base-weight parameters (``nf4_indices``, ``block_scales``) are frozen.
  Only the LoRA matrices ``A`` and ``B`` receive gradient updates.

  Args:
    model: A Gemma 4 model instance.
    rank: LoRA rank ``r``.
    alpha: LoRA scaling factor.
    block_size: Number of elements per NF4 quantisation block.  The total
      number of elements in each Einsum weight must be divisible by this
      value.  Default 64.
    dtype: Computation dtype.  Default ``jnp.bfloat16``.

  Returns:
    A wrapped ``nn.Module`` with NF4-quantized attention projections.
  """

  def _wrapper_factory(module: nn.Module) -> nn.Module:
    return NF4QuantizedLoraEinsum(
        weight_shape=module.shape,
        rank=rank,
        alpha=alpha,
        block_size=block_size,
        dtype=dtype,
    )

  return _build_injected_model(model, _wrapper_factory)


# ===========================================================================
# Internal: shared model-wrapper builder
# ===========================================================================


def _build_injected_model(
    model: nn.Module,
    wrapper_factory: Callable[[nn.Module], nn.Module],
) -> nn.Module:
  """Build a ``_PeftModel`` that runs the interceptor with *wrapper_factory*."""
  interceptor = _AttentionEinsumInterceptor(
      wrapper_factory=wrapper_factory,
  )

  class _PeftModel(nn.Module):
    """Transparent wrapper that runs the interceptor during ``__call__``."""

    def __call__(self, *args, **kwargs):
      with interceptor:
        return model(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
      # Forward everything to the wrapped model.
      return getattr(model, name)

  return _PeftModel()  # pylint: disable=no-value-for-parameter


# ===========================================================================
# Interceptor — tracks module-tree context to identify attention Einsums
# ===========================================================================


class _AttentionEinsumInterceptor(epy.ContextManager):
  """Interceptor that selectively wraps Einsum modules inside Attention.

  Maintains a stack during ``__init__`` interception so that every Einsum
  can be linked to its enclosing Block and Attention, giving us the layer
  index, ``attn_type``, and ``k_eq_v`` needed to apply the wrapping rules.

  Caches replacement decisions by module ``id()`` (same strategy as
  ``peft.ModuleInterceptor``) to avoid infinite recursion.

  Attributes:
    _wrapper_factory: Callable ``(module) -> nn.Module`` that creates the
      replacement wrapper for each targeted Einsum.
  """

  def __init__(
      self,
      *,
      wrapper_factory: Callable[[nn.Module], nn.Module],
  ):
    self._wrapper_factory = wrapper_factory

    # --- mutable state (reset per context-manager entry) ---
    self._modules_to_replace: dict[int, _CachedReplace] = {}
    self._id_to_not_recurse_to_count: dict[int, int] = (
        collections.defaultdict(int)
    )

    # Stack of (layer_idx | None).  A non-None value means we are inside
    # a Block whose name was parsed as ``layer_{idx}``.
    self._layer_stack: list[int | None] = []

    # How many Einsum modules we've seen inside the *current* Attention.
    # Reset to 0 each time we enter a new Attention.
    self._attn_einsum_count: int = 0

    # The ``k_eq_v`` and ``attn_type`` of the current Attention.
    self._current_k_eq_v: bool = False
    self._current_attn_type: gemma4_modules.AttentionType | None = None

  # -- context-manager protocol -------------------------------------------

  def __contextmanager__(self) -> Iterable[None]:
    with nn.intercept_methods(self._intercept):
      yield

  # -- interception logic -------------------------------------------------

  def _intercept(
      self,
      next_fun: Callable[..., Any],
      args: tuple[Any, ...],
      kwargs: dict[str, Any],
      context: nn.module.InterceptorContext,
  ) -> Any:
    """Called by Flax for every method invocation on every submodule."""
    module = context.module
    origin_id = id(module)

    # --- track tree position (only during __init__) -----------------------
    if context.method_name == '__init__':
      self._track_context(module, kwargs)

    # --- cached replace-or-pass-through --------------------------------
    if origin_id not in self._modules_to_replace:
      self._modules_to_replace[origin_id] = _CachedReplace(
          original_module=module,
          replaced_module=self._maybe_wrap(module),
      )

    replacement = self._modules_to_replace[origin_id].replaced_module
    replaced_id = id(replacement)

    # Pop the stack frame *after* the module's __init__ has finished (or
    # when we know this was the last submodule of the enclosing Block).
    try:
      if replaced_id == origin_id:  # not replaced → run original __init__
        return next_fun(*args, **kwargs)
      else:
        # Replacement module — call its __init__ instead, skipping recursion.
        with self._do_not_recurse_in({replaced_id, origin_id}):
          return getattr(replacement, context.method_name)(*args, **kwargs)
    finally:
      if context.method_name == '__init__':
        self._pop_context(module, kwargs)

  # -- context tracking ---------------------------------------------------

  def _track_context(
      self,
      module: nn.Module,
      kwargs: dict[str, Any],
  ) -> None:
    """Push context when entering a Block or Attention."""
    if isinstance(module, gemma4_modules.Block):
      name = kwargs.get('name', '')
      if name.startswith('layer_'):
        layer_idx = int(name.split('_')[1])
        self._layer_stack.append(layer_idx)
      else:
        self._layer_stack.append(None)

    elif isinstance(module, gemma4_modules.Attention):
      # Reset Einsum counter for the new Attention scope.
      self._attn_einsum_count = 0
      self._current_k_eq_v = kwargs.get('k_eq_v', False)
      self._current_attn_type = kwargs.get('attn_type', None)

    elif isinstance(module, (gemma4_layers.Einsum, gemma4_layers.ClippedEinsum)):
      # Only count if we're inside an Attention (i.e. an Attention was
      # pushed but not yet popped).
      self._attn_einsum_count += 1

  def _pop_context(
      self,
      module: nn.Module,
      kwargs: dict[str, Any],
  ) -> None:
    """Pop context when leaving a Block."""
    if isinstance(module, gemma4_modules.Block):
      name = kwargs.get('name', '')
      if name.startswith('layer_'):
        if self._layer_stack:
          self._layer_stack.pop()

  # -- wrapping decision --------------------------------------------------

  def _maybe_wrap(self, module: nn.Module) -> nn.Module:
    """Return a LoRA-wrapped Einsum, or the original module."""
    # Only target the Gemma-4 Einsum types.
    if not isinstance(
        module, (gemma4_layers.Einsum, gemma4_layers.ClippedEinsum)
    ):
      return module

    # Must be inside a Block (layer_stack non-empty).
    if not self._layer_stack or self._layer_stack[-1] is None:
      return module

    # Einsum counter must be 1-3 (inside an Attention).  A count of 0 means
    # we haven't entered an Attention since the last reset — this Einsum
    # belongs to FeedForward or per-layer-input projections.
    if self._attn_einsum_count == 0:
      return module

    # Einsum creation order inside Attention.setup() is:
    #   1. attn_vec_einsum  (O-projection)
    #   2. q_einsum         (Q-projection)
    #   3. kv_einsum / k_einsum  (KV or K projection)
    # All three are wrapped unconditionally — the k_eq_v distinction is
    # handled naturally: when k_eq_v=True there is a single k_einsum
    # (position 3), and when k_eq_v=False there is a kv_einsum (also
    # position 3).  In both cases we wrap what exists.
    if 1 <= self._attn_einsum_count <= 3:
      return self._wrapper_factory(module)

    return module

  # -- recursion guard ----------------------------------------------------

  @contextlib.contextmanager
  def _do_not_recurse_in(self, ids: Iterable[int]) -> Iterable[None]:
    for id_ in ids:
      self._id_to_not_recurse_to_count[id_] += 1
    try:
      yield
    finally:
      for id_ in ids:
        self._id_to_not_recurse_to_count[id_] -= 1


# ===========================================================================
# LoRA Einsum wrapper with alpha/rank scaling
# ===========================================================================


class _ScaledLoRAEinsum(nn.Module):
  """LoRA wrapper around a Gemma-4 Einsum with ``alpha / rank`` scaling.

  Replaces::

      y = einsum(eqn, x, W)

  with::

      y = einsum(eqn, x, W) + einsum(lora_eqn, x, A, B) * (alpha / rank)

  where ``A`` and ``B`` are the low-rank factors and ``lora_eqn`` is the
  rank-decomposed version of the original einsum equation (computed by
  ``peft.LoRAEinsumAdapter``).

  Attributes:
    rank: LoRA rank.
    alpha: Scaling factor applied to the LoRA output.
    dtype: Parameter dtype for the LoRA weights.
    wrapped: The original Einsum module whose output is augmented.
  """

  _: dataclasses.KW_ONLY

  rank: int
  alpha: float
  dtype: np.dtype
  wrapped: nn.Module  # gemma4_layers.Einsum | gemma4_layers.ClippedEinsum

  @nn.compact
  def __call__(self, eqn: str, x: jax.Array) -> jax.Array:
    # Base path — original frozen projection.
    base_out = self.wrapped(eqn, x)

    # LoRA path — low-rank correction with alpha/rank scaling.
    adapter = peft.LoRAEinsumAdapter(
        name='lora',
        rank=self.rank,
        dtype=self.dtype,
        einsum_str=eqn,
        shape=self.wrapped.shape,
    )
    scale = self.alpha / self.rank
    return base_out + adapter(x) * scale


# ===========================================================================
# Helpers
# ===========================================================================


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CachedReplace:
  """Holds a replacement decision so ``id(original)`` is not reused."""
  # Keep a reference alive on the original module so the
  # ``id(original_module)`` is not recycled.
  original_module: nn.Module
  replaced_module: nn.Module
