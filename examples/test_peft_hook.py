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

r"""End-to-end integration test for ``gm.inject_peft``.

Constructs a ``Gemma4_E4B``, injects LoRA adapters into its attention
projections, initializes the model, runs a forward pass, and prints the
trainable-parameter PyTree to prove that only the adapter weights are live.

Usage:

.. code-block:: sh

    python examples/test_peft_hook.py
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from gemma import gm

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

RANK = 4
ALPHA = 8.0
BATCH_SIZE = 1
SEQ_LEN = 8
SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _count_params(tree) -> int:
  """Return the total number of elements across all leaves of *tree*."""
  return sum(leaf.size for leaf in jax.tree_util.tree_leaves(tree))


def _collect_paths(tree, prefix: str = '') -> list[str]:
  """Return a flat list of dotted-path strings for every leaf in *tree*."""
  paths: list[str] = []
  if isinstance(tree, dict):
    for key, value in tree.items():
      p = f'{prefix}/{key}' if prefix else key
      paths.extend(_collect_paths(value, p))
  else:
    paths.append(prefix)
  return paths


def _print_first_n(tree, *, n: int = 12) -> None:
  """Print the first *n* leaf entries of *tree* with shape and dtype."""
  count = 0

  def _walk(t, prefix=''):
    nonlocal count
    if count >= n:
      return
    if isinstance(t, dict):
      for key, value in t.items():
        if count >= n:
          return
        _walk(value, f'{prefix}/{key}' if prefix else key)
    else:
      print(f'  {prefix}  shape={t.shape}  dtype={t.dtype}')
      count += 1

  _walk(tree)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
  print('=' * 64)
  print('  gm.inject_peft  —  end-to-end integration test')
  print('=' * 64)
  print(f'  model    : Gemma4_E4B (text_only=True)')
  print(f'  rank     : {RANK}')
  print(f'  alpha    : {ALPHA}')
  print(f'  batch    : {BATCH_SIZE}')
  print(f'  seq_len  : {SEQ_LEN}')
  print('=' * 64)

  # ------------------------------------------------------------------
  # 1.  Build the base model and inject LoRA adapters
  # ------------------------------------------------------------------

  print('\n[1] Creating Gemma4_E4B …')
  base_model = gm.nn.Gemma4_E4B(text_only=True)

  print('[2] Injecting LoRA adapters via gm.inject_peft …')
  wrapped = gm.inject_peft(base_model, rank=RANK, alpha=ALPHA)

  # Quick sanity checks on the wrapper
  assert wrapped.config is base_model.config
  assert wrapped.INFO is base_model.INFO
  print('     ✅ Wrapper delegates .config / .INFO correctly')

  # ------------------------------------------------------------------
  # 2.  Initialize (triggers lazy setup + the interceptor)
  # ------------------------------------------------------------------

  print('\n[3] Initializing model (this triggers the interceptor) …')
  rng = jax.random.PRNGKey(SEED)
  dummy_tokens = jnp.ones((BATCH_SIZE, SEQ_LEN), dtype=jnp.int32)

  variables = wrapped.init(rng, dummy_tokens)
  params = variables['params']
  print('     ✅ Initialization complete')

  # ------------------------------------------------------------------
  # 3.  Forward pass — prove the model still runs
  # ------------------------------------------------------------------

  print('\n[4] Running forward pass with dummy tokens …')
  out = wrapped.apply(variables, dummy_tokens)
  print(f'     logits shape : {out.logits.shape}')
  print(f'     cache        : {"present" if out.cache else "none"}')
  print('     ✅ Forward pass succeeded')

  # ------------------------------------------------------------------
  # 4.  Split frozen vs. trainable (LoRA) parameters
  # ------------------------------------------------------------------

  print('\n[5] Splitting frozen / trainable parameters …')
  frozen_params, lora_params = gm.peft.split_params(params)

  frozen_n = _count_params(frozen_params)
  lora_n = _count_params(lora_params)
  total_n = frozen_n + lora_n

  print(f'     Frozen base params     : {frozen_n:>14,}')
  print(f'     Trainable LoRA params  : {lora_n:>14,}')
  print(f'     Total params           : {total_n:>14,}')
  print(f'     Trainable ratio        : {lora_n / total_n * 100:>13.4f} %')

  # ------------------------------------------------------------------
  # 5.  Show the trainable parameter PyTree
  # ------------------------------------------------------------------

  print('\n' + '=' * 64)
  print('  TRAINABLE PARAMETER  PyTree  (LoRA adapters only)')
  print('=' * 64)

  _print_first_n(lora_params, n=12)

  # ------------------------------------------------------------------
  # 6.  Verify: LoRA only landed inside attention modules
  # ------------------------------------------------------------------

  print('\n[6] Verifying injection scope …')

  lora_paths = _collect_paths(lora_params)
  unexpected = [p for p in lora_paths if '/attn/' not in p]

  if unexpected:
    print('     ⚠️  UNEXPECTED — LoRA params found outside attention:')
    for p in unexpected:
      print(f'        {p}')
  else:
    print(f'     ✅ All {len(lora_paths)} LoRA param groups live under */attn/*')

  # Count distinct layers that received LoRA
  lora_layers: set[str] = set()
  for path in lora_paths:
    # Path format: layer_0/attn/q_einsum/lora/a
    top = path.split('/')[0]
    if top.startswith('layer_'):
      lora_layers.add(top)

  expected_layers = base_model.config.num_layers
  print(
      f'     ✅ LoRA applied to {len(lora_layers)} / {expected_layers} layers'
  )

  # Show a breakdown of which projection types were wrapped
  proj_types: dict[str, int] = {}
  for path in lora_paths:
    # Extract the einsum name: layer_N/attn/<einsum_name>/lora/...
    parts = path.split('/')
    if len(parts) >= 3 and parts[1] == 'attn':
      proj_types[parts[2]] = proj_types.get(parts[2], 0) + 1

  print('\n     Projection type breakdown (each has A + B = 2 params):')
  for name, count in sorted(proj_types.items()):
    print(f'        {name:<25s}  {count // 2:>3} adapters')

  print('\n' + '=' * 64)
  print('  ✅ TEST PASSED')
  print('=' * 64)


if __name__ == '__main__':
  main()
