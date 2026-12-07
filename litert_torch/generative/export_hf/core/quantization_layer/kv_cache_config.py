# Copyright 2026 The LiteRT Torch Authors.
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
# ==============================================================================
"""Torch-free KV cache quantization config parsing and scale loading.

Aligns with the v1 `"kv_cache"` manifest schema (`schema_version == 1`) so
static per-tensor INT8 KV cache quantization (`mode == "static"`) and future
dynamic rotated KV cache quantization (`mode == "dynamic"`, per-head Hadamard
rotation) share one forward-compatible `quantization_config["kv_cache"]` block.
"""

from collections.abc import Mapping
import json
from typing import Any

KV_CACHE_SCHEMA_VERSION = 1
MIN_KV_SCALE = 1e-6
VALID_PERCENTILES = frozenset({"p99_99", "p99_9", "mse", "max"})


def _stat_value(stats: Mapping[str, Any], percentile: str) -> float:
  """Extracts the requested percentile, mse_opt, or max magnitude."""
  if percentile == "max":
    if "max_abs" in stats:
      return float(stats["max_abs"])
    if "max" in stats:
      return float(stats["max"])
    raise KeyError("Expected 'max_abs' or 'max' in activation stats entry.")
  if percentile == "mse":
    if "mse_opt" in stats:
      return float(stats["mse_opt"])
    raise KeyError("Expected 'mse_opt' in activation stats entry.")
  if percentile not in stats:
    raise KeyError(f"Percentile {percentile!r} missing from activation stats.")
  return float(stats[percentile])


def parse_kv_cache_quant_config(
    kv_cfg: Mapping[str, Any] | None,
) -> dict[int, tuple[float, float]] | None:
  """Parses a `quantization_config["kv_cache"]` block for Converter V2 export.

  Supports v1 static symmetric per-tensor INT8 KV cache (`mode == "static"`).
  Fails closed with `NotImplementedError` for dynamic or rotated KV cache
  configs (`mode == "dynamic"` or non-`"none"` rotation) rather than silently
  exporting float KV caches.

  Args:
    kv_cfg: The `quantization_config["kv_cache"]` mapping, or `None`.

  Returns:
    Mapping of `{layer_idx: (k_scale, v_scale)}` for static INT8 KV, or `None`
    if KV cache quantization is disabled (`kv_cfg is None` or `mode == "none"`).

  Raises:
    NotImplementedError: If `kv_cfg` requests dynamic or rotated KV cache
      quantization not yet supported by LiteRT runtime lowering.
    ValueError: If `kv_cfg` has an invalid schema version, mode, bit-width, or
      missing layer scales.
  """
  if not kv_cfg:
    return None
  mode = str(kv_cfg.get("mode", "none")).strip().lower()
  if mode == "none":
    return None

  schema_version = kv_cfg.get("schema_version", KV_CACHE_SCHEMA_VERSION)
  if schema_version != KV_CACHE_SCHEMA_VERSION:
    raise ValueError(
        f"Unsupported kv_cache schema_version {schema_version!r}; expected"
        f" {KV_CACHE_SCHEMA_VERSION}."
    )

  rotation = kv_cfg.get("rotation") or {}
  if isinstance(rotation, Mapping):
    k_rot = str(rotation.get("k_type", "none")).strip().lower()
    v_rot = str(rotation.get("v_type", "none")).strip().lower()
    if k_rot != "none" or v_rot != "none":
      raise NotImplementedError(
          f"Rotated KV cache quantization (k_type={k_rot!r}, v_type={v_rot!r})"
          " is not yet supported by export_hf runtime lowering."
      )

  if mode == "dynamic":
    raise NotImplementedError(
        "Dynamic KV cache quantization (mode='dynamic') is not yet supported"
        " by export_hf runtime lowering."
    )
  if mode != "static":
    raise ValueError(
        f"Unsupported kv_cache mode {mode!r}; expected 'none', 'static', or"
        " 'dynamic'."
    )

  k_bits = int(kv_cfg.get("k_bits", 8))
  v_bits = int(kv_cfg.get("v_bits", 8))
  if k_bits != 8 or v_bits != 8:
    raise NotImplementedError(
        "Static KV cache quantization currently supports 8-bit K/V only; got"
        f" k_bits={k_bits}, v_bits={v_bits}."
    )

  layers = kv_cfg.get("layers")
  if not isinstance(layers, list) or not layers:
    raise ValueError(
        "Static kv_cache config must include a non-empty 'layers' list with"
        " 'layer_idx', 'k_scale', and 'v_scale'."
    )

  scales: dict[int, tuple[float, float]] = {}
  for entry in layers:
    if not isinstance(entry, Mapping):
      raise ValueError(f"Invalid kv_cache.layers entry: {entry!r}")
    layer_idx = int(entry["layer_idx"])
    if "k_scale" not in entry or "v_scale" not in entry:
      raise ValueError(
          f"Static kv_cache.layers[{layer_idx}] is missing 'k_scale' or"
          " 'v_scale'."
      )
    k_scale = float(entry["k_scale"])
    v_scale = float(entry["v_scale"])
    if k_scale <= 0.0 or v_scale <= 0.0:
      raise ValueError(
          f"Static kv_cache scales must be positive on layer {layer_idx}; got"
          f" ({k_scale}, {v_scale})."
      )
    scales[layer_idx] = (k_scale, v_scale)
  return scales


def load_kv_cache_scales(
    scales_json: str,
    percentile: str = "p99_99",
) -> dict[int, tuple[float, float]]:
  """Loads per-layer symmetric INT8 KV scales from a JSON file.

  Supports:
    - `calibrate_qsa_kv_int8` calibration JSON (`activation_stats` or `scales`),
      matching `patch_int8_kv_cache.load_scales`.
    - v1 `kv_cache` static manifest/config JSON (`mode == "static"`).

  Args:
    scales_json: Path to the calibration or v1 `kv_cache` JSON file.
    percentile: Statistic key to convert from `activation_stats` into an INT8
      scale (`val / 127.0`). Must be one of `p99_99`, `p99_9`, `mse`, or `max`.

  Returns:
    Mapping of `{layer_index: (scale_k, scale_v)}`.

  Raises:
    ValueError: If `percentile` is unsupported or the JSON schema is invalid.
  """
  if percentile not in VALID_PERCENTILES:
    raise ValueError(
        f"Unsupported percentile {percentile!r}; expected one of"
        f" {sorted(VALID_PERCENTILES)}."
    )

  with open(scales_json, "r", encoding="utf-8") as f:
    payload = json.load(f)

  if not isinstance(payload, Mapping):
    raise ValueError(
        f"Expected JSON object in {scales_json!r}, got"
        f" {type(payload).__name__}."
    )

  if "mode" in payload and "layers" in payload:
    parsed = parse_kv_cache_quant_config(payload)
    if parsed is None:
      raise ValueError(f"kv_cache config in {scales_json!r} is disabled.")
    return parsed

  scales: dict[int, tuple[float, float]] = {}
  if "activation_stats" in payload:
    for layer_key, layer_stats in payload["activation_stats"].items():
      layer_idx = int(layer_key)
      k_mag = _stat_value(layer_stats["k_post"], percentile)
      v_mag = _stat_value(layer_stats["v"], percentile)
      scales[layer_idx] = (
          max(k_mag / 127.0, MIN_KV_SCALE),
          max(v_mag / 127.0, MIN_KV_SCALE),
      )
  elif "scales" in payload:
    for layer_key, pair in payload["scales"].items():
      scales[int(layer_key)] = (float(pair[0]), float(pair[1]))
  else:
    raise ValueError(
        f"Unrecognized scales JSON format in {scales_json!r}; expected"
        " 'activation_stats', 'scales', or a v1 'kv_cache' config."
    )
  return scales


def build_static_kv_cache_config(
    scales: Mapping[int, tuple[float, float]],
    *,
    percentile: str | None = None,
) -> dict[str, Any]:
  """Builds a v1-aligned static INT8 `kv_cache` config block from scales."""
  block: dict[str, Any] = {
      "schema_version": KV_CACHE_SCHEMA_VERSION,
      "mode": "static",
      "scale_scheme": "symmetric_absmax",
      "k_bits": 8,
      "v_bits": 8,
      "group_size": None,
      "rotation": {
          "placement": "orthogonal_pair",
          "k_type": "none",
          "v_type": "none",
          "sign_generator": "none",
          "seed": 0,
          "fold_v_inverse_into_o_proj": False,
      },
      "layers": [
          {
              "layer_idx": int(layer_idx),
              "k_scale": float(k_scale),
              "v_scale": float(v_scale),
          }
          for layer_idx, (k_scale, v_scale) in sorted(scales.items())
      ],
  }
  if percentile is not None:
    block["percentile"] = percentile
  return block
