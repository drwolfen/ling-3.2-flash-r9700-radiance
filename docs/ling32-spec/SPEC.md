# Ling-3.2-flash-Uncensored-FP8 Technical Specification

Verified audit of metadata, modeling code, tokenizer, chat template, `edit.safetensors`, and tensor index in `/mnt/fast-storage/LLM-Models/Ling-3.2-flash-Uncensored-FP8/`.

> **Scope note on shards:** At audit time, the 54 weight shard files (`model-00001-of-00054.safetensors` .. `model-00054-of-00054.safetensors`) are not present on disk (`ling32_download.log` is 0 bytes). Tensor names, counts, and quantization pairing are verified directly from `model.safetensors.index.json`; `edit.safetensors` keys, shapes, dtypes, and scalar strengths are verified directly from its header and binary payload; module shapes and forward math are verified from `config.json` and `modeling_bailing_moe_v3_vl.py`.

---

## 1. Model Identity & Core Text Config

Source: `config.json`, `configuration_bailing_moe_v3_vl.py`, `model.safetensors.index.json`

| Field | Value | Source |
|---|---|---|
| Top-level `model_type` | `bailing_moe_v3_vl` | `config.json` |
| Architecture | `BailingMoeV3VLForConditionalGeneration` | `config.json` |
| Text `model_type` | `bailing_hybrid` | `config.json` |
| `dtype` / `tie_word_embeddings` | `bfloat16` / `false` | `config.json` |
| `vocab_size` | `157184` (base vocab `156891` + `288` added tokens = `157179` defined; padded to `157184`) | `config.json`, `tokenizer.json` |
| `hidden_size` | `4096` | `config.json` |
| `num_hidden_layers` | `72` (plus `1` MTP layer `72` in `model.safetensors.index.json`, total `73` layers) | `config.json`, `model.safetensors.index.json` |
| `intermediate_size` (dense layers 0..3) | `10240` | `config.json` |
| `first_k_dense_replace` | `4` | `config.json` |
| `layer_group_size` | `8` | `config.json` |
| `max_position_embeddings` | `262144` | `config.json` |
| `rms_norm_eps` | `1e-6` (`0.000001`) | `config.json` |
| `total_size` (index metadata) | `574,656,388,192` bytes (~535.19 GiB) | `model.safetensors.index.json` |
| Total tensors / shards | `214,358` tensors across `54` shards | `model.safetensors.index.json` |

### Attention & RoPE Parameters (`text_config`)
- `num_attention_heads = 64`, `num_key_value_heads = 64`
- **KDA (linear attention):** `head_dim = 128`, `short_conv_kernel_size = 4`, `linear_silu = true`, `no_kda_lora = true`, `use_kda_lora = false`, `kda_safe_gate = true`, `kda_lower_bound = -5`, `group_norm_size = 1`, `num_kv_heads_for_linear_attn = 0`.
- **MLA (softmax attention):** `q_lora_rank = 1536`, `kv_lora_rank = 512`, `qk_nope_head_dim = 128`, `qk_rope_head_dim = 64` (`qk_head_dim = 192`), `v_head_dim = 128`, `gated_attention_proj_granularity_type = "head_wise"`, `use_mla_nope = false`, `use_qk_norm = true`.
- **RoPE:** `rope_theta = 6000000`, `rotary_dim = 64`, `partial_rotary_factor = 0.5`, `mrope_section = [8, 12, 12]`.

### MoE Parameters (`text_config`)
- `num_experts = 512`, `moe_intermediate_size = 1280`
- `num_shared_experts = 1` (default from `BailingMoeV3Config.__init__`, omitted in `config.json`), `moe_shared_expert_intermediate_size = 1280`
- `num_experts_per_tok = 8`, `n_group = 8` (64 experts/group), `topk_group = 4`
- `score_function = "sigmoid"`, `moe_router_enable_expert_bias = true`, `norm_topk_prob = true`, `routed_scaling_factor = 2.5`, `router_dtype = "fp32"`

---

## 2. `rope_interleave` Default & Rotary Embedding Math

### `rope_interleave` Default Value
- `config.json` does **not** define `rope_interleave` in either top-level or `text_config`.
- `BailingMoeV3Config.__init__` (`configuration_bailing_moe_v3_vl.py:72, 136`) defaults to **`rope_interleave=True`**.
- In `BailingMoeV3MultiLatentAttention.forward` (`modeling_bailing_moe_v3_vl.py:1042-1045`), `if self.config.rope_interleave:` dispatches to `apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)`.

### `apply_rotary_pos_emb_interleave` vs `apply_rotary_pos_emb`

Both functions receive `q_rot` of shape `(b, 64, s, 64)`, `k_rot` of shape `(b, 1, s, 64)`, and `cos, sin` of shape `(b, s, 64)` where `cos = [cos(theta_0..31), cos(theta_0..31)]` and `sin = [sin(theta_0..31), sin(theta_0..31)]` from `BailingMoeV3VLRotaryEmbedding.forward` (`modeling_bailing_moe_v3_vl.py:249-253`). Both use `rotate_half(x) = cat((-x[..., d//2:], x[..., :d//2]), dim=-1)`.

1. **`apply_rotary_pos_emb_interleave`** (`modeling_bailing_moe_v3_vl.py:908-943`, active default):
   ```python
   cos = cos.unsqueeze(unsqueeze_dim)  # (b, 1, s, d) when unsqueeze_dim=1
   sin = sin.unsqueeze(unsqueeze_dim)
   q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
   k = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
   q_embed = (q * cos) + (rotate_half(q) * sin)
   k_embed = (k * cos) + (rotate_half(k) * sin)
   ```
   - `view(..., d // 2, 2).transpose(4, 3).reshape(...)` de-interleaves adjacent pairs `(x[2i], x[2i+1])` so indices `[0 : d//2]` hold all even channels `[x_0, x_2, ..., x_{d-2}]` and `[d//2 : d]` hold all odd channels `[x_1, x_3, ..., x_{d-1}]`.
   - `rotate_half` then pairs `(x_{2i}, x_{2i+1})` with angle `theta_i`:
     - `y_{even}[i] = x_{2i} * cos(theta_i) - x_{2i+1} * sin(theta_i)`
     - `y_{odd}[i]  = x_{2i+1} * cos(theta_i) + x_{2i} * sin(theta_i)`
   - Output stays in `[even_half, odd_half]` order (not re-interleaved back); dot products `q_embed · k_embed` are invariant because both `q_rot` and `k_rot` undergo the same permutation.

2. **`apply_rotary_pos_emb`** (`modeling_bailing_moe_v3_vl.py:300-332`, non-interleaved / NeoX-style):
   ```python
   rotary_dim = cos.shape[-1]
   q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
   k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
   q_embed = torch.cat([(q_rot * cos) + (rotate_half(q_rot) * sin), q_pass], dim=-1)
   k_embed = torch.cat([(k_rot * cos) + (rotate_half(k_rot) * sin), k_pass], dim=-1)
   ```
   - Does **not** perform the `(d//2, 2).transpose(4, 3)` permutation; pairs `(x_i, x_{i + d//2})` directly.
   - Note: Vision attention (`apply_rotary_pos_emb_vision`, lines `562-573`) uses non-interleaved half-split `rotate_half` in `float32`.

---

## 3. Complete Layer Map (Layers 0..72)

### Architectural Rules
- **Attention type** (`BailingMoeV3DecoderLayer.__init__`, `modeling_bailing_moe_v3_vl.py:1370-1375`):
  - **MLA (`BailingMoeV3MultiLatentAttention`)**: `(layer_idx + 1) % 8 == 0` or `layer_idx >= 72` -> layers `{7, 15, 23, 31, 39, 47, 55, 63, 71, 72}` (9 main + 1 MTP = **10 layers**).
  - **KDA (`BailingMoeV3KimiDeltaAttention`)**: all other layers in `0..71` -> **63 layers**.
- **MLP type** (`modeling_bailing_moe_v3_vl.py:1382-1386`):
  - **Dense (`BailingMoeV3MLP`, `intermediate_size=10240`)**: `layer_idx < 4` -> layers `0..3` (**4 layers**).
  - **Sparse MoE (`BailingMoeV3SparseMoeBlock`, 512 routed experts `1280` + 1 shared expert `1280`)**: layers `4..72` (**69 layers**: 68 main + 1 MTP).
- **`swiglu_limit=10`** (`config.json:74-95`):
  - `expert_swiglu_limit_list` and `share_expert_swiglu_limit_list` both specify `0` for layers `0..63` and `10` for layers `64..71` (length 72; layer 72 is not in the list).
  - Note: `modeling_bailing_moe_v3_vl.py` does **not** reference `swiglu` or read these lists; they are consumed by inference runtimes (e.g., SGLang).
- **`g_proj` quantization (`model.safetensors.index.json` + `config.json`)**:
  - **KDA layers (63 layers):** `attention.g_proj.weight` (`[8192, 4096]`) has `weight_scale_inv` -> **FP8**.
  - **Main MLA layers (9 layers: 7, 15, 23, 31, 39, 47, 55, 63, 71):** listed in `quantization_config.modules_to_not_convert`, no `weight_scale_inv` -> **BF16** (`[64, 4096]`).
  - **MTP layer 72 (MLA):** **not** in `modules_to_not_convert` and **has** `model.layers.72.attention.g_proj.weight_scale_inv` -> **FP8** (`[64, 4096]`).

### Layer-by-Layer Table (0..72)

| Layers | Count | Attn | MLP | `swiglu_limit` | `g_proj` | Tensors / layer | `edit.safetensors` |
|---|---:|---|---|---:|---|---:|---|
| `0..3` | 4 | KDA | Dense (`10240`) | `0` | FP8 | `27` | Unedited |
| `4..6` | 3 | KDA | MoE (`512+1`) | `0` | FP8 | `3101` | Unedited |
| `7` | 1 | MLA | MoE (`512+1`) | `0` | BF16 | `3095` | Unedited |
| `8..14, 16..22, 24..30, 32..38, 40..46, 48..54, 56..62` | 49 | KDA | MoE (`512+1`) | `0` | FP8 | `3101` | Edited (`o_proj`, `shared.down`, `experts.*.down`) |
| `15, 23, 31, 39, 47, 55, 63` | 7 | MLA | MoE (`512+1`) | `0` | BF16 | `3095` | Edited (`dense`, `shared.down`, `experts.*.down`) |
| `64..70` | 7 | KDA | MoE (`512+1`) | `10` | FP8 | `3101` | Unedited |
| `71` | 1 | MLA | MoE (`512+1`) | `10` | BF16 | `3095` | Unedited |
| `72` (MTP) | 1 | MLA | MoE (`512+1`) | N/A | FP8 | `3100` | Unedited |

### Per-Layer Tensor Signatures

1. **KDA + Dense (`0..3`, 27 tensors/layer):**
   - Norms (BF16): `input_layernorm.weight`, `post_attention_layernorm.weight`
   - KDA non-FP8: `attention.A_log`, `attention.dt_bias`, `attention.b_proj.weight`, `attention.o_norm.weight`, `attention.{q,k,v}_conv1d.weight`
   - KDA FP8 (`weight` + `weight_scale_inv`): `attention.{q_proj, k_proj, v_proj, f_proj, g_proj, o_proj}`
   - Dense MLP FP8 (`weight` + `weight_scale_inv`): `mlp.{gate_proj, up_proj, down_proj}`

2. **KDA + MoE (59 layers, 3,101 tensors/layer):**
   - Same 19 `attention.*` and 2 layer-norm tensors as above.
   - MoE non-FP8: `mlp.gate.weight`, `mlp.gate.expert_bias`.
   - Shared expert FP8 (`weight` + `weight_scale_inv`): `mlp.shared_experts.{gate_proj, up_proj, down_proj}` (6 tensors).
   - Routed experts FP8 (`weight` + `weight_scale_inv` for `i = 0..511`): `mlp.experts.{i}.{gate_proj, up_proj, down_proj}` (`512 * 6 = 3072` tensors).

3. **MLA + MoE (9 main layers: `7, 15, 23, 31, 39, 47, 55, 63, 71`, 3,095 tensors/layer):**
   - Norms (BF16): `input_layernorm.weight`, `post_attention_layernorm.weight`
   - MLA non-FP8: `attention.q_a_layernorm.weight`, `attention.kv_a_layernorm.weight`, `attention.g_proj.weight`
   - MLA FP8 (`weight` + `weight_scale_inv`): `attention.{q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, dense}` (10 tensors)
   - MoE (3,080 tensors): `mlp.gate.{weight, expert_bias}` + shared + 512 routed experts (same as above).

4. **Layer 72 MTP (`BailingMoeV3MTPLayer`, 3,100 tensors):**
   - **Config caveat:** `config.json` omits `num_nextn_predict_layers` (defaults to `0` in `BailingMoeV3Config`), while `model.safetensors.index.json` contains all 3,100 `model.layers.72.*` tensors across shards 2, 53, 54.
   - **Exact MTP-specific tensors (non-FP8):**
     - `model.layers.72.enorm.weight` (`[4096]`)
     - `model.layers.72.hnorm.weight` (`[4096]`)
     - `model.layers.72.eh_proj.weight` (`[4096, 8192]`, `bias=False`)
     - `model.layers.72.final_layernorm.weight` (`[4096]`)
   - **Layer norms (non-FP8):** `model.layers.72.input_layernorm.weight`, `model.layers.72.post_attention_layernorm.weight`
   - **MLA tensors (14 tensors):**
     - Non-FP8: `attention.q_a_layernorm.weight`, `attention.kv_a_layernorm.weight`
     - FP8 (`weight` + `weight_scale_inv`): `attention.{q_a_proj, q_b_proj, kv_a_proj_with_mqa, kv_b_proj, g_proj, dense}` (note `g_proj` IS FP8 here!)
   - **MoE tensors (3,080 tensors):** `mlp.gate.{weight, expert_bias}` (non-FP8), `mlp.shared_experts.{gate_proj, up_proj, down_proj}.{weight, weight_scale_inv}`, `mlp.experts.{0..511}.{gate_proj, up_proj, down_proj}.{weight, weight_scale_inv}`.
   - **Forward math** (`BailingMoeV3Model.forward:1801-1831` & `BailingMoeV3MTPLayer.forward:1308-1350`):
     ```python
     # In BailingMoeV3Model.forward (gated by `if mtp_layers and self.training:`):
     input_ids, _ = roll_tensor(input_ids, shifts=-1, dims=-1)  # shift left by 1, fill last with 0
     mtp_inputs_embeds = self.word_embeddings(input_ids)
     # Inside BailingMoeV3MTPLayer.forward(mtp_inputs_embeds, hidden_states, ...):
     # hidden_states enters after main model.norm
     input_embeds = self.enorm(input_embeds)
     hidden_states = self.hnorm(hidden_states)
     hidden_states = self.eh_proj(torch.cat([input_embeds, hidden_states], dim=-1))
     residual = hidden_states
     hidden_states = self.input_layernorm(hidden_states)
     hidden_states, _, present_key_value = self.attention(hidden_states=hidden_states, ...)
     hidden_states = residual + hidden_states
     residual = hidden_states
     hidden_states = self.post_attention_layernorm(hidden_states)
     hidden_states = self.mlp(hidden_states)  # tuple unpacks (hidden_states, router_logits)
     hidden_states = residual + hidden_states.to(residual.device)
     hidden_states = self.final_layernorm(hidden_states)
     ```

---

## 4. Vision Tower, `linear_proj`, Preprocessing & 3D MRoPE

### Exact Tensor Names & Architecture
- **Checkpoint prefixes (`model.safetensors.index.json`):** **`model.visual.*`** (`329` tensors, all in shard 1) and **`linear_proj.*`** (`4` tensors, all in shard 1). Both prefixes are in `modules_to_not_convert` (non-FP8).
- **Config (`vision_config` in `config.json`):** `model_type="qwen3_moe_vit"`, `depth=27`, `hidden_size=1152`, `intermediate_size=4304`, `num_heads=16` (`head_dim=72`), `hidden_act="gelu_pytorch_tanh"`, `in_channels=3`, `patch_size=16`, `spatial_merge_size=2`, `temporal_patch_size=2`, `out_hidden_size=4608`, `num_position_embeddings=2304`, `disable_merger_proj=true`, `deepstack_visual_indexes=[]`.

| Tensor Name (`model.safetensors.index.json`) | Derived Shape (`config.json` + `modeling_bailing_moe_v3_vl.py`) | Role |
|---|---|---|
| `model.visual.patch_embed.proj.weight` | `[1152, 3, 2, 16, 16]` | `Conv3d(3, 1152, k=(2,16,16), s=(2,16,16))` |
| `model.visual.patch_embed.proj.bias` | `[1152]` | Patch embed bias |
| `model.visual.pos_embed.weight` | `[2304, 1152]` | `48x48` learned 2D pos table (bilinearly interpolated) |
| `model.visual.blocks.{0..26}.norm1.{weight,bias}` | `[1152]` | `LayerNorm(1152, eps=1e-6)` |
| `model.visual.blocks.{0..26}.attn.qkv.{weight,bias}` | `[3456, 1152]`, `[3456]` | Fused QKV (`3 * 1152`) |
| `model.visual.blocks.{0..26}.attn.proj.{weight,bias}` | `[1152, 1152]`, `[1152]` | Attention output proj |
| `model.visual.blocks.{0..26}.norm2.{weight,bias}` | `[1152]` | `LayerNorm(1152, eps=1e-6)` |
| `model.visual.blocks.{0..26}.mlp.linear_fc1.{weight,bias}` | `[4304, 1152]`, `[4304]` | ViT MLP up (`gelu_pytorch_tanh`) |
| `model.visual.blocks.{0..26}.mlp.linear_fc2.{weight,bias}` | `[1152, 4304]`, `[1152]` | ViT MLP down |
| `model.visual.merger.norm.{weight,bias}` | `[1152]` | `LayerNorm(1152, eps=1e-6)` (`use_postshuffle_norm=False`; pre-merge norm) |
| `linear_proj.0.{weight,bias}` | `[4096, 4608]`, `[4096]` | Projector stage 0 (`1152 * 2^2 = 4608 -> 4096`) |
| *(no weights)* `linear_proj.1` | — | `nn.GELU()` |
| `linear_proj.2.{weight,bias}` | `[4096, 4096]`, `[4096]` | Projector stage 2 (`4096 -> 4096`) |

- **Vision forward notes:**
  - `merger` has `disable_merger_proj=True`, so `merger.linear_fc1` / `merger.linear_fc2` do not exist; `merger` normalizes in `1152`-dim then reshapes `2x2` spatial neighbors into `(-1, 4608)`.
  - Vision RoPE (`Qwen3VLMoeVisionRotaryEmbedding(dim=36, theta=10000.0)`) computes 2D `(row, col)` freqs in `2x2` merge block order (`rot_pos_emb`), concatenates `(emb, emb)` -> `72`-dim, and uses non-interleaved `rotate_half` in `float32` (`apply_rotary_pos_emb_vision`).
  - `BailingMoeV3VLForConditionalGeneration` owns `self.linear_proj` and passes `projector=self.linear_proj` into `self.model(...)`.

### Image Preprocessing (`image_processing_bailingmm2.py`, `preprocessor_config.json`)
- **Config parameters (`preprocessor_config.json`):**
  - `min_pixels = 4096`, `max_pixels = 4194304`, `patch_size = 16`, `temporal_patch_size = 2`, `merge_size = 2`
  - `image_mean = [0.48145466, 0.4578275, 0.40821073]`
  - `image_std = [0.26862954, 0.26130258, 0.27577711]`
  - `use_interleaved_frame_timestamp = true`
  - Defaults in `BailingMM2ImageProcessor`: `do_resize=True`, `resample=BICUBIC`, `do_rescale=True` (`1/255`), `do_normalize=True`, `do_convert_rgb=True`.
- **`smart_resize(height, width, factor=32, min_pixels=4096, max_pixels=4194304)`** (`factor = patch_size * merge_size = 32`):
  1. Raises `ValueError` if `max(height, width) / min(height, width) > 200`.
  2. `h_bar = round(height / 32) * 32`, `w_bar = round(width / 32) * 32`.
  3. If `h_bar * w_bar > max_pixels`: `beta = sqrt((height * width) / max_pixels)`, `h_bar = max(32, floor(height / beta / 32) * 32)`, `w_bar = max(32, floor(width / beta / 32) * 32)`.
  4. Else if `h_bar * w_bar < min_pixels`: `beta = sqrt(min_pixels / (height * width))`, `h_bar = ceil(height * beta / 32) * 32`, `w_bar = ceil(width * beta / 32) * 32`.
- **Patchification:**
  - Converts to RGB, resizes with `BICUBIC` to `(resized_height, resized_width)`, scales by `1/255`, normalizes with `(x - mean) / std`.
  - If frame count `T % 2 != 0` (e.g. single image `T=1`), repeats final frame so `T` is divisible by `temporal_patch_size=2` (`grid_t = T // 2`, `grid_h = resized_height // 16`, `grid_w = resized_width // 16`).
  - Reshapes to `(grid_t, 2, 3, grid_h//2, 2, 16, grid_w//2, 2, 16)`, permutes `(0, 3, 6, 4, 7, 2, 1, 5, 8)`, flattens to `(grid_t * grid_h * grid_w, 1536)`.
  - Emits `(grid_t * grid_h * grid_w) // 4` LLM placeholder tokens per image/video segment.

### 3D MRoPE (`[8, 12, 12]`) & `get_rope_index`
Source: `modeling_bailing_moe_v3_vl.py:203-289, 1887-2021`

- **Active `mrope_section`:** `text_config.mrope_section = [8, 12, 12]` (sum `= 32 = qk_rope_head_dim(64) // 2`). Note: `BailingMoeV3VLConfig` defaults top-level `mrope_section=[12, 10, 10]` when omitted, but `BailingMoeV3VLRotaryEmbedding` is instantiated inside `BailingMoeV3Model.__init__` using `config.text_config`, so `[8, 12, 12]` is active.
- **`get_rope_index` position ID assignment:**
  1. If `video_grid_thw` is passed, each video `(T, H, W)` is expanded into `T` entries of `(1, H, W)` (`repeat_interleave` along batch dim with `[:, 0] = 1`).
  2. Sequences are partitioned into contiguous runs by `mm_token_type_ids` (`0` = text, `1` = image, `2` = video).
  3. **Text run (length `L`):** all 3 coordinates `(T, H, W)` receive `arange(L) + current_pos`; `current_pos += L`.
  4. **Vision/video run (`grid_thw = (t, h, w)`, `temp_merge_size=1`, `spatial_merge_size=2`):**
     - `llm_grid_t = t`, `llm_grid_h = h // 2`, `llm_grid_w = w // 2`
     - `T` = `full((llm_grid_t * llm_grid_h * llm_grid_w,), current_pos)`
     - `H` = `arange(current_pos, current_pos + llm_grid_h).repeat_interleave(llm_grid_w * llm_grid_t)`
     - `W` = `arange(current_pos, current_pos + llm_grid_w).repeat(llm_grid_h * llm_grid_t)`
     - `current_pos += max(h, w) // 2`
  5. `rope_deltas = llm_positions.max() + 1 - len(current_input_ids)` (added to subsequent decode `position_ids`).
  6. Note `BailingMoeV3VLForConditionalGeneration._prepare_position_ids_for_generation` passes `[4, bs, seq]` (`[text_pos, T, H, W]`); `BailingMoeV3Model.forward` uses `position_ids[0]` for mask prep and `position_ids[1:]` for M-RoPE.
- **`apply_video_rope(cos, sin, [8, 12, 12])` frequency layout:**
  - `section = [m[0], m[1] + m[2]] * 2` reversed -> `[24, 8, 24, 8]` (total `64 = qk_rope_head_dim`).
  - Even chunks (`sec = 24`): interleave `H` (`cos[1]`) on even indices and `W` (`cos[2]`) on odd indices (`12` H + `12` W = `24` dims per half).
  - Odd chunks (`sec = 8`): contiguous block copy of `T` (`cos[0]`) for `8` dims per half.
  - Because `emb = cat((freqs, freqs), dim=-1)`, `[0:32]` and `[32:64]` have identical `(T, H, W)` slot allocation: `[0:24]` = 12×`(H,W)`, `[24:32]` = 8×`T`, `[32:56]` = 12×`(H,W)`, `[56:64]` = 8×`T`.

### Vision & Video Token IDs
Verified across `config.json` and `tokenizer.json`:

| Token String | Token ID | Config Keys |
|---|---:|---|
| `<|image_pad|>` | `157157` | `image_token_id`, `text_config.image_patch_token` |
| `<|vision_start|>` | `157158` | `vision_start_token_id`, `text_config.image_start_token` |
| `<|vision_end|>` | `157159` | `vision_end_token_id` |
| `<|video_pad|>` | `156909` | `video_token_id`, `text_config.video_patch_token` |
| `<|video_start|>` | `157160` | `video_start_token_id`, `text_config.video_start_token` |
| `<|video_end|>` | `157161` | `video_end_token_id` |

*(Note: `configuration_bailing_moe_v3_vl.py:209-212` has Qwen-era fallback defaults `151655/151656/151652/151653`, which are overridden by `config.json`.)*

---

## 5. Quantization Breakdown (`FP8` vs `BF16` vs `F32`) & `edit.safetensors`

### `model.safetensors.index.json` Tensor Breakdown
- **Quantization config (`config.json`):** `quant_method="fp8"`, `fmt="e4m3"`, `activation_scheme="dynamic"`, `weight_block_size=[128, 128]`.
- **Total keys in `model.safetensors.index.json`:** **`214,358`**
  - **`weight_scale_inv` tensors:** **`106,632`** (1:1 paired with FP8 weights; 0 orphan scales)
  - **FP8 `e4m3` weight tensors:** **`106,632`**
  - **Non-FP8 tensors (`BF16` / `F32`):** **`1,094`**

#### Complete FP8 Weight Tensor Breakdown (`106,632` weights + `106,632` `weight_scale_inv`)
| Tensor Pattern | Count | Notes |
|---|---:|---|
| `model.layers.*.attention.q_proj.weight` | 63 | KDA layers |
| `model.layers.*.attention.k_proj.weight` | 63 | KDA layers |
| `model.layers.*.attention.v_proj.weight` | 63 | KDA layers |
| `model.layers.*.attention.f_proj.weight` | 63 | KDA layers |
| `model.layers.*.attention.g_proj.weight` | 64 | 63 KDA layers + layer 72 MTP |
| `model.layers.*.attention.o_proj.weight` | 63 | KDA layers |
| `model.layers.*.attention.q_a_proj.weight` | 10 | 9 main MLA + layer 72 MTP |
| `model.layers.*.attention.q_b_proj.weight` | 10 | 9 main MLA + layer 72 MTP |
| `model.layers.*.attention.kv_a_proj_with_mqa.weight` | 10 | 9 main MLA + layer 72 MTP |
| `model.layers.*.attention.kv_b_proj.weight` | 10 | 9 main MLA + layer 72 MTP |
| `model.layers.*.attention.dense.weight` | 10 | 9 main MLA + layer 72 MTP |
| `model.layers.{0..3}.mlp.{gate_proj,up_proj,down_proj}.weight` | 12 | 4 dense layers × 3 |
| `model.layers.{4..72}.mlp.shared_experts.{gate_proj,up_proj,down_proj}.weight` | 207 | 69 MoE layers × 3 |
| `model.layers.{4..72}.mlp.experts.{0..511}.{gate_proj,up_proj,down_proj}.weight` | 105,984 | 69 MoE layers × 512 × 3 (`35,328` each) |

#### Complete Non-FP8 Tensor Breakdown (`1,094` tensors)
- **Covered by `quantization_config.modules_to_not_convert` (144 entries -> `543` tensors):**
  - `model.visual.*`: `329` tensors
  - `linear_proj.*`: `4` tensors
  - `model.word_embeddings.weight`: `1` tensor
  - `lm_head.weight`: `1` tensor
  - `model.layers.*.attention.b_proj.weight`: `63` tensors (all KDA layers)
  - `model.layers.*.attention.g_proj.weight`: `9` tensors (9 main MLA layers only)
  - `model.layers.{4..71}.mlp.gate.weight` + `expert_bias`: `136` tensors (`68 * 2`; note `model.layers.4..71.mlp.gate` is listed in `modules_to_not_convert`)
- **Not listed in `modules_to_not_convert`, yet unquantized (`551` tensors):**
  - `model.layers.{0..72}.input_layernorm.weight` (`73`), `post_attention_layernorm.weight` (`73`), `model.norm.weight` (`1`)
  - `model.layers.*.attention.q_a_layernorm.weight` (`10`), `kv_a_layernorm.weight` (`10`)
  - `model.layers.*.attention.{q,k,v}_conv1d.weight` (`63 × 3 = 189`), `o_norm.weight` (`63`), `A_log` (`63`), `dt_bias` (`63`)
  - `model.layers.72.{eh_proj, enorm, hnorm, final_layernorm}.weight` (`4`)
  - `model.layers.72.mlp.gate.{weight, expert_bias}` (`2`)
- **Exact dtype note (`BF16` vs `F32`):** Because the 54 `.safetensors` shards are not on disk, per-tensor `BF16` vs `F32` header dtypes could not be read from the shards directly. In `config.json` / `modeling_bailing_moe_v3_vl.py`: `dtype = "bfloat16"`, `router_dtype = "fp32"`, `BailingMoeV3KimiDeltaAttention` initializes `A_log` and `dt_bias` in `torch.float32`, and `edit.safetensors` uses `F32` exclusively.

### `edit.safetensors` Contents & Baking Status
Verified by direct header + binary read of `edit.safetensors` (`3.6 MB`):
- **`__metadata__`:**
  - `format`: `"W' = W - Q diag(s) Q^T W on the residual-stream (output) side of each writer"`
  - `attn`: `"layer l attention output projection (KDA o_proj or MLA dense)"`
  - `mlp`: `"layer l FFN output: dense down_proj (l<4) or all 512 routed experts down_proj + shared expert down_proj"`
  - `shared`: `"layer l shared expert down_proj only"`
- **Keys & shapes (`224` tensors total, covering layers `8..63` contiguously):**
  - `attn.{8..63}.Q`: `F32`, shape `[4096, 2]` (56 tensors) — rank-2 refusal basis covering thinking-off and thinking-on directions
  - `attn.{8..63}.s`: `F32`, shape `[2]` (56 tensors) — verified in binary as `[1.5, 1.5]` for all 56 layers
  - `mlp.{8..63}.Q`: `F32`, shape `[4096, 2]` (56 tensors)
  - `mlp.{8..63}.s`: `F32`, shape `[2]` (56 tensors) — verified in binary as `[1.5, 1.5]` for all 56 layers
- **Are the edits already baked into the 54 shards?**
  - **Yes, per `README.md` (lines 28–30, 72–83)** (shards not yet on disk to independently diff against stock): `OpenUncensored/Ling-3.2-flash-Uncensored` already baked `W' = W - 1.5 B B^T W` into the 54 FP8 shards across all `28,784` residual-writer tensors in layers `8..63` (`56` layers × `[1 attn output proj + 1 shared_experts.down_proj + 512 experts.*.down_proj] = 56 × 514 = 28,784`), dequantized to `fp32`, edited, and re-encoded into FP8 `e4m3` with 4 rounds of rounding-error feedback (raising block scales only where needed). All other tensors (layers `0..7`, `64..71`, layer `72` MTP, vision tower, embeddings, norms, routers) are stated to be byte-identical to `inclusionAI/Ling-3.2-flash`. `edit.safetensors` is included as a standalone artifact to inspect or re-apply the edit to stock weights.

---

## 6. Chat Template, Special Tags & Sampling Parameters

### Chat Template (`chat_template.jinja` vs `tokenizer_config.json`)
- **Role framing:**
  - System: `<role>SYSTEM</role>...<|role_end|>`
  - User: `<role>HUMAN</role>...<|role_end|>`
  - Assistant: `<role>ASSISTANT</role>\n<think>...</think>...<|role_end|>`
  - Tool response: `<role>OBSERVATION</role>\n<tool_response>\n...\n</tool_response><|role_end|>`
- **Thinking control & tags:**
  - Appends `'detailed thinking on'` (when `enable_thinking` is true) or `'detailed thinking off'` (when false) to the first `<role>SYSTEM</role>` block unless one of those strings is already present.
  - **Default discrepancy:** `chat_template.jinja:6` (and `README.md:94`) defaults `enable_thinking = true`, whereas the inline `chat_template` string in `tokenizer_config.json:24` defaults `enable_thinking = false`. Pass `enable_thinking` explicitly in `chat_template_kwargs` when determinism across loaders matters.
  - `preserve_thinking` defaults to `true`.
  - Thinking delimiters: `<think>` (`156903`) and `</think>` (`156904`). Generation prompt ends with `<role>ASSISTANT</role>\n<think>` when thinking is on, or `<role>ASSISTANT</role>\n<think></think>` when off.
  - Historical assistant turns retain `<think>...</think>` if `preserve_thinking` is true or after `last_query_index`; otherwise emitted as `<think></think>`.
- **Tool-call format & token IDs:**
  - Tool schemas injected in system message between `<tools>\n` and `\n</tools>` (one JSON object per line).
  - Assistant tool call output format:
    ```xml
    <tool_call>{function-name}
    <arg_key>{arg-key-1}</arg_key>
    <arg_value>{arg-value-1}</arg_value>
    </tool_call>
    ```
  - Tokenizer IDs (`tokenizer.json`): `<tool_call>=156896`, `</tool_call>=156897`, `<tool_response>=156898`, `</tool_response>=156899`, `<arg_key>=156905`, `</arg_key>=156906`, `<arg_value>=156907`, `</arg_value>=156908`, `<role>=157151`, `</role>=157152`, `<|role_end|>=156895`.
- **Vision placeholder format:**
  - Image: `<|vision_start|><|image_pad|><|vision_end|>` (prefixed with `'Picture N: '` if `add_vision_id` is true). `BailingMM2Processor._expand_image_tokens` replaces this with `<|vision_start|>` + `(prod(grid_thw)//4) * <|image_pad|>` + `<|vision_end|>\n`.
  - Video: `<|video_start|><|video_pad|><|video_end|>` (prefixed with `'Video N: '` if `add_vision_id` is true). With `use_interleaved_frame_timestamp=true` (`preprocessor_config.json`), `_expand_video_tokens` expands to per-frame `<{ts:.1f} seconds><|vision_start|>{H*W//4 * <|video_pad|>}<|vision_end|>` inside `<|video_start|>...<|video_end|>`.

### Sampling & Serving Parameters (`generation_config.json`, `README.md`)
- `do_sample`: `true`
- `temperature`: `1.0`
- `top_k`: `20`
- `top_p`: `0.95`
- `bos_token_id`: `156891` (`<|startoftext|>`)
- `eos_token_id`: `[156892, 156895]` (`<|endoftext|>`, `<|role_end|>`)
- `pad_token_id`: `156892` (`<|endoftext|>`)
- `README.md` SGLang reference: `python3 -m sglang.launch_server --model-path OpenUncensored/Ling-3.2-flash-Uncensored --tp 4 --trust-remote-code --reasoning-parser ling3 --tool-call-parser ling3` (eval `max_tokens`: `4096` thinking off, `8192` thinking on).
