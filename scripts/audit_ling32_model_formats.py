#!/usr/bin/env python3
"""Audit weight formats, counts, sizes, alignment, and gfx1201 mapping of a .rad container.

Pure Python binary parser matching abi/rad_format.h and abi/rad_encoding.h.
Reads only the header and metadata/directory/encoding/plane tables (not the data blob).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any

DEFAULT_RAD_PATH = "/mnt/fast-storage/Ling-3.2-flash-Uncensored-rad/ling-3.2-flash-uncensored-iq8rkda-w4nl64.rad"
DEFAULT_OUT_PATH = "/tmp/ling32_format_audit.json"

RAD_MAGIC = 0x31444152  # "RAD1" little-endian
RAD_FORMAT_VER = 2

RAD_ALIGN_POOL = 2 * 1024 * 1024
RAD_ALIGN_UNIT = 4096
RAD_ALIGN_SUB = 256

RAD_ENC_MAX_PLANES = 8
RAD_ENC_STR = 24
RAD_PLANE_TILED = 0
RAD_PLANE_TABLE = 1

RAD_P_INT = 1
RAD_P_STR = 2
RAD_KV_F64 = 100

DTYPE_NAMES = {
    0: "invalid",
    1: "f32",
    2: "f16",
    3: "bf16",
    4: "fp8_e4m3",
    5: "fp8_e5m2",
    8: "i8",
    9: "u8",
    10: "i16",
    11: "i32",
    12: "i64",
    13: "u32",
    14: "bool",
    16: "i4",
    17: "i2",
    18: "fp4_e2m1",
    19: "u4",
    20: "u2",
    21: "e8m0",
    22: "u1",
    23: "i3",
    24: "u3",
    25: "i5",
    26: "u5",
    27: "i6",
    28: "u6",
    29: "i7",
    30: "u7",
    31: "u9",
    32: "u10",
    33: "u11",
    34: "u12",
    35: "fp6_e2m3",
    36: "fp6_e3m2",
    37: "u16",
    38: "i4r",
    39: "i6r",
}

HEADER_STRUCT = struct.Struct("<II30Q")
KV_STRUCT = struct.Struct("<QIIQ")
ENTRY_STRUCT = struct.Struct("<QQQII6qiiiIQQQ2Q")
PLANE_STRUCT = struct.Struct("<QQ")
ENC_HEAD_STRUCT = struct.Struct("<24s24sii")
ENC_PLANE_STRUCT = struct.Struct("<24sIIqqqq")
ENC_SIZE = ENC_HEAD_STRUCT.size + RAD_ENC_MAX_PLANES * ENC_PLANE_STRUCT.size  # 568 bytes

assert HEADER_STRUCT.size == 248
assert KV_STRUCT.size == 24
assert ENTRY_STRUCT.size == 136
assert PLANE_STRUCT.size == 16
assert ENC_SIZE == 568


def dtype_name(dt: int) -> str:
    if dt in DTYPE_NAMES:
        return DTYPE_NAMES[dt]
    return "plugin-private" if dt >= 256 else f"unknown({dt})"


def cstr_fixed(raw: bytes) -> str:
    idx = raw.find(b"\x00")
    if idx >= 0:
        raw = raw[:idx]
    return raw.decode("utf-8", errors="replace")


def read_str_at(str_blob: bytes, off: int) -> str:
    if off >= len(str_blob):
        return ""
    end = str_blob.find(b"\x00", off)
    if end < 0:
        end = len(str_blob)
    return str_blob[off:end].decode("utf-8", errors="replace")


def role_in_chain(role: str, base: str) -> bool:
    if not role.startswith(base):
        return False
    rest = role[len(base):]
    if not rest:
        return True
    if not rest.startswith("."):
        return False
    suffix = rest[1:]
    return suffix.isdigit() and int(suffix) > 0


def format_plane_shape(p: dict[str, Any]) -> str:
    if p["kind"] == RAD_PLANE_TABLE:
        return f"{{{p['extent'][0]}x{p['extent'][1]}}}"
    r = str(p["block"][0]) if p["block"][0] > 0 else "*"
    c = str(p["block"][1]) if p["block"][1] > 0 else "*"
    return f"[{r}x{c}]"


def format_encoding(enc: dict[str, Any]) -> str:
    planes = enc["planes"]
    if not planes:
        return "(none)"
    scheme = enc["scheme"]
    transform = enc["transform"]

    if scheme == "plain" and len(planes) == 1:
        out = dtype_name(planes[0]["dtype"])
    else:
        simple = (
            scheme == "affine"
            and planes[0]["block"][1] == 1
            and all(
                role_in_chain(p["role"], "scale") or p["role"] == "zero" or p["role"].startswith("t.")
                for p in planes[1:]
            )
        )
        scale_planes = [p for p in planes[1:] if role_in_chain(p["role"], "scale")]
        expected_scales = ["scale" if i == 0 else f"scale.{i}" for i in range(len(scale_planes))]
        if simple and scale_planes and [p["role"] for p in scale_planes] == expected_scales:
            parts = [dtype_name(planes[0]["dtype"])]
            for sp in scale_planes:
                parts.append(f"*{dtype_name(sp['dtype'])}{format_plane_shape(sp)}")
            zero_planes = [p for p in planes[1:] if p["role"] == "zero"]
            for zp in zero_planes:
                parts.append(f"-{dtype_name(zp['dtype'])}{format_plane_shape(zp)}")
            out = "".join(parts)
        else:
            p_strs = [
                f"{p['role']}={dtype_name(p['dtype'])}{format_plane_shape(p)}"
                for p in planes
            ]
            out = f"{scheme}:" + ",".join(p_strs)

    if transform:
        out += f"/{transform}"
    return out


def classify_encoding(enc: dict[str, Any], canonical: str) -> str:
    scheme = enc["scheme"]
    transform = enc["transform"]
    planes = enc["planes"]
    roles = {p["role"]: p for p in planes}

    if scheme == "plain" and len(planes) == 1:
        return dtype_name(planes[0]["dtype"]).upper()

    if (
        scheme == "affine"
        and transform == "fwht128"
        and roles.get("codes", {}).get("dtype") == 19  # u4
        and roles.get("scale", {}).get("dtype") == 4   # fp8_e4m3
        and roles.get("scale", {}).get("block") == [1, 64]
        and "table" in roles
        and roles["table"].get("extent") == [1, 16]
    ):
        return "w4nl64 (u4 codes + fp8_e4m3 [1x64] scales + f32[*] scale.1 + w4nl{1x16} / fwht128)"

    if (
        scheme == "affine"
        and transform.startswith("fwht")
        and roles.get("codes", {}).get("dtype") == 8  # i8
    ):
        blk = roles.get("scale", {}).get("block", [])
        s_dt = dtype_name(roles.get("scale", {}).get("dtype", 0))
        if "scale.1" in roles:
            s1_dt = dtype_name(roles["scale.1"]["dtype"])
            return f"iq8r (i8 Hadamard {transform}, {s_dt} {blk} + {s1_dt} scale.1)"
        return f"iq8r (i8 Hadamard {transform}, {s_dt} {blk})"

    return f"{scheme} ({canonical})"


def gfx1201_mapping_for_family(family: str) -> dict[str, Any]:
    if family.startswith("w4nl64"):
        return {
            "family": family,
            "target_arch": "gfx1201 (RDNA4 / Wave32)",
            "kernel_family": "libr4d::moe_gemm_w4a8 / moe_gemm_w4a8i8 (dtypes w4nl64a8h / w4nl64a8i8h)",
            "activation_transform": "Wave32 r4d_fwht_wave<128> fused into producer (had_quant_act_i8g / gated_had_quant_i8g / hc_read)",
            "hardware_path": (
                "Resident experts unpack 4-bit w4nl codes via LDS LUT + FP8 E4M3 1x64 scales "
                "(under fixed 2^-13 scale.1) into RDNA4 Wave32 WMMA tensor units; "
                "non-resident routed experts spill to Dual-NUMA AVX-512BW CPU-TAIL"
            ),
            "relayout_at_load": True,
        }
    if family.startswith("iq8r"):
        return {
            "family": family,
            "target_arch": "gfx1201 (RDNA4 / Wave32)",
            "kernel_family": "libr4d::gemm_iq8r_nt_m16, gemm_iq8r_tiled, gemm_iq8r_multi_m16",
            "activation_transform": (
                "Wave32 fwht128 fused producers (had_quant_act_iq8r, rmsnorm_had_quant_iq8r, "
                "gated_had_quant_iq8r, gate_had_quant_iq8r, ar_rmsnorm_had_quant_iq8r, "
                "gdn_gated_rmsnorm_had_quant_iq8r)"
            ),
            "hardware_path": (
                "Native RDNA4 Wave32 INT8 WMMA (i8 x i8 -> i32 -> bf16 out) with per-256 or per-128 "
                "dequant scales; zero-LDS KDA/MLA/dense projections resident in VRAM"
            ),
            "relayout_at_load": True,
        }
    if family == "BF16":
        return {
            "family": family,
            "target_arch": "gfx1201 (RDNA4 / Wave32)",
            "kernel_family": "libr4d BF16 GEMM / FlashMLA / embed / router / linear projections",
            "activation_transform": "none",
            "hardware_path": "Native RDNA4 Wave32 BF16 WMMA / VALU instructions (no weight dequant)",
            "relayout_at_load": False,
        }
    if family == "F32":
        return {
            "family": family,
            "target_arch": "gfx1201 (RDNA4 / Wave32)",
            "kernel_family": "libr4d norms / KDA state decay / router gates (rmsnorm, gdn_*, moe_router)",
            "activation_transform": "none",
            "hardware_path": "Native RDNA4 Wave32 FP32 VALU / DPP reductions",
            "relayout_at_load": False,
        }
    return {
        "family": family,
        "target_arch": "gfx1201 (RDNA4 / Wave32)",
        "kernel_family": "libr4d / libgeneric fallback",
        "activation_transform": "none",
        "hardware_path": "Standard container plane path",
        "relayout_at_load": False,
    }


def human_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def parse_rad_container(rad_path: Path) -> dict[str, Any]:
    file_size = rad_path.stat().st_size
    with rad_path.open("rb") as f:
        hdr_raw = f.read(HEADER_STRUCT.size)
        if len(hdr_raw) < HEADER_STRUCT.size:
            raise ValueError(f"{rad_path}: truncated header ({len(hdr_raw)} bytes)")
        hdr_vals = HEADER_STRUCT.unpack(hdr_raw)
        magic, version = hdr_vals[0], hdr_vals[1]
        if magic != RAD_MAGIC:
            raise ValueError(f"{rad_path}: bad magic 0x{magic:08x}, expected 0x{RAD_MAGIC:08x}")
        if version != RAD_FORMAT_VER:
            raise ValueError(f"{rad_path}: bad version {version}, expected {RAD_FORMAT_VER}")

        hdr = {
            "magic": f"0x{magic:08x}",
            "version": version,
            "file_bytes": hdr_vals[2],
            "arch_id_off": hdr_vals[3],
            "model_name_off": hdr_vals[4],
            "quant_off": hdr_vals[5],
            "recipe_off": hdr_vals[6],
            "created_by_off": hdr_vals[7],
            "str_off": hdr_vals[8],
            "str_bytes": hdr_vals[9],
            "meta_off": hdr_vals[10],
            "meta_count": hdr_vals[11],
            "dir_off": hdr_vals[12],
            "dir_count": hdr_vals[13],
            "plane_off": hdr_vals[14],
            "plane_count": hdr_vals[15],
            "enc_off": hdr_vals[16],
            "enc_count": hdr_vals[17],
            "vocab_off": hdr_vals[18],
            "vocab_bytes": hdr_vals[19],
            "prof_off": hdr_vals[20],
            "prof_count": hdr_vals[21],
            "data_off": hdr_vals[22],
            "data_bytes": hdr_vals[23],
            "aux_vocab_off": hdr_vals[24],
            "aux_vocab_bytes": hdr_vals[25],
        }

        def read_section(off: int, size: int) -> bytes:
            if size == 0:
                return b""
            if off + size > file_size:
                raise ValueError(f"section [{off}..{off + size}] exceeds file size {file_size}")
            f.seek(off)
            buf = f.read(size)
            if len(buf) != size:
                raise ValueError(f"short read at {off}: got {len(buf)} of {size}")
            return buf

        str_blob = read_section(hdr["str_off"], hdr["str_bytes"])
        kv_blob = read_section(hdr["meta_off"], hdr["meta_count"] * KV_STRUCT.size)
        enc_blob = read_section(hdr["enc_off"], hdr["enc_count"] * ENC_SIZE)
        dir_blob = read_section(hdr["dir_off"], hdr["dir_count"] * ENTRY_STRUCT.size)
        plane_blob = read_section(hdr["plane_off"], hdr["plane_count"] * PLANE_STRUCT.size)

    # Parse metadata KVs
    metadata: dict[str, Any] = {}
    for i in range(hdr["meta_count"]):
        k_off, k_type, _pad, v_bits = KV_STRUCT.unpack_from(kv_blob, i * KV_STRUCT.size)
        key = read_str_at(str_blob, k_off)
        if k_type == RAD_P_INT:
            metadata[key] = struct.unpack("<q", struct.pack("<Q", v_bits))[0]
        elif k_type == RAD_KV_F64:
            metadata[key] = struct.unpack("<d", struct.pack("<Q", v_bits))[0]
        elif k_type == RAD_P_STR:
            metadata[key] = read_str_at(str_blob, v_bits)
        else:
            metadata[key] = f"(type={k_type}, raw={v_bits})"

    # Parse encodings
    encodings: list[dict[str, Any]] = []
    for i in range(hdr["enc_count"]):
        base = i * ENC_SIZE
        scheme_b, transform_b, n_planes, _res = ENC_HEAD_STRUCT.unpack_from(enc_blob, base)
        planes = []
        for k in range(max(0, min(n_planes, RAD_ENC_MAX_PLANES))):
            p_off = base + ENC_HEAD_STRUCT.size + k * ENC_PLANE_STRUCT.size
            role_b, dt, kind, b0, b1, e0, e1 = ENC_PLANE_STRUCT.unpack_from(enc_blob, p_off)
            planes.append({
                "role": cstr_fixed(role_b),
                "dtype": dt,
                "dtype_name": dtype_name(dt),
                "kind": "TABLE" if kind == RAD_PLANE_TABLE else "TILED",
                "kind_id": kind,
                "block": [b0, b1],
                "extent": [e0, e1],
            })
        # Restore numeric kind for format_encoding helper
        enc_raw = {
            "scheme": cstr_fixed(scheme_b),
            "transform": cstr_fixed(transform_b),
            "planes": [
                {
                    "role": p["role"],
                    "dtype": p["dtype"],
                    "dtype_name": p["dtype_name"],
                    "kind": p["kind_id"],
                    "block": p["block"],
                    "extent": p["extent"],
                }
                for p in planes
            ],
        }
        canonical = format_encoding(enc_raw)
        family = classify_encoding(enc_raw, canonical)
        encodings.append({
            "index": i,
            "scheme": enc_raw["scheme"],
            "transform": enc_raw["transform"],
            "canonical": canonical,
            "family": family,
            "planes": planes,
        })

    # Parse planes table
    plane_entries: list[tuple[int, int]] = []
    for i in range(hdr["plane_count"]):
        poff, pbytes = PLANE_STRUCT.unpack_from(plane_blob, i * PLANE_STRUCT.size)
        plane_entries.append((poff, pbytes))

    # Parse directory entries and aggregate
    by_encoding: dict[str, dict[str, Any]] = {}
    by_family: dict[str, dict[str, Any]] = {}
    plane_dtype_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"plane_count": 0, "bytes": 0})

    entry_align_64 = 0
    entry_align_256 = 0
    entry_align_4096 = 0
    entry_misaligned_4096: list[dict[str, Any]] = []

    plane_align_64 = 0
    plane_align_256 = 0
    plane_align_4096 = 0
    plane_misaligned_256: list[dict[str, Any]] = []

    total_entry_bytes = 0
    total_plane_bytes = 0
    routed_expert_weights = 0
    non_expert_weights = 0

    for i in range(hdr["dir_count"]):
        (
            name_off,
            quant_off,
            opts_off,
            enc_idx,
            rank,
            s0, s1, s2, s3, s4, s5,
            layer,
            expert,
            slot,
            n_planes,
            plane_first,
            offset,
            ebytes,
            _r0,
            _r1,
        ) = ENTRY_STRUCT.unpack_from(dir_blob, i * ENTRY_STRUCT.size)

        w_name = read_str_at(str_blob, name_off)
        w_quant = read_str_at(str_blob, quant_off)
        enc_info = encodings[enc_idx]
        canonical = enc_info["canonical"]
        family = enc_info["family"]

        total_entry_bytes += ebytes
        if expert >= 0:
            routed_expert_weights += 1
        else:
            non_expert_weights += 1

        if offset % 64 == 0:
            entry_align_64 += 1
        if offset % 256 == 0:
            entry_align_256 += 1
        if offset % 4096 == 0:
            entry_align_4096 += 1
        elif len(entry_misaligned_4096) < 10:
            entry_misaligned_4096.append({"name": w_name, "offset": offset, "mod_4096": offset % 4096})

        if canonical not in by_encoding:
            by_encoding[canonical] = {
                "canonical": canonical,
                "family": family,
                "scheme": enc_info["scheme"],
                "transform": enc_info["transform"],
                "weight_count": 0,
                "routed_expert_weights": 0,
                "non_expert_weights": 0,
                "entry_bytes": 0,
                "plane_bytes": 0,
                "plane_breakdown": [
                    {
                        "role": p["role"],
                        "dtype": p["dtype_name"],
                        "kind": p["kind"],
                        "block": p["block"],
                        "extent": p["extent"],
                        "bytes": 0,
                    }
                    for p in enc_info["planes"]
                ],
                "sample_weights": [],
            }
        eb = by_encoding[canonical]
        eb["weight_count"] += 1
        if expert >= 0:
            eb["routed_expert_weights"] += 1
        else:
            eb["non_expert_weights"] += 1
        eb["entry_bytes"] += ebytes
        if len(eb["sample_weights"]) < 4:
            eb["sample_weights"].append({
                "name": w_name,
                "shape": [s0, s1, s2, s3, s4, s5][:rank],
                "quantizer": w_quant or "checkpoint",
                "offset": offset,
                "bytes": ebytes,
            })

        if family not in by_family:
            by_family[family] = {
                "family": family,
                "weight_count": 0,
                "routed_expert_weights": 0,
                "non_expert_weights": 0,
                "entry_bytes": 0,
                "plane_bytes": 0,
            }
        fb = by_family[family]
        fb["weight_count"] += 1
        if expert >= 0:
            fb["routed_expert_weights"] += 1
        else:
            fb["non_expert_weights"] += 1
        fb["entry_bytes"] += ebytes

        for k in range(n_planes):
            poff, pbytes = plane_entries[plane_first + k]
            total_plane_bytes += pbytes
            eb["plane_bytes"] += pbytes
            fb["plane_bytes"] += pbytes
            if k < len(eb["plane_breakdown"]):
                eb["plane_breakdown"][k]["bytes"] += pbytes
            p_dt = enc_info["planes"][k]["dtype_name"] if k < len(enc_info["planes"]) else "unknown"
            plane_dtype_totals[p_dt]["plane_count"] += 1
            plane_dtype_totals[p_dt]["bytes"] += pbytes

            if poff % 64 == 0:
                plane_align_64 += 1
            if poff % 256 == 0:
                plane_align_256 += 1
            else:
                if len(plane_misaligned_256) < 10:
                    plane_misaligned_256.append({"name": w_name, "plane": k, "offset": poff, "mod_256": poff % 256})
            if poff % 4096 == 0:
                plane_align_4096 += 1

    enc_list = sorted(by_encoding.values(), key=lambda x: -x["entry_bytes"])
    for item in enc_list:
        item["entry_bytes_human"] = human_bytes(item["entry_bytes"])
        item["plane_bytes_human"] = human_bytes(item["plane_bytes"])
        item["pct_of_entry_bytes"] = round(
            100.0 * item["entry_bytes"] / total_entry_bytes, 4
        ) if total_entry_bytes else 0.0

    fam_list = sorted(by_family.values(), key=lambda x: -x["entry_bytes"])
    for item in fam_list:
        item["entry_bytes_human"] = human_bytes(item["entry_bytes"])
        item["plane_bytes_human"] = human_bytes(item["plane_bytes"])
        item["pct_of_entry_bytes"] = round(
            100.0 * item["entry_bytes"] / total_entry_bytes, 4
        ) if total_entry_bytes else 0.0

    gfx1201_mapping = [gfx1201_mapping_for_family(item["family"]) for item in fam_list]

    dir_count = hdr["dir_count"]
    plane_count = hdr["plane_count"]
    return {
        "container": {
            "path": str(rad_path),
            "actual_file_bytes": file_size,
            "actual_file_human": human_bytes(file_size),
            "header_file_bytes": hdr["file_bytes"],
            "format_version": f"RAD{version}",
            "arch_id": read_str_at(str_blob, hdr["arch_id_off"]),
            "model_name": read_str_at(str_blob, hdr["model_name_off"]),
            "source_quant": read_str_at(str_blob, hdr["quant_off"]),
            "created_by": read_str_at(str_blob, hdr["created_by_off"]),
            "data_off": hdr["data_off"],
            "data_bytes": hdr["data_bytes"],
            "data_human": human_bytes(hdr["data_bytes"]),
            "vocab_bytes": hdr["vocab_bytes"],
            "profile_count": hdr["prof_count"],
            "metadata_subset": {
                k: metadata[k]
                for k in (
                    "n_layers",
                    "n_embd",
                    "n_head",
                    "n_head_kv",
                    "head_dim",
                    "n_ff",
                    "n_vocab",
                    "n_ctx_train",
                    "n_expert",
                    "n_expert_used",
                    "n_expert_shared",
                )
                if k in metadata
            },
        },
        "totals": {
            "total_weights": dir_count,
            "routed_expert_weights": routed_expert_weights,
            "non_expert_weights": non_expert_weights,
            "total_planes": plane_count,
            "distinct_encodings": hdr["enc_count"],
            "total_entry_bytes": total_entry_bytes,
            "total_entry_human": human_bytes(total_entry_bytes),
            "total_plane_bytes": total_plane_bytes,
            "total_plane_human": human_bytes(total_plane_bytes),
            "alignment_padding_bytes": hdr["data_bytes"] - total_plane_bytes,
            "alignment_padding_human": human_bytes(hdr["data_bytes"] - total_plane_bytes),
        },
        "breakdown_by_family": fam_list,
        "breakdown_by_encoding": enc_list,
        "breakdown_by_plane_dtype": {
            k: {
                "plane_count": v["plane_count"],
                "bytes": v["bytes"],
                "bytes_human": human_bytes(v["bytes"]),
            }
            for k, v in sorted(plane_dtype_totals.items(), key=lambda kv: -kv[1]["bytes"])
        },
        "alignment": {
            "data_off": hdr["data_off"],
            "data_off_mod_2mib": hdr["data_off"] % RAD_ALIGN_POOL,
            "data_off_2mib_aligned": (hdr["data_off"] % RAD_ALIGN_POOL) == 0,
            "entries": {
                "total": dir_count,
                "mod_64_zero": entry_align_64,
                "mod_256_zero": entry_align_256,
                "mod_4096_zero": entry_align_4096,
                "all_64_aligned": entry_align_64 == dir_count,
                "all_4096_aligned": entry_align_4096 == dir_count,
                "misaligned_4096_samples": entry_misaligned_4096,
            },
            "planes": {
                "total": plane_count,
                "mod_64_zero": plane_align_64,
                "mod_256_zero": plane_align_256,
                "mod_4096_zero": plane_align_4096,
                "all_64_aligned": plane_align_64 == plane_count,
                "all_256_aligned": plane_align_256 == plane_count,
                "misaligned_256_samples": plane_misaligned_256,
            },
        },
        "gfx1201_native_mapping": gfx1201_mapping,
    }


def print_summary(audit: dict[str, Any]) -> None:
    c = audit["container"]
    t = audit["totals"]
    al = audit["alignment"]
    print(f"RAD Audit: {c['path']}")
    print(
        f"  Arch/Model : {c['arch_id']} / {c['model_name']} ({c['format_version']}, "
        f"file={c['actual_file_human']})"
    )
    print(
        f"  Weights    : {t['total_weights']} total "
        f"({t['routed_expert_weights']} routed expert, {t['non_expert_weights']} non-expert), "
        f"{t['total_planes']} planes"
    )
    print(
        f"  Bytes      : entries={t['total_entry_human']} ({t['total_entry_bytes']} B), "
        f"planes={t['total_plane_human']} ({t['total_plane_bytes']} B), "
        f"blob={c['data_human']} ({c['data_bytes']} B)"
    )
    print("\nBreakdown by format family:")
    for f in audit["breakdown_by_family"]:
        print(
            f"  - {f['family']:<72} {f['weight_count']:>6} weights  "
            f"{f['entry_bytes_human']:>10} ({f['pct_of_entry_bytes']:>6.2f}%)"
        )
    print("\nAlignment:")
    print(
        f"  data_off % 2MiB == 0 : {al['data_off_2mib_aligned']} (off={al['data_off']})"
    )
    print(
        f"  entries % 64 == 0    : {al['entries']['mod_64_zero']}/{al['entries']['total']} "
        f"(all={al['entries']['all_64_aligned']})"
    )
    print(
        f"  entries % 4096 == 0  : {al['entries']['mod_4096_zero']}/{al['entries']['total']} "
        f"(all={al['entries']['all_4096_aligned']})"
    )
    print(
        f"  planes % 64 == 0     : {al['planes']['mod_64_zero']}/{al['planes']['total']} "
        f"(all={al['planes']['all_64_aligned']})"
    )
    print(
        f"  planes % 256 == 0    : {al['planes']['mod_256_zero']}/{al['planes']['total']} "
        f"(all={al['planes']['all_256_aligned']})"
    )
    print(
        f"  planes % 4096 == 0   : {al['planes']['mod_4096_zero']}/{al['planes']['total']}"
    )
    print("\ngfx1201 Native Hardware Mapping:")
    for m in audit["gfx1201_native_mapping"]:
        print(f"  - {m['family']}: {m['kernel_family']}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit .rad container formats and alignment.")
    ap.add_argument("--rad", default=DEFAULT_RAD_PATH, help="Path to .rad container")
    ap.add_argument("--out", default=DEFAULT_OUT_PATH, help="Path to output JSON report")
    args = ap.parse_args()

    rad_path = Path(args.rad)
    if not rad_path.exists():
        print(f"ERROR: .rad container not found: {rad_path}", file=sys.stderr)
        return 1

    audit = parse_rad_container(rad_path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
        f.write("\n")

    print_summary(audit)
    print(f"\nSaved JSON summary to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
