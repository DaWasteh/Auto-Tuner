"""Regression & contract tests for AutoTuner v5.7.8 shared engram/PLE support.

Covers:
1. Shared engram / ngram / PLE discovery across naming conventions
   (``*-engram-Q8_0.gguf``, ``*-engram-BF16.gguf``, ``*-engram-IQ4_NL.gguf``,
   precision-less ``*-engram.gguf``, prefix ``engram-*.gguf``, and orphan
   numbered ``*-engram-Q8_0-00002-of-00002.gguf``).
2. Cross-quant & multi-part reuse (2-part and 3-part split checkpoints, plus
   non-MTP 882-tensor checkpoints pairing with 912-tensor engram shards).
3. Folder layouts: flat folder, ``engram/`` subfolder, ``ngram/`` subfolder,
   and shared parent family folder for per-quantizer subdirectories.
4. Tensor-shape validation mirroring ``llama.cpp``'s ``qwen4exp.cpp``
   (including 512-row converter padding ``160,003,086 -> 160,003,584``) and
   rejection of mismatched dims or conflicting size labels.
5. Misnamed single-file guard (``Cyber-IQ4_XS-00001-of-00002.gguf`` without
   ``split.count`` and with embedded IQ4_NL table) — zero double counting,
   built-in default, and clean optional ``--ple`` override via
   :func:`scanner.apply_ple_shard_selection`.
6. Per-model ``ple_selection`` persistence in ``app_settings`` and GUI
   ``_cb_ple`` / ``_ple_row`` behavior in ``qt_launcher``.
7. ``scan models/scan_lazarus.py`` helper skipping for standalone engram/ngram
   GGUFs.
"""

from __future__ import annotations

import importlib.util
import os
import struct
import sys
import types
from pathlib import Path
from typing import Dict, List, Tuple

import pytest

import app_settings
import scanner
import settings_loader
import tuner
from hardware import GPUInfo, SystemInfo

ROOT = Path(__file__).resolve().parent.parent

# Real Qwen4-35B-A3B head offsets & vocab sizes (max = 160,003,086; padded = 160,003,584).
_QWEN4_HEAD_OFFSETS = [
    0,
    10000019,
    20000098,
    30000201,
    40000322,
    50000461,
    60000602,
    70000771,
    80000960,
    90001183,
    100001412,
    110001659,
    120001912,
    130002173,
    140002444,
    150002747,
]
_QWEN4_HEAD_VOCAB = [
    10000019,
    10000079,
    10000103,
    10000121,
    10000139,
    10000141,
    10000169,
    10000189,
    10000223,
    10000229,
    10000247,
    10000253,
    10000261,
    10000271,
    10000303,
    10000339,
]
_QWEN4_PADDED_ROWS = 160003584


def _write_gguf(
    path: Path,
    kv_items: Dict[str, object],
    tensors: List[Tuple[str, List[int], int]],
    *,
    pad_to_bytes: int = 0,
    tensor_step: int = 64,
) -> None:
    """Write a minimal valid GGUF v3 file with KVs and tensor headers."""

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def _pack_kv(k: str, v: object) -> bytes:
        out = _pack_str(k)
        if isinstance(v, bool):
            return out + struct.pack("<IB", 7, 1 if v else 0)
        if isinstance(v, int):
            return out + struct.pack("<II", 4, v)
        if isinstance(v, float):
            return out + struct.pack("<If", 6, v)
        if isinstance(v, str):
            return out + struct.pack("<I", 8) + _pack_str(v)
        if isinstance(v, list):
            out += struct.pack("<IIQ", 9, 4, len(v))
            for item in v:
                out += struct.pack("<I", int(item))
            return out
        raise TypeError(f"Unsupported KV type: {type(v)}")

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv_items))
    for k, v in kv_items.items():
        buf += _pack_kv(k, v)
    offset = 0
    for name, dims, ggml_type in tensors:
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, offset)
        offset += tensor_step
    if pad_to_bytes > len(buf):
        buf += b"\x00" * (pad_to_bytes - len(buf))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _qwen4_kvs(
    *,
    split_count: int = 2,
    split_tensors: int = 912,
    block_count: int = 41,
) -> Dict[str, object]:
    kv: Dict[str, object] = {
        "general.architecture": "qwen4exp",
        "tokenizer.ggml.pre": "qwen4",
        "qwen4exp.block_count": block_count,
        "qwen4exp.embedding_length_per_layer_input": 128,
        "qwen4exp.ple.head_offsets": _QWEN4_HEAD_OFFSETS,
        "qwen4exp.ple.head_vocab_sizes": _QWEN4_HEAD_VOCAB,
        "qwen4exp.ple.layers": [1],
    }
    if block_count >= 41:
        kv["qwen4exp.nextn_predict_layers"] = 1
    if split_count > 1:
        kv["split.no"] = 0
        kv["split.count"] = split_count
        kv["split.tensors.count"] = split_tensors
    return kv


def _write_engram_shard(
    path: Path,
    *,
    ggml_type: int = 8,
    dims: List[int] | None = None,
    split_tensors: int | None = 912,
    pad_to_bytes: int = 8192,
) -> None:
    kvs: Dict[str, object] = {}
    if split_tensors is not None:
        kvs = {"split.no": 1, "split.count": 2, "split.tensors.count": split_tensors}
    _write_gguf(
        path,
        kvs,
        [("per_layer_token_embd.weight", dims or [128, _QWEN4_PADDED_ROWS], ggml_type)],
        pad_to_bytes=pad_to_bytes,
    )


def test_shared_engram_pairs_across_all_qwen4_quants_and_3part_splits(
    tmp_path: Path,
) -> None:
    engram = tmp_path / "Qwen4-35B-A3B-engram-Q8_0.gguf"
    _write_engram_shard(engram, ggml_type=8, pad_to_bytes=16384)

    # 1. Unsloth UD-Q6_K_XL (2-part split, shard 2 omitted)
    q6 = tmp_path / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    _write_gguf(q6, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=4096)

    # 2. Unsloth UD-Q8_K_XL (2-part split, shard 2 omitted)
    q8 = tmp_path / "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"
    _write_gguf(q8, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=5120)

    # 3. ISTA-DASLab GSQ-RCO IQ3_S (2-part split, shard 2 omitted)
    gsq = tmp_path / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    _write_gguf(gsq, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=3072)

    # 4. Non-MTP 40-layer Qwen4 (split.tensors.count=882 != 912 in engram shard!)
    nomtp = tmp_path / "Qwen4-35B-A3B-NoMTP-Q4_K_M-00001-of-00002.gguf"
    _write_gguf(
        nomtp,
        _qwen4_kvs(split_count=2, split_tensors=882, block_count=40),
        [("token_embd.weight", [2048, 64], 30)],
        pad_to_bytes=4096,
    )

    # 5. Hypothetical 3-part BF16 trunk (parts 1+2 present, part 3 engram omitted)
    bf16_1 = tmp_path / "Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
    bf16_2 = tmp_path / "Qwen4-35B-A3B-BF16-00002-of-00003.gguf"
    _write_gguf(
        bf16_1,
        _qwen4_kvs(split_count=3, split_tensors=912),
        [("token_embd.weight", [2048, 64], 30)],
        pad_to_bytes=4096,
    )
    _write_gguf(
        bf16_2,
        {"split.no": 1, "split.count": 3, "split.tensors.count": 912},
        [("blk.20.attn_q.weight", [2048, 64], 30)],
        pad_to_bytes=4096,
    )

    entries = {e.name: e for e in scanner.scan_models(tmp_path)}
    assert "Qwen4-35B-A3B-engram-Q8_0" not in entries
    assert set(entries) == {
        "Qwen4-35B-A3B-UD-Q6_K_XL",
        "Qwen4-35B-A3B-UD-Q8_K_XL",
        "Qwen4-35B-A3B-GSQ-RCO-IQ3_S",
        "Qwen4-35B-A3B-NoMTP-Q4_K_M",
        "Qwen4-35B-A3B-BF16",
    }
    for name, entry in entries.items():
        assert entry.ple_shard == engram, f"{name} failed to auto-pair shared engram"
        assert entry.ple_candidates == [engram]
        assert entry.read_lazy_size_bytes == 16384
    assert entries["Qwen4-35B-A3B-BF16"].size_bytes == 4096 + 4096 + 16384


def test_orphan_numbered_engram_part2_and_prefix_naming_reclassified(
    tmp_path: Path,
) -> None:
    # Orphan numbered shard (e.g. renamed 00002-of-00002) must NOT show up as a model.
    engram_num = tmp_path / "Qwen4-35B-A3B-engram-Q8_0-00002-of-00002.gguf"
    _write_engram_shard(engram_num, ggml_type=8, pad_to_bytes=12288)
    q6 = tmp_path / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    _write_gguf(q6, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=4096)

    entries = scanner.scan_models(tmp_path)
    assert [e.name for e in entries] == ["Qwen4-35B-A3B-UD-Q6_K_XL"]
    assert entries[0].ple_shard == engram_num
    assert entries[0].size_bytes == 4096 + 12288

    # Prefix naming (engram-Qwen4-35B-A3B-BF16.gguf) also pairs cleanly & outranks Q8_0.
    engram_bf16 = tmp_path / "engram-Qwen4-35B-A3B-BF16.gguf"
    _write_engram_shard(engram_bf16, ggml_type=30, pad_to_bytes=24576)
    entries2 = scanner.scan_models(tmp_path)
    assert [e.name for e in entries2] == ["Qwen4-35B-A3B-UD-Q6_K_XL"]
    assert entries2[0].ple_shard == engram_bf16
    assert entries2[0].ple_candidates == [engram_bf16, engram_num]


def test_engram_subfolder_and_parent_family_folder_layouts_and_precision_rank(
    tmp_path: Path,
) -> None:
    # Layout 1: engram/ subfolder with BF16, Q8_0, and IQ4_NL -> BF16 > Q8_0 > IQ4_NL
    sub_root = tmp_path / "sub_layout"
    m1 = sub_root / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    _write_gguf(m1, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=4096)
    p_iq4 = sub_root / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf"
    p_q8 = sub_root / "engram" / "Qwen4-35B-A3B-engram-Q8_0.gguf"
    p_bf16 = sub_root / "engram" / "Qwen4-35B-A3B-engram-BF16.gguf"
    _write_engram_shard(p_iq4, ggml_type=20, pad_to_bytes=8192)
    _write_engram_shard(p_q8, ggml_type=8, pad_to_bytes=12288)
    _write_engram_shard(p_bf16, ggml_type=30, pad_to_bytes=20480)

    e_sub = scanner.scan_models(sub_root)
    assert len(e_sub) == 1
    assert e_sub[0].ple_shard == p_bf16
    assert e_sub[0].ple_candidates == [p_bf16, p_q8, p_iq4]

    # Layout 2: Shared family engram in parent directory, quantizers in subfolders.
    fam_root = tmp_path / "fam_layout"
    shared = fam_root / "Qwen4" / "Qwen4-35B-A3B-engram.gguf"  # precision-less filename!
    _write_engram_shard(shared, ggml_type=8, pad_to_bytes=10240)
    m_unsloth = fam_root / "Qwen4" / "Unsloth" / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    m_ista = fam_root / "Qwen4" / "ISTA-DASLab" / "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    _write_gguf(m_unsloth, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=4096)
    _write_gguf(m_ista, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=4096)

    e_fam = {e.name: e for e in scanner.scan_models(fam_root)}
    assert set(e_fam) == {"Qwen4-35B-A3B-UD-Q6_K_XL", "Qwen4-35B-A3B-GSQ-RCO-IQ3_S"}
    assert e_fam["Qwen4-35B-A3B-UD-Q6_K_XL"].ple_shard == shared
    assert e_fam["Qwen4-35B-A3B-GSQ-RCO-IQ3_S"].ple_shard == shared
    assert scanner.ple_tensor_type_label(scanner.read_gguf_metadata(shared), shared) == "Q8_0"


def test_ple_rejects_mismatched_dims_and_conflicting_size_labels(
    tmp_path: Path,
) -> None:
    q6 = tmp_path / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    _write_gguf(q6, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=4096)

    # Wrong row count (too few rows for Qwen4 head ranges) -> rejected
    bad_rows = tmp_path / "Qwen4-35B-A3B-engram-Q8_0.gguf"
    _write_engram_shard(bad_rows, ggml_type=8, dims=[128, 262144], pad_to_bytes=8192)
    entries_bad_rows = scanner.scan_models(tmp_path)
    assert len(entries_bad_rows) == 1
    assert entries_bad_rows[0].ple_shard is None
    assert entries_bad_rows[0].ple_candidates == []

    # Different parameter size label (122B-A10B) -> rejected even with valid dims
    bad_rows.unlink()
    wrong_size = tmp_path / "Qwen4-122B-A10B-engram-Q8_0.gguf"
    _write_engram_shard(wrong_size, ggml_type=8, pad_to_bytes=8192)
    entries_wrong_size = scanner.scan_models(tmp_path)
    assert len(entries_wrong_size) == 1
    assert entries_wrong_size[0].ple_shard is None
    assert entries_wrong_size[0].ple_candidates == []


def test_misnamed_single_file_embedded_ple_not_double_counted_and_supports_override(
    tmp_path: Path,
    monkeypatch,
) -> None:
    # Lower the auto-lazy threshold in unit test so synthetic small files report
    # __read_lazy_tensor_bytes__ without creating multi-GiB sparse test files.
    monkeypatch.setattr(scanner, "_READ_LAZY_AUTO_MIN_BYTES", 1024)

    # Cyber-style file: named "-00001-of-00002.gguf" with NO split.count and an
    # embedded IQ4_NL per_layer_token_embd.weight tensor, plus a redundant
    # copied "-00002-of-00002.gguf" AND a shared Q8_0 engram file.
    cyber_1 = tmp_path / "Qwen4-35B-A3B-Cyber-IQ4_XS-00001-of-00002.gguf"
    _write_gguf(
        cyber_1,
        _qwen4_kvs(split_count=0, block_count=40),
        [
            ("token_embd.weight", [2048, 64], 30),
            ("per_layer_token_embd.weight", [128, _QWEN4_PADDED_ROWS], 20),
        ],
        pad_to_bytes=10240,
        tensor_step=2048,
    )
    cyber_2 = tmp_path / "Qwen4-35B-A3B-Cyber-IQ4_XS-00002-of-00002.gguf"
    _write_engram_shard(cyber_2, ggml_type=8, pad_to_bytes=16384)
    engram_q8 = tmp_path / "Qwen4-35B-A3B-engram-Q8_0.gguf"
    _write_engram_shard(engram_q8, ggml_type=8, pad_to_bytes=16384)

    entries = scanner.scan_models(tmp_path)
    assert [e.name for e in entries] == ["Qwen4-35B-A3B-Cyber-IQ4_XS"]
    cyber = entries[0]

    # Cyber-00002 must NOT be merged into part_paths or double-counted in size!
    assert cyber.part_paths == [cyber_1]
    assert cyber.size_bytes == 10240
    assert cyber.ple_shard is None  # uses built-in IQ4_NL by default
    assert cyber.ple_candidates[0] == engram_q8  # explicit engram outranks orphan 00002
    assert cyber_2 in cyber.ple_candidates
    assert scanner.ple_tensor_type_label(cyber.metadata) == "IQ4_NL"

    orig_size = cyber.size_bytes
    orig_lazy = cyber.read_lazy_size_bytes
    orig_place = cyber.placement_size_gb
    assert orig_lazy > 0

    # Override embedded IQ4_NL table with shared Q8_0 via apply_ple_shard_selection
    engram_md = scanner.read_gguf_metadata(engram_q8)
    expected_engram_lazy = int(engram_md["__read_lazy_tensor_bytes__"])
    scanner.apply_ple_shard_selection(cyber, engram_q8, engram_md)
    assert cyber.ple_shard == engram_q8
    assert cyber.read_lazy_size_bytes == expected_engram_lazy
    assert cyber.size_bytes == (orig_size - orig_lazy) + 16384
    assert cyber.placement_size_gb == pytest.approx(orig_place, abs=1e-4)

    # Revert back to built-in IQ4_NL -> exact original footprint restored
    scanner.apply_ple_shard_selection(cyber, None)
    assert cyber.ple_shard is None
    assert cyber.size_bytes == orig_size
    assert cyber.read_lazy_size_bytes == orig_lazy
    assert cyber.placement_size_gb == pytest.approx(orig_place, rel=1e-6)


def test_ple_selection_settings_persistence(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AUTOTUNER_DATA_DIR", str(tmp_path))
    assert app_settings.get_ple_selection("Qwen4-35B-A3B-Cyber-IQ4_XS") is None

    app_settings.set_ple_selection(
        "Qwen4-35B-A3B-Cyber-IQ4_XS", "Qwen4-35B-A3B-engram-Q8_0.gguf"
    )
    assert (
        app_settings.get_ple_selection("Qwen4-35B-A3B-Cyber-IQ4_XS")
        == "Qwen4-35B-A3B-engram-Q8_0.gguf"
    )

    app_settings.set_ple_selection(
        "Qwen4-35B-A3B-Cyber-IQ4_XS", app_settings.PLE_BUILTIN_SENTINEL
    )
    assert (
        app_settings.get_ple_selection("Qwen4-35B-A3B-Cyber-IQ4_XS")
        == app_settings.PLE_BUILTIN_SENTINEL
    )

    app_settings.set_ple_selection("Qwen4-35B-A3B-Cyber-IQ4_XS", None)
    assert app_settings.get_ple_selection("Qwen4-35B-A3B-Cyber-IQ4_XS") is None


def test_qt_launcher_ple_dropdown_auto_and_override(
    tmp_path: Path, monkeypatch
) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PyQt6.QtWidgets")
    _app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])

    monkeypatch.setenv("AUTOTUNER_DATA_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(scanner, "_READ_LAZY_AUTO_MIN_BYTES", 1024)

    models_dir = tmp_path / "models"
    engram_q8 = models_dir / "Qwen4-35B-A3B-engram-Q8_0.gguf"
    _write_engram_shard(engram_q8, ggml_type=8, pad_to_bytes=16384)
    q6 = models_dir / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf"
    _write_gguf(q6, _qwen4_kvs(), [("token_embd.weight", [2048, 64], 30)], pad_to_bytes=4096)
    cyber = models_dir / "Qwen4-35B-A3B-Cyber-IQ4_XS-00001-of-00002.gguf"
    _write_gguf(
        cyber,
        _qwen4_kvs(split_count=0, block_count=40),
        [
            ("token_embd.weight", [2048, 64], 30),
            ("per_layer_token_embd.weight", [128, _QWEN4_PADDED_ROWS], 20),
        ],
        pad_to_bytes=10240,
        tensor_step=2048,
    )
    plain = models_dir / "Qwen3.6-27B-Q4_K_M.gguf"
    _write_gguf(
        plain,
        {"general.architecture": "qwen2", "qwen2.block_count": 32},
        [("token_embd.weight", [2048, 64], 30)],
        pad_to_bytes=4096,
    )

    entries = {e.name: e for e in scanner.scan_models(models_dir)}
    import qt_launcher

    win = qt_launcher.MainWindow(
        models_dir, ROOT / "settings", start_background=False
    )
    try:
        win._system = SystemInfo(
            os_name="Windows",
            cpu_name="Test CPU",
            cpu_cores_physical=16,
            cpu_cores_logical=16,
            total_ram_gb=64.0,
            free_ram_gb=48.0,
            gpus=[
                GPUInfo(
                    index=0,
                    name="Test GPU",
                    vendor="amd",
                    total_vram_mb=32768,
                    free_vram_mb=31000,
                    hip_index=0,
                    runtime_backend="Vulkan",
                    runtime_device="Vulkan0",
                )
            ],
        )

        # 1. Non-PLE model -> engram row stays hidden
        e_plain = entries["Qwen3.6-27B-Q4_K_M"]
        win._current_entry = e_plain
        win._update_checkboxes(e_plain)
        assert not win._ple_row.isVisibleTo(win)

        # 2. Split Qwen4 without shard 2 -> engram row visible & Q8_0 auto-selected
        e_q6 = entries["Qwen4-35B-A3B-UD-Q6_K_XL"]
        win._current_entry = e_q6
        win._update_checkboxes(e_q6)
        assert win._ple_row.isVisibleTo(win)
        assert e_q6.ple_shard == engram_q8
        assert win._cb_ple.currentData() == str(engram_q8)
        assert "(auto)" in win._cb_ple.currentText()

        # 3. Cyber (embedded IQ4_NL) -> built-in default, user switches to Q8_0 override
        e_cyber = entries["Qwen4-35B-A3B-Cyber-IQ4_XS"]
        win._current_entry = e_cyber
        win._update_checkboxes(e_cyber)
        assert win._ple_row.isVisibleTo(win)
        assert e_cyber.ple_shard is None
        assert win._cb_ple.currentData() == app_settings.PLE_BUILTIN_SENTINEL

        # Select Q8_0 override in dropdown -> updates ple_shard + persists
        q8_idx = win._cb_ple.findData(str(engram_q8))
        assert q8_idx > 0
        win._cb_ple.setCurrentIndex(q8_idx)
        assert e_cyber.ple_shard == engram_q8
        assert (
            app_settings.get_ple_selection("Qwen4-35B-A3B-Cyber-IQ4_XS")
            == engram_q8.name
        )
        # Re-populating restores the remembered Q8_0 override
        win._update_checkboxes(e_cyber)
        assert e_cyber.ple_shard == engram_q8

        # Build command emits --ple for the overridden Cyber entry
        profiles = settings_loader.load_profiles(ROOT / "settings")
        prof = settings_loader.match_profile(e_cyber.name, profiles, e_cyber.architecture)
        caps = tuner.RuntimeCapabilities(
            probed=True,
            binary_path="llama-server",
            build_number=13171,
            supported_flags=frozenset({"--ple", "--shard"}),
        )
        cfg = tuner.compute_config(e_cyber, win._system, prof, runtime_capabilities=caps)
        cmd = tuner.build_command(e_cyber, cfg, prof, server_binary="llama-server")
        assert "--ple" in cmd
        assert cmd[cmd.index("--ple") + 1] == str(engram_q8)
    finally:
        win.close()


def test_scan_lazarus_skips_engram_and_ngram_helper_shards(
    tmp_path: Path, monkeypatch
) -> None:
    # Stub optional numpy/gguf deps if absent in minimal CI venvs.
    if "numpy" not in sys.modules:
        try:
            import numpy  # noqa: F401
        except ImportError:
            fake_np = types.ModuleType("numpy")
            fake_np.ndarray = object  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "numpy", fake_np)
    if "gguf" not in sys.modules:
        try:
            import gguf  # noqa: F401
        except ImportError:
            fake_gguf = types.ModuleType("gguf")
            fake_gguf.GGUFReader = object  # type: ignore[attr-defined]
            fake_gguf.GGUFValueType = object  # type: ignore[attr-defined]
            fake_gguf.quants = object  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "gguf", fake_gguf)

    spec = importlib.util.spec_from_file_location(
        "scan_lazarus_v578_test", ROOT / "scan models" / "scan_lazarus.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    (tmp_path / "Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf").write_bytes(b"GGUF")
    (tmp_path / "Qwen4-35B-A3B-engram-Q8_0.gguf").write_bytes(b"GGUF")
    (tmp_path / "Qwen4-35B-A3B-ngram-BF16.gguf").write_bytes(b"GGUF")
    (tmp_path / "engram-Qwen4-35B-A3B-IQ4_NL.gguf").write_bytes(b"GGUF")

    models, skipped = mod.resolve_targets(str(tmp_path))
    assert len(models) == 1
    assert "UD-Q6_K_XL" in models[0]["id"]
    skipped_names = {rel for rel, _ in skipped}
    assert skipped_names == {
        "Qwen4-35B-A3B-engram-Q8_0.gguf",
        "Qwen4-35B-A3B-ngram-BF16.gguf",
        "engram-Qwen4-35B-A3B-IQ4_NL.gguf",
    }
