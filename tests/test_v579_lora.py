"""Regression and integration tests for AutoTuner v5.7.9 multi-LoRA + live hot-swap."""

from __future__ import annotations

import http.client
import json
import os
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import pytest

import app_settings
import autotuner_version
import control_api
from hardware import GPUInfo, SystemInfo
from scanner import (
    LoraAdapterSpec,
    ModelEntry,
    engram_quant_info,
    is_lora_compatible,
    lora_metadata_summary,
    metadata_is_lora_adapter,
    read_gguf_metadata,
    scan_models,
)
from settings_loader import ModelProfile
from tuner import (
    build_command,
    compute_config,
    memory_breakdown_dict,
    resolve_lora_launch_plan,
)


def _write_gguf(
    path: Path,
    kv: Dict[str, Any],
    tensors: List[tuple[str, tuple[int, ...], int]],
) -> None:
    """Write a minimal valid GGUF v3 file with KV metadata and tensor headers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kv))

    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    for k, v in kv.items():
        buf += _pack_str(k)
        if isinstance(v, str):
            buf += struct.pack("<I", 8) + _pack_str(v)
        elif isinstance(v, bool):
            buf += struct.pack("<I?", 7, v)
        elif isinstance(v, int):
            buf += struct.pack("<II", 4, v)
        elif isinstance(v, float):
            buf += struct.pack("<If", 6, v)
        else:
            raise TypeError(f"Unsupported test KV type: {type(v)}")

    offset = 0
    for name, dims, ggml_type in tensors:
        buf += _pack_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", ggml_type, offset)
        offset += 64

    # Pad to alignment + dummy tensor payload
    while len(buf) % 32 != 0:
        buf.append(0)
    buf += b"\x00" * max(64, offset)
    path.write_bytes(bytes(buf))


def _dummy_system() -> SystemInfo:
    return SystemInfo(
        os_name="Windows",
        cpu_name="Test CPU",
        cpu_cores_physical=16,
        cpu_cores_logical=32,
        total_ram_gb=128.0,
        free_ram_gb=96.0,
        gpus=[
            GPUInfo(
                index=0,
                name="Test GPU",
                vendor="AMD",
                total_vram_mb=32768,
                free_vram_mb=30000,
                runtime_backend="Vulkan",
            )
        ],
    )


def test_version_is_at_least_579() -> None:
    parts = tuple(int(p) for p in autotuner_version.VERSION.split(".")[:3])
    assert parts >= (5, 7, 9)


def test_scanner_detects_2d_and_3d_moe_loras_and_excludes_from_models(tmp_path: Path) -> None:
    qwen_dir = tmp_path / "Qwen4"
    loras_dir = qwen_dir / "loras"

    model_path = qwen_dir / "Qwen4-35B-A3B-UD-Q8_K_XL.gguf"
    _write_gguf(
        model_path,
        {
            "general.architecture": "qwen4exp",
            "general.type": "model",
            "qwen4exp.block_count": 40,
            "qwen4exp.context_length": 262144,
            "qwen4exp.embedding_length_per_layer_input": 128,
        },
        [("blk.0.attn_q.weight", (2048, 2048), 8)],
    )

    engram_path = qwen_dir / "Qwen4-35B-A3B-engram-Q8_0.gguf"
    _write_gguf(
        engram_path,
        {"split.no": 1, "split.count": 2},
        [("per_layer_token_embd.weight", (128, 160003584), 8)],
    )

    cyber_lora = loras_dir / "Qwen4-35B-A3B-Cyber-LoRA.gguf"
    _write_gguf(
        cyber_lora,
        {
            "general.architecture": "qwen4exp",
            "general.type": "adapter",
            "adapter.type": "lora",
            "adapter.lora.alpha": 2.0,
            "general.name": "Qwen4-35B-A3B-Cyber-LoRA",
        },
        [
            ("blk.8.ffn_down_exps.weight.lora_a", (512, 2, 256), 1),
            ("blk.8.ffn_down_exps.weight.lora_b", (2, 2048, 256), 1),
        ],
    )

    antislop_lora = loras_dir / "Qwen4-35B-A3B-AntiSlop-v2.gguf"
    _write_gguf(
        antislop_lora,
        {
            "general.architecture": "qwen4exp",
            "general.type": "adapter",
            "adapter.type": "lora",
            "adapter.lora.alpha": 64.0,
            "general.base_model.0.name": "Qwen4 35B A3B",
        },
        [
            ("blk.12.ffn_down_shexp.weight.lora_a", (512, 32), 0),
            ("blk.12.ffn_down_shexp.weight.lora_b", (32, 2048), 0),
        ],
    )

    other_arch_lora = loras_dir / "Llama3-8B-Style-LoRA.gguf"
    _write_gguf(
        other_arch_lora,
        {
            "general.architecture": "llama",
            "general.type": "adapter",
            "adapter.type": "lora",
            "adapter.lora.alpha": 16.0,
        },
        [("blk.0.attn_q.weight.lora_a", (4096, 16), 1)],
    )

    # Control vector must NOT be treated as a LoRA adapter
    assert not metadata_is_lora_adapter(
        {"general.type": "adapter", "adapter.type": "control_vector"}
    )

    entries = scan_models(tmp_path)
    assert len(entries) == 1
    entry = entries[0]
    assert entry.name == "Qwen4-35B-A3B-UD-Q8_K_XL"
    assert len(entry.folder_loras) == 3
    assert {p.name for p in entry.lora_candidates} == {
        "Qwen4-35B-A3B-Cyber-LoRA.gguf",
        "Qwen4-35B-A3B-AntiSlop-v2.gguf",
    }

    cyber_summary = lora_metadata_summary(cyber_lora)
    assert cyber_summary["rank"] == 2
    assert cyber_summary["alpha"] == pytest.approx(2.0)
    assert cyber_summary["dtype"] == "F16"
    assert cyber_summary["tensor_count"] == 2

    anti_summary = lora_metadata_summary(antislop_lora)
    assert anti_summary["rank"] == 32
    assert anti_summary["dtype"] == "F32"

    assert not is_lora_compatible(
        model_path, entry.metadata, other_arch_lora, read_gguf_metadata(other_arch_lora)
    )

    # Verify engram_quant_info detects external Q8_0 engram
    q, src, fname = engram_quant_info(entry)
    assert q == "Q8_0"
    assert src == "external"
    assert fname == "Qwen4-35B-A3B-engram-Q8_0.gguf"


def test_app_settings_lora_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_settings, "_settings_file", lambda: tmp_path / "settings.json")
    assert app_settings.get_lora_selection("Qwen4-35B") == {
        "adapters": [],
        "init_without_apply": False,
    }
    app_settings.set_lora_selection(
        "Qwen4-35B",
        [
            {"path": r"I:\models\loras\cyber.gguf", "scale": 0.75, "enabled": True},
            {"path": r"I:\models\loras\antislop.gguf", "scale": 1.0, "enabled": False},
            {"path": r"I:\models\loras\cyber.gguf", "scale": 0.5, "enabled": True},  # dup
        ],
        init_without_apply=True,
    )
    loaded = app_settings.get_lora_selection("Qwen4-35B")
    assert loaded["init_without_apply"] is True
    assert len(loaded["adapters"]) == 2
    assert loaded["adapters"][0]["scale"] == 0.75
    assert loaded["adapters"][1]["enabled"] is False

    app_settings.set_lora_selection("Qwen4-35B", [], init_without_apply=False)
    assert app_settings.get_lora_selection("Qwen4-35B") == {
        "adapters": [],
        "init_without_apply": False,
    }


def test_tuner_lora_launch_plan_windows_colon_safety_and_vram(tmp_path: Path) -> None:
    # 1. Unit-active adapters -> plain repeated --lora
    flags, post, uses_init = resolve_lora_launch_plan(
        [
            LoraAdapterSpec(Path(r"I:\models\loras\a.gguf"), scale=1.0, enabled=True),
            LoraAdapterSpec(Path(r"I:\models\loras\b.gguf"), scale=1.0, enabled=True),
        ],
        init_without_apply=False,
    )
    assert flags == ["--lora", r"I:\models\loras\a.gguf", "--lora", r"I:\models\loras\b.gguf"]
    assert post == []
    assert uses_init is False

    # 2. Custom scale with Windows drive colon -> MUST NOT emit --lora-scaled (crashes llama.cpp!)
    flags, post, uses_init = resolve_lora_launch_plan(
        [
            LoraAdapterSpec(Path(r"I:\models\loras\a.gguf"), scale=0.65, enabled=True),
            LoraAdapterSpec(Path(r"I:\models\loras\b.gguf"), scale=1.0, enabled=False),
        ],
        init_without_apply=False,
        prefer_post_start_scales=False,
    )
    assert "--lora-scaled" not in flags
    assert "--lora-init-without-apply" in flags
    assert uses_init is True
    assert post == [
        {"id": 0, "scale": 0.65, "path": r"I:\models\loras\a.gguf"},
        {"id": 1, "scale": 0.0, "path": r"I:\models\loras\b.gguf"},
    ]

    # 3. init_without_apply=True must also emit 0.0 post_scales so llama-server's
    # GET /lora-adapters does not report stale scale=1.0 before the first POST.
    flags_init, post_init, uses_init_flag = resolve_lora_launch_plan(
        [
            LoraAdapterSpec(Path(r"I:\models\loras\a.gguf"), scale=1.0, enabled=True),
            LoraAdapterSpec(Path(r"I:\models\loras\b.gguf"), scale=0.5, enabled=False),
        ],
        init_without_apply=True,
    )
    assert flags_init == [
        "--lora", r"I:\models\loras\a.gguf",
        "--lora", r"I:\models\loras\b.gguf",
        "--lora-init-without-apply",
    ]
    assert uses_init_flag is True
    assert post_init == [
        {"id": 0, "scale": 0.0, "path": r"I:\models\loras\a.gguf"},
        {"id": 1, "scale": 0.0, "path": r"I:\models\loras\b.gguf"},
    ]

    # 4. POSIX colon-free path with prefer_post_start_scales=False can use --lora-scaled
    flags_posix, post_posix, uses_init_posix = resolve_lora_launch_plan(
        [{"path": "/models/loras/a.gguf", "scale": 0.5, "enabled": True}],
        init_without_apply=False,
        prefer_post_start_scales=False,
    )
    assert flags_posix == ["--lora-scaled", "/models/loras/a.gguf:0.5"]
    assert post_posix == []
    assert uses_init_posix is False

    # 4. End-to-end compute_config + build_command + VRAM breakdown + dedup
    lora_file = tmp_path / "cyber.gguf"
    lora_file.write_bytes(b"\x00" * (128 * 1024 * 1024))  # 128 MiB
    model_file = tmp_path / "model.gguf"
    model_file.write_bytes(b"\x00" * (1024 * 1024))
    entry = ModelEntry(
        path=model_file,
        name="TestModel-7B-Q8_0",
        group="Test",
        size_bytes=4 * 1024**3,
        metadata={"general.architecture": "llama", "llama.block_count": 32},
        lora_adapters=[LoraAdapterSpec(lora_file, scale=1.0, enabled=True)],
        lora_init_without_apply=True,
    )
    profile = ModelProfile(display_name="Test", max_context=32768)
    cfg = compute_config(entry, _dummy_system(), profile)
    assert cfg.lora_vram_gb > 0.1
    bd = memory_breakdown_dict(cfg, _dummy_system())
    assert bd["vram"]["lora_gb"] > 0.1

    cmd = build_command(
        model=entry,
        config=cfg,
        profile=profile,
        extra_args=["--lora", str(lora_file)],  # should be deduplicated!
    )
    assert cmd.count("--lora") == 1
    assert "--lora-init-without-apply" in cmd


def test_control_api_live_lora_hotswap_endpoints() -> None:
    """Verify GET & POST /api/v1/lora-adapters against a fake llama-server backend."""
    backend_loras = [
        {"id": 0, "path": r"I:\models\loras\Qwen4-Cyber-LoRA.gguf", "scale": 0.0},
        {"id": 1, "path": r"I:\models\loras\Qwen4-AntiSlop-v2.gguf", "scale": 0.0},
    ]

    class FakeLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/lora-adapters":
                body = json.dumps(backend_loras).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            if self.path == "/lora-adapters":
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                by_id = {int(item["id"]): float(item["scale"]) for item in req}
                for a in backend_loras:
                    a["scale"] = by_id.get(a["id"], 0.0)
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")
                return
            self.send_response(404)
            self.end_headers()

    fake_llama = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaHandler)
    llama_port = fake_llama.server_address[1]
    threading.Thread(target=fake_llama.serve_forever, daemon=True).start()

    cb_events: List[List[Dict[str, Any]]] = []
    token = "test-token-1234567890"
    api = control_api.ControlApiServer(
        host="127.0.0.1",
        port=0,
        token=token,
        switch_callback=lambda *a, **kw: {},
        lora_updated_callback=lambda adapters: cb_events.append(adapters),
    )
    api.start()

    def _req(method: str, path: str, body: Any = None) -> tuple[int, Dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", api.port, timeout=5)
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(raw))
        conn.request(method, path, body=raw, headers=headers)
        resp = conn.getresponse()
        data = json.loads(resp.read().decode("utf-8"))
        conn.close()
        return resp.status, data

    try:
        # 1. Idle -> 409 no_active_model
        st, data = _req("GET", "/api/v1/lora-adapters")
        assert st == 409
        assert data["error"]["code"] == "no_active_model"

        # Simulate active model pointing at fake llama-server
        api._active_model_id = "qwen4-q8"
        api._backend_url = f"http://127.0.0.1:{llama_port}"
        api._active_detail = {"model": {}, "launch": {}}

        # 2. GET /api/v1/lora-adapters
        st, data = _req("GET", "/api/v1/lora-adapters")
        assert st == 200
        assert data["count"] == 2
        assert data["active_count"] == 0

        # 3. POST object with name selector + merge=True
        st, data = _req(
            "POST",
            "/api/v1/lora-adapters",
            {"adapters": [{"name": "Cyber-LoRA", "scale": 0.85}], "merge": True},
        )
        assert st == 200
        assert data["active_count"] == 1
        assert data["adapters"][0]["scale"] == pytest.approx(0.85)
        assert data["adapters"][1]["scale"] == 0.0
        assert len(cb_events) >= 1

        # 4. Merge a second adapter without clobbering the first!
        st, data = _req(
            "POST",
            "/api/v1/lora-adapters",
            {"adapters": [{"name": "AntiSlop", "scale": 0.5}], "merge": True},
        )
        assert st == 200
        assert data["active_count"] == 2
        assert data["adapters"][0]["scale"] == pytest.approx(0.85)
        assert data["adapters"][1]["scale"] == pytest.approx(0.5)

        # 5. Status reflects live lora_adapters!
        st, status_data = _req("GET", "/api/v1/status")
        assert st == 200
        assert len(status_data["model"]["lora_adapters"]) == 2
        assert status_data["model"]["lora_adapters"][0]["active"] is True

        # 6. Disable all
        st, data = _req("POST", "/api/v1/lora-adapters", {"disable_all": True})
        assert st == 200
        assert data["active_count"] == 0

        # 7. Native array payload
        st, data = _req("POST", "/api/v1/lora-adapters", [{"id": 1, "scale": 1.0}])
        assert st == 200
        assert data["active_count"] == 1
        assert data["adapters"][1]["active"] is True

        # 8. Unknown selector -> 404 lora_not_found
        st, err = _req("POST", "/api/v1/lora-adapters", [{"name": "does-not-exist", "scale": 1.0}])
        assert st == 404
        assert err["error"]["code"] == "lora_not_found"
    finally:
        api.stop()
        fake_llama.shutdown()
        fake_llama.server_close()


def test_qt_lora_config_dialog_offscreen(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    import qt_launcher

    app = QApplication.instance() or QApplication([])
    assert app is not None

    lora_a = tmp_path / "loras" / "Qwen4-35B-A3B-Cyber-LoRA.gguf"
    _write_gguf(
        lora_a,
        {
            "general.architecture": "qwen4exp",
            "general.type": "adapter",
            "adapter.type": "lora",
            "adapter.lora.alpha": 2.0,
        },
        [("blk.0.ffn_down_exps.weight.lora_a", (512, 2, 256), 1)],
    )
    model_p = tmp_path / "Qwen4-35B-A3B-UD-Q8_K_XL.gguf"
    model_p.write_bytes(b"\x00" * 128)
    entry = ModelEntry(
        path=model_p,
        name="Qwen4-35B-A3B-UD-Q8_K_XL",
        group="Qwen4",
        size_bytes=128,
        metadata={"general.architecture": "qwen4exp"},
        lora_candidates=[lora_a],
        folder_loras=[lora_a],
    )
    dlg = qt_launcher._LoraConfigDialog(entry, [], False)
    dlg._preload_all_compatible()
    specs, init_no_apply = dlg.result_selection()
    assert init_no_apply is True
    assert len(specs) == 1
    assert specs[0].path == lora_a
    assert specs[0].enabled is False
    dlg.close()
