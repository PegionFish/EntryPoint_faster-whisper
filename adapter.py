"""adapter.py — EntryPoint faster-whisper ASR 模块适配器"""

import asyncio
import gc
import json
import logging
import os
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

# Windows: 将 venv Scripts 目录加入 DLL 搜索路径（CUDA 库等）
if sys.platform == "win32":
    _scripts = Path(sys.executable).parent
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_scripts))
    os.environ["PATH"] = str(_scripts) + os.pathsep + os.environ.get("PATH", "")

import uvicorn
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import JSONResponse

# ── 环境变量 ──────────────────────────────────────────────
EP_PORT = int(os.environ.get("EP_PORT", "18000"))
EP_MODEL_DIR = os.environ.get("EP_MODEL_DIR", "")
EP_MODEL_ID = os.environ.get("EP_MODEL_ID", "large-v3")
EP_MODELS_ROOT = os.environ.get("EP_MODELS_ROOT", "")
EP_DEVICE = os.environ.get("EP_DEVICE", "cpu")
EP_BACKEND = os.environ.get("EP_BACKEND", "cpu")
EP_DEVICE_INDEX = os.environ.get("EP_DEVICE_INDEX", "0")
EP_WORKSPACE = os.environ.get("EP_WORKSPACE", "")
EP_MODULE_ID = os.environ.get("EP_MODULE_ID", "faster-whisper")

MODULE_NAME = "Faster-Whisper ASR"
MODULE_VERSION = "1.1.0"

# 请求级 params.model → module.toml [[models]] id / target_dir 映射（全部服务 transcribe）
MODEL_TARGET_DIRS = {
    "large-v3": "faster-whisper-large-v3",
    "medium": "faster-whisper-medium",
    "small": "faster-whisper-small",
    "tiny": "faster-whisper-tiny",
    "tiny-en": "faster-whisper-tiny.en",
    "base": "faster-whisper-base",
    "base-en": "faster-whisper-base.en",
    "small-en": "faster-whisper-small.en",
    "medium-en": "faster-whisper-medium.en",
    "large-v1": "faster-whisper-large-v1",
    "large-v2": "faster-whisper-large-v2",
}
_TARGET_DIR_TO_MODEL_ID = {target: mid for mid, target in MODEL_TARGET_DIRS.items()}
MODEL_IDS = tuple(MODEL_TARGET_DIRS)

# 记录 import 时的 env 值：兼容 daemon 进程级注入，也兼容测试运行期 monkeypatch
# adapter.EP_* 全局或环境变量两种方式。
_IMPORT_EP_MODEL_DIR = EP_MODEL_DIR
_IMPORT_EP_MODEL_ID = EP_MODEL_ID
_IMPORT_EP_MODELS_ROOT = EP_MODELS_ROOT

logger = logging.getLogger(EP_MODULE_ID)


class _EpProgress:
    """[EP-PROGRESS] 进度上报：msg 以 0–100 整数开头，前端取首个整数。

    百分比单调递增；同类事件节流（步进 ≥ min_step_pct 或距上次 ≥
    min_interval_s 才打印）；100 恒定上报。仅 print(flush=True)。
    """

    __slots__ = ("_min_step", "_min_interval", "_last_pct", "_last_ts")

    def __init__(self, min_step_pct: int = 1, min_interval_s: float = 0.5) -> None:
        self._min_step = max(1, int(min_step_pct))
        self._min_interval = float(min_interval_s)
        self._last_pct = -1
        self._last_ts = 0.0

    def report(self, pct: int, msg: str = "") -> None:
        pct = max(0, min(100, int(pct)))
        if pct < self._last_pct:
            return
        now = time.monotonic()
        if (
            pct < 100
            and self._last_pct >= 0
            and (pct - self._last_pct) < self._min_step
            and (now - self._last_ts) < self._min_interval
        ):
            return
        self._last_pct = pct
        self._last_ts = now
        text = f"{pct} {msg}".strip()
        print(f"[EP-PROGRESS] {text}", flush=True)

# ── 计算类型映射 ──────────────────────────────────────────
COMPUTE_TYPE_MAP = {
    "cuda": "float16",
    "rocm": "float16",
    "cpu": "int8",
}

DEVICE_MAP = {
    "cuda": "cuda",
    "rocm": "cuda",
    "cpu": "cpu",
}

# ── CUDA 不可用特征（加载期 CPU 回落判定）──────────────────
# 只识别「本机用不了 CUDA」这一类：CTranslate2 包未编译 CUDA、驱动版本不足、
# CUDA 运行库（libcudart / libcublas / libcudnn）缺失、无可见 GPU。模型文件
# 缺失、显存不足（out of memory）、参数错误等一律不命中，保持原样抛出。
CUDA_UNAVAILABLE_MARKERS = (
    "not compiled with cuda support",
    "cuda driver version is insufficient",
    "libcudart",
    "cublas",
    "libcudnn",
    "no cuda-capable device",
    "cuda is not available",
)

# CPU 回落时 int8 不可用（如部分 ARM 构建）→ 才再试 float32 的判定特征。
CPU_COMPUTE_UNSUPPORTED_MARKERS = (
    "int8",
    "compute type",
    "compute_type",
)


def _exc_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _is_cuda_unavailable_error(exc: BaseException) -> bool:
    """异常信息是否命中 CUDA 不可用特征（见 CUDA_UNAVAILABLE_MARKERS）。"""
    text = _exc_text(exc).lower()
    return any(marker in text for marker in CUDA_UNAVAILABLE_MARKERS)


def _is_compute_type_error(exc: BaseException) -> bool:
    text = _exc_text(exc).lower()
    return any(marker in text for marker in CPU_COMPUTE_UNSUPPORTED_MARKERS)


def _load_on_cpu(whisper_model_cls, model_dir: Path) -> tuple:
    """CPU 回落加载：先 int8；仅当报错指向 compute_type 不可用时再试 float32。
    返回 (model, compute_type)；失败抛出最后一次异常。"""
    try:
        logger.info("Loading model on CPU | compute_type=int8")
        return (
            whisper_model_cls(str(model_dir), device="cpu", compute_type="int8"),
            "int8",
        )
    except Exception as exc:
        if not _is_compute_type_error(exc):
            raise
        logger.warning("CPU int8 unavailable (%s); retrying with float32", exc)
        return (
            whisper_model_cls(str(model_dir), device="cpu", compute_type="float32"),
            "float32",
        )

# ── 模型状态 ──────────────────────────────────────────────
model = None
model_device = "cpu"  # 模型实际加载所用设备（回退后为 cpu）
model_compute_type: Optional[str] = None  # 模型实际加载所用精度（compute_type）
model_load_error: Optional[str] = None
# 「请求 GPU 但实际回落 CPU」的英文原因（/info 的 degraded_reason 优先用它）
model_fallback_reason: Optional[str] = None
# 当前已加载变体 id / 目录（显式 params.model 与缺省请求共用）
loaded_model_id: Optional[str] = None
loaded_model_dir: Optional[str] = None
# 模型加载/变体切换/精度换载互斥（推理不受此锁保护，请求持有模型对象快照）
_MODEL_LOCK = threading.RLock()

# ── 有效后端自描述（ADAPTER_API.md §2.2.2）─────────────────
_degraded_warned = False


def _requested_device() -> str:
    """请求设备：EP_DEVICE 形如 "cuda:0"/"cpu"；裸后端名回退 EP_BACKEND。"""
    dev = str(EP_DEVICE or "").strip().lower()
    if dev.startswith(("cuda", "rocm", "hip", "cpu")):
        return dev
    if str(EP_BACKEND or "").strip().lower() in ("cuda", "rocm", "hip"):
        try:
            idx = int(EP_DEVICE_INDEX or 0)
        except ValueError:
            idx = 0
        return f"cuda:{idx}"
    return "cpu"


def _is_gpu(device: Optional[str]) -> bool:
    return bool(device) and str(device).split(":")[0] in ("cuda", "rocm", "hip", "gpu")


def _actual_device_and_compute() -> tuple:
    """读已加载模型对象的实际设备/精度；读不到回退加载时记录值。"""
    if model is None:
        return None, None
    device: Optional[str] = None
    compute: Optional[str] = None
    for holder in (getattr(model, "model", None), model):  # ctranslate2.Whisper / WhisperModel
        if holder is None:
            continue
        d = getattr(holder, "device", None)
        if isinstance(d, str) and d:
            device = d
        c = getattr(holder, "compute_type", None)
        if isinstance(c, str) and c:
            compute = c
        if device and compute:
            break
    return (device or model_device or None), (compute or model_compute_type or None)


def _backend_report() -> dict:
    """torch/CTranslate2 系「有效后端」自描述：报告**实际**设备，非请求值。"""
    global _degraded_warned
    requested = _requested_device()
    actual, compute = _actual_device_and_compute()
    degraded = bool(actual) and _is_gpu(requested) and not _is_gpu(actual)
    reason = ""
    if degraded:
        reason = model_fallback_reason or (
            f"请求 {requested} 但实际运行在 {actual}（compute_type={compute or '未知'}）"
        )
        if not _degraded_warned:
            _degraded_warned = True
            logger.warning("后端静默降级：%s", reason)
    return {
        "device": actual,
        "requested_device": requested,
        "compute_type": compute,
        "degraded": degraded,
        "degraded_reason": reason,
    }


# ── 请求级模型变体覆盖（params.model）────────────────────

def _active_model_dir_path() -> Optional[Path]:
    """EP_MODEL_DIR（兼容运行期 env 与 monkeypatch 模块全局两种方式）。"""
    raw = EP_MODEL_DIR
    if raw == _IMPORT_EP_MODEL_DIR:
        raw = os.environ.get("EP_MODEL_DIR", raw)
    raw = str(raw or "").strip()
    return Path(raw) if raw else None


def _active_model_id() -> str:
    """激活变体 id：EP_MODEL_ID。"""
    mid = EP_MODEL_ID
    if mid == _IMPORT_EP_MODEL_ID:
        mid = os.environ.get("EP_MODEL_ID", mid)
    return str(mid or "").strip()


def _models_root_path() -> Optional[Path]:
    """EP_MODELS_ROOT：所有变体目录的根。"""
    raw = EP_MODELS_ROOT
    if raw == _IMPORT_EP_MODELS_ROOT:
        raw = os.environ.get("EP_MODELS_ROOT", raw)
    raw = str(raw or "").strip()
    return Path(raw) if raw else None


def _model_dir_problem(directory: Path) -> tuple:
    """变体目录最小权重校验：目录存在且包含 CTranslate2 权重 model.bin。"""
    if not directory.is_dir():
        return False, f"目录不存在: {directory}"
    if not (directory / "model.bin").is_file():
        return False, f"缺少权重文件 model.bin: {directory}"
    return True, ""


def _infer_model_id_from_dir(directory: Path) -> Optional[str]:
    inferred = _TARGET_DIR_TO_MODEL_ID.get(directory.name)
    if inferred is not None:
        return inferred
    active_id = _active_model_id()
    return active_id if active_id in MODEL_TARGET_DIRS else None


def resolve_model_dir(model_id: str) -> tuple:
    """显式模型 id → (目录, 失败详情)。

    EP_MODELS_ROOT/<target_dir> 优先；仅当请求的正是激活变体 EP_MODEL_ID
    时才回退 EP_MODEL_DIR。其它变体缺失不回退、不借用当前已加载模型。
    """
    target_dir = MODEL_TARGET_DIRS.get(model_id)
    if target_dir is None:
        return None, (
            f"Unknown model id: {model_id!r}. "
            f"Available models for transcribe: {', '.join(MODEL_IDS)}"
        )
    attempts = []
    root = _models_root_path()
    if root is not None:
        candidate = root / target_dir
        ok, why = _model_dir_problem(candidate)
        if ok:
            return candidate, ""
        attempts.append(f"EP_MODELS_ROOT/{target_dir}: {why}")
    else:
        attempts.append("EP_MODELS_ROOT 未设置")
    active_id = _active_model_id()
    if model_id == active_id:
        active_dir = _active_model_dir_path()
        if active_dir is not None:
            ok, why = _model_dir_problem(active_dir)
            if ok:
                return active_dir, ""
            attempts.append(f"EP_MODEL_DIR={active_dir}: {why}")
        else:
            attempts.append("EP_MODEL_DIR 未设置")
    else:
        attempts.append(
            f"请求变体 {model_id!r} 不是激活变体 {active_id!r}，不回退 EP_MODEL_DIR"
        )
    return None, "；".join(attempts)


def _default_model_target() -> tuple:
    """缺省（未指定 params.model）时的目标：严格沿用激活目录 EP_MODEL_DIR。"""
    active_dir = _active_model_dir_path()
    if active_dir is None:
        return None, None, "EP_MODEL_DIR 未设置"
    if not active_dir.is_dir():
        return None, None, f"EP_MODEL_DIR 不存在或不是目录: {active_dir}"
    return active_dir, _infer_model_id_from_dir(active_dir), ""


def _parse_model_param(params: dict) -> tuple:
    """params.model → (model_id 或 None, 错误信息 或 None)。空/null 保持缺省行为。"""
    raw = params.get("model")
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return None, "params.model must be a string (or omitted/empty/null)"
    model_id = raw.strip()
    if not model_id:
        return None, None
    if model_id not in MODEL_TARGET_DIRS:
        return None, (
            f"Unknown model id: {model_id!r}. "
            f"Available models for transcribe: {', '.join(MODEL_IDS)}"
        )
    return model_id, None


def _load_model_from_dir_locked(model_dir: Path, target_model_id: Optional[str]) -> bool:
    """调用方必须持有 _MODEL_LOCK。

    成功时原子替换全局模型引用并记录 loaded_model_id / loaded_model_dir；
    失败时不替换现有全局请求（切换路径会先释放旧全局引用再调用本函数）。
    """
    global model, model_device, model_compute_type, model_load_error
    global model_fallback_reason, loaded_model_id, loaded_model_dir

    model_fallback_reason = None
    try:
        from faster_whisper import WhisperModel

        device = DEVICE_MAP.get(EP_BACKEND, "cpu")
        compute_type = COMPUTE_TYPE_MAP.get(EP_BACKEND, "int8")
        loaded_compute_type = compute_type
        display_id = target_model_id or _active_model_id()
        logger.info(
            "Loading model from %s | model=%s device=%s compute_type=%s",
            model_dir, display_id, device, compute_type,
        )
        try:
            new_model = WhisperModel(
                str(model_dir),
                device=device,
                compute_type=compute_type,
            )
        except Exception as exc:
            if _is_gpu(device) and _is_cuda_unavailable_error(exc):
                # 本机 CT2 无 CUDA 构建 / CUDA 运行库缺失：回落 CPU 重试一次。
                # 其它异常（模型文件缺失、显存不足、参数错误）保持原样抛出。
                model_fallback_reason = (
                    f"requested {_requested_device()} but running on cpu: the installed "
                    f"CTranslate2 package was not compiled with CUDA support or the CUDA "
                    f"runtime libraries are unavailable; original error: "
                    f"{' '.join(str(exc).split())[:200]}"
                )
                logger.warning("%s; retrying on CPU", model_fallback_reason)
                device = "cpu"
                new_model, loaded_compute_type = _load_on_cpu(WhisperModel, model_dir)
            elif isinstance(exc, ValueError):
                # 部分 GPU（如 Tesla P4）不支持 float16，回退到 int8
                fallback = "int8"
                logger.warning(
                    "compute_type=%s not supported, falling back to %s",
                    compute_type, fallback,
                )
                new_model = WhisperModel(
                    str(model_dir),
                    device=device,
                    compute_type=fallback,
                )
                loaded_compute_type = fallback
            else:
                raise
        model = new_model
        model_device = device
        model_compute_type = loaded_compute_type
        loaded_model_id = target_model_id
        loaded_model_dir = str(model_dir)
        model_load_error = None
        logger.info("Model loaded successfully | model=%s dir=%s", display_id, model_dir)
        _EpProgress().report(5, "model loaded")
        return True
    except Exception as exc:
        model_load_error = f"Failed to load model: {exc}"
        logger.exception(model_load_error)
        return False


def _load_model():
    """启动缺省加载：沿用 EP_MODEL_DIR；仅有 EP_MODELS_ROOT 时按激活 id 定位。"""
    global model_load_error
    target_dir, target_id, detail = _default_model_target()
    if target_dir is None:
        active_dir = _active_model_dir_path()
        if active_dir is None:
            model_load_error = "EP_MODEL_DIR environment variable is not set"
        else:
            model_load_error = f"Model directory not found: {active_dir}"
        logger.error("%s (%s)", model_load_error, detail)
        return
    with _MODEL_LOCK:
        _load_model_from_dir_locked(target_dir, target_id)


def _ensure_precision_locked(precision: str, model_dir: Path, target_model_id: Optional[str]) -> bool:
    """调用方必须持有 _MODEL_LOCK。精度换载失败保留旧全局模型并记录错误。"""
    global model, model_device, model_compute_type, model_load_error
    global loaded_model_id, loaded_model_dir
    if model is None:
        return True
    if model_device == "cpu":
        # 设备级回退后（GPU 故障 / CT2 无 CUDA 构建 → CPU）：保持实际加载精度，
        # 不再向 GPU 换载（否则会重新触发同一个 CUDA 加载失败）。
        return True
    if model_compute_type == precision:
        return True
    device = DEVICE_MAP.get(EP_BACKEND, "cpu")
    logger.info(
        "Reloading model with compute_type=%s (precision switch) | model=%s dir=%s",
        precision, target_model_id or loaded_model_id or _active_model_id(), model_dir,
    )
    try:
        from faster_whisper import WhisperModel

        new_model = WhisperModel(
            str(model_dir),
            device=device,
            compute_type=precision,
        )
        actual_precision = precision
    except Exception as exc:
        # 部分 GPU（Tesla P4 / sm_61）不支持高效 float16（ctranslate2 抛
        # ValueError），与初始加载路径一致：回退 int8 重试一次。
        if precision == "float16":
            logger.warning("float16 unsupported (%s); falling back to int8", exc)
            try:
                new_model = WhisperModel(
                    str(model_dir),
                    device=device,
                    compute_type="int8",
                )
                actual_precision = "int8"
            except Exception as exc_int8:
                model_load_error = f"Precision switch to int8 failed: {exc_int8}"
                logger.exception(model_load_error)
                return False
        else:
            model_load_error = f"Precision switch to {precision} failed: {exc}"
            logger.exception(model_load_error)
            return False
    model = new_model
    model_device = device
    model_compute_type = actual_precision
    loaded_model_id = target_model_id
    loaded_model_dir = str(model_dir)
    model_load_error = None
    _EpProgress().report(5, "model reloaded (precision switch)")
    return True


def _ensure_precision(precision: str) -> bool:
    """兼容旧调用的精度换载入口（加锁 + 使用当前已加载变体目录）。"""
    with _MODEL_LOCK:
        if model is None:
            return True
        if loaded_model_dir:
            model_dir = Path(loaded_model_dir)
        else:
            model_dir = _active_model_dir_path() or Path(EP_MODEL_DIR)
        return _ensure_precision_locked(precision, model_dir, loaded_model_id)


def _ensure_request_model(
    requested_model_id: Optional[str],
    precision: str,
    *,
    explicit: bool,
) -> tuple:
    """加锁解析/切换变体并调整精度，返回 (请求级模型快照, 错误响应参数元组)。

    - 显式变体：未知 id 在进入前已拒绝；此处解析目录，缺失→503；切换先释放
      旧全局引用再加载新变体，失败保留可汇报的 model_load_error。
    - 缺省：解析激活变体；若无法解析但存在已加载模型（旧行为/注入测试），沿用。
    - 已加载变体 id 相同 → 复用不重载；仅精度不同才做同变体重载。
    - 返回的 snapshot 持有模型对象引用，推理在线程中只用快照，不读全局。
    """
    global model, model_device, model_compute_type, model_load_error
    global model_fallback_reason, loaded_model_id, loaded_model_dir
    with _MODEL_LOCK:
        target_dir: Optional[Path] = None
        target_id: Optional[str] = None
        if explicit:
            assert requested_model_id is not None
            if model is not None and loaded_model_id == requested_model_id:
                target_id = requested_model_id
                target_dir = Path(loaded_model_dir) if loaded_model_dir else (
                    _active_model_dir_path() or Path(EP_MODEL_DIR or ".")
                )
            else:
                resolved, detail = resolve_model_dir(requested_model_id)
                if resolved is None:
                    return None, (
                        503,
                        "MODEL_NOT_LOADED",
                        f"Model variant '{requested_model_id}' is not installed "
                        f"(weights missing or incomplete) for capability 'transcribe'",
                        detail,
                    )
                target_dir, target_id = resolved, requested_model_id
        else:
            resolved, resolved_id, detail = _default_model_target()
            if resolved is None:
                if model is not None:
                    target_dir = Path(loaded_model_dir) if loaded_model_dir else (
                        _active_model_dir_path() or Path(EP_MODEL_DIR or ".")
                    )
                    target_id = loaded_model_id
                else:
                    return None, (
                        503,
                        "MODEL_NOT_LOADED",
                        "Model is not loaded yet",
                        model_load_error or detail,
                    )
            else:
                target_dir, target_id = resolved, resolved_id
        same = False
        if model is not None:
            if target_id is not None and loaded_model_id == target_id:
                same = True
            elif not explicit and loaded_model_id is None:
                # 兼容旧版直接注入全局模型 / 旧加载路径未记录 id 的情形。
                same = True
            elif not explicit and target_id is None:
                same = True
        if not same:
            logger.info(
                "切换 faster-whisper 模型变体: %s -> %s (dir=%s)",
                loaded_model_id or "none", target_id or "unknown", target_dir,
            )
            # 先释放旧全局引用（在飞请求的 snapshot 仍持旧对象，可安全完成）。
            model = None
            loaded_model_id = None
            loaded_model_dir = None
            model_compute_type = None
            model_load_error = None
            model_fallback_reason = None
            gc.collect()
            if not _load_model_from_dir_locked(target_dir, target_id):
                return None, (
                    503,
                    "MODEL_NOT_LOADED",
                    f"Failed to load model variant '{target_id}'",
                    model_load_error,
                )
        effective_dir = Path(loaded_model_dir) if loaded_model_dir else target_dir
        effective_id = loaded_model_id if loaded_model_id is not None else target_id
        if not _ensure_precision_locked(precision, effective_dir, effective_id):
            return None, (
                503,
                "MODEL_LOAD_ERROR",
                f"Failed to switch model precision to {precision}",
                model_load_error,
            )
        snapshot = {
            "model": model,
            "device": model_device,
            "compute_type": model_compute_type,
            "model_id": loaded_model_id or effective_id,
            "model_dir": loaded_model_dir or str(effective_dir),
        }
        return snapshot, None


def _reload_model_on_cpu_for(
    model_dir: Path,
    target_model_id: Optional[str],
) -> tuple:
    """为指定变体快照加载 CPU 回退模型，返回 (新模型或 None, 错误信息或 None)。

    仅当全局仍指向同一变体时才替换全局，避免在飞请求的回退覆盖其它请求
    刚刚切换好的新变体；无论是否替换，新模型都会返回给发起回退的请求重试。
    """
    global model, model_device, model_compute_type, model_load_error, model_fallback_reason
    with _MODEL_LOCK:
        try:
            from faster_whisper import WhisperModel

            logger.warning(
                "Reloading model on CPU (device-level fallback) | model=%s dir=%s",
                target_model_id or loaded_model_id or _active_model_id(), model_dir,
            )
            new_model, new_compute = _load_on_cpu(WhisperModel, model_dir)
        except Exception as exc:
            error = f"CPU fallback reload failed: {exc}"
            same = model is not None and (
                loaded_model_dir is None or loaded_model_dir == str(model_dir)
            ) and (
                target_model_id is None
                or loaded_model_id in (None, target_model_id)
            )
            if same:
                model_load_error = error
            logger.exception(error)
            return None, error
        same = model is not None and (
            loaded_model_dir is None or loaded_model_dir == str(model_dir)
        ) and (
            target_model_id is None
            or loaded_model_id in (None, target_model_id)
        )
        if same:
            model = new_model
            model_device = "cpu"
            model_compute_type = new_compute
            model_load_error = None
            model_fallback_reason = (
                f"requested {_requested_device()} but running on cpu after a GPU inference failure"
            )
        else:
            logger.info("CPU 回退模型仅用于当前请求（全局引擎已切换为其它变体）")
        return new_model, None


def _reload_model_on_cpu() -> bool:
    """GPU 推理失败时的设备级回退：以 CPU 重新加载当前变体。成功返回 True。"""
    if loaded_model_dir:
        model_dir = Path(loaded_model_dir)
    else:
        model_dir = _active_model_dir_path() or Path(EP_MODEL_DIR)
    new_model, _error = _reload_model_on_cpu_for(model_dir, loaded_model_id)
    return new_model is not None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """启动时加载模型，关闭时释放资源"""
    _load_model()
    yield
    global model, loaded_model_id, loaded_model_dir, model_compute_type
    if model is not None:
        del model
        model = None
    loaded_model_id = None
    loaded_model_dir = None
    model_compute_type = None


app = FastAPI(title=MODULE_NAME, version=MODULE_VERSION, lifespan=lifespan)


# ── 辅助函数 ──────────────────────────────────────────────

def error_response(status_code: int, error_code: str, message: str, detail: Optional[str] = None):
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
            "detail": detail,
        },
    )


def _parse_params(raw: Union[dict, str, None]) -> dict:
    """解析参数，支持 dict 或 JSON 字符串"""
    if raw is None:
        return {}
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return raw


def _clamp_beam_size(value) -> int:
    try:
        v = int(value)
        return max(1, min(20, v))
    except (TypeError, ValueError):
        return 5


PRECISION_OPTIONS = ("float16", "int8")


def _resolve_precision(requested) -> str:
    """请求精度 → 实际 compute_type：CPU 强制 int8（即使参数 float16）。"""
    if EP_BACKEND == "cpu" or str(EP_DEVICE).startswith("cpu"):
        return "int8"
    if isinstance(requested, str) and requested in PRECISION_OPTIONS:
        return requested
    return "float16"


def _ensure_precision(precision: str) -> bool:
    """确保模型以指定精度加载；已一致时不动作。重新加载失败时返回 False
    （model_load_error 已内含原因，旧模型保留）。"""
    global model, model_device, model_compute_type, model_load_error
    if model is None:
        return True
    if model_device == "cpu":
        # 设备级回退后（GPU 故障 / CT2 无 CUDA 构建 → CPU）：保持实际加载精度，
        # 不再向 GPU 换载（否则会重新触发同一个 CUDA 加载失败）。
        return True
    if model_compute_type == precision:
        return True
    try:
        from faster_whisper import WhisperModel

        device = DEVICE_MAP.get(EP_BACKEND, "cpu")
        logger.info(
            "Reloading model with compute_type=%s (precision switch)", precision,
        )
        model = WhisperModel(
            str(Path(EP_MODEL_DIR)),
            device=device,
            compute_type=precision,
        )
        model_device = device
        model_compute_type = precision
        model_load_error = None
        _EpProgress().report(5, "model reloaded (precision switch)")
        return True
    except Exception as exc:
        # 部分 GPU（Tesla P4 / sm_61）不支持高效 float16（ctranslate2 抛
        # ValueError），与初始加载路径一致：回退 int8 重试一次。
        if precision == "float16":
            logger.warning("float16 unsupported (%s); falling back to int8", exc)
            return _ensure_precision("int8")
        model_load_error = f"Precision switch to {precision} failed: {exc}"
        logger.exception(model_load_error)
        return False


# ── 并发闸（N1X 吞吐：waifu2x 模式推广）────────────────────
# 容量 = EP_ASR_MAX_CONCURRENT（缺省 1 = 单槽，行为与旧版一致），与
# module.toml `[compute] max_concurrent` 声明及 EP 准入器同口径；EP 动态
# 准入是第一道闸，本闸兜底——超发请求排队（EP_ASR_QUEUE_TIMEOUT 秒，
# 缺省 600）而非立即 503，超时才拒绝。asyncio 原生信号量：排队取消语义
# 干净（线程版信号量在 3.12+ wait_for 下超时不会触发）。按事件循环惰性
# 构建：模块级信号量会绑定首个使用的 loop（测试/多 loop 场景下跨 loop
# 使用直接 RuntimeError）。
_GATE_REF: Optional[tuple] = None
_GATE_LOCK = threading.Lock()


def _max_concurrent() -> int:
    try:
        return max(1, int(os.environ.get("EP_ASR_MAX_CONCURRENT", "1") or "1"))
    except ValueError:
        return 1


def _get_gate() -> asyncio.Semaphore:
    global _GATE_REF
    loop = asyncio.get_running_loop()
    with _GATE_LOCK:
        if _GATE_REF is None or _GATE_REF[0] is not loop:
            _GATE_REF = (loop, asyncio.Semaphore(_max_concurrent()))
        return _GATE_REF[1]


def _queue_timeout_secs() -> float:
    try:
        return float(os.environ.get("EP_ASR_QUEUE_TIMEOUT", "600") or "600")
    except ValueError:
        return 600.0


# 并发槽位共享同一模型实例（CT2 模型对象支持并发推理，稳态同精度下槽间
# 真并行：VAD/特征提取释放 GIL 与 GPU 前向重叠）。混合精度的并发请求在
# 模型重载窗口不保证（重载为原子换引用，旧对象由在飞线程持有存活）——
# 扇出切片工作负载应使用同精度，见 README。
def _slots_busy_error() -> dict:
    return error_response(
        503, "QUEUE_FULL",
        f"all {_max_concurrent()} inference slots busy for "
        f"over {_queue_timeout_secs():.0f}s; retry later",
    )


def _srt_timestamp(seconds: float) -> str:
    """秒 → SRT 时间戳 HH:MM:SS,mmm"""
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _segments_to_srt(segments) -> str:
    """识别片段 → SRT 字幕文本"""
    lines = []
    for idx, seg in enumerate(segments, start=1):
        lines.append(str(idx))
        lines.append(
            f"{_srt_timestamp(seg['start'])} --> {_srt_timestamp(seg['end'])}"
        )
        lines.append(seg.get("text", "").strip())
        lines.append("")
    return "\n".join(lines)


# ── 标准端点 ──────────────────────────────────────────────

@app.get("/health")
def health():
    if model is None:
        return JSONResponse(
            status_code=503,
            content={"status": "loading", "detail": model_load_error},
        )
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "module_id": EP_MODULE_ID,
        "name": MODULE_NAME,
        "version": MODULE_VERSION,
        "model_id": EP_MODEL_ID,
        "loaded_model_id": loaded_model_id,
        "loaded_model_dir": loaded_model_dir,
        "backend": EP_BACKEND,
        **_backend_report(),
        "max_concurrent": _max_concurrent(),
        "capabilities": [
            {
                "name": "transcribe",
                "input_type": "audio",
                "output_type": "json",
                "params": {
                    "precision": {"type": "select", "options": ["float16", "int8"], "default": "float16"},
                    "language": {"type": "string", "default": "auto"},
                    "timestamps": {"type": "boolean", "default": True},
                    "beam_size": {"type": "integer", "default": 5, "min": 1, "max": 20},
                    "vad_filter": {"type": "boolean", "default": True},
                    "condition_on_previous": {"type": "boolean", "default": True},
                },
            }
        ],
    }


# ── 推理端点 ──────────────────────────────────────────────

@app.post("/predict/{capability}")
async def predict(
    capability: str,
    request: Request,
    file: Optional[UploadFile] = File(None),
    params_form: Optional[str] = Form(None, alias="params"),
):
    # 1) 校验 capability
    if capability != "transcribe":
        return error_response(
            404, "INVALID_CAPABILITY",
            f"Unknown capability: {capability}",
            "Supported capabilities: transcribe",
        )

    # 2) 解析输入 —— 根据 Content-Type 区分 multipart 与 JSON
    content_type = request.headers.get("content-type", "")
    audio_path: Optional[str] = None
    params_dict: dict = {}
    tmp_file: Optional[Path] = None
    gate = None
    gate_acquired = False

    try:
        if "multipart/form-data" in content_type:
            # 格式 A: multipart 文件上传
            params_dict = _parse_params(params_form)
            if file is not None and file.filename:
                work_dir = Path(EP_WORKSPACE or tempfile.gettempdir()) / EP_MODULE_ID
                work_dir.mkdir(parents=True, exist_ok=True)
                tmp_file = work_dir / file.filename
                tmp_file.write_bytes(await file.read())
                audio_path = str(tmp_file)
            else:
                return error_response(
                    400, "INVALID_INPUT",
                    "No file provided in multipart request",
                )
        else:
            # 格式 B/C: JSON body
            try:
                body = await request.json()
            except Exception:
                return error_response(
                    400, "INVALID_INPUT",
                    "Request body is not valid JSON",
                )
            params_dict = _parse_params(body.get("params"))
            audio_path = body.get("input_path")
            if not audio_path:
                return error_response(
                    400, "INVALID_INPUT",
                    "No input provided: need 'input_path' in JSON body or 'file' in multipart",
                )

        # 3) 校验文件存在
        if not Path(audio_path).is_file():
            return error_response(
                400, "FILE_NOT_FOUND",
                f"Input file not found: {audio_path}",
            )

        # 4) 提取参数
        language = params_dict.get("language", "auto")
        if language == "auto":
            language = None
        word_timestamps = bool(params_dict.get("timestamps", True))
        beam_size = _clamp_beam_size(params_dict.get("beam_size", 5))
        vad_filter = bool(params_dict.get("vad_filter", True))
        condition_on_previous = bool(params_dict.get("condition_on_previous", True))
        precision = _resolve_precision(params_dict.get("precision", "float16"))
        # 请求级模型变体覆盖：缺省/空串/null 完全保持原有激活变体行为。
        requested_model, model_param_error = _parse_model_param(params_dict)
        if model_param_error is not None:
            return error_response(400, "INVALID_PARAMS", model_param_error)
        if requested_model is None and model is None:
            return error_response(
                503, "MODEL_NOT_LOADED",
                "Model is not loaded yet",
                model_load_error,
            )

        # 5) 并发闸（N1X 吞吐）：容量 = EP_ASR_MAX_CONCURRENT（与 module.toml
        #    `[compute] max_concurrent` 及 EP 准入器同口径）；超发请求排队，
        #    超时 503 QUEUE_FULL。精度切换（可能重载模型）在槽内执行。
        try:
            gate = _get_gate()
            await asyncio.wait_for(gate.acquire(), timeout=_queue_timeout_secs())
            gate_acquired = True
        except asyncio.TimeoutError:
            return _slots_busy_error()

        snapshot, model_error = _ensure_request_model(
            requested_model, precision, explicit=requested_model is not None,
        )
        if model_error is not None:
            return error_response(*model_error)
        used_model_id = snapshot.get("model_id") or _active_model_id()
        snapshot_device = snapshot.get("device") or "cpu"
        snapshot_dir = snapshot.get("model_dir")

        # 6) 执行推理（GPU 失败时设备级回退 CPU 重试一次）。
        #    asyncio.to_thread 解除事件循环阻塞：转写期间 health/心跳/其他
        #    槽位请求正常流转（旧实现同步调用会冻住整个服务）。
        progress = _EpProgress(min_step_pct=5)

        def _do_transcribe(model_obj, model_id_used: str):
            t0 = time.perf_counter()
            segments_gen, transcribe_info = model_obj.transcribe(
                audio_path,
                language=language,
                beam_size=beam_size,
                vad_filter=vad_filter,
                word_timestamps=word_timestamps,
                condition_on_previous_text=condition_on_previous,
            )

            total_duration = float(getattr(transcribe_info, "duration", 0.0) or 0.0)

            # 消费生成器
            segments_out = []
            full_text_parts = []
            for seg in segments_gen:
                seg_data = {
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "text": seg.text.strip(),
                }
                if word_timestamps and seg.words:
                    seg_data["words"] = [
                        {
                            "start": round(w.start, 3),
                            "end": round(w.end, 3),
                            "word": w.word,
                            "probability": round(w.probability, 4),
                        }
                        for w in seg.words
                    ]
                segments_out.append(seg_data)
                full_text_parts.append(seg.text.strip())
                if total_duration > 0:
                    ratio = min(max(seg.end / total_duration, 0.0), 1.0)
                    progress.report(
                        5 + int(ratio * 90),
                        f"segment {min(seg.end, total_duration):.1f}/{total_duration:.1f}s",
                    )

            elapsed = round(time.perf_counter() - t0, 3)
            full_text = " ".join(full_text_parts)

            return {
                "status": "completed",
                "output_type": "json",
                "result": {
                    "text": full_text,
                    "segments": segments_out,
                    "language": transcribe_info.language,
                    "duration_seconds": round(transcribe_info.duration, 3),
                    "model": model_id_used,
                    "model_id": model_id_used,
                },
                "output_path": None,
                "elapsed_seconds": elapsed,
                "model": model_id_used,
                "model_id": model_id_used,
            }

        try:
            result = await asyncio.to_thread(_do_transcribe, snapshot["model"], used_model_id)
        except Exception as exc:
            if snapshot_device != "cpu":
                fallback_dir = Path(snapshot_dir) if snapshot_dir else (
                    _active_model_dir_path() or Path(EP_MODEL_DIR)
                )
                cpu_model, cpu_error = _reload_model_on_cpu_for(
                    fallback_dir, snapshot.get("model_id"),
                )
                if cpu_model is not None:
                    logger.warning(
                        "GPU inference failed (%s); retrying on CPU", exc,
                    )
                    try:
                        result = await asyncio.to_thread(_do_transcribe, cpu_model, used_model_id)
                    except Exception as exc_cpu:
                        logger.exception("Inference failed on CPU")
                        return error_response(
                            500, "INFERENCE_ERROR",
                            f"Transcription failed: {exc_cpu}",
                        )
                else:
                    logger.exception("GPU inference failed; CPU fallback unavailable")
                    return error_response(
                        500, "INFERENCE_ERROR",
                        f"Transcription failed: {exc}",
                        cpu_error,
                    )
            else:
                logger.exception("Inference failed")
                return error_response(
                    500, "INFERENCE_ERROR",
                    f"Transcription failed: {exc}",
                )

        progress.report(100, "transcribe done")

        # 7) 文件导出：output_format=srt 时把识别结果写成字幕文件
        #    （output_path 由管线执行器注入，见 MODULE_SPEC 模块产物协议）
        output_format = str(params_dict.get("output_format") or "json").lower()
        output_path = params_dict.get("output_path")
        if output_format == "srt" and output_path:
            try:
                srt_text = _segments_to_srt(result["result"]["segments"])
                Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                Path(output_path).write_text(srt_text, encoding="utf-8")
                logger.info("SRT written to %s", output_path)
                return {
                    "status": "completed",
                    "output_type": "file",
                    "result": str(output_path),
                    "output_path": str(output_path),
                    "elapsed_seconds": result["elapsed_seconds"],
                    "model": used_model_id,
                    "model_id": used_model_id,
                }
            except Exception as exc:
                logger.exception("SRT export failed")
                return error_response(
                    500, "EXPORT_ERROR",
                    f"SRT export failed: {exc}",
                )
        return result
    finally:
        # 并发槽位释放（旗标守卫：闸门获取失败/排队取消路径不误放）
        if gate_acquired:
            try:
                gate.release()
            except Exception:
                logger.exception("gate release failed")
        # 清理临时文件
        if tmp_file is not None and tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass


# ── 启动 ──────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    # 绑定地址读 EP_HOST（daemon 注入，缺省回环）——硬编码 0.0.0.0 会触发
    # Windows 防火墙弹窗，见 ep-core process.rs build_module_env（EP_HOST=127.0.0.1）
    uvicorn.run(app, host=os.getenv("EP_HOST", "127.0.0.1"), port=EP_PORT, log_level="info")
