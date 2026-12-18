# Faster-Whisper ASR Module

基于 [faster-whisper](https://github.com/SYSTRAN/faster-whisper) 的高速语音识别模块，使用 CTranslate2 推理引擎。

## 功能

- 多语言语音转文字（99 种语言）
- 词级时间戳
- VAD 静音过滤
- 支持 CUDA / ROCm / CPU 三种计算后端

## 支持的模型

| 模型 ID | 说明 | 大小 |
|---------|------|------|
| `large-v3` | 最高精度（默认） | ~3.1 GB |
| `large-v2` | 高精度 v2 | ~3.1 GB |
| `large-v1` | 高精度 v1 | ~3.1 GB |
| `medium` | 平衡精度与速度 | ~1.5 GB |
| `medium-en` | 英文专用版 medium | ~1.5 GB |
| `small` | 轻量快速 | ~500 MB |
| `small-en` | 英文专用版 small | ~500 MB |
| `base` | 快速 | ~145 MB |
| `base-en` | 英文专用版 base | ~145 MB |
| `tiny` | 最小 | ~75 MB |
| `tiny-en` | 英文专用版 tiny | ~75 MB |

英文专用模型（`-en` 后缀）对英文输入的识别速度与精度更优，其他语言请使用通用模型。

## 使用方法

### 启动

```bash
EP_PORT=18001 EP_MODEL_DIR=/path/to/model EP_DEVICE=cuda:0 python adapter.py
```

### 健康检查

```bash
curl http://localhost:18001/health
```

### 文件上传转写

```bash
curl -X POST http://localhost:18001/predict/transcribe \
  -F "file=@audio.wav" \
  -F 'params={"language":"zh","timestamps":true}'
```

### 路径转写

```bash
curl -X POST http://localhost:18001/predict/transcribe \
  -H "Content-Type: application/json" \
  -d '{"input_path": "/path/to/audio.wav", "params": {"language": "zh"}}'
```

## 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `precision` | select | `"float16"` | 推理精度：`float16`/`int8`；CPU 自动锁定 `int8` |
| `language` | string | `"auto"` | 语言代码（如 `zh`、`en`），`auto` 自动检测 |
| `timestamps` | boolean | `true` | 输出词级时间戳 |
| `beam_size` | integer | `5` | Beam 搜索宽度（1-20） |
| `vad_filter` | boolean | `true` | 启用 VAD 静音过滤 |
| `condition_on_previous` | boolean | `true` | 上下文条件推理 |

## 并发（N1X 吞吐：waifu2x 模式推广）

- GPU 侧声明 `max_concurrent = 2`（`[compute]`），经 `[compute.env]` 注入
  `EP_ASR_MAX_CONCURRENT=2`；EP 准入器按此封顶并发任务，适配器内并发闸
  （`asyncio.Semaphore`）兜底——超发请求排队（`EP_ASR_QUEUE_TIMEOUT`，
  缺省 600s），超时返回 503 `QUEUE_FULL`。
- 槽位共享同一模型实例：转写在 `asyncio.to_thread` 中执行（事件循环不再
  被阻塞，转写期间 `/health` 与其他槽位请求正常流转）；CT2 推理释放 GIL，
  并发槽位的 VAD/特征提取（CPU）与 GPU 前向相互重叠。
- **同任务扇出多请求的实例显存不重复记账**：EP 准入账本按任务计一次
  `min_vram_mb`，两槽并发时实际驻留仍是单份权重——按平台决策「超支不
  阻断」接受该低估；混合精度的并发请求在模型重载窗口不保证，扇出切片
  应使用同精度。
- 8G 级小显存卡（如 Tesla P4）建议手调回 1：`module.toml` `max_concurrent`
  与 env 注入同步改。

## 依赖

- Python >= 3.10, < 3.13
- faster-whisper >= 1.0.0
- FastAPI + uvicorn
