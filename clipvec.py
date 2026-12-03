# -*- coding: utf-8 -*-
"""CLIP 语义向量（可选重型层）。

用 onnxruntime 跑一个 CLIP 图像编码器，把图变成一个 512 维语义向量，
按余弦相似度比对。它认的是「画面内容像不像」，所以：

  * 同一角色换了构图/配色/姿势的那类变体（pHash 认不出、颜色闸门会拦
    的那种，比如各种奶龙二创），语义上仍然很像，CLIP 能兜住；
  * 两张内容完全不同的图余弦相似度通常低于 0.75，误伤风险低。

设计原则：
  * 完全可选：clip_enabled 默认关；onnxruntime 或模型文件缺失时
    active=False，主流程静默跳过，绝不影响原有识别链路；
  * 向量不落盘（黑名单规模是几十到几百张，内存里现算足够），按图片
    字节的 blake2b 摘要做 LRU 缓存；
  * 模型优先用 clip_model_path 指定的本地文件，其次找
    <data_dir>/models/clip_image_encoder.onnx；clip_auto_download 打开
    时可以从 clip_model_url 自动下载。
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

import numpy as np

try:  # 离线单测环境没有 astrbot 包，退到标准 logging
    from astrbot.api import logger
except Exception:
    import logging
    logger = logging.getLogger("astrbot_plugin_emoji_ban")

try:
    from PIL import Image
except Exception:
    Image = None

# CLIP 官方预处理参数
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_INPUT_SIZE = 224


def cosine(a, b) -> float:
    """两个向量的余弦相似度；任一为零向量时返回 0。"""
    try:
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
    except Exception:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class ClipEncoder:
    """CLIP 图像编码器封装。懒加载 onnxruntime 与模型，失败自动降级。"""

    def __init__(self, get_config: Callable, data_dir) -> None:
        self._get = get_config
        self.data_dir = Path(data_dir)
        self._session = None
        self._input_name = ""
        self._failed = False
        self.load_error = ""
        self._cache: Dict[str, Optional[list]] = {}
        self._cache_limit = 256
        self._lock = threading.Lock()

    # ---------------------------------------------------------- 配置
    @property
    def enabled(self) -> bool:
        try:
            return bool(self._get("clip_enabled", False))
        except Exception:
            return False

    @property
    def threshold(self) -> float:
        try:
            value = float(self._get("clip_threshold", 0.90))
        except Exception:
            value = 0.90
        return max(0.5, min(1.0, value))

    @property
    def active(self) -> bool:
        return self.enabled and self._session is not None

    def _model_path(self) -> Optional[Path]:
        raw = ""
        try:
            raw = str(self._get("clip_model_path", "") or "").strip()
        except Exception:
            raw = ""
        if raw:
            p = Path(raw)
            if p.is_file():
                return p
        local = self.data_dir / "models" / "clip_image_encoder.onnx"
        return local if local.is_file() else None

    def ensure_model(self) -> Optional[Path]:
        """本地有模型直接用；开了自动下载就去拉。返回模型路径或 None。"""
        path = self._model_path()
        if path is not None:
            return path
        try:
            auto = bool(self._get("clip_auto_download", False))
        except Exception:
            auto = False
        if not auto:
            return None
        try:
            url = str(self._get("clip_model_url", "") or "").strip()
        except Exception:
            url = ""
        if not url:
            return None
        local = self.data_dir / "models" / "clip_image_encoder.onnx"
        try:
            local.parent.mkdir(parents=True, exist_ok=True)
            import urllib.request
            tmp = local.with_suffix(".tmp")
            logger.info(f"[表情包黑名单] 开始下载 CLIP 模型: {url}")
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            import os
            os.replace(tmp, local)
            logger.info(f"[表情包黑名单] CLIP 模型已下载到 {local}")
            return local
        except Exception as exc:
            logger.warning(f"[表情包黑名单] CLIP 模型下载失败: {exc}")
            return None

    def _load_session(self) -> bool:
        with self._lock:
            if self._session is not None:
                return True
            if self._failed:
                return False
            try:
                import onnxruntime
            except Exception as exc:
                self._failed = True
                self.load_error = f"onnxruntime 未安装: {exc}"
                return False
            path = self.ensure_model()
            if not path:
                self._failed = True
                self.load_error = "没有可用的 CLIP 模型（clip_model_path / 自动下载）"
                return False
            try:
                session = onnxruntime.InferenceSession(
                    str(path), providers=["CPUExecutionProvider"]
                )
                self._input_name = session.get_inputs()[0].name
                self._session = session
                logger.info(f"[表情包黑名单] CLIP 编码器已加载: {path}")
                return True
            except Exception as exc:
                self._failed = True
                self.load_error = f"{type(exc).__name__}: {exc}"
                return False

    # ---------------------------------------------------------- 推理
    def _preprocess(self, data: bytes) -> Optional[np.ndarray]:
        """CLIP 标准预处理：短边缩放 224 再中心裁剪，减均值除方差。"""
        if Image is None:
            return None
        try:
            import io
            img = Image.open(io.BytesIO(data))
            try:
                img.seek(0)
            except Exception:
                pass
            img = img.convert("RGB")
            w, h = img.size
            scale = _INPUT_SIZE / min(w, h)
            img = img.resize(
                (max(1, int(w * scale + 0.5)), max(1, int(h * scale + 0.5))),
                Image.BICUBIC,
            )
            w, h = img.size
            left = (w - _INPUT_SIZE) // 2
            top = (h - _INPUT_SIZE) // 2
            img = img.crop((left, top, left + _INPUT_SIZE, top + _INPUT_SIZE))
            arr = np.asarray(img, dtype=np.float32) / 255.0
            arr = (arr - _MEAN) / _STD
            return arr.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        except Exception as exc:
            logger.debug(f"[表情包黑名单] CLIP 预处理失败: {exc}")
            return None

    def embed(self, data: bytes) -> Optional[list]:
        """图片字节 -> 归一化语义向量；不可用/失败返回 None（调用方跳过）。"""
        if not data:
            return None
        key = hashlib.blake2b(data, digest_size=16).hexdigest()
        if key in self._cache:
            return self._cache[key]
        vector = None
        if self._load_session():
            tensor = self._preprocess(data)
            if tensor is not None:
                try:
                    out = self._session.run(None, {self._input_name: tensor})
                    vec = np.asarray(out[0]).reshape(-1).astype(np.float32)
                    norm = float(np.linalg.norm(vec))
                    if norm > 0:
                        vector = [float(x) for x in (vec / norm)]
                except Exception as exc:
                    logger.debug(f"[表情包黑名单] CLIP 推理失败: {exc}")
        with self._lock:
            if len(self._cache) >= self._cache_limit:
                self._cache.clear()
            self._cache[key] = vector
        return vector
