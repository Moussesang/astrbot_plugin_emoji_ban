# -*- coding: utf-8 -*-
"""图片感知哈希：用于「同一个表情包被压缩/转发后仍能认出来」。

两种哈希各 64 位：
  pHash —— 32x32 灰度做二维 DCT，取左上角低频 8x8 与中位数比较。
           对 JPEG 重压缩、轻微缩放、加字幕水印都能保持很小的汉明距离。
  dHash —— 9x8 灰度取相邻像素比较，对整体亮度变化不敏感，用来辅助排除误判。

只依赖 Pillow + numpy，AstrBot 自带运行环境已包含，无需额外安装。
"""

from __future__ import annotations

import io
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps

# 32x32 的 DCT-II 变换矩阵，模块加载时算一次
_DCT_SIZE = 32
_n = np.arange(_DCT_SIZE)
_k = _n.reshape(-1, 1)
_COS = np.cos(np.pi * (2 * _n + 1) * _k / (2 * _DCT_SIZE))
_SCALE = np.where(_k == 0, np.sqrt(1.0 / _DCT_SIZE), np.sqrt(2.0 / _DCT_SIZE))
_DCT_MATRIX = (_SCALE * _COS).astype(np.float32)


def _open_first_frame(data: bytes) -> Image.Image:
    """打开图片并统一成 RGB；动图只取第一帧（表情包 GIF 首帧最有辨识度）。"""
    img = Image.open(io.BytesIO(data))
    try:
        img.seek(0)
    except Exception:
        pass
    # 透明背景铺白，避免 RGBA 转 RGB 时黑色底导致哈希漂移
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return img.convert("RGB")


def _trim_uniform_border(img: Image.Image) -> Image.Image:
    """裁掉四周纯色画布，把内容放大回原尺寸。

    转发表情包时常出现「原图贴在一张白底大画布中央」，白边会让 32x32
    缩略图里有效内容变小，pHash 直接漂掉十几个比特。先找内容外接框再算
    哈希，这类变形就消失了。

    保守策略（宁可少裁，不可乱裁）：
    - 在缩小到 128px 的灰度图上找边界，JPEG 块噪声会被平均掉；
    - 必须四条边都有足够的留白（各 >= 4%），否则不裁。
      典型反例：表情包左上角有个小水印发言人，内容框会贴到左上角，
      按它裁会让画面严重偏心，同一张图的哈希反而漂得更远；
    - 裁完长宽比变化超过 15% 也不裁，说明边框不是均匀画布。
    """
    try:
        w, h = img.size
        if w < 24 or h < 24:
            return img

        scale = 128.0 / max(w, h)
        if scale < 1.0:
            small = img.convert("L").resize(
                (max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS
            )
        else:
            small = img.convert("L")
        sw, sh = small.size
        pixels = np.asarray(small, dtype=np.int16)

        border = np.concatenate([
            pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1],
        ])
        values, counts = np.unique(border, return_counts=True)
        bg = int(values[int(np.argmax(counts))])

        mask = np.abs(pixels - bg) > 16
        # 只把「占据足够比例」的行列算作内容，避免角落的小水印/角标把画框
        # 撑到几乎整张图，导致同一张图配了字之后裁边结果完全不同。
        row_ink = mask.sum(axis=1) >= max(2, int(sw * 0.12))
        col_ink = mask.sum(axis=0) >= max(2, int(sh * 0.12))
        rows = np.where(row_ink)[0]
        cols = np.where(col_ink)[0]
        if rows.size == 0 or cols.size == 0:
            return img

        top_s, bottom_s = int(rows[0]), int(rows[-1]) + 1
        left_s, right_s = int(cols[0]), int(cols[-1]) + 1

        # 四边留白都必须够，否则不裁（防小水印/角标把画框带偏）
        min_margin_x = sw * 0.04
        min_margin_y = sh * 0.04
        if (left_s < min_margin_x or top_s < min_margin_y
                or (sw - right_s) < min_margin_x or (sh - bottom_s) < min_margin_y):
            return img

        kx, ky = w / sw, h / sh
        top = max(0, int(top_s * ky) + 1)
        left = max(0, int(left_s * kx) + 1)
        bottom = min(h, int(bottom_s * ky) - 1)
        right = min(w, int(right_s * kx) - 1)
        if right - left < 8 or bottom - top < 8:
            return img

        # 长宽比变化太大说明不是均匀画布
        before = w / h
        after = (right - left) / (bottom - top)
        if abs(after - before) / before > 0.15:
            return img

        return img.crop((left, top, right, bottom))
    except Exception:
        return img


def _bits_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | (1 if bit else 0)
    return value


def phash_from_image(img: Image.Image) -> int:
    grey = img.convert("L").resize((_DCT_SIZE, _DCT_SIZE), Image.LANCZOS)
    pixels = np.asarray(grey, dtype=np.float32)
    coeffs = _DCT_MATRIX @ pixels @ _DCT_MATRIX.T
    low = coeffs[:8, :8]
    median = np.median(low)
    return _bits_to_int(low > median)


def dhash_from_image(img: Image.Image) -> int:
    grey = img.convert("L").resize((9, 8), Image.LANCZOS)
    pixels = np.asarray(grey, dtype=np.int16)
    return _bits_to_int(pixels[:, 1:] > pixels[:, :-1])


def hashes_from_bytes(data: bytes) -> Optional[Tuple[int, int]]:
    """返回 (pHash, dHash)；无法解码时返回 None。"""
    if not data:
        return None
    try:
        img = _open_first_frame(data)
    except Exception:
        return None
    try:
        return phash_from_image(img), dhash_from_image(img)
    except Exception:
        return None


def _content_crop(img: Image.Image) -> Image.Image:
    """为颜色指纹准备的画面：先按保守规则裁纯色画布，裁不了就中心裁 7.5%。

    只裁白边还不够：白边很窄时（比如 10px）保守规则会放弃裁剪，
    剩下那圈白边会把颜色指纹整体稀释，同一张图算出来反而漂得远。
    这里补一刀中心裁剪，保证颜色指纹总是落在画面主体上。
    """
    base = img.convert("RGB")
    trimmed = _trim_uniform_border(base)
    if trimmed.size != base.size:
        return trimmed
    w, h = base.size
    dx, dy = int(w * 0.075), int(h * 0.075)
    if dx <= 0 or dy <= 0 or w - 2 * dx < 8 or h - 2 * dy < 8:
        return base
    return base.crop((dx, dy, w - dx, h - dy))


def color_signature(img: Image.Image, grid: int = 4) -> int:
    """颜色指纹：缩成 grid x grid 小块，每块平均 RGB 量化后打包进一个整数。

    只用 pHash 时，「同一套模板换个颜色」和「同一张图」几乎无法区分
    （实测换颜色的 pHash 距离只有 4~8，和 JPEG 压缩的 0~4 重叠）。
    颜色指纹在两者上差距几十倍：同一张图的各种变形 <= 0.003，
    换色 >= 0.065。所以拿它当第二道闸门。

    4x4x3 = 48 个分量，每分量 5 比特（32 级），共 240 位。
    """
    small = _content_crop(img).resize((grid, grid), Image.BOX)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    packed = 0
    for value in arr.reshape(-1):
        level = int(round(float(value) * 31))
        level = 0 if level < 0 else (31 if level > 31 else level)
        packed = (packed << 5) | level
    return packed


def color_distance(a: int, b: int) -> float:
    """两个颜色指纹的平均绝对差，范围 0~1。"""
    total = 0
    for index in range(48):
        shift = (47 - index) * 5
        va = (a >> shift) & 31
        vb = (b >> shift) & 31
        total += abs(va - vb)
    return total / 48.0 / 31.0


def hash_variants(data: bytes) -> List[Tuple[int, int, int]]:
    """一张图的多种指纹：(pHash, dHash, colorSig)。

    原样算一遍，再把去掉纯色画布后的版本算一遍——这样「原图被人贴到
    白底大画布上再转发」和「反过来」都能认出来，又不会因为强行裁边
    让普通图片的指纹漂移。
    无法解码时返回空列表。
    """
    if not data:
        return []
    try:
        img = _open_first_frame(data)
    except Exception:
        return []

    variants: List[Tuple[int, int, int]] = []
    for candidate in (img, _trim_uniform_border(img)):
        try:
            pair = (
                phash_from_image(candidate),
                dhash_from_image(candidate),
                color_signature(candidate),
            )
        except Exception:
            continue
        if pair not in variants:
            variants.append(pair)
    return variants


def hamming(a: int, b: int) -> int:
    return bin((a ^ b) & 0xFFFFFFFFFFFFFFFF).count("1")


def is_match(
    ph_a: int,
    dh_a: int,
    ph_b: int,
    dh_b: int,
    ph_threshold: int = 8,
    dh_threshold: int = 10,
) -> bool:
    """两个指纹是否属于同一张图。

    pHash 是主判据（默认 8/64）；dHash 作为辅助校验，防止 pHash 在大面积
    纯色或对称图案上出现碰撞。两者都必须在阈值内才算命中。
    """
    return (
        hamming(ph_a, ph_b) <= ph_threshold
        and hamming(dh_a, dh_b) <= dh_threshold
    )


def normalize_for_thumb(data: bytes, max_side: int = 160) -> Optional[bytes]:
    """生成黑名单预览缩略图（PNG），用于后台/日志里人眼确认。"""
    try:
        img = _open_first_frame(data)
    except Exception:
        return None
    try:
        img = ImageOps.contain(img, (max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None