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
from PIL import Image, ImageOps, ImageStat

# 32x32 的 DCT-II 变换矩阵，模块加载时算一次
_DCT_SIZE = 32
_n = np.arange(_DCT_SIZE)
_k = _n.reshape(-1, 1)
_COS = np.cos(np.pi * (2 * _n + 1) * _k / (2 * _DCT_SIZE))
_SCALE = np.where(_k == 0, np.sqrt(1.0 / _DCT_SIZE), np.sqrt(2.0 / _DCT_SIZE))
_DCT_MATRIX = (_SCALE * _COS).astype(np.float32)


# 动图最多采样多少帧：再多收益急剧下降，解码时间却线性涨
_MAX_FRAMES = 5


def _to_rgb(img: Image.Image) -> Image.Image:
    """统一成 RGB；透明背景铺白，避免 RGBA 转 RGB 时黑色底导致哈希漂移。"""
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return img.convert("RGB")


def _open_first_frame(data: bytes) -> Image.Image:
    """打开图片并统一成 RGB；动图取第一帧。"""
    img = Image.open(io.BytesIO(data))
    try:
        img.seek(0)
    except Exception:
        pass
    return _to_rgb(img)


def _frame_images(data: bytes, max_frames: int = _MAX_FRAMES) -> List[Image.Image]:
    """把图片拆成 RGB 帧列表：动图均匀采样最多 max_frames 帧（首帧必有），静态图单帧。

    转发链路上的 GIF 常被压掉若干帧，只认首帧会漏掉「首帧一样、后面不一样」
    或反过来的变体；均匀采样首/中/尾后，任意一帧像就算命中。
    """
    try:
        img = Image.open(io.BytesIO(data))
    except Exception:
        return []
    try:
        total = int(getattr(img, "n_frames", 1) or 1)
    except Exception:
        total = 1
    if total <= 1:
        try:
            return [_to_rgb(img)]
        except Exception:
            return []
    frames: List[Image.Image] = []
    count = min(max(1, max_frames), total)
    if count >= total:
        indexes = list(range(total))
    else:
        # 均匀取 count 帧，含首尾：i*(total-1)/(count-1) 四舍五入
        indexes = sorted({
            int(round(i * (total - 1) / (count - 1))) for i in range(count)
        })
    for idx in indexes:
        try:
            img.seek(idx)
            frames.append(_to_rgb(img))
        except Exception:
            continue
    return frames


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


def region_phash_from_image(img: Image.Image, top_ratio: float = 0.70) -> Optional[int]:
    """取画面上部 top_ratio 区域再算 pHash，专治「原图没变、底部被加了字幕」。

    字幕/贴条几乎总压在画面底部：整图 pHash 会被带偏一截，但上 70% 画面
    和原图几乎一致。比对时要求整图 pHash 在放宽阈值内、且区域哈希也在
    阈值内，两边都像才判同一张图。返回 None 表示区域太小没法算。
    """
    try:
        w, h = img.size
        if h < 24:
            return None
        height = max(8, int(h * top_ratio))
        return phash_from_image(img.crop((0, 0, w, height)))
    except Exception:
        return None


def _quad(img: Image.Image) -> Tuple[int, ...]:
    """一帧画面的完整指纹：

    (整图 pHash, dHash, 颜色指纹, 上 70% 区域 pHash, 顶部区域颜色指纹,
     平均饱和度 gsat)

    第 5 位 rcs 是「上 70% 区域（不裁边）的颜色指纹」，取景和区域
    pHash 完全一致。字幕贴条加在底部时它纹丝不动（同一张图距离
    <=0.01），换色的图整块都变（>=0.05）——区域比对拿它当颜色
    证据，解决「全图颜色指纹先裁边、字幕图裁边取景会漂移」的问题。
    区域哈希算不出来（区域太小）时后两位记 0，比对端把 0 当
    「未知」跳过。
    """
    region = region_phash_from_image(img)
    rcs = 0
    if region is not None:
        try:
            w, h = img.size
            height = max(8, int(h * 0.70))
            rcs = color_signature(img.crop((0, 0, w, height)), crop=False)
        except Exception:
            rcs = 0
    return (
        phash_from_image(img),
        dhash_from_image(img),
        color_signature(img),
        region if region is not None else 0,
        rcs,
        saturation_scalar(img),
    )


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


def color_signature(img: Image.Image, grid: int = 4, crop: bool = True) -> int:
    """颜色指纹：缩成 grid x grid 小块，每块平均 RGB 量化后打包进一个整数。

    只用 pHash 时，「同一套模板换个颜色」和「同一张图」几乎无法区分
    （实测换颜色的 pHash 距离只有 4~8，和 JPEG 压缩的 0~4 重叠）。
    颜色指纹在两者上差距几十倍：同一张图的各种变形 <= 0.003，
    换色 >= 0.065。所以拿它当第二道闸门。

    4x4x3 = 48 个分量，每分量 5 比特（32 级），共 240 位。

    crop=False 时跳过裁边，直接对传入画面取色——给「顶部区域颜色
    指纹」用：区域取景必须和 region_phash_from_image 完全一致（都是
    原图不裁边上 70%），否则两边取景框不同，距离全是噪声。整图颜色
    指纹仍然裁边（crop=True 默认），保持原有行为。
    """
    base = _content_crop(img) if crop else img.convert("RGB")
    small = base.resize((grid, grid), Image.BOX)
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


GRAY_SAT = 0.05
"""平均饱和度低于该值视作灰度图（黑白表情、灰度滤镜转灰）。"""


def saturation_scalar(img: Image.Image) -> float:
    """平均饱和度标量 0~1：逐像素 RGB 三通道极差的均值 / 255。

    存进指纹组第 6 位，比对端用它判断「颜色证据是否可信」：
    灰度图（黑白表情包、QQ 灰度滤镜转灰）没有颜色可换，颜色
    闸门对它只会误杀同一张图的灰度变体。彩色图通常 >0.1，
    灰度图（含 JPEG 色度残影）通常 <0.03。
    """
    try:
        small = img.convert("RGB").resize((32, 32), Image.BOX)
        arr = np.asarray(small, dtype=np.int16)
        spread = arr.max(axis=2) - arr.min(axis=2)
        return round(float(spread.mean()) / 255.0, 4)
    except Exception:
        return 0.0


def color_distance_top(a: int, b: int, keep: int = 36) -> float:
    """只比颜色指纹的顶部 keep 个分量（默认 36 = 4x4 网格的上 3 行）。

    给「区域哈希」配套用：字幕/贴条加在底部时，全图颜色差会被底部
    几块拉爆（实测一条 8px 白条就能拉到 0.3+），但它对顶部 3 行
    几乎没影响（<=0.003）。换色的图所有块都变，顶部照样超标，
    所以顶部颜色差能同时放行「原图加字幕」、拦住「同图换色」。
    """
    if keep < 1:
        keep = 1
    if keep > 48:
        keep = 48
    total = 0
    for index in range(keep):
        shift = (47 - index) * 5
        va = (a >> shift) & 31
        vb = (b >> shift) & 31
        total += abs(va - vb)
    return total / float(keep) / 31.0


def _variants_from_frames(frames: List["Image.Image"]) -> List[Tuple[int, ...]]:
    """按信息量给帧排序去重，构建指纹组列表（hash/invert 变体共用）。

    每帧算分，信息量最高的帧排第一当主指纹：动图首帧常是纯色过场帧，
    拿它当主指纹会让条目「看谁都像」。首帧再裁掉纯色画布算一组兜底。
    """
    scored: List[Tuple[float, Tuple[int, ...]]] = []
    for frame in frames:
        try:
            quad = _quad(frame)
        except Exception:
            continue
        if any(q == quad for _, q in scored):
            continue
        try:
            score = _frame_score(frame)
        except Exception:
            score = 0.0
        scored.append((score, quad))
    scored.sort(key=lambda t: -t[0])
    variants = [q for _, q in scored]
    try:
        quad = _quad(_trim_uniform_border(frames[0]))
        if quad not in variants:
            variants.append(quad)
    except Exception:
        pass
    return variants


def hash_variants(data: bytes) -> List[Tuple[int, ...]]:
    """一张图的多种指纹：(pHash, dHash, colorSig, regionPHash, topColorSig, gsat)。

    动图最多采样 5 帧，每帧各算一组（主指纹在第一位）——
    「同一套动图被截掉中间几帧」也能靠剩下的帧认出来。
    另外把首帧裁掉纯色画布再算一组：这样「原图被人贴到白底大画布上
    再转发」和「反过来」都能认出来。无法解码时返回空列表。
    """
    if not data:
        return []
    frames = _frame_images(data)
    if not frames:
        return []
    return _variants_from_frames(frames)


def invert_variants(data: bytes) -> List[Tuple[int, ...]]:
    """一张图「负片（反色）滤镜」版本的指纹组，结构与 hash_variants 相同。

    负片滤镜把每个像素取反，DCT 低频符号整个翻转：实测同一张奶龙
    负片对原图 pHash 距离 22~30，任何常规阈值都够不着。把帧反色后
    再建一次指纹，匹配端在常规哈希未命中时拿这份再比一轮——一次
    反色同时覆盖两个方向：
      入图是负片、库里是原图：反色入图 ≈ 原图条目主组；
      入图是原图、库里是负片条目：反色入图 ≈ 负片条目主组。
    存储结构与既有条目零改动，无需回填。
    """
    if not data:
        return []
    frames = _frame_images(data)
    if not frames:
        return []
    return _variants_from_frames([ImageOps.invert(f) for f in frames])


def flip_group(data: bytes) -> Optional[Tuple[int, ...]]:
    """首帧水平镜像后的指纹组，用于认「同一张图被镜像转发」。

    pHash/dHash 对镜像完全不友好（DCT 基下结构整个翻转，实测距离
    27~34），存一份镜像指纹专门兜这一类规避。镜像转发是刻意的
    规避行为，镜像组匹配按变体档级别放宽，且颜色闸门跳过——
    镜像+转码/滤镜常把颜色一起动了，颜色证据没有意义。
    """
    try:
        # 与 hash_variants 的主帧保持一致：镜像组对应的是主帧的镜像，
        # 而不是首帧的镜像（首帧可能是纯色过场帧）。
        frames = _frame_images(data)
        frame = max(frames, key=_frame_score) if frames else None
        if frame is None:
            frame = _open_first_frame(data)
        return _quad(ImageOps.mirror(frame))
    except Exception:
        return None


def _frame_score(img: Image.Image) -> float:
    """一帧的信息量：灰度标准差（纯色帧≈0）+ 少量均值权重。"""
    stat = ImageStat.Stat(img.convert("L"))
    return float(stat.stddev[0]) + 0.01 * float(stat.mean[0])


# 灰度标准差低于该值的帧视为「退化帧」（近乎纯色/无结构）。
LOW_INFO_STD = 6.0


def is_degenerate(score: Optional[float]) -> bool:
    """主帧信息量是否低到容易和别的图撞指纹。"""
    return score is not None and score < LOW_INFO_STD


def frame_info_score(data: bytes) -> Optional[float]:
    """这张图主帧（信息量最高帧）的灰度标准差；读不出来返回 None。"""
    try:
        frames = _frame_images(data)
    except Exception:
        return None
    if not frames:
        return None
    try:
        return max(_frame_score(f) for f in frames)
    except Exception:
        return None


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