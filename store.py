# -*- coding: utf-8 -*-
"""表情包黑名单的本地持久化。

存储格式：一个 JSON 文件，路径固定为
    <astrbot_data>/plugin_data/astrbot_plugin_emoji_ban/blacklist.json
结构：
    {
      "version": 1,
      "items": [
        {
          "id": "em_1a2b3c4d",
          "ph": 1234567890123456789,   # pHash，十进制字符串亦有兼容读取
          "dh": 9876543210987654321,   # dHash
          "rph": 1234567890123456789,  # 上 70% 区域 pHash（0=无）
          "variant": false,            # 变体档：匹配阈值放宽且跳过颜色闸门
          "text": "你好呀",            # 图内文字（OCR），供文本指纹比对
          "clip": [0.1, ...],          # CLIP 语义向量（可选，512 维）
          "note": "骂人的那张",
          "group": "",                # 空字符串表示全群生效
          "created_at": 1732800000,
          "hits": 0
        }
      ]
    }

为什么用 JSON 而不是 SQLite：黑名单规模是「几十到几百张」，全量比对本身就是
O(n) 的汉明距离计算；用 JSON 一次读入内存、写入时整体落盘，实现更简单且没有
并发连接开销。写入用「临时文件 + os.replace」保证原子性，避免断电/崩溃留下半个文件。
"""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SCHEMA_VERSION = 1

_MASK64 = (1 << 64) - 1
_MASK240 = (1 << 240) - 1


def _color_evidence_unreliable(qgs: float, igs: float) -> bool:
    """任一侧接近灰度 → 颜色指纹证据不可信。

    灰度图（或灰度条目）没有颜色可换：灰度滤镜转灰、黑白表情、
    给灰度原图染色的变体，颜色指纹都会飘到天上，但 pHash/dHash
    依旧认得出同一张图。此时颜色闸门只会误杀，应跳过。
    双方都未知（旧数据 0,0）时保持闸门，防止换色变体绕过。
    """
    from .phash import GRAY_SAT
    for value in (qgs, igs):
        if value is None:
            continue  # None=未知（旧数据），保守处理
        try:
            v = float(value)
        except Exception:
            continue
        if 0 <= v < GRAY_SAT:
            return True
    return False


def _normalize_quad(quad) -> list:
    """把 2/3/4/5/6 元组指纹整理成固定 6 位。

    pHash/dHash/颜色/区域pHash/顶部区域颜色（rcs，0=无）/
    平均饱和度 gsat（0~1，0=未知）。
    """
    if not isinstance(quad, (list, tuple)) or len(quad) < 2:
        raise ValueError("指纹必须至少有 pHash/dHash 两位")
    rph = 0
    if len(quad) > 3:
        try:
            rph = int(quad[3] or 0)
        except Exception:
            rph = 0
    rcs = 0
    if len(quad) > 4:
        try:
            rcs = int(quad[4] or 0)
        except Exception:
            rcs = 0
    gsat = None
    if len(quad) > 5:
        try:
            gsat = float(quad[5]) if quad[5] is not None else None
        except Exception:
            gsat = None
    if gsat is not None:
        gsat = 0.0 if gsat < 0 else (1.0 if gsat > 1 else gsat)
    return [
        int(quad[0]) & _MASK64,
        int(quad[1]) & _MASK64,
        (int(quad[2]) if len(quad) > 2 and quad[2] is not None else 0) & _MASK240,
        rph & _MASK64,
        rcs & _MASK240,
        gsat,
    ]


class BlacklistStore:
    """表情包指纹黑名单。线程/协程内单实例使用，写入即时落盘。"""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.file = self.data_dir / "blacklist.json"
        # 缩略图单独存成文件，不塞进 JSON：base64 会让 blacklist.json 膨胀十几倍，
        # 而且每次改一条备注都要重写全部图片。图片按 id 命名，删条目时一起删。
        self.thumbs_dir = self.data_dir / "thumbs"
        self._items: List[Dict] = []
        self._dirty = False
        self._load()
        self._migrate_gsat()
        self._migrate_mirror()

    # ---------------------------------------------------------------- 读写
    def _load(self) -> None:
        self._items = []
        if not self.file.exists():
            return
        try:
            raw = json.loads(self.file.read_text(encoding="utf-8"))
        except Exception:
            # 文件损坏时保留现场，另存一份坏文件，避免用户的黑名单被静默清空
            try:
                self.file.replace(self.file.with_suffix(".broken.json"))
            except Exception:
                pass
            return
        if not isinstance(raw, dict):
            return
        for item in raw.get("items", []) or []:
            normalized = self._normalize_item(item)
            if normalized:
                self._items.append(normalized)

    @staticmethod
    def _normalize_item(item: Dict) -> Optional[Dict]:
        if not isinstance(item, dict):
            return None
        try:
            ph = int(item.get("ph"))
            dh = int(item.get("dh"))
        except Exception:
            return None
        alt = []
        for quad in item.get("alt") or []:
            try:
                alt.append(_normalize_quad(quad))
            except Exception:
                continue
        # 64 位掩码，防止历史数据带符号位
        try:
            rph = int(item.get("rph") or 0) & _MASK64
        except Exception:
            rph = 0
        try:
            rcs = int(item.get("rcs") or 0) & _MASK240
        except Exception:
            rcs = 0
        try:
            gsat = float(item.get("gsat")) if item.get("gsat") is not None else None
        except Exception:
            gsat = None
        if gsat is not None:
            gsat = 0.0 if gsat < 0 else (1.0 if gsat > 1 else gsat)
        try:
            clip_vec = [float(v) for v in (item.get("clip") or [])]
        except Exception:
            clip_vec = []
        return {
            "id": str(item.get("id") or ""),
            "ph": ph & _MASK64,
            "dh": dh & _MASK64,
            "cs": int(item.get("cs") or 0) & _MASK240,
            "rph": rph,
            "rcs": rcs,
            "gsat": gsat,
            "alt": alt,
            "variant": bool(item.get("variant")),
            "text": str(item.get("text") or "")[:500],
            "clip": clip_vec,
            "note": str(item.get("note") or ""),
            "group": str(item.get("group") or ""),
            "created_at": int(item.get("created_at") or 0),
            "hits": int(item.get("hits") or 0),
            # 缩略图文件名（不含目录）；空串表示这条没有图（旧数据或生成失败）
            "thumb": str(item.get("thumb") or ""),
        }

    def _migrate_gsat(self) -> None:
        """给没有 gsat 的旧条目从缩略图补算平均饱和度（一次性懒迁移）。

        缩略图是原图的等比缩略，饱和度标量不变。失败静默跳过：
        缺 gsat 的条目比对端走「查询侧灰度也放行」的保守规则，
        不影响认图。
        """
        if all(item.get("gsat") is not None for item in self._items):
            return
        try:
            from .phash import saturation_scalar
        except Exception:
            return
        changed = False
        for item in self._items:
            if item.get("gsat") is not None:
                continue
            path = self.thumb_path(item)
            if not path:
                continue
            try:
                from PIL import Image
                gsat = saturation_scalar(Image.open(path))
            except Exception:
                continue
            item["gsat"] = gsat
            changed = True
        if changed:
            self._save()

    def _migrate_mirror(self) -> None:
        """旧条目没有镜像指纹：从缩略图补算（一次性懒迁移）。

        缩略图是原图的等比缩略，镜像指纹和原图完全等价。
        flip_group 不可用时静默跳过，条目保持无 mirror 字段，
        下次加载再试。
        """
        if all("mirror" in item for item in self._items):
            return
        try:
            from .phash import flip_group
        except Exception:
            return
        changed = False
        for item in self._items:
            if "mirror" in item:
                continue
            path = self.thumb_path(item)
            if not path:
                continue
            try:
                mg = flip_group(path.read_bytes())
            except Exception:
                continue
            item["mirror"] = [list(mg)] if mg else []
            changed = True
        if changed:
            self._save()

    def _save(self) -> bool:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": SCHEMA_VERSION,
                "items": self._items,
            }
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, self.file)
            self._dirty = False
            return True
        except Exception:
            return False

    # ---------------------------------------------------------------- 查询
    @property
    def items(self) -> List[Dict]:
        return self._items

    def __len__(self) -> int:
        return len(self._items)

    def _pairs_of(self, item: Dict) -> List[tuple]:
        """条目全部指纹组：(ph, dh, cs, rph, rcs, gsat)，缺省位 0=未知。"""
        pairs = [(
            item["ph"], item["dh"], item.get("cs") or 0,
            item.get("rph") or 0, item.get("rcs") or 0,
            item.get("gsat"),
        )]
        for pair in item.get("alt") or []:
            if not isinstance(pair, (list, tuple)):
                continue
            cs = pair[2] if len(pair) > 2 else 0
            rph = pair[3] if len(pair) > 3 else 0
            rcs = pair[4] if len(pair) > 4 else 0
            gsat = pair[5] if len(pair) > 5 else None
            pairs.append((pair[0], pair[1], cs or 0, rph or 0, rcs or 0, gsat))
        return pairs

    def _all_pairs(self, item: Dict) -> List[Tuple[tuple, bool]]:
        """[(指纹组, 是否镜像组), ...]：主指纹+alt 为常规组，
        item["mirror"] 里的组带镜像标记，比对端走单独的镜像规则。"""
        out = [(g, False) for g in self._pairs_of(item)]
        for pair in item.get("mirror") or []:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            cs = pair[2] if len(pair) > 2 else 0
            rph = pair[3] if len(pair) > 3 else 0
            rcs = pair[4] if len(pair) > 4 else 0
            gsat = pair[5] if len(pair) > 5 else None
            out.append(((pair[0], pair[1], cs or 0, rph or 0, rcs or 0, gsat), True))
        return out

    @staticmethod
    def _as_quads(hashes) -> List[tuple]:
        """把 2/3/4/5/6 元组指纹统一成 6 元组。

        (pHash, dHash, 颜色, 区域pHash, 顶部区域颜色, gsat)；缺的位记 0=未知。
        """
        if not hashes:
            return []
        if isinstance(hashes[0], int):
            hashes = [hashes]
        out = []
        for group in hashes:
            if not isinstance(group, (list, tuple)) or len(group) < 2:
                continue
            try:
                ph = int(group[0]) & _MASK64
                dh = int(group[1]) & _MASK64
                cs = int(group[2]) & _MASK240 if len(group) > 2 else 0
                rph = int(group[3]) & _MASK64 if len(group) > 3 else 0
                rcs = int(group[4]) & _MASK240 if len(group) > 4 else 0
                rgs = float(group[5]) if len(group) > 5 and group[5] is not None else None
            except Exception:
                continue
            out.append((ph, dh, cs, rph, rcs, rgs))
        return out

    def match_detail(
        self,
        hashes,
        group_id: str = "",
        ph_threshold: int = 8,
        dh_threshold: int = 10,
        color_threshold: float = 0.02,
        *,
        variant_ph_relax: int = 6,
        variant_dh_relax: int = 4,
        region_enabled: bool = True,
        region_ph_relax: int = 6,
        region_color_mult: float = 2.0,
        color_gate_enabled: bool = True,
        mode: str = "full",
    ) -> Tuple[Optional[Dict], str]:
        """比对入图指纹，返回 (命中的条目, 命中类型)；未命中返回 (None, "")。

        命中类型：
          exact   —— 常规命中：pHash/dHash/颜色三层阈值全过；
          variant —— 条目开了「变体档」：阈值放宽 variant_*_relax，
                     且跳过颜色闸门（专治同一张图换色/换表情）；
          region  —— 「原图加了底部字幕」：整图 pHash 在放宽阈值内，
                     且上 70% 区域哈希在常规阈值内，颜色最多放宽
                     region_color_mult 倍；
          mirror  —— 「同一张图被水平镜像转发」：条目存了镜像指纹组，
                     阈值放宽 variant_*_relax 且跳过颜色闸门（镜像+转码
                     常把颜色一起动了，颜色证据没有意义）。
        多种类型都命中时按 exact > variant > mirror > region 取
        优先级最高、pHash 距离最小的那条。

        mode="strict" 时退回旧行为（只有 exact），供 add 幂等查重用：
        新增条目不该被「变体/区域」这类宽松规则吞掉，否则换个相近的
        图就再也加不进黑名单。
        """
        from .phash import color_distance, color_distance_top, hamming

        quads = self._as_quads(hashes)
        if not quads:
            return None, ""
        gid = str(group_id or "")
        strict = mode == "strict"
        best = None  # (类型优先级, pHash距离, 条目, 类型)
        for item in self._items:
            item_group = item.get("group") or ""
            if item_group and item_group != gid:
                continue
            item_variant = bool(item.get("variant")) and not strict
            max_ph = ph_threshold + (variant_ph_relax if item_variant else 0)
            if not strict and (item_variant or item.get("mirror")):
                # 镜像组和变体档一样按 variant_*_relax 放宽，预过滤
                # 不能把镜像命中的 pHash 距离截掉。
                max_ph = max(max_ph, ph_threshold + variant_ph_relax)
            if not strict and region_enabled:
                # region 兜底要放宽到 ph_threshold + region_ph_relax，
                # 提前过滤不能被变体档的上限（8）提前截断，否则字幕图
                # （ph 距常在 8~14 之间）根本走不到区域判定。
                max_ph = max(max_ph, ph_threshold + region_ph_relax)
            for group, is_mirror in self._all_pairs(item):
                iph, idh, ics = group[0], group[1], group[2]
                irph = group[3] if len(group) > 3 else 0
                ircs = group[4] if len(group) > 4 else 0
                for quad in quads:
                    ph, dh, cs = quad[0], quad[1], quad[2]
                    rph = quad[3] if len(quad) > 3 else 0
                    qrcs = quad[4] if len(quad) > 4 else 0
                    qgs = quad[5] if len(quad) > 5 else None
                    igs = group[5] if len(group) > 5 else None
                    ph_d = hamming(ph, iph)
                    if ph_d > max_ph:
                        continue
                    dh_d = hamming(dh, idh)
                    if is_mirror:
                        # 镜像是刻意的规避行为：走变体档级别的放宽，且
                        # 颜色闸门直接跳过（镜像+转码/滤镜实测颜色差
                        # 0.119，远超闸门，但结构是对得上的）。
                        if (not strict
                                and ph_d <= ph_threshold + variant_ph_relax
                                and dh_d <= dh_threshold + variant_dh_relax):
                            cand = (2, ph_d, item, "mirror")
                            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                                best = cand
                        continue  # 镜像组不参与 exact/region 判定
                    if color_gate_enabled:
                        gated = ics and cs and color_distance(cs, ics) > color_threshold
                    else:
                        # 全局关闭颜色闸门：滤镜调色与换色是同一信号，
                        # 无法自动区分，交由用户在设置里取舍
                        gated = False
                    if gated and _color_evidence_unreliable(qgs, igs):
                        # 灰度图没有颜色可换：任一侧接近灰度（含旧数据
                        # 未存饱和度、查询侧是灰度）时颜色闸门不可信，
                        # 跳过，交给 pHash/dHash 判定。
                        gated = False
                    if ph_d <= ph_threshold and dh_d <= dh_threshold:
                        if not gated or item_variant:
                            cand = (0, ph_d, item, "exact")
                            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                                best = cand
                        # 颜色闸门拦下的非变体条目不能直接 continue：
                        # 字幕图经常 ph/dh 都在常规阈值内、只有颜色超标，
                        # 这里放行到下面的 region 兜底继续判。
                    elif item_variant and dh_d <= dh_threshold + variant_dh_relax:
                        cand = (1, ph_d, item, "variant")
                        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                            best = cand
                    if strict:
                        continue
                    # 区域哈希：整图像到放宽阈值、上 70% 画面像到常规阈值。
                    # 颜色证据优先用「顶部区域颜色指纹」（rcs，两边取景一致，
                    # 字幕不影响、换色立刻超标）；旧数据没有 rcs 时退回
                    # 全图颜色差或其顶部 36 分量。
                    color_ok = not gated
                    if not color_ok:
                        if qrcs and ircs:
                            color_ok = (color_distance(qrcs, ircs)
                                        <= color_threshold * region_color_mult)
                        elif cs and ics:
                            color_ok = (
                                color_distance(cs, ics)
                                <= color_threshold * region_color_mult
                                or color_distance_top(cs, ics)
                                <= color_threshold * region_color_mult
                            )
                    if (region_enabled and rph and irph
                            and ph_d <= ph_threshold + region_ph_relax
                            and hamming(rph, irph) <= ph_threshold
                            and color_ok):
                        cand = (3, ph_d, item, "region")
                        if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                            best = cand
        if best is None:
            return None, ""
        return best[2], best[3]

    def find_match(
        self,
        hashes,
        group_id: str = "",
        ph_threshold: int = 8,
        dh_threshold: int = 10,
        color_threshold: float = 0.02,
    ) -> Optional[Dict]:
        """返回命中的黑名单条目（严格模式）；未命中返回 None。

        hashes 可以是一组 (pHash, dHash, [颜色, [区域pHash]]) 或它们的
        列表（同一张图的多种指纹变体）。条目之间做全组合比对，任一对
        在阈值内即算命中。条目上的 group 为空表示全群生效，非空则只在
        对应群生效。
        """
        item, _kind = self.match_detail(
            hashes, group_id, ph_threshold, dh_threshold, color_threshold,
            mode="strict",
        )
        return item

    def find_gray_zone(
        self,
        hashes,
        group_id: str = "",
        ph_threshold: int = 8,
        dh_threshold: int = 10,
        color_threshold: float = 0.02,
        *,
        relax_ph: int = 6,
        relax_dh: int = 4,
        color_mult: float = 3.0,
        color_gate_enabled: bool = True,
    ) -> Tuple[Optional[Dict], Optional[Dict]]:
        """灰区比对：没到拉黑阈值，但离某条黑名单已经非常近。

        用于「变体自学习」：把灰区图发去待审，确认是同一张的变体后
        并进原条目的 alt，下次同样的图直接命中。返回
        (条目, 距离信息 dict)；未命中返回 (None, None)。距离信息：
        {"ph", "dh", "color", "rph"}，color/rph 可能是 None（缺指纹时）。
        """
        from .phash import color_distance, color_distance_top, hamming

        quads = self._as_quads(hashes)
        if not quads:
            return None, None
        gid = str(group_id or "")
        best_item = None
        best_info = None
        best_score = None
        for item in self._items:
            item_group = item.get("group") or ""
            if item_group and item_group != gid:
                continue
            for group, is_mirror in self._all_pairs(item):
                iph, idh, ics = group[0], group[1], group[2]
                irph = group[3] if len(group) > 3 else 0
                igs = group[5] if len(group) > 5 else None
                for quad in quads:
                    ph, dh, cs = quad[0], quad[1], quad[2]
                    rph = quad[3] if len(quad) > 3 else 0
                    qgs = quad[5] if len(quad) > 5 else None
                    ph_d = hamming(ph, iph)
                    if ph_d > ph_threshold + relax_ph:
                        continue
                    dh_d = hamming(dh, idh)
                    if dh_d > dh_threshold + relax_dh:
                        continue
                    color_d = color_distance(cs, ics) if (ics and cs) else None
                    if is_mirror:
                        # 镜像组颜色证据没有意义（镜像+转码/滤镜把颜色
                        # 一起动了），灰区也跳过颜色判据。
                        color_d = None
                    elif color_d is not None and _color_evidence_unreliable(qgs, igs):
                        color_d = None  # 灰度侧颜色证据不可信，忽略
                    if color_gate_enabled and color_d is not None \
                            and color_d > color_threshold * color_mult:
                        continue
                    rph_d = hamming(rph, irph) if (rph and irph) else None
                    score = ph_d + dh_d * 0.5 + (
                        color_d * 20 if color_d is not None else 0
                    )
                    if best_score is None or score < best_score:
                        best_score = score
                        best_item = item
                        best_info = {
                            "ph": ph_d, "dh": dh_d, "color": color_d, "rph": rph_d,
                        }
        return best_item, best_info

    def get(self, item_id: str) -> Optional[Dict]:
        for item in self._items:
            if item.get("id") == item_id:
                return item
        return None

    def list_for_group(self, group_id: str = "") -> List[Dict]:
        gid = str(group_id or "")
        return [i for i in self._items if not i.get("group") or i["group"] == gid]

    # ---------------------------------------------------------------- 写入
    @staticmethod
    def new_id() -> str:
        return "em_" + secrets.token_hex(4)

    def add(
        self,
        hashes,
        note: str = "",
        group: str = "",
        ph_threshold: int = 8,
        dh_threshold: int = 10,
        color_threshold: float = 0.02,
        *,
        variant: bool = False,
        text: str = "",
        clip=None,
        mirror=None,
    ) -> Dict:
        """加入黑名单；若已存在同一张图则直接返回旧条目（幂等）。

        hashes 可以是一组 (pHash, dHash, [颜色, [区域pHash, [顶部颜色]]])，
        也可以是它们组成的列表（同一张图的多种指纹变体），第一组作为
        主指纹。第 5 位「顶部区域颜色」存进条目的 rcs 字段，供区域
        比对当颜色证据。
        variant=True 给条目开变体档；text 存图内文字指纹；clip 存语义
        向量；mirror 存这组图的水平镜像指纹（phash.flip_group 的返回
        值），命中类型 mirror 专门认「同一张图被镜像转发」。幂等查重
        走严格规则，避免宽松规则把相近的新图吞掉。
        """
        if not hashes:
            raise ValueError("hashes 不能为空")
        quads = self._as_quads(hashes)
        if not quads:
            raise ValueError("hashes 里没有可用的指纹")
        existing, _kind = self.match_detail(
            quads, group, ph_threshold, dh_threshold, color_threshold,
            mode="strict",
        )
        if existing:
            return existing
        ph, dh, cs, rph, rcs = quads[0][:5]
        gsat = quads[0][5] if len(quads[0]) > 5 else None
        try:
            clip_vec = [float(v) for v in (clip or [])]
        except Exception:
            clip_vec = []
        mirror_groups: List[list] = []
        if mirror:
            mquads = self._as_quads([mirror])
            if mquads:
                mirror_groups = [list(mquads[0])]
        item = {
            "id": self.new_id(),
            "ph": ph & _MASK64,
            "dh": dh & _MASK64,
            "cs": cs & _MASK240,
            "rph": rph & _MASK64,
            "rcs": rcs & _MASK240,
            "gsat": gsat,
            "alt": [list(q) for q in quads[1:]],
            "variant": bool(variant),
            "text": str(text or "")[:500],
            "clip": clip_vec,
            "mirror": mirror_groups,
            "note": note or "",
            "group": str(group or ""),
            "created_at": int(time.time()),
            "hits": 0,
        }
        self._items.append(item)
        self._save()
        return item

    # ---------------------------------------------------------------- 缩略图
    def set_meta(
        self, item_id: str, *, note: Optional[str] = None, group: Optional[str] = None,
        variant: Optional[bool] = None,
    ) -> Optional[Dict]:
        """改条目的备注 / 生效范围 / 变体档开关。

        面板上传是两步走（先传图拿 id，再补群号和备注），因为 AstrBot 的
        upload 桥接只带文件、不接受额外表单字段。group="" 表示全局生效。
        """
        item = self.get(item_id)
        if not item:
            return None
        if note is not None:
            item["note"] = str(note)[:120]
        if group is not None:
            gid = str(group).strip()
            item["group"] = gid if gid.isdigit() else ""
        if variant is not None:
            item["variant"] = bool(variant)
        self._dirty = True
        self._save()
        return item

    def set_variant(self, item_id: str, enabled: bool) -> Optional[Dict]:
        """开关条目的「变体档」：开了之后匹配阈值放宽且跳过颜色闸门。"""
        item = self.get(item_id)
        if not item:
            return None
        item["variant"] = bool(enabled)
        self._dirty = True
        self._save()
        return item

    def set_text(self, item_id: str, text: str) -> Optional[Dict]:
        """记下条目图内文字（OCR），供文本指纹比对。"""
        item = self.get(item_id)
        if not item:
            return None
        item["text"] = str(text or "")[:500]
        self._dirty = True
        self._save()
        return item

    def append_alt(self, item_id: str, quads) -> bool:
        """把新指纹并进条目的 alt 变体列表（灰区确认后收编变体用）。

        重复指纹跳过；最多保留 16 组。返回是否真的新增了。
        """
        item = self.get(item_id)
        if not item:
            return False
        alt = item.get("alt") or []
        existing = set()
        for p in alt:
            if isinstance(p, (list, tuple)):
                existing.add(tuple(p[:6]))
        added = False
        for quad in quads or []:
            norm = self._as_quads([quad])
            if not norm:
                continue
            t = tuple(norm[0])
            if t in existing:
                continue
            if len(alt) >= 16:
                break
            alt.append(list(norm[0]))
            existing.add(t)
            added = True
        if not added:
            return False
        item["alt"] = alt
        self._dirty = True
        self._save()
        return True

    def find_text_match(self, text: str, threshold: float = 0.85) -> Tuple[Optional[Dict], float]:
        """文本指纹：同一套模板换了字的图，图内文字高度相似。

        返回 (条目, 相似度)；相似度达不到 threshold 返回 (None, 最高相似度)。
        """
        import difflib
        probe = " ".join(str(text or "").split()).lower()
        if not probe:
            return None, 0.0
        best = None
        best_ratio = 0.0
        for item in self._items:
            known = " ".join(str(item.get("text") or "").split()).lower()
            if not known:
                continue
            ratio = difflib.SequenceMatcher(None, probe, known).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best = item
        if best is not None and best_ratio >= threshold:
            return best, best_ratio
        return None, best_ratio

    def find_clip_match(self, vector, threshold: float = 0.90) -> Tuple[Optional[Dict], float]:
        """CLIP 语义向量比对（余弦相似度）。返回 (条目, 相似度) 或 (None, 最高相似度)。"""
        if not vector:
            return None, 0.0
        try:
            import numpy as np
            va = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(va))
            if norm <= 0:
                return None, 0.0
            va = va / norm
        except Exception:
            return None, 0.0
        best = None
        best_sim = 0.0
        for item in self._items:
            known = item.get("clip") or []
            if not known:
                continue
            try:
                vb = np.asarray(known, dtype=np.float32)
            except Exception:
                continue
            n = float(np.linalg.norm(vb))
            if n <= 0:
                continue
            sim = float(np.dot(va, vb) / n)
            if sim > best_sim:
                best_sim = sim
                best = item
        if best is not None and best_sim >= threshold:
            return best, best_sim
        return None, best_sim

    def has_text(self) -> bool:
        return any(str(i.get("text") or "").strip() for i in self._items)

    def set_thumb(self, item_id: str, png: Optional[bytes]) -> bool:
        """把缩略图 PNG 写到 thumbs/<id>.png，并记到条目上。

        写失败不影响黑名单本身：认图靠的是指纹，图只是给人看的。
        """
        item = self.get(item_id)
        if not item or not png:
            return False
        try:
            self.thumbs_dir.mkdir(parents=True, exist_ok=True)
            name = f"{item_id}.png"
            target = self.thumbs_dir / name
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(png)
            os.replace(tmp, target)
        except Exception:
            return False
        item["thumb"] = name
        self._save()
        return True

    def thumb_path(self, item: Dict) -> Optional[Path]:
        name = str(item.get("thumb") or "")
        if not name or "/" in name or "\\" in name or ".." in name:
            return None
        path = self.thumbs_dir / name
        return path if path.is_file() else None

    def _drop_thumb(self, item: Dict) -> None:
        name = str(item.get("thumb") or "")
        if not name or "/" in name or ".." in name:
            return
        try:
            (self.thumbs_dir / name).unlink()
        except Exception:
            pass

    def remove(self, item_id: str) -> bool:
        before = len(self._items)
        removed = [i for i in self._items if i.get("id") == item_id]
        self._items = [i for i in self._items if i.get("id") != item_id]
        if len(self._items) == before:
            return False
        for item in removed:
            self._drop_thumb(item)
        self._save()
        return True

    def clear(self, group_id: Optional[str] = None) -> int:
        """清空黑名单。group_id 为 None 时全清，否则只清该群专属条目。"""
        before = len(self._items)
        if group_id is None:
            going = list(self._items)
            self._items = []
        else:
            gid = str(group_id)
            going = [i for i in self._items if (i.get("group") or "") == gid]
            self._items = [i for i in self._items if (i.get("group") or "") != gid]
        for item in going:
            self._drop_thumb(item)
        removed = before - len(self._items)
        if removed:
            self._save()
        return removed

    def bump_hit(self, item_id: str) -> None:
        """命中计数 +1。为省 IO 不立即落盘，由调用方择机 flush。"""
        item = self.get(item_id)
        if item:
            item["hits"] = int(item.get("hits") or 0) + 1
            self._dirty = True

    def flush(self) -> bool:
        if not self._dirty:
            return True
        return self._save()