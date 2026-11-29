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
        for pair in item.get("alt") or []:
            try:
                alt.append([
                    int(pair[0]) & 0xFFFFFFFFFFFFFFFF,
                    int(pair[1]) & 0xFFFFFFFFFFFFFFFF,
                    int(pair[2]) & ((1 << 240) - 1),
                ])
            except Exception:
                continue
        # 64 位掩码，防止历史数据带符号位
        return {
            "id": str(item.get("id") or ""),
            "ph": ph & 0xFFFFFFFFFFFFFFFF,
            "dh": dh & 0xFFFFFFFFFFFFFFFF,
            "cs": int(item.get("cs") or 0) & ((1 << 240) - 1),
            "alt": alt,
            "note": str(item.get("note") or ""),
            "group": str(item.get("group") or ""),
            "created_at": int(item.get("created_at") or 0),
            "hits": int(item.get("hits") or 0),
            # 缩略图文件名（不含目录）；空串表示这条没有图（旧数据或生成失败）
            "thumb": str(item.get("thumb") or ""),
        }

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

    def _pairs_of(self, item: Dict) -> List[Tuple[int, int, int]]:
        pairs = [(item["ph"], item["dh"], item.get("cs") or 0)]
        for pair in item.get("alt") or []:
            pairs.append((pair[0], pair[1], pair[2] if len(pair) > 2 else 0))
        return pairs

    def find_match(
        self,
        hashes,
        group_id: str = "",
        ph_threshold: int = 8,
        dh_threshold: int = 10,
        color_threshold: float = 0.02,
    ) -> Optional[Dict]:
        """返回命中的黑名单条目；未命中返回 None。

        hashes 可以是一组 (pHash, dHash) 或它们的列表（同一张图的多种
        指纹变体）。条目之间做全组合比对，任一对在阈值内即算命中。
        条目上的 group 为空表示全群生效，非空则只在对应群生效。
        """
        from .phash import color_distance, hamming

        if not hashes:
            return None
        if isinstance(hashes[0], int):
            hashes = [tuple(hashes)]  # type: ignore[list-item]

        gid = str(group_id or "")
        best = None
        best_distance = 65
        for item in self._items:
            item_group = item.get("group") or ""
            if item_group and item_group != gid:
                continue
            for item_ph, item_dh, item_cs in self._pairs_of(item):
                for ph, dh, cs in hashes:
                    ph_d = hamming(ph, item_ph)
                    if ph_d > ph_threshold:
                        continue
                    dh_d = hamming(dh, item_dh)
                    if dh_d > dh_threshold:
                        continue
                    # 颜色闸门：挡住「同一套模板换了颜色」的另一张图
                    if item_cs and cs and color_distance(cs, item_cs) > color_threshold:
                        continue
                    # 多条都命中时取 pHash 距离最小的那条，命中记录更准确
                    if ph_d < best_distance:
                        best_distance = ph_d
                        best = item
                    break
        return best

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
    ) -> Dict:
        """加入黑名单；若已存在同一张图则直接返回旧条目（幂等）。

        hashes 可以是一组 (pHash, dHash)，也可以是它们组成的列表
        （同一张图的多种指纹变体），第一组作为主指纹。
        """
        if not hashes:
            raise ValueError("hashes 不能为空")
        if isinstance(hashes[0], int):
            hashes = [tuple(hashes)]  # type: ignore[list-item]
        hashes = [tuple(h) if len(h) >= 3 else (h[0], h[1], 0) for h in hashes]
        existing = self.find_match(
            hashes, group, ph_threshold, dh_threshold, color_threshold
        )
        if existing:
            return existing
        ph, dh, cs = hashes[0]
        item = {
            "id": self.new_id(),
            "ph": ph & 0xFFFFFFFFFFFFFFFF,
            "dh": dh & 0xFFFFFFFFFFFFFFFF,
            "cs": int(cs) & ((1 << 240) - 1),
            "alt": [[int(p[0]) & 0xFFFFFFFFFFFFFFFF,
                     int(p[1]) & 0xFFFFFFFFFFFFFFFF,
                     int(p[2]) & ((1 << 240) - 1)] for p in hashes[1:]],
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
        self, item_id: str, *, note: Optional[str] = None, group: Optional[str] = None
    ) -> Optional[Dict]:
        """改条目的备注 / 生效范围。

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
        self._dirty = True
        self._save()
        return item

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