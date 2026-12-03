# -*- coding: utf-8 -*-
"""拦截待审队列。

默认的处罚是「命中即撤回 + 禁言」，代价是误判也当场生效，管理员事后才发现
人被冤枉了。开了待审模式以后，命中先不处罚，把证据（指纹、缩略图、群、发送者、
消息 id）记到这个队列里，等管理员在后台面板点「确认拉黑」才真正拉黑并处罚，
点「放行」就丢掉这条记录。

队列只存「还没人裁决」的条目，确认/放行后立刻出队，所以它不会无限增长；
另有上限防刷屏把内存灌满。
"""

from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path
from typing import Dict, List, Optional

SCHEMA_VERSION = 1


class ReviewQueue:
    """待审拦截记录。单实例使用，写入即时落盘。"""

    def __init__(self, data_dir: Path, max_items: int = 200) -> None:
        self.data_dir = Path(data_dir)
        self.file = self.data_dir / "review.json"
        self.thumbs_dir = self.data_dir / "review_thumbs"
        self.max_items = max(10, int(max_items or 200))
        self._items: List[Dict] = []
        self._load()

    # ---------------------------------------------------------------- 读写
    def _load(self) -> None:
        self._items = []
        if not self.file.exists():
            return
        try:
            raw = json.loads(self.file.read_text(encoding="utf-8"))
        except Exception:
            try:
                self.file.replace(self.file.with_suffix(".broken.json"))
            except Exception:
                pass
            return
        if not isinstance(raw, dict):
            return
        for item in raw.get("items", []) or []:
            normalized = self._normalize(item)
            if normalized:
                self._items.append(normalized)

    @staticmethod
    def _normalize(item: Dict) -> Optional[Dict]:
        if not isinstance(item, dict):
            return None
        item_id = str(item.get("id") or "")
        if not item_id:
            return None
        hashes = []
        for group in item.get("hashes") or []:
            try:
                row = [
                    int(group[0]) & 0xFFFFFFFFFFFFFFFF,
                    int(group[1]) & 0xFFFFFFFFFFFFFFFF,
                    int(group[2]) & ((1 << 240) - 1),
                ]
                if len(group) > 3 and group[3]:
                    row.append(int(group[3]) & 0xFFFFFFFFFFFFFFFF)
                if len(group) > 4 and group[4]:
                    row.append(int(group[4]) & ((1 << 240) - 1))
                if len(group) > 5 and group[5]:
                    row.append(round(float(group[5]), 4))
                hashes.append(row)
            except Exception:
                continue
        return {
            "id": item_id,
            "group": str(item.get("group") or ""),
            "user": str(item.get("user") or ""),
            "message_id": str(item.get("message_id") or ""),
            "kind": str(item.get("kind") or "hash"),
            "reason": str(item.get("reason") or ""),
            "evidence": str(item.get("evidence") or "")[:1200],
            "hits": [str(h) for h in (item.get("hits") or [])],
            "hashes": hashes,
            "item_id": str(item.get("item_id") or ""),
            "sha": str(item.get("sha") or ""),
            "thumb": str(item.get("thumb") or ""),
            "created_at": int(item.get("created_at") or 0),
        }

    def _save(self) -> bool:
        try:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            payload = {"version": SCHEMA_VERSION, "items": self._items}
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, self.file)
            return True
        except Exception:
            return False

    # ---------------------------------------------------------------- 查询
    @property
    def items(self) -> List[Dict]:
        return self._items

    def __len__(self) -> int:
        return len(self._items)

    def get(self, item_id: str) -> Optional[Dict]:
        for item in self._items:
            if item.get("id") == item_id:
                return item
        return None

    def has_sha(self, sha: str) -> bool:
        """同一张图（内容摘要相同）已经在待审队列里，就不再重复排队。"""
        return bool(sha) and any(i.get("sha") == sha for i in self._items)

    def thumb_path(self, item: Dict) -> Optional[Path]:
        name = str(item.get("thumb") or "")
        if not name or "/" in name or "\\" in name or ".." in name:
            return None
        path = self.thumbs_dir / name
        return path if path.is_file() else None

    # ---------------------------------------------------------------- 写入
    @staticmethod
    def new_id() -> str:
        return "rv_" + secrets.token_hex(4)

    def push(
        self,
        *,
        group: str,
        user: str,
        message_id: str,
        kind: str,
        reason: str,
        evidence: str = "",
        hits: Optional[List[str]] = None,
        hashes: Optional[list] = None,
        item_id: str = "",
        thumb: Optional[bytes] = None,
        sha: str = "",
    ) -> Dict:
        """记一条待审。超过上限时丢最旧的，避免被刷屏灌爆。"""
        item = {
            "id": self.new_id(),
            "group": str(group or ""),
            "user": str(user or ""),
            "message_id": str(message_id or ""),
            "kind": str(kind or "hash"),
            "reason": str(reason or ""),
            "evidence": str(evidence or "")[:1200],
            "hits": [str(h) for h in (hits or [])],
            "hashes": [
                [int(p[0]), int(p[1]), int(p[2])]
                + ([int(p[3])] if len(p) > 3 and p[3] else [])
                + ([int(p[4])] if len(p) > 4 and p[4] else [])
                for p in (hashes or [])
            ],
            "item_id": str(item_id or ""),
            "sha": str(sha or ""),
            "thumb": "",
            "created_at": int(time.time()),
        }
        self._items.append(item)
        if thumb:
            self._write_thumb(item, thumb)
        while len(self._items) > self.max_items:
            dropped = self._items.pop(0)
            self._drop_thumb(dropped)
        self._save()
        return item

    def _write_thumb(self, item: Dict, png: bytes) -> None:
        try:
            self.thumbs_dir.mkdir(parents=True, exist_ok=True)
            name = f"{item['id']}.png"
            target = self.thumbs_dir / name
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(png)
            os.replace(tmp, target)
            item["thumb"] = name
        except Exception:
            pass

    def _drop_thumb(self, item: Dict) -> None:
        name = str(item.get("thumb") or "")
        if not name or "/" in name or "\\" in name or ".." in name:
            return
        try:
            (self.thumbs_dir / name).unlink()
        except Exception:
            pass

    def pop(self, item_id: str) -> Optional[Dict]:
        """取出一条并删除（确认或放行时用）。"""
        for index, item in enumerate(self._items):
            if item.get("id") == item_id:
                self._items.pop(index)
                self._drop_thumb(item)
                self._save()
                return item
        return None

    def clear(self) -> int:
        count = len(self._items)
        for item in self._items:
            self._drop_thumb(item)
        self._items = []
        if count:
            self._save()
        return count
