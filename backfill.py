# -*- coding: utf-8 -*-
"""从群消息历史里把老条目的缩略图补回来。

背景：早期版本入库只存了指纹（pHash/dHash/颜色），没存原图。黑名单条目
一旦进了库，磁盘上就没有这张图的任何像素，面板只能显示「无图」。但群里
那张图本身还在聊天记录里 —— 重新翻一遍历史、把消息里的图下载下来算指纹，
和库里条目一比，对上就给那条补一张缩略图。

用法上它是个后台任务：面板点一下「补缩略图」，接口立刻返回，进度靠轮询
backfill/status。翻历史很慢（每条消息都可能要下载一张图），不能放在
HTTP 请求里同步跑。
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from astrbot.api import logger

from .phash import hash_variants, normalize_for_thumb

# 单张图下载上限，和面板上传的限制保持一致
MAX_IMAGE_BYTES = 16 * 1024 * 1024
# 每个群最多翻多少条历史（OneBot 单次上限 100，这里按页翻）
PAGE_SIZE = 100
# 每条图之间的停顿，别把协议端打急了
FETCH_GAP = 0.2


def _image_segments(msg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """从一条 OneBot 消息里挑出图片段。

    兼容两种形态：数组格式 message=[{type:image,data:{...}}]，以及 CQ 码
    字符串。数组格式是主流，CQ 码只在很老的实现上出现，这里只做最简单的
    兜底提取。
    """
    out: List[Dict[str, Any]] = []
    raw = msg.get("message")
    if isinstance(raw, list):
        for seg in raw:
            if not isinstance(seg, dict):
                continue
            if seg.get("type") not in ("image", "mface"):
                continue
            data = seg.get("data") or {}
            if isinstance(data, dict):
                out.append(data)
    elif isinstance(raw, str):
        # [CQ:image,file=xxx,url=yyy]
        idx = 0
        while True:
            start = raw.find("[CQ:image,", idx)
            if start < 0:
                break
            end = raw.find("]", start)
            if end < 0:
                break
            body = raw[start + len("[CQ:image,"):end]
            data: Dict[str, Any] = {}
            for part in body.split(","):
                if "=" in part:
                    k, v = part.split("=", 1)
                    data[k.strip()] = v.strip()
            out.append(data)
            idx = end + 1
    return out


async def _fetch(session, url: str) -> Optional[bytes]:
    if not url:
        return None
    try:
        async with session.get(url, timeout=20) as resp:
            if resp.status != 200:
                return None
            if resp.content_length and resp.content_length > MAX_IMAGE_BYTES:
                return None
            # 不能写 resp.content.read(n)：aiohttp 的 StreamReader.read(n) 只保证
            # 「最多 n 字节」，缓冲区一有数据就提前返回，图片会被截成 16KB 半截，
            # PIL 解不开，指纹永远是空的。必须一路读到 EOF。
            chunks = []
            total = 0
            async for chunk in resp.content.iter_chunked(65536):
                total += len(chunk)
                if total > MAX_IMAGE_BYTES:
                    return None
                chunks.append(chunk)
            if not chunks:
                return None
            return b"".join(chunks)
    except Exception as exc:
        logger.debug(f"[表情包黑名单] 下载历史图失败: {exc}")
        return None


class BackfillJob:
    """一次补图任务的进度与执行体。同一时间只允许跑一个。"""

    def __init__(self, plugin) -> None:
        self.plugin = plugin
        self.state: Dict[str, Any] = {
            "running": False,
            "group": "",
            "scanned": 0,
            "images": 0,
            "matched": 0,
            "filled": 0,
            "pending": 0,
            # 诊断用：光看「扫了多少张图」分不清是图不在这个群、下载失败，
            # 还是算出了指纹但阈值没对上。这几个数把链路切开，排障时直接看。
            "downloaded": 0,
            "hashed": 0,
            "closest": None,
            "bad_samples": [],
            "error": "",
            "started_at": 0,
            "finished_at": 0,
        }
        self._task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------ 对外
    def status(self) -> Dict[str, Any]:
        st = dict(self.state)
        st["missing"] = self._missing_count()
        return st

    def start(self, group_id: str, pages: int = 5) -> Dict[str, Any]:
        if self.state["running"]:
            return {"started": False, "reason": "已经有一个补图任务在跑"}
        if not str(group_id or "").strip():
            return {"started": False, "reason": "得先指定一个群号，群历史只能按群翻"}
        self.state.update(
            running=True,
            group=str(group_id),
            scanned=0,
            images=0,
            matched=0,
            filled=0,
            pending=self._missing_count(),
            downloaded=0,
            hashed=0,
            closest=None,
            bad_samples=[],
            error="",
            started_at=int(time.time()),
            finished_at=0,
        )
        self._task = asyncio.create_task(self._run(str(group_id), max(1, min(50, pages))))
        return {"started": True, "group": str(group_id), "pages": pages}

    # ------------------------------------------------------------ 内部
    def _missing_count(self) -> int:
        try:
            return sum(1 for i in self.plugin.store.items if not i.get("thumb"))
        except Exception:
            return 0

    async def _run(self, group_id: str, pages: int) -> None:
        plugin = self.plugin
        try:
            import aiohttp

            async with aiohttp.ClientSession() as session:
                for _ in range(pages):
                    result = await plugin._call_action(
                        None, "get_group_msg_history", group_id=group_id, count=PAGE_SIZE
                    )
                    if not isinstance(result, dict):
                        self.state["error"] = "协议端没有返回消息历史"
                        break
                    msgs = result.get("messages") or []
                    if not msgs:
                        break
                    for msg in reversed(msgs):
                        if not isinstance(msg, dict):
                            continue
                        self.state["scanned"] += 1
                        await self._scan_message(msg, group_id, session)
                    if len(msgs) < PAGE_SIZE:
                        break
                    # 翻更旧的一页：用最早一条的 message_id 当游标
                    oldest = msgs[0].get("message_id") if isinstance(msgs[0], dict) else None
                    if oldest is None:
                        break
                    newer = await plugin._call_action(
                        None,
                        "get_group_msg_history",
                        group_id=group_id,
                        count=PAGE_SIZE,
                        message_seq=oldest,
                        reverse=True,
                    )
                    extra = (newer or {}).get("messages") if isinstance(newer, dict) else None
                    if not extra:
                        break
                    for msg in reversed(extra):
                        self.state["scanned"] += 1
                        await self._scan_message(msg, group_id, session)
        except Exception as exc:
            self.state["error"] = f"{type(exc).__name__}: {exc}"
            logger.warning(f"[表情包黑名单] 补缩略图中断: {exc}")
        finally:
            self.state["running"] = False
            self.state["finished_at"] = int(time.time())
            self.state["pending"] = self._missing_count()
            try:
                plugin.store.flush()
            except Exception:
                pass

    async def _scan_message(self, msg: Dict[str, Any], group_id: str, session) -> None:
        plugin = self.plugin
        for seg in _image_segments(msg):
            # 已经全补完了就提前收工，不用把历史翻干净
            if self._missing_count() == 0:
                return
            url = seg.get("url") or seg.get("file") or ""
            if not url:
                continue
            self.state["images"] += 1
            data = await _fetch(session, url)
            if not data:
                continue
            self.state["downloaded"] += 1
            hashes = await asyncio.to_thread(hash_variants, data)
            if not hashes:
                self._note_bad_sample(data)
                continue
            self.state["hashed"] += 1
            item = plugin.store.find_match(
                hashes,
                group_id,
                plugin.ph_threshold,
                plugin.dh_threshold,
                plugin.color_threshold,
            )
            if not item:
                self._note_closest(hashes, group_id)
                continue
            self.state["matched"] += 1
            if item.get("thumb"):
                continue
            thumb = await asyncio.to_thread(normalize_for_thumb, data, 200)
            if not thumb:
                continue
            if plugin.store.set_thumb(item["id"], thumb):
                self.state["filled"] += 1
                logger.info(
                    f"[表情包黑名单] 给 {item['id']} 补上了缩略图（群 {group_id} 历史消息）"
                )
            await asyncio.sleep(FETCH_GAP)

    def _note_bad_sample(self, data: bytes) -> None:
        """记下「下到了但解不开」的样本，最多留 5 条。

        实测出现过 342 张里 252 张算不出指纹，这种时候光看计数没有用，得
        知道下回来的到底是什么字节 —— 常见是 QQ 那一侧的占位图、过期链接
        返回的错误页，或者 PIL 不认的格式。
        """
        samples = self.state.setdefault("bad_samples", [])
        if len(samples) >= 5:
            return
        samples.append({
            "bytes": len(data),
            "magic": data[:12].hex(),
            "head": data[:32].decode("latin-1").replace("\n", " "),
        })

    def _note_closest(self, hashes, group_id: str) -> None:
        """记下「最像但没够阈值」的那一张，排障时一眼看出差多远。

        只记 pHash 距离最小的一条：如果差距一直在 20 上下，说明图根本不是
        同一张；如果卡在阈值边上（9、10），那就是阈值太紧，不是找错了。
        """
        try:
            from .phash import hamming

            for item in self.plugin.store.items:
                item_group = item.get("group") or ""
                if item_group and item_group != group_id:
                    continue
                for pair in self.plugin.store._pairs_of(item):  # noqa: SLF001
                    item_ph = pair[0]
                    for group in hashes:
                        ph = group[0]
                        dist = hamming(ph, item_ph)
                        cur = self.state.get("closest")
                        if cur is None or dist < cur.get("distance", 99):
                            self.state["closest"] = {
                                "id": item.get("id", ""),
                                "note": item.get("note", ""),
                                "distance": dist,
                            }
        except Exception:
            pass
