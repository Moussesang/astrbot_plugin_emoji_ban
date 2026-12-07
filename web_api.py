# -*- coding: utf-8 -*-
"""插件自带 Web 面板的后端接口。

AstrBot 的插件页面（views/<名字>/index.html）跑在 iframe 里，通过 postMessage
桥接调用下面这些接口。注册方式是 context.register_web_api("/插件名/路径", ...)，
前端拼出来的实际 URL 是 /api/v1/plugins/extensions/<插件名>/<路径>。

约定（踩过的坑，改之前先看）：
  - 成功返回的字典里不能出现 status="error"，前端见到就当异常抛出。
  - 前端拿到的数据是 response.data.data ?? response.data，所以统一包一层
    {"ok": True, "data": ...} 给前端，里面再放真正的业务数据。
  - 上传走 multipart，字段名固定是 file（bridge 里写死的）。
"""

from __future__ import annotations

import base64
import pathlib
import time
from typing import Any, Dict, List, Optional

from astrbot.api import logger
from astrbot.api.web import error_response, json_response, request

from .phash import flip_group, hash_variants, normalize_for_thumb

# 上传图片的大小上限，防止有人往面板里传个大文件把内存撑爆
MAX_UPLOAD_BYTES = 16 * 1024 * 1024


def _ok(data: Any = None) -> Any:
    return json_response({"ok": True, "data": data})


def _fail(message: str, status_code: int = 400) -> Any:
    return error_response(message, status_code=status_code)


def _data_uri(path) -> str:
    """把缩略图读成 data URL。

    不用 file_response：前端的 download 是拿 blob 直接触发浏览器下载，
    没法塞进 <img>。缩略图只有几 KB，base64 塞进 JSON 最省事。
    """
    try:
        raw = pathlib.Path(path).read_bytes()
    except Exception as exc:
        logger.debug(f"[表情包黑名单] 读缩略图失败: {exc}")
        return ""
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _int_param(value: Any, default: int = 0) -> int:
    try:
        return int(str(value).strip())
    except Exception:
        return default


class WebPanel:
    """把插件的存储能力包装成一组 HTTP 接口。"""

    def __init__(self, plugin) -> None:
        self.plugin = plugin
        # 群号 -> (群名, 取到的时间)。群名不会天天变，缓存一天足够。
        self._group_names: Dict[str, tuple] = {}

    # ================================================================ 注册
    def register(self, context) -> None:
        routes = [
            ("overview", self.api_overview, ["GET"], "面板概览"),
            ("list", self.api_list, ["GET"], "黑名单列表"),
            ("groups", self.api_groups, ["GET"], "出现过的群"),
            ("thumb", self.api_thumb, ["GET"], "黑名单缩略图"),
            ("remove", self.api_remove, ["POST"], "移出黑名单"),
            ("add/upload", self.api_add_upload, ["POST"], "上传图片算指纹"),
            ("add/meta", self.api_add_meta, ["POST"], "补群号备注"),
            ("review", self.api_review, ["GET"], "拦截待审列表"),
            ("review/thumb", self.api_review_thumb, ["GET"], "待审缩略图"),
            ("review/confirm", self.api_review_confirm, ["POST"], "确认拉黑"),
            ("review/dismiss", self.api_review_dismiss, ["POST"], "放行放过"),
            ("review/clear", self.api_review_clear, ["POST"], "清空待审"),
            ("settings", self.api_settings, ["GET"], "读取关键设置"),
            ("settings/save", self.api_settings_save, ["POST"], "保存关键设置"),
            ("backfill/start", self.api_backfill_start, ["POST"], "补缩略图"),
            ("backfill/status", self.api_backfill_status, ["GET"], "补缩略图进度"),
        ]
        name = getattr(self.plugin, "PLUGIN_NAME", "astrbot_plugin_emoji_ban")
        for path, handler, methods, desc in routes:
            route = f"/{name}/{path}"
            try:
                context.register_web_api(route, handler, methods, desc)
            except TypeError:
                # 旧版 AstrBot 的签名没有 desc 参数
                try:
                    context.register_web_api(route, handler, methods)
                except TypeError as exc:
                    logger.error(f"[表情包黑名单] 注册 Web 接口失败 {route}: {exc}")
            except Exception as exc:
                logger.error(f"[表情包黑名单] 注册 Web 接口失败 {route}: {exc}")

    # ================================================================ 工具
    async def _group_name(self, group_id: str) -> str:
        """尽量取群名；取不到就返回空串，前端只显示群号。"""
        gid = str(group_id or "")
        if not gid:
            return ""
        cached = self._group_names.get(gid)
        now = time.time()
        if cached and now - cached[1] < 86400:
            return cached[0]
        name = ""
        try:
            result = await self.plugin._call_action(
                None, "get_group_info", group_id=gid, no_cache=True
            )
            if isinstance(result, dict):
                name = str(result.get("group_name") or "")
        except Exception as exc:
            logger.debug(f"[表情包黑名单] 取群名失败 {gid}: {exc}")
        self._group_names[gid] = (name, now)
        return name

    async def _group_map(self, group_ids) -> Dict[str, str]:
        out = {}
        for gid in group_ids:
            gid = str(gid or "")
            if gid:
                out[gid] = await self._group_name(gid)
        return out

    @staticmethod
    def _item_view(item: Dict, group_names: Dict[str, str]) -> Dict:
        gid = str(item.get("group") or "")
        return {
            "id": item.get("id") or "",
            "note": item.get("note") or "",
            "group": gid,
            "group_name": group_names.get(gid, "") if gid else "",
            "scope": "group" if gid else "all",
            "created_at": int(item.get("created_at") or 0),
            "hits": int(item.get("hits") or 0),
            "thumb": bool(item.get("thumb")),
        }

    # ================================================================ 读
    async def api_overview(self) -> Any:
        store = self.plugin.store
        queue = getattr(self.plugin, "review", None)
        items = store.items
        total_hits = sum(int(i.get("hits") or 0) for i in items)
        groups = {str(i.get("group") or "") for i in items}
        groups.discard("")
        ocr = getattr(self.plugin, "ocr", None)
        return _ok({
            "total": len(items),
            "global_count": sum(1 for i in items if not i.get("group")),
            "group_count": sum(1 for i in items if i.get("group")),
            "hits": total_hits,
            "groups": len(groups),
            "pending": len(queue) if queue is not None else 0,
            "review_mode": self.plugin._cfg("review_mode", "off"),
            "ocr_enabled": bool(ocr is not None and ocr.active),
            "enabled": self.plugin._cfg_bool("enabled", True),
            "mute_duration": self.plugin._cfg_int("mute_duration", 600),
        })

    async def api_list(self) -> Any:
        query = request.query
        keyword = str(query.get("q", "") or "").strip().lower()
        scope = str(query.get("scope", "all") or "all")
        try:
            page = max(1, _int_param(query.get("page", 1), 1))
        except Exception:
            page = 1
        try:
            size = min(200, max(1, _int_param(query.get("size", 20), 20)))
        except Exception:
            size = 20

        items = list(self.plugin.store.items)
        if scope == "global":
            items = [i for i in items if not i.get("group")]
        elif scope == "group":
            items = [i for i in items if i.get("group")]
        if keyword:
            items = [
                i for i in items
                if keyword in str(i.get("note") or "").lower()
                or keyword in str(i.get("id") or "").lower()
                or keyword in str(i.get("group") or "")
            ]
        items.sort(key=lambda i: int(i.get("created_at") or 0), reverse=True)

        group_names = await self._group_map({i.get("group") for i in items})
        total = len(items)
        start = (page - 1) * size
        page_items = [_item_from(i, group_names) for i in items[start:start + size]]
        return _ok({
            "items": page_items,
            "total": total,
            "page": page,
            "size": size,
            "pages": max(1, (total + size - 1) // size),
        })

    async def api_groups(self) -> Any:
        """列出黑名单里出现过的群，供前端下拉筛选。"""
        store = self.plugin.store
        counter: Dict[str, int] = {}
        for item in store.items:
            gid = str(item.get("group") or "")
            if gid:
                counter[gid] = counter.get(gid, 0) + 1
        global_count = sum(1 for i in store.items if not i.get("group"))
        names = await self._group_map(counter.keys())
        groups = [
            {"group": gid, "name": names.get(gid, ""), "count": count}
            for gid, count in sorted(counter.items(), key=lambda kv: -kv[1])
        ]
        return _ok({"groups": groups, "global_count": global_count})

    async def api_thumb(self) -> Any:
        item_id = str(request.query.get("id", "") or "").strip()
        item = self.plugin.store.get(item_id)
        if not item:
            return _fail("没找到这条记录", status_code=404)
        path = self.plugin.store.thumb_path(item)
        if not path:
            return _fail("这条没有缩略图", status_code=404)
        return _ok({"src": _data_uri(path)})

    # ================================================================ 写
    async def api_remove(self) -> Any:
        body = await request.json(default={}) or {}
        ids = body.get("ids")
        if isinstance(ids, str):
            ids = [ids]
        if not isinstance(ids, list):
            single = str(body.get("id") or "").strip()
            ids = [single] if single else []
        removed, missing = [], []
        for raw in ids:
            item_id = str(raw or "").strip()
            if not item_id:
                continue
            item = self.plugin.store.get(item_id)
            if self.plugin.store.remove(item_id):
                removed.append(item_id)
                logger.info(
                    f"[表情包黑名单] 后台移出黑名单 {item_id}"
                    f"（{item.get('note') if item else ''}）"
                )
            else:
                missing.append(item_id)
        if not removed:
            return _fail("没有可移除的条目，id 可能已经变了")
        return _ok({"removed": removed, "missing": missing})

    async def api_add_upload(self) -> Any:
        """第一步：把图传上来，算指纹进黑名单。

        multipart 字段名固定 file —— bridge 的 upload 只发文件，
        群号和备注拿不到，所以走第二步 add/meta 补。
        """
        files = await request.files()
        upload = files.get("file")
        if upload is None:
            return _fail("没有收到图片，请重新选一张")

        data = await upload.read()
        await upload.close()
        if not data:
            return _fail("图片内容为空")
        if len(data) > MAX_UPLOAD_BYTES:
            return _fail("图片太大，请控制在 16 MB 以内")

        hashes = hash_variants(data)
        if not hashes:
            return _fail("这张图读不出来（格式不支持或已损坏）")

        before = len(self.plugin.store)
        mirror = None
        try:
            mirror = flip_group(data)
        except Exception:
            mirror = None
        item = self.plugin.store.add(
            hashes,
            ph_threshold=self.plugin.ph_threshold,
            dh_threshold=self.plugin.dh_threshold,
            color_threshold=self.plugin.color_threshold,
            mirror=mirror,
        )
        # add() 幂等：命中已有条目就返回那一条，条目数没涨 = 这次是重复
        created = len(self.plugin.store) > before
        thumb = normalize_for_thumb(data, max_side=160)
        if thumb:
            self.plugin.store.set_thumb(item["id"], thumb)
        logger.info(
            f"[表情包黑名单] 后台上传 {item['id']}（重复={not created}）"
        )
        return _ok({"id": item["id"], "duplicate": not created})

    async def api_add_meta(self) -> Any:
        """第二步：给刚传上来的条目补群号和备注。"""
        body = await request.json(default={}) or {}
        item_id = str(body.get("id") or "").strip()
        if not item_id:
            return _fail("缺少条目 id")
        group = str(body.get("group", "") or "").strip()
        if group and not group.isdigit():
            return _fail("群号必须是纯数字")
        note = str(body.get("note", "") or "").strip()
        item = self.plugin.store.set_meta(item_id, note=note, group=group)
        if not item:
            return _fail("条目不存在，可能已经被删了", status_code=404)
        variant = body.get("variant")
        if variant is not None:
            self.plugin.store.set_variant(item_id, bool(variant))
            item = self.plugin.store.get(item_id) or item
        logger.info(
            f"[表情包黑名单] 面板设置 {item_id}：群={group or '全部'} 备注={note or '（空）'}"
        )
        names = await self._group_map([group] if group else [])
        return _ok({"item": _item_from(item, names)})

    # ================================================================ 待审
    async def api_review(self) -> Any:
        queue = getattr(self.plugin, "review", None)
        if queue is None:
            return _ok({"items": [], "total": 0})
        items = sorted(queue.items, key=lambda i: int(i.get("created_at") or 0), reverse=True)
        names = await self._group_map({i.get("group") for i in items})
        out = []
        for item in items[:100]:
            gid = str(item.get("group") or "")
            out.append({
                "id": item.get("id") or "",
                "group": gid,
                "group_name": names.get(gid, ""),
                "user": item.get("user") or "",
                "kind": item.get("kind") or "hash",
                "reason": item.get("reason") or "",
                "evidence": item.get("evidence") or "",
                "hits": item.get("hits") or [],
                "item_id": item.get("item_id") or "",
                "sha": item.get("sha") or "",
                "thumb": bool(item.get("thumb")),
                "created_at": int(item.get("created_at") or 0),
            })
        return _ok({"items": out, "total": len(queue)})

    async def api_review_thumb(self) -> Any:
        queue = getattr(self.plugin, "review", None)
        if queue is None:
            return _fail("待审队列没启用", status_code=404)
        rid = str(request.query.get("id", "") or "").strip()
        item = queue.get(rid)
        if not item:
            return _fail("没找到这条待审记录", status_code=404)
        path = queue.thumb_path(item)
        if not path:
            return _fail("这条没有缩略图", status_code=404)
        return _ok({"src": _data_uri(path)})

    async def api_review_confirm(self) -> Any:
        """确认违规：加进黑名单，再补一次处罚。"""
        body = await request.json(default={}) or {}
        rid = str(body.get("id") or "").strip()
        queue = getattr(self.plugin, "review", None)
        if queue is None or not rid:
            return _fail("参数不对")
        item = queue.get(rid)
        if not item:
            return _fail("这条记录已经处理过了")

        hashes = item.get("hashes") or []
        group = str(body.get("group") or item.get("group") or "").strip()
        note = str(body.get("note") or "").strip() or self._auto_note(item)
        if not hashes:
            # OCR 命中的条目没带指纹（拦住它的是图上的字，不是图形）。但队列里存了
            # 缩略图，拿它现算一份指纹就够了 —— 实测缩略图和原图的 pHash 完全相同，
            # 用不着原图。这样「确认拉黑」才算真的把这张图拉黑，而不是白点一下。
            path = queue.thumb_path(item)
            if path:
                try:
                    hashes = hash_variants(path.read_bytes()) or []
                except Exception as exc:
                    logger.warning(f"[表情包黑名单] 待审算指纹失败 {rid}: {exc}")
                    hashes = []
        if not hashes:
            queue.pop(rid)
            return _ok({"review": rid, "added": None, "note": "这条没有图也读不出指纹，已直接放行"})

        # 变体自学习：灰区待审确认后不新建条目，把这张图的指纹并进
        # 原条目的 alt 列表，下次命中走常规判定；文本指纹确认后把
        # OCR 文字存回原条目，吃同模板换字的图。
        kind = str(item.get("kind") or "hash")
        target_id = str(item.get("item_id") or "").strip()
        if kind in ("variant_gray", "ocr_text") and target_id:
            target = self.plugin.store.get(target_id)
            if target is not None:
                if kind == "variant_gray":
                    self.plugin.store.append_alt(
                        target_id, [tuple(h) for h in hashes]
                    )
                else:
                    self.plugin.store.set_text(
                        target_id, str(item.get("evidence") or "")
                    )
                path = queue.thumb_path(item)
                if path:
                    try:
                        if not target.get("thumb"):
                            self.plugin.store.set_thumb(
                                target_id, path.read_bytes()
                            )
                    except Exception:
                        pass
                entry = self.plugin.store.get(target_id) or target
                queue.pop(rid)
                punished = await self.plugin.punish_pending(item, entry)
                names = await self._group_map([group] if group else [])
                logger.info(
                    f"[表情包黑名单] 待审并入原条目 {target_id}（原 {rid}，kind={kind}）"
                )
                return _ok({"item": _item_from(entry, names), "punished": punished, "merged": True})

        mirror = None
        try:
            mp = queue.thumb_path(item)
            if mp:
                mirror = flip_group(mp.read_bytes())
        except Exception:
            mirror = None
        entry = self.plugin.store.add(
            [tuple(h) for h in hashes],
            note=note,
            group=group,
            ph_threshold=self.plugin.ph_threshold,
            dh_threshold=self.plugin.dh_threshold,
            color_threshold=self.plugin.color_threshold,
            mirror=mirror,
        )
        path = queue.thumb_path(item)
        if path:
            try:
                self.plugin.store.set_thumb(entry["id"], path.read_bytes())
            except Exception:
                pass
        queue.pop(rid)

        punished = await self.plugin.punish_pending(item, entry)
        names = await self._group_map([group] if group else [])
        logger.info(f"[表情包黑名单] 待审确认拉黑 {entry['id']}（原 {rid}）")
        return _ok({"item": _item_from(entry, names), "punished": punished})

    async def api_review_dismiss(self) -> Any:
        body = await request.json(default={}) or {}
        rid = str(body.get("id") or "").strip()
        queue = getattr(self.plugin, "review", None)
        if queue is None or not rid:
            return _fail("参数不对")
        if not queue.pop(rid):
            return _fail("这条记录已经处理过了")
        logger.info(f"[表情包黑名单] 待审放行 {rid}")
        return _ok({"dismissed": rid})

    async def api_review_clear(self) -> Any:
        queue = getattr(self.plugin, "review", None)
        if queue is None:
            return _ok({"cleared": 0})
        count = queue.clear()
        logger.info(f"[表情包黑名单] 待审队列已清空 {count} 条")
        return _ok({"cleared": count})

    @staticmethod
    def _auto_note(item: Dict) -> str:
        kind = item.get("kind") or "hash"
        if kind == "ocr":
            hits = "、".join(item.get("hits") or [])
            return f"OCR 命中：{hits}" if hits else "OCR 命中"
        if kind == "ocr_text":
            return "文本指纹命中"
        if kind == "variant_gray":
            return "灰区确认变体"
        if kind == "clip":
            return "CLIP 语义命中"
        return "待审确认拉黑"

    # ================================================================ 设置
    async def api_settings(self) -> Any:
        cfg = {
            "enabled": self.plugin._cfg_bool("enabled", True),
            "recall_enabled": self.plugin._cfg_bool("recall_enabled", True),
            "mute_duration": self.plugin._cfg_int("mute_duration", 600),
            "notify_on_hit": self.plugin._cfg_bool("notify_on_hit", True),
            "review_mode": self.plugin._cfg("review_mode", "off"),
            "ocr_enabled": self.plugin._cfg_bool("ocr_enabled", False),
            "phash_threshold": self.plugin.ph_threshold,
            "dhash_threshold": self.plugin.dh_threshold,
            "variant_ph_relax": self.plugin.variant_ph_relax,
            "variant_dh_relax": self.plugin.variant_dh_relax,
            "region_hash_enabled": self.plugin.region_hash_enabled,
            "region_ph_relax": self.plugin.region_ph_relax,
            "region_color_mult": self.plugin.region_color_mult,
            "variant_gray_collect": self.plugin.gray_collect,
            "variant_gray_ph": self.plugin.gray_ph,
            "variant_gray_dh": self.plugin.gray_dh,
            "variant_gray_color_mult": self.plugin.gray_color_mult,
            "ocr_text_fingerprint": self.plugin.text_fingerprint,
            "ocr_text_similarity": self.plugin.text_similarity,
            "clip_enabled": self.plugin._cfg_bool("clip_enabled", False),
            # 面板字段是「跳过颜色闸门」：闸门开着时它应当是 False。
            "skip_color_gate": not self.plugin.color_gate_enabled,
            "negative_filter_enabled": self.plugin.neg_filter_enabled,
            "ocr_keyword_transcript": self.plugin._cfg(
                "ocr_keyword_scope", "transcript"
            )
            != "full",
            "mute_escalate": self.plugin._cfg_bool("mute_escalate", False),
            "mute_step": self.plugin._cfg_int("mute_step", 3),
            "mute_decay": self.plugin._cfg_int("mute_decay", 300),
            "mute_max": self.plugin._cfg_int("mute_max", 0),
        }
        return _ok(cfg)

    # ---------------------------------------------------------- 补缩略图
    async def api_backfill_start(self) -> Any:
        """翻群历史把没有缩略图的老条目补回来。

        入口是 POST，但活儿立刻丢给后台任务：一个群翻几百条历史、每条可能
        下载一张图，几秒钟根本做不完，放请求里同步跑必然超时。
        """
        job = getattr(self.plugin, "backfill", None)
        if job is None:
            return _fail("补图模块没加载")
        body = await request.json(default={}) or {}
        group_id = str(body.get("group") or "").strip()
        pages = _int_param(body.get("pages"), 5)
        outcome = job.start(group_id, pages)
        if not outcome.get("started"):
            return _fail(outcome.get("reason") or "启动失败")
        return _ok(outcome)

    async def api_backfill_status(self) -> Any:
        job = getattr(self.plugin, "backfill", None)
        if job is None:
            return _fail("补图模块没加载")
        return _ok(job.status())

    async def api_settings_save(self) -> Any:
        body = await request.json(default={}) or {}
        allowed = {
            "enabled", "recall_enabled", "mute_duration",
            "notify_on_hit", "review_mode", "ocr_enabled",
            "variant_ph_relax", "variant_dh_relax",
            "region_hash_enabled", "region_ph_relax", "region_color_mult",
            "variant_gray_collect", "variant_gray_ph",
            "variant_gray_dh", "variant_gray_color_mult",
            "ocr_text_fingerprint", "ocr_text_similarity",
            "ocr_keyword_transcript", "clip_enabled", "skip_color_gate",
            "negative_filter_enabled",
            "mute_escalate", "mute_step", "mute_decay", "mute_max",
        }
        int_keys = {
            "variant_ph_relax": (0, 24, 6),
            "variant_dh_relax": (0, 28, 4),
            "region_ph_relax": (0, 24, 6),
            "variant_gray_ph": (0, 24, 6),
            "variant_gray_dh": (0, 28, 4),
            "mute_step": (0, 86400, 3),
            "mute_decay": (0, 86400, 300),
            "mute_max": (0, 2592000, 0),
        }
        float_keys = {
            "region_color_mult": (1.0, 10.0, 2.0),
            "variant_gray_color_mult": (1.0, 10.0, 3.0),
            "ocr_text_similarity": (0.5, 1.0, 0.85),
        }
        changed = {}
        for key, value in body.items():
            if key not in allowed:
                continue
            if key in ("enabled", "recall_enabled", "notify_on_hit", "ocr_enabled",
                       "region_hash_enabled", "variant_gray_collect",
                       "ocr_text_fingerprint", "ocr_keyword_transcript",
                       "clip_enabled", "skip_color_gate", "mute_escalate",
                       "negative_filter_enabled"):
                value = bool(value)
            elif key in int_keys:
                lo, hi, _ = int_keys[key]
                value = max(lo, min(hi, _int_param(value, _)))
            elif key in float_keys:
                lo, hi, _ = float_keys[key]
                try:
                    value = max(lo, min(hi, float(value)))
                except (TypeError, ValueError):
                    continue
            elif key == "mute_duration":
                value = max(0, min(30 * 86400, _int_param(value, 600)))
            elif key == "review_mode":
                value = str(value or "off")
                if value not in ("off", "on"):
                    value = "off"
            changed[key] = value
        # 面板的「只认图内文字」勾选翻译成 ocr_keyword_scope 配置
        if "ocr_keyword_transcript" in changed:
            flag = changed.pop("ocr_keyword_transcript")
            changed["ocr_keyword_scope"] = "transcript" if flag else "full"
        if not changed:
            return _fail("没有可保存的字段")

        config = getattr(self.plugin, "config", None)
        if config is None:
            return _fail("读不到插件配置")
        for key, value in changed.items():
            try:
                config[key] = value
            except Exception:
                pass
        # AstrBot 的 save_config() 返回 None（astrbot/core/config/astrbot_config.py:282
        # 声明 -> None），不是布尔值，拿 bool() 一盖永远是 False，前端就会一直提示
        # 「没落盘」。这里只看有没有抛异常。
        saved = False
        save = getattr(config, "save_config", None)
        if callable(save):
            try:
                save()
                saved = True
            except Exception as exc:
                logger.error(f"[表情包黑名单] 保存配置失败: {exc}")
        logger.info(f"[表情包黑名单] 后台改了设置: {changed}（落盘={saved}）")
        return _ok({"changed": changed, "saved": saved})


def _item_from(item: Dict, group_names: Dict[str, str]) -> Dict:
    """黑名单条目 -> 前端用的扁平结构。"""
    gid = str(item.get("group") or "")
    return {
        "id": item.get("id") or "",
        "note": item.get("note") or "",
        "group": gid,
        "group_name": group_names.get(gid, "") if gid else "",
        "scope": "group" if gid else "all",
        "created_at": int(item.get("created_at") or 0),
        "hits": int(item.get("hits") or 0),
        "thumb": bool(item.get("thumb")),
        "variant": bool(item.get("variant")),
        "has_text": bool(str(item.get("text") or "").strip()),
        "has_clip": bool(item.get("clip")),
    }
