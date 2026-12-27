# -*- coding: utf-8 -*-
"""表情包黑名单 —— 认图 + 认字的群管插件。

两条独立的识别线，一次下载喂两边：

认图（感知哈希为主，不烧 token）
    给图片算 pHash / dHash / 颜色指纹（动图多帧采样 + 上 70% 区域哈希），
    把被拉黑的那张图记下来。之后任何人发同一张图，哪怕被压缩、转发、
    加过水印、改过大小、贴到画布上、加了字幕，都能认出来并撤回 + 禁言。
    「变体档」条目还能放宽阈值、跳过颜色闸门，吃下同图换色的变体。
    （可选）CLIP 语义向量认「画面内容像不像」，专治同角色不同构图的
    二创变体；完全可选，没装 onnxruntime 时自动跳过。

认字（LLM 视觉识别，自带实现）
    用大模型把图里的文字读出来，按关键词命中就撤回 + 禁言。
    适合「图每张都不一样，但上面写的广告词是同一套」的场景 ——
    拉黑一张图管不住，认字才管得住。
    OCR 完全内置在 ocr.py 里，不依赖群管插件，provider 解析自带三级回退。

工作流程：
    消息进来 -> 取出所有图片段（含被引用消息里的图）
             -> 下载一次字节，算 pHash / dHash（动图多帧 + 区域哈希）
             -> 与黑名单比距离（常规/变体档/区域哈希三档），命中就撤回
                + 禁言，结束
             -> 没命中，灰区比对：离某条黑名单很近的图进待审，管理员
                确认后并进原条目（变体自学习）
             -> （可选）CLIP 语义比对：画面内容像的图按语义命中
             -> 最后把同一份字节交给 OCR 转录
             -> 文字命中关键词，撤回 + 禁言；文字与某条黑名单高度相似
                也算命中（文本指纹）

已知限制：QQ 商城表情（mface）在 AstrBot 的 aiocqhttp 适配器里就被丢弃，
不会出现在消息里，所以本插件只能覆盖以图片形式发送的表情包。

命令：
    /表情包黑名单                   查看帮助
    /表情包黑名单 add [备注]        拉黑（作用于所有群）
    /表情包黑名单 add 本群 [备注]   只在当前群拉黑
    /表情包黑名单 add -v [备注]     拉黑并开「变体档」（吃同图换色变体）
    /表情包黑名单 变体 <id> [on/off] 开关某条的变体档
    /表情包黑名单 del <id>          移除
    /表情包黑名单 list              查看本群生效的条目
    /表情包黑名单 clear [all]       清空本群专属条目；clear all 清空全部
    /表情包黑名单 debug             打印当前图与各条目的实际距离，用于调阈值

    群管（group_admin.py，同样自带实现，不依赖 group_guardian）
    /群管 禁言 @人 [时长]           时长支持 600 / 10m / 2h / 1d
    /群管 踢 @人 / 解禁 @人 / 全禁 [开/关]
    /群管 改名 @人 新名片 / 头衔 @人 内容
    /群管 上管 @人 / 下管 @人       任免管理员，只有群主能成
    /群管 撤回 / 清屏 @人 [条数]
    /群管 禁言列表 / 成员 [关键词]
    /群管 公告 内容 / 公告列表 / 删公告 <id>
    /群管 精华 / 取消精华           都要先引用消息
    /群管 文件 / 删文件 <id> [busid] / 群名 新名字

    目标识别顺序：@ 到的人 > 引用消息的发送者 > 参数里的纯数字 QQ 号（≥5 位）。
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import time
from pathlib import Path
from typing import List, Optional, Tuple

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.star import Context, Star, register

try:
    from astrbot.api.message_components import Image, Reply
except Exception:  # pragma: no cover - 极旧版本兜底
    from astrbot.core.message.components import Image, Reply  # type: ignore

from .group_admin import GroupAdmin
from .escalation import MuteEscalator
from .ocr import VisionOCR, guess_image_kind
from .clipvec import ClipEncoder
from .phash import (
    color_distance,
    flip_group,
    frame_info_score,
    hamming,
    hash_variants,
    invert_variants,
    is_degenerate,
    normalize_for_thumb,
)
from .backfill import BackfillJob
from .review import ReviewQueue
from .store import BlacklistStore
from .web_api import WebPanel

PLUGIN_NAME = "astrbot_plugin_emoji_ban"

# 单条消息最多处理多少张图，防止有人一次发几十张图把协程拖住
MAX_IMAGES_PER_MESSAGE = 4
# 单张图片下载 + 解码的总超时（秒）
IMAGE_TIMEOUT = 10.0
# OneBot API 调用超时（秒）
ONEBOT_CALL_TIMEOUT = 20.0


def _get_data_dir() -> Path:
    try:
        from astrbot.core.utils.astrbot_path import get_astrbot_data_path

        root = Path(get_astrbot_data_path())
    except Exception:
        root = Path("data")
    return root / "plugin_data" / PLUGIN_NAME


@register(
    name=PLUGIN_NAME,
    author="Moussesang",
    desc="认图（感知哈希）+ 认字（大模型 OCR）两路拦违规图，另附整套群管指令与 Web 管理面板，不依赖其他插件",
    version="1.3.9",
    repo="https://github.com/Moussesang/astrbot_plugin_emoji_ban",
)
class EmojiBanPlugin(Star):
    def __init__(self, context: Context, config=None):
        super().__init__(context)
        self.config = config if config is not None else {}
        self.data_dir = _get_data_dir()
        self.store = BlacklistStore(self.data_dir)
        self._client = None
        self._role_cache: dict = {}
        # 同一张图短时间内被多人转发时，避免重复下载解码
        self._hash_cache: dict = {}
        # 命中计数落盘的节流时间戳（避免每条命中都写一次文件）
        self._last_flush = 0.0
        self._mutes = MuteEscalator()
        # 本插件自带的 LLM 识图，不依赖群管插件
        self.ocr = VisionOCR(context, self._cfg)
        # CLIP 语义向量（可选重型层）：没装 onnxruntime 或没下模型时
        # active=False，主流程自动跳过，不影响原有识别链路
        self.clip = ClipEncoder(self._cfg, self.data_dir)
        # 群管动作，同样自带实现
        self.admin = GroupAdmin(self)
        self._bot_uid = ""
        # 待审队列：review_mode 打开时命中不立刻处罚，先攒着等人审核
        self.review = ReviewQueue(self.data_dir)
        # 老条目补缩略图：翻群历史找原图，按指纹认回来
        self.backfill = BackfillJob(self)
        # 自带 Web 面板（views/panel/index.html 的后端接口）
        self.panel = WebPanel(self)
        try:
            self.panel.register(context)
        except Exception as exc:
            logger.error(f"[表情包黑名单] 注册 Web 面板失败: {exc}")
        logger.info(
            f"[表情包黑名单] 插件已加载，当前黑名单 {len(self.store)} 条，"
            f"待审 {len(self.review)} 条"
        )

    # ================================================================ 配置
    def _cfg(self, key: str, default=None):
        try:
            value = self.config.get(key, default)
        except Exception:
            value = default
        return default if value is None else value

    def _cfg_bool(self, key: str, default: bool) -> bool:
        try:
            return bool(self.config.get(key, default))
        except Exception:
            return default

    def _cfg_int(self, key: str, default: int) -> int:
        try:
            return int(self.config.get(key, default))
        except Exception:
            return default

    @property
    def ph_threshold(self) -> int:
        return max(1, min(24, self._cfg_int("phash_threshold", 8)))

    @property
    def dh_threshold(self) -> int:
        return max(1, min(28, self._cfg_int("dhash_threshold", 10)))

    @property
    def color_threshold(self) -> float:
        try:
            value = float(self.config.get("color_threshold", 0.02))
        except Exception:
            value = 0.02
        return max(0.001, min(0.5, value))

    def _cfg_float(self, key: str, default: float) -> float:
        try:
            return float(self.config.get(key, default))
        except Exception:
            return default

    @property
    def variant_ph_relax(self) -> int:
        return max(0, min(24, self._cfg_int("variant_ph_relax", 6)))

    @property
    def variant_dh_relax(self) -> int:
        return max(0, min(28, self._cfg_int("variant_dh_relax", 4)))

    @property
    def region_hash_enabled(self) -> bool:
        return self._cfg_bool("region_hash_enabled", True)

    @property
    def region_ph_relax(self) -> int:
        return max(0, min(24, self._cfg_int("region_ph_relax", 6)))

    @property
    def region_color_mult(self) -> float:
        return max(1.0, min(10.0, self._cfg_float("region_color_mult", 2.0)))

    @property
    def color_gate_enabled(self) -> bool:
        # skip_color_gate=true 表示用户要「跳过颜色闸门」，闸门应当关闭。
        # v1.3.3~v1.3.6 这里少了个 not，方向是反的：面板开着「跳过」反而闸门生效。
        return not self._cfg_bool("skip_color_gate", False)

    @property
    def neg_filter_enabled(self) -> bool:
        # 负片（反色）滤镜变体：常规指纹未命中时整帧反色再比一轮。
        return self._cfg_bool("negative_filter_enabled", True)

    @property
    def gray_collect(self) -> bool:
        return self._cfg_bool("variant_gray_collect", True)

    @property
    def gray_ph(self) -> int:
        return max(0, min(24, self._cfg_int("variant_gray_ph", 6)))

    @property
    def gray_dh(self) -> int:
        return max(0, min(28, self._cfg_int("variant_gray_dh", 4)))

    @property
    def gray_color_mult(self) -> float:
        return max(1.0, min(10.0, self._cfg_float("variant_gray_color_mult", 3.0)))

    @property
    def text_fingerprint(self) -> bool:
        return self._cfg_bool("ocr_text_fingerprint", True)

    @property
    def text_similarity(self) -> float:
        return max(0.5, min(1.0, self._cfg_float("ocr_text_similarity", 0.85)))

    # ================================================================ OneBot 访问
    async def _get_client(self, event: AstrMessageEvent = None):
        """三级回退拿 aiocqhttp 客户端：事件自带 -> 缓存 -> platform_manager。"""
        if event is not None:
            client = self._normalize_client(getattr(event, "bot", None))
            if client:
                self._client = client
                return client
        cached = self._normalize_client(self._client)
        if cached:
            self._client = cached
            return cached
        try:
            pm = self.context.platform_manager
            platforms = pm.get_insts() if hasattr(pm, "get_insts") else []
            for platform in platforms or []:
                if hasattr(platform, "get_client"):
                    client = platform.get_client()
                    if inspect.isawaitable(client):
                        client = await client
                    client = self._normalize_client(client)
                    if client:
                        self._client = client
                        return client
                for attr in ("client", "bot", "api"):
                    client = self._normalize_client(getattr(platform, attr, None))
                    if client:
                        self._client = client
                        return client
        except Exception as e:
            logger.debug(f"[表情包黑名单] 从 platform_manager 取客户端失败: {e}")
        return None

    @staticmethod
    def _normalize_client(candidate):
        if not candidate:
            return None
        if hasattr(candidate, "call_action"):
            return candidate
        api = getattr(candidate, "api", None)
        if api is not None and hasattr(api, "call_action"):
            return api
        return None

    async def _call_action_checked(self, event, action: str, **params):
        """返回 (是否成功, data)。

        aiocqhttp 的 call_action 在 status=='failed' 时抛 ActionFailed，成功时
        返回 OneBot 结果的 data 字段。禁言/踢人/撤回这些动作的 data 本来就是
        null，所以 data 为 None 只代表「没有返回数据」，不代表失败。
        """
        client = await self._get_client(event)
        if not client:
            logger.warning(f"[表情包黑名单] 拿不到 OneBot 客户端，无法执行 {action}")
            return False, None
        try:
            data = await asyncio.wait_for(
                client.call_action(action, **params), timeout=ONEBOT_CALL_TIMEOUT
            )
            return True, data
        except asyncio.TimeoutError:
            logger.warning(f"[表情包黑名单] {action} 调用超时")
        except Exception as e:
            logger.warning(f"[表情包黑名单] {action} 调用失败: {e}")
        return False, None

    async def _call_action(self, event, action: str, **params):
        _, data = await self._call_action_checked(event, action, **params)
        return data

    async def _call_action_ok(self, event, action: str, **params) -> bool:
        ok, _ = await self._call_action_checked(event, action, **params)
        return ok

    # ================================================================ 事件字段
    @staticmethod
    def _group_id(event: AstrMessageEvent) -> str:
        try:
            gid = event.get_group_id()
            if gid:
                return str(gid)
        except Exception:
            pass
        raw = getattr(event.message_obj, "raw_message", None)
        if isinstance(raw, dict) and raw.get("group_id"):
            return str(raw["group_id"])
        return ""

    @staticmethod
    def _sender_id(event: AstrMessageEvent) -> str:
        candidates = []
        try:
            candidates.append(str(event.get_sender_id() or ""))
        except Exception:
            pass
        sender = getattr(getattr(event, "message_obj", None), "sender", None)
        if sender is not None:
            candidates.append(str(getattr(sender, "user_id", "") or ""))
        for value in candidates:
            if value and value != "None":
                return value
        return ""

    @staticmethod
    def _message_id(event: AstrMessageEvent) -> str:
        mid = getattr(getattr(event, "message_obj", None), "message_id", "")
        return str(mid) if mid else ""

    # ================================================================ 权限
    def _global_admins(self) -> List[str]:
        admins = []
        context = getattr(self, "context", None)
        for attr in ("astrbot_config",):
            conf = getattr(context, attr, None)
            try:
                values = conf.get("admin_id", []) if conf is not None else []
            except Exception:
                values = []
            admins.extend(str(v).strip() for v in values or [] if str(v).strip())
        for key in ("admin_ids", "admin_id"):
            try:
                values = self.config.get(key, []) or []
            except Exception:
                values = []
            if isinstance(values, str):
                values = [values]
            admins.extend(str(v).strip() for v in values if str(v).strip())
        return admins

    async def _group_role(self, event, group_id: str, user_id: str) -> str:
        """查群成员角色（owner/admin/member）。结果缓存 60 秒。"""
        if not group_id or not user_id:
            return ""
        cache_key = (group_id, user_id)
        cached = self._role_cache.get(cache_key)
        if cached and time.time() - cached[1] < 60:
            return cached[0]
        result = await self._call_action(
            event, "get_group_member_info", group_id=group_id, user_id=user_id, no_cache=False
        )
        role = ""
        if isinstance(result, dict):
            role = str(result.get("role") or "")
        if role:
            self._role_cache[cache_key] = (role, time.time())
            if len(self._role_cache) > 512:
                self._role_cache.clear()
        return role

    async def _is_admin(self, event, group_id: str = "", user_id: str = "") -> bool:
        """群主 / 群管理 / AstrBot 全局管理员，任一成立即算。"""
        uid = user_id or self._sender_id(event)
        if not uid:
            return False
        if uid in self._global_admins():
            return True
        try:
            if event.is_admin() is True:
                return True
        except Exception:
            pass
        role = await self._group_role(event, group_id or self._group_id(event), uid)
        return role in ("admin", "owner")

    # ================================================================ 图片处理
    @staticmethod
    def _iter_images(event: AstrMessageEvent) -> List[Image]:
        """取出本条消息的图片，包含被引用消息里的图片。"""
        images: List[Image] = []

        def collect(chain):
            for comp in chain or []:
                if isinstance(comp, Image):
                    images.append(comp)
                elif isinstance(comp, Reply):
                    collect(getattr(comp, "chain", None))

        try:
            collect(event.get_messages())
        except Exception as e:
            logger.debug(f"[表情包黑名单] 读取消息段失败: {e}")
        # 去重：同一条消息里被引用图和本条图可能重复
        seen = set()
        unique = []
        for img in images:
            key = id(img)
            if key in seen:
                continue
            seen.add(key)
            unique.append(img)
        return unique

    async def _image_bytes(self, image: Image) -> Optional[bytes]:
        """拿到图片原始字节。优先走组件自带的下载/解码逻辑。"""
        try:
            path = await asyncio.wait_for(
                image.convert_to_file_path(), timeout=IMAGE_TIMEOUT
            )
        except Exception as e:
            logger.debug(f"[表情包黑名单] 图片转本地失败: {e}")
            return None
        if not path:
            return None
        try:
            return Path(path).read_bytes()
        except Exception as e:
            logger.debug(f"[表情包黑名单] 读取图片失败: {e}")
            return None

    async def _analyze(self, image: Image):
        """一次拿到字节和指纹，返回 (bytes, hashes)。下载只做一次。"""
        data = await self._image_bytes(image)
        if not data:
            return None
        # 用内容摘要做去重键，避免同一张图在一波刷屏里被反复解码。
        # 不能只取长度 + 前 64 字节：同尺寸的 PNG/JPEG 表情包头部完全一样，
        # 长度也可能撞上，会让 A 图的指纹被当成 B 图的（实测已踩过）。
        key = hashlib.blake2b(data, digest_size=16).digest()
        cached = self._hash_cache.get(key)
        if cached is not None:
            return data, cached
        result = await asyncio.to_thread(hash_variants, data)
        if not result:
            return data, None
        if len(self._hash_cache) < 256:
            self._hash_cache[key] = result
        return data, result

    async def _hashes_of(self, image: Image) -> Optional[list]:
        """返回这张图的指纹变体列表 [(pHash, dHash, colorSig), ...]。"""
        analysis = await self._analyze(image)
        if not analysis:
            return None
        return analysis[1]

    # ================================================================ OCR 拦截
    async def _ocr_check(self, event, group_id: str, user_id: str, pending) -> None:
        """逐图 OCR：命中关键词按关键词处罚；文字与某条黑名单高度相似也算命中。"""
        limit = self.ocr.max_images
        for data, hashes, image, _sha in pending[:limit]:
            is_gif, is_sticker = guess_image_kind(image)
            text = await self.ocr.recognize(
                data, is_gif=is_gif, is_sticker=is_sticker
            )
            if not text:
                continue
            hits = self.ocr.keyword_hits(text)
            logger.debug(
                "[表情包黑名单] OCR 结果（群 %s）：%s", group_id, text[:200]
            )
            if not hits and self.ocr.keyword_scope == "transcript":
                # 关键词只出现在「画面内容」描述里、图内没有字：放行并记日志，
                # 出现误伤时能立刻看出是模型把图描述成了关键词。
                stray = self.ocr.match(text)
                if stray:
                    logger.info(
                        "[表情包黑名单] OCR 关键词仅出现在画面描述中，按图内文字放行：%s",
                        "、".join(stray),
                    )
            if not hits or not self.ocr.punish_on_keyword:
                # 没踩关键词：再试文本指纹——和某条黑名单的文字高度相似也算
                fp_text = self.ocr.transcript_of(text)
                if self.text_fingerprint and fp_text and self.store.has_text():
                    titem, ratio = self.store.find_text_match(fp_text, self.text_similarity)
                    if titem:
                        reason = (
                            f"图内文字与黑名单「{titem.get('note') or titem.get('id')}」"
                            f"相似度 {ratio:.2f}"
                        )
                        if self.review_on:
                            self._queue_review(
                                event,
                                group_id,
                                user_id,
                                "ocr_text",
                                reason=reason,
                                evidence=text,
                                item_id=str(titem.get("id") or ""),
                                data=data,
                            )
                            continue
                        await self._punish(event, group_id, user_id, titem, reason=reason, evidence=text)
                        return
                continue
            reason = "图内文字命中关键词：" + "、".join(hits)
            if self.review_on:
                self._queue_review(
                    event,
                    group_id,
                    user_id,
                    "ocr",
                    reason=reason,
                    evidence=text,
                    hits=hits,
                    data=data,
                )
                continue
            await self._punish(event, group_id, user_id, None, reason=reason, evidence=text)
            return

    # ================================================================ 处罚
    def _next_mute(self, group_id: str, user_id: str) -> Tuple[int, int]:
        """算这次该禁言多少秒。开「禁言累加」时按人逐次加重，否则用基础时长。

        返回 (秒数, 该人当前连续次数)；次数 1 表示第一次（基础时长）。
        """
        base = self._cfg_int("mute_duration", 600)
        if not self._cfg_bool("mute_escalate", False) or not group_id or not user_id:
            return base, 0
        self._mutes.step = self._cfg_int("mute_step", 3)
        self._mutes.decay = self._cfg_int("mute_decay", 300)
        self._mutes.cap = self._cfg_int("mute_max", 0)
        duration, count = self._mutes.hit((group_id, user_id), base)
        try:
            self._mutes.gc()
        except Exception:
            pass
        return duration, count

    async def _punish(
        self,
        event,
        group_id: str,
        user_id: str,
        item: Optional[dict] = None,
        *,
        reason: str = "",
        evidence: str = "",
    ) -> None:
        """撤回 + 禁言。任何一步失败都不影响另一步。

        item 为空表示不是哈希命中，而是 OCR 关键词命中，此时没有黑名单条目可计数。
        """
        recalled = False
        if self._cfg_bool("recall_enabled", True):
            mid = self._message_id(event)
            if mid:
                recalled = await self._call_action_ok(
                    event, "delete_msg", message_id=mid
                )

        duration, esc_count = self._next_mute(group_id, user_id)
        banned = False
        if duration > 0 and group_id and user_id:
            banned = await self._call_action_ok(
                event,
                "set_group_ban",
                group_id=group_id,
                user_id=user_id,
                duration=duration,
            )

        if item:
            self.store.bump_hit(item.get("id", ""))
        # 命中计数节流落盘：5 秒内最多写一次文件，避免刷屏时频繁 IO
        now = time.time()
        if now - self._last_flush >= 5.0:
            self._last_flush = now
            try:
                await asyncio.to_thread(self.store.flush)
            except Exception:
                pass

        note = (item.get("note") or item.get("id") or "") if item else reason
        logger.info(
            f"[表情包黑名单] 群 {group_id} 用户 {user_id} 触发拦截「{note}」"
            f"（撤回={recalled} 禁言={banned} {duration}s"
            f"{' 累加第' + str(esc_count) + '级' if esc_count > 1 else ''}）"
        )
        if evidence:
            logger.info(f"[表情包黑名单] 证据：{evidence[:300]}")

        if self._cfg_bool("notify_on_hit", True):
            text = str(self._cfg("notify_text", "这张图在本群被拉黑了，发的人也一起收拾了。"))
            # 支持占位符：{user} 昵称或 QQ 号，{duration} 禁言秒数
            nick = ""
            try:
                nick = str(event.get_sender_name() or "")
            except Exception:
                pass
            text = text.replace("{user}", nick or user_id or "这位").replace(
                "{duration}", str(duration)
            )
            await self._call_action(
                event, "send_group_msg", group_id=group_id, message=text
            )

        try:
            event.stop_event()
        except Exception:
            pass

    # ================================================================ 待审
    @property
    def review_on(self) -> bool:
        """review_mode 打开时，命中先不处罚，等人在面板上审。"""
        flag = str(self._cfg("review_mode", "off")).strip().lower()
        return flag in ("on", "true", "1", "yes", "开")

    def _queue_review(
        self,
        event,
        group_id: str,
        user_id: str,
        kind: str,
        *,
        reason: str = "",
        evidence: str = "",
        hits=None,
        hashes=None,
        item_id: str = "",
        sha: str = "",
        data: Optional[bytes] = None,
    ) -> Optional[dict]:
        """把一次命中塞进待审队列（不撤回、不禁言），返回入队条目。"""
        thumb = None
        if data:
            try:
                thumb = normalize_for_thumb(data, max_side=200)
            except Exception:
                thumb = None
        # OCR 命中的条目本来没指纹，但队列里存了缩略图，拿它算一份就够了
        # （缩略图和原图的 pHash 实测完全一致）。这样在面板上点「确认拉黑」时
        # 能直接把这张图加进黑名单，而不是点了个寂寞。
        if not hashes and thumb:
            try:
                hashes = hash_variants(thumb)
            except Exception:
                hashes = None
        pairs = []
        for quad in hashes or []:
            try:
                row = [int(quad[0]), int(quad[1]), int(quad[2])]
                if len(quad) > 3 and quad[3]:
                    row.append(int(quad[3]))
                if len(quad) > 4 and quad[4]:
                    row.append(int(quad[4]))
                if len(quad) > 5 and quad[5]:
                    row.append(round(float(quad[5]), 4))
                pairs.append(row)
            except Exception:
                continue
        entry = self.review.push(
            group=group_id,
            user=user_id,
            message_id=self._message_id(event),
            kind=kind,
            reason=reason,
            evidence=evidence,
            hits=list(hits or []),
            hashes=pairs,
            item_id=item_id,
            sha=sha,
            thumb=thumb,
        )
        logger.info(
            f"[表情包黑名单] 待审入队 群 {group_id} 用户 {user_id} [{kind}] "
            f"{reason}（队列共 {len(self.review)} 条）"
        )
        return entry

    async def punish_pending(self, item: dict, entry: dict) -> bool:
        """面板点了「确认拉黑」之后，补做当初没做的撤回和禁言。

        这时原事件早就没了，只能用队列里存下来的 group / user / message_id。
        """
        group_id = str((item or {}).get("group") or "")
        user_id = str((item or {}).get("user") or "")
        message_id = str((item or {}).get("message_id") or "")
        acted = False

        if message_id and self._cfg_bool("recall_enabled", True):
            ok = await self._call_action_ok(
                None, "delete_msg", message_id=message_id
            )
            acted = acted or ok

        duration, esc_count = self._next_mute(group_id, user_id)
        if duration > 0 and group_id and user_id:
            ok = await self._call_action_ok(
                None,
                "set_group_ban",
                group_id=group_id,
                user_id=user_id,
                duration=duration,
            )
            acted = acted or ok

        if entry:
            self.store.bump_hit(entry.get("id", ""))
            try:
                await asyncio.to_thread(self.store.flush)
            except Exception:
                pass

        logger.info(
            f"[表情包黑名单] 待审确认执行 群 {group_id} 用户 {user_id} "
            f"撤回={bool(message_id)} 禁言={duration}s"
            f"{' 累加第' + str(esc_count) + '级' if esc_count > 1 else ''} 生效={acted}"
        )
        return acted

    # ================================================================ 监听入口
    @filter.event_message_type(filter.EventMessageType.ALL)
    @filter.platform_adapter_type(filter.PlatformAdapterType.AIOCQHTTP)
    async def _on_message(self, event: AstrMessageEvent):
        if not self._cfg_bool("enabled", True):
            return

        # 兼容「不带 / 前缀」的写法。
        # 群里大多数人不会加 /，直接发「表情包黑名单 add」。这时唤醒阶段不会设置
        # is_at_or_wake_command，CommandFilter 直接判 False（见 command.py 的
        # filter：if not event.is_at_or_wake_command: return False），消息被当普通
        # 聊天丢给 LLM，用户看到的就是「发指令没反应」。这里自己认一次。
        if not getattr(event, "is_at_or_wake_command", False) and self._is_command_name(
            event
        ):
            event.is_at_or_wake_command = True
            raw = str(getattr(event, "message_str", "") or "").strip()
            head = raw
            changed = True
            while changed and head:
                changed = False
                for noise in self._LEADING_NOISE:
                    if head.startswith(noise):
                        head = head[len(noise) :].strip()
                        changed = True
                        break
            first = head.split()[0].lower() if head else ""
            if first in ("群管", "groupadmin"):
                yield event.plain_result(await self._group_admin_dispatch(event))
            else:
                async for result in self._command_stream(event):
                    yield result
            try:
                event.stop_event()
            except Exception:
                pass
            return

        group_id = self._group_id(event)
        if not group_id:
            return
        whitelist = self._cfg("whitelist_groups", []) or []
        if whitelist:
            allowed = {str(g).strip() for g in whitelist if str(g).strip()}
            if group_id not in allowed:
                return

        # 既没有黑名单条目、OCR 也没开（或开着但没活干），这条消息无论谁发
        # 都不可能命中。先判掉，省下后面的角色查询和整轮图片下载。
        ocr = getattr(self, "ocr", None)
        ocr_ready = bool(ocr is not None and ocr.active)
        if len(self.store) == 0 and not ocr_ready:
            return

        user_id = self._sender_id(event)
        if user_id and user_id == self._message_id(event):
            return  # 防御性：极端情况下 sender 与 msg id 相同，说明解析异常
        if self._cfg_bool("exempt_admin", True) and await self._is_admin(event, group_id, user_id):
            return
        self_id = ""
        try:
            self_id = str(event.get_self_id() or "")
        except Exception:
            pass
        if user_id and self_id and user_id == self_id:
            return

        images = self._iter_images(event)
        if not images:
            return

        # 认图和认字共用一次下载：先逐图取字节 + 指纹，命中哈希就当场结案，
        # 没命中的图攒起来再交给 OCR，避免同一张图下载两遍。
        pending = []
        for image in images[:MAX_IMAGES_PER_MESSAGE]:
            analysis = await self._analyze(image)
            if not analysis:
                continue
            data, hashes = analysis
            # 内容摘要：灰区待审去重用（同一张图反复刷屏只排一次队）
            sha = hashlib.blake2b(data, digest_size=16).hexdigest()
            if hashes and len(self.store):
                item, kind = self.store.match_detail(
                    hashes,
                    group_id,
                    self.ph_threshold,
                    self.dh_threshold,
                    self.color_threshold,
                    variant_ph_relax=self.variant_ph_relax,
                    variant_dh_relax=self.variant_dh_relax,
                    region_enabled=self.region_hash_enabled,
                    region_ph_relax=self.region_ph_relax,
                    region_color_mult=self.region_color_mult,
                    color_gate_enabled=self.color_gate_enabled,
                )
                # 常规指纹没中：整帧反色再比一轮，兜「负片滤镜」变体。
                # 反色后的颜色与目标条目天然一致，颜色闸门照常工作。
                neg_variant = False
                if item is None and self.neg_filter_enabled:
                    neg_hashes = await asyncio.to_thread(invert_variants, data)
                    if neg_hashes:
                        item, kind = self.store.match_detail(
                            neg_hashes,
                            group_id,
                            self.ph_threshold,
                            self.dh_threshold,
                            self.color_threshold,
                            variant_ph_relax=self.variant_ph_relax,
                            variant_dh_relax=self.variant_dh_relax,
                            region_enabled=self.region_hash_enabled,
                            region_ph_relax=self.region_ph_relax,
                            region_color_mult=self.region_color_mult,
                            color_gate_enabled=self.color_gate_enabled,
                        )
                        neg_variant = item is not None
                if item:
                    kind_text = {
                        "exact": "命中黑名单",
                        "variant": "命中黑名单（变体档）",
                        "region": "命中黑名单（区域哈希：疑似原图加了字幕/贴条）",
                        "mirror": "命中黑名单（镜像：同一张图被左右翻转转发）",
                    }[kind]
                    if neg_variant:
                        kind_text = "命中黑名单（负片滤镜变体）"
                    # 老条目（加缩略图功能之前入库的）thumb 是空串，磁盘上也没原图，
                    # 只能等这张图再次出现时顺手补一张。补不上就算了，不影响拦截。
                    if not item.get("thumb"):
                        try:
                            thumb = normalize_for_thumb(data, max_side=200)
                            if thumb:
                                self.store.set_thumb(item["id"], thumb)
                        except Exception:
                            pass
                    if self.review_on:
                        # 待审模式：不动手，记下来等人在面板上判
                        self._queue_review(
                            event,
                            group_id,
                            user_id,
                            "hash",
                            reason=kind_text + "「" + str(item.get("note") or item.get("id")) + "」",
                            hashes=hashes,
                            item_id=str(item.get("id") or ""),
                            sha=sha,
                            data=data,
                        )
                        return
                    await self._punish(event, group_id, user_id, item)
                    return
            pending.append((data, hashes, image, sha))

        # 认图没命中：先试 CLIP 语义（可选层），再灰区自学习，最后 OCR 认字。
        if pending and self.clip.active and len(self.store):
            remaining = []
            for data, hashes, image, sha in pending:
                vec = await asyncio.to_thread(self.clip.embed, data)
                if not vec:
                    remaining.append((data, hashes, image, sha))
                    continue
                citem, csim = self.store.find_clip_match(vec, self.clip.threshold)
                if not citem:
                    remaining.append((data, hashes, image, sha))
                    continue
                reason = (
                    f"语义命中「{citem.get('note') or citem.get('id')}」"
                    f"（CLIP 相似度 {csim:.3f}）"
                )
                if self.review_on:
                    self._queue_review(
                        event,
                        group_id,
                        user_id,
                        "clip",
                        reason=reason,
                        hashes=hashes,
                        item_id=str(citem.get("id") or ""),
                        sha=sha,
                        data=data,
                    )
                    continue
                await self._punish(event, group_id, user_id, citem)
                return
            pending = remaining

        # 灰区自学习：没到拉黑阈值、但离某条黑名单很近的图，发去待审；
        # 管理员确认是同一张的变体后并进原条目，下次直接命中。
        if pending and self.gray_collect and len(self.store):
            for data, hashes, image, sha in pending:
                if not hashes or self.review.has_sha(sha):
                    continue
                gitem, ginfo = self.store.find_gray_zone(
                    hashes,
                    group_id,
                    self.ph_threshold,
                    self.dh_threshold,
                    self.color_threshold,
                    relax_ph=self.gray_ph,
                    relax_dh=self.gray_dh,
                    color_mult=self.gray_color_mult,
                    color_gate_enabled=self.color_gate_enabled,
                )
                if not gitem or not ginfo:
                    continue
                detail = f"pHash距{ginfo['ph']}/dHash距{ginfo['dh']}"
                if ginfo.get("color") is not None:
                    detail += f"/颜色差{ginfo['color']:.3f}"
                self._queue_review(
                    event,
                    group_id,
                    user_id,
                    "variant_gray",
                    reason=(
                        f"疑似变体：离「{gitem.get('note') or gitem.get('id')}」很近"
                        f"（{detail}），确认后并入原条目"
                    ),
                    hashes=hashes,
                    item_id=str(gitem.get("id") or ""),
                    sha=sha,
                    data=data,
                )

        # 认图没命中，再让 LLM 认字：广告、引流、违规话术这类图每张都不一样，
        # 哈希认不出，但字是同一套，靠关键词拦。
        if not pending or not ocr_ready:
            return
        await self._ocr_check(event, group_id, user_id, pending)

    # ================================================================ 命令
    # 命令别名，两处共用：装饰器和「没有 / 前缀」时的兜底识别
    COMMAND_NAMES = ("表情包黑名单", "emojiban", "表情黑名单", "群管", "groupadmin")
    # 聊天里可能顺手带上的前缀符号
    _LEADING_NOISE = ("/", "／", "!", "！", "。", "，", ".", "#")

    def _is_command_name(self, event: AstrMessageEvent) -> bool:
        """这条消息是不是本插件的指令（加不加前缀都算）。"""
        raw = str(getattr(event, "message_str", "") or "").strip()
        changed = True
        while changed and raw:
            changed = False
            for noise in self._LEADING_NOISE:
                if raw.startswith(noise):
                    raw = raw[len(noise) :].strip()
                    changed = True
                    break
        if not raw:
            return False
        head = raw.split()[0].lower()
        return head in {name.lower() for name in self.COMMAND_NAMES}

    def _is_bare_command(self, event: AstrMessageEvent) -> bool:
        """判断这条消息是不是「没加 / 的本插件指令」。"""
        raw = str(getattr(event, "message_str", "") or "").strip()
        # 前缀符号可能连着好几个（「/ 表情包黑名单」、「！表情包黑名单」）
        changed = True
        while changed and raw:
            changed = False
            for noise in self._LEADING_NOISE:
                if raw.startswith(noise):
                    raw = raw[len(noise) :].strip()
                    changed = True
                    break
        if not raw:
            return False
        head = raw.split()[0].lower()
        return head in {name.lower() for name in self.COMMAND_NAMES}

    @filter.command("表情包黑名单", alias={"emojiban", "表情黑名单"})
    async def emoji_ban_command(self, event: AstrMessageEvent):
        async for result in self._command_stream(event):
            yield result

    # ================================================================ 群管指令
    @filter.command("群管", alias={"groupadmin"})
    async def group_admin_command(self, event: AstrMessageEvent):
        yield event.plain_result(await self._group_admin_dispatch(event))

    async def _group_admin_dispatch(self, event: AstrMessageEvent) -> str:
        raw = str(getattr(event, "message_str", "") or "").strip()
        for noise in self._LEADING_NOISE:
            if raw.startswith(noise):
                raw = raw[len(noise) :].strip()
        tokens = raw.split()
        if tokens and tokens[0].lower() in ("群管", "groupadmin"):
            tokens = tokens[1:]
        if not tokens:
            return self.admin.help_text()
        return await self.admin.handle(event, tokens[0], tokens[1:])

    async def _command_stream(self, event: AstrMessageEvent):
        """表情包黑名单管理

        子指令：
          /表情包黑名单              查看帮助
          /表情包黑名单 add [备注]   拉黑（回复图片或本条带图）
          /表情包黑名单 add 本群 [备注]  只在本群拉黑
          /表情包黑名单 add -v [备注]   拉黑并开「变体档」（吃同图换色变体）
          /表情包黑名单 变体 <id> [on/off]  开关某条的变体档
          /表情包黑名单 del <id>     移除
          /表情包黑名单 list         查看本群生效条目
          /表情包黑名单 clear        清空全群条目
        """
        raw = str(getattr(event, "message_str", "") or "").strip()
        for prefix in ("/", "!", "！", "。"):
            if raw.startswith(prefix):
                raw = raw[1:]
        tokens = raw.split()
        if tokens and tokens[0].lower() in ("表情包黑名单", "emojiban", "表情黑名单"):
            tokens = tokens[1:]
        sub = tokens[0].lower() if tokens else "help"
        args = tokens[1:]

        group_id = self._group_id(event)
        user_id = self._sender_id(event)
        is_admin = await self._is_admin(event, group_id, user_id)

        if sub in ("help", "帮助", "h", ""):
            yield event.plain_result(self._help_text())
            return

        if sub in ("add", "添加", "拉黑"):
            # 注意：私聊时 group_id 为空串，"本群" 这个意图不能靠 scope_group 是否
            # 为真来判断（空串是假值），必须单独记一个标志位。
            scope_group = ""
            want_local = False
            while args and args[0] in ("本群", "-g", "--group", "group"):
                want_local = True
                scope_group = group_id
                args = args[1:]
            # -v / 变体：给这条新条目直接开变体档
            want_variant = False
            while args and args[0] in ("-v", "--variant", "变体"):
                want_variant = True
                args = args[1:]
            if not is_admin:
                yield event.plain_result("只有管理员能往黑名单里加图。")
                return
            if want_local and not group_id:
                yield event.plain_result("「本群」只能在群里用，私聊请直接 add。")
                return
            images = self._iter_images(event)
            if not images:
                yield event.plain_result("请回复一张图，或者带着图一起发这条命令。")
                return
            analysis = await self._analyze(images[0])
            hashes = analysis[1] if analysis else None
            if not hashes:
                yield event.plain_result("这张图读不出来（下载或解码失败），换一张试试。")
                return
            note = " ".join(args).strip()
            # OCR 开着就把图里的文字记下来：同模板换字的图靠文本指纹认
            ocr_text = ""
            if self.ocr.enabled and self.text_fingerprint:
                try:
                    is_gif, is_sticker = guess_image_kind(images[0])
                    ocr_text = (
                        await self.ocr.recognize(
                            analysis[0], is_gif=is_gif, is_sticker=is_sticker
                        )
                        or ""
                    )
                    # 只把「图内文字」段存进条目：画面描述混进文本指纹
                    # 会把画面相似但文字不同的图都当成同一条。
                    ocr_text = self.ocr.transcript_of(ocr_text)
                except Exception:
                    ocr_text = ""
            # CLIP 活着就把语义向量也存上：老条目入库时没向量，
            # 这里补齐新条目，语义比对才有底子
            clip_vec = None
            if self.clip.active:
                try:
                    clip_vec = await asyncio.to_thread(self.clip.embed, analysis[0])
                except Exception:
                    clip_vec = None
            # 镜像指纹：镜像转发是常见规避，顺手把镜像版也存上
            mirror = None
            try:
                mirror = await asyncio.to_thread(flip_group, analysis[0])
            except Exception:
                mirror = None
            item = self.store.add(
                hashes,
                note=note,
                group=scope_group,
                ph_threshold=self.ph_threshold,
                dh_threshold=self.dh_threshold,
                color_threshold=self.color_threshold,
                variant=want_variant,
                text=ocr_text,
                clip=clip_vec,
                mirror=mirror,
            )
            # 顺手存一张缩略图，后台面板列表里能直接看到是什么图
            try:
                thumb = normalize_for_thumb(analysis[0], max_side=200)
                if thumb:
                    self.store.set_thumb(item["id"], thumb)
            except Exception:
                pass
            where = f"仅群 {scope_group}" if scope_group else "所有群"
            warn = ""
            try:
                score = await asyncio.to_thread(frame_info_score, analysis[0])
                if is_degenerate(score):
                    warn = (
                        "\n⚠️ 这张图信息量很低（接近纯色/低对比），哈希指纹"
                        "容易和别的图撞上，注意观察几天有没有误判。"
                    )
            except Exception:
                pass
            yield event.plain_result(
                f"已拉黑：{item['id']}（{where}）\n"
                f"备注：{item.get('note') or '无'}\n"
                f"变体档：{'开（放宽阈值，跳过颜色闸门）' if item.get('variant') else '关'}\n"
                f"阈值：pHash≤{self.ph_threshold} / dHash≤{self.dh_threshold}\n"
                f"之后谁发这张图，撤回并禁言 {self._cfg_int('mute_duration', 600)} 秒。"
                f"{warn}"
            )
            return

        if sub in ("变体", "variant"):
            if not is_admin:
                yield event.plain_result("只有管理员能改变体档。")
                return
            if not args:
                yield event.plain_result(
                    "用法：/表情包黑名单 变体 <id> [on/off]（不填 on/off 就是切换）"
                )
                return
            item_id = args[0]
            item = self.store.get(item_id)
            if not item:
                yield event.plain_result(f"没找到 {item_id}，用 list 看一下 id。")
                return
            if len(args) > 1:
                new_state = args[1].lower() in (
                    "on", "1", "true", "yes", "开", "开档"
                )
            else:
                new_state = not item.get("variant")
            self.store.set_variant(item_id, new_state)
            effect = (
                f"放宽 pHash+{self.variant_ph_relax} / dHash+{self.variant_dh_relax}，"
                "跳过颜色闸门（吃同图换色变体）"
                if new_state
                else "回到常规阈值判定"
            )
            yield event.plain_result(
                f"{item_id} 变体档已{'开启' if new_state else '关闭'}：{effect}。"
            )
            return

        if sub in ("del", "delete", "remove", "删除", "移除"):
            if not is_admin:
                yield event.plain_result("只有管理员能删黑名单。")
                return
            if not args:
                yield event.plain_result("用法：/表情包黑名单 del <id>")
                return
            item_id = args[0]
            if self.store.remove(item_id):
                yield event.plain_result(f"已移除 {item_id}。")
            else:
                yield event.plain_result(f"没找到 {item_id}，用 list 看一下 id。")
            return

        if sub in ("list", "列表", "查看"):
            items = self.store.list_for_group(group_id)
            if not items:
                yield event.plain_result("本群还没有拉黑任何表情包。")
                return
            lines = [f"本群生效的黑名单（共 {len(items)} 条）："]
            for item in items[:30]:
                scope = "本群专属" if item.get("group") else "全群"
                tag = " [变体档]" if item.get("variant") else ""
                lines.append(
                    f"{item['id']}  命中{item.get('hits') or 0}次  {scope}{tag}  "
                    f"{item.get('note') or '无备注'}"
                )
            if len(items) > 30:
                lines.append(f"...还有 {len(items) - 30} 条未显示")
            yield event.plain_result("\n".join(lines))
            return

        if sub in ("clear", "清空"):
            if not is_admin:
                yield event.plain_result("只有管理员能清空黑名单。")
                return
            if args and args[0] in ("all", "全部", "-a"):
                removed = self.store.clear(None)
                yield event.plain_result(f"已清空全部 {removed} 条黑名单（含全局）。")
            elif not group_id:
                yield event.plain_result(
                    "私聊里只能「clear all」清空全部，或在群里 clear 清本群专属。"
                )
            else:
                removed = self.store.clear(group_id)
                yield event.plain_result(
                    f"已清空本群的 {removed} 条专属黑名单（全局条目不受影响）。"
                )
            return

        if sub in ("debug", "调试"):
            if not is_admin:
                yield event.plain_result("仅管理员可用。")
                return
            images = self._iter_images(event)
            if not images:
                yield event.plain_result("没有图片。")
                return
            hashes = await self._hashes_of(images[0])
            if not hashes:
                yield event.plain_result("读不出这张图。")
                return
            ph, dh, cs, rph, rcs = hashes[0][:5]
            lines = [
                f"pHash={ph} dHash={dh} 变体{len(hashes)}个 "
                f"区域pHash={rph} 顶部颜色={rcs}",
                f"阈值 ph<={self.ph_threshold} dh<={self.dh_threshold} "
                f"颜色<={self.color_threshold}"
                f"（变体档放宽 +{self.variant_ph_relax}/+{self.variant_dh_relax}）",
            ]
            for item in self.store.items:
                best = min(
                    (
                        hamming(ph, p[0]),
                        hamming(dh, p[1]),
                        color_distance(cs, p[2]),
                        hamming(rph, p[3]) if (rph and p[3]) else -1,
                        color_distance(rcs, p[4]) if (rcs and p[4]) else -1,
                    )
                    for p in self.store._pairs_of(item)
                )
                tag = " [变体档]" if item.get("variant") else ""
                lines.append(
                    f"{item['id']}  ph={best[0]:<3} dh={best[1]:<3} "
                    f"颜色={best[2]:.3f} region={best[3]} "
                    f"顶部色={best[4] if best[4] >= 0 else '-'}{tag}"
                )
            yield event.plain_result("\n".join(lines))
            return

        if sub in ("ocr", "识图", "认字", "识别", "occ", "orc"):
            if not is_admin:
                yield event.plain_result("仅管理员可用。")
                return
            if not self.ocr.enabled:
                yield event.plain_result("OCR 没开。去后台配置里把「启用 LLM 识图」打开。")
                return
            images = self._iter_images(event)
            if not images:
                yield event.plain_result("请回复一张图，或者带着图一起发这条命令。")
                return
            data = await self._image_bytes(images[0])
            if not data:
                yield event.plain_result("读不出这张图。")
                return
            is_gif, is_sticker = guess_image_kind(images[0])
            text = await self.ocr.recognize(data, is_gif=is_gif, is_sticker=is_sticker)
            if not text:
                yield event.plain_result(
                    "没识别出东西。看日志里的 OCR 调用失败原因，多半是 provider 没配或超时。"
                )
                return
            hits = self.ocr.match(text)
            if hits:
                tail = "命中关键词：" + "、".join(hits)
            elif self.ocr.keywords:
                tail = "没命中任何关键词。"
            else:
                tail = "当前没有配置关键词，只做识别不拦截。"
            yield event.plain_result(f"识别结果：\n{text[:1200]}\n\n{tail}")
            return

        yield event.plain_result(self._help_text())

    def _help_text(self) -> str:
        return (
            "表情包黑名单 —— 认图不认字\n"
            "\n"
            "用法：\n"
            "回复一张图发 /表情包黑名单 add [备注]\n"
            "  把它加入黑名单，之后谁发这张图都会被撤回并禁言\n"
            "/表情包黑名单 add 本群 [备注]   只在当前群生效\n"
            "/表情包黑名单 add -v [备注]     拉黑并开变体档（吃同图换色变体）\n"
            "/表情包黑名单 变体 <id> [on/off] 开关某条的变体档\n"
            "/表情包黑名单 del <id>          移除某条\n"
            "/表情包黑名单 list              查看本群生效的条目\n"
            "/表情包黑名单 clear             清空本群专属条目\n"
            "/表情包黑名单 debug             看看当前图和黑名单的相似度\n"
            "/表情包黑名单 ocr               识别这张图里的文字（管理员）\n"
            "\n"
            f"当前阈值：pHash≤{self.ph_threshold}，dHash≤{self.dh_threshold}"
            "（越小越严格）\n"
            f"处罚：撤回{'开' if self._cfg_bool('recall_enabled', True) else '关'}，"
            f"禁言 {self._cfg_int('mute_duration', 600)} 秒\n"
            "注：QQ 商城表情（mface）本插件看不到，只对图片表情包有效。"
        )

    async def terminate(self):
        try:
            self.store.flush()
        except Exception:
            pass