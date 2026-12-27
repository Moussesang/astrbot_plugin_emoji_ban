# -*- coding: utf-8 -*-
"""群管操作 —— 禁言、踢人、改名、上管理、撤回、清屏、公告、精华、群文件。

全部基于 OneBot (aiocqhttp) 的 call_action 直连，不依赖任何外部插件，
和 OCR 一样由本插件自带。

权限判断按 QQ 平台的真实规则来，不按「我以为」来：

- 机器人必须是管理员或群主，否则禁言/踢人/改名/设头衔一律失败；
- 不能对群主下手；
- 机器人是普通管理员时，也不能对其他管理员下手；
- 任免管理员只有群主能做 —— QQ 平台限制，普通管理员调用必败。

这些前置校验不是多余的：不校验的话，call_action 返回 false 却不知道原因，
用户看到的就是「指令发出去了但什么都没发生」，只能反复重试。

OneBot 的 delete_msg 只能撤回约两分钟内的消息，更早的会静默失败，
所以批量撤回只对新鲜消息有效，这一点在返回文案里要说清楚。
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import List, Optional, Sequence, Tuple

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent

try:
    from astrbot.api.message_components import At, Image, Plain, Reply
except Exception:  # pragma: no cover - 极旧版本兜底
    from astrbot.core.message.components import At, Image, Plain, Reply  # type: ignore

ONEBOT_TIMEOUT = 20.0

# 「10」「30秒」「5分」「2小时」「1天」
_DURATION_RE = re.compile(r"^(\d+)\s*(秒|分|分钟|时|小时|天|s|m|h|d)?$", re.I)
_DURATION_SCALE = {
    "": 1, "秒": 1, "s": 1,
    "分": 60, "分钟": 60, "m": 60,
    "时": 3600, "小时": 3600, "h": 3600,
    "天": 86400, "d": 86400,
}

MAX_BAN_SECONDS = 30 * 86400  # QQ 单次禁言上限 30 天


def parse_duration(text: str, default: int) -> int:
    """把「10m」「600」「两小时」这类写法换成秒数。认不出来就用默认值。"""
    if not text:
        return default
    m = _DURATION_RE.match(str(text).strip())
    if not m:
        return default
    value = int(m.group(1))
    unit = (m.group(2) or "").lower()
    seconds = value * _DURATION_SCALE.get(unit, 1)
    if seconds <= 0:
        return default
    return min(seconds, MAX_BAN_SECONDS)


def human_duration(seconds: int) -> str:
    if seconds <= 0:
        return "0 秒"
    if seconds % 86400 == 0:
        return f"{seconds // 86400} 天"
    if seconds % 3600 == 0:
        return f"{seconds // 3600} 小时"
    if seconds % 60 == 0:
        return f"{seconds // 60} 分钟"
    return f"{seconds} 秒"


class GroupAdmin:
    """群管动作集合。持有插件引用，复用它的 _call_action / 角色查询。"""

    def __init__(self, plugin):
        self.plugin = plugin

    # ------------------------------------------------------------ 基础工具
    def _cfg(self, key, default=None):
        return self.plugin._cfg(key, default)

    def _cfg_bool(self, key, default: bool) -> bool:
        return self.plugin._cfg_bool(key, default)

    def _cfg_int(self, key, default: int) -> int:
        return self.plugin._cfg_int(key, default)

    async def _call(self, event, action: str, **params):
        return await self.plugin._call_action(event, action, **params)

    async def _call_ok(self, event, action: str, **params) -> bool:
        """OneBot 动作是否真的成功。成功时 data 常为 None，不能拿返回值判成败。"""
        return await self.plugin._call_action_ok(event, action, **params)

    async def _role(self, event, group_id: str, user_id: str) -> str:
        return await self.plugin._group_role(event, group_id, user_id)

    async def _bot_uid(self, event) -> str:
        """机器人自己的 QQ 号。优先用已缓存的，取不到就问协议端。"""
        cached = getattr(self.plugin, "_bot_uid", "")
        if cached:
            return cached
        info = await self._call(event, "get_login_info")
        uid = ""
        if isinstance(info, dict):
            uid = str(info.get("user_id") or "")
        if uid:
            self.plugin._bot_uid = uid
        return uid

    # ------------------------------------------------------------ 目标解析
    @staticmethod
    def _chain(event) -> list:
        return list(getattr(event.message_obj, "message", None) or [])

    @classmethod
    def _at_targets(cls, event) -> List[str]:
        """取消息里 @ 的人。@全体 不算。"""
        ids: List[str] = []
        for comp in cls._chain(event):
            if isinstance(comp, At):
                qq = str(getattr(comp, "qq", "") or "")
                if qq and qq != "all" and qq not in ids:
                    ids.append(qq)
        return ids

    @classmethod
    def _reply_target(cls, event) -> str:
        for comp in cls._chain(event):
            if isinstance(comp, Reply):
                sid = str(getattr(comp, "sender_id", "") or "")
                if sid and sid not in ("0", "None"):
                    return sid
        return ""

    @classmethod
    def _reply_message_id(cls, event) -> str:
        for comp in cls._chain(event):
            if isinstance(comp, Reply):
                mid = str(getattr(comp, "id", "") or "")
                if mid:
                    return mid
        return ""

    @classmethod
    def _resolve_targets(cls, event, args: Sequence[str]) -> Tuple[List[str], List[str]]:
        """找出这条指令要作用在谁身上。

        优先级：@ 到的人 > 引用消息的发送者 > 参数里的纯数字 QQ 号。
        顺带把已经用掉的参数剔掉，剩下的当附加参数（时长、名字等）。
        """
        targets = cls._at_targets(event)
        if targets:
            # @ 已经把目标说清楚了，参数里剩下的全是附加参数（时长、新名片等）
            return targets, [a for a in args if not a.startswith("@")]

        reply_uid = cls._reply_target(event)
        if reply_uid:
            # 引用消息已经指明目标，参数原样保留
            return [reply_uid], list(args)

        # 最后才认裸 QQ 号：至少 5 位，免得把「禁言 10」里的时长当成 QQ 号
        numeric = [a for a in args if a.isdigit() and len(a) >= 5]
        if numeric:
            return numeric, [a for a in args if a not in numeric]
        return [], list(args)

    # ------------------------------------------------------------ 权限校验
    async def _bot_can(self, event, group_id: str) -> Tuple[bool, str, str]:
        """返回 (能不能管, 机器人角色, 拒绝原因)。"""
        if not self._cfg_bool("group_admin_require_bot_admin", True):
            return True, "", ""
        bot_uid = await self._bot_uid(event)
        role = await self._role(event, group_id, bot_uid) if bot_uid else ""
        if not role:
            # 查不到不代表没权限，放行交给协议端判断，避免该管的时候不管
            return True, "", ""
        if role in ("admin", "owner"):
            return True, role, ""
        return False, role, "我在这个群不是管理员，管不了人，先给我个管理。"

    async def _check_target(self, event, group_id: str, target: str) -> Tuple[bool, str]:
        """检查目标能不能动。群主不能动，同级管理员不能动。"""
        if not target or target == "0":
            return False, "没找到要操作的人，@ 一下或者引用他的消息。"
        ok, bot_role, why = await self._bot_can(event, group_id)
        if not ok:
            return False, why
        bot_uid = await self._bot_uid(event)
        if target == bot_uid:
            return False, "那是我自己。"
        target_role = await self._role(event, group_id, target)
        if target_role == "owner":
            return False, "那是群主，动不了。"
        if target_role == "admin" and bot_role != "owner":
            return False, "对方是管理员，我不是群主，动不了同级。"
        return True, ""

    async def _check_owner_op(self, event, group_id: str) -> Tuple[bool, str]:
        """任免管理员这类只有群主能做的操作。"""
        bot_uid = await self._bot_uid(event)
        role = await self._role(event, group_id, bot_uid) if bot_uid else ""
        if role and role != "owner":
            return False, "任免管理员只有群主能做，我不是群主。"
        return True, ""

    async def _operator_ok(self, event, group_id: str) -> Tuple[bool, str]:
        """发起指令的人够不够格。机器人有权限不代表谁都能使唤它。"""
        sender = self.plugin._sender_id(event)
        if await self.plugin._is_admin(event, group_id, sender):
            return True, ""
        return False, "这条指令只有管理员能用。"

    # ------------------------------------------------------------ 撤回队友
    async def _delete(self, event, message_id: str) -> bool:
        mid = str(message_id or "")
        if not mid:
            return False
        return await self._call_ok(event, "delete_msg", message_id=mid)

    async def _recall_recent(self, event, group_id: str, user_id: str, count: int) -> int:
        """撤回某人最近若干条消息。

        get_group_msg_history 一次最多拉 100 条，从新往旧筛出这个人的再删。
        每删一条停 0.3 秒，避免协议端限流。
        """
        if count <= 0:
            return 0
        result = await self._call(
            event, "get_group_msg_history", group_id=group_id, count=100
        )
        msgs = []
        if isinstance(result, dict):
            msgs = result.get("messages") or []
        recalled = 0
        for msg in reversed(msgs):
            if recalled >= count:
                break
            sender = (msg.get("sender") or {}) if isinstance(msg, dict) else {}
            if str(sender.get("user_id", "")) != str(user_id):
                continue
            mid = msg.get("message_id")
            if not mid:
                continue
            if await self._delete(event, mid):
                recalled += 1
            await asyncio.sleep(0.3)
        return recalled

    # ------------------------------------------------------------ 指令分发
    async def handle(self, event, sub: str, args: List[str]) -> str:
        group_id = self.plugin._group_id(event)
        sub = (sub or "").lower()

        if not self._cfg_bool("group_admin_enabled", True):
            return "群管功能被我关了（group_admin_enabled=false）。"

        handler = self._OPS.get(sub)
        if handler is None:
            return self.help_text()

        if not group_id and sub not in ("help", "帮助"):
            return "群管指令要在群里用。"

        ok, why = await self._operator_ok(event, group_id)
        if not ok:
            return why

        try:
            return await handler(self, event, group_id, args)
        except asyncio.TimeoutError:
            return "协议端超时了，这次没做成。"
        except Exception as e:  # 单个动作炸了不该把整个指令拖死
            logger.warning(f"[表情包黑名单] 群管操作 {sub} 失败: {e}")
            return f"操作失败：{e}"

    # ------------------------------------------------------------ 各动作
    async def _op_ban(self, event, group_id: str, args: List[str]) -> str:
        targets, rest = self._resolve_targets(event, args)
        if not targets:
            return "要禁言谁？@ 他一下，或者引用他的消息。"
        duration = parse_duration(rest[0] if rest else "", self._cfg_int("group_admin_ban_duration", 600))
        done, skipped = [], []
        for uid in targets:
            ok, why = await self._check_target(event, group_id, uid)
            if not ok:
                skipped.append(f"{uid}：{why}")
                continue
            ok = await self._call_ok(
                event, "set_group_ban", group_id=group_id, user_id=uid, duration=duration
            )
            if not ok:
                skipped.append(f"{uid}：协议端拒绝了")
            else:
                done.append(uid)
        parts = []
        if done:
            parts.append(f"禁言 {len(done)} 人，{human_duration(duration)}。")
        if skipped:
            parts.append("没动：" + "；".join(skipped))
        return "\n".join(parts) or "没做成。"

    async def _op_unban(self, event, group_id: str, args: List[str]) -> str:
        targets, _ = self._resolve_targets(event, args)
        if not targets:
            return "要解禁谁？@ 他一下。"
        done, skipped = [], []
        for uid in targets:
            ok, _, why = await self._bot_can(event, group_id)
            if not ok:
                skipped.append(why)
                break
            ok = await self._call_ok(
                event, "set_group_ban", group_id=group_id, user_id=uid, duration=0
            )
            if not ok:
                skipped.append(f"{uid}：协议端拒绝了")
            else:
                done.append(uid)
        parts = []
        if done:
            parts.append(f"解禁 {len(done)} 人。")
        if skipped:
            parts.append("没动：" + "；".join(skipped))
        return "\n".join(parts) or "没做成。"

    async def _op_kick(self, event, group_id: str, args: List[str]) -> str:
        targets, _ = self._resolve_targets(event, args)
        if not targets:
            return "要踢谁？@ 他一下。"
        # 踢人前要不要顺手把他最近的话清了
        recall_count = self._cfg_int("group_admin_kick_recall", 0)
        done, skipped = [], []
        for uid in targets:
            ok, why = await self._check_target(event, group_id, uid)
            if not ok:
                skipped.append(f"{uid}：{why}")
                continue
            recalled = 0
            if recall_count > 0:
                recalled = await self._recall_recent(event, group_id, uid, recall_count)
            ok = await self._call_ok(
                event, "set_group_kick", group_id=group_id, user_id=uid, reject_add_request=False
            )
            if not ok:
                skipped.append(f"{uid}：协议端拒绝了")
            else:
                done.append((uid, recalled))
        parts = []
        if done:
            text = f"踢了 {len(done)} 人。"
            total = sum(r for _, r in done)
            if total:
                text += f"顺手清了 {total} 条旧消息。"
            parts.append(text)
        if skipped:
            parts.append("没动：" + "；".join(skipped))
        return "\n".join(parts) or "没做成。"

    async def _op_whole_ban(self, event, group_id: str, args: List[str]) -> str:
        ok, _, why = await self._bot_can(event, group_id)
        if not ok:
            return why
        want = True
        if args:
            want = args[0].lower() not in ("关", "off", "0", "false", "取消", "解除")
        ok = await self._call_ok(
            event, "set_group_whole_ban", group_id=group_id, enable=want
        )
        if not ok:
            return "协议端拒绝了。"
        return "全体禁言已开。" if want else "全体禁言已解除。"

    async def _op_card(self, event, group_id: str, args: List[str]) -> str:
        targets, rest = self._resolve_targets(event, args)
        if not targets:
            return "给谁改名？@ 他，后面跟新名字。"
        card = " ".join(rest).strip()
        if not card:
            return "新名字呢？用法：群管 改名 @某人 新名片"
        ok, why = await self._check_target(event, group_id, targets[0])
        if not ok:
            return why
        ok = await self._call_ok(
            event, "set_group_card", group_id=group_id, user_id=targets[0], card=card
        )
        if not ok:
            return "协议端拒绝了，可能名字不合法或者我没权限。"
        return f"名片改成「{card}」了。"

    async def _op_title(self, event, group_id: str, args: List[str]) -> str:
        targets, rest = self._resolve_targets(event, args)
        if not targets:
            return "给谁设头衔？@ 他，后面跟头衔。"
        title = " ".join(rest).strip()
        if not title:
            return "头衔呢？用法：群管 头衔 @某人 头衔内容"
        ok, why = await self._check_target(event, group_id, targets[0])
        if not ok:
            return why
        ok = await self._call_ok(
            event,
            "set_group_special_title",
            group_id=group_id,
            user_id=targets[0],
            special_title=title,
            duration=-1,
        )
        if not ok:
            return "协议端拒绝了。设头衔一般要群主权限。"
        return f"头衔设成「{title}」了。"

    async def _op_set_admin(self, event, group_id: str, args: List[str]) -> str:
        return await self._toggle_admin(event, group_id, args, True)

    async def _op_unset_admin(self, event, group_id: str, args: List[str]) -> str:
        return await self._toggle_admin(event, group_id, args, False)

    async def _toggle_admin(self, event, group_id: str, args: List[str], enable: bool) -> str:
        targets, _ = self._resolve_targets(event, args)
        if not targets:
            return "对谁操作？@ 他一下。"
        ok, why = await self._check_owner_op(event, group_id)
        if not ok:
            return why
        done, skipped = [], []
        for uid in targets:
            if uid == await self._bot_uid(event):
                skipped.append("那是我自己")
                continue
            role = await self._role(event, group_id, uid)
            if role == "owner":
                skipped.append("那是群主")
                continue
            ok = await self._call_ok(
                event,
                "set_group_admin",
                group_id=group_id,
                user_id=uid,
                enable=bool(enable),
            )
            if not ok:
                skipped.append(f"{uid}：协议端拒绝了")
            else:
                done.append(uid)
        verb = "设成管理员" if enable else "撤掉管理员"
        parts = []
        if done:
            parts.append(f"{verb} {len(done)} 人。")
        if skipped:
            parts.append("没动：" + "；".join(skipped))
        return "\n".join(parts) or "没做成。"

    async def _op_recall(self, event, group_id: str, args: List[str]) -> str:
        """撤回。引用谁的消息就撤谁的，否则撤自己刚发的那条。"""
        mid = self._reply_message_id(event)
        if not mid:
            mid = self.plugin._message_id(event)
        if not mid:
            return "找不到要撤的消息，引用一下再发指令。"
        ok, _, why = await self._bot_can(event, group_id)
        if not ok:
            return why
        if await self._delete(event, mid):
            return "撤了。"
        return "撤不动，可能超过两分钟了。"

    async def _op_clear(self, event, group_id: str, args: List[str]) -> str:
        """清屏：把某人最近 N 条消息撤掉。"""
        targets, rest = self._resolve_targets(event, args)
        if not targets:
            return "要清谁的？@ 他一下。"
        count = 10
        if rest:
            try:
                count = max(1, min(50, int(rest[0])))
            except ValueError:
                count = 10
        ok, _, why = await self._bot_can(event, group_id)
        if not ok:
            return why
        total = await self._recall_recent(event, group_id, targets[0], count)
        if total == 0:
            return "一条都没撤到（多半是超过两分钟，或者他最近没说话）。"
        return f"撤了 {total} 条（两分钟以上的撤不掉）。"

    async def _op_shut_list(self, event, group_id: str, args: List[str]) -> str:
        result = await self._call(event, "get_group_shut_list", group_id=group_id)
        items = result if isinstance(result, list) else []
        if not items:
            return "现在没人被禁言。"
        lines = []
        for item in items[:20]:
            if not isinstance(item, dict):
                continue
            uid = item.get("user_id") or item.get("uin") or "?"
            ts = item.get("shut_up_timestamp") or 0
            if ts:
                remain = max(0, int(ts) - int(time.time()))
            else:
                remain = int(item.get("duration") or -1)
            left = human_duration(remain) if remain >= 0 else "未知"
            lines.append(f"{uid} 还剩 {left}")
        return "禁言中：\n" + "\n".join(lines)

    async def _op_members(self, event, group_id: str, args: List[str]) -> str:
        result = await self._call(event, "get_group_member_list", group_id=group_id)
        members = result if isinstance(result, list) else []
        if not members:
            return "拉不到成员列表。"
        keyword = " ".join(args).strip()
        if keyword:
            hit = [
                m
                for m in members
                if keyword in str(m.get("card") or "")
                or keyword in str(m.get("nickname") or "")
                or keyword == str(m.get("user_id") or "")
            ]
            if not hit:
                return f"没找到匹配「{keyword}」的人。"
            return "\n".join(
                f"{m.get('user_id')} {m.get('card') or m.get('nickname') or ''}".strip()
                for m in hit[:20]
            )
        owners = [m for m in members if m.get("role") == "owner"]
        admins = [m for m in members if m.get("role") == "admin"]
        return (
            f"本群 {len(members)} 人，群主 {len(owners)}，管理员 {len(admins)}。\n"
            f"要看具体的人就带上关键词：群管 成员 张三"
        )

    async def _op_notice(self, event, group_id: str, args: List[str]) -> str:
        text = " ".join(args).strip()
        if not text:
            return "公告写什么？用法：群管 公告 内容"
        ok, _, why = await self._bot_can(event, group_id)
        if not ok:
            return why
        ok = await self._call_ok(
            event, "_send_group_notice", group_id=group_id, content=text
        )
        if not ok:
            return "发公告失败，一般要管理员以上。"
        return "公告发出去了。"

    async def _op_notice_list(self, event, group_id: str, args: List[str]) -> str:
        result = await self._call(event, "_get_group_notice", group_id=group_id)
        items = result if isinstance(result, list) else []
        if not items:
            return "本群没有公告。"
        lines = []
        for item in items[:10]:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content") or "").replace("\n", " ")[:60]
            sender = item.get("sender_id") or ""
            lines.append(f"[{item.get('notice_id', '?')}] {sender}: {content}")
        return "公告列表：\n" + "\n".join(lines) + "\n删除用：群管 删公告 <id>"

    async def _op_notice_del(self, event, group_id: str, args: List[str]) -> str:
        if not args:
            return "要删哪条公告？先发「群管 公告列表」看 id。"
        ok, _, why = await self._bot_can(event, group_id)
        if not ok:
            return why
        ok = await self._call_ok(
            event, "_del_group_notice", group_id=group_id, notice_id=args[0]
        )
        if not ok:
            return "删不掉，检查一下 id。"
        return "删了。"

    async def _op_essence(self, event, group_id: str, args: List[str]) -> str:
        mid = self._reply_message_id(event)
        if not mid:
            return "引用一条消息再发这条指令。"
        ok = await self._call_ok(event, "set_essence_msg", message_id=mid)
        if not ok:
            return "设精华失败，可能我没权限。"
        return "设成精华了。"

    async def _op_unessence(self, event, group_id: str, args: List[str]) -> str:
        mid = self._reply_message_id(event)
        if not mid:
            return "引用那条已设精华的消息再发。"
        ok = await self._call_ok(event, "delete_essence_msg", message_id=mid)
        if not ok:
            return "取消失败。"
        return "精华取消了。"

    async def _op_files(self, event, group_id: str, args: List[str]) -> str:
        result = await self._call(event, "get_group_root_files", group_id=group_id)
        files = []
        if isinstance(result, dict):
            files = result.get("files") or []
        if not files:
            return "群文件是空的。"
        lines = []
        for f in files[:15]:
            if not isinstance(f, dict):
                continue
            size = int(f.get("file_size") or 0)
            lines.append(f"{f.get('file_name', '?')} ({size // 1024}KB) id={f.get('file_id', '?')}")
        return "群文件：\n" + "\n".join(lines)

    async def _op_file_del(self, event, group_id: str, args: List[str]) -> str:
        if not args:
            return "要删哪个文件？先发「群管 文件」看 id。"
        file_id = args[0]
        busid = int(args[1]) if len(args) > 1 and args[1].isdigit() else 0
        ok = await self._call_ok(
            event, "delete_group_file", group_id=group_id, file_id=file_id, busid=busid
        )
        if not ok:
            return "删不掉，检查 id 和 busid。"
        return "文件删了。"

    async def _op_group_name(self, event, group_id: str, args: List[str]) -> str:
        name = " ".join(args).strip()
        if not name:
            return "群名要改成什么？"
        ok, _, why = await self._bot_can(event, group_id)
        if not ok:
            return why
        ok = await self._call_ok(event, "set_group_name", group_id=group_id, group_name=name)
        if not ok:
            return "改不了群名，一般要群主。"
        return f"群名改成「{name}」了。"

    # ------------------------------------------------------------ 帮助
    _OPS = {}  # 在类定义之后填充，避免前向引用

    def help_text(self) -> str:
        return (
            "群管指令（都要管理员身份）\n"
            "  群管 禁言 @人 [时长]     时长可写 10、10m、2h、1d，默认看配置\n"
            "  群管 解禁 @人\n"
            "  群管 踢 @人             踢人前要不要先清消息看配置\n"
            "  群管 全禁 [开/关]        全体禁言\n"
            "  群管 改名 @人 新名片\n"
            "  群管 头衔 @人 头衔内容\n"
            "  群管 上管 @人            设管理员（只有群主能成）\n"
            "  群管 下管 @人\n"
            "  群管 撤回               引用消息撤回，不引用就撤自己那条\n"
            "  群管 清屏 @人 [条数]     撤他最近几条，默认 10\n"
            "  群管 禁言列表\n"
            "  群管 成员 [关键词]       不带关键词看人数统计\n"
            "  群管 公告 内容 / 公告列表 / 删公告 <id>\n"
            "  群管 精华 / 取消精华     都要先引用消息\n"
            "  群管 文件 / 删文件 <id> [busid]\n"
            "  群管 群名 新名字\n"
            "\n"
            "大多数人不会 @ 人，也可以直接引用他的消息再发指令，效果一样。"
        )


# 子指令 -> 处理函数。放在类外填充是因为方法名要绑定到实例上。
GroupAdmin._OPS = {
    "禁言": GroupAdmin._op_ban,
    "ban": GroupAdmin._op_ban,
    "解禁": GroupAdmin._op_unban,
    "unban": GroupAdmin._op_unban,
    "踢": GroupAdmin._op_kick,
    "踢人": GroupAdmin._op_kick,
    "kick": GroupAdmin._op_kick,
    "全禁": GroupAdmin._op_whole_ban,
    "全体禁言": GroupAdmin._op_whole_ban,
    "改名": GroupAdmin._op_card,
    "名片": GroupAdmin._op_card,
    "头衔": GroupAdmin._op_title,
    "上管": GroupAdmin._op_set_admin,
    "设管": GroupAdmin._op_set_admin,
    "下管": GroupAdmin._op_unset_admin,
    "撤管": GroupAdmin._op_unset_admin,
    "撤回": GroupAdmin._op_recall,
    "recall": GroupAdmin._op_recall,
    "清屏": GroupAdmin._op_clear,
    "禁言列表": GroupAdmin._op_shut_list,
    "成员": GroupAdmin._op_members,
    "成员列表": GroupAdmin._op_members,
    "公告": GroupAdmin._op_notice,
    "公告列表": GroupAdmin._op_notice_list,
    "删公告": GroupAdmin._op_notice_del,
    "精华": GroupAdmin._op_essence,
    "取消精华": GroupAdmin._op_unessence,
    "文件": GroupAdmin._op_files,
    "群文件": GroupAdmin._op_files,
    "删文件": GroupAdmin._op_file_del,
    "群名": GroupAdmin._op_group_name,
    "改群名": GroupAdmin._op_group_name,
}
