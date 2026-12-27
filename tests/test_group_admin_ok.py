# -*- coding: utf-8 -*-
"""离线验证：OneBot 动作成功但 data=None 不许再判成失败。"""
import asyncio
import sys

import importlib, os, types

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

# astrbot 只在运行时存在，离线回归测试用最小桩顶住
def _install_astrbot_stubs():
    astrbot = types.ModuleType("astrbot")
    api = types.ModuleType("astrbot.api")
    class _FakeLogger:
        def __getattr__(self, name):
            return lambda *a, **k: None
    api.logger = _FakeLogger()
    sys.modules["astrbot"] = astrbot
    sys.modules["astrbot.api"] = api

    ev_mod = types.ModuleType("astrbot.api.event")
    class AstrMessageEvent:
        pass
    class _FakeFilter:
        class EventMessageType:
            ALL = 0
        class PlatformAdapterType:
            AIOCQHTTP = 0
        @staticmethod
        def command(*a, **k):
            return lambda fn: fn
        @staticmethod
        def event_message_type(*a, **k):
            return lambda fn: fn
        @staticmethod
        def platform_adapter_type(*a, **k):
            return lambda fn: fn
    ev_mod.AstrMessageEvent = AstrMessageEvent
    ev_mod.filter = _FakeFilter
    sys.modules["astrbot.api.event"] = ev_mod

    star_mod = types.ModuleType("astrbot.api.star")
    class Star:
        def __init__(self, context=None):
            self.context = context
    def register(**kwargs):
        def deco(cls):
            cls._register_meta = kwargs
            return cls
        return deco
    star_mod.Context = object
    star_mod.Star = Star
    star_mod.register = register
    sys.modules["astrbot.api.star"] = star_mod

    web_mod = types.ModuleType("astrbot.api.web")
    web_mod.json_response = lambda *a, **k: None
    web_mod.error_response = lambda *a, **k: None
    web_mod.request = None
    sys.modules["astrbot.api.web"] = web_mod

    mc = types.ModuleType("astrbot.api.message_components")
    class At:
        def __init__(self, qq=None, **kwargs):
            self.qq = qq
    class _Empty:
        def __init__(self, *a, **k):
            pass
    mc.At = At
    mc.Image = _Empty
    mc.Plain = _Empty
    mc.Reply = _Empty
    sys.modules["astrbot.api.message_components"] = mc

_install_astrbot_stubs()

# 让包内相对导入可用，同时保持测试独立于安装目录
_pkg = types.ModuleType("emoji_ban")
_pkg.__path__ = [BASE]
sys.modules["emoji_ban"] = _pkg
main = importlib.import_module("emoji_ban.main")
GroupAdmin = importlib.import_module("emoji_ban.group_admin").GroupAdmin
from astrbot.api.message_components import At

GID = "1027893918"
TARGET = "510540824"
BOT = "999"
SENDER = "475943043"


class MsgObj:
    def __init__(self, chain):
        self.message = chain


class Ev:
    def __init__(self, chain=None, message_id="1958490423"):
        self.message_obj = MsgObj(chain or [])
        self.message_id = message_id
        self.message_str = ""
        self.stopped = False

    def stop_event(self):
        self.stopped = True


class FakeClient:
    def __init__(self, mode):
        self.mode = mode
        self.calls = []

    async def call_action(self, action, **params):
        self.calls.append((action, params))
        if self.mode == "fail":
            raise RuntimeError("ActionFailed: status=failed")
        if self.mode == "timeout":
            await asyncio.sleep(5)
            return None
        if self.mode == "dict":
            return {"role": "member", "value": 1}
        if self.mode == "routed":
            if action == "get_login_info":
                return {"user_id": int(BOT)}
            if action == "get_group_member_info":
                if str(params.get("user_id")) == BOT:
                    return {"role": "owner"}
                return {"role": "member"}
            if action == "get_group_msg_history":
                return {"messages": []}
            if action == "get_group_shut_list":
                return []
            if action == "get_group_member_list":
                return []
            if action == "get_group_root_files":
                return {"files": []}
        # set_group_ban / set_group_kick / delete_msg 等：成功返回 data=None
        return None


class FakeStore:
    def __init__(self):
        self.items = {}

    def flush(self):
        pass

    def bump_hit(self, item_id):
        self.items[item_id] = self.items.get(item_id, 0) + 1


async def _always_admin(ev, gid="", uid=""):
    return True


def new_plugin(mode):
    p = main.EmojiBanPlugin.__new__(main.EmojiBanPlugin)
    p.config = {
        "enabled": True,
        "recall_enabled": True,
        "notify_on_hit": False,
        "group_admin_enabled": True,
        "group_admin_require_bot_admin": True,
        "group_admin_ban_duration": 600,
        "group_admin_kick_recall": 0,
    }
    p._client = FakeClient(mode)
    p._role_cache = {}
    p._bot_uid = ""
    p.store = FakeStore()
    p._last_flush = 0.0
    p._sender_id = lambda ev: SENDER
    p._group_id = lambda ev: GID
    p._message_id = lambda ev: "1958490423"
    p._next_mute = lambda gid, uid: (60, 1)
    p._is_admin = _always_admin
    return p


async def test_action_layer():
    p = new_plugin("routed")
    # 成功但 data=None
    ok, data = await p._call_action_checked(None, "delete_msg", message_id="1")
    assert ok is True and data is None, (ok, data)
    assert await p._call_action_ok(None, "delete_msg", message_id="1") is True
    assert await p._call_action(None, "delete_msg", message_id="1") is None
    # data 原样返回（兼容查询类调用）
    p._client = FakeClient("dict")
    assert await p._call_action(None, "get_group_member_info") == {"role": "member", "value": 1}
    assert await p._call_action_ok(None, "get_group_member_info") is True
    # 抛 ActionFailed 类异常 = 失败
    p._client = FakeClient("fail")
    ok, data = await p._call_action_checked(None, "delete_msg", message_id="1")
    assert ok is False and data is None
    assert await p._call_action_ok(None, "delete_msg", message_id="1") is False
    # 超时 = 失败
    old = main.ONEBOT_CALL_TIMEOUT
    main.ONEBOT_CALL_TIMEOUT = 0.05
    try:
        p._client = FakeClient("timeout")
        ok, data = await p._call_action_checked(None, "delete_msg", message_id="1")
        assert ok is False and data is None
        assert await p._call_action_ok(None, "delete_msg", message_id="1") is False
    finally:
        main.ONEBOT_CALL_TIMEOUT = old
    # 拿不到客户端 = 失败
    p._client = None
    p.context = None
    ok, data = await p._call_action_checked(None, "delete_msg", message_id="1")
    assert ok is False and data is None
    print("PASS action layer: success(None)=True, data passthrough, raise=False, timeout=False, no-client=False")


async def test_group_success_none_data():
    p = new_plugin("routed")
    admin = GroupAdmin(p)
    at = At(qq=TARGET)

    assert await admin._delete(Ev([at]), "1958490423") is True

    cases = [
        ("禁言", ["1m"], at, "禁言 1 人，1 分钟。"),
        ("解禁", [], at, "解禁 1 人。"),
        ("踢", [], at, "踢了 1 人。"),
        ("改名", ["新名片"], at, "名片改成「新名片」了。"),
        ("头衔", ["大佬"], at, "头衔设成「大佬」了。"),
        ("全禁", ["开"], at, "全体禁言已开。"),
        ("全禁", ["关"], at, "全体禁言已解除。"),
        ("上管", [], at, "设成管理员 1 人。"),
        ("下管", [], at, "撤掉管理员 1 人。"),
        ("撤回", [], None, "撤了。"),
        ("公告", ["测试公告"], None, "公告发出去了。"),
        ("删公告", ["notice-1"], None, "删了。"),
        ("群名", ["测试群"], None, "群名改成「测试群」了。"),
        ("删文件", ["file123"], None, "文件删了。"),
    ]
    for sub, args, comp, expected in cases:
        ev = Ev([comp] if comp is not None else [])
        got = await admin.handle(ev, sub, args)
        assert got == expected, (sub, args, got, expected)

    # 精华/取消精华依赖引用消息 id
    admin._reply_message_id = lambda ev: "1958490423"
    assert await admin.handle(Ev(), "精华", []) == "设成精华了。"
    assert await admin.handle(Ev(), "取消精华", []) == "精华取消了。"

    # 确认底层 call_action 收到的是真实动作名
    names = [a for a, _ in p._client.calls]
    assert "set_group_ban" in names and "set_group_kick" in names and "delete_msg" in names
    print("PASS group success with data=None: 17 operations report success")


async def test_group_failures():
    p = new_plugin("fail")
    admin = GroupAdmin(p)
    at = At(qq=TARGET)
    admin._reply_message_id = lambda ev: "1958490423"
    cases = [
        ("禁言", ["1m"], at, "没动：510540824：协议端拒绝了"),
        ("踢", [], at, "没动：510540824：协议端拒绝了"),
        ("改名", ["新名片"], at, "协议端拒绝了，可能名字不合法或者我没权限。"),
        ("全禁", ["开"], at, "协议端拒绝了。"),
        ("撤回", [], None, "撤不动，可能超过两分钟了。"),
        ("公告", ["测试公告"], None, "发公告失败，一般要管理员以上。"),
        ("删公告", ["notice-1"], None, "删不掉，检查一下 id。"),
        ("精华", [], None, "设精华失败，可能我没权限。"),
        ("取消精华", [], None, "取消失败。"),
        ("群名", ["测试群"], None, "改不了群名，一般要群主。"),
        ("删文件", ["file123"], None, "删不掉，检查 id 和 busid。"),
    ]
    for sub, args, comp, expected in cases:
        ev = Ev([comp] if comp is not None else [])
        got = await admin.handle(ev, sub, args)
        assert got == expected, (sub, got, expected)
    print("PASS group raise(ActionFailed) -> failure messages: 11 operations")


async def test_group_timeout():
    old = main.ONEBOT_CALL_TIMEOUT
    main.ONEBOT_CALL_TIMEOUT = 0.05
    try:
        p = new_plugin("timeout")
        admin = GroupAdmin(p)
        got = await admin.handle(Ev(), "撤回", [])
        assert got == "撤不动，可能超过两分钟了。", got
        got = await admin.handle(Ev([At(qq=TARGET)]), "全禁", ["开"])
        assert got == "协议端拒绝了。", got
    finally:
        main.ONEBOT_CALL_TIMEOUT = old
    print("PASS group timeout -> failure messages")


async def test_punish_and_pending():
    p = new_plugin("routed")
    ev = Ev()
    await p._punish(ev, GID, SENDER, None, reason="test")
    names = [a for a, _ in p._client.calls]
    assert "delete_msg" in names and "set_group_ban" in names, names
    assert ev.stopped is True

    p2 = new_plugin("routed")
    item = {"group": GID, "user": SENDER, "message_id": "1958490423"}
    acted = await p2.punish_pending(item, None)
    names = [a for a, _ in p2._client.calls]
    assert acted is True, acted
    assert "delete_msg" in names and "set_group_ban" in names, names
    print("PASS _punish + punish_pending act=True when OneBot returns None")


async def main_async():
    meta = getattr(main.EmojiBanPlugin, "_register_meta", {})
    assert meta.get("version") == "1.3.9", meta
    assert meta.get("author") == "Moussesang", meta
    assert meta.get("repo") == "https://github.com/Moussesang/astrbot_plugin_emoji_ban", meta
    await test_action_layer()
    await test_group_success_none_data()
    await test_group_failures()
    await test_group_timeout()
    await test_punish_and_pending()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    asyncio.run(main_async())
