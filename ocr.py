# -*- coding: utf-8 -*-
"""LLM 视觉识别（OCR）—— 本插件自带实现，不依赖任何其他插件。

设计要点：
    * 输入直接用图片字节，不重复下载，也不产出需要清理的临时文件；
      交给 provider 时拼成 data URL，AstrBot 的 MediaResolver 认得这个形式。
    * provider 解析有完整回退链：配置指定 -> 当前使用中 -> 全局 llm_generate。
    * 同一个 provider 同时用 text_chat 与 llm_generate 两条路，谁通用谁。
    * 结果按图片内容摘要缓存，刷屏时同一张图只识别一次。
    * 除了「作为命中证据」，还能按关键词独立触发拦截 —— 从认图升级为认图 + 认字。

对外只暴露三样东西：
    VisionOCR.recognize(data, is_gif=..., is_sticker=...) -> str
    VisionOCR.match(text) -> list[str]        命中的关键词
    VisionOCR.stats                          运行计数，便于排障
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from astrbot.api import logger

# ---------------------------------------------------------------- 提示词

SYSTEM_PROMPT = (
    "你是一台图片识别引擎。只输出识别结果本身，不寒暄、不解释、不加评论、不使用 Markdown。"
)

PROMPT_TEXT_ONLY = (
    "提取这张图片里的全部文字，逐字照抄，按阅读顺序输出，保留换行。"
    "不要翻译、不要总结、不要描述画面。"
    "如果图中没有任何文字，只回复一行：图片中无文字"
)

PROMPT_DEFAULT = (
    "识别这张图片，按下面三部分直接给结果：\n"
    "1. 画面内容：人物、物体、场景、表情、梗；\n"
    "2. 文字转录：图中出现的所有文字，逐字照抄，一个字都不要漏；\n"
    "3. 若图中有二维码或小程序码，明确指出。"
)

PROMPT_STRICT = (
    "严格审核这张图片，先逐字转录图中所有文字，再给出一行结论。\n"
    "重点检查：广告引流、色情低俗、政治敏感、暴恐血腥、赌博诈骗。\n"
    "结论格式固定为「结论：合规」或「结论：违规-类别」。"
)

_TEMPLATES = {
    "text_only": PROMPT_TEXT_ONLY,
    "default": PROMPT_DEFAULT,
    "strict": PROMPT_STRICT,
}

HINT_GIF = "这是一张 GIF 动图，可能包含多帧内容，请综合所有帧给出结果。"
HINT_STICKER = "这是一张表情包/贴纸图片，画面里的文字常常很关键，请完整转录。"

# ---------------------------------------------------------------- 工具

_MAGIC = (
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
)


def sniff_mime(data: bytes) -> str:
    """按文件头猜 MIME，猜不出当 jpeg —— 绝大多数表情包都是 jpeg。"""
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    for magic, mime in _MAGIC:
        if data.startswith(magic):
            return mime
    return "image/jpeg"


def to_data_url(data: bytes) -> str:
    """转成 data URL。MediaResolver 认这个形式，不需要落地成临时文件。"""
    return "data:%s;base64,%s" % (
        sniff_mime(data),
        base64.b64encode(data).decode("ascii"),
    )


def extract_text(response: Any) -> str:
    """从 LLMResponse 里取文本。取不到就退回 str()，至少不会空手而归。"""
    if response is None:
        return ""
    text = getattr(response, "completion_text", None)
    if text is None:
        text = str(response)
        # str(LLMResponse) 可能是一坨 dataclass 表示，别把这种东西当识别结果
        if text.startswith("LLMResponse("):
            return ""
    return str(text).strip()


def normalize_text(text: str) -> str:
    """压掉多余空白，便于关键词比对。"""
    return " ".join(str(text or "").split())


# default 模板的段落标记：1.画面内容 2.文字转录 3.二维码
_MARK_TRANS = ("文字转录", "文字：", "文字:")
_MARK_CODE = ("二维码", "小程序码", "3.")


def split_ocr_text(text: str) -> Tuple[str, str, str, bool]:
    """拆 default 模板的三段输出。

    返回 (画面描述, 文字转录, 码段, 是否拆出)。没有段落标记时返回
    ("", text, "", False) —— text_only / strict 模板本来就没有段落，
    整段就是转录，属正常情况。
    """
    if not text:
        return "", "", "", False
    tpos, tlen = -1, 0
    for mark in _MARK_TRANS:
        idx = text.find(mark)
        if idx >= 0 and (tpos < 0 or idx < tpos):
            tpos, tlen = idx, len(mark)
    if tpos < 0:
        return "", text.strip(), "", False
    desc = text[:tpos].strip()
    rest = text[tpos + tlen :].lstrip("：: \t")
    cpos, clen, cmark = -1, 0, ""
    for mark in _MARK_CODE:
        idx = rest.find(mark)
        if idx >= 0 and (cpos < 0 or idx < cpos):
            cpos, clen, cmark = idx, len(mark), mark
    if cpos < 0:
        return desc, rest.strip(), "", True
    # 「3.」只是模板里的段落边界，尾巴是提示词样板而不是图内文字
    code_seg = "" if cmark == "3." else rest[cpos + clen :].strip()
    return desc, rest[:cpos].strip(), code_seg, True


class VisionOCR:
    """一个图片识别器实例，挂在插件对象上，生命周期与插件一致。"""

    def __init__(self, context, get_config):
        self.context = context
        # get_config(key, default) —— 直接复用插件那边的配置读取函数
        self._get = get_config
        self._sem: Optional[asyncio.Semaphore] = None
        self._sem_size = 0
        self._cache: Dict[str, Tuple[str, float]] = {}
        self._cache_limit = 512
        self._cache_ttl = 1800.0
        self.stats: Dict[str, Any] = {
            "ok": 0,
            "fail": 0,
            "keyword_hit": 0,
            "cache_hit": 0,
            "last_error": "",
        }

    # ------------------------------------------------------------ 配置
    def _int(self, key: str, default: int) -> int:
        try:
            return int(self._get(key, default))
        except Exception:
            return default

    @property
    def enabled(self) -> bool:
        return bool(self._get("ocr_enabled", False))

    @property
    def timeout(self) -> float:
        return float(max(1, min(180, self._int("ocr_timeout", 60))))

    @property
    def concurrency(self) -> int:
        return max(1, min(8, self._int("ocr_concurrency", 4)))

    @property
    def max_images(self) -> int:
        return max(1, min(4, self._int("ocr_max_images", 2)))

    @property
    def mode(self) -> str:
        mode = str(self._get("ocr_mode", "default") or "default").strip().lower()
        return mode if mode in _TEMPLATES else "default"

    @property
    def keywords(self) -> List[str]:
        raw = self._get("ocr_keywords", []) or []
        if isinstance(raw, str):
            raw = re.split(r"[,，;；\n]+", raw)
        out: List[str] = []
        for item in raw:
            kw = str(item or "").strip()
            if kw and kw not in out:
                out.append(kw)
        return out

    @property
    def punish_on_keyword(self) -> bool:
        return bool(self._get("ocr_punish_on_keyword", True))

    @property
    def always_scan(self) -> bool:
        """没配关键词时也要逐图识别，只把文字写进日志做人工排查。"""
        return bool(self._get("ocr_always_scan", False))

    @property
    def active(self) -> bool:
        """要不要真的烧 token：开关打开，且要么有关键词可用，要么要求逐图识别。"""
        if not self.enabled:
            return False
        return bool(self.keywords) or self.always_scan

    # ------------------------------------------------------------ 信号量
    def _semaphore(self) -> asyncio.Semaphore:
        size = self.concurrency
        if self._sem is None or size != self._sem_size:
            self._sem = asyncio.Semaphore(size)
            self._sem_size = size
        return self._sem

    # ------------------------------------------------------------ 缓存
    def _cache_get(self, key: str) -> Optional[str]:
        hit = self._cache.get(key)
        if not hit:
            return None
        text, stamp = hit
        if time.time() - stamp > self._cache_ttl:
            self._cache.pop(key, None)
            return None
        self.stats["cache_hit"] += 1
        return text

    def _cache_put(self, key: str, text: str) -> None:
        if len(self._cache) >= self._cache_limit:
            # 简单粗暴地清掉最旧的一批，别在这上面花心思
            for old in sorted(self._cache, key=lambda k: self._cache[k][1])[:64]:
                self._cache.pop(old, None)
        self._cache[key] = (text, time.time())

    # ------------------------------------------------------------ 对外
    async def recognize(
        self,
        data: bytes,
        *,
        is_gif: bool = False,
        is_sticker: bool = False,
    ) -> str:
        """识别一张图，返回文字。失败返回空串，调用方按「没识别出来」处理。"""
        if not data or not self.enabled:
            return ""
        key = hashlib.blake2b(data, digest_size=16).hexdigest()
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        try:
            text = await self._recognize_uncached(
                data, is_gif=is_gif, is_sticker=is_sticker
            )
        except Exception as e:  # 任何异常都不该让整条消息处理挂掉
            self._note_error(e)
            return ""
        if text:
            self._cache_put(key, text)
            self.stats["ok"] += 1
        else:
            self.stats["fail"] += 1
        return text

    def match(self, text: str) -> List[str]:
        """返回命中的关键词。支持 /正则/ 写法，其余按子串忽略大小写匹配。"""
        if not text:
            return []
        words = self.keywords
        if not words:
            return []
        lowered = text.lower()
        hits: List[str] = []
        for raw in words:
            kw = str(raw).strip()
            if not kw:
                continue
            # 正则写法：/模式/ 或 /模式/im 这类带标志位的
            if len(kw) > 2 and kw.startswith("/"):
                body, flags = None, re.IGNORECASE
                head = kw[1:]
                end = head.rfind("/")
                if end > 0:
                    body = head[:end]
                    for flag in head[end + 1 :].lower():
                        if flag == "i":
                            flags |= re.IGNORECASE
                        elif flag == "s":
                            flags |= re.DOTALL
                        elif flag == "m":
                            flags |= re.MULTILINE
                elif head.endswith("/"):
                    body = head[:-1]
                if body:
                    try:
                        if re.search(body, text, flags):
                            hits.append(kw)
                    except re.error:
                        pass
                    continue
            if kw.lower() in lowered:
                hits.append(kw)
        if hits:
            self.stats["keyword_hit"] += 1
        return hits

    @property
    def keyword_scope(self) -> str:
        """关键词匹配范围：transcript=只认图内文字；full=整段识别结果。"""
        raw = str(self._get("ocr_keyword_scope", "transcript") or "transcript")
        return "full" if raw == "full" else "transcript"

    def keyword_hits(self, text: str) -> List[str]:
        """按配置的范围找关键词。

        default 模板会输出「画面内容」——模型看到黄色的奶龙表情包就会在
        描述里写「奶龙」，拿整段结果匹配会让所有黄图都被关键词打中
        （12/5 的批量误撤就是这么来的）。所以默认只在「文字转录」段找；
        描述段只作为证据留在日志和待审记录里。
        """
        if not text:
            return []
        if self.keyword_scope == "full":
            return self.match(text)
        desc, trans, code, found = split_ocr_text(text)
        if not found:
            # 没有段落标记：text_only / strict 的输出本来就是转录
            return self.match(text)
        return self.match((trans + "\n" + code).strip())

    def transcript_of(self, text: str) -> str:
        """取识别结果里的「图内文字」段，用作文本指纹和条目存储。"""
        desc, trans, code, found = split_ocr_text(text)
        if not found:
            return text.strip()
        return (trans + ("\n" + code if code else "")).strip()

    # ------------------------------------------------------------ 内部
    def _note_error(self, exc: Exception) -> None:
        self.stats["fail"] += 1
        self.stats["last_error"] = "%s: %s" % (type(exc).__name__, exc)
        logger.debug("[表情包黑名单] OCR 调用失败: %s", self.stats["last_error"])

    def _build_prompt(self, is_gif: bool, is_sticker: bool) -> str:
        prompt = _TEMPLATES.get(self.mode, PROMPT_DEFAULT)
        if is_gif:
            prompt += "\n" + HINT_GIF
        if is_sticker:
            prompt += "\n" + HINT_STICKER
        return prompt

    async def _recognize_uncached(
        self, data: bytes, *, is_gif: bool, is_sticker: bool
    ) -> str:
        prompt = self._build_prompt(is_gif, is_sticker)
        ref = to_data_url(data)

        sem = self._semaphore()
        acquired = False
        try:
            await asyncio.wait_for(sem.acquire(), timeout=self.timeout)
            acquired = True
        except asyncio.TimeoutError:
            logger.debug("[表情包黑名单] OCR 排队超时，跳过这张图")
            return ""

        try:
            return await asyncio.wait_for(
                self._invoke(ref, prompt), timeout=self.timeout
            )
        except asyncio.TimeoutError:
            logger.debug("[表情包黑名单] OCR 超时（%ss），跳过", self.timeout)
            return ""
        finally:
            if acquired:
                sem.release()

    async def _resolve_provider(self):
        """配置指定 -> 当前使用中（异步） -> 当前使用中（同步）。"""
        pid = str(self._get("ocr_provider_id", "") or "").strip()
        if pid:
            try:
                provider = self.context.get_provider_by_id(pid)
                if provider is not None:
                    return provider
                logger.debug("[表情包黑名单] 找不到 OCR provider %s，改用默认", pid)
            except Exception as e:
                logger.debug("[表情包黑名单] get_provider_by_id 失败: %s", e)

        try:
            provider = await self.context.get_using_provider_async()
            if provider is not None:
                return provider
        except Exception as e:
            logger.debug("[表情包黑名单] get_using_provider_async 失败: %s", e)

        try:
            return self.context.get_using_provider()
        except Exception as e:
            logger.debug("[表情包黑名单] get_using_provider 失败: %s", e)
        return None

    def _provider_id(self, provider) -> str:
        try:
            return str(provider.meta().id or "")
        except Exception:
            return ""

    async def _invoke(self, ref: str, prompt: str) -> str:
        provider = await self._resolve_provider()

        if provider is not None:
            text = await self._try_text_chat(provider, ref, prompt)
            if text:
                return text

        # text_chat 这条路不通（provider 拿不到，或者它不认图片参数）时，
        # 换成全局 llm_generate 再打一次。配置里指定的 id 优先，其次才是
        # provider 自己的 id —— 用户点名要用的模型不该被悄悄换掉。
        candidates: List[str] = []
        configured = str(self._get("ocr_provider_id", "") or "").strip()
        if configured:
            candidates.append(configured)
        if provider is not None:
            own = self._provider_id(provider)
            if own and own not in candidates:
                candidates.append(own)
        for pid in candidates:
            text = await self._try_llm_generate(pid, ref, prompt)
            if text:
                return text
        return ""

    async def _try_text_chat(self, provider, ref: str, prompt: str) -> str:
        try:
            resp = await provider.text_chat(
                prompt=prompt, system_prompt=SYSTEM_PROMPT, image_urls=[ref]
            )
            text = extract_text(resp)
            if text:
                return text
        except TypeError:
            # 个别老实现不认 image_urls，把地址塞进 prompt 再试一次
            try:
                resp = await provider.text_chat(
                    prompt=prompt + "\n\n图片地址：" + ref,
                    system_prompt=SYSTEM_PROMPT,
                )
                text = extract_text(resp)
                if text:
                    return text
            except Exception as e:
                self._note_error(e)
        except Exception as e:
            self._note_error(e)
        return ""

    async def _try_llm_generate(self, provider_id: str, ref: str, prompt: str) -> str:
        try:
            resp = await self.context.llm_generate(
                chat_provider_id=provider_id,
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                image_urls=[ref],
            )
            return extract_text(resp)
        except Exception as e:
            self._note_error(e)
            return ""


def guess_image_kind(component) -> Tuple[bool, bool]:
    """从消息段里猜这是 gif 还是表情包 —— 只用于给提示词补充上下文。"""
    is_gif = False
    is_sticker = False
    try:
        summary = str(getattr(component, "summary", "") or "").lower()
    except Exception:
        summary = ""
    try:
        url = str(getattr(component, "url", "") or getattr(component, "file", "") or "")
    except Exception:
        url = ""
    probe = (summary + " " + url).lower()
    # QQ 把 gif 表情包标成「[动画表情]」，光看扩展名会漏
    if any(tag in probe for tag in (".gif", "gif", "动画")):
        is_gif = True
    if any(tag in probe for tag in ("sticker", "emoji", "表情", "mface")):
        is_sticker = True
    return is_gif, is_sticker
