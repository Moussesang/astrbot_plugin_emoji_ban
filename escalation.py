# -*- coding: utf-8 -*-
"""禁言累加器 —— 同一人反复触发拦截时逐次加重禁言时长。

纯内存状态，按「(群, 人)」区分，插件重载后计数清零（从基础时长重新起步）。
规则：
- 每次触发，该人的连续次数 +1；
- 禁言时长 = 基础时长 + (次数-1) × 步长；
- 超过 decay 秒没再触发，每满一个 decay 窗口降 1 级，降到 0 就回到基础时长；
- cap > 0 时给时长封顶。
"""

import time
from typing import Dict, Hashable, Optional, Tuple


class MuteEscalator:
    def __init__(self, step: int = 3, decay: int = 300, cap: int = 0):
        self.step = max(0, int(step))
        self.decay = max(0, int(decay))
        self.cap = max(0, int(cap))
        self._state: Dict[Hashable, list] = {}  # key -> [count, last_ts]

    def hit(self, key: Hashable, base: int, now: Optional[float] = None) -> Tuple[int, int]:
        """记一次触发，返回 (本次禁言秒数, 该人当前连续次数)。"""
        if now is None:
            now = time.time()
        rec = self._state.get(key)
        if rec and self.decay > 0:
            idle = now - rec[1]
            if idle >= self.decay:
                # 跨过恢复窗口：按降级后的级别直接出时长，本次不升级——
                # 否则降 1 级 + 升 1 级正好抵消，衰减形同虚设。
                level = rec[0] - int(idle // self.decay)
                if level <= 0:
                    self._state.pop(key, None)
                    rec = None
                else:
                    rec[0] = level
                    rec[1] = now
                    duration = int(base) + (level - 1) * self.step
                    if self.cap > 0:
                        duration = min(duration, self.cap)
                    return max(0, duration), level
        count = (rec[0] if rec else 0) + 1
        self._state[key] = [count, now]
        duration = int(base) + (count - 1) * self.step
        if self.cap > 0:
            duration = min(duration, self.cap)
        duration = max(0, duration)
        return duration, count

    def count(self, key: Hashable, now: Optional[float] = None) -> int:
        """当前连续次数（不落新记录）。"""
        rec = self._state.get(key)
        if not rec:
            return 0
        if self.decay > 0 and now is None:
            now = time.time()
        if self.decay > 0:
            idle = now - rec[1]
            if idle >= self.decay:
                return max(0, rec[0] - int(idle // self.decay))
        return rec[0]

    def reset(self, key: Optional[Hashable] = None) -> None:
        if key is None:
            self._state.clear()
        else:
            self._state.pop(key, None)

    def size(self) -> int:
        return len(self._state)

    def gc(self, now: Optional[float] = None) -> None:
        """清掉已经完全衰减回去的旧记录，防止长期运行内存增长。"""
        if now is None:
            now = time.time()
        if self.decay <= 0:
            return  # 永不衰减的配置下记录要保留，不清
        stale = [k for k, (_c, last) in self._state.items()
                 if now - last >= self.decay * (_c + 1)]
        for k in stale:
            self._state.pop(k, None)
