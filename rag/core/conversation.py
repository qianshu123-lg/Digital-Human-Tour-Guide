from collections import deque
from datetime import datetime
from typing import Optional


class ConversationManager:
    """
    多轮对话记忆管理器。

    职责：
    - 按 session_id 存储每位游客的对话历史
    - 控制历史长度，避免 Prompt 过长
    - 提供格式化的历史文本，直接注入 Prompt
    - 记录情绪变化轨迹（辅助分析游客状态趋势）
    """

    def __init__(self, max_turns: int = 10):
        """
        max_turns: 保留最近几轮对话（一轮 = 一问一答）
        超出后自动丢弃最早的轮次，控制 Prompt 长度。
        """
        self.max_turns = max_turns
        # session_id -> deque of turn dicts
        # 每个 turn: {"role": "user"|"assistant", "text": str, "emotion": str, "time": str}
        self._sessions: dict[str, deque] = {}

    # ─────────────────────────────────────────
    # 写入
    # ─────────────────────────────────────────

    def add_user(self, session_id: str, text: str, emotion: str = "neutral"):
        """记录游客的一轮提问"""
        self._ensure_session(session_id)
        self._sessions[session_id].append({
            "role": "user",
            "text": text,
            "emotion": emotion,
            "time": _now(),
        })

    def add_assistant(self, session_id: str, text: str):
        """记录 AI 的一轮回答"""
        self._ensure_session(session_id)
        self._sessions[session_id].append({
            "role": "assistant",
            "text": text,
            "emotion": "",
            "time": _now(),
        })

    # ─────────────────────────────────────────
    # 读取
    # ─────────────────────────────────────────

    def get_history(self, session_id: str) -> list[dict]:
        """返回原始历史列表"""
        return list(self._sessions.get(session_id, []))

    def format_for_prompt(self, session_id: str) -> str:
        """
        返回可直接注入 Prompt 的对话历史文本。
        空历史返回空字符串，不污染 Prompt。

        示例输出：
        【历史对话】
        游客：门票多少钱？
        小慧：成人票210元，包含全部主要景点。
        游客：有没有优惠？
        小慧：60岁以上老人半价，1.2米以下儿童免票。
        """
        history = self.get_history(session_id)
        if not history:
            return ""

        lines = ["【历史对话（供参考，保持上下文连贯）】"]
        for turn in history:
            speaker = "游客" if turn["role"] == "user" else "小慧"
            lines.append(f"{speaker}：{turn['text']}")

        return "\n".join(lines)

    def get_emotion_trend(self, session_id: str) -> Optional[str]:
        """
        返回最近几轮的情绪变化趋势描述，用于辅助 Prompt 判断。
        例：'游客情绪变化：neutral → curious → anxious，当前偏焦虑'
        """
        history = self.get_history(session_id)
        emotions = [
            t["emotion"] for t in history
            if t["role"] == "user" and t["emotion"]
        ]
        if not emotions:
            return None
        if len(emotions) == 1:
            return None

        trend = " → ".join(emotions)
        latest = emotions[-1]
        return f"游客情绪变化轨迹：{trend}，当前情绪：{latest}"

    def turn_count(self, session_id: str) -> int:
        """返回当前 session 的总消息条数"""
        return len(self._sessions.get(session_id, []))

    # ─────────────────────────────────────────
    # 管理
    # ─────────────────────────────────────────

    def clear(self, session_id: str):
        """清除某个 session 的历史（游客离开时调用）"""
        self._sessions.pop(session_id, None)

    def clear_all(self):
        """清除所有 session（服务重启时调用）"""
        self._sessions.clear()

    def list_sessions(self) -> list[str]:
        """列出所有活跃 session（调试用）"""
        return list(self._sessions.keys())

    # ─────────────────────────────────────────
    # 内部
    # ─────────────────────────────────────────

    def _ensure_session(self, session_id: str):
        """首次写入时自动创建 session，容量 = max_turns * 2（问+答）"""
        if session_id not in self._sessions:
            self._sessions[session_id] = deque(maxlen=self.max_turns * 2)


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


# ── 独立测试 ──────────────────────────────────────────────────
if __name__ == "__main__":
    mgr = ConversationManager(max_turns=3)
    sid = "visitor_001"

    mgr.add_user(sid, "门票多少钱？", emotion="neutral")
    mgr.add_assistant(sid, "成人票210元，包含全部主要景点。")

    mgr.add_user(sid, "有没有优惠？", emotion="curious")
    mgr.add_assistant(sid, "60岁以上老人半价，1.2米以下儿童免票。")

    mgr.add_user(sid, "九龙灌浴几点有？", emotion="excited")
    mgr.add_assistant(sid, "每天10:00、11:30、14:00、16:00共四场。")

    print("=== 格式化历史 ===")
    print(mgr.format_for_prompt(sid))

    print("\n=== 情绪趋势 ===")
    print(mgr.get_emotion_trend(sid))

    print("\n=== 超出 max_turns 后自动截断 ===")
    mgr.add_user(sid, "停车场在哪？", emotion="neutral")
    mgr.add_assistant(sid, "景区南门对面有大型停车场。")
    print(mgr.format_for_prompt(sid))  # 最早的一轮应已被丢弃