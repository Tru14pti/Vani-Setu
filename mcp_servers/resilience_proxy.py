"""
MCP Server 6 — Resilience Proxy Server
Research alignment: Addresses gap P1 — fault tolerance and error recovery in MAS.
Wraps each agent call with timeout detection and fallback routing.
Uses threading (not asyncio) for Windows compatibility.
"""
import threading
import time
from typing import Callable, Any, Optional
from config import TIMEOUT_ASR_S, TIMEOUT_NMT_S, TIMEOUT_TTS_S


AGENT_TIMEOUTS = {
    "asr": TIMEOUT_ASR_S,
    "nmt": TIMEOUT_NMT_S,
    "tts": TIMEOUT_TTS_S,
}


class ResilienceProxyServer:
    """
    Provides fault-tolerant agent invocation.
    If primary_fn exceeds its timeout or raises an exception,
    fallback_fn is called automatically.
    Health status is tracked per agent for display in Streamlit UI.
    """

    def __init__(self):
        self._health: dict[str, bool]  = {k: True for k in AGENT_TIMEOUTS}
        self._errors: dict[str, int]   = {k: 0    for k in AGENT_TIMEOUTS}
        self._last_latency: dict[str, float] = {}

    def call_with_timeout(
        self,
        agent_name: str,
        primary_fn: Callable,
        fallback_fn: Optional[Callable],
        args: tuple = (),
        kwargs: dict = None
    ) -> Any:
        """
        Run primary_fn(*args, **kwargs) with a time limit.
        Falls back to fallback_fn(*args, **kwargs) on failure.

        NOTE: args and kwargs are explicit parameters (not *args/**kwargs)
        to avoid the positional-after-keyword Python error in the previous version.
        """
        if kwargs is None:
            kwargs = {}

        timeout = AGENT_TIMEOUTS.get(agent_name, 15.0)
        result_holder = [None]
        error_holder  = [None]

        def _run():
            try:
                result_holder[0] = primary_fn(*args, **kwargs)
            except Exception as e:
                error_holder[0] = e

        t_start = time.time()
        thread  = threading.Thread(target=_run, daemon=True)
        thread.start()
        thread.join(timeout=timeout)
        elapsed = time.time() - t_start

        self._last_latency[agent_name] = round(elapsed * 1000, 1)

        # Success path
        if not thread.is_alive() and error_holder[0] is None:
            self._health[agent_name] = True
            return result_holder[0]

        # Failure path — log and try fallback
        self._health[agent_name] = False
        self._errors[agent_name] = self._errors.get(agent_name, 0) + 1

        reason = "timeout" if thread.is_alive() else str(error_holder[0])
        print(f"[Resilience] {agent_name} failed ({reason}) — "
              f"trying fallback")

        if fallback_fn is not None:
            try:
                result = fallback_fn(*args, **kwargs)
                self._health[agent_name] = True   # fallback succeeded
                return result
            except Exception as fb_err:
                print(f"[Resilience] {agent_name} fallback also failed: {fb_err}")

        return None

    def is_healthy(self, agent_name: str) -> bool:
        return self._health.get(agent_name, True)

    def get_status(self) -> dict:
        return {
            name: {
                "healthy":      self._health.get(name, True),
                "errors":       self._errors.get(name, 0),
                "last_ms":      self._last_latency.get(name, 0)
            }
            for name in AGENT_TIMEOUTS
        }