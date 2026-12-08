"""OpenRouter spend cap: refuse new calls once the API key's usage reaches the budget."""

import time

import httpx
from loguru import logger

_KEY_URL = "https://openrouter.ai/api/v1/key"
_CACHE_SECONDS = 30.0

_cache: tuple[float, float] | None = None  # (checked_at, usage_usd)


async def openrouter_usage_usd(api_key: str) -> float | None:
    """Return the key's lifetime spend in USD, cached briefly; None if it can't be read."""
    global _cache
    now = time.monotonic()
    if _cache and now - _cache[0] < _CACHE_SECONDS:
        return _cache[1]
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(_KEY_URL, headers={"Authorization": f"Bearer {api_key}"})
            resp.raise_for_status()
            usage = float(resp.json()["data"]["usage"])
    except Exception as exc:
        logger.warning(f"OpenRouter usage check failed: {exc}")
        return None
    _cache = (now, usage)
    return usage


async def budget_exceeded(api_key: str, budget_usd: float) -> bool:
    """True when OpenRouter spend has reached the budget. Disabled when budget <= 0.

    Fails open: if usage can't be read, calls are allowed.
    """
    if budget_usd <= 0 or not api_key:
        return False
    usage = await openrouter_usage_usd(api_key)
    if usage is None:
        return False
    if usage >= budget_usd:
        logger.error(f"OpenRouter budget reached: ${usage:.2f} of ${budget_usd:.2f}")
        return True
    return False
