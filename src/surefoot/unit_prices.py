"""List prices for things that are not counted in tokens, in US dollars for one unit.

Checked on 2026-12-29 at the providers' own pages:
https://aistudio.google.com/docs/pricing
https://developers.openai.com/api/docs/pricing
https://platform.claude.com/docs/en/about-claude/pricing
https://bfl.ai/pricing
https://elevenlabs.io/pricing/api
https://deepgram.com/pricing
https://api-dashboard.search.brave.com/documentation/pricing
https://docs.tavily.com/documentation/api-credits
https://exa.ai/blog/best-ai-search-apis
https://docs.voyageai.com/docs/pricing

Free allowances, batch prices, plans and short promotions are not included, except where noted.
`surefoot prices` prints this list.
"""

from __future__ import annotations

import datetime as dt

# One number, or two: the first unit of a call and every further one, both rounded up to whole units.
Rate = float | tuple[float, float]
_K, _M = 1_000, 1_000_000

UNIT_PRICES: dict[str, dict[str, Rate]] = {
    # Images. Gemini bills image tokens; these are the amounts for one image of each size.
    "gemini-nano-banana-3": {"1k image": 0.0336, "2k image": 0.0504, "4k image": 0.1134, "8k image": 0.3402},
    "gemini-nano-banana-2.1": {"1k image": 0.0336, "2k image": 0.0504, "4k image": 0.1134},
    "gemini-3.1-flash-image": {"0.5k image": 0.0448, "1k image": 0.0672, "2k image": 0.1008, "4k image": 0.1512},
    "gemini-3.1-flash-lite-image": {"1k image": 0.0336},
    "gemini-3-pro-image": {"1k image": 0.1344, "2k image": 0.1344, "4k image": 0.24},
    "gemini-2.5-flash-image": {"image": 0.039},
    "gpt-image-2.6-sunburst": {"image token": 30 / _M, "input image token": 8 / _M, "text token": 5 / _M},
    "gpt-image-2.6-flare": {"image token": 30 / _M, "input image token": 8 / _M, "text token": 5 / _M},
    "flux-2-max": {"megapixel": (0.07, 0.03), "reference megapixel": 0.03},
    "flux-2-pro": {"megapixel": (0.03, 0.015), "reference megapixel": 0.015},
    "flux-2-flex": {"megapixel": (0.05, 0.05), "reference megapixel": 0.05},
    "flux-2-klein-9b": {"megapixel": (0.015, 0.002), "reference megapixel": 0.002},
    "flux-2-klein-4b": {"megapixel": (0.014, 0.001), "reference megapixel": 0.001},
    # Prices without the discount that ends on 2026-12-31.
    "flux-3.1-image-fast": {
        "1k image": 0.015, "1.5k image": 0.024, "2k image": 0.04, "2.5k image": 0.066, "3.5k image": 0.089,
        "4k image": 0.11,
    },
    "flux-3.1-image-quality": {
        "1k image": 0.03, "1.5k image": 0.042, "2k image": 0.06, "2.5k image": 0.13, "3.5k image": 0.203,
        "4k image": 0.28,
    },
    "flux-3-image": {"1k image": 0.048, "1.5k image": 0.07, "2k image": 0.1, "4k image": 0.607},
    "flux-3-image-klein": {"1k image": 0.009, "1.5k image": 0.011, "2k image": 0.014, "4k image": 0.036},
    # Video and music
    "gemini-omni-1.2-flash": {
        "360p second": 0.02317, "720p second": 0.0695, "1080p second": 0.10426, "4k second": 0.20851,
    },
    "lyria-4": {"song": 0.1},
    "lyria-3.5": {"song": 0.08},
    "lyria-3-pro-preview": {"song": 0.08},
    "lyria-3-clip-preview": {"song": 0.04},
    "eleven-music": {"minute": 0.15},
    "eleven-text-to-sound-v2": {"minute": 0.12},
    # Text to speech. For Gemini, seconds of the speech that comes out, at 25 tokens per second.
    "gemini-3.8-flash-tts": {"second": 9 * 25 / _M, "text token": 0.5 / _M},
    "gemini-3.8-flash-lite-tts": {"second": 6 * 25 / _M, "text token": 0.5 / _M},
    "gemini-3.1-flash-tts-preview": {"second": 20 * 25 / _M, "text token": 1 / _M},
    "gemini-2.5-pro-preview-tts": {"second": 20 * 25 / _M, "text token": 1 / _M},
    "gemini-2.5-flash-preview-tts": {"second": 10 * 25 / _M, "text token": 0.5 / _M},
    "eleven-v4": {"character": 0.08 / _K},
    "eleven-v4-turbo": {"character": 0.04 / _K},
    "eleven-v3": {"character": 0.08 / _K},
    "eleven-multilingual-v2": {"character": 0.08 / _K},
    "eleven-turbo-v2-5": {"character": 0.04 / _K},
    "eleven-flash-v2-5": {"character": 0.04 / _K},
    "aura-2": {"character": 0.03 / _K},
    "aura-1": {"character": 0.015 / _K},
    # Speech to text
    "gpt-transcribe": {"minute": 0.0045},
    "gpt-live-transcribe": {"minute": 0.017},
    "gpt-realtime-translate": {"minute": 0.034},
    "whisper-1": {"minute": 0.006},
    "groq/whisper-large-v3-turbo": {"hour": 0.04},
    "groq/whisper-large-v3": {"hour": 0.111},
    "mistral/voxtral-mini-latest": {"minute": 0.0035},
    "scribe-v3": {"hour": 0.2},
    "scribe-v3-live": {"hour": 0.22},
    "scribe-v2": {"hour": 0.2},
    "scribe-v2-realtime": {"hour": 0.22},
    # Deepgram shows these as reduced prices without an end date. The usual ones are 0.0077 and 0.0092.
    "nova-3": {"minute": 0.0048},
    "nova-3-multilingual": {"minute": 0.0058},
    # Embeddings and rerankers. Cohere and Jina show no price for one request.
    "gemini-embedding-2": {"token": 0.2 / _M},
    "gemini-embedding-001": {"token": 0.15 / _M},
    "text-embedding-3-small": {"token": 0.02 / _M},
    "text-embedding-3-large": {"token": 0.13 / _M},
    "voyage-4-large": {"token": 0.12 / _M},
    "voyage-4": {"token": 0.06 / _M},
    "voyage-4-lite": {"token": 0.02 / _M},
    "voyage-code-4": {"token": 0.12 / _M},
    "voyage-finance-2": {"token": 0.12 / _M},
    "voyage-law-2": {"token": 0.12 / _M},
    "rerank-3": {"token": 0.05 / _M},
    "rerank-3-lite": {"token": 0.02 / _M},
    # Web search
    "claude-web-search": {"search": 10 / _K},
    "openai-web-search": {"search": 10 / _K},
    "google-search": {"search": 14 / _K},
    "brave-search": {"search": 5 / _K},
    "tavily": {"search": 0.008, "advanced search": 0.016, "credit": 0.008},
    "exa": {"search": 7 / _K, "lite search": 4 / _K},
}  # fmt: skip
# Announced changes: from this day on, the new price counts.
UNIT_CHANGES: dict[str, tuple[dt.date, dict[str, Rate]]] = {
    "gemini-3.8-flash-tts": (dt.date(2027, 1, 1), {"second": 18 * 25 / _M, "text token": 1 / _M}),
    "gemini-3.8-flash-lite-tts": (dt.date(2027, 1, 1), {"second": 12 * 25 / _M, "text token": 1 / _M}),
}


def list_prices(what: str, today: dt.date | None = None) -> dict[str, Rate]:
    """The prices of a model or service by unit. Empty if it is not known."""
    name = what.lower().replace("_", "-")
    if name in UNIT_CHANGES and (today or dt.date.today()) >= UNIT_CHANGES[name][0]:
        return UNIT_CHANGES[name][1]
    return UNIT_PRICES.get(name, {})
