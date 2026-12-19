#!/usr/bin/env python3
"""OpenAI-compatible chat client configured only by caller environment.

OPENAI_API_KEY is required. OPENAI_BASE_URL defaults to the public OpenAI API.
Image input, token limits, timeouts, and bounded request retries are supported.
"""
import os, json, time, base64, urllib.request, urllib.error

def _endpoint(resource):
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    return base.rstrip("/") + "/" + resource


def _key():
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return key


def img_uri(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    ext = "png" if path.lower().endswith(".png") else "jpeg"
    return f"data:image/{ext};base64,{b64}"

# Preserve the default reasoning request for GPT-family models. Callers may
# override supported request fields via chat(extra=...). Other families use
# their endpoint's native defaults.
FAMILY_PARAMS = {
    "claude": {},
    "gpt":    {"reasoning_effort": "high"},
    "kimi":   {},
    "default": {},
}

def family_of(model):
    m = model.lower()
    if "claude" in m: return "claude"
    if "gpt" in m or "o1" in m or "o3" in m or "o4" in m: return "gpt"
    if "kimi" in m: return "kimi"
    return "default"


def effective_reasoning_effort(model, reasoning_effort=None):
    if reasoning_effort is not None:
        return reasoning_effort
    return FAMILY_PARAMS.get(family_of(model), {}).get("reasoning_effort")

def chat(model, messages, max_tokens=65536, timeout=7200, extra=None, max_retries=8):
    """Send an OpenAI-format chat completion request (str or multimodal list content).
    Return text, raw successful-response usage, and request metadata.
    max_retries counts retries after the initial request (8 => at most 9 attempts).
    Requests are identical; never drop reasoning settings or revise a returned program.
    """
    if type(max_retries) is not int or not 0 <= max_retries <= 8:
        raise ValueError("max_retries must be an integer from 0 through 8")
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
    }
    params = dict(FAMILY_PARAMS.get(family_of(model), {}))
    if extra:
        params.update(extra)
    body.update(params)

    last_err = None
    request_started = time.monotonic()
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            _endpoint("chat/completions"),
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {_key()}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read())
            msg = d["choices"][0]["message"]
            text = msg.get("content") or ""
            if isinstance(text, list):
                text = "".join(seg.get("text", "") for seg in text if isinstance(seg, dict))
            usage = d.get("usage", {})
            return text, usage, {"latency_s": round(time.time() - t0, 1), "degraded": False,
                                 "request_attempts": attempt + 1,
                                 "request_wall_s": round(time.monotonic() - request_started, 3),
                                 "effective_reasoning_effort": params.get("reasoning_effort"),
                                 "failed_request_usage": None if attempt else {}}
        except urllib.error.HTTPError as e:
            code = e.code
            # Provider response bodies can contain request data or credentials.
            # Keep the status for diagnostics without copying the response to logs.
            last_err = f"HTTP {code}"
            if code not in (429, 500, 502, 503, 504):
                raise RuntimeError(last_err) from None
        except Exception as e:
            last_err = type(e).__name__  # Do not expose provider payloads or credentials.
        if attempt < max_retries:
            time.sleep(min(2 ** attempt * 5, 60))
    raise RuntimeError(f"chat request failed ({model}, {max_retries + 1} attempts): {last_err}")

def list_models():
    req = urllib.request.Request(
        _endpoint("models"),
        headers={"Authorization": f"Bearer {_key()}"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read())
    return [m["id"] for m in d.get("data", [])]
