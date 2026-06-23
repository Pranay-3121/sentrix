"""
reasoning.py — Token-optimised multi-layer analysis system.

Layers, in priority order for STREAMS (webcam/RTSP/video):
  1. Gemini 2.5 Flash-Lite — primary LLM. Vision capable for images,
                           text-only for streams. ~1200 req/day budget.
  2. Groq (Llama 3.3 70B)  — second LLM. Separate free quota (~900 req/day,
                           30 req/min), very fast inference, text-only.
  3. OpenRouter free      — third LLM. Text-only, shared ~50 req/day pool
                           across many free models — tries a few per call.
  4. Rule engine          — zero tokens, instant, deterministic. Used as
                           the FINAL fallback only if all three LLMs fail
                           (or aren't configured), so streams always still
                           get a risk score / behavior classification even
                           with zero API budget left.

For IMAGES, the rule engine still runs FIRST (cheap, instant) to compute
the numeric risk score / stampede / emotion signals that feed the prompt,
then Gemini → Groq → OpenRouter enrich the text. This is unchanged from
before — images already always call the LLM, so the only change for them
is the extra Groq fallback in the chain.

Every LLM provider has a DAILY BUDGET counter (resets at local midnight)
so the app NEVER hammers an exhausted quota — once a budget is spent it's
skipped without even attempting a request.

Placeholder keys (e.g. "your_gemini_key_here") are detected at import time
and that provider is disabled entirely — no wasted HTTP calls.

TOKEN-SAVING MEASURES (see comments at point of use):
  - Scene-change cache bucket widened (nearest-5 instead of nearest-3) so
    more frames are recognized as "same scene" and skip the LLM call.
  - Stream/image prompts trimmed further.
  - Cooldown/periodic intervals lengthened in app.py (see that file).
"""
import httpx
import base64
import cv2
import os
import json
import random
import statistics
from datetime import datetime, date

# ── Config ────────────────────────────────────────────────────────────────────
_RAW_GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
_RAW_OR_KEY     = os.getenv("OPENROUTER_API_KEY", "")
_RAW_GROQ_KEY   = os.getenv("GROQ_API_KEY", "")

_PLACEHOLDER_MARKERS = ("your_", "xxx", "changeme", "sk-or-v1-your", "gsk_your")


def _is_placeholder(key: str) -> bool:
    if not key or not key.strip():
        return True
    low = key.strip().lower()
    return any(m in low for m in _PLACEHOLDER_MARKERS)


GEMINI_KEY = _RAW_GEMINI_KEY if not _is_placeholder(_RAW_GEMINI_KEY) else ""
OR_KEY     = _RAW_OR_KEY if not _is_placeholder(_RAW_OR_KEY) else ""
GROQ_KEY   = _RAW_GROQ_KEY if not _is_placeholder(_RAW_GROQ_KEY) else ""

# gemini-2.5-flash-lite: fastest, cheapest, 1500/day free, vision capable
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent"

# Groq: OpenAI-compatible endpoint, LPU hardware (very fast), separate free
# quota from Gemini/OpenRouter. llama-3.3-70b-versatile is a solid general
# pick; override via GROQ_MODEL env var if you want a smaller/faster one.
GROQ_URL   = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

OR_URL    = "https://openrouter.ai/api/v1/chat/completions"
# Full pool of known-working free models (checked against OpenRouter's
# live free-models collection). Free model availability rotates day to
# day based on upstream provider capacity, so we keep a longer list and
# only try a few per call (see OR_MAX_TRIES_PER_CALL) — this raises the
# odds that AT LEAST ONE is available without burning through the whole
# shared 50/day free quota on a single analyze_scene() call.
OR_MODELS = [
    "nvidia/nemotron-nano-9b-v2:free",
    "openai/gpt-oss-20b:free",
    "google/gemma-4-26b-a4b-it:free",
    "z-ai/glm-4.5-air:free",
    "nvidia/nemotron-3-nano-30b-a3b:free",
    "qwen/qwen3-8b:free",
    "deepseek/deepseek-chat-v3-0324:free",
    # Added from a live OpenRouter free-models check (mid/late June 2026):
    "google/gemma-4-31b-it:free",            # vision+tools capable
    "meta-llama/llama-3.3-70b-instruct:free", # long-standing, widely available
    "openai/gpt-oss-120b:free",               # larger sibling of gpt-oss-20b
]
# Each fallback attempt = 1 model = 1 request against the shared 50/day
# pool. Cap how many models we try per single analyze_scene() call so one
# bad call can't eat the whole daily budget hunting for an available model.
OR_MAX_TRIES_PER_CALL = 3
OR_SKIP = ["quota", "rate limit", "unavailable for free", "no endpoints",
           "exceeded", "not available", "capacity", "overloaded"]

# Daily budgets — leave headroom below the real provider limits so we never
# actually trigger a 429 (a 429 still costs a request on some providers).
GEMINI_DAILY_BUDGET = int(os.getenv("GEMINI_DAILY_BUDGET", "1200"))   # real cap ~1500
GROQ_DAILY_BUDGET   = int(os.getenv("GROQ_DAILY_BUDGET", "900"))      # real cap ~1000 (model-dependent)
OR_DAILY_BUDGET     = int(os.getenv("OPENROUTER_DAILY_BUDGET", "35")) # real cap ~50

# ── Daily call counters (reset at local midnight) ─────────────────────────────
_budget = {"date": date.today(), "gemini": 0, "groq": 0, "openrouter": 0}


def _reset_budget_if_new_day():
    today = date.today()
    if _budget["date"] != today:
        _budget["date"]       = today
        _budget["gemini"]     = 0
        _budget["groq"]       = 0
        _budget["openrouter"] = 0


def _budget_ok(provider: str, limit: int) -> bool:
    _reset_budget_if_new_day()
    return _budget[provider] < limit


def _budget_spend(provider: str):
    _reset_budget_if_new_day()
    _budget[provider] += 1


# ── Startup banner ────────────────────────────────────────────────────────────
def _startup_banner():
    g = "configured" if GEMINI_KEY else "NOT SET (placeholder/empty)"
    q = "configured" if GROQ_KEY else "NOT SET (placeholder/empty)"
    o = "configured" if OR_KEY else "NOT SET (placeholder/empty)"
    print("=" * 60)
    print(f"[SENTRIX] Gemini API ........ {g}")
    print(f"[SENTRIX] Groq API .......... {q}")
    print(f"[SENTRIX] OpenRouter backup .. {o}")
    print(f"[SENTRIX] Gemini daily budget    : {GEMINI_DAILY_BUDGET} req")
    print(f"[SENTRIX] Groq daily budget      : {GROQ_DAILY_BUDGET} req")
    print(f"[SENTRIX] OpenRouter daily budget: {OR_DAILY_BUDGET} req")
    if not GEMINI_KEY and not GROQ_KEY and not OR_KEY:
        print("[SENTRIX] WARNING: No LLM keys configured — rule-based "
              "analysis only. Add GEMINI_API_KEY/GROQ_API_KEY to .env "
              "for AI analysis.")
    print("=" * 60)


_startup_banner()


def get_llm_status() -> dict:
    """Zero-token diagnostic — used by /api/llm_status."""
    _reset_budget_if_new_day()
    return {
        "gemini": {
            "configured": bool(GEMINI_KEY),
            "calls_today": _budget["gemini"],
            "daily_budget": GEMINI_DAILY_BUDGET,
            "available": bool(GEMINI_KEY) and _budget_ok("gemini", GEMINI_DAILY_BUDGET),
        },
        "groq": {
            "configured": bool(GROQ_KEY),
            "calls_today": _budget["groq"],
            "daily_budget": GROQ_DAILY_BUDGET,
            "available": bool(GROQ_KEY) and _budget_ok("groq", GROQ_DAILY_BUDGET),
        },
        "openrouter": {
            "configured": bool(OR_KEY),
            "calls_today": _budget["openrouter"],
            "daily_budget": OR_DAILY_BUDGET,
            "available": bool(OR_KEY) and _budget_ok("openrouter", OR_DAILY_BUDGET),
        },
        "rule_engine": {"available": True},
    }


# ── Helpers ───────────────────────────────────────────────────────────────────
def _encode(frame, w=384, h=216, q=60) -> str:
    """
    Compress frame for vision calls. 384x216 keeps Gemini's image
    tokenizer to a single ~258-token tile (anything <=384px per side).
    """
    _, buf = cv2.imencode(".jpg", cv2.resize(frame, (w, h)),
                          [cv2.IMWRITE_JPEG_QUALITY, q])
    return base64.b64encode(buf).decode("utf-8")


def _parse(text: str) -> dict:
    """Extract JSON from model response."""
    text = text.strip()
    if "<think>" in text:
        end  = text.find("</think>")
        text = text[end + 8:].strip() if end >= 0 else text
    text = text.replace("```json", "").replace("```", "").strip()
    s = text.find("{")
    e = text.rfind("}") + 1
    if s >= 0 and e > s:
        return json.loads(text[s:e])
    raise ValueError(f"No JSON: {text[:60]}")


# ── Gemini call ───────────────────────────────────────────────────────────────
def _gemini(prompt: str, img_b64: str = None, max_tokens: int = 200) -> str | None:
    if not GEMINI_KEY:
        return None
    if not _budget_ok("gemini", GEMINI_DAILY_BUDGET):
        print("[Gemini] Daily budget reached — skipping")
        return None

    parts = []
    if img_b64:
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img_b64}})
    parts.append({"text": prompt})

    try:
        _budget_spend("gemini")
        r = httpx.post(
            f"{GEMINI_URL}?key={GEMINI_KEY}",
            json={"contents": [{"parts": parts}],
                  "generationConfig": {"maxOutputTokens": max_tokens,
                                       "temperature": 0.1}},
            timeout=20
        )
        if r.status_code != 200:
            print(f"[Gemini] HTTP {r.status_code}: {r.text[:300]}")
            return None

        d = r.json()
        if "error" in d:
            print(f"[Gemini] API error: {d['error'].get('message','')[:150]}")
            return None

        candidates = d.get("candidates")
        if not candidates:
            print(f"[Gemini] No candidates — full response: {d}")
            return None

        cand = candidates[0]
        finish = cand.get("finishReason", "")
        content = cand.get("content", {})
        parts_out = content.get("parts", [])

        if not parts_out:
            print(f"[Gemini] Empty parts (finishReason={finish}) — "
                  f"likely safety block. Candidate: {cand}")
            return None

        text = parts_out[0].get("text", "")
        if not text:
            print(f"[Gemini] No text field in part: {parts_out[0]}")
            return None

        return text.strip()

    except Exception as e:
        print(f"[Gemini] Exception: {type(e).__name__}: {e}")
        return None


# ── Groq call (OpenAI-compatible, fast LPU inference) ─────────────────────────
def _groq(prompt: str, max_tokens: int = 150) -> str | None:
    """
    Groq free tier: separate quota pool from Gemini/OpenRouter, very fast
    inference. Text-only here (no vision support wired up — Groq's free
    vision models are limited, and the existing Gemini/image path already
    covers vision needs for uploads).
    """
    if not GROQ_KEY:
        return None
    if not _budget_ok("groq", GROQ_DAILY_BUDGET):
        print("[Groq] Daily budget reached — skipping")
        return None

    system_msg = {
        "role": "system",
        "content": (
            "You are a JSON API endpoint. Respond with ONLY a valid JSON "
            "object. No explanation, no markdown, nothing else."
        )
    }

    try:
        _budget_spend("groq")
        r = httpx.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {GROQ_KEY}",
                     "Content-Type": "application/json"},
            json={"model": GROQ_MODEL, "max_tokens": max_tokens,
                  "temperature": 0.1,
                  "messages": [system_msg, {"role": "user", "content": prompt}]},
            timeout=15
        )
        if r.status_code != 200:
            print(f"[Groq] HTTP {r.status_code}: {r.text[:200]}")
            return None
        d = r.json()
        if "error" in d:
            print(f"[Groq] API error: {d['error'].get('message','')[:150]}")
            return None
        choices = d.get("choices")
        if not choices:
            print(f"[Groq] No choices in response: {d}")
            return None
        # FIX: defensive — a model can return an empty/None content field
        # (seen in the wild on free OpenRouter models with the same shape);
        # guard here too since Groq is OpenAI-compatible and could hit the
        # same edge case.
        content = choices[0].get("message", {}).get("content")
        if not content:
            print("[Groq] Empty content in response")
            return None
        print(f"[Groq] {GROQ_MODEL} responded OK")
        return content.strip()
    except Exception as e:
        print(f"[Groq] Exception: {type(e).__name__}: {e}")
        return None


# ── OpenRouter fallback (text-only, tightly budgeted) ─────────────────────────
def _openrouter(prompt: str, max_tokens: int = 150) -> str | None:
    if not OR_KEY:
        return None
    if not _budget_ok("openrouter", OR_DAILY_BUDGET):
        print("[OR] Daily budget reached — skipping")
        return None

    system_msg = {
        "role": "system",
        "content": (
            "You are a JSON API endpoint. "
            "You MUST respond with ONLY a valid JSON object. "
            "No explanation, no markdown, no text before or after the JSON. "
            "Your entire response must be parseable by json.loads()."
        )
    }

    # Rotate the starting point each call instead of always hammering the
    # same first model — spreads load across the pool so a single
    # overloaded model doesn't always eat the first (often only affordable)
    # attempt. Only try up to OR_MAX_TRIES_PER_CALL models per call.
    models_to_try = OR_MODELS.copy()
    random.shuffle(models_to_try)
    models_to_try = models_to_try[:OR_MAX_TRIES_PER_CALL]

    for model in models_to_try:
        if not _budget_ok("openrouter", OR_DAILY_BUDGET):
            break
        try:
            _budget_spend("openrouter")
            r = httpx.post(
                OR_URL,
                headers={"Authorization": f"Bearer {OR_KEY}",
                         "Content-Type": "application/json",
                         "HTTP-Referer": "http://localhost:5000",
                         "X-Title": "SENTRIX"},
                json={"model": model, "max_tokens": max_tokens,
                      "messages": [
                          system_msg,
                          {"role": "user", "content": prompt}
                      ]},
                timeout=15
            )
            d = r.json()
            if "error" in d:
                msg = d["error"].get("message", "")
                if any(p in msg.lower() for p in OR_SKIP):
                    print(f"[OR] {model[:40]} skipped: {msg[:40]}")
                    continue
            if "choices" in d:
                # FIX: a model can return choices=[...] with an empty/None
                # content field instead of erroring — this previously
                # crashed with "'NoneType' object has no attribute
                # 'strip'" and killed the whole fallback loop instead of
                # just moving to the next model.
                content = d["choices"][0].get("message", {}).get("content")
                if not content:
                    print(f"[OR] {model[:40]} returned empty content, skipping")
                    continue
                print(f"[OR] {model[:40]} responded OK")
                return content.strip()
        except Exception as e:
            print(f"[OR] {model[:40]} {e}")
            continue
    return None


# ── Unified LLM chain ─────────────────────────────────────────────────────────
def _llm_chain(prompt: str, img_b64: str = None, max_tokens: int = 150) -> tuple[str | None, str | None]:
    """
    Tries Gemini -> Groq -> OpenRouter in order, returns (raw_text, source)
    for whichever succeeds first, or (None, None) if all fail / unconfigured.
    Groq is text-only (no img_b64 support), so image calls that fall
    through Gemini go straight to OpenRouter's text-only path with the
    same prompt (image context is lost for that hop, same as before).
    """
    raw = _gemini(prompt, img_b64=img_b64, max_tokens=max_tokens)
    if raw:
        return raw, ("gemini-vision" if img_b64 else "gemini-text")

    raw = _groq(prompt, max_tokens=max_tokens)
    if raw:
        return raw, "groq-text"

    raw = _openrouter(prompt, max_tokens)
    if raw:
        return raw, "openrouter-text"

    return None, None


# ── Signal computation ────────────────────────────────────────────────────────
def _trend(h):
    if len(h) < 4: return "stable"
    r = h[-4:]
    if r[-1] > r[0] * 1.3: return "increasing"
    if r[-1] < r[0] * 0.7: return "decreasing"
    return "stable"

def _velocity(h):
    if len(h) < 6: return 0.0
    r = h[-6:]
    return round((r[-1] - r[0]) / (len(r) * 0.2), 1)

def _volatility(h):
    if len(h) < 5: return 0.0
    r = h[-10:]
    return round(statistics.stdev(r), 1) if len(r) > 1 else 0.0

def _acceleration(h):
    if len(h) < 10: return 0.0
    return round(_velocity(h[-6:]) - _velocity(h[-10:-4]), 1)

def _stability(h):
    if len(h) < 8: return "unknown"
    v = _volatility(h)
    if v < 1:   return "very_stable"
    if v < 2.5: return "stable"
    if v < 5:   return "unstable"
    return "chaotic"

def _emotion(vel, vol, acc, density, is_anomaly, dwell_avg):
    if acc > 3.0 and vel > 2.0:       return "Panic",    "High",   "Rapid acceleration — possible panic"
    if vel > 3.0 and vol > 6:         return "Panic",    "Medium", "Chaotic high-speed movement"
    if vol > 5 and density in ("High","Critical"): return "Agitated","High","Erratic dense crowd"
    if vol > 3 and is_anomaly:         return "Agitated", "Medium", "Unstable crowd"
    if vel > 1.5 and vol > 3:          return "Excited",  "Medium", "Active movement"
    if dwell_avg > 120 and abs(vel)<.3:return "Idle",     "High",   "Extended loitering"
    if vel < -2.0:                     return "Fearful",  "Medium", "Rapid dispersal"
    if vel > 1.5 and vol < 2:          return "Engaged",  "Medium", "Orderly gathering"
    if vol < 1.5 and abs(vel) < .5:    return "Calm",     "High",   "Normal relaxed activity"
    return "Neutral", "Low", "Normal activity"

def _stampede(vel, acc, density, vol):
    if density not in ("High","Critical"): return False, "None", ""
    s = (3 if vel>2 else 0) + (3 if acc>2 else 0) + (2 if vol>5 else 0) + (2 if density=="Critical" else 0)
    if s >= 7: return True, "Critical", "Critical stampede risk"
    if s >= 5: return True, "High",     "High stampede risk"
    if s >= 3: return True, "Moderate", "Monitor for stampede"
    return False, "None", ""

def _time_ctx(hour):
    if hour < 5:   return 20, "Late night"
    if hour < 7:   return 5,  "Early morning"
    if hour < 9:   return 0,  "Morning rush"
    if hour < 17:  return 0,  "Business hours"
    if hour < 20:  return 0,  "Evening rush"
    if hour < 22:  return 5,  "Evening"
    return 15, "Night"


# ── Rule engine ───────────────────────────────────────────────────────────────
def rule_engine(count: int, density: str, is_anomaly: bool,
                anomaly_msg: str = None, history: list = None,
                zone_alerts: list = None, dwell_times: list = None) -> dict:
    """
    Multi-signal deterministic analysis. Zero tokens. Always instant.
    """
    h   = history or []
    z   = zone_alerts or []
    dt  = dwell_times or []
    now = datetime.now()
    anomalies  = []
    risk_score = 0

    vel  = _velocity(h)
    vol  = _volatility(h)
    acc  = _acceleration(h)
    stab = _stability(h)
    trend = _trend(h)
    da   = sum(dt)/len(dt) if dt else 0.0
    dm   = max(dt) if dt else 0.0
    tr, td = _time_ctx(now.hour)
    emo, emo_c, emo_d = _emotion(vel, vol, acc, density, is_anomaly, da)
    sr, sl, sm        = _stampede(vel, acc, density, vol)

    # Score
    risk_score += {"Low":0,"Medium":20,"High":45,"Critical":70}.get(density, 0)
    if vel > 3:    risk_score += 20; anomalies.append(f"Rapid growth +{vel} p/s")
    elif vel > 1.5:risk_score += 10; anomalies.append(f"Fast growth +{vel} p/s")
    elif vel < -2.5:risk_score+=15;  anomalies.append(f"Rapid dispersal {vel} p/s")
    if acc > 2:    risk_score += 20; anomalies.append("Sudden acceleration")
    elif acc > 1:  risk_score += 10
    if vol > 6:    risk_score += 15; anomalies.append(f"Highly erratic (σ={vol})")
    elif vol > 3:  risk_score += 8
    if is_anomaly and anomaly_msg: risk_score+=25; anomalies.append(anomaly_msg)
    if sr:
        risk_score += {"Critical":30,"High":20,"Moderate":10}.get(sl,0)
        anomalies.append(sm)
    for zn in z:
        risk_score += 25; anomalies.append(f"Zone breach: {zn}")
    ld = [d for d in dt if d > 120]
    if ld:
        risk_score += min(15, len(ld)*5)
        anomalies.append(f"{len(ld)} loitering ({int(dm//60)}+ min)")
    risk_score += tr
    if tr >= 15 and count > 0: anomalies.append(td)
    if count == 0 and len(h) >= 5 and max(h[-5:]) > 10:
        risk_score += 25; anomalies.append("Sudden crowd disappearance")
    if len(h) >= 10:
        sus = sum(1 for x in h[-10:] if x > 15)
        if sus >= 8: risk_score+=12; anomalies.append(f"Sustained high density {sus*2}s")
    emo_risk = {"Panic":30,"Agitated":20,"Fearful":15,"Excited":5}.get(emo, 0)
    risk_score = min(risk_score + emo_risk, 100)

    if risk_score >= 80:   risk = "Critical"
    elif risk_score >= 60: risk = "High Risk"
    elif risk_score >= 35: risk = "Moderate Risk"
    elif risk_score >= 15: risk = "Low Risk"
    else:                  risk = "Safe"

    if emo in ("Panic","Agitated") or (sr and sl in ("Critical","High")) or z:
        beh = "Chaotic"
    elif vel > 1.5: beh = "Gathering"
    elif vel < -1.5:beh = "Dispersing"
    elif stab == "very_stable" and abs(vel) < .3: beh = "Stationary"
    else:           beh = "Normal"

    noun  = "person" if count == 1 else "people"
    parts = [f"{count} {noun}"]
    if emo not in ("Neutral","Calm"): parts.append(f"crowd {emo.lower()}")
    if sr:  parts.append(f"⚠ {sm}")
    if z:   parts.append(f"breach in {', '.join(z)}")
    if ld:  parts.append(f"{len(ld)} loitering")
    if tr >= 15: parts.append(td.lower())
    summary = ", ".join(parts) + f". {density} density, {beh.lower()}."
    if anomalies and risk_score >= 35: summary = f"⚠ {summary}"

    if sr and sl == "Critical": action = "IMMEDIATE — critical stampede risk"
    elif risk_score >= 80:      action = "Dispatch security immediately"
    elif risk_score >= 60:      action = "Alert security now"
    elif risk_score >= 35:      action = "Increase monitoring"
    elif risk_score >= 15:      action = "Continue monitoring"
    else:                       action = "No action needed"

    return {
        "scene_summary":      summary,
        "crowd_behavior":     beh,
        "risk_level":         risk,
        "anomalies_observed": anomalies[:5],
        "recommended_action": action,
        "confidence":         "High" if len(h) >= 8 else "Medium",
        "risk_score":         risk_score,
        "emotion":            emo,
        "emotion_confidence": emo_c,
        "emotion_desc":       emo_d,
        "stampede_risk":      sl if sr else "None",
        "crowd_stability":    stab,
        "velocity":           vel,
        "source":             "rule-based"
    }


# ── Ultra-compact prompts (minimum tokens) ────────────────────────────────────
# Stream schema: ~25 tokens output (trimmed further for token savings)
_S = ('{"s":"3-4 clause descriptive summary: who/how many, what they appear to be doing, '
      'movement pattern, any notable behavior or context","b":"Normal|Gathering|Dispersing|Stationary|Chaotic",'
      '"r":"Safe|Low Risk|Moderate Risk|High Risk|Critical","a":"specific recommended action"}')
# Image schema: ~55 tokens output. "t" = threat field — explicitly asks
# the vision model to flag visible weapons or physical violence/fighting.
# This only works for IMAGE uploads (the only path that actually sends
# pixel data to the LLM — stream prompts are text-only summaries of
# YOLO's people-count, so they have no visual signal to detect this from).
# Honest scope note: this is vision-LLM judgment on a single still frame,
# not a trained weapon-detection model — treat it as a best-effort flag to
# surface for human review, not a certified detector.
_I = ('{"s":"3-4 clause descriptive summary: who/how many, what they appear to be doing, '
      'setting/environment, body language or notable objects/context","b":"Normal|Gathering|Dispersing|Stationary|Chaotic",'
      '"r":"Safe|Low Risk|Moderate Risk|High Risk|Critical","a":"specific recommended action",'
      '"n":<int|null>,"t":"none|weapon|fight|both"}')

_THREAT_LABELS = {
    "weapon": "⚠ Possible weapon visible",
    "fight":  "⚠ Possible physical altercation",
    "both":   "⚠ Possible weapon AND altercation",
}

_KEY_MAP = {"s": "scene_summary", "b": "crowd_behavior", "r": "risk_level",
            "a": "recommended_action", "e": "environmental_notes",
            "n": "crowd_count_estimate", "t": "threat_flag"}


def _unpack(d: dict) -> dict:
    """Expand compact single-char keys to full field names."""
    return {_KEY_MAP.get(k, k): v for k, v in d.items()}


def _stream_prompt(count, density, is_anomaly, anomaly_msg, history, rule) -> str:
    """~35 token prompt for stream/cam/RTSP — rule engine signals included
    inline so even if the LLM is the ONLY source (rule engine used merely
    as final fallback now), the model has the same context to work with.

    KNOWN LIMITATION / FUTURE WORK: this prompt is TEXT-ONLY — it sends
    YOLO's people-count/density/velocity numbers, but never the actual
    frame pixels. This means video/webcam/RTSP analysis has NO visual
    awareness of scene content (weapons, fighting, objects, etc.) — only
    _image_prompt() (used for single-image uploads) actually sends pixel
    data to the LLM, which is why the threat_flag check (_I schema) only
    works there. Extending threat detection to live video would require
    periodically sampling a frame and routing it through the same vision
    pipeline as image uploads — deferred for now to avoid destabilizing a
    working pipeline this close to submission. This is a real, known gap,
    not an oversight — flagged here for anyone (including future-me)
    picking this project back up."""
    alert = f"ALERT:{anomaly_msg}." if is_anomaly and anomaly_msg else ""
    emo   = rule.get("emotion", "")
    vel   = rule.get("velocity", 0)
    emo_s = f",{emo}" if emo and emo not in ("Neutral", "Unknown") else ""
    return f"JSON ONLY.CCTV:{count}p,{density},{_trend(history)},v{vel:+.1f}{emo_s}.{alert}{_S}"


def _image_prompt(count, density, is_anomaly, anomaly_msg, rule) -> str:
    """~55 token prompt for images — image carries most of the information.
    Explicitly asks the model to check for visible weapons or physical
    violence, since this is the only path where pixel data actually
    reaches the LLM (see _I schema comment for scope/honesty caveat)."""
    alert = f"ALERT:{anomaly_msg}." if is_anomaly and anomaly_msg else ""
    emo   = rule.get("emotion", "")
    cnt_s = f"{count}p" if count > 0 else "0p(estimate→n)"
    emo_s = f"Emo:{emo}." if emo and emo not in ("Neutral", "Unknown") else ""
    return (f"JSON ONLY.CCTV img:{cnt_s},{density}.{alert}{emo_s}"
            f"Check for visible weapons(gun/knife) or physical fighting.{_I}")


# ── Scene cache — skip LLM when nothing meaningful changed ────────────────────
_scene_cache: dict = {}   # stream_id → scene_key tuple


def _scene_key(count: int, density: str, is_anomaly: bool) -> tuple:
    # TOKEN-SAVING: widened bucket from nearest-3 to nearest-5. A coarser
    # bucket means more frames are classified as "the same scene" as the
    # last analyzed one, so fewer LLM calls fire for minor count noise
    # (e.g. YOLO flickering between 11/12/13 people no longer looks like
    # 3 different "changed" states).
    return (round(count / 5) * 5, density, is_anomaly)


def _scene_changed(stream_id: str, count: int, density: str,
                   is_anomaly: bool) -> bool:
    """True only when scene meaningfully changed — avoids duplicate LLM calls."""
    key = _scene_key(count, density, is_anomaly)
    if _scene_cache.get(stream_id) != key:
        _scene_cache[stream_id] = key
        return True
    return False


# ── Main analyze ──────────────────────────────────────────────────────────────
def analyze_scene(frame, count: int, density: str, is_anomaly: bool,
                  anomaly_msg: str = None, source_type: str = "stream",
                  history: list = None, zone_alerts: list = None,
                  dwell_times: list = None, allow_llm: bool = True,
                  stream_id: str = "default") -> dict:
    """
    STREAMS (webcam/RTSP/video): tries the LLM chain (Gemini -> Groq ->
    OpenRouter) FIRST. The rule engine still runs (it's free and instant,
    and several of its numeric signals — risk_score, stampede_risk,
    emotion, velocity — aren't things an LLM computes reliably from a
    short text prompt), but its TEXT fields (scene_summary,
    recommended_action) are only used as the final fallback if every LLM
    in the chain fails or is unconfigured.

    IMAGES: unchanged behavior — rule engine computes signals first, feeds
    them into the prompt, then Gemini -> Groq -> OpenRouter enrich the text
    (images already always called the LLM before this change; the only
    difference now is Groq sits in the middle of that chain too).

    allow_llm=False  → returns rule-based result immediately, NO API call
                        at all (not even a budget-check ping). Use this for
                        routine/calm updates where the rule engine already
                        gives a confident answer.
    """
    history = history or []

    # Rule engine always computes (free, instant) — needed for risk_score /
    # stampede / emotion regardless of which path text comes from.
    rule = rule_engine(count, density, is_anomaly, anomaly_msg,
                       history=history, zone_alerts=zone_alerts,
                       dwell_times=dwell_times)

    if not allow_llm:
        rule["source"] = "rule-based"
        return _finalize(rule, count, density)

    raw = llm_source = None

    if source_type == "image" and frame is not None:
        # Images always call the LLM chain — visual context matters.
        prompt  = _image_prompt(count, density, is_anomaly, anomaly_msg, rule)
        img_b64 = _encode(frame, 320, 180, 55)
        raw, llm_source = _llm_chain(prompt, img_b64=img_b64, max_tokens=190)
    else:
        # Streams: skip the LLM call entirely if the scene hasn't
        # meaningfully changed since the last analysis (token-saving cache,
        # now keyed by the real stream_id, bucket widened to nearest-5).
        if not _scene_changed(stream_id, count, density, is_anomaly) and not is_anomaly:
            rule["source"] = "rule-based(cached)"
            return _finalize(rule, count, density)

        prompt = _stream_prompt(count, density, is_anomaly, anomaly_msg, history, rule)
        raw, llm_source = _llm_chain(prompt, max_tokens=130)

    final = dict(rule)
    if raw:
        try:
            llm_raw = _parse(raw)
            llm     = _unpack(llm_raw)
            if llm.get("scene_summary") and len(llm["scene_summary"]) > 10:
                final["scene_summary"] = llm["scene_summary"]
            if llm.get("recommended_action") and len(llm.get("recommended_action","")) > 5:
                final["recommended_action"] = llm["recommended_action"]
            if llm.get("environmental_notes"):
                final["environmental_notes"] = llm["environmental_notes"]
            if llm.get("crowd_count_estimate"):
                final["crowd_count_estimate"] = llm["crowd_count_estimate"]

            # Threat flag (image uploads only — see _I schema comment for
            # scope/honesty caveat: vision-LLM best-effort judgment on a
            # single frame, not a certified weapon-detection model).
            threat = llm.get("threat_flag", "none")
            if threat and threat != "none" and threat in _THREAT_LABELS:
                final["threat_flag"]    = threat
                final["risk_level"]     = "Critical"
                final["recommended_action"] = "IMMEDIATE — possible weapon/violence detected, alert security/authorities"
                final["anomalies_observed"] = (
                    [_THREAT_LABELS[threat]] + final.get("anomalies_observed", [])
                )[:5]

            final["source"] = f"llm:{llm_source}"
            print(f"[Analysis] LLM-led via {llm_source}")
        except Exception as e:
            # LLM responded but couldn't be parsed — we still have the
            # rule engine's numbers/text as a safety net, so nothing is
            # lost, just no LLM-derived text this cycle.
            final["source"] = "rule-based(llm-parse-failed)"
            print(f"[Analysis] LLM parse error: {e} | raw: {raw[:80]}")
    else:
        # All LLMs failed or unconfigured — pure rule-based fallback.
        final["source"] = "rule-based(all-llm-failed)"
        print("[Analysis] All LLMs unavailable — rule-based only")

    return _finalize(final, count, density)


def quick_alert_reasoning(count: int, density: str, anomaly_msg: str) -> str:
    """~15 token prompt, 40 token response — minimum viable alert.
    Also tries the full LLM chain (Gemini -> Groq -> OpenRouter)."""
    prompt = f"JSON ONLY. 1-sentence security alert: {anomaly_msg},{count}p,{density}."
    raw, _ = _llm_chain(prompt, max_tokens=40)
    if raw:
        return raw.strip()
    return f"Alert: {anomaly_msg} — {count} people, {density} density."


def _finalize(r: dict, count: int, density: str) -> dict:
    r.setdefault("scene_summary",       "No summary")
    r.setdefault("crowd_behavior",      "Unknown")
    r.setdefault("risk_level",          "Unknown")
    r.setdefault("recommended_action",  "Manual check")
    r.setdefault("confidence",          "Medium")
    r.setdefault("anomalies_observed",  [])
    r.setdefault("source",              "unknown")
    r.setdefault("emotion",             "Unknown")
    r.setdefault("stampede_risk",       "None")
    r.setdefault("environmental_notes", "")
    r.setdefault("crowd_count_estimate", None)
    r.setdefault("threat_flag",          "none")
    r["timestamp"]    = datetime.now().strftime("%H:%M:%S")
    r["people_count"] = count
    r["density"]      = density
    return r