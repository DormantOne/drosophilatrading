"""
File: llm.py
Role: Cognitive fovea — the LLM as a focused reasoning layer that SURFS the KG.
      Multi-stage queries, structured reasoning packages, dream-time cognition.
      The autonomic system runs without it; the LLM improves decisions, not enables them.
Depends on: requests, json, re, time, config.py, kg.py
Used by: runtime.py, dreamer.py, executive.py
Writes persistent state: no (decisions stored by kg.py)
Calls LLM: YES (Ollama or OpenAI-compatible API)
Must preserve:
- autonomic system continues if LLM is down
- LLM sees pre-digested KG context, never raw prices
- foveal trust score tracks whether LLM adds value
- multi-stage queries let LLM steer KG exploration
"""

from __future__ import annotations

import json
import re
import time
import traceback
from typing import Any

import requests

from config import (
    OLLAMA_URL, OLLAMA_MODEL, LLM_TIMEOUT, LLM_TEMPERATURE, TOP_N,
    LLM_BACKEND, LLM_MAX_RETRIES, LLM_RETRY_BACKOFF,
    OPENAI_API_KEY, OPENAI_MODEL, OPENAI_API_URL,
)

# ── Foveal state ──
foveal_stats = {
    "calls": 0,
    "errors": 0,
    "last_error": None,
    "available": None,
    "trust_score": 0.5,
    "foveal_alpha_sum": 0.0,
    "foveal_decisions": 0,
    "autonomic_decisions": 0,
    "last_reasoning": "",
    "last_call_ms": 0,
    "retries_total": 0,
    "backend": LLM_BACKEND,
}

# ── Foveal session history (for UI introspection) ──
_MAX_HISTORY = 50
foveal_history: list[dict] = []


def _record_session(reasoning: str, adjustments: dict, confidence: float,
                     stages: int, prompt_excerpt: str = "",
                     raw_response: str = "") -> None:
    foveal_history.append({
        "ts": time.time(),
        "reasoning": reasoning,
        "adjustments": adjustments,
        "confidence": confidence,
        "stages": stages,
        "prompt_excerpt": prompt_excerpt[:600],
        "raw_response": raw_response[:2000],
    })
    if len(foveal_history) > _MAX_HISTORY:
        del foveal_history[0]


# ═══════════════════════════════════════════════════════════════
# LLM BACKENDS
# ═══════════════════════════════════════════════════════════════

def _call_ollama_raw(prompt: str, system: str, temperature: float,
                      max_tokens: int = 2500) -> str:
    """Single Ollama attempt. Raises on failure."""
    r = requests.post(f"{OLLAMA_URL}/api/generate", json={
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": 8192,
        },
    }, timeout=LLM_TIMEOUT)
    r.raise_for_status()
    return r.json().get("response", "")


def _call_openai_raw(prompt: str, system: str, temperature: float,
                      max_tokens: int = 3000) -> str:
    """Single OpenAI API attempt. Raises on failure.

    Works with: OpenAI, Azure OpenAI, OpenRouter, Together,
    or any OpenAI-compatible endpoint (set OPENAI_API_URL).
    """
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY not set. Run:\n"
            "  export OPENAI_API_KEY='sk-your-key-here'\n"
            "then restart Mycelium."
        )
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENAI_API_KEY}",
    }
    body = {
        "model": OPENAI_MODEL,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }
    r = requests.post(OPENAI_API_URL, headers=headers, json=body,
                       timeout=LLM_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    choices = data.get("choices", [])
    if not choices:
        raise ValueError(f"OpenAI returned no choices: {data}")
    return choices[0].get("message", {}).get("content", "")


# ═══════════════════════════════════════════════════════════════
# UNIFIED CALLER WITH RETRY
# ═══════════════════════════════════════════════════════════════

def _call_llm(prompt: str,
              system: str = "You are a crypto portfolio analyst. Always use [[TAG]]...[[/TAG]] delimiters in your response.",
              temperature: float | None = None,
              max_tokens: int | None = None) -> str | None:
    """Call LLM with retry + exponential backoff.

    Retries on: timeout, connection error, 429 rate limit, 5xx server errors.
    Does NOT retry on: 401 auth, 400 bad request, missing API key.
    Returns response text or None.
    """
    temp = temperature or LLM_TEMPERATURE
    backend = LLM_BACKEND

    if backend == "openai":
        caller = _call_openai_raw
        mtok = max_tokens or 3000
    else:
        caller = _call_ollama_raw
        mtok = max_tokens or 2500

    last_err = None
    for attempt in range(LLM_MAX_RETRIES):
        try:
            t0 = time.time()
            resp = caller(prompt, system, temp, mtok)
            elapsed_ms = int((time.time() - t0) * 1000)

            foveal_stats["available"] = True
            foveal_stats["calls"] += 1
            foveal_stats["last_call_ms"] = elapsed_ms
            foveal_stats["backend"] = backend
            if attempt > 0:
                foveal_stats["retries_total"] += attempt
                print(f"[fovea] succeeded on attempt {attempt + 1}")
            return resp

        except ValueError as e:
            # Config errors (missing key) — don't retry
            foveal_stats["available"] = False
            foveal_stats["last_error"] = str(e)
            foveal_stats["errors"] += 1
            print(f"[fovea] config error: {e}")
            return None

        except requests.exceptions.Timeout:
            last_err = f"timeout after {LLM_TIMEOUT}s (attempt {attempt+1}/{LLM_MAX_RETRIES})"
            wait = LLM_RETRY_BACKOFF ** attempt
            print(f"[fovea] {last_err}, retrying in {wait:.1f}s...")
            time.sleep(wait)

        except requests.exceptions.ConnectionError as e:
            last_err = f"connection error (attempt {attempt+1}/{LLM_MAX_RETRIES})"
            wait = LLM_RETRY_BACKOFF ** attempt
            print(f"[fovea] {last_err}, retrying in {wait:.1f}s...")
            time.sleep(wait)

        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else 0
            if status == 401:
                foveal_stats["available"] = False
                foveal_stats["last_error"] = "auth failed (401) — check API key"
                foveal_stats["errors"] += 1
                print("[fovea] 401 — check your API key")
                return None
            elif status == 429:
                wait = LLM_RETRY_BACKOFF ** (attempt + 1) * 2
                last_err = f"rate limited (429), waiting {wait:.1f}s"
                print(f"[fovea] {last_err}")
                time.sleep(wait)
            elif status >= 500:
                wait = LLM_RETRY_BACKOFF ** attempt
                last_err = f"server error ({status})"
                print(f"[fovea] {last_err}, retrying in {wait:.1f}s...")
                time.sleep(wait)
            else:
                foveal_stats["available"] = False
                foveal_stats["last_error"] = f"HTTP {status}: {e}"
                foveal_stats["errors"] += 1
                return None

        except Exception as e:
            foveal_stats["last_error"] = f"unexpected: {e}"
            foveal_stats["errors"] += 1
            traceback.print_exc()
            return None

    # All retries exhausted
    foveal_stats["available"] = False
    foveal_stats["last_error"] = f"all {LLM_MAX_RETRIES} attempts failed: {last_err}"
    foveal_stats["errors"] += 1
    print(f"[fovea] exhausted retries: {last_err}")
    return None


# Legacy alias
_call_ollama = _call_llm


# ═══════════════════════════════════════════════════════════════
# TEST HARNESS — /api/llm_test or shell
# ═══════════════════════════════════════════════════════════════

def test_llm_connection(backend_override: str | None = None) -> dict:
    """Test LLM connectivity and structured-output parsing.

    Usage from shell:
        from llm import test_llm_connection
        print(test_llm_connection())          # test current backend
        print(test_llm_connection("openai"))  # test openai specifically

    Or hit GET /api/llm_test?backend=openai
    """
    test_backend = backend_override or LLM_BACKEND

    result = {
        "backend": test_backend,
        "model": OPENAI_MODEL if test_backend == "openai" else OLLAMA_MODEL,
        "api_url": OPENAI_API_URL if test_backend == "openai" else OLLAMA_URL,
        "api_key_set": bool(OPENAI_API_KEY) if test_backend == "openai" else "(n/a — local)",
        "timeout_s": LLM_TIMEOUT,
        "max_retries": LLM_MAX_RETRIES,
    }

    test_prompt = (
        "This is a connectivity test. Respond EXACTLY in this format, nothing else:\n\n"
        "[[REASONING]]\n"
        "Connection test successful. The LLM fovea is online.\n"
        "[[/REASONING]]\n"
        "[[ADJUSTMENTS]]\n"
        '{"bitcoin": 0.01}\n'
        "[[/ADJUSTMENTS]]\n"
        "[[CONFIDENCE]]\n"
        "0.99\n"
        "[[/CONFIDENCE]]"
    )
    system = "You are a test responder. Follow the format exactly. Use [[TAG]]...[[/TAG]] delimiters."

    t0 = time.time()
    try:
        if test_backend == "openai":
            resp = _call_openai_raw(test_prompt, system, 0.0, 300)
        else:
            resp = _call_ollama_raw(test_prompt, system, 0.0, 300)

        elapsed = time.time() - t0
        parsed = _parse_assessment(resp)

        result["success"] = True
        result["latency_ms"] = int(elapsed * 1000)
        result["response_preview"] = resp[:500] if resp else "(empty)"
        result["parse_test"] = {
            "reasoning_found": bool(parsed.get("reasoning") and not parsed["reasoning"].startswith("[raw]")),
            "adjustments_found": bool(parsed.get("adjustments")),
            "confidence_found": parsed.get("confidence", 0) > 0.5,
            "reasoning": parsed.get("reasoning", "")[:200],
            "adjustments": parsed.get("adjustments", {}),
            "confidence": parsed.get("confidence", 0),
        }
        all_ok = all([
            result["parse_test"]["reasoning_found"],
            result["parse_test"]["adjustments_found"],
            result["parse_test"]["confidence_found"],
        ])
        result["verdict"] = "ALL SYSTEMS GO" if all_ok else "CONNECTED but parse issues (model may need prompt tuning)"

    except Exception as e:
        elapsed = time.time() - t0
        result["success"] = False
        result["latency_ms"] = int(elapsed * 1000)
        result["error"] = str(e)
        result["error_type"] = type(e).__name__
        result["verdict"] = "FAILED"

        # Helpful diagnostics
        if "OPENAI_API_KEY" in str(e):
            result["fix"] = "export OPENAI_API_KEY='sk-your-key-here' && restart"
        elif "Connection" in type(e).__name__:
            if test_backend == "ollama":
                result["fix"] = f"Is Ollama running? Try: curl {OLLAMA_URL}/api/tags"
            else:
                result["fix"] = f"Cannot reach {OPENAI_API_URL} — check network"
        elif "401" in str(e):
            result["fix"] = "API key is invalid or expired"
        elif "Timeout" in type(e).__name__:
            result["fix"] = f"Request took >{LLM_TIMEOUT}s. Try: export LLM_TIMEOUT=180"

    return result


# ═══════════════════════════════════════════════════════════════
# FOVEAL ACTIVATION LOGIC
# ═══════════════════════════════════════════════════════════════

def should_activate(kg_confidence: float, warnings: list[dict],
                     net_signal: dict | None = None) -> bool:
    """Should the fovea activate? Only when the autonomic system is uncertain."""
    if 0.25 < kg_confidence < 0.65:
        return True
    if net_signal and net_signal.get("any_collapsed"):
        return True
    high_warnings = [w for w in warnings if w.get("severity", 0) > 0.7]
    if len(high_warnings) >= 2:
        return True
    return False


# ═══════════════════════════════════════════════════════════════
# FOVEAL REVIEW — multi-stage KG surfing
# ═══════════════════════════════════════════════════════════════

def foveal_review(
    room: dict[str, Any],
    legends: list[dict[str, Any]],
    kg_package: dict[str, Any],
    net_signal: dict[str, Any],
    warnings: list[dict],
    current_weights: dict[str, float],
    benchmarks: dict[str, float],
) -> dict[str, Any]:
    """Full multi-stage foveal review."""
    result = {
        "activated": True,
        "allocation_adjustments": {},
        "reasoning": "",
        "confidence": 0.0,
        "stages_completed": 0,
        "error": None,
    }

    prompt = _build_stage1_prompt(room, legends, kg_package, net_signal,
                                   warnings, current_weights, benchmarks)
    response = _call_llm(prompt)
    if not response:
        result["error"] = "LLM unavailable"
        result["activated"] = False
        return result
    result["stages_completed"] = 1

    assessment = _parse_assessment(response)
    result["reasoning"] = assessment.get("reasoning", response[:2000])
    foveal_stats["last_reasoning"] = result["reasoning"][:3000]

    # Stage 2: follow-up if LLM asks for more
    follow_up = assessment.get("follow_up")
    if follow_up and kg_package.get("similar_moments"):
        stage2_context = _build_stage2_context(follow_up, kg_package)
        prompt2 = _build_stage2_prompt(stage2_context, assessment)
        response2 = _call_llm(prompt2)
        if response2:
            assessment2 = _parse_assessment(response2)
            if assessment2.get("reasoning"):
                result["reasoning"] += " | Stage2: " + assessment2["reasoning"]
            if assessment2.get("adjustments"):
                assessment["adjustments"] = assessment2["adjustments"]
            result["stages_completed"] = 2

    adjustments = assessment.get("adjustments", {})
    if adjustments:
        result["allocation_adjustments"] = adjustments
        result["confidence"] = min(0.8, assessment.get("confidence", 0.3))
    else:
        result["confidence"] = 0.1

    foveal_stats["foveal_decisions"] += 1
    _record_session(
        reasoning=result.get("reasoning", ""),
        adjustments=result.get("allocation_adjustments", {}),
        confidence=result.get("confidence", 0),
        stages=result.get("stages_completed", 0),
        prompt_excerpt=prompt[:300] if prompt else "",
        raw_response=response or "",
    )
    return result


def _build_stage1_prompt(room, legends, kg_package, net_signal,
                          warnings, current_weights, benchmarks) -> str:
    top_coins = sorted(legends, key=lambda l: current_weights.get(l["coin_id"], 0), reverse=True)[:8]
    coin_summary = "\n".join([
        f"  {l['symbol']}: w={current_weights.get(l['coin_id'],0):.3f} "
        f"mom={l['medium_momentum']:+.4f} stab={l['stability']:.2f} "
        f"role={l['role']} cluster={l['cluster_family']}"
        for l in top_coins
    ])

    n_similar = len(kg_package.get("similar_moments", []))
    n_winning = len([c for c in kg_package.get("decision_chains", []) if c.get("won")])
    n_losing = len([c for c in kg_package.get("decision_chains", []) if c.get("verdict") and not c.get("won")])
    kg_conf = kg_package.get("confidence", 0)

    theories = kg_package.get("theories_applied", [])
    active_theories = [t for t in theories if t.get("applies")]
    theory_text = "\n".join([
        f"  T#{t['theory_id']}: {t['description'][:80]} (conf={t['confidence']:.2f}, confirmed={t['confirmed_ratio']:.0%})"
        for t in active_theories[:5]
    ]) or "  (none currently apply)"

    net_text = (
        f"  Active nets: {net_signal.get('n_active',0)}, "
        f"mean longevity: {net_signal.get('mean_longevity',0):.0f} ticks, "
        f"max longevity: {net_signal.get('max_longevity',0)}, "
        f"above threshold: {net_signal.get('n_above_threshold',0)}"
    )
    if net_signal.get("any_collapsed"):
        net_text += f"\n  WARNING LONGEVITY COLLAPSE in: {', '.join(net_signal.get('collapsed_names', []))}"

    warn_text = "\n".join([f"  {w['code']} (severity={w.get('severity',0):.2f})" for w in warnings[:5]]) or "  none"

    return f"""MARKET: {room.get('room_tag','?')} vis={room.get('visibility',0):.2f} pres={room.get('pressure',0):.2f} breadth={room.get('breadth',0):.2f}

COINS:
{coin_summary}

KG: {n_similar} similar moments, {n_winning} won / {n_losing} lost, confidence={kg_conf:.2f}
THEORIES: {theory_text}
NETS: {net_text}
WARNINGS: {warn_text}
NAV: organism={benchmarks.get('organism',1.0):.4f} equal={benchmarks.get('equal_hold',1.0):.4f} heuristic={benchmarks.get('trajectory_heuristic',1.0):.4f}

Autonomic confidence is {kg_conf:.2f}. Analyze and suggest coin weight adjustments.

IMPORTANT: Output adjustments and confidence FIRST, reasoning LAST. Be concise.

Respond EXACTLY in this order:
[[ADJUSTMENTS]]
{{"coin_id": delta, "coin_id": delta}}
[[/ADJUSTMENTS]]
[[CONFIDENCE]]
0.0-1.0
[[/CONFIDENCE]]
[[REASONING]]
Brief explanation of your adjustments (2-4 sentences max).
[[/REASONING]]
"""


def _build_stage2_context(follow_up: str, kg_package: dict) -> str:
    chains = kg_package.get("decision_chains", [])
    context = "## ADDITIONAL KG DATA (from your follow-up request)\n"
    for c in chains[:5]:
        alloc = c.get("allocation", {})
        top3 = sorted(alloc.items(), key=lambda x: x[1], reverse=True)[:3]
        context += f"  Moment {c['moment_id']} (sim={c['similarity']:.2f}): "
        context += f"mode={c.get('mode','?')}, top={top3}, "
        if c.get("organism_return") is not None:
            context += f"return={c['organism_return']*10000:.1f}bps, won={c.get('won')}\n"
        else:
            context += "return=unknown\n"
    return context


def _build_stage2_prompt(context: str, prior_assessment: dict) -> str:
    return f"""{context}

Your prior reasoning: {prior_assessment.get('reasoning', '?')}

Refine your assessment. Output adjustments FIRST, reasoning LAST. Be concise.
[[ADJUSTMENTS]]{{"coin_id": adjustment}}[[/ADJUSTMENTS]]
[[CONFIDENCE]]0.0-1.0[[/CONFIDENCE]]
[[REASONING]]Brief updated thinking (2-4 sentences).[[/REASONING]]
"""


def _parse_assessment(text: str) -> dict[str, Any]:
    result = {"reasoning": "", "adjustments": {}, "confidence": 0.3,
              "follow_up": None, "raw_response": text[:3000]}

    reason_match = re.search(r'\[\[REASONING\]\](.*?)\[\[/REASONING\]\]', text, re.DOTALL)
    if reason_match:
        result["reasoning"] = reason_match.group(1).strip()[:2000]

    adj_match = re.search(r'\[\[ADJUSTMENTS\]\](.*?)\[\[/ADJUSTMENTS\]\]', text, re.DOTALL)
    if adj_match:
        raw_text = adj_match.group(1).strip()
        json_match = re.search(r'\{[^}]*\}', raw_text)
        if json_match:
            try:
                raw = json.loads(json_match.group())
                result["adjustments"] = {
                    k: max(-0.05, min(0.05, float(v)))
                    for k, v in raw.items()
                }
            except Exception:
                pass

    conf_match = re.search(r'\[\[CONFIDENCE\]\](.*?)\[\[/CONFIDENCE\]\]', text, re.DOTALL)
    if conf_match:
        try:
            result["confidence"] = max(0.0, min(1.0, float(conf_match.group(1).strip())))
        except Exception:
            pass

    fu_match = re.search(r'\[\[FOLLOWUP\]\](.*?)\[\[/FOLLOWUP\]\]', text, re.DOTALL)
    if fu_match:
        fu = fu_match.group(1).strip()
        if fu.lower() not in ("none", "n/a", "no", ""):
            result["follow_up"] = fu

    # Fallbacks for models that don't follow the format perfectly
    if not result["reasoning"]:
        old_match = re.search(r'REASONING:\s*(.+?)(?=ADJUSTMENTS:|CONFIDENCE:|$)', text, re.DOTALL)
        if old_match:
            result["reasoning"] = old_match.group(1).strip()[:2000]
        else:
            clean = text.strip()
            if clean:
                result["reasoning"] = "[raw] " + clean[:2000]

    if not result["adjustments"]:
        old_adj = re.search(r'ADJUSTMENTS:\s*(\{[^}]*\})', text, re.DOTALL)
        if old_adj:
            try:
                raw = json.loads(old_adj.group(1))
                result["adjustments"] = {k: max(-0.05, min(0.05, float(v))) for k, v in raw.items()}
            except Exception:
                pass

    return result


# ═══════════════════════════════════════════════════════════════
# TRUST ACCOUNTING
# ═══════════════════════════════════════════════════════════════

def update_foveal_trust(foveal_return: float, autonomic_return: float,
                         had_adjustments: bool = False) -> None:
    if not had_adjustments:
        foveal_stats["trust_score"] = max(0.05, foveal_stats["trust_score"] * 0.98)
        return
    delta = foveal_return - autonomic_return
    foveal_stats["foveal_alpha_sum"] += delta
    if delta > 0.0001:
        foveal_stats["trust_score"] = min(0.95, foveal_stats["trust_score"] * 0.9 + 0.1 * 0.8)
    elif delta < -0.0001:
        foveal_stats["trust_score"] = max(0.05, foveal_stats["trust_score"] * 0.9 + 0.1 * 0.2)


# ═══════════════════════════════════════════════════════════════
# DREAM COGNITION
# ═══════════════════════════════════════════════════════════════

def dream_cognition(patterns_text: str, question: str) -> str | None:
    prompt = f"""Crypto market patterns observed:

{patterns_text}

{question}

If you see a pattern respond like:
[[THEORY]]your theory here[[/THEORY]]
[[CONFIDENCE]]0.0-1.0[[/CONFIDENCE]]

If no pattern: say NO_PATTERN
"""
    return _call_llm(prompt, system="You are analyzing crypto market patterns. Use [[TAG]] delimiters.", temperature=0.4)


def get_foveal_stats() -> dict:
    return dict(foveal_stats)


def get_foveal_history() -> list[dict]:
    return list(foveal_history)
