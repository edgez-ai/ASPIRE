"""Per-episode Responses API usage; estimates use standard list rates per million tokens."""
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

active = ContextVar("episode_cost", default=None)
PRICING = "https://developers.openai.com/api/docs/pricing"
RATES = {"gpt-6.2-sol": ((2,.10,10),(4,.20,15)),
         "gpt-6.1-terra": ((1,.05,5),(2,.10,7.5)),
         "gpt-6-luna": ((.10,.01,.50),(.20,.02,.75))}


def record(model, response=None):
    ledger = active.get()
    if ledger is None:
        return
    usage = (response or {}).get("usage") or {}
    n = usage.get("input_tokens")
    output = usage.get("output_tokens")
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens",0)
    cost = None
    tier = (response or {}).get("service_tier")
    if model in RATES and tier in (None,"auto","default","standard") and n is not None and output is not None:
        a,b,c = RATES[model][int(n > 272000)]
        cost = ((n-cached)*a + cached*b + output*c)/1e6
    ledger.append(dict(model=model, response_id=(response or {}).get("id"), input_tokens=n,
                       cached_input_tokens=cached, output_tokens=output, service_tier=tier, estimated_usd=cost))


@contextmanager
def episode_cost(path):
    calls = []
    token = active.set(calls)
    try:
        yield
    finally:
        active.reset(token)
        complete = all(c["estimated_usd"] is not None for c in calls)
        subtotal = sum(c["estimated_usd"] or 0 for c in calls)
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(dict(calls=calls, known_subtotal_usd=subtotal,
            estimated_usd=subtotal if complete else None, pricing=PRICING,
            rate_date="2026-12-23", currency="USD"),indent=2))
