"""Shared structured Responses API client for task plugins."""
import base64
import json
import os
from urllib.request import Request, urlopen
from cap_harness.episode_cost import record

DEFAULT_MODEL = "gpt-6.2-sol"


def default_effort(model):
    return "medium" if model == "gpt-6.2-sol" else "none"


def reasoning_effort(model):
    return os.environ.get("ASPIRE_REASONING_EFFORT") or default_effort(model)


def ask(prompt, fields, image=None, *, model=DEFAULT_MODEL, output_budget=None):
    content = [{"type": "input_text", "text": prompt}]
    if image is not None:
        data = base64.b64encode(image).decode()
        content.append({"type": "input_image", "image_url": "data:image/png;base64," + data})
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    effort = reasoning_effort(model)
    payload = dict(model=model, store=False, reasoning={"effort": effort},
                   input=[dict(role="user", content=content)], max_output_tokens=output_budget or {"none": 320, "low": 2048, "medium": 4096}[effort],
                   text={"format":dict(type="json_schema", name="task_response", strict=True, schema=schema)})
    request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                      headers={"Content-Type":"application/json","Authorization":"Bearer " + os.environ["OPENAI_API_KEY"]})
    try:
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
    except Exception:
        record(model)
        raise
    record(model, result)
    if result.get("reasoning", {}).get("effort") != effort and os.getenv("ASPIRE_REASONING_EFFORT"):
        raise RuntimeError(f"API did not confirm requested reasoning effort {effort!r}")
    if result["status"] != "completed":
        raise RuntimeError(f"Incomplete OpenAI response: {result.get('incomplete_details')}")
    raw = "".join(p["text"] for item in result["output"] if item["type"]=="message"
                  for p in item["content"] if p["type"]=="output_text")
    return json.loads(raw)
