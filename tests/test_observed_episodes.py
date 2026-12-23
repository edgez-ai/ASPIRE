import json

import pytest

from cap_harness.episode_cost import episode_cost, record


def test_usage_includes_cached_input_and_incomplete_responses(tmp_path):
    p = tmp_path/"cost.json"
    with episode_cost(p):
        record("gpt-6.2-sol", {"usage":{"input_tokens":100, "output_tokens":30,
                                        "input_tokens_details":{"cached_tokens":20}}})
    assert json.loads(p.read_text())["estimated_usd"] == pytest.approx((80*2+20*.1+30*10)/1e6)
    with episode_cost(p):
        record("gpt-6.2-sol")
    assert json.loads(p.read_text())["estimated_usd"] is None
