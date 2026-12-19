"""Decision API response handling; no network or secret access."""
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"scripts"))
import screen_verifier_api as api

def response(answer):
    return {"answers":{"supported":answer}}

def test_refusal_is_not_negative_probability():
    p = api.parse_decision(response({"type":"refusal"}))
    assert p is None
    row = api.decision_fields(p)
    assert row["supported"] is False
    assert row["probability_supported"] is None
    assert row["decision_status"] == "refusal"
    assert row["parse_mode"] != "json"

@pytest.mark.parametrize("p", [0.0,0.45,0.5,1.0])
def test_valid_probability(p):
    actual = api.parse_decision(response({"type":"noul","noul":p}))
    assert actual == p
    assert api.decision_fields(actual)["supported"] == (p>=0.5)

@pytest.mark.parametrize("p", [True,None,-0.01,1.1,float("nan"),"0.9"])
def test_malformed_probability(p):
    with pytest.raises(ValueError):
        api.parse_decision(response({"type":"noul","noul":p}))

def test_coverage_and_fail_closed_accuracy():
    rows = [dict(expected=False, **api.decision_fields(None)),
            dict(expected=True, **api.decision_fields(0.9)),
            dict(expected=True, **api.decision_fields(None))]
    stats = api.score_api(rows)
    assert stats["refusals"] == 2
    assert stats["decision_coverage"] == 1/3
    assert stats["accuracy"] == 2/3
    assert stats["decided_accuracy"] == 1
    assert stats["accuracy_refusals_as_errors"] == 1/3
    assert stats["schema_compliance"] == 1/3
