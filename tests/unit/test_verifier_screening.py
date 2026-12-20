import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location("screen_verifier", Path(__file__).resolve().parents[2]/"scripts/screen_verifier.py")
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)

def test_frozen_messages_preserved():
    messages = [{"role":"system","content":"old"},{"role":"user","content":"evidence question answer"}]
    case = {"messages":messages,"messages_sha256":screen.digest(messages)}
    assert screen.messages_for(case,"new")[1] == messages[1]
    assert messages[0]["content"] == "old"
    case["messages_sha256"] = "wrong"
    with pytest.raises(ValueError):
        screen.messages_for(case,"new")

def test_score_separates_malformed_and_unlabeled():
    rows=[dict(expected=e,supported=a,parse_mode=p) for e,a,p in [
        (True,True,"json"),(True,False,"fallback"),(False,True,"json"),
        (False,False,"json"),(None,False,"json")]]
    result=screen.score(rows)
    assert result["labeled"]==4
    assert result["accuracy"]==result["false_acceptance"]==result["false_rejection"]==.5
    assert result["schema_compliance"]==.8

def test_score_empty_denominators():
    assert screen.score([])["accuracy"] is None


def test_model_settings_pinned_and_non_thinking():
    root = Path(__file__).resolve().parents[2]
    old, old_thinking, old_quant = screen.model_settings(root, "qwen2.5-1.5b")
    new, new_thinking, new_quant = screen.model_settings(root, "qwen3-1.7b")
    assert old["model_id"] != new["model_id"]
    assert len(new["revision"]) == 40
    assert old_thinking is None
    assert new_thinking is False
    assert old["dtype"] == new["dtype"] == "float16"


def test_3b_quantization_settings():
    root = Path(__file__).resolve().parents[2]
    settings, thinking, quantized = screen.model_settings(root, "qwen2.5-3b")
    assert settings["model_id"] == "Qwen/Qwen2.5-3B-Instruct"
    assert settings["dtype"] == "float16"
    assert thinking is None
    assert quantized is True
    assert "load_in_4bit" not in settings
    for alias in ("qwen2.5-1.5b", "qwen3-1.7b"):
        assert screen.model_settings(root, alias)[2] is False
