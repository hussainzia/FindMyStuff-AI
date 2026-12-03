import pytest

from findmystuff.config import env_overrides, load_config


def test_defaults_load():
    cfg = load_config(environ={})
    assert cfg["mode"] == "simulation"
    assert cfg["room"]["zones"]


def test_env_overrides():
    env = {"FMS_MODE": "camera", "FMS_CAMERA__SOURCE": "2", "FMS_MEMORY__HALF_LIFE_S": "60", "OTHER": "x"}
    o = env_overrides(env)
    assert o == {"mode": "camera", "camera": {"source": 2}, "memory": {"half_life_s": 60}}
    cfg = load_config(environ=env)
    assert cfg["camera"]["source"] == 2 and cfg["camera"]["width"] == 1280


def test_invalid_mode():
    with pytest.raises(ValueError):
        load_config(overrides={"mode": "nope"}, environ={})
