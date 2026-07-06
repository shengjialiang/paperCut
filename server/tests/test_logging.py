import json
import logging

from app.logging_setup import configure_logging


def test_configure_logging_emits_json(capsys):
    configure_logging("INFO")
    log = logging.getLogger("test")
    log.info("hello", extra={"foo": "bar"})
    captured = capsys.readouterr()
    assert "hello" in captured.out
    payload = json.loads(captured.out.strip().splitlines()[-1])
    assert payload["message"] == "hello"
    assert payload["foo"] == "bar"
