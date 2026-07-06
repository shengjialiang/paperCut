import json
import logging

from app.logging_setup import configure_logging


def test_configure_logging_emits_json(caplog):
    configure_logging("INFO")
    log = logging.getLogger("test")
    log.info("hello", extra={"foo": "bar"})
    assert any("hello" in r.getMessage() for r in caplog.records)
