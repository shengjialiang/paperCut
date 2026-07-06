import hashlib
import pytest
from fastapi import HTTPException

from app.auth import verify_api_key, hash_api_key


def test_verify_api_key_correct():
    assert verify_api_key(provided="secret-key-abc", expected="secret-key-abc") is True


def test_verify_api_key_incorrect():
    assert verify_api_key(provided="wrong", expected="secret-key-abc") is False


def test_verify_api_key_empty():
    assert verify_api_key(provided="", expected="secret-key-abc") is False
    assert verify_api_key(provided="secret-key-abc", expected="") is False


def test_hash_api_key_stable():
    h1 = hash_api_key("my-key")
    h2 = hash_api_key("my-key")
    assert h1 == h2
    assert h1 != "my-key"
    assert len(h1) == 16


def test_hash_api_key_differs_for_different_inputs():
    assert hash_api_key("key-a") != hash_api_key("key-b")
