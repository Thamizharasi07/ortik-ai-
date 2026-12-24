import pytest

pytest.importorskip("gradio")

from inference.ui import create_app


class FakeEngine:
    def __init__(self):
        self.history = []

    def reset(self):
        self.history = []

    def chat(self, message, stream=False):
        self.history.append({"role": "user", "content": message})
        for chunk in ["Hello", " there!"]:
            yield chunk


def test_create_app_builds_blocks_with_fake_engine():
    app = create_app(FakeEngine())
    assert app is not None
