#!/usr/bin/env python3
"""Cancellation and changed-input state-machine regression.

This test uses the current engine/runtime and only the experimental directory.
It verifies that a cooperative cancellation returns a partial LLMState and that
strict verify -> prepare transitions mutate the same object.
"""
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_llm import EdgeLLM, LLMState  # noqa: E402

ENGINE = Path(os.environ.get("EDGELLM_MODEL_DIR", ROOT.parent / "models/qwen/llm"))
TEXT_1 = "请写一篇很长的中文童话，详细描写森林、河流、村庄和夜晚的变化，不要解释。"
TEXT_2 = "请写一篇很长的中文童话，详细描写海边、灯塔、渔船和黎明的变化，不要解释。"


def main():
    with EdgeLLM(ENGINE, history=False) as model:
        cancel = threading.Event()
        result = {}

        def run_prepare():
            try:
                result["state"] = model.prepare(
                    TEXT_1, max_draft_tokens=100, temperature=.7, top_p=.9, top_k=50,
                    cancel_event=cancel)
            except BaseException as exc:
                result["error"] = exc

        worker = threading.Thread(target=run_prepare, name="state-machine-prepare")
        worker.start()
        time.sleep(.15)
        cancel.set()
        worker.join(timeout=30)
        assert not worker.is_alive(), "prepare worker did not join"
        assert "error" not in result, result.get("error")
        partial = result["state"]
        assert isinstance(partial, LLMState)
        assert partial.cancelled and partial.is_resumable
        assert partial.output_ids and partial.written_kv > 0
        lease = partial.lease
        partial_ids = tuple(partial.output_ids)

        # Strictly update the same state under the newer text. verify does not
        # generate a continuation; prepare is the only refill operation.
        checked = model.verify(TEXT_2, partial, accept_top_k=3)
        assert checked is partial
        assert checked.verified_only
        assert not checked.output_ids
        assert checked.lease != lease
        refilled = model.prepare(TEXT_2, verified=checked, max_draft_tokens=100,
                                 temperature=.7, top_p=.9, top_k=50)
        assert refilled is partial
        assert refilled.text == TEXT_2
        assert refilled.draft_ids
        assert refilled.written_kv > 0
        assert len(partial_ids) <= len(refilled.draft_ids) or refilled.accepted_ids

        first = model.output_token(refilled, 5)
        assert first.emitted_tokens <= 5
        assert refilled.output_tokens_emitted == first.emitted_tokens
        with model.finalize(refilled, max_new_tokens=128, commit=False) as stream:
            chunks = list(stream)
        assert stream.result is not None
        assert sum(chunk.finished for chunk in chunks) == 1
        assert refilled.native is stream.result
        print({
            "same_state": True,
            "partial_ids": len(partial_ids),
            "refilled_ids": len(refilled.draft_ids),
            "written_kv": refilled.written_kv,
            "first_output_tokens": first.emitted_tokens,
            "finish": chunks[-1].reason.name,
        }, flush=True)


if __name__ == "__main__":
    main()
