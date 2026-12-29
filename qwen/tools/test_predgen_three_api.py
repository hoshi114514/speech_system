#!/usr/bin/env python3
"""RTX-only smoke/contract test for the strict three-function PredGen API.

Run on the target after building the existing runtime binding and engine:
  python tools/test_predgen_three_api.py

The test intentionally uses only prepare(), verify(), and finalize(). Legacy
prepare_candidate()/verify_draft()/resume_prepared() are compatibility APIs and
are not part of this flow. Exact token equality is checked within one execution
mode; TensorRT FP batch-vs-sequential numerical differences may change a sampled
boundary token across modes.
"""
from pathlib import Path
import sys
import os
import threading
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge_llm import MAX_DRAFT_TOKENS, EdgeLLM, PredGenPrepared, PredGenVerification  # noqa: E402

ENGINE = Path(os.environ.get("EDGELLM_MODEL_DIR", ROOT.parent / "models/qwen/llm"))
PROMPT = "请创作一首三十六行的中文长诗，描写山林从清晨到夜晚的变化，每行七个字，只输出诗句，不要解释。"


def gpu_mib():
    rows = subprocess.check_output([
        'nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'
    ], text=True)
    return sum(int(row.split(',')[1]) for row in rows.splitlines() if row.split(',')[0] == str(os.getpid()))


def main():
    limit = MAX_DRAFT_TOKENS
    with EdgeLLM(ENGINE, history=False) as model:
        for bad in (False, 0, limit + 1, 101, 2.5):
            try:
                model.prepare(PROMPT, max_draft_tokens=bad)
            except ValueError:
                continue
            raise AssertionError(f"invalid draft budget accepted: {bad}")
        loaded_mib = gpu_mib()
        request = model._prepare(PROMPT, False, limit + 1, temperature=1., top_p=1., top_k=1)[0]
        for call, args in ((model._runtime.prepare_candidate, (request, [], 3)),
                           (model._runtime.verify_draft_only, (request, [1] * (limit + 1), 3)),
                           (model._runtime.verify_draft, (request, [1], 3, [1] * (limit + 1)))):
            try:
                call(*args)
            except RuntimeError as exc:
                assert ('budget' in str(exc) or 'limit' in str(exc) or 'profile' in str(exc)), str(exc)
            else:
                raise AssertionError('native draft bound bypassed')
        prepared = model.prepare(PROMPT, temperature=.7, top_p=.9, top_k=50)
        assert isinstance(prepared, PredGenPrepared) and prepared.paused
        assert len(prepared.accepted_ids) == limit
        assert prepared.state.written_kv == prepared.state.prompt_tokens + limit - 1
        checked = model.verify(PROMPT, prepared.candidate, accept_top_k=3)
        verified_mib = gpu_mib()
        assert isinstance(checked, PredGenVerification)
        assert checked.accepted_ids == tuple(checked.state.accepted_ids)
        assert checked.verified_only and not checked.output_ids and not checked.output_text
        assert checked.verified_positions == limit and len(checked.ranks) == limit
        assert len(checked.top_ids) == limit + 1 and checked.vocab_size == 35749
        assert len(checked.logits) == (limit + 1) * checked.vocab_size
        prepared2 = model.prepare(PROMPT, checked, temperature=.7, top_p=.9, top_k=50)
        assert len(prepared2.accepted_ids) == limit
        before = model._runtime.get_last_prefill_tokens()
        with model.finalize(prepared2, max_new_tokens=limit + 24, commit=False) as stream:
            chunks = list(stream)
        assert sum(c.finished for c in chunks) == 1 and chunks[-1].finished
        assert ''.join(c.text for c in chunks) == stream.result.output_text
        assert tuple(stream.result.output_ids[:limit]) == prepared2.accepted_ids
        assert stream.result.computed_input_tokens == stream.result.verified_positions == 0
        assert model._runtime.get_last_prefill_tokens() == before

        # output_token consumes the prepared prefix in slices without inference;
        # finalize must stream only the continuation and never replay those IDs.
        sliced = model.prepare(PROMPT, max_draft_tokens=8, temperature=.7, top_p=.9, top_k=50)
        prefix_ids = list(sliced.accepted_ids)
        assert len(prefix_ids) == 8 and sliced.output_tokens_emitted == 0
        before_output = model._runtime.get_last_prefill_tokens()
        first_part = model.output_token(sliced, 3)
        assert first_part.token_ids == tuple(prefix_ids[:3])
        assert first_part.emitted_tokens == 3 and first_part.remaining_tokens == 5
        assert model._runtime.get_last_prefill_tokens() == before_output
        with model.finalize(sliced, max_new_tokens=32, commit=False) as continuation:
            continuation_chunks = list(continuation)
        streamed_ids = [token for chunk in continuation_chunks for token in chunk.token_ids]
        assert streamed_ids == list(continuation.result.output_ids[3:])
        assert tuple(continuation.result.output_ids[:8]) == tuple(prefix_ids)
        assert sum(c.finished for c in continuation_chunks) == 1

        # Multiple output_token calls are also a single monotonic cursor; a
        # subsequent finalize emits no already-consumed prepared ID.
        sliced_all = model.prepare(PROMPT, max_draft_tokens=8, temperature=.7, top_p=.9, top_k=50)
        all_ids = list(sliced_all.accepted_ids)
        assert model.output_token(sliced_all, 3).token_ids == tuple(all_ids[:3])
        assert model.output_token(sliced_all, 5).token_ids == tuple(all_ids[3:])
        with model.finalize(sliced_all, max_new_tokens=32, commit=False) as continuation_all:
            all_chunks = list(continuation_all)
        all_streamed_ids = [token for chunk in all_chunks for token in chunk.token_ids]
        assert all_streamed_ids == list(continuation_all.result.output_ids[8:])
        assert tuple(continuation_all.result.output_ids[:8]) == tuple(all_ids)
        assert sum(c.finished for c in all_chunks) == 1

        session = model.new_session()
        pending = model.prepare(PROMPT, history=session)
        cancel = threading.Event()
        with model.finalize(pending, max_new_tokens=512, cancel_event=cancel) as interrupted:
            assert not next(interrupted).finished
            cancel.set()
            assert not list(interrupted)
        assert interrupted.result.cancelled and not session._turns
        recovery = model.prepare(PROMPT, history=session, max_draft_tokens=1)
        assert list(model.finalize(recovery, max_new_tokens=4))[-1].finished
        print(dict(loaded_mib=loaded_mib, verified_mib=verified_mib, after_cancel_mib=gpu_mib(),
                   prepared=limit, verified=checked.verified_positions, accepted=len(checked.accepted_ids),
                   logits_bytes=(limit+1)*checked.vocab_size*4, chunks=len(chunks),
                   finish=chunks[-1].reason, cancelled=interrupted.result.cancelled,
                   poem=stream.result.output_text), flush=True)


if __name__ == "__main__":
    main()
