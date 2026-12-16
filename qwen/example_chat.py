"""Minimal native Edge-LLM chat example; run ./run_chat.sh or pass prompt arguments."""

import argparse
import os
import time

from edge_llm import DEFAULT_MODEL_DIR, DEFAULT_PERSONA_PATH, EdgeLLM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", nargs="*", help="Generate these prompts in the same model instance")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--persona-path", default=str(DEFAULT_PERSONA_PATH))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    with EdgeLLM(model_dir=args.model_dir, persona_path=args.persona_path) as model:
        print(f"Ready: pid={os.getpid()}, loads={model.load_count}", flush=True)
        if args.prompts:
            for prompt in args.prompts:
                start = time.perf_counter()
                text = model.generate(prompt, max_new_tokens=args.max_new_tokens)
                print(f"User: {prompt}\nAssistant: {text}", flush=True)
                print(f"pid={os.getpid()}, loads={model.load_count}, "
                      f"requests={model.generation_count}, tokens={model.last_output_tokens}, "
                      f"elapsed={time.perf_counter() - start:.3f}s", flush=True)
        else:
            while True:
                try:
                    prompt = input("You (/quit to exit): ")
                except EOFError:
                    break
                if prompt.strip() == "/quit":
                    break
                if not prompt.strip():
                    continue
                try:
                    print(model.generate(prompt, max_new_tokens=args.max_new_tokens), flush=True)
                except (ValueError, RuntimeError) as exc:
                    print(f"Generation failed: {exc}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
