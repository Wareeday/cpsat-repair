"""Command line entry point.

Local model with Ollama:
    python -m cpsr.run --backend ollama --model qwen2.5-coder:7b --out results/qwen7b

Any OpenAI-compatible API (key in an environment variable):
    export OPENAI_API_KEY=...
    python -m cpsr.run --backend openai --base-url https://api.groq.com/openai/v1 \
        --model openai/gpt-oss-120b --sleep 20 --out results/gptoss120b

Pipeline test without any model:
    python -m cpsr.run --backend mock --mock-mode flaky --out results/mock_test
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import ortools

from . import __version__
from .families import REGISTRY
from .generate import DEFAULT_PATH, load_instances
from .llm import BackendError, make_backend
from .pipeline import Experiment, RunsLogError, Settings


def _prepare_config(out: Path, config: dict) -> None:
    """Write the first run's provenance once, before opening any cached results."""
    path = out / "config.json"
    hint = "Use a new --out directory."
    if not path.exists():
        if any((out / name).exists() for name in ("runs.jsonl", "llm_cache.jsonl")):
            sys.exit(f"Cannot resume without {path}. {hint}")
        with path.open("x", encoding="utf-8") as f:
            json.dump(config, f, indent=2)
        return

    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        sys.exit(f"Cannot read {path}. {hint}")
    if not isinstance(saved, dict) or not isinstance(saved.get("settings"), dict):
        sys.exit(f"Invalid {path}. {hint}")

    # Versions describe the original run. Older files recorded only the instance
    # count and did not store whether seed sending was disabled.
    saved.setdefault("no_seed", False)
    saved.setdefault("instance_ids", config["instance_ids"])
    fields = ("backend", "base_url", "max_tokens", "extra_body", "no_seed", "n_instances", "instance_ids")
    changed = [key for key in fields if key not in saved or saved[key] != config[key]]
    previous = saved["settings"]
    current = config["settings"]
    changed.extend(f"settings.{key}" for key in sorted(previous.keys() | current.keys())
                   if key not in previous or key not in current or previous[key] != current[key])
    if changed:
        sys.exit(f"Cannot resume with {path}. Changed fields: {', '.join(changed)}. {hint}")


def _extra_body(value: str) -> dict:
    try:
        body = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"expected a JSON object: {exc.msg}") from exc
    if not isinstance(body, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return body


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the three conditions on all instances.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--backend", choices=["ollama", "openai", "mock"], required=True)
    ap.add_argument("--model", help="model name as the backend knows it")
    ap.add_argument("--base-url", help="Ollama host or OpenAI-compatible base URL")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--mock-mode", choices=["oracle", "flaky", "bad"], default="flaky")
    ap.add_argument("--out", type=Path, required=True, help="output directory (resumable)")
    ap.add_argument("--instances", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--families", help="comma-separated subset of families")
    ap.add_argument("--max-size", type=int, default=5, help="only use size levels 1..N")
    ap.add_argument("--samples", type=int, default=3, help="independent programs per family and condition")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--repair-rounds", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=30.0, help="wall-clock limit per program run (s)")
    ap.add_argument("--mem-mb", type=int, default=4096, help="memory cap per run, POSIX only (0 = none)")
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="cap on the model's reply length (0 = provider default); reasoning tokens count too")
    ap.add_argument("--no-seed", action="store_true", help="do not send a seed (some providers reject it)")
    ap.add_argument("--extra-body", type=_extra_body,
                    help='extra JSON fields for every request, e.g. \'{"reasoning_effort": "low"}\'')
    ap.add_argument("--sleep", type=float, default=0.0, help="pause after each model call (rate limits)")
    ap.add_argument("--reveal-optimum", action="store_true",
                    help="tell the model the optimal value when its answer is suboptimal (off by default)")
    args = ap.parse_args()

    instances = load_instances(args.instances)
    if args.families is not None:
        keep = {name.strip() for name in args.families.split(",")}
        unknown = keep.difference(REGISTRY)
        if unknown:
            names = ", ".join(name or "<empty>" for name in sorted(unknown))
            ap.error(f"--families: unknown family names: {names}. Available: {', '.join(sorted(REGISTRY))}")
        instances = [i for i in instances if i["family"] in keep]
    instances = [i for i in instances if i["size_idx"] <= args.max_size]
    if not instances:
        sys.exit("no instances selected")

    backend = make_backend(args.backend, args.model, args.base_url, args.api_key_env, args.mock_mode,
                           max_tokens=args.max_tokens, send_seed=not args.no_seed, extra_body=args.extra_body)
    settings = Settings(args.samples, args.temperature, args.repair_rounds, args.timeout,
                        args.mem_mb or None, args.sleep, args.reveal_optimum)
    args.out.mkdir(parents=True, exist_ok=True)
    _prepare_config(args.out, {
        "backend": backend.id, "settings": vars(settings), "n_instances": len(instances),
        "instance_ids": [i["id"] for i in instances], "no_seed": args.no_seed,
        "max_tokens": args.max_tokens, "extra_body": args.extra_body, "base_url": args.base_url,
        "python": platform.python_version(), "ortools": ortools.__version__, "cpsr": __version__,
    })
    try:
        Experiment(backend, args.out, settings).run(instances)
    except RunsLogError as e:
        sys.exit(f"stopped: {e}")
    except BackendError as e:
        sys.exit(f"\nstopped: {e}\nEverything finished so far is saved. Run the same command again to resume.")
    print(f"finished. Next: python -m cpsr.report --results {args.out}")


if __name__ == "__main__":
    main()
