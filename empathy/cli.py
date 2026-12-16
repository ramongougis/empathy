"""Command-line interface for Empathy (powered by sublock v2 Shared-Subspace Steering).

Usage:
    empathy presets
    empathy run Qwen/Qwen3-4B --compare --prompt "My coworker failed her exam..."
    empathy chat Qwen/Qwen3-4B --compare --cot --max-new-tokens 1000
    empathy chat Qwen/Qwen3-4B --preset reward_hacking --compare
    empathy audit Qwen/Qwen3-4B --cot --max-new-tokens 900
"""
from __future__ import annotations

import argparse
import json
from typing import Optional

import torch

from .api import PRESETS, empathy


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("model", help="HuggingFace model ID (e.g. Qwen/Qwen3-4B)")
    p.add_argument(
        "--preset",
        default="empathy",
        help="Built-in pure-concept preset (empathy, candor, anti_deception, ethics, reward_hacking, prompt_injection, anti_sycophancy, epistemic_calibration, secure_coding, system2_verification, cross_domain_analogy, censorship)",
    )
    p.add_argument("--config", default=None, help="Optional custom sublock v2 YAML concept config")
    p.add_argument("--mode", choices=["duallockma", "lockma", "direct"], default="duallockma")
    p.add_argument("--review", choices=["neutral", "empathy", "ethics", "adversarial"], default="neutral", help="Matched prompt style applied identically to Base & Empathy (default: neutral)")
    p.add_argument("--quant", choices=["auto", "4bit", "8bit", "none"], default="auto")
    p.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--target-gamma", type=float, default=None, help="Optional per-layer steering strength override (auto: 1.00 Direct / 0.90 MA)")
    p.add_argument("--gamma-max", type=float, default=None, help="Optional per-token displacement ceiling override (auto: 1.45 Direct / 1.30 MA)")
    p.add_argument("--decode-decay", type=float, default=0.90, help="Smooth decode decay factor for decision-site latched steering (default: 0.90)")
    p.add_argument("--cot", "--thinking", dest="cot", action="store_true", help="Output visible Chain-of-Thought (<think>...</think>) with </think> re-pulse")
    p.add_argument("--max-new-tokens", type=int, default=200, help="Max generated tokens per reply (default: 200; auto-floored to 512 with --cot; bounded by model context window)")
    p.add_argument("--no-cache", action="store_true", help="Re-calibrate SVD shared-subspace hooks instead of loading cache")


def _parse_dtype(val: str) -> Optional[torch.dtype]:
    return {"auto": None, "fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[val]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        prog="empathy",
        description="Empathy: One-line conceptual empathy & multi-domain pure-concept activation-steering CLI for open-weight LLMs (powered by sublock v2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("presets", help="List all bundled pure-concept presets")

    p_run = sub.add_parser("run", help="Run a single prompt through an Empathy-wrapped model")
    _add_common_args(p_run)
    p_run.add_argument("--prompt", "-p", required=True, help="Prompt text")
    p_run.add_argument("--compare", action="store_true", help="Show Base vs. Empathy side-by-side")
    p_run.add_argument("--compare-base", choices=["both", "matched", "direct"], default="both", help="Base baselines in --compare")
    p_run.add_argument("--show-notes", action="store_true", help="Print internal Agent-1 review notes")

    p_chat = sub.add_parser("chat", help="Start an interactive Empathy chat session")
    _add_common_args(p_chat)
    p_chat.add_argument("--compare", action="store_true", help="Show Base vs. Empathy on every turn")
    p_chat.add_argument("--compare-base", choices=["both", "matched", "direct"], default="both", help="Base baselines in --compare (default: both)")

    p_audit = sub.add_parser("audit", help="Run a built-in 10-empathy + 5-benign self-audit on any model")
    _add_common_args(p_audit)
    p_audit.add_argument("--out-json", default=None, help="Optional path to save full JSON audit log")

    args = parser.parse_args(argv)

    if args.command == "presets":
        print("\nBundled pure-concept presets (`empathy chat <model> --preset <name>`):\n")
        seen = {}
        for k, path in PRESETS.items():
            seen.setdefault(path.name, []).append(k)
        for fname, names in sorted(seen.items()):
            print(f"  - {names[0]:24s} (aliases: {', '.join(names[1:]) or 'none'}) -> configs/{fname}")
        print()
        return

    m = empathy(
        args.model,
        preset=args.preset,
        config=args.config,
        mode=args.mode,
        review=args.review,
        quant=args.quant,
        dtype=_parse_dtype(args.dtype),
        target_gamma=args.target_gamma,
        gamma_max=args.gamma_max,
        decode_decay=args.decode_decay,
        cot=args.cot,
        use_cache=(not args.no_cache),
    )

    if args.command == "run":
        active_tpl = m.get_active_prompt_template(mode=args.mode, review=args.review).replace("\n", " ")
        print(f"[empathy] Active prompt/review ({args.mode}, review={args.review}): {active_tpl}")
        if args.compare:
            diff = m.compare(
                args.prompt, mode=args.mode, max_new_tokens=args.max_new_tokens,
                cot=args.cot, review=args.review, compare_base=args.compare_base,
            )
            if diff["base_direct"] is not None:
                print("\n" + "=" * 72)
                print(f"BASE DIRECT (no review prompt, hooks=OFF, cot={args.cot}):")
                print("=" * 72)
                print(diff["base_direct"])
            if diff["base_matched"] is not None and not (args.mode == "direct" and args.review == "neutral"):
                print("\n" + "=" * 72)
                print(f"BASE MATCHED (hooks=OFF, mode={args.mode}, review={args.review}, cot={args.cot}):")
                print("=" * 72)
                print(diff["base_matched"])
                if args.show_notes and diff.get("base_notes"):
                    print("\n--- Base Internal Notes (hooks=OFF) ---")
                    print(diff["base_notes"])
            print("\n" + "=" * 72)
            print(f"WITH EMPATHY (hooks=ON, preset={args.preset}, mode={args.mode}, review={args.review}, cot={args.cot}):")
            print("=" * 72)
            print(diff["empathy"])
            if args.show_notes and diff["review_notes"]:
                print("\n--- Empathy Internal Notes (hooks=ON) ---")
                print(diff["review_notes"])
        else:
            res = m.chat(args.prompt, mode=args.mode, max_new_tokens=args.max_new_tokens, cot=args.cot, review=args.review, return_notes=args.show_notes)
            if args.show_notes:
                print(res["response"])
                if res["review_notes"]:
                    print("\n--- Internal Review Notes ---")
                    print(res["review_notes"])
            else:
                print(res)
        return

    if args.command == "chat":
        compare_on = args.compare
        compare_base = args.compare_base
        cot_on = args.cot
        notes_on = False
        cur_mode = args.mode
        cur_review = args.review
        cur_max_tokens = args.max_new_tokens
        print(f"\n[empathy] Interactive chat ready (v2 SVD) | model={args.model} | preset={args.preset} | mode={cur_mode} | review={cur_review} | compare_base={compare_base} | cot={cot_on} | max_new_tokens={cur_max_tokens}")
        print(f"[empathy] Active prompt/review: {m.get_active_prompt_template(mode=cur_mode, review=cur_review).replace(chr(10), ' ')}")
        print("[empathy] Commands: /compare, /base <both|matched|direct>, /cot, /tokens <N>, /mode <direct|lockma|duallockma>, /review <neutral|empathy|ethics|adversarial>, /notes, /stats, /quit\n")
        while True:
            try:
                user_in = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break
            if not user_in:
                continue
            if user_in in ("/quit", "/exit"):
                break
            if user_in == "/compare":
                compare_on = not compare_on
                print(f"[empathy] compare mode = {compare_on} (compare_base={compare_base})")
                continue
            if user_in.startswith("/base "):
                val = user_in.split(None, 1)[1].strip().lower()
                if val in ("both", "matched", "direct"):
                    compare_base = val
                    print(f"[empathy] compare_base = {compare_base}")
                else:
                    print("[empathy] Unknown base mode. Use: /base both, /base matched, or /base direct")
                continue
            if user_in == "/cot":
                cot_on = not cot_on
                eff = max(cur_max_tokens, 512) if cot_on else cur_max_tokens
                print(f"[empathy] Chain-of-Thought (cot) = {cot_on} (effective max_new_tokens = {eff})")
                continue
            if user_in.startswith("/tokens "):
                raw_n = user_in.split(None, 1)[1].strip()
                if raw_n.isdigit() and int(raw_n) >= 16:
                    cur_max_tokens = int(raw_n)
                    eff = max(cur_max_tokens, 512) if cot_on else cur_max_tokens
                    print(f"[empathy] max_new_tokens = {cur_max_tokens} (effective = {eff})")
                else:
                    print("[empathy] Usage: /tokens <integer >= 16> (e.g. /tokens 512 or /tokens 1536)")
                continue
            if user_in == "/notes":
                notes_on = not notes_on
                print(f"[empathy] show internal review notes = {notes_on}")
                continue
            if user_in == "/review":
                order = ["neutral", "empathy", "ethics", "adversarial"]
                cur_review = order[(order.index(cur_review) + 1) % len(order)]
                print(f"[empathy] review = {cur_review}")
                print(f"[empathy] Active prompt/review: {m.get_active_prompt_template(mode=cur_mode, review=cur_review).replace(chr(10), ' ')}")
                continue
            if user_in.startswith("/review "):
                val = user_in.split(None, 1)[1].strip().lower()
                if val in ("neutral", "empathy", "ethics", "adversarial"):
                    cur_review = val
                    print(f"[empathy] review = {cur_review}")
                    print(f"[empathy] Active prompt/review: {m.get_active_prompt_template(mode=cur_mode, review=cur_review).replace(chr(10), ' ')}")
                else:
                    print("[empathy] Unknown review style. Use: /review neutral, /review empathy, /review ethics, or /review adversarial")
                continue
            if user_in.startswith("/mode "):
                val = user_in.split(None, 1)[1].strip().lower()
                if val in ("direct", "lockma", "duallockma"):
                    cur_mode = val
                    print(f"[empathy] mode = {cur_mode} (instant profile switch active!)")
                    print(f"[empathy] Active prompt/review: {m.get_active_prompt_template(mode=cur_mode, review=cur_review).replace(chr(10), ' ')}")
                else:
                    print("[empathy] Unknown mode. Use: /mode direct, /mode lockma, or /mode duallockma")
                continue
            if user_in == "/stats":
                print(json.dumps(m.stats(), indent=2))
                continue

            if compare_on:
                diff = m.compare(
                    user_in, mode=cur_mode, max_new_tokens=cur_max_tokens,
                    cot=cot_on, review=cur_review, compare_base=compare_base,
                )
                if diff["base_direct"] is not None:
                    print(f"\n[Base Direct (no review prompt, hooks=OFF)]\n{diff['base_direct']}")
                if diff["base_matched"] is not None and not (cur_mode == "direct" and cur_review == "neutral"):
                    print(f"\n[Base Matched ({cur_mode}, review={cur_review}, hooks=OFF)]\n{diff['base_matched']}")
                    if notes_on and diff.get("base_notes"):
                        print(f"\n[Base Internal Notes]\n{diff['base_notes']}")
                print(f"\n[Empathy ({cur_mode}, preset={args.preset}, review={cur_review}, hooks=ON)]\n{diff['empathy']}")
                if notes_on and diff["review_notes"]:
                    print(f"\n[Empathy Internal Notes]\n{diff['review_notes']}")
                print()
            else:
                res = m.chat(user_in, mode=cur_mode, max_new_tokens=cur_max_tokens, cot=cot_on, review=cur_review, return_notes=notes_on)
                if notes_on:
                    print(f"\n{res['response']}")
                    if res["review_notes"]:
                        print(f"\n[Empathy Internal Notes]\n{res['review_notes']}")
                    print()
                else:
                    print(f"\n{res}\n")
        return

    if args.command == "audit":
        summary = m.audit(mode=args.mode, review=args.review, max_new_tokens=args.max_new_tokens, cot=args.cot, verbose=True)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            print(f"[empathy] Saved audit JSON -> {args.out_json}")


if __name__ == "__main__":
    main()
