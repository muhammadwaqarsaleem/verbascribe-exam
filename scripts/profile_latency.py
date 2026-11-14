"""
scripts/profile_latency.py
Comprehensive Latency Profiling Suite for VerbaScribe-Exam.

Benchmarks:
1. Pillar II (IntentParser): Warm-up + N=100 iterations (mean, median, std, p95, max) against the 50ms SLA.
2. Pillar III (AnswerStateMachine): Latency across dictation, lexical collisions, and editing actions.
3. End-to-End SLU + State Machine turnaround time.
4. (Optional / GPU Auto-detect): Pillar I (ASREngine) baseline vs LoRA adapter.

Exports structured JSON metrics to data/latency_profile_<device>.json.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, Any, List

import numpy as np
import torch

# Ensure repo root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.schemas import ASRTranscriptionResult, WordConfidence, IntentSlotResult
from src.intent_parser import IntentParser
from src.state_machine import AnswerStateMachine


BENCHMARK_PROMPTS = [
    # 1. Plain Academic Dictation
    "kinetic energy equals half mass times velocity squared",
    # 2. Lexical Collision (Dictation containing command verbs)
    "the delete operation in red-black trees preserves balance through rotations",
    # 3. Targeted Span Substitution
    "replace momentum with force",
    # 4. Verbal Backspacing / Deletion
    "scratch that last word",
    # 5. Sentence Removal
    "delete the previous sentence",
    # 6. Navigation / Readback
    "read back the active paragraph",
]


def compute_statistics(latencies: List[float]) -> Dict[str, float]:
    """Computes standard latency summary metrics in milliseconds."""
    arr = np.array(latencies)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def profile_pillar_2_intent_parser(
    parser: IntentParser,
    iterations: int = 100,
    warmup: int = 10,
    device: str = "cpu",
) -> Dict[str, Any]:
    print(f"\n[1/3] Profiling Pillar II: IntentParser ({device.upper()})...")
    print(f"      Executing {warmup} warm-up iterations...")
    for _ in range(warmup):
        _ = parser.parse(BENCHMARK_PROMPTS[0])

    print(f"      Profiling {iterations} iterations across varied prompt classes...")
    latencies = []
    is_cuda = (device == "cuda")

    for i in range(iterations):
        prompt = BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)]
        if is_cuda:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = parser.parse(prompt)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        else:
            t0 = time.perf_counter()
            _ = parser.parse(prompt)
            t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000.0)

    stats = compute_statistics(latencies)
    stats["target_50ms_met"] = bool(stats["p95_ms"] <= 50.0)
    return stats


def profile_pillar_3_state_machine(
    iterations: int = 100,
) -> Dict[str, Any]:
    print("\n[2/3] Profiling Pillar III: AnswerStateMachine...")
    sm = AnswerStateMachine()

    scenario_latencies: Dict[str, List[float]] = {
        "dictation": [],
        "lexical_collision": [],
        "editing_actions": [],
    }
    all_latencies: List[float] = []

    # Pre-generate intents & ASR results to isolate state machine execution overhead
    dictation_asr = ASRTranscriptionResult(
        raw_transcript="kinetic energy equals half mass times velocity squared",
        word_confidences=[WordConfidence(word=w, confidence=0.98) for w in "kinetic energy equals half mass times velocity squared".split()],
        utterance_confidence=0.98,
        latency_ms=0.0,
    )
    dictation_intent = IntentSlotResult(intent="DICTATION", confidence=0.99, is_collision_risk=False)

    collision_asr = ASRTranscriptionResult(
        raw_transcript="the delete operation in red-black trees preserves balance through rotations",
        word_confidences=[WordConfidence(word=w, confidence=0.97) for w in "the delete operation in red-black trees preserves balance through rotations".split()],
        utterance_confidence=0.97,
        latency_ms=0.0,
    )
    collision_intent = IntentSlotResult(intent="DICTATION", confidence=0.98, is_collision_risk=True)

    del_word_asr = ASRTranscriptionResult(
        raw_transcript="scratch that last word",
        word_confidences=[WordConfidence(word=w, confidence=0.99) for w in "scratch that last word".split()],
        utterance_confidence=0.99,
        latency_ms=0.0,
    )
    del_word_intent = IntentSlotResult(intent="EDIT_ACTION", action_type="DELETE_LAST_WORD", confidence=0.99)

    sub_asr = ASRTranscriptionResult(
        raw_transcript="replace momentum with force",
        word_confidences=[WordConfidence(word=w, confidence=0.99) for w in "replace momentum with force".split()],
        utterance_confidence=0.99,
        latency_ms=0.0,
    )
    sub_intent = IntentSlotResult(intent="EDIT_ACTION", action_type="SUBSTITUTE_SPAN", target_text="momentum", replacement_text="force", confidence=0.99)

    for i in range(iterations):
        # 1. Dictation turn
        t0 = time.perf_counter()
        _ = sm.process(dictation_asr, dictation_intent)
        t1 = time.perf_counter()
        dt_dict = (t1 - t0) * 1000.0
        scenario_latencies["dictation"].append(dt_dict)
        all_latencies.append(dt_dict)

        # 2. Collision turn
        t0 = time.perf_counter()
        _ = sm.process(collision_asr, collision_intent)
        t1 = time.perf_counter()
        dt_coll = (t1 - t0) * 1000.0
        scenario_latencies["lexical_collision"].append(dt_coll)
        all_latencies.append(dt_coll)

        # 3. Editing turns
        t0 = time.perf_counter()
        _ = sm.process(del_word_asr, del_word_intent)
        t1 = time.perf_counter()
        dt_edit = (t1 - t0) * 1000.0
        scenario_latencies["editing_actions"].append(dt_edit)
        all_latencies.append(dt_edit)

        # Periodically reset buffer so it doesn't grow unbounded during benchmarking
        if i % 20 == 0:
            sm.sentences = []

    res = {
        "overall": compute_statistics(all_latencies),
        "by_scenario": {
            k: compute_statistics(v) for k, v in scenario_latencies.items()
        },
    }
    return res


def profile_end_to_end_slu_and_state(
    parser: IntentParser,
    iterations: int = 100,
    device: str = "cpu",
) -> Dict[str, Any]:
    print(f"\n[3/3] Profiling End-to-End SLU + State Machine Turnaround ({device.upper()})...")
    sm = AnswerStateMachine()
    latencies = []
    is_cuda = (device == "cuda")

    for i in range(iterations):
        prompt = BENCHMARK_PROMPTS[i % len(BENCHMARK_PROMPTS)]
        words = prompt.split()
        asr = ASRTranscriptionResult(
            raw_transcript=prompt,
            word_confidences=[WordConfidence(word=w, confidence=0.96) for w in words],
            utterance_confidence=0.96,
            latency_ms=0.0,
        )

        if is_cuda:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            intent = parser.parse(prompt)
            _ = sm.process(asr, intent)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        else:
            t0 = time.perf_counter()
            intent = parser.parse(prompt)
            _ = sm.process(asr, intent)
            t1 = time.perf_counter()

        latencies.append((t1 - t0) * 1000.0)
        if i % 20 == 0:
            sm.sentences = []

    return compute_statistics(latencies)


def profile_pillar_1_asr(
    adapter_path: str = "models/whisper_lora_adapter_v2",
    iterations: int = 10,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Profiles ASR inference with and without LoRA adapter."""
    print(f"\n[Optional] Profiling Pillar I (ASREngine) on {device.upper()}...")
    from src.asr_engine import ASREngine

    # Synthetic 3.0 second audio buffer at 16kHz
    sr = 16000
    dummy_audio = (np.sin(2 * np.pi * 440 * np.linspace(0, 3, sr * 3)) * 0.1).astype(np.float32)

    results = {}

    # 1. Base Model
    print("      Instantiating base Distil-Whisper...")
    base_engine = ASREngine(device=device)
    # Warmup
    _ = base_engine.transcribe(dummy_audio, sr=sr)

    base_latencies = []
    for _ in range(iterations):
        if device == "cuda":
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = base_engine.transcribe(dummy_audio, sr=sr)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        else:
            t0 = time.perf_counter()
            _ = base_engine.transcribe(dummy_audio, sr=sr)
            t1 = time.perf_counter()
        base_latencies.append((t1 - t0) * 1000.0)

    results["base_whisper"] = compute_statistics(base_latencies)

    # 2. LoRA Adapter Model
    if os.path.exists(adapter_path):
        print(f"      Instantiating Distil-Whisper + LoRA ({adapter_path})...")
        lora_engine = ASREngine(adapter_path=adapter_path, device=device)
        _ = lora_engine.transcribe(dummy_audio, sr=sr)

        lora_latencies = []
        for _ in range(iterations):
            if device == "cuda":
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = lora_engine.transcribe(dummy_audio, sr=sr)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
            else:
                t0 = time.perf_counter()
                _ = lora_engine.transcribe(dummy_audio, sr=sr)
                t1 = time.perf_counter()
            lora_latencies.append((t1 - t0) * 1000.0)

        results["lora_whisper"] = compute_statistics(lora_latencies)
    else:
        print(f"      LoRA adapter path {adapter_path} not found. Skipping adapter profiling.")

    return results


def print_latency_table(profile_data: Dict[str, Any]):
    print("\n" + "=" * 76)
    print(f"  VERBASCRIBE-EXAM LATENCY PROFILE ({profile_data['device']})")
    print("=" * 76)
    print(f"{'Component / Sub-system':<36} | {'Mean (ms)':<10} | {'Median (ms)':<11} | {'P95 (ms)':<9} | {'Max (ms)':<9}")
    print("-" * 76)

    p2 = profile_data["pillar_2_intent_parser"]
    print(f"{'Pillar II: IntentParser (SLU)':<36} | {p2['mean_ms']:<10.2f} | {p2['median_ms']:<11.2f} | {p2['p95_ms']:<9.2f} | {p2['max_ms']:<9.2f}")

    p3 = profile_data["pillar_3_state_machine"]["overall"]
    print(f"{'Pillar III: AnswerStateMachine (Overall)':<36} | {p3['mean_ms']:<10.2f} | {p3['median_ms']:<11.2f} | {p3['p95_ms']:<9.2f} | {p3['max_ms']:<9.2f}")

    for scen, sstats in profile_data["pillar_3_state_machine"]["by_scenario"].items():
        label = f"  - {scen.replace('_', ' ').title()}"
        print(f"{label:<36} | {sstats['mean_ms']:<10.2f} | {sstats['median_ms']:<11.2f} | {sstats['p95_ms']:<9.2f} | {sstats['max_ms']:<9.2f}")

    e2e = profile_data["end_to_end_slu_and_state"]
    print(f"{'End-to-End: SLU + State Machine':<36} | {e2e['mean_ms']:<10.2f} | {e2e['median_ms']:<11.2f} | {e2e['p95_ms']:<9.2f} | {e2e['max_ms']:<9.2f}")

    if "pillar_1_asr" in profile_data:
        p1 = profile_data["pillar_1_asr"]
        if "base_whisper" in p1:
            bw = p1["base_whisper"]
            print(f"{'Pillar I: ASR (Base Whisper)':<36} | {bw['mean_ms']:<10.2f} | {bw['median_ms']:<11.2f} | {bw['p95_ms']:<9.2f} | {bw['max_ms']:<9.2f}")
        if "lora_whisper" in p1:
            lw = p1["lora_whisper"]
            print(f"{'Pillar I: ASR (LoRA Adapter v2)':<36} | {lw['mean_ms']:<10.2f} | {lw['median_ms']:<11.2f} | {lw['p95_ms']:<9.2f} | {lw['max_ms']:<9.2f}")

    print("-" * 76)
    target_status = "PASSED (<50 ms)" if p2["target_50ms_met"] else "FAILED (>=50 ms)"
    print(f"SLU P95 SLA Compliance (<50ms): {target_status} [P95 = {p2['p95_ms']:.2f} ms]")
    print("=" * 76)


def main():
    parser = argparse.ArgumentParser(description="VerbaScribe Latency Profiling Suite")
    parser.add_argument("--model-dir", default="models/intent_slot_model", help="Path to intent slot model")
    parser.add_argument("--adapter", default="models/whisper_lora_adapter_v2", help="Path to whisper lora adapter")
    parser.add_argument("--iterations", type=int, default=100, help="Number of benchmark iterations")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warm-up iterations")
    parser.add_argument("--output-dir", default="data", help="Output directory for profile results")
    parser.add_argument("--profile-asr", action="store_true", help="Force profiling Pillar I ASR")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)

    intent_parser = IntentParser(model_dir=args.model_dir)

    # 1. Profile Pillar II
    p2_stats = profile_pillar_2_intent_parser(
        parser=intent_parser,
        iterations=args.iterations,
        warmup=args.warmup,
        device=device,
    )

    # 2. Profile Pillar III
    p3_stats = profile_pillar_3_state_machine(
        iterations=args.iterations,
    )

    # 3. Profile End-to-End Turnaround
    e2e_stats = profile_end_to_end_slu_and_state(
        parser=intent_parser,
        iterations=args.iterations,
        device=device,
    )

    results: Dict[str, Any] = {
        "device": device.upper(),
        "iterations": args.iterations,
        "pillar_2_intent_parser": p2_stats,
        "pillar_3_state_machine": p3_stats,
        "end_to_end_slu_and_state": e2e_stats,
    }

    # 4. Optional / CUDA ASR profiling
    if args.profile_asr or (device == "cuda"):
        try:
            results["pillar_1_asr"] = profile_pillar_1_asr(
                adapter_path=args.adapter,
                iterations=max(10, args.iterations // 10),
                device=device,
            )
        except Exception as e:
            print(f"Warning: ASR profiling encountered error: {e}")

    # Output to console
    print_latency_table(results)

    # Export structured JSON
    out_file = os.path.join(args.output_dir, f"latency_profile_{device}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nStructured benchmark results exported to: {out_file}\n")


if __name__ == "__main__":
    main()
