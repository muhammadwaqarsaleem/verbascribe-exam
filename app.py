"""
VerbaScribe-Exam: live demo interface (Pillar III, Saad).

Pipeline
--------
    speech / typed text -> ASR -> IntentParser -> AnswerStateMachine -> AuditoryLoop (TTS)
          (Pillar I)     (Pillar II)             (Pillar III)          (Pillar III)

Run from the repository root:

    python app.py                      # auto: real IntentParser if weights exist
    python app.py --parser rules       # force the built-in rule-based stand-in
    python app.py --parser real        # fail loudly if the weights cannot be loaded
    python app.py --adapter models/whisper_lora   # Ali's LoRA adapter for the mic demo
    python app.py --no-tts             # never speak aloud (silent demo / no speakers)

Speech sources (pick one in the UI)
-----------------------------------
* Typed text         : you type what the student "says". Words listed as uncertain get a low
                       confidence, so you can demo the 140 WPM slowdown without a microphone.
* Microphone         : live audio through ASREngine (Distil-Whisper, optional LoRA adapter).
                       The model is loaded on first use, so the app starts instantly.

The IntentParser needs Waqar's weights in models/intent_slot_model/ (pytorch_model.bin). Until
they are there, `--parser auto` falls back to RuleBasedParser below so the UI still works.
"""
from __future__ import annotations

import argparse
import html
import os
import re
import string
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.auditory_loop import AuditoryLoop, Segment  # noqa: E402
from src.schemas import (  # noqa: E402
    ASRTranscriptionResult,
    IntentSlotResult,
    SystemResponse,
    WordConfidence,
)
from src.state_machine import AnswerStateMachine  # noqa: E402

DEFAULT_MODEL_DIR = ROOT / "models" / "intent_slot_model"
TAU_DEFAULT = 0.93  # confidence threshold from the Pillar III execution contract
NORMAL_WPM, SLOW_WPM = 200, 140
SLU_BUDGET_MS = 50.0  # latency target for IntentParser.parse() (final report, Section 4)

SRC_TYPED = "Typed text (simulated speech)"
SRC_MIC = "Microphone (Distil-Whisper)"

_PUNCT = string.punctuation + " "


def _key(token: str) -> str:
    return token.strip(_PUNCT).lower()


# --------------------------------------------------------------------------- #
# Pillar II stand-in (only used while the real weights are unavailable)
# --------------------------------------------------------------------------- #
class RuleBasedParser:
    """Regex stand-in with the same `parse(text) -> IntentSlotResult` interface as IntentParser.

    NOT the project's SLU model: it only exists so the UI and state machine can be demonstrated
    before the weights are downloaded. Commands must *start* with the command word, which is
    how it stays correct on collision sentences such as "the delete operation in red-black trees".
    """

    name = "rule-based stand-in"

    _CLEAR = re.compile(r"^(?:clear|wipe|erase|delete)\s+(?:the\s+|my\s+)?(?:whole\s+|entire\s+)?"
                        r"(?:buffer|answer|everything|all)\b|^start over\b")
    _SUBST = re.compile(r"^(?:replace|change)\s+(?P<t>.+?)\s+(?:with|to)\s+(?P<r>.+)$")
    _MEANT = re.compile(r"^i meant\s+(?P<r>.+)$")
    _DEL_SENT = re.compile(r"^(?:delete|erase|remove|scratch)\b.*\b(?:last|previous)\s+sentence\b")
    _DEL_WORD = re.compile(r"^(?:delete|erase|remove|scratch)\b.*\b(?:last|previous)\s+word\b")
    _DEL_SPAN = re.compile(r"^(?:delete|erase|remove)\s+(?:the\s+(?:phrase|words?)\s+)?(?P<t>.+)$")
    _NAV = re.compile(r"^(?:read|what is|what's|go to|repeat)\b")
    _TRIGGERS = ("delete", "replace", "clear", "scratch")

    def parse(self, text: str) -> IntentSlotResult:
        t = " ".join(_key(w) for w in text.split() if _key(w))

        def edit(action, target=None, replacement=None):
            return IntentSlotResult(
                intent="EDIT_ACTION", action_type=action, target_text=target,
                replacement_text=replacement, confidence=0.95,
            )

        if self._CLEAR.search(t):
            return edit("CLEAR_BUFFER")
        if m := self._SUBST.match(t):
            return edit("SUBSTITUTE_SPAN", m["t"], m["r"])
        if m := self._MEANT.match(t):
            return edit("SUBSTITUTE_SPAN", None, m["r"])
        if self._DEL_SENT.match(t):
            return edit("DELETE_LAST_SENTENCE")
        if self._DEL_WORD.match(t):
            return edit("DELETE_LAST_WORD")
        if m := self._DEL_SPAN.match(t):
            return edit("DELETE_SPAN", m["t"])
        if self._NAV.match(t):
            whole = any(k in t for k in ("paragraph", "buffer", "beginning", "everything", "all"))
            return IntentSlotResult(
                intent="NAVIGATION",
                action_type="READBACK_ALL" if whole else "READBACK_LAST_SENTENCE",
                confidence=0.95,
            )
        return IntentSlotResult(
            intent="DICTATION",
            confidence=0.90,
            is_collision_risk=any(k in t for k in self._TRIGGERS),
        )


def load_parser(mode: str, model_dir: Path) -> Tuple[Any, str, Optional[str]]:
    """Return (parser, label, warning). `mode` is auto | real | rules."""
    if mode == "rules":
        return RuleBasedParser(), RuleBasedParser.name, None
    try:
        weights = Path(model_dir) / "pytorch_model.bin"
        if not weights.exists():
            raise FileNotFoundError(
                f"{weights} not found. Extract Waqar's weights into models/intent_slot_model/."
            )
        from src.intent_parser import IntentParser  # imports torch + transformers

        return IntentParser(model_dir=str(model_dir)), "IntentParser (DistilBERT joint intent-slot)", None
    except Exception as exc:  # missing weights, no torch, no internet for the base model, ...
        if mode == "real":
            raise
        return RuleBasedParser(), RuleBasedParser.name, f"{type(exc).__name__}: {exc}"


# --------------------------------------------------------------------------- #
# Pillar I: ASR sources
# --------------------------------------------------------------------------- #
def simulated_asr(text: str, uncertain: set, high: float = 0.97, low: float = 0.62) -> ASRTranscriptionResult:
    """Build an ASRTranscriptionResult from typed text, mirroring ASREngine's output shape:
    raw_transcript keeps punctuation, word_confidences are punctuation-stripped."""
    t0 = time.perf_counter()
    confs = []
    for tok in text.split():
        bare = tok.strip(_PUNCT)
        if bare:
            confs.append(WordConfidence(word=bare, confidence=low if _key(tok) in uncertain else high))
    utt = float(np.exp(np.mean(np.log([c.confidence for c in confs])))) if confs else 0.0
    return ASRTranscriptionResult(
        raw_transcript=text.strip(),
        word_confidences=confs,
        utterance_confidence=min(utt, 1.0),
        latency_ms=(time.perf_counter() - t0) * 1000,
    )


def prepare_audio(audio: Any) -> Tuple[np.ndarray, int]:
    """Robust audio preprocessor for Gradio mic input.
    Accepts (sr, ndarray), filepath string, dict, or numpy array,
    converting to 16 kHz mono float32 for Whisper without failing if ffmpeg is missing."""
    if audio is None:
        raise ValueError("Record something with the microphone first.")

    sr = 16000
    data = None

    if isinstance(audio, tuple) and len(audio) == 2:
        sr, data = audio
    elif isinstance(audio, str):  # file path passed by Gradio
        if not os.path.exists(audio):
            raise ValueError(f"Audio file not found: {audio}")
        try:
            import soundfile as sf
            data, sr = sf.read(audio)
        except Exception:
            try:
                from scipy.io import wavfile
                sr, data = wavfile.read(audio)
            except Exception:
                import torchaudio
                waveform, sr = torchaudio.load(audio)
                data = waveform.numpy().T
    elif isinstance(audio, dict):
        if "array" in audio and "sample_rate" in audio:
            data = audio["array"]
            sr = audio["sample_rate"]
        elif "path" in audio:
            return prepare_audio(audio["path"])
        else:
            raise ValueError("Unsupported audio dictionary format from Gradio.")
    elif isinstance(audio, np.ndarray):
        data = audio
        sr = 16000
    else:
        raise ValueError(f"Unrecognized audio input type: {type(audio)}")

    data = np.asarray(data)
    if data.size == 0:
        raise ValueError("Recorded audio was empty. Please speak and record again.")

    # Convert integer samples to float32 in [-1.0, 1.0]
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        data = data.astype(np.float32) / max_val
    else:
        data = data.astype(np.float32)

    # Convert multi-channel / stereo to mono
    if data.ndim > 1:
        data = data.mean(axis=-1)

    data = data.flatten()

    # Resample to 16,000 Hz if necessary
    if sr != 16000:
        try:
            import librosa
            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        except Exception:
            try:
                import scipy.signal
                gcd = np.gcd(sr, 16000)
                data = scipy.signal.resample_poly(data, 16000 // gcd, sr // gcd).astype(np.float32)
            except Exception:
                duration = len(data) / sr
                target_samples = int(round(duration * 16000))
                orig_t = np.linspace(0, duration, len(data), endpoint=False)
                target_t = np.linspace(0, duration, target_samples, endpoint=False)
                data = np.interp(target_t, orig_t, data).astype(np.float32)

    if len(data) == 0:
        raise ValueError("Audio buffer was empty after preprocessing.")

    return data.astype(np.float32), 16000


# --------------------------------------------------------------------------- #
# Pipeline (UI independent, so it can be tested without Gradio)
# --------------------------------------------------------------------------- #
@dataclass
class TurnResult:
    source: str
    transcript: str
    response: SystemResponse
    plan: List[Segment]
    asr: Optional[ASRTranscriptionResult] = None
    intent: Optional[IntentSlotResult] = None
    asr_ms: float = 0.0
    slu_ms: float = 0.0
    state_ms: float = 0.0


@dataclass
class Session:
    """Per-browser-tab state: one exam answer and its turn log."""
    sm: AnswerStateMachine = field(default_factory=lambda: AnswerStateMachine(
        tau=TAU_DEFAULT, normal_wpm=NORMAL_WPM, slow_wpm=SLOW_WPM))
    log: List[List[Any]] = field(default_factory=list)
    pending_reset: bool = False


class Pipeline:
    """Models shared by every session: parser, (lazy) Whisper engine, TTS loop."""

    def __init__(self, parser, adapter_path: Optional[str] = None, backend=None):
        self.parser = parser
        self.adapter_path = adapter_path
        self.loop = AuditoryLoop(backend=backend, normal_wpm=NORMAL_WPM, slow_wpm=SLOW_WPM)
        self._engine = None
        self._engine_lock = threading.Lock()
        self._tts_lock = threading.Lock()

    # ---- ASR ---------------------------------------------------------------- #
    def _asr_engine(self):
        with self._engine_lock:
            if self._engine is None:
                try:
                    from src.asr_engine import ASREngine

                    adapter_desc = f" with LoRA adapter from '{self.adapter_path}'" if self.adapter_path else " (base model)"
                    print(f"[app] Initializing Distil-Whisper ASR engine{adapter_desc}...")
                    t0 = time.perf_counter()
                    self._engine = ASREngine(adapter_path=self.adapter_path)
                    print(f"[app] ASREngine ready in {time.perf_counter() - t0:.2f}s.")
                except Exception as exc:
                    raise RuntimeError(
                        f"Could not load the ASR model ({type(exc).__name__}: {exc}). "
                        "It needs torch/transformers, an internet connection for distil-small.en "
                        "on first run, and a valid --adapter path if one is given."
                    ) from exc
            return self._engine

    def transcribe(self, source: str, typed: str = "", uncertain: str = "", audio=None) -> ASRTranscriptionResult:
        if source == SRC_MIC:
            if audio is None:
                raise ValueError("Record something with the microphone first.")
            samples, sr = prepare_audio(audio)
            return self._asr_engine().transcribe(samples, sr)
        if not (typed or "").strip():
            raise ValueError("Type what the student says first.")
        words = {_key(w) for w in re.split(r"[,\s]+", uncertain or "") if _key(w)}
        return simulated_asr(typed, words)

    # ---- SLU + state machine ----------------------------------------------- #
    def run_turn(self, sm: AnswerStateMachine, asr: ASRTranscriptionResult, source: str) -> TurnResult:
        text = asr.raw_transcript.strip()
        t0 = time.perf_counter()
        if not text:  # silence: skip the model, the state machine answers "I didn't catch that."
            intent = IntentSlotResult(intent="DICTATION", confidence=0.0)
            t1 = time.perf_counter()
            response = sm.process(asr, intent)
            t2 = time.perf_counter()
            return TurnResult(
                source=source, transcript="", response=response, plan=self.loop.plan(response),
                asr=asr, intent=intent, asr_ms=asr.latency_ms,
                slu_ms=(t1 - t0) * 1000, state_ms=(t2 - t1) * 1000,
            )

        # Check if text contains multiple punctuated sentences (e.g. 30s continuous speech)
        sents = [s.strip() for s in re.split(r'(?<=[.?!])\s+', text) if s.strip()]
        if len(sents) <= 1:
            intent = self.parser.parse(text)
            t1 = time.perf_counter()
            response = sm.process(asr, intent)
            t2 = time.perf_counter()
            return TurnResult(
                source=source, transcript=text, response=response, plan=self.loop.plan(response),
                asr=asr, intent=intent, asr_ms=asr.latency_ms,
                slu_ms=(t1 - t0) * 1000, state_ms=(t2 - t1) * 1000,
            )

        # Multi-sentence continuous speech: process each sentence sequentially
        last_intent = None
        responses: List[SystemResponse] = []
        all_plans = []
        w_offset = 0
        total_slu_ms = 0.0
        total_state_ms = 0.0

        for s in sents:
            ts0 = time.perf_counter()
            s_intent = self.parser.parse(s)
            ts1 = time.perf_counter()
            total_slu_ms += (ts1 - ts0) * 1000

            s_words = s.split()
            s_confs = asr.word_confidences[w_offset : w_offset + len(s_words)]
            w_offset += len(s_words)
            u_conf = min((c.confidence for c in s_confs), default=asr.utterance_confidence)
            s_asr = ASRTranscriptionResult(
                raw_transcript=s,
                word_confidences=s_confs if s_confs else [WordConfidence(word=w, confidence=u_conf) for w in s_words],
                utterance_confidence=u_conf,
                latency_ms=0.0,
            )

            ts2 = time.perf_counter()
            s_resp = sm.process(s_asr, s_intent)
            ts3 = time.perf_counter()
            total_state_ms += (ts3 - ts2) * 1000

            last_intent = s_intent
            # End each reply with a full stop so consecutive replies don't run together.
            said = s_resp.spoken_feedback.strip()
            if said and not said.endswith((".", "?", "!")):
                s_resp = s_resp.model_copy(update={"spoken_feedback": f"{said}."})
            responses.append(s_resp)
            # Planned per reply, so a word flagged in one sentence doesn't slow down another.
            all_plans.extend(self.loop.plan(s_resp))

        # The turn's response reports every reply; the buffer is the final one.
        flagged = [t for r in responses for t in r.flagged_low_confidence_tokens]
        response = SystemResponse(
            buffer_state=sm.render(),
            spoken_feedback=" ".join(r.spoken_feedback for r in responses),
            tts_rate=SLOW_WPM if flagged else NORMAL_WPM,
            flagged_low_confidence_tokens=flagged,
        )

        return TurnResult(
            source=source, transcript=text, response=response, plan=all_plans,
            asr=asr, intent=last_intent, asr_ms=asr.latency_ms,
            slu_ms=total_slu_ms, state_ms=total_state_ms,
        )

    def run_undo(self, sm: AnswerStateMachine) -> TurnResult:
        response = sm.undo()
        return TurnResult(source="Undo button", transcript="(undo)", response=response,
                          plan=self.loop.plan(response))

    def run_redo(self, sm: AnswerStateMachine) -> TurnResult:
        response = sm.redo()
        return TurnResult(source="Redo button", transcript="(redo)", response=response,
                          plan=self.loop.plan(response))

    # ---- TTS ----------------------------------------------------------------- #
    def speak_async(self, plan: List[Segment]) -> None:
        """Dispatches playback of a turn's whole speech plan to a non-blocking daemon thread.
        Windows COM is properly initialized/uninitialized per thread.
        Never blocks or deadlocks the caller or Gradio request worker thread."""
        if not plan:
            return

        def _worker():
            with self._tts_lock:
                if sys.platform.startswith("win"):
                    try:
                        import comtypes
                        comtypes.CoInitialize()
                    except Exception:
                        pass
                try:
                    self.loop.speak_segments(plan)
                except Exception as exc:
                    print(f"[app][TTS] Background playback note: {type(exc).__name__}: {exc}")
                finally:
                    if sys.platform.startswith("win"):
                        try:
                            import comtypes
                            comtypes.CoUninitialize()
                        except Exception:
                            pass

        threading.Thread(target=_worker, daemon=True).start()

    def speak(self, response: SystemResponse) -> Optional[str]:
        """Speak on the machine running the app. Returns an error message, or None on success."""
        with self._tts_lock:
            try:
                self.loop.speak(response)
                return None
            except Exception as exc:
                return (f"{type(exc).__name__}: {exc}. On Linux install espeak-ng; "
                        "on Windows/macOS check that pyttsx3 is installed.")


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def highlight(sm: AnswerStateMachine) -> str:
    """Answer buffer as HTML. Words below tau get a fixed amber highlight; hover shows the
    confidence. (gr.HighlightedText ignored our color_map and picked random colours.)"""
    spans = []
    for s in sm.sentences:
        for w in s:
            text = html.escape(w.text)
            if w.conf < sm.tau:
                spans.append(
                    f'<mark style="background:#f59e0b;color:#111;padding:1px 5px;border-radius:4px" '
                    f'title="confidence {w.conf:.2f}">{text}</mark>'
                )
            else:
                spans.append(text)
    if not spans:
        return '<div style="opacity:.6;padding:8px">(answer is empty)</div>'
    return f'<div style="line-height:2;font-size:1.05em;padding:8px">{" ".join(spans)}</div>'


def plan_rows(plan: List[Segment]) -> List[List[Any]]:
    return [[s.text, s.rate, "slowed" if s.rate == SLOW_WPM else "normal"] for s in plan]


def metrics_md(pipe: Pipeline, tr: TurnResult) -> str:
    if tr.asr is None:
        return ""
    overhead = pipe.loop.overhead_vs_normal(tr.plan) if tr.plan else 0.0
    ok = "✅" if tr.slu_ms <= SLU_BUDGET_MS else "⚠️"
    return (
        f"**ASR** {tr.asr_ms:.0f} ms &nbsp;·&nbsp; **SLU** {tr.slu_ms:.1f} ms {ok} "
        f"(target ≤ {SLU_BUDGET_MS:.0f} ms) &nbsp;·&nbsp; **State machine** {tr.state_ms:.2f} ms "
        f"&nbsp;·&nbsp; **Extra listening time vs. all-normal speed** {overhead:+.1%}"
    )


def status_md(sm: AnswerStateMachine, note: str = "") -> str:
    parts = []
    if getattr(sm, "is_pending", False) or getattr(sm, "_pending", None) is not None:
        parts.append("⚠️ **Waiting for confirmation.** Say or click **Yes** to confirm, **No** to cancel.")
    if note:
        parts.append(note)
    return "  \n".join(parts)


def trace_dict(tr: TurnResult) -> Dict[str, Any]:
    out: Dict[str, Any] = {"source": tr.source}
    if tr.asr is not None:
        out["asr"] = tr.asr.model_dump()
    if tr.intent is not None:
        out["intent_slot"] = tr.intent.model_dump()
    out["system_response"] = tr.response.model_dump()
    return out


def log_row(n: int, tr: TurnResult) -> List[Any]:
    i = tr.intent
    return [
        n, tr.source, tr.transcript,
        i.intent if i else "-", (i.action_type or "-") if i else "-",
        f"{i.confidence:.2f}" if i else "-",
        tr.response.spoken_feedback, tr.response.tts_rate,
    ]


LOG_HEADERS = ["#", "Source", "Transcript", "Intent", "Action", "Intent conf.", "Spoken feedback", "WPM"]


# --------------------------------------------------------------------------- #
# Gradio UI
# --------------------------------------------------------------------------- #
MODE_GUIDES = {
    SRC_TYPED: (
        "💡 **Typed Text Mode**: Type what the student dictates or commands. "
        "Optionally type comma-separated words in *uncertain words* to simulate ASR confidences < τ=0.93."
    ),
    SRC_MIC: (
        "💡 **Microphone Mode**: Live acoustic pipeline. Click the microphone icon below to record your voice, "
        "then click **Process utterance**. Distil-Whisper + Ali's LoRA adapter transcribe speech and extract posteriors."
    ),
}


# Walk-through shown in the "Examples" accordion. It is meant to be played top to bottom on one
# answer that starts empty: row 5 relies on rows 1-4, row 7 is a safe no-op only because
# "the operation" is not in the answer yet (row 8 adds it), and row 9 undoes row 8.
# Columns: (what to type or say, words to put in the "unsure" box, what to do afterwards).
EXAMPLES: List[Tuple[str, str, str]] = [
    ("Kinetic energy equals half mass times velocity squared.", "equals", ""),
    ("Momentum is conserved in a closed system.", "", ""),
    ("delete the last word", "", ""),
    ("replace momentum with force", "", ""),
    ("delete the last sentence", "", ""),
    ("read everything back", "", ""),
    ("delete the operation", "", ""),
    ("The delete operation in red-black trees runs in logarithmic time.", "", ""),
    ("", "", "Click ↩ Undo"),
    ("clear everything", "", "Click No"),
    ("clear everything", "", "Click Yes"),
]
EXAMPLE_HEADERS = ["#", "Type (or say)", "Unsure words", "Then"]


def example_rows() -> List[List[str]]:
    return [[str(n), text or "-", unsure or "-", then or "-"]
            for n, (text, unsure, then) in enumerate(EXAMPLES, start=1)]


def build_ui(pipe: Pipeline, parser_label: str, parser_warning: Optional[str], tts_default: bool):
    import gradio as gr

    def pack(sess: Session, tr: TurnResult, note: str = "", clear_inputs: bool = True):
        is_pending = getattr(sess.sm, "is_pending", False)
        return (
            sess,
            highlight(sess.sm),
            tr.response.spoken_feedback,
            plan_rows(tr.plan),
            metrics_md(pipe, tr),
            status_md(sess.sm, note),
            trace_dict(tr),
            sess.log,
            "" if clear_inputs else gr.update(),
            None if clear_inputs else gr.update(),
            gr.update(interactive=is_pending),
            gr.update(interactive=is_pending),
            gr.update(interactive=sess.sm.can_undo),
            gr.update(interactive=sess.sm.can_redo),
        )

    def empty_pack(sess: Session, note: str = ""):
        is_pending = getattr(sess.sm, "is_pending", False)
        return (
            sess,
            highlight(sess.sm),
            "",
            [],
            "",
            status_md(sess.sm, note),
            {},
            sess.log,
            "",
            None,
            gr.update(interactive=is_pending),
            gr.update(interactive=is_pending),
            gr.update(interactive=sess.sm.can_undo),
            gr.update(interactive=sess.sm.can_redo),
        )

    def turn(sess, source, typed, uncertain, audio, tau, speak):
        sess = sess or Session()
        sess.sm.tau = float(tau)
        try:
            asr = pipe.transcribe(source, typed, uncertain, audio)
        except ValueError as exc:  # user mistake: keep what they typed, just tell them
            gr.Warning(str(exc))
            return pack(sess, TurnResult("-", "", SystemResponse(
                buffer_state=sess.sm.render(), spoken_feedback="", tts_rate=NORMAL_WPM), []),
                note=f"ℹ️ {exc}", clear_inputs=False)
        except RuntimeError as exc:
            raise gr.Error(str(exc))

        tr = pipe.run_turn(sess.sm, asr, source)
        sess.log.append(log_row(len(sess.log) + 1, tr))

        if speak and tr.plan:
            pipe.speak_async(tr.plan)
            note = "🔊 Speaking in background (200/140 WPM)..."
        else:
            note = "✅ Utterance processed."

        return pack(sess, tr, note=note)

    def quick(word):
        def handler(sess, tau, speak):
            return turn(sess, SRC_TYPED, word, "", None, tau, speak)
        return handler

    def undo(sess, tau, speak):
        sess = sess or Session()
        sess.sm.tau = float(tau)
        tr = pipe.run_undo(sess.sm)
        sess.log.append(log_row(len(sess.log) + 1, tr))
        if speak and tr.plan:
            pipe.speak_async(tr.plan)
            note = "🔊 Speaking in background (200/140 WPM)..."
        else:
            note = "↩ Action undone."
        return pack(sess, tr, note=note)

    def redo(sess, tau, speak):
        sess = sess or Session()
        sess.sm.tau = float(tau)
        tr = pipe.run_redo(sess.sm)
        sess.log.append(log_row(len(sess.log) + 1, tr))
        if speak and tr.plan:
            pipe.speak_async(tr.plan)
            note = "🔊 Speaking in background (200/140 WPM)..."
        else:
            note = "↪ Action redone."
        return pack(sess, tr, note=note)

    def reset(sess, tau, speak):
        sess = sess or Session()
        sess.sm.tau = float(tau)
        if sess.sm.is_empty:
            return empty_pack(sess, "Answer buffer is already empty.")
        asr = ASRTranscriptionResult(
            raw_transcript="clear the buffer",
            word_confidences=[],
            utterance_confidence=1.0,
            latency_ms=0.0,
        )
        intent = IntentSlotResult(
            intent="EDIT_ACTION",
            action_type="CLEAR_BUFFER",
            confidence=1.0,
        )
        response = sess.sm.process(asr, intent)
        plan = pipe.loop.plan(response)
        tr = TurnResult(
            source="New answer button",
            transcript="clear the buffer",
            response=response,
            plan=plan,
            asr=asr,
            intent=intent,
        )
        sess.log.append(log_row(len(sess.log) + 1, tr))
        if speak and plan:
            pipe.speak_async(plan)
            note = "🔊 Confirm starting new answer: Click Yes or No."
        else:
            note = "⚠️ Confirm starting new answer: Click Yes or No."
        return pack(sess, tr, note=note, clear_inputs=False)

    def load_example(evt: gr.SelectData):
        """Clicking a row of the Examples table loads it into the input boxes."""
        try:
            text, unsure, then = EXAMPLES[int(evt.row_value[0]) - 1]  # "#" column, so sorting is safe
        except (TypeError, ValueError, IndexError):
            return gr.update(), gr.update(), gr.update()
        if not text:  # a button-only step such as Undo: nothing to type
            gr.Info(f"Step {evt.row_value[0]}: {then[:1].lower() + then[1:]}.")
            return gr.update(), gr.update(), gr.update()
        if then:
            gr.Info(f"Step {evt.row_value[0]}: press Process utterance, then {then[:1].lower() + then[1:]}.")
        return gr.update(value=SRC_TYPED), text, unsure

    # Gradio only passes `evt` if it can resolve the annotation to gr.SelectData. With
    # `from __future__ import annotations` it is a string, and `gr` is local to this function,
    # so set the real class explicitly.
    load_example.__annotations__["evt"] = gr.SelectData

    def toggle_source(source):
        typed = source == SRC_TYPED
        guide = MODE_GUIDES.get(source, "")
        return (
            gr.update(visible=typed),
            gr.update(visible=typed),
            gr.update(visible=source == SRC_MIC),
            gr.update(value=guide),
        )

    with gr.Blocks(title="VerbaScribe-Exam") as demo:
        gr.Markdown(
            "# 🎙️ VerbaScribe-Exam\n"
            "Hands-free exam answering for students with motor impairments. Dictate your answer, "
            "edit it by voice, and have it read back. Words the speech recogniser was unsure "
            "about are read **more slowly** (140 WPM instead of 200 WPM) so you can catch errors."
        )
        banner = f"**Intent parser:** {parser_label}"
        if parser_warning:
            banner += (f"  \n⚠️ Real model not loaded, using the stand-in instead. "
                       f"Reason: `{parser_warning}`")
        gr.Markdown(banner)

        session = gr.State(None)

        with gr.Row():
            with gr.Column(scale=5):
                source = gr.Radio([SRC_TYPED, SRC_MIC], value=SRC_TYPED, label="Speech source")
                mode_guide = gr.Markdown(value=MODE_GUIDES[SRC_TYPED])
                typed = gr.Textbox(
                    label="What the student says", lines=2,
                    placeholder="e.g. Kinetic energy equals half mass times velocity squared.",
                )
                uncertain = gr.Textbox(
                    label="Words the ASR is unsure about (comma-separated)",
                    placeholder="e.g. equals, velocity",
                    info="These get confidence 0.62 instead of 0.97, so they fall below τ.",
                )
                mic = gr.Audio(sources=["microphone"], type="numpy", label="Microphone (Distil-Whisper)", visible=False)
                
                speak = gr.Checkbox(
                    value=tts_default,
                    label="🔊 Enable spoken TTS audio (200/140 WPM)",
                    info="Speaks in non-blocking background thread. When unchecked, speech plans are displayed visually."
                )

                with gr.Row():
                    send = gr.Button("▶ Process utterance", variant="primary")
                    yes = gr.Button("Yes", interactive=False)
                    no = gr.Button("No", interactive=False)
                with gr.Row():
                    undo_btn = gr.Button("↩ Undo", interactive=False)
                    redo_btn = gr.Button("↪ Redo", interactive=False)
                    reset_btn = gr.Button("🗑 New answer")
                with gr.Accordion("Settings", open=False):
                    tau = gr.Slider(0.50, 1.00, value=TAU_DEFAULT, step=0.01,
                                    label="Confidence threshold τ",
                                    info="Words below τ are flagged and read slowly.")

            with gr.Column(scale=6):
                status = gr.Markdown()
                gr.Markdown("**Answer buffer** (<mark style='background:#f59e0b;color:#111;padding:1px 5px;"
                            "border-radius:4px'>amber</mark> = below τ)")
                buffer = gr.HTML(value=highlight(AnswerStateMachine()))
                feedback = gr.Textbox(label="Spoken feedback", interactive=False, lines=2)
                plan = gr.Dataframe(headers=["Segment", "WPM", "Speed"], value=[],
                                    interactive=False, wrap=True, label="Speech plan")
                metrics = gr.Markdown()

        with gr.Accordion("Examples", open=False):
            gr.Markdown(
                "Play these **top to bottom on one answer**, starting from an empty buffer (rows build on "
                "each other). Click a row to load it into the text box, then press **Process utterance**."
            )
            examples_table = gr.Dataframe(
                headers=EXAMPLE_HEADERS, value=example_rows(), datatype="str", interactive=False,
                wrap=True, column_widths=["6%", "52%", "16%", "26%"], show_label=False,
            )

        with gr.Accordion("Pipeline trace (ASR → SLU → state machine)", open=False):
            trace = gr.JSON(label="Last turn")
        with gr.Accordion("Turn history", open=False):
            log = gr.Dataframe(headers=LOG_HEADERS, value=[], interactive=False, wrap=True)

        outs = [session, buffer, feedback, plan, metrics, status, trace, log, typed, mic, yes, no, undo_btn, redo_btn]
        turn_in = [session, source, typed, uncertain, mic, tau, speak]

        source.change(toggle_source, source, [typed, uncertain, mic, mode_guide])
        examples_table.select(load_example, None, [source, typed, uncertain])
        send.click(turn, turn_in, outs)
        typed.submit(turn, turn_in, outs)
        yes.click(quick("yes"), [session, tau, speak], outs)
        no.click(quick("no"), [session, tau, speak], outs)
        undo_btn.click(undo, [session, tau, speak], outs)
        redo_btn.click(redo, [session, tau, speak], outs)
        reset_btn.click(reset, [session, tau, speak], outs)

    return demo


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="VerbaScribe-Exam live demo")
    ap.add_argument("--parser", choices=["auto", "real", "rules"], default="auto",
                    help="auto: real IntentParser if the weights load, else rule-based stand-in")
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="IntentParser weights folder")
    ap.add_argument("--adapter", default=None, help="Ali's LoRA adapter folder (microphone mode)")
    ap.add_argument("--tts", action="store_true", default=False, help="start with spoken TTS feedback enabled")
    ap.add_argument("--no-tts", action="store_true", help="start with spoken feedback switched off")
    ap.add_argument("--preload-asr", action="store_true", help="preload ASR model on startup so first mic click is fast")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public Gradio link")
    args = ap.parse_args(argv)

    tts_default = args.tts and not args.no_tts

    parser, label, warning = load_parser(args.parser, Path(args.model_dir))
    print(f"[app] intent parser: {label}")
    if warning:
        print(f"[app] WARNING: real IntentParser unavailable -> {warning}")

    pipe = Pipeline(parser, adapter_path=args.adapter)
    if args.preload_asr:
        print("[app] Preloading ASR engine...")
        _ = pipe._asr_engine()

    demo = build_ui(pipe, label, warning, tts_default=tts_default)
    demo.queue().launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
