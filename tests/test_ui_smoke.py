"""
tests/test_ui_smoke.py
Automated Smoke Test Suite for Gradio UI Handlers & Core Pipeline Turns.

Verifies:
a) Typed text mode (with uncertain words e.g. Pauli, fermions)
b) Lexical collision dictation (e.g. "In SQL the delete statement removes rows from a table")
c) Verbal edit commands ("replace rows with records", "delete last word")
e) Destructive "clear buffer" followed by the "Yes" confirmation handler
f) Microphone mode with simulated audio arrays (16kHz mono and 44.1kHz stereo)
g) Turnaround time < 200 ms for all interactive handlers without hanging
"""

import os
import sys
import time
import unittest
import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from app import (
    Pipeline,
    Session,
    load_parser,
    prepare_audio,
    SRC_TYPED,
    SRC_MIC,
    DEFAULT_MODEL_DIR,
    TAU_DEFAULT,
    EXAMPLES,
)


class TestGradioUISmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n[SmokeTest] Initializing Pipeline models for UI smoke testing...")
        parser, label, warning = load_parser("auto", DEFAULT_MODEL_DIR)
        cls.pipe = Pipeline(parser, adapter_path="models/whisper_lora_adapter_v2")
        print(f"[SmokeTest] Pipeline initialized: {label}")

    def setUp(self):
        self.session = Session()

    def _call_turn(self, source, typed="", uncertain="", audio=None, tau=TAU_DEFAULT, speak=False):
        """Emulates the exact core logic of app.py's turn handler."""
        t0 = time.perf_counter()
        self.session.sm.tau = float(tau)
        asr = self.pipe.transcribe(source, typed, uncertain, audio)
        tr = self.pipe.run_turn(self.session.sm, asr, source)
        if speak and tr.plan:
            self.pipe.speak_async(tr.plan)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return tr, elapsed_ms

    def test_01_typed_mode_with_uncertain_words(self):
        """(a) Verifies typed text with uncertain words triggers 140 WPM slowdown and returns < 200ms."""
        text = "electrons and fermions obey the Pauli exclusion principle"
        uncertain = "fermions, Pauli"

        tr, elapsed_ms = self._call_turn(SRC_TYPED, typed=text, uncertain=uncertain, speak=False)

        print(f"\n[Test 1: Typed Uncertain] Turnaround: {elapsed_ms:.2f} ms")
        self.assertLess(elapsed_ms, 200.0, f"Turn took too long: {elapsed_ms:.1f}ms")
        self.assertEqual(tr.intent.intent, "DICTATION")
        self.assertIn("fermions", self.session.sm.low_confidence_words())
        self.assertIn("Pauli", self.session.sm.low_confidence_words())
        self.assertTrue(any(s.rate == 140 for s in tr.plan), "Expected 140 WPM segment in speech plan")
        self.assertIn("fermions", tr.response.buffer_state)

    def test_02_lexical_collision_dictation(self):
        """(b) Verifies sentences containing command words (delete) are handled as DICTATION."""
        text = "In SQL the delete statement removes rows from a table"

        tr, elapsed_ms = self._call_turn(SRC_TYPED, typed=text, speak=False)

        print(f"[Test 2: Lexical Collision] Turnaround: {elapsed_ms:.2f} ms")
        self.assertLess(elapsed_ms, 200.0)
        self.assertEqual(tr.intent.intent, "DICTATION")
        self.assertTrue(tr.intent.is_collision_risk)
        self.assertIn("delete statement removes rows", tr.response.buffer_state)

    def test_03_verbal_edit_actions(self):
        """(c) Verifies verbal edits (replace, delete word) execute correctly under 200ms."""
        # 1. Base sentence
        _, _ = self._call_turn(SRC_TYPED, typed="In SQL the delete statement removes rows from a table")

        # 2. Targeted replacement: "replace rows with records"
        tr_sub, dt_sub = self._call_turn(SRC_TYPED, typed="replace rows with records")
        print(f"[Test 3a: Replace Span] Turnaround: {dt_sub:.2f} ms")
        self.assertLess(dt_sub, 200.0)
        self.assertEqual(tr_sub.intent.intent, "EDIT_ACTION")
        self.assertIn("records from a table", self.session.sm.render())

        # 3. Backspace: "delete last word"
        tr_del, dt_del = self._call_turn(SRC_TYPED, typed="delete last word")
        print(f"[Test 3b: Delete Word] Turnaround: {dt_del:.2f} ms")
        self.assertLess(dt_del, 200.0)
        self.assertEqual(tr_del.intent.intent, "EDIT_ACTION")
        self.assertTrue(self.session.sm.render().endswith("from a"))

    def test_05_clear_buffer_and_yes_confirmation(self):
        """(e) Verifies destructive clear asks for confirmation, then 'Yes' clears it."""
        # Add initial text
        self._call_turn(SRC_TYPED, typed="the particle exhibits linear momentum")
        self.assertIn("linear momentum", self.session.sm.render())

        # Request clear
        tr_clear, dt_clear = self._call_turn(SRC_TYPED, typed="clear the buffer")
        print(f"[Test 5a: Clear Request] Turnaround: {dt_clear:.2f} ms")
        self.assertLess(dt_clear, 200.0)
        self.assertIn("Clear your whole answer?", tr_clear.response.spoken_feedback)
        # Buffer must NOT be cleared yet
        self.assertIn("linear momentum", self.session.sm.render())

        # Emulate clicking 'Yes'
        t0 = time.perf_counter()
        asr_yes = self.pipe.transcribe(SRC_TYPED, typed="yes")
        tr_yes = self.pipe.run_turn(self.session.sm, asr_yes, SRC_TYPED)
        dt_yes = (time.perf_counter() - t0) * 1000.0
        print(f"[Test 5b: Confirm Yes] Turnaround: {dt_yes:.2f} ms")
        self.assertLess(dt_yes, 200.0)
        self.assertIn("Cleared", tr_yes.response.spoken_feedback)
        self.assertEqual(self.session.sm.render().strip(), "")

    def test_06_microphone_audio_preprocessing(self):
        """(f) Verifies prepare_audio handles mono, stereo, and non-16kHz audio."""
        # 1. Standard 16kHz mono int16 array
        sr_16k = 16000
        mono_int16 = (np.random.randn(sr_16k * 2) * 5000).astype(np.int16)
        samples, sr = prepare_audio((sr_16k, mono_int16))
        self.assertEqual(sr, 16000)
        self.assertEqual(samples.dtype, np.float32)
        self.assertEqual(len(samples), 32000)

        # 2. 44.1kHz stereo float32 array (standard browser WebAudio mic)
        sr_44k = 44100
        stereo_44k = (np.random.randn(sr_44k * 2, 2) * 0.1).astype(np.float32)
        samples_resampled, sr_out = prepare_audio((sr_44k, stereo_44k))
        self.assertEqual(sr_out, 16000)
        self.assertEqual(samples_resampled.ndim, 1)
        self.assertAlmostEqual(len(samples_resampled), 32000, delta=100)

    def test_07_replace_rotations_with_balance_factors(self):
        """(g) Verifies step 3 substitution correctly extracts target and replacement without deleting."""
        # 1. Base sentence with technical OOV terms
        self._call_turn(SRC_TYPED, typed="the delete operation in red-black trees preserves balance through rotations")
        self.assertIn("rotations", self.session.sm.render())

        # 2. Replace rotations with balance factors
        tr_sub, dt_sub = self._call_turn(SRC_TYPED, typed="replace rotations with balance factors")
        print(f"\n[Test 7: Replace Balance Factors] Turnaround: {dt_sub:.2f} ms")
        self.assertLess(dt_sub, 200.0)
        self.assertEqual(tr_sub.intent.intent, "EDIT_ACTION")
        self.assertEqual(tr_sub.intent.action_type, "SUBSTITUTE_SPAN")
        self.assertEqual(tr_sub.intent.target_text, "rotations")
        self.assertEqual(tr_sub.intent.replacement_text, "balance factors")
        self.assertIn("balance factors", self.session.sm.render())
        self.assertNotIn("rotations", self.session.sm.render())

    def test_08_multi_sentence_continuous_speech(self):
        """(h) Verifies multi-sentence continuous audio clips are parsed sequentially without NAVIGATION lock."""
        clip_text = "Now we are going to write a story together. The story is about two brothers. They decide on starting a business."
        tr, dt = self._call_turn(SRC_TYPED, typed=clip_text)
        print(f"[Test 8: Multi-sentence Continuous] Turnaround: {dt:.2f} ms")
        self.assertLess(dt, 200.0)
        # Buffer must have received the sentences
        buffer = self.session.sm.render()
        self.assertIn("write a story together", buffer)
        self.assertIn("two brothers", buffer)
        self.assertIn("starting a business", buffer)
        self.assertFalse(self.session.sm.is_empty)

    def test_08b_multi_sentence_speaks_every_reply(self):
        """Verifies every dictated sentence and executed command in one utterance is spoken."""

        class Recorder:
            def __init__(self):
                self.spoken = []

            def speak(self, segments):
                self.spoken.extend(segments)

        recorder = Recorder()
        pipe = Pipeline(load_parser("rules", DEFAULT_MODEL_DIR)[0], backend=recorder)
        asr = pipe.transcribe(
            SRC_TYPED,
            "Momentum is conserved. Energy is conserved. delete the last word. read everything back.",
            "momentum",
        )
        tr = pipe.run_turn(self.session.sm, asr, SRC_TYPED)
        pipe.loop.speak_segments(tr.plan)

        expected = (
            "Momentum is conserved. Energy is conserved. "
            "Deleted conserved. Active sentence: Energy is. "
            "Momentum is conserved. Energy is."
        )
        self.assertEqual(" ".join(s.text for s in recorder.spoken), expected)
        self.assertEqual(tr.response.spoken_feedback, expected)
        self.assertEqual(tr.response.tts_rate, 140)
        self.assertEqual([s.text for s in recorder.spoken if s.rate == 140], ["Momentum", "Momentum"])

    def test_09_undo_and_redo_cycle(self):
        """(i) Verifies Undo and Redo operations and their can_undo / can_redo status."""
        self.assertFalse(self.session.sm.can_undo)
        self.assertFalse(self.session.sm.can_redo)

        # 1. Dictate first sentence
        self._call_turn(SRC_TYPED, typed="Sentence one.")
        self.assertTrue(self.session.sm.can_undo)
        self.assertFalse(self.session.sm.can_redo)
        self.assertEqual(self.session.sm.render(), "Sentence one.")

        # 2. Dictate second sentence
        self._call_turn(SRC_TYPED, typed="Sentence two.")
        self.assertEqual(self.session.sm.render(), "Sentence one. Sentence two.")

        # 3. Undo second sentence
        tr_undo1 = self.pipe.run_undo(self.session.sm)
        self.assertEqual(self.session.sm.render(), "Sentence one.")
        self.assertTrue(self.session.sm.can_undo)
        self.assertTrue(self.session.sm.can_redo)

        # 4. Redo second sentence
        tr_redo1 = self.pipe.run_redo(self.session.sm)
        self.assertEqual(self.session.sm.render(), "Sentence one. Sentence two.")
        self.assertTrue(self.session.sm.can_undo)
        self.assertFalse(self.session.sm.can_redo)

        # 5. Undo both
        self.pipe.run_undo(self.session.sm)
        self.pipe.run_undo(self.session.sm)
        self.assertEqual(self.session.sm.render(), "")
        self.assertFalse(self.session.sm.can_undo)
        self.assertTrue(self.session.sm.can_redo)

    def test_10_new_answer_confirmation_cycle(self):
        """(j) Verifies New Answer button confirmation, cancellation with No, and Undo restoration."""
        self._call_turn(SRC_TYPED, typed="Important physics derivation.")
        self.assertEqual(self.session.sm.render(), "Important physics derivation.")

        # Trigger reset / clear confirmation
        from src.schemas import ASRTranscriptionResult, IntentSlotResult
        asr_clear = ASRTranscriptionResult(raw_transcript="clear the buffer", word_confidences=[], utterance_confidence=1.0, latency_ms=0.0)
        intent_clear = IntentSlotResult(intent="EDIT_ACTION", action_type="CLEAR_BUFFER", confidence=1.0)
        resp = self.session.sm.process(asr_clear, intent_clear)
        self.assertTrue(self.session.sm.is_pending)
        self.assertIn("Clear your whole answer?", resp.spoken_feedback)
        self.assertEqual(self.session.sm.render(), "Important physics derivation.")

        # Cancel with No
        tr_no, _ = self._call_turn(SRC_TYPED, typed="no")
        self.assertFalse(self.session.sm.is_pending)
        self.assertIn("unchanged", tr_no.response.spoken_feedback)
        self.assertEqual(self.session.sm.render(), "Important physics derivation.")

        # Trigger reset again and confirm with Yes
        self.session.sm.process(asr_clear, intent_clear)
        self.assertTrue(self.session.sm.is_pending)
        tr_yes, _ = self._call_turn(SRC_TYPED, typed="yes")
        self.assertFalse(self.session.sm.is_pending)
        self.assertEqual(self.session.sm.render(), "")
        self.assertTrue(self.session.sm.can_undo)

        # Undo should restore the erased answer!
        self.pipe.run_undo(self.session.sm)
        self.assertEqual(self.session.sm.render(), "Important physics derivation.")


    def test_11_examples_table_walkthrough(self):
        """(k) Replays the UI's Examples table top to bottom and checks what each row does."""
        sm = self.session.sm
        first = "Kinetic energy equals half mass times velocity squared."
        second = "Momentum is conserved in a closed system."
        self.assertEqual(len(EXAMPLES), 11)

        def run(row):
            text, unsure, then = EXAMPLES[row - 1]
            if not text:  # button-only row
                self.assertEqual(then, "Click \u21a9 Undo")
                return self.pipe.run_undo(sm)
            tr, _ = self._call_turn(SRC_TYPED, typed=text, uncertain=unsure)
            return tr

        tr = run(1)
        self.assertEqual(tr.intent.intent, "DICTATION")
        self.assertIn("equals", sm.low_confidence_words())
        self.assertTrue(any(s.rate == 140 for s in tr.plan))
        self.assertEqual(run(2).intent.intent, "DICTATION")
        self.assertEqual(sm.render(), f"{first} {second}")

        self.assertEqual(run(3).intent.action_type, "DELETE_LAST_WORD")
        self.assertTrue(sm.render().endswith("in a closed."))
        self.assertEqual(run(4).intent.action_type, "SUBSTITUTE_SPAN")
        self.assertIn("Force is conserved", sm.render())
        self.assertEqual(run(5).intent.action_type, "DELETE_LAST_SENTENCE")
        self.assertEqual(sm.render(), first)

        before = sm.render()
        self.assertEqual(run(6).intent.intent, "NAVIGATION")
        self.assertEqual(sm.render(), before)

        # Command that matches nothing yet: must be a harmless no-op ...
        tr7 = run(7)
        self.assertEqual(tr7.intent.intent, "EDIT_ACTION")
        self.assertEqual(sm.render(), before)
        # ... while the same words inside a sentence are plain dictation.
        tr8 = run(8)
        self.assertEqual(tr8.intent.intent, "DICTATION")
        self.assertIn("The delete operation in red-black trees", sm.render())

        run(9)  # Undo button removes row 8
        self.assertEqual(sm.render(), before)

        # Row 10: clear, then No keeps the answer
        self.assertEqual(EXAMPLES[9][2], "Click No")
        self.assertTrue(run(10).response.spoken_feedback.startswith("Clear your whole answer?"))
        self.assertTrue(sm.is_pending)
        self.assertIn("unchanged", self._call_turn(SRC_TYPED, typed="no")[0].response.spoken_feedback)
        self.assertEqual(sm.render(), before)

        # Row 11: clear, then Yes empties it
        self.assertEqual(EXAMPLES[10][2], "Click Yes")
        run(11)
        self._call_turn(SRC_TYPED, typed="yes")
        self.assertEqual(sm.render(), "")


if __name__ == "__main__":
    unittest.main()
