import re
import torch
import transformers
from transformers import AutoTokenizer, AutoModel
import torch.nn as nn
from src.schemas import IntentSlotResult

# Suppress harmless warnings for base encoder checkpoint mismatch (e.g. MLM head weights)
transformers.logging.set_verbosity_error()

INTENT2ID = {"DICTATION": 0, "EDIT_ACTION": 1, "NAVIGATION": 2}
ID2INTENT = {v: k for k, v in INTENT2ID.items()}
TAG2ID = {"O": 0, "B-TARGET": 1, "I-TARGET": 2, "B-REPLACEMENT": 3, "I-REPLACEMENT": 4}
ID2TAG = {v: k for k, v in TAG2ID.items()}

class JointIntentSlotModel(nn.Module):
    def __init__(self, model_name="distilbert-base-uncased", num_intents=3, num_tags=5):
        super().__init__()
        try:
            self.encoder = AutoModel.from_pretrained(model_name, local_files_only=True)
        except Exception:
            self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.2)
        self.intent_classifier = nn.Linear(hidden_size, num_intents)
        self.slot_classifier = nn.Linear(hidden_size, num_tags)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_out = self.dropout(outputs.last_hidden_state)
        pooled = self.dropout(seq_out[:, 0, :])
        return self.intent_classifier(pooled), self.slot_classifier(seq_out)

class IntentParser:
    def __init__(self, model_dir="models/intent_slot_model"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = JointIntentSlotModel()
        self.model.load_state_dict(torch.load(f"{model_dir}/pytorch_model.bin", map_location=self.device), strict=False)
        self.model.to(self.device)
        self.model.eval()

    def parse(self, text: str) -> IntentSlotResult:
        inputs = self.tokenizer(text, return_tensors="pt", return_offsets_mapping=True).to(self.device)
        offset_mapping = inputs.pop("offset_mapping")[0].cpu().numpy()
        
        with torch.no_grad():
            intent_logits, slot_logits = self.model(inputs["input_ids"], inputs["attention_mask"])
            intent_probs = torch.softmax(intent_logits, dim=-1)
            pred_intent_id = torch.argmax(intent_probs, dim=-1).item()
            pred_intent = ID2INTENT[pred_intent_id]
            intent_conf = intent_probs[0, pred_intent_id].item()
            
            slot_preds = torch.argmax(slot_logits, dim=-1)[0].cpu().numpy()

        target_spans, repl_spans = [], []
        
        # Subword alignment to extract target & replacement
        for subword_id, tag_id in enumerate(slot_preds):
            tag = ID2TAG[tag_id]
            start, end = offset_mapping[subword_id]
            if start == end:
                continue
            if tag in ["B-TARGET", "I-TARGET"]:
                target_spans.append((start, end))
            elif tag in ["B-REPLACEMENT", "I-REPLACEMENT"]:
                repl_spans.append((start, end))

        target = text[target_spans[0][0]:target_spans[-1][1]].strip() if target_spans else None
        replacement = text[repl_spans[0][0]:repl_spans[-1][1]].strip() if repl_spans else None

        # Structural action resolution adhering to schemas.py contract
        action_type = None
        lower_t = text.lower()

        # 1. Syntactic slot recovery for explicit substitution commands: "replace X with Y", "change X to Y"
        sub_match = re.search(r'\b(?:replace|change|substitute)\s+(.+?)\s+(?:with|to|for)\s+(.+)$', lower_t)
        if sub_match:
            # If the neural slot tagger missed target or replacement (e.g. out-of-vocabulary slot words)
            if not target:
                target = text[sub_match.start(1):sub_match.end(1)].strip()
            if not replacement:
                replacement = text[sub_match.start(2):sub_match.end(2)].strip()
            pred_intent = "EDIT_ACTION"
            action_type = "SUBSTITUTE_SPAN"

        # 2. Syntactic recovery for explicit span deletion: "delete X"
        del_match = re.search(r'\b(?:delete|erase|remove)\s+(?:the\s+)?(?:phrase|words?|token|term\s+)?(.+)$', lower_t)
        if del_match and "previous sentence" not in lower_t and "last sentence" not in lower_t and "previous word" not in lower_t and "last word" not in lower_t:
            if not target and not sub_match:
                target = text[del_match.start(1):del_match.end(1)].strip()
            if pred_intent == "EDIT_ACTION" and not action_type and target:
                action_type = "DELETE_SPAN"

        # 3. Action type determination for EDIT_ACTION
        edit_triggers = ("delete", "replace", "change", "substitute", "clear", "erase", "remove", "undo", "redo", "cut", "drop", "scratch", "omit", "backspace")
        has_edit_trigger = any(re.search(rf'\b{re.escape(w)}\b', lower_t) for w in edit_triggers)

        if pred_intent == "EDIT_ACTION":
            if not has_edit_trigger and not target:
                # False positive EDIT_ACTION: lacks any editing verbs or targets
                pred_intent = "DICTATION"
                action_type = None
            elif "previous sentence" in lower_t or "last sentence" in lower_t:
                action_type = "DELETE_LAST_SENTENCE"
            elif "previous word" in lower_t or "last word" in lower_t or "backspace" in lower_t:
                action_type = "DELETE_LAST_WORD"
            elif target and replacement:
                action_type = "SUBSTITUTE_SPAN"
            elif target:
                action_type = "DELETE_SPAN"
            elif "clear" in lower_t or "erase all" in lower_t:
                action_type = "CLEAR_BUFFER"
            elif has_edit_trigger:
                action_type = "DELETE_LAST_WORD"
            else:
                pred_intent = "DICTATION"
                action_type = None

        # 4. Guard against false NAVIGATION predictions (e.g. long dictations or text lacking nav triggers)
        elif pred_intent == "NAVIGATION":
            nav_triggers = ("read", "readback", "repeat", "say again", "what did", "what's", "what is", "go to")
            has_nav_trigger = any(re.search(rf'\b{re.escape(w)}\b', lower_t) for w in nav_triggers)
            word_count = len(text.split())
            if not has_nav_trigger or word_count > 12:
                # Safe fallback to DICTATION: long utterances or missing navigation keywords
                pred_intent = "DICTATION"
                action_type = None
            else:
                action_type = "READBACK_ALL" if ("paragraph" in lower_t or "buffer" in lower_t or "all" in lower_t) else "READBACK_LAST_SENTENCE"

        # 5. Low confidence fallback: default to DICTATION if no clear command trigger exists
        if intent_conf < 0.60 and pred_intent != "DICTATION":
            cmd_triggers = ("delete", "replace", "change", "clear", "scratch", "read", "repeat")
            if not any(re.search(rf'\b{re.escape(w)}\b', lower_t) for w in cmd_triggers):
                pred_intent = "DICTATION"
                action_type = None

        is_collision = any(w in lower_t for w in ["delete", "replace", "clear", "scratch"]) and pred_intent == "DICTATION"

        return IntentSlotResult(
            intent=pred_intent,
            action_type=action_type,
            target_text=target,
            replacement_text=replacement,
            confidence=round(intent_conf, 3),
            is_collision_risk=is_collision
        )
