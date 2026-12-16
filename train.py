import json
from pathlib import Path

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments,
                          default_data_collator, set_seed)

torch.set_num_threads(4)
set_seed(42)
HERE = Path(__file__).parent
BASE = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUT = HERE / "out"
MAX_LEN = 192
SYSTEM = "Extract vendor, invoice_number, date (YYYY-MM-DD), currency, total from the invoice. Reply with JSON only."
FIELDS = ["vendor", "invoice_number", "date", "currency", "total"]


def load(name):
    return [json.loads(l) for l in (HERE / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if l]


def prompt_msgs(text):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32)


def encode(r):
    msgs = prompt_msgs(r["text"])
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": json.dumps(r["json"])}], tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"][:MAX_LEN]
    assert ids[:len(p_ids)] == p_ids, "prompt is not a token prefix of the full chat"
    labels = [-100] * len(p_ids) + ids[len(p_ids):]
    pad = MAX_LEN - len(ids)
    return {"input_ids": ids + [tok.pad_token_id] * pad,
            "attention_mask": [1] * len(ids) + [0] * pad,
            "labels": labels + [-100] * pad}


train = [encode(r) for r in load("train")]
assert all(any(x != -100 for x in e["labels"]) for e in train), "some reply fully truncated; raise MAX_LEN"

args = TrainingArguments(output_dir=str(OUT), num_train_epochs=1, per_device_train_batch_size=8,
                         learning_rate=5e-5, report_to="none", save_strategy="no", use_cpu=True,
                         seed=42, logging_steps=10)
Trainer(model=model, args=args, train_dataset=train, data_collator=default_data_collator).train()
model.save_pretrained(OUT, safe_serialization=True)
tok.save_pretrained(OUT)

# eval
model.eval()
test = load("test")
valid, hits, sample = 0, {f: 0 for f in FIELDS}, None
for r in test:
    enc = tok.apply_chat_template(prompt_msgs(r["text"]), add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=80, do_sample=False, pad_token_id=tok.pad_token_id)
    reply = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    sample = sample or (r["text"], reply)
    try:
        pred = json.loads(reply)
        assert isinstance(pred, dict)
    except Exception:
        continue
    valid += 1
    for f in FIELDS:
        hits[f] += pred.get(f) == r["json"][f]

valid_json_rate = valid / len(test)
metrics = {"valid_json_rate": valid_json_rate, "field_exact_match": {f: hits[f] / len(test) for f in FIELDS}}
metrics["field_exact_match_mean"] = sum(metrics["field_exact_match"].values()) / len(FIELDS)
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
print("SAMPLE INPUT:\n" + sample[0] + "\nSAMPLE OUTPUT:\n" + sample[1])
assert valid_json_rate > 0.2
