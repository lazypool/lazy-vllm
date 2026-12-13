#!/usr/bin/env python3
"""Build the 8-request fixture for a model's tokenizer.
usage: make_fixture.py <model_dir> <out.json>

Requests are chosen to hit the engine's boundaries (block size 16, token budget 512):
  0,1  identical 32-token prompts (full prefix-cache hit capped at 1 block)
  2,3  share a 40-token prefix, different tails
  4-6  lengths 15/16/17 (decode crosses a block edge)
  7    ~600 tokens (chunked prefill across steps)
"""
import json, sys
from transformers import AutoTokenizer

TEXT = " ".join(
    f"Section {i}. The river carried silt from the mountains to the delta, where farmers "
    f"planted rice in the wet season and wheat in the dry season; record {i * 37 % 101} notes "
    f"that the harvest depended on the timing of the floods and on the care of the canals."
    for i in range(40)
)

tok = AutoTokenizer.from_pretrained(sys.argv[1])
ids = tok(TEXT, add_special_tokens=False)["input_ids"]
assert len(ids) > 800, len(ids)
reqs = [
    (ids[0:32], 24),
    (ids[0:32], 24),
    (ids[100:140] + ids[300:310], 32),
    (ids[100:140] + ids[400:425], 20),
    (ids[500:515], 40),
    (ids[520:536], 40),
    (ids[540:557], 40),
    (ids[60:660], 16),
]
if len(sys.argv) > 3 and sys.argv[3] == "window":  # sliding-window edge (window overridden to 8)
    reqs = [(ids[0:7], 20), (ids[10:18], 20), (ids[20:29], 20), (ids[40:57], 20)]
json.dump({"requests": [{"prompt": p, "max_new": n} for p, n in reqs]}, open(sys.argv[2], "w"))
print("fixture lengths:", [len(p) for p, _ in reqs])
