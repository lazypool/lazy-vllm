#!/usr/bin/env python3
"""Independent reference: minimal per-architecture forward in torch, one request
at a time, no KV cache (full recompute every step). Shares no code with the
Rust engine. Writes golden greedy outputs to JSON.

usage: ref.py golden <model_dir> <fixture.json> <out.json> [--dtype f32|bf16]
       ref.py check-hf <model_dir>      # compare full logits vs HF transformers
"""
import json, math, sys
from pathlib import Path
import torch
from safetensors.torch import load_file

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_cfg(d):
    c = json.loads((Path(d) / "config.json").read_text())
    rp = dict(c.get("rope_parameters") or c.get("rope_scaling") or {})
    if "type" in rp:
        rp.setdefault("rope_type", rp.pop("type"))
    rp.setdefault("rope_type", "default")
    rp.setdefault("rope_theta", c.get("rope_theta", 10000.0))
    c["_rope"] = rp
    return c


def load_weights(d, dtype):
    w = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        w.update(load_file(f))
    return {k: v.to(torch.float32).to(dtype).to(DEV) for k, v in w.items()}


def rms_norm(x, w, eps, offset=False):
    dt = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if offset:
        return (xf * (1.0 + w.float())).to(dt)
    return (xf.to(w.dtype) * w).to(dt)


def inv_freq(rp, dim):
    base = rp["rope_theta"]
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    t = rp["rope_type"]
    if t == "llama3":
        f, lo, hi, om = rp["factor"], rp["low_freq_factor"], rp["high_freq_factor"], rp["original_max_position_embeddings"]
        wl = 2 * math.pi / inv
        smooth = (om / wl - lo) / (hi - lo) if lo != hi else 0
        inv = torch.where(wl < om / hi, inv, torch.where(wl > om / lo, inv / f, (1 - smooth) * inv / f + smooth * inv))
    elif t != "default" and t != "linear":
        raise NotImplementedError(t)
    return inv


def rope_cos_sin(rp, dim, n, dtype):
    t = torch.arange(n, dtype=torch.float)
    if rp["rope_type"] == "linear":
        t = t / rp["factor"]
    fr = torch.outer(t, inv_freq(rp, dim))
    return fr.cos().to(dtype).to(DEV), fr.sin().to(dtype).to(DEV)


def apply_rope(x, cos, sin):  # x [T,H,D], neox style
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def attention(q, k, v, scale, softcap=None, window=None):
    """Causal attention over one full sequence. q [T,H,D], k/v [T,KV,D]."""
    T, H, D = q.shape
    g = H // k.shape[1]
    k = k.repeat_interleave(g, 1)
    v = v.repeat_interleave(g, 1)
    s = torch.einsum("qhd,khd->hqk", q, k) * scale
    if softcap is not None:
        s = torch.tanh(s / softcap) * softcap
    i = torch.arange(T, device=q.device)
    ok = i[None, :] <= i[:, None]
    if window is not None:
        ok &= (i[:, None] - i[None, :]) < window
    s = s.float().masked_fill(~ok, float("-inf"))
    p = torch.softmax(s, -1).to(q.dtype)
    return torch.einsum("hqk,khd->qhd", p, v).reshape(T, H * D)


class Llama:
    """Llama / Qwen2 / Qwen3 (qk_norm)."""

    def __init__(self, d, dtype):
        c = self.c = load_cfg(d)
        self.w = load_weights(d, dtype)
        self.H = c["num_attention_heads"]
        self.KV = c.get("num_key_value_heads", self.H)
        self.D = c.get("head_dim") or c["hidden_size"] // self.H
        self.eps = c.get("rms_norm_eps", 1e-6)
        self.qk_norm = c.get("model_type") == "qwen3"
        self.cos, self.sin = rope_cos_sin(c["_rope"], self.D, c.get("max_position_embeddings", 8192), dtype)
        self.head = self.w.get("lm_head.weight")
        if self.head is None or c.get("tie_word_embeddings"):
            self.head = self.w["model.embed_tokens.weight"]
        self.act = torch.nn.functional.silu

    def lin(self, x, n):
        y = x @ self.w[n + ".weight"].T
        b = self.w.get(n + ".bias")
        return y + b if b is not None else y

    def forward(self, ids):
        w, T = self.w, len(ids)
        x = w["model.embed_tokens.weight"][torch.tensor(ids, device=DEV)]
        cos, sin = self.cos[:T], self.sin[:T]
        for i in range(self.c["num_hidden_layers"]):
            p = f"model.layers.{i}."
            h = rms_norm(x, w[p + "input_layernorm.weight"], self.eps)
            q = self.lin(h, p + "self_attn.q_proj").view(T, self.H, self.D)
            k = self.lin(h, p + "self_attn.k_proj").view(T, self.KV, self.D)
            v = self.lin(h, p + "self_attn.v_proj").view(T, self.KV, self.D)
            if self.qk_norm:
                q = rms_norm(q, w[p + "self_attn.q_norm.weight"], self.eps)
                k = rms_norm(k, w[p + "self_attn.k_norm.weight"], self.eps)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            x = x + self.lin(attention(q, k, v, self.D ** -0.5), p + "self_attn.o_proj")
            h = rms_norm(x, w[p + "post_attention_layernorm.weight"], self.eps)
            h = self.act(self.lin(h, p + "mlp.gate_proj")) * self.lin(h, p + "mlp.up_proj")
            x = x + self.lin(h, p + "mlp.down_proj")
        x = rms_norm(x, w["model.norm.weight"], self.eps)
        return (x @ self.head.T).float()


ARCH = {"LlamaForCausalLM": Llama, "Qwen2ForCausalLM": Llama, "Qwen3ForCausalLM": Llama}


def load_model(d, dtype):
    return ARCH[load_cfg(d)["architectures"][0]](d, dtype)


@torch.no_grad()
def golden(d, fixture, out, dtype):
    m = load_model(d, dtype)
    fx = json.loads(Path(fixture).read_text())
    res = []
    for r in fx["requests"]:
        ids = list(r["prompt"])
        outs, margins = [], []
        for _ in range(r["max_new"]):
            lg = m.forward(ids)[-1]
            top = torch.topk(lg, 2)
            tok = int(torch.argmax(lg))
            outs.append(tok)
            margins.append(float(top.values[0] - top.values[1]))
            ids.append(tok)
        res.append({"prompt": r["prompt"], "max_new": r["max_new"], "output": outs, "min_margin": min(margins)})
        print(f"req len={len(r['prompt'])} new={r['max_new']} min_margin={min(margins):.4g}", flush=True)
    Path(out).write_text(json.dumps({"model": Path(d).name, "dtype": str(dtype), "requests": res}))


@torch.no_grad()
def check_hf(d):
    from transformers import AutoModelForCausalLM
    m = load_model(d, torch.float32)
    hf = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).to(DEV).eval()
    ids = list(range(100, 164))
    a = m.forward(ids)
    b = hf(torch.tensor([ids], device=DEV)).logits[0].float()
    diff = (a - b).abs().max().item()
    print(f"max |ref - hf| over 64 tokens: {diff:.3e}  argmax agree: {(a.argmax(-1) == b.argmax(-1)).float().mean().item():.3f}")
    assert diff < 1e-3, diff


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "golden":
        dt = {"f32": torch.float32, "bf16": torch.bfloat16}[sys.argv[5] if len(sys.argv) > 5 else "f32"]
        golden(sys.argv[2], sys.argv[3], sys.argv[4], dt)
    elif cmd == "check-hf":
        check_hf(sys.argv[2])
