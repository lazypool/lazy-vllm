#!/usr/bin/env python3
"""Independent reference: minimal per-architecture forward in torch, one request
at a time, no KV cache (full recompute every step). Shares no code with the
Rust engine. Writes golden greedy outputs to JSON.

usage: ref.py golden <model_dir> <fixture.json> <out.json> [--dtype f32|bf16]
       ref.py check-hf <model_dir>      # compare full logits vs HF transformers
"""
import datetime, hashlib, json, math, sys
from pathlib import Path
import torch
from safetensors.torch import load_file

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OVERRIDE = {}  # config.json keys replaced (mirrors Engine::register_with)


HERE = Path(__file__).resolve().parent
PROVENANCE = HERE / "golden" / "PROVENANCE.json"


def git_blob(path):
    """Git blob hash of a file (same as `git hash-object`), no repository needed."""
    b = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def model_source(d):
    """{repo, revision} written by tools/fetch_model.py next to the weights."""
    f = Path(d) / ".source.json"
    return json.loads(f.read_text()) if f.exists() else {"repo": None, "revision": None}


def record(section, key, entry):
    """Merge one entry into ref/golden/PROVENANCE.json."""
    import transformers
    prov = json.loads(PROVENANCE.read_text()) if PROVENANCE.exists() else {}
    entry = {**entry, "torch": torch.__version__, "transformers": transformers.__version__,
             "ref_py_blob": git_blob(HERE / "ref.py"), "date": datetime.date.today().isoformat()}
    prov.setdefault(section, {})[key] = entry
    PROVENANCE.write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n")


def load_cfg(d):
    c = json.loads((Path(d) / "config.json").read_text())
    c.update(OVERRIDE)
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


class Gemma:
    """Gemma2 / Gemma3 text: (1+w) norms, sandwich norms, GeGLU, scaled embeddings,
    softcaps (G2), sliding windows, q/k norm + local rope base (G3)."""

    def __init__(self, d, dtype, window_override=None):
        c = self.c = load_cfg(d)
        self.w = load_weights(d, dtype)
        self.dtype = dtype
        self.g3 = c["model_type"].startswith("gemma3")
        self.H, self.KV, self.D = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.eps = c.get("rms_norm_eps", 1e-6)
        n = c["num_hidden_layers"]
        if "layer_types" in c:
            self.sliding = [t == "sliding_attention" for t in c["layer_types"]]
        elif self.g3:
            pat = c.get("sliding_window_pattern", 6)
            self.sliding = [(i + 1) % pat != 0 for i in range(n)]
        else:
            self.sliding = [i % 2 == 0 for i in range(n)]
        self.window = window_override or c["sliding_window"]
        mp = c.get("max_position_embeddings", 8192)
        rp = c.get("rope_parameters") or {}
        if "full_attention" in rp:
            g, l = dict(rp["full_attention"]), dict(rp.get("sliding_attention", rp["full_attention"]))
            g.setdefault("rope_type", "default"); l.setdefault("rope_type", "default")
        else:
            g = c["_rope"]
            l = {"rope_type": "default", "rope_theta": c["rope_local_base_freq"]} if "rope_local_base_freq" in c else g
        self.rg = rope_cos_sin(g, self.D, mp, dtype)
        self.rl = rope_cos_sin(l, self.D, mp, dtype)
        self.scale = c.get("query_pre_attn_scalar", self.D) ** -0.5
        self.softcap = c.get("attn_logit_softcapping")
        self.final_cap = c.get("final_logit_softcapping")
        self.act = lambda x: torch.nn.functional.gelu(x, approximate="tanh")

    def norm(self, x, n):
        return rms_norm(x, self.w[n + ".weight"], self.eps, offset=True)

    def forward(self, ids):
        w, T = self.w, len(ids)
        x = w["model.embed_tokens.weight"][torch.tensor(ids, device=DEV)]
        x = x * torch.tensor(self.c["hidden_size"] ** 0.5, dtype=self.dtype)
        for i in range(self.c["num_hidden_layers"]):
            p = f"model.layers.{i}."
            h = self.norm(x, p + "input_layernorm")
            q = (h @ w[p + "self_attn.q_proj.weight"].T).view(T, self.H, self.D)
            k = (h @ w[p + "self_attn.k_proj.weight"].T).view(T, self.KV, self.D)
            v = (h @ w[p + "self_attn.v_proj.weight"].T).view(T, self.KV, self.D)
            if self.g3:
                q, k = self.norm(q, p + "self_attn.q_norm"), self.norm(k, p + "self_attn.k_norm")
            cos, sin = self.rl if (self.g3 and self.sliding[i]) else self.rg
            q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
            a = attention(q, k, v, self.scale, self.softcap, self.window if self.sliding[i] else None)
            x = x + self.norm(a @ w[p + "self_attn.o_proj.weight"].T, p + "post_attention_layernorm")
            h = self.norm(x, p + "pre_feedforward_layernorm")
            h = self.act(h @ w[p + "mlp.gate_proj.weight"].T) * (h @ w[p + "mlp.up_proj.weight"].T)
            x = x + self.norm(h @ w[p + "mlp.down_proj.weight"].T, p + "post_feedforward_layernorm")
        x = self.norm(x, "model.norm")
        lg = x @ w["model.embed_tokens.weight"].T
        if self.final_cap:
            lg = torch.tanh(lg / self.final_cap) * self.final_cap
        return lg.float()


class Gpt2:
    """GPT-2: learned positions, LayerNorm+bias, Conv1D weights ([in, out]), gelu_new."""

    def __init__(self, d, dtype):
        c = self.c = load_cfg(d)
        w = load_weights(d, dtype)
        self.w = {k.removeprefix("transformer."): v for k, v in w.items()}
        self.H = c["n_head"]
        self.D = c["n_embd"] // self.H
        self.eps = c.get("layer_norm_epsilon", 1e-5)

    def ln(self, x, n):
        return torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), self.w[n + ".weight"].float(), self.w[n + ".bias"].float(), self.eps).to(x.dtype)

    def conv(self, x, n):
        return x @ self.w[n + ".weight"] + self.w[n + ".bias"]

    def forward(self, ids):
        w, T = self.w, len(ids)
        x = w["wte.weight"][torch.tensor(ids, device=DEV)] + w["wpe.weight"][:T]
        for i in range(self.c["n_layer"]):
            p = f"h.{i}."
            q, k, v = self.conv(self.ln(x, p + "ln_1"), p + "attn.c_attn").split(self.H * self.D, -1)
            a = attention(q.view(T, self.H, self.D), k.view(T, self.H, self.D), v.view(T, self.H, self.D), self.D ** -0.5)
            x = x + self.conv(a, p + "attn.c_proj")
            h = self.conv(self.ln(x, p + "ln_2"), p + "mlp.c_fc")
            x = x + self.conv(torch.nn.functional.gelu(h, approximate="tanh"), p + "mlp.c_proj")
        return (self.ln(x, "ln_f") @ w["wte.weight"].T).float()


ARCH = {"GPT2LMHeadModel": Gpt2, "Gemma2ForCausalLM": Gemma, "Gemma3ForCausalLM": Gemma, "LlamaForCausalLM": Llama, "Qwen2ForCausalLM": Llama, "Qwen3ForCausalLM": Llama}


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
        res.append({"prompt": r["prompt"], "max_new": r["max_new"], "output": outs, "min_margin": min(margins), "margins": margins})
        print(f"req len={len(r['prompt'])} new={r['max_new']} min_margin={min(margins):.4g}", flush=True)
    Path(out).write_text(json.dumps({"model": Path(d).name, "dtype": str(dtype), "requests": res}))
    record("golden", Path(out).name, {
        **model_source(d), "model_dir": Path(d).name, "dtype": str(dtype), "override": OVERRIDE,
        "fixture": Path(fixture).name, "fixture_blob": git_blob(fixture),
        "make_fixture_py_blob": git_blob(HERE / "make_fixture.py"), "device": DEV,
    })


@torch.no_grad()
def check_hf(d):
    from transformers import AutoModelForCausalLM
    m = load_model(d, torch.float32)
    # eager: HF's SDPA path silently drops Gemma2's attention softcap (vLLM applies it).
    hf = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").to(DEV).eval()
    ids = list(range(100, 164))
    a = m.forward(ids)
    b = hf(torch.tensor([ids], device=DEV)).logits[0].float()
    diff = (a - b).abs().max().item()
    print(f"max |ref - hf| over 64 tokens: {diff:.3e}  argmax agree: {(a.argmax(-1) == b.argmax(-1)).float().mean().item():.3f}")
    record("hf_check", Path(d).name, {**model_source(d), "max_abs_logit_diff": diff, "attn_implementation": "eager", "dtype": "float32", "tokens": len(ids)})
    assert diff < 1e-3, diff


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "golden":
        dt = {"f32": torch.float32, "bf16": torch.bfloat16}[sys.argv[5] if len(sys.argv) > 5 else "f32"]
        if len(sys.argv) > 6:
            OVERRIDE.update(json.loads(sys.argv[6]))
        golden(sys.argv[2], sys.argv[3], sys.argv[4], dt)
    elif cmd == "check-hf":
        check_hf(sys.argv[2])
