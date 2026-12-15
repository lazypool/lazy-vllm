use candle_core::{DType, Device, Tensor};
use serde_json::json;
use std::collections::HashMap;
use std::path::PathBuf;

pub const WORDS: &[&str] = &[
    "<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "system", "user", "assistant", "the", "a", "cat", "dog", "sat", "on", "mat", "and", "ran", "to",
    "big", "red", "blue", "green", "is", "was", "it", "he", "she", "they", "we", "you", "hello", "world", "one", "two", "three", "four", "five", "six",
    "seven", "eight", "nine", "ten", "up", "down", "left", "right", "in", "out", "yes", "no", "stop", "go", "sun", "moon", "star", "sky", "tree", "rock",
    "fish", "bird", ".", ",", "!", "?",
];

pub const EOS: u32 = 2;

fn tensor(seed: &mut u64, shape: &[usize], scale: f32) -> Tensor {
    let n: usize = shape.iter().product();
    let v: Vec<f32> = (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect();
    Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
}

pub fn llama(name: &str, chat_template: Option<&str>) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("tiny-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (vocab, hidden, heads, kv, layers, inter) = (WORDS.len(), 64, 4, 2, 2, 128);
    let hd = hidden / heads;
    let cfg = json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": hidden, "num_attention_heads": heads,
        "num_key_value_heads": kv, "num_hidden_layers": layers, "intermediate_size": inter, "vocab_size": vocab,
        "max_position_embeddings": 512, "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": true,
        "hidden_act": "silu", "bos_token_id": 1, "eos_token_id": EOS,
    });
    std::fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let mut seed = 0x5eed_u64;
    let mut w: HashMap<String, Tensor> = HashMap::new();
    w.insert("model.embed_tokens.weight".into(), tensor(&mut seed, &[vocab, hidden], 1.0));
    w.insert("model.norm.weight".into(), Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap());
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        let s = 0.3;
        w.insert(format!("{p}.input_layernorm.weight"), Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap());
        w.insert(format!("{p}.post_attention_layernorm.weight"), Tensor::ones(hidden, DType::F32, &Device::Cpu).unwrap());
        w.insert(format!("{p}.self_attn.q_proj.weight"), tensor(&mut seed, &[heads * hd, hidden], s));
        w.insert(format!("{p}.self_attn.k_proj.weight"), tensor(&mut seed, &[kv * hd, hidden], s));
        w.insert(format!("{p}.self_attn.v_proj.weight"), tensor(&mut seed, &[kv * hd, hidden], s));
        w.insert(format!("{p}.self_attn.o_proj.weight"), tensor(&mut seed, &[hidden, heads * hd], s));
        w.insert(format!("{p}.mlp.gate_proj.weight"), tensor(&mut seed, &[inter, hidden], s));
        w.insert(format!("{p}.mlp.up_proj.weight"), tensor(&mut seed, &[inter, hidden], s));
        w.insert(format!("{p}.mlp.down_proj.weight"), tensor(&mut seed, &[hidden, inter], s));
    }
    candle_core::safetensors::save(&w, dir.join("model.safetensors")).unwrap();
    let vocab_map: serde_json::Map<String, serde_json::Value> = WORDS.iter().enumerate().map(|(i, w)| (w.to_string(), json!(i))).collect();
    let added: Vec<_> = WORDS[..5]
        .iter()
        .enumerate()
        .map(|(i, w)| json!({"id": i, "content": w, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}))
        .collect();
    let tok = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": added, "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab_map, "unk_token": "<unk>"},
    });
    std::fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    let mut tc = json!({"bos_token": "<s>", "eos_token": "</s>"});
    if let Some(t) = chat_template {
        tc["chat_template"] = json!(t);
    }
    std::fs::write(dir.join("tokenizer_config.json"), tc.to_string()).unwrap();
    dir
}

pub fn ids(text: &str) -> Vec<u32> {
    text.split_whitespace().map(|w| WORDS.iter().position(|x| *x == w).expect(w) as u32).collect()
}
