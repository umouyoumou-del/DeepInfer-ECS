"""Convert an AllenAI `hf_olmo` checkpoint (DataDecide) to a llama.cpp GGUF of architecture `llama`.

The DataDecide models are pre-norm RMSNorm (with weights) + SwiGLU + RoPE + untied output, i.e. Llama-shaped, but
stored in OLMo's own layout, which llama.cpp's converter does not read:

* `att_proj` is q, k and v stacked (MHA, d_model rows each);
* `ff_proj` is SwiGLU's two halves, and OLMo's activation is `x, gate = chunk(2); silu(gate) * x`, so the FIRST
  half is `up` and the SECOND is `gate`;
* OLMo's RoPE is rotate-half (NeoX layout) while llama.cpp's `llama` arch rotates adjacent pairs, so q and k get
  the same row permutation convert_hf_to_gguf.py applies to HF Llama checkpoints.

The tokenizer metadata is copied from the target GGUF (OLMoE) verbatim; tok_compare.py showed the two tokenizers
agree on every id 0..50279 and on all 50009 merges, so the draft and the target share one vocabulary byte for byte.
"""
import json
import struct
import sys

import numpy as np
from gguf import GGUFReader, GGUFWriter, LlamaFileType


def load_safetensors(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    base = 8 + n
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for name, info in header.items():
        assert info["dtype"] == "F32", (name, info["dtype"])
        a, b = info["data_offsets"]
        out[name] = mm[base + a: base + b].view(np.float32).reshape(info["shape"])
    return out


def string_field(reader, key):
    f = reader.fields[key]
    return bytes(f.parts[f.data[0]]).decode("utf-8")


def scalar_field(reader, key):
    f = reader.fields.get(key)
    return None if f is None else f.parts[f.data[0]].tolist()[0]


def array_field(reader, key, strings):
    f = reader.fields[key]
    if strings:
        return [bytes(f.parts[i]).decode("utf-8") for i in f.data]
    return [int(f.parts[i][0]) for i in f.data]


def permute(w, n_head):
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def main():
    ckpt_dir, target_gguf, out_path = sys.argv[1:4]
    cfg = json.load(open(f"{ckpt_dir}/config.json"))
    assert cfg["model_type"] == "hf_olmo" and cfg["activation_type"] == "swiglu" and cfg["layer_norm_type"] == "rms"
    assert cfg["layer_norm_with_affine"] and not cfg["bias_for_layer_norm"] and not cfg["include_bias"]
    assert not cfg["weight_tying"] and cfg["rope"] and not cfg["alibi"] and not cfg["attention_layer_norm"]
    assert cfg["block_type"] == "sequential" and not cfg["norm_after"] and cfg["clip_qkv"] is None
    assert cfg["n_kv_heads"] in (None, cfg["n_heads"]) and not cfg["scale_logits"]
    d, nh, nl = cfg["d_model"], cfg["n_heads"], cfg["n_layers"]
    ff = (cfg["mlp_hidden_size"] or cfg["mlp_ratio"] * d) // 2
    w = load_safetensors(f"{ckpt_dir}/model.safetensors")
    t = GGUFReader(target_gguf)

    g = GGUFWriter(out_path, "llama")
    g.add_name("DataDecide dclm-baseline-75p dolma1.7-25p 530M (OLMoE tokenizer)")
    g.add_context_length(cfg["max_sequence_length"])
    g.add_embedding_length(d)
    g.add_block_count(nl)
    g.add_feed_forward_length(ff)
    g.add_head_count(nh)
    g.add_head_count_kv(nh)
    g.add_rope_freq_base(float(cfg["rope_theta"]))
    g.add_layer_norm_rms_eps(float(cfg["layer_norm_eps"]))
    g.add_rope_dimension_count(d // nh)
    g.add_vocab_size(cfg["embedding_size"])
    g.add_file_type(LlamaFileType.MOSTLY_F16)
    g.add_tokenizer_model(string_field(t, "tokenizer.ggml.model"))
    g.add_tokenizer_pre(string_field(t, "tokenizer.ggml.pre"))
    tokens = array_field(t, "tokenizer.ggml.tokens", True)
    assert len(tokens) == cfg["embedding_size"], (len(tokens), cfg["embedding_size"])
    g.add_token_list(tokens)
    g.add_token_types(array_field(t, "tokenizer.ggml.token_type", False))
    g.add_token_merges(array_field(t, "tokenizer.ggml.merges", True))
    g.add_bos_token_id(scalar_field(t, "tokenizer.ggml.bos_token_id"))
    g.add_eos_token_id(scalar_field(t, "tokenizer.ggml.eos_token_id"))
    g.add_pad_token_id(scalar_field(t, "tokenizer.ggml.padding_token_id"))
    g.add_add_bos_token(bool(scalar_field(t, "tokenizer.ggml.add_bos_token")))
    g.add_add_eos_token(bool(scalar_field(t, "tokenizer.ggml.add_eos_token")))
    if "tokenizer.chat_template" in t.fields:
        g.add_chat_template(string_field(t, "tokenizer.chat_template"))

    p = "model.transformer."
    f16 = lambda a: np.ascontiguousarray(a, dtype=np.float16)
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    for a in w.values():
        assert np.isfinite(a).all() and np.abs(a).max() < 6.0e4
    g.add_tensor("token_embd.weight", f16(w[p + "wte.weight"]))
    for i in range(nl):
        b = f"{p}blocks.{i}."
        qkv = w[b + "att_proj.weight"]
        assert qkv.shape == (3 * d, d)
        proj = w[b + "ff_proj.weight"]
        assert proj.shape == (2 * ff, d)
        g.add_tensor(f"blk.{i}.attn_norm.weight", f32(w[b + "attn_norm.weight"]))
        g.add_tensor(f"blk.{i}.attn_q.weight", f16(permute(qkv[:d], nh)))
        g.add_tensor(f"blk.{i}.attn_k.weight", f16(permute(qkv[d:2 * d], nh)))
        g.add_tensor(f"blk.{i}.attn_v.weight", f16(qkv[2 * d:]))
        g.add_tensor(f"blk.{i}.attn_output.weight", f16(w[b + "attn_out.weight"]))
        g.add_tensor(f"blk.{i}.ffn_norm.weight", f32(w[b + "ff_norm.weight"]))
        g.add_tensor(f"blk.{i}.ffn_up.weight", f16(proj[:ff]))
        g.add_tensor(f"blk.{i}.ffn_gate.weight", f16(proj[ff:]))
        g.add_tensor(f"blk.{i}.ffn_down.weight", f16(w[b + "ff_out.weight"]))
    g.add_tensor("output_norm.weight", f32(w[p + "ln_f.weight"]))
    g.add_tensor("output.weight", f16(w[p + "ff_out.weight"]))
    used = {p + "wte.weight", p + "ln_f.weight", p + "ff_out.weight"} | {
        f"{p}blocks.{i}.{s}" for i in range(nl)
        for s in ("att_proj.weight", "attn_norm.weight", "attn_out.weight", "ff_norm.weight", "ff_out.weight",
                  "ff_proj.weight")}
    assert used == set(w), sorted(set(w) ^ used)
    g.write_header_to_file()
    g.write_kv_data_to_file()
    g.write_tensors_to_file()
    g.close()
    print(f"wrote {out_path}: d={d} heads={nh} layers={nl} ffn={ff} vocab={len(tokens)}")


if __name__ == "__main__":
    main()
