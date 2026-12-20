# Adapted for ComfyUI from Cloudy's Caramel-2 (Apache-2.0).
# Copyright 2026 Cloudy Softwares Inc. https://cloudy.so
# See NOTICE and README.md for credits and source revisions.
"""PyTorch inference adapted from sdz-1997's Windows/CUDA port.

Modified file notice (Apache 2.0, section 4b): this file is a derivative of
caramel.py by Cloudy (https://cloudy.so). The MLX model was rewritten in
PyTorch by sdz-1997. ComfyUI changes include per-instance device and precision,
direct checkpoint loading, cancellation and in-memory waveform output.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from comfy.model_management import throw_exception_if_processing_interrupted as check_interrupt

from .settings import SAMPLE_RATE, STYLES, VOICES
from .speech import AUDIO_START_ID, CaramelTokenizer, _guidance_schedule, _master_audio, _score_candidates


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(q, k, cos, sin):
    qf, kf = q.float(), k.float()
    return ((qf * cos) + (_rotate_half(qf) * sin)).to(q.dtype), ((kf * cos) + (_rotate_half(kf) * sin)).to(k.dtype)


class RotaryTable:
    def __init__(self, head_dim, theta, max_pos, orig_max_pos, short_factor, long_factor, cache_len, device):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        self.cos = torch.tensor(np.cos(angles) * factor, dtype=torch.float32, device=device)
        self.sin = torch.tensor(np.sin(angles) * factor, dtype=torch.float32, device=device)

    def slice(self, length, offset=0):
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos: int | torch.Tensor):
        if isinstance(pos, torch.Tensor):
            return self.cos.index_select(0, pos)[None, None], self.sin.index_select(0, pos)[None, None]
        return self.cos[pos][None, None, None, :], self.sin[pos][None, None, None, :]


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, hidden, heads, kv_heads, head_dim):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.q_dim, self.kv_dim = heads * head_dim, kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.qkv_proj = nn.Linear(hidden, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def _qkv(self, x, L):
        B = x.shape[0]
        q, k, v = torch.split(self.qkv_proj(x), [self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def _sdpa(self, q, k, v, mask):
        grouped = self.kv_heads != self.heads
        if grouped and q.device.type == "cpu":
            repeats = self.heads // self.kv_heads
            k, v = k.repeat_interleave(repeats, dim=1), v.repeat_interleave(repeats, dim=1)
            grouped = False
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, scale=self.scale, enable_gqa=grouped
        )

    def forward(self, x, rope, causal, past_kv=None):
        B, L, _ = x.shape
        q, k, v = self._qkv(x, L)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        mask = None
        if causal and (L > 1 or past_kv is not None):
            # MLX's causal mask is bottom-right aligned (the last query sees every key); torch's is_causal is not
            S = k.shape[2]
            mask = torch.arange(S, device=x.device)[None, :] <= (torch.arange(L, device=x.device)[:, None] + (S - L))
        out = self._sdpa(q, k, v, mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, L, self.q_dim)), (k, v)

    def step(self, x, rope, kc, vc, pos: int | torch.Tensor, mask):
        B = x.shape[0]
        q, k, v = self._qkv(x, 1)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if isinstance(pos, torch.Tensor):
            kc.index_copy_(2, pos, k)
            vc.index_copy_(2, pos, v)
        else:
            kc[:, :, pos] = k[:, :, 0]
            vc[:, :, pos] = v[:, :, 0]
        out = self._sdpa(q, kc, vc, mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, 1, self.q_dim)), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.intermediate = intermediate
        self.gate_up_proj = nn.Linear(hidden, 2 * intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x):
        g, u = torch.split(self.gate_up_proj(x), [self.intermediate, self.intermediate], dim=-1)
        return self.down_proj(F.silu(g) * u)


class TransformerBlock(nn.Module):
    def __init__(self, hidden, intermediate, heads, kv_heads, head_dim, eps):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)

    def forward(self, x, rope, causal, past_kv=None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(self, x, rope, kc, vc, pos, mask):
        h, kc, vc = self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos, mask)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kc, vc


class TransformerStack(nn.Module):
    def __init__(self, hidden, intermediate, layers, heads, kv_heads, head_dim, eps, vocab_size=0, rope=None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList([TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps)
                                     for _ in range(layers)])
        self.norm = RMSNorm(hidden, eps)
        self._rope = rope

    def forward(self, x, causal=True, past_kvs=None, pos_offset=0):
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x, kcs, vcs, pos, mask):
        rope = self._rope.at(pos) if self._rope is not None else None
        for i, layer in enumerate(self.layers):
            x, kcs[i], vcs[i] = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
        return self.norm(x), kcs, vcs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim, latent_dim, scale):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def forward(self, x):
        h = torch.tanh(self.in_proj(x))
        return self.out_proj(torch.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg, kv_heads, eps, rope, feat_dim):
        super().__init__()
        h = cfg["hidden_size"]
        self.special_token = nn.Parameter(torch.zeros(1, 1, 1, h))
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def forward(self, x):
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = self.special_token.to(h.dtype).expand(B, T, 1, h.shape[-1])
        out, _ = self.encoder(torch.cat([cls, h], dim=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x):
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg, kv_heads, eps, rope, feat_dim):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def _sin_emb(self, val):
        half = self.hidden // 2
        freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
        ang = 1000.0 * float(val) * freq
        return torch.tensor(np.concatenate([np.sin(ang), np.cos(ang)])[None, :],
                            dtype=self.in_proj.weight.dtype, device=self.in_proj.weight.device)

    def time_table(self, t_span):
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        return torch.stack([self.time_mlp(self._sin_emb(float(t))) + dt0 for t in t_span[:-1]], dim=0)[:, :, None, :]

    def velocity(self, x, both_mu, t_emb, both_cond):
        xp = self.in_proj(x)
        seq = torch.cat([both_mu, t_emb.expand(both_mu.shape[0], 1, self.hidden), both_cond,
                         torch.cat([xp, xp], dim=0)], dim=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1:, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg, device):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"], device)
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64, device)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path):
        raw = load_file(str(path))
        r = {(k[len("feat_decoder."):] if k.startswith("feat_decoder.estimator.") else k): v
             for k, v in raw.items()}
        fused, used = {}, set()
        for k in list(r):  # same q/k/v and gate/up fusion as caramel.py
            if k in used:
                continue
            if k.endswith(".self_attn.q_proj.weight"):
                p = k[:-len("q_proj.weight")]
                fused[p + "qkv_proj.weight"] = torch.cat([r[p + "q_proj.weight"], r[p + "k_proj.weight"], r[p + "v_proj.weight"]], 0)
                used.update((p + "q_proj.weight", p + "k_proj.weight", p + "v_proj.weight"))
            elif k.endswith(".mlp.gate_proj.weight"):
                p = k[:-len("gate_proj.weight")]
                fused[p + "gate_up_proj.weight"] = torch.cat([r[p + "gate_proj.weight"], r[p + "up_proj.weight"]], 0)
                used.update((p + "gate_proj.weight", p + "up_proj.weight"))
            elif not k.endswith((".self_attn.k_proj.weight", ".self_attn.v_proj.weight", ".mlp.up_proj.weight")):
                fused[k] = r[k]
        self.load_state_dict(fused, strict=True, assign=True)


# --- vocoder (kept in the MLX layout: batch, time, channels) ----------------

def _snake(x, a):
    s = torch.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(x, w, b, pad, dil=1, groups=1):
    # w is in the MLX layout (out, kernel, in/groups); torch wants (out, in/groups, kernel)
    if pad > 0:
        x = F.pad(x, (0, 0, pad, 0))
    y = F.conv1d(x.transpose(1, 2), w.permute(0, 2, 1), dilation=dil, groups=groups)
    return y.transpose(1, 2) + b


class CaramelVocoder:
    def __init__(self, path, rates, device):
        sd = {k: v.float().to(device) for k, v in load_file(str(path)).items()}
        self.in0_w, self.in0_b, self.in0_g = sd["in0.w"], sd["in0.b"], int(sd["in0.w"].shape[0])
        self.in1_w, self.in1_b = sd["in1.w"], sd["in1.b"]
        self.blocks = []
        for bi, stride in enumerate(rates):
            bp = f"b{bi}"
            pad = math.ceil(stride / 2)
            rus = []
            for ri, dil in enumerate((1, 3, 9)):
                rp = f"{bp}.r{ri}"
                rus.append((sd[f"{rp}.a0"], sd[f"{rp}.w1"], sd[f"{rp}.b1"], int(sd[f"{rp}.w1"].shape[0]),
                            dil, 6 * dil, sd[f"{rp}.a2"], sd[f"{rp}.w3"], sd[f"{rp}.b3"]))
            # MLX transposed conv weight (out, kernel, in) -> torch (in, out, kernel)
            self.blocks.append((sd[f"{bp}.sr_scale"], sd[f"{bp}.sr_bias"], sd[f"{bp}.up_a"],
                                sd[f"{bp}.up_w"].permute(2, 0, 1).contiguous(), sd[f"{bp}.up_b"], stride,
                                pad * 2 - (stride % 2), rus))
        self.out_a, self.out_w, self.out_b = sd["out.a"], sd["out.w"], sd["out.b"]

    @torch.no_grad()
    def decode(self, latents):
        x = _cconv(latents.float(), self.in0_w, self.in0_b, 6, groups=self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus in self.blocks:
            x = _snake(x * sr_s + sr_b, up_a)
            x = F.conv_transpose1d(x.transpose(1, 2), up_w, stride=stride).transpose(1, 2)
            if trim:
                x = x[:, :-trim, :]
            x = x + up_b
            for a0, w1, b1, g1, dil, pad, a2, w3, b3 in rus:
                y = _cconv(_snake(x, a0), w1, b1, pad, dil, g1)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
        x = torch.tanh(_cconv(_snake(x, self.out_a), self.out_w, self.out_b, 6))
        return x[0, :, 0].cpu().numpy().astype(np.float32)


def _capture_patch(compute, inputs, prefix_len):
    """Capture one patch against this batch's KV buffers and replay on the caller's stream."""
    device = inputs[0].device
    with torch.cuda.device(device):
        caller = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        buffers = tuple(t.clone() for t in inputs)
        position = torch.full((1,), prefix_len, dtype=torch.long, device=device)
        side.wait_stream(caller)
        try:
            with torch.cuda.stream(side):
                # Warmup writes only the first free KV slot. The first replay overwrites it.
                outputs = tuple(torch.empty_like(t) for t in compute(*buffers, position))
                for output in outputs:
                    output.record_stream(caller)
                side.synchronize()
                check_interrupt()

                def capture_body():
                    # All capture-local tensors must be released before capture ends.
                    for dst, src in zip(outputs, compute(*buffers, position)):
                        dst.copy_(src)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=side):
                    capture_body()
        finally:
            caller.wait_stream(side)

    def replay(x, lm_h, res_h, prefix_cond, pos):
        for dst, src in zip(buffers, (x, lm_h, res_h, prefix_cond)):
            dst.copy_(src)
        position.fill_(pos)
        graph.replay()
        # Keep each prediction for decoding. The other outputs are consumed before the next replay.
        return outputs[0].clone(), *outputs[1:]

    return replay


class CaramelEngine:
    def __init__(self, weights_dir: Path, device: torch.device, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
        self.patch_size = int(self.cfg["patch_size"])
        self.feat_dim = int(self.cfg["feat_dim"])
        self.max_length = int(self.cfg["max_length"])
        self.tokenizer = CaramelTokenizer(weights_dir / "tokenizer.json")
        rv = load_file(str(weights_dir / "voices.safetensors"))
        self.voices = {v: {"bk": rv[f"{v}.bk"].to(self.device, self.dtype), "bv": rv[f"{v}.bv"].to(self.device, self.dtype),
                           "rk": rv[f"{v}.rk"].to(self.device, self.dtype), "rv": rv[f"{v}.rv"].to(self.device, self.dtype),
                           "vec": rv[f"{v}.vec"].float().numpy()}
                       for v in VOICES if f"{v}.bk" in rv}
        # Load real parameters directly without allocating a second, randomly initialized model.
        with torch.device("meta"):
            self.model = CaramelAcousticModel(self.cfg, device)
        self.model.load_checkpoint(weights_dir / "model.safetensors")
        self.model.to(self.device, self.dtype).eval()
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"], device)
        self._sched = {}

    def _get_schedule(self, n_steps, schedule):
        key = (n_steps, schedule)
        if key not in self._sched:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = torch.tensor(t_span[:-1] - t_span[1:], dtype=torch.float32, device=self.device)
            ws = torch.tensor(w_np, dtype=torch.float32, device=self.device)
            self._sched[key] = (dts, ws, self.model.estimator.time_table(t_span), zero)
        return self._sched[key]

    def _flow_step(self, x, both_mu, t_emb, both_cond, w_s, dt_s, b):
        vel = self.model.estimator.velocity(x, both_mu, t_emb, both_cond)
        pos_v, neg_v = vel[:b], vel[b:]
        pf, nf = pos_v.float().reshape(b, -1), neg_v.float().reshape(b, -1)
        st = (pf * nf).sum(1, keepdim=True) / ((nf * nf).sum(1, keepdim=True) + 1e-8)
        base = neg_v * st.reshape(b, 1, 1).to(pos_v.dtype)
        guided = base + (w_s * (pos_v - base).float()).to(pos_v.dtype)
        return x - dt_s.to(x.dtype) * guided

    def _ar_step(self, lm_h, pred_feat, pos, bk, bv, rk, rv, cache_len):
        m = self.model
        stop = torch.argmax(m.stop_head(F.silu(m.stop_proj(lm_h))), dim=-1)
        emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
        mask = (torch.arange(cache_len, device=self.device) <= pos)[None, None, None, :]
        nlm, bk, bv = m.base_lm.step(emb, bk, bv, pos, mask)
        nlm_q = m.fsq_layer(nlm)
        rin = m.fusion_concat_proj(torch.cat([nlm_q, emb], dim=-1))
        nres, rk, rv = m.residual_lm.step(rin, rk, rv, pos, mask)
        return stop, nlm_q[:, 0, :], nres[:, 0, :]

    def _prepare_prefix(self, text, voice, style):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_len = int(v["bk"].shape[3])
        prefix_len = ref_len + len(text_ids)
        if prefix_len + 1 >= self.max_length:
            raise ValueError("This passage is too long. Split it into shorter sentences and try again.")
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))
        m = self.model
        tok = torch.tensor([text_ids], dtype=torch.long, device=self.device)
        enc_out, base_kvs = m.base_lm(m.base_lm.embed_tokens(tok), causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_len)
        res_in = m.fusion_concat_proj(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_len)
        pad = cache_len - prefix_len
        P = lambda t: F.pad(t, (0, 0, 0, pad))
        caches = ([P(k) for k, _ in base_kvs], [P(v_) for _, v_ in base_kvs],
                  [P(k) for k, _ in res_kvs], [P(v_) for _, v_ in res_kvs])
        prefix_cond = torch.zeros(1, self.patch_size, self.feat_dim, dtype=self.dtype, device=self.device)
        return enc_out[:, -1, :], res_out[:, -1, :], prefix_cond, caches, prefix_len, cap, cache_len

    @torch.no_grad()
    def _patches_batch(self, text, voice, seed, steps, style, schedule, batch_size):
        b = max(1, min(4, int(batch_size)))
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(text, voice, style)
        m = self.model
        lm_h, res_h, prefix_cond = lm_h.repeat(b, 1), res_h.repeat(b, 1), prefix_cond.repeat(b, 1, 1)
        bk, bv, rk, rv = [[c.repeat(b, 1, 1, 1).contiguous() for c in group] for group in caches]
        noise = torch.cat([torch.randn((cap, 1, self.patch_size, self.feat_dim), device=self.device, dtype=self.dtype,
                                       generator=torch.Generator(device=self.device).manual_seed(int(seed) + k))
                           for k in range(b)], dim=1)
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)

        def compute(x, lm_h, res_h, prefix_cond, pos):
            mu = torch.cat([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], dim=-1).reshape(b, 2, -1)
            both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = torch.cat([cp, cp], dim=0)
            for j in range(zero, steps):
                if isinstance(pos, int):
                    check_interrupt()
                x = self._flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j], b)
            return x, *self._ar_step(lm_h, x, pos, bk, bv, rk, rv, cache_len)

        patch = compute
        if self.device.type == "cuda" and torch.version.cuda:
            check_interrupt()
            try:
                patch = _capture_patch(compute, (noise[0], lm_h, res_h, prefix_cond), prefix_len)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                # capture_end can raise a second exception while unwinding a failed capture.
                cause = exc
                while cause.__context__ is not None:
                    cause = cause.__context__
                if isinstance(cause, torch.cuda.OutOfMemoryError) or not isinstance(cause, RuntimeError):
                    raise cause
                reason = str(cause).split("\n", 1)[0]
                if "out of memory" in reason.lower() or not any(
                    term in reason.lower() for term in ("captur", "cuda graph", "cudagraph")
                ):
                    raise
                logging.getLogger(__name__).warning("Caramel-2: using eager execution. %s", reason)

        seqs, done, finish_lens, runaway_cap = [[] for _ in range(b)], [False] * b, [], cap
        for i in range(cap):
            check_interrupt()
            pred, stop, lm_h, res_h = patch(noise[i], lm_h, res_h, prefix_cond, prefix_len + i)
            prefix_cond = pred
            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    seqs[k].append(pred[k:k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)
            if all(done):
                break
            if b > 1 and len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break
        return [(torch.cat(seqs[k], dim=1), done[k]) for k in range(b)]


    @torch.inference_mode()
    def generate(self, text, voice, seed, steps, style, best_of):
        candidates = self._patches_batch(text, voice, seed, steps, style, "cosine125_180", best_of)
        decoded = []
        for patches, stopped in candidates:
            check_interrupt()
            decoded.append((patches.float().cpu().numpy(), self.vocoder.decode(patches), stopped))
        check_interrupt()
        best = _score_candidates(decoded, self.voices[voice]["vec"], SAMPLE_RATE)
        return _master_audio(decoded[best][1], SAMPLE_RATE)
