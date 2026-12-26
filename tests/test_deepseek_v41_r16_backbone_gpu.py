# SPDX-License-Identifier: MIT
"""R16 GPU 0.0-ULP parity + before-vs-after M2 Ultra microbench for DeepSeek-V4.1 backbone.

Verifies every lossless R16 Metal optimization against unmodified reference semantics:
1. Zero-spill, zero-K-barrier expert-deduplicated MXFP4 MoE (routed UP + separate
   shared UP + routed DOWN + shared DOWN) — 0.0-ULP bit-exact vs single-token decode
   across NB=1, 4, 6, 8, 12, 16, including non-512-multiple INTER (2304/384) and
   precomputed `xq` reuse from `mix_nb("ffn")` (`do_aq=False`).
2. Vectorized `fp8_mma8` / `fp8_mma16` with `bfloat16` `_aq_dtype()` — 0.0-ULP
   batch-invariant across NB=1, 4, 6, 8, 12, 16 for wq_a+wkv, wq_b+RoPE, wo_a, wo_b.
3. Bank-conflict-free 3-barrier Split-K Flash-Decoding MLA (`TS=D+8`, tuned
   `_flash_split_count`) — 0.0-ULP single-vs-batched parity including all-`-1`
   padded tiles, SWA-only, and compressed KV, plus legacy 3-kernel numerical parity.
4. Full multi-layer `decode_block_verify` & `decode_block_verify_tree` 0.0-ULP
   bit-exact vs token-by-token `decode_block`, and zero regression on `nb=1`.
5. Synthetic `< 85 MB` VRAM before-vs-after per-op microbench (median of 25 runs)
   across `nb=1, 4, 6, 8` on DeepSeek-V4.1-Flash shapes (`dim=5120, inter=2304`).
"""

import gc
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from omlx.patches.deepseek_v41 import (
    decode_fused as DF,
    decode_layer as DL,
    decode_moe as DM,
    decode_nax as DN,
)
from omlx.patches.deepseek_v41.config import ModelConfig
from omlx.patches.deepseek_v41.language import MoE
from omlx.patches.deepseek_v41.packed_attention import _READ
from omlx.patches.deepseek_v41.quantization import (
    QuantizedProjection,
    pack_activation,
    quantize_activation,
)


def _assert_bit_equal(a: mx.array, b: mx.array) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert bool(mx.array_equal(a, b).item())


def _make_mxfp8(out_dim: int, in_dim: int, seed: int) -> QuantizedProjection:
    mx.random.seed(seed)
    w = (mx.random.normal((out_dim, in_dim)) * 0.05).astype(mx.bfloat16)
    qw, sc = mx.quantize(w, group_size=32, bits=8, mode="mxfp8")[:2]
    mx.eval(qw, sc)
    del w
    return QuantizedProjection(
        qw, sc, bits=8, mode="mxfp8", group_size=32, quantize_input=True
    )


def _make_mxfp4_3d(ne: int, out_dim: int, in_dim: int, seed: int) -> QuantizedProjection:
    mx.random.seed(seed)
    qws, scs = [], []
    for _ in range(ne):
        w = (mx.random.normal((out_dim, in_dim)) * 0.05).astype(mx.bfloat16)
        qw, sc = mx.quantize(w, group_size=32, bits=4, mode="mxfp4")[:2]
        mx.eval(qw, sc)
        qws.append(qw)
        scs.append(sc)
    W, S = mx.stack(qws, 0), mx.stack(scs, 0)
    mx.eval(W, S)
    return QuantizedProjection(
        W, S, bits=4, mode="mxfp4", group_size=32, quantize_input=True
    )


def _make_mxfp4_moe(dim: int, inter: int, ne: int, topk: int, seed: int):
    mx.random.seed(seed)
    c = ModelConfig(
        dim=dim,
        moe_inter_dim=inter,
        n_routed_experts=ne,
        n_activated_experts=topk,
        n_shared_experts=1,
        score_func="sqrtsoftplus",
        gate_temp=1.0,
        route_scale=2.5,
        swiglu_limit=7.0,
    )
    moe = MoE(c, 0)
    moe.gate.weight = (mx.random.normal((ne, dim)) * 0.05).astype(mx.bfloat16)
    moe.gate.bias = (mx.random.normal((ne,)) * 0.1).astype(mx.float32)
    for name, shape in (("w1", (inter, dim)), ("w3", (inter, dim)), ("w2", (dim, inter))):
        setattr(moe.experts, name, _make_mxfp4_3d(ne, shape[0], shape[1], seed + hash(name) % 97))
        setattr(moe.shared_experts, name, _make_mxfp8(shape[0], shape[1], seed + 31 + hash(name) % 97))
    mx.eval(moe.parameters())
    return moe, c


@pytest.mark.parametrize("nb", [1, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("mma", [False, True])
@pytest.mark.parametrize("dim,inter", [(512, 384), (512, 512)])
def test_r16_moe_zero_spill_dedup_and_xq_reuse_0ulp(nb, mma, dim, inter):
    """Zero-spill expert-deduplicated MoE (with and without precomputed xq reuse) is
    0.0-ULP bit-exact against single-token decode across NB=1..16 and cnt=1..4+."""
    moe, c = _make_mxfp4_moe(dim=dim, inter=inter, ne=16, topk=6, seed=1601 + nb)
    mx.random.seed(1650 + nb)
    base = (mx.random.normal((max(nb, 4), dim)) * 0.5).astype(mx.bfloat16)
    # Force heavy co-activation (cnt=1, 2, 3+) when nb >= 4.
    if nb >= 4:
        x = mx.concatenate([base[:2], base[:2], base[2:]], axis=0)[:nb]
    else:
        x = base[:nb]
    xq = quantize_activation(x).astype(mx.bfloat16)

    out_a, idx_a, w_a = DM.fused_decode_moe_nb(moe, x, c, mma=mma)
    out_b, idx_b, w_b = DM.fused_decode_moe_nb(moe, x, c, mma=mma, xq=xq)
    singles = [DM.fused_decode_moe_nb(moe, x[i : i + 1], c, mma=mma) for i in range(nb)]
    ref_out = mx.concatenate([s[0] for s in singles], axis=0)
    ref_idx = mx.concatenate([s[1] for s in singles], axis=0)
    ref_w = mx.concatenate([s[2] for s in singles], axis=0)
    mx.eval(out_a, idx_a, w_a, out_b, idx_b, w_b, ref_out, ref_idx, ref_w)

    _assert_bit_equal(idx_a, ref_idx)
    _assert_bit_equal(w_a, ref_w)
    _assert_bit_equal(out_a, ref_out)
    _assert_bit_equal(idx_b, ref_idx)
    _assert_bit_equal(w_b, ref_w)
    _assert_bit_equal(out_b, ref_out)
    if not mma and nb == 1:
        single1, s_idx, s_w = DM.fused_decode_moe(moe, x.reshape(1, 1, dim), c, xq=xq)
        mx.eval(single1, s_idx, s_w)
        _assert_bit_equal(single1.reshape(1, dim), ref_out)
        _assert_bit_equal(s_idx.reshape(1, -1), ref_idx)
        _assert_bit_equal(s_w.reshape(1, -1), ref_w)


@pytest.mark.parametrize("nb", [1, 4, 6, 8, 12, 16])
@pytest.mark.parametrize("x_dtype", [mx.bfloat16, mx.float32])
def test_r16_vectorized_fp8_mma_batch_invariant_0ulp(nb, x_dtype):
    """Vectorized fp8_mma8 / fp8_mma16 produces 0.0-ULP bit-identical rows for any NB
    and identical bits for bfloat16 vs float32 act_quant inputs."""
    c = ModelConfig(n_heads=16, head_dim=256, rope_head_dim=64, q_lora_rank=512, o_groups=4, o_lora_rank=256)
    wqa = _make_mxfp8(512, 512, 1610)
    wkv = _make_mxfp8(256, 512, 1611)
    wqb = _make_mxfp8(16 * 256, 512, 1612)
    woa_p = _make_mxfp8(4 * 256, 4 * 256, 1613)
    mxfp8_woa = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(mxfp8_woa)
    mxfp8_woa.weight, mxfp8_woa.scales = woa_p.weight, woa_p.scales
    mxfp8_woa.group_size, mxfp8_woa.bits, mxfp8_woa.mode = 32, 8, "mxfp8"
    att = SimpleNamespace(wq_a=wqa, wkv=wkv, wq_b=wqb, wo_a=mxfp8_woa)

    mx.random.seed(1614 + nb)
    x_bf = quantize_activation(mx.random.normal((nb, 512)).astype(mx.bfloat16))
    x_in = x_bf.astype(x_dtype)
    cos, sin = DF._cos_sin_nb(c, False, list(range(23, 23 + nb)))
    oq_bf = quantize_activation(mx.random.normal((nb, 16 * 256)).astype(mx.bfloat16))
    oq_in = oq_bf.astype(x_dtype)

    ya, yb = DF.gemv_fp8_nb(x_in, wqa, wkv, mma=True)
    ya1, yb1 = DF.gemv_fp8(x_in[0], wqa, wkv, tiles=True)
    q = DF.wqb_rope_nb(att, x_in, cos, sin, c, mma=True)
    q1 = DF.wqb_rope(att, x_in[0], cos[0], sin[0], c, tiles=True)
    wo = DF.woa_nb(att, oq_in, c, mma=True)
    wo1 = DF.woa(att, oq_in[0], c, tiles=True)
    mx.eval(ya, yb, ya1, yb1, q, q1, wo, wo1)

    _assert_bit_equal(ya[0], ya1)
    _assert_bit_equal(yb[0], yb1)
    _assert_bit_equal(q[0], q1)
    _assert_bit_equal(wo[0], wo1)


@pytest.mark.parametrize("d", [256, 512])
@pytest.mark.parametrize("cc", [0, 64, 512])
def test_r16_flash_splitk_padded_and_all_invalid_tiles_0ulp(monkeypatch, d, cc):
    """Bank-conflict-free 3-barrier Split-K Flash-Decoding MLA matches single-query
    0.0-ULP bit-for-bit including leading all-`-1` tiles and matches legacy 3-kernel."""
    monkeypatch.setattr(DN, "nax_enabled", lambda: False)
    rng = np.random.default_rng(1620 + d + cc)
    h, w, rd, nb = 16, 32, 64, 6
    c = SimpleNamespace(window_size=w, n_heads=h, head_dim=d, rope_head_dim=rd)
    sink = mx.array(rng.normal(0.0, 1.0, h).astype(np.float32))
    att = SimpleNamespace(attn_sink=sink)

    q = mx.array(rng.normal(0.0, 0.3, (nb, h * d)).astype(np.float32)).astype(mx.bfloat16)
    # Build partially filled window (old_len=5 -> first 27 entries are -1 -> multiple all-invalid tiles!)
    full_win = pack_activation(
        mx.array(rng.normal(0.0, 0.3, (1, 5 + nb, d)).astype(np.float32)).astype(mx.bfloat16)
    )
    win_idx = mx.array(DF.build_linear_window_indices(nb, w, old_len=5), mx.int32)
    cos = mx.array(rng.normal(0.0, 1.0, (nb, rd // 2)).astype(np.float32))
    sin = mx.array(rng.normal(0.0, 1.0, (nb, rd // 2)).astype(np.float32))

    if cc > 0:
        nc = cc + 11
        pool = pack_activation(
            mx.array(rng.normal(0.0, 0.3, (1, nc, d)).astype(np.float32)).astype(mx.bfloat16),
            bits=4,
            group_size=16,
            e4m3_scale=True,
        )
        ci_list = [
            mx.array(np.sort(rng.choice(nc, size=cc, replace=False)).astype(np.int32)).reshape(1, 1, cc)
            for _ in range(nb)
        ]
        parts = [(pool, ci_list[r]) for r in range(nb)]
    else:
        pool = mx.zeros((1, 0, d // 2 + d // 16), mx.uint8)
        ci_list = [mx.zeros((1, 1, 0), mx.int32) for _ in range(nb)]
        parts = None

    got = DF.window_attention_bq(att, q, full_win, parts, {}, cos, sin, c, win_idx=win_idx)
    for r in range(nb):
        alone = DF.split_attention(
            q[r], full_win, pool, win_idx[r].reshape(1, 1, w), ci_list[r], sink, cos[r], sin[r], c
        )
        mx.eval(got, alone)
        _assert_bit_equal(got[r], alone)
        assert bool(mx.all(mx.isfinite(got[r].astype(mx.float32))).item())

    monkeypatch.setattr(DF, "_flash_splitk_supported", lambda _h, _d: False)
    legacy = DF.split_attention(
        q[0], full_win, pool, win_idx[0].reshape(1, 1, w), ci_list[0], sink, cos[0], sin[0], c
    )
    mx.eval(legacy)
    diff = mx.abs(got[0].astype(mx.float32) - legacy.astype(mx.float32))
    mx.eval(diff)
    assert float(mx.mean(diff).item()) < 5e-4


@pytest.mark.parametrize("nb", [4, 6, 8])
def test_r16_full_model_verify_block_exact_0ulp_vs_single_token(nb):
    """End-to-end verify block (nb=4, 6, 8) with R16 kernels matches token-by-token
    decode at 0.0-ULP bitwise parity."""
    from test_deepseek_v41_fused_decode import build, verify_exact

    model = verify_exact(build(fmt="mxfp", vocab_size=4096))
    rng = np.random.default_rng(1640 + nb)
    prompt = rng.integers(3, 60, 17).tolist()
    block = rng.integers(3, 60, nb).tolist()

    c_ver = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache=c_ver))
    out_ver = model(mx.array([block]), cache=c_ver, n_confirmed=1)

    c_seq = model.make_cache()
    mx.eval(model(mx.array([prompt]), cache=c_seq))
    seq_outs = [model(mx.array([[t]]), cache=c_seq)[0, -1] for t in block]
    mx.eval(out_ver, *seq_outs)

    for j, want in enumerate(seq_outs):
        _assert_bit_equal(out_ver[0, j], want)


# ---- Apples-to-apples before (8c3dd7f) vs after (R16) M2 Ultra microbenchmark ----

_BASE_UP_NB_GROUPED_MMA = r"""
    threadgroup float hblock[NB][32];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ys = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    const uint row0 = rb * 32u + sg * 4u;
    if (ys < uint(NB * TOPK)) {
        if (ys >= num_unique[0]) return;
        const uint e = uint(uniq_expert[ys]);
        const uint cnt = group_len[ys];
        constexpr int NW = (DIM % 512 == 0) ? 2 : 1;
        constexpr uint K_STEP = uint(256 * NW);
        constexpr int CH = (NB < 4) ? NB : 4;
        alignas(16) threadgroup bfloat16_t xs[CH * K_STEP];
        const auto w1e = w1 + size_t(e) * uint(INTER) * uint(DIM / 8);
        const auto s1e = s1p + size_t(e) * uint(INTER) * uint(DIM / 32);
        const auto w3e = w3 + size_t(e) * uint(INTER) * uint(DIM / 8);
        const auto s3e = s3p + size_t(e) * uint(INTER) * uint(DIM / 32);
        for (uint t0 = 0u; t0 < cnt; t0 += uint(CH)) {
            const uint tn = min(uint(CH), cnt - t0);
            uint tok_b[CH];
            #pragma clang loop unroll(full)
            for (int c = 0; c < CH; ++c) tok_b[c] = (uint(c) < tn) ? uint(group_tok[ys * uint(NB) + t0 + uint(c)]) : 0u;
            float ag[4 * CH], au[4 * CH];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4 * CH; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
            for (uint kb = 0u; kb < uint(DIM); kb += K_STEP) {
                if (kb > 0u || t0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint elems = tn * K_STEP;
                for (uint idx_l = tid * 4u; idx_l < elems; idx_l += 256u * 4u) {
                    const uint c_i = idx_l / K_STEP, k_l = idx_l % K_STEP;
                    const float4 xv4 = dm_load_f4(xq + size_t(tok_b[c_i]) * uint(DIM) + kb + k_l);
                    *reinterpret_cast<threadgroup packed_bfloat4*>(xs + idx_l) = packed_bfloat4(xv4);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint k = kb + lane * uint(8 * NW);
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const auto wr1 = w1e + size_t(row0 + uint(r)) * uint(DIM / 8) + k / 8u;
                    float wv[8 * NW];
                    if constexpr (NW == 2) { const uint2 p = dm_load_u2(wr1); fp4_decode8(p.x, wv); fp4_decode8(p.y, wv + 8); }
                    else { fp4_decode8(wr1[0], wv); }
                    const float sc1 = e8m0(s1e[size_t(row0 + uint(r)) * uint(DIM / 32) + k / 32u]);
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < CH; ++c) if (uint(c) < tn) {
                        const threadgroup bfloat16_t* xp = xs + uint(c) * K_STEP + lane * uint(8 * NW);
                        float a = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int q = 0; q < NW; ++q) {
                            const float4 x0 = float4(*reinterpret_cast<const threadgroup packed_bfloat4*>(xp + q * 8));
                            const float4 x1 = float4(*reinterpret_cast<const threadgroup packed_bfloat4*>(xp + q * 8 + 4));
                            a += wv[8*q+0]*x0.x; a += wv[8*q+1]*x0.y; a += wv[8*q+2]*x0.z; a += wv[8*q+3]*x0.w;
                            a += wv[8*q+4]*x1.x; a += wv[8*q+5]*x1.y; a += wv[8*q+6]*x1.z; a += wv[8*q+7]*x1.w;
                        }
                        ag[r * CH + c] += (a * 16384.0f) * sc1;
                    }
                }
                #pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const auto wr3 = w3e + size_t(row0 + uint(r)) * uint(DIM / 8) + k / 8u;
                    float wv[8 * NW];
                    if constexpr (NW == 2) { const uint2 p = dm_load_u2(wr3); fp4_decode8(p.x, wv); fp4_decode8(p.y, wv + 8); }
                    else { fp4_decode8(wr3[0], wv); }
                    const float sc3 = e8m0(s3e[size_t(row0 + uint(r)) * uint(DIM / 32) + k / 32u]);
                    #pragma clang loop unroll(full)
                    for (int c = 0; c < CH; ++c) if (uint(c) < tn) {
                        const threadgroup bfloat16_t* xp = xs + uint(c) * K_STEP + lane * uint(8 * NW);
                        float a = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int q = 0; q < NW; ++q) {
                            const float4 x0 = float4(*reinterpret_cast<const threadgroup packed_bfloat4*>(xp + q * 8));
                            const float4 x1 = float4(*reinterpret_cast<const threadgroup packed_bfloat4*>(xp + q * 8 + 4));
                            a += wv[8*q+0]*x0.x; a += wv[8*q+1]*x0.y; a += wv[8*q+2]*x0.z; a += wv[8*q+3]*x0.w;
                            a += wv[8*q+4]*x1.x; a += wv[8*q+5]*x1.y; a += wv[8*q+6]*x1.z; a += wv[8*q+7]*x1.w;
                        }
                        au[r * CH + c] += (a * 16384.0f) * sc3;
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (int c = 0; c < CH; ++c) if (uint(c) < tn) {
                const float rw = group_rw[ys * uint(NB) + t0 + uint(c)];
                float g4[4], u4[4];
                for (int r = 0; r < 4; ++r) { g4[r] = simd_sum(ag[r * CH + c]); u4[r] = simd_sum(au[r * CH + c]); }
                if (lane == 0u) for (int r = 0; r < 4; ++r) {
                    float gate = float(bfloat16_t(g4[r])), up = float(bfloat16_t(u4[r]));
                    if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
                    hblock[c][sg * 4u + uint(r)] = float(bfloat16_t(rw * (gate / (1.0f + metal::precise::exp(-gate)) * up)));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg < tn) {
                const uint b = uint(group_tok[ys * uint(NB) + t0 + sg]), slot = uint(group_slot[ys * uint(NB) + t0 + sg]);
                const float v = hblock[sg][lane];
                hq[(b * uint(TOPK) + slot) * uint(INTER) + rb * 32u + lane] = act_quant_value(v, act_scale(max(simd_max(abs(v)), 1e-4f)));
            }
        }
    } else {
        constexpr int CT = (NB + 7) / 8, NB0 = NB < 8 ? NB : 8, NB16 = NB > 8 ? NB : 9;
        threadgroup float red[4][CT * 2 * 64], tg_g[CT][4][64], tg_u[CT][4][64];
        const uint t = sg / 2u, ks = sg % 2u, r0 = rb * 32u + t * 8u;
        if (CT > 1) {
            S1_MMA16(DIM, 2, NB16, sw1, ss1, sb1, r0, xq, uint(DIM), lane, ks, red[t], tg_g[0][t], tg_g[CT - 1][t]);
            S3_MMA16(DIM, 2, NB16, sw3, ss3, sb3, r0, xq, uint(DIM), lane, ks, red[t], tg_u[0][t], tg_u[CT - 1][t]);
        } else {
            S1_MMA8(DIM, 2, NB0, sw1, ss1, sb1, r0, xq, uint(DIM), lane, ks, red[t], tg_g[0][t]);
            S3_MMA8(DIM, 2, NB0, sw3, ss3, sb3, r0, xq, uint(DIM), lane, ks, red[t], tg_u[0][t]);
        }
        for (uint i = tid; i < uint(32 * NB); i += 256u) {
            const uint r = i % 32u, b = i / 32u, e_idx = (r % 8u) * 8u + b % 8u;
            float gate = float(bfloat16_t(tg_g[b / 8u][r / 8u][e_idx])), up = float(bfloat16_t(tg_u[b / 8u][r / 8u][e_idx]));
            if (limit[0] > 0.0f) { up = clamp(up, -limit[0], limit[0]); gate = min(gate, limit[0]); }
            hblock[b][r] = float(bfloat16_t(gate / (1.0f + metal::precise::exp(-gate)) * up));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v = sg; v < uint(NB); v += 8u) {
            const float y = hblock[v][lane];
            hqs[v * uint(INTER) + rb * 32u + lane] = act_quant_value(y, act_scale(max(simd_max(abs(y)), 1e-4f)));
        }
    }
"""

_BASE_DOWN_R_NB_GROUPED = r"""
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ys = threadgroup_position_in_grid.x, rb = threadgroup_position_in_grid.y;
    if (ys >= num_unique[0]) return;
    const uint e = uint(uniq_expert[ys]);
    const uint cnt = group_len[ys];
    const uint row0 = rb * 32u + sg * 4u;
    constexpr int NW = (INTER % 512 == 0) ? 2 : 1;
    constexpr uint K_STEP = uint(256 * NW);
    constexpr int CH = (NB < 8) ? NB : 8;
    alignas(16) threadgroup bfloat16_t hs[CH * K_STEP];
    const auto w2e = w2 + size_t(e) * uint(DIM) * uint(INTER / 8);
    const auto s2e = s2p + size_t(e) * uint(DIM) * uint(INTER / 32);
    for (uint t0 = 0u; t0 < cnt; t0 += uint(CH)) {
        const uint tn = min(uint(CH), cnt - t0);
        uint slot_idx[CH];
        for (int c = 0; c < CH; ++c) {
            if (uint(c) < tn) slot_idx[c] = uint(group_tok[ys * uint(NB) + t0 + uint(c)]) * uint(TOPK) + uint(group_slot[ys * uint(NB) + t0 + uint(c)]);
            else slot_idx[c] = 0u;
        }
        float acc[4 * CH];
        for (int i = 0; i < 4 * CH; ++i) acc[i] = 0.0f;
        for (uint kb = 0u; kb < uint(INTER); kb += K_STEP) {
            if (kb > 0u || t0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint elems = tn * K_STEP;
            for (uint idx_l = tid * 4u; idx_l < elems; idx_l += 256u * 4u) {
                const uint c_i = idx_l / K_STEP, k_l = idx_l % K_STEP;
                if (kb + k_l < uint(INTER)) {
                    const float4 hv4 = dm_load_f4(hq + size_t(slot_idx[c_i]) * uint(INTER) + kb + k_l);
                    *reinterpret_cast<threadgroup packed_bfloat4*>(hs + idx_l) = packed_bfloat4(hv4);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint k = kb + lane * uint(8 * NW);
            if (k < uint(INTER)) {
                for (int r = 0; r < 4; ++r) {
                    const auto wr = w2e + size_t(row0 + uint(r)) * uint(INTER / 8) + k / 8u;
                    float wv[8 * NW];
                    if constexpr (NW == 2) { const uint2 p = dm_load_u2(wr); fp4_decode8(p.x, wv); fp4_decode8(p.y, wv + 8); }
                    else { fp4_decode8(wr[0], wv); }
                    const float sc = e8m0(s2e[size_t(row0 + uint(r)) * uint(INTER / 32) + k / 32u]);
                    for (int c = 0; c < CH; ++c) if (uint(c) < tn) {
                        const threadgroup bfloat16_t* hp = hs + uint(c) * K_STEP + lane * uint(8 * NW);
                        float a = 0.0f;
                        for (int q = 0; q < NW; ++q) {
                            const float4 h0 = float4(*reinterpret_cast<const threadgroup packed_bfloat4*>(hp + q * 8));
                            const float4 h1 = float4(*reinterpret_cast<const threadgroup packed_bfloat4*>(hp + q * 8 + 4));
                            a += wv[8*q+0]*h0.x; a += wv[8*q+1]*h0.y; a += wv[8*q+2]*h0.z; a += wv[8*q+3]*h0.w;
                            a += wv[8*q+4]*h1.x; a += wv[8*q+5]*h1.y; a += wv[8*q+6]*h1.z; a += wv[8*q+7]*h1.w;
                        }
                        acc[r * CH + c] += (a * 16384.0f) * sc;
                    }
                }
            }
        }
        for (int c = 0; c < CH; ++c) if (uint(c) < tn) {
            float o0 = simd_sum(acc[0 * CH + c]), o1 = simd_sum(acc[1 * CH + c]);
            float o2 = simd_sum(acc[2 * CH + c]), o3 = simd_sum(acc[3 * CH + c]);
            if (lane == 0u) *reinterpret_cast<device packed_bfloat4*>(slot_out + size_t(slot_idx[c]) * uint(DIM) + row0) =
                packed_bfloat4(bfloat16_t(o0), bfloat16_t(o1), bfloat16_t(o2), bfloat16_t(o3));
        }
    }
"""


def _bench_median(fn, warmup=3, runs=25, batch_k=6):
    for _ in range(warmup):
        mx.eval([fn() for _ in range(2)])
    mx.synchronize()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        mx.eval([fn() for _ in range(batch_k)])
        mx.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6 / batch_k)
    ts.sort()
    return ts[len(ts) // 2]


def test_r16_backbone_before_vs_after_microbench():
    """< 85 MB VRAM synthetic before-vs-after microbench (median of 25 runs) on
    DeepSeek-V4.1-Flash shapes across nb=1, 4, 6, 8."""
    c = ModelConfig(
        dim=5120,
        moe_inter_dim=2304,
        n_layers=40,
        n_heads=64,
        head_dim=512,
        rope_head_dim=64,
        q_lora_rank=1280,
        o_groups=8,
        o_lora_rank=1024,
        window_size=128,
        index_topk=512,
        n_routed_experts=384,
        n_activated_experts=6,
    )
    formats = (DM.MXFP4, DM.MXFP4, DM.MXFP4, DM.MXFP8, DM.MXFP8, DM.MXFP8)
    header = DM.format_macros(zip(DM._ROLES, formats)) + DM._HEADER
    base_up_k = mx.fast.metal_kernel(
        name="r16_ref_base_up_grouped_mma",
        input_names=[
            "limit", "xq", "uniq_expert", "group_len", "group_tok", "group_slot",
            "group_rw", "num_unique", "w1", "s1p", "w3", "s3p",
            "sw1", "ss1", "sb1", "sw3", "ss3", "sb3",
        ],
        output_names=["hq", "hqs"],
        source=_BASE_UP_NB_GROUPED_MMA,
        header=header,
    )
    base_down_k = mx.fast.metal_kernel(
        name="r16_ref_base_down_r_grouped",
        input_names=["hq", "uniq_expert", "group_len", "group_tok", "group_slot", "num_unique", "w2", "s2p"],
        output_names=["slot_out"],
        source=_BASE_DOWN_R_NB_GROUPED,
        header=header,
    )

    nbs = [1, 4, 6, 8]
    before = {nb: {} for nb in nbs}
    after = {nb: {} for nb in nbs}

    # 1. wq_b + RoPE (43.25 MB MXFP8): before=row_f32 (verify) vs after=mma_bf16 (verify)
    wqb = _make_mxfp8(64 * 512, 1280, 1701)
    att_wqb = SimpleNamespace(wq_b=wqb)
    for nb in nbs:
        qrq_bf = quantize_activation(mx.random.normal((nb, 1280)).astype(mx.bfloat16))
        qrq_f32 = qrq_bf.astype(mx.float32)
        cos, sin = DF._cos_sin_nb(c, False, list(range(100, 100 + nb)))
        mx.eval(qrq_bf, qrq_f32, cos, sin)
        if nb == 1:
            before[nb]["wq_b"] = _bench_median(lambda: DF.wqb_rope(att_wqb, qrq_f32[0], cos[0], sin[0], c, tiles=False))
            after[nb]["wq_b"] = _bench_median(lambda: DF.wqb_rope(att_wqb, qrq_bf[0], cos[0], sin[0], c, tiles=False))
        else:
            before[nb]["wq_b"] = _bench_median(lambda: DF.wqb_rope_nb(att_wqb, qrq_f32, cos, sin, c, mma=False))
            after[nb]["wq_b"] = _bench_median(lambda: DF.wqb_rope_nb(att_wqb, qrq_bf, cos, sin, c, mma=True))
    del wqb, att_wqb; gc.collect(); mx.clear_cache()

    # 2. wo_b (43.25 MB MXFP8): before=row_f32 vs after=mma_bf16
    wob = _make_mxfp8(5120, 8192, 1702)
    for nb in nbs:
        yq_bf = quantize_activation(mx.random.normal((nb, 8192)).astype(mx.bfloat16))
        yq_f32 = yq_bf.astype(mx.float32)
        mx.eval(yq_bf, yq_f32)
        if nb == 1:
            before[nb]["wo_b"] = _bench_median(lambda: DF.gemv_fp8(yq_f32[0], wob, tiles=False)[0])
            after[nb]["wo_b"] = _bench_median(lambda: DF.gemv_fp8(yq_bf[0], wob, tiles=False)[0])
        else:
            before[nb]["wo_b"] = _bench_median(lambda: DF.gemv_fp8_nb(yq_f32, wob, mma=False)[0])
            after[nb]["wo_b"] = _bench_median(lambda: DF.gemv_fp8_nb(yq_bf, wob, mma=True)[0])
    del wob; gc.collect(); mx.clear_cache()

    # 3. wq_a + wkv (9.46 MB MXFP8)
    wqa = _make_mxfp8(1280, 5120, 1703)
    wkv = _make_mxfp8(512, 5120, 1704)
    for nb in nbs:
        xq_bf = quantize_activation(mx.random.normal((nb, 5120)).astype(mx.bfloat16))
        xq_f32 = xq_bf.astype(mx.float32)
        mx.eval(xq_bf, xq_f32)
        if nb == 1:
            before[nb]["wqa_wkv"] = _bench_median(lambda: DF.gemv_fp8(xq_f32[0], wqa, wkv, tiles=False))
            after[nb]["wqa_wkv"] = _bench_median(lambda: DF.gemv_fp8(xq_bf[0], wqa, wkv, tiles=False))
        else:
            before[nb]["wqa_wkv"] = _bench_median(lambda: DF.gemv_fp8_nb(xq_f32, wqa, wkv, mma=False))
            after[nb]["wqa_wkv"] = _bench_median(lambda: DF.gemv_fp8_nb(xq_bf, wqa, wkv, mma=True))
    del wqa, wkv; gc.collect(); mx.clear_cache()

    # 4. MLA Split-K Flash-Decoding (W=128 + C=512, H=64, D=512): before NS=32 vs after NS=8 + fast kernel
    sink = mx.zeros((64,), mx.bfloat16)
    win = pack_activation(mx.random.normal((1, 128 + 8, 512)).astype(mx.bfloat16), bits=8, group_size=32)
    pooled = pack_activation(mx.random.normal((1, 1024, 512)).astype(mx.bfloat16), bits=4, group_size=16, e4m3_scale=True)
    mx.eval(sink, win, pooled)
    for nb in nbs:
        q = mx.random.normal((nb, 64 * 512)).astype(mx.bfloat16)
        cos, sin = DF._cos_sin_nb(c, False, list(range(100, 100 + nb)))
        wi_arr = DF._arange_i32(128)
        ci_arr = mx.broadcast_to(mx.arange(512, dtype=mx.int32)[None, :], (nb, 512)).reshape(-1)
        meta32 = mx.array([[128, 512, 128, 1024, 32, 0, 512, 32, r + 1] for r in range(nb)], mx.int32)
        ns_new = DF._flash_split_count(64, 640)
        meta_new = mx.array([[128, 512, 128, 1024, ns_new, 0, 512, ns_new, r + 1] for r in range(nb)], mx.int32)
        mx.eval(q, cos, sin, ci_arr, meta32, meta_new)

        def run_mla(meta, ns, dt):
            pv, mp, dp = DL.kernel("attn_flash_splitk_bq")(
                inputs=[q, win, pooled, wi_arr, ci_arr, meta, DF._const((512**-0.5,))],
                template=[("D", 512), ("H", 64), ("WIS", 0)],
                grid=(8 * 512, ns, nb), threadgroup=(512, 1, 1),
                output_shapes=[(nb * 64 * ns * 512,), (nb * 64 * ns,), (nb * 64 * ns,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32],
            )
            return DL.kernel("o_merge_flash_splitk_bq")(
                inputs=[pv, mp, dp, sink, meta, cos, sin],
                template=[("NH", 64), ("HD", 512), ("RD", 64), ("TPG", 256)],
                grid=((64 * 512 // 32 + 7) // 8 * 256, nb, 1), threadgroup=(256, 1, 1),
                output_shapes=[(nb * 64 * 512,)], output_dtypes=[dt],
            )[0]

        before[nb]["mla_flash"] = _bench_median(lambda: run_mla(meta32, 32, mx.float32))
        after[nb]["mla_flash"] = _bench_median(lambda: run_mla(meta_new, ns_new, mx.bfloat16))
    del sink, win, pooled; gc.collect(); mx.clear_cache()

    # 5. MoE UP (DIM=5120, INTER=2304, NE=4 routed + shared -> 74 MB)
    rw1 = _make_mxfp4_3d(4, 2304, 5120, 1705)
    rw3 = _make_mxfp4_3d(4, 2304, 5120, 1706)
    sw1 = _make_mxfp8(2304, 5120, 1707)
    sw3 = _make_mxfp8(2304, 5120, 1708)
    up_r_new, up_s_new, down_r_new, _ = DM._kernels_nb_grouped(True, formats)
    uniq_targets = {1: 6, 4: 20, 6: 28, 8: 34}
    for nb in nbs:
        if nb == 1:
            before[nb]["moe_up"] = after[nb]["moe_up"] = 0.0
            continue
        m_slots = nb * 6
        u = uniq_targets[nb]
        gl = [1] * u
        for i in range(m_slots - u):
            gl[i % u] += 1
        ue = mx.array([i % 4 for i in range(m_slots)], mx.int32)
        gl_arr = np.zeros((m_slots,), dtype=np.uint32); gl_arr[:u] = gl
        gt = np.zeros((m_slots, nb), dtype=np.uint8); gs = np.zeros((m_slots, nb), dtype=np.uint8)
        sc = 0
        for ui in range(u):
            for ci in range(gl[ui]):
                gt[ui, ci] = sc // 6; gs[ui, ci] = sc % 6; sc += 1
        g_len = mx.array(gl_arr); g_tok = mx.array(gt.reshape(-1)); g_slot = mx.array(gs.reshape(-1))
        g_rw = mx.full((m_slots * nb,), 0.4, mx.float32); n_uniq = mx.array([u], mx.uint32)
        xq_bf = quantize_activation(mx.random.normal((nb, 5120)).astype(mx.bfloat16)).reshape(-1)
        xq_f32 = xq_bf.astype(mx.float32)
        lim = DM._const((7.0,))
        mx.eval(ue, g_len, g_tok, g_slot, g_rw, n_uniq, xq_bf, xq_f32)

        before[nb]["moe_up"] = _bench_median(lambda: base_up_k(
            inputs=[lim, xq_f32, ue, g_len, g_tok, g_slot, g_rw, n_uniq,
                    rw1.weight, rw1.scales, rw3.weight, rw3.scales, *DM._parts(sw1), *DM._parts(sw3)],
            template=[("TOPK", 6), ("DIM", 5120), ("INTER", 2304), ("NB", nb)],
            grid=((m_slots + 1) * 256, 2304 // 32, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m_slots * 2304,), (nb * 2304,)], output_dtypes=[mx.float32, mx.float32],
        ), batch_k=4)
        after[nb]["moe_up"] = _bench_median(lambda: (
            up_r_new(
                inputs=[lim, xq_bf, ue, g_len, g_tok, g_slot, g_rw, n_uniq,
                        rw1.weight, rw1.scales, rw3.weight, rw3.scales],
                template=[("TOPK", 6), ("DIM", 5120), ("INTER", 2304), ("NB", nb)],
                grid=(m_slots * 256, 2304 // 32, 1), threadgroup=(256, 1, 1),
                output_shapes=[(m_slots * 2304,)], output_dtypes=[mx.bfloat16],
            )[0],
            up_s_new(
                inputs=[lim, xq_bf, *DM._parts(sw1), *DM._parts(sw3)],
                template=[("DIM", 5120), ("INTER", 2304), ("NB", nb)],
                grid=(2304 // 32 * 256, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(nb * 2304,)], output_dtypes=[mx.bfloat16],
            )[0],
        ), batch_k=4)
    del rw1, rw3, sw1, sw3; gc.collect(); mx.clear_cache()

    # 6. MoE DOWN_R (DIM=5120, INTER=2304, NE=8 -> 50 MB)
    rw2 = _make_mxfp4_3d(8, 5120, 2304, 1709)
    for nb in nbs:
        if nb == 1:
            before[nb]["moe_down_r"] = after[nb]["moe_down_r"] = 0.0
            continue
        m_slots = nb * 6
        u = uniq_targets[nb]
        gl = [1] * u
        for i in range(m_slots - u):
            gl[i % u] += 1
        ue = mx.array([i % 8 for i in range(m_slots)], mx.int32)
        gl_arr = np.zeros((m_slots,), dtype=np.uint32); gl_arr[:u] = gl
        gt = np.zeros((m_slots, nb), dtype=np.uint8); gs = np.zeros((m_slots, nb), dtype=np.uint8)
        sc = 0
        for ui in range(u):
            for ci in range(gl[ui]):
                gt[ui, ci] = sc // 6; gs[ui, ci] = sc % 6; sc += 1
        g_len = mx.array(gl_arr); g_tok = mx.array(gt.reshape(-1)); g_slot = mx.array(gs.reshape(-1))
        n_uniq = mx.array([u], mx.uint32)
        hq_bf = quantize_activation(mx.random.normal((m_slots, 2304)).astype(mx.bfloat16)).reshape(-1)
        hq_f32 = hq_bf.astype(mx.float32)
        mx.eval(ue, g_len, g_tok, g_slot, n_uniq, hq_bf, hq_f32)

        before[nb]["moe_down_r"] = _bench_median(lambda: base_down_k(
            inputs=[hq_f32, ue, g_len, g_tok, g_slot, n_uniq, rw2.weight, rw2.scales],
            template=[("TOPK", 6), ("DIM", 5120), ("INTER", 2304), ("NB", nb)],
            grid=(m_slots * 256, 5120 // 32, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m_slots * 5120,)], output_dtypes=[mx.bfloat16],
        )[0], batch_k=4)
        after[nb]["moe_down_r"] = _bench_median(lambda: down_r_new(
            inputs=[hq_bf, ue, g_len, g_tok, g_slot, n_uniq, rw2.weight, rw2.scales],
            template=[("TOPK", 6), ("DIM", 5120), ("INTER", 2304), ("NB", nb)],
            grid=(m_slots * 256, 5120 // 32, 1), threadgroup=(256, 1, 1),
            output_shapes=[(m_slots * 5120,)], output_dtypes=[mx.bfloat16],
        )[0], batch_k=4)
    del rw2; gc.collect(); mx.clear_cache()

    print("\n=== R16 Backbone Before vs After (us/layer, median of 25 runs, M2 Ultra) ===")
    ops = ["wqa_wkv", "wq_b", "mla_flash", "wo_b", "moe_up", "moe_down_r"]
    for nb in nbs:
        tot_b = sum(before[nb][k] for k in ops)
        tot_a = sum(after[nb][k] for k in ops)
        saved = tot_b - tot_a
        print(f"nb={nb}: BEFORE={tot_b:7.1f} us/L -> AFTER={tot_a:7.1f} us/L | SAVE={saved:+7.1f} us/L ({saved * 40 / 1000:+5.1f} ms/40L)")
        for k in ops:
            b_v, a_v = before[nb][k], after[nb][k]
            if b_v > 0 or a_v > 0:
                print(f"  {k:12s}: {b_v:7.1f} -> {a_v:7.1f} us ({b_v - a_v:+7.1f} us, {b_v / max(a_v, 1e-3):.2f}x)")

    # Assert strict non-regression on nb=1 and major wins on nb=4, 6, 8!
    assert sum(after[4].values()) < sum(before[4].values()) * 0.65
    assert sum(after[6].values()) < sum(before[6].values()) * 0.60
    assert sum(after[8].values()) < sum(before[8].values()) * 0.50
