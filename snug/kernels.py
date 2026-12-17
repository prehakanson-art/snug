"""Custom Metal kernels (via mx.fast.metal_kernel) for LittleBit-NL.

Kernels
-------
* ``viterbi``         -- tail-biting trellis encoder (one 1024-thread threadgroup per 128-weight tile)
* ``trellis_mv``      -- batch-1 trellis-decode matvec, 4 rows per simdgroup (port of mv_trellis_r4),
                         with fused per-row scale and fused LittleBit base stage-2
* ``bin_mv1``         -- LittleBit base stage 1:  t = mid * (sign(V) @ (v2 * x))
* ``moe_*``           -- the same, gathering the selected experts of a MoE layer in one dispatch
* ``trellis_dequant`` -- decode a whole code matrix to fp16 (used by batched prefill)
* ``hadamard``        -- randomized Hadamard transform  out = post * H^(T)(pre * x)

All kernels compute in fp32.
"""
from __future__ import annotations

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np

from . import hadamard as had
from .trellis import CHUNK, TILE_ROWS, TILE_T, init_window

CODE_FN = r"""
// 3INST computed codebook (QTIP). lb_code2 is the second value of a V=2 state (one more LCG round).
inline float lb_code(uint s) {
  uint c = s * 89226354u + 64248484u;
  c = (c & 0x8FFF8FFFu) ^ 0x3B603B60u;
  half2 h = as_type<half2>(c);
  return float(h.x) + float(h.y);
}
inline float lb_code2(uint s) {
  uint c = s * 89226354u + 64248484u;
  c = c * 89226354u + 64248484u;
  c = (c & 0x8FFF8FFFu) ^ 0x3B603B60u;
  half2 h = as_type<half2>(c);
  return float(h.x) + float(h.y);
}
"""

# ============================================================================ Viterbi encoder

_VITERBI_SRC = r"""
  // Bitshift trellis, KS = K*V bits shifted per step, V values decoded per state.
  // m-formulation: m_t[low] = min over the top KS bits j of cost_t[(j << (L-KS)) | low]
  //   m_t[low] = min_j ( m_{t-1}[(j << (L-2KS)) | (low >> KS)] + d((j << (L-KS)) | low, x_t) )
  // Each of the 1024 threads owns G consecutive lows; m values are exchanged through threadgroup
  // memory in NPH phases of 4096 entries. bp_t[low] = argmin j (packed KS bits per low).
  constexpr uint KS = K * V;
  constexpr uint TS = T / V;
  constexpr uint J = 1u << KS;
  constexpr uint NL = 1u << (L - KS);
  constexpr uint NT = 1024;
  constexpr uint G = NL / NT;
  constexpr uint NPH = (NL + 4095) / 4096;
  constexpr uint SH = L - 2 * KS;
  constexpr uint NW = (T * K) / 32;
  constexpr uint W1S = W1 / V;
  constexpr uint JU = (G >= 8) ? 1 : (8 / G);   // unroll j so each unrolled body has ~8 evaluations
  const float INF = 1e30f;

  uint tid = thread_position_in_threadgroup.x;
  uint tile = threadgroup_position_in_grid.x;
  threadgroup float mbuf[4096];
  threadgroup float xbuf[T];
  threadgroup float red_v[32];
  threadgroup uint red_s[32];
  threadgroup uint sh_state;
  threadgroup uint sym_buf[TS];

  device const float* xs = x + (ulong)tile * T;
  device uint* bpt = bp + (ulong)tile * TS * NT;
  if (tid < T) xbuf[tid] = xs[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3INST codes without per-state multiplies: lb_code(s) masks the LCG word s*A + B. For the states a
  // thread evaluates, s = (j << (L-KS)) | (tid*G + g), so s*A + B = cbase + (g*A + (j << (L-KS))*A) where
  // the bracket is a compile-time constant once the j/g loops are unrolled (all arithmetic mod 2^32,
  // identical to lb_code / lb_code2). Same decisions and outputs as the reference kernel.
  constexpr uint CA = 89226354u, CB = 64248484u;
  const uint cbase = (tid * G) * CA + CB;
  // second LCG round: (s*A + B)*A + B = s*A^2 + (A*B + B)
  const uint cb2 = (tid * G) * (CA * CA) + (CA * CB + CB);
  // G divides 2^KS here (L - KS <= 16), so all G lows of a thread share the predecessor index
  constexpr bool SHARED_PREV = (G <= J);
  constexpr bool USE_BJ = (G <= 4);
  constexpr uint BJN = USE_BJ ? G : 1;
  float m[G];
  uint E = 0;
  for (uint pass = 0; pass < 2; pass++) {
    uint steps = (pass == 0) ? W1S : TS;
    for (uint g = 0; g < G; g++) {
      uint low = tid * G + g;
      m[g] = (pass == 0) ? 0.0f : ((low == (E & (NL - 1))) ? 0.0f : INF);
    }
    for (uint t = 0; t < steps; t++) {
      uint pos = (pass == 0) ? ((t + TS - W1S / 2) % TS) : t;
      float xv = xbuf[pos * V];
      float xv2 = (V == 2) ? xbuf[pos * V + 1] : 0.0f;
      float best[G];
      uint bj[BJN];       // per-low argmin j (few lows per thread) or one packed word
      uint packed = 0;
      #pragma clang loop unroll(full)
      for (uint g = 0; g < G; g++) best[g] = INF * 4.0f;
      #pragma clang loop unroll(full)
      for (uint g = 0; g < BJN; g++) bj[g] = 0;
      #pragma clang loop unroll(full)
      for (uint p = 0; p < NPH; p++) {
        if (((tid * G) >> 12) == p) {
          for (uint g = 0; g < G; g++) mbuf[(tid * G + g) & 4095] = m[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll_count(JU)
        for (uint j = 0; j < J; j++) {
          if (((j << SH) >> 12) == p) {
            float prev0 = SHARED_PREV ? mbuf[((j << SH) | ((tid * G) >> KS)) & 4095] : 0.0f;
            const uint cj = cbase + (j << (L - KS)) * CA;
            const uint cj2 = (V == 2) ? cb2 + (j << (L - KS)) * (CA * CA) : 0u;
            #pragma clang loop unroll(full)
            for (uint g = 0; g < G; g++) {
              float prev = SHARED_PREV ? prev0 : mbuf[((j << SH) | ((tid * G + g) >> KS)) & 4095];
              uint c = cj + g * CA;
              c = (c & 0x8FFF8FFFu) ^ 0x3B603B60u;
              half2 h = as_type<half2>(c);
              float d = xv - (float(h.x) + float(h.y));
              float cst = fma(d, d, prev);
              if (V == 2) {
                uint c2 = cj2 + g * (CA * CA);
                c2 = (c2 & 0x8FFF8FFFu) ^ 0x3B603B60u;
                half2 h2 = as_type<half2>(c2);
                float d2 = xv2 - (float(h2.x) + float(h2.y));
                cst = fma(d2, d2, cst);
              }
              bool lt = cst < best[g];
              best[g] = lt ? cst : best[g];
              if (USE_BJ) bj[g] = lt ? j : bj[g];
              else packed = lt ? ((packed & ~((J - 1) << (g * KS))) | (j << (g * KS))) : packed;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (USE_BJ) {
        #pragma clang loop unroll(full)
        for (uint g = 0; g < G; g++) packed |= bj[g] << (g * KS);
      }
      for (uint g = 0; g < G; g++) m[g] = best[g];
      bpt[t * NT + tid] = packed;
    }
    // final state s_{steps-1}
    if (pass == 0) {
      float bv = m[0];
      uint bl = tid * G;
      for (uint g = 1; g < G; g++) if (m[g] < bv) { bv = m[g]; bl = tid * G + g; }
      float mv = simd_min(bv);
      uint cand = (bv == mv) ? bl : 0xFFFFFFFFu;
      uint ml = simd_min(cand);
      uint sg = tid / 32, ln = tid % 32;
      if (ln == 0) { red_v[sg] = mv; red_s[sg] = ml; }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0) {
        float b = red_v[0]; uint l = red_s[0];
        for (uint i = 1; i < 32; i++) if (red_v[i] < b) { b = red_v[i]; l = red_s[i]; }
        uint w = bpt[(steps - 1) * NT + l / G];
        uint j = (w >> ((l % G) * KS)) & (J - 1);
        sh_state = (j << (L - KS)) | l;
      }
    } else {
      if (tid == 0) sh_state = E;
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    // traceback (single thread): s_{t-1} = (bp_{t-1}[s_t >> KS] << (L-KS)) | (s_t >> KS)
    if (tid == 0) {
      uint s = sh_state;
      uint efound = 0;
      float err = 0.0f;
      for (int t = int(steps) - 1; t >= 0; t--) {
        if (pass == 0) {
          if (uint(t) == W1S / 2 - 1) efound = s;
        } else {
          sym_buf[t] = s & (J - 1);
          float v = lb_code(s);
          vals[(ulong)tile * T + t * V] = v;
          float d = xbuf[t * V] - v;
          err += d * d;
          if (V == 2) {
            float v2 = lb_code2(s);
            vals[(ulong)tile * T + t * V + 1] = v2;
            float d2 = xbuf[t * V + 1] - v2;
            err += d2 * d2;
          }
        }
        if (t > 0) {
          uint lowp = s >> KS;
          uint w = bpt[uint(t - 1) * NT + lowp / G];
          uint j = (w >> ((lowp % G) * KS)) & (J - 1);
          s = (j << (L - KS)) | lowp;
        }
      }
      if (pass == 0) sh_state = efound; else errs[tile] = err;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    E = sh_state;
  }
  // pack symbols: word w holds bits [32w, 32w+32) of the tile bitstream (KS bits per step)
  if (tid < NW) {
    uint word = 0;
    for (uint b = 0; b < 32; b++) {
      uint gb = tid * 32 + b;
      word |= ((sym_buf[gb / KS] >> (gb % KS)) & 1u) << b;
    }
    words[(ulong)tile * NW + tid] = word;
  }
"""


_VITERBI_SRC_V1 = r"""
  // Bitshift trellis, KS = K*V bits shifted per step, V values decoded per state.
  // m-formulation: m_t[low] = min over the top KS bits j of cost_t[(j << (L-KS)) | low]
  //   m_t[low] = min_j ( m_{t-1}[(j << (L-2KS)) | (low >> KS)] + d((j << (L-KS)) | low, x_t) )
  // Each of the 1024 threads owns G consecutive lows; m values are exchanged through threadgroup
  // memory in NPH phases of 4096 entries. bp_t[low] = argmin j (packed KS bits per low).
  constexpr uint KS = K * V;
  constexpr uint TS = T / V;
  constexpr uint J = 1u << KS;
  constexpr uint NL = 1u << (L - KS);
  constexpr uint NT = 1024;
  constexpr uint G = NL / NT;
  constexpr uint NPH = (NL + 4095) / 4096;
  constexpr uint SH = L - 2 * KS;
  constexpr uint NW = (T * K) / 32;
  constexpr uint W1S = W1 / V;
  const float INF = 1e30f;

  uint tid = thread_position_in_threadgroup.x;
  uint tile = threadgroup_position_in_grid.x;
  threadgroup float mbuf[4096];
  threadgroup float xbuf[T];
  threadgroup float red_v[32];
  threadgroup uint red_s[32];
  threadgroup uint sh_state;
  threadgroup uint sym_buf[TS];

  device const float* xs = x + (ulong)tile * T;
  device uint* bpt = bp + (ulong)tile * TS * NT;
  if (tid < T) xbuf[tid] = xs[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m[G];
  uint E = 0;
  for (uint pass = 0; pass < 2; pass++) {
    uint steps = (pass == 0) ? W1S : TS;
    for (uint g = 0; g < G; g++) {
      uint low = tid * G + g;
      m[g] = (pass == 0) ? 0.0f : ((low == (E & (NL - 1))) ? 0.0f : INF);
    }
    for (uint t = 0; t < steps; t++) {
      uint pos = (pass == 0) ? ((t + TS - W1S / 2) % TS) : t;
      float xv = xbuf[pos * V];
      float xv2 = (V == 2) ? xbuf[pos * V + 1] : 0.0f;
      float best[G];
      uint packed = 0;
      for (uint g = 0; g < G; g++) best[g] = INF * 4.0f;
      for (uint p = 0; p < NPH; p++) {
        if (((tid * G) >> 12) == p) {
          for (uint g = 0; g < G; g++) mbuf[(tid * G + g) & 4095] = m[g];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for (uint j = 0; j < J; j++) {
          if (((j << SH) >> 12) == p) {
            for (uint g = 0; g < G; g++) {
              uint low = tid * G + g;
              uint st = (j << (L - KS)) | low;
              float prev = mbuf[((j << SH) | (low >> KS)) & 4095];
              float d = xv - lb_code(st);
              float c = fma(d, d, prev);
              if (V == 2) { float d2 = xv2 - lb_code2(st); c = fma(d2, d2, c); }
              bool lt = c < best[g];
              best[g] = lt ? c : best[g];
              packed = lt ? ((packed & ~((J - 1) << (g * KS))) | (j << (g * KS))) : packed;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (uint g = 0; g < G; g++) m[g] = best[g];
      bpt[t * NT + tid] = packed;
    }
    // final state s_{steps-1}
    if (pass == 0) {
      float bv = m[0];
      uint bl = tid * G;
      for (uint g = 1; g < G; g++) if (m[g] < bv) { bv = m[g]; bl = tid * G + g; }
      float mv = simd_min(bv);
      uint cand = (bv == mv) ? bl : 0xFFFFFFFFu;
      uint ml = simd_min(cand);
      uint sg = tid / 32, ln = tid % 32;
      if (ln == 0) { red_v[sg] = mv; red_s[sg] = ml; }
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
      if (tid == 0) {
        float b = red_v[0]; uint l = red_s[0];
        for (uint i = 1; i < 32; i++) if (red_v[i] < b) { b = red_v[i]; l = red_s[i]; }
        uint w = bpt[(steps - 1) * NT + l / G];
        uint j = (w >> ((l % G) * KS)) & (J - 1);
        sh_state = (j << (L - KS)) | l;
      }
    } else {
      if (tid == 0) sh_state = E;
      threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
    // traceback (single thread): s_{t-1} = (bp_{t-1}[s_t >> KS] << (L-KS)) | (s_t >> KS)
    if (tid == 0) {
      uint s = sh_state;
      uint efound = 0;
      float err = 0.0f;
      for (int t = int(steps) - 1; t >= 0; t--) {
        if (pass == 0) {
          if (uint(t) == W1S / 2 - 1) efound = s;
        } else {
          sym_buf[t] = s & (J - 1);
          float v = lb_code(s);
          vals[(ulong)tile * T + t * V] = v;
          float d = xbuf[t * V] - v;
          err += d * d;
          if (V == 2) {
            float v2 = lb_code2(s);
            vals[(ulong)tile * T + t * V + 1] = v2;
            float d2 = xbuf[t * V + 1] - v2;
            err += d2 * d2;
          }
        }
        if (t > 0) {
          uint lowp = s >> KS;
          uint w = bpt[uint(t - 1) * NT + lowp / G];
          uint j = (w >> ((lowp % G) * KS)) & (J - 1);
          s = (j << (L - KS)) | lowp;
        }
      }
      if (pass == 0) sh_state = efound; else errs[tile] = err;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    E = sh_state;
  }
  // pack symbols: word w holds bits [32w, 32w+32) of the tile bitstream (KS bits per step)
  if (tid < NW) {
    uint word = 0;
    for (uint b = 0; b < 32; b++) {
      uint gb = tid * 32 + b;
      word |= ((sym_buf[gb / KS] >> (gb % KS)) & 1u) << b;
    }
    words[(ulong)tile * NW + tid] = word;
  }
"""


@lru_cache(maxsize=None)
def _viterbi_kernel(version: int = 2):
    return mx.fast.metal_kernel(
        name=f"lbnl_viterbi{version}",
        input_names=["x"],
        output_names=["words", "vals", "errs", "bp"],
        source=_VITERBI_SRC if version == 2 else _VITERBI_SRC_V1,
        header=CODE_FN,
    )


def viterbi_tiles(x: np.ndarray, k: int, L: int = 16, window: int = 64, max_tiles: int = 2048, version: int = 2):
    """Encode tile sequences x [ntiles, 128] (raw code units). Returns numpy (words, vals, errs)."""
    from .trellis import vdim

    x = np.ascontiguousarray(x, dtype=np.float32)
    ntiles, T = x.shape
    assert T == TILE_T
    V = vdim(k)
    assert L - k * V >= 10, "Metal Viterbi needs L - k*V >= 10"
    W1 = min(window, T)
    kern = _viterbi_kernel(version)
    outs_w, outs_v, outs_e = [], [], []
    for s in range(0, ntiles, max_tiles):
        xb = mx.array(x[s : s + max_tiles])
        nb = xb.shape[0]
        w, v, e, _ = kern(
            inputs=[xb],
            template=[("K", k), ("V", V), ("L", L), ("T", T), ("W1", W1)],
            grid=(nb * 1024, 1, 1),
            threadgroup=(1024, 1, 1),
            output_shapes=[(nb, T * k // 32), (nb, T), (nb,), (nb, T // V, 1024)],
            output_dtypes=[mx.uint32, mx.float32, mx.float32, mx.uint32],
        )
        mx.eval(w, v, e)
        outs_w.append(np.array(w))
        outs_v.append(np.array(v))
        outs_e.append(np.array(e))
    return np.concatenate(outs_w), np.concatenate(outs_v), np.concatenate(outs_e)


# ============================================================================ runtime kernels

_RT_HEADER = CODE_FN + r"""
constexpr uint lbV(uint K) { return (K <= 2) ? 2u : 1u; }   // values per trellis step
constexpr uint lbKS(uint K) { return K * lbV(K); }            // bits shifted per step
constexpr uint lbTSC(uint K) { return 32u / lbV(K); }         // steps per 32-weight chunk

// symbol (KS bits) of step t from a chunk's K words (LSB-first bitstream)
template <uint K>
inline uint lb_sym(thread const uint* w, uint t) {
  constexpr uint KS = lbKS(K);
  uint pos = t * KS;
  uint wi = pos >> 5, off = pos & 31;
  uint v = w[wi] >> off;
  if (off + KS > 32) v |= w[wi + 1] << (32 - off);
  return v & ((1u << KS) - 1u);
}

template <uint K, uint L>
inline uint lb_init_state(thread const uint* w) {
  constexpr uint KS = lbKS(K), TSC = lbTSC(K);
  constexpr uint IW = (L + KS - 1) / KS;
  constexpr uint MASK = (1u << L) - 1u;
  uint st = 0;
  for (uint t = TSC - IW; t < TSC; t++) st = ((st << KS) | lb_sym<K>(w, t)) & MASK;
  return st;
}

template <uint K, uint L>
inline float lb_row_chunk_dot(thread uint& st, thread const uint* w, thread const float* xv) {
  constexpr uint KS = lbKS(K), TSC = lbTSC(K), V = lbV(K);
  constexpr uint MASK = (1u << L) - 1u;
  float acc = 0.0f;
  for (uint t = 0; t < TSC; t++) {
    st = ((st << KS) | lb_sym<K>(w, t)) & MASK;
    if (V == 1) {
      acc = fma(lb_code(st), xv[t], acc);
    } else {
      acc = fma(lb_code(st), xv[2 * t], acc);
      acc = fma(lb_code2(st), xv[2 * t + 1], acc);
    }
  }
  return acc;
}

template <uint K, uint L>
inline void lb_row_chunk_decode(thread uint& st, thread const uint* w, thread float* out) {
  constexpr uint KS = lbKS(K), TSC = lbTSC(K), V = lbV(K);
  constexpr uint MASK = (1u << L) - 1u;
  for (uint t = 0; t < TSC; t++) {
    st = ((st << KS) | lb_sym<K>(w, t)) & MASK;
    if (V == 1) {
      out[t] = lb_code(st);
    } else {
      out[2 * t] = lb_code(st);
      out[2 * t + 1] = lb_code2(st);
    }
  }
}

// Multi-token matvec helpers (speculative decoding's check pass): each weight is decoded once and applied to TT
// inputs. Inputs are fp16 in memory and read 8 weights at a time, so registers stay small (holding a 32-weight
// chunk per token spilled for TT >= 2 in fp32; see HANDOFF, Session 4 speed probe).
template <uint K, uint L, uint N, uint TT>
inline void lb_mt_chunk(thread uint& st, thread const uint* w, device const half* xc, thread float* a) {
  constexpr uint KS = lbKS(K), V = lbV(K);
  constexpr uint MASK = (1u << L) - 1u;
  constexpr uint SB = 8, SPB = SB / V;
  #pragma clang loop unroll(full)
  for (uint b = 0; b < 32 / SB; b++) {
    float xv[TT * SB];
    #pragma clang loop unroll(full)
    for (uint q = 0; q < TT; q++) {
      device const half4* x4 = (device const half4*)(xc + (ulong)q * N + b * SB);
      float4 v0 = float4(x4[0]), v1 = float4(x4[1]);
      xv[q * SB + 0] = v0.x; xv[q * SB + 1] = v0.y; xv[q * SB + 2] = v0.z; xv[q * SB + 3] = v0.w;
      xv[q * SB + 4] = v1.x; xv[q * SB + 5] = v1.y; xv[q * SB + 6] = v1.z; xv[q * SB + 7] = v1.w;
    }
    #pragma clang loop unroll(full)
    for (uint s = 0; s < SPB; s++) {
      st = ((st << KS) | lb_sym<K>(w, b * SPB + s)) & MASK;
      if (V == 1) {
        float c = lb_code(st);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < TT; q++) a[q] = fma(c, xv[q * SB + s], a[q]);
      } else {
        float c1 = lb_code(st), c2 = lb_code2(st);
        #pragma clang loop unroll(full)
        for (uint q = 0; q < TT; q++) {
          a[q] = fma(c1, xv[q * SB + 2 * s], a[q]);
          a[q] = fma(c2, xv[q * SB + 2 * s + 1], a[q]);
        }
      }
    }
  }
}

// one 4-row group per simdgroup, lanes stride over the row chunks (efficient when N is a multiple of 1024)
template <uint K, uint L, uint N, uint TT>
inline void lb_mt_rows(device const uint* codes, uint row0, uint lane, device const half* x, thread float* acc) {
  constexpr uint NCH = N / 32;
  for (uint c = lane; c < NCH; c += 32) {
    uint w3[K + 1];
    device const uint* p3 = codes + ((ulong)(row0 + 3) * NCH + c) * K;
    for (uint k = 0; k < K; k++) w3[k] = p3[k];
    w3[K] = 0;
    uint st = lb_init_state<K, L>(w3);
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; r++) {
      uint w[K + 1];
      device const uint* pr = codes + ((ulong)(row0 + r) * NCH + c) * K;
      for (uint k = 0; k < K; k++) w[k] = pr[k];
      w[K] = 0;
      float a[TT];
      #pragma clang loop unroll(full)
      for (uint q = 0; q < TT; q++) a[q] = 0.0f;
      lb_mt_chunk<K, L, N, TT>(st, w, x + c * 32, a);
      #pragma clang loop unroll(full)
      for (uint q = 0; q < TT; q++) acc[r * TT + q] += a[q];
    }
  }
}

// RG groups of 4 rows x all chunks of one expert. A work item is one (row group, 32-weight chunk) pair and the
// 32 lanes stride over the RG * NCH items, so lanes stay busy when NCH is not a multiple of 32 (RG is chosen as
// 32 / gcd(NCH, 32); e.g. down_proj of Qwen3-30B-A3B has NCH = 24 -> RG = 4). The trellis state is carried
// across the 4 rows of a group (tail-biting over the group).
template <uint K, uint L, uint N, uint RG, uint M>
inline void lb_trellis_rows(device const uint* codes, uint row0, uint lane, device const float* x, thread float* acc) {
  constexpr uint NCH = N / 32;
  for (uint wi = lane; wi < RG * NCH; wi += 32) {
    uint rg = wi / NCH, c = wi - rg * NCH;
    uint rb = row0 + 4 * rg;
    if (rb >= M) continue;
    float xv[32];
    device const float4* x4 = (device const float4*)(x + c * 32);
    for (uint q = 0; q < 8; q++) {
      float4 v = x4[q];
      xv[4 * q] = v.x; xv[4 * q + 1] = v.y; xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
    }
    uint w3[K + 1];
    device const uint* p3 = codes + ((ulong)(rb + 3) * NCH + c) * K;
    for (uint k = 0; k < K; k++) w3[k] = p3[k];
    w3[K] = 0;
    uint st = lb_init_state<K, L>(w3);
    float part[4];
    for (uint r = 0; r < 4; r++) {
      uint w[K + 1];
      device const uint* pr = codes + ((ulong)(rb + r) * NCH + c) * K;
      for (uint k = 0; k < K; k++) w[k] = pr[k];
      w[K] = 0;
      part[r] = lb_row_chunk_dot<K, L>(st, w, xv);
    }
    // static register indices (no dynamic indexing into acc)
    #pragma clang loop unroll(full)
    for (uint q = 0; q < RG; q++) {
      if (q == rg) { acc[4 * q] += part[0]; acc[4 * q + 1] += part[1]; acc[4 * q + 2] += part[2]; acc[4 * q + 3] += part[3]; }
    }
  }
}
"""

# y[i, row] = scale[slot,row] * (C_slot x)[row] + u1[slot,row] * (sign(U_slot) t_i)[row]
_TMV_SRC = r"""
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint tgx = threadgroup_position_in_grid.x;
  uint i = threadgroup_position_in_grid.y;
  constexpr uint NR = 4 * RG;                 // rows per simdgroup
  uint row0 = (tgx * 8 + sg) * NR;
  if (row0 >= M) return;
  int slot = slots[i];
  device const float* x = xin + (ulong)((XROWS == 1) ? 0 : i) * N;
  uint kb = kbits[slot];
  device const uint* cp = codes + code_off[slot];
  float acc[NR];
  for (uint r = 0; r < NR; r++) acc[r] = 0.0f;
  if (kb == 2) lb_trellis_rows<2, L, N, RG, M>(cp, row0, lane, x, acc);
  else if (kb == 3) lb_trellis_rows<3, L, N, RG, M>(cp, row0, lane, x, acc);
  else if (kb == 4) lb_trellis_rows<4, L, N, RG, M>(cp, row0, lane, x, acc);
  else lb_trellis_rows<5, L, N, RG, M>(cp, row0, lane, x, acc);
  float accb[NR];
  for (uint r = 0; r < NR; r++) accb[r] = 0.0f;
  if (R > 0) {
    constexpr uint RW = (R > 0) ? R / 32 : 1;
    for (uint wv = lane; wv < RW; wv += 32) {
      float tv[32];
      for (uint b = 0; b < 32; b++) tv[b] = tvec[(ulong)i * R + wv * 32 + b];
      for (uint r = 0; r < NR; r++) {
        if (row0 + r >= M) break;
        uint bits = sU[((ulong)slot * M + row0 + r) * RW + wv];
        float s = 0.0f;
        for (uint b = 0; b < 32; b++) s += ((bits >> b) & 1u) ? -tv[b] : tv[b];
        accb[r] += s;
      }
    }
  }
  for (uint r = 0; r < NR; r++) {
    float a = simd_sum(acc[r]);
    float b = simd_sum(accb[r]);
    if (lane == 0 && row0 + r < M) {
      uint row = row0 + r;
      float yv = float(scale[(ulong)slot * M + row]) * a;
      if (R > 0) yv += float(u1[(ulong)slot * M + row]) * b;
      y[(ulong)i * M + row] = yv;
    }
  }
"""

# y[i, q, row] = scale[slot_i, row] * (C_slot_i x_q)[row] for TT tokens q, each weight decoded once
_MVT_SRC = r"""
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint row0 = (threadgroup_position_in_grid.x * 8 + sg) * 4;
  uint i = threadgroup_position_in_grid.y;
  if (row0 >= M) return;
  int slot = slots[i];
  uint kb = kbits[slot];
  device const uint* cp = codes + code_off[slot];
  float acc[4 * TT];
  for (uint j = 0; j < 4 * TT; j++) acc[j] = 0.0f;
  if (kb == 2) lb_mt_rows<2, L, N, TT>(cp, row0, lane, xin, acc);
  else if (kb == 3) lb_mt_rows<3, L, N, TT>(cp, row0, lane, xin, acc);
  else if (kb == 4) lb_mt_rows<4, L, N, TT>(cp, row0, lane, xin, acc);
  else lb_mt_rows<5, L, N, TT>(cp, row0, lane, xin, acc);
  for (uint r = 0; r < 4; r++) {
    if (row0 + r >= M) break;
    float sc = float(scale[(ulong)slot * M + row0 + r]);
    for (uint q = 0; q < TT; q++) {
      float a = simd_sum(acc[r * TT + q]);
      if (lane == 0) y[((ulong)i * TT + q) * M + row0 + r] = sc * a;
    }
  }
"""

# t[i, j] = mid[slot, j] * sum_c sign(V_slot)[j, c] * v2[slot, c] * x[c]
_BMV1_SRC = r"""
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint tgx = threadgroup_position_in_grid.x;
  uint i = threadgroup_position_in_grid.y;
  uint j0 = (tgx * 8 + sg) * 4;
  if (j0 >= R) return;
  int slot = slots[i];
  device const float* x = xin + (ulong)((XROWS == 1) ? 0 : i) * N;
  constexpr uint NW = N / 32;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint w = lane; w < NW; w += 32) {
    float xv[32];
    for (uint b = 0; b < 32; b++) xv[b] = x[w * 32 + b] * float(v2[(ulong)slot * N + w * 32 + b]);
    for (uint r = 0; r < 4; r++) {
      uint bits = sV[((ulong)slot * R + j0 + r) * NW + w];
      float s = 0.0f;
      for (uint b = 0; b < 32; b++) s += ((bits >> b) & 1u) ? -xv[b] : xv[b];
      acc[r] += s;
    }
  }
  for (uint r = 0; r < 4; r++) {
    float a = simd_sum(acc[r]);
    if (lane == 0) t[(ulong)i * R + j0 + r] = a * float(mid[(ulong)slot * R + j0 + r]);
  }
"""

# dense dequantisation of selected slots: out[i, row, col] = scale[slot,row] * C[row, col]  (fp16)
_DEQ_SRC = r"""
  uint gid = thread_position_in_grid.x;      // (row block of 4, chunk)
  uint i = thread_position_in_grid.y;
  constexpr uint NCH = N / 32;
  uint rb = gid / NCH, c = gid % NCH;
  if (rb * 4 >= M) return;
  int slot = slots[i];
  uint kb = kbits[slot];
  device const uint* cp = codes + code_off[slot];
  uint row0 = rb * 4;
  float vals[32];
  #define LB_DEQ(KK) { \
    uint w3[KK + 1]; device const uint* p3 = cp + ((ulong)(row0 + 3) * NCH + c) * KK; \
    for (uint k = 0; k < KK; k++) w3[k] = p3[k]; w3[KK] = 0; \
    uint st = lb_init_state<KK, L>(w3); \
    for (uint r = 0; r < 4; r++) { \
      uint w[KK + 1]; device const uint* pr = cp + ((ulong)(row0 + r) * NCH + c) * KK; \
      for (uint k = 0; k < KK; k++) w[k] = pr[k]; w[KK] = 0; \
      lb_row_chunk_decode<KK, L>(st, w, vals); \
      float sc = float(scale[(ulong)slot * M + row0 + r]); \
      device half* o = out + ((ulong)i * M + row0 + r) * N + c * 32; \
      for (uint q = 0; q < 32; q++) o[q] = half(vals[q] * sc); \
    } }
  if (kb == 2) LB_DEQ(2) else if (kb == 3) LB_DEQ(3) else if (kb == 4) LB_DEQ(4) else LB_DEQ(5)
"""

# out = post * H^(T) (pre * x) / sqrt(n),  H = H_m0 kron H_{2^P}
_HAD_SRC = r"""
  uint row = threadgroup_position_in_grid.x;
  uint tid = thread_position_in_threadgroup.x;
  uint NT = threads_per_threadgroup.x;
  threadgroup float buf[N];
  constexpr uint Q = 1u << P;
  for (uint i = tid; i < N; i += NT) {
    float v = float(x[(ulong)row * N + i]);
    if (HAS_PRE) v *= float(pre[i]);
    buf[i] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint h = 1; h < Q; h <<= 1) {
    for (uint b = tid; b < N / 2; b += NT) {
      uint a = b / (Q / 2), bb = b % (Q / 2);
      uint i0 = a * Q + (bb / h) * (2 * h) + (bb % h);
      uint i1 = i0 + h;
      float u = buf[i0], v = buf[i1];
      buf[i0] = u + v;
      buf[i1] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float sc = rsqrt(float(N));
  for (uint i = tid; i < N; i += NT) {
    float v;
    if (M0 == 1) {
      v = buf[i];
    } else {
      uint a = i / Q, bq = i % Q;
      v = 0.0f;
      for (uint c = 0; c < M0; c++) {
        float hv = TRANS ? hm[c * M0 + a] : hm[a * M0 + c];
        v += hv * buf[c * Q + bq];
      }
    }
    v *= sc;
    if (HAS_POST) v *= float(post[i]);
    out[(ulong)row * N + i] = v;
  }
"""


@lru_cache(maxsize=None)
def _rt_kernel(name: str):
    if name == "tmv":
        return mx.fast.metal_kernel(
            name="lbnl_trellis_mv", input_names=["xin", "codes", "code_off", "kbits", "scale", "slots", "tvec", "sU", "u1"],
            output_names=["y"], source=_TMV_SRC, header=_RT_HEADER)
    if name == "mvt":
        return mx.fast.metal_kernel(
            name="lbnl_trellis_mv_tokens", input_names=["xin", "codes", "code_off", "kbits", "scale", "slots"],
            output_names=["y"], source=_MVT_SRC, header=_RT_HEADER)
    if name == "bmv1":
        return mx.fast.metal_kernel(
            name="lbnl_binary_mv1", input_names=["xin", "sV", "v2", "mid", "slots"], output_names=["t"],
            source=_BMV1_SRC, header=_RT_HEADER)
    if name == "deq":
        return mx.fast.metal_kernel(
            name="lbnl_trellis_dequant", input_names=["codes", "code_off", "kbits", "scale", "slots"],
            output_names=["out"], source=_DEQ_SRC, header=_RT_HEADER)
    if name == "had":
        return mx.fast.metal_kernel(
            name="lbnl_hadamard", input_names=["x", "pre", "post", "hm"], output_names=["out"], source=_HAD_SRC)
    if name == "moe_pre":
        return mx.fast.metal_kernel(
            name="lbnl_moe_pre", input_names=["hprev", "attn", "nw", "sig", "router", "slotmap", "eps", "hm"],
            output_names=["xr", "hout", "w", "gus", "slots"], source=_MOE_PRE_SRC, header=_MOE_HEADER)
    if name == "hc_moe_pre":
        return mx.fast.metal_kernel(
            name="lbnl_hc_moe_pre", input_names=["x", "sig", "router", "slotraw", "hm"],
            output_names=["xr", "w", "wraw", "gus", "slots", "ids"], source=_HC_MOE_PRE_SRC, header=_MOE_HEADER)
    if name == "hc_moe_pre_lg":
        return mx.fast.metal_kernel(
            name="lbnl_hc_moe_pre_lg", input_names=["x", "sig", "lgin", "slotraw", "hm"],
            output_names=["xr", "w", "wraw", "gus", "slots", "ids"], source=_HC_MOE_PRE_LG_SRC, header=_MOE_HEADER)
    if name == "router_lg":
        return mx.fast.metal_kernel(
            name="lbnl_router_lg", input_names=["x", "router"], output_names=["lg"], source=_ROUTER_LG_SRC)
    if name == "moe_mid":
        return mx.fast.metal_kernel(
            name="lbnl_moe_mid", input_names=["ygu", "taug", "tauu", "sigd", "hm"], output_names=["ar"],
            source=_MOE_MID_SRC, header=_MOE_HEADER)
    if name == "moe_post":
        return mx.fast.metal_kernel(
            name="lbnl_moe_post", input_names=["yd", "w", "tau", "hcur", "hm"], output_names=["hout", "h16"],
            source=_MOE_POST_SRC, header=_MOE_HEADER)
    raise KeyError(name)


def _rs(a: mx.array, shape) -> mx.array:
    """a.reshape(shape), or a itself when it already has that shape (a reshape is a graph node and costs CPU time on
    every decode step even when it moves nothing; Flash-Next decode had 1274 of them per token)."""
    shape = tuple(shape)
    return a if a.shape == shape else a.reshape(shape)


_DUMMY = {}


def _dummy(dtype=mx.float16):
    if dtype not in _DUMMY:
        _DUMMY[dtype] = mx.zeros((1,), dtype=dtype)
    return _DUMMY[dtype]


@lru_cache(maxsize=None)
def _hm(n: int):
    m0, p = had.factor(n)
    return m0, p, mx.array(had.small_hadamard(m0).astype(np.float32).reshape(-1))


HAD_TG_MAX = 8192   # longest row the single-threadgroup Hadamard kernel holds (fp32, 32 KB of threadgroup memory)


def hadamard(x: mx.array, pre: mx.array | None = None, post: mx.array | None = None, transpose: bool = False):
    """Rows of x [..., n]: out = post * H^(T) (pre * x) / sqrt(n) (float32 out)."""
    n = x.shape[-1]
    lead = x.shape[:-1]
    x2 = x if x.ndim == 2 else x.reshape(-1, n)
    R = x2.shape[0]
    m0, p, hm = _hm(n)
    if n > HAD_TG_MAX:
        # too long for one threadgroup buffer: use the Kronecker structure, H_n = H_m0 (x) H_Q (Q = 2^p, symmetric):
        # a length-Q transform on each of the m0 blocks of a row (hblk), then the small m0 x m0 matrix across the
        # blocks (hmix). Two dispatches (the matmul form took five on a decode step).
        return _rs(had_mix(had_blocks(x2, pre), post, transpose), (*lead, n))
    nt = min(1024, max(32, n // 2))
    out = _rt_kernel("had")(
        inputs=[x2, pre if pre is not None else _dummy(), post if post is not None else _dummy(), hm],
        template=[("N", n), ("M0", m0), ("P", p), ("TRANS", int(transpose)), ("HAS_PRE", int(pre is not None)),
                  ("HAS_POST", int(post is not None))],
        grid=(R * nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=[(R, n)], output_dtypes=[mx.float32],
    )[0]
    return _rs(out, (*lead, n))


def lbnl_matvec(x: mx.array, grp: dict, slots: mx.array, xrows: int, L: int = 16):
    """Batched (gathered) LittleBit-NL matvec in the rotated domain.

    x: [xrows, n] float32 rotated inputs (xrows = 1 shared, or one per selected slot).
    grp: dict with codes, code_off, kbits, scale [S, m], optional sU/sV/u1/mid/v2, and m, n, r.
    slots: int32 [k] slot ids.  Returns y [k, m] float32 (rotated output).
    """
    m, n, r = grp["m"], grp["n"], grp["r"]
    k = slots.shape[0]
    if r > 0:
        t = _rt_kernel("bmv1")(
            inputs=[x, grp["sV"], grp["v2"], grp["mid"], slots],
            template=[("N", n), ("R", r), ("XROWS", min(xrows, 2))],
            grid=(32 * 8 * max(1, (r + 31) // 32), k, 1), threadgroup=(256, 1, 1),
            output_shapes=[(k, r)], output_dtypes=[mx.float32],
        )[0]
        sU, u1 = grp["sU"], grp["u1"]
    else:
        t, sU, u1 = _dummy(mx.float32), _dummy(mx.uint32), _dummy()
    rg = _row_groups(n)
    rows_tg = 32 * rg  # 8 simdgroups x 4*rg rows
    y = _rt_kernel("tmv")(
        inputs=[x, grp["codes"], grp["code_off"], grp["kbits"], grp["scale"], slots, t, sU, u1],
        template=[("N", n), ("M", m), ("R", r), ("L", L), ("XROWS", min(xrows, 2)), ("RG", rg)],
        grid=(256 * ((m + rows_tg - 1) // rows_tg), k, 1), threadgroup=(256, 1, 1),
        output_shapes=[(k, m)], output_dtypes=[mx.float32],
    )[0]
    return y


MVT_MAX_TOKENS = 3   # 4 inputs spill registers (14.5 ms vs 11.7 for four 1-token passes on q27-16g layers 8-11)


def mvt_supported(grp: dict, T: int) -> bool:
    """Multi-token matvec applies: 2..MVT_MAX_TOKENS inputs, no LittleBit base, row count a multiple of 4."""
    return 2 <= T <= MVT_MAX_TOKENS and not grp["r"] and grp["m"] % 4 == 0 and grp["n"] % 32 == 0


def lbnl_matvec_tokens(x: mx.array, grp: dict, slots: mx.array, L: int = 16) -> mx.array:
    """T inputs x [T, n] (rotated) through each selected slot, every weight decoded once: -> y [k, T, m] float32.

    Inputs are rounded to fp16 (the check pass of speculative decoding; the prompt path also multiplies in fp16).
    On q27-16g layers 8-11: 2 tokens 4.3 ms, 3 tokens 5.7 ms vs 3.4 ms for one (6.2 / 9.0 ms as 1-token passes).
    """
    T, n = x.shape
    m = grp["m"]
    k = slots.shape[0]
    return _rt_kernel("mvt")(
        inputs=[x.astype(mx.float16), grp["codes"], grp["code_off"], grp["kbits"], grp["scale"], slots],
        template=[("N", n), ("M", m), ("L", L), ("TT", T)],
        grid=(256 * ((m + 31) // 32), k, 1), threadgroup=(256, 1, 1),
        output_shapes=[(k, T, m)], output_dtypes=[mx.float32],
    )[0]


def _row_groups(n: int) -> int:
    """Row groups of 4 per simdgroup so that (groups x 32-weight chunks) fills the 32 lanes evenly, at most 4: on
    Flash-Next's down_proj (n = 640, NCH = 20) RG = 8 held 32 accumulators per lane and ran 124.6 us per layer vs
    99.6 for RG = 4 (same output; RG = 4 leaves 1 of 6 lane slots idle). Other shapes are unchanged."""
    return min(4, 32 // math.gcd(n // 32, 32))


def lbnl_dequant(grp: dict, slots: mx.array, L: int = 16) -> mx.array:
    """Dense rotated residual weights scale*C for the given slots -> [k, m, n] fp16 (base not included)."""
    m, n = grp["m"], grp["n"]
    k = slots.shape[0]
    return _rt_kernel("deq")(
        inputs=[grp["codes"], grp["code_off"], grp["kbits"], grp["scale"], slots],
        template=[("N", n), ("M", m), ("L", L)],
        grid=((m // 4) * (n // 32), k, 1), threadgroup=(min(256, (m // 4) * (n // 32)), 1, 1),
        output_shapes=[(k, m, n)], output_dtypes=[mx.float16],
    )[0]


# ============================================================================ fused MoE decode (batch 1)
# One MoE layer of batch-1 decode in 5 dispatches instead of ~22:
#   moe_pre  : h += attn, RMSNorm, input rotation xr = H(sig * hn), router logits (fp16-rounded, as an fp16
#              matmul gives), top-k, softmax weights, slot ids for the gate+up and down groups
#   lbnl_matvec (gate+up), moe_mid (output rotations, SiLU(g) * u, down-input rotation), lbnl_matvec (down)
#   moe_post : weighted sum of the k expert outputs, output rotation, residual add (+ fp16 copy of h)

_MOE_HEADER = r"""
// in-place FWHT of every length-2^P block of buf (N values); all NTH threads of the threadgroup take part
template <uint N, uint P, uint NTH>
inline void lb_fwht(threadgroup float* buf, uint tid) {
  constexpr uint Q = 1u << P;
  for (uint hs = 1; hs < Q; hs <<= 1) {
    for (uint b = tid; b < N / 2; b += NTH) {
      uint a = b / (Q / 2), bb = b % (Q / 2);
      uint i0 = a * Q + (bb / hs) * (2 * hs) + (bb % hs);
      uint i1 = i0 + hs;
      float u = buf[i0], v = buf[i1];
      buf[i0] = u + v;
      buf[i1] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <uint N, uint P, uint NTH>
inline void lb_fwht2(threadgroup float* b0, threadgroup float* b1, uint tid) {
  constexpr uint Q = 1u << P;
  for (uint hs = 1; hs < Q; hs <<= 1) {
    for (uint b = tid; b < N / 2; b += NTH) {
      uint a = b / (Q / 2), bb = b % (Q / 2);
      uint i0 = a * Q + (bb / hs) * (2 * hs) + (bb % hs);
      uint i1 = i0 + hs;
      float u = b0[i0], v = b0[i1];
      b0[i0] = u + v;
      b0[i1] = u - v;
      u = b1[i0]; v = b1[i1];
      b1[i0] = u + v;
      b1[i1] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// element i of (H_M0 (x) H_2^P) applied to buf after lb_fwht (TRANS: H_M0^T), unscaled
// (HM: device or constant pointer -- MLX passes 1-element inputs in the constant address space)
template <uint N, uint M0, uint P, bool TRANS, typename HM>
inline float lb_had_out(threadgroup const float* buf, HM hm, uint i) {
  if (M0 == 1) return buf[i];
  constexpr uint Q = 1u << P;
  uint a = i / Q, bq = i % Q;
  float v = 0.0f;
  for (uint c = 0; c < M0; c++) v += (TRANS ? hm[c * M0 + a] : hm[a * M0 + c]) * buf[c * Q + bq];
  return v;
}
"""

_MOE_PRE_SRC = r"""
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  constexpr uint NSG = NTH / 32;
  threadgroup float buf[D];
  threadgroup half4 hb4[D / 4];
  threadgroup float lg[E];
  threadgroup float red[32];
  threadgroup float red_tot[1];
  threadgroup half* hb = (threadgroup half*)hb4;
  // residual add + sum of squares
  float ss = 0.0f;
  for (uint i = tid; i < D; i += NTH) {
    float v = hprev[i] + float(attn[i]);
    hout[i] = v;
    buf[i] = v;
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float t = simd_sum((lane < NSG) ? red[lane] : 0.0f);
    if (lane == 0) red_tot[0] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = rsqrt(red_tot[0] / float(D) + eps[0]);
  for (uint i = tid; i < D; i += NTH) {
    float xn = buf[i] * inv * nw[i];
    hb[i] = half(xn);
    buf[i] = xn * float(sig[i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<D, P, NTH>(buf, tid);
  float sc = rsqrt(float(D));
  for (uint i = tid; i < D; i += NTH) xr[i] = lb_had_out<D, M0, P, false>(buf, hm, i) * sc;
  // router logits (fp16 inputs, fp32 accumulation, fp16-rounded like an fp16 matmul)
  device const half4* r4 = (device const half4*)router;
  for (uint e = sg; e < E; e += NSG) {
    float acc = 0.0f;
    for (uint q = lane; q < D / 4; q += 32) acc += dot(float4(r4[(ulong)e * (D / 4) + q]), float4(hb4[q]));
    acc = simd_sum(acc);
    if (lane == 0) lg[e] = float(half(acc));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // top-k + softmax weights (one simdgroup; ties -> lowest expert id)
  if (sg == 0) {
    constexpr uint EPL = (E + 31) / 32;
    float v[EPL];
    float lmax = -1e30f;
    for (uint j = 0; j < EPL; j++) {
      uint e = lane + 32 * j;
      v[j] = (e < E) ? lg[e] : -1e30f;
      lmax = max(lmax, v[j]);
    }
    float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (uint j = 0; j < EPL; j++) if (lane + 32 * j < E) lsum += exp(v[j] - gmax);
    float tot = simd_sum(lsum);
    float wsel = 0.0f, selsum = 0.0f;
    uint isel = 0;
    for (uint r = 0; r < TOPK; r++) {
      float bv = -1e30f;
      uint bi = 0xFFFFFFFFu;
      for (uint j = 0; j < EPL; j++) if (v[j] > bv) { bv = v[j]; bi = lane + 32 * j; }
      float m = simd_max(bv);
      uint win = simd_min((bv == m) ? bi : 0xFFFFFFFFu);
      for (uint j = 0; j < EPL; j++) if (lane + 32 * j == win) v[j] = -1e30f;
      float ex = exp(m - gmax);
      selsum += ex;
      if (lane == r) { wsel = ex; isel = win; }
    }
    if (lane < TOPK) {
      w[lane] = NORM ? wsel / selsum : wsel / tot;
      int s = slotmap[isel];
      slots[lane] = s;
      gus[lane] = s;
      gus[TOPK + lane] = s + int(S);
    }
  }
"""

_HC_MOE_PRE_SRC = r"""
  // Flash-Next MoE decode front end: x is the hyper-connection mix (no residual add, no RMSNorm). Router logits from
  // fp16 weights with fp32 input and accumulation (as the compressor and the reference compute them); softmax top-k
  // over the E - 1 routed experts (renormalised if NORM) plus the shared expert (row E - 1, always picked, weight
  // sigmoid(logit)). SSD-tier picks (slotraw < 0) read RAM slot 0 at weight 0; wraw / ids keep their true weight and id.
  // TT tokens, one threadgroup each (grid y); gate+up slots are laid out [all TT x KO gate | all TT x KO up]
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint tok = threadgroup_position_in_grid.y;
  constexpr uint NSG = NTH / 32;
  constexpr uint ER = E - 1;
  constexpr uint KO = TOPK + 1;
  threadgroup float4 buf4[D / 4];
  threadgroup float lg[E];
  threadgroup float* buf = (threadgroup float*)buf4;
  for (uint i = tid; i < D; i += NTH) buf[i] = x[(ulong)tok * D + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const half4* r4 = (device const half4*)router;
  for (uint e = sg; e < E; e += NSG) {
    float acc = 0.0f;
    for (uint q = lane; q < D / 4; q += 32) acc += dot(float4(r4[(ulong)e * (D / 4) + q]), buf4[q]);
    acc = simd_sum(acc);
    if (lane == 0) lg[e] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < D; i += NTH) buf[i] = buf[i] * float(sig[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<D, P, NTH>(buf, tid);
  float sc = rsqrt(float(D));
  for (uint i = tid; i < D; i += NTH) xr[(ulong)tok * D + i] = lb_had_out<D, M0, P, false>(buf, hm, i) * sc;
  if (sg == 0) {
    constexpr uint EPL = (ER + 31) / 32;
    float v[EPL];
    float lmax = -1e30f;
    for (uint j = 0; j < EPL; j++) {
      uint e = lane + 32 * j;
      v[j] = (e < ER && (!RAMONLY || slotraw[e] >= 0)) ? lg[e] : -1e30f;    // RAMONLY: SSD-tier experts never picked
      lmax = max(lmax, v[j]);
    }
    float gmax = simd_max(lmax);
    float lsum = 0.0f;
    for (uint j = 0; j < EPL; j++) if (v[j] > -1e29f) lsum += exp(v[j] - gmax);
    float tot = simd_sum(lsum);
    float wsel = 0.0f, selsum = 0.0f;
    uint isel = ER;
    for (uint r = 0; r < TOPK; r++) {
      float bv = -1e30f;
      uint bi = 0xFFFFFFFFu;
      for (uint j = 0; j < EPL; j++) if (v[j] > bv) { bv = v[j]; bi = lane + 32 * j; }
      float m = simd_max(bv);
      uint win = simd_min((bv == m) ? bi : 0xFFFFFFFFu);
      for (uint j = 0; j < EPL; j++) if (lane + 32 * j == win) v[j] = -1e30f;
      float ex = exp(m - gmax);
      selsum += ex;
      if (lane == r) { wsel = ex; isel = win; }
    }
    if (lane < KO) {
      float wv;
      if (lane < TOPK) {
        wv = NORM ? wsel / selsum : wsel / tot;
      } else {
        wv = 1.0f / (1.0f + exp(-lg[ER]));
      }
      int sr = slotraw[isel];
      bool ram = sr >= 0;
      int sl = ram ? sr : 0;
      uint o = tok * KO + lane;
      wraw[o] = wv;
      w[o] = ram ? wv : 0.0f;
      ids[o] = int(isel);
      slots[o] = sl;
      gus[o] = sl;
      gus[TT * KO + o] = sl + int(S);
    }
  }
"""

# The router GEMV split out of hc_moe_pre: one simdgroup per (token, expert row), the same per-lane float4 order and
# simd_sum as the in-kernel loop, so the logits are bit-identical; spread over the whole GPU instead of one
# threadgroup (hc_moe_pre measured 120 us per layer on Flash-Next, most of it this 2.6 MB read on one core).
_ROUTER_LG_SRC = r"""
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint e = threadgroup_position_in_grid.x * (NTH / 32) + sg;
  uint tok = threadgroup_position_in_grid.y;
  if (e >= E) return;
  device const half4* r4 = (device const half4*)router + (ulong)e * (D / 4);
  device const float4* x4 = (device const float4*)x + (ulong)tok * (D / 4);
  float acc = 0.0f;
  for (uint q = lane; q < D / 4; q += 32) acc += dot(float4(r4[q]), x4[q]);
  acc = simd_sum(acc);
  if (lane == 0) lg[(ulong)tok * E + e] = acc;
"""

_HC_MOE_PRE_GEMV = r"""  device const half4* r4 = (device const half4*)router;
  for (uint e = sg; e < E; e += NSG) {
    float acc = 0.0f;
    for (uint q = lane; q < D / 4; q += 32) acc += dot(float4(r4[(ulong)e * (D / 4) + q]), buf4[q]);
    acc = simd_sum(acc);
    if (lane == 0) lg[e] = acc;
  }
"""
assert _HC_MOE_PRE_GEMV in _HC_MOE_PRE_SRC
_HC_MOE_PRE_LG_SRC = _HC_MOE_PRE_SRC.replace(
    _HC_MOE_PRE_GEMV, "  for (uint e = tid; e < E; e += NTH) lg[e] = lgin[(ulong)tok * E + e];\n")

_MOE_MID_SRC = r"""
  uint j = threadgroup_position_in_grid.x;
  uint tid = thread_position_in_threadgroup.x;
  threadgroup float bg[F];
  threadgroup float bu[F];
  for (uint i = tid; i < F; i += NTH) {
    bg[i] = ygu[(ulong)j * F + i];
    bu[i] = ygu[(ulong)(KK + j) * F + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht2<F, P, NTH>(bg, bu, tid);
  constexpr uint NPT = (F + NTH - 1) / NTH;
  float av[NPT];
  float sc = rsqrt(float(F));
  for (uint t = 0; t < NPT; t++) {
    uint i = tid + t * NTH;
    av[t] = 0.0f;
    if (i < F) {
      float g = lb_had_out<F, M0, P, true>(bg, hm, i) * sc * float(taug[i]);
      float u = lb_had_out<F, M0, P, true>(bu, hm, i) * sc * float(tauu[i]);
      av[t] = (g / (1.0f + exp(-g))) * u * float(sigd[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < NPT; t++) {
    uint i = tid + t * NTH;
    if (i < F) bg[i] = av[t];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<F, P, NTH>(bg, tid);
  for (uint i = tid; i < F; i += NTH) ar[(ulong)j * F + i] = lb_had_out<F, M0, P, false>(bg, hm, i) * sc;
"""

_MOE_POST_SRC = r"""
  uint tid = thread_position_in_threadgroup.x;
  threadgroup float buf[D];
  for (uint i = tid; i < D; i += NTH) {
    float s = 0.0f;
    for (uint j = 0; j < KE; j++) s += w[j] * yd[(ulong)j * D + i];
    buf[i] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<D, P, NTH>(buf, tid);
  float sc = rsqrt(float(D));
  for (uint i = tid; i < D; i += NTH) {
    float hn = hcur[i] + lb_had_out<D, M0, P, true>(buf, hm, i) * sc * float(tau[i]);
    hout[i] = hn;
    h16[i] = half(hn);
  }
"""


def moe_fusable(d: int, f: int, n_experts: int, top_k: int) -> bool:
    """Shapes the fused MoE decode kernels support (threadgroup memory, one-simdgroup top-k)."""
    try:
        had.factor(d), had.factor(f)
    except ValueError:
        return False
    return d % 4 == 0 and d * 6 + n_experts * 4 <= 28 * 1024 and f * 8 <= 28 * 1024 and top_k <= 32


def moe_pre(hprev, attn, nw, sig, router, slotmap, eps, S: int, top_k: int, norm: bool):
    """-> xr [1, d] (rotated normed input), h [d] (h + attn), w [k], gate+up slots [2k], down slots [k]."""
    d = hprev.size
    m0, p, hm = _hm(d)
    nt = 1024
    return _rt_kernel("moe_pre")(
        inputs=[hprev.reshape(d), attn.reshape(d), nw, sig, router, slotmap, eps, hm],
        template=[("D", d), ("E", router.shape[0]), ("TOPK", top_k), ("NORM", int(norm)), ("S", S), ("M0", m0),
                  ("P", p), ("NTH", nt)],
        grid=(nt, 1, 1), threadgroup=(nt, 1, 1),
        output_shapes=[(1, d), (d,), (top_k,), (2 * top_k,), (top_k,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32, mx.int32],
    )


def hc_moe_fusable(d: int, f: int, n_experts: int, top_k: int) -> bool:
    """Shapes hc_moe_pre (+ moe_mid / moe_post) support: d floats + E logits in threadgroup memory, k + 1 picks."""
    try:
        had.factor(d), had.factor(f)
    except ValueError:
        return False
    return d % 4 == 0 and d * 4 + n_experts * 4 <= 28 * 1024 and f * 8 <= 28 * 1024 and top_k + 1 <= 32


def hc_moe_pre(x, sig, router, slotraw, S: int, top_k: int, norm: bool, ram_only: bool = False):
    """Flash-Next MoE decode front end for TT = 1..3 tokens. x [TT, d] float32 MLP inputs (the hyper-connection mix),
    router fp16 [E, d] (last row: the shared expert's gate), slotraw int32 [E] (-1 = SSD tier) -> xr [TT, d] rotated
    inputs, and per pair p = (token p // (k+1), its p % (k+1)-th pick, the shared expert last): w [TT(k+1)] (0 for SSD
    picks), wraw [TT(k+1)] true weights, gate+up slots [2 TT(k+1)] (all gates, then all ups), down slots [TT(k+1)],
    expert ids [TT(k+1)]."""
    d = x.shape[-1]
    tt = x.size // d
    m0, p, hm = _hm(d)
    nt = 1024
    k1 = top_k + 1
    E = router.shape[0]
    x2 = _rs(x, (tt, d))
    outs = dict(output_shapes=[(tt, d), (tt * k1,), (tt * k1,), (2 * tt * k1,), (tt * k1,), (tt * k1,)],
                output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32, mx.int32, mx.int32])
    tmpl = [("D", d), ("E", E), ("TOPK", top_k), ("NORM", int(norm)), ("S", S), ("M0", m0), ("P", p), ("NTH", nt),
            ("RAMONLY", int(ram_only)), ("TT", tt)]
    if not HC_ROUTER_SPLIT:
        return _rt_kernel("hc_moe_pre")(inputs=[x2, sig, router, slotraw, hm], template=tmpl,
                                        grid=(nt, tt, 1), threadgroup=(nt, 1, 1), **outs)
    rt = 256
    lg = _rt_kernel("router_lg")(
        inputs=[x2, router], template=[("D", d), ("E", E), ("NTH", rt)],
        grid=(rt * ((E + rt // 32 - 1) // (rt // 32)), tt, 1), threadgroup=(rt, 1, 1),
        output_shapes=[(tt, E)], output_dtypes=[mx.float32])[0]
    return _rt_kernel("hc_moe_pre_lg")(inputs=[x2, sig, lg, slotraw, hm], template=tmpl,
                                       grid=(nt, tt, 1), threadgroup=(nt, 1, 1), **outs)


HC_ROUTER_SPLIT = True   # router logits in their own GPU-wide kernel (bit-identical); False: the one-kernel form


# ============================================================================ Flash-Next hyper-connections (decode)
# The read (group RMSNorm x norm -> fp16 -> low-rank down -> SiLU -> up -> sigmoid gate -> mean over the streams)
# and the write (x + y * 2 sigmoid(inject . hn16 / n)) in three kernels instead of ~7 MLX dispatches. Same rounding
# points as the MLX form (fp16 GEMV outputs, fp32 elsewhere); only summation order differs.
#   hc_read_a : one threadgroup per (stream group g, block of 8 down rows): g's RMS norm, hn16 (row block 0), and
#               the rows' partial dots over g's columns (spread over NG x R / 8 threadgroups: the whole GPU)
#   hc_read_b : a16 = fp16(SiLU(fp16(sum of the partials) / NG)), then one simdgroup per output column j: the NG
#               up rows j + g H, sigmoid, times hn, mean over g
#   hc_write  : one threadgroup per token: the NG inject dots, then x + y * inj
_HC_READ_A_SRC = r"""
  // grid x: NG groups x R / NSG row blocks; each threadgroup: its group's RMS norm, its rows' partial down dots
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint tgx = threadgroup_position_in_grid.x;
  uint tok = threadgroup_position_in_grid.y;
  constexpr uint D = NG * H;
  constexpr uint NSG = NTH / 32;
  constexpr uint NRB = R / NSG;
  uint g = tgx / NRB, rb = tgx - g * NRB;
  threadgroup HBT hb[H];
  threadgroup float red[NSG];
  threadgroup float rs;
  device const float* xt = x + (ulong)tok * D + g * H;
  float s = 0.0f;
  for (uint k = 0; k < H / NTH; k++) { float v = xt[k * NTH + tid]; s += v * v; }
  s = simd_sum(s);
  if (lane == 0) red[sg] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float t = 0.0f;
    for (uint j = 0; j < NSG; j++) t += red[j];
    rs = rsqrt(t / float(H) + epsv[0]);
    if (rb == 0) rinv[tok * NG + g] = rs;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float r = rs;
  for (uint k = 0; k < H / NTH; k++) {
    uint i = k * NTH + tid;
    float hf = xt[i] * r * norm[g * H + i];
    hb[i] = HBT(hf);
    if (rb == 0) hn16[(ulong)tok * D + g * H + i] = HNT(hf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint row = rb * NSG + sg;
  device const half4* d4 = (device const half4*)(down + (ulong)row * D + g * H);
  threadgroup const vec<HBT, 4>* h4 = (threadgroup const vec<HBT, 4>*)hb;
  float acc = 0.0f;
  for (uint q = lane; q < H / 4; q += 32) acc += dot(float4(d4[q]), float4(h4[q]));
  acc = simd_sum(acc);
  if (lane == 0) part[((ulong)tok * NG + g) * R + row] = acc;
"""

_HC_READ_B_SRC = r"""
  // a16 = fp16(SiLU(fp16(sum_g part) / NG)) into threadgroup memory, then one simdgroup per output column j
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint j = threadgroup_position_in_grid.x * (NTH / 32) + sg;
  uint tok = threadgroup_position_in_grid.y;
  constexpr uint D = NG * H;
  threadgroup vec<HBT, 4> ab4[R / 4];
  threadgroup HBT* ab = (threadgroup HBT*)ab4;
  for (uint q = tid; q < R; q += NTH) {
    float t = 0.0f;
    for (uint gg = 0; gg < NG; gg++) t += part[((ulong)tok * NG + gg) * R + q];
    float mv = (F32 ? t : float(half(t))) / float(NG);
    ab[q] = HBT(mv / (1.0f + exp(-mv)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j >= H) return;
  float tot = 0.0f;
  for (uint g = 0; g < NG; g++) {
    device const half4* u4 = (device const half4*)(up + (ulong)(g * H + j) * R);
    float s = 0.0f;
    for (uint q = lane; q < R / 4; q += 32) s += dot(float4(u4[q]), float4(ab4[q]));
    s = simd_sum(s);
    uint i = g * H + j;
    float hn = x[(ulong)tok * D + i] * rinv[tok * NG + g] * norm[i];
    tot += hn / (1.0f + exp(-(F32 ? s : float(half(s)))));
  }
  if (lane == 0) out[(ulong)tok * H + j] = tot / float(NG);
"""

_HC_WRITE_SRC = r"""
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint tok = threadgroup_position_in_grid.y;
  constexpr uint D = NG * H;
  constexpr uint NSG = NTH / 32;
  constexpr uint SPG = NSG / NG;              // simdgroups per inject row
  threadgroup float red[NSG];
  threadgroup float inj[NG];
  {
    uint g = sg / SPG, part = sg - g * SPG;
    device const half4* w4 = (device const half4*)(inject + (ulong)g * D);
    device const vec<HNT, 4>* h4 = (device const vec<HNT, 4>*)(hn16 + (ulong)tok * D);
    float s = 0.0f;
    for (uint q = part * 32 + lane; q < D / 4; q += SPG * 32) s += dot(float4(w4[q]), float4(h4[q]));
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < NG) {
    float s = 0.0f;
    for (uint p = 0; p < SPG; p++) s += red[tid * SPG + p];
    inj[tid] = 2.0f / (1.0f + exp(-(F32 ? s : float(half(s))) / float(NG)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < D; i += NTH) {
    uint g = i / H, jj = i - g * H;
    xo[(ulong)tok * D + i] = x[(ulong)tok * D + i] + float(y[(ulong)tok * H + jj]) * inj[g];
  }
"""


# hc_write with the block's output rotation folded in: y = post * H^T(sum_j wv_j yr_j) / sqrt(H) over KE rotated
# rows per token (the mixer: KE = 1, w = 1, as kernels.hadamard(.., post, transpose=True); the MoE: KE = k + 1 expert
# outputs and their weights, as moe_post), then x + y * inj. One dispatch instead of two per block half.
_HC_WRITE_ROT_SRC = r"""
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  uint tok = threadgroup_position_in_grid.y;
  constexpr uint D = NG * H;
  constexpr uint NSG = NTH / 32;
  constexpr uint SPG = NSG / NG;
  threadgroup float red[NSG];
  threadgroup float inj[NG];
  threadgroup float buf[H];
  threadgroup float yv[H];
  {
    uint g = sg / SPG, part = sg - g * SPG;
    device const half4* w4 = (device const half4*)(inject + (ulong)g * D);
    device const vec<HNT, 4>* h4 = (device const vec<HNT, 4>*)(hn16 + (ulong)tok * D);
    float s = 0.0f;
    for (uint q = part * 32 + lane; q < D / 4; q += SPG * 32) s += dot(float4(w4[q]), float4(h4[q]));
    s = simd_sum(s);
    if (lane == 0) red[sg] = s;
  }
  for (uint i = tid; i < H; i += NTH) {
    float s = 0.0f;
    for (uint j = 0; j < KE; j++) s += wv[tok * KE + j] * yr[((ulong)tok * KE + j) * H + i];
    buf[i] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < NG) {
    float s = 0.0f;
    for (uint p = 0; p < SPG; p++) s += red[tid * SPG + p];
    inj[tid] = 2.0f / (1.0f + exp(-(F32 ? s : float(half(s))) / float(NG)));
  }
  lb_fwht<H, P, NTH>(buf, tid);
  float sc = rsqrt(float(H));
  for (uint jj = tid; jj < H; jj += NTH) yv[jj] = lb_had_out<H, M0, P, true>(buf, hm, jj) * sc * float(post[jj]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < D; i += NTH) {
    uint g = i / H, jj = i - g * H;
    xo[(ulong)tok * D + i] = x[(ulong)tok * D + i] + yv[jj] * inj[g];
  }
"""


_HC_A_DOT16 = """  device const half4* d4 = (device const half4*)(down + (ulong)row * D + g * H);
  threadgroup const vec<HBT, 4>* h4 = (threadgroup const vec<HBT, 4>*)hb;
  float acc = 0.0f;
  for (uint q = lane; q < H / 4; q += 32) acc += dot(float4(d4[q]), float4(h4[q]));
"""
_HC_A_DOT8 = """  ulong w0 = ((ulong)row * D + g * H) / 4;
  device const uint* dw = dq + w0;
  device const half* dsc = ds + w0 / 16;
  device const half* dbi = db + w0 / 16;
  threadgroup const vec<HBT, 4>* h4 = (threadgroup const vec<HBT, 4>*)hb;
  float acc = 0.0f;
  for (uint q = lane; q < H / 4; q += 32) {
    uint wv = dw[q];
    float4 w = float4(float(wv & 0xFFu), float((wv >> 8) & 0xFFu), float((wv >> 16) & 0xFFu), float(wv >> 24))
               * float(dsc[q / 16]) + float(dbi[q / 16]);
    acc += dot(w, float4(h4[q]));
  }
"""
_HC_B_DOT16 = """    device const half4* u4 = (device const half4*)(up + (ulong)(g * H + j) * R);
    float s = 0.0f;
    for (uint q = lane; q < R / 4; q += 32) s += dot(float4(u4[q]), float4(ab4[q]));
"""
_HC_B_DOT8 = """    ulong w0 = (ulong)(g * H + j) * (R / 4);
    device const uint* uw = uq + w0;
    device const half* usc = us + w0 / 16;
    device const half* ubi = ub + w0 / 16;
    float s = 0.0f;
    for (uint q = lane; q < R / 4; q += 32) {
      uint wv = uw[q];
      float4 w = float4(float(wv & 0xFFu), float((wv >> 8) & 0xFFu), float((wv >> 16) & 0xFFu), float(wv >> 24))
                 * float(usc[q / 16]) + float(ubi[q / 16]);
      s += dot(w, float4(ab4[q]));
    }
"""
assert _HC_A_DOT16 in _HC_READ_A_SRC and _HC_B_DOT16 in _HC_READ_B_SRC
_HC_READ_A8_SRC = _HC_READ_A_SRC.replace(_HC_A_DOT16, _HC_A_DOT8)
_HC_READ_B8_SRC = _HC_READ_B_SRC.replace(_HC_B_DOT16, _HC_B_DOT8)


@lru_cache(maxsize=None)
def _hc_kernel(name: str):
    spec = {"a": (["x", "norm", "down", "epsv"], ["hn16", "part", "rinv"], _HC_READ_A_SRC),
            "b": (["x", "norm", "rinv", "up", "part"], ["out"], _HC_READ_B_SRC),
            "a8": (["x", "norm", "dq", "ds", "db", "epsv"], ["hn16", "part", "rinv"], _HC_READ_A8_SRC),
            "b8": (["x", "norm", "rinv", "uq", "us", "ub", "part"], ["out"], _HC_READ_B8_SRC),
            "w": (["x", "hn16", "y", "inject"], ["xo"], _HC_WRITE_SRC),
            "wr": (["x", "hn16", "yr", "wv", "post", "hm", "inject"], ["xo"], _HC_WRITE_ROT_SRC)}[name]
    return mx.fast.metal_kernel(name=f"lbnl_hc_{name}", input_names=spec[0], output_names=spec[1], source=spec[2],
                                header=_MOE_HEADER if name == "wr" else "")


def hc_write_rot(x: mx.array, hn16: mx.array, yr: mx.array, wv: mx.array, post: mx.array, inject: mx.array, n: int):
    """hc_write of y = post * H^T(sum_j wv_j yr_j) / sqrt(h): yr [T KE, h] rotated block outputs, wv [T KE] float32
    weights (KE rows per token), x [.., n h] float32 streams of T tokens -> float32 [.., n h]."""
    D = x.shape[-1]
    h = D // n
    T = x.size // D
    ke = yr.shape[0] // T
    m0, p, hm = _hm(h)
    nt = 1024
    return _hc_kernel("wr")(
        inputs=[x, hn16, yr if yr.dtype == mx.float32 else yr.astype(mx.float32), wv, post, hm, inject],
        template=[("NG", n), ("H", h), ("NTH", nt), ("KE", ke), ("M0", m0), ("P", p),
                  ("F32", int(hn16.dtype == mx.float32)), ("HNT", hn16.dtype)],
        grid=(nt, T, 1), threadgroup=(nt, 1, 1), output_shapes=[x.shape], output_dtypes=[mx.float32])[0]


def hc_kernels_ok(n: int, h: int, r: int) -> bool:
    """Shapes the hyper-connection kernels support: n x h fp16 in threadgroup memory, h a multiple of 256, r of 4."""
    return h * 4 <= 28 * 1024 and h % 256 == 0 and r % 8 == 0 and r * 4 <= 4096 and 32 % n == 0


@lru_cache(maxsize=None)
def _eps_arr(eps: float) -> mx.array:
    return mx.array([eps], dtype=mx.float32)


HC_F32 = True   # hyper-connection kernels keep their intermediates in fp32 (the MLX form rounds four of them to fp16)


def _hc_types(f32: bool):
    return [("F32", int(f32)), ("HBT", mx.float32 if f32 else mx.float16), ("HNT", mx.float32 if f32 else mx.float16)]


def hc_read(x: mx.array, norm: mx.array, down, up, n: int, eps: float):
    """x [..., n h] float32 streams (T = x.size / (n h) tokens) -> (mixed input [..., h] float32, the normed streams
    [..., n h]: fp16, or fp32 with HC_F32, for hc_write / hc_write_rot). down / up: fp16 [r, n h] / [n h, r], or
    MLX 8-bit affine (q, scales, biases) tuples (group 64)."""
    D = x.shape[-1]
    h = D // n
    T = x.size // D
    q8 = isinstance(down, tuple)
    r = (down[0] if q8 else down).shape[0]
    x2 = _rs(x, (T, D))
    nt = 256
    tmpl = [("NG", n), ("H", h), ("R", r), ("NTH", nt)] + _hc_types(HC_F32)
    hn16, part, rinv = _hc_kernel("a8" if q8 else "a")(
        inputs=[x2, norm, *(down if q8 else (down,)), _eps_arr(eps)], template=tmpl, grid=(nt * n * (r // (nt // 32)), T, 1),
        threadgroup=(nt, 1, 1), output_shapes=[(T, D), (T, n, r), (T, n)],
        output_dtypes=[mx.float32 if HC_F32 else mx.float16, mx.float32, mx.float32])
    out = _hc_kernel("b8" if q8 else "b")(
        inputs=[x2, norm, rinv, *(up if q8 else (up,)), part], template=tmpl, grid=(nt * (h // (nt // 32)), T, 1), threadgroup=(nt, 1, 1),
        output_shapes=[(T, h)], output_dtypes=[mx.float32])[0]
    return _rs(out, (*x.shape[:-1], h)), _rs(hn16, x.shape)


def hc_write(x: mx.array, hn16: mx.array, y: mx.array, inject: mx.array, n: int):
    """x + y * 2 sigmoid(inject . hn16 / n), x [..., n h] float32, y [..., h] -> float32 [..., n h]."""
    D = x.shape[-1]
    h = D // n
    T = x.size // D
    nt = 1024
    return _hc_kernel("w")(
        inputs=[_rs(x, (T, D)), _rs(hn16, (T, D)), _rs(y, (T, h)), inject],
        template=[("NG", n), ("H", h), ("NTH", nt), ("F32", int(hn16.dtype == mx.float32)), ("HNT", hn16.dtype)],
        grid=(nt, T, 1), threadgroup=(nt, 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.float32])[0]


MID_TG_MAX = 3584   # longest f the fused moe_mid kernel holds (two fp32 rows in 28 KB of threadgroup memory)


_MID_NT: dict = {}


def _moe_mid_nt(f: int, m0: int, p: int, hm) -> int:
    """Largest threadgroup the compiled moe_mid pipeline accepts for this f. Register use (the per-thread av[]
    array + Hadamard temporaries) sets the pipeline's limit, and it varies by shape and GPU (f = 3072 on an
    M1 Max: 384, not 1024), so probe once per shape. Every loop in the kernel strides by NTH: any size works."""
    if f in _MID_NT:
        return _MID_NT[f]
    top = min(1024, max(32, f // 2))
    cands = [top] + [c for c in (768, 640, 512, 384, 256, 128, 64, 32) if c < top]
    y, t = mx.zeros((2, f), dtype=mx.float32), mx.ones((f,), dtype=mx.float32)
    for nt in cands:
        try:
            mx.eval(_rt_kernel("moe_mid")(
                inputs=[y, t, t, t, hm], template=[("F", f), ("M0", m0), ("P", p), ("NTH", nt), ("KK", 1)],
                grid=(nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=[(1, f)], output_dtypes=[mx.float32])[0])
            break
        except ValueError:
            continue
    _MID_NT[f] = nt
    return nt


def moe_mid(y_gu, tau_g, tau_u, sig_d, k: int):
    """y_gu [2k, f] rotated gate (rows < k) / up outputs -> rotated down inputs H(sig_d * SiLU(g) * u) [k, f]."""
    f = y_gu.shape[-1]
    if f > MID_TG_MAX:   # e.g. dense 27B MLPs (f = 17408): three dispatches over global memory
        return _moe_mid_big(y_gu, tau_g, tau_u, sig_d, k)
    m0, p, hm = _hm(f)
    nt = _moe_mid_nt(f, m0, p, hm)
    return _rt_kernel("moe_mid")(
        inputs=[y_gu, tau_g, tau_u, sig_d, hm],
        template=[("F", f), ("M0", m0), ("P", p), ("NTH", nt), ("KK", k)],
        grid=(k * nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=[(k, f)], output_dtypes=[mx.float32],
    )[0]


def moe_post(yd, w, tau_d, hcur):
    """yd [k, d] rotated expert outputs, w [k] -> (h + tau * H^T(sum_j w_j yd_j)) as float32 and fp16, [d]."""
    k, d = yd.shape
    m0, p, hm = _hm(d)
    nt = 1024
    return _rt_kernel("moe_post")(
        inputs=[yd, w, tau_d, hcur, hm],
        template=[("D", d), ("KE", k), ("M0", m0), ("P", p), ("NTH", nt)],
        grid=(nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=[(d,), (d,)],
        output_dtypes=[mx.float32, mx.float16],
    )


# ============================================================================ fused attention pre-processing (batch-1 decode)
# qkv [Hq + 2 Hkv heads of HD] fp16 -> q = rope(rms_norm(q) * q_norm), k = rope(rms_norm(k) * k_norm), v copied.
# Same arithmetic as mx.fast.rms_norm (normalise in fp32, cast, multiply by the fp16 weight in fp16) and
# mx.fast.rope (non-traditional, inv_freq = exp2(-i/(HD/2) * log2(base)), fast::cos/sin), one simdgroup per head.
_ATT_PRE_SRC = r"""
  uint hd = threadgroup_position_in_grid.x;
  uint lane = thread_position_in_threadgroup.x;
  constexpr uint NPL = HD / 32;
  constexpr uint HALF = HD / 2;
  device const half* src = qkv + (ulong)hd * HD;
  float xv[NPL];
  for (uint j = 0; j < NPL; j++) xv[j] = float(src[lane + 32 * j]);
  if (hd >= HQ + HKV) {
    for (uint j = 0; j < NPL; j++) vout[(ulong)(hd - HQ - HKV) * HD + lane + 32 * j] = half(xv[j]);
    return;
  }
  bool isq = hd < HQ;
  float ss = 0.0f;
  for (uint j = 0; j < NPL; j++) ss += xv[j] * xv[j];
  ss = simd_sum(ss);
  float inv = metal::precise::rsqrt(ss / float(HD) + eps[0]);
  half xn[NPL];
  for (uint j = 0; j < NPL; j++) {
    half wv = isq ? qn[lane + 32 * j] : kn[lane + 32 * j];
    xn[j] = wv * half(xv[j] * inv);
  }
  float pos = float(offset[0]);
  device half* out = isq ? (qout + (ulong)hd * HD) : (kout + (ulong)(hd - HQ) * HD);
  for (uint j = 0; j < NPL / 2; j++) {
    uint i = lane + 32 * j;
    float d = float(i) / float(HALF);
    float theta = pos * metal::exp2(-d * log2base[0]);
    float c = metal::fast::cos(theta), s = metal::fast::sin(theta);
    float x1 = float(xn[j]), x2 = float(xn[j + NPL / 2]);
    out[i] = half(x1 * c - x2 * s);
    out[i + HALF] = half(x1 * s + x2 * c);
  }
"""


@lru_cache(maxsize=None)
def _att_pre_kernel():
    return mx.fast.metal_kernel(
        name="lbnl_att_pre", input_names=["qkv", "qn", "kn", "eps", "offset", "log2base"],
        output_names=["qout", "kout", "vout"], source=_ATT_PRE_SRC)


def att_fusable(head_dim: int) -> bool:
    return head_dim % 64 == 0 and head_dim <= 512


def att_pre(qkv, q_norm, k_norm, eps, offset, log2base, n_heads: int, n_kv: int, head_dim: int):
    """qkv [..., (Hq + 2 Hkv) * HD] fp16 (one token) -> q [1, Hq, 1, HD], k, v [1, Hkv, 1, HD] fp16."""
    nh = n_heads + 2 * n_kv
    q, k, v = _att_pre_kernel()(
        inputs=[qkv.reshape(-1), q_norm, k_norm, eps, offset, log2base],
        template=[("HD", head_dim), ("HQ", n_heads), ("HKV", n_kv)],
        grid=(32 * nh, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[(1, n_heads, 1, head_dim), (1, n_kv, 1, head_dim), (1, n_kv, 1, head_dim)],
        output_dtypes=[mx.float16, mx.float16, mx.float16],
    )
    return q, k, v


# ============================================================================ long Hadamard rotations + fused hybrid decode
# Rows longer than one threadgroup can hold (n = M0 * 2^P > HAD_TG_MAX, e.g. the 27B's MLP f = 17408 = 68 x 256) are
# rotated in two dispatches: hblk transforms every length-2^P block in threadgroup memory, hmix mixes the M0 blocks with
# the small H_M0 (and scales / post-multiplies). The fused MLP middle for such f does hblk -> mid_big -> hmix.
#
# Batch-1 decode of Qwen3.5 hybrid layers (dense MLP, all mixer linears LittleBit-coded) runs ~15 dispatches per
# DeltaNet layer instead of ~60:
#   rnr     : residual add of the previous branch (its output rotation applied here) + RMSNorm + input rotation of the
#             next branch (fp16 norm path for the token mixer, fp32 for the MLP, as mx.fast.rms_norm computes them)
#   dn_pre  : qkv output rotation, causal conv with the carried tail, SiLU, q/k l2-norm (normalize_qk), beta and g
#   (mlx-lm's gated-delta kernel), dn_post : z output rotation, gated RMSNorm, fp16 cast, out_proj input rotation
_HBLK_SRC = r"""
  uint blk = threadgroup_position_in_grid.x;
  uint tid = thread_position_in_threadgroup.x;
  constexpr uint Q = 1u << P;
  threadgroup float buf[Q];
  uint a = blk % M0;
  ulong base = (ulong)blk * Q;
  for (uint i = tid; i < Q; i += NTH) {
    float v = float(x[base + i]);
    if (HAS_PRE) v *= float(pre[a * Q + i]);
    buf[i] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<Q, P, NTH>(buf, tid);
  for (uint i = tid; i < Q; i += NTH) out[base + i] = buf[i];
"""

_HMIX_SRC = r"""
  uint gid = thread_position_in_grid.x;
  constexpr uint Q = 1u << P;
  uint r = gid / N, i = gid - r * N;
  uint a = i / Q, b = i - a * Q;
  device const float* tr = t + (ulong)r * N;
  float v = 0.0f;
  for (uint c = 0; c < M0; c++) v += (TRANS ? hm[c * M0 + a] : hm[a * M0 + c]) * tr[c * Q + b];
  v *= rsqrt(float(N));
  if (HAS_POST) v *= float(post[i]);
  out[gid] = v;
"""

# t: [2K, F] hblk'd gate rows (0..K-1) and up rows (K..2K-1) -> hblk'd H(sig_d * SiLU(g) * u) rows [K, F]
_MIDBIG_SRC = r"""
  uint blk = threadgroup_position_in_grid.x;
  uint b = thread_position_in_threadgroup.x;
  constexpr uint Q = 1u << P;
  threadgroup float buf[Q];
  uint j = blk / M0, a = blk - j * M0;
  uint i = a * Q + b;
  device const float* tg = t + (ulong)j * F;
  device const float* tu = t + (ulong)(uint(kp[0]) + j) * F;
  float g = 0.0f, u = 0.0f;
  for (uint c = 0; c < M0; c++) {
    float hv = hm[c * M0 + a];
    g += hv * tg[c * Q + b];
    u += hv * tu[c * Q + b];
  }
  float sc = rsqrt(float(F));
  g = g * sc * float(taug[i]);
  u = u * sc * float(tauu[i]);
  buf[b] = (g / (1.0f + exp(-g))) * u * float(sigd[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<Q, P, Q>(buf, b);
  out[(ulong)j * F + i] = buf[b];
"""

_RNR_SRC = r"""
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  constexpr uint NSG = NTH / 32;
  constexpr uint NPT = (D + NTH - 1) / NTH;
  threadgroup float buf[D];
  threadgroup float red[32];
  threadgroup float red_tot[1];
  float sc = rsqrt(float(D));
  float hv[NPT];
  if (HAS_Y) {
    for (uint i = tid; i < D; i += NTH) buf[i] = y[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lb_fwht<D, P, NTH>(buf, tid);
    for (uint t = 0; t < NPT; t++) {
      uint i = tid + t * NTH;
      if (i < D) hv[t] = h[i] + lb_had_out<D, M0, P, true>(buf, hm, i) * sc * float(tau[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    for (uint t = 0; t < NPT; t++) {
      uint i = tid + t * NTH;
      if (i < D) hv[t] = h[i];
    }
  }
  float ss = 0.0f;
  for (uint t = 0; t < NPT; t++) {
    uint i = tid + t * NTH;
    if (i < D) {
      hout[i] = hv[t];
      float x = NORM16 ? float(half(hv[t])) : hv[t];
      ss += x * x;
    }
  }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float tt = simd_sum((lane < NSG) ? red[lane] : 0.0f);
    if (lane == 0) red_tot[0] = tt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv = metal::precise::rsqrt(red_tot[0] / float(D) + eps[0]);
  for (uint t = 0; t < NPT; t++) {
    uint i = tid + t * NTH;
    if (i < D) {
      float xn;
      if (NORM16) {
        half hn = half(nw[i]) * half(float(half(hv[t])) * inv);
        hn16[i] = hn;
        xn = float(hn);
      } else {
        xn = hv[t] * inv * float(nw[i]);
      }
      buf[i] = xn * float(sig[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<D, P, NTH>(buf, tid);
  for (uint i = tid; i < D; i += NTH) xr[i] = lb_had_out<D, M0, P, false>(buf, hm, i) * sc;
"""

# one threadgroup per head: q heads [0, HK), k heads [HK, 2HK), v heads [2HK, 2HK + HV); qs = [dk^-1, dk^-0.5, eps/dk]
_DNPRE_SRC = r"""
  uint j = threadgroup_position_in_grid.x;
  uint x = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  constexpr uint Q = 1u << P;
  constexpr uint KD = HK * DK;
  threadgroup float red[32];
  bool isv = j >= 2 * HK;
  uint hd = isv ? DV : DK;
  uint ch = isv ? 2 * KD + (j - 2 * HK) * DV + x : j * DK + x;
  float s = 0.0f;
  if (x < hd) {
    uint a = ch / Q, b = ch - a * Q;
    float val = 0.0f;
    for (uint c = 0; c < M0; c++) val += hm[c * M0 + a] * t[c * Q + b];
    val = val * rsqrt(float(C)) * float(tau[ch]);
    float conv = tail[ch] * cw[ch * KC];
    for (uint r = 1; r < KC - 1; r++) conv = conv + tail[r * C + ch] * cw[ch * KC + r];
    conv = conv + val * cw[ch * KC + KC - 1];
    for (uint r = 0; r + 2 < KC; r++) tail_out[r * C + ch] = tail[(r + 1) * C + ch];
    tail_out[(KC - 2) * C + ch] = val;
    float e = 1.0f / (1.0f + exp(-fabs(conv)));
    s = conv * (conv < 0.0f ? 1.0f - e : e);
  }
  if (isv) {
    if (x < DV) v_out[(j - 2 * HK) * DV + x] = s;
  } else {
    float ss = simd_sum(s * s);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint q = 0; q < DK / 32; q++) tot += red[q];
    float inv = metal::precise::rsqrt(tot / float(DK) + qs[2]);
    if (x < DK) {
      if (j < HK) q_out[j * DK + x] = (s * inv) * qs[0];
      else k_out[(j - HK) * DK + x] = (s * inv) * qs[1];
    }
  }
  if (j == 0 && x < HV) {
    float bb = float(ba[x]);
    float eb = 1.0f / (1.0f + exp(-fabs(bb)));
    beta_out[x] = bb < 0.0f ? 1.0f - eb : eb;
    float aa = float(ba[HV + x]) + dtb[x];
    float sp = max(aa, 0.0f) + log1p(exp(-fabs(aa)));
    g_out[x] = exp(-exp(alog[x]) * sp);
  }
"""

_DNPOST_SRC = r"""
  uint tid = thread_position_in_threadgroup.x;
  uint lane = thread_index_in_simdgroup;
  uint sg = simdgroup_index_in_threadgroup;
  constexpr uint NSG = NTH / 32;
  constexpr uint NPT = (VD + NTH - 1) / NTH;
  threadgroup float buf[VD];
  threadgroup float part[NPT * NSG];
  for (uint i = tid; i < VD; i += NTH) buf[i] = tz[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<VD, P, NTH>(buf, tid);
  float sc = rsqrt(float(VD));
  // z = tau_z * H^T(tz) goes to xr2 as scratch (each thread re-reads only its own elements): per-thread arrays here
  // cost registers and capped the threadgroup at 384 threads
  for (uint t = 0; t < NPT; t++) {
    uint i = tid + t * NTH;
    float ov = 0.0f;
    if (i < VD) {
      xr2[i] = lb_had_out<VD, M0, P, true>(buf, hm, i) * sc * float(tauz[i]);
      ov = o[i];
    }
    float s2 = simd_sum(ov * ov);
    if (lane == 0) part[t * NSG + sg] = s2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < NPT; t++) {
    uint i = tid + t * NTH;
    if (i < VD) {
      uint sg0 = (tid / DV) * (DV / 32);
      float tot = 0.0f;
      for (uint q = 0; q < DV / 32; q++) tot += part[t * NSG + sg0 + q];
      float inv = metal::precise::rsqrt(tot / float(DV) + eps[0]);
      float on = float(gn[i % DV]) * (o[i] * inv);
      float z = xr2[i];
      float ez = 1.0f / (1.0f + exp(-fabs(z)));
      float sz = z < 0.0f ? 1.0f - ez : ez;
      float zs = GSIG ? sz : z * sz;      // gate: sigmoid(z) (Flash-Next) or SiLU(z)
      buf[i] = float(half(on * zs)) * float(sig2[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lb_fwht<VD, P, NTH>(buf, tid);
  for (uint i = tid; i < VD; i += NTH) xr2[i] = lb_had_out<VD, M0, P, false>(buf, hm, i) * sc;
"""


@lru_cache(maxsize=None)
def _fused_kernel(name: str):
    spec = {
        "hblk": (["x", "pre"], ["out"], _HBLK_SRC),
        "hmix": (["t", "post", "hm"], ["out"], _HMIX_SRC),
        "midbig": (["t", "taug", "tauu", "sigd", "hm", "kp"], ["out"], _MIDBIG_SRC),
        "rnr": (["h", "y", "tau", "nw", "sig", "hm", "eps"], ["hout", "xr", "hn16"], _RNR_SRC),
        "dnpre": (["t", "tau", "hm", "tail", "cw", "ba", "alog", "dtb", "qs"],
                  ["q_out", "k_out", "v_out", "tail_out", "g_out", "beta_out"], _DNPRE_SRC),
        "dnpost": (["o", "tz", "tauz", "gn", "sig2", "hm", "eps"], ["xr2"], _DNPOST_SRC),
    }[name]
    return mx.fast.metal_kernel(name=f"lbnl_{name}", input_names=spec[0], output_names=spec[1], source=spec[2],
                                header=_MOE_HEADER)


def had_blocks(x2: mx.array, pre: mx.array | None = None) -> mx.array:
    """x2 [R, n] -> every length-2^p block of (pre * x) Walsh-Hadamard transformed (unscaled), float32 [R, n]."""
    R, n = x2.shape
    m0, p, _ = _hm(n)
    nt = min(1024, max(32, (1 << p) // 2))
    return _fused_kernel("hblk")(
        inputs=[x2, pre if pre is not None else _dummy()],
        template=[("M0", m0), ("P", p), ("NTH", nt), ("HAS_PRE", int(pre is not None))],
        grid=(R * m0 * nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=[(R, n)], output_dtypes=[mx.float32])[0]


def had_mix(t: mx.array, post: mx.array | None = None, transpose: bool = False) -> mx.array:
    """t [R, n] from had_blocks -> post * (H_m0 (x) H_2^p)^(T) x / sqrt(n), float32 [R, n]."""
    R, n = t.shape
    m0, p, hm = _hm(n)
    return _fused_kernel("hmix")(
        inputs=[t, post if post is not None else _dummy(), hm],
        template=[("N", n), ("M0", m0), ("P", p), ("TRANS", int(transpose)), ("HAS_POST", int(post is not None))],
        grid=(R * n, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(R, n)], output_dtypes=[mx.float32])[0]


_KP = {}


def _kp(k: int) -> mx.array:
    if k not in _KP:
        _KP[k] = mx.array([k], dtype=mx.int32)
    return _KP[k]


def _moe_mid_big(y_gu, tau_g, tau_u, sig_d, k: int):
    """moe_mid for f > MID_TG_MAX: hblk on the 2k gate/up rows, fused rotate + SiLU*mul + hblk, hmix (3 dispatches)."""
    f = y_gu.shape[-1]
    m0, p, hm = _hm(f)
    q = 1 << p
    t = had_blocks(y_gu)
    t3 = _fused_kernel("midbig")(
        inputs=[t, tau_g, tau_u, sig_d, hm, _kp(k)], template=[("F", f), ("M0", m0), ("P", p)],
        grid=(k * m0 * q, 1, 1), threadgroup=(q, 1, 1), output_shapes=[(k, f)], output_dtypes=[mx.float32])[0]
    return had_mix(t3)


def rnr_fusable(d: int) -> bool:
    try:
        had.factor(d)
    except ValueError:
        return False
    return d <= HAD_TG_MAX


def res_norm_rot(h, y, tau, nw, sig, eps, norm16: bool):
    """h [d] f32 (+ tau * H^T(y) / sqrt(d) when y [.., d] is given) -> (h_new [d] f32, xr = H(sig * RMSNorm(h_new) * nw)
    / sqrt(d) [1, d] f32, the fp16 normed input [1, d] when norm16). norm16: RMSNorm of fp16(h_new) with the fp16
    weight, as mx.fast.rms_norm on fp16 computes it; else the fp32 RMSNorm."""
    d = h.size
    m0, p, hm = _hm(d)
    nt = min(1024, max(32, d // 2))
    has_y = y is not None
    return _fused_kernel("rnr")(
        inputs=[h.reshape(d), y.reshape(d) if has_y else _dummy(mx.float32), tau if has_y else _dummy(), nw, sig, hm, eps],
        template=[("D", d), ("M0", m0), ("P", p), ("NTH", nt), ("HAS_Y", int(has_y)), ("NORM16", int(norm16))],
        grid=(nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=[(d,), (1, d), (1, d)],
        output_dtypes=[mx.float32, mx.float32, mx.float16])


def dn_fusable(hk: int, hv: int, dk: int, dv: int, conv_kernel: int) -> bool:
    vd = hv * dv
    try:
        had.factor(vd), had.factor(2 * hk * dk + vd)
    except ValueError:
        return False
    nt = min(1024, vd)
    return (dk % 32 == 0 and dv % 32 == 0 and dk <= 1024 and dv <= 1024 and hv <= max(dk, dv) and vd <= HAD_TG_MAX
            and nt % dv == 0 and conv_kernel >= 2 and hv % hk == 0)


def dn_pre(t, tau, tail, cw, ba, alog, dtb, qs, hk: int, hv: int, dk: int, dv: int, shaped: bool = False):
    """t: had_blocks of the qkv projection's rotated output [1, C] -> q, k [hk*dk] (l2-normed, q scaled by 1/dk,
    k by dk^-0.5), v [hv*dv], new conv tail [1, kc-1, C], g, beta [hv]. shaped: q, k, v, g, beta come out as
    [1, 1, h, d] / [1, 1, hv], the shapes gated_delta_kernel takes (no reshape nodes)."""
    C = t.size
    m0, p, hm = _hm(C)
    kc = cw.shape[-1]
    nt = ((max(dk, dv) + 31) // 32) * 32
    return _fused_kernel("dnpre")(
        inputs=[t, tau, hm, tail, cw, ba, alog, dtb, qs],
        template=[("C", C), ("M0", m0), ("P", p), ("HK", hk), ("HV", hv), ("DK", dk), ("DV", dv), ("KC", kc)],
        grid=((2 * hk + hv) * nt, 1, 1), threadgroup=(nt, 1, 1),
        output_shapes=([(1, 1, hk, dk), (1, 1, hk, dk), (1, 1, hv, dv), (1, kc - 1, C), (1, 1, hv), (1, 1, hv)]
                       if shaped else [(hk * dk,), (hk * dk,), (hv * dv,), (1, kc - 1, C), (hv,), (hv,)]),
        output_dtypes=[mx.float32] * 6)


def dn_post(o, tz, tauz, gn, sig2, eps, dv: int, sigmoid_gate: bool = False):
    """o [hv*dv] delta-rule output, tz [.., hv*dv] rotated z projection output -> out_proj input rotation of
    fp16(RMSNorm_head(o) * gn * act(tau_z * H^T(tz))) [1, hv*dv] f32; act = SiLU, or sigmoid (Flash-Next)."""
    vd = o.size
    m0, p, hm = _hm(vd)
    nt = min(1024, vd)
    return _fused_kernel("dnpost")(
        inputs=[o, tz, tauz, gn, sig2, hm, eps],
        template=[("VD", vd), ("M0", m0), ("P", p), ("NTH", nt), ("DV", dv), ("GSIG", int(sigmoid_gate))],
        grid=(nt, 1, 1), threadgroup=(nt, 1, 1), output_shapes=[(1, vd)], output_dtypes=[mx.float32])[0]


# ============================================================================ trellis matmul (many tokens per expert)
# Y[g, p, :] = scale_slot * (C_slot x[row(p)]) for every (token, expert) pair p, with the pairs sorted by expert:
# expert e owns pairs off[e] .. off[e] + cnt[e] - 1 and slot(e, g) = slotmap[e] + g * SOFF (g = 0 gate / 1 up of a
# fused gate+up group, or just 0). One threadgroup = 64 output rows of one expert; it walks the expert's pairs in
# tiles of 32 and, per 64-wide K step, decodes the 64 x 64 weight tile once into threadgroup memory (each thread
# one 32-weight row-chunk; a row-chunk's start state is the last L bits of the previous row of its tail-biting
# 4-row group, so every row-chunk decodes independently) and multiplies it into the 32-pair tile with 8x8
# simdgroup matrices (fp32). No fp16 weight copy is ever written to memory, and the grid depends only on the
# expert count, so routing can stay on the GPU (no host sync per layer).
_TMM_HEADER = _RT_HEADER + r"""
// one 32-wide K step for a simdgroup owning 16 output rows (rs..rs+16) and NF 8-pair fragments
// lane -> (row, col pair) of an 8x8 simdgroup matrix (the layout MLX's steel GEMM uses)
inline void lb_frag_load_h(thread simdgroup_float8x8& m, threadgroup const half* src, uint ld, ushort lane) {
  const ushort qid = lane / 4;
  const ushort fm = (qid & 4) + ((lane / 2) % 4);
  const ushort fn = (qid & 2) * 2 + (lane % 2) * 2;
  half2 v = *(threadgroup const half2*)(src + fm * ld + fn);
  thread auto& el = m.thread_elements();
  el[0] = float(v.x);
  el[1] = float(v.y);
}

template <uint NF, uint LD, uint LW>
inline void lb_mma_step(thread simdgroup_float8x8* acc, threadgroup const float* Xs, threadgroup const half* Wt, uint rs,
                        ushort lane) {
  for (uint kk = 0; kk < 32; kk += 8) {
    simdgroup_float8x8 b0, b1;
    lb_frag_load_h(b0, Wt + kk * LW + rs, LW, lane);
    lb_frag_load_h(b1, Wt + kk * LW + rs + 8, LW, lane);
    for (uint f = 0; f < NF; f++) {
      simdgroup_float8x8 a;
      simdgroup_load(a, Xs + (8 * f) * LD + kk, LD);
      simdgroup_multiply_accumulate(acc[2 * f], a, b0, acc[2 * f]);
      simdgroup_multiply_accumulate(acc[2 * f + 1], a, b1, acc[2 * f + 1]);
    }
  }
}

// half (HH = 0: weights 0..15, 1: 16..31) of a row-chunk; the second half's start state is read straight
// from the bitstream (the last L bits of the symbols before it), so the two halves decode independently
template <uint K, uint L, uint N, uint HH>
inline void lb_decode_halfchunk(device const uint* cp, uint R, uint c, thread float* out) {
  constexpr uint NCH = N / 32, KS = lbKS(K), TSC = lbTSC(K), V = lbV(K);
  constexpr uint IW = (L + KS - 1) / KS, MASK = (1u << L) - 1u, TH = TSC / 2;
  uint w[K + 1];
  device const uint* pr = cp + ((ulong)R * NCH + c) * K;
  for (uint k = 0; k < K; k++) w[k] = pr[k];
  w[K] = 0;
  uint st = 0;
  if (HH == 0) {
    uint Rp = ((R & 3u) == 0u) ? R + 3u : R - 1u;
    uint wp[K + 1];
    device const uint* pp = cp + ((ulong)Rp * NCH + c) * K;
    for (uint k = 0; k < K; k++) wp[k] = pp[k];
    wp[K] = 0;
    st = lb_init_state<K, L>(wp);
  } else {
    for (uint t = TH - IW; t < TH; t++) st = ((st << KS) | lb_sym<K>(w, t)) & MASK;
  }
  for (uint t = 0; t < TH; t++) {
    st = ((st << KS) | lb_sym<K>(w, HH * TH + t)) & MASK;
    if (V == 1) {
      out[t] = lb_code(st);
    } else {
      out[2 * t] = lb_code(st);
      out[2 * t + 1] = lb_code2(st);
    }
  }
}

template <uint K, uint L, uint N>
inline void lb_decode_rowchunk(device const uint* cp, uint R, uint c, thread float* out) {
  constexpr uint NCH = N / 32;
  uint Rp = ((R & 3u) == 0u) ? R + 3u : R - 1u;
  uint wp[K + 1], w[K + 1];
  device const uint* pp = cp + ((ulong)Rp * NCH + c) * K;
  device const uint* pr = cp + ((ulong)R * NCH + c) * K;
  for (uint k = 0; k < K; k++) { wp[k] = pp[k]; w[k] = pr[k]; }
  wp[K] = 0; w[K] = 0;
  uint st = lb_init_state<K, L>(wp);
  lb_row_chunk_decode<K, L>(st, w, out);
}
"""

_TMM_SRC = r"""
  // 128 threads: 64 output rows x up to 32 pairs per threadgroup, K step = one 32-weight trellis chunk.
  // Every thread decodes half a row-chunk (16 weights) and loads 8 inputs of the 32 x 32 input tile.
  uint tid = thread_position_in_threadgroup.x;
  uint sg = simdgroup_index_in_threadgroup;
  uint rbk = threadgroup_position_in_grid.x;
  uint gy = threadgroup_position_in_grid.y;
  uint e = gy % E, gsel = gy / E;
  int cntE = cnt[e];
  if (cntE <= 0) return;
  int p0 = off[e];
  ulong Ptot = (ulong)ptot[0];
  int slot = slotmap[e] + int(gsel * SOFF);
  uint kb = kbits[slot];
  device const uint* cp = codes + code_off[slot];
  constexpr uint LD = 36, LW = 72, LO = 68;
  // one 9 KB buffer: input tile Xs (fp32 [32 pairs][32 k]) + W tile Wt (fp16, transposed [32 k][64 rows]);
  // reused for the fp32 output tile [32 pairs][64 rows]
  threadgroup float buf[(32 * LD + 16 * LW) > 32 * LO ? (32 * LD + 16 * LW) : 32 * LO];
  threadgroup float* Xs = buf;
  threadgroup half* Wt = (threadgroup half*)(buf + 32 * LD);
  threadgroup float* Ws = buf;
  ushort lane = (ushort)(tid & 31u);
  uint R0 = rbk * 64;
  uint rs = sg * 16;
  // decode: row dr of the block, half dh of the chunk -- dh is uniform per simdgroup (no divergence)
  uint dh = (tid >> 5) & 1u, dr = (tid & 31u) + 32u * (tid >> 6);
  uint xi = tid >> 2, xj = (tid & 3u) * 8;  // input tile: pair xi, columns xj .. xj + 8
  for (int t0 = 0; t0 < cntE; t0 += 32) {
    uint nf = min(4u, (uint)(cntE - t0 + 7) / 8u);   // 8-pair fragments in this tile
    simdgroup_float8x8 acc[8];
    for (uint q = 0; q < 8; q++) acc[q] = simdgroup_float8x8(0.0f);
    bool xok = (t0 + int(xi)) < cntE;
    int xp = p0 + t0 + int(xi);
    ulong xrow = xok ? (GATHER ? (ulong)rowidx[xp] : (ulong)xp) : 0ul;
    for (uint c = 0; c < N / 32; c++) {
      {
        float vals[16];
        if (dh == 0) {
          if (kb == 2) lb_decode_halfchunk<2, L, N, 0>(cp, R0 + dr, c, vals);
          else if (kb == 3) lb_decode_halfchunk<3, L, N, 0>(cp, R0 + dr, c, vals);
          else if (kb == 4) lb_decode_halfchunk<4, L, N, 0>(cp, R0 + dr, c, vals);
          else lb_decode_halfchunk<5, L, N, 0>(cp, R0 + dr, c, vals);
        } else {
          if (kb == 2) lb_decode_halfchunk<2, L, N, 1>(cp, R0 + dr, c, vals);
          else if (kb == 3) lb_decode_halfchunk<3, L, N, 1>(cp, R0 + dr, c, vals);
          else if (kb == 4) lb_decode_halfchunk<4, L, N, 1>(cp, R0 + dr, c, vals);
          else lb_decode_halfchunk<5, L, N, 1>(cp, R0 + dr, c, vals);
        }
        for (uint j = 0; j < 16; j++) Wt[(dh * 16 + j) * LW + dr] = half(vals[j]);
        device const float4* x4 = (device const float4*)(xin + xrow * N + c * 32 + xj);
        for (uint q = 0; q < 2; q++) {
          float4 v = xok ? x4[q] : float4(0.0f);
          uint o = xi * LD + xj + 4 * q;
          Xs[o] = v.x; Xs[o + 1] = v.y; Xs[o + 2] = v.z; Xs[o + 3] = v.w;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // simdgroup sg owns output rows sg*16 .. +16 and the tile's nf 8-pair fragments (compile-time per case)
      if (nf == 4) lb_mma_step<4, LD, LW>(acc, Xs, Wt, rs, lane);
      else if (nf == 3) lb_mma_step<3, LD, LW>(acc, Xs, Wt, rs, lane);
      else if (nf == 2) lb_mma_step<2, LD, LW>(acc, Xs, Wt, rs, lane);
      else lb_mma_step<1, LD, LW>(acc, Xs, Wt, rs, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // output tile -> buf as [32 pairs][64 rows] (stride LO)
    #pragma clang loop unroll(full)
    for (uint f = 0; f < 4; f++) {
      if (f < nf) {
        simdgroup_store(acc[2 * f], Ws + (8 * f) * LO + rs, LO);
        simdgroup_store(acc[2 * f + 1], Ws + (8 * f) * LO + rs + 8, LO);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      uint oi = tid >> 2, oj = (tid & 3u) * 16;   // all 128 threads write 16 outputs each
      if (t0 + int(oi) < cntE) {
        int op = p0 + t0 + int(oi);
        ulong ob = ((ulong)gsel * Ptot + (ulong)op) * M + R0 + oj;
        device const half* sc = scale + (ulong)slot * M + R0 + oj;
        for (uint j = 0; j < 16; j++) y[ob + j] = Ws[oi * LO + oj + j] * float(sc[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""


# The same matmul with 64-pair tiles: each weight block is decoded once per 64 pairs instead of 32 (Flash-Next MoE
# prefill, 2048-token chunks: ~40 pairs per expert, so most experts were decoded twice). Each simdgroup holds
# 16 rows x 64 pairs of accumulators; every thread loads 16 inputs and writes 32 outputs per tile.
_TMM64_SRC = (_TMM_SRC
    .replace("// 128 threads: 64 output rows x up to 32 pairs", "// 128 threads: 64 output rows x up to 64 pairs")
    .replace("constexpr uint LD = 36, LW = 72, LO = 68;", "constexpr uint LD = 36, LW = 72, LO = 68, PT = 64;")
    .replace("threadgroup float buf[(32 * LD + 16 * LW) > 32 * LO ? (32 * LD + 16 * LW) : 32 * LO];",
             "threadgroup float buf[(PT * LD + 16 * LW) > PT * LO ? (PT * LD + 16 * LW) : PT * LO];")
    .replace("threadgroup half* Wt = (threadgroup half*)(buf + 32 * LD);",
             "threadgroup half* Wt = (threadgroup half*)(buf + PT * LD);")
    .replace("uint xi = tid >> 2, xj = (tid & 3u) * 8;  // input tile: pair xi, columns xj .. xj + 8",
             "uint xi = tid >> 1, xj = (tid & 1u) * 16;  // input tile: pair xi, columns xj .. xj + 16")
    .replace("for (int t0 = 0; t0 < cntE; t0 += 32) {", "for (int t0 = 0; t0 < cntE; t0 += 64) {")
    .replace("uint nf = min(4u, (uint)(cntE - t0 + 7) / 8u);", "uint nf = min(8u, (uint)(cntE - t0 + 7) / 8u);")
    .replace("simdgroup_float8x8 acc[8];\n    for (uint q = 0; q < 8; q++)",
             "simdgroup_float8x8 acc[16];\n    for (uint q = 0; q < 16; q++)")
    .replace("for (uint q = 0; q < 2; q++) {\n          float4 v = xok ? x4[q] : float4(0.0f);",
             "for (uint q = 0; q < 4; q++) {\n          float4 v = xok ? x4[q] : float4(0.0f);")
    .replace("if (nf == 4) lb_mma_step<4, LD, LW>(acc, Xs, Wt, rs, lane);",
             "if (nf == 8) lb_mma_step<8, LD, LW>(acc, Xs, Wt, rs, lane);\n"
             "      else if (nf == 7) lb_mma_step<7, LD, LW>(acc, Xs, Wt, rs, lane);\n"
             "      else if (nf == 6) lb_mma_step<6, LD, LW>(acc, Xs, Wt, rs, lane);\n"
             "      else if (nf == 5) lb_mma_step<5, LD, LW>(acc, Xs, Wt, rs, lane);\n"
             "      else if (nf == 4) lb_mma_step<4, LD, LW>(acc, Xs, Wt, rs, lane);")
    .replace("for (uint f = 0; f < 4; f++) {\n      if (f < nf) {", "for (uint f = 0; f < 8; f++) {\n      if (f < nf) {")
    .replace("uint oi = tid >> 2, oj = (tid & 3u) * 16;   // all 128 threads write 16 outputs each",
             "uint oi = tid >> 1, oj = (tid & 1u) * 32;   // all 128 threads write 32 outputs each")
    .replace("for (uint j = 0; j < 16; j++) y[ob + j] = Ws[oi * LO + oj + j] * float(sc[j]);",
             "for (uint j = 0; j < 32; j++) y[ob + j] = Ws[oi * LO + oj + j] * float(sc[j]);"))


@lru_cache(maxsize=None)
def _tmm_kernel(pt: int = 32):
    return mx.fast.metal_kernel(
        name="lbnl_trellis_mm" if pt == 32 else f"lbnl_trellis_mm{pt}",
        input_names=["xin", "codes", "code_off", "kbits", "scale", "slotmap", "off", "cnt", "ptot", "rowidx"],
        output_names=["y"], source=_TMM_SRC if pt == 32 else _TMM64_SRC, header=_TMM_HEADER)


def mm_supported(m: int, n: int) -> bool:
    return m % 64 == 0 and n % 32 == 0


def lbnl_mm(x: mx.array, grp: dict, slotmap: mx.array, off: mx.array, cnt: mx.array, n_pairs: int,
            rowidx: mx.array | None = None, ngroups: int = 1, soff: int = 0, L: int = 16, pt: int = 32) -> mx.array:
    """Trellis residual matmul over expert-sorted (token, expert) pairs, base not included (rank-0 groups).

    x: float32 [rows, n] inputs; pair p reads row rowidx[p] (or row p if rowidx is None).
    slotmap/off/cnt: int32 [E] slot (of group 0), first pair and pair count per expert.
    Returns y [ngroups, n_pairs, m] float32 with y[g, p] = scale * C_{slotmap[e] + g * soff} x[row(p)].
    """
    m, n = grp["m"], grp["n"]
    E = slotmap.shape[0]
    gather = rowidx is not None
    return _tmm_kernel(pt)(
        inputs=[x, grp["codes"], grp["code_off"], grp["kbits"], grp["scale"], slotmap, off, cnt,
                mx.array([n_pairs], dtype=mx.int32), rowidx if gather else _dummy(mx.int32)],
        template=[("N", n), ("M", m), ("L", L), ("E", E), ("SOFF", soff), ("GATHER", int(gather))],
        grid=(128 * (m // 64), ngroups * E, 1), threadgroup=(128, 1, 1),
        output_shapes=[(ngroups, n_pairs, m)], output_dtypes=[mx.float32],
    )[0]
