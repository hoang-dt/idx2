#pragma once

/*
idx2 stream v6 (progressive off): definitions shared by the CPU and the GPU implementations.

The stream (idx2Stream.h, Version 6, Flags 3) codes the significance of every unit's tree breadth-first, in the layout
of the GPU stream (units, warps of 32 interleaved rANS chains, raw leaf tails), with symbol set D below. The symbols
are rANS-coded (12-bit static frequencies per context) in warps of 32 interleaved chains: the frames (significant
internal nodes) of a warp's units depth by depth, 32 at a time (lane l takes frame 32 r + l), every frame's symbols at
fixed steps of its round. Leaf tails (raw): the sign, then the bits below the MSB except the first refinement bit
(coded in a symbol).
*/

#include <stdint.h>

#if defined(__CUDACC__)
#define IDX2V6_HD __host__ __device__ __forceinline__
#else
#define IDX2V6_HD inline
#endif

namespace idx2v6
{

constexpr int RansQ = 12;

/* the bucket of a plane (contexts) */
IDX2V6_HD int
PlaneBucket(int Ps)
{
  return Ps <= 2 ? Ps : Ps <= 4 ? 3 : Ps <= 7 ? 4 : 5;
}

/* pext / pdep on 8 bits: the bits of V at the positions set in M, packed; the low bits of X at the positions of M */
IDX2V6_HD uint32_t
Compress8(uint32_t M, uint32_t V)
{
  uint32_t R = 0;
  int J = 0;
  for (int K = 0; K < 8; ++K)
    if ((M >> K) & 1)
    {
      R |= ((V >> K) & 1) << J;
      ++J;
    }
  return R;
}

IDX2V6_HD uint32_t
Expand8(uint32_t M, uint32_t X)
{
  uint32_t R = 0;
  int J = 0;
  for (int K = 0; K < 8; ++K)
    if ((M >> K) & 1)
    {
      R |= ((X >> J) & 1) << K;
      ++J;
    }
  return R;
}

IDX2V6_HD int
Popc8(uint32_t V)
{
  V = V - ((V >> 1) & 0x55u);
  V = (V & 0x33u) + ((V >> 2) & 0x33u);
  return int((V + (V >> 4)) & 0x0Fu);
}

/* ---------------- symbol set D ----------------
Per frame (a significant internal node: plane Ps, children height Hc (capped at 3), existing children Ex, NEx of them,
children planes Pc), the symbols below, each at a fixed step of the frame's round: M at step 0, S at step 1, the d of
the j-th significant other at step 2 + j (a frame without a symbol leaves its lane idle at that step):
- M: the children at Ps (M0, nonempty), compressed over Ex, when NEx >= 2; context (Hc, bucket of Ps, NEx);
- S: when Ps >= 1, internal nodes when R = Ex & ~M0 is not empty: the significant children of R compressed over R
  (|R| bits; at Ps = 0 the children of R are insignificant), context (Hc, bucket of Ps, |R|); leaves (every Ps >= 1):
  the same | (bit Ps - 1 of the leaves of M0, compressed over M0) << |R| (NEx bits), context (bucket of Ps, |R|);
- D: when Ps >= 2, per significant child of R in child order: d = Ps - 1 - Pc (0 .. Ps - 1; at Ps = 1 they are at
  plane 0); for leaves 2 d + r, r = bit Pc - 1 of the leaf when Pc >= 1 (else 0); context (Hc, class of Ps (exact to
  15, then 16-19, 20-23, 24-27, 28-31), the previous d of the frame (none, 0, 1, 2, >= 3), |M0| (1, >= 2)).
Every significant leaf with Pc >= 1 has its first refinement bit (Pc - 1) in a symbol: the tails hold the sign and the
bits below it. The model region starts with gamma(MaxPs + 1): only the contexts whose smallest Ps is <= MaxPs are
serialized (MaxPs: the largest smallest-Ps of the contexts the stream uses). */
namespace dset
{
constexpr int NHc = 4, NPsb = 6, NPsc = 18, NPrev = 5, NN0 = 2;
constexpr int NM = NHc * NPsb * 7;              // NEx 2..8
constexpr int NS = (NHc - 1) * NPsb * 7;        // internal nodes: |R| 1..7
constexpr int NSF = NPsb * 8;                   // leaves: |R| 0..7
constexpr int ND = NHc * NPsc * NPrev * NN0;    // 720
constexpr int NCtx = NM + NS + NSF + ND;        // 1062
constexpr int NKeyM = NHc * NPsb * 508;         // sum of 2^n, n = 2..8
constexpr int NKeyS = (NHc - 1) * NPsb * 254;   // sum of 2^n, n = 1..7
constexpr int NKeySF = NPsb * 8 * 256;
constexpr int DBlk = 282;                       // the d alphabets of the classes (internal nodes), summed
constexpr int NKeyDL = NPrev * NN0 * 2 * DBlk;  // leaves (2 d + r)
constexpr int NKeyDI = (NHc - 1) * NPrev * NN0 * DBlk;
constexpr int NKeys = NKeyM + NKeyS + NKeySF + NKeyDL + NKeyDI; // 43152

/* the class of Ps >= 2 */
IDX2V6_HD int
PsClass(int Ps)
{
  return Ps <= 15 ? Ps - 2 : 14 + ((Ps - 16) >> 2);
}

IDX2V6_HD int
PsClassMin(int C)
{
  return C < 14 ? C + 2 : 16 + 4 * (C - 14);
}

/* bits of d (0 .. the class's largest Ps - 1) for internal nodes */
IDX2V6_HD int
DBits(int C)
{
  return C == 0 ? 1 : C <= 2 ? 2 : C <= 6 ? 3 : C <= 13 ? 4 : 5;
}

/* the d alphabets (2^DBits) of the classes below C, summed */
IDX2V6_HD int
DPre(int C)
{
  return C <= 0 ? 0 : C == 1 ? 2 : C == 2 ? 6 : C <= 7 ? 10 + 8 * (C - 3) : C <= 14 ? 42 + 16 * (C - 7) : 154 + 32 * (C - 14);
}

IDX2V6_HD int
CtxM(int Hc, int Psb, int NEx)
{
  return (Hc * NPsb + Psb) * 7 + NEx - 2;
}

/* S of an internal node (Hc >= 1) */
IDX2V6_HD int
CtxS(int Hc, int Psb, int NR)
{
  return NM + ((Hc - 1) * NPsb + Psb) * 7 + NR - 1;
}

/* S | F of a leaf group */
IDX2V6_HD int
CtxSF(int Psb, int NR)
{
  return NM + NS + Psb * 8 + NR;
}

IDX2V6_HD int
PrevB(int Pd)
{ // (Pd >= -1: none, 0, 1, 2, >= 3)
  return Pd < 3 ? Pd + 1 : 4;
}

IDX2V6_HD int
N0B(int N0)
{
  return N0 <= 1 ? 0 : 1;
}

IDX2V6_HD int
CtxD(int Hc, int Psc, int Prev, int N0b)
{
  return NM + NS + NSF + ((Hc * NPsc + Psc) * NPrev + Prev) * NN0 + N0b;
}

/* the compact key of a context's symbol 0 (-1: the context never occurs) and the bits of its symbols */
IDX2V6_HD int
KeyBase(int Cx, int* Bits)
{
  if (Cx < NM)
  {
    const int NEx = Cx % 7 + 2;
    *Bits = NEx;
    return (Cx / 7) * 508 + (1 << NEx) - 4;
  }
  if (Cx < NM + NS)
  {
    const int C = Cx - NM, NR = C % 7 + 1;
    *Bits = NR;
    return (C / 7) % NPsb == 0 ? -1 : NKeyM + (C / 7) * 254 + (1 << NR) - 2; // (bucket 0 = Ps 0: no S symbols)
  }
  if (Cx < NM + NS + NSF)
  {
    const int C = Cx - NM - NS;
    *Bits = 8;
    return C / 8 == 0 ? -1 : NKeyM + NKeyS + C * 256;
  }
  const int C = Cx - NM - NS - NSF, N0b = C % NN0, Prev = (C / NN0) % NPrev, Psc = (C / (NN0 * NPrev)) % NPsc,
            Hc = C / (NN0 * NPrev * NPsc);
  if (Hc == 0)
  {
    *Bits = DBits(Psc) + 1;
    return NKeyM + NKeyS + NKeySF + (Prev * NN0 + N0b) * 2 * DBlk + 2 * DPre(Psc);
  }
  *Bits = DBits(Psc);
  return NKeyM + NKeyS + NKeySF + NKeyDL + (((Hc - 1) * NPrev + Prev) * NN0 + N0b) * DBlk + DPre(Psc);
}

/* the compact keys of the symbols (closed forms of KeyBase(Ctx...) + symbol) */
IDX2V6_HD int
KeyM(int Hc, int Psb, int NEx, uint32_t Sy)
{
  return (Hc * NPsb + Psb) * 508 + (1 << NEx) - 4 + int(Sy);
}

IDX2V6_HD int
KeyS(int Hc, int Psb, int NR, uint32_t Sy)
{
  return NKeyM + ((Hc - 1) * NPsb + Psb) * 254 + (1 << NR) - 2 + int(Sy);
}

IDX2V6_HD int
KeySF(int Psb, int NR, uint32_t Sy)
{
  return NKeyM + NKeyS + (Psb * 8 + NR) * 256 + int(Sy);
}

/* the d key base (previous d "none"); a previous-d bucket adds DStride(leaf) */
IDX2V6_HD int
KeyD(int Hc, int Psc, int Prev, int N0b, uint32_t Sy)
{
  return Hc == 0 ? NKeyM + NKeyS + NKeySF + (Prev * NN0 + N0b) * 2 * DBlk + 2 * DPre(Psc) + int(Sy)
                 : NKeyM + NKeyS + NKeySF + NKeyDL + (((Hc - 1) * NPrev + Prev) * NN0 + N0b) * DBlk + DPre(Psc) + int(Sy);
}

IDX2V6_HD int
DStride(bool Leaf)
{
  return Leaf ? NN0 * 2 * DBlk : NN0 * DBlk;
}

IDX2V6_HD int
BucketMin(int Psb)
{
  return Psb <= 3 ? Psb : Psb == 4 ? 5 : 8;
}

/* the smallest Ps of a context */
IDX2V6_HD int
CtxMinPs(int Cx)
{
  if (Cx < NM)
    return BucketMin((Cx / 7) % NPsb);
  if (Cx < NM + NS)
    return BucketMin(((Cx - NM) / 7) % NPsb);
  if (Cx < NM + NS + NSF)
    return BucketMin((Cx - NM - NS) / 8);
  return PsClassMin(((Cx - NM - NS - NSF) / (NN0 * NPrev)) % NPsc);
}

/* The default model (idx2V6PriorD.cpp, bench/uni/v6priord.py): 12-bit frequencies by compact key, 0 for symbols never
seen in training. A stream records the hash of the default model it was coded with (header Reserved6[0]). Model
region, after gamma(MaxPs + 1), per context that can occur with a smallest Ps <= MaxPs: a presence bit; present: a bit
stored (1) / default (0); default: gamma(number of patched symbols + 1), then gamma(gap to the previous patched symbol)
per patched symbol (frequency 1, a symbol the default model lacks; their total is taken from the default's most
frequent symbol, the first one if tied); stored: gamma(nonzero symbols), then (gamma(gap to the previous nonzero
symbol), gamma(frequency)) per nonzero symbol. */
extern const uint32_t PriorHash;
extern const uint16_t PriorFreq[]; // [NKeys]
} // namespace dset

} // namespace idx2v6
