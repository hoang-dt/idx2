#pragma once

/*
idx2 stream v6 (progressive off): definitions shared by the CPU and the GPU implementations.

The significance symbols are those of the CPU format v1.2 (idx2BrickCoder.cpp, "Joint significance coding"), in the
breadth-first order of the GPU stream v5 (idx2Gpu.cu, KBfs). Every significant internal node (a "frame": plane Ps
relative to the cut, children planes Pc, the existing children Ex) codes, for each plane B = Ps - s, s = 0, 1, ..:
- the mask of its candidates (the existing children not significant above B) that become significant at B, while any
  candidate is left; at s = 0 with a single existing child the mask is implied (not coded);
- for a node whose children are the leaves (a leaf group) with Ps >= 1, at s = 1 (the "joint first refinement"):
  the mask of the candidates and, above it, bit Ps - 1 of the leaves significant at Ps, as one symbol (coded even
  when no candidate is left).
Context of a mask: (children height above the leaves, s, number of candidates, bucket of Ps), the height and s capped
at 3 (v1.2 caps them at 7: <= 0.1% bigger, half the contexts); joint symbols: (candidates, bucket of Ps).
The symbols are rANS-coded (12-bit static frequencies per context) in warps of 32 interleaved chains: the frames of a
warp's units depth by depth, 32 at a time (lane l takes frame 32 r + l), one step per plane, every active lane coding
one symbol per step. Leaf tails (raw): the sign, then the bits below the MSB except a first refinement bit coded in a
joint symbol.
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
constexpr int NHc = 4, NS = 4, NCandV = 9, NPsb = 6;
constexpr int NMaskCtx = NHc * NS * NCandV * NPsb; // 864
constexpr int NJointCtx = NCandV * NPsb;           // 54
constexpr int NCtx = NMaskCtx + NJointCtx;          // 918

IDX2V6_HD int
PlaneBucket(int Ps)
{
  return Ps <= 2 ? Ps : Ps <= 4 ? 3 : Ps <= 7 ? 4 : 5;
}

IDX2V6_HD int
MaskCtx(int Hc, int S, int NCand, int Psb)
{
  return (((Hc < 3 ? Hc : 3) * NS + (S < 3 ? S : 3)) * NCandV + NCand) * NPsb + Psb;
}

IDX2V6_HD int
JointCtx(int NCand, int Psb)
{
  return NMaskCtx + NCand * NPsb + Psb;
}

/* the candidates of a mask context */
IDX2V6_HD int
CtxCand(int Ctx)
{
  return Ctx < NMaskCtx ? (Ctx / NPsb) % NCandV : (Ctx - NMaskCtx) / NPsb;
}

/* bits of a context's symbols: the candidates (masks), 8 (joint symbols: candidates + refinement bits <= 8) */
IDX2V6_HD int
CtxBits(int Ctx)
{
  return Ctx < NMaskCtx ? (Ctx / NPsb) % NCandV : 8;
}

/* key of (context, symbol) in the dense histogram / encoder table: KeyBase(Ctx) + symbol */
constexpr int NKeyMask = NHc * NS * NPsb * 511; // sum over the candidates 0..8 of 2^n, per (Hc, s, Psb)
constexpr int NKeys = NKeyMask + NJointCtx * 256;

IDX2V6_HD int
KeyBase(int Ctx)
{
  if (Ctx >= NMaskCtx)
    return NKeyMask + (Ctx - NMaskCtx) * 256;
  const int NCand = (Ctx / NPsb) % NCandV, Outer = Ctx / (NPsb * NCandV), Psb = Ctx % NPsb;
  return (Outer * NPsb + Psb) * 511 + ((1 << NCand) - 1);
}

/* Compact key of (context, symbol) over the contexts that can occur (the histogram and the encoder tables): masks at
s = 0 have 2..8 candidates (one is implied), at s >= 1 1..7 (a child is significant at Ps); joint symbols have
0..7 candidates and 8-bit symbols (candidates + refinement bits <= 8). -1: the context never occurs. */
constexpr int NHKeyS0 = NHc * NPsb * 508;      // sum of 2^n, n = 2..8
constexpr int NHKeyS1 = (NS - 1) * NHc * NPsb * 254; // sum of 2^n, n = 1..7
constexpr int NHKeys = NHKeyS0 + NHKeyS1 + 8 * NPsb * 256;

IDX2V6_HD int
HKeyBase(int Ctx)
{
  if (Ctx >= NMaskCtx)
  {
    const int NCand = (Ctx - NMaskCtx) / NPsb, Psb = (Ctx - NMaskCtx) % NPsb;
    return NCand <= 7 ? NHKeyS0 + NHKeyS1 + (NCand * NPsb + Psb) * 256 : -1;
  }
  const int Psb = Ctx % NPsb, NCand = (Ctx / NPsb) % NCandV, S = (Ctx / (NPsb * NCandV)) % NS, Hc = Ctx / (NPsb * NCandV * NS);
  if (S == 0)
    return NCand >= 2 ? (Hc * NPsb + Psb) * 508 + ((1 << NCand) - 4) : -1;
  return NCand >= 1 && NCand <= 7 ? NHKeyS0 + (((S - 1) * NHc + Hc) * NPsb + Psb) * 254 + ((1 << NCand) - 2) : -1;
}

/* The default model (idx2V6Prior.cpp, bench/uni/v6prior.py): 12-bit frequencies by compact key, 0 for symbols never
seen in training. A stream records the hash of the default model it was coded with. Model region, per context that can
occur: a presence bit; present: a bit stored (1) / default (0); default: gamma(number of patched symbols + 1), then
gamma(gap to the previous patched symbol + ... ) per patched symbol (frequency 1, a symbol the default model lacks;
their total is taken from the default's most frequent symbol, the first one if tied); stored: gamma(nonzero symbols),
then (gamma(gap to the previous nonzero symbol), gamma(frequency)) per nonzero symbol. */
extern const uint32_t PriorHash;
extern const uint16_t PriorFreq[];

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

/* Step S of a frame (plane B = Ps - S): whether a symbol is coded, its context and value. Ps: the frame's plane, Hc:
the children's height above the leaves (0: leaves), Ex: the existing children, JR: joint first refinement on,
SigAbove: the children with plane > B, NewAt: the children with plane == B, RefBits (leaf groups): bit Ps - 1 of
each leaf. */
IDX2V6_HD bool
FrameStep(int Ps, int Hc, uint32_t Ex, bool JR, uint32_t SigAbove, uint32_t NewAt, uint32_t RefBits, int S, int* Ctx,
          uint32_t* Sym)
{ // SigAbove: children with Pc > B; NewAt: children with Pc == B; RefBits: (leaf groups) bit Ps - 1 of each leaf
  const bool Joint = JR && Hc == 0 && S == 1;
  const uint32_t Cand = Ex & ~SigAbove;
  if (!Cand && !Joint)
    return false;
  const int NCand = Popc8(Cand);
  if (S == 0 && NCand == 1)
    return false; // implied
  const int Psb = PlaneBucket(Ps);
  uint32_t V = Compress8(Cand, NewAt & Cand);
  if (Joint)
  {
    V |= Compress8(SigAbove & Ex, RefBits) << NCand;
    *Ctx = JointCtx(NCand, Psb);
  }
  else
    *Ctx = MaskCtx(Hc, S, NCand, Psb);
  *Sym = V;
  return true;
}

/* ---------------- symbol set D (header Flags bit 1) ----------------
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

extern const uint32_t PriorHash;
extern const uint16_t PriorFreq[]; // [NKeys]
} // namespace dset

/* the last step S at which a frame codes a symbol (-1: none): from the lowest plane at which a candidate is left */
IDX2V6_HD int
FrameLastStep(int Ps, int Hc, uint32_t Ex, bool JR, int MinPcEx, bool AnyInsig)
{ // MinPcEx: the smallest plane of the existing significant children; AnyInsig: an existing child is never significant
  /* candidates are left at plane B while B >= the smallest child plane (or always, with an insignificant child) */
  int Last = AnyInsig ? Ps : (Ps - MinPcEx);
  if (Last == 0 && Popc8(Ex) == 1)
    Last = -1; // the single child's mask is implied
  if (JR && Hc == 0 && Ps >= 1 && Last < 1)
    Last = 1;
  return Last;
}

} // namespace idx2v6
