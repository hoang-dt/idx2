/* ------------------------------------------------------------------------------------------------
Version 6: frame and symbol helpers (see Source/Core/idx2V6.h), shared by KEncode5 (the histogram) and the v6
kernels (idx2GpuV6.cuh). Included by idx2Gpu.cu inside namespace idx2gpu.
------------------------------------------------------------------------------------------------ */

/* shared-memory sections start at 16-byte boundaries (the tree table has 8-byte fields) */
__host__ __device__ __forceinline__ size_t
V6Pad16(size_t B)
{
  return (B + 15) / 16 * 16;
}

/* nibble tables (shared memory): pext / pdep of a 4-bit value by a 4-bit mask, byte masks of 4 bits */
struct v6_bits
{
  uint8_t Pext[256]; // [mask * 16 + value]
  uint8_t Pdep[256]; // [mask * 16 + value]
  uint32_t Spread[16];
};

__device__ __forceinline__ void
V6BitsInit(v6_bits* T)
{
  for (int I = threadIdx.x; I < 256; I += blockDim.x)
  {
    const uint32_t M = uint32_t(I) >> 4, V = uint32_t(I) & 15u;
    uint32_t C = 0, E = 0;
    int J = 0;
    for (int K = 0; K < 4; ++K)
      if ((M >> K) & 1u)
      {
        C |= ((V >> K) & 1u) << J;
        E |= ((V >> J) & 1u) << K;
        ++J;
      }
    T->Pext[I] = uint8_t(C);
    T->Pdep[I] = uint8_t(E);
  }
  for (int I = threadIdx.x; I < 16; I += blockDim.x)
    T->Spread[I] = ((I & 1) ? 0xFFu : 0u) | ((I & 2) ? 0xFF00u : 0u) | ((I & 4) ? 0xFF0000u : 0u) | ((I & 8) ? 0xFF000000u : 0u);
}

__device__ __forceinline__ uint32_t
V6Pext8(const v6_bits& T, uint32_t M, uint32_t V)
{
  return uint32_t(T.Pext[((M & 15u) << 4) | (V & 15u)]) |
         (uint32_t(T.Pext[((M >> 4) << 4) | ((V >> 4) & 15u)]) << __popc(M & 15u));
}

__device__ __forceinline__ uint32_t
V6Pdep8(const v6_bits& T, uint32_t M, uint32_t X)
{
  return uint32_t(T.Pdep[((M & 15u) << 4) | (X & 15u)]) |
         (uint32_t(T.Pdep[((M >> 4) << 4) | ((X >> __popc(M & 15u)) & 15u)]) << 4);
}

/* a frame unpacked from its record: children bytes plane + 1 (0: not significant or absent), existing children,
refinement bits, Ps, children height (capped at 3) */
struct v6_frame
{
  uint32_t Lo, Hi, Ex, Ref;
  uint32_t Pl;   // planes of the significant children (bit p)
  int Ps, Hc;
  int KB0, KB1, KBJ; // compact key bases: s = 0, s >= 1 (+ (min(s, 3) - 1) * NHc * NPsb * 254), joint
};

/* bits of the bytes whose top bit is set (bytes 0..3 -> bits 0..3) */
__device__ __forceinline__ uint32_t V6Bits4(uint32_t M);

/* the plane bits and key bases of a frame whose Lo / Hi / Ex / Ref / Hc are set */
__device__ __forceinline__ void
V6FrameFinish(v6_frame* F)
{
  uint32_t Pl = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const uint32_t P1 = ((K < 4 ? F->Lo : F->Hi) >> (8 * (K & 3))) & 0xFFu;
    Pl |= P1 ? 1u << (P1 - 1u) : 0u;
  }
  F->Pl = Pl;
  F->Ps = 31 - __clz(Pl | 1u);
  const int Psb = v6::PlaneBucket(F->Ps);
  F->KB0 = (F->Hc * v6::NPsb + Psb) * 508 - 4;
  F->KB1 = v6::NHKeyS0 + (F->Hc * v6::NPsb + Psb) * 254 - 2;
  F->KBJ = v6::NHKeyS0 + v6::NHKeyS1 + Psb * 256;
}

/* a frame from its children's DV bytes (Kd: plane, flags 0x40 | value 0x20 for a joint refinement bit, 0xFF: not
significant), the existing children and the children's height (capped at 3) */
__device__ __forceinline__ v6_frame
V6FrameFromKids(uint64_t Kd, uint32_t Ex, int Hc)
{
  v6_frame F;
  const uint32_t W[2] = { uint32_t(Kd), uint32_t(Kd >> 32) };
  uint32_t P[2], Rf[2];
#pragma unroll
  for (int H = 0; H < 2; ++H)
  {
    const uint32_t Ins = __vcmpeq4(W[H], 0xFFFFFFFFu);
    P[H] = ((W[H] & 0x1F1F1F1Fu) + 0x01010101u) & ~Ins;
    Rf[H] = (W[H] & (W[H] << 1)) & ~Ins; // bit 6 and bit 5 set: the top bit of (W & W << 1) at bit 6 -> bits << 1
  }
  /* absent children: no plane */
  const uint32_t AbLo = ~(((Ex & 1u) ? 0xFFu : 0u) | ((Ex & 2u) ? 0xFF00u : 0u) | ((Ex & 4u) ? 0xFF0000u : 0u) | ((Ex & 8u) ? 0xFF000000u : 0u));
  const uint32_t AbHi = ~(((Ex & 16u) ? 0xFFu : 0u) | ((Ex & 32u) ? 0xFF00u : 0u) | ((Ex & 64u) ? 0xFF0000u : 0u) | ((Ex & 128u) ? 0xFF000000u : 0u));
  F.Lo = P[0] & ~AbLo;
  F.Hi = P[1] & ~AbHi;
  F.Ex = Ex;
  F.Hc = Hc;
  F.Ref = Hc == 0 ? ((V6Bits4((Rf[0] << 1) & ~AbLo) | (V6Bits4((Rf[1] << 1) & ~AbHi) << 4)) & Ex) : 0u;
  V6FrameFinish(&F);
  return F;
}

/* the frame record (KRecordV6 -> KRansEncR6): one byte per child, plane + 1 (bits 0..5, 0: not significant or
absent), bit 6: the joint refinement bit (leaf groups), bit 7: absent; child 0 always exists: its bit 7 marks Hc != 0,
then Hc - 1 is in the bits 6 of children 0 and 1 (no refinement bits in internal frames) */
__device__ __forceinline__ uint64_t
V6PackRec(const v6_frame& F)
{
  uint32_t Lo = F.Lo, Hi = F.Hi;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const uint32_t B = (((F.Ref >> K) & 1u) << 6) | (((F.Ex >> K) & 1u) ? 0u : 0x80u);
    if (K < 4)
      Lo |= B << (8 * K);
    else
      Hi |= B << (8 * (K - 4));
  }
  if (F.Hc)
    Lo |= 0x80u | (uint32_t((F.Hc - 1) & 1) << 6) | (uint32_t((F.Hc - 1) >> 1) << 14);
  return uint64_t(Lo) | (uint64_t(Hi) << 32);
}

__device__ __forceinline__ v6_frame
V6UnpackRec(uint64_t R)
{
  v6_frame F;
  const uint32_t Lo = uint32_t(R), Hi = uint32_t(R >> 32);
  F.Hc = (Lo & 0x80u) ? 1 + int((Lo >> 6) & 1u) + 2 * int((Lo >> 14) & 1u) : 0;
  F.Ex = (~(V6Bits4(Lo) | (V6Bits4(Hi) << 4)) | 1u) & 0xFFu;
  F.Ref = F.Hc == 0 ? (V6Bits4(Lo << 1) | (V6Bits4(Hi << 1) << 4)) : 0u;
  F.Lo = Lo & 0x3F3F3F3Fu;
  F.Hi = Hi & 0x3F3F3F3Fu;
  V6FrameFinish(&F);
  return F;
}

/* bits of the bytes whose top bit is set (bytes 0..3 -> bits 0..3) */
__device__ __forceinline__ uint32_t
V6Bits4(uint32_t M)
{
  return ((((M & 0x80808080u) >> 7) * 0x00204081u) >> 21) & 0xFu;
}

/* the children significant above plane B and at plane B */
__device__ __forceinline__ void
V6StepMasks(const v6_frame& F, int B, uint32_t* SigA, uint32_t* New)
{
  const uint32_t T = uint32_t(B + 1) * 0x01010101u;
  *SigA = V6Bits4(__vcmpgtu4(F.Lo, T)) | (V6Bits4(__vcmpgtu4(F.Hi, T)) << 4);
  *New = V6Bits4(__vcmpeq4(F.Lo, T)) | (V6Bits4(__vcmpeq4(F.Hi, T)) << 4);
}

/* the compact key (idx2V6.h HKeyBase + symbol) of step S of a frame; -1: no symbol */
__device__ __forceinline__ int
V6Key(const v6_bits& Tb, const v6_frame& F, int S, bool JR)
{
  const int B = F.Ps - S;
  if (B < 0)
    return -1;
  uint32_t SigA, New;
  V6StepMasks(F, B, &SigA, &New);
  const bool Joint = JR && F.Hc == 0 && S == 1;
  const uint32_t Cand = F.Ex & ~SigA;
  if (!Cand && !Joint)
    return -1;
  const int NCand = __popc(Cand);
  if (S == 0 && NCand == 1)
    return -1;
  uint32_t V = V6Pext8(Tb, Cand, New);
  if (Joint)
  {
    V |= V6Pext8(Tb, SigA & F.Ex, F.Ref) << NCand;
    return F.KBJ + NCand * (v6::NPsb * 256) + int(V);
  }
  return (S == 0 ? F.KB0 : F.KB1 + (min(S, 3) - 1) * (v6::NHc * v6::NPsb * 254)) + (1 << NCand) + int(V);
}

/* the children's masks by plane (the planes of the significant children = the bits of F.Pl), as a queue of bytes:
ascending planes (Asc) or descending (else) */
__device__ __forceinline__ void
V6Events(const v6_frame& F, bool Asc, uint32_t* QLo, uint32_t* QHi)
{
  uint32_t Lo = 0, Hi = 0;
  const int NE = __popc(F.Pl);
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const uint32_t P1 = ((K < 4 ? F.Lo : F.Hi) >> (8 * (K & 3))) & 0xFFu; // plane + 1 (0: not significant / absent)
    int R = __popc(F.Pl & ((1u << ((P1 - 1u) & 31u)) - 1u)); // rank among the planes, ascending
    if (!Asc)
      R = NE - 1 - R;
    const uint32_t Bt = P1 ? (1u << K) << (8 * (R & 3)) : 0u;
    Lo |= R < 4 ? Bt : 0u;
    Hi |= R < 4 ? 0u : Bt;
  }
  *QLo = Lo;
  *QHi = Hi;
}

/* pop the queue's next mask */
__device__ __forceinline__ uint32_t
V6Pop(uint32_t& QLo, uint32_t& QHi)
{
  const uint32_t M = QLo & 0xFFu;
  QLo = __funnelshift_r(QLo, QHi, 8);
  QHi >>= 8;
  return M;
}

/* the existing children at plane B (bytes plane + 1 == B + 1) */
__device__ __forceinline__ uint32_t
V6NewAt(const v6_frame& F, int B)
{
  const uint32_t T = uint32_t(B + 1) * 0x01010101u;
  return V6Bits4(__vcmpeq4(F.Lo, T)) | (V6Bits4(__vcmpeq4(F.Hi, T)) << 4);
}

/* the candidates at plane B (B >= -1): the existing children not significant above B */
__device__ __forceinline__ uint32_t
V6CandAt(const v6_frame& F, int B)
{
  const uint32_t T = uint32_t(max(B + 1, 0)) * 0x01010101u;
  return F.Ex & ~(V6Bits4(__vcmpgtu4(F.Lo, T)) | (V6Bits4(__vcmpgtu4(F.Hi, T)) << 4));
}

/* the key of step S (Cand, New: the candidates and the children significant at its plane; -1: no symbol) */
__device__ __forceinline__ int
V6KeyCN(const v6_bits& Tb, const v6_frame& F, int S, bool JRf, uint32_t Cand, uint32_t New)
{
  const bool Joint = JRf && S == 1;
  const int NCand = __popc(Cand);
  if ((!Cand && !Joint) || (S == 0 && NCand == 1))
    return -1;
  const uint32_t V = V6Pext8(Tb, Cand, New);
  if (Joint)
    return F.KBJ + NCand * (v6::NPsb * 256) + int(V | (V6Pext8(Tb, F.Ex & ~Cand, F.Ref) << NCand));
  return (S == 0 ? F.KB0 : F.KB1 + (min(S, 3) - 1) * (v6::NHc * v6::NPsb * 254)) + (1 << NCand) + int(V);
}

/* whether step S of a frame (plane B = Ps - S) codes the same key as step S + 1: an empty mask in the same context
(s >= 3, no child at planes B and B - 1) */
__device__ __forceinline__ bool
V6SameAsNext(const v6_frame& F, int S)
{
  const int B = F.Ps - S;
  return S >= 3 && B >= 1 && !((F.Pl >> (B - 1)) & 3u);
}

/* the last coded step of a frame (-1: none) */
__device__ __forceinline__ int
V6Last(const v6_frame& F, bool JR)
{
  const uint32_t Ins = (~(V6Bits4(__vcmpgtu4(F.Lo, 0u)) | (V6Bits4(__vcmpgtu4(F.Hi, 0u)) << 4))) & F.Ex;
  const int MinP = __ffs(F.Pl) - 1; // the smallest plane of the significant children
  return v6::FrameLastStep(F.Ps, F.Hc, F.Ex, JR, MinP, Ins != 0);
}

/* the histogram of a frame's steps: Add(key, count) per coded step, a run of empty masks in one context (s >= 3, up to
the next child's plane) at once */
template <typename AddF> __device__ __forceinline__ void
V6HistFrame(const v6_bits& Tb, const v6_frame& F, bool JR, AddF&& Add)
{
  const int Last = V6Last(F, JR);
  const bool JRf = JR && F.Hc == 0;
  uint32_t Cand = F.Ex; // at plane Ps: every existing child is a candidate
  uint32_t QLo, QHi;
  V6Events(F, false, &QLo, &QHi);
  for (int S = 0; S <= Last;)
  {
    const int B = F.Ps - S;
    const uint32_t New = ((F.Pl >> B) & 1u) ? V6Pop(QLo, QHi) : 0u;
    int Ln = 1;
    if (S >= 3 && !New)
    {
      const uint32_t Below = F.Pl & ((1u << B) - 1u);
      const int En = Below ? 31 - __clz(Below) : -1;
      Ln = min(Last, F.Ps - En - 1) - S + 1;
    }
    const int Key = V6KeyCN(Tb, F, S, JRf, Cand, New);
    Cand &= ~New;
    if (Key >= 0)
      Add(Key, uint32_t(Ln));
    S += Ln;
  }
}

/* a small hash of (key, count) in shared memory (KEncode5: a unit's histogram), flushed to the global histogram */
constexpr int V6HashN = 1024;

__device__ __forceinline__ void
V6HashAdd(uint32_t* HK, uint32_t* HC, unsigned* GHist, int Key, uint32_t N)
{
  const uint32_t H = (uint32_t(Key) * 2654435761u) >> 22;
  for (int P = 0; P < 16; ++P)
  {
    const uint32_t Ix = (H + uint32_t(P)) & uint32_t(V6HashN - 1);
    const uint32_t Old = atomicCAS(&HK[Ix], 0xFFFFFFFFu, uint32_t(Key));
    if (Old == 0xFFFFFFFFu || Old == uint32_t(Key))
    {
      atomicAdd(&HC[Ix], N);
      return;
    }
  }
  atomicAdd(&GHist[Key], N); // (crowded: straight to the global histogram)
}

