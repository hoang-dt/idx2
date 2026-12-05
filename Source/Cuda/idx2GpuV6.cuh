/* ------------------------------------------------------------------------------------------------
Version 6 (progressive off): v5's layout (units, warps of 32 rANS chains, breadth-first frames, raw tails) with the
CPU v1.2 significance symbols (per-plane joint masks, joint first refinement): see Source/Core/idx2V6.h.
Included by idx2Gpu.cu (uses its helpers: bfs_args, uinfo, WarpExcl, GammaLen, OrBits, RansStepE, ...).
Leaf planes in DV (v6): the plane (0..31), with bit 6 set when the leaf's first refinement bit (bit plane - 1) is
coded in a joint symbol, its value in bit 5; 0xFF: not significant.
Encoder: KEncode5 (V6: counts, tails) -> KRecordV6 (frame records + histogram by compact key, shared memory) ->
KNormFreq6 (frequencies, table entries, serialized lengths) -> KTabScan6 + KTabWrite6 (the model's tables) and
KRansEncR6 (warps backwards). Decoder: ParseModel6 (host, packed tables) -> KBfs6.
------------------------------------------------------------------------------------------------ */

/* shared-memory sections start at 16-byte boundaries (the tree table has 8-byte fields) */
__host__ __device__ __forceinline__ size_t
V6Pad16(size_t B)
{
  return (B + 15) / 16 * 16;
}

/* frame record: 7 bits per child (bits 0..5: plane 0..31, 62: not significant, 63: absent; bit 6: the leaf's bit
Ps - 1), Ps << 56 (5 bits), min(children height, 3) << 61 */
constexpr uint32_t V6Insig = 62, V6Absent = 63;

/* the child code of DV byte Bv (existing child) */
__device__ __forceinline__ uint32_t
V6ChildCode(uint8_t Bv)
{
  if (Bv == 0xFFu)
    return V6Insig;
  return uint32_t(Bv & 31u) | ((Bv & 0x40u) ? ((uint32_t(Bv) >> 5) & 1u) << 6 : 0u);
}

/* 64 KB tables (global, L1-cached): pext [mask * 256 + value] (the bits of value at the mask's positions, packed),
pdep [mask * 256 + value] (the low bits of value at the mask's positions) */
__global__ void
KBitTabs64(uint8_t* Pext, uint8_t* Pdep)
{
  const int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I >= 65536)
    return;
  const uint32_t M = uint32_t(I) >> 8, V = uint32_t(I) & 0xFFu;
  Pext[I] = uint8_t(v6::Compress8(M, V));
  Pdep[I] = uint8_t(v6::Expand8(M, V));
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

__device__ __forceinline__ v6_frame
V6Unpack(uint64_t R)
{
  v6_frame F;
  F.Lo = F.Hi = F.Ex = F.Ref = F.Pl = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const uint32_t C = uint32_t(R >> (7 * K)) & 0x7Fu, P = C & 63u;
    F.Ex |= (P != V6Absent ? 1u : 0u) << K;
    F.Ref |= ((C >> 6) & 1u) << K;
    F.Pl |= P < 32u ? 1u << P : 0u;
    const uint32_t By = P < 32u ? P + 1u : 0u;
    if (K < 4)
      F.Lo |= By << (8 * K);
    else
      F.Hi |= By << (8 * (K - 4));
  }
  F.Ps = int((R >> 56) & 31);
  F.Hc = int((R >> 61) & 3);
  const int Psb = v6::PlaneBucket(F.Ps);
  F.KB0 = (F.Hc * v6::NPsb + Psb) * 508 - 4;
  F.KB1 = v6::NHKeyS0 + (F.Hc * v6::NPsb + Psb) * 254 - 2;
  F.KBJ = v6::NHKeyS0 + v6::NHKeyS1 + Psb * 256;
  return F;
}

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

/* the frame of node Node of depth D from the node planes */
__device__ __forceinline__ v6_frame
V6FrameOf(const bfs_args& B, const tree_desc& T, const uinfo& Ui, int D, int Node)
{
  const int H = T.Height, Nc = T.NChildren[D];
  const int8_t* Pk = B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc;
  uint32_t Ex = (1u << Nc) - 1u;
  if (!(Ui.Sb >> 30))
  {
    Ex = 0;
    const int Sx = Ui.Sb & 0x3FF, Sy = (Ui.Sb >> 10) & 0x3FF, Sz = (Ui.Sb >> 20) & 0x3FF;
    const int Nl = D + 1 >= H ? 1 : T.NodeLeaves[D + 1];
    for (int C = 0; C < Nc; ++C)
    {
      const uint32_t Pos = __ldg(&B.LeafPos[T.LeafPosBase + int64_t(Node * Nc + C) * Nl]);
      if (int(Pos & 0x3FF) < Sx && int((Pos >> 10) & 0x3FF) < Sy && int((Pos >> 20) & 0x3FF) < Sz)
        Ex |= 1u << C;
    }
  }
  return V6FrameFromKids(LoadKids8(Pk, Nc), Ex, min(H - D - 1, 3));
}

/* the record of a frame (node Node of depth D, plane Ep) from the node planes */
__device__ __forceinline__ uint64_t
V6Record(const bfs_args& B, const tree_desc& T, const uinfo& Ui, int D, int Node, int Ep)
{
  const int H = T.Height, Nc = T.NChildren[D];
  const uint8_t* Pk = (const uint8_t*)(B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc);
  uint32_t Ex = (1u << Nc) - 1u;
  if (!(Ui.Sb >> 30))
  {
    Ex = 0;
    const int Sx = Ui.Sb & 0x3FF, Sy = (Ui.Sb >> 10) & 0x3FF, Sz = (Ui.Sb >> 20) & 0x3FF;
    const int Nl = D + 1 >= H ? 1 : T.NodeLeaves[D + 1];
    for (int C = 0; C < Nc; ++C)
    {
      const uint32_t Pos = __ldg(&B.LeafPos[T.LeafPosBase + int64_t(Node * Nc + C) * Nl]);
      if (int(Pos & 0x3FF) < Sx && int((Pos >> 10) & 0x3FF) < Sy && int((Pos >> 20) & 0x3FF) < Sz)
        Ex |= 1u << C;
    }
  }
  const uint64_t K = LoadKids8((const int8_t*)Pk, Nc);
  uint64_t R = 0;
#pragma unroll
  for (int C = 0; C < 8; ++C)
  {
    const uint32_t Code = ((Ex >> C) & 1u) ? V6ChildCode(uint8_t(K >> (8 * C))) : V6Absent;
    R |= uint64_t(Code) << (7 * C);
  }
  const int Hc = min(H - D - 1, 3);
  return R | (uint64_t(Ep & 31) << 56) | (uint64_t(Hc) << 61);
}

/* the records of the frames (KRecordV's structure: a warp per unit, the significant nodes of a depth queued per warp,
framed 32 at a time) and the histogram by compact key: 16-bit counters, two per word, in shared memory (85.5 KB: one
block per SM); a carry out of a counter (a returned 0xFFFF) is moved to the global histogram */
constexpr int V6HistWords = (v6::NHKeys + 1) / 2;

__global__ void __launch_bounds__(1024)
KRecordV6(bfs_args B, unsigned* Hist, const uint32_t* GS, uint64_t* Rec, int* Ctr, int JR)
{
  __shared__ int WQ[32][64];
  extern __shared__ unsigned Sm6[];
  uint32_t* Hw = (uint32_t*)Sm6;
  v6_bits* Tb = (v6_bits*)(Sm6 + V6HistWords);
  tree_desc* Trees = (tree_desc*)((uint8_t*)Tb + V6Pad16(sizeof(v6_bits)));
  for (int I = threadIdx.x; I < V6HistWords; I += blockDim.x)
    Hw[I] = 0;
  V6BitsInit(Tb);
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  __syncthreads();
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  const unsigned LtM = (1u << Lane) - 1u;
  for (;;)
  {
    int Ub = 0;
    if (Lane == 0)
      Ub = atomicAdd(Ctr, 1);
    Ub = __shfl_sync(0xFFFFFFFFu, Ub, 0);
    if (Ub >= B.NU)
      break;
    const int U = Ub;
    const int E = B.Exps[U];
    if (!E)
      continue;
    const uinfo Ui = B.UI[U];
    const tree_desc& T = Trees[Ui.Tree];
    const int H = T.Height;
    for (int D = 0; D < H; ++D)
    {
      const uint64_t Base = GS[int64_t(D) * B.NU + U];
      const int ND = T.NLeaves / T.NodeLeaves[D];
      const int8_t* Vd = B.V + Ui.NodeOff + T.VBase[D];
      int Run = 0;
      int* Qw = WQ[Wi];
      int Qn = 0;
      auto Frame = [&](int Cnt) {
        if (Lane < Cnt)
        {
          const int Pk = Qw[Lane], N = Pk >> 8;
          const v6_frame F = V6FrameOf(B, T, Ui, D, N);
          Rec[Base + Run + Lane] = V6PackRec(F);
          if (Hist)
          {
            const int Last = V6Last(F, JR != 0);
            const bool JRf = JR && F.Hc == 0;
            uint32_t Cand = F.Ex; // at plane Ps: every existing child is a candidate
            uint32_t QLo, QHi;
            V6Events(F, false, &QLo, &QHi);
            for (int S = 0; S <= Last;)
            { /* one step, or a run of empty masks in one context (s >= 3, up to the next child's plane) */
              const int B = F.Ps - S;
              const uint32_t New = ((F.Pl >> B) & 1u) ? V6Pop(QLo, QHi) : 0u;
              int Ln = 1;
              if (S >= 3 && !New)
              {
                const uint32_t Below = F.Pl & ((1u << B) - 1u);
                const int En = Below ? 31 - __clz(Below) : -1;
                Ln = min(Last, F.Ps - En - 1) - S + 1;
              }
              const int Key = V6KeyCN(*Tb, F, S, JRf, Cand, New);
              Cand &= ~New;
              if (Key >= 0)
              {
                const uint32_t Sh = 16u * uint32_t(Key & 1);
                const uint32_t Old = atomicAdd(&Hw[Key >> 1], uint32_t(Ln) << Sh);
                if (((Old >> Sh) & 0xFFFFu) + uint32_t(Ln) > 0xFFFFu)
                { // the counter wrapped: 65536 to the global count (a low counter's carry leaves the high one)
                  if (!Sh)
                    atomicSub(&Hw[Key >> 1], 1u << 16);
                  atomicAdd(&Hist[Key], 65536u);
                }
              }
              S += Ln;
            }
          }
        }
        Run += Cnt;
      };
      for (int N0 = 0; N0 < ND; N0 += 32)
      {
        const int N = N0 + Lane;
        const int Ep = N < ND ? (D == 0 ? E - 1 : int(Vd[N])) : -1;
        const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Ep >= 0);
        if (Ep >= 0)
          Qw[Qn + __popc(Bm & LtM)] = (N << 8) | Ep;
        Qn += __popc(Bm);
        __syncwarp();
        if (Qn >= 32)
        {
          Frame(32);
          const int Rest = Lane < Qn - 32 ? Qw[32 + Lane] : 0;
          __syncwarp();
          if (Lane < Qn - 32)
            Qw[Lane] = Rest;
          Qn -= 32;
          __syncwarp();
        }
      }
      if (Qn)
        Frame(Qn);
      __syncwarp();
    }
  }
  if (!Hist)
    return;
  __syncthreads();
  for (int I = threadIdx.x; I < V6HistWords; I += blockDim.x)
  {
    const uint32_t W = Hw[I];
    if (W & 0xFFFFu)
      atomicAdd(&Hist[2 * I], W & 0xFFFFu);
    if (W >> 16)
      atomicAdd(&Hist[2 * I + 1], W >> 16);
  }
}

/* encoder model, one warp per context: the stored table (normalized 12-bit frequencies, KNormFreq's rule) or the
default model (Prior, + patches: the symbols it lacks get frequency 1, taken from its most frequent symbol), whichever
codes the context's symbols with fewer bits (tables included). Out: the chosen frequencies (Fq, 256 per context), the
choice (Pres: 0 absent, 1 default, 2 stored), the KRansEncR6 entries by compact key, the serialized bits (Len). */
__global__ void __launch_bounds__(32)
KNormFreq6(const unsigned* Hist, const uint16_t* Prior, uint16_t* Fq, uint8_t* Pres, uint4* ETab, uint32_t* Len,
           int UsePrior)
{
  const int Cx = blockIdx.x, Lane = threadIdx.x;
  const int KB = v6::HKeyBase(Cx);
  uint16_t* Fo = Fq + size_t(Cx) * 256;
  if (KB < 0)
  { // never occurs: not serialized
    if (Lane == 0)
    {
      Pres[Cx] = 0;
      Len[Cx] = 0;
    }
    return;
  }
  const int N = 1 << v6::CtxBits(Cx);
  unsigned C[8];
  int F[8], Fd[8];
  uint64_t Tot = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    C[K] = Sy < N ? Hist[KB + Sy] : 0u;
    Fd[K] = (Sy < N && UsePrior) ? int(Prior[KB + Sy]) : 0;
    Tot += C[K];
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
    Tot += __shfl_xor_sync(0xFFFFFFFFu, Tot, D);
  if (!Tot)
  {
    if (Lane == 0)
    {
      Pres[Cx] = 0;
      Len[Cx] = 1;
    }
    return;
  }
  /* the stored table */
  int Sum = 0;
  uint64_t BigKey = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    F[K] = C[K] ? int(max(uint64_t(1), (uint64_t(C[K]) * (1u << RansQ) + Tot / 2) / Tot)) : 0;
    Sum += F[K];
    if (Sy < N)
      BigKey = max(BigKey, (uint64_t(C[K]) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(Sy)));
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    Sum += __shfl_xor_sync(0xFFFFFFFFu, Sum, D);
    BigKey = max(BigKey, __shfl_xor_sync(0xFFFFFFFFu, BigKey, D));
  }
  while (Sum > (1 << RansQ))
  {
    uint32_t Key = 0;
#pragma unroll
    for (int K = 0; K < 8; ++K)
      if (F[K] > 1)
        Key = max(Key, (uint32_t(F[K]) << 16) | (0xFFFFu - uint32_t(Lane + 32 * K)));
#pragma unroll
    for (int D = 16; D > 0; D >>= 1)
      Key = max(Key, __shfl_xor_sync(0xFFFFFFFFu, Key, D));
    const int Bs = int(0xFFFFu - (Key & 0xFFFFu)), Fb = int(Key >> 16);
    const int Take = min(Sum - (1 << RansQ), Fb - 1);
#pragma unroll
    for (int K = 0; K < 8; ++K)
      if (Lane + 32 * K == Bs)
        F[K] -= Take;
    Sum -= Take;
  }
  const int Big = int(0xFFFFFFFFu - uint32_t(BigKey & 0xFFFFFFFFu));
#pragma unroll
  for (int K = 0; K < 8; ++K)
    if (Lane + 32 * K == Big)
      F[K] += (1 << RansQ) - Sum;
  /* the default model, patched: its most frequent symbol (the first if tied) gives up one per missing symbol */
  int NPatch = 0;
  uint32_t DBig = 0; // (frequency << 16) | (0xFFFF - symbol)
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    NPatch += (C[K] && !Fd[K]) ? 1 : 0;
    DBig = max(DBig, (uint32_t(Fd[K]) << 16) | (0xFFFFu - uint32_t(Lane + 32 * K)));
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    NPatch += __shfl_xor_sync(0xFFFFFFFFu, NPatch, D);
    DBig = max(DBig, __shfl_xor_sync(0xFFFFFFFFu, DBig, D));
  }
  const int DBs = int(0xFFFFu - (DBig & 0xFFFFu)), DBf = int(DBig >> 16);
  const bool DefOk = UsePrior && DBf > NPatch;
  /* the costs (bits): symbols + tables */
  float BitsS = 0.f, BitsD = 0.f;
  int LenS = 0, LenD = 0, Nz = 0, Prev = -1, PrevP = -1;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    int Fdk = (C[K] && !Fd[K]) ? 1 : Fd[K];
    if (Sy == DBs)
      Fdk -= NPatch;
    Fd[K] = Fdk;
    if (C[K])
    {
      BitsS += float(C[K]) * (float(RansQ) - __log2f(float(F[K])));
      BitsD += float(C[K]) * (float(RansQ) - __log2f(float(max(Fdk, 1))));
    }
    const unsigned M = __ballot_sync(0xFFFFFFFFu, F[K] != 0);
    const uint32_t Below = M & ((1u << Lane) - 1u);
    const int Pv = Below ? 32 * K + (31 - __clz(Below)) : Prev;
    int Lb = F[K] ? GammaLen(uint32_t(Sy - Pv)) + GammaLen(uint32_t(F[K])) : 0;
    const bool Pt = C[K] && !(UsePrior ? Prior[KB + Sy] : 0);
    const unsigned MP = __ballot_sync(0xFFFFFFFFu, Pt);
    const uint32_t BelowP = MP & ((1u << Lane) - 1u);
    const int PvP = BelowP ? 32 * K + (31 - __clz(BelowP)) : PrevP;
    int Lp = Pt ? GammaLen(uint32_t(Sy - PvP)) : 0;
#pragma unroll
    for (int D = 16; D > 0; D >>= 1)
    {
      Lb += __shfl_xor_sync(0xFFFFFFFFu, Lb, D);
      Lp += __shfl_xor_sync(0xFFFFFFFFu, Lp, D);
    }
    LenS += Lb;
    LenD += Lp;
    Nz += __popc(M);
    if (M)
      Prev = 32 * K + (31 - __clz(M));
    if (MP)
      PrevP = 32 * K + (31 - __clz(MP));
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    BitsS += __shfl_xor_sync(0xFFFFFFFFu, BitsS, D);
    BitsD += __shfl_xor_sync(0xFFFFFFFFu, BitsD, D);
  }
  LenS += 2 + GammaLen(uint32_t(Nz));
  LenD += 2 + GammaLen(uint32_t(NPatch + 1));
  const bool UseD = DefOk && BitsD + float(LenD) <= BitsS + float(LenS);
  if (Lane == 0)
  {
    Pres[Cx] = UseD ? 1 : 2;
    Len[Cx] = uint32_t(UseD ? LenD : LenS);
  }
  int Acc = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Fk = UseD ? Fd[K] : F[K];
    int Tk;
    const int Ex = WarpExcl(Fk, &Tk);
    const int Sy = Lane + 32 * K;
    Fo[Sy] = uint16_t(Fk);
    if (Fk && C[K])
    {
      const uint32_t Fu = uint32_t(Fk);
      const int L = Fu > 1 ? 32 - __clz(Fu - 1) : 0;
      const uint32_t Mg = uint32_t(((uint64_t(1) << 32) * ((uint64_t(1) << L) - Fu)) / Fu + 1);
      ETab[KB + Sy] = make_uint4(Mg, (Fu << (32 - RansQ)) - 1u, uint32_t(Acc + Ex),
                                 ((1u << RansQ) - Fu) | (uint32_t(min(L, 1)) << 16) | (uint32_t(max(L - 1, 0)) << 24));
    }
    Acc += Tk;
  }
}

/* the tables' offsets (exclusive scan of the lengths), the zeroed output words, the size in bytes (-1: overflow).
One block. */
__global__ void __launch_bounds__(1024)
KTabScan6(const uint32_t* Len, uint64_t* Off, uint32_t* Out, int TabCapWords, int* Bytes)
{
  __shared__ uint64_t Sm64[32];
  __shared__ uint64_t STot;
  uint64_t Carry = 0;
  for (int I0 = 0; I0 < v6::NCtx; I0 += blockDim.x)
  {
    const int I = I0 + threadIdx.x;
    const uint64_t V = I < v6::NCtx ? uint64_t(Len[I]) : 0;
    uint64_t Tt;
    const uint64_t E = BlockExcl64(V, &Tt, Sm64);
    if (I < v6::NCtx)
      Off[I] = Carry + E;
    Carry += Tt;
  }
  if (threadIdx.x == 0)
    STot = Carry;
  __syncthreads();
  const uint64_t Total = STot;
  const uint64_t NeedW = (Total + 31) / 32 + 1;
  const int NWords = NeedW < uint64_t(TabCapWords) ? int(NeedW) : TabCapWords;
  for (int I = threadIdx.x; I < NWords; I += blockDim.x)
    Out[I] = 0;
  if (threadIdx.x == 0)
    *Bytes = NeedW <= uint64_t(TabCapWords) ? int((Total + 7) / 8) : -1;
}

/* one warp per context: its table at Off (idx2V6.h: presence bit, stored / default bit, then the patches or the
table) */
__global__ void __launch_bounds__(256)
KTabWrite6(const uint16_t* Fq, const uint8_t* Pres, const uint64_t* Off, uint32_t* Out, const int* Bytes,
           const uint16_t* Prior)
{
  const int Cx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), Lane = threadIdx.x & 31;
  const int KB = Cx < v6::NCtx ? v6::HKeyBase(Cx) : -1;
  if (Cx >= v6::NCtx || *Bytes < 0 || KB < 0 || !Pres[Cx])
    return;
  const uint64_t P0 = Off[Cx];
  const bool Def = Pres[Cx] == 1;
  if (Lane == 0)
    OrBits(Out, P0, Def ? 1u : 3u, 2); // present, then stored (1) / default (0)
  const uint16_t* Fo = Fq + size_t(Cx) * 256;
  const int N = 1 << v6::CtxBits(Cx);
  uint32_t M[8];
  int Nz = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = 32 * K + Lane;
    const bool On = Def ? (Sy < N && Fo[Sy] && !Prior[KB + Sy]) : Fo[Sy] != 0;
    M[K] = __ballot_sync(0xFFFFFFFFu, On);
    Nz += __popc(M[K]);
  }
  uint64_t Pos = 2;
  const uint32_t Hd = Def ? uint32_t(Nz + 1) : uint32_t(Nz);
  const int Lz = GammaLen(Hd);
  if (Lane == 0)
    OrBits(Out, P0 + Pos, GammaCode(Hd), Lz);
  Pos += uint64_t(Lz);
  int Prev = -1;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = 32 * K + Lane;
    const bool On = (M[K] >> Lane) & 1u;
    const uint32_t Below = M[K] & ((1u << Lane) - 1u);
    const int Pv = Below ? 32 * K + (31 - __clz(Below)) : Prev;
    const uint32_t Gp = uint32_t(Sy - Pv), F = Fo[Sy];
    const int L1 = On ? GammaLen(Gp) : 0, L2 = (On && !Def) ? GammaLen(F) : 0;
    int Tl;
    const int Ex = WarpExcl(L1 + L2, &Tl);
    if (On)
    {
      OrBits(Out, P0 + Pos + uint64_t(Ex), GammaCode(Gp), L1);
      if (!Def)
        OrBits(Out, P0 + Pos + uint64_t(Ex + L1), GammaCode(F), L2);
    }
    Pos += uint64_t(Tl);
    if (M[K])
      Prev = 32 * K + (31 - __clz(M[K]));
  }
}

/* whether a context can occur (the model serializes only these) */
__host__ __device__ __forceinline__ bool
V6CtxPossible(int Cx)
{
  return v6::HKeyBase(Cx) >= 0;
}

/* the previous round of a warp, backwards ((depth, round); depth -1: none). NfL: lane d holds the warp's frames at
depth d */
__device__ __forceinline__ int2
V6PrevRound(int2 P, int NfL)
{
  if (P.y > 0)
    return make_int2(P.x, P.y - 1);
  for (int Dd = P.x - 1; Dd >= 0; --Dd)
  {
    const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, Dd);
    if (Nf)
      return make_int2(Dd, (Nf - 1) >> 5);
  }
  return make_int2(-1, 0);
}

/* the key of step S (warp-uniform S: the branches on S do not diverge). For S <= Last the candidates are never empty
(they only shrink as the plane falls, and the last step has some): a symbol unless implied at S = 0. */
__device__ __forceinline__ int
V6KeyS(const v6_bits& Tb, int S, int Last, bool JRf, uint32_t Cand, uint32_t New, uint32_t Ex, uint32_t Ref, int KB0,
       int KB1, int KBJ)
{
  const int NCand = __popc(Cand);
  const uint32_t V = V6Pext8(Tb, Cand, New);
  int K;
  if (S >= 2)
    K = KB1 + (S >= 3 ? 2 : 1) * (v6::NHc * v6::NPsb * 254) + (1 << NCand) + int(V);
  else if (S == 1 && JRf)
    K = KBJ + NCand * (v6::NPsb * 256) + int(V | (V6Pext8(Tb, Ex & ~Cand, Ref) << NCand));
  else
    K = (S == 0 ? KB0 : KB1) + (1 << NCand) + int(V);
  return (S <= Last && !(S == 0 && NCand == 1)) ? K : -1;
}

/* rANS encoder over the records (KRansEncR's order: a warp's rounds from the deepest depth and the last round
backwards; within a round the steps from the last, every lane coding its frame's symbol of that step). Backwards the
plane B = Ps - S rises: Cand(B) = Cand(B - 1) | New(B), the children's masks popped from a queue in plane order. The
records are loaded two rounds ahead, the table entries two steps ahead. */
__global__ void __launch_bounds__(128)
KRansEncR6(bfs_args B, const uint4* ETab, uint16_t* Words, uint32_t* NWords, uint32_t* States, const uint32_t* GS,
           int NDepth, const uint64_t* Rec, int JR, const uint8_t* Px64)
{
  __shared__ v6_bits Tb;
  V6BitsInit(&Tb);
  __syncthreads();
  (void)Px64;
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
  const long long C0 = clock64();
  const int U0 = B.WarpU[Wp], U1 = B.WarpU[Wp + 1];
  const uint64_t S1 = ChainSym(B.Base, B.Tot, B.NU, U1);
  uint16_t* WP = Words + S1;
  uint32_t X = 0x80000000u | GetRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, 31);
  const uint32_t BaseL = Lane < NDepth ? GS[int64_t(Lane) * B.NU + U0] : 0;
  const int NfL = Lane < NDepth ? int(GS[int64_t(Lane) * B.NU + U1] - BaseL) : 0;
  int2 Pa = V6PrevRound(make_int2(NDepth, 0), NfL);
  int2 Pb = Pa.x >= 0 ? V6PrevRound(Pa, NfL) : make_int2(-1, 0);
  uint64_t RecA = 0, RecB = 0;
  bool HasA = false, HasB = false;
  if (Pa.x >= 0)
  {
    const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, Pa.x);
    const uint32_t Bs = __shfl_sync(0xFFFFFFFFu, BaseL, Pa.x);
    HasA = 32 * Pa.y + Lane < Nf;
    RecA = HasA ? __ldg(&Rec[uint64_t(Bs) + 32 * Pa.y + Lane]) : 0;
  }
  if (Pb.x >= 0)
  {
    const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, Pb.x);
    const uint32_t Bs = __shfl_sync(0xFFFFFFFFu, BaseL, Pb.x);
    HasB = 32 * Pb.y + Lane < Nf;
    RecB = HasB ? __ldg(&Rec[uint64_t(Bs) + 32 * Pb.y + Lane]) : 0;
  }
  unsigned long long NStepW = 0, NRound = 0; // (debug: IDX2GPU_WARPSTAT)
  while (Pa.x >= 0)
  {
    const int2 Pc = Pb.x >= 0 ? V6PrevRound(Pb, NfL) : make_int2(-1, 0);
    uint64_t RecC = 0;
    bool HasC = false;
    if (Pc.x >= 0)
    { // two rounds ahead
      const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, Pc.x);
      const uint32_t Bs = __shfl_sync(0xFFFFFFFFu, BaseL, Pc.x);
      HasC = 32 * Pc.y + Lane < Nf;
      RecC = HasC ? __ldg(&Rec[uint64_t(Bs) + 32 * Pc.y + Lane]) : 0;
    }
    const v6_frame F = V6UnpackRec(RecA);
    const int Last = HasA ? V6Last(F, JR != 0) : -1;
    const int MaxL = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(Last + 1))) - 1;
    NStepW += unsigned(MaxL + 1);
    ++NRound;
    if (MaxL >= 0)
    {
      const bool JRf = JR && F.Hc == 0;
      const uint32_t Pl = F.Pl, Ex = F.Ex, Ref = F.Ref;
      const int KB0 = F.KB0, KB1 = F.KB1, KBJ = F.KBJ;
      int Bp = F.Ps - MaxL;
      uint32_t QLo, QHi; // the masks of the planes >= Bp, ascending
      V6Events(F, true, &QLo, &QHi);
      if (Bp > 0)
      {
        const int Sk = __popc(Pl & ((1u << Bp) - 1u)); // planes below Bp
        if (Sk >= 8)
          QLo = QHi = 0;
        else if (Sk >= 4)
        {
          QLo = QHi >> (8 * (Sk - 4));
          QHi = 0;
        }
        else if (Sk)
        {
          QLo = __funnelshift_r(QLo, QHi, 8 * Sk);
          QHi >>= 8 * Sk;
        }
      }
      uint32_t New = (Bp >= 0 && ((Pl >> Bp) & 1u)) ? V6Pop(QLo, QHi) : 0u;
      uint32_t Cand; // the existing children not significant above Bp: not in the queue's remaining masks
      {
        uint32_t A = QLo | QHi;
        A |= A >> 16;
        A |= A >> 8;
        Cand = Ex & ~(A & 0xFFu);
      }
      int Key = V6KeyS(Tb, MaxL, Last, JRf, Cand, New, Ex, Ref, KB0, KB1, KBJ);
      uint4 E = __ldg(&ETab[max(Key, 0)]);
      int Key1 = -1;
      uint4 E1 = make_uint4(0, 0, 0, 0);
      if (MaxL >= 1)
      {
        ++Bp;
        New = (Bp >= 0 && ((Pl >> Bp) & 1u)) ? V6Pop(QLo, QHi) : 0u;
        Cand |= New;
        Key1 = V6KeyS(Tb, MaxL - 1, Last, JRf, Cand, New, Ex, Ref, KB0, KB1, KBJ);
        E1 = __ldg(&ETab[max(Key1, 0)]);
      }
      for (int S = MaxL; S >= 2; --S)
      {
        ++Bp;
        New = (Bp >= 0 && ((Pl >> Bp) & 1u)) ? V6Pop(QLo, QHi) : 0u;
        Cand |= New;
        const int Key2 = V6KeyS(Tb, S - 2, Last, JRf, Cand, New, Ex, Ref, KB0, KB1, KBJ);
        const uint4 E2 = __ldg(&ETab[max(Key2, 0)]);
        RansStepE(Key >= 0, E, X, WP, LtM);
        Key = Key1;
        E = E1;
        Key1 = Key2;
        E1 = E2;
      }
      if (MaxL >= 1)
      {
        RansStepE(Key >= 0, E, X, WP, LtM); // step 1
        RansStepE(Key1 >= 0, E1, X, WP, LtM); // step 0
      }
      else
        RansStepE(Key >= 0, E, X, WP, LtM);
    }
    Pa = Pb;
    HasA = HasB;
    RecA = RecB;
    Pb = Pc;
    HasB = HasC;
    RecB = RecC;
  }
  States[int64_t(Wp) * 32 + Lane] = X;
  int SbT;
  WarpExcl(31 - __clz(X), &SbT);
  if (Lane == 0)
  {
    NWords[Wp] = uint32_t((Words + S1) - WP);
    B.NSteps[Wp] = uint32_t(SbT);
    if (B.Dbg)
    {
      B.Dbg[int64_t(Wp) * 3 + 1] = (unsigned long long)(clock64() - C0);
      B.Dbg[int64_t(Wp) * 3] = NStepW | (NRound << 32);
    }
  }
}

/* decoder tables (packed: the contexts present in the stream): per context Off = cumulative offset (16 bits) | LUT
offset << 16; LUT: 2^LB buckets per context (LB = min(bits + 1, 7)): the first symbol whose range reaches the bucket */
__host__ __device__ __forceinline__ int
V6LutBits(int Cx)
{
  const int B = v6::CtxBits(Cx) + 1;
  return B < 7 ? B : 7;
}

struct v6_dec_tabs
{
  const uint32_t* Off;  // [NCtx]
  const uint16_t* Cum;  // packed
  const uint8_t* Lut;   // packed
  int CumN, LutN;       // entries
  int InShared;         // copied to shared memory by KBfs6
};

/* decoder: KBfs<true> with v6 frames (one step per plane; see idx2V6.h) */
__global__ void __launch_bounds__(1024)
KBfs6(bfs_args B, v6_dec_tabs Tb, int JR)
{
  extern __shared__ uint32_t SmemW6[];
  const uint32_t* Off = Tb.Off;
  const uint16_t* Cm = Tb.Cum;
  const uint8_t* Lut = Tb.Lut;
  uint8_t* Sp = (uint8_t*)SmemW6;
  v6_bits* Bt = (v6_bits*)Sp;
  V6BitsInit(Bt);
  Sp += V6Pad16(sizeof(v6_bits));
  if (Tb.InShared)
  {
    uint32_t* O = (uint32_t*)Sp;
    for (int I = threadIdx.x; I < v6::NCtx; I += blockDim.x)
      O[I] = Tb.Off[I];
    Off = O;
    Sp += V6Pad16(v6::NCtx * 4);
    uint16_t* C = (uint16_t*)Sp;
    for (int I = threadIdx.x; I < (Tb.CumN + 1) / 2; I += blockDim.x)
      ((uint32_t*)C)[I] = ((const uint32_t*)Tb.Cum)[I];
    Cm = C;
    Sp += V6Pad16(size_t((Tb.CumN + 1) / 2) * 4);
    uint8_t* L = Sp;
    for (int I = threadIdx.x; I < (Tb.LutN + 3) / 4; I += blockDim.x)
      ((uint32_t*)L)[I] = ((const uint32_t*)Tb.Lut)[I];
    Lut = L;
    Sp += V6Pad16(size_t((Tb.LutN + 3) / 4) * 4);
  }
  tree_desc* Trees = (tree_desc*)Sp;
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  __syncthreads();
  const v6_bits& Tbits = *Bt;
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
  const long long C0 = clock64();
  const int U0 = B.WarpU[Wp], U1 = B.WarpU[Wp + 1];
  uint64_t* FA = B.Front + int64_t(U0) * B.MaxFr;
  uint64_t* FB = B.Front + int64_t(B.NU) * B.MaxFr + int64_t(U0) * B.MaxFr;
  uint32_t X = 0, W0 = 0, W1 = 0, W2 = 0;
  int Ptr = 0, WB = 0, NWd = 0;
  const uint16_t* Wd16 = nullptr;
  {
    const uint8_t* Sg = B.Region + B.SegOff[Wp];
    const int Lb = 17 + ((Sg[Lane >> 1] >> (4 * (Lane & 1))) & 15);
    int SbT;
    const int SbO = WarpExcl(Lb - 1, &SbT);
    X = (1u << (Lb - 1)) | GetRun((const uint32_t*)(Sg + 16), uint64_t(SbO), Lb - 1);
    const int Hb = 16 + (SbT + 31) / 32 * 4;
    Wd16 = (const uint16_t*)(Sg + Hb);
    NWd = int((B.SegOff[Wp + 1] - B.SegOff[Wp] - Hb) / 2);
    W0 = Lane < NWd ? Wd16[Lane] : 0u;
    W1 = 32 + Lane < NWd ? Wd16[32 + Lane] : 0u;
    W2 = 64 + Lane < NWd ? Wd16[64 + Lane] : 0u;
  }
  /* one warp step: the active lanes decode a symbol of context Cx */
  auto Step = [&](bool Act, int Cx) -> uint32_t {
    uint32_t S = 0;
    if (Act)
    {
      const uint32_t Slot = X & ((1u << RansQ) - 1u);
      const uint32_t O = Off[Cx];
      const uint16_t* Cc = Cm + (O & 0xFFFFu);
      const int Lb = V6LutBits(Cx);
      S = Lut[(O >> 16) + (Slot >> (RansQ - Lb))];
      while (Cc[S + 1] <= Slot)
        ++S;
      X = (uint32_t(Cc[S + 1]) - Cc[S]) * (X >> RansQ) + Slot - Cc[S];
    }
    const bool Need = Act && X < uint32_t(RansL);
    const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Need);
    const int Idx = Ptr - WB + __popc(Bm & LtM);
    const uint32_t V0 = __shfl_sync(0xFFFFFFFFu, W0, Idx & 31), V1 = __shfl_sync(0xFFFFFFFFu, W1, Idx & 31);
    if (Need)
      X = (X << 16) | (Idx < 32 ? V0 : V1);
    Ptr += __popc(Bm);
    if (Ptr - WB >= 32)
    {
      W0 = W1;
      W1 = W2;
      W2 = WB + 96 + Lane < NWd ? Wd16[WB + 96 + Lane] : 0u;
      WB += 32;
    }
    return S;
  };
  /* depth 0: the roots of the non-empty units */
  int NF = 0;
  for (int R = U0; R < U1; R += 32)
  {
    const int U = R + Lane;
    int E = 0;
    if (U < U1)
    {
      E = B.Exps[U];
      if (E && Trees[B.UI[U].Tree].Height < 1)
        E = 0;
    }
    const unsigned M = __ballot_sync(0xFFFFFFFFu, E != 0);
    if (E)
      FA[NF + __popc(M & LtM)] = (uint64_t(uint32_t(U)) << 32) | uint64_t(E - 1);
    NF += __popc(M);
  }
  for (int D = 0; NF > 0; ++D)
  {
    int NN = 0;
    uint64_t Fn = Lane < NF ? FA[Lane] : 0;
    uinfo Un = {};
    if (Lane < NF)
      Un = B.UI[int(Fn >> 32)];
    for (int R = 0; R < NF; R += 32)
    {
      const int I = R + Lane;
      const bool Has = I < NF;
      const uint64_t F = Fn;
      const uinfo Ui = Un;
      if (I + 32 < NF)
        Fn = FA[I + 32];
      const int U = int(F >> 32), Node = int((F >> 8) & 0xFFFFFu), Ep = int(F & 0xFF);
      int Nc = 0, H = 0, Hc = 0;
      uint32_t Ex = 0;
      int8_t* Pk = nullptr;
      if (Has)
      {
        const tree_desc& T = Trees[Ui.Tree];
        H = T.Height;
        Nc = T.NChildren[D];
        Hc = min(H - D - 1, 3);
        Pk = B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc;
        Ex = (1u << Nc) - 1u;
        if (!(Ui.Sb >> 30))
        {
          Ex = 0;
          const int Sx = Ui.Sb & 0x3FF, Sy = (Ui.Sb >> 10) & 0x3FF, Sz = (Ui.Sb >> 20) & 0x3FF;
          const int Nl = D + 1 >= H ? 1 : T.NodeLeaves[D + 1];
          for (int C = 0; C < Nc; ++C)
          {
            const uint32_t Pos = __ldg(&B.LeafPos[T.LeafPosBase + int64_t(Node * Nc + C) * Nl]);
            if (int(Pos & 0x3FF) < Sx && int((Pos >> 10) & 0x3FF) < Sy && int((Pos >> 20) & 0x3FF) < Sz)
              Ex |= 1u << C;
          }
        }
      }
      if (I + 32 < NF)
        Un = B.UI[int(Fn >> 32)];
      const bool JRf = JR && Has && D + 1 == H && Ep >= 1;
      const int Psb = v6::PlaneBucket(Ep);
      const int CxB = Hc * (v6::NS * v6::NCandV * v6::NPsb) + Psb; // MaskCtx(Hc, S, NCand, Psb) = CxB + (S' * 9 + NCand) * 6
      uint32_t KLo = 0xFFFFFFFFu, KHi = 0xFFFFFFFFu; // the children's bytes
      uint32_t Sig = 0, Cand = Ex;
      bool Done = !Has;
      for (int S = 0;; ++S)
      {
        const int Bp = Ep - S;
        const bool Joint = JRf && S == 1;
        if (!Done && (Bp < 0 || (!Cand && !Joint)))
          Done = true;
        if (!__any_sync(0xFFFFFFFFu, !Done))
          break;
        const int NCand = __popc(Cand);
        const bool Impl = !Done && S == 0 && NCand == 1;
        const bool Act = !Done && !Impl;
        const int Cx = Joint ? v6::JointCtx(NCand, Psb) : CxB + min(S, 3) * (v6::NCandV * v6::NPsb) + NCand * v6::NPsb;
        const uint32_t Sy = Step(Act, Cx);
        if (!Done && (Sy || Impl || Joint))
        {
          const uint32_t Newly = Impl ? Cand : V6Pdep8(Tbits, Cand, Sy);
          if (Joint)
          { // the leaves significant at Ep: bit Ep - 1 from the symbol (flags 0x40, value 0x20)
            const uint32_t Rf = V6Pdep8(Tbits, Sig, Sy >> NCand);
            KLo |= (Tbits.Spread[Sig & 15u] & 0x40404040u) | (Tbits.Spread[Rf & 15u] & 0x20202020u);
            KHi |= (Tbits.Spread[Sig >> 4] & 0x40404040u) | (Tbits.Spread[Rf >> 4] & 0x20202020u);
          }
          const uint32_t Bb = uint32_t(Bp) * 0x01010101u;
          const uint32_t MLo = Tbits.Spread[Newly & 15u], MHi = Tbits.Spread[Newly >> 4];
          KLo = (KLo & ~MLo) | (Bb & MLo);
          KHi = (KHi & ~MHi) | (Bb & MHi);
          Sig |= Newly;
          Cand &= ~Newly;
        }
      }
      if (Has)
      {
        if (Nc == 8)
          *(uint2*)Pk = make_uint2(KLo, KHi);
        else
          for (int C = 0; C < Nc; ++C)
            Pk[C] = int8_t((C < 4 ? KLo >> (8 * C) : KHi >> (8 * (C - 4))) & 0xFFu);
      }
      /* the next depth's frames: the significant internal children */
      const uint32_t Push = (Has && D + 1 < H) ? Sig : 0u;
      int Tn;
      int O = NN + WarpExcl(__popc(Push), &Tn);
      for (uint32_t M = Push; M; M &= M - 1)
      {
        const int C = __ffs(M) - 1;
        const uint32_t Pl = (C < 4 ? KLo >> (8 * C) : KHi >> (8 * (C - 4))) & 0xFFu;
        FB[O++] = (uint64_t(uint32_t(U)) << 32) | (uint64_t(Node * Nc + C) << 8) | uint64_t(Pl);
      }
      NN += Tn;
    }
    uint64_t* Tmp = FA;
    FA = FB;
    FB = Tmp;
    NF = NN;
  }
  PutRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, X & 0x7FFFFFFFu, 31);
  if (B.Dbg && Lane == 0)
    B.Dbg[int64_t(Wp) * 3 + 2] = (unsigned long long)(clock64() - C0);
}
