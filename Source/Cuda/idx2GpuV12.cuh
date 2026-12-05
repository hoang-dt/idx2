/* ------------------------------------------------------------------------------------------------
Progressive (v1.2) encoding on the GPU: the CPU format's bit plane streams (idx2BrickCoder.cpp EncNodeJ: joint
significance masks Huffman-coded per context, signs, refinement bits, joint first refinement) of the units that the
v5 pipeline leaves on the device (KEncode5 v5: node planes in DV, exponents, tails = sign + bits below the MSB).
A block per unit. Mode 0: count the masks of the model's sample (two halves); mode 1: the bits of every plane
stream; mode 2: the unit's record (EncodeSubbandV11's recorder format) with its plane streams. The plane streams are
coded plane by plane, the nodes in preorder (the order of EncNodeJ's depth-first traversal within each stream).
Included by idx2Gpu.cu (uses uinfo, tree_desc, GetRun, v6_bits / V6Pext8).
------------------------------------------------------------------------------------------------ */

namespace v12
{ /* the contexts of idx2BrickCoder.h (checked against it in idx2GpuV12.cpp) */
constexpr int SigNCtx = 8 * 8 * 9 * 6, SignNCtx = 8 * 3, RefJCtx0 = SigNCtx + SignNCtx, RefJNCtx = 9 * 6;
constexpr int NCtxAll = RefJCtx0 + RefJNCtx; // contexts (masks, signs, joint first refinement)
constexpr int NSym = 257;                    // symbols per context (256: escape)
constexpr int Esc = 256;
constexpr int MaxNI = 1024;                  // internal nodes of a unit (trees of <= 4096 leaves: 585)
__host__ __device__ __forceinline__ int SigCtx(int Hc, int R, int NCand, int Psb) { return ((Hc * 8 + R) * 9 + NCand) * 6 + Psb; }
__host__ __device__ __forceinline__ int SignCtx(int NNew, int Prev) { return SigNCtx + (NNew - 1) * 3 + Prev; }
__host__ __device__ __forceinline__ int RefJCtx(int NCand, int Psb) { return RefJCtx0 + NCand * 6 + Psb; }
} // namespace v12

struct v12_args
{
  const uinfo* UI;
  const uint8_t* Exps;
  const int8_t* V;
  const uint32_t* LeafPos;
  const tree_desc* Trees;
  const uint32_t* Scratch;  // KEncode5's tails
  const uint64_t* UnitBase; // a unit's first tail bit in Scratch
  const uint16_t* Pre;      // per tree: the internal nodes (index NodeBase[d] + j) in preorder
  const int* PreBase;       // per tree: offset in Pre
  int NU;
  int Cut;                  // the lowest coded plane (absolute)
  /* mode 0 */
  const uint8_t* SampleH;   // per unit: 0 not counted, 1 / 2 the half
  unsigned* Cnt;            // [2][NCtxAll][NSym]
  int CountJR, CountSigns;
  /* modes 1, 2: the model */
  const uint8_t* Has;       // [NCtxAll]
  const uint8_t* Len;       // [NCtxAll][NSym]
  const uint16_t* Code;     // [NCtxAll][NSym] (bit-reversed: the first bit is the LSB)
  int AnySign, JointRef;
  uint32_t* Bits;           // mode 1 out, mode 2 in: [unit][32] bits of plane group g (plane Ps - g)
  /* mode 2 */
  const uint64_t* RecOff;   // the unit's record in Rec
  uint8_t* Rec;
  const uint8_t* ULevel;
  const uint8_t* USb;
  const uint64_t* UBrick;   // linear brick index
};

__device__ __forceinline__ int
V12PlaneBucket(int Ep)
{
  return Ep <= 2 ? Ep : Ep <= 4 ? 3 : Ep <= 7 ? 4 : 5;
}

/* EmitMask: the mask's code (+ escape and raw mask), or raw bits (the last candidate implied at the node's top plane
when no earlier one is set) */
__device__ __forceinline__ void
V12EmitMask(const v12_args& A, int Ctx, uint32_t Mask, int Width, bool AtPs, uint64_t& Acc, int& NAcc)
{
  if (A.Has[Ctx])
  {
    const int L = A.Len[Ctx * v12::NSym + Mask];
    if (L)
    {
      Acc |= uint64_t(A.Code[Ctx * v12::NSym + Mask]) << NAcc;
      NAcc += L;
      return;
    }
    const int Le = A.Len[Ctx * v12::NSym + v12::Esc];
    Acc |= uint64_t(A.Code[Ctx * v12::NSym + v12::Esc]) << NAcc;
    NAcc += Le;
    Acc |= uint64_t(Mask) << NAcc;
    NAcc += Width;
    return;
  }
  const uint32_t Low = Mask & ((1u << (Width - 1)) - 1u);
  if (AtPs && !Low)
    NAcc += Width - 1; // (zeros: the last candidate is implied)
  else
  {
    Acc |= uint64_t(Mask) << NAcc;
    NAcc += Width;
  }
}

/* the unit's data in shared memory */
struct v12_unit
{
  uint32_t* Mg;   // [NL] leaf magnitudes
  uint32_t* Ng;   // [NL / 32 + 1] signs
  int8_t* Pl;     // [NI] internal node planes (relative to the cut)
  uint8_t* Ex;    // [NI] existing children (uncompacted)
  uint8_t* SigS;  // [NI] the children significant above the current plane (compacted, as EncNodeJ)
  uint8_t* LastS; // [NI] the sign of the group's last newly significant leaf (0 none, 1 +, 2 -)
};

/* one node's bits at plane B (and its state update); Count: the masks go to the counts instead */
template <bool Count>
__device__ __forceinline__ void
V12NodePlane(const v12_args& A, const v6_bits& Tb, const tree_desc& T, const v12_unit& Us, int N, int D, int J, int B,
             bool JR, bool CntSigns, unsigned* Cnt, uint64_t& Acc, int& NAcc, bool& Stop)
{
  const int Ps = Us.Pl[N];
  Stop = false;
  if (Ps < 0 || B > Ps)
    return;
  const int H = T.Height, Nc = T.NChildren[D];
  const bool Leaves = D + 1 == H;
  const uint32_t ExU = Us.Ex[N];
  const int Ne = __popc(ExU);
  const uint32_t All = (1u << Ne) - 1u;
  uint32_t Sig = Us.SigS[N];
  /* the children with bit B (leaves: bit B of the magnitude; internal: plane B), compacted over the existing ones */
  uint32_t BvU = 0, SgnU = 0;
  if (Leaves)
  {
    const int L0 = J * Nc;
    for (int C = 0; C < Nc; ++C)
    {
      BvU |= ((Us.Mg[L0 + C] >> B) & 1u) << C;
      SgnU |= ((Us.Ng[(L0 + C) >> 5] >> ((L0 + C) & 31)) & 1u) << C;
    }
  }
  else
  {
    const int C0 = T.NodeBase[D + 1] + J * Nc;
    for (int C = 0; C < Nc; ++C)
      BvU |= (Us.Pl[C0 + C] == B ? 1u : 0u) << C;
  }
  const uint32_t Bv = V6Pext8(Tb, ExU, BvU), SignBits = V6Pext8(Tb, ExU, SgnU);
  const bool Joint = JR && Leaves && B == Ps - 1;
  if (Sig == All && !Joint)
  {
    if (!Leaves || Count)
    {
      Stop = true;
      return;
    }
    Acc |= uint64_t(Bv) << NAcc; // refinement bits only
    NAcc += Ne;
    return;
  }
  const uint32_t Cand = All & ~Sig, Newly = Bv & Cand;
  const int NCand = __popc(Cand), Psb = V12PlaneBucket(Ps);
  uint32_t Mask = V6Pext8(Tb, Cand, Newly);
  int Ctx, Width = NCand;
  if (Joint)
  {
    Ctx = v12::RefJCtx(NCand, Psb);
    Mask |= V6Pext8(Tb, Sig, Bv) << NCand;
    Width += __popc(Sig);
  }
  else
    Ctx = v12::SigCtx(min(H - (D + 1), 7), min(Ps - B, 7), NCand, Psb);
  int LastSign = Us.LastS[N];
  if constexpr (Count)
  {
    atomicAdd(&Cnt[Ctx * v12::NSym + Mask], 1u);
    if (Leaves && Newly && CntSigns)
      atomicAdd(&Cnt[v12::SignCtx(__popc(Newly), LastSign) * v12::NSym + V6Pext8(Tb, Newly, SignBits)], 1u);
  }
  else
  {
    V12EmitMask(A, Ctx, Mask, Width, B == Ps, Acc, NAcc);
    if (Leaves)
    {
      if (Newly)
      {
        const int Nn = __popc(Newly);
        const uint32_t Sm = V6Pext8(Tb, Newly, SignBits);
        if (A.AnySign)
          V12EmitMask(A, v12::SignCtx(Nn, LastSign), Sm, Nn, false, Acc, NAcc);
        else
        {
          Acc |= uint64_t(Sm) << NAcc;
          NAcc += Nn;
        }
      }
      if (Sig && !Joint)
      {
        Acc |= uint64_t(V6Pext8(Tb, Sig, Bv)) << NAcc;
        NAcc += __popc(Sig);
      }
    }
  }
  if (Leaves && Newly && (Count || A.AnySign))
    LastSign = ((SignBits >> (31 - __clz(Newly))) & 1u) ? 2 : 1;
  Us.LastS[N] = uint8_t(LastSign);
  Us.SigS[N] = uint8_t(Sig | Newly);
}

/* the depth and index of internal node N */
__device__ __forceinline__ int
V12Depth(const tree_desc& T, int N)
{
  int D = 0;
  while (D + 1 < T.Height && N >= T.NodeBase[D + 1])
    ++D;
  return D;
}

template <int Mode>
__global__ void __launch_bounds__(128)
KCode12(v12_args A)
{
  constexpr int BS = 128;
  const int U = blockIdx.x, Tid = threadIdx.x;
  if (Mode == 0 && !A.SampleH[U])
    return;
  extern __shared__ uint32_t Sm12[];
  __shared__ v6_bits Tb;
  __shared__ int Scan[BS + 1];
  V6BitsInit(&Tb);
  const int E = A.Exps[U];
  const uinfo Ui = A.UI[U];
  const tree_desc& T = A.Trees[Ui.Tree];
  const int H = T.Height, NL = T.NLeaves, NI = H > 0 ? T.NodeBase[H] : 0, P = E - 1;
  uint8_t* RecU = Mode == 2 ? A.Rec + A.RecOff[U] : nullptr;
  if (Mode == 2 && Tid == 0)
  { /* the record header: level, subband, brick, exponent, groups, top key (PlaneKey with 1 plane per chunk) */
    RecU[0] = A.ULevel[U];
    RecU[1] = A.USb[U];
    const uint64_t Br = A.UBrick[U];
    for (int K = 0; K < 8; ++K)
      RecU[2 + K] = uint8_t(Br >> (8 * K));
    RecU[10] = uint8_t(E);
    RecU[11] = 0;
    RecU[12] = uint8_t(E ? P + 1 : 0);
    const int Tk = E ? A.Cut + P + 1024 : 0;
    RecU[13] = uint8_t(Tk & 0xFF);
    RecU[14] = uint8_t((Tk >> 8) & 0xFF);
  }
  if (!E)
    return;
  /* shared memory: Mg [NL] | Ng [NL / 32 + 1] | Pl, Ex, SigS, LastS [NI each] | staging words */
  v12_unit Us;
  Us.Mg = Sm12;
  Us.Ng = Us.Mg + NL;
  Us.Pl = (int8_t*)(Us.Ng + NL / 32 + 1);
  Us.Ex = (uint8_t*)(Us.Pl + NI);
  Us.SigS = Us.Ex + NI;
  Us.LastS = Us.SigS + NI;
  uint32_t* Stage = (uint32_t*)(((uintptr_t)(Us.LastS + NI) + 15) & ~uintptr_t(15));
  const int8_t* Vu = A.V + Ui.NodeOff;
  /* leaf planes and tails: magnitudes and signs (the tails of the significant leaves in leaf order) */
  constexpr int LPT12 = 32;
  for (int I = Tid; I <= NL / 32; I += BS)
    Us.Ng[I] = 0;
  int Lb[LPT12];
  int Cnt = 0;
#pragma unroll
  for (int K = 0; K < LPT12; ++K)
  {
    const int I = Tid * LPT12 + K;
    int Lv = -1;
    if (H == 0)
      Lv = I == 0 ? P : -1;
    else if (I < NL)
      Lv = int(Vu[T.VBase[H] + I]);
    Lb[K] = Lv;
    Cnt += Lv >= 0 ? 1 + Lv : 0;
  }
  Scan[Tid] = Cnt;
  __syncthreads();
  if (Tid == 0)
  {
    int S = 0;
    for (int I = 0; I < BS; ++I)
    {
      const int V = Scan[I];
      Scan[I] = S;
      S += V;
    }
  }
  __syncthreads();
  {
    uint64_t Pos = A.UnitBase[U] + uint64_t(Scan[Tid]);
#pragma unroll
    for (int K = 0; K < LPT12; ++K)
    {
      const int I = Tid * LPT12 + K;
      if (I >= NL)
        break;
      uint32_t M = 0;
      if (Lb[K] >= 0)
      {
        const uint32_t R = GetRun(A.Scratch, Pos, 1 + Lb[K]);
        Pos += uint64_t(1 + Lb[K]);
        M = (1u << Lb[K]) | (Lb[K] ? (R >> 1) & ((1u << Lb[K]) - 1u) : 0u);
        if (R & 1u)
          atomicOr(&Us.Ng[I >> 5], 1u << (I & 31));
      }
      Us.Mg[I] = M;
    }
  }
  /* internal nodes: planes, existing children */
  const bool Full = (Ui.Sb >> 30) & 1u;
  const int Sx = Ui.Sb & 0x3FF, Sy = (Ui.Sb >> 10) & 0x3FF, Sz = (Ui.Sb >> 20) & 0x3FF;
  for (int N = Tid; N < NI; N += BS)
  {
    const int D = V12Depth(T, N), J = N - T.NodeBase[D];
    Us.Pl[N] = Vu[T.VBase[D] + J];
    const int Nc = T.NChildren[D];
    uint32_t Ex = (1u << Nc) - 1u;
    if (!Full)
    {
      Ex = 0;
      const int Nl = D + 1 >= H ? 1 : T.NodeLeaves[D + 1];
      for (int C = 0; C < Nc; ++C)
      {
        const uint32_t Pos = __ldg(&A.LeafPos[T.LeafPosBase + int64_t(J * Nc + C) * Nl]);
        if (int(Pos & 0x3FF) < Sx && int((Pos >> 10) & 0x3FF) < Sy && int((Pos >> 20) & 0x3FF) < Sz)
          Ex |= 1u << C;
      }
    }
    Us.Ex[N] = uint8_t(Ex);
    Us.SigS[N] = 0;
    Us.LastS[N] = 0;
  }
  __syncthreads();
  if constexpr (Mode == 0)
  { /* count: a thread per node, its planes in order */
    unsigned* Cnt = A.Cnt + size_t(A.SampleH[U] - 1) * v12::NCtxAll * v12::NSym;
    for (int N = Tid; N < NI; N += BS)
    {
      const int D = V12Depth(T, N), J = N - T.NodeBase[D];
      const int Ps = Us.Pl[N];
      for (int B = Ps; B >= 0; --B)
      {
        uint64_t Acc = 0;
        int NAcc = 0;
        bool Stop;
        V12NodePlane<true>(A, Tb, T, Us, N, D, J, B, A.CountJR != 0, A.CountSigns != 0, Cnt, Acc, NAcc, Stop);
        if (Stop)
          break;
      }
    }
    return;
  }
  else
  {
    /* code plane by plane: a thread per contiguous range of the preorder, bits scanned, written to the stage */
    const uint16_t* Pre = A.Pre + A.PreBase[Ui.Tree];
    const int K0 = int(int64_t(NI) * Tid / BS), K1 = int(int64_t(NI) * (Tid + 1) / BS);
    const bool JR = A.JointRef != 0;
    uint64_t RecPos = 15; // (mode 2) the next group's offset in the record
    for (int G = 0; G <= P; ++G)
    {
      const int B = P - G;
      int Bits = 0;
      constexpr int MaxK = 16;
      uint64_t Em[MaxK];
      int En[MaxK];
      if (H == 0)
      {
        if (Tid == 0)
        { // a single coefficient: the sign at its plane, its bits below
          Em[0] = G == 0 ? uint64_t(Us.Ng[0] & 1u) : uint64_t((Us.Mg[0] >> B) & 1u);
          En[0] = 1;
          Bits = 1;
        }
      }
      else
        for (int K = K0; K < K1; ++K)
        {
          const int N = Pre[K];
          const int D = V12Depth(T, N), J = N - T.NodeBase[D];
          uint64_t Acc = 0;
          int NAcc = 0;
          bool Stop;
          V12NodePlane<false>(A, Tb, T, Us, N, D, J, B, JR, false, nullptr, Acc, NAcc, Stop);
          if (K - K0 < MaxK)
          {
            Em[K - K0] = Acc;
            En[K - K0] = NAcc;
          }
          Bits += NAcc;
        }
      __syncthreads();
      Scan[Tid] = Bits;
      __syncthreads();
      if (Tid == 0)
      {
        int S = 0;
        for (int I = 0; I < BS; ++I)
        {
          const int V = Scan[I];
          Scan[I] = S;
          S += V;
        }
        Scan[BS] = S;
      }
      __syncthreads();
      const int Tot = Scan[BS];
      if constexpr (Mode == 1)
      {
        if (Tid == 0)
          A.Bits[size_t(U) * 32 + G] = uint32_t(Tot);
      }
      else
      { /* the plane's stream on the stage (LSB first), then to the record after its bit count */
        const int NW = (Tot + 31) / 32;
        for (int I = Tid; I < NW; I += BS)
          Stage[I] = 0;
        __syncthreads();
        int Pos = Scan[Tid];
        const int NK = H == 0 ? (Tid == 0 ? 1 : 0) : K1 - K0;
        for (int K = 0; K < NK && K < MaxK; ++K)
        {
          uint64_t V = Em[K];
          int N = En[K];
          while (N > 0)
          {
            const int Sh = Pos & 31, Take = min(N, 32 - Sh);
            const uint32_t Part = uint32_t(V) & (Take >= 32 ? 0xFFFFFFFFu : ((1u << Take) - 1u));
            if (Part)
              atomicOr(&Stage[Pos >> 5], Part << Sh);
            V >>= Take;
            N -= Take;
            Pos += Take;
          }
        }
        __syncthreads();
        uint8_t* Dst = RecU + RecPos;
        if (Tid < 4)
          Dst[Tid] = uint8_t(uint32_t(Tot) >> (8 * Tid));
        const int NB = (Tot + 7) / 8;
        for (int I = Tid; I < NB; I += BS)
          Dst[4 + I] = uint8_t(Stage[I >> 2] >> (8 * (I & 3)));
        RecPos += 4 + uint64_t(NB);
        __syncthreads();
      }
    }
  }
}
