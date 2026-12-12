/* ------------------------------------------------------------------------------------------------
Progressive (v1.2) encoding on the GPU: the CPU format's bit plane streams (idx2BrickCoder.cpp EncNodeJ: joint
significance masks Huffman-coded per context, signs, refinement bits, joint first refinement) of the units that the
encoder's unit pipeline leaves on the device (KEncode5<false>: node planes in DV, exponents, tails = sign + bits below
the MSB).
A block per unit. Mode 0: count the masks of the model's sample (two halves); mode 1: the bits of every plane
stream; mode 2: the unit's record (idx2Encode.cpp EncodeSubband's recorder format) with its plane streams. The plane streams are
coded plane by plane, the nodes in preorder (the order of EncNodeJ's depth-first traversal within each stream).
Included by idx2Gpu.cu (uses uinfo, tree_desc, GetRun, nib_tabs / NibPext8 of idx2GpuBits.cuh).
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
V12NodePlane(const v12_args& A, const nib_tabs& Tb, const tree_desc& T, const v12_unit& Us, int N, int D, int J, int B,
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
  const uint32_t Bv = NibPext8(Tb, ExU, BvU), SignBits = NibPext8(Tb, ExU, SgnU);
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
  uint32_t Mask = NibPext8(Tb, Cand, Newly);
  int Ctx, Width = NCand;
  if (Joint)
  {
    Ctx = v12::RefJCtx(NCand, Psb);
    Mask |= NibPext8(Tb, Sig, Bv) << NCand;
    Width += __popc(Sig);
  }
  else
    Ctx = v12::SigCtx(min(H - (D + 1), 7), min(Ps - B, 7), NCand, Psb);
  int LastSign = Us.LastS[N];
  if constexpr (Count)
  {
    atomicAdd(&Cnt[Ctx * v12::NSym + Mask], 1u);
    if (Leaves && Newly && CntSigns)
      atomicAdd(&Cnt[v12::SignCtx(__popc(Newly), LastSign) * v12::NSym + NibPext8(Tb, Newly, SignBits)], 1u);
  }
  else
  {
    V12EmitMask(A, Ctx, Mask, Width, B == Ps, Acc, NAcc);
    if (Leaves)
    {
      if (Newly)
      {
        const int Nn = __popc(Newly);
        const uint32_t Sm = NibPext8(Tb, Newly, SignBits);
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
        Acc |= uint64_t(NibPext8(Tb, Sig, Bv)) << NAcc;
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
  __shared__ nib_tabs Tb;
  __shared__ int Scan[BS + 1];
  NibTabsInit(&Tb);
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

/* ------------------------------------------------------------------------------------------------
Progressive (v1.2) decoding (the CPU's DecodeTree12 / DecNodeJ / DecPlaneJ). A warp per task: a brick subband (the
job's tasks have one brick; the kernel decodes the bricks of a task in order, each continuing the plane streams of the
one before). A lane per plane stream (key; NV keys per lane: virtual lanes v = lane + 32 r), read forward or (the
second brick of a pair, idx2Container12.h) backward. The items are the bricks' internal nodes in preorder,
concatenated over the task: virtual lane v decodes plane KeyHi - v of item i at step i + v, so the node's state
after the plane above (significant children, the group's last sign) comes from lane v - 1 at the previous step by a
shuffle. A node's significance plane: a ring of R bytes by item, written by the parent's lane. Leaf groups: each
lane's bits of the group in a ring of bytes; when the last lane is past the item, ballots give the leaves' magnitudes
(dequantized, weighted and written to the level arrays by lanes 0 .. 7).
------------------------------------------------------------------------------------------------ */

struct d12_unit
{ // (KGeo12) a unit's place in its level array (UnitGeo)
  int64_t Base, Sy, Sz;
  int Sx;
  int Wo[3]; // weight tables: offsets of subband index 0
  int St[3];
  int Tree;
  int16_t SbV[3];
  uint8_t Full;
  int8_t Level;
  uint16_t V;
};

struct d12_brick
{ // (shared memory) a brick of the task
  int ItemBase, ItemEnd, Unit;
  int16_t Cut;
  int8_t P, Low; // relative to Cut: the top plane, the lowest decoded plane
  uint8_t Full, Pad;
  int16_t SbV[3];
  float BiasF, BiasLo, ScaleF; // RecOffset 2^Low - Rounding (as df64 hi, lo), 2^Cut
};

struct d12_args
{
  const uint8_t* Bytes;
  size_t NBytes;
  const int* TaskUnit0;
  const int16_t* KeyHi;
  const int16_t* KeyLo;
  const int* TaskKey0;
  const uint64_t* KeyOff;
  const int64_t* KeyBit;
  const int* Tasks; // the tasks of this launch
  int NTasks;
  const d12_unit* Units;
  const tree_desc* Trees;
  const uint32_t* LeafPos;
  const uint64_t* ItemD; // per tree: per internal node in preorder, D12ItemDesc
  const int* ItemBase;   // per tree: offset in ItemD
  const uint8_t* Has;
  const uint8_t* MaxLen;
  const uint32_t* TabOff;
  const uint16_t* Tab;
  int AnySign, JointRef;
  int MinBitPlane, CutDec;
  int MaxNI, R, MaxTB, PerWarp;
  double RecOffset, Rounding;
  const double* Weights;
  const float* InvWeightsF;
  const df64* InvWeightsD;
  void* Levels[MaxLevels];
};

/* a tree's internal node (preorder position n): J (index in its depth) | D << 16 | children << 20 | the items of a
child's subtree << 24 (internal children: child K is item n + 1 + K Csz) | leaves under a child << 40 */
__host__ __device__ __forceinline__ uint64_t
D12ItemDesc(int J, int D, int Nc, int Csz, int Nl)
{
  return uint64_t(J) | (uint64_t(D) << 16) | (uint64_t(Nc) << 20) | (uint64_t(Csz) << 24) | (uint64_t(Nl) << 40);
}

__host__ __device__ __forceinline__ int
D12WarpSmem(int MaxTB, int R, int NV)
{ // bricks | signs [64] | ring [Wv][Wv] | planes [R]
  return int((size_t(MaxTB) * sizeof(d12_brick) + 64 * 4 + size_t(32 * NV) * (32 * NV) + size_t(R) + 15) / 16 * 16);
}

struct d12_reader
{
  const uint32_t* W;
  uint64_t Buf;
  int N;
  uint32_t Next; // the next word (prefetched)
  int Back;      // a backward reader (the second brick of a pair): the words below, bit-reversed
};

/* a forward reader from bit Bit of the stream at Base */
__device__ __forceinline__ void
D12Init(d12_reader& R, const uint8_t* Base, int64_t Bit)
{
  R.W = (const uint32_t*)Base + (Bit >> 5);
  const int Sh = int(Bit & 31);
  R.Buf = uint64_t(__ldg(R.W)) >> Sh;
  R.N = 32 - Sh;
  ++R.W;
  R.Next = __ldg(R.W);
  R.Back = 0;
}

/* a backward reader: the bits End - 1, End - 2, ... of the stream at Base (End >= 1; the words below are readable) */
__device__ __forceinline__ void
D12InitBack(d12_reader& R, const uint8_t* Base, int64_t End)
{
  const int64_t Last = End - 1;
  R.W = (const uint32_t*)Base + (Last >> 5);
  const int Sh = 31 - int(Last & 31);
  R.Buf = uint64_t(__brev(__ldg(R.W))) >> Sh;
  R.N = 32 - Sh;
  --R.W;
  R.Next = __brev(__ldg(R.W));
  R.Back = 1;
}

__device__ __forceinline__ void
D12Ensure(d12_reader& R, int N)
{ // N <= 32
  if (R.N < N)
  {
    R.Buf |= uint64_t(R.Next) << R.N;
    R.N += 32;
    R.W += R.Back ? -1 : 1;
    const uint32_t X = __ldg(R.W);
    R.Next = R.Back ? __brev(X) : X;
  }
}

__device__ __forceinline__ uint32_t
D12Peek(const d12_reader& R, int N)
{ // N <= 31
  return uint32_t(R.Buf) & ((1u << N) - 1u);
}

__device__ __forceinline__ void
D12Skip(d12_reader& R, int N)
{
  R.Buf >>= N;
  R.N -= N;
}

__device__ __forceinline__ uint32_t
D12Read(d12_reader& R, int N)
{
  D12Ensure(R, N);
  const uint32_t V = D12Peek(R, N);
  D12Skip(R, N);
  return V;
}

/* the low bits of X scattered to the positions set in M (pdep, 8 bits): T4[M][x] scatters 4 bits to the lowest 4 set
bits of M (shared memory table) */
__device__ __forceinline__ uint32_t
D12Pdep(const uint8_t* T4, uint32_t M, uint32_t X)
{
  uint32_t Mh = M;
  Mh &= Mh - 1u;
  Mh &= Mh - 1u;
  Mh &= Mh - 1u;
  Mh &= Mh - 1u;
  return uint32_t(T4[(M << 4) | (X & 15u)]) | uint32_t(T4[(Mh << 4) | ((X >> 4) & 15u)]);
}

/* ReadMask (idx2BrickCoder.cpp) */
__device__ __forceinline__ uint32_t
D12ReadMask(const d12_args& A, d12_reader& R, int Ctx, int NCand, bool AtPs)
{
  if (__ldg(&A.Has[Ctx]))
  {
    const int Ml = __ldg(&A.MaxLen[Ctx]);
    D12Ensure(R, Ml);
    const uint32_t E = __ldg(&A.Tab[__ldg(&A.TabOff[Ctx]) + D12Peek(R, Ml)]);
    D12Skip(R, int(E >> 9));
    const uint32_t Sym = E & 511u;
    if (Sym != uint32_t(v12::Esc))
      return Sym;
    return D12Read(R, NCand);
  }
  if (AtPs)
  { // the last candidate is implied when no other is set
    D12Ensure(R, NCand);
    const uint32_t V = D12Peek(R, NCand - 1);
    D12Skip(R, NCand - 1);
    if (!V)
      return 1u << (NCand - 1);
    const uint32_t T = D12Peek(R, 1);
    D12Skip(R, 1);
    return V | (T << (NCand - 1));
  }
  return D12Read(R, NCand);
}

/* the existing children of a node (partial bricks): the first leaf of each child inside the valid region */
__device__ __forceinline__ uint32_t
D12Exist(const d12_args& A, int64_t LeafPos0, const int16_t* SbV, int J, int Nc, int Nl)
{
  uint32_t Ex = 0;
  for (int C = 0; C < Nc; ++C)
  {
    const uint32_t Pos = __ldg(&A.LeafPos[LeafPos0 + int64_t(J * Nc + C) * Nl]);
    if (int(Pos & 0x3FF) < SbV[0] && int((Pos >> 10) & 0x3FF) < SbV[1] && int((Pos >> 20) & 0x3FF) < SbV[2])
      Ex |= 1u << C;
  }
  return Ex;
}

/* the task's tree and the current brick of a virtual lane (registers) */
struct d12_tree
{
  const uint64_t* ItemD;
  int64_t LeafPos0;
  int H;
};

struct d12_cur
{
  int J = 0, Base = 0, End = -1, Cut = 0, P = -1, Low = 0;
  bool Full = true;
};

__device__ __forceinline__ void
D12Load(const d12_brick* Br, int J, d12_cur& C)
{
  const d12_brick& B = Br[J];
  C.J = J;
  C.Base = B.ItemBase;
  C.End = B.ItemEnd;
  C.Cut = B.Cut;
  C.P = B.P;
  C.Low = B.Low;
  C.Full = B.Full != 0;
}

/* plane Bp (relative) of item N of the current brick (DecPlaneJ); In: the node's state after the plane above
(significant children | last sign << 8). Returns the state after this plane; Pb, Sg: (leaf groups) the leaves with
bit Bp, the signs decoded */
__device__ __forceinline__ int
D12Item(const d12_args& A, const uint8_t* T4, const d12_tree& Tr, const d12_brick* Br, const d12_cur& Cu, int N,
        int Bp, int In, d12_reader& R, int8_t* PlS, uint32_t& Pb, uint32_t& Sg)
{
  if (Tr.H == 0)
  { // a single coefficient: its sign at its top plane, then its bits
    if (Bp == Cu.P)
    {
      Sg = D12Read(R, 1);
      Pb = 1;
    }
    else
      Pb = D12Read(R, 1);
    return 0;
  }
  const int Ps = N == 0 ? Cu.P : int(PlS[(Cu.Base + N) & (A.R - 1)]);
  if (Ps < Bp)
    return In; // (not significant at this plane: the state is the initial one)
  const uint64_t Id = __ldg(&Tr.ItemD[N]);
  const int J = int(Id & 0xFFFF), D = int((Id >> 16) & 15), Nc = int((Id >> 20) & 15);
  const bool Leaves = D + 1 == Tr.H;
  const uint32_t Ex = Cu.Full ? (1u << Nc) - 1u : D12Exist(A, Tr.LeafPos0, Br[Cu.J].SbV, J, Nc, int(Id >> 40));
  const int Ne = __popc(Ex);
  const uint32_t All = (1u << Ne) - 1u;
  const uint32_t Sig = uint32_t(In) & 0xFFu;
  int LastSign = In >> 8;
  const bool AtPs = Bp == Ps, Joint = Leaves && A.JointRef && Bp == Ps - 1;
  if (!AtPs && !Joint && Sig == All)
  {
    if (Leaves)
      Pb = D12Read(R, Ne); // refinement bits only
    return In;
  }
  const uint32_t Cand = All & ~Sig;
  const int NCand = __popc(Cand), Psb = V12PlaneBucket(Ps);
  uint32_t Mask, Ref = 0;
  if (Joint)
  {
    const uint32_t Sym = D12ReadMask(A, R, v12::RefJCtx(NCand, Psb), NCand + __popc(Sig), false);
    Mask = Sym & ((1u << NCand) - 1u);
    Ref = D12Pdep(T4, Sig, Sym >> NCand);
  }
  else
    Mask = D12ReadMask(A, R, v12::SigCtx(min(Tr.H - (D + 1), 7), min(Ps - Bp, 7), NCand, Psb), NCand, AtPs);
  const uint32_t Newly = D12Pdep(T4, Cand, Mask);
  if (Leaves)
  {
    if (Newly)
    {
      const int Nn = __popc(Newly);
      uint32_t Sb;
      if (A.AnySign)
      {
        Sb = D12Pdep(T4, Newly, D12ReadMask(A, R, v12::SignCtx(Nn, LastSign), Nn, false));
        LastSign = ((Sb >> (31 - __clz(Newly))) & 1u) ? 2 : 1;
      }
      else
        Sb = D12Pdep(T4, Newly, D12Read(R, Nn));
      Sg = Sb;
    }
    if (!AtPs && !Joint && Sig)
      Ref = D12Pdep(T4, Sig, D12Read(R, __popc(Sig)));
    Pb = Newly | Ref;
  }
  else
  { /* the children's significance plane (child K: item N + 1 + K Csz) */
    const int Csz = int((Id >> 24) & 0xFFFF);
    const uint32_t NewC = Cu.Full ? Newly : D12Pdep(T4, Ex, Newly); // (uncompacted)
    for (uint32_t Nm = NewC; Nm; Nm &= Nm - 1u)
      PlS[(Cu.Base + N + 1 + (__ffs(Nm) - 1) * Csz) & (A.R - 1)] = int8_t(Bp);
  }
  return int(Sig | Newly) | (LastSign << 8);
}

/* a leaf group's values from the lanes' plane bytes (all lanes; lanes 0 .. 7 write leaf = lane) */
template <typename Real, int NV>
__device__ __forceinline__ void
D12Assemble(const d12_args& A, const uint8_t* T4, const d12_tree& Tr, const d12_brick& B, int Ia, int KeyHi,
            int Lane, const uint8_t* Ring, const uint32_t* SignR)
{
  constexpr int Wv = 32 * NV;
  int Nc = 1, J = 0;
  uint32_t Ex = 1;
  if (Tr.H > 0)
  {
    const uint64_t Id = __ldg(&Tr.ItemD[Ia - B.ItemBase]);
    const int D = int((Id >> 16) & 15);
    if (D + 1 != Tr.H)
      return; // (an internal node above the leaf groups)
    Nc = int((Id >> 20) & 15);
    J = int(Id & 0xFFFF);
    Ex = B.Full ? (1u << Nc) - 1u : D12Exist(A, Tr.LeafPos0, B.SbV, J, Nc, 1);
  }
  uint32_t Mine[NV];
#pragma unroll
  for (int Rr = 0; Rr < NV; ++Rr)
  {
    const uint32_t Byte = Ring[(Ia & (Wv - 1)) * Wv + Lane + 32 * Rr];
    Mine[Rr] = 0;
#pragma unroll
    for (int K = 0; K < 8; ++K)
      if (K < Nc)
      { // (uniform)
        const uint32_t Bal = __ballot_sync(0xFFFFFFFFu, (Byte >> K) & 1u);
        Mine[Rr] = Lane == K ? Bal : Mine[Rr];
      }
  }
  const int Ne = __popc(Ex);
  if (Lane >= Ne)
    return;
  const int Q = KeyHi - 1024 - B.Cut; // the relative plane of virtual lane 0
  uint64_t M = 0;
#pragma unroll
  for (int Rr = 0; Rr < NV; ++Rr)
    if (Mine[Rr])
    { // lane l's bit at 63 - l -> plane Q - 32 Rr - l
      const uint64_t Rv = uint64_t(__brev(Mine[Rr])) << 32;
      const int Sh = 63 - Q + 32 * Rr;
      M |= Sh >= 0 ? (Sh < 64 ? Rv >> Sh : 0) : Rv << (-Sh);
    }
  if (!M)
    return;
  const int C = B.Full ? Lane : __ffs(D12Pdep(T4, Ex, 1u << Lane)) - 1;
  const int Li = Tr.H == 0 ? 0 : J * Nc + C;
  const uint32_t Pos = __ldg(&A.LeafPos[Tr.LeafPos0 + Li]);
  const int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
  const bool Neg = (SignR[Ia & 63] >> Lane) & 1u;
  const d12_unit& U = A.Units[B.Unit];
  const int Ix = U.Wo[0] + X * U.St[0], Iy = U.Wo[1] + Y * U.St[1], Iz = U.Wo[2] + Z * U.St[2];
  Real Val;
  if (std::is_same<Real, float>::value && B.P <= 22)
  { // float math (magnitudes < 2^23): ((m + bias) 2^cut) (1/wx 1/wy) 1/wz
    const float Vv = (float(uint32_t(M)) + B.BiasF) * B.ScaleF;
    const float W = (__ldg(&A.InvWeightsF[Ix]) * __ldg(&A.InvWeightsF[Iy])) * __ldg(&A.InvWeightsF[Iz]);
    Val = Real(Neg ? -(Vv * W) : Vv * W);
  }
  else if constexpr (std::is_same<Real, df64>::value)
  { // the magnitude split exactly into floats
    df64 Md = M >> 24 ? df64(float(uint32_t(M >> 40)) * 0x1p40f) + df64(float(uint32_t(M >> 16) & 0xFFFFFFu) * 0x1p16f) +
                          df64(float(uint32_t(M) & 0xFFFFu))
                      : df64(float(uint32_t(M)));
    df64 Vv = (Md + df64(B.BiasF, B.BiasLo)) * df64(B.ScaleF);
    Vv = Vv * ((A.InvWeightsD[Ix] * A.InvWeightsD[Iy]) * A.InvWeightsD[Iz]);
    Val = Neg ? -Vv : Vv;
  }
  else
  {
    const double Vv = (double(M) + (double(B.BiasF) + double(B.BiasLo))) * ldexp(1.0, int(B.Cut));
    const double W = (__ldg(&A.Weights[Ix]) * __ldg(&A.Weights[Iy])) * __ldg(&A.Weights[Iz]);
    Val = Real(Neg ? -(Vv / W) : Vv / W);
  }
  Real* Lv = (Real*)A.Levels[U.Level];
  Lv[U.Base + X * U.Sx + Y * U.Sy + Z * U.Sz] = Val;
}

template <typename Real, int NV>
__global__ void __launch_bounds__(128)
KDecode12(d12_args A)
{
  constexpr int Wv = 32 * NV;
  extern __shared__ __align__(16) uint8_t Sm12d[];
  uint8_t* T4 = Sm12d; // [256][16]: 4 bits scattered to the lowest 4 set bits of a mask
  for (int I = threadIdx.x; I < 4096; I += blockDim.x)
  {
    uint32_t M = uint32_t(I >> 4), X = uint32_t(I & 15), R = 0;
    for (int K = 0; K < 4 && M; ++K, X >>= 1, M &= M - 1u)
      if (X & 1u)
        R |= M & (0u - M);
    T4[I] = uint8_t(R);
  }
  __syncthreads();
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  const int Tk = blockIdx.x * 4 + Wi;
  if (Tk >= A.NTasks)
    return;
  const int Task = A.Tasks[Tk];
  uint8_t* Base = Sm12d + 4096 + Wi * A.PerWarp;
  d12_brick* Br = (d12_brick*)Base;
  uint32_t* SignR = (uint32_t*)(Base + A.MaxTB * int(sizeof(d12_brick)));
  uint8_t* Ring = (uint8_t*)(SignR + 64);
  int8_t* PlS = (int8_t*)(Ring + Wv * Wv);
  const int U0 = A.TaskUnit0[Task], NB = A.TaskUnit0[Task + 1] - U0;
  const int KeyHi = A.KeyHi[Task], KeyLo = A.KeyLo[Task], K0 = A.TaskKey0[Task];
  /* the tree (one subband: the same for all bricks of the task) */
  d12_tree Tr;
  {
    const int Tree = A.Units[U0].Tree;
    const tree_desc& T = A.Trees[Tree];
    Tr.ItemD = A.ItemD + A.ItemBase[Tree];
    Tr.LeafPos0 = T.LeafPosBase;
    Tr.H = T.Height;
  }
  const int NI = Tr.H == 0 ? 1 : A.Trees[A.Units[U0].Tree].NodeBase[Tr.H];
  for (int J = Lane; J < NB; J += 32)
  {
    const d12_unit& U = A.Units[U0 + J];
    d12_brick B;
    B.Unit = U0 + J;
    B.Full = U.Full;
    B.Pad = 0;
    for (int Ax = 0; Ax < 3; ++Ax)
      B.SbV[Ax] = U.SbV[Ax];
    B.Cut = 0;
    B.P = -1;
    B.Low = 0;
    B.BiasF = B.BiasLo = B.ScaleF = 0.f;
    int Items = 0;
    if (U.V)
    {
      const int TopAbs = A.MinBitPlane - 1 + int(U.V), Cut = max(A.MinBitPlane, TopAbs - 61);
      const int LowAbs = max(A.CutDec, Cut);
      if (LowAbs <= TopAbs)
      {
        B.Cut = int16_t(Cut);
        B.P = int8_t(TopAbs - Cut);
        B.Low = int8_t(LowAbs - Cut);
        const double Bias = A.RecOffset * double(uint64_t(1) << B.Low) - A.Rounding;
        const df64 Bd(Bias);
        B.BiasF = Bd.hi;
        B.BiasLo = Bd.lo;
        B.ScaleF = ldexpf(1.f, Cut);
        Items = NI;
      }
    }
    B.ItemBase = Items; // (a count until the prefix sum)
    Br[J] = B;
  }
  for (int I = Lane; I < A.R; I += 32)
    PlS[I] = -1;
  __syncwarp();
  if (Lane == 0)
  {
    int S = 0;
    for (int J = 0; J < NB; ++J)
    {
      const int N = Br[J].ItemBase;
      Br[J].ItemBase = S;
      S += N;
      Br[J].ItemEnd = S;
    }
  }
  __syncwarp();
  const int Total = NB ? Br[NB - 1].ItemEnd : 0;
  if (Total == 0)
    return;
  d12_reader Rd[NV];
  int StIn[NV];
  d12_cur Cu[NV];
#pragma unroll
  for (int Rr = 0; Rr < NV; ++Rr)
  {
    const int V = Lane + 32 * Rr, Key = KeyHi - V;
    if (Key >= KeyLo)
    { // the brick's stream: forward from its start (>= 0) or backward from its end (~Bit)
      const int64_t Bit = A.KeyBit[K0 + V];
      if (Bit >= 0)
        D12Init(Rd[Rr], A.Bytes + A.KeyOff[K0 + V], Bit);
      else
        D12InitBack(Rd[Rr], A.Bytes + A.KeyOff[K0 + V], ~Bit);
    }
    else
      D12Init(Rd[Rr], A.Bytes + (A.NBytes - 16), 0); // (zeros; never read)
    StIn[Rr] = 0;
    D12Load(Br, 0, Cu[Rr]);
  }
  int Ja = 0;
  const int Steps = Total + Wv - 1;
  for (int S = 0; S < Steps; ++S)
  {
    int StOut[NV];
#pragma unroll
    for (int Rr = 0; Rr < NV; ++Rr)
    {
      const int V = Lane + 32 * Rr, I = S - V;
      int Out = 0;
      if (I >= 0 && I < Total)
      {
        while (I >= Cu[Rr].End)
          D12Load(Br, Cu[Rr].J + 1, Cu[Rr]);
        const int Bp = KeyHi - 1024 - V - Cu[Rr].Cut;
        uint32_t Pb = 0, Sg = 0;
        if (Bp > Cu[Rr].P)
          Out = 0;
        else if (Bp < Cu[Rr].Low)
          Out = StIn[Rr];
        else
          Out = D12Item(A, T4, Tr, Br, Cu[Rr], I - Cu[Rr].Base, Bp, StIn[Rr], Rd[Rr], PlS, Pb, Sg);
        Ring[(I & (Wv - 1)) * Wv + V] = uint8_t(Pb);
        if (V == 0)
          SignR[I & 63] = Sg;
        else if (Sg)
          atomicOr(&SignR[I & 63], Sg);
      }
      StOut[Rr] = Out;
    }
    if (Lane == 0)
      PlS[(S + A.MaxNI) & (A.R - 1)] = -1; // (the ring entry of a future item)
    __syncwarp();
    const int Ia = S - (Wv - 1);
    if (Ia >= 0)
    {
      while (Ia >= Br[Ja].ItemEnd)
        ++Ja;
      D12Assemble<Real, NV>(A, T4, Tr, Br[Ja], Ia, KeyHi, Lane, Ring, SignR);
    }
    __syncwarp();
    if constexpr (NV == 1)
    {
      const int X = __shfl_up_sync(0xFFFFFFFFu, StOut[0], 1);
      StIn[0] = Lane ? X : 0;
    }
    else
    {
      const int X0 = __shfl_sync(0xFFFFFFFFu, StOut[0], (Lane + 31) & 31);
      const int X1 = __shfl_sync(0xFFFFFFFFu, StOut[1], (Lane + 31) & 31);
      StIn[0] = Lane ? X0 : 0;
      StIn[1] = Lane ? X1 : X0;
    }
  }
}

/* the units' geometry (job order) */
struct d12_geo_args
{
  coder_tables Tb;
  level_args La[MaxLevels];
  int NLevels, NU;
  const int8_t* ULevel;
  const int8_t* USb;
  const int* UBrick3;
  const uint16_t* UV;
  d12_unit* Out;
  int* Error;
};

__global__ void
KGeo12(d12_geo_args G)
{
  const int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I >= G.NU)
    return;
  const int L = G.ULevel[I];
  const level_args& La = G.La[L];
  const int K = G.USb[I] - (L == G.NLevels - 1 ? 0 : 1);
  const int Bx = G.UBrick3[3 * I], By = G.UBrick3[3 * I + 1], Bz = G.UBrick3[3 * I + 2];
  if (K < 0 || K >= La.NSub || Bx >= La.NB.x || By >= La.NB.y || Bz >= La.NB.z)
  {
    atomicExch(G.Error, 1);
    return;
  }
  unit_geo U;
  UnitGeo(G.Tb, La, Bx + La.NB.x * (By + La.NB.y * Bz), K, &U);
  d12_unit D;
  D.Base = U.Base;
  D.Sx = int(U.Sx);
  D.Sy = U.Sy;
  D.Sz = U.Sz;
  D.Wo[0] = int(U.Wx - G.Tb.Weights);
  D.Wo[1] = int(U.Wy - G.Tb.Weights);
  D.Wo[2] = int(U.Wz - G.Tb.Weights);
  D.St[0] = U.Stx;
  D.St[1] = U.Sty;
  D.St[2] = U.Stz;
  D.Tree = int(U.T - G.Tb.Trees);
  for (int A = 0; A < 3; ++A)
    D.SbV[A] = int16_t(U.SbV[A]);
  D.Full = U.Full ? 1 : 0;
  D.Level = int8_t(L);
  D.V = G.UV[I];
  G.Out[I] = D;
}
