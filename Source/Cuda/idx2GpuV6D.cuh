/* ------------------------------------------------------------------------------------------------
Stream v6 with symbol set D (header Flags bit 1; Source/Core/idx2V6.h dset): per frame the children at Ps (M), the
significant others (S; leaves: with the refinement bits of M) and their d, at fixed steps of the frame's round (M 0,
S 1, d 2 + j). Every symbol of a frame comes from its children's planes once per frame (v5's structure: no per-plane
steps), so the encoder is v5's pipeline: KEncode5<2> (counts, every leaf's first refinement bit flagged in the leaf
planes, tails without them) -> KRecordD (9-byte frame records and the histogram by set-D compact key) -> KNormFreq6 /
KTabScan6 / KTabWrite6 (set D) -> KRansEncD (v5's KRansEncR rounds: a round's table entries are loaded one round
ahead). Decoder: ParseModel6 (set D: tables end at their last symbol with a frequency, LUT bits per context) -> KBfsD
(v5's frame loop with the fixed steps). Included by idx2Gpu.cu after idx2GpuV6.cuh.
------------------------------------------------------------------------------------------------ */

constexpr int VDHistWords = (dset::NKeys + 1) / 2;
#if defined(IDX2GPU_VDSTAT)
__device__ unsigned long long GVDStat[4]; // (debug: KBfsD decodes, CDF search iterations)
#endif

/* one count of key K: 16-bit counters, two per word in shared memory; a carry out of a counter goes to Hist */
__device__ __forceinline__ void
VDHistAdd(uint32_t* Hw, unsigned* Hist, int K)
{
  const uint32_t Sh = 16u * uint32_t(K & 1);
  const uint32_t Old = atomicAdd(&Hw[K >> 1], 1u << Sh);
  if (((Old >> Sh) & 0xFFFFu) == 0xFFFFu)
  { // (the low counter wrapped into the high one: take it back)
    if (!Sh)
      atomicSub(&Hw[K >> 1], 1u << 16);
    atomicAdd(&Hist[K], 65536u);
  }
}

/* ---------------- encoder: the 9-byte frame record of KRecordD for KRansEncD ----------------
8 bytes: Hc | Ps << 2 | (NEx - 1) << 7 | the M symbol << 10 | the S symbol << 18 | the first 6 d symbols (6 bits each)
<< 26; a byte: the 7th d symbol. KRansEncD derives the keys: the d count is popc(the significant others), NR = NEx -
|M0|, |M0| = popc(M) (1 without M). */
__device__ __forceinline__ void
VDRecPut(uint64_t* Rec, uint8_t* Rec7, uint64_t I, uint64_t W, uint32_t D7)
{
  Rec[I] = W;
  Rec7[I] = uint8_t(D7);
}

/* the key bases of a frame by (children height, Ps): M (KeyM - 2^NEx - symbol), S (leaves: KeySF - 256 |R| - symbol;
internal nodes: KeyS - 2^|R| - symbol), d (no previous d) for |M0| = 1 and >= 2 */
__device__ __forceinline__ void
VDKeyBasesInit(int4* KB)
{
  for (int I = threadIdx.x; I < 4 * 32; I += blockDim.x)
  {
    const int Hc = I >> 5, Ps = I & 31, Psb = v6::PlaneBucket(Ps), Psc = dset::PsClass(max(Ps, 2));
    KB[I] = make_int4(dset::KeyM(Hc, Psb, 0, 0) - 1, Hc == 0 ? dset::KeySF(Psb, 0, 0) : dset::KeyS(max(Hc, 1), Psb, 0, 0) - 1,
                      dset::KeyD(Hc, Psc, 0, 0, 0), dset::KeyD(Hc, Psc, 0, 1, 0));
  }
}

/* a frame of set D from its children's bytes (Kd: plane | 0x40 flag | 0x20 refinement bit, 0xFF: not significant),
its existing children Ex, plane Ps and children height Hc: the record (W, the 7th d) and the histogram (Add(key));
KBs: the key bases (VDKeyBasesInit) */
template <typename AddF> __device__ __forceinline__ void
VDFrame(const v6_bits& Tb, const int4* KBs, uint64_t Kd, uint32_t Ex, int Ps, int Hc, const AddF& Add, uint64_t* RW,
        uint32_t* RD7)
{
  const uint32_t W0 = uint32_t(Kd), W1 = uint32_t(Kd >> 32);
  const uint32_t Sig = ~(V6Bits4(__vcmpeq4(W0, 0xFFFFFFFFu)) | (V6Bits4(__vcmpeq4(W1, 0xFFFFFFFFu)) << 4)) & Ex;
  const uint32_t T = uint32_t(Ps) * 0x01010101u;
  const uint32_t M0 = (V6Bits4(__vcmpeq4(W0 & 0x1F1F1F1Fu, T)) | (V6Bits4(__vcmpeq4(W1 & 0x1F1F1F1Fu, T)) << 4)) & Sig;
  const int NEx = __popc(Ex), N0 = __popc(M0);
  const bool Leaf = Hc == 0;
  const int4 Kb = KBs[(Hc << 5) | Ps];
  uint32_t SM = 0, SS = 0;
  if (NEx >= 2)
  {
    SM = V6Pext8(Tb, Ex, M0);
    Add(Kb.x + (1 << NEx) + int(SM));
  }
  const uint32_t R = Ex & ~M0, NR = uint32_t(NEx - N0);
  const uint32_t SR = Ps >= 1 ? Sig & R : 0u;
  if (Ps >= 1 && (Leaf || R))
  {
    SS = V6Pext8(Tb, R, SR);
    if (Leaf)
    {
      const uint32_t Ref = (V6Bits4(W0 << 2) | (V6Bits4(W1 << 2) << 4)) & M0; // (bit 5 of each byte)
      SS |= V6Pext8(Tb, M0, Ref) << NR;
      Add(Kb.y + int(NR << 8) + int(SS));
    }
    else
      Add(Kb.y + (1 << NR) + int(SS));
  }
  uint64_t W = uint64_t(Hc) | (uint64_t(Ps) << 2) | (uint64_t(NEx - 1) << 7) | (uint64_t(SM) << 10) | (uint64_t(SS) << 18);
  uint32_t D7 = 0;
  if (Ps >= 2 && SR)
  {
    const int Db = N0 >= 2 ? Kb.w : Kb.z, Sd = dset::DStride(Leaf);
    int Pd = -1, J = 0;
    for (uint32_t Rr = SR; Rr; Rr &= Rr - 1, ++J)
    {
      const int C = __ffs(Rr) - 1;
      const uint32_t By = uint32_t(Kd >> (8 * C));
      const int Pc = int(By & 0x1Fu), Dv = Ps - 1 - Pc;
      const uint32_t Sy = Leaf ? 2u * uint32_t(Dv) + ((By >> 5) & 1u) : uint32_t(Dv);
      Add(Db + dset::PrevB(Pd) * Sd + int(Sy));
      if (J < 6)
        W |= uint64_t(Sy) << (26 + 6 * J);
      else
        D7 = Sy;
      Pd = Dv;
    }
  }
  *RW = W;
  *RD7 = D7;
}

/* the existing children of node Node (depth D) and their bytes */
__device__ __forceinline__ uint64_t
VDKids(const bfs_args& B, const tree_desc& T, const uinfo& Ui, int D, int Node, uint32_t* Ex)
{
  const int H = T.Height, Nc = T.NChildren[D];
  uint32_t E = (1u << Nc) - 1u;
  if (!(Ui.Sb >> 30))
  {
    E = 0;
    const int Sx = Ui.Sb & 0x3FF, Sy = (Ui.Sb >> 10) & 0x3FF, Sz = (Ui.Sb >> 20) & 0x3FF;
    const int Nl = D + 1 >= H ? 1 : T.NodeLeaves[D + 1];
    for (int C = 0; C < Nc; ++C)
    {
      const uint32_t Pos = __ldg(&B.LeafPos[T.LeafPosBase + int64_t(Node * Nc + C) * Nl]);
      if (int(Pos & 0x3FF) < Sx && int((Pos >> 10) & 0x3FF) < Sy && int((Pos >> 20) & 0x3FF) < Sz)
        E |= 1u << C;
    }
  }
  *Ex = E;
  return LoadKids8(B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc, Nc);
}

/* the frame records (9 bytes: Rec[i], Rec7[i]; KRecordV's structure: a warp per unit, the significant nodes of a depth
queued per warp, framed 32 at a time) and the histogram by set-D key (Hist null: the records only) */
__global__ void __launch_bounds__(1024)
KRecordD(bfs_args B, unsigned* Hist, const uint32_t* GS, uint64_t* Rec, uint8_t* Rec7, int* Ctr)
{
  __shared__ int WQ[32][64];
  __shared__ int4 KBs[4 * 32];
  extern __shared__ unsigned SmD[];
  uint32_t* Hw = (uint32_t*)SmD;
  v6_bits* Tb = (v6_bits*)((uint8_t*)SmD + V6Pad16(size_t(VDHistWords) * 4));
  tree_desc* Trees = (tree_desc*)((uint8_t*)Tb + V6Pad16(sizeof(v6_bits)));
  if (Hist)
    for (int I = threadIdx.x; I < VDHistWords; I += blockDim.x)
      Hw[I] = 0;
  V6BitsInit(Tb);
  VDKeyBasesInit(KBs);
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  __syncthreads();
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  const unsigned LtM = (1u << Lane) - 1u;
  struct add_h
  {
    uint32_t* Hw;
    unsigned* Hist;
    __device__ __forceinline__ void operator()(int K) const
    {
      if (Hist)
        VDHistAdd(Hw, Hist, K);
    }
  };
  const add_h Add{ Hw, Hist };
  for (;;)
  {
    int Ub = 0;
    if (Lane == 0)
      Ub = atomicAdd(Ctr, 1);
    const int U = __shfl_sync(0xFFFFFFFFu, Ub, 0);
    if (U >= B.NU)
      break;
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
      const int Hc = min(H - D - 1, 3);
      int Run = 0;
      int* Qw = WQ[Wi];
      int Qn = 0;
      auto Frame = [&](int Cnt) {
        if (Lane < Cnt)
        {
          const int Pk = Qw[Lane];
          uint32_t Ex;
          const uint64_t Kd = VDKids(B, T, Ui, D, Pk >> 8, &Ex);
          uint64_t RW;
          uint32_t D7;
          VDFrame(*Tb, KBs, Kd, Ex, Pk & 0xFF, Hc, Add, &RW, &D7);
          VDRecPut(Rec, Rec7, Base + Run + Lane, RW, D7);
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
  for (int I = threadIdx.x; I < VDHistWords; I += blockDim.x)
  {
    const uint32_t W = Hw[I];
    if (W & 0xFFFFu)
      atomicAdd(&Hist[2 * I], W & 0xFFFFu);
    if (W >> 16)
      atomicAdd(&Hist[2 * I + 1], W >> 16);
  }
}

/* a lane's round for KRansEncD: the table entries of its frame's symbols at the steps M 0, S 1, d 2 + j */
struct vd_tab
{
  uint4 E[9];
  int ND;  // d count
  int Has; // bit 0 M, 1 S
};

__device__ __forceinline__ void
VDRoundTab(uint64_t W, uint32_t D7, bool Has, const uint4* ETab, const int4* KBs, vd_tab& T)
{
  const uint4 Z = make_uint4(0, 0, 0, 0);
  const int Hc = int(W & 3), Ps = int((W >> 2) & 31), NEx = int((W >> 7) & 7) + 1;
  const uint32_t SM = uint32_t(W >> 10) & 0xFFu, SS = uint32_t(W >> 18) & 0xFFu;
  const bool Leaf = Hc == 0;
  const int N0 = NEx >= 2 ? __popc(SM) : 1, NR = NEx - N0;
  const bool HM = Has && NEx >= 2, HS = Has && Ps >= 1 && (Leaf || NR > 0);
  const int ND = (HS && Ps >= 2) ? __popc(SS & ((1u << NR) - 1u)) : 0;
  const int4 Kb = KBs[(Hc << 5) | Ps];
  T.ND = ND;
  T.Has = int(HM) | (int(HS) << 1);
  T.E[0] = HM ? __ldg(&ETab[Kb.x + (1 << NEx) + int(SM)]) : Z;
  T.E[1] = HS ? __ldg(&ETab[Kb.y + (Leaf ? NR << 8 : 1 << NR) + int(SS)]) : Z;
  const int DB = N0 >= 2 ? Kb.w : Kb.z, Sd = dset::DStride(Leaf);
  int Pd = -1;
#pragma unroll
  for (int J = 0; J < 7; ++J)
  {
    const uint32_t Sy = J < 6 ? uint32_t(W >> (26 + 6 * J)) & 63u : D7;
    T.E[2 + J] = J < ND ? __ldg(&ETab[DB + dset::PrevB(Pd) * Sd + int(Sy)]) : Z;
    Pd = Leaf ? int(Sy >> 1) : int(Sy);
  }
}

/* rANS encoder over the 9-byte records (KRansEncR's order: a warp's rounds from the deepest depth and the last round
backwards; a frame's symbols at the fixed steps M 0, S 1, d 2 + j, coded backwards); entries one round ahead */
__global__ void __launch_bounds__(128)
KRansEncD(bfs_args B, const uint4* ETab, uint16_t* Words, uint32_t* NWords, uint32_t* States, const uint32_t* GS,
          int NDepth, const uint64_t* Rec, const uint8_t* Rec7)
{
  __shared__ int4 KBs[4 * 32];
  VDKeyBasesInit(KBs);
  __syncthreads();
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
  const int U0 = B.WarpU[Wp], U1 = B.WarpU[Wp + 1];
  const uint64_t S1 = ChainSym(B.Base, B.Tot, B.NU, U1);
  uint16_t* WP = Words + S1; // words backwards from the end of the warp's region
  const long long C0 = clock64();
  uint32_t X = 0x80000000u | GetRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, 31);
  const uint32_t BaseL = Lane < NDepth ? GS[int64_t(Lane) * B.NU + U0] : 0; // lane d: the warp's list of depth d
  const int NfL = Lane < NDepth ? int(GS[int64_t(Lane) * B.NU + U1] - BaseL) : 0;
  auto Prev = [&](int& D, int& R) {
    if (R > 0)
    {
      --R;
      return;
    }
    for (--D; D >= 0; --D)
    {
      const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, D);
      if (Nf)
      {
        R = (Nf - 1) >> 5;
        return;
      }
    }
  };
  auto Load = [&](int D, int R, bool& Has, uint32_t& D7) -> uint64_t {
    Has = false;
    D7 = 0;
    if (D < 0)
      return 0;
    const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, D);
    const uint32_t Bs = __shfl_sync(0xFFFFFFFFu, BaseL, D);
    Has = 32 * R + Lane < Nf;
    if (!Has)
      return 0;
    const uint64_t I = uint64_t(Bs) + 32 * R + Lane;
    D7 = __ldg(&Rec7[I]);
    return __ldg(&Rec[I]);
  };
  int Da = NDepth, Ra = 0;
  Prev(Da, Ra); // the round to encode
  int Db = Da, Rb = Ra;
  Prev(Db, Rb); // the next one
  bool HasA, HasB;
  uint32_t D7a, D7b;
  const uint64_t RecA = Load(Da, Ra, HasA, D7a);
  uint64_t RecB = Load(Db, Rb, HasB, D7b);
  vd_tab Ta;
  VDRoundTab(RecA, D7a, HasA, ETab, KBs, Ta);
  unsigned long long NStepW = 0, NRound = 0;
  while (Da >= 0)
  {
    int Dc = Db, Rc = Rb;
    Prev(Dc, Rc);
    bool HasC;
    uint32_t D7c;
    const uint64_t RecC = Load(Dc, Rc, HasC, D7c); // two rounds ahead
    vd_tab Tn;
    VDRoundTab(RecB, D7b, HasB, ETab, KBs, Tn); // one round ahead
    {
      const int NdMax = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(Ta.ND)));
      const unsigned HasW = __reduce_or_sync(0xFFFFFFFFu, unsigned(Ta.Has));
      NStepW += unsigned(NdMax + __popc(HasW));
      ++NRound;
#pragma unroll
      for (int J = 6; J >= 0; --J)
        if (J < NdMax)
          RansStepE(J < Ta.ND, Ta.E[2 + J], X, WP, LtM);
#pragma unroll
      for (int J = 1; J >= 0; --J)
        if ((HasW >> J) & 1u)
          RansStepE((Ta.Has >> J) & 1, Ta.E[J], X, WP, LtM);
    }
    Da = Db;
    Ra = Rb;
    HasA = HasB;
    Ta = Tn;
    Db = Dc;
    Rb = Rc;
    HasB = HasC;
    RecB = RecC;
    D7b = D7c;
  }
  States[int64_t(Wp) * 32 + Lane] = X;
  int SbT;
  WarpExcl(31 - __clz(X), &SbT); // stored state bits (the top bit is implied)
  if (Lane == 0)
  {
    NWords[Wp] = uint32_t((Words + S1) - WP); // the words are at WP ..
    B.NSteps[Wp] = uint32_t(SbT);
    if (B.Dbg)
    {
      B.Dbg[int64_t(Wp) * 3] = NStepW | (NRound << 32);
      B.Dbg[int64_t(Wp) * 3 + 1] = (unsigned long long)(clock64() - C0);
    }
  }
}

/* decoder: v5's breadth-first frames with set D's fixed steps (M 0, S 1, d 2 + j; a step no lane uses is skipped).
Tables as KBfs6 (packed, Tb.NCtx contexts; the LUT bits in the offset word); Sh: in shared memory */
template <bool Sh> __global__ void __launch_bounds__(1024)
KBfsD(bfs_args B, v6_dec_tabs Tb)
{
  extern __shared__ uint32_t SmWD[];
  const uint32_t* Off = Tb.Off;
  const uint16_t* Cm = Tb.Cum;
  const uint8_t* Lut = Tb.Lut;
  uint8_t* Sp = (uint8_t*)SmWD;
  v6_bits* Bt = (v6_bits*)Sp;
  V6BitsInit(Bt);
  Sp += V6Pad16(sizeof(v6_bits));
  if (Sh)
  {
    uint32_t* O = (uint32_t*)Sp;
    for (int I = threadIdx.x; I < Tb.NCtx; I += blockDim.x)
      O[I] = Tb.Off[I];
    Off = O;
    Sp += V6Pad16(size_t(Tb.NCtx) * 4);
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
  /* one warp step in two parts: the active lanes decode a symbol of the table O (cumulative | LUT / 8 << 16 | (LUT
  bits - 1) << 29), then the state is renormalized (the next step's table can be loaded in between) */
  auto Dec = [&](bool Act, uint32_t O) -> uint32_t {
    uint32_t S = 0;
    if (Act)
    {
      const uint32_t Slot = X & ((1u << RansQ) - 1u);
      const uint16_t* Cc = Cm + (O & 0xFFFFu);
      S = Lut[((O >> 13) & 0xFFF8u) + (Slot >> (RansQ - 1 - int(O >> 29)))];
      /* the guess and the next 3 boundaries at once: no load chain unless the slot is more than 3 symbols past the
      guess. A boundary counts only after the ones before it (Cum[N] = 2^RansQ > the slot: the loads past a table's end
      never count) */
      const uint32_t C0 = Cc[S], C1 = Cc[S + 1], C2 = Cc[S + 2], C3 = Cc[S + 3];
#if defined(IDX2GPU_VDSTAT)
      const uint32_t S0 = S;
#endif
      const bool G1 = C1 <= Slot, G2 = G1 && C2 <= Slot, G3 = G2 && C3 <= Slot;
      const uint32_t N = uint32_t(G1) + uint32_t(G2) + uint32_t(G3);
      S += N;
      uint32_t Ca = N == 0 ? C0 : N == 1 ? C1 : N == 2 ? C2 : C3;
      uint32_t Cb = N == 0 ? C1 : N == 1 ? C2 : C3;
      if (N == 3)
      {
        Cb = Cc[S + 1];
        while (Cb <= Slot)
        {
          ++S;
          Ca = Cb;
          Cb = Cc[S + 1];
        }
      }
      X = (Cb - Ca) * (X >> RansQ) + Slot - Ca;
#if defined(IDX2GPU_VDSTAT)
      atomicAdd(&GVDStat[0], 1ull);
      atomicAdd(&GVDStat[1], (unsigned long long)(S - S0));
#endif
    }
    return S;
  };
  auto Ren = [&](bool Act) {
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
  };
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
      const bool Leafy = Has && Hc == 0;
      const int Psb = v6::PlaneBucket(Ep);
      uint32_t KLo = 0xFFFFFFFFu, KHi = 0xFFFFFFFFu; // the children's bytes
      auto SetB = [&](uint32_t Mk, uint32_t Bv) {
        const uint32_t Bb = Bv * 0x01010101u;
        const uint32_t MLo = Tbits.Spread[Mk & 15u], MHi = Tbits.Spread[Mk >> 4];
        KLo = (KLo & ~MLo) | (Bb & MLo);
        KHi = (KHi & ~MHi) | (Bb & MHi);
      };
      /* step 0: M (the children at Ep) */
      const int NEx = __popc(Ex);
      uint32_t M0 = Ex;
      {
        const bool Act = Has && NEx >= 2;
        if (__any_sync(0xFFFFFFFFu, Act))
        {
          const int Cx = Act ? dset::CtxM(Hc, Psb, NEx) : 0;
          const uint32_t Sy = Dec(Act, Off[Cx]);
          if (Act)
            M0 = (Ex & (Ex + 1u)) ? V6Pdep8(Tbits, Ex, Sy) : Sy; // (the children 0 .. NEx - 1: as is)
          Ren(Act);
        }
      }
      const int N0 = __popc(M0);
      uint32_t Sig = Has ? M0 : 0u;
      if (Has)
        SetB(M0, uint32_t(Ep));
      /* step 1: S (the significant others; leaves: | the refinement bits of M0 << |R|, flags 0x40, value 0x20) */
      const uint32_t Rm = Ex & ~M0;
      uint32_t Rem = 0;
      {
        const bool Act = Has && Ep >= 1 && (Leafy || Rm);
        if (__any_sync(0xFFFFFFFFu, Act))
        {
          const int NR = __popc(Rm);
          const int Cx = Act ? (Leafy ? dset::CtxSF(Psb, NR) : dset::CtxS(Hc, Psb, NR)) : 0;
          const uint32_t Sy = Dec(Act, Off[Cx]);
          Ren(Act);
          if (Act)
          {
            const uint32_t SR = V6Pdep8(Tbits, Rm, Sy & ((1u << NR) - 1u));
            Sig |= SR;
            if (Ep == 1)
              SetB(SR, 0u); // (at plane 0)
            else
              Rem = SR;
            if (Leafy)
            {
              const uint32_t Rf = V6Pdep8(Tbits, M0, Sy >> NR);
              KLo |= (Tbits.Spread[M0 & 15u] & 0x40404040u) | (Tbits.Spread[Rf & 15u] & 0x20202020u);
              KHi |= (Tbits.Spread[M0 >> 4] & 0x40404040u) | (Tbits.Spread[Rf >> 4] & 0x20202020u);
            }
          }
        }
      }
      /* steps 2 + j: d of the significant others */
      {
        const int CxD0 = (Has && Ep >= 2) ? dset::CtxD(Hc, dset::PsClass(Ep), 0, dset::N0B(N0)) : 0;
        uint32_t Od = Off[CxD0]; // (no previous d)
        while (__any_sync(0xFFFFFFFFu, Rem != 0))
        {
          const bool Act = Rem != 0;
          const uint32_t Sy = Dec(Act, Od);
          const int Dv = Leafy ? int(Sy >> 1) : int(Sy);
          if (Act)
            Od = Off[CxD0 + dset::PrevB(Dv) * dset::NN0]; // (the next d's table, during the renormalization)
          Ren(Act);
          if (Act)
          {
            const int C = __ffs(Rem) - 1;
            const int Pc = Ep - 1 - Dv;
            uint32_t Bv = uint32_t(Pc);
            if (Leafy && Pc >= 1)
              Bv |= 0x40u | ((Sy & 1u) << 5);
            const uint32_t Sh = 8u * uint32_t(C & 3), Mb = ~(0xFFu << Sh), Vb = Bv << Sh;
            if (C < 4)
              KLo = (KLo & Mb) | Vb;
            else
              KHi = (KHi & Mb) | Vb;
            Rem &= Rem - 1;
          }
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
