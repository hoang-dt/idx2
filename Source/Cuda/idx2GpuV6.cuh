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

/* a rANS encoder step with a v6 table entry (8 bytes: x the reciprocal, y = cumulative | (M - F) << 12 | the
reciprocal's shifts << 24 / << 25; the renormalization bound (F << 20) - 1 from F) */
__device__ __forceinline__ void
RansStepE6(bool Act, const uint2& E, uint32_t& X, uint16_t*& WP, unsigned LtM)
{
  const uint32_t MF = (E.y >> 12) & 0xFFFu;
  const uint32_t Thr = (((1u << RansQ) - MF) << (32 - RansQ)) - 1u; // (F = M: 0xFFFFFFFF, never)
  const bool Emit = Act && X > Thr;
  const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Emit);
  WP -= __popc(Bm);
  if (Emit)
    WP[__popc(Bm & LtM)] = uint16_t(X & 0xFFFFu);
  const uint32_t Xs = Emit ? X >> 16 : X;
  const uint32_t T = __umulhi(E.x, Xs);
  const uint32_t Q = (T + ((Xs - T) >> ((E.y >> 24) & 1u))) >> (E.y >> 25);
  const uint32_t Xn = Xs + (E.y & 0xFFFu) + Q * MF;
  X = Act ? Xn : Xs;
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

/* the records of the frames (KRecordV's structure: a warp per unit, the significant nodes of a depth queued per warp,
framed 32 at a time) and the histogram by compact key: 16-bit counters, two per word, in shared memory (85.5 KB: one
block per SM); a carry out of a counter (a returned 0xFFFF) is moved to the global histogram */
constexpr int V6HistWords = (v6::NHKeys + 1) / 2;

/* the key of step S of a frame (S0 <= S <= Last: a coded step) straight from its children's planes: the
candidates (existing, not significant above B = Ps - S), the new ones (plane B) and, at the joint step, the refinement
bits of those significant at Ps */
__device__ __forceinline__ int
V6StepKey(const v6_bits& Tb, uint32_t Lo, uint32_t Hi, uint32_t Ex, uint32_t Ref, int Ps, int Hc, int S, bool JR)
{
  const int B = Ps - S;
  const uint32_t B4 = uint32_t(B + 1) * 0x01010101u; // (bytes: plane + 1)
  const uint32_t SigA = (V6Bits4(__vcmpgtu4(Lo, B4)) | (V6Bits4(__vcmpgtu4(Hi, B4)) << 4)) & Ex;
  const uint32_t New = (V6Bits4(__vcmpeq4(Lo, B4)) | (V6Bits4(__vcmpeq4(Hi, B4)) << 4)) & Ex;
  const uint32_t Cand = Ex & ~SigA;
  const int NC = __popc(Cand), Psb = v6::PlaneBucket(Ps);
  const uint32_t V = V6Pext8(Tb, Cand, New);
  if (JR && Hc == 0 && S == 1)
    return v6::NHKeyS0 + v6::NHKeyS1 + (NC * v6::NPsb + Psb) * 256 + int(V | (V6Pext8(Tb, SigA, Ref) << NC));
  if (S == 0)
    return (Hc * v6::NPsb + Psb) * 508 + (1 << NC) - 4 + int(V);
  return v6::NHKeyS0 + (((min(S, 3) - 1) * v6::NHc + Hc) * v6::NPsb + Psb) * 254 + (1 << NC) - 2 + int(V);
}

/* Keys != null: every frame's symbols (compact keys, steps S0 .. Last in order) go to Keys, a unit's from its symbol
base B.Base[U] (KEncode5's counts) depth by depth; nothing is written past KeyCap (the host compares the total), and
the record is the key offset | (Last + 1) << 32 | S0 << 39 (S0: the first step is implied) for KRansEncK6. Units are
grabbed one ahead (the next grab's atomic in flight while a unit is processed). */
__global__ void __launch_bounds__(1024)
KRecordV6(bfs_args B, unsigned* Hist, const uint32_t* GS, uint64_t* Rec, int* Ctr, int JR, uint16_t* Keys,
          uint64_t KeyCap, int Ahead, int Flat)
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
  int Nx = 0;
  if (Lane == 0 && Ahead)
    Nx = atomicAdd(Ctr, 1);
  for (;;)
  {
    if (!Ahead && Lane == 0)
      Nx = atomicAdd(Ctr, 1);
    const int Ub = __shfl_sync(0xFFFFFFFFu, Nx, 0);
    if (Ub >= B.NU)
      break;
    if (Lane == 0 && Ahead)
      Nx = atomicAdd(Ctr, 1); // (the next unit)
    const int U = Ub;
    const int E = B.Exps[U];
    if (!E)
      continue;
    const uinfo Ui = B.UI[U];
    const tree_desc& T = Trees[Ui.Tree];
    const int H = T.Height;
    uint64_t KRun = Keys ? B.Base[U] : 0; // the unit's next key
    for (int D = 0; D < H; ++D)
    {
      const uint64_t Base = GS[int64_t(D) * B.NU + U];
      const int ND = T.NLeaves / T.NodeLeaves[D];
      const int8_t* Vd = B.V + Ui.NodeOff + T.VBase[D];
      int Run = 0;
      int* Qw = WQ[Wi];
      int Qn = 0;
      auto Frame = [&](int Cnt) {
        v6_frame F;
        int NK = 0, Last = -1, S0 = 0;
        if (Lane < Cnt)
        {
          const int Pk = Qw[Lane], N = Pk >> 8;
          F = V6FrameOf(B, T, Ui, D, N);
          if (!Keys)
            Rec[Base + Run + Lane] = V6PackRec(F);
          else
          {
            Last = V6Last(F, JR != 0);
            S0 = __popc(F.Ex) == 1 ? 1 : 0;
            NK = max(0, Last - S0 + 1);
          }
        }
        uint32_t KO = 0;
        bool WK = false;
        int Inc = NK, TotK = 0;
        uint64_t KB = KRun; // (the batch's first key)
        if (Keys)
        { // the frame's keys: after the batch's earlier frames
#pragma unroll
          for (int O = 1; O < 32; O <<= 1)
          {
            const int Y = __shfl_up_sync(0xFFFFFFFFu, Inc, O);
            if (Lane >= O)
              Inc += Y;
          }
          TotK = __shfl_sync(0xFFFFFFFFu, Inc, 31);
          const uint64_t Ko = KRun + uint64_t(Inc - NK);
          KO = uint32_t(Ko);
          WK = Ko + uint64_t(NK) <= KeyCap;
          KRun += uint64_t(TotK);
          if (Lane < Cnt)
            Rec[Base + Run + Lane] = uint64_t(KO) | (uint64_t(Last + 1) << 32) | (uint64_t(S0) << 39);
        }
        if (Flat && Keys)
        { /* a lane per (frame, step) of the batch: keys coalesced, a run of equal keys counted once */
          const bool WB = KB + uint64_t(TotK) <= KeyCap;
          const uint32_t FLo = Lane < Cnt ? F.Lo : 0u, FHi = Lane < Cnt ? F.Hi : 0u, FEx = Lane < Cnt ? F.Ex : 0u;
          const uint32_t FRef = Lane < Cnt ? F.Ref : 0u;
          const int FPsHc = Lane < Cnt ? (F.Ps | (F.Hc << 8) | (S0 << 16)) : 0;
          const int FSt = Inc - NK; // the frame's first key in the batch
          for (int I0 = 0; I0 < TotK; I0 += 32)
          {
            const int I = I0 + Lane;
            int Fo = 0; // the owner: the number of frames whose keys end at or before key I
#pragma unroll
            for (int St = 16; St > 0; St >>= 1)
            {
              const int C = __shfl_sync(0xFFFFFFFFu, Inc, Fo + St - 1);
              if (C <= I)
                Fo += St;
            }
            Fo = min(Fo, 31);
            const uint32_t Lo = __shfl_sync(0xFFFFFFFFu, FLo, Fo), Hi = __shfl_sync(0xFFFFFFFFu, FHi, Fo);
            const uint32_t Ex = __shfl_sync(0xFFFFFFFFu, FEx, Fo), Rf = __shfl_sync(0xFFFFFFFFu, FRef, Fo);
            const int PsHc = __shfl_sync(0xFFFFFFFFu, FPsHc, Fo), St0 = __shfl_sync(0xFFFFFFFFu, FSt, Fo);
            const bool Act = I < TotK;
            const int S = ((PsHc >> 16) & 1) + (I - St0);
            const int Key = Act ? V6StepKey(*Tb, Lo, Hi, Ex, Rf, PsHc & 0xFF, (PsHc >> 8) & 0xFF, S, JR != 0) : -1;
            if (Act && WB)
              Keys[KB + uint64_t(I)] = uint16_t(Key);
            if (Hist && (Flat & 2))
            { // (Flat 3: a count per key; runs of equal keys are rare: 2-3%)
              if (Act)
              {
                const uint32_t Sh = 16u * uint32_t(Key & 1);
                const uint32_t Old = atomicAdd(&Hw[Key >> 1], 1u << Sh);
                if (((Old >> Sh) & 0xFFFFu) == 0xFFFFu)
                {
                  if (!Sh)
                    atomicSub(&Hw[Key >> 1], 1u << 16);
                  atomicAdd(&Hist[Key], 65536u);
                }
              }
            }
            else if (Hist)
            {
              const int Kp = __shfl_up_sync(0xFFFFFFFFu, Key, 1);
              const bool Head = Act && (Lane == 0 || Key != Kp);
              const unsigned Hm = __ballot_sync(0xFFFFFFFFu, Head);
              if (Head)
              {
                const unsigned Above = Lane == 31 ? 0u : (Hm & ~((2u << Lane) - 1u));
                const int End = Above ? __ffs(Above) - 1 : min(32, TotK - I0);
                const uint32_t Ln = uint32_t(End - Lane);
                const uint32_t Sh = 16u * uint32_t(Key & 1);
                const uint32_t Old = atomicAdd(&Hw[Key >> 1], Ln << Sh);
                if (((Old >> Sh) & 0xFFFFu) + Ln > 0xFFFFu)
                {
                  if (!Sh)
                    atomicSub(&Hw[Key >> 1], 1u << 16);
                  atomicAdd(&Hist[Key], 65536u);
                }
              }
            }
          }
        }
        if (!(Flat && Keys) && Lane < Cnt && (Hist || WK))
        {
          uint32_t Kw = KO;
          V6HistFrame(*Tb, F, JR != 0, [&](int Key, uint32_t Ln) {
            if (Hist)
            {
              const uint32_t Sh = 16u * uint32_t(Key & 1);
              const uint32_t Old = atomicAdd(&Hw[Key >> 1], Ln << Sh);
              if (((Old >> Sh) & 0xFFFFu) + Ln > 0xFFFFu)
              { // the counter wrapped: 65536 to the global count (a low counter's carry leaves the high one)
                if (!Sh)
                  atomicSub(&Hw[Key >> 1], 1u << 16);
                atomicAdd(&Hist[Key], 65536u);
              }
            }
            if (WK)
              for (uint32_t J = 0; J < Ln; ++J)
                Keys[Kw++] = uint16_t(Key);
          });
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

/* the key base (-1: never occurs) and the symbol bits of context Cx of the per-plane masks or of set D */
__host__ __device__ __forceinline__ int
V6SetBase(int DSet, int Cx, int* Bits)
{
  if (DSet)
    return dset::KeyBase(Cx, Bits);
  *Bits = v6::CtxBits(Cx);
  return v6::HKeyBase(Cx);
}

__host__ __device__ __forceinline__ int
V6SetNCtx(int DSet)
{
  return DSet ? dset::NCtx : v6::NCtx;
}

/* encoder model, one warp per context: the stored table (normalized 12-bit frequencies, KNormFreq's rule) or the
default model (Prior, + patches: the symbols it lacks get frequency 1, taken from its most frequent symbol), whichever
codes the context's symbols with fewer bits (tables included). Out: the chosen frequencies (Fq, 256 per context), the
choice (Pres: 0 absent, 1 default, 2 stored), the KRansEncR6 entries by compact key, the serialized bits (Len). */
__global__ void __launch_bounds__(32)
KNormFreq6(const unsigned* Hist, const uint16_t* Prior, uint16_t* Fq, uint8_t* Pres, uint2* ETab, uint32_t* Len,
           int UsePrior, int DSet = 0, uint4* ETab4 = nullptr)
{ // ETab4: the entries in KRansEncR's 16-byte format instead (magic, emit threshold, cumulative, M - F | shifts)
  const int Cx = blockIdx.x, Lane = threadIdx.x;
  int CBits;
  const int KB = V6SetBase(DSet, Cx, &CBits);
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
  const int N = 1 << CBits;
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
      if (ETab4)
        ETab4[KB + Sy] = make_uint4(Mg, (Fu << (32 - RansQ)) - 1u, uint32_t(Acc + Ex),
                                    ((1u << RansQ) - Fu) | (uint32_t(min(L, 1)) << 16) | (uint32_t(max(L - 1, 0)) << 24));
      else
        ETab[KB + Sy] = make_uint2(Mg, uint32_t(Acc + Ex) | (((1u << RansQ) - Fu) << 12) | (uint32_t(min(L, 1)) << 24) |
                                         (uint32_t(max(L - 1, 0)) << 25));
    }
    Acc += Tk;
  }
}

/* the tables' offsets (exclusive scan of the lengths), the zeroed output words, the size in bytes (-1: overflow).
One block. */
__global__ void __launch_bounds__(1024)
KTabScan6(const uint32_t* Len, uint64_t* Off, uint32_t* Out, int TabCapWords, int* Bytes, int DSet = 0,
          const uint8_t* Pres = nullptr)
{ // set D: Bytes[1] = MaxPs (the largest smallest-Ps of the contexts present); the region starts with gamma(MaxPs + 1)
  // and holds only the contexts whose smallest Ps is <= MaxPs
  __shared__ uint64_t Sm64[32];
  __shared__ uint64_t STot;
  __shared__ int SMax;
  const int NC = V6SetNCtx(DSet);
  uint64_t Carry = 0;
  int MaxPs = 99;
  if (DSet)
  {
    if (threadIdx.x == 0)
      SMax = 0;
    __syncthreads();
    int M = 0;
    for (int I = threadIdx.x; I < NC; I += blockDim.x)
      if (Pres[I])
        M = max(M, dset::CtxMinPs(I));
    atomicMax(&SMax, M);
    __syncthreads();
    MaxPs = SMax;
    Carry = uint64_t(GammaLen(uint32_t(MaxPs + 1)));
    if (threadIdx.x == 0)
      Bytes[1] = MaxPs;
  }
  for (int I0 = 0; I0 < NC; I0 += blockDim.x)
  {
    const int I = I0 + threadIdx.x;
    const uint64_t V = (I < NC && (!DSet || dset::CtxMinPs(I) <= MaxPs)) ? uint64_t(Len[I]) : 0;
    uint64_t Tt;
    const uint64_t E = BlockExcl64(V, &Tt, Sm64);
    if (I < NC)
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
           const uint16_t* Prior, int DSet = 0)
{
  const int Cx = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), Lane = threadIdx.x & 31;
  const int NC = V6SetNCtx(DSet);
  if (DSet && Cx == 0 && Lane == 0 && Bytes[0] >= 0)
    OrBits(Out, 0, GammaCode(uint32_t(Bytes[1] + 1)), GammaLen(uint32_t(Bytes[1] + 1))); // (MaxPs)
  int CBits = 0;
  const int KB = Cx < NC ? V6SetBase(DSet, Cx, &CBits) : -1;
  if (Cx >= NC || *Bytes < 0 || KB < 0 || !Pres[Cx] || (DSet && dset::CtxMinPs(Cx) > Bytes[1]))
    return;
  const uint64_t P0 = Off[Cx];
  const bool Def = Pres[Cx] == 1;
  if (Lane == 0)
    OrBits(Out, P0, Def ? 1u : 3u, 2); // present, then stored (1) / default (0)
  const uint16_t* Fo = Fq + size_t(Cx) * 256;
  const int N = 1 << CBits;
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
KRansEncR6(bfs_args B, const uint2* ETab, uint16_t* Words, uint32_t* NWords, uint32_t* States, const uint32_t* GS,
           int NDepth, const uint64_t* Rec, int JR)
{
  __shared__ v6_bits Tb;
  V6BitsInit(&Tb);
  __syncthreads();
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
      uint2 E = __ldg(&ETab[max(Key, 0)]);
      int Key1 = -1;
      uint2 E1 = make_uint2(0, 0);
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
        const uint2 E2 = __ldg(&ETab[max(Key2, 0)]);
        RansStepE6(Key >= 0, E, X, WP, LtM);
        Key = Key1;
        E = E1;
        Key1 = Key2;
        E1 = E2;
      }
      if (MaxL >= 1)
      {
        RansStepE6(Key >= 0, E, X, WP, LtM); // step 1
        RansStepE6(Key1 >= 0, E1, X, WP, LtM); // step 0
      }
      else
        RansStepE6(Key >= 0, E, X, WP, LtM);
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

/* the key of step S of a lane's frame (keys KO .. KO + Last - S0 for the steps S0 .. Last), -1: no symbol */
__device__ __forceinline__ int
V6KeyAt(const uint16_t* Keys, uint32_t KO, int S0, int Last, int S)
{
  return (S >= S0 && S <= Last) ? int(__ldg(&Keys[KO + uint32_t(S - S0)])) : -1;
}

/* rANS encoder over recorded keys (KRecordV6 with Keys): KRansEncR6's order. Rounds are short (a few steps), so the
loads are pipelined across rounds: the records two rounds ahead, the next round's first keys during this round, the
table entries of a round's first steps at its start and the later steps' keys / entries a few steps ahead */
__global__ void __launch_bounds__(128)
KRansEncK6(bfs_args B, const uint2* ETab, uint16_t* Words, uint32_t* NWords, uint32_t* States, const uint32_t* GS,
           int NDepth, const uint64_t* Rec, const uint16_t* Keys)
{
  constexpr int KD = 8, ED = 4;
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
  /* round A (being coded) and round B (next): key offset, first step, last step, longest frame, first keys */
  uint32_t KOa = uint32_t(RecA), KOb = uint32_t(RecB);
  int La = HasA ? int((RecA >> 32) & 63u) - 1 : -1, S0a = int((RecA >> 39) & 1u);
  int Lb = HasB ? int((RecB >> 32) & 63u) - 1 : -1, S0b = int((RecB >> 39) & 1u);
  int MLa = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(La + 1))) - 1;
  int MLb = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(Lb + 1))) - 1;
  int Ka[KD], Kb[KD];
  uint2 Ea[ED];
#pragma unroll
  for (int J = 0; J < KD; ++J)
    Ka[J] = V6KeyAt(Keys, KOa, S0a, La, MLa - J);
#pragma unroll
  for (int J = 0; J < KD; ++J)
    Kb[J] = V6KeyAt(Keys, KOb, S0b, Lb, MLb - J);
#pragma unroll
  for (int J = 0; J < ED; ++J)
    Ea[J] = __ldg(&ETab[max(Ka[J], 0)]);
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
    NStepW += unsigned(MLa + 1);
    ++NRound;
    for (int S = MLa; S >= 0; --S)
    {
      const uint2 En = __ldg(&ETab[max(Ka[ED], 0)]);
      const int Kn = V6KeyAt(Keys, KOa, S0a, La, S - KD);
      RansStepE6(Ka[0] >= 0, Ea[0], X, WP, LtM);
#pragma unroll
      for (int J = 0; J + 1 < KD; ++J)
        Ka[J] = Ka[J + 1];
      Ka[KD - 1] = Kn;
#pragma unroll
      for (int J = 0; J + 1 < ED; ++J)
        Ea[J] = Ea[J + 1];
      Ea[ED - 1] = En;
    }
    /* B becomes the coded round (its first keys are loaded), C the next */
    KOa = KOb;
    La = Lb;
    S0a = S0b;
    MLa = MLb;
#pragma unroll
    for (int J = 0; J < KD; ++J)
      Ka[J] = Kb[J];
#pragma unroll
    for (int J = 0; J < ED; ++J)
      Ea[J] = __ldg(&ETab[max(Ka[J], 0)]);
    KOb = uint32_t(RecC);
    Lb = HasC ? int((RecC >> 32) & 63u) - 1 : -1;
    S0b = int((RecC >> 39) & 1u);
    MLb = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(Lb + 1))) - 1;
#pragma unroll
    for (int J = 0; J < KD; ++J)
      Kb[J] = V6KeyAt(Keys, KOb, S0b, Lb, MLb - J);
    Pa = Pb;
    Pb = Pc;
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

/* KRansEncK6 with a deeper pipeline across rounds. Rounds are short (~4 steps): KRansEncK6 issued a round's first
table entries at its start and its keys one round before, so every round began with a wait for L2 / DRAM. Here the
records are loaded 5 rounds ahead, a round's keys 2 rounds ahead (from its record, loaded 3 rounds before) and its
first table entries 1 round ahead; within a round as KRansEncK6. Same words. */
struct v6_rnd
{
  uint32_t KO; // the first key of the lane's frame
  int L, S0;   // its last step (-1: no frame), first step
  int ML;      // the round's last step (-1: none)
};

__device__ __forceinline__ uint64_t
V6LoadRec(const uint64_t* Rec, int2 P, int NfL, uint32_t BaseL, int Lane, bool* Has)
{
  if (P.x < 0)
  {
    *Has = false;
    return 0;
  }
  const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, P.x);
  const uint32_t Bs = __shfl_sync(0xFFFFFFFFu, BaseL, P.x);
  *Has = 32 * P.y + Lane < Nf;
  return *Has ? __ldg(&Rec[uint64_t(Bs) + 32 * P.y + Lane]) : 0;
}

__device__ __forceinline__ v6_rnd
V6Round(uint64_t R, bool Has)
{
  v6_rnd X;
  X.KO = uint32_t(R);
  X.L = Has ? int((R >> 32) & 63u) - 1 : -1;
  X.S0 = int((R >> 39) & 1u);
  X.ML = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(X.L + 1))) - 1;
  return X;
}

__device__ __forceinline__ int2
V6PrevRoundOr(int2 P, int NfL)
{
  return P.x >= 0 ? V6PrevRound(P, NfL) : make_int2(-1, 0);
}

__global__ void __launch_bounds__(128)
KRansEncK6D(bfs_args B, const uint2* ETab, uint16_t* Words, uint32_t* NWords, uint32_t* States, const uint32_t* GS,
            int NDepth, const uint64_t* Rec, const uint16_t* Keys)
{
  constexpr int KD = 8, ED = 4;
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
  /* rounds A (coded), B (keys + first entries in flight), C (keys in flight), D, E (records in flight) */
  int2 Pa = V6PrevRound(make_int2(NDepth, 0), NfL);
  int2 Pb = V6PrevRoundOr(Pa, NfL), Pc = V6PrevRoundOr(Pb, NfL), Pd = V6PrevRoundOr(Pc, NfL), Pe = V6PrevRoundOr(Pd, NfL);
  bool Ha, Hb, Hc, Hd, He;
  const uint64_t RA = V6LoadRec(Rec, Pa, NfL, BaseL, Lane, &Ha);
  const uint64_t RB = V6LoadRec(Rec, Pb, NfL, BaseL, Lane, &Hb);
  const uint64_t RC = V6LoadRec(Rec, Pc, NfL, BaseL, Lane, &Hc);
  uint64_t RD = V6LoadRec(Rec, Pd, NfL, BaseL, Lane, &Hd);
  uint64_t RE = V6LoadRec(Rec, Pe, NfL, BaseL, Lane, &He);
  v6_rnd Qa = V6Round(RA, Ha), Qb = V6Round(RB, Hb), Qc = V6Round(RC, Hc);
  int Ka[KD], Kb[KD], Kc[KD];
#pragma unroll
  for (int J = 0; J < KD; ++J)
  {
    Ka[J] = V6KeyAt(Keys, Qa.KO, Qa.S0, Qa.L, Qa.ML - J);
    Kb[J] = V6KeyAt(Keys, Qb.KO, Qb.S0, Qb.L, Qb.ML - J);
    Kc[J] = V6KeyAt(Keys, Qc.KO, Qc.S0, Qc.L, Qc.ML - J);
  }
  uint2 Ea[ED], Eb[ED];
#pragma unroll
  for (int J = 0; J < ED; ++J)
  {
    Ea[J] = __ldg(&ETab[max(Ka[J], 0)]);
    Eb[J] = __ldg(&ETab[max(Kb[J], 0)]);
  }
  unsigned long long NStepW = 0, NRound = 0; // (debug: IDX2GPU_WARPSTAT)
  while (Pa.x >= 0)
  {
    /* the record of round F (5 ahead) */
    const int2 Pf = V6PrevRoundOr(Pe, NfL);
    bool Hf;
    const uint64_t RF = V6LoadRec(Rec, Pf, NfL, BaseL, Lane, &Hf);
    NStepW += unsigned(Qa.ML + 1);
    ++NRound;
    for (int S = Qa.ML; S >= 0; --S)
    {
      const uint2 En = __ldg(&ETab[max(Ka[ED], 0)]);
      const int Kn = V6KeyAt(Keys, Qa.KO, Qa.S0, Qa.L, S - KD);
      RansStepE6(Ka[0] >= 0, Ea[0], X, WP, LtM);
#pragma unroll
      for (int J = 0; J + 1 < KD; ++J)
        Ka[J] = Ka[J + 1];
      Ka[KD - 1] = Kn;
#pragma unroll
      for (int J = 0; J + 1 < ED; ++J)
        Ea[J] = Ea[J + 1];
      Ea[ED - 1] = En;
    }
    /* B becomes the coded round (keys and first entries ready), C the next (its first entries issued now), D gives
    the round after (its keys issued now) */
    Qa = Qb;
#pragma unroll
    for (int J = 0; J < KD; ++J)
      Ka[J] = Kb[J];
#pragma unroll
    for (int J = 0; J < ED; ++J)
      Ea[J] = Eb[J];
    Qb = Qc;
#pragma unroll
    for (int J = 0; J < KD; ++J)
      Kb[J] = Kc[J];
#pragma unroll
    for (int J = 0; J < ED; ++J)
      Eb[J] = __ldg(&ETab[max(Kb[J], 0)]);
    Qc = V6Round(RD, Hd);
#pragma unroll
    for (int J = 0; J < KD; ++J)
      Kc[J] = V6KeyAt(Keys, Qc.KO, Qc.S0, Qc.L, Qc.ML - J);
    RD = RE;
    Hd = He;
    RE = RF;
    He = Hf;
    Pa = Pb;
    Pb = Pc;
    Pc = Pd;
    Pd = Pe;
    Pe = Pf;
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
  int NCtx;             // contexts (v6::NCtx, dset::NCtx)
  const uint8_t* LB;    // set D: the LUT bits per context (the tables end at their last symbol with a frequency)
};

/* decoder: KBfs<true> with v6 frames (one step per plane; see idx2V6.h). Sh: the tables are copied to shared
memory (Tb.InShared): the table pointers are then shared-memory pointers for the compiler (shared loads; a pointer that
may point to either space makes every table load a generic load, ~1.3x slower steps) */
template <bool Sh> __global__ void __launch_bounds__(1024)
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
  if (Sh)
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
  /* one warp step: the active lanes decode a symbol of context Cx (Lb: its LUT bits) */
  auto Step = [&](bool Act, int Cx, int Lb) -> uint32_t {
    uint32_t S = 0;
    if (Act)
    {
      const uint32_t Slot = X & ((1u << RansQ) - 1u);
      const uint32_t O = Off[Cx];
      const uint16_t* Cc = Cm + (O & 0xFFFFu);
      S = Lut[(O >> 16) + (Slot >> (RansQ - Lb))];
      /* both bounds of the guessed symbol at once (the loop carries them: no reload after it) */
      uint32_t C0 = Cc[S], C1 = Cc[S + 1];
      while (C1 <= Slot)
      {
        ++S;
        C0 = C1;
        C1 = Cc[S + 1];
      }
      X = (C1 - C0) * (X >> RansQ) + Slot - C0;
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
      /* the number of candidates, kept apart from Cand: the next step's context and the loop's end need only the
      count, popc(the symbol's mask bits), not Cand (= Cand & ~pdep(Cand, symbol), a chain of table loads) */
      int NCand = __popc(Ex);
      bool Done = !Has;
      for (int S = 0;; ++S)
      {
        const int Bp = Ep - S;
        const bool Joint = JRf && S == 1;
        if (!Done && (Bp < 0 || (!NCand && !Joint)))
          Done = true;
        if (!__any_sync(0xFFFFFFFFu, !Done))
          break;
        const bool Impl = !Done && S == 0 && NCand == 1;
        const bool Act = !Done && !Impl;
        const int Cx = Joint ? v6::JointCtx(NCand, Psb) : CxB + min(S, 3) * (v6::NCandV * v6::NPsb) + NCand * v6::NPsb;
        const uint32_t Sy = Step(Act, Cx, Joint ? 7 : min(NCand + 1, 7)); // (V6LutBits)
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
          NCand -= Impl ? 1 : __popc(Sy & ((1u << NCand) - 1u)); // (= popc(Newly))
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
