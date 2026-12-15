/* Stream v7 on the GPU (included by idx2Gpu.cu). The format is the CPU codec's (Source/Core/idx2V7Codec.cpp; the shared
pieces in idx2V7Format.h): the plan's transform, weights and quantization, the units in v7 order (levels finest first,
bricks in v1.2's order (BuildLayout), the subbands of a brick together), warps of units coded with 32 rANS lanes, symbol set T (one symbol per
existing child of a significant node), tails per warp in raster order.

Decoder: the exponent table (KTopTableDec, then KSegTablesDec7), the warp directory and the model (host), the symbols
(KBfs7: one CUDA warp per v7 warp, the frames of a depth 32 per round, step c = child c of every lane; the node planes to
DV, the tail bits of each unit, then the units' first tail bits in their warp), the values (KRecon in raster order), the
inverse transform. */

/* the decoder's tables (Decompress7, K7DTabs): per context Off = cumulative offset | LUT offset / 8 << 16 | (LUT bits - 1)
<< 29, the packed cumulative tables (each up to its last symbol with a frequency) and LUTs */
struct dec7_tabs
{
  const uint32_t* Off;  // [NCtx]
  const uint16_t* Cum;  // packed
  const uint8_t* Lut;   // packed
  int CumN, LutN;       // entries
  int InShared;         // copied to shared memory by KBfs7
  int NCtx;             // contexts (idx2v7::NCtx)
};

/* the warps' symbols (one CUDA warp per v7 warp) */
struct bfs7_args
{
  const uinfo* UI;        // by plan unit
  const uint8_t* Exps;    // by plan unit
  int8_t* V;              // node planes (KEncode5 layout)
  const uint32_t* LeafPos;
  const tree_desc* Trees;
  int NTrees, NU, NW, MaxFr; // (NW: the CUDA warps, one per decoded stream warp)
  const int* WList;       // (a part) the stream warps decoded, [NW]; null: all
  const int* WarpU;       // [stream warps + 1] first v7 unit of each warp
  const int* Ord;         // v7 unit -> plan unit
  uint64_t* Front;        // [2][NU * MaxFr] frames (plan unit << 32 | node << 8 | plane)
  const uint8_t* Region;  // the symbol segments
  const uint64_t* SegOff; // [NW + 1]
  const uint32_t* TailB;  // [NW] tail bytes of each warp (a check)
  uint32_t* Carry;        // per warp 31 words: its final states (lane l: bits [31 l, 31 l + 31)), zeroed
  uint32_t* UBits;        // by plan unit: its tail bits
  uint64_t* UnitOff;      // by plan unit: warp << 32 | its first bit in the warp's tails
  const int* NEList;      // the v7 positions of the non-empty units, in order
  const uint32_t* NEPre;  // [NU + 1] the non-empty units before each v7 position
  int* Error;
  unsigned long long* Dbg; // (IDX2GPU_V7STAT) per warp: rounds, steps, active lane steps, searches, clocks, units, frames
};

/* cp.async (sm_80+): 4 bytes global -> shared (Bytes 0: zero fill), groups */
__device__ __forceinline__ void
CpAsync4(uint32_t SmAddr, const void* G, int Bytes)
{
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(SmAddr), "l"(G), "r"(Bytes) : "memory");
}
/* 16 bytes global -> shared (both 16-byte aligned; L2 only) */
__device__ __forceinline__ void
CpAsync16(uint32_t SmAddr, const void* G)
{
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(SmAddr), "l"(G) : "memory");
}
/* a block's copy of Bytes (rounded up to 16; both ends 16-byte aligned and padded) by 16-byte cp.async (no wait) */
__device__ __forceinline__ void
CpBlock16(void* Dst, const void* Src, size_t Bytes)
{
  const uint32_t D = uint32_t(__cvta_generic_to_shared(Dst));
  const int N = int((Bytes + 15) / 16);
  for (int I = threadIdx.x; I < N; I += blockDim.x)
    CpAsync16(D + 16u * uint32_t(I), (const uint8_t*)Src + 16 * size_t(I));
}
__device__ __forceinline__ void
CpCommit()
{
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N> __device__ __forceinline__ void
CpWait()
{
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

constexpr int Ring7 = 256; // a warp's ring of 16-bit words in shared memory: 4 chunks of 64, filled by cp.async

/* one CUDA warp per v7 warp. A round = 32 frames of a depth (lane l: frame 32 r + l); its steps are the children c
present in any lane (ascending), each decoding one symbol in every lane whose frame has child c (renormalizations in
lane order). The words come from a ring in shared memory, 3 chunks ahead. Dbg: per-warp statistics (B.Dbg). */
template <bool Sh, bool Dbg> __global__ void __launch_bounds__(1024)
KBfs7(bfs7_args B, dec7_tabs Tb)
{
  extern __shared__ uint32_t SmW7[];
  const uint32_t* Off = Tb.Off;
  const uint16_t* Cm = Tb.Cum;
  const uint8_t* Lut = Tb.Lut;
  uint8_t* Sp = (uint8_t*)SmW7;
  if (Sh)
  { /* the tables by 16-byte asynchronous copies (all in flight at once; the regions are 16-byte aligned and padded in
    both memories) */
    uint32_t* O = (uint32_t*)Sp;
    CpBlock16(O, Tb.Off, size_t(Tb.NCtx) * 4);
    Off = O;
    Sp += Pad16(size_t(Tb.NCtx) * 4);
    uint16_t* C = (uint16_t*)Sp;
    CpBlock16(C, Tb.Cum, size_t((Tb.CumN + 1) / 2) * 4);
    Cm = C;
    Sp += Pad16(size_t((Tb.CumN + 1) / 2) * 4);
    uint8_t* L = Sp;
    CpBlock16(L, Tb.Lut, size_t((Tb.LutN + 3) / 4) * 4);
    Lut = L;
    Sp += Pad16(size_t((Tb.LutN + 3) / 4) * 4);
    CpCommit();
  }
  tree_desc* Trees = (tree_desc*)Sp;
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  Sp += Pad16(size_t(B.NTrees) * sizeof(tree_desc));
  uint16_t* Rg = (uint16_t*)Sp + (threadIdx.x >> 5) * Ring7;
  if (Sh)
    CpWait<0>();
  __syncthreads();
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wi = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wi >= B.NW)
    return;
  const int Wp = B.WList ? B.WList[Wi] : Wi;
  const int U0 = B.WarpU[Wp], U1 = B.WarpU[Wp + 1];
  const long long Clk0 = Dbg ? clock64() : 0;
  unsigned long long NRounds = 0, NSteps = 0, NAct = 0, NSearch = 0, NFrames = 0;
  uint64_t* FA = B.Front + int64_t(U0) * B.MaxFr;
  uint64_t* FB = B.Front + int64_t(B.NU) * B.MaxFr + int64_t(U0) * B.MaxFr;
  uint32_t X = 0;
  const uint32_t* Wd32 = nullptr;
  int NWd32 = 0;
  {
    const uint8_t* Sg = B.Region + B.SegOff[Wp];
    const int Lb = 17 + ((Sg[Lane >> 1] >> (4 * (Lane & 1))) & 15);
    int SbT;
    const int SbO = WarpExcl(Lb - 1, &SbT);
    X = (1u << (Lb - 1)) | GetRun((const uint32_t*)(Sg + 16), uint64_t(SbO), Lb - 1);
    const int Hb = 16 + (SbT + 31) / 32 * 4;
    Wd32 = (const uint32_t*)(Sg + Hb);
    NWd32 = int((B.SegOff[Wp + 1] - B.SegOff[Wp] - Hb) / 4);
  }
  /* the word ring: chunk K (32 x 4 bytes) in slot K & 3 */
  const uint32_t RgS = uint32_t(__cvta_generic_to_shared(Rg));
  auto Fetch = [&](int K) {
    const int I = K * 32 + Lane;
    CpAsync4(RgS + uint32_t(((K & 3) * 64 + 2 * Lane) * 2), Wd32 + (I < NWd32 ? I : 0), I < NWd32 ? 4 : 0);
    CpCommit();
  };
  Fetch(0);
  Fetch(1);
  Fetch(2);
  Fetch(3);
  CpWait<2>();
  __syncwarp();
  int Ptr = 0, Chunk = 0;
  /* the roots (full units first); the unit tail bits start at 0 (a single coefficient: its E bits) */
  int NF = 0;
  const int J0 = int(B.NEPre[U0]), J1 = int(B.NEPre[U1]); // (the warp's non-empty units: NEList[J0 .. J1))
  for (int Pass = 0; Pass < 2; ++Pass)
    for (int R = J0; R < J1; R += 32)
    {
      const int J = R + Lane;
      int E = 0, P = 0;
      if (J < J1)
      {
        P = B.Ord[B.NEList[J]];
        E = B.Exps[P];
        const uinfo Ui = B.UI[P];
        const int H = Trees[Ui.Tree].Height;
        if (Pass == 0)
          B.UBits[P] = (E && H == 0) ? uint32_t(E) : 0u;
        if (H < 1 || int((Ui.Sb >> 30) & 1u) != (Pass == 0 ? 1 : 0))
          E = 0;
      }
      const unsigned M = __ballot_sync(0xFFFFFFFFu, E != 0);
      if (E)
        FA[NF + __popc(M & LtM)] = (uint64_t(uint32_t(P)) << 32) | uint64_t(E - 1);
      NF += __popc(M);
    }
  __syncwarp();
  uint32_t Bad = 0;
  for (int D = 0; NF > 0; ++D)
  {
    int NN = 0;
    /* the frames two rounds ahead, their unit info one round ahead (from a frame already loaded) */
    uint64_t Fn = Lane < NF ? FA[Lane] : 0, Fn2 = 32 + Lane < NF ? FA[32 + Lane] : 0;
    uinfo Un = {};
    if (Lane < NF)
      Un = B.UI[int(Fn >> 32)];
    for (int R = 0; R < NF; R += 32)
    {
      const int I = R + Lane;
      const bool Has = I < NF;
      const uint64_t F = Fn;
      const uinfo Ui = Un;
      Fn = Fn2;
      if (I + 32 < NF)
        Un = B.UI[int(Fn >> 32)];
      if (I + 64 < NF)
        Fn2 = FA[I + 64];
      if (Dbg)
      {
        ++NRounds;
        NFrames += uint64_t(min(32, NF - R));
      }
      const int P = int(F >> 32), Node = int((F >> 8) & 0xFFFFFu), Ps = int(F & 0xFF);
      int Nc = 0, H = 0, Leaf = 0;
      uint32_t Ex = 0, CtxB = 0;
      int8_t* Pk = nullptr;
      if (Has)
      {
        const tree_desc& T = Trees[Ui.Tree];
        H = T.Height;
        Nc = T.NChildren[D];
        Leaf = D + 1 == H ? 1 : 0;
        CtxB = uint32_t(idx2v7::CtxOf(min(H - D - 1, 3), idx2v7::PsClass(Ps), 0));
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
      /* the context of the next child: CtxB + previous-sibling state x 4 + count state (0, or 1 when it is the last
      existing child; 2: one sibling at Ps so far; 3: more) */
      const uint32_t Hi = Ex ? 31u - __clz(Ex) : 0u;
      const uint32_t Ex2 = Ex & ~(1u << Hi);
      const int SL = Ex2 ? int(31u - __clz(Ex2)) : -1; // (the next existing child after SL is the last one)
      uint32_t Ctx = CtxB + ((Ex & (Ex - 1u)) == 0 ? 1u : 0u);
      uint32_t KLo = 0xFFFFFFFFu, KHi = 0xFFFFFFFFu; // the children's bytes (0xFF: insignificant or absent)
      uint32_t Cn = 0, TBits = 0;
      const uint32_t LeafM = Leaf ? 0xFFFFFFFFu : 0u;
      const uint32_t AllEx = __reduce_or_sync(0xFFFFFFFFu, Ex);
      auto Step = [&](const int C, const bool Act) {
        /* straight-line for every lane (the inactive ones keep their state) */
        if (Dbg)
        {
          ++NSteps;
          NAct += __popc(__ballot_sync(0xFFFFFFFFu, Act));
        }
        /* the symbol: the LUT's guess and the 3 boundaries after it (a boundary counts only after the ones before it:
        the loads past a table's end read the next table), further only rarely */
        const uint32_t O = Off[Ctx];
        const uint32_t Slot = X & ((1u << RansQ) - 1u);
        uint32_t Sy = Lut[((O >> 13) & 0xFFF8u) + (Slot >> (RansQ - 1 - int(O >> 29)))];
        const uint16_t* Cc = Cm + (O & 0xFFFFu) + Sy;
        const uint32_t C0 = Cc[0], C1 = Cc[1], C2 = Cc[2], C3 = Cc[3];
        const bool G1 = C1 <= Slot, G2 = G1 & (C2 <= Slot), G3 = G2 & (C3 <= Slot);
        Sy += uint32_t(G1) + uint32_t(G2) + uint32_t(G3);
        uint32_t Ca = G2 ? (G3 ? C3 : C2) : (G1 ? C1 : C0);
        uint32_t Cz = G2 ? C3 : (G1 ? C2 : C1);
        if (G3 && Act)
        {
          const uint16_t* Ct = Cm + (O & 0xFFFFu);
          Cz = Ct[Sy + 1];
          while (Cz <= Slot)
          {
            ++Sy;
            Ca = Cz;
            Cz = Ct[Sy + 1];
            if (Dbg)
              ++NSearch;
          }
        }
        const uint32_t Xn = (Cz - Ca) * (X >> RansQ) + Slot - Ca;
        X = Act ? Xn : X;
        /* the renormalization: the lanes that need a word take the next ones in lane order */
        const bool Need = Act && X < uint32_t(RansL);
        const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Need);
        const uint32_t Wv = Rg[(Ptr + __popc(Bm & LtM)) & (Ring7 - 1)];
        X = Need ? (X << 16) | Wv : X;
        Ptr += __popc(Bm);
        if ((Ptr >> 6) != Chunk) // (warp-uniform) the chunk before is consumed: its slot takes chunk + 4
        {
          __syncwarp();
          Fetch(Chunk + 4);
          ++Chunk;
          CpWait<2>();
          __syncwarp();
        }
        /* the effects: the child's byte, the context of the next child */
        const int Sv = int(Sy >> Leaf);
        const int Pc = Ps - Sv;
        const uint32_t Rf = Pc > 0 ? (0x40u | ((Sy & 1u) << 5)) & LeafM : 0u;
        const uint32_t Bv = Pc < 0 ? 0xFFu : (uint32_t(Pc) | Rf);
        const uint32_t Pv = Pc < 0 ? 5u : 1u + uint32_t(min(Sv, 3));
        const uint32_t Cq = min(2u, Cn + uint32_t(Sv == 0));
        const uint32_t Ctn = CtxB + Pv * 4u + (Cq ? Cq + 1u : uint32_t(C == SL));
        Ctx = Act ? Ctn : Ctx;
        Cn = Act ? Cq : Cn;
        TBits += (Act && Pc >= 0) ? uint32_t(max(Pc, 1)) & LeafM : 0u;
        Bad |= uint32_t(Act && Sv > Ps + 1);
        const uint32_t Sh8 = 8u * uint32_t(C & 3), Mk = Act ? 0xFFu << Sh8 : 0u;
        if (C < 4)
          KLo = (KLo & ~Mk) | ((Bv << Sh8) & Mk);
        else
          KHi = (KHi & ~Mk) | ((Bv << Sh8) & Mk);
      };
      if (__all_sync(0xFFFFFFFFu, Ex == 0xFFu))
      { /* every lane: 8 children (the child index a constant, every lane active) */
#pragma unroll
        for (int C = 0; C < 8; ++C)
          Step(C, true);
      }
      else
        for (uint32_t M = AllEx; M; M &= M - 1u)
        {
          const int C = __ffs(M) - 1;
          Step(C, (Ex >> C) & 1u);
        }
      if (Has)
      {
        if (Nc == 8)
          *(uint2*)Pk = make_uint2(KLo, KHi);
        else if (Nc == 4)
          *(uint32_t*)Pk = KLo;
        else
          for (int C = 0; C < Nc; ++C)
            Pk[C] = int8_t((C < 4 ? KLo >> (8 * C) : KHi >> (8 * (C - 4))) & 0xFFu);
      }
      /* the leaf frames' tail bits to their units (a unit's frames are on neighbouring lanes) */
      const bool Lf = Has && Leaf;
      if (__any_sync(0xFFFFFFFFu, Lf))
      {
        const unsigned Gm = __match_any_sync(0xFFFFFFFFu, Lf ? P : -1);
        const unsigned Sum = __reduce_add_sync(Gm, Lf ? TBits : 0u);
        if (Lf && Lane == __ffs(Gm) - 1 && Sum)
          atomicAdd(&B.UBits[P], Sum);
      }
      /* the next depth's frames: the significant internal children (bytes != 0xFF, 4 at a time) */
      auto NotFF = [](uint32_t K) -> uint32_t {
        const uint32_t T = ~K;
        const uint32_t Nz = (((T & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | T) & 0x80808080u;
        return (Nz * 0x00204081u) >> 28;
      };
      const uint32_t Push = (Has && !Leaf) ? (NotFF(KLo) | (NotFF(KHi) << 4)) & ((1u << Nc) - 1u) : 0u;
      int Tn;
      int O = NN + WarpExcl(__popc(Push), &Tn);
      for (uint32_t M = Push; M; M &= M - 1)
      {
        const int C = __ffs(M) - 1;
        const uint32_t Pl = (C < 4 ? KLo >> (8 * C) : KHi >> (8 * (C - 4))) & 0xFFu;
        FB[O++] = (uint64_t(uint32_t(P)) << 32) | (uint64_t(Node * Nc + C) << 8) | uint64_t(Pl);
      }
      NN += Tn;
    }
    uint64_t* Tmp = FA;
    FA = FB;
    FB = Tmp;
    NF = NN;
    __syncwarp();
  }
  CpWait<0>();
  PutRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, X & 0x7FFFFFFFu, 31);
  /* the units' first bits in the warp's tails (v7 order) */
  __threadfence();
  __syncwarp();
  uint32_t Run = 0;
  for (int R = J0; R < J1; R += 32) // (the empty units take no tail bits and are never read)
  {
    const int J = R + Lane;
    int P = 0;
    uint32_t Bits = 0;
    if (J < J1)
    {
      P = B.Ord[B.NEList[J]];
      Bits = __ldcg(&B.UBits[P]);
    }
    int Tot;
    const int Ex = WarpExcl(int(Bits), &Tot);
    if (J < J1)
      B.UnitOff[P] = (uint64_t(uint32_t(Wp)) << 32) | uint64_t(Run + uint32_t(Ex));
    Run += uint32_t(Tot);
  }
  Bad |= uint32_t(Ptr > 2 * NWd32) | uint32_t(Run > 8 * B.TailB[Wp]);
  if (__any_sync(0xFFFFFFFFu, Bad) && Lane == 0)
    atomicOr(B.Error, 1);
  if (Dbg)
  {
    const unsigned long long Ns = __reduce_add_sync(0xFFFFFFFFu, unsigned(NSearch));
    if (Lane == 0)
    {
      unsigned long long* Q = B.Dbg + int64_t(Wp) * 8;
      Q[0] = NRounds;
      Q[1] = NSteps;
      Q[2] = NAct;
      Q[3] = Ns;
      Q[4] = (unsigned long long)(clock64() - Clk0);
      Q[5] = (unsigned long long)(U1 - U0);
      Q[6] = NFrames;
    }
  }
}

/* the exponents of a segment of 64 v7 units, to plan order */
__global__ void
KSegTablesDec7(const uint32_t* In, const uint64_t* TopBits, const uint64_t* SegOff, int NU, int NSeg, const int* Ord,
               uint8_t* Exps, uint32_t* NEFlag)
{ // NEFlag: per v7 position 1 if the unit is not empty (NEFlag[NU] = 0, for the scan's total)
  const int Sg = blockIdx.x * blockDim.x + threadIdx.x;
  if (Sg >= NSeg)
    return;
  uint32_t T[2 * SegUnits];
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  bit_src S{ In, *TopBits + SegOff[Sg] };
  BicGet(S, T, N);
  for (int I = 0; I < N; ++I)
  {
    const uint32_t E = min(33u, T[N - 1 + I] - 1u);
    Exps[Ord[U0 + I]] = uint8_t(E);
    NEFlag[U0 + I] = E ? 1u : 0u;
  }
  if (Sg == NSeg - 1)
    NEFlag[NU] = 0u;
}

/* (a part) the units of the warps not decoded (List: NL warps) made empty: their exponents 0 (the reconstruction
writes zeros) */
__global__ void
KZeroWarps7(const int* List, int NL, const int* WarpU, const int* Ord, uint8_t* Exps)
{
  for (int K = blockIdx.x; K < NL; K += gridDim.x)
  {
    const int W = List[K];
    for (int U = WarpU[W] + threadIdx.x; U < WarpU[W + 1]; U += blockDim.x)
      Exps[Ord[U]] = 0;
  }
}

/* the non-empty units' v7 positions, in order */
__global__ void
KNEList7(const uint32_t* NEFlag, const uint32_t* NEPre, int NU, int* NEList)
{
  const int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I < NU && NEFlag[I])
    NEList[NEPre[I]] = I;
}

/* ================================ encoder ================================
After the transform and KEncode5<Real, 2> (per plan unit: the exponent, the node planes with the v7 leaf bytes in DV,
the tails in raster order in the scratch, the frames per depth NFu, the lane steps CntW): K7Prep (v7 order: exponents,
tail bits, costs) and their scans, K7Warps (the warps: ranges of v7 units at the allowed cuts, balanced on lane steps;
their tail bytes and stored-payload offsets), K7Order (per warp its units with the full ones first; the frame counts in
that order, scanned: GS7), KRecord7 (a 64-bit record per frame at GS7, the key histogram), the exponent table
(KSegLen7, KTopTable, KSegTab7), KMove7 (the tails: a warp's first 992 bits to its carry words, the others to the
payload), the model (host: idx2v7::BuildModel), KRansEnc7 (a warp's rounds backwards, bits-back from its carry words),
K7Tail (sizes, offsets, the directory and the model, the header fields), KGather7 (the symbol segments).
Stream: header, table (at 224), payload, model (directory + model bits), symbols. */

/* the stream being written (device) */
struct lay7
{
  uint64_t TableBits, TableOffset, PayloadOffset, PayBytes, ModelOffset, ModelBytes, SymOffset, SymBytes, TotalBytes;
  int NW, Overflow;
  int KeyRec; // KRecord7 wrote 16-byte records of keys (few frames) instead of 8-byte records of symbols
  uint64_t MBitsOff; // (K7Tail) the model bits' place in the stream (KGather7 copies them)
  uint32_t MBitsBytes;
};

constexpr int NKeys7 = 30720; // idx2v7::Keys().NKeys
constexpr int Hist7Words = NKeys7 / 2;

/* the prep scan (one CUB scan): per v7 position the unit's (tail bits, lane steps), gathered through Ord, scanned as
pairs, written to TailPre / CostPre */
struct ct_pair
{
  unsigned long long T, C;
};
struct ct_plus
{
  __host__ __device__ ct_pair operator()(const ct_pair& A, const ct_pair& B) const { return ct_pair{ A.T + B.T, A.C + B.C }; }
};
struct ct_in
{
  const int* Ord;
  const uint8_t* Exps;
  const uint32_t* Sizes;
  const uint32_t* CntW;
  int NU;
  __host__ __device__ ct_pair operator()(int I) const
  {
    if (I >= NU)
      return ct_pair{ 0, 0 };
    const int P = Ord[I];
    return Exps[P] ? ct_pair{ Sizes[size_t(P) * MaxNP], CntW[P] } : ct_pair{ 0, 0 };
  }
};
struct ct_split
{
  __host__ __device__ thrust::tuple<uint64_t, uint64_t> operator()(const ct_pair& V) const
  {
    return thrust::make_tuple(uint64_t(V.T), uint64_t(V.C));
  }
};

/* the warps' per-level counts (every warp computes them: lane L for level L, NLv <= 32): NWt = clamp(total cost /
MinCost, 1, MaxW) warps shared by the levels by cost, each at least one and at most its cuts; *Wb: the exclusive
prefix of the counts (lane L: level L's first warp), returns lane L's count */
__device__ __forceinline__ int
K7LevelWarps(const uint64_t* CostPre, const int* LvStart, const int* LvCut, int NLv, int NU, int MaxW, uint64_t MinCost,
             int* Wb, int* NCt)
{
  const int Lane = threadIdx.x & 31;
  const uint64_t Tot = CostPre[NU];
  const uint64_t Mc = MinCost ? MinCost : 1, Nw0 = (Tot + Mc - 1) / Mc;
  const int NWt = int(Nw0 < 1 ? 1 : Nw0 > uint64_t(MaxW) ? uint64_t(MaxW) : Nw0);
  int N = 0;
  if (Lane < NLv)
  {
    const int U0 = LvStart[Lane], U1 = LvStart[Lane + 1];
    if (U0 < U1)
    {
      const uint64_t Cl = CostPre[U1] - CostPre[U0];
      N = Tot ? int((double(NWt) * double(Cl)) / double(Tot) + 0.5) : 0;
      N = max(1, min(N, LvCut[Lane + 1] - LvCut[Lane]));
    }
  }
  *Wb = WarpExcl(N, NCt);
  return N;
}

/* the warps' candidate starts (a warp per candidate k: level L, its j-th warp): the level start for j = 0, else the
first allowed cut whose cost prefix reaches j / n of the level's (a 32-ary search: a few rounds of loads by the lanes;
none: the level's last cut, a duplicate); k >= the count: none (INT_MAX) */
__global__ void __launch_bounds__(256)
K7Cand(const uint64_t* CostPre, const int* LvStart, const int* LvCut, int NLv, const int* Cuts, int NCuts, int NU, int MaxW,
       uint64_t MinCost, int NKm, int* Cand, unsigned* Hist, int* RecCtr, uint32_t* SegLenEnd, const uint64_t* TailPre,
       uint64_t* CandT, int* NCOut, uint32_t* Carry, int NCarryW, int* BigCnts, uint32_t* MWords, int MCapWords)
{ // (MWords: the model bits (K7Model2 / 3), zeroed here) // (BigCnts[0 .. 1]: K7Order's chunk count, KRecord7's chunk counter: zeroed) // (also: the key histogram, KRecord7's counter, the sentinel after the segment lengths, the carried words zeroed;
  // CandT: the tail prefix at each candidate; NCOut: the count)
  {
    const int G = blockIdx.x * blockDim.x + threadIdx.x, NT = gridDim.x * blockDim.x;
    for (int I = G; I < NKeys7; I += NT)
      Hist[I] = 0u;
    for (int I = G; I < NCarryW; I += NT)
      Carry[I] = 0u;
    for (int I = G; I < MCapWords; I += NT)
      MWords[I] = 0u;
    if (G == 0)
    {
      *RecCtr = 0;
      *SegLenEnd = 0u;
      BigCnts[0] = 0;
      BigCnts[1] = 0;
    }
  }
  const int Lane = threadIdx.x & 31;
  const int K = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (K >= NKm)
    return;
  int WbL, NC;
  const int NL = K7LevelWarps(CostPre, LvStart, LvCut, NLv, NU, MaxW, MinCost, &WbL, &NC);
  if (K == 0 && Lane == 0)
    *NCOut = NC;
  if (K >= NC)
  {
    if (Lane == 0)
      Cand[K] = 0x7FFFFFFF;
    return;
  }
  /* the level: the last with its first warp <= K */
  const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Lane < NLv && NL > 0 && WbL <= K);
  const int L = 31 - __clz(Bm);
  const int J = K - __shfl_sync(0xFFFFFFFFu, WbL, L), N = __shfl_sync(0xFFFFFFFFu, NL, L);
  const int U0 = LvStart[L], U1 = LvStart[L + 1];
  int C = U0;
  if (J > 0)
  {
    const uint64_t P0 = CostPre[U0];
    const uint64_t Tg = P0 + uint64_t((double(CostPre[U1] - P0) * J) / N);
    const bool Ident = NCuts == NU; // (every unit a cut)
    int Lo = LvCut[L] + 1, Hi = LvCut[L + 1]; // the first cut index in [Lo, Hi) whose prefix reaches Tg (Hi: none)
    while (Hi - Lo > 32)
    { // 32 probes: Lo + (Hi - Lo) (i + 1) / 32 for lane i
      const int Pi = Lo + int((int64_t(Hi - Lo) * (Lane + 1)) / 32) - 1;
      const uint64_t V = CostPre[Ident ? Pi : Cuts[Pi]];
      const unsigned Ge = __ballot_sync(0xFFFFFFFFu, V >= Tg);
      const int F = Ge ? __ffs(Ge) - 1 : 32; // the first probe reaching Tg
      const int NLo = F == 0 ? Lo : Lo + int((int64_t(Hi - Lo) * F) / 32);
      const int NHi = F == 32 ? Hi : Lo + int((int64_t(Hi - Lo) * (F + 1)) / 32) - 1 + 1;
      Lo = NLo;
      Hi = NHi;
    }
    { // the last <= 32 cuts
      const int Pi = Lo + Lane;
      const bool Ge = Pi < Hi && CostPre[Ident ? Pi : Cuts[Pi]] >= Tg;
      const unsigned Gm = __ballot_sync(0xFFFFFFFFu, Ge);
      const int Fi = Gm ? Lo + __ffs(Gm) - 1 : Hi;
      const int Ci = min(Fi, LvCut[L + 1] - 1);
      C = Ident ? Ci : Cuts[Ci];
    }
  }
  if (Lane == 0)
  {
    Cand[K] = C;
    CandT[K] = TailPre[C];
  }
}

/* the warps (one block): the distinct candidates (K7Cand, nondecreasing) in order; then the tails: per warp its tail
bytes TB and the stored payload offsets (dynamic shared memory: (NKm + 1) x 8 bytes, the tail prefix at each start) */
__global__ void __launch_bounds__(1024)
K7Warps(const uint64_t* TailPre, const int* Cand, const uint64_t* CandT, const int* NCp, int NKm, int NU, int* WarpU,
        uint32_t* TBw, uint64_t* PayOff, lay7* Lay, uint64_t PayloadOffset)
{ // (also: the payload's place)
  extern __shared__ uint64_t SWT[];
  __shared__ int Sc[32];
  const int NC = min(*NCp, NKm);
  const uint64_t TEnd = TailPre[NU];
  /* the distinct cuts, in order (Cand is nondecreasing) */
  const int Per = (NC + blockDim.x - 1) / blockDim.x, K0 = min(NC, int(threadIdx.x) * Per), K1 = min(NC, K0 + Per);
  int Keep = 0;
  {
    int Pc = K0 > 0 ? Cand[K0 - 1] : -1;
    for (int K = K0; K < K1; ++K)
    {
      const int C = Cand[K];
      Keep += (K == 0 || C != Pc) ? 1 : 0;
      Pc = C;
    }
  }
  int NW;
  int O = BlockExcl(Keep, &NW, Sc);
  {
    int Pc = K0 > 0 ? Cand[K0 - 1] : -1;
    for (int K = K0; K < K1; ++K)
    {
      const int C = Cand[K];
      if (K == 0 || C != Pc)
      {
        WarpU[O] = C;
        SWT[O] = CandT[K];
        ++O;
      }
      Pc = C;
    }
  }
  if (threadIdx.x == 0)
  {
    WarpU[NW] = NU;
    SWT[NW] = TEnd;
  }
  __syncthreads();
  /* the tails: per warp its bytes, the stored ones (all but the first 124) at PayOff */
  const int Pw = (NW + blockDim.x - 1) / blockDim.x, W0 = min(NW, int(threadIdx.x) * Pw), W1 = min(NW, W0 + Pw);
  uint64_t St = 0;
  for (int W = W0; W < W1; ++W)
  {
    const uint64_t Tb = (SWT[W + 1] - SWT[W] + 7) / 8;
    TBw[W] = uint32_t(Tb);
    St += Tb - min(uint64_t(Tb), uint64_t(uint64_t(idx2v7::CarryBytes)));
  }
  /* block scan of 64-bit sums (two 32-bit halves would overflow nothing here: per thread < 2^40) */
  __shared__ uint64_t S64[32];
  uint64_t X = St;
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
#pragma unroll
  for (int D = 1; D < 32; D <<= 1)
  {
    const uint64_t Y = __shfl_up_sync(0xFFFFFFFFu, X, D);
    if (Lane >= D)
      X += Y;
  }
  if (Lane == 31)
    S64[Wi] = X;
  __syncthreads();
  uint64_t Pre = 0, All = 0;
  for (int K = 0; K < int(blockDim.x >> 5); ++K)
  {
    Pre += K < Wi ? S64[K] : 0;
    All += S64[K];
  }
  uint64_t Run = Pre + X - St;
  for (int W = W0; W < W1; ++W)
  {
    PayOff[W] = Run;
    const uint64_t Tb = (SWT[W + 1] - SWT[W] + 7) / 8;
    Run += Tb - min(uint64_t(Tb), uint64_t(uint64_t(idx2v7::CarryBytes)));
  }
  if (threadIdx.x == 0)
  {
    Lay->NW = NW;
    Lay->PayBytes = All;
    Lay->Overflow = 0;
    Lay->PayloadOffset = PayloadOffset;
  }
}

/* per v7 unit (a thread each): its place in its warp's units with the full ones first (FullPre: the full
units before each v7 position) to EncPos (by plan unit), its frame counts per depth to that place (depth-major, for
the scan GS7) */
__global__ void
K7Order(const int* WarpU, const lay7* Lay, const int* Ord, const int* FullPre, const uint8_t* Full7, int NU, int ND,
        const uint32_t* NFu, int* EncPos, uint32_t* NFuE, const uint32_t* CntW, const uint64_t* CostPre,
        int NRecW, int BigF, const uinfo* UI, const tree_desc* Trees, uint64_t* Items, int* NItems)
{ // (the big units (BigF > 0, a record warp's fair share CostPre[NU] / NRecW below 2048 lane steps, lane steps > max(1024,
  // BigF x the fair share); at most 64 chunks) flagged in EncPos' sign bit, their chunks listed for KRecord7 (*NItems: P | D << 32 | chunk << 40,
  // the 64 nodes from 64 x chunk of depth D))
  const int I0 = blockIdx.x * blockDim.x + threadIdx.x;
  const int Lane = threadIdx.x & 31;
  const int I = min(I0, NU - 1);
  int Lo = 0, Hi = Lay->NW; // the warp: the last with WarpU <= I
  while (Hi - Lo > 1)
  {
    const int M = (Lo + Hi) >> 1;
    if (WarpU[M] <= I)
      Lo = M;
    else
      Hi = M;
  }
  const int U0 = WarpU[Lo], U1 = WarpU[Lo + 1];
  const int F0 = FullPre[U0], Fi = FullPre[I];
  const int Pj = Full7[I] ? U0 + (Fi - F0) : U0 + (FullPre[U1] - F0) + (I - U0) - (Fi - F0);
  const int P = Ord[I];
  const bool In = I0 < NU;
  uint32_t Fr = 0;
  for (int D = 0; D < ND; ++D)
  {
    const uint32_t F = NFu[int64_t(D) * NU + P];
    Fr += F;
    if (In)
      NFuE[int64_t(D) * NU + Pj] = F;
  }
  const uint64_t Fair = CostPre[NU] / uint64_t(max(NRecW, 1)), BigT = max(uint64_t(1024), uint64_t(BigF) * Fair);
  bool Big = In && BigF > 0 && Fair < 2048 && Fr > 0 && uint64_t(CntW[P]) > BigT; // (sparse data only: at 1e-4, -2%)
  int Cnt = 0;
  const tree_desc* T = nullptr;
  if (Big)
  { /* (at most 64 items per unit: the buffer holds 64 per unit) */
    T = &Trees[UI[P].Tree];
    int Nc = 0;
    for (int D = 0; D < T->Height; ++D)
      if (NFu[int64_t(D) * NU + P])
        Nc += (T->NLeaves / T->NodeLeaves[D] + 63) / 64;
    Big = Nc <= 64;
    if (Big)
      Cnt = Nc;
  }
  int Tot;
  int O = WarpExcl(Cnt, &Tot);
  int Bs = 0;
  if (Lane == 0 && Tot)
    Bs = atomicAdd(NItems, Tot);
  O += __shfl_sync(0xFFFFFFFFu, Bs, 0);
  if (In)
    EncPos[P] = Big ? int(uint32_t(Pj) | 0x80000000u) : Pj;
  if (Big)
    for (int D = 0; D < T->Height; ++D)
      if (NFu[int64_t(D) * NU + P])
        for (int C = 0; C * 64 < T->NLeaves / T->NodeLeaves[D]; ++C)
          Items[O++] = uint64_t(uint32_t(P)) | (uint64_t(D) << 32) | (uint64_t(C) << 40);
}

/* the record of a frame (Hc, Ps << 2, per child c its symbol in bits 7 + 7c, 127: absent) and its keys to the
histogram (Add); Kd: the children's bytes, Ex: the existing children */
template <typename AddF> __device__ __forceinline__ uint64_t
Rec7Frame(uint64_t Kd, uint32_t Ex, int Ps, int Hc, int Nc, const int* KBase, const AddF& Add, uint4* Keys)
{ // Keys: the children's keys (15 bits each, 0x7FFF: absent; children 0-3 in .x / .y, 4-7 in .z / .w)
  uint64_t Kk[2] = { 0, 0 };
  uint32_t Em = 0; // (the coded children)
  const int Psc = idx2v7::PsClass(Ps);
  const bool Leaf = Hc == 0;
  uint64_t R = uint64_t(Hc) | (uint64_t(Ps) << 2);
  const int Last = 31 - __clz(Ex | 1u);
  int Pv = 0, Cn = 0;
  const int Cb = idx2v7::CtxOf(Hc, Psc, 0);
#pragma unroll
  for (int C = 0; C < 8; ++C)
  {
    uint32_t Sym = 127;
    if (C < Nc && ((Ex >> C) & 1u))
    {
      const uint32_t By = uint32_t(Kd >> (8 * C)) & 0xFFu;
      const int Pc = By == 0xFFu ? -1 : int(By & 31u), Sv = Ps - Pc;
      const int Sy = Leaf ? 2 * Sv + (Pc >= 1 ? int((By >> 5) & 1u) : 0) : Sv;
      const int Key = KBase[Cb + Pv * 4 + idx2v7::CountState(Cn, C == Last)] + Sy;
      Add(Key);
      Em |= 1u << C;
      Kk[C >> 2] |= uint64_t(Key) << (15 * (C & 3));
      Pv = idx2v7::PrevState(Sv, Pc);
      Cn += Sv == 0;
      Sym = uint32_t(Sy);
    }
    else
      Kk[C >> 2] |= uint64_t(0x7FFFu) << (15 * (C & 3));
    R |= uint64_t(Sym) << (7 + 7 * C);
  }
  Kk[0] |= uint64_t(Em & 15u) << 60;
  Kk[1] |= uint64_t(Em >> 4) << 60;
  *Keys = make_uint4(uint32_t(Kk[0]), uint32_t(Kk[0] >> 32), uint32_t(Kk[1]), uint32_t(Kk[1] >> 32));
  return R;
}

/* one count of key K: 16-bit counters, two per word in shared memory; a carry out of a counter goes to Hist */
__device__ __forceinline__ void
Hist7Add(uint32_t* Hw, unsigned* Hist, int K)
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

/* the bytes of the Nc children of node Node at depth D + 1 (0xFF above Nc) and their existence mask Ex (a partial
unit: the children whose first leaf is inside the subband's valid part) */
__device__ __forceinline__ uint64_t
Kids7(const bfs_args& B, const tree_desc& T, const uinfo& Ui, int D, int Node, uint32_t* Ex)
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
  const int8_t* P = B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc;
  if (Nc == 8)
    return *(const uint64_t*)P;
  uint64_t K = ~uint64_t(0);
  for (int C = 0; C < Nc; ++C)
    K = (K & ~(uint64_t(0xFF) << (8 * C))) | (uint64_t(uint8_t(P[C])) << (8 * C));
  return K;
}

/* the frame records (a warp per unit, the significant nodes of a depth queued 32 at a time, the record of the f-th
frame of depth D of the unit at GS7[D NU + its place] + f) and the key histogram (16-bit counters in shared memory) */
template <bool St> __global__ void __launch_bounds__(1024)
KRecord7(bfs_args B, const int* EncPos, const uint32_t* GS7, const int* KBaseG, unsigned* Hist, uint64_t* Rec, int* Ctr,
         int NDepth, uint64_t KeyMax, lay7* Lay, const uint64_t* Items, const int* NItems, int* CtrA,
         unsigned long long* Dbg)
{ // first the big units' chunks (K7Order's items: a warp's first by its index, then by the counter CtrA), then the other
  // units in plan order (counter Ctr). KeyMax: the most frames of 16-byte key records the buffer holds (more: 8-byte
  // symbol records). St: per warp statistics to Dbg (IDX2GPU_V7RSTAT, 8 words: setup clocks, loop clocks, units, frames,
  // slowest unit clocks, its frames, flush clocks)
  const long long Ck0 = St ? clock64() : 0;
  const bool KeyRec = uint64_t(GS7[int64_t(NDepth) * B.NU]) <= KeyMax;
  if (blockIdx.x == 0 && threadIdx.x == 0)
    Lay->KeyRec = KeyRec ? 1 : 0;
  __shared__ int WQ[32][64];
  extern __shared__ unsigned Sm7[];
  uint32_t* Hw = (uint32_t*)Sm7;
  int* KBase = (int*)(Hw + Hist7Words);
  tree_desc* Trees = (tree_desc*)(KBase + Pad16(size_t(idx2v7::NCtx) * 4) / 4);
  for (int I = threadIdx.x; I < Hist7Words; I += blockDim.x)
    Hw[I] = 0;
  for (int I = threadIdx.x; I < idx2v7::NCtx; I += blockDim.x)
    KBase[I] = KBaseG[I];
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  __syncthreads();
  const long long Ck1 = St ? clock64() : 0;
  unsigned long long DU = 0, DF = 0, DMx = 0, DMf = 0;
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  const unsigned LtM = (1u << Lane) - 1u;
  auto Add = [&](int K) { Hist7Add(Hw, Hist, K); };
  /* the frames of nodes [N0s, N0e) of depth D of unit U (the first one's record at GS7 + Run0) */
  auto Nodes = [&](int U, int E, const uinfo& Ui, const tree_desc& T, int J, int D, int N0s, int N0e, int Run0) {
    const int H = T.Height;
    const uint64_t Base = GS7[int64_t(D) * B.NU + J];
    const int Nc = T.NChildren[D];
    const int8_t* Vd = B.V + Ui.NodeOff + T.VBase[D];
    const int Hc = min(H - D - 1, 3);
    int Run = Run0;
    int* Qw = WQ[Wi];
    int Qn = 0;
    auto Frame = [&](int Cnt) {
      if (Lane < Cnt)
      {
        const int Pk = Qw[Lane];
        uint32_t Ex;
        const uint64_t Kd = Kids7(B, T, Ui, D, Pk >> 8, &Ex);
        uint4 Kq;
        const uint64_t Rs = Rec7Frame(Kd, Ex, Pk & 0xFF, Hc, Nc, KBase, Add, &Kq);
        if (KeyRec)
          ((uint4*)Rec)[Base + Run + Lane] = Kq;
        else
          Rec[Base + Run + Lane] = Rs;
      }
      Run += Cnt;
    };
    for (int N0 = N0s; N0 < N0e; N0 += 32)
    {
      const int N = N0 + Lane;
      const int Ep = N < N0e ? (D == 0 ? E - 1 : int(Vd[N])) : -1;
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
  };
  /* the big units' chunks: 64 nodes of a depth (the first record after the significant nodes before it: one ballot
  per 32 nodes) */
  const int NIt = *NItems, NWg = gridDim.x * (blockDim.x >> 5);
  for (int K = blockIdx.x * (blockDim.x >> 5) + Wi; K < NIt;)
  {
    const uint64_t It = Items[K];
    {
      int Kn = 0;
      if (Lane == 0)
        Kn = NWg + atomicAdd(CtrA, 1);
      K = __shfl_sync(0xFFFFFFFFu, Kn, 0); // (the next, ahead of the work)
    }
    const int U = int(uint32_t(It));
    const int E = B.Exps[U];
    const int J = int(uint32_t(EncPos[U]) & 0x7FFFFFFFu);
    const uinfo Ui = B.UI[U];
    const tree_desc& T = Trees[Ui.Tree];
    const int D = int((It >> 32) & 0xFFu), C0 = int((It >> 40) & 0xFFFFu) * 64;
    const int ND = T.NLeaves / T.NodeLeaves[D];
    const int8_t* Vd = B.V + Ui.NodeOff + T.VBase[D];
    int Pre = 0;
    for (int N0 = 0; N0 < C0; N0 += 32)
    {
      const int Ep = D == 0 ? E - 1 : int(Vd[N0 + Lane]);
      Pre += __popc(__ballot_sync(0xFFFFFFFFu, Ep >= 0));
    }
    Nodes(U, E, Ui, T, J, D, C0, min(ND, C0 + 64), Pre);
  }
  /* the other units in plan order: a warp each */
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
    const int J = EncPos[U];
    if (J < 0) // (a big unit: its chunks above)
      continue;
    const uinfo Ui = B.UI[U];
    const tree_desc& T = Trees[Ui.Tree];
    const int H = T.Height;
    const long long Cu = St ? clock64() : 0;
    for (int D = 0; D < H; ++D)
    { /* (as Nodes for the whole depth, written out: the chunks' lambda shared here cost 2-3% at 1e-4) */
      const uint64_t Base = GS7[int64_t(D) * B.NU + J];
      const int ND = T.NLeaves / T.NodeLeaves[D], Nc = T.NChildren[D];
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
          const uint64_t Kd = Kids7(B, T, Ui, D, Pk >> 8, &Ex);
          uint4 Kq;
          const uint64_t Rs = Rec7Frame(Kd, Ex, Pk & 0xFF, Hc, Nc, KBase, Add, &Kq);
          if (KeyRec)
            ((uint4*)Rec)[Base + Run + Lane] = Kq;
          else
            Rec[Base + Run + Lane] = Rs;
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
    if constexpr (St)
    {
      unsigned long long Fu = 0;
      for (int D = 0; D < H; ++D)
        Fu += GS7[int64_t(D) * B.NU + J + 1] - GS7[int64_t(D) * B.NU + J];
      const unsigned long long Cc = (unsigned long long)(clock64() - Cu);
      ++DU;
      DF += Fu;
      if (Cc > DMx)
      {
        DMx = Cc;
        DMf = Fu;
      }
    }
  }
  const long long Ck2 = St ? clock64() : 0;
  __syncthreads();
  for (int I = threadIdx.x; I < Hist7Words; I += blockDim.x)
  {
    const uint32_t W = Hw[I];
    if (W & 0xFFFFu)
      atomicAdd(&Hist[2 * I], W & 0xFFFFu);
    if (W >> 16)
      atomicAdd(&Hist[2 * I + 1], W >> 16);
  }
  if (St && Lane == 0)
  {
    unsigned long long* O = Dbg + (int64_t(blockIdx.x) * (blockDim.x >> 5) + Wi) * 8;
    O[0] = (unsigned long long)(Ck1 - Ck0);
    O[1] = (unsigned long long)(Ck2 - Ck1);
    O[2] = DU;
    O[3] = DF;
    O[4] = DMx;
    O[5] = DMf;
    O[6] = (unsigned long long)(clock64() - Ck2);
  }
}

/* the exponent table: a warp per segment of 64 v7 units (BIC of E + 1); Out == nullptr: the bit counts to SegLen */
__global__ void __launch_bounds__(128)
KSegTab7(const int* Ord, const uint8_t* Exps, int NU, int NSeg, uint8_t* OutB, const lay7* Lay, const uint64_t* TopBits,
         const uint64_t* SegOff, uint32_t* SegLen)
{ // (the exponents in v7 order: Exps[Ord[i]]) // OutB: the stream (the table at Lay->TableOffset)
  uint32_t* Out = OutB ? (uint32_t*)(OutB + Lay->TableOffset) : nullptr;
  __shared__ uint32_t TAll[4][2 * SegUnits];
  const int Lane = threadIdx.x & 31;
  const int Sg = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (Sg >= NSeg)
    return;
  uint32_t* T = TAll[threadIdx.x >> 5];
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  for (int J = 0; J < 2; ++J)
  {
    const int I = Lane + 32 * J;
    if (I < N)
      T[N - 1 + I] = uint32_t(Exps[Ord[U0 + I]]) + 1u;
  }
  const int Bt = WarpBicPut(T, N, Out, Out ? *TopBits + SegOff[Sg] : 0);
  if (!Out && Lane == 0)
    SegLen[Sg] = uint32_t(Bt);
}

/* the table's size, the payload's place (one thread) */
__global__ void
K7Lay1(lay7* Lay, const uint64_t* TopBits, const uint64_t* SegOff, int NSeg)
{ // (the table after the payload)
  Lay->TableBits = *TopBits + SegOff[NSeg];
  Lay->TableOffset = (Lay->PayloadOffset + Lay->PayBytes + 15) / 16 * 16;
}

/* the top table (KTopTable) at the layout's table offset */
__global__ void __launch_bounds__(1024)
K7TopTable(const uint32_t* SegLen, int NSeg, uint32_t* Tree, uint8_t* OutB, const lay7* Lay, uint64_t* TopBits)
{
  extern __shared__ uint32_t TSm7[];
  __shared__ int Sc[32];
  TopTableBody(SegLen, NSeg, Tree ? Tree : TSm7, (uint32_t*)(OutB + Lay->TableOffset), TopBits, Sc);
}

/* zeroes bytes [Lay offset + Off0, + Bytes) of Out (Which: 0 the table region, 1 the payload region); also the carry
words */
__global__ void
K7Zero(uint8_t* Out, const lay7* Lay, int Which, uint64_t Cap, uint32_t* Carry, int NCarryW)
{
  const uint64_t B0 = Which == 0 ? Lay->TableOffset : Lay->PayloadOffset;
  const uint64_t N = Which == 0 ? (Lay->TableBits + 7) / 8 + 16 : Lay->PayBytes + 16;
  const uint64_t Nw = (N + 3) / 4;
  uint32_t* W = (uint32_t*)(Out + B0);
  const uint64_t Lim = (Cap - B0) / 4;
  for (uint64_t I = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; I < Nw && I < Lim; I += uint64_t(gridDim.x) * blockDim.x)
    W[I] = 0u;
  if (Carry)
    for (int I = blockIdx.x * blockDim.x + threadIdx.x; I < NCarryW; I += gridDim.x * blockDim.x)
      Carry[I] = 0u;
}

/* bits [S0, S0 + N) of Src to bit D0 of Dst (words inside the range stored, the end words ORed; Dst zeroed) by a warp */
__device__ __forceinline__ void
CopyBits7(const uint32_t* Src, uint64_t S0, uint32_t* Dst, uint64_t D0, uint64_t N, int Lane)
{
  if (!N)
    return;
  const uint64_t D1 = D0 + N;
  for (uint64_t W = (D0 >> 5) + uint64_t(Lane); W < ((D1 + 31) >> 5); W += 32)
  {
    const uint64_t B0 = W << 5;
    if (B0 >= D0 && B0 + 32 <= D1)
      Dst[W] = GetRun(Src, S0 + (B0 - D0), 32);
    else
    {
      const uint64_t Lo = max(B0, D0), Hi = min(B0 + 32, D1);
      atomicOr(&Dst[W], GetRun(Src, S0 + (Lo - D0), int(Hi - Lo)) << int(Lo - B0));
    }
  }
}

/* before KMove7 (whose interior words are stored, its end words ORed): the end words of every unit's stored piece
zeroed (a thread per v7 unit; the stored bytes of the warps abut, each covered by its units' pieces) */
__global__ void
K7Ends(const uint64_t* TailPre, const int* WarpU, const uint64_t* PayOff, const lay7* Lay, uint8_t* Out, int NU)
{
  const int I = blockIdx.x * blockDim.x + threadIdx.x;
  if (I >= NU)
    return;
  const uint32_t N = uint32_t(TailPre[I + 1] - TailPre[I]);
  if (!N)
    return;
  int Lo = 0, Hi = Lay->NW; // the warp: the last with WarpU <= I
  while (Hi - Lo > 1)
  {
    const int M = (Lo + Hi) >> 1;
    if (WarpU[M] <= I)
      Lo = M;
    else
      Hi = M;
  }
  const uint64_t O = TailPre[I] - TailPre[WarpU[Lo]];
  if (O + N <= 992)
    return;
  const uint64_t S2 = max(uint64_t(O), uint64_t(992));
  const uint64_t D0 = PayOff[Lo] * 8 + (S2 - 992), D1 = D0 + (O + N - S2);
  uint32_t* Pay = (uint32_t*)(Out + Lay->PayloadOffset);
  Pay[D0 >> 5] = 0u;
  Pay[(D1 - 1) >> 5] = 0u;
}

/* the tails (a warp per v7 unit): bit b of warp w's tails (the units in v7 order) to its carry words (b < 992: bit
992 w + b) or to the payload (bit 8 PayOff[w] + b - 992) */
__global__ void
KMove7(const uint32_t* Scratch, const uint64_t* UnitBase, const int* Ord, const uint64_t* TailPre, const int* WarpU,
       const uint64_t* PayOff, const lay7* Lay, uint32_t* Carry, uint8_t* Out, int NU, int Part)
{ // Part 1: the carried bits only (b < 992), 2: the stored ones only, 0: both
  const int Lane = threadIdx.x & 31;
  const int NW = Lay->NW;
  uint32_t* Pay = (uint32_t*)(Out + Lay->PayloadOffset);
  for (int I = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); I < NU; I += gridDim.x * (blockDim.x >> 5))
  {
    const uint32_t N = uint32_t(TailPre[I + 1] - TailPre[I]);
    if (!N)
      continue;
    int Lo = 0, Hi = NW; // the warp: the last with WarpU <= I
    while (Hi - Lo > 1)
    {
      const int M = (Lo + Hi) >> 1;
      if (WarpU[M] <= I)
        Lo = M;
      else
        Hi = M;
    }
    const int W = Lo;
    const uint64_t O = TailPre[I] - TailPre[WarpU[W]], Src = UnitBase[Ord[I]];
    if (Part == 1 && O >= 992)
      continue;
    const uint64_t E1 = min(uint64_t(O + N), uint64_t(992));
    if (O < E1 && Part != 2)
      CopyBits7(Scratch, Src, Carry, uint64_t(W) * 992 + O, E1 - O, Lane);
    const uint64_t S2 = max(uint64_t(O), uint64_t(992));
    if (S2 < O + N && Part != 1)
      CopyBits7(Scratch, Src + (S2 - O), Pay, PayOff[W] * 8 + (S2 - 992), O + N - S2, Lane);
  }
}

/* the encoder's entry of a symbol of frequency F (0: unused) at cumulative Cm: x = M, y = Cm (bits 0-11) | s (12-15) |
round-down (17) | 4096 - F (20-31), with x / F = hi(x M + (round-down ? M : 0)) >> s exact for every 32-bit x (Robison:
s = floor(log2 F); M = floor(2^(32+s) / F) if 2^(32+s) mod F <= 2^s, else the ceiling; F = 2^s: M = 2^32 - 1, round-down).
The zero entry (unused keys, key 0x7FFF: an absent child) leaves the state unchanged and emits nothing. */
__device__ __forceinline__ uint2
Re7Entry(uint32_t F, uint32_t Cm)
{
  if (!F)
    return make_uint2(0u, 0u);
  const int S = 31 - __clz(F);
  uint32_t M, Dn;
  if (!(F & (F - 1)))
  {
    M = 0xFFFFFFFFu;
    Dn = 1;
  }
  else
  {
    const uint64_t P = uint64_t(1) << (32 + S);
    const uint64_t Q = P / F, E = P - Q * F;
    if (E <= (uint64_t(1) << S))
    {
      M = uint32_t(Q);
      Dn = 1;
    }
    else
    {
      M = uint32_t(Q + 1);
      Dn = 0;
    }
  }
  return make_uint2(M, Cm | (uint32_t(S) << 12) | (Dn << 17) | (((1u << RansQ) - F) << 20));
}

/* the encoder's entries per frequency F = 0 .. 4096 (Re7Entry at cumulative 0; once per process) */
__global__ void
K7FTab(uint2* FT)
{
  const int F = blockIdx.x * blockDim.x + threadIdx.x;
  if (F <= (1 << RansQ))
    FT[F] = Re7Entry(uint32_t(F), 0u);
}

/* the first key of context (Hc, Psc, state 0) (idx2v7::Keys().Base): 24 states per (Hc, Psc), alphabets 2 M + 3 (leaves)
or M + 2, M = PsClassMax(Psc); S(P) = the sum of M over the classes below P (checked against the table at setup) */
__host__ __device__ __forceinline__ int
KeyBase7(int Hc, int Psc)
{
  const int S = Psc <= 16 ? Psc * (Psc - 1) / 2 : 120 + 19 * (Psc - 16) + 2 * (Psc - 16) * (Psc - 17);
  const int Blk = Hc >= 1 ? 500 + (Hc - 1) * 260 : 0;
  return 24 * (Blk + (Hc ? S + 2 * Psc : 2 * S + 3 * Psc));
}

/* a lane's round for KRansEnc7: its existing children and their entries (contexts from the previous siblings) */
struct re7_tab
{
  uint2 E[8];
  uint32_t Ex;
};

/* a record's keys, child by child (the context of a child depends on the ones before it): Init, then Child(C) for
C = 0 .. 7 in order (each loads child C's entry) */
struct re7_ctx
{
  uint64_t Rc;
  uint32_t Ex;
  int Ps, Leaf, Last, Kb, Al, Pv, Cn;
  __device__ __forceinline__ void Init(uint64_t R, bool Has)
  {
    Rc = R;
    const int Hc = int(Rc & 3);
    Ps = int((Rc >> 2) & 31);
    Leaf = Hc == 0 ? 1 : 0;
    Ex = 0;
#pragma unroll
    for (int C = 0; C < 8; ++C)
      Ex |= uint32_t(((Rc >> (7 + 7 * C)) & 127u) != 127u) << C;
    if (!Has)
      Ex = 0;
    Last = 31 - __clz(Ex | 1u);
    /* the contexts of (Hc, class of Ps) are consecutive with equal alphabets: key = KeyBase7 + state x alphabet + symbol */
    const int Psc = idx2v7::PsClass(Ps), Mp = idx2v7::PsClassMax(Psc);
    Al = Leaf ? 2 * Mp + 3 : Mp + 2;
    Kb = KeyBase7(Hc, Psc);
    Pv = 0;
    Cn = 0;
  }
  /* child C's entry (branch-free: an absent child loads entry 0 and keeps the state) */
  __device__ __forceinline__ uint2 Child(int C, const uint2* ETab)
  {
    const bool Has = (Ex >> C) & 1u;
    const int Sy = int((Rc >> (7 + 7 * C)) & 127u);
    const int Sv = Leaf ? Sy >> 1 : Sy;
    const int Cs = Cn ? Cn + 1 : (C == Last ? 1 : 0);
    const uint2 E = __ldg(&ETab[Has ? Kb + (Pv * 4 + Cs) * Al + Sy : 0x7FFF]);
    Pv = Has ? (Sv > Ps ? 5 : 1 + min(Sv, 3)) : Pv;
    Cn = Has ? min(2, Cn + (Sv == 0 ? 1 : 0)) : Cn;
    return E;
  }
};

/* the same from a 16-byte record of keys (0x7FFF: absent; the coded children in bits 60-63 of each half) */
struct re7_kctx
{
  uint4 Rc;
  uint32_t Ex;
  __device__ __forceinline__ void Init(uint4 R, bool Has)
  {
    Rc = R;
    Ex = Has ? (R.y >> 28) | ((R.w >> 28) << 4) : 0u; // (no record: all ones, keys 0x7FFF)
  }
  __device__ __forceinline__ uint32_t Key(int C) const
  {
    const uint64_t W = C < 4 ? (uint64_t(Rc.y) << 32 | Rc.x) : (uint64_t(Rc.w) << 32 | Rc.z);
    return uint32_t(W >> (15 * (C & 3))) & 0x7FFFu;
  }
  __device__ __forceinline__ uint2 Child(int C, const uint2* ETab) const { return __ldg(&ETab[Key(C)]); }
};

/* one encoder step (every lane: an absent child has the zero entry): the state from X; Bm: the lanes that emit a
word (X's low 16 bits, stored later by Re7Words); the division by Robison's multiply-add */
__device__ __forceinline__ uint32_t
Re7Step(const uint2 Ec, uint32_t X, unsigned& Bm)
{
  const bool Emit = X > ~(Ec.y & 0xFFF00000u); // (x >= f << 20 = 2^32 - ((4096 - f) << 20))
  Bm = __ballot_sync(0xFFFFFFFFu, Emit);
  const uint32_t Xs = Emit ? X >> 16 : X;
  const uint32_t A = (Ec.y & 0x20000u) ? Ec.x : 0u;
  const uint32_t Q = uint32_t((uint64_t(Xs) * Ec.x + A) >> 32) >> ((Ec.y >> 12) & 31u);
  return Xs + (Ec.y & 0xFFFu) + Q * (Ec.y >> 20);
}

/* a round's words (steps of children 7 .. 0; Bm[c]: the lanes that emitted, Xo[c]: the state before the step), each
step's in lane order, written backwards from index Wi of the warp's region WB (predicated stores) */
__device__ __forceinline__ void
Re7Words(const unsigned (&Bm)[8], const uint32_t (&Xo)[8], uint16_t* __restrict__ WB, uint32_t& Wi, unsigned LtM,
         unsigned LaneBit)
{
#pragma unroll
  for (int C = 7; C >= 0; --C)
  {
    Wi -= uint32_t(__popc(Bm[C]));
    uint16_t* const Wa = WB + (Wi + uint32_t(__popc(Bm[C] & LtM)));
    asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %2, 0;\n\t@p st.global.u16 [%0], %1;\n\t}" ::"l"(Wa),
                 "h"(uint16_t(Xo[C] & 0xFFFFu)), "r"(Bm[C] & LaneBit));
  }
}

/* rANS encoder (one CUDA warp per v7 warp): the warp's rounds from the deepest depth and its last round backwards
(records loaded two rounds ahead, their entries one round ahead), a round's children from the highest; the states
start from the warp's carry words (bits-back); at the end: the states, the words, the state words */
template <bool KR, bool St> __device__ __forceinline__ void
RansEnc7Body(const uint64_t* Rec, const uint32_t* GS7, const int* WarpU, const lay7* Lay, int NU, int NDepth,
             const uint2* ETab, const int* KBaseG, const uint32_t* Carry, const uint64_t* CostPre,
             uint16_t* __restrict__ Words, uint32_t* NWords, uint32_t* States, uint32_t* SWords,
             unsigned long long* Stat)
{ // St: per warp statistics to Stat (8 words: rounds, steps, full rounds, clocks, setup clocks, frames, words)
  const long long Ck0 = St ? clock64() : 0;
  unsigned long long NRd = 0, NSt = 0, NFl = 0, NFr = 0, CkA = 0, CkB = 0, CkC = 0; // (clocks: prefetch, steps, words)
  auto Clk = [&]() -> unsigned {
    unsigned T = 0;
    if constexpr (St)
      asm volatile("mov.u32 %0, %%clock;" : "=r"(T)::"memory");
    return T;
  }; // KR: 16-byte records of keys (re7_kctx), else 8-byte records of symbols (re7_ctx)
  using rec_t = typename std::conditional<KR, uint4, uint64_t>::type;
  using ctx_t = typename std::conditional<KR, re7_kctx, re7_ctx>::type;
  const int* KBase = KBaseG; // (one entry per round: read through the cache)
  const int Lane = threadIdx.x & 31;
  unsigned LtM;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(LtM));
  const unsigned LaneBit = LtM + 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= Lay->NW)
    return;
  const int U0 = WarpU[Wp], U1 = WarpU[Wp + 1];
  const int64_t WS = int64_t(CostPre[U0]) + 2 * int64_t(Wp), WEnd = int64_t(CostPre[U1]) + 2 * int64_t(Wp) + 2;
  uint16_t* WB = Words + WS; // (the warp's region)
  asm volatile("" : "+l"(WB)); // (opaque: a register base, each store's address one wide multiply-add of the index)
  uint32_t Wi = uint32_t(WEnd - WS);
  uint32_t X = 0x80000000u | GetRun(Carry, uint64_t(Wp * 32 + Lane) * 31, 31);
  /* lane d: depth d's records of the warp */
  const uint32_t R0L = Lane < NDepth ? GS7[int64_t(Lane) * NU + U0] : 0u;
  const int NfL = Lane < NDepth ? int(GS7[int64_t(Lane) * NU + U1] - R0L) : 0;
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
  auto Load = [&](int D, int R, bool& Has) -> rec_t {
    Has = false;
    rec_t V;
    if constexpr (KR)
      V = make_uint4(~0u, ~0u, ~0u, ~0u);
    else
      V = ~uint64_t(0);
    if (D < 0)
      return V;
    const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, D);
    const uint32_t Bs = __shfl_sync(0xFFFFFFFFu, R0L, D);
    Has = 32 * R + Lane < Nf;
    if (Has)
      V = __ldg(&((const rec_t*)Rec)[uint64_t(Bs) + 32 * R + Lane]);
    return V;
  };
  auto Tab = [&](const rec_t& R, bool Has, re7_tab& T) {
    ctx_t Cx;
    Cx.Init(R, Has);
#pragma unroll
    for (int C = 0; C < 8; ++C)
      T.E[C] = Cx.Child(C, ETab);
    T.Ex = Cx.Ex;
  };
  /* rounds a (now), b, c (entries two rounds ahead), d (record three rounds ahead) */
  int Da = NDepth, Ra = 0;
  Prev(Da, Ra);
  int Db = Da, Rb = Ra;
  Prev(Db, Rb);
  int Dc = Db, Rc = Rb;
  Prev(Dc, Rc);
  bool HasA, HasB, HasC;
  const rec_t RcA = Load(Da, Ra, HasA);
  const rec_t RcB = Load(Db, Rb, HasB);
  rec_t RcC = Load(Dc, Rc, HasC);
  re7_tab T0, T1, T2;
  Tab(RcA, HasA, T0);
  Tab(RcB, HasB, T1);
  (void)KBase;
  /* a round: its steps with Ta, the entries of the round two ahead into Tc (three buffers in rotation: no copies) */
  auto Round = [&](const re7_tab& Ta, re7_tab& Tc) -> bool {
    if (Da < 0)
      return false;
    const unsigned Q0 = Clk();
    int Dd = Dc, Rd = Rc;
    Prev(Dd, Rd);
    bool HasD;
    const rec_t RcD = Load(Dd, Rd, HasD); // three rounds ahead
    ctx_t Cx; // (the keys of the round two ahead)
    Cx.Init(RcC, HasC);
    const uint32_t AllEx = __reduce_or_sync(0xFFFFFFFFu, Ta.Ex);
    if constexpr (St)
    {
      ++NRd;
      NSt += __popc(AllEx);
      NFl += __all_sync(0xFFFFFFFFu, Ta.Ex == 0xFFu) ? 1 : 0;
      NFr += __popc(__ballot_sync(0xFFFFFFFFu, Ta.Ex != 0));
    }
    unsigned Bm[8];
    uint32_t Xo[8];
    const unsigned Q1 = Clk();
    if (__all_sync(0xFFFFFFFFu, Ta.Ex == 0xFFu))
    { // (every lane: 8 children; step 7 - k beside key k: the two dependency chains interleave)
#pragma unroll
      for (int K = 0; K < 8; ++K)
      {
        Xo[7 - K] = X;
        X = Re7Step(Ta.E[7 - K], X, Bm[7 - K]);
        Tc.E[K] = Cx.Child(K, ETab);
      }
    }
    else
    {
#pragma unroll
      for (int C = 0; C < 8; ++C)
        Tc.E[C] = Cx.Child(C, ETab);
#pragma unroll
      for (int C = 7; C >= 0; --C)
      {
        Xo[C] = X;
        Bm[C] = 0u;
        if ((AllEx >> C) & 1u)
          X = Re7Step(Ta.E[C], X, Bm[C]);
      }
    }
    const unsigned Q2 = Clk();
    Re7Words(Bm, Xo, WB, Wi, LtM, LaneBit); // (off the states' chain)
    if constexpr (St)
    {
      const unsigned Q3 = Clk();
      CkA += Q1 - Q0;
      CkB += Q2 - Q1;
      CkC += Q3 - Q2;
    }
    Tc.Ex = Cx.Ex;
    Da = Db;
    Db = Dc;
    Dc = Dd;
    Rc = Rd;
    HasC = HasD;
    RcC = RcD;
    return true;
  };
  const long long Ck1 = St ? clock64() : 0;
  for (;;)
  {
    if (!Round(T0, T2) || !Round(T1, T0) || !Round(T2, T1))
      break;
  }
  if constexpr (St)
    if (Lane == 0)
    {
      unsigned long long* O = Stat + int64_t(Wp) * 12;
      O[8] = CkA;
      O[9] = CkB;
      O[10] = CkC;
      O[0] = NRd;
      O[1] = NSt;
      O[2] = NFl;
      O[3] = (unsigned long long)(clock64() - Ck0);
      O[4] = (unsigned long long)(Ck1 - Ck0);
      O[5] = NFr;
      O[6] = (unsigned long long)(uint32_t(WEnd - WS) - Wi);
      O[7] = (unsigned long long)(U1 - U0);
    }
  States[int64_t(Wp) * 32 + Lane] = X;
  const unsigned Sb = __reduce_add_sync(0xFFFFFFFFu, unsigned(31 - __clz(X)));
  if (Lane == 0)
  {
    NWords[Wp] = uint32_t(WEnd - WS) - Wi;
    SWords[Wp] = (Sb + 31) / 32;
  }
}

__global__ void __launch_bounds__(128)
KRansEnc7(const uint64_t* Rec, const uint32_t* GS7, const int* WarpU, const lay7* Lay, int NU, int NDepth,
          const uint2* ETab, const int* KBaseG, const uint32_t* Carry, const uint64_t* CostPre, uint16_t* __restrict__ Words,
          uint32_t* NWords, uint32_t* States, uint32_t* SWords)
{
  if (Lay->KeyRec)
    RansEnc7Body<true, false>(Rec, GS7, WarpU, Lay, NU, NDepth, ETab, KBaseG, Carry, CostPre, Words, NWords, States, SWords,
                              nullptr);
  else
    RansEnc7Body<false, false>(Rec, GS7, WarpU, Lay, NU, NDepth, ETab, KBaseG, Carry, CostPre, Words, NWords, States, SWords,
                               nullptr);
}

/* the same with per warp statistics (IDX2GPU_V7ESTAT=<csv>) */
__global__ void __launch_bounds__(128)
KRansEnc7S(const uint64_t* Rec, const uint32_t* GS7, const int* WarpU, const lay7* Lay, int NU, int NDepth,
           const uint2* ETab, const int* KBaseG, const uint32_t* Carry, const uint64_t* CostPre, uint16_t* __restrict__ Words,
           uint32_t* NWords, uint32_t* States, uint32_t* SWords, unsigned long long* Stat)
{
  if (Lay->KeyRec)
    RansEnc7Body<true, true>(Rec, GS7, WarpU, Lay, NU, NDepth, ETab, KBaseG, Carry, CostPre, Words, NWords, States, SWords,
                             Stat);
  else
    RansEnc7Body<false, true>(Rec, GS7, WarpU, Lay, NU, NDepth, ETab, KBaseG, Carry, CostPre, Words, NWords, States, SWords,
                              Stat);
}

/* ---------------- the model on the device (as idx2v7::BuildModel; the frequencies by NormCodes' integer arithmetic,
bit-exact with the decoder's) ---------------- */

/* NormCodes (idx2V7Format.h) by a warp: lane l holds the codes of symbols l + 32 j (j < 3, alphabet A <= 96); the
frequencies F the same way (bit-exact with the host's) */
__device__ __forceinline__ void
NormCodes7W(const uint32_t (&Q)[3], int A, const uint64_t* CodeW, uint32_t (&F)[3], int Lane)
{
  /* NormCodes: S = sum of the weights, Big = the first symbol with the largest code */
  uint64_t Sw = 0;
  uint32_t BigK = 0xFFFFFFFFu; // (code << 8 | 255 - symbol: the max picks the largest code, then the first symbol)
#pragma unroll
  for (int J = 0; J < 3; ++J)
  {
    const int S = Lane + 32 * J;
    Sw += CodeW[Q[J]];
    if (Q[J])
    {
      const uint32_t Kq = (Q[J] << 8) | uint32_t(255 - S);
      BigK = BigK == 0xFFFFFFFFu ? Kq : max(BigK, Kq);
    }
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    Sw += __shfl_xor_sync(0xFFFFFFFFu, Sw, D);
    const uint32_t O = __shfl_xor_sync(0xFFFFFFFFu, BigK, D);
    BigK = BigK == 0xFFFFFFFFu ? O : O == 0xFFFFFFFFu ? BigK : max(BigK, O);
  }
  F[0] = F[1] = F[2] = 0;
  int Tot = 0;
  if (BigK != 0xFFFFFFFFu)
  {
    const int Big = 255 - int(BigK & 255u);
#pragma unroll
    for (int J = 0; J < 3; ++J)
      if (Q[J])
      {
        const uint64_t V = (CodeW[Q[J]] * 4096 + Sw / 2) / Sw;
        F[J] = uint32_t(V < 1 ? 1 : V);
        Tot += int(F[J]);
      }
    Tot = int(__reduce_add_sync(0xFFFFFFFFu, unsigned(Tot)));
    int Ex = Tot - 4096;
    if (Ex < 0)
    {
#pragma unroll
      for (int J = 0; J < 3; ++J)
        if (Lane + 32 * J == Big)
          F[J] = uint32_t(int(F[J]) - Ex);
    }
    while (Ex > 0)
    { // (take from the largest, the first if tied)
      uint32_t Bk = 0;
#pragma unroll
      for (int J = 0; J < 3; ++J)
      {
        const int S = Lane + 32 * J;
        if (S < A)
          Bk = max(Bk, (F[J] << 8) | uint32_t(255 - S));
      }
      Bk = __reduce_max_sync(0xFFFFFFFFu, Bk);
      const int Bs = 255 - int(Bk & 255u), Fb = int(Bk >> 8);
      const int T = min(Ex, Fb - 1);
#pragma unroll
      for (int J = 0; J < 3; ++J)
        if (Lane + 32 * J == Bs)
          F[J] = uint32_t(int(F[J]) - T);
      Ex -= T;
      if (T == 0)
        break;
    }
  }
}

/* a warp per context: its codes (7-bit log scale of the counts relative to the largest), frequencies (12 bits, sum 4096),
cumulative, the encoder's entries (as K7ETab), its model entry's length without the context gap (0: unused) */
__global__ void __launch_bounds__(256)
K7Model1(const unsigned* Hist, const int* KBase, const uint64_t* CodeW, uint8_t* Codes, uint2* ETab, uint32_t* Len0,
         uint8_t* AuO, const uint2* FT)
{ // (FT: the entries per frequency, K7FTab)
  const int Lane = threadIdx.x & 31;
  const int C = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (C >= idx2v7::NCtx)
    return;
  const int A = idx2v7::Alphabet(C), B = KBase[C];
  uint32_t H[3];
  uint32_t Mx = 0;
  int Last = -1;
#pragma unroll
  for (int J = 0; J < 3; ++J)
  {
    const int S = Lane + 32 * J;
    H[J] = S < A ? Hist[B + S] : 0u;
    Mx = max(Mx, H[J]);
    if (H[J])
      Last = S;
  }
  Mx = __reduce_max_sync(0xFFFFFFFFu, Mx);
  Last = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(Last + 1))) - 1;
  const int Au = Last + 1;
  /* the codes */
  uint32_t Q[3];
#pragma unroll
  for (int J = 0; J < 3; ++J)
  {
    Q[J] = 0;
    if (H[J])
    { /* 127 + rint(8 log2(h / max)) as the host's double formula: in float (|error| < 2e-5: the inputs to 2^-24, log2f
      1 ulp), in double only within 1e-3 of a rounding boundary (FP64 is 1/64 rate: K7Model1 is on the critical path) */
      const float Lf = 8.0f * log2f(float(H[J]) / float(Mx));
      float L;
      if (fabsf(Lf - floorf(Lf) - 0.5f) < 1e-3f)
        L = float(127.0 + rint(8.0 * log2(double(H[J]) / double(Mx))));
      else
        L = 127.0f + rintf(Lf);
      Q[J] = uint32_t(L < 1.0f ? 1.0f : L > 127.0f ? 127.0f : L);
    }
  }
  uint32_t F[3];
  NormCodes7W(Q, A, CodeW, F, Lane);
  /* the cumulative, the entries, the codes; the entry's length: gamma(alphabet), per symbol 1 + 7 if coded */
  uint32_t Run = 0, Lb = 0;
#pragma unroll
  for (int J = 0; J < 3; ++J)
  {
    const int S = Lane + 32 * J;
    int Tj;
    const int Ej = WarpExcl(int(F[J]), &Tj);
    const uint32_t Cm = Run + uint32_t(Ej);
    Run += uint32_t(Tj);
    if (S < A)
    {
      Codes[B + S] = uint8_t(Q[J]);
      const uint2 Fe = __ldg(&FT[F[J]]);
      ETab[B + S] = F[J] ? make_uint2(Fe.x, Fe.y | Cm) : make_uint2(0u, 0u);
      if (S < Au)
        Lb += Q[J] ? 8u : 1u;
    }
  }
  Lb = __reduce_add_sync(0xFFFFFFFFu, Lb);
  if (Lane == 0)
  {
    Len0[C] = Au ? uint32_t(GammaLen(uint32_t(Au))) + Lb : 0u;
    AuO[C] = uint8_t(Au);
  }
}

/* one block: per used context its previous used one and its bit offset (after gamma(NUsed + 1)); the model's bytes to
Lay; the model words zeroed */
__global__ void __launch_bounds__(1024)
K7Model2(const uint32_t* Len0, int* PrevC, uint64_t* OffC, uint32_t* MWords, int MCapWords, uint32_t* MBytes)
{
  constexpr int NC = idx2v7::NCtx;
  constexpr int Per = (NC + 1023) / 1024;
  __shared__ int Sc[32];
  __shared__ uint64_t S64[32];
  __shared__ int SMax[32];
  (void)MCapWords; // (MWords zeroed by K7Cand)
  const int C0 = threadIdx.x * Per;
  /* the previous used context: an exclusive max-scan of (used ? index : -1) */
  int Mloc = -1, Nu = 0;
  uint64_t Lloc = 0;
  for (int K = 0; K < Per; ++K)
    if (C0 + K < NC && Len0[C0 + K])
    {
      Mloc = C0 + K;
      ++Nu;
    }
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  int X = Mloc;
#pragma unroll
  for (int D = 1; D < 32; D <<= 1)
  {
    const int Y = __shfl_up_sync(0xFFFFFFFFu, X, D);
    if (Lane >= D)
      X = max(X, Y);
  }
  if (Lane == 31)
    SMax[Wi] = X;
  __syncthreads();
  int Pm = -1;
  for (int K = 0; K < Wi; ++K)
    Pm = max(Pm, SMax[K]);
  const int Xp = __shfl_up_sync(0xFFFFFFFFu, X, 1);
  int Prev = Lane ? max(Pm, Xp) : Pm;
  int PrevL[Per];
  for (int K = 0; K < Per; ++K)
  {
    PrevL[K] = Prev;
    if (C0 + K < NC && Len0[C0 + K])
    {
      Lloc += uint64_t(GammaLen(uint32_t(C0 + K - Prev))) + Len0[C0 + K];
      Prev = C0 + K;
    }
  }
  int NUsed;
  BlockExcl(Nu, &NUsed, Sc);
  uint64_t Tot;
  uint64_t O = BlockExcl64(Lloc, &Tot, S64);
  const uint64_t Start = uint64_t(GammaLen(uint32_t(NUsed) + 1u));
  for (int K = 0; K < Per; ++K)
    if (C0 + K < NC && Len0[C0 + K])
    {
      PrevC[C0 + K] = PrevL[K];
      OffC[C0 + K] = Start + O;
      O += uint64_t(GammaLen(uint32_t(C0 + K - PrevL[K]))) + Len0[C0 + K];
    }
  __syncthreads();
  if (threadIdx.x == 0)
  {
    const uint32_t V = uint32_t(NUsed) + 1u;
    const int N = 31 - __clz(V);
    PutRun(MWords, 0, 1u << N, N + 1);
    PutRun(MWords, uint64_t(N + 1), V & ((1u << N) - 1u), N);
    *MBytes = uint32_t((Start + Tot + 7) / 8);
  }
}

/* a warp per used context: gamma(C - previous), gamma(alphabet), per symbol a presence bit and its 7-bit code */
__global__ void __launch_bounds__(256)
K7Model3(const uint32_t* Len0, const int* PrevC, const uint64_t* OffC, const uint8_t* AuA, const uint8_t* Codes,
         const int* KBase, uint32_t* MWords)
{
  const int Lane = threadIdx.x & 31;
  const int C = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (C >= idx2v7::NCtx || !Len0[C])
    return;
  uint64_t P = OffC[C];
  auto Gamma = [&](uint64_t Pos, uint32_t V) -> int {
    const int N = 31 - __clz(V);
    PutRun(MWords, Pos, 1u << N, N + 1);
    PutRun(MWords, Pos + uint64_t(N + 1), V & ((1u << N) - 1u), N);
    return 2 * N + 1;
  };
  const int Au = AuA[C], B = KBase[C];
  if (Lane == 0)
  {
    const int G1 = Gamma(P, uint32_t(C - PrevC[C]));
    Gamma(P + uint64_t(G1), uint32_t(Au));
  }
  P += uint64_t(GammaLen(uint32_t(C - PrevC[C]))) + uint64_t(GammaLen(uint32_t(Au)));
#pragma unroll
  for (int J = 0; J < 3; ++J)
  {
    const int S = Lane + 32 * J;
    const uint32_t Q = S < Au ? Codes[B + S] : 0u;
    const int L = S < Au ? (Q ? 8 : 1) : 0;
    int Tl;
    const int E = WarpExcl(L, &Tl);
    if (L)
      PutRun(MWords, P + uint64_t(E), Q ? (1u | (Q << 1)) : 0u, L);
    P += uint64_t(Tl);
  }
}

/* the end of a Compress (one block): per warp its state words and segment bytes (their offsets SegOff), the model
region at ModelOffset (varint NW, per warp varint units, words, tail bytes, state words; then the model bits), the
paddings zeroed, the sizes and offsets patched into the header (Out) and copied to TailH (mapped pinned) */
__global__ void __launch_bounds__(1024)
K7Tail(const uint32_t* NWords, const uint32_t* SWords, const int* WarpU, const uint32_t* TBw, lay7* Lay,
       const uint8_t* MBits, const uint32_t* MBytesD, uint8_t* Out, uint64_t OutCap, uint64_t* SegOff,
       stream_header Hh, volatile uint64_t* TailH)
{
  __shared__ int Sc[32];
  __shared__ uint64_t S64[32];
  __shared__ uint64_t SMo, SDir0;
  const int NW = Lay->NW;
  const uint32_t MBytes = *MBytesD;
  const int Tid = threadIdx.x, NT = blockDim.x;
  const int Per = (NW + NT - 1) / NT, K0 = min(NW, Tid * Per), K1 = min(NW, K0 + Per);
  auto VarLen = [](uint32_t V) { int L = 1; while (V >= 128) { V >>= 7; ++L; } return L; };
  auto PutVar = [](uint8_t* P, uint32_t V) {
    while (V >= 128)
    {
      *P++ = uint8_t(V | 128);
      V >>= 7;
    }
    *P = uint8_t(V);
    return P + 1;
  };
  uint64_t SegB = 0;
  int DirB = 0;
  for (int K = K0; K < K1; ++K)
  {
    const uint32_t Sw = SWords[K];
    SegB += 16 + uint64_t(Sw) * 4 + uint64_t((NWords[K] + 1) / 2) * 4;
    DirB += VarLen(uint32_t(WarpU[K + 1] - WarpU[K])) + VarLen(NWords[K]) + VarLen(TBw[K]) + VarLen(Sw);
  }
  /* 64-bit block scan of the segment bytes */
  const int Lane = Tid & 31, Wi = Tid >> 5;
  uint64_t X = SegB;
#pragma unroll
  for (int D = 1; D < 32; D <<= 1)
  {
    const uint64_t Y = __shfl_up_sync(0xFFFFFFFFu, X, D);
    if (Lane >= D)
      X += Y;
  }
  if (Lane == 31)
    S64[Wi] = X;
  __syncthreads();
  uint64_t Pre = 0, SymB = 0;
  for (int K = 0; K < NT / 32; ++K)
  {
    Pre += K < Wi ? S64[K] : 0;
    SymB += S64[K];
  }
  int DirTot;
  const int DirO = BlockExcl(DirB, &DirTot, Sc);
  uint64_t Run = Pre + X - SegB;
  for (int K = K0; K < K1; ++K)
  {
    SegOff[K] = Run;
    Run += 16 + uint64_t(SWords[K]) * 4 + uint64_t((NWords[K] + 1) / 2) * 4;
  }
  if (Tid == 0)
  {
    const uint64_t Mo = (Lay->TableOffset + (Lay->TableBits + 7) / 8 + 15) / 16 * 16;
    const uint64_t Dir0 = uint64_t(VarLen(uint32_t(NW)));
    const uint64_t MB = Dir0 + uint64_t(DirTot) + MBytes;
    const uint64_t So = (Mo + MB + 15) / 16 * 16;
    const uint64_t Tot = So + SymB;
    Lay->ModelOffset = Mo;
    Lay->ModelBytes = MB;
    Lay->MBitsOff = Mo + Dir0 + uint64_t(DirTot);
    Lay->MBitsBytes = MBytes;
    Lay->SymOffset = So;
    Lay->SymBytes = SymB;
    Lay->TotalBytes = Tot;
    Lay->Overflow = Tot + 64 > OutCap ? 1 : 0;
    SMo = Mo;
    SDir0 = Dir0;
    if (!Lay->Overflow)
    {
      Hh.TotalBytes = Tot;
      Hh.TableOffset = Lay->TableOffset;
      Hh.TableBits = Lay->TableBits;
      Hh.PayloadOffset = Lay->PayloadOffset;
      Hh.PayloadBits = Lay->PayBytes * 8;
      Hh.ModelOffset = Mo;
      Hh.ModelBytes = MB;
      Hh.SymOffset = So;
      Hh.SymBytes = SymB;
      memcpy(Out, &Hh, sizeof(stream_header));
      PutVar(Out + Mo, uint32_t(NW));
    }
    if (TailH)
    {
      TailH[0] = Tot;
      TailH[1] = MB;
      TailH[2] = So;
      TailH[3] = SymB;
      TailH[4] = uint64_t(Lay->Overflow);
      TailH[5] = uint64_t(NW);
      TailH[6] = Lay->PayloadOffset;
      TailH[7] = Lay->PayBytes;
      TailH[8] = Lay->TableBits;
      TailH[9] = Mo;
      TailH[10] = Lay->TableOffset;
    }
  }
  __syncthreads();
  if (Lay->Overflow)
    return;
  const uint64_t Mo = SMo, Dir0 = SDir0;
  uint8_t* P = Out + Mo + Dir0 + DirO;
  for (int K = K0; K < K1; ++K)
  {
    P = PutVar(P, uint32_t(WarpU[K + 1] - WarpU[K]));
    P = PutVar(P, NWords[K]);
    P = PutVar(P, TBw[K]);
    P = PutVar(P, SWords[K]);
  }
  (void)MBits; // (copied by KGather7)
  /* the paddings (after the payload's last word, after the table) */
  for (uint64_t I = (Lay->PayloadOffset + Lay->PayBytes + 3) / 4 * 4 + Tid; I < Lay->TableOffset; I += NT)
    Out[I] = 0;
  for (uint64_t I = Lay->TableOffset + (Lay->TableBits + 7) / 8 + Tid; I < Mo; I += NT)
    Out[I] = 0;
  for (uint64_t I = Mo + Lay->ModelBytes + Tid; I < Lay->SymOffset; I += NT)
    Out[I] = 0;
}

/* the symbol segments (a block per v7 warp): 16 bytes of nibbles (state bits - 17), the states without their top bit
(packed), the words (16-bit, 32-bit padded) */
__global__ void __launch_bounds__(128)
KGather7(const uint32_t* States, const uint32_t* NWords, const uint32_t* SWords, const uint64_t* SegOff,
         const int* WarpU, const uint64_t* CostPre, const uint16_t* Words, const lay7* Lay, uint8_t* Out,
         const uint8_t* MBits)
{ // (also the model bits: a slice per block)
  const int W = blockIdx.x;
  if (Lay->Overflow)
    return;
  {
    const uint32_t MB = Lay->MBitsBytes, Sl = (MB + gridDim.x - 1) / gridDim.x;
    uint8_t* Mo = Out + Lay->MBitsOff;
    for (uint32_t I = uint32_t(W) * Sl + threadIdx.x; I < min(MB, uint32_t(W + 1) * Sl); I += blockDim.x)
      Mo[I] = MBits[I];
  }
  if (W >= Lay->NW)
    return;
  uint8_t* Sg = Out + Lay->SymOffset + SegOff[W];
  const uint32_t Sw = SWords[W], Nw = NWords[W];
  if (threadIdx.x < 32)
  {
    const int Lane = threadIdx.x;
    const uint32_t X = States[int64_t(W) * 32 + Lane];
    const int Lb = 32 - __clz(X);
    for (uint32_t I = Lane; I < 4 + Sw; I += 32)
      ((uint32_t*)Sg)[I] = 0u;
    __syncwarp();
    atomicOr((uint32_t*)Sg + (Lane >> 3), uint32_t(Lb - 17) << (8 * ((Lane >> 1) & 3) + 4 * (Lane & 1)));
    int SbT;
    const int SbO = WarpExcl(Lb - 1, &SbT);
    PutRun((uint32_t*)(Sg + 16), uint64_t(SbO), X & ((1u << (Lb - 1)) - 1u), Lb - 1);
  }
  uint32_t* Wd = (uint32_t*)(Sg + 16 + uint64_t(Sw) * 4);
  const uint16_t* Src = Words + CostPre[WarpU[W + 1]] + 2 * uint64_t(W) + 2 - Nw;
  const uint32_t N2 = (Nw + 1) / 2;
  for (uint32_t J = threadIdx.x; J < N2; J += blockDim.x)
  {
    const uint32_t A = __ldg(&Src[2 * J]), B = 2 * J + 1 < Nw ? uint32_t(__ldg(&Src[2 * J + 1])) : 0u;
    Wd[J] = A | (B << 16);
  }
}

/* decoder: the tables of the used contexts (a warp each; Desc: alphabet, cumulative offset, LUT offset, LUT bits | code
offset << 8): frequencies (NormCodes), the cumulative table (A + 1 entries), the LUT (bucket b: the symbols >= 1 whose
cumulative is <= b << (12 - bits)); block 0 also writes the guard entries after the tables */
__global__ void __launch_bounds__(256)
K7DTabs(const uint4* Desc, int NUsed, const uint8_t* Codes, const uint64_t* CodeW, uint16_t* Cum, uint8_t* Lut,
        uint32_t CumEnd)
{
  __shared__ uint16_t SC[8][100];
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  if (blockIdx.x == 0 && threadIdx.x < 8)
    Cum[CumEnd + threadIdx.x] = 0xFFFFu;
  const int I = blockIdx.x * (blockDim.x >> 5) + Wi;
  if (I >= NUsed)
    return;
  const uint4 Dd = Desc[I];
  const int A = int(Dd.x), Lb = int(Dd.w & 255u);
  const uint32_t CumOff = Dd.y, LutOff = Dd.z, CodeOff = Dd.w >> 8;
  uint32_t Q[3];
#pragma unroll
  for (int J = 0; J < 3; ++J)
  {
    const int S = Lane + 32 * J;
    Q[J] = S < A ? uint32_t(Codes[CodeOff + S]) : 0u;
  }
  uint32_t F[3];
  NormCodes7W(Q, A, CodeW, F, Lane);
  uint16_t* Sc = SC[Wi];
  uint32_t Run = 0;
#pragma unroll
  for (int J = 0; J < 3; ++J)
  {
    const int S = Lane + 32 * J;
    int Tj;
    const int Ej = WarpExcl(int(F[J]), &Tj);
    if (S < A)
    {
      Sc[S] = uint16_t(Run + uint32_t(Ej));
      Cum[CumOff + S] = uint16_t(Run + uint32_t(Ej));
    }
    Run += uint32_t(Tj);
  }
  if (Lane == 0)
  {
    Sc[A] = uint16_t(1u << RansQ);
    Cum[CumOff + A] = uint16_t(1u << RansQ);
  }
  __syncwarp();
  const int NB = 1 << Lb, Sh = RansQ - Lb;
  for (int Bk = Lane; Bk < max(8, NB); Bk += 32)
  {
    uint32_t Cnt = 0;
    if (Bk < NB)
    { // the symbols Sy in [1, A) with Cum[Sy] <= Bk << Sh (Cum nondecreasing): the last such Sy
      const uint32_t Th = uint32_t(Bk) << Sh;
      int Lo = 1, Hi = A; // first Sy >= 1 with Cum[Sy] > Th
      while (Lo < Hi)
      {
        const int M = (Lo + Hi) >> 1;
        if (Sc[M] <= Th)
          Lo = M + 1;
        else
          Hi = M;
      }
      Cnt = uint32_t(Lo - 1);
    }
    Lut[LutOff + Bk] = uint8_t(Cnt);
  }
}
