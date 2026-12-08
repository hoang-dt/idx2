/* Stream v7 on the GPU (included by idx2Gpu.cu after the v6 kernels). The format is the CPU codec's
(Source/Core/idx2V7Codec.cpp; the shared pieces in idx2V7Format.h): the v6 transform, weights and quantization, the
units in v7 order (levels finest first, bricks, the subbands of a brick together), warps of units coded with 32 rANS
lanes, symbol set T (one symbol per existing child of a significant node), tails per warp in raster order.

Decoder: the exponent table (KTopTableDec as v6, then KSegTablesDec7), the warp directory and the model (host), the
symbols (KBfs7: one CUDA warp per v7 warp, the frames of a depth 32 per round, step c = child c of every lane; the node
planes to DV as v6, the tail bits of each unit, then the units' first tail bits in their warp), the values (KRecon in
raster order: ReconUnit<Real, true>), the v6 inverse transform. */

/* the warps' symbols (one CUDA warp per v7 warp) */
struct bfs7_args
{
  const uinfo* UI;        // by plan unit
  const uint8_t* Exps;    // by plan unit
  int8_t* V;              // node planes (v6 layout)
  const uint32_t* LeafPos;
  const tree_desc* Trees;
  int NTrees, NU, NW, MaxFr, FullFirst;
  const int* WarpU;       // [NW + 1] first v7 unit of each warp
  const int* Ord;         // v7 unit -> plan unit
  uint64_t* Front;        // [2][NU * MaxFr] frames (plan unit << 32 | node << 8 | plane)
  const uint8_t* Region;  // the symbol segments
  const uint64_t* SegOff; // [NW + 1]
  const uint32_t* TailB;  // [NW] tail bytes of each warp (a check)
  uint32_t* Carry;        // per warp 31 words: its final states (lane l: bits [31 l, 31 l + 31)), zeroed
  uint32_t* UBits;        // by plan unit: its tail bits
  uint64_t* UnitOff;      // by plan unit: warp << 32 | its first bit in the warp's tails
  int* Error;
  unsigned long long* Dbg; // (IDX2GPU_V7STAT) per warp: rounds, steps, active lane steps, searches, clocks, units, frames
};

/* cp.async (sm_80+): 4 bytes global -> shared (Bytes 0: zero fill), groups */
__device__ __forceinline__ void
CpAsync4(uint32_t SmAddr, const void* G, int Bytes)
{
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(SmAddr), "l"(G), "r"(Bytes) : "memory");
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
template <bool Sh, bool Dbg> __global__ void __launch_bounds__(512)
KBfs7(bfs7_args B, v6_dec_tabs Tb)
{
  extern __shared__ uint32_t SmW7[];
  const uint32_t* Off = Tb.Off;
  const uint16_t* Cm = Tb.Cum;
  const uint8_t* Lut = Tb.Lut;
  uint8_t* Sp = (uint8_t*)SmW7;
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
  Sp += V6Pad16(size_t(B.NTrees) * sizeof(tree_desc));
  uint16_t* Rg = (uint16_t*)Sp + (threadIdx.x >> 5) * Ring7;
  __syncthreads();
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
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
  /* the roots (full units first when FullFirst); the unit tail bits start at 0 (a single coefficient: its E bits) */
  int NF = 0;
  for (int Pass = 0; Pass < (B.FullFirst ? 2 : 1); ++Pass)
    for (int R = U0; R < U1; R += 32)
    {
      const int U = R + Lane;
      int E = 0, P = 0;
      if (U < U1)
      {
        P = B.Ord[U];
        E = B.Exps[P];
        const uinfo Ui = B.UI[P];
        const int H = Trees[Ui.Tree].Height;
        if (Pass == 0)
          B.UBits[P] = (E && H == 0) ? uint32_t(E) : 0u;
        if (H < 1 || (B.FullFirst && int((Ui.Sb >> 30) & 1u) != (Pass == 0 ? 1 : 0)))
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
      if (I + 32 < NF)
        Un = B.UI[int(Fn >> 32)];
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
      for (uint32_t M = AllEx; M; M &= M - 1u)
      { /* straight-line for every lane (the inactive ones keep their state) */
        const int C = __ffs(M) - 1;
        const bool Act = (Ex >> C) & 1u;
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
  for (int R = U0; R < U1; R += 32)
  {
    const int U = R + Lane;
    int P = 0;
    uint32_t Bits = 0;
    if (U < U1)
    {
      P = B.Ord[U];
      Bits = __ldcg(&B.UBits[P]);
    }
    int Tot;
    const int Ex = WarpExcl(int(Bits), &Tot);
    if (U < U1)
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

/* the exponents of a segment of 64 v7 units (the v6 table without the tail totals), to plan order */
__global__ void
KSegTablesDec7(const uint32_t* In, const uint64_t* TopBits, const uint64_t* SegOff, int NU, int NSeg, const int* Ord,
               uint8_t* Exps)
{
  const int Sg = blockIdx.x * blockDim.x + threadIdx.x;
  if (Sg >= NSeg)
    return;
  uint32_t T[2 * SegUnits];
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  bit_src S{ In, *TopBits + SegOff[Sg] };
  BicGet(S, T, N);
  for (int I = 0; I < N; ++I)
    Exps[Ord[U0 + I]] = uint8_t(min(33u, T[N - 1 + I] - 1u));
}
