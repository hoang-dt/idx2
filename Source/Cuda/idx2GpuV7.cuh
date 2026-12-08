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
};

template <bool Sh> __global__ void __launch_bounds__(1024)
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
  __syncthreads();
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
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
  /* one warp step in two parts (as KBfsD): the active lanes decode a symbol of the table O, then the renormalization
  (the words in lane order) */
  auto Dec = [&](bool Act, uint32_t O) -> uint32_t {
    uint32_t S = 0;
    if (Act)
    {
      const uint32_t Slot = X & ((1u << RansQ) - 1u);
      const uint16_t* Cc = Cm + (O & 0xFFFFu);
      S = Lut[((O >> 13) & 0xFFF8u) + (Slot >> (RansQ - 1 - int(O >> 29)))];
      const uint32_t C0 = Cc[S], C1 = Cc[S + 1], C2 = Cc[S + 2], C3 = Cc[S + 3];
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
      const int P = int(F >> 32), Node = int((F >> 8) & 0xFFFFFu), Ps = int(F & 0xFF);
      int Nc = 0, H = 0;
      uint32_t Ex = 0, Cb = 0;
      bool Leaf = false;
      int8_t* Pk = nullptr;
      if (Has)
      {
        const tree_desc& T = Trees[Ui.Tree];
        H = T.Height;
        Nc = T.NChildren[D];
        Leaf = D + 1 == H;
        Cb = uint32_t(idx2v7::CtxOf(min(H - D - 1, 3), idx2v7::PsClass(Ps), 0));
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
      uint32_t KLo = 0xFFFFFFFFu, KHi = 0xFFFFFFFFu; // the children's bytes (0xFF: insignificant or absent)
      uint32_t St = (Ex & (Ex - 1u)) == 0 ? 1u : 0u;  // (no previous sibling; the first existing child the only one)
      uint32_t Cn = 0, TBits = 0;
      const int NcW = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(32 - __clz(Ex))));
      for (int C = 0; C < NcW; ++C)
      {
        const bool Act = (Ex >> C) & 1u;
        if (!__any_sync(0xFFFFFFFFu, Act))
          continue;
        const uint32_t Sy = Dec(Act, Off[Cb + St]);
        Ren(Act);
        if (Act)
        {
          const int Sv = Leaf ? int(Sy >> 1) : int(Sy);
          const int Pc = Ps - Sv;
          Bad |= uint32_t(Sv > Ps + 1);
          uint32_t Bv;
          if (Leaf)
          {
            Bv = Pc < 0 ? 0xFFu : (uint32_t(Pc) | (Pc >= 1 ? 0x40u | ((Sy & 1u) << 5) : 0u));
            TBits += Pc < 0 ? 0u : uint32_t(max(Pc, 1));
          }
          else
            Bv = uint32_t(uint8_t(int8_t(max(Pc, -1))));
          const uint32_t Sh8 = 8u * uint32_t(C & 3), Mb = ~(0xFFu << Sh8), Vb = Bv << Sh8;
          if (C < 4)
            KLo = (KLo & Mb) | Vb;
          else
            KHi = (KHi & Mb) | Vb;
          Cn = min(2u, Cn + uint32_t(Sv == 0));
          const uint32_t Rem = Ex >> (C + 1);
          const uint32_t Last = (Rem && !(Rem & (Rem - 1u))) ? 1u : 0u;
          const uint32_t Pv = Pc < 0 ? 5u : 1u + uint32_t(min(Sv, 3));
          St = Pv * 4u + (Cn ? Cn + 1u : Last);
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
      /* the leaf frames' tail bits to their units (a unit's frames are on neighbouring lanes) */
      const bool Lf = Has && Leaf;
      if (__any_sync(0xFFFFFFFFu, Lf))
      {
        const unsigned Gm = __match_any_sync(0xFFFFFFFFu, Lf ? P : -1);
        const unsigned Sum = __reduce_add_sync(Gm, Lf ? TBits : 0u);
        if (Lf && Lane == __ffs(Gm) - 1 && Sum)
          atomicAdd(&B.UBits[P], Sum);
      }
      /* the next depth's frames: the significant internal children */
      uint32_t Push = 0;
      if (Has && !Leaf)
        for (int C = 0; C < Nc; ++C)
        {
          const uint32_t Pl = (C < 4 ? KLo >> (8 * C) : KHi >> (8 * (C - 4))) & 0xFFu;
          Push |= uint32_t(Pl != 0xFFu) << C;
        }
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
  Bad |= uint32_t(Ptr > NWd) | uint32_t(Run > 8 * B.TailB[Wp]);
  if (__any_sync(0xFFFFFFFFu, Bad) && Lane == 0)
    atomicOr(B.Error, 1);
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
