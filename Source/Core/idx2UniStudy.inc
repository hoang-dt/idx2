/* (study, IDX2_UNI_STUDY=<out file>, 1 thread) costs of significance coding schemes on the coded units:
A: v1.2 per-plane joint masks (with the joint first refinement), A0: the same without it, B: v5 split mask + d per
significant child, B2: d with the previous d of the frame as context. Static per-file models: the cost is the
empirical entropy (rANS ~ entropy), plus Huffman (per-context codes) for A. GPU proxy: steps per frame, and per
simulated warp (~3600 symbols, frames depth by depth, rounds of 32) the sum over rounds of the largest frame. */

struct uni_study_tab
{
  std::vector<std::array<u64, 257>> N;
  explicit uni_study_tab(int NCtx = 0) : N(NCtx) { for (auto& A : N) A.fill(0); }
  void Add(int Ctx, int Sym) { ++N[Ctx][Sym]; }
  /* cost with frequencies normalized to 2^Q (every symbol seen >= 1, as KNormFreq), the dense table entries (per used
  context: the largest symbol seen + 2) and the symbols seen */
  void QCost(int Q, f64* Bits, i64* Dense, i64* Seen) const
  {
    *Bits = 0;
    *Dense = 0;
    *Seen = 0;
    for (const auto& A : N)
    {
      u64 Tot = 0;
      int MaxS = -1;
      for (int S = 0; S < 257; ++S)
        if (A[S])
        {
          Tot += A[S];
          MaxS = S;
          ++*Seen;
        }
      if (!Tot)
        continue;
      *Dense += MaxS + 2;
      std::vector<i64> F(257, 0);
      i64 Sum = 0;
      int Big = 0;
      for (int S = 0; S < 257; ++S)
        if (A[S])
        {
          F[S] = Max(i64(1), i64((A[S] * (u64(1) << Q) + Tot / 2) / Tot));
          Sum += F[S];
          if (A[S] > A[Big])
            Big = S;
        }
      while (Sum > (i64(1) << Q))
      {
        int B = -1;
        for (int S = 0; S < 257; ++S)
          if (F[S] > 1 && (B < 0 || F[S] > F[B]))
            B = S;
        const i64 Take = Min(Sum - (i64(1) << Q), F[B] - 1);
        F[B] -= Take;
        Sum -= Take;
      }
      F[Big] += (i64(1) << Q) - Sum;
      for (int S = 0; S < 257; ++S)
        if (A[S])
          *Bits += f64(A[S]) * (f64(Q) - log2(f64(F[S])));
    }
  }
  void Cost(f64* Ent, f64* Huf, u64* Syms, int* NCtx, i64* TabBits) const
  {
    *Ent = 0;
    *Huf = 0;
    *Syms = 0;
    *NCtx = 0;
    *TabBits = 0;
    for (const auto& A : N)
    {
      u64 Tot = 0;
      int Nz = 0;
      for (u64 V : A)
      {
        Tot += V;
        Nz += V > 0;
      }
      if (!Tot)
        continue;
      ++*NCtx;
      *Syms += Tot;
      *TabBits += 8 + 6 * Nz;
      for (u64 V : A)
        if (V)
          *Ent += f64(V) * log2(f64(Tot) / f64(V));
      /* Huffman lengths (no limit; >= 1 bit) */
      std::vector<std::pair<u64, int>> H; // (weight, node)
      std::vector<int> Parent, Sym;
      for (int S = 0; S < 257; ++S)
        if (A[S])
        {
          H.push_back({ A[S], int(Parent.size()) });
          Parent.push_back(-1);
          Sym.push_back(S);
        }
      const int NL = int(Parent.size());
      if (NL == 1)
      {
        *Huf += f64(Tot);
        continue;
      }
      auto Cmp = [](const std::pair<u64, int>& X, const std::pair<u64, int>& Y) { return X.first > Y.first; };
      std::make_heap(H.begin(), H.end(), Cmp);
      while (H.size() > 1)
      {
        std::pop_heap(H.begin(), H.end(), Cmp);
        auto X = H.back();
        H.pop_back();
        std::pop_heap(H.begin(), H.end(), Cmp);
        auto Y = H.back();
        H.pop_back();
        const int P = int(Parent.size());
        Parent.push_back(-1);
        Parent[X.second] = P;
        Parent[Y.second] = P;
        H.push_back({ X.first + Y.first, P });
        std::push_heap(H.begin(), H.end(), Cmp);
      }
      for (int I = 0; I < NL; ++I)
      {
        int L = 0;
        for (int J = I; Parent[J] >= 0; J = Parent[J])
          ++L;
        *Huf += f64(A[Sym[I]]) * L;
      }
    }
  }
};

struct uni_study
{
  FILE* Out = nullptr;
  uni_study_tab A{ SigNCtx + 9 * 6 }, A0{ SigNCtx }, Bm{ 8 * 6 }, Bd{ 8 * 32 }, Bd2{ 8 * 32 * 5 };
  uni_study_tab AR3{ SigNCtx + 9 * 6 }, AH3{ SigNCtx + 9 * 6 }, AR3H3{ SigNCtx + 9 * 6 }, AP3{ SigNCtx + 9 * 6 };
  u64 Signs = 0, Ref = 0, RefJ = 0, NUnits = 0, NFrames = 0;
  u64 StepsA = 0, StepsA0 = 0, StepsB = 0;
  /* warp simulation */
  std::vector<std::vector<u8>> WA, WA0, WB, WEp;
  u64 WarpSyms = 0, RoundA = 0, RoundA0 = 0, RoundB = 0, NWarps = 0;
  u64 RoundAEp = 0, RoundAIdeal = 0, LaneStepsA = 0; // A with the frames of a depth sorted by plane / by steps
  u64 RoundAUnit = 0;                                 // ... sorted by plane within each unit
  std::vector<std::vector<u32>> WSeg;                 // per depth: the start of each unit's frames
  int Level = 0;
  std::array<u64, 16> UnitsPerLevel = {};

  void Flush()
  {
    auto Rounds = [](std::vector<std::vector<u8>>& W, u64* R) {
      for (auto& V : W)
      {
        for (size_t I = 0; I < V.size(); I += 32)
        {
          int M = 0;
          for (size_t J = I; J < Min(V.size(), I + 32); ++J)
            M = Max(M, int(V[J]));
          *R += u64(M);
        }
        V.clear();
      }
    };
    if (WarpSyms)
      ++NWarps;
    for (size_t D = 0; D < WA.size(); ++D)
    { /* sorted by plane (descending, stable), and by steps (descending: the best packing) */
      std::vector<std::pair<int, int>> V; // (key, steps)
      for (size_t I = 0; I < WA[D].size(); ++I)
      {
        V.push_back({ -int(WEp[D][I]), int(WA[D][I]) });
        LaneStepsA += WA[D][I];
      }
      std::stable_sort(V.begin(), V.end(), [](const std::pair<int, int>& X, const std::pair<int, int>& Y) { return X.first < Y.first; });
      for (size_t I = 0; I < V.size(); I += 32)
      {
        int M = 0;
        for (size_t J = I; J < Min(V.size(), I + 32); ++J)
          M = Max(M, V[J].second);
        RoundAEp += u64(M);
      }
      { /* sorted by plane within each unit */
        std::vector<std::pair<int, int>> U2;
        const std::vector<u32>& Sg = WSeg[D];
        for (size_t K = 0; K < Sg.size(); ++K)
        {
          const size_t A0 = Sg[K], A1 = K + 1 < Sg.size() ? Sg[K + 1] : WA[D].size();
          std::vector<std::pair<int, int>> Seg;
          for (size_t I = A0; I < A1; ++I)
            Seg.push_back({ -int(WEp[D][I]), int(WA[D][I]) });
          std::stable_sort(Seg.begin(), Seg.end(), [](const std::pair<int, int>& X, const std::pair<int, int>& Y) { return X.first < Y.first; });
          U2.insert(U2.end(), Seg.begin(), Seg.end());
        }
        for (size_t I = 0; I < U2.size(); I += 32)
        {
          int M = 0;
          for (size_t J = I; J < Min(U2.size(), I + 32); ++J)
            M = Max(M, U2[J].second);
          RoundAUnit += u64(M);
        }
        WSeg[D].clear();
      }
      std::vector<int> W(WA[D].begin(), WA[D].end());
      std::sort(W.begin(), W.end(), [](int X, int Y) { return X > Y; });
      for (size_t I = 0; I < W.size(); I += 32)
        RoundAIdeal += u64(W[I]);
      WEp[D].clear();
    }
    Rounds(WA, &RoundA);
    Rounds(WA0, &RoundA0);
    Rounds(WB, &RoundB);
    WarpSyms = 0;
  }
  ~uni_study()
  {
    if (!Out)
      return;
    Flush();
    f64 E, H;
    u64 S;
    int Nc;
    i64 Tb;
    fprintf(Out, "units %llu frames %llu warps %llu signs %llu ref %llu refj %llu\n", (unsigned long long)NUnits,
            (unsigned long long)NFrames, (unsigned long long)NWarps, (unsigned long long)Signs,
            (unsigned long long)Ref, (unsigned long long)RefJ);
    A.Cost(&E, &H, &S, &Nc, &Tb);
    fprintf(Out, "A  syms %llu ent %.0f huf %.0f ctx %d tab %lld steps %llu rounds %llu\n", (unsigned long long)S, E,
            H, Nc, (long long)Tb, (unsigned long long)StepsA, (unsigned long long)RoundA);
    fprintf(Out, "AR rounds %llu byplane %llu ideal %llu lanesteps %llu unitplane %llu\n", (unsigned long long)RoundA,
            (unsigned long long)RoundAEp, (unsigned long long)RoundAIdeal, (unsigned long long)LaneStepsA,
            (unsigned long long)RoundAUnit);
    A0.Cost(&E, &H, &S, &Nc, &Tb);
    fprintf(Out, "A0 syms %llu ent %.0f huf %.0f ctx %d tab %lld steps %llu rounds %llu\n", (unsigned long long)S, E,
            H, Nc, (long long)Tb, (unsigned long long)StepsA0, (unsigned long long)RoundA0);
    f64 E1, H1, E2, H2, E3, H3;
    u64 S1, S2, S3;
    int N1, N2, N3;
    i64 T1, T2, T3;
    Bm.Cost(&E1, &H1, &S1, &N1, &T1);
    Bd.Cost(&E2, &H2, &S2, &N2, &T2);
    Bd2.Cost(&E3, &H3, &S3, &N3, &T3);
    fprintf(Out, "Bm syms %llu ent %.0f huf %.0f ctx %d tab %lld\n", (unsigned long long)S1, E1, H1, N1, (long long)T1);
    fprintf(Out, "Bd syms %llu ent %.0f huf %.0f ctx %d tab %lld steps %llu rounds %llu\n", (unsigned long long)S2, E2,
            H2, N2, (long long)T2, (unsigned long long)StepsB, (unsigned long long)RoundB);
    fprintf(Out, "Bd2 syms %llu ent %.0f huf %.0f ctx %d tab %lld\n", (unsigned long long)S3, E3, H3, N3, (long long)T3);
    auto Var = [&](const char* Nm, const uni_study_tab& Tb) {
      f64 Ev, Hv, Q12, Q15;
      u64 Sv;
      int Nv;
      i64 Tv, D12, S12, D15, S15;
      Tb.Cost(&Ev, &Hv, &Sv, &Nv, &Tv);
      Tb.QCost(12, &Q12, &D12, &S12);
      Tb.QCost(15, &Q15, &D15, &S15);
      fprintf(Out, "%s ent %.0f huf %.0f q12 %.0f q15 %.0f ctx %d dense %lld seen %lld\n", Nm, Ev, Hv, Q12, Q15, Nv,
              (long long)D12, (long long)S12);
    };
    Var("VA", A);
    Var("VAR3", AR3);
    Var("VAH3", AH3);
    Var("VAR3H3", AR3H3);
    Var("VAP3", AP3);
    fclose(Out);
  }
};

static uni_study* UniStudy_ = []() -> uni_study* {
  const char* F = getenv("IDX2_UNI_STUDY");
  if (!F)
    return nullptr;
  static uni_study U;
  U.Out = fopen(F, "w");
  return &U;
}();

static void
UniStudyNode(tree_ctx& C, int Depth, int Node, int Ps)
{
  uni_study& U = *UniStudy_;
  const subband_tree& T = *C.T;
  const bit_tables& Bt = GetBitTables();
  const int Nc = T.NChildren[Depth];
  const int C0 = Node * Nc;
  int Ch[8], Ne = 0;
  for (int I = 0; I < Nc; ++I)
    if (C.Full || NodeExists(C, Depth + 1, C0 + I))
      Ch[Ne++] = C0 + I;
  const bool Leaves = Depth + 1 == T.Height;
  const int Hc = Min(T.Height - (Depth + 1), 7), Psb = PlaneBucket(Ps);
  const u32 All = (1u << Ne) - 1;
  int Pl[8];
  for (int K = 0; K < Ne; ++K)
  {
    const u64 V = Leaves ? C.Mags[Ch[K]] : C.Ors[Depth + 1][Ch[K]];
    Pl[K] = V ? Msb(V) : -1;
  }
  auto PlaneMask = [&](int B) {
    u32 M = 0;
    for (int K = 0; K < Ne; ++K)
      M |= u32(Pl[K] == B) << K;
    return M;
  };
  auto BitMask = [&](int B) { // leaves: bit B of the magnitudes
    u32 M = 0;
    for (int K = 0; K < Ne; ++K)
      M |= u32((C.Mags[Ch[K]] >> B) & 1) << K;
    return M;
  };
  /* A: v1.2 order with the joint first refinement */
  int StA = 0;
  {
    u32 Sig = 0;
    for (int B = Ps; B >= 0; --B)
    {
      const bool Joint = Leaves && B == Ps - 1;
      if (Sig == All && !Joint)
        break;
      const u32 Cand = All & ~Sig, Newly = PlaneMask(B) & Cand;
      const int NCand = Popcnt(Cand);
      u32 Mask = Bt.Compress[Cand][Newly];
      int Ctx;
      if (Joint)
      {
        Ctx = SigNCtx + NCand * 6 + Psb;
        Mask |= u32(Bt.Compress[Sig][BitMask(B)]) << NCand;
      }
      else
        Ctx = SigCtx(Hc, Min(Ps - B, 7), NCand, Psb);
      if (B == Ps && !Joint && NCand == 1)
        ; // implied (the last candidate at Ps)
      else
      {
        U.A.Add(Ctx, int(Mask));
        const int P3 = Psb <= 1 ? 0 : Psb <= 3 ? 1 : 2;
        U.AR3.Add(Joint ? Ctx : SigCtx(Hc, Min(Ps - B, 3), NCand, Psb), int(Mask));
        U.AH3.Add(Joint ? Ctx : SigCtx(Min(Hc, 3), Min(Ps - B, 7), NCand, Psb), int(Mask));
        U.AR3H3.Add(Joint ? Ctx : SigCtx(Min(Hc, 3), Min(Ps - B, 3), NCand, Psb), int(Mask));
        U.AP3.Add(Joint ? Ctx : SigCtx(Hc, Min(Ps - B, 7), NCand, P3), int(Mask));
        ++StA;
      }
      Sig |= Newly;
    }
  }
  /* A0: masks only */
  int StA0 = 0;
  {
    u32 Sig = 0;
    for (int B = Ps; B >= 0 && Sig != All; --B)
    {
      const u32 Cand = All & ~Sig, Newly = PlaneMask(B) & Cand;
      const int NCand = Popcnt(Cand);
      if (!(B == Ps && NCand == 1))
      {
        U.A0.Add(SigCtx(Hc, Min(Ps - B, 7), NCand, Psb), int(Bt.Compress[Cand][Newly]));
        ++StA0;
      }
      Sig |= Newly;
    }
  }
  /* B: v5 split mask + d */
  int StB = 0;
  {
    u32 Split = 0;
    for (int K = 0; K < Ne; ++K)
      Split |= u32(Pl[K] >= 0) << K;
    if (Ne > 1)
    {
      U.Bm.Add(Hc * 6 + Psb, int(Split));
      ++StB;
    }
    u32 Rem = Ps > 0 ? Split : 0;
    bool Z = false;
    int Prev = 0;
    for (int K = 0; K < Ne && Rem; ++K)
    {
      if (!((Rem >> K) & 1))
        continue;
      if (!(Rem & (Rem - 1)) && !Z)
        break; // implied
      const int D = Ps - Pl[K];
      U.Bd.Add(Hc * 32 + Min(Ps, 31), Min(D, 256));
      U.Bd2.Add((Hc * 32 + Min(Ps, 31)) * 5 + Prev, Min(D, 256));
      Prev = 1 + Min(D, 3);
      Z = Z || D == 0;
      Rem &= ~(1u << K);
      ++StB;
    }
  }
  U.StepsA += StA;
  U.StepsA0 += StA0;
  U.StepsB += StB;
  ++U.NFrames;
  if (int(U.WA.size()) <= Depth)
  {
    U.WA.resize(Depth + 1);
    U.WEp.resize(Depth + 1);
    U.WSeg.resize(Depth + 1);
    U.WA0.resize(Depth + 1);
    U.WB.resize(Depth + 1);
  }
  U.WA[Depth].push_back(u8(Min(StA, 255)));
  U.WEp[Depth].push_back(u8(Ps));
  U.WA0[Depth].push_back(u8(Min(StA0, 255)));
  U.WB[Depth].push_back(u8(Min(StB, 255)));
  U.WarpSyms += StB;
  if (Leaves)
  {
    for (int K = 0; K < Ne; ++K)
      if (Pl[K] >= 0)
      {
        ++U.Signs;
        U.Ref += u64(Pl[K]);
        U.RefJ += Pl[K] == Ps && Ps >= 1;
      }
  }
  else
    for (int K = 0; K < Ne; ++K)
      if (Pl[K] >= 0)
        UniStudyNode(C, Depth + 1, Ch[K], Pl[K]);
}

static void
UniStudyUnit(tree_ctx& C, int P)
{
  uni_study& U = *UniStudy_;
  ++U.NUnits;
  if (C.T->Height == 0)
  {
    ++U.Signs;
    U.Ref += u64(P);
    return;
  }
  for (size_t D = 0; D < U.WA.size(); ++D)
    U.WSeg[D].push_back(u32(U.WA[D].size()));
  if (U.WA.size() < 12)
  { // (depths not seen yet: their segment lists start with this unit)
    const size_t D0 = U.WA.size();
    U.WA.resize(12);
    U.WA0.resize(12);
    U.WB.resize(12);
    U.WEp.resize(12);
    U.WSeg.resize(12);
    for (size_t D = D0; D < 12; ++D)
      U.WSeg[D].push_back(0);
  }
  UniStudyNode(C, 0, 0, P);
  if (U.WarpSyms >= 3600)
    U.Flush();
}
