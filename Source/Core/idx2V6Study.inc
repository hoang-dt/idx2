/* (study, -DIDX2V6_STUDY, env IDX2V6_STUDY=<out file>, 1 thread) costs of significance symbol schemes on the v6 units:
A = stream v6 (per-plane joint masks + joint first refinement), B* = v5-like (split mask + d = Ps - Pc per significant
child) with richer d contexts and the leaves' first refinement bits joint with d, H1 = the joint mask of the children
at Ps, the split mask of the rest, then d per remaining significant child. Static per-file models (12-bit normalized
frequencies: the cost is sum n_s (12 - log2 F_s)) and the stored-table bits (v6's serialization). Raw bits: the first
refinement bits a scheme leaves in the tails (the other tail bits are the same for every scheme). */

namespace v6study
{

struct tab
{
  std::unordered_map<uint32_t, std::vector<uint64_t>> M;
  uint64_t Syms = 0;
  void Add(uint32_t Ctx, uint32_t Sym, uint32_t NSym)
  {
    std::vector<uint64_t>& V = M[Ctx];
    if (V.empty())
      V.assign(NSym, 0);
    if (Sym >= V.size() || NSym != V.size())
    {
      fprintf(stderr, "study: ctx %x sym %u nsym %u size %zu\n", Ctx, Sym, NSym, V.size());
      abort();
    }
    ++V[Sym];
    ++Syms;
  }
  static int Gl(uint32_t V) { return 2 * (31 - Clz32(V)) + 1; }
  mutable int64_t Keys = 0;
  void Cost(double* Ent, double* Tab) const
  {
    *Ent = 0;
    *Tab = 0;
    Keys = 0;
    for (const auto& Kv : M)
    {
      const std::vector<uint64_t>& A = Kv.second;
      uint64_t Tot = 0;
      int Big = 0;
      for (size_t S = 0; S < A.size(); ++S)
      {
        Tot += A[S];
        if (A[S] > A[size_t(Big)])
          Big = int(S);
      }
      if (!Tot)
        continue;
      std::vector<int64_t> F(A.size(), 0);
      int64_t Sum = 0;
      for (size_t S = 0; S < A.size(); ++S)
        if (A[S])
        {
          F[S] = std::max<int64_t>(1, int64_t((A[S] * 4096u + Tot / 2) / Tot));
          Sum += F[S];
        }
      while (Sum > 4096)
      {
        int B = -1;
        for (size_t S = 0; S < A.size(); ++S)
          if (F[S] > 1 && (B < 0 || F[S] > F[size_t(B)]))
            B = int(S);
        const int64_t Take = std::min<int64_t>(Sum - 4096, F[size_t(B)] - 1);
        F[size_t(B)] -= Take;
        Sum -= Take;
      }
      F[size_t(Big)] += 4096 - Sum;
      int Nz = 0, Prev = -1;
      double Tb = 2;
      for (size_t S = 0; S < A.size(); ++S)
        if (A[S])
        {
          *Ent += double(A[S]) * (12.0 - std::log2(double(F[S])));
          ++Nz;
          Tb += Gl(uint32_t(int(S) - Prev)) + Gl(uint32_t(F[S]));
          Prev = int(S);
        }
      *Tab += Tb + Gl(uint32_t(Nz));
      Keys += Nz;
    }
  }
};

constexpr int NSch = 7;
const char* const Names[NSch] = { "A", "B9", "H1d", "H1j", "H1k", "H1l", "H1m" };
/* B / C variants: the class cap; Zp: d context from earlier d's (0 none, 1 Z = a d = 0 earlier, 2 Z x the previous d
(none, 0, 1, 2, >= 3), 3 six combinations (Z0 none, Z0 1, Z0 >= 2, Z1 0, Z1 1, Z1 >= 2)); Ns: the number of
significant children in the d context (0, 2: <= 4 / > 4, 4 buckets); MCtx: split mask context (0 (class, bucket of
Ps), 1 + existing children, 2 + partial node flag); PsM: Ps in the d context (0 exact, 1 exact to 15 then 4-wide
classes, 2 bucket); JRef: the leaves' first refinement bits joint with d; Sign: the leaves' signs joint (context: the
previous leaf's sign) */
struct bvar
{
  int ClsCap, Zp, Ns, MCtx, PsM;
  bool JRef, Sign, NsLeaf;
};
const bvar BV[NSch] = { {}, { 3, 2, 4, 1, 0, true, false, true }, {}, {}, {}, {}, {} };
/* H variants (the joint mask of the children at Ps, the split mask of the others, d - 1 per remaining significant
child, the refinement mask of the leaves at Ps): Ps in the d context (exact / classes), the number of children at Ps
in the d context (1, 2-3, >= 4), the remaining leaves' signs joint with d (context: the previous one's sign) */
struct hvar
{
  int PsM;
  bool N0Ctx, Sign;
  bool SFJ;     // leaves: the significant others and the refinement bits of M0 in one symbol (context bucket of Ps, |R|)
  bool PrevInt; // the previous d in the d context of internal nodes
  bool N0b2;    // |M0| in 2 buckets (1, >= 2) instead of 3
};
const hvar HV[NSch] = { {}, {},
                        { 1, true, false, false, true, false },
                        { 1, true, false, true, true, false },
                        { 1, true, false, true, false, false },
                        { 1, true, false, true, true, true },
                        { 1, true, false, true, false, true } };

struct state
{
  tab T[NSch];
  uint64_t RefRaw[NSch] = {}, SignCoded[NSch] = {};
  uint64_t Common = 0, Frames = 0, LeafFrames = 0;
  std::mutex Mx;
};

inline state&
St()
{
  static state* S = new state;
  return *S;
}

inline int
PrevB(int Pd)
{
  return Pd < 0 ? 0 : 1 + std::min(Pd, 3); // none, 0, 1, 2, >= 3
}

inline int
ZpCtx(int Mode, bool Z, int Pd, int* N)
{
  switch (Mode)
  {
    case 1: *N = 2; return Z;
    case 2: *N = 10; return int(Z) * 5 + PrevB(Pd);
    case 3: *N = 6; return Z ? 3 + std::min(Pd, 2) : (Pd < 0 ? 0 : Pd == 1 ? 1 : 2);
    default: *N = 1; return 0;
  }
}

inline int
PsCtx(int Mode, int Ps)
{
  return Mode == 0 ? Ps : Mode == 1 ? (Ps <= 15 ? Ps : 16 + (Ps - 16) / 4) : PlaneBucket(Ps);
}

/* one unit (node planes Vu, leaf magnitudes Mg, top plane Root) */
inline void
Unit(const layout& Ly, const unit_geo& G, const tree_desc& T, const int8_t* Vu, const uint32_t* Mg,
     const uint8_t* Neg, int Root, bool JR)
{
  state& S = St();
  std::lock_guard<std::mutex> Lk(S.Mx);
  const int H = T.Height;
  /* the common tail bits: per significant leaf the sign and the bits below the first refinement bit */
  {
    const int8_t* Lp = Vu + T.NodeBase[H];
    for (int I = 0; I < T.NLeaves; ++I)
      if (Lp[I] >= 0)
        S.Common += uint64_t(1 + std::max(Lp[I] - 1, 0));
  }
  for (int D = 0; D < H; ++D)
  {
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int Hf = H - D - 1, Hc = std::min(Hf, 3), Cls = std::min(Hf, 7);
    const bool Leafy = Hf == 0;
    for (int J = 0; J < Nd; ++J)
    {
      const int Ps = D == 0 ? Root : int(Vu[T.NodeBase[D] + J]);
      if (Ps < 0)
        continue;
      ++S.Frames;
      S.LeafFrames += Leafy;
      const int8_t* Pk = Vu + T.NodeBase[D + 1] + J * Nc;
      uint32_t Ex = 0, Sig = 0, Ref = 0, Ins = 0;
      int Pc[8];
      int MinP = 99;
      for (int C = 0; C < Nc; ++C)
      {
        Pc[C] = Pk[C];
        if (!ChildExists(Ly, G, T, D, J, C))
          continue;
        Ex |= 1u << C;
        if (Pc[C] >= 0)
        {
          Sig |= 1u << C;
          MinP = std::min(MinP, Pc[C]);
          if (Leafy && Pc[C] >= 1)
            Ref |= ((Mg[J * Nc + C] >> (Pc[C] - 1)) & 1u) << C;
        }
        else
          Ins |= 1u << C;
      }
      const int NEx = Popc32(Ex), Psb = PlaneBucket(Ps);
      /* refinement bits of the leaves (bit Pc - 1 of the leaves with Pc >= 1) */
      uint32_t HasRef = 0;
      if (Leafy)
        for (int C = 0; C < Nc; ++C)
          if (((Sig >> C) & 1u) && Pc[C] >= 1)
            HasRef |= 1u << C;
      /* ---- A: stream v6 ---- */
      {
        const int Last = FrameLastStep(Ps, Hc, Ex, JR, MinP, Ins != 0);
        uint32_t RefP = 0; // bit Ps - 1 of each leaf (the joint symbol's refinement bits)
        if (Leafy && Ps >= 1)
          for (int C = 0; C < Nc; ++C)
            if (((Sig >> C) & 1u) && Pc[C] == Ps)
              RefP |= ((Mg[J * Nc + C] >> (Ps - 1)) & 1u) << C;
        for (int Sx = 0; Sx <= Last; ++Sx)
        {
          const int B = Ps - Sx;
          uint32_t SigA = 0, New = 0;
          for (int C = 0; C < Nc; ++C)
            if ((Ex >> C) & 1u)
            {
              SigA |= uint32_t(Pc[C] > B) << C;
              New |= uint32_t(Pc[C] == B) << C;
            }
          int Ctx;
          uint32_t Sym;
          if (FrameStep(Ps, Hc, Ex, JR, SigA, New, RefP, Sx, &Ctx, &Sym))
            S.T[0].Add(uint32_t(Ctx), Sym, 256);
        }
        uint32_t Raw = HasRef;
        if (JR && Leafy && Ps >= 1)
          for (int C = 0; C < Nc; ++C)
            if (Pc[C] == Ps)
              Raw &= ~(1u << C);
        S.RefRaw[0] += Popc32(Raw);
      }
      /* ---- B*: split mask + d per significant child ---- */
      for (int Sc = 1; Sc <= 1; ++Sc)
      {
        const bvar& V = BV[Sc];
        const int Cl = std::min(Hf, V.ClsCap);
        const bool NeedM = NEx > 1;
        tab& Tb = S.T[Sc];
        if (NeedM)
        {
          const uint32_t Mx = V.MCtx == 0 ? 0u : V.MCtx == 1 ? uint32_t(NEx) : uint32_t(Ex != (1u << Nc) - 1u);
          Tb.Add(uint32_t((Cl * 6 + Psb) * 9 + Mx) | (1u << 20), Sig, 256);
        }
        const uint32_t Msk = NeedM ? Sig : Ex;
        int Nsb = V.Ns == 4 ? std::min((Popc32(Msk) - 1) / 2, 3) : V.Ns == 2 ? int(Popc32(Msk) > 4) : 0;
        if (Leafy && !V.NsLeaf)
          Nsb = 0;
        uint32_t Coded = 0; // leaves whose refinement bit is coded
        int PSg = 0;        // the previous leaf's sign + 1
        if (Ps > 0 && Msk)
        {
          bool Z = false;
          int Pd = -1;
          for (uint32_t R = Msk; R; R &= R - 1)
          {
            const int C = Ctz32(R);
            const bool SgOn = V.Sign && Leafy;
            const uint32_t Sg = SgOn ? Neg[J * Nc + C] : 0u;
            if (!(R & (R - 1)) && !Z)
            { // implied (d = 0)
              if (V.JRef && Leafy && Ps >= 1)
              {
                Tb.Add(uint32_t((Psb * 3 + PSg) | (3u << 20)), ((Ref >> C) & 1u) * (SgOn ? 2 : 1) + Sg, SgOn ? 4 : 2);
                Coded |= 1u << C;
                S.SignCoded[Sc] += SgOn;
              }
              break;
            }
            const int Dv = Ps - Pc[C];
            if (Dv < 0 || Dv > 31)
            {
              fprintf(stderr, "study: D %d H %d J %d Nd %d Nc %d Ps %d Pc %d %d %d %d %d %d %d %d Root %d Ex %x Sig %x\n", D, H,
                      J, Nd, Nc, Ps, Pc[0], Pc[1], Pc[2], Pc[3], Pc[4], Pc[5], Pc[6], Pc[7], Root, Ex, Sig);
              abort();
            }
            int Nzp;
            const int Zc = ZpCtx(V.Zp, Z, Pd, &Nzp);
            uint32_t Cx = uint32_t(Cl * 32 + PsCtx(V.PsM, Ps));
            Cx = Cx * uint32_t(Nzp) + uint32_t(Zc);
            Cx = Cx * 4 + uint32_t(Nsb);
            if (V.Sign)
              Cx = Cx * 3 + uint32_t(PSg);
            uint32_t Sy = uint32_t(Dv), Ns = 32;
            if (V.JRef && Leafy)
            {
              Sy = uint32_t(Dv) * 2 + (Pc[C] >= 1 ? (Ref >> C) & 1u : 0u);
              Ns = 64;
              if (Pc[C] >= 1)
                Coded |= 1u << C;
            }
            if (SgOn)
            {
              Sy = Sy * 2 + Sg;
              Ns *= 2;
              S.SignCoded[Sc] += 1;
              PSg = 1 + int(Sg);
            }
            Tb.Add(Cx | (2u << 20), Sy, Ns);
            Z = Z || Dv == 0;
            Pd = Dv;
          }
        }
        S.RefRaw[Sc] += Popc32(HasRef & ~Coded);
      }
      /* ---- H1 (H1r: the leaves' refinement bits at Ps in a mask symbol) ---- */
      for (int Sc = 2; Sc <= 6; ++Sc)
      {
        const hvar& V = HV[Sc];
        tab& Tb = S.T[Sc];
        uint32_t M0 = 0;
        for (int C = 0; C < Nc; ++C)
          if (((Ex >> C) & 1u) && Pc[C] == Ps)
            M0 |= 1u << C;
        if (NEx > 1)
          Tb.Add(uint32_t(((Hc * 6 + Psb) * 9 + NEx) | (1u << 20)), Compress8(Ex, M0), 256);
        const uint32_t R = Ex & ~M0;
        uint32_t Coded = 0;
        const bool SFJ = V.SFJ && Leafy;
        if (R && Ps > 0)
        {
          const uint32_t SigR = Sig & R;
          const int NR = Popc32(R);
          if (!SFJ)
            Tb.Add(uint32_t(((Hc * 6 + Psb) * 9 + NR) | (2u << 20)), Compress8(R, SigR), 1u << NR);
          int Pd = -1, PSg = 0;
          const int N0 = Popc32(M0), N0b = N0 <= 1 ? 0 : (N0 <= 3 || V.N0b2) ? 1 : 2;
          for (uint32_t Rr = SigR; Rr; Rr &= Rr - 1)
          {
            const int C = Ctz32(Rr);
            const int Dv = Ps - Pc[C] - 1;
            uint32_t Cx = uint32_t((Hc * 32 + PsCtx(V.PsM, Ps)) * 5 + ((Leafy || V.PrevInt) ? PrevB(Pd) : 0));
            Cx = Cx * 3 + uint32_t(V.N0Ctx ? N0b : 0);
            Cx = Cx * 3 + uint32_t(V.Sign ? PSg : 0);
            uint32_t Sy = uint32_t(Dv), Ns = 32;
            if (Leafy)
            {
              Sy = uint32_t(Dv) * 2 + (Pc[C] >= 1 ? (Ref >> C) & 1u : 0u);
              Ns = 64;
              if (Pc[C] >= 1)
                Coded |= 1u << C;
              if (V.Sign)
              {
                const uint32_t Sg = Neg[J * Nc + C];
                Sy = Sy * 2 + Sg;
                Ns = 128;
                PSg = 1 + int(Sg);
                S.SignCoded[Sc] += 1;
              }
            }
            Tb.Add(Cx | (3u << 20), Sy, Ns);
            Pd = Dv;
          }
        }
        if (Leafy && Ps >= 1)
        { // the refinement bits of the leaves at Ps
          const int N0 = Popc32(M0);
          if (SFJ)
          { // (with the significant others: S | F << |R|)
            const int NR = Popc32(R);
            Tb.Add(uint32_t((Psb * 9 + NR) | (5u << 20)), (R ? Compress8(R, Sig & R) : 0u) | (Compress8(M0, Ref) << NR),
                   256);
          }
          else
            Tb.Add(uint32_t((N0 * 6 + Psb) | (4u << 20)), Compress8(M0, Ref), 1u << N0);
          Coded |= M0;
        }
        S.RefRaw[Sc] += Popc32(HasRef & ~Coded);
      }
    }
  }
}

inline void
Report(size_t StreamBytes)
{
  const char* Fn = getenv("IDX2V6_STUDY");
  if (!Fn || !*Fn)
    return;
  state& S = St();
  FILE* Fp = fopen(Fn, "a");
  if (!Fp)
    return;
  double E0 = 0, T0 = 0;
  S.T[0].Cost(&E0, &T0);
  const double A = E0 + T0 + double(S.RefRaw[0]);
  const double A0 = E0 + double(S.RefRaw[0]);
  fprintf(Fp, "stream %zu bytes, frames %llu (leaf groups %llu), common tail bits %llu\n", StreamBytes,
          (unsigned long long)S.Frames, (unsigned long long)S.LeafFrames, (unsigned long long)S.Common);
  for (int I = 0; I < NSch; ++I)
  {
    double E, Tb;
    S.T[I].Cost(&E, &Tb);
    const double X = E + Tb + double(S.RefRaw[I]) - double(S.SignCoded[I]);
    fprintf(Fp, "%-4s syms %11llu keys %6lld ctx %6zu ent %12.0f tab %9.0f refraw %10llu tot %12.0f  vs A %+7.3f%% of stream"
                " (ent only %+7.3f%%)\n",
            Names[I], (unsigned long long)S.T[I].Syms, (long long)S.T[I].Keys, S.T[I].M.size(), E, Tb, (unsigned long long)S.RefRaw[I], X,
            100.0 * (X - A) / (8.0 * double(StreamBytes)),
            100.0 * (E + double(S.RefRaw[I]) - double(S.SignCoded[I]) - A0) / (8.0 * double(StreamBytes)));
  }
  fclose(Fp);
  for (int I = 0; I < NSch; ++I)
  {
    S.T[I].M.clear();
    S.T[I].Syms = 0;
    S.RefRaw[I] = 0;
    S.SignCoded[I] = 0;
  }
  S.Common = S.Frames = S.LeafFrames = 0;
}

} // namespace v6study
