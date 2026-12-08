/* Coding-efficiency study of symbol sets for a SIMD-friendly progressive-off stream. Reads the quantized values the v6
encoder dumps (IDX2V6_DUMPQ=<file>: per non-empty unit a 16 x int32 header (U, level, subband, D[3], valid SbV[3],
E bits, cut, origin[3], chunk, 0) then D0 x D1 x D2 int32 values, x fastest) and prints, per scheme, the ideal size
with per-stream static 12-bit frequencies (every seen symbol >= 1), the tails (raw bits) and a model estimate.
  g++ -O2 -std=c++17 study.cpp -o study && ./study <dump> [scheme ...]
Schemes:
  V    v6's symbol set D (idx2V6.h) on an octree of each unit (longest axes split first): M, S, d (calibration)
  T8   one symbol per existing child of a significant node: s = Ps - Pc (Pc = -1: insignificant; leaves 2 s + r with
       the first refinement bit r), context (Hc, Ps class, previous sibling's s bucket, last-and-none-at-Ps)
  T8n  T8 without the previous-sibling context (children decoded in parallel lanes)
  T8c  T8 with the child index instead of the previous sibling */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

struct unit
{
  int Hdr[16];
  std::vector<int32_t> Q;
};

static int
BitLen(uint32_t V)
{
  return V ? 32 - __builtin_clz(V) : 0;
}

/* per scheme: histograms by context, raw bits */
struct cost
{
  std::unordered_map<uint64_t, std::vector<uint64_t>> H;
  uint64_t Raw = 0, NSym = 0;
  void Put(uint64_t Ctx, int Sym)
  {
    auto& V = H[Ctx];
    if (int(V.size()) <= Sym)
      V.resize(Sym + 1, 0);
    ++V[Sym];
    ++NSym;
  }
  /* bits with 12-bit normalized frequencies (seen symbols >= 1, the rest given to the most frequent), model estimate */
  void Report(const char* Name, double RefBytes)
  {
    double Ideal = 0, Q12 = 0, Model = 0;
    int NCtx = 0;
    size_t Entries = 0;
    for (auto& [C, V] : H)
    {
      uint64_t N = 0;
      int NZ = 0, Last = 0;
      for (size_t S = 0; S < V.size(); ++S)
        if (V[S])
        {
          N += V[S];
          ++NZ;
          Last = int(S);
        }
      if (!N)
        continue;
      ++NCtx;
      Entries += size_t(Last + 1);
      for (uint64_t X : V)
        if (X)
          Ideal += double(X) * std::log2(double(N) / double(X));
      if (NZ == 1)
      {
        Model += 8;
        continue;
      }
      /* 12-bit frequencies */
      std::vector<int> F(V.size(), 0);
      int Tot = 0, Big = 0;
      for (size_t S = 0; S < V.size(); ++S)
        if (V[S])
        {
          F[S] = std::max(1, int(std::llround(double(V[S]) * 4096.0 / double(N))));
          Tot += F[S];
          if (V[S] > V[Big])
            Big = int(S);
        }
      F[Big] += 4096 - Tot;
      if (F[Big] < 1)
      { // (rare: many symbols at the floor) take the excess from the largest ones
        F[Big] = 1;
        int Ex = 0;
        for (int X : F)
          Ex += X;
        Ex -= 4096;
        while (Ex > 0)
        {
          int B = int(std::max_element(F.begin(), F.end()) - F.begin());
          int Take = std::min(Ex, F[B] - 1);
          F[B] -= Take;
          Ex -= Take;
        }
      }
      for (size_t S = 0; S < V.size(); ++S)
        if (V[S])
          Q12 += double(V[S]) * std::log2(4096.0 / F[S]);
      Model += 8 + NZ * 12.0; // (a presence byte, ~12 bits per nonzero frequency)
    }
    double Tot = (Q12 + Raw + Model) / 8;
    printf("  %-5s syms %9.0f B (ideal %9.0f) raw %9.0f B model %7.0f B total %10.0f B  %+6.2f%%  [%llu symbols, %d ctx, "
           "%zu entries]\n",
           Name, Q12 / 8, Ideal / 8, Raw / 8.0, Model / 8, Tot, RefBytes > 0 ? 100 * (Tot / RefBytes - 1) : 0.0,
           (unsigned long long)NSym, NCtx, Entries);
  }
};

static int
PlaneBucket(int Ps)
{
  return Ps <= 2 ? Ps : Ps <= 4 ? 3 : Ps <= 7 ? 4 : 5;
}

static int
PsClass(int Ps) // (any Ps >= 0)
{
  return Ps <= 15 ? Ps : 16 + ((Ps - 16) >> 2);
}

struct box
{
  int O[3], N[3];
};

/* children of a box: split the axes of the largest extent (> 1) in two (x fastest) */
static int
Children(const box& B, box* C)
{
  int Mx = std::max(B.N[0], std::max(B.N[1], B.N[2]));
  if (Mx <= 1)
    return 0;
  bool Sp[3];
  for (int A = 0; A < 3; ++A)
    Sp[A] = B.N[A] == Mx;
  int K = 0;
  for (int Bz = 0; Bz < (Sp[2] ? 2 : 1); ++Bz)
    for (int By = 0; By < (Sp[1] ? 2 : 1); ++By)
      for (int Bx = 0; Bx < (Sp[0] ? 2 : 1); ++Bx)
      {
        box& Cb = C[K++];
        const int Bi[3] = { Bx, By, Bz };
        for (int A = 0; A < 3; ++A)
        {
          Cb.N[A] = Sp[A] ? B.N[A] / 2 : B.N[A];
          Cb.O[A] = B.O[A] + Bi[A] * Cb.N[A];
        }
      }
  return K;
}

struct walker
{
  const int* D;
  const int* Sb; // valid extent
  const uint8_t* Nb; // bit lengths (raster)
  const int32_t* Q;
  /* max bit length in a box (raster scan; small units) */
  int Max(const box& B) const
  {
    int M = 0;
    for (int Z = B.O[2]; Z < B.O[2] + B.N[2]; ++Z)
      for (int Y = B.O[1]; Y < B.O[1] + B.N[1]; ++Y)
      {
        const uint8_t* R = Nb + (size_t(Z) * D[1] + Y) * D[0];
        for (int X = B.O[0]; X < B.O[0] + B.N[0]; ++X)
          M = std::max(M, int(R[X]));
      }
    return M;
  }
  bool Exists(const box& B) const { return B.O[0] < Sb[0] && B.O[1] < Sb[1] && B.O[2] < Sb[2]; }
  int Height(const box& B) const
  {
    int Mx = std::max(B.N[0], std::max(B.N[1], B.N[2]));
    int H = 0;
    while (Mx > 1)
    {
      Mx >>= 1;
      ++H;
    }
    return H;
  }
  uint32_t Mag(const box& B) const
  {
    const int32_t V = Q[(size_t(B.O[2]) * D[1] + B.O[1]) * D[0] + B.O[0]];
    return uint32_t(V < 0 ? -V : V);
  }
};

/* the significant nodes (frames), recursively: Fn(node box, Ps, children, NC, child planes) */
template <class Fn>
static void
Frames(const walker& W, const box& B, int Ps, Fn& F, int Ppar = -2)
{
  box C[8];
  const int NC = Children(B, C);
  if (!NC)
    return;
  int Pc[8];
  bool Ex[8];
  for (int K = 0; K < NC; ++K)
  {
    Ex[K] = W.Exists(C[K]);
    Pc[K] = Ex[K] ? W.Max(C[K]) - 1 : -1;
  }
  F(B, Ps, C, NC, Pc, Ex, Ppar);
  for (int K = 0; K < NC; ++K)
    if (Ex[K] && Pc[K] >= 0)
      Frames(W, C[K], Pc[K], F, Ps);
}

int
main(int Argc, char** Argv)
{
  if (Argc < 2)
  {
    fprintf(stderr, "usage: study <dump> [ref bytes] [schemes]\n");
    return 1;
  }
  FILE* Fp = fopen(Argv[1], "rb");
  if (!Fp)
    return 1;
  const double Ref = Argc > 2 ? atof(Argv[2]) : 0;
  std::vector<std::string> Schemes;
  for (int I = 3; I < Argc; ++I)
    Schemes.push_back(Argv[I]);
  if (Schemes.empty())
    Schemes = { "V", "T8", "T8n", "T8c" };
  std::map<std::string, cost> Cs;
  uint64_t NUnits = 0, NCoef = 0, NSig = 0;
  unit U;
  std::vector<uint8_t> Nb;
  while (fread(U.Hdr, 4, 16, Fp) == 16)
  {
    const int* D = U.Hdr + 3;
    const size_t NL = size_t(D[0]) * D[1] * D[2];
    U.Q.resize(NL);
    if (fread(U.Q.data(), 4, NL, Fp) != NL)
      break;
    const int E = U.Hdr[9];
    if (!E)
      continue;
    ++NUnits;
    NCoef += NL;
    Nb.resize(NL);
    for (size_t I = 0; I < NL; ++I)
    {
      const int32_t V = U.Q[I];
      Nb[I] = uint8_t(BitLen(uint32_t(V < 0 ? -V : V)));
      NSig += Nb[I] != 0;
    }
    walker W{ D, U.Hdr + 6, Nb.data(), U.Q.data() };
    const box Root{ { 0, 0, 0 }, { D[0], D[1], D[2] } };
    const int HRoot = W.Height(Root);
    for (const std::string& S : Schemes)
    {
      cost& C = Cs[S];
      /* tails: the sign and the bits below the first refinement bit (every scheme codes r in a symbol) */
      for (size_t I = 0; I < NL; ++I)
        if (Nb[I])
          C.Raw += std::max(1, int(Nb[I]) - 1);
      if (HRoot == 0)
      { // a single coefficient: its refinement bit raw too
        C.Raw += E >= 2 ? 1 : 0;
        continue;
      }
      if (S == "V")
      {
        auto Fn = [&](const box& B, int Ps, const box* Ch, int NC, const int* Pc, const bool* Ex, int Ppar) {
          const int Hc = std::min(W.Height(Ch[0]), 3);
          const bool Leaf = W.Height(Ch[0]) == 0;
          uint32_t ExM = 0, M0 = 0, Sig = 0;
          int NEx = 0;
          for (int K = 0; K < NC; ++K)
            if (Ex[K])
            {
              ExM |= 1u << K;
              ++NEx;
              if (Pc[K] == Ps)
                M0 |= 1u << K;
              if (Pc[K] >= 0)
                Sig |= 1u << K;
            }
          auto Compress = [](uint32_t M, uint32_t V) {
            uint32_t R = 0;
            int J = 0;
            for (int K = 0; K < 8; ++K)
              if ((M >> K) & 1)
                R |= ((V >> K) & 1) << J++;
            return R;
          };
          const int Psb = PlaneBucket(Ps);
          if (NEx >= 2) // M
            C.Put((1ull << 40) | uint64_t((Hc * 6 + Psb) * 16 + NEx), int(Compress(ExM, M0)));
          const uint32_t R = ExM & ~M0;
          const int NR = __builtin_popcount(R);
          if (Ps >= 1 && (Leaf || R))
          {
            uint32_t Sy = Compress(R, Sig);
            if (Leaf)
            { // the refinement bits of M0
              uint32_t Rf = 0;
              int J = 0;
              for (int K = 0; K < NC; ++K)
                if ((M0 >> K) & 1)
                  Rf |= ((W.Mag(Ch[K]) >> (Ps - 1)) & 1u) << J++;
              Sy |= Rf << NR;
              C.Put((2ull << 40) | uint64_t(Psb * 16 + NR), int(Sy));
            }
            else
              C.Put((3ull << 40) | uint64_t((Hc * 6 + Psb) * 16 + NR), int(Sy));
          }
          if (Ps >= 2)
          {
            int Prev = -1;
            const int N0 = __builtin_popcount(M0) <= 1 ? 0 : 1;
            for (int K = 0; K < NC; ++K)
              if (((R >> K) & 1) && Pc[K] >= 0)
              {
                const int Dv = Ps - 1 - Pc[K];
                int Sy = Dv;
                if (Leaf)
                  Sy = 2 * Dv + (Pc[K] >= 1 ? int((W.Mag(Ch[K]) >> (Pc[K] - 1)) & 1u) : 0);
                const int Pb = Prev < 0 ? 0 : Prev < 3 ? Prev + 1 : 4;
                const int Pq = std::min(Ps, 31);
                const int Cls = Pq <= 15 ? Pq - 2 : 14 + ((Pq - 16) >> 2);
                C.Put((4ull << 40) | uint64_t(((Hc * 18 + Cls) * 5 + Pb) * 2 + N0), Sy);
                Prev = Dv;
              }
          }
        };
        Frames(W, Root, E - 1, Fn);
      }
      else
      {
        /* features: p prev sibling, f forced, c count at Ps so far, d node below its parent, l level, k child index,
        n significant siblings so far */
        std::string Ft = S.substr(2);
        if (S == "T8")
          Ft = "pf";
        else if (S == "T8n")
          Ft = "";
        else if (S == "T8c")
          Ft = "k";
        const bool FP = Ft.find('p') != std::string::npos, FF = Ft.find('f') != std::string::npos,
                   FC = Ft.find('c') != std::string::npos, FD = Ft.find('d') != std::string::npos,
                   FL = Ft.find('l') != std::string::npos, FK = Ft.find('k') != std::string::npos,
                   FN = Ft.find('n') != std::string::npos;
        const int Lev = U.Hdr[1];
        auto Fn = [&](const box& B, int Ps, const box* Ch, int NC, const int* Pc, const bool* Ex, int Ppar) {
          const int Hc = std::min(W.Height(Ch[0]), 3);
          const bool Leaf = W.Height(Ch[0]) == 0;
          int Prev = -1; // bucket of the previous sibling's s: 0..3 = s (3: >= 3), 4 = insignificant
          int Cnt = 0, NSg = 0;
          int LastEx = -1;
          for (int K = 0; K < NC; ++K)
            if (Ex[K])
              LastEx = K;
          const int Dp = Ppar < -1 ? 4 : std::min(Ppar - Ps, 3); // (4: the root)
          for (int K = 0; K < NC; ++K)
          {
            if (!Ex[K])
              continue;
            const int Sv = Ps - Pc[K]; // 0..Ps + 1 (Ps + 1: insignificant)
            int Sy = Sv;
            if (Leaf)
              Sy = 2 * Sv + (Pc[K] >= 1 ? int((W.Mag(Ch[K]) >> (Pc[K] - 1)) & 1u) : 0);
            uint64_t Cx = uint64_t(Hc * 24 + PsClass(Ps));
            if (FP)
              Cx = Cx * 6 + uint64_t(Prev + 1);
            if (FF)
              Cx = Cx * 2 + uint64_t(K == LastEx && !Cnt);
            if (FC)
              Cx = Cx * 3 + uint64_t(std::min(Cnt, 2)) + (K == LastEx && !Cnt ? 3 * 0 : 0);
            if (FC && !FF)
              Cx = Cx * 2 + uint64_t(K == LastEx && !Cnt);
            if (FD)
              Cx = Cx * 5 + uint64_t(Dp);
            if (FL)
              Cx = Cx * 3 + uint64_t(std::min(Lev, 2));
            if (FK)
              Cx = Cx * 8 + uint64_t(K);
            if (FN)
              Cx = Cx * 4 + uint64_t(std::min(NSg, 3));
            C.Put((5ull << 40) | Cx, Sy);
            Cnt += Sv == 0;
            NSg += Pc[K] >= 0;
            Prev = Pc[K] < 0 ? 4 : std::min(Sv, 3);
          }
        };
        Frames(W, Root, E - 1, Fn);
      }
    }
  }
  printf("units %llu coefficients %llu significant %llu (%.1f%%)\n", (unsigned long long)NUnits,
         (unsigned long long)NCoef, (unsigned long long)NSig, 100.0 * NSig / std::max<uint64_t>(NCoef, 1));
  for (auto& [Name, C] : Cs)
    C.Report(Name.c_str(), Ref);
  return 0;
}
