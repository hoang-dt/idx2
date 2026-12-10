/* (included at the end of idx2V7Lift.cpp inside namespace idx2v7, only when compiled as idx2V7LiftSeg.cpp: a
translation unit of its own, so that idx2V7Lift.cpp's code and gcc's inlining decisions there stay as they are) */

/* the lifting kernels of idx2V7Lift.cpp's own translation unit (not instantiated again here) */
extern template void Lift97XY<float>(bool, float*, int, int, int64_t, int64_t, int, int, const void*, bool, double,
                                     double, const low_pass<float>*, bool);
extern template void Lift97XY<double>(bool, double*, int, int, int64_t, int64_t, int, int, const void*, bool, double,
                                      double, const low_pass<double>*, bool);

namespace
{

/* Pipe's inverse (scale stage skipped: PreScaled rows) for N >= 32 in segments, Arrive a no-op: rows [0, Avail) are
ready; W the next iteration (0: not started); returns the next one (N + 1: done). Per lane the same operations in
the same order as Pipe (the staircase once rows [0, 16) are ready, the iterations up to row Avail - 1, the remaining
rows stage by stage once all are ready) */
template <typename Real, typename FF> int
PipeInvSeg(Real* P, int N, int64_t St, int Na, FF&& Final, int W, int Avail)
{
  const stage* S = InvSt;
  auto Row = [&](int R) { return P + int64_t(R) * St; };
  thread_local std::vector<Real> Buf;
  if (Buf.size() < size_t(2) * size_t(Na))
    Buf.resize(size_t(2) * size_t(Na));
  Real* LE = Buf.data();
  Real* RE = LE + Na;
  auto Do = [&](int Sg, int R) {
    if (S[Sg].Par < 0 || (R & 1) != S[Sg].Par)
      return;
    const Real* L = R > 0 ? Row(R - 1) : LE;
    const Real* Rt = R + 1 < N ? Row(R + 1) : RE;
    if (R == 0)
      ExtV(LE, Row(1), Row(3), Row(5), Na, N);
    if (R + 1 == N)
      ExtV(RE, Row(N - 2), Row(N - 4), Row(N - 6), Na, N);
    StepRowV(Row(R), L, Rt, Na, Real(S[Sg].C));
  };
  constexpr int WP = 16;
  const int WE = N - 9;
  if (W == 0)
  {
    if (Avail < WP)
      return 0;
    for (int Sg = 0; Sg < NS; ++Sg)
      for (int R = 0; R < WP - 1 - Sg; ++R)
        Do(Sg, R);
    for (int F = 0; F < WP - NS - 1; ++F)
      Final(F);
    W = WP;
  }
  for (; W <= WE && W < Avail; ++W)
  {
    if (!(W & 1))
      Step4V(Row(W - 1), Row(W - 2), Row(W - 3), Row(W - 4), Row(W - 5), Row(W - 6), Na, Real(S[1].C), Real(S[2].C),
             Real(S[3].C), Real(S[4].C));
    Final(W - NS - 1);
  }
  if (W == WE + 1 && Avail >= N)
  {
    for (int Sg = 0; Sg < NS; ++Sg)
      for (int R = WE - Sg; R < N; ++R)
        Do(Sg, R);
    for (int F = WE - NS; F < N; ++F)
      Final(F);
    W = N + 1;
  }
  return W;
}

/* Lift97Z's inverse (PreScaled) of the lanes [L0, L1) in segments (PipeInvSeg per 512 lanes, as Lift97Z) */
template <typename Real> int
Lift97ZPart(Real* A, int NZ, int64_t PlaneStride, int64_t L0, int64_t L1, double AddC, double* OutD, double OutC,
            bool OutStream, int W, int Avail)
{
  constexpr int Chunk = 512;
  int Wn = W;
  for (int64_t C0 = L0; C0 < L1; C0 += Chunk)
  {
    const int Na = int(std::min<int64_t>(Chunk, L1 - C0));
    Real* P = A + C0;
    auto Final = [&](int R) {
      if (OutD)
        ToDoubleRow(OutD + C0 + int64_t(R) * PlaneStride, P + int64_t(R) * PlaneStride, Na, OutC, OutStream);
      else if (AddC != 0)
        AddRowD(P + int64_t(R) * PlaneStride, Na, AddC);
    };
    Wn = PipeInvSeg(P, NZ, PlaneStride, Na, Final, W, Avail);
  }
#if defined(__AVX2__)
  if (OutD && OutStream)
    _mm_sfence();
#endif
  return Wn;
}

} // namespace

template <typename Real> void
Lift97XYZInv1(Real* A, const int* LD, const low_pass<Real>* LL, double AddC, double* OutD, double OutC)
{
  constexpr int ZSlab = 2;
  const int64_t PS = int64_t(LD[0]) * LD[1];
  const int64_t Ch = 4096, NCh = (PS + Ch - 1) / Ch; // (LiftLevel's Z tasks)
  std::vector<int> Wc(static_cast<size_t>(NCh), 0);
  for (int Z0 = 0; Z0 < LD[2];)
  {
    const int Z1 = std::min(LD[2], Z0 == 0 ? std::max(16, ZSlab) : Z0 + ZSlab);
    for (int Z = Z0; Z < Z1; ++Z)
      Lift97XY<Real>(false, A, LD[0], LD[1], LD[0], PS, Z, Z + 1, nullptr, false, 0, 0, LL, true);
    for (int64_t C = 0; C < NCh; ++C)
      Wc[size_t(C)] =
        Lift97ZPart<Real>(A, LD[2], PS, C * Ch, std::min(PS, (C + 1) * Ch), AddC, OutD, OutC, false, Wc[size_t(C)], Z1);
    Z0 = Z1;
  }
}

template void Lift97XYZInv1<float>(float*, const int*, const low_pass<float>*, double, double*, double);
template void Lift97XYZInv1<double>(double*, const int*, const low_pass<double>*, double, double*, double);
