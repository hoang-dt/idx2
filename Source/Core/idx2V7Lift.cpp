#include "idx2V7Lift.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace idx2v7
{

namespace
{

constexpr double Alpha97 = -1.586134342059924;
constexpr double Beta97 = -0.052980118572961;
constexpr double Gamma97 = 0.882911075530934;
constexpr double Delta97 = 0.443506852043971;
constexpr double K97 = 1.230174104914001;

/* the lifting stages of a line (LiftLines' order) */
struct stage
{
  int Par;       // targets: 0 the even rows, 1 the odd rows, -1 every row (the scale)
  double C;      // a step: X += C (left + right)
  double SE, SO; // the scale of the even / odd rows
};
constexpr int NS = 5;
const stage FwdSt[NS] = { { 1, Alpha97, 0, 0 }, { 0, Beta97, 0, 0 }, { 1, Gamma97, 0, 0 }, { 0, Delta97, 0, 0 },
                          { -1, 0, 1.0 / K97, K97 } };
const stage InvSt[NS] = { { -1, 0, K97, 1.0 / K97 }, { 0, -Delta97, 0, 0 }, { 1, -Gamma97, 0, 0 }, { 0, -Beta97, 0, 0 },
                          { 1, -Alpha97, 0, 0 } };

/* C + A B, rounded twice (the arithmetic of idx2BrickCoder's lifting, built without FMA) */
inline float
FmaS(float A, float B, float C)
{
  return C + A * B;
}
inline double
FmaS(double A, double B, double C)
{
  return C + A * B;
}

#if defined(__AVX2__)
template <typename Real> struct vt;
template <> struct vt<float>
{
  using V = __m256;
  static constexpr int W = 8;
  static V Ld(const float* P) { return _mm256_loadu_ps(P); }
  static void St(float* P, V X) { _mm256_storeu_ps(P, X); }
  static V Set(float X) { return _mm256_set1_ps(X); }
  static V Add(V A, V B) { return _mm256_add_ps(A, B); }
  static V Sub(V A, V B) { return _mm256_sub_ps(A, B); }
  static V Mul(V A, V B) { return _mm256_mul_ps(A, B); }
  static V Fma(V A, V B, V C) { return _mm256_add_ps(C, _mm256_mul_ps(A, B)); }
};
template <> struct vt<double>
{
  using V = __m256d;
  static constexpr int W = 4;
  static V Ld(const double* P) { return _mm256_loadu_pd(P); }
  static void St(double* P, V X) { _mm256_storeu_pd(P, X); }
  static V Set(double X) { return _mm256_set1_pd(X); }
  static V Add(V A, V B) { return _mm256_add_pd(A, B); }
  static V Sub(V A, V B) { return _mm256_sub_pd(A, B); }
  static V Mul(V A, V B) { return _mm256_mul_pd(A, B); }
  static V Fma(V A, V B, V C) { return _mm256_add_pd(C, _mm256_mul_pd(A, B)); }
};
#endif

/* (IDX2V7_FMA=1: the vector steps by fused multiply-adds: other rounding, same PSNR; needs -mfma for this file) */
#if defined(__FMA__)
static const bool UseFma = getenv("IDX2V7_FMA") && atoi(getenv("IDX2V7_FMA")) != 0;
#else
static const bool UseFma = false;
#endif

/* X[a] += C (L[a] + R[a]), a < Na */
template <typename Real> inline void
StepRowV(Real* X, const Real* L, const Real* R, int Na, Real C)
{
  int A = 0;
#if defined(__FMA__)
  if (UseFma && sizeof(Real) == 4)
  {
    float* Xf = (float*)X;
    const float *Lf = (const float*)L, *Rf = (const float*)R;
    const __m256 Cv = _mm256_set1_ps(float(C));
    for (; A + 16 <= Na; A += 16)
    {
      const __m256 X0 = _mm256_fmadd_ps(Cv, _mm256_add_ps(_mm256_loadu_ps(Lf + A), _mm256_loadu_ps(Rf + A)), _mm256_loadu_ps(Xf + A));
      const __m256 X1 =
        _mm256_fmadd_ps(Cv, _mm256_add_ps(_mm256_loadu_ps(Lf + A + 8), _mm256_loadu_ps(Rf + A + 8)), _mm256_loadu_ps(Xf + A + 8));
      _mm256_storeu_ps(Xf + A, X0);
      _mm256_storeu_ps(Xf + A + 8, X1);
    }
    for (; A + 8 <= Na; A += 8)
      _mm256_storeu_ps(Xf + A, _mm256_fmadd_ps(Cv, _mm256_add_ps(_mm256_loadu_ps(Lf + A), _mm256_loadu_ps(Rf + A)), _mm256_loadu_ps(Xf + A)));
    for (; A < Na; ++A)
      X[A] = FmaS(C, L[A] + R[A], X[A]);
    return;
  }
#endif
#if defined(__AVX2__)
  using T = vt<Real>;
  const typename T::V Cv = T::Set(C);
  for (; A + 2 * T::W <= Na; A += 2 * T::W)
  {
    const typename T::V X0 = T::Fma(Cv, T::Add(T::Ld(L + A), T::Ld(R + A)), T::Ld(X + A));
    const typename T::V X1 = T::Fma(Cv, T::Add(T::Ld(L + A + T::W), T::Ld(R + A + T::W)), T::Ld(X + A + T::W));
    T::St(X + A, X0);
    T::St(X + A + T::W, X1);
  }
  for (; A + T::W <= Na; A += T::W)
    T::St(X + A, T::Fma(Cv, T::Add(T::Ld(L + A), T::Ld(R + A)), T::Ld(X + A)));
#endif
  for (; A < Na; ++A)
    X[A] = FmaS(C, L[A] + R[A], X[A]);
}

template <typename Real> inline void
ScaleRowV(Real* X, int Na, Real S)
{
  int A = 0;
#if defined(__AVX2__)
  using T = vt<Real>;
  const typename T::V Sv = T::Set(S);
  for (; A + T::W <= Na; A += T::W)
    T::St(X + A, T::Mul(T::Ld(X + A), Sv));
#endif
  for (; A < Na; ++A)
    X[A] *= S;
}

/* Dst[a] = Src[a] S */
template <typename Real> inline void
ScaleToV(Real* Dst, const Real* Src, int Na, Real S)
{
  int A = 0;
#if defined(__AVX2__)
  using T = vt<Real>;
  const typename T::V Sv = T::Set(S);
  for (; A + 2 * T::W <= Na; A += 2 * T::W)
  {
    const typename T::V X0 = T::Mul(T::Ld(Src + A), Sv), X1 = T::Mul(T::Ld(Src + A + T::W), Sv);
    T::St(Dst + A, X0);
    T::St(Dst + A + T::W, X1);
  }
  for (; A + T::W <= Na; A += T::W)
    T::St(Dst + A, T::Mul(T::Ld(Src + A), Sv));
#endif
  for (; A < Na; ++A)
    Dst[A] = Src[A] * S;
}

/* Dst[a] = Src[a] + C */
template <typename Real> inline void
AddToV(Real* Dst, const Real* Src, int Na, Real C)
{
  int A = 0;
#if defined(__AVX2__)
  using T = vt<Real>;
  const typename T::V Cv = T::Set(C);
  for (; A + 2 * T::W <= Na; A += 2 * T::W)
  {
    const typename T::V X0 = T::Add(T::Ld(Src + A), Cv), X1 = T::Add(T::Ld(Src + A + T::W), Cv);
    T::St(Dst + A, X0);
    T::St(Dst + A + T::W, X1);
  }
  for (; A + T::W <= Na; A += T::W)
    T::St(Dst + A, T::Add(T::Ld(Src + A), Cv));
#endif
  for (; A < Na; ++A)
    Dst[A] = Src[A] + C;
}

/* the extrapolated neighbor from the three nearest samples of the other parity (P1 nearest; ExtLeft / ExtRight) */
template <typename Real> inline void
ExtV(Real* Out, const Real* P1, const Real* P3, const Real* P5, int Na, int N)
{
  int A = 0;
  if (N >= 6)
  {
#if defined(__AVX2__)
    using T = vt<Real>;
    const typename T::V K3 = T::Set(Real(3));
    for (; A + T::W <= Na; A += T::W)
      T::St(Out + A, T::Add(T::Sub(T::Mul(K3, T::Ld(P1 + A)), T::Mul(K3, T::Ld(P3 + A))), T::Ld(P5 + A)));
#endif
    for (; A < Na; ++A)
      Out[A] = 3 * P1[A] - 3 * P3[A] + P5[A];
  }
  else if (N >= 4)
    for (; A < Na; ++A)
      Out[A] = 2 * P1[A] - P3[A];
  else
    memcpy(Out, P1, size_t(Na) * sizeof(Real));
}

/* Lifting of N rows (St elements apart) of Na contiguous lanes, in place. Arrive(r) runs before row r is first read
(forward: the X lifting of the row), Final(r) once row r is no longer read (inverse: the X lifting). N >= 32: the lag-1
pipeline (iteration W: row W arrives, stage s lifts row W - 1 - s, row W - 6 leaves); the extrapolated neighbors of
rows 0 and N - 1 come from copies of the first and last 16 rows lifted stage by stage beforehand. */
template <typename Real, typename FA, typename FF> void
Pipe(bool Forward, Real* P, int N, int64_t St, int Na, FA&& Arrive, FF&& Final, int MinPipe = 32, bool SkipScale = false)
{
  const stage* S = Forward ? FwdSt : InvSt;
  auto Row = [&](int R) { return P + int64_t(R) * St; };
  if (N < 2)
  {
    for (int R = 0; R < N; ++R)
      Arrive(R);
    for (int R = 0; R < N; ++R)
      Final(R);
    return;
  }
  thread_local std::vector<Real> Buf;
  if (N < MinPipe)
  { /* stage by stage (short lines, or rows in a small buffer: no boundary pre-pass) */
    for (int R = 0; R < N; ++R)
      Arrive(R);
    if (Buf.size() < size_t(2) * size_t(Na))
      Buf.resize(size_t(2) * size_t(Na));
    Real* LE = Buf.data();
    Real* RE = LE + Na;
    for (int Sg = 0; Sg < NS; ++Sg)
    {
      if (S[Sg].Par < 0)
      {
        if (!SkipScale)
          for (int R = 0; R < N; ++R)
            ScaleRowV(Row(R), Na, Real((R & 1) ? S[Sg].SO : S[Sg].SE));
        continue;
      }
      if (S[Sg].Par == 0)
        ExtV(LE, Row(1), N >= 4 ? Row(3) : Row(1), N >= 6 ? Row(5) : Row(1), Na, N);
      if (((N - 1) & 1) == S[Sg].Par)
        ExtV(RE, Row(N - 2), N >= 4 ? Row(N - 4) : Row(N - 2), N >= 6 ? Row(N - 6) : Row(N - 2), Na, N);
      for (int R = S[Sg].Par; R < N; R += 2)
        StepRowV(Row(R), R > 0 ? Row(R - 1) : LE, R + 1 < N ? Row(R + 1) : RE, Na, Real(S[Sg].C));
    }
    for (int R = 0; R < N; ++R)
      Final(R);
    return;
  }
  static const bool Windows = getenv("IDX2V7_PIPE2") && atoi(getenv("IDX2V7_PIPE2")) == 0;
  if (!Windows && N >= 24)
  { /* no end windows: rows [0, 16) by a staircase in place (stage s on rows [0, 15 - s), as the pipeline would have
    them after iteration 15, the left extrapolations from the rows then in place), the lag-1 pipeline while its first
    stage is 10 rows from the end, then the remaining rows stage by stage (the right extrapolation of stage s from
    rows N - 2, N - 4, N - 6 once stage s - 1 is done with them, before stage s + 1 reaches them) */
    if (Buf.size() < size_t(2) * size_t(Na))
      Buf.resize(size_t(2) * size_t(Na));
    Real* LE = Buf.data();
    Real* RE = LE + Na;
    auto Do = [&](int Sg, int R) {
      if (S[Sg].Par < 0)
      {
        if (!SkipScale)
          ScaleRowV(Row(R), Na, Real((R & 1) ? S[Sg].SO : S[Sg].SE));
        return;
      }
      if ((R & 1) != S[Sg].Par)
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
    for (int R = 0; R < WP; ++R)
      Arrive(R);
    for (int Sg = 0; Sg < NS; ++Sg)
      for (int R = 0; R < WP - 1 - Sg; ++R)
        Do(Sg, R);
    for (int F = 0; F < WP - NS - 1; ++F)
      Final(F);
    const int WE = N - 9; // (the last iteration of the pipeline: stage 0 at row N - 10)
    for (int W = WP; W <= WE; ++W)
    {
      Arrive(W);
      for (int Sg = 0; Sg < NS; ++Sg)
        Do(Sg, W - 1 - Sg);
      Final(W - NS - 1);
    }
    for (int R = WE + 1; R < N; ++R)
      Arrive(R);
    for (int Sg = 0; Sg < NS; ++Sg)
      for (int R = WE - Sg; R < N; ++R)
        Do(Sg, R);
    for (int F = WE - NS; F < N; ++F)
      Final(F);
    return;
  }
  constexpr int WA = 16, WB = 16;
  for (int R = 0; R < WA; ++R)
    Arrive(R);
  for (int R = N - WB; R < N; ++R)
    Arrive(R);
  const size_t Need = size_t(WA + WB + 2 * NS) * size_t(Na);
  if (Buf.size() < Need)
    Buf.resize(Need);
  Real* Wl = Buf.data();
  Real* Wr = Wl + size_t(WA) * Na;
  Real* LE = Wr + size_t(WB) * Na;
  Real* RE = LE + size_t(NS) * Na;
  for (int R = 0; R < WA; ++R)
    memcpy(Wl + size_t(R) * Na, Row(R), size_t(Na) * sizeof(Real));
  for (int R = 0; R < WB; ++R)
    memcpy(Wr + size_t(R) * Na, Row(N - WB + R), size_t(Na) * sizeof(Real));
  const int ParLast = (N - 1) & 1;
  for (int Sg = 0; Sg < NS; ++Sg)
  { /* the end windows stage by stage; a window's inner edge row gets a stand-in neighbor (wrong values, which
    never reach the rows the extrapolations read) */
    if (S[Sg].Par < 0)
    {
      if (SkipScale)
        continue;
      for (int R = 0; R < WA; ++R)
        ScaleRowV(Wl + size_t(R) * Na, Na, Real((R & 1) ? S[Sg].SO : S[Sg].SE));
      for (int R = 0; R < WB; ++R)
        ScaleRowV(Wr + size_t(R) * Na, Na, Real(((N - WB + R) & 1) ? S[Sg].SO : S[Sg].SE));
      continue;
    }
    Real* Ls = LE + size_t(Sg) * Na;
    Real* Rs = RE + size_t(Sg) * Na;
    if (S[Sg].Par == 0)
      ExtV(Ls, Wl + size_t(1) * Na, Wl + size_t(3) * Na, Wl + size_t(5) * Na, Na, N);
    if (ParLast == S[Sg].Par)
      ExtV(Rs, Wr + size_t(WB - 2) * Na, Wr + size_t(WB - 4) * Na, Wr + size_t(WB - 6) * Na, Na, N);
    const Real C = Real(S[Sg].C);
    for (int R = S[Sg].Par; R < WA; R += 2)
      StepRowV(Wl + size_t(R) * Na, R > 0 ? Wl + size_t(R - 1) * Na : Ls,
               R + 1 < WA ? Wl + size_t(R + 1) * Na : Wl + size_t(R - 1) * Na, Na, C);
    for (int R = 0; R < WB; ++R)
    {
      const int Rg = N - WB + R;
      if ((Rg & 1) != S[Sg].Par)
        continue;
      StepRowV(Wr + size_t(R) * Na, R > 0 ? Wr + size_t(R - 1) * Na : Wr + size_t(R + 1) * Na,
               Rg + 1 < N ? Wr + size_t(R + 1) * Na : Rs, Na, C);
    }
  }
  for (int W = 0; W <= N + NS; ++W)
  {
    if (W >= WA && W < N - WB)
      Arrive(W);
    for (int Sg = 0; Sg < NS; ++Sg)
    {
      const int R = W - 1 - Sg;
      if (R < 0 || R >= N)
        continue;
      if (S[Sg].Par < 0)
      {
        if (!SkipScale)
          ScaleRowV(Row(R), Na, Real((R & 1) ? S[Sg].SO : S[Sg].SE));
      }
      else if ((R & 1) == S[Sg].Par)
        StepRowV(Row(R), R > 0 ? Row(R - 1) : LE + size_t(Sg) * Na, R + 1 < N ? Row(R + 1) : RE + size_t(Sg) * Na, Na,
                 Real(S[Sg].C));
    }
    const int F = W - NS - 1;
    if (F >= 0 && F < N)
      Final(F);
  }
}

/* ---------------- rows along X (contiguous): even / odd halves (LiftRowEO) ---------------- */

template <typename Real> inline Real
ExtLeftH(const Real* H, int N)
{
  if (N >= 6)
    return 3 * H[0] - 3 * H[1] + H[2];
  if (N >= 4)
    return 2 * H[0] - H[1];
  return H[0];
}

template <typename Real> inline Real
ExtRightH(const Real* H, int N) // (H points to the last sample of the half)
{
  if (N >= 6)
    return 3 * H[0] - 3 * H[-1] + H[-2];
  if (N >= 4)
    return 2 * H[0] - H[-1];
  return H[0];
}

template <typename Real> inline void
StepEOV(Real* E, Real* O, int N, int Parity, double CoefD)
{
  const Real Coef = Real(CoefD);
  const int NE = (N + 1) / 2, NO = N / 2;
  if (Parity)
  { // odd target 2k+1: neighbors E[k], E[k+1]
    const int NI = std::min(NO, NE - 1);
    StepRowV(O, E, E + 1, NI, Coef);
    if (NO == NE)
      O[NO - 1] = FmaS(Coef, E[NO - 1] + ExtRightH(E + NE - 1, N), O[NO - 1]);
  }
  else
  { // even target 2k: neighbors O[k-1], O[k]
    E[0] = FmaS(Coef, ExtLeftH(O, N) + O[0], E[0]);
    if (NO > 1)
      StepRowV(E + 1, O, O + 1, NO - 1, Coef);
    if (NE > NO && NE > 1)
      E[NE - 1] = FmaS(Coef, O[NE - 2] + ExtRightH(O + NO - 1, N), E[NE - 1]);
  }
}

inline void
Deint(const float* X, int N, float* E, float* O)
{
  const int NO = N / 2;
  int K = 0;
#if defined(__AVX2__)
  for (; K + 8 <= NO; K += 8)
  {
    const __m256 A = _mm256_loadu_ps(X + 2 * K), B = _mm256_loadu_ps(X + 2 * K + 8);
    const __m256 Ev = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(2, 0, 2, 0)), Ov = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(3, 1, 3, 1));
    _mm256_storeu_ps(E + K, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ev), 0xD8)));
    _mm256_storeu_ps(O + K, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ov), 0xD8)));
  }
#endif
  for (; K < NO; ++K)
  {
    E[K] = X[2 * K];
    O[K] = X[2 * K + 1];
  }
  if (N & 1)
    E[NO] = X[N - 1];
}

inline void
Deint(const double* X, int N, double* E, double* O)
{
  const int NO = N / 2;
  int K = 0;
#if defined(__AVX2__)
  for (; K + 4 <= NO; K += 4)
  {
    const __m256d A = _mm256_loadu_pd(X + 2 * K), B = _mm256_loadu_pd(X + 2 * K + 4);
    _mm256_storeu_pd(E + K, _mm256_permute4x64_pd(_mm256_unpacklo_pd(A, B), 0xD8));
    _mm256_storeu_pd(O + K, _mm256_permute4x64_pd(_mm256_unpackhi_pd(A, B), 0xD8));
  }
#endif
  for (; K < NO; ++K)
  {
    E[K] = X[2 * K];
    O[K] = X[2 * K + 1];
  }
  if (N & 1)
    E[NO] = X[N - 1];
}

inline void
Inter(const float* E, const float* O, int N, float* X)
{
  const int NO = N / 2;
  int K = 0;
#if defined(__AVX2__)
  for (; K + 8 <= NO; K += 8)
  {
    const __m256 Ev = _mm256_loadu_ps(E + K), Ov = _mm256_loadu_ps(O + K);
    const __m256 Lo = _mm256_unpacklo_ps(Ev, Ov), Hi = _mm256_unpackhi_ps(Ev, Ov);
    _mm256_storeu_ps(X + 2 * K, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(X + 2 * K + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
  }
#endif
  for (; K < NO; ++K)
  {
    X[2 * K] = E[K];
    X[2 * K + 1] = O[K];
  }
  if (N & 1)
    X[N - 1] = E[NO];
}

inline void
Inter(const double* E, const double* O, int N, double* X)
{
  const int NO = N / 2;
  int K = 0;
#if defined(__AVX2__)
  for (; K + 4 <= NO; K += 4)
  {
    const __m256d Ev = _mm256_loadu_pd(E + K), Ov = _mm256_loadu_pd(O + K);
    const __m256d Lo = _mm256_unpacklo_pd(Ev, Ov), Hi = _mm256_unpackhi_pd(Ev, Ov);
    _mm256_storeu_pd(X + 2 * K, _mm256_permute2f128_pd(Lo, Hi, 0x20));
    _mm256_storeu_pd(X + 2 * K + 4, _mm256_permute2f128_pd(Lo, Hi, 0x31));
  }
#endif
  for (; K < NO; ++K)
  {
    X[2 * K] = E[K];
    X[2 * K + 1] = O[K];
  }
  if (N & 1)
    X[N - 1] = E[NO];
}

#if defined(__AVX2__)
/* [P7, C0 .. C6] and [C1 .. C7, Nx0] (floats across the two 128-bit halves) */
inline __m256
ShR(__m256 P, __m256 C)
{
  const __m256 T = _mm256_permute2f128_ps(P, C, 0x21); // [P hi, C lo]
  return _mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(C), _mm256_castps_si256(T), 12));
}
inline __m256
ShL(__m256 C, __m256 Nx)
{
  const __m256 T = _mm256_permute2f128_ps(C, Nx, 0x21); // [C hi, Nx lo]
  return _mm256_castsi256_ps(_mm256_alignr_epi8(_mm256_castps_si256(T), _mm256_castps_si256(C), 4));
}
inline float
Lane(__m256 V, int I)
{
  alignas(32) float T[8];
  _mm256_store_ps(T, V);
  return T[I];
}

/* The inverse X lifting of a row of N floats (N a multiple of 16, >= 64) in registers: chunk t (8 even, 8 odd
samples) scaled and step a (even), steps b (odd) and c (even) on chunk t - 1, step d (odd) on chunk t - 2, then it is
interleaved and stored (+ Add when not 0): one load and one store per value, the arithmetic of LiftRowX element by
element (the end extrapolations from the same samples, in scalar). */
inline void
LiftRowXInvReg(float* X, int N, float Add)
{
  const int NC = N / 16, NE = N / 2;
  const __m256 Se = _mm256_set1_ps(float(K97)), So = _mm256_set1_ps(float(1.0 / K97));
  const float Ca = float(-Delta97), Cb = float(-Gamma97), Cc = float(-Beta97), Cd = float(-Alpha97);
  const __m256 CaV = _mm256_set1_ps(Ca), CbV = _mm256_set1_ps(Cb), CcV = _mm256_set1_ps(Cc), CdV = _mm256_set1_ps(Cd);
  const __m256 AddV = _mm256_set1_ps(Add);
  auto Load = [&](int T, __m256& E, __m256& O) {
    const __m256 A = _mm256_loadu_ps(X + 16 * T), B = _mm256_loadu_ps(X + 16 * T + 8);
    E = _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(A, B, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8)), Se);
    O = _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(A, B, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8)), So);
  };
  auto Store = [&](int T, __m256 E, __m256 O) {
    const __m256 Lo = _mm256_unpacklo_ps(E, O), Hi = _mm256_unpackhi_ps(E, O);
    __m256 V0 = _mm256_permute2f128_ps(Lo, Hi, 0x20), V1 = _mm256_permute2f128_ps(Lo, Hi, 0x31);
    if (Add != 0)
    {
      V0 = _mm256_add_ps(V0, AddV);
      V1 = _mm256_add_ps(V1, AddV);
    }
    _mm256_storeu_ps(X + 16 * T, V0);
    _mm256_storeu_ps(X + 16 * T + 8, V1);
  };
  /* x + c (l + r) */
  auto Step = [](__m256 Xv, __m256 Cv, __m256 L, __m256 R) { return _mm256_add_ps(Xv, _mm256_mul_ps(Cv, _mm256_add_ps(L, R))); };
  /* the left extrapolation from the first three samples of the other parity (ExtLeftH, N >= 6) */
  auto ExtL = [](__m256 H) {
    alignas(32) float T[8];
    _mm256_store_ps(T, H);
    return _mm256_set1_ps(3 * T[0] - 3 * T[1] + T[2]);
  };
  /* the right extrapolation from the last three (ExtRightH) */
  auto ExtR = [](__m256 H) {
    alignas(32) float T[8];
    _mm256_store_ps(T, H);
    return _mm256_set1_ps(3 * T[7] - 3 * T[6] + T[5]);
  };
  (void)NE;
  __m256 E0p, O0p;      // chunk t - 1 scaled (O0p: no step yet)
  __m256 Eap, Ebp;      // E of chunk t - 1 after step a; E of chunk t - 2 after step c
  __m256 Obp, Obpp;     // O of chunk t - 1 after step b; O of chunk t - 2 after step b
  /* t = 0 */
  __m256 E0, O0;
  Load(0, E0, O0);
  __m256 Ea = Step(E0, CaV, ShR(ExtL(O0), O0), O0); // (E[0]: the left extrapolation of O)
  O0p = O0;
  Eap = Ea;
  /* t = 1: a on 1, b and c on 0 */
  Load(1, E0, O0);
  Ea = Step(E0, CaV, ShR(O0p, O0), O0);
  __m256 Ob = Step(O0p, CbV, Eap, ShL(Eap, Ea)); // (chunk 0)
  __m256 Ec = Step(Eap, CcV, ShR(ExtL(Ob), Ob), Ob); // (chunk 0, E[0] again from the left extrapolation)
  Obp = Ob;
  Ebp = Ec;
  O0p = O0;
  Eap = Ea;
  for (int T = 2; T < NC; ++T)
  {
    Load(T, E0, O0);
    Ea = Step(E0, CaV, ShR(O0p, O0), O0);                 // a: chunk t
    Ob = Step(O0p, CbV, Eap, ShL(Eap, Ea));               // b: chunk t - 1
    Ec = Step(Eap, CcV, ShR(Obp, Ob), Ob);                // c: chunk t - 1
    const __m256 Od = Step(Obp, CdV, Ebp, ShL(Ebp, Ec));  // d: chunk t - 2
    Store(T - 2, Ebp, Od);
    Obpp = Obp;
    Obp = Ob;
    Ebp = Ec;
    O0p = O0;
    Eap = Ea;
  }
  (void)Obpp;
  /* the end: b and c on the last chunk (b: E[NE] from the right extrapolation of E), d on the last two */
  Ob = Step(O0p, CbV, Eap, ShL(Eap, ExtR(Eap)));
  Ec = Step(Eap, CcV, ShR(Obp, Ob), Ob);
  const __m256 Od2 = Step(Obp, CdV, Ebp, ShL(Ebp, Ec));
  Store(NC - 2, Ebp, Od2);
  const __m256 Od1 = Step(Ob, CdV, Ec, ShL(Ec, ExtR(Ec)));
  Store(NC - 1, Ec, Od1);
}
#endif

template <typename Real> void
LiftRowX(bool Forward, Real* X, int N, Real* E, Real* O)
{
  if (N < 2)
    return;
  const int NE = (N + 1) / 2, NO = N / 2;
  Deint(X, N, E, O);
  if (Forward)
  {
    StepEOV(E, O, N, 1, Alpha97);
    StepEOV(E, O, N, 0, Beta97);
    StepEOV(E, O, N, 1, Gamma97);
    StepEOV(E, O, N, 0, Delta97);
    ScaleRowV(E, NE, Real(1.0 / K97));
    ScaleRowV(O, NO, Real(K97));
  }
  else
  {
    ScaleRowV(E, NE, Real(K97));
    ScaleRowV(O, NO, Real(1.0 / K97));
    StepEOV(E, O, N, 0, -Delta97);
    StepEOV(E, O, N, 1, -Gamma97);
    StepEOV(E, O, N, 0, -Beta97);
    StepEOV(E, O, N, 1, -Alpha97);
  }
  Inter(E, O, N, X);
}

/* X[i] = Real(double(X[i]) + C); float rows: in float (IDX2V7_ADDD=1: in double), at most 1 ulp more error */
inline void
AddRowD(float* X, int N, double C)
{
  int I = 0;
  static const bool InDouble = getenv("IDX2V7_ADDD") && atoi(getenv("IDX2V7_ADDD")) != 0;
  if (!InDouble)
  {
    const float Cf = float(C);
#if defined(__AVX2__)
    const __m256 Cv = _mm256_set1_ps(Cf);
    for (; I + 8 <= N; I += 8)
      _mm256_storeu_ps(X + I, _mm256_add_ps(_mm256_loadu_ps(X + I), Cv));
#endif
    for (; I < N; ++I)
      X[I] += Cf;
    return;
  }
#if defined(__AVX2__)
  const __m256d Cv = _mm256_set1_pd(C);
  for (; I + 8 <= N; I += 8)
  {
    const __m256 V = _mm256_loadu_ps(X + I);
    const __m128 Lo = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(V)), Cv));
    const __m128 Hi = _mm256_cvtpd_ps(_mm256_add_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(V, 1)), Cv));
    _mm256_storeu_ps(X + I, _mm256_set_m128(Hi, Lo));
  }
#endif
  for (; I < N; ++I)
    X[I] = float(double(X[I]) + C);
}

inline void
AddRowD(double* X, int N, double C)
{
  for (int I = 0; I < N; ++I)
    X[I] += C;
}

/* Dst[i] = Real(Src[i]) - C */
inline void
LoadRow(float* Dst, const void* Src, bool F64, int64_t Off, int N, float C)
{
  int I = 0;
  if (F64)
  {
    const double* S = (const double*)Src + Off;
#if defined(__AVX2__)
    const __m256 Cv = _mm256_set1_ps(C);
    for (; I + 8 <= N; I += 8)
      _mm256_storeu_ps(Dst + I, _mm256_sub_ps(_mm256_set_m128(_mm256_cvtpd_ps(_mm256_loadu_pd(S + I + 4)),
                                                               _mm256_cvtpd_ps(_mm256_loadu_pd(S + I))), Cv));
#endif
    for (; I < N; ++I)
      Dst[I] = float(S[I]) - C;
  }
  else
  {
    const float* S = (const float*)Src + Off;
#if defined(__AVX2__)
    const __m256 Cv = _mm256_set1_ps(C);
    for (; I + 8 <= N; I += 8)
      _mm256_storeu_ps(Dst + I, _mm256_sub_ps(_mm256_loadu_ps(S + I), Cv));
#endif
    for (; I < N; ++I)
      Dst[I] = S[I] - C;
  }
}

inline void
LoadRow(double* Dst, const void* Src, bool F64, int64_t Off, int N, double C)
{
  int I = 0;
  if (F64)
  {
    const double* S = (const double*)Src + Off;
#if defined(__AVX2__)
    const __m256d Cv = _mm256_set1_pd(C);
    for (; I + 4 <= N; I += 4)
      _mm256_storeu_pd(Dst + I, _mm256_sub_pd(_mm256_loadu_pd(S + I), Cv));
#endif
    for (; I < N; ++I)
      Dst[I] = S[I] - C;
  }
  else
  {
    const float* S = (const float*)Src + Off;
#if defined(__AVX2__)
    const __m256d Cv = _mm256_set1_pd(C);
    for (; I + 4 <= N; I += 4)
      _mm256_storeu_pd(Dst + I, _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(S + I)), Cv));
#endif
    for (; I < N; ++I)
      Dst[I] = double(S[I]) - C;
  }
}

} // namespace

/* Row[2 i] = L[i], i < N (the even samples of a row from the next level's low pass) */
inline void
PutEven(float* Row, const float* L, int N)
{
  int I = 0;
#if defined(__AVX2__)
  for (; I + 8 <= N && 2 * I + 16 <= 2 * N; I += 8)
  {
    const __m256 R0 = _mm256_loadu_ps(Row + 2 * I), R1 = _mm256_loadu_ps(Row + 2 * I + 8), Lv = _mm256_loadu_ps(L + I);
    const __m256 Od = _mm256_castpd_ps(
      _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(R0, R1, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
    const __m256 Lo = _mm256_unpacklo_ps(Lv, Od), Hi = _mm256_unpackhi_ps(Lv, Od);
    _mm256_storeu_ps(Row + 2 * I, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(Row + 2 * I + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
  }
#endif
  for (; I < N; ++I)
    Row[2 * I] = L[I];
}

inline void
PutEven(double* Row, const double* L, int N)
{
  for (int I = 0; I < N; ++I)
    Row[2 * I] = L[I];
}

template <typename Real> void
Lift97XY(bool Forward, Real* A, int NX, int NY, int64_t RowStride, int64_t PlaneStride, int Z0, int Z1, const void* Src,
         bool SrcF64, double Center, double AddC, const low_pass<Real>* LL)
{
  /* (IDX2V7_REGX=1: the inverse X lifting in registers (LiftRowXInvReg): same bits, 5% slower on Zen 2: the
  cross-lane neighbor shifts load the two shuffle pipes, while the passes over even / odd halves are cheap L1 loads) */
  static const bool RegX = getenv("IDX2V7_REGX") && atoi(getenv("IDX2V7_REGX")) != 0;
  static const bool AddInDoubleX = getenv("IDX2V7_ADDD") && atoi(getenv("IDX2V7_ADDD")) != 0;
  thread_local std::vector<Real> EO;
  const size_t Half = size_t(NX + 1) / 2 + 16;
  if (EO.size() < 2 * Half)
    EO.resize(2 * Half);
  Real* E = EO.data();
  Real* O = E + Half;
  const Real C = Real(Center);
  for (int Z = Z0; Z < Z1; ++Z)
  {
    Real* P = A + int64_t(Z) * PlaneStride;
    const int64_t SrcOff = int64_t(Z) * PlaneStride;
    const Real* Lp = LL && LL->P && !(LL->ZShift && (Z & 1)) ? LL->P + int64_t(Z >> LL->ZShift) * LL->PlaneStride : nullptr;
    const uint8_t* EmptyL = !Forward && LL && LL->Empty
                              ? LL->Empty + int64_t(Z / LL->BZ) * LL->NBy * LL->NBx
                              : nullptr; // (this layer of bricks)
    auto Arrive = [&](int R) {
      if (!Forward)
      { // (inverse: the empty bricks' segments zeroed, the low pass into the even samples of the even rows)
        if (EmptyL)
        {
          const uint8_t* E = EmptyL + int64_t(R / LL->BY) * LL->NBx;
          Real* Rw = P + int64_t(R) * RowStride;
          for (int B = 0; B < LL->NBx;)
          {
            if (!E[B])
            {
              ++B;
              continue;
            }
            int B1 = B + 1;
            while (B1 < LL->NBx && E[B1])
              ++B1;
            const int X0 = B * LL->BX, X1 = std::min(NX, B1 * LL->BX);
            memset(Rw + X0, 0, size_t(X1 - X0) * sizeof(Real));
            B = B1;
          }
        }
        if (Lp && !(R & 1) && (R >> 1) < LL->NY)
          PutEven(P + int64_t(R) * RowStride, Lp + int64_t(R >> 1) * LL->RowStride, LL->NX);
        return;
      }
      Real* Row = P + int64_t(R) * RowStride;
      if (Src)
        LoadRow(Row, Src, SrcF64, SrcOff + int64_t(R) * RowStride, NX, C);
      LiftRowX(true, Row, NX, E, O);
    };
    auto Final = [&](int R) {
      if (Forward)
        return;
      Real* Row = P + int64_t(R) * RowStride;
#if defined(__AVX2__)
      if (RegX && sizeof(Real) == 4 && NX % 16 == 0 && NX >= 64 && (AddC == 0 || !AddInDoubleX))
      {
        LiftRowXInvReg((float*)Row, NX, float(AddC));
        return;
      }
#endif
      LiftRowX(false, Row, NX, E, O);
      if (AddC != 0)
        AddRowD(Row, NX, AddC);
    };
    Pipe(Forward, P, NY, RowStride, NX, Arrive, Final);
  }
}

template <typename Real> void
Lift97Z(bool Forward, Real* A, int NZ, int64_t PlaneStride, int64_t L0, int64_t L1, double AddC)
{
  static const int Chunk = getenv("IDX2V7_ZLANES") ? std::max(8, atoi(getenv("IDX2V7_ZLANES"))) : 512;
  for (int64_t C0 = L0; C0 < L1; C0 += Chunk)
  {
    const int Na = int(std::min<int64_t>(Chunk, L1 - C0));
    Real* P = A + C0;
    auto Final = [&](int R) {
      if (AddC != 0)
        AddRowD(P + int64_t(R) * PlaneStride, Na, AddC);
    };
    static const int PfD = getenv("IDX2V7_ZPF") ? atoi(getenv("IDX2V7_ZPF")) : 0;
    auto Arrive = [&](int R) {
      if (PfD > 0 && R + PfD < NZ)
      {
        const char* Q = (const char*)(P + int64_t(R + PfD) * PlaneStride);
        for (int64_t B = 0; B < int64_t(Na) * int64_t(sizeof(Real)); B += 64)
          _mm_prefetch(Q + B, _MM_HINT_T0);
      }
    };
    Pipe(Forward, P, NZ, PlaneStride, Na, Arrive, Final);
  }
}

int
SepChunk(int NZ, int RealBytes)
{
  static const int ChunkEnv = getenv("IDX2V7_SEPLANES") ? std::max(8, atoi(getenv("IDX2V7_SEPLANES"))) : 0;
  if (ChunkEnv > 0)
    return ChunkEnv;
  /* the chunk's two buffers (NZ rows each) in about half of L2 */
  return std::max(64, std::min(1024, int(int64_t(128 << 10) / (int64_t(std::max(NZ, 1)) * RealBytes) / 32 * 32)));
}

/* Lift97ZSep, version 2 (the same arithmetic): chunks sized to L2, each pass a lag-1 pipeline over its working buffer,
the scale fused into the arrival (inverse) / the final write (forward), the center add into the final write */
template <typename Real> void
Lift97ZSep2(bool Forward, Real* A, int NZ, int64_t PlaneStride, int NPasses, int64_t L0, int64_t L1, const void* Src,
            bool SrcF64, double Center, double AddC, int ChunkLanes,
            void (*Out)(void*, int, int64_t, const Real*, int) = nullptr, void* OutCtx = nullptr)
{
  static const int MinPipe = getenv("IDX2V7_SEPPIPE") ? atoi(getenv("IDX2V7_SEPPIPE")) : 32;
  static const bool AddInDouble = getenv("IDX2V7_ADDD") && atoi(getenv("IDX2V7_ADDD")) != 0;
  /* software prefetch of the array rows PfD rows ahead (a row of the chunk is a short run at a large stride: the
  hardware prefetchers start late on each) */
  static const int PfD = getenv("IDX2V7_SEPPF2") ? atoi(getenv("IDX2V7_SEPPF2")) : 2;
  auto PfRow = [](const void* Q, size_t Bytes, bool Write) {
    for (size_t O = 0; O < Bytes; O += 64)
    {
      if (Write)
        __builtin_prefetch((const char*)Q + O, 1, 3); // (prefetchw: -mprfchw)
      else
        __builtin_prefetch((const char*)Q + O, 0, 3);
    }
  };
  const int Chunk = ChunkLanes > 0 ? ChunkLanes : SepChunk(NZ, int(sizeof(Real)));
  int Nk[32], NP = 0;
  for (int K = 0, N = NZ; K < NPasses && N >= 2 && NP < 32; ++K, N = (N + 1) / 2)
    Nk[NP++] = N;
  thread_local std::vector<Real> Buf;
  if (Buf.size() < size_t(2) * size_t(NZ) * size_t(Chunk))
    Buf.resize(size_t(2) * size_t(NZ) * size_t(Chunk));
  const Real C = Real(Center), AddF = Real(AddC);
  const stage& Sc = Forward ? FwdSt[NS - 1] : InvSt[0];
  const Real SE = Real(Sc.SE), SO = Real(Sc.SO);
  for (int64_t C0 = L0; C0 < L1; C0 += Chunk)
  {
    const int Na = int(std::min<int64_t>(Chunk, L1 - C0));
    const size_t RB = size_t(Na) * sizeof(Real);
    Real* P = A + C0;
    Real* T = Buf.data();                   // (rows Na apart)
    Real* B = Buf.data() + size_t(NZ) * Na; // (the low band of the next pass)
    auto ARow = [&](int Z) { return P + int64_t(Z) * PlaneStride; };
    if (NP == 0)
    { // (a single plane, or no pass: the data minus the center / plus AddC)
      for (int Z = 0; Z < NZ; ++Z)
      {
        if (Forward && Src)
          LoadRow(ARow(Z), Src, SrcF64, C0 + int64_t(Z) * PlaneStride, Na, C);
        else if (!Forward && AddC != 0)
          AddRowD(ARow(Z), Na, AddC);
      }
      continue;
    }
    if (Forward)
    { /* the chunk into T; pass k lifts its N_k rows (T, then B in place), its final rows scaled: the even ones compacted
      into B[r / 2] (low band), the odd ones to their high-band planes of the array */
      const size_t SrcB = Src ? size_t(Na) * (SrcF64 ? 8 : 4) : RB;
      for (int Z = 0; Z < NZ; ++Z)
      {
        if (PfD > 0 && Z + PfD < NZ)
          PfRow(Src ? (const char*)Src + (C0 + int64_t(Z + PfD) * PlaneStride) * (SrcF64 ? 8 : 4) : (const char*)ARow(Z + PfD),
                SrcB, false);
        if (Src)
          LoadRow(T + size_t(Z) * Na, Src, SrcF64, C0 + int64_t(Z) * PlaneStride, Na, C);
        else
          memcpy(T + size_t(Z) * Na, ARow(Z), RB);
      }
      for (int K = 0; K < NP; ++K)
      {
        const int N = Nk[K], NE = (N + 1) / 2;
        Real* In = K == 0 ? T : B;
        auto Final = [&](int R) {
          const Real* Rw = In + size_t(R) * Na;
          if (PfD > 0 && (R & 1) && R + 2 * PfD < N)
            PfRow(ARow(NE + (R + 2 * PfD) / 2), RB, true);
          if (R & 1)
            ScaleToV(ARow(NE + R / 2), Rw, Na, SO);
          else
            ScaleToV(B + size_t(R / 2) * Na, Rw, Na, SE);
        };
        Pipe(true, In, N, int64_t(Na), Na, [](int) {}, Final, MinPipe, true);
      }
      const int NL = (Nk[NP - 1] + 1) / 2; // (the coarsest low band)
      for (int Z = 0; Z < NL; ++Z)
        memcpy(ARow(Z), B + size_t(Z) * Na, RB);
      continue;
    }
    /* inverse, coarsest pass first: pass k gathers its rows scaled as they arrive into its working buffer (T and B in
    turn; even r: the low band = the previous pass's working buffer row r / 2, the array's first planes for the
    coarsest pass; odd r: the array's high-band plane NE + r / 2), lifts them in place, the last pass's final rows to
    the array (+ AddC) */
    for (int K = NP - 1; K >= 0; --K)
    {
      const int N = Nk[K], NE = (N + 1) / 2;
      const bool Coarsest = K == NP - 1, Last = K == 0;
      Real* Wk = ((NP - 1 - K) & 1) ? B : T;
      Real* Lo = ((NP - 1 - K) & 1) ? T : B;
      const bool LoArray = Coarsest && !Last; // (a single pass writes the array: its low band copied first)
      if (Coarsest && Last)
        for (int Z = 0; Z < NE; ++Z)
          memcpy(Lo + size_t(Z) * Na, ARow(Z), RB);
      auto Arrive = [&](int R) {
        Real* Dst = Wk + size_t(R) * Na;
        if (PfD > 0)
        { // (the array rows of arrival R + PfD: the odd ones, the even ones of the coarsest pass)
          const int Rp = R + PfD;
          if (Rp < N && (Rp & 1))
            PfRow(ARow(NE + Rp / 2), RB, false);
          else if (Rp < N && LoArray)
            PfRow(ARow(Rp / 2), RB, false);
        }
        if (R & 1)
          ScaleToV(Dst, ARow(NE + R / 2), Na, SO);
        else
          ScaleToV(Dst, LoArray ? ARow(R / 2) : Lo + size_t(R / 2) * Na, Na, SE);
      };
      auto Final = [&](int R) {
        if (!Last)
          return;
        if (Out)
        {
          Out(OutCtx, R, C0, Wk + size_t(R) * Na, Na);
          return;
        }
        Real* Dst = ARow(R);
        if (PfD > 0 && R + PfD < N)
          PfRow(ARow(R + PfD), RB, true);
        const Real* Rw = Wk + size_t(R) * Na;
        if (AddC != 0 && !AddInDouble)
          AddToV(Dst, Rw, Na, AddF);
        else
        {
          memcpy(Dst, Rw, RB);
          if (AddC != 0)
            AddRowD(Dst, Na, AddC);
        }
      };
      Pipe(false, Wk, N, int64_t(Na), Na, Arrive, Final, MinPipe, true);
    }
  }
}

void
Lift97ZSepInvOut(float* A, int NZ, int64_t PlaneStride, int NPasses, int64_t L0, int64_t L1, int ChunkLanes,
                 void (*Out)(void*, int, int64_t, const float*, int), void* Ctx)
{
  Lift97ZSep2<float>(false, A, NZ, PlaneStride, NPasses, L0, L1, nullptr, false, 0, 0, ChunkLanes, Out, Ctx);
}

template <typename Real> void
Lift97ZSep(bool Forward, Real* A, int NZ, int64_t PlaneStride, int NPasses, int64_t L0, int64_t L1, const void* Src,
           bool SrcF64, double Center, double AddC, int ChunkLanes)
{
  static const bool V2 = !getenv("IDX2V7_SEPV2") || atoi(getenv("IDX2V7_SEPV2")) != 0;
  if (V2)
  {
    Lift97ZSep2(Forward, A, NZ, PlaneStride, NPasses, L0, L1, Src, SrcF64, Center, AddC, ChunkLanes);
    return;
  }
  static const int ChunkEnv = getenv("IDX2V7_SEPLANES") ? std::max(8, atoi(getenv("IDX2V7_SEPLANES"))) : 1024;
  const int Chunk = ChunkLanes > 0 ? ChunkLanes : ChunkEnv;
  static const int SepPf = getenv("IDX2V7_SEPPF") ? atoi(getenv("IDX2V7_SEPPF")) : 0; // (prefetch the next chunk)
  static const int SepMinPipe = getenv("IDX2V7_SEPPIPE") ? atoi(getenv("IDX2V7_SEPPIPE")) : 1 << 30; // (the chunk is in L2)
  int Nk[32], NP = 0;
  for (int K = 0, N = NZ; K < NPasses && N >= 2 && NP < 32; ++K, N = (N + 1) / 2)
    Nk[NP++] = N;
  thread_local std::vector<Real> Buf;
  if (Buf.size() < size_t(2) * size_t(NZ) * size_t(Chunk))
    Buf.resize(size_t(2) * size_t(NZ) * size_t(Chunk));
  const Real C = Real(Center);
  for (int64_t C0 = L0; C0 < L1; C0 += Chunk)
  {
    const int Na = int(std::min<int64_t>(Chunk, L1 - C0));
    const size_t RB = size_t(Na) * sizeof(Real);
    Real* P = A + C0;
    if (SepPf && C0 + Chunk < L1)
    { // (the next chunk's rows of the array / the source: fetched while this chunk is lifted)
      const int64_t Nn = std::min<int64_t>(Chunk, L1 - C0 - Chunk) * int64_t(sizeof(Real));
      for (int Z = 0; Z < NZ; ++Z)
      {
        const char* Q = Forward && Src ? (const char*)Src + (C0 + Chunk + int64_t(Z) * PlaneStride) * (SrcF64 ? 8 : 4)
                                       : (const char*)(P + Chunk + int64_t(Z) * PlaneStride);
        const int64_t Nq = Forward && Src ? Nn / int64_t(sizeof(Real)) * (SrcF64 ? 8 : 4) : Nn;
        for (int64_t B = 0; B < Nq; B += 64)
          _mm_prefetch(Q + B, SepPf == 2 ? _MM_HINT_T1 : _MM_HINT_T0);
      }
    }
    Real* T = Buf.data();                     // (rows Na apart)
    Real* B = Buf.data() + size_t(NZ) * Na;   // (the low band of the next pass)
    auto ARow = [&](int Z) { return P + int64_t(Z) * PlaneStride; };
    if (NP == 0)
    { // (a single plane, or no pass: the data minus the center / plus AddC)
      for (int Z = 0; Z < NZ; ++Z)
      {
        if (Forward && Src)
          LoadRow(ARow(Z), Src, SrcF64, C0 + int64_t(Z) * PlaneStride, Na, C);
        else if (!Forward && AddC != 0)
          AddRowD(ARow(Z), Na, AddC);
      }
      continue;
    }
    if (Forward)
    { /* the chunk into T; pass k lifts its N_k rows in place (T, then B), the even rows compacted into B[r / 2]
      (low band), the odd rows to their high-band planes of the array */
      for (int Z = 0; Z < NZ; ++Z)
      {
        if (Src)
          LoadRow(T + size_t(Z) * Na, Src, SrcF64, C0 + int64_t(Z) * PlaneStride, Na, C);
        else
          memcpy(T + size_t(Z) * Na, ARow(Z), RB);
      }
      for (int K = 0; K < NP; ++K)
      {
        const int N = Nk[K], NE = (N + 1) / 2;
        Real* In = K == 0 ? T : B;
        auto Final = [&](int R) {
          const Real* Rw = In + size_t(R) * Na;
          if (R & 1)
            memcpy(ARow(NE + R / 2), Rw, RB);
          else if (R / 2 != R || In != B)
            memcpy(B + size_t(R / 2) * Na, Rw, RB);
        };
        Pipe(true, In, N, int64_t(Na), Na, [](int) {}, Final, SepMinPipe);
      }
      const int NL = (Nk[NP - 1] + 1) / 2; // (the coarsest low band)
      for (int Z = 0; Z < NL; ++Z)
        memcpy(ARow(Z), B + size_t(Z) * Na, RB);
      continue;
    }
    /* inverse, coarsest pass first: pass k gathers its rows as they arrive into its working buffer (T and B in turn;
    even r: the low band = the previous pass's working buffer row r / 2, the array's first planes for the coarsest
    pass; odd r: the array's high-band plane NE + r / 2), lifts them in place (its output stays there), the last
    pass's final rows to the array (+ AddC) */
    for (int K = NP - 1; K >= 0; --K)
    {
      const int N = Nk[K], NE = (N + 1) / 2;
      const bool Coarsest = K == NP - 1, Last = K == 0;
      Real* Wk = ((NP - 1 - K) & 1) ? B : T;
      Real* Lo = ((NP - 1 - K) & 1) ? T : B;
      const bool LoArray = Coarsest && !Last; // (a single pass writes the array: its low band copied first)
      if (Coarsest && Last)
        for (int Z = 0; Z < NE; ++Z)
          memcpy(Lo + size_t(Z) * Na, ARow(Z), RB);
      auto Arrive = [&](int R) {
        Real* Dst = Wk + size_t(R) * Na;
        if (R & 1)
          memcpy(Dst, ARow(NE + R / 2), RB);
        else
          memcpy(Dst, LoArray ? ARow(R / 2) : Lo + size_t(R / 2) * Na, RB);
      };
      auto Final = [&](int R) {
        if (!Last)
          return;
        Real* Dst = ARow(R);
        memcpy(Dst, Wk + size_t(R) * Na, RB);
        if (AddC != 0)
          AddRowD(Dst, Na, AddC);
      };
      Pipe(false, Wk, N, int64_t(Na), Na, Arrive, Final, SepMinPipe);
    }
  }
}

/* ---------------- lifting of rows arriving in order (the decoder's column of bricks along z) ---------------- */

template <typename Real> void
lift_stream<Real>::Begin(Real* P0, int N0, int64_t St0, int Na0, void (*Fin)(void*, int), void* Ctx0)
{
  P = P0;
  N = N0;
  St = St0;
  Na = Na0;
  Final = Fin;
  Ctx = Ctx0;
  W = 0;
  HaveRE = false;
  Plain = N < 32;
  if (Plain)
    return;
  const size_t Need = size_t(32 + 2 * NS) * size_t(Na);
  if (Buf.size() < Need)
    Buf.resize(Need);
  /* the left window (rows [0, 16), raw: no iteration ran) lifted stage by stage: the left extrapolations */
  Real* Wl = Buf.data();
  Real* LE = Wl + size_t(32) * Na;
  auto Row = [&](int R) { return P + int64_t(R) * St; };
  for (int R = 0; R < 16; ++R)
    memcpy(Wl + size_t(R) * Na, Row(R), size_t(Na) * sizeof(Real));
  for (int Sg = 0; Sg < NS; ++Sg)
  {
    if (InvSt[Sg].Par < 0)
    {
      for (int R = 0; R < 16; ++R)
        ScaleRowV(Wl + size_t(R) * Na, Na, Real((R & 1) ? InvSt[Sg].SO : InvSt[Sg].SE));
      continue;
    }
    Real* Ls = LE + size_t(Sg) * Na;
    if (InvSt[Sg].Par == 0)
      ExtV(Ls, Wl + size_t(1) * Na, Wl + size_t(3) * Na, Wl + size_t(5) * Na, Na, N);
    for (int R = InvSt[Sg].Par; R < 16; R += 2)
      StepRowV(Wl + size_t(R) * Na, R > 0 ? Wl + size_t(R - 1) * Na : Ls, R + 1 < 16 ? Wl + size_t(R + 1) * Na : Wl + size_t(R - 1) * Na,
               Na, Real(InvSt[Sg].C));
  }
}

template <typename Real> void
lift_stream<Real>::Advance(int Avail)
{
  if (Plain)
  {
    if (Avail < N)
      return;
    /* a short line: stage by stage once all rows are there */
    if (Buf.size() < size_t(2) * Na)
      Buf.resize(size_t(2) * Na);
    Real* LEp = Buf.data();
    Real* REp = LEp + Na;
    auto Row = [&](int R) { return P + int64_t(R) * St; };
    for (int Sg = 0; Sg < NS && N >= 2; ++Sg)
    {
      if (InvSt[Sg].Par < 0)
      {
        for (int R = 0; R < N; ++R)
          ScaleRowV(Row(R), Na, Real((R & 1) ? InvSt[Sg].SO : InvSt[Sg].SE));
        continue;
      }
      if (InvSt[Sg].Par == 0)
        ExtV(LEp, Row(1), N >= 4 ? Row(3) : Row(1), N >= 6 ? Row(5) : Row(1), Na, N);
      if (((N - 1) & 1) == InvSt[Sg].Par)
        ExtV(REp, Row(N - 2), N >= 4 ? Row(N - 4) : Row(N - 2), N >= 6 ? Row(N - 6) : Row(N - 2), Na, N);
      for (int R = InvSt[Sg].Par; R < N; R += 2)
        StepRowV(Row(R), R > 0 ? Row(R - 1) : LEp, R + 1 < N ? Row(R + 1) : REp, Na, Real(InvSt[Sg].C));
    }
    for (int R = 0; R < N; ++R)
      Final(Ctx, R);
    Plain = false;
    W = N + NS + 1;
    return;
  }
  Real* Wr = Buf.data() + size_t(16) * Na;
  Real* LE = Buf.data() + size_t(32) * Na;
  Real* RE = LE + size_t(NS) * Na;
  auto Row = [&](int R) { return P + int64_t(R) * St; };
  if (!HaveRE && Avail >= N)
  { /* the right window (rows [N - 16, N), still raw: the iterations stopped before N - 16) */
    for (int R = 0; R < 16; ++R)
      memcpy(Wr + size_t(R) * Na, Row(N - 16 + R), size_t(Na) * sizeof(Real));
    const int ParLast = (N - 1) & 1;
    for (int Sg = 0; Sg < NS; ++Sg)
    {
      if (InvSt[Sg].Par < 0)
      {
        for (int R = 0; R < 16; ++R)
          ScaleRowV(Wr + size_t(R) * Na, Na, Real(((N - 16 + R) & 1) ? InvSt[Sg].SO : InvSt[Sg].SE));
        continue;
      }
      Real* Rs = RE + size_t(Sg) * Na;
      if (ParLast == InvSt[Sg].Par)
        ExtV(Rs, Wr + size_t(14) * Na, Wr + size_t(12) * Na, Wr + size_t(10) * Na, Na, N);
      for (int R = 0; R < 16; ++R)
      {
        const int Rg = N - 16 + R;
        if ((Rg & 1) != InvSt[Sg].Par)
          continue;
        StepRowV(Wr + size_t(R) * Na, R > 0 ? Wr + size_t(R - 1) * Na : Wr + size_t(R + 1) * Na,
                 Rg + 1 < N ? Wr + size_t(R + 1) * Na : Rs, Na, Real(InvSt[Sg].C));
      }
    }
    HaveRE = true;
  }
  const int WEnd = HaveRE ? N + NS + 1 : std::min(Avail, N - 16); // (rows [N - 16, N) stay raw until RE)
  for (; W < WEnd; ++W)
  {
    for (int Sg = 0; Sg < NS; ++Sg)
    {
      const int R = W - 1 - Sg;
      if (R < 0 || R >= N)
        continue;
      if (InvSt[Sg].Par < 0)
        ScaleRowV(Row(R), Na, Real((R & 1) ? InvSt[Sg].SO : InvSt[Sg].SE));
      else if ((R & 1) == InvSt[Sg].Par)
        StepRowV(Row(R), R > 0 ? Row(R - 1) : LE + size_t(Sg) * Na, R + 1 < N ? Row(R + 1) : RE + size_t(Sg) * Na, Na,
                 Real(InvSt[Sg].C));
    }
    const int F = W - NS - 1;
    if (F >= 0 && F < N)
      Final(Ctx, F);
  }
}

template class lift_stream<float>;
template class lift_stream<double>;

template void Lift97XY<float>(bool, float*, int, int, int64_t, int64_t, int, int, const void*, bool, double, double,
                              const low_pass<float>*);
template void Lift97XY<double>(bool, double*, int, int, int64_t, int64_t, int, int, const void*, bool, double, double,
                               const low_pass<double>*);
template void Lift97Z<float>(bool, float*, int, int64_t, int64_t, int64_t, double);
template void Lift97Z<double>(bool, double*, int, int64_t, int64_t, int64_t, double);
template void Lift97ZSep<float>(bool, float*, int, int64_t, int, int64_t, int64_t, const void*, bool, double, double, int);
template void Lift97ZSep<double>(bool, double*, int, int64_t, int, int64_t, int64_t, const void*, bool, double, double, int);

} // namespace idx2v7
