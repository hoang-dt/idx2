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

/* a thread's lifting scratch on a 4 KB-aligned block of its own, its rows RowLanes apart (64-byte multiples). In a
std::vector (16-byte aligned, wherever the heap put it: the stream's buffer sizes moved it) the 256-bit loads and stores
of the lifting could split cache lines: a 1-thread whole decode varied by up to 2% with the heap layout (Lift97XY's
even / odd halves, Nyx 2^-8: 193.5 or 197.6 ms for two streams of the same data in two brick orders; 193.0 .. 194.1 for
both with this block at any offset; Lift97ZSep's working rows at 16 / 48 mod 64: SCALE 2^-8 +2%, Hurricane 2^-8 +2.3%,
progress_v7_scratch.md). Pipe's LE / RE stay in a std::vector: at any offset they changed nothing, and with this block
gcc left Pipe<Lift97ZSep> out of line (SCALE / Hurricane 2^-8 1 thread +1.4%) */
struct row_scratch
{
  void* P = nullptr;
  size_t Bytes = 0;
  ~row_scratch() { free(P); }
  template <typename Real> Real* Get(size_t N)
  {
    const size_t B = (N * sizeof(Real) + 4095) / 4096 * 4096;
    if (Bytes < B)
    {
      free(P);
      P = aligned_alloc(4096, B);
      Bytes = B;
    }
    return static_cast<Real*>(P);
  }
};

/* N lanes rounded up to a multiple of 64 bytes (a scratch row's stride) */
template <typename Real> constexpr int64_t
RowLanes(int64_t N)
{
  constexpr int64_t L = 64 / int64_t(sizeof(Real));
  return (N + L - 1) / L * L;
}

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
  static V Last(V A, V B, int K)
  {
    alignas(32) static const int32_t M[16] = { 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1 };
    return _mm256_blendv_ps(A, B, _mm256_castsi256_ps(_mm256_loadu_si256((const __m256i*)(M + K))));
  }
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
  static V Last(V A, V B, int K)
  {
    alignas(32) static const int64_t M[8] = { 0, 0, 0, 0, -1, -1, -1, -1 };
    return _mm256_blendv_pd(A, B, _mm256_castsi256_pd(_mm256_loadu_si256((const __m256i*)(M + K))));
  }
};
#endif

/* (vector tails) a row whose length is not a multiple of the vector width ends with one full vector ending at Na,
overlapping the last ones of the loop, after the loop (a row's first access at its end defeats the hardware
prefetcher on rows that come from memory: x1.11 on a 500 x 500 x 100 XY lifting). Out of place kernels: recomputed;
in place ones (the output none of their inputs, the lanes independent): the vector's lanes past the loop's end from
their original values (StepRowV: loaded before the loop; others: blended with the updated ones). The same values as
a scalar tail. */

/* X[a] += C (L[a] + R[a]), a < Na (X none of L, R) */
template <typename Real> inline void
StepRowV(Real* X, const Real* L, const Real* R, int Na, Real C)
{
  int A = 0;
#if defined(__AVX2__)
  using T = vt<Real>;
  if (Na >= T::W)
  { /* (the tail: X's original values loaded before the loop, L / R after it: their last samples are often just
    written by a scalar boundary update, a vector load over them before the loop would stall on store forwarding) */
    const typename T::V Cv = T::Set(C);
    const int At = Na - T::W;
    const typename T::V Xo = T::Ld(X + At);
    for (; A + 2 * T::W <= Na; A += 2 * T::W)
    {
      const typename T::V X0 = T::Fma(Cv, T::Add(T::Ld(L + A), T::Ld(R + A)), T::Ld(X + A));
      const typename T::V X1 = T::Fma(Cv, T::Add(T::Ld(L + A + T::W), T::Ld(R + A + T::W)), T::Ld(X + A + T::W));
      T::St(X + A, X0);
      T::St(X + A + T::W, X1);
    }
    for (; A + T::W <= Na; A += T::W)
      T::St(X + A, T::Fma(Cv, T::Add(T::Ld(L + A), T::Ld(R + A)), T::Ld(X + A)));
    if (A < Na)
      T::St(X + At, T::Fma(Cv, T::Add(T::Ld(L + At), T::Ld(R + At)), Xo));
    return;
  }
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
  if (Na >= T::W)
  {
    const typename T::V Sv = T::Set(S);
    for (; A + T::W <= Na; A += T::W)
      T::St(X + A, T::Mul(T::Ld(X + A), Sv));
    if (A < Na)
    {
      const typename T::V Xc = T::Ld(X + Na - T::W);
      T::St(X + Na - T::W, T::Last(Xc, T::Mul(Xc, Sv), Na - A));
    }
    return;
  }
#endif
  for (; A < Na; ++A)
    X[A] *= S;
}

/* Dst[a] = Src[a] S (Dst and Src apart, or the same row: the forward separable sweep scales its low band's row 0 in
place; the vector tail, which would scale lanes twice then, only when they are apart) */
template <typename Real> inline void
ScaleToV(Real* Dst, const Real* Src, int Na, Real S)
{
  int A = 0;
#if defined(__AVX2__)
  using T = vt<Real>;
  if (Na >= T::W)
  {
    const typename T::V Sv = T::Set(S);
    for (; A + 2 * T::W <= Na; A += 2 * T::W)
    {
      const typename T::V X0 = T::Mul(T::Ld(Src + A), Sv), X1 = T::Mul(T::Ld(Src + A + T::W), Sv);
      T::St(Dst + A, X0);
      T::St(Dst + A + T::W, X1);
    }
    for (; A + T::W <= Na; A += T::W)
      T::St(Dst + A, T::Mul(T::Ld(Src + A), Sv));
    if (A == Na)
      return;
    if (Dst + Na <= Src || Src + Na <= Dst)
    {
      T::St(Dst + Na - T::W, T::Mul(T::Ld(Src + Na - T::W), Sv));
      return;
    }
  }
#endif
  for (; A < Na; ++A)
    Dst[A] = Src[A] * S;
}

/* Dst[a] = Src[a] + C (Dst and Src apart, or the same row: then no vector tail, as ScaleToV) */
template <typename Real> inline void
AddToV(Real* Dst, const Real* Src, int Na, Real C)
{
  int A = 0;
#if defined(__AVX2__)
  using T = vt<Real>;
  if (Na >= T::W)
  {
    const typename T::V Cv = T::Set(C);
    for (; A + 2 * T::W <= Na; A += 2 * T::W)
    {
      const typename T::V X0 = T::Add(T::Ld(Src + A), Cv), X1 = T::Add(T::Ld(Src + A + T::W), Cv);
      T::St(Dst + A, X0);
      T::St(Dst + A + T::W, X1);
    }
    for (; A + T::W <= Na; A += T::W)
      T::St(Dst + A, T::Add(T::Ld(Src + A), Cv));
    if (A == Na)
      return;
    if (Dst + Na <= Src || Src + Na <= Dst)
    {
      T::St(Dst + Na - T::W, T::Add(T::Ld(Src + Na - T::W), Cv));
      return;
    }
  }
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
    if (A < Na && Na >= T::W)
    { // (vector tail: Out apart from P1, P3, P5)
      A = Na - T::W;
      T::St(Out + A, T::Add(T::Sub(T::Mul(K3, T::Ld(P1 + A)), T::Mul(K3, T::Ld(P3 + A))), T::Ld(P5 + A)));
      A = Na;
    }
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

/* (inverse) the 4 lifting stages of an iteration of the lag-1 pipeline in one pass: rows R1 .. R6 = rows W - 1 .. W - 6,
R2 += C1 (R3 + R1), R3 += C2 (R4 + R2), R4 += C3 (R5 + R3), R5 += C4 (R6 + R4), the same operations in the same order
as the 4 StepRowV calls (6 loads instead of 12 per vector) */
template <typename Real> inline void
Step4V(const Real* R1, Real* R2, Real* R3, Real* R4, Real* R5, const Real* R6, int Na, Real C1, Real C2, Real C3, Real C4)
{
  int A = 0;
#if defined(__AVX2__)
  using T = vt<Real>;
  const typename T::V V1 = T::Set(C1), V2 = T::Set(C2), V3 = T::Set(C3), V4 = T::Set(C4);
  for (; A + T::W <= Na; A += T::W)
  {
    const typename T::V X1 = T::Ld(R1 + A), X6 = T::Ld(R6 + A);
    typename T::V X2 = T::Ld(R2 + A), X3 = T::Ld(R3 + A), X4 = T::Ld(R4 + A), X5 = T::Ld(R5 + A);
    X2 = T::Fma(V1, T::Add(X3, X1), X2);
    X3 = T::Fma(V2, T::Add(X4, X2), X3);
    X4 = T::Fma(V3, T::Add(X5, X3), X4);
    X5 = T::Fma(V4, T::Add(X6, X4), X5);
    T::St(R2 + A, X2);
    T::St(R3 + A, X3);
    T::St(R4 + A, X4);
    T::St(R5 + A, X5);
  }
#endif
  for (; A < Na; ++A)
  {
    R2[A] = FmaS(C1, R3[A] + R1[A], R2[A]);
    R3[A] = FmaS(C2, R4[A] + R2[A], R3[A]);
    R4[A] = FmaS(C3, R5[A] + R3[A], R4[A]);
    R5[A] = FmaS(C4, R6[A] + R4[A], R5[A]);
  }
}

/* Lifting of N rows (St elements apart) of Na contiguous lanes, in place. Arrive(r) runs before row r is first read
(forward: the X lifting of the row), Final(r) once row r is no longer read (inverse: the X lifting). N >= 32: the lag-1
pipeline (iteration W: row W arrives, stage s lifts row W - 1 - s, row W - 6 leaves), its ends stage by stage in
place. */
template <typename Real, typename FA, typename FF> void
Pipe(bool Forward, Real* P, int N, int64_t St, int Na, FA&& Arrive, FF&& Final, bool SkipScale = false)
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
  thread_local std::vector<Real> Buf; // (the extrapolated rows left / right of the line; see row_scratch)
  if (N < 32)
  { /* stage by stage (short lines: no boundary pre-pass) */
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
  { /* rows [0, 16) by a staircase in place (stage s on rows [0, 15 - s), as the pipeline would have them after
    iteration 15, the left extrapolations from the rows then in place), the lag-1 pipeline while its first stage is 10
    rows from the end, then the remaining rows stage by stage (the right extrapolation of stage s from rows N - 2,
    N - 4, N - 6 once stage s - 1 is done with them, before stage s + 1 reaches them) */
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
    /* (inverse without its scale stage: an iteration's stages all act when W - 2 is even (stage 1: the even rows), none
    when it is odd: the even iterations in one pass, Step4V) */
    const bool Fuse4 = !Forward && SkipScale && NS == 5 && S[1].Par == 0 && S[2].Par == 1 && S[3].Par == 0 && S[4].Par == 1;
    for (int W = WP; W <= WE; ++W)
    {
      Arrive(W);
      if (Fuse4)
      {
        if (!(W & 1))
          Step4V(Row(W - 1), Row(W - 2), Row(W - 3), Row(W - 4), Row(W - 5), Row(W - 6), Na, Real(S[1].C), Real(S[2].C),
                 Real(S[3].C), Real(S[4].C));
      }
      else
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
  if (K < NO && NO >= 8)
  { // (vector tail: the output apart from the input)
    K = NO - 8;
    const __m256 A = _mm256_loadu_ps(X + 2 * K), B = _mm256_loadu_ps(X + 2 * K + 8);
    const __m256 Ev = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(2, 0, 2, 0)), Ov = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(3, 1, 3, 1));
    _mm256_storeu_ps(E + K, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ev), 0xD8)));
    _mm256_storeu_ps(O + K, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ov), 0xD8)));
    K = NO;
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
  if (K < NO && NO >= 4)
  { // (vector tail: the output apart from the input)
    K = NO - 4;
    const __m256d A = _mm256_loadu_pd(X + 2 * K), B = _mm256_loadu_pd(X + 2 * K + 4);
    _mm256_storeu_pd(E + K, _mm256_permute4x64_pd(_mm256_unpacklo_pd(A, B), 0xD8));
    _mm256_storeu_pd(O + K, _mm256_permute4x64_pd(_mm256_unpackhi_pd(A, B), 0xD8));
    K = NO;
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
  if (K < NO && NO >= 8)
  { // (vector tail: the output apart from the input)
    K = NO - 8;
    const __m256 Ev = _mm256_loadu_ps(E + K), Ov = _mm256_loadu_ps(O + K);
    const __m256 Lo = _mm256_unpacklo_ps(Ev, Ov), Hi = _mm256_unpackhi_ps(Ev, Ov);
    _mm256_storeu_ps(X + 2 * K, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(X + 2 * K + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
    K = NO;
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
  if (K < NO && NO >= 4)
  { // (vector tail: the output apart from the input)
    K = NO - 4;
    const __m256d Ev = _mm256_loadu_pd(E + K), Ov = _mm256_loadu_pd(O + K);
    const __m256d Lo = _mm256_unpacklo_pd(Ev, Ov), Hi = _mm256_unpackhi_pd(Ev, Ov);
    _mm256_storeu_pd(X + 2 * K, _mm256_permute2f128_pd(Lo, Hi, 0x20));
    _mm256_storeu_pd(X + 2 * K + 4, _mm256_permute2f128_pd(Lo, Hi, 0x31));
    K = NO;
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

/* (inverse) Deint with the even / odd halves scaled (the same products as a scale pass after it) */
inline void
DeintScale(const float* X, int N, float* E, float* O, float SE, float SO)
{
  const int NO = N / 2;
  int K = 0;
#if defined(__AVX2__)
  const __m256 Se = _mm256_set1_ps(SE), So = _mm256_set1_ps(SO);
  for (; K + 8 <= NO; K += 8)
  {
    const __m256 A = _mm256_loadu_ps(X + 2 * K), B = _mm256_loadu_ps(X + 2 * K + 8);
    const __m256 Ev = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(2, 0, 2, 0)), Ov = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(3, 1, 3, 1));
    _mm256_storeu_ps(E + K, _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ev), 0xD8)), Se));
    _mm256_storeu_ps(O + K, _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ov), 0xD8)), So));
  }
  if (K < NO && NO >= 8)
  { // (vector tail: the output apart from the input)
    K = NO - 8;
    const __m256 A = _mm256_loadu_ps(X + 2 * K), B = _mm256_loadu_ps(X + 2 * K + 8);
    const __m256 Ev = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(2, 0, 2, 0)), Ov = _mm256_shuffle_ps(A, B, _MM_SHUFFLE(3, 1, 3, 1));
    _mm256_storeu_ps(E + K, _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ev), 0xD8)), Se));
    _mm256_storeu_ps(O + K, _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(Ov), 0xD8)), So));
    K = NO;
  }
#endif
  for (; K < NO; ++K)
  {
    E[K] = X[2 * K] * SE;
    O[K] = X[2 * K + 1] * SO;
  }
  if (N & 1)
    E[NO] = X[N - 1] * SE;
}

inline void
DeintScale(const double* X, int N, double* E, double* O, double SE, double SO)
{
  Deint(X, N, E, O);
  ScaleRowV(E, (N + 1) / 2, SE);
  ScaleRowV(O, N / 2, SO);
}

/* (inverse) Inter with C added to every value (float rows: in float, as AddRowD) */
inline void
InterAdd(const float* E, const float* O, int N, float* X, float C)
{
  const int NO = N / 2;
  int K = 0;
#if defined(__AVX2__)
  const __m256 Cv = _mm256_set1_ps(C);
  for (; K + 8 <= NO; K += 8)
  {
    const __m256 Ev = _mm256_add_ps(_mm256_loadu_ps(E + K), Cv), Ov = _mm256_add_ps(_mm256_loadu_ps(O + K), Cv);
    const __m256 Lo = _mm256_unpacklo_ps(Ev, Ov), Hi = _mm256_unpackhi_ps(Ev, Ov);
    _mm256_storeu_ps(X + 2 * K, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(X + 2 * K + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
  }
  if (K < NO && NO >= 8)
  { // (vector tail: the output apart from the input)
    K = NO - 8;
    const __m256 Ev = _mm256_add_ps(_mm256_loadu_ps(E + K), Cv), Ov = _mm256_add_ps(_mm256_loadu_ps(O + K), Cv);
    const __m256 Lo = _mm256_unpacklo_ps(Ev, Ov), Hi = _mm256_unpackhi_ps(Ev, Ov);
    _mm256_storeu_ps(X + 2 * K, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(X + 2 * K + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
    K = NO;
  }
#endif
  for (; K < NO; ++K)
  {
    X[2 * K] = E[K] + C;
    X[2 * K + 1] = O[K] + C;
  }
  if (N & 1)
    X[N - 1] = E[NO] + C;
}

inline void
InterAdd(const double* E, const double* O, int N, double* X, double C)
{
  Inter(E, O, N, X);
  for (int I = 0; I < N; ++I)
    X[I] += C;
}

/* (inverse) Inter with every value multiplied by S (the next pass's scale of this line, as its scale stage would) */
inline void
InterScale(const float* E, const float* O, int N, float* X, float S)
{
  const int NO = N / 2;
  int K = 0;
#if defined(__AVX2__)
  const __m256 Sv = _mm256_set1_ps(S);
  for (; K + 8 <= NO; K += 8)
  {
    const __m256 Ev = _mm256_mul_ps(_mm256_loadu_ps(E + K), Sv), Ov = _mm256_mul_ps(_mm256_loadu_ps(O + K), Sv);
    const __m256 Lo = _mm256_unpacklo_ps(Ev, Ov), Hi = _mm256_unpackhi_ps(Ev, Ov);
    _mm256_storeu_ps(X + 2 * K, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(X + 2 * K + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
  }
  if (K < NO && NO >= 8)
  { // (vector tail: the output apart from the input)
    K = NO - 8;
    const __m256 Ev = _mm256_mul_ps(_mm256_loadu_ps(E + K), Sv), Ov = _mm256_mul_ps(_mm256_loadu_ps(O + K), Sv);
    const __m256 Lo = _mm256_unpacklo_ps(Ev, Ov), Hi = _mm256_unpackhi_ps(Ev, Ov);
    _mm256_storeu_ps(X + 2 * K, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(X + 2 * K + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
    K = NO;
  }
#endif
  for (; K < NO; ++K)
  {
    X[2 * K] = E[K] * S;
    X[2 * K + 1] = O[K] * S;
  }
  if (N & 1)
    X[N - 1] = E[NO] * S;
}

inline void
InterScale(const double* E, const double* O, int N, double* X, double S)
{
  Inter(E, O, N, X);
  for (int I = 0; I < N; ++I)
    X[I] *= S;
}

/* the X lifting of a row; inverse: AddC (when not 0) added to the final values (float rows: in float, as AddRowD), or
(Scale != 1, AddC 0) the final values multiplied by Scale */
template <typename Real> void
LiftRowX(bool Forward, Real* X, int N, Real* E, Real* O, double AddC = 0, Real Scale = Real(1))
{
  if (N < 2)
  {
    if (!Forward && AddC != 0)
      for (int I = 0; I < N; ++I)
        X[I] += Real(AddC);
    else if (!Forward && Scale != Real(1))
      for (int I = 0; I < N; ++I)
        X[I] *= Scale;
    return;
  }
  const int NE = (N + 1) / 2, NO = N / 2;
  if (Forward)
  {
    Deint(X, N, E, O);
    StepEOV(E, O, N, 1, Alpha97);
    StepEOV(E, O, N, 0, Beta97);
    StepEOV(E, O, N, 1, Gamma97);
    StepEOV(E, O, N, 0, Delta97);
    ScaleRowV(E, NE, Real(1.0 / K97));
    ScaleRowV(O, NO, Real(K97));
    Inter(E, O, N, X);
    return;
  }
  DeintScale(X, N, E, O, Real(K97), Real(1.0 / K97));
  StepEOV(E, O, N, 0, -Delta97);
  StepEOV(E, O, N, 1, -Gamma97);
  StepEOV(E, O, N, 0, -Beta97);
  StepEOV(E, O, N, 1, -Alpha97);
  if (AddC != 0)
    InterAdd(E, O, N, X, Real(AddC));
  else if (Scale != Real(1))
    InterScale(E, O, N, X, Scale);
  else
    Inter(E, O, N, X);
}

/* X[i] += C; float rows: in float (at most 1 ulp more error than in double) */
inline void
AddRowD(float* X, int N, double C)
{
  int I = 0;
  const float Cf = float(C);
#if defined(__AVX2__)
  const __m256 Cv = _mm256_set1_ps(Cf);
  for (; I + 8 <= N; I += 8)
    _mm256_storeu_ps(X + I, _mm256_add_ps(_mm256_loadu_ps(X + I), Cv));
#endif
  for (; I < N; ++I)
    X[I] += Cf;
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

/* (inverse) PutEven, then the row (NX samples) scaled by S: the same products as a scale pass after it */
inline void
PutEvenScale(float* Row, const float* L, int N, int NX, float S)
{
  int I = 0;
#if defined(__AVX2__)
  const int M = std::min(N, NX / 2); // (pairs with a low-pass value)
  if (M >= 8)
  {
    const __m256 Sv = _mm256_set1_ps(S);
    auto Two = [&](int J, __m256* A, __m256* B) {
      const __m256 R0 = _mm256_loadu_ps(Row + 2 * J), R1 = _mm256_loadu_ps(Row + 2 * J + 8);
      const __m256 Lv = _mm256_mul_ps(_mm256_loadu_ps(L + J), Sv);
      const __m256 Od = _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(
                                        _mm256_castps_pd(_mm256_shuffle_ps(R0, R1, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8)),
                                      Sv);
      const __m256 Lo = _mm256_unpacklo_ps(Lv, Od), Hi = _mm256_unpackhi_ps(Lv, Od);
      *A = _mm256_permute2f128_ps(Lo, Hi, 0x20);
      *B = _mm256_permute2f128_ps(Lo, Hi, 0x31);
    };
    for (; I + 8 <= M; I += 8)
    {
      __m256 A, B;
      Two(I, &A, &B);
      _mm256_storeu_ps(Row + 2 * I, A);
      _mm256_storeu_ps(Row + 2 * I + 8, B);
    }
    if (I < M)
    { /* (the vector tail: its pairs below I already done, kept) */
      __m256 A, B;
      Two(M - 8, &A, &B);
      const int K = 2 * (M - I); // (the last K of its 16 samples are new)
      float* Q = Row + 2 * (M - 8);
      _mm256_storeu_ps(Q, vt<float>::Last(_mm256_loadu_ps(Q), A, std::max(0, K - 8)));
      _mm256_storeu_ps(Q + 8, vt<float>::Last(_mm256_loadu_ps(Q + 8), B, std::min(8, K)));
      I = M;
    }
  }
#endif
  for (int X = 2 * I; X < NX; ++X)
    Row[X] = (X & 1) || (X >> 1) >= N ? Row[X] * S : L[X >> 1] * S;
}

inline void
PutEvenScale(double* Row, const double* L, int N, int NX, double S)
{
  PutEven(Row, L, N);
  ScaleRowV(Row, NX, S);
}

template <typename Real> void
Lift97XY(bool Forward, Real* A, int NX, int NY, int64_t RowStride, int64_t PlaneStride, int Z0, int Z1, const void* Src,
         bool SrcF64, double Center, double AddC, const low_pass<Real>* LL, bool ZScale)
{
  /* (the inverse X lifting in registers was 5% slower on Zen 2: the cross-lane neighbor shifts load the two shuffle
  pipes, while the passes over even / odd halves are cheap L1 loads) */
  thread_local row_scratch EO;
  const size_t Half = (size_t(NX + 1) / 2 + 16 + 15) / 16 * 16; // (O on a 64-byte boundary too)
  Real* E = EO.Get<Real>(2 * Half);
  Real* O = E + Half;
  const Real C = Real(Center);
  const bool YArrive = !Forward && NY >= 2; // (inverse: the Y scale as rows arrive; a single row: no Y lifting)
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
        /* (the Y lifting's scale, its first stage, applied as the row arrives: the pipe skips that stage) */
        Real* Rw = P + int64_t(R) * RowStride;
        const Real Ys = Real((R & 1) ? InvSt[0].SO : InvSt[0].SE);
        if (Lp && !(R & 1) && (R >> 1) < LL->NY)
        {
          if (YArrive)
            PutEvenScale(Rw, Lp + int64_t(R >> 1) * LL->RowStride, LL->NX, NX, Ys);
          else
            PutEven(Rw, Lp + int64_t(R >> 1) * LL->RowStride, LL->NX);
        }
        else if (YArrive)
          ScaleRowV(Rw, NX, Ys);
        return;
      }
      Real* Row = P + int64_t(R) * RowStride;
      if (Src)
        LoadRow(Row, Src, SrcF64, SrcOff + int64_t(R) * RowStride, NX, C);
      LiftRowX(true, Row, NX, E, O);
    };
    /* (inverse, ZScale: the plane's scale of the inverse Z lifting, its first stage, applied as the final rows leave) */
    const Real Zs = !Forward && ZScale ? Real((Z & 1) ? InvSt[0].SO : InvSt[0].SE) : Real(1);
    auto Final = [&](int R) {
      if (Forward)
        return;
      LiftRowX(false, P + int64_t(R) * RowStride, NX, E, O, AddC, Zs); // (AddC / the Z scale in the interleave)
    };
    Pipe(Forward, P, NY, RowStride, NX, Arrive, Final, YArrive);
  }
}

#if defined(__AVX2__)
inline void
Tr8x8(__m256* R)
{
  const __m256 T0 = _mm256_unpacklo_ps(R[0], R[1]), T1 = _mm256_unpackhi_ps(R[0], R[1]);
  const __m256 T2 = _mm256_unpacklo_ps(R[2], R[3]), T3 = _mm256_unpackhi_ps(R[2], R[3]);
  const __m256 T4 = _mm256_unpacklo_ps(R[4], R[5]), T5 = _mm256_unpackhi_ps(R[4], R[5]);
  const __m256 T6 = _mm256_unpacklo_ps(R[6], R[7]), T7 = _mm256_unpackhi_ps(R[6], R[7]);
  const __m256 S0 = _mm256_shuffle_ps(T0, T2, _MM_SHUFFLE(1, 0, 1, 0)), S1 = _mm256_shuffle_ps(T0, T2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 S2 = _mm256_shuffle_ps(T1, T3, _MM_SHUFFLE(1, 0, 1, 0)), S3 = _mm256_shuffle_ps(T1, T3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 S4 = _mm256_shuffle_ps(T4, T6, _MM_SHUFFLE(1, 0, 1, 0)), S5 = _mm256_shuffle_ps(T4, T6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 S6 = _mm256_shuffle_ps(T5, T7, _MM_SHUFFLE(1, 0, 1, 0)), S7 = _mm256_shuffle_ps(T5, T7, _MM_SHUFFLE(3, 2, 3, 2));
  R[0] = _mm256_permute2f128_ps(S0, S4, 0x20);
  R[1] = _mm256_permute2f128_ps(S1, S5, 0x20);
  R[2] = _mm256_permute2f128_ps(S2, S6, 0x20);
  R[3] = _mm256_permute2f128_ps(S3, S7, 0x20);
  R[4] = _mm256_permute2f128_ps(S0, S4, 0x31);
  R[5] = _mm256_permute2f128_ps(S1, S5, 0x31);
  R[6] = _mm256_permute2f128_ps(S2, S6, 0x31);
  R[7] = _mm256_permute2f128_ps(S3, S7, 0x31);
}
#endif

/* a plane's NX x NY samples (rows RowStride apart) to / from T[x TS + y] (8 x 8 blocks transposed in registers) */
template <typename Real> inline void
PlaneToT(bool Out, Real* P, int NX, int NY, int64_t RowStride, Real* T, int64_t TS)
{
  int Y0 = 0;
#if defined(__AVX2__)
  if (sizeof(Real) == 4)
  {
    float* Pf = (float*)P;
    float* Tf = (float*)T;
    __m256 R[8];
    for (; Y0 + 8 <= NY; Y0 += 8)
    {
      int X0 = 0;
      for (; X0 + 8 <= NX; X0 += 8)
      {
        if (!Out)
        {
          for (int I = 0; I < 8; ++I)
            R[I] = _mm256_loadu_ps(Pf + int64_t(Y0 + I) * RowStride + X0);
          Tr8x8(R);
          for (int I = 0; I < 8; ++I)
            _mm256_storeu_ps(Tf + size_t(X0 + I) * size_t(TS) + size_t(Y0), R[I]);
        }
        else
        {
          for (int I = 0; I < 8; ++I)
            R[I] = _mm256_loadu_ps(Tf + size_t(X0 + I) * size_t(TS) + size_t(Y0));
          Tr8x8(R);
          for (int I = 0; I < 8; ++I)
            _mm256_storeu_ps(Pf + int64_t(Y0 + I) * RowStride + X0, R[I]);
        }
      }
      for (int Y = Y0; Y < Y0 + 8; ++Y)
        for (int X = X0; X < NX; ++X)
        {
          Real& A = P[int64_t(Y) * RowStride + X];
          Real& B = T[size_t(X) * size_t(TS) + size_t(Y)];
          if (Out)
            A = B;
          else
            B = A;
        }
    }
  }
#endif
  for (int Y = Y0; Y < NY; ++Y)
    for (int X = 0; X < NX; ++X)
    {
      Real& A = P[int64_t(Y) * RowStride + X];
      Real& B = T[size_t(X) * size_t(TS) + size_t(Y)];
      if (Out)
        A = B;
      else
        B = A;
    }
}

/* (an x-slice's boxes are 8-12 wide: LiftRowX's per-row cost was ~40% of its lifting; Pipe's short-line path (N < 32)
applies LiftRowX's scale, steps and extrapolations in the same order) */
template <typename Real> void
Lift97XYThin(Real* A, int NX, int NY, int64_t RowStride, int64_t PlaneStride, int Z0, int Z1, double AddC)
{
  thread_local row_scratch TB;
  const int64_t TS = RowLanes<Real>(NY);
  Real* T = TB.Get<Real>(size_t(NX) * size_t(TS)); // (x-major: T[x TS + y])
  for (int Z = Z0; Z < Z1; ++Z)
  {
    Real* P = A + int64_t(Z) * PlaneStride;
    Pipe(false, P, NY, RowStride, NX, [](int) {}, [](int) {});
    PlaneToT(false, P, NX, NY, RowStride, T, TS);
    Pipe(false, T, NX, TS, NY, [](int) {}, [](int) {});
    PlaneToT(true, P, NX, NY, RowStride, T, TS);
    if (AddC != 0)
      for (int Y = 0; Y < NY; ++Y)
        AddRowD(P + int64_t(Y) * RowStride, NX, AddC);
  }
}

/* Dst[i] = double(Src[i]) + C (the float transform of float64 data: the output conversion). Stream: the output is
written once and not read again, streaming stores (no read for ownership; the caller fences): with several threads
(memory bound: -4..8% at 16 threads); 10% slower at 1 thread */
inline void
ToDoubleRow(double* Dst, const float* Src, int N, double C, bool Stream)
{
  int I = 0;
#if defined(__AVX2__)
  const __m256d Cv = _mm256_set1_pd(C);
  if (Stream)
  {
    for (; I < N && (uintptr_t(Dst + I) & 31); ++I)
      Dst[I] = double(Src[I]) + C;
    for (; I + 8 <= N; I += 8)
    {
      const __m256 V = _mm256_loadu_ps(Src + I);
      _mm256_stream_pd(Dst + I, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(V)), Cv));
      _mm256_stream_pd(Dst + I + 4, _mm256_add_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(V, 1)), Cv));
    }
  }
  else
    for (; I + 8 <= N; I += 8)
    {
      const __m256 V = _mm256_loadu_ps(Src + I);
      _mm256_storeu_pd(Dst + I, _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(V)), Cv));
      _mm256_storeu_pd(Dst + I + 4, _mm256_add_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(V, 1)), Cv));
    }
#endif
  for (; I < N; ++I)
    Dst[I] = double(Src[I]) + C;
}

inline void
ToDoubleRow(double* Dst, const double* Src, int N, double C, bool)
{
  for (int I = 0; I < N; ++I)
    Dst[I] = Src[I] + C;
}

template <typename Real> void
Lift97Z(bool Forward, Real* A, int NZ, int64_t PlaneStride, int64_t L0, int64_t L1, double AddC, double* OutD, double OutC,
        bool OutStream, bool PreScaled)
{
  constexpr int Chunk = 512;
  for (int64_t C0 = L0; C0 < L1; C0 += Chunk)
  {
    const int Na = int(std::min<int64_t>(Chunk, L1 - C0));
    Real* P = A + C0;
    auto Final = [&](int R) {
      if (OutD && !Forward)
        ToDoubleRow(OutD + C0 + int64_t(R) * PlaneStride, P + int64_t(R) * PlaneStride, Na, OutC, OutStream);
      else if (AddC != 0)
        AddRowD(P + int64_t(R) * PlaneStride, Na, AddC);
    };
    Pipe(Forward, P, NZ, PlaneStride, Na, [](int) {}, Final, !Forward && PreScaled);
  }
#if defined(__AVX2__)
  if (OutD && !Forward && OutStream)
    _mm_sfence(); // (the streaming stores of ToDoubleRow)
#endif
}

#if !defined(IDX2V7_LIFT_SEG_TU)
int
SepChunk(int NZ, int RealBytes)
{
  /* the chunk's two buffers (NZ rows each) in about half of L2 */
  return std::max(64, std::min(1024, int(int64_t(128 << 10) / (int64_t(std::max(NZ, 1)) * RealBytes) / 32 * 32)));
}
#endif

/* chunks sized to L2, each pass a lag-1 pipeline over its working buffer, the scale fused into the arrival (inverse) /
the final write (forward), the center add into the final write */
template <typename Real> void
Lift97ZSep(bool Forward, Real* A, int NZ, int64_t PlaneStride, int NPasses, int64_t L0, int64_t L1, const void* Src,
           bool SrcF64, double Center, double AddC, int ChunkLanes)
{
  /* software prefetch of the array rows PfD rows ahead (a row of the chunk is a short run at a large stride: the
  hardware prefetchers start late on each) */
  constexpr int PfD = 2;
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
  thread_local row_scratch Buf;
  Real* const Bd = Buf.Get<Real>(size_t(2) * size_t(NZ) * size_t(RowLanes<Real>(Chunk)));
  const Real C = Real(Center), AddF = Real(AddC);
  const stage& Sc = Forward ? FwdSt[NS - 1] : InvSt[0];
  const Real SE = Real(Sc.SE), SO = Real(Sc.SO);
  for (int64_t C0 = L0; C0 < L1; C0 += Chunk)
  {
    const int Na = int(std::min<int64_t>(Chunk, L1 - C0));
    const int64_t NaS = RowLanes<Real>(Na); // (the buffers' row stride)
    const size_t RB = size_t(Na) * sizeof(Real);
    Real* P = A + C0;
    Real* T = Bd;                     // (rows NaS apart)
    Real* B = Bd + size_t(NZ) * NaS; // (the low band of the next pass)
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
          LoadRow(T + size_t(Z) * NaS, Src, SrcF64, C0 + int64_t(Z) * PlaneStride, Na, C);
        else
          memcpy(T + size_t(Z) * NaS, ARow(Z), RB);
      }
      for (int K = 0; K < NP; ++K)
      {
        const int N = Nk[K], NE = (N + 1) / 2;
        Real* In = K == 0 ? T : B;
        auto Final = [&](int R) {
          const Real* Rw = In + size_t(R) * NaS;
          if (PfD > 0 && (R & 1) && R + 2 * PfD < N)
            PfRow(ARow(NE + (R + 2 * PfD) / 2), RB, true);
          if (R & 1)
            ScaleToV(ARow(NE + R / 2), Rw, Na, SO);
          else
            ScaleToV(B + size_t(R / 2) * NaS, Rw, Na, SE);
        };
        Pipe(true, In, N, NaS, Na, [](int) {}, Final, true);
      }
      const int NL = (Nk[NP - 1] + 1) / 2; // (the coarsest low band)
      for (int Z = 0; Z < NL; ++Z)
        memcpy(ARow(Z), B + size_t(Z) * NaS, RB);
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
          memcpy(Lo + size_t(Z) * NaS, ARow(Z), RB);
      auto Arrive = [&](int R) {
        Real* Dst = Wk + size_t(R) * NaS;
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
          ScaleToV(Dst, LoArray ? ARow(R / 2) : Lo + size_t(R / 2) * NaS, Na, SE);
      };
      auto Final = [&](int R) {
        if (!Last)
          return;
        Real* Dst = ARow(R);
        if (PfD > 0 && R + PfD < N)
          PfRow(ARow(R + PfD), RB, true);
        const Real* Rw = Wk + size_t(R) * NaS;
        if (AddC != 0)
          AddToV(Dst, Rw, Na, AddF);
        else
          memcpy(Dst, Rw, RB);
      };
      Pipe(false, Wk, N, NaS, Na, Arrive, Final, true);
    }
  }
}

#if !defined(IDX2V7_LIFT_SEG_TU)
template void Lift97XY<float>(bool, float*, int, int, int64_t, int64_t, int, int, const void*, bool, double, double,
                              const low_pass<float>*, bool);
template void Lift97XY<double>(bool, double*, int, int, int64_t, int64_t, int, int, const void*, bool, double, double,
                               const low_pass<double>*, bool);
template void Lift97XYThin<float>(float*, int, int, int64_t, int64_t, int, int, double);
template void Lift97XYThin<double>(double*, int, int, int64_t, int64_t, int, int, double);
template void Lift97Z<float>(bool, float*, int, int64_t, int64_t, int64_t, double, double*, double, bool, bool);
template void Lift97Z<double>(bool, double*, int, int64_t, int64_t, int64_t, double, double*, double, bool, bool);
template void Lift97ZSep<float>(bool, float*, int, int64_t, int, int64_t, int64_t, const void*, bool, double, double, int);
template void Lift97ZSep<double>(bool, double*, int, int64_t, int, int64_t, int64_t, const void*, bool, double, double, int);
#endif
#if defined(IDX2V7_LIFT_SEG_TU)
#include "idx2V7LiftSeg.inl"
#endif

} // namespace idx2v7
