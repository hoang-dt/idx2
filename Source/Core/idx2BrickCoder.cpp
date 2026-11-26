#include "idx2BrickCoder.h"
#include "Assert.h"
#include "BitOps.h"
#include "Math.h"
#include "Memory.h"
#include <math.h>
#include <stdlib.h>
#include <mutex>
#include <algorithm>
#include <vector>
#include <tuple>
#include <map>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <string.h>


namespace idx2
{


/* ------------------------------------------------------------------------------------------------
Lifting
------------------------------------------------------------------------------------------------ */

static constexpr f64 Alpha97_ = -1.586134342059924;
static constexpr f64 Beta97_ = -0.052980118572961;
static constexpr f64 Gamma97_ = 0.882911075530934;
static constexpr f64 Delta97_ = 0.443506852043971;
static constexpr f64 K97_ = 1.230174104914001; // DC gain of the low pass after the 4 lifting steps


/* Boundary extension order used by the lifting steps that update odd (predict) and even (update)
positions: 0 = whole-sample symmetric, 1 = linear, 2 = quadratic, 3 = cubic extrapolation of the
missing neighbor from the in-range samples of the same parity. Any choice is perfectly invertible
since a lifting step only reads samples of the other parity. */
static int ExtOrderPredict_ = []() { const char* E = getenv("IDX2_EXT_P"); return E ? atoi(E) : 2; }();
static int ExtOrderUpdate_ = []() { const char* E = getenv("IDX2_EXT_U"); return E ? atoi(E) : 2; }();


/* Extrapolate the value at position -1 from positions 1, 3, 5, 7 (X1 points to position 1) */
template <typename Real> static idx2_Inline Real
ExtLeft(const Real* X1, i64 St, int N, int Order)
{
  if (Order >= 3 && N >= 8)
    return 4 * X1[0] - 6 * X1[2 * St] + 4 * X1[4 * St] - X1[6 * St];
  if (Order >= 2 && N >= 6)
    return 3 * X1[0] - 3 * X1[2 * St] + X1[4 * St];
  if (Order >= 1 && N >= 4)
    return 2 * X1[0] - X1[2 * St];
  return X1[0];
}


/* Extrapolate the value at position N from positions N-2, N-4, N-6, N-8 (Xm points to N-2) */
template <typename Real> static idx2_Inline Real
ExtRight(const Real* Xm, i64 St, int N, int Order)
{
  if (Order >= 3 && N >= 8)
    return 4 * Xm[0] - 6 * Xm[-2 * St] + 4 * Xm[-4 * St] - Xm[-6 * St];
  if (Order >= 2 && N >= 6)
    return 3 * Xm[0] - 3 * Xm[-2 * St] + Xm[-4 * St];
  if (Order >= 1 && N >= 4)
    return 2 * Xm[0] - Xm[-2 * St];
  return Xm[0];
}


/* One lifting step on a set of lines. Each line has N samples at stride St (elements). The lines
are enumerated by an inner (vector) index A in [0, Na) with stride Sa. For each position
I = Start, Start + 2, ... < N: X[I] += Coef * (X[I - 1] + X[I + 1]), where the neighbors outside
[0, N) are extended (see ExtLeft/ExtRight). */
/* One lifting step on row I: X[I] += Coef * (X[I - 1] + X[I + 1]) (extended at the boundaries) */
template <typename Real> static idx2_Inline void
StepRow(Real* idx2_Restrict P, int N, i64 St, int Na, i64 Sa, int I, f64 CoefD)
{
  const Real Coef = Real(CoefD);
  const int Order = (I & 1) ? ExtOrderPredict_ : ExtOrderUpdate_;
  {
    Real* X = P + I * St;
    if (I > 0 && I + 1 < N)
    { // interior
      const Real* L = X - St;
      const Real* R = X + St;
      if (Sa == 1)
      {
        for (int A = 0; A < Na; ++A)
          X[A] += Coef * (L[A] + R[A]);
      }
      else
      {
        for (int A = 0; A < Na; ++A)
          X[A * Sa] += Coef * (L[A * Sa] + R[A * Sa]);
      }
    }
    else
    { // boundary
      for (int A = 0; A < Na; ++A)
      {
        Real* Xa = X + A * Sa;
        Real L = I > 0 ? Xa[-St] : ExtLeft(P + St + A * Sa, St, N, Order);
        Real R = I + 1 < N ? Xa[St] : ExtRight(P + (N - 2) * St + A * Sa, St, N, Order);
        Xa[0] += Coef * (L + R);
      }
    }
  }
}


template <typename Real> static idx2_Inline void
LiftStep(Real* idx2_Restrict P, int N, i64 St, int Na, i64 Sa, int Start, f64 Coef)
{
  for (int I = Start; I < N; I += 2)
    StepRow(P, N, St, Na, Sa, I, Coef);
}


template <typename Real> static idx2_Inline void
ScaleRow(Real* idx2_Restrict P, i64 St, int Na, i64 Sa, int I, f64 SD)
{
  const Real S = Real(SD);
  Real* X = P + I * St;
  if (Sa == 1)
  {
    for (int A = 0; A < Na; ++A)
      X[A] *= S;
  }
  else
  {
    for (int A = 0; A < Na; ++A)
      X[A * Sa] *= S;
  }
}


/* All lifting steps in one sweep over the rows: step k runs Lag * k rows behind step 0, so every row
is still in cache when all steps touch it. The lag covers the boundary extension, which reads up to
row 5 (and N - 6) of the previous step. Results are identical to the step-by-step version. */
template <typename Real> static void
FusedLift(bool Forward, wavelet_kind Kind, Real* P, int N, i64 St, int Na, i64 Sa)
{
  constexpr int Lag = 6;
  if (Kind == wavelet_kind::Cdf53)
  {
    for (int W = 0; W < N + Lag; ++W)
    {
      int R0 = W, R1 = W - Lag;
      if (Forward)
      {
        if (R0 < N && (R0 & 1))
          StepRow(P, N, St, Na, Sa, R0, -0.5);
        if (R1 >= 0 && R1 < N && !(R1 & 1))
          StepRow(P, N, St, Na, Sa, R1, 0.25);
      }
      else
      {
        if (R0 < N && !(R0 & 1))
          StepRow(P, N, St, Na, Sa, R0, -0.25);
        if (R1 >= 0 && R1 < N && (R1 & 1))
          StepRow(P, N, St, Na, Sa, R1, 0.5);
      }
    }
    return;
  }
  for (int W = 0; W < N + 4 * Lag; ++W)
  {
    int R[5] = { W, W - Lag, W - 2 * Lag, W - 3 * Lag, W - 4 * Lag };
    if (Forward)
    {
      if (R[0] < N && (R[0] & 1))
        StepRow(P, N, St, Na, Sa, R[0], Alpha97_);
      if (R[1] >= 0 && R[1] < N && !(R[1] & 1))
        StepRow(P, N, St, Na, Sa, R[1], Beta97_);
      if (R[2] >= 0 && R[2] < N && (R[2] & 1))
        StepRow(P, N, St, Na, Sa, R[2], Gamma97_);
      if (R[3] >= 0 && R[3] < N && !(R[3] & 1))
        StepRow(P, N, St, Na, Sa, R[3], Delta97_);
      if (R[4] >= 0 && R[4] < N)
        ScaleRow(P, St, Na, Sa, R[4], (R[4] & 1) ? K97_ : 1.0 / K97_);
    }
    else
    {
      if (R[0] < N)
        ScaleRow(P, St, Na, Sa, R[0], (R[0] & 1) ? 1.0 / K97_ : K97_);
      if (R[1] >= 0 && R[1] < N && !(R[1] & 1))
        StepRow(P, N, St, Na, Sa, R[1], -Delta97_);
      if (R[2] >= 0 && R[2] < N && (R[2] & 1))
        StepRow(P, N, St, Na, Sa, R[2], -Gamma97_);
      if (R[3] >= 0 && R[3] < N && !(R[3] & 1))
        StepRow(P, N, St, Na, Sa, R[3], -Beta97_);
      if (R[4] >= 0 && R[4] < N && (R[4] & 1))
        StepRow(P, N, St, Na, Sa, R[4], -Alpha97_);
    }
  }
}


template <typename Real> static idx2_Inline void
ScaleStep(Real* idx2_Restrict P, int N, i64 St, int Na, i64 Sa, f64 EvenScale, f64 OddScale)
{
  for (int I = 0; I < N; ++I)
  {
    Real* X = P + I * St;
    Real S = Real((I & 1) ? OddScale : EvenScale);
    if (Sa == 1)
    {
      for (int A = 0; A < Na; ++A)
        X[A] *= S;
    }
    else
    {
      for (int A = 0; A < Na; ++A)
        X[A * Sa] *= S;
    }
  }
}


static bool FusedLift_ = []() { const char* E = getenv("IDX2_FUSED"); return E ? atoi(E) != 0 : true; }();

/* Lines shorter than this are not transformed (short lines are dominated by the boundaries) */
static int MinLiftLen_ = []() { const char* E = getenv("IDX2_MINLEN"); return E ? atoi(E) : 2; }();

template <typename Real> static void
LiftLines(bool Forward, wavelet_kind Kind, Real* P, int N, i64 St, int Na, i64 Sa)
{
  if (N < 2 || N < MinLiftLen_ || Na <= 0)
    return;
  if (N >= 16 && FusedLift_)
  {
    FusedLift(Forward, Kind, P, N, St, Na, Sa);
    return;
  }
  if (Kind == wavelet_kind::Cdf53)
  {
    if (Forward)
    {
      LiftStep(P, N, St, Na, Sa, 1, -0.5);
      LiftStep(P, N, St, Na, Sa, 0, 0.25);
    }
    else
    {
      LiftStep(P, N, St, Na, Sa, 0, -0.25);
      LiftStep(P, N, St, Na, Sa, 1, 0.5);
    }
  }
  else
  {
    if (Forward)
    {
      LiftStep(P, N, St, Na, Sa, 1, Alpha97_);
      LiftStep(P, N, St, Na, Sa, 0, Beta97_);
      LiftStep(P, N, St, Na, Sa, 1, Gamma97_);
      LiftStep(P, N, St, Na, Sa, 0, Delta97_);
      ScaleStep(P, N, St, Na, Sa, 1.0 / K97_, K97_);
    }
    else
    {
      ScaleStep(P, N, St, Na, Sa, K97_, 1.0 / K97_);
      LiftStep(P, N, St, Na, Sa, 0, -Delta97_);
      LiftStep(P, N, St, Na, Sa, 1, -Gamma97_);
      LiftStep(P, N, St, Na, Sa, 0, -Beta97_);
      LiftStep(P, N, St, Na, Sa, 1, -Alpha97_);
    }
  }
}


static int LiftThreads_ = 1;

void
SetLiftThreads(int N)
{
  LiftThreads_ = Max(1, N);
}


int
GetLiftThreads()
{
  return LiftThreads_;
}


bool
UseF32Transform(f64 Tolerance, f64 Range)
{
  static int Enabled = [] { const char* E = getenv("IDX2_F32"); return E ? atoi(E) : 1; }();
  static int Shift = [] { const char* E = getenv("IDX2_F32_SHIFT"); return E ? atoi(E) : 15; }();
  return Enabled && Range > 0 && Tolerance >= ldexp(Range, -Shift);
}


/* Lift along axis D, on the lattice with stride S, restricted to the valid region */
template <typename Real> static void
LiftAxis(bool Forward, wavelet_kind Kind, Real* Base, const v3i& N3, const v3i& Valid3, int S, int D)
{
  v3i n3((Valid3.X + S - 1) / S, (Valid3.Y + S - 1) / S, (Valid3.Z + S - 1) / S);
  i64 Sx = S, Sy = i64(N3.X) * S, Sz = i64(N3.X) * N3.Y * S;
  if (D == 0)
  { // lines along X: transpose groups of 8 lines into a small buffer so the lifting vectorizes
    constexpr int Lanes = 8;
    int N = n3.X;
#pragma omp parallel for num_threads(LiftThreads_) schedule(static) if (LiftThreads_ > 1 && n3.Z > 1)
    for (int Z = 0; Z < n3.Z; ++Z)
    {
      static thread_local std::vector<Real> TBufL;
      if (i64(TBufL.size()) < i64(N) * Lanes)
        TBufL.resize(i64(N) * Lanes);
      Real* T = TBufL.data();
      for (int Y0 = 0; Y0 < n3.Y; Y0 += Lanes)
      {
        int Nl = Min(Lanes, n3.Y - Y0);
        Real* P = Base + Z * Sz + Y0 * Sy;
        for (int L = 0; L < Nl; ++L)
          for (int I = 0; I < N; ++I)
            T[I * Lanes + L] = P[L * Sy + I * Sx];
        for (int L = Nl; L < Lanes; ++L) // unused lanes: keep them finite (no NaN/denormal slowdowns)
          for (int I = 0; I < N; ++I)
            T[I * Lanes + L] = 0;
        LiftLines(Forward, Kind, T, N, Lanes, Lanes, 1);
        for (int L = 0; L < Nl; ++L)
          for (int I = 0; I < N; ++I)
            P[L * Sy + I * Sx] = T[I * Lanes + L];
      }
    }
  }
  else if (D == 1)
  { // lines along Y, vector over X (tiles of X keep the working set in cache for large volumes)
    constexpr int Tile = 64;
#pragma omp parallel for num_threads(LiftThreads_) schedule(static) if (LiftThreads_ > 1 && n3.Z > 1)
    for (int Z = 0; Z < n3.Z; ++Z)
      for (int X0 = 0; X0 < n3.X; X0 += Tile)
        LiftLines(Forward, Kind, Base + Z * Sz + X0 * Sx, n3.Y, Sy, Min(Tile, n3.X - X0), Sx);
  }
  else
  { // lines along Z, vector over X
    constexpr int Tile = 64;
#pragma omp parallel for num_threads(LiftThreads_) schedule(static) if (LiftThreads_ > 1 && n3.Y > 1)
    for (int Y = 0; Y < n3.Y; ++Y)
      for (int X0 = 0; X0 < n3.X; X0 += Tile)
        LiftLines(Forward, Kind, Base + Y * Sy + X0 * Sx, n3.Z, Sz, Min(Tile, n3.X - X0), Sx);
  }
}


template <typename Real> static void
ForwardBrickLiftT(volume* Vol, const v3i& Valid3, int NPasses, wavelet_kind Kind, int AxisMask)
{
  v3i N3 = Dims(*Vol);
  Real* Base = (Real*)Vol->Buffer.Data;
  for (int K = 0; K < NPasses; ++K)
  {
    int S = 1 << K;
    for (int D = 0; D < 3; ++D)
      if (N3[D] > 1 && (AxisMask & (1 << D)))
        LiftAxis(true, Kind, Base, N3, Valid3, S, D);
  }
}


void
ForwardBrickLift(volume* Vol, const v3i& Valid3, int NPasses, wavelet_kind Kind, int AxisMask)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    ForwardBrickLiftT<f32>(Vol, Valid3, NPasses, Kind, AxisMask);
  else
    ForwardBrickLiftT<f64>(Vol, Valid3, NPasses, Kind, AxisMask);
}


template <typename Real> static void
InverseBrickLiftT(volume* Vol, const v3i& Valid3, int NPasses, wavelet_kind Kind, int AxisMask)
{
  v3i N3 = Dims(*Vol);
  Real* Base = (Real*)Vol->Buffer.Data;
  for (int K = NPasses - 1; K >= 0; --K)
  {
    int S = 1 << K;
    for (int D = 2; D >= 0; --D)
      if (N3[D] > 1 && (AxisMask & (1 << D)))
        LiftAxis(false, Kind, Base, N3, Valid3, S, D);
  }
}


void
InverseBrickLift(volume* Vol, const v3i& Valid3, int NPasses, wavelet_kind Kind, int AxisMask)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    InverseBrickLiftT<f32>(Vol, Valid3, NPasses, Kind, AxisMask);
  else
    InverseBrickLiftT<f64>(Vol, Valid3, NPasses, Kind, AxisMask);
}


/* ------------------------------------------------------------------------------------------------
Basis norms (computed numerically from the lifting itself, so they match the transform exactly)
------------------------------------------------------------------------------------------------ */

static constexpr int MaxNormDepth_ = 40;
static constexpr int ExactNormDepth_ = 11;

struct basis_norm_table
{
  f64 Norms[2][2][MaxNormDepth_ + 1]; // [kind][high][depth]
};


static f64
ComputeNorm(wavelet_kind Kind, int Depth, bool High)
{
  int N = 1 << (Depth + 5);
  array<f64> X;
  Init(&X, N, 0.0);
  int Stride = 1 << Depth;
  int Pos = High ? (N / 2 + Stride / 2) : N / 2;
  X[Pos] = 1;
  for (int K = Depth - 1; K >= 0; --K)
  {
    int S = 1 << K;
    LiftLines(false, Kind, Begin(X), N / S, S, 1, 1);
  }
  f64 Sum = 0;
  for (int I = 0; I < N; ++I)
    Sum += X[I] * X[I];
  Dealloc(&X);
  return sqrt(Sum);
}


static const basis_norm_table&
GetNormTable()
{
  static const basis_norm_table Table = []()
  {
    basis_norm_table T = {};
    for (int Kd = 0; Kd < 2; ++Kd)
    {
      for (int H = 0; H < 2; ++H)
      {
        T.Norms[Kd][H][0] = 1;
        for (int Dp = 1; Dp <= ExactNormDepth_; ++Dp)
          T.Norms[Kd][H][Dp] = ComputeNorm(wavelet_kind(Kd), Dp, H == 1);
        f64 Ratio = T.Norms[Kd][H][ExactNormDepth_] / T.Norms[Kd][H][ExactNormDepth_ - 1];
        for (int Dp = ExactNormDepth_ + 1; Dp <= MaxNormDepth_; ++Dp)
          T.Norms[Kd][H][Dp] = T.Norms[Kd][H][Dp - 1] * Ratio;
      }
    }
    return T;
  }();
  return Table;
}


f64
BasisNorm(wavelet_kind Kind, int Depth, bool High)
{
  Depth = Min(Max(Depth, 0), MaxNormDepth_);
  return GetNormTable().Norms[int(Kind)][High ? 1 : 0][Depth];
}


f64
SubbandWeight(wavelet_kind Kind, int Level, const subband& S, const v3i& BrickDims3)
{
  f64 W = 1;
  for (int D = 0; D < 3; ++D)
  {
    if (BrickDims3[D] <= 1)
      continue;
    bool High = S.LowHigh3[D] != 0;
    int Depth = Level + S.Level3Rev[D] + (High ? 1 : 0);
    W *= BasisNorm(Kind, Depth, High);
  }
  return W;
}


/* Norms of the synthesis basis functions of every position of a line of N samples transformed with
D passes (with the boundary extension in use) */
static const f64*
GetLineNorms(wavelet_kind Kind, int N, int D)
{
  static std::mutex Mutex;
  static std::map<std::tuple<int, int, int>, std::vector<f64>> Cache;
  idx2_Assert(N >= 1 && D >= 0 && D < 20);
  std::lock_guard<std::mutex> Lock(Mutex);
  std::vector<f64>& Out = Cache[std::make_tuple(int(Kind), N, D)];
  if (Out.empty())
  {
    Out.resize(N);
    std::vector<f64> X(N);
    for (int K = 0; K < N; ++K)
    {
      std::fill(X.begin(), X.end(), 0.0);
      X[K] = 1;
      for (int Ps = D - 1; Ps >= 0; --Ps)
      {
        int S = 1 << Ps;
        LiftLines(false, Kind, X.data(), (N + S - 1) / S, S, 1, 1);
      }
      f64 Sum = 0;
      for (int I = 0; I < N; ++I)
        Sum += X[I] * X[I];
      Out[K] = sqrt(Sum);
    }
  }
  return Out.data();
}


static const f64* GetMallatNorms(wavelet_kind Kind, int N, int Passes);

void
SubbandAxisWeightsGlobal(wavelet_kind Kind, int Level, const subband& S, const v3i& BrickDims3,
                         const v3i& Origin3, const v3i& LevelDims3, f64* W[3], int SepAxes,
                         int SepPasses)
{
  v3i F3 = From(S.Grid), S3 = Strd(S.Grid), D3 = Dims(S.Grid);
  for (int A = 0; A < 3; ++A)
  {
    if (BrickDims3[A] <= 1)
    {
      for (int I = 0; I < D3[A]; ++I)
        W[A][I] = 1;
      continue;
    }
    if (SepAxes & (1 << A))
    { // decomposed on its own (1D, global): the norms of that transform
      const f64* Nu = GetMallatNorms(Kind, LevelDims3[A], SepPasses);
      for (int I = 0; I < D3[A]; ++I)
      {
        int K = Origin3[A] + F3[A] + I * S3[A];
        W[A][I] = K < LevelDims3[A] ? Nu[K] : 1.0;
      }
      continue;
    }
    bool High = S.LowHigh3[A] != 0;
    int Dp = S.Level3Rev[A] + (High ? 1 : 0);
    f64 Interior = BasisNorm(Kind, Dp, High);
    f64 Base = BasisNorm(Kind, Level + Dp, High) / Interior;
    int N = LevelDims3[A];
    const f64* Nu = GetLineNorms(Kind, N, Dp);
    for (int I = 0; I < D3[A]; ++I)
    {
      int K = Origin3[A] + F3[A] + I * S3[A];
      W[A][I] = Base * ((K < N) ? Nu[K] : Interior);
    }
  }
}


void
SubbandAxisWeights(wavelet_kind Kind, int Level, const subband& S, const v3i& BrickDims3,
                   const v3i& Valid3, f64* W[3])
{
  v3i F3 = From(S.Grid), S3 = Strd(S.Grid), D3 = Dims(S.Grid);
  for (int A = 0; A < 3; ++A)
  {
    if (BrickDims3[A] <= 1)
    {
      for (int I = 0; I < D3[A]; ++I)
        W[A][I] = 1;
      continue;
    }
    bool High = S.LowHigh3[A] != 0;
    int Dp = S.Level3Rev[A] + (High ? 1 : 0);
    f64 Interior = BasisNorm(Kind, Dp, High);
    f64 Base = BasisNorm(Kind, Level + Dp, High) / Interior;
    int N = Valid3[A];
    const f64* Nu = N >= 1 ? GetLineNorms(Kind, N, Dp) : nullptr;
    for (int I = 0; I < D3[A]; ++I)
    {
      int K = F3[A] + I * S3[A];
      W[A][I] = Base * ((K < N) ? Nu[K] : Interior);
    }
  }
}


/* ------------------------------------------------------------------------------------------------
Wavelet packets inside a subband
------------------------------------------------------------------------------------------------ */

static int PacketMode_ = []() { const char* E = getenv("IDX2_PKT"); return E ? atoi(E) : 0; }();
static int PacketLevels_ = []() { const char* E = getenv("IDX2_PKT_LEVELS"); return E ? atoi(E) : 1; }();


int
PacketAxes(const subband& S, const v3i& D3)
{
  int Mask = 0;
  for (int A = 0; A < 3; ++A)
  {
    if (D3[A] < 8)
      continue;
    bool High = S.LowHigh3[A] != 0;
    if ((High && (PacketMode_ & 2)) || (!High && (PacketMode_ & 1)))
      Mask |= 1 << A;
  }
  return Mask;
}


/* Move the even samples of each line along axis A (within [0, E3[A])) to the front */
template <typename Real> static void
Deinterleave(Real* R, const v3i& D3, const v3i& E3, int A, bool Forward)
{
  if (A > 0)
  { /* permute whole X rows (contiguous) */
    int N = E3[A];
    int H = (N + 1) / 2;
    i64 RowLen = E3.X;
    i64 St = A == 1 ? D3.X : i64(D3.X) * D3.Y;            // stride between rows along A
    i64 So = A == 1 ? i64(D3.X) * D3.Y : D3.X;            // stride along the other axis
    int NO = A == 1 ? E3.Z : E3.Y;
    static thread_local std::vector<Real> RowBuf;
    if (i64(RowBuf.size()) < i64(N) * RowLen)
      RowBuf.resize(i64(N) * RowLen);
#pragma omp parallel for num_threads(LiftThreads_) schedule(static) if (LiftThreads_ > 1 && NO > 1)
    for (int O = 0; O < NO; ++O)
    {
      static thread_local std::vector<Real> RowBufT;
      if (i64(RowBufT.size()) < i64(N) * RowLen)
        RowBufT.resize(i64(N) * RowLen);
      Real* Tmp = RowBufT.data();
      Real* L = R + O * So;
      for (int I = 0; I < N; ++I)
        memcpy(Tmp + I * RowLen, L + I * St, RowLen * sizeof(Real));
      for (int I = 0; I < N; ++I)
      {
        int J = (I & 1) ? H + I / 2 : I / 2;
        if (Forward)
          memcpy(L + J * St, Tmp + I * RowLen, RowLen * sizeof(Real));
        else
          memcpy(L + I * St, Tmp + J * RowLen, RowLen * sizeof(Real));
      }
    }
    return;
  }
  static thread_local std::vector<Real> TmpBuf;
  if (i64(TmpBuf.size()) < E3[A])
    TmpBuf.resize(E3[A]);
  Real* Tmp = TmpBuf.data();
  int N = E3[A];
  int H = (N + 1) / 2;
  i64 St = A == 0 ? 1 : A == 1 ? D3.X : i64(D3.X) * D3.Y;
  int B = A == 0 ? 1 : 0, C = A == 2 ? 1 : 2; // the two other axes
  i64 Sb = B == 0 ? 1 : B == 1 ? D3.X : i64(D3.X) * D3.Y;
  i64 Sc = C == 0 ? 1 : C == 1 ? D3.X : i64(D3.X) * D3.Y;
  for (int K = 0; K < E3[C]; ++K)
    for (int J = 0; J < E3[B]; ++J)
    {
      Real* L = R + J * Sb + K * Sc;
      for (int I = 0; I < N; ++I)
        Tmp[I] = L[I * St];
      if (Forward)
      {
        for (int I = 0; I < N; ++I)
          L[((I & 1) ? H + I / 2 : I / 2) * St] = Tmp[I];
      }
      else
      {
        for (int I = 0; I < N; ++I)
          L[I * St] = Tmp[(I & 1) ? H + I / 2 : I / 2];
      }
    }
}


/* Lift the lines along axis A within the box [0, E3) of a raster array of dims D3 */
template <typename Real> static void
LiftBox(bool Forward, wavelet_kind Kind, Real* R, const v3i& D3, const v3i& E3, int A)
{
  i64 Sx = 1, Sy = D3.X, Sz = i64(D3.X) * D3.Y;
  constexpr int Tile = 64;
  if (A == 0)
  {
#pragma omp parallel for num_threads(LiftThreads_) schedule(static) if (LiftThreads_ > 1 && E3.Z > 1)
    for (int Z = 0; Z < E3.Z; ++Z)
      LiftLines(Forward, Kind, R + Z * Sz, E3.X, Sx, E3.Y, Sy);
  }
  else if (A == 1)
  {
#pragma omp parallel for num_threads(LiftThreads_) schedule(static) if (LiftThreads_ > 1 && E3.Z > 1)
    for (int Z = 0; Z < E3.Z; ++Z)
      for (int X0 = 0; X0 < E3.X; X0 += Tile)
        LiftLines(Forward, Kind, R + Z * Sz + X0, E3.Y, Sy, Min(Tile, E3.X - X0), Sx);
  }
  else
  {
#pragma omp parallel for num_threads(LiftThreads_) schedule(static) if (LiftThreads_ > 1 && E3.Y > 1)
    for (int Y = 0; Y < E3.Y; ++Y)
      for (int X0 = 0; X0 < E3.X; X0 += Tile)
        LiftLines(Forward, Kind, R + Y * Sy + X0, E3.Z, Sz, Min(Tile, E3.X - X0), Sx);
  }
}


/* Synthesis norms of the packet transform along one axis, in Mallat (deinterleaved) order */
static void
PacketAxisNorms(wavelet_kind Kind, int N, int Levels, f64* W)
{
  const f64* Nu = GetLineNorms(Kind, N, Levels);
  for (int I = 0; I < N; ++I)
    W[I] = Nu[I];
  std::vector<f64> TmpV(N);
  f64* Tmp = TmpV.data();
  int E = N;
  for (int L = 0; L < Levels && E >= 2; ++L)
  {
    int H = (E + 1) / 2;
    for (int I = 0; I < E; ++I)
      Tmp[I] = W[I];
    for (int I = 0; I < E; ++I)
      W[(I & 1) ? H + I / 2 : I / 2] = Tmp[I];
    E = H;
  }
}


void
PacketTransform(bool Forward, wavelet_kind Kind, f64* R, const v3i& D3, const v3i& V3, int AxisMask)
{
  if (!AxisMask)
    return;
  int Levels = PacketLevels_;
  f64 Wn[3][256];
  for (int A = 0; A < 3; ++A)
    if (AxisMask & (1 << A))
      PacketAxisNorms(Kind, Max(V3[A], 1), Levels, Wn[A]);
  i64 Sy = D3.X, Sz = i64(D3.X) * D3.Y;
  auto ApplyNorms = [&](bool Multiply)
  {
    for (int Z = 0; Z < V3.Z; ++Z)
      for (int Y = 0; Y < V3.Y; ++Y)
        for (int X = 0; X < V3.X; ++X)
        {
          f64 W = 1;
          if (AxisMask & 1)
            W *= Wn[0][X];
          if (AxisMask & 2)
            W *= Wn[1][Y];
          if (AxisMask & 4)
            W *= Wn[2][Z];
          f64& V = R[X + Y * Sy + Z * Sz];
          V = Multiply ? V * W : V / W;
        }
  };
  if (Forward)
  {
    v3i E3 = V3;
    for (int L = 0; L < Levels; ++L)
    {
      for (int A = 0; A < 3; ++A)
      {
        if (!(AxisMask & (1 << A)) || E3[A] < 2)
          continue;
        LiftBox(true, Kind, R, D3, E3, A);
        Deinterleave(R, D3, E3, A, true);
      }
      for (int A = 0; A < 3; ++A)
        if (AxisMask & (1 << A))
          E3[A] = (E3[A] + 1) / 2;
    }
    ApplyNorms(true);
  }
  else
  {
    ApplyNorms(false);
    v3i Ext[16];
    v3i E3 = V3;
    for (int L = 0; L < Levels; ++L)
    {
      Ext[L] = E3;
      for (int A = 0; A < 3; ++A)
        if (AxisMask & (1 << A))
          E3[A] = (E3[A] + 1) / 2;
    }
    for (int L = Levels - 1; L >= 0; --L)
    {
      for (int A = 2; A >= 0; --A)
      {
        if (!(AxisMask & (1 << A)) || Ext[L][A] < 2)
          continue;
        Deinterleave(R, D3, Ext[L], A, false);
        LiftBox(false, Kind, R, D3, Ext[L], A);
      }
    }
  }
}


/* Multi-level 1D lifting along one axis of a whole volume, with the result in Mallat order along that
axis (the low pass first, then the high-pass bands from coarse to fine), so that every scale is a
contiguous range of positions */
template <typename Real> static void
SeparableLiftT(bool Forward, volume* Vol, int Axis, int NPasses, wavelet_kind Kind)
{
  v3i D3 = Dims(*Vol);
  Real* R = (Real*)Vol->Buffer.Data;
  v3i Ext[32];
  v3i E3 = D3;
  for (int K = 0; K < NPasses; ++K)
  {
    Ext[K] = E3;
    E3[Axis] = (E3[Axis] + 1) / 2;
  }
  if (Forward)
  {
    for (int K = 0; K < NPasses; ++K)
    {
      if (Ext[K][Axis] < 2)
        break;
      LiftBox(true, Kind, R, D3, Ext[K], Axis);
      Deinterleave(R, D3, Ext[K], Axis, true);
    }
  }
  else
  {
    for (int K = NPasses - 1; K >= 0; --K)
    {
      if (Ext[K][Axis] < 2)
        continue;
      Deinterleave(R, D3, Ext[K], Axis, false);
      LiftBox(false, Kind, R, D3, Ext[K], Axis);
    }
  }
}


void
SeparableLift(bool Forward, volume* Vol, int Axis, int NPasses, wavelet_kind Kind)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    SeparableLiftT<f32>(Forward, Vol, Axis, NPasses, Kind);
  else
    SeparableLiftT<f64>(Forward, Vol, Axis, NPasses, Kind);
}


/* Synthesis norms of the separable transform along an axis, in Mallat order (cached) */
static const f64*
GetMallatNorms(wavelet_kind Kind, int N, int Passes)
{
  static std::mutex Mutex;
  static std::map<std::tuple<int, int, int>, std::vector<f64>> Cache;
  std::lock_guard<std::mutex> Lock(Mutex);
  std::vector<f64>& Out = Cache[std::make_tuple(int(Kind), N, Passes)];
  if (Out.empty())
  {
    Out.resize(N);
    // PacketAxisNorms locks the line-norm cache (a different mutex)
    PacketAxisNorms(Kind, N, Passes, Out.data());
  }
  return Out.data();
}


/* ------------------------------------------------------------------------------------------------
Subband trees
------------------------------------------------------------------------------------------------ */

/* Size of the children of a node: only the longest axes are halved, so that nodes become cubes as
soon as possible (leaf groups are then always 2x2x2 in 3D, which the fast paths rely on) */
static v3i
SplitSize(const v3i& Sz)
{
  int M = Max(Sz.X, Max(Sz.Y, Sz.Z));
  v3i Nx = Sz;
  for (int A = 0; A < 3; ++A)
    if (Sz[A] == M && M > 1)
      Nx[A] = Sz[A] / 2;
  return Nx;
}


static void
EnumerateLeaves(subband_tree* T, int X0, int Y0, int Z0, v3i Sz)
{
  if (Sz == v3i(1))
  {
    u32 Pos = u32(X0) | (u32(Y0) << 10) | (u32(Z0) << 20);
    PushBack(&T->LeafPos, Pos);
    PushBack(&T->LeafOffset, i32(X0 + Y0 * T->Dims3.X + Z0 * T->Dims3.X * T->Dims3.Y));
    return;
  }
  v3i Nx = SplitSize(Sz);
  for (int Cz = 0; Cz < (Nx.Z < Sz.Z ? 2 : 1); ++Cz)
    for (int Cy = 0; Cy < (Nx.Y < Sz.Y ? 2 : 1); ++Cy)
      for (int Cx = 0; Cx < (Nx.X < Sz.X ? 2 : 1); ++Cx)
        EnumerateLeaves(T, X0 + Cx * Nx.X, Y0 + Cy * Nx.Y, Z0 + Cz * Nx.Z, Nx);
}


static subband_tree*
BuildTree(const v3i& D3)
{
  subband_tree* T = new subband_tree;
  T->Dims3 = D3;
  T->NLeaves = Prod(D3);
  v3i Sz = D3;
  int Dp = 0;
  while (true)
  {
    T->NodeLeaves[Dp] = Prod(Sz);
    if (Sz == v3i(1))
      break;
    v3i Nx = SplitSize(Sz);
    T->NChildren[Dp] = Prod(Sz) / Prod(Nx);
    Sz = Nx;
    ++Dp;
  }
  T->NChildren[Dp] = 0;
  T->Height = Dp;
  Reserve(&T->LeafPos, T->NLeaves);
  Reserve(&T->LeafOffset, T->NLeaves);
  EnumerateLeaves(T, 0, 0, 0, D3);
  return T;
}


const subband_tree*
GetSubbandTree(const v3i& Dims3)
{
  static std::mutex Mutex;
  static subband_tree* Trees[10][10][10] = {};
  int Lx = Log2Floor(Dims3.X), Ly = Log2Floor(Dims3.Y), Lz = Log2Floor(Dims3.Z);
  idx2_Assert(IsPow2(Dims3.X) && IsPow2(Dims3.Y) && IsPow2(Dims3.Z));
  idx2_Assert(Lx < 10 && Ly < 10 && Lz < 10);
  std::lock_guard<std::mutex> Lock(Mutex);
  if (!Trees[Lx][Ly][Lz])
    Trees[Lx][Ly][Lz] = BuildTree(Dims3);
  return Trees[Lx][Ly][Lz];
}


/* ------------------------------------------------------------------------------------------------
Bit I/O
------------------------------------------------------------------------------------------------ */

static idx2_Inline void
Put(bit_writer* W, u64 Bit)
{
  W->Buf |= Bit << W->NBits;
  if (++W->NBits == 64)
  {
    W->Data[W->NWords++] = W->Buf;
    W->Buf = 0;
    W->NBits = 0;
  }
}


/* Put N <= 32 bits (Bits must not have bits set at or above N) */
static idx2_Inline void
PutBits(bit_writer* W, u64 Bits, int N)
{
  W->Buf |= Bits << W->NBits;
  int NB = W->NBits + N;
  if (NB >= 64)
  {
    W->Data[W->NWords++] = W->Buf;
    W->Buf = Bits >> (64 - W->NBits); // NBits > 0 here since N <= 32
    NB -= 64;
  }
  W->NBits = NB;
}


static void
Reset(bit_writer* W, i64 MinWords)
{
  if (W->Cap < MinWords)
  {
    free(W->Data);
    W->Cap = Max(MinWords, i64(64));
    W->Data = (u64*)malloc(W->Cap * sizeof(u64));
  }
  W->NWords = 0;
  W->Buf = 0;
  W->NBits = 0;
}


const u8*
WriterData(bit_writer* W)
{
  if (W->NBits > 0)
    W->Data[W->NWords] = W->Buf; // capacity always has one spare word
  return (const u8*)W->Data;
}


void
InitRead(bit_reader* Br, const u8* Begin, const u8* End)
{
  Br->Ptr = Begin;
  Br->End = End;
  Br->Buf = 0;
  Br->NBits = 0;
}


/* Make sure the buffer holds at least 57 bits (zeros are read past the end of the stream) */
static idx2_Inline void
Refill(bit_reader* R)
{
  if (R->Ptr + 8 <= R->End)
  {
    u64 W;
    memcpy(&W, R->Ptr, 8);
    R->Buf |= W << R->NBits; // the extra bits of the partial byte are re-loaded identically later
    int Bytes = (63 - R->NBits) >> 3;
    R->Ptr += Bytes;
    R->NBits += Bytes * 8;
  }
  else
  {
    while (R->NBits <= 56)
    {
      u64 B = R->Ptr < R->End ? *R->Ptr++ : 0;
      R->Buf |= B << R->NBits;
      R->NBits += 8;
    }
  }
}


static idx2_Inline u64
Get(bit_reader* R)
{
  if (R->NBits == 0)
    Refill(R);
  u64 Bit = R->Buf & 1;
  R->Buf >>= 1;
  --R->NBits;
  return Bit;
}


/* Peek at the next N <= 56 bits */
static idx2_Inline u64
Peek(bit_reader* R, int N)
{
  if (R->NBits < N)
    Refill(R);
  return R->Buf & ((u64(1) << N) - 1);
}


static idx2_Inline void
Consume(bit_reader* R, int N)
{
  R->Buf >>= N;
  R->NBits -= N;
}


void
Dealloc(brick_coder_ws* Ws)
{
  Dealloc(&Ws->Vals);
  Dealloc(&Ws->Raster);
  Dealloc(&Ws->Mags);
  Dealloc(&Ws->Signs);
  for (int I = 0; I < 10; ++I)
    Dealloc(&Ws->Ors[I]);
  Dealloc(&Ws->LowPlane);
  for (int I = 0; I < 64; ++I)
  {
    free(Ws->Writers[I].Data);
    Ws->Writers[I] = bit_writer();
  }
}


/* ------------------------------------------------------------------------------------------------
Octree coder
------------------------------------------------------------------------------------------------ */

struct tree_ctx
{
  const subband_tree* T;
  v3i Valid3;
  bool Full;          // all leaves are valid
  u64* Mags;
  u8* Signs;
  u64* Ors[10];       // per depth (Ors[Height] == Mags)
  i8 Group[64];       // relative plane -> writer/reader index
  bit_writer* W;
  bit_reader* R;
  int Low;            // lowest relative plane (decoder)
};


static idx2_Inline bool
NodeExists(const tree_ctx& C, int Depth, int Node)
{
  if (C.Full)
    return true;
  u32 Pos = C.T->LeafPos[i64(Node) * C.T->NodeLeaves[Depth]];
  int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
  return X < C.Valid3.X && Y < C.Valid3.Y && Z < C.Valid3.Z;
}


static void EncChildren(tree_ctx& C, int Depth, int Node, int Ps);

static idx2_Inline void
EncNode(tree_ctx& C, int Depth, int Node, int Ps, bool Implied)
{
  u64 Or = C.Ors[Depth][Node];
  int Sig = Or ? Msb(Or) : -1;
  int B = Ps;
  if (Sig < 0)
  {
    for (; B >= 0; --B)
      Put(&C.W[C.Group[B]], 0);
    return;
  }
  for (; B > Sig; --B)
    Put(&C.W[C.Group[B]], 0);
  if (!Implied)
    Put(&C.W[C.Group[Sig]], 1);
  if (Depth == C.T->Height)
  {
    Put(&C.W[C.Group[Sig]], C.Signs[Node]);
    u64 M = C.Mags[Node];
    for (B = Sig - 1; B >= 0; --B)
      Put(&C.W[C.Group[B]], (M >> B) & 1);
  }
  else
  {
    EncChildren(C, Depth, Node, Sig);
  }
}


/* Children are leaves: emit their bits plane by plane (same stream contents as calling EncNode on
each leaf, since within a plane stream the leaves' bits are in leaf order) */
/* Nibble tables (groups of 4 leaves) for the leaf-level bit-plane coding.
Decoder: index [significance mask (4)][next 8 bits] -> consumed bits | newly significant << 4 |
value bits (bit B of each magnitude) << 8 | signs of the newly significant << 12.
Encoder: index [newly (4) | value bits (4) << 4 | signs (4) << 8] -> bits | count << 8. */
struct leaf_tables
{
  u16 Dec[16][256];
  u16 Enc[4096];
};

static const leaf_tables&
GetLeafTables()
{
  static const leaf_tables* Tables = []()
  {
    leaf_tables* T = new leaf_tables;
    for (int Sg = 0; Sg < 16; ++Sg)
      for (int W = 0; W < 256; ++W)
      {
        int Pos = 0, Newly = 0, Vb = 0, Sn = 0;
        for (int K = 0; K < 4; ++K)
        {
          int Bit = (W >> Pos++) & 1;
          if ((Sg >> K) & 1)
          {
            Vb |= Bit << K;
          }
          else if (Bit)
          {
            Newly |= 1 << K;
            Vb |= 1 << K;
            Sn |= ((W >> Pos++) & 1) << K;
          }
        }
        T->Dec[Sg][W] = u16(Pos | (Newly << 4) | (Vb << 8) | (Sn << 12));
      }
    for (int I = 0; I < 4096; ++I)
    {
      int Newly = I & 15, Vb = (I >> 4) & 15, Sn = (I >> 8) & 15;
      int Bits = 0, N = 0;
      for (int K = 0; K < 4; ++K)
      {
        Bits |= ((Vb >> K) & 1) << N++;
        if ((Newly >> K) & 1)
          Bits |= ((Sn >> K) & 1) << N++;
      }
      T->Enc[I] = u16(Bits | (N << 8));
    }
    return T;
  }();
  return *Tables;
}


static void
EncLeafGroup(tree_ctx& C, int Depth, int Node, int Ps)
{
  int Nc = C.T->NChildren[Depth];
  int C0 = Node * Nc;
  int Idx[8], Ne = 0;
  for (int I = 0; I < Nc; ++I)
    if (C.Full || NodeExists(C, Depth + 1, C0 + I))
      Idx[Ne++] = C0 + I;
  u64 M[8];
  u32 SignMask = 0;
  for (int K = 0; K < Ne; ++K)
  {
    M[K] = C.Mags[Idx[K]];
    SignMask |= u32(C.Signs[Idx[K]]) << K;
  }
  /* At plane B, the first bit of every leaf is bit B of its magnitude: a refinement bit if the
  leaf is already significant, otherwise its significance. A newly significant leaf is followed by
  its sign. At plane Ps the significance of the last leaf is implied if no earlier leaf is
  significant (some child must be, since the parent became significant at Ps). */
  u32 Sig = 0;
  const u32 EarlierMask = (u32(1) << (Ne - 1)) - 1;
  const leaf_tables& LeafTabs = GetLeafTables();
  for (int B = Ps; B >= 0; --B)
  {
    u32 BVec = 0;
    for (int K = 0; K < Ne; ++K)
      BVec |= u32((M[K] >> B) & 1) << K;
    u32 Newly = BVec & ~Sig;
    Sig |= BVec;
    bit_writer* W = &C.W[C.Group[B]];
    if (!Newly)
    {
      PutBits(W, BVec, Ne);
      continue;
    }
    bool Implied = (B == Ps) && !(BVec & EarlierMask);
    if (!Implied && (Ne == 8 || Ne == 4))
    {
      const u16* Enc = LeafTabs.Enc;
      u32 E0 = Enc[(Newly & 15) | ((BVec & 15) << 4) | ((SignMask & 15) << 8)];
      u64 Chunk = E0 & 255;
      int Nb = E0 >> 8;
      if (Ne == 8)
      {
        u32 E1 = Enc[((Newly >> 4) & 15) | (((BVec >> 4) & 15) << 4) | (((SignMask >> 4) & 15) << 8)];
        Chunk |= u64(E1 & 255) << Nb;
        Nb += E1 >> 8;
      }
      PutBits(W, Chunk, Nb);
      continue;
    }
    u64 Chunk = 0;
    int Nb = 0;
    for (int K = 0; K < Ne; ++K)
    {
      if (!(Implied && K == Ne - 1))
      {
        Chunk |= u64((BVec >> K) & 1) << Nb;
        ++Nb;
      }
      if ((Newly >> K) & 1)
      {
        Chunk |= u64((SignMask >> K) & 1) << Nb;
        ++Nb;
      }
    }
    PutBits(W, Chunk, Nb);
  }
}


static void
EncChildren(tree_ctx& C, int Depth, int Node, int Ps)
{
  if (Depth + 1 == C.T->Height)
  {
    EncLeafGroup(C, Depth, Node, Ps);
    return;
  }
  int Nc = C.T->NChildren[Depth];
  int C0 = Node * Nc;
  int Last = Nc - 1;
  if (!C.Full)
  {
    Last = -1;
    for (int I = 0; I < Nc; ++I)
      if (NodeExists(C, Depth + 1, C0 + I))
        Last = I;
  }
  bool AnySig = false;
  for (int I = 0; I <= Last; ++I)
  {
    if (!C.Full && !NodeExists(C, Depth + 1, C0 + I))
      continue;
    u64 Or = C.Ors[Depth + 1][C0 + I];
    bool Implied = (I == Last) && !AnySig;
    idx2_Assert(!Implied || (Or && Msb(Or) == Ps));
    EncNode(C, Depth + 1, C0 + I, Ps, Implied);
    AnySig = AnySig || (Or && Msb(Or) == Ps);
  }
}


#if defined(IDX2_CODER_STATS)
/* Bit statistics with candidate contexts, to estimate what adaptive entropy coding would gain.
Mirrors the bits emitted by EncNode (same order, same implied bits). */
struct coder_stats
{
  u64 Sig[10][4][3][2]; // [depth][min(Ps - B, 3)][min(#earlier siblings significant at >= B, 2)][bit]
  u64 Sign[3][2];       // [previous significant sibling: none/+/-][bit]
  u64 Ref[2][2];        // [first refinement][bit]
  u64 Implied = 0;
};
coder_stats CoderStats_ = {};

static void
StatsNode(tree_ctx& C, int Depth, int Node, int Ps, bool Implied, const int* SibSig, int NSib, int PrevSign)
{
  u64 Or = C.Ors[Depth][Node];
  int Sig = Or ? Msb(Or) : -1;
  int Lo = Sig < 0 ? 0 : Sig;
  for (int B = Ps; B >= Lo; --B)
  {
    int Bit = (B == Sig);
    if (Implied && B == Ps)
    {
      ++CoderStats_.Implied;
      continue;
    }
    int NS = 0;
    for (int K = 0; K < NSib; ++K)
      NS += SibSig[K] >= B;
    ++CoderStats_.Sig[Depth][Min(Ps - B, 3)][Min(NS, 2)][Bit];
  }
  if (Sig < 0)
    return;
  if (Depth == C.T->Height)
  {
    ++CoderStats_.Sign[PrevSign][C.Signs[Node]];
    for (int B = Sig - 1; B >= 0; --B)
      ++CoderStats_.Ref[B == Sig - 1][(C.Mags[Node] >> B) & 1];
    return;
  }
  int Nc = C.T->NChildren[Depth];
  int C0 = Node * Nc;
  int Last = -1;
  for (int I = 0; I < Nc; ++I)
    if (NodeExists(C, Depth + 1, C0 + I))
      Last = I;
  bool AnySig = false;
  int Sibs[8], NS = 0, PS = 0;
  for (int I = 0; I <= Last; ++I)
  {
    if (!NodeExists(C, Depth + 1, C0 + I))
      continue;
    u64 COr = C.Ors[Depth + 1][C0 + I];
    int CSig = COr ? Msb(COr) : -1;
    bool CImplied = (I == Last) && !AnySig;
    StatsNode(C, Depth + 1, C0 + I, Sig, CImplied, Sibs, NS, PS);
    Sibs[NS++] = CSig;
    if (CSig >= 0 && Depth + 1 == C.T->Height)
      PS = C.Signs[C0 + I] ? 2 : 1;
    AnySig = AnySig || (CSig == Sig);
  }
}

static f64
Entropy2(u64 N0, u64 N1)
{
  f64 N = f64(N0 + N1);
  if (N0 == 0 || N1 == 0)
    return 0;
  f64 P = N0 / N;
  return -N * (P * log2(P) + (1 - P) * log2(1 - P));
}

void
PrintCoderStats()
{
  const coder_stats& S = CoderStats_;
  f64 RawSig = 0, HSig = 0, HSigDepth = 0;
  for (int D = 0; D < 10; ++D)
  {
    u64 D0 = 0, D1 = 0;
    for (int A = 0; A < 4; ++A)
      for (int B = 0; B < 3; ++B)
      {
        RawSig += f64(S.Sig[D][A][B][0] + S.Sig[D][A][B][1]);
        HSig += Entropy2(S.Sig[D][A][B][0], S.Sig[D][A][B][1]);
        D0 += S.Sig[D][A][B][0];
        D1 += S.Sig[D][A][B][1];
      }
    HSigDepth += Entropy2(D0, D1);
    if (D0 + D1)
      printf("stats: depth %d sig bits %llu p1 %.3f\n", D, (unsigned long long)(D0 + D1), f64(D1) / (D0 + D1));
  }
  f64 RawSign = f64(S.Sign[0][0] + S.Sign[0][1] + S.Sign[1][0] + S.Sign[1][1] + S.Sign[2][0] + S.Sign[2][1]);
  f64 HSign = Entropy2(S.Sign[0][0], S.Sign[0][1]) + Entropy2(S.Sign[1][0], S.Sign[1][1]) + Entropy2(S.Sign[2][0], S.Sign[2][1]);
  f64 RawRef = f64(S.Ref[0][0] + S.Ref[0][1] + S.Ref[1][0] + S.Ref[1][1]);
  f64 HRef = Entropy2(S.Ref[0][0], S.Ref[0][1]) + Entropy2(S.Ref[1][0], S.Ref[1][1]);
  f64 Raw = RawSig + RawSign + RawRef;
  printf("stats: raw bits sig %.0f (%.1f%%) sign %.0f (%.1f%%) ref %.0f (%.1f%%) implied %llu\n", RawSig,
         100 * RawSig / Raw, RawSign, 100 * RawSign / Raw, RawRef, 100 * RawRef / Raw,
         (unsigned long long)S.Implied);
  printf("stats: ideal sig (depth ctx) %.0f (full ctx) %.0f; sign %.0f; ref %.0f; total %.0f vs raw %.0f (%.1f%% saved)\n",
         HSigDepth, HSig, HSign, HRef, HSig + HSign + HRef, Raw, 100 * (1 - (HSig + HSign + HRef) / Raw));
}
#else
void
PrintCoderStats()
{
}
#endif


subband_code
EncodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, int Cut, int Bpc,
                  f64 Rounding)
{
  subband_code Res;
  const int N = T.NLeaves;
  const f64* Vals = Begin(Ws->Vals);
  f64 MaxAbs = 0;
  for (int I = 0; I < N; ++I)
    MaxAbs = Max(MaxAbs, fabs(Vals[I]));
  if (!(MaxAbs > 0))
    return Res;
  int E;
  frexp(MaxAbs + Rounding * ldexp(1.0, Cut), &E); // the quantizer rounds |v| / step + Rounding down
  int TopAbs = E - 1;
  if (TopAbs < Cut)
    return Res;
  int CutAbs = Max(Cut, TopAbs - 61);
  int P = TopAbs - CutAbs;

  /* quantize */
  Resize(&Ws->Mags, N);
  Resize(&Ws->Signs, N);
  u64* Mags = &Ws->Mags[0];
  u8* Signs = &Ws->Signs[0];
  f64 Scale = ldexp(1.0, -CutAbs);
  for (int I = 0; I < N; ++I)
  { // magnitudes are < 2^62: the signed conversion is exact and much faster than the unsigned one
    f64 V = Vals[I];
    Mags[I] = u64(i64(fabs(V) * Scale + Rounding));
    Signs[I] = V < 0;
  }

  /* OR tree */
  tree_ctx C;
  C.T = &T;
  C.Valid3 = Valid3;
  C.Full = Valid3 == T.Dims3;
  C.Mags = Mags;
  C.Signs = Signs;
  C.Ors[T.Height] = Mags;
  for (int Dp = T.Height - 1; Dp >= 0; --Dp)
  {
    int NNodes = N / T.NodeLeaves[Dp];
    int Nc = T.NChildren[Dp];
    Resize(&Ws->Ors[Dp], NNodes);
    u64* Dst = &Ws->Ors[Dp][0];
    const u64* Src = C.Ors[Dp + 1];
    for (int J = 0; J < NNodes; ++J)
    {
      u64 O = 0;
      for (int K = 0; K < Nc; ++K)
        O |= Src[J * Nc + K];
      Dst[J] = O;
    }
    C.Ors[Dp] = Dst;
  }
  idx2_Assert(Msb(C.Ors[0][0]) == P);

  /* plane groups */
  i16 TopKey = PlaneKey(TopAbs, Bpc);
  i16 LowKey = PlaneKey(CutAbs, Bpc);
  int NGroups = TopKey - LowKey + 1;
  idx2_Assert(NGroups <= 64);
  for (int B = 0; B <= P; ++B)
    C.Group[B] = i8(TopKey - PlaneKey(CutAbs + B, Bpc));
  /* worst case: every node emits (planes in group + 1) bits in each group */
  i64 NNodesTotal = 0;
  for (int Dp = 0; Dp <= T.Height; ++Dp)
    NNodesTotal += N / T.NodeLeaves[Dp];
  i64 MaxWords = (NNodesTotal * (Min(Bpc, P + 1) + 1) + 63) / 64 + 2;
  for (int G = 0; G < NGroups; ++G)
    Reset(&Ws->Writers[G], MaxWords);
  C.W = Ws->Writers;

  /* depth-first traversal */
  if (T.Height == 0)
  {
    Put(&C.W[C.Group[P]], Signs[0]);
    for (int B = P - 1; B >= 0; --B)
      Put(&C.W[C.Group[B]], (Mags[0] >> B) & 1);
  }
  else
  {
    EncChildren(C, 0, 0, P);
#if defined(IDX2_CODER_STATS)
    StatsNode(C, 0, 0, P, true, nullptr, 0, 0);
#endif
  }

  Res.Empty = false;
  Res.TopAbs = i16(TopAbs);
  Res.CutAbs = i16(CutAbs);
  Res.NGroups = NGroups;
  Res.TopKey = TopKey;
  return Res;
}


static void DecChildren(tree_ctx& C, int Depth, int Node, int Ps);

static idx2_Inline int
DecNode(tree_ctx& C, int Depth, int Node, int Ps, bool Implied)
{
  int Sig = -1;
  for (int B = Ps; B >= C.Low; --B)
  {
    u64 Bit = (Implied && B == Ps) ? 1 : Get(&C.R[C.Group[B]]);
    if (Bit)
    {
      Sig = B;
      break;
    }
  }
  if (Sig < 0)
    return -1;
  if (Depth == C.T->Height)
  {
    C.Signs[Node] = u8(Get(&C.R[C.Group[Sig]]));
    u64 M = u64(1) << Sig;
    for (int B = Sig - 1; B >= C.Low; --B)
      M |= Get(&C.R[C.Group[B]]) << B;
    C.Mags[Node] = M;
  }
  else
  {
    DecChildren(C, Depth, Node, Sig);
  }
  return Sig;
}


static void
DecLeafGroup(tree_ctx& C, int Depth, int Node, int Ps)
{
  int Nc = C.T->NChildren[Depth];
  int C0 = Node * Nc;
  int Idx[8], Ne = 0;
  for (int I = 0; I < Nc; ++I)
    if (C.Full || NodeExists(C, Depth + 1, C0 + I))
      Idx[Ne++] = C0 + I;
  u64 M[8] = {};
  u32 Sig = 0, SignMask = 0;
  const u32 All = (u32(1) << Ne) - 1;
  const leaf_tables& Tabs = GetLeafTables();
  for (int B = Ps; B >= C.Low; --B)
  {
    bit_reader* R = &C.R[C.Group[B]];
    if (B < Ps)
    {
      if (Ne == 8 || Ne == 4)
      { // table-driven: two nibbles of 4 leaves
        u64 W = Peek(R, 16);
        u32 E0 = Tabs.Dec[Sig & 15][W & 255];
        int C0n = E0 & 15;
        u32 Newly = (E0 >> 4) & 15, Vb = (E0 >> 8) & 15, Sn = E0 >> 12;
        int Used = C0n;
        if (Ne == 8)
        {
          u32 E1 = Tabs.Dec[(Sig >> 4) & 15][(W >> C0n) & 255];
          Used += E1 & 15;
          Newly |= ((E1 >> 4) & 15) << 4;
          Vb |= ((E1 >> 8) & 15) << 4;
          Sn |= (E1 >> 12) << 4;
        }
        Consume(R, Used);
        Sig |= Newly;
        SignMask |= Sn;
        for (int K = 0; K < Ne; ++K)
          M[K] |= u64((Vb >> K) & 1) << B;
        continue;
      }
      // fast path: no leaf becomes significant in this plane -> exactly Ne bits
      u32 W = u32(Peek(R, Ne));
      if ((W & ~Sig & All) == 0)
      {
        Consume(R, Ne);
        for (int K = 0; K < Ne; ++K)
          M[K] |= u64((W >> K) & 1) << B;
        continue;
      }
    }
    bool AnySig = false;
    for (int K = 0; K < Ne; ++K)
    {
      if ((Sig >> K) & 1)
      {
        M[K] |= Get(R) << B;
      }
      else
      {
        u64 Bit = (B == Ps && K == Ne - 1 && !AnySig) ? 1 : Get(R);
        if (Bit)
        {
          Sig |= u32(1) << K;
          M[K] = u64(1) << B;
          SignMask |= u32(Get(R)) << K;
          AnySig = true;
        }
      }
    }
  }
  for (int K = 0; K < Ne; ++K)
  {
    C.Mags[Idx[K]] = M[K];
    C.Signs[Idx[K]] = u8((SignMask >> K) & 1);
  }
}


static void
DecChildren(tree_ctx& C, int Depth, int Node, int Ps)
{
  if (Depth + 1 == C.T->Height)
  {
    DecLeafGroup(C, Depth, Node, Ps);
    return;
  }
  int Nc = C.T->NChildren[Depth];
  int C0 = Node * Nc;
  int Last = Nc - 1;
  if (!C.Full)
  {
    Last = -1;
    for (int I = 0; I < Nc; ++I)
      if (NodeExists(C, Depth + 1, C0 + I))
        Last = I;
  }
  bool AnySig = false;
  for (int I = 0; I <= Last; ++I)
  {
    if (!C.Full && !NodeExists(C, Depth + 1, C0 + I))
      continue;
    bool Implied = (I == Last) && !AnySig;
    int Sig = DecNode(C, Depth + 1, C0 + I, Ps, Implied);
    AnySig = AnySig || (Sig == Ps);
  }
}


u64 DecCyc_[4] = {};
void
PrintDecCycles()
{
  printf("deccyc: setup %.3g dfs %.3g deq %.3g (Gcycles)\n", DecCyc_[0] * 1e-9, DecCyc_[1] * 1e-9, DecCyc_[2] * 1e-9);
}

void
DecodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, i16 TopAbs,
                  i16 CutAbs, i16 LowAbs, int Bpc, f64 RecOffset, f64 Rounding)
{
  u64 Cy0 = __rdtsc();
  const int N = T.NLeaves;
  Resize(&Ws->Vals, N);
  f64* Vals = &Ws->Vals[0];
  if (LowAbs > TopAbs)
  {
    memset(Vals, 0, sizeof(f64) * N);
    return;
  }
  Resize(&Ws->Mags, N);
  Resize(&Ws->Signs, N);
  u64* Mags = &Ws->Mags[0];
  memset(Mags, 0, sizeof(u64) * N);
  int P = TopAbs - CutAbs;
  int Low = LowAbs - CutAbs;
  idx2_Assert(Low >= 0);

  tree_ctx C;
  C.T = &T;
  C.Valid3 = Valid3;
  C.Full = Valid3 == T.Dims3;
  C.Mags = Mags;
  C.Signs = &Ws->Signs[0];
  C.Low = Low;
  C.R = Ws->Readers;
  i16 TopKey = PlaneKey(TopAbs, Bpc);
  for (int B = Low; B <= P; ++B)
    C.Group[B] = i8(TopKey - PlaneKey(CutAbs + B, Bpc));

  u64 Cy1 = __rdtsc();
  DecCyc_[0] += Cy1 - Cy0;
  if (T.Height == 0)
  {
    C.Signs[0] = u8(Get(&C.R[C.Group[P]]));
    u64 M = u64(1) << P;
    for (int B = P - 1; B >= Low; --B)
      M |= Get(&C.R[C.Group[B]]) << B;
    Mags[0] = M;
  }
  else
  {
    DecChildren(C, 0, 0, P);
  }

  u64 Cy2 = __rdtsc();
  DecCyc_[1] += Cy2 - Cy1;
  /* dequantize */
  f64 Scale = ldexp(1.0, CutAbs);
  f64 Bias = RecOffset * f64(u64(1) << Low) - Rounding;
  const u8* Signs = C.Signs;
  if (P < 52)
  { // magnitudes < 2^52: convert with the 2^52 magic number (vectorizable, no int64->double op)
    for (int I = 0; I < N; ++I)
    {
      u64 M = Mags[I];
      u64 Bits = M | 0x4330000000000000ull;
      f64 D;
      memcpy(&D, &Bits, 8);
      f64 V = (D - 4503599627370496.0 + Bias) * Scale;
      u64 Vb;
      memcpy(&Vb, &V, 8);
      Vb ^= u64(Signs[I]) << 63;
      Vb &= u64(0) - u64(M != 0);
      memcpy(&Vals[I], &Vb, 8);
    }
  }
  else
  {
    for (int I = 0; I < N; ++I)
    { // magnitudes are < 2^62: the signed conversion is exact and much faster than the unsigned one
      i64 M = i64(Mags[I]);
      f64 V = M ? (f64(M) + Bias) * Scale : 0.0;
      Vals[I] = Signs[I] ? -V : V;
    }
  }
  DecCyc_[2] += __rdtsc() - Cy2;
}


} // namespace idx2
