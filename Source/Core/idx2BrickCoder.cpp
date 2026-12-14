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
#include <array>
#include <stdio.h>
#include <map>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#include <string.h>
#include <filesystem>
#include <memory>
#include <string>
#include "idx2Container12.h"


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


/* Boundary extension of the lifting steps: the missing neighbor is extrapolated (quadratic) from the in-range
samples of the same parity (linear on lines of 4-5 samples, constant below). Perfectly invertible: a lifting step
only reads samples of the other parity. */

/* Extrapolate the value at position -1 from positions 1, 3, 5 (X1 points to position 1) */
template <typename Real> static idx2_Inline Real
ExtLeft(const Real* X1, i64 St, int N)
{
  if (N >= 6)
    return 3 * X1[0] - 3 * X1[2 * St] + X1[4 * St];
  if (N >= 4)
    return 2 * X1[0] - X1[2 * St];
  return X1[0];
}


/* Extrapolate the value at position N from positions N-2, N-4, N-6 (Xm points to N-2) */
template <typename Real> static idx2_Inline Real
ExtRight(const Real* Xm, i64 St, int N)
{
  if (N >= 6)
    return 3 * Xm[0] - 3 * Xm[-2 * St] + Xm[-4 * St];
  if (N >= 4)
    return 2 * Xm[0] - Xm[-2 * St];
  return Xm[0];
}


/* One lifting step on row I of a set of lines: X[I] += Coef * (X[I - 1] + X[I + 1]) (extended at the boundaries).
Each line has N samples at stride St (elements); the lines are enumerated by an inner (vector) index A in [0, Na)
with stride Sa. */
template <typename Real> static idx2_Inline void
StepRow(Real* idx2_Restrict P, int N, i64 St, int Na, i64 Sa, int I, f64 CoefD)
{
  const Real Coef = Real(CoefD);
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
        Real L = I > 0 ? Xa[-St] : ExtLeft(P + St + A * Sa, St, N);
        Real R = I + 1 < N ? Xa[St] : ExtRight(P + (N - 2) * St + A * Sa, St, N);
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
FusedLift(bool Forward, Real* P, int N, i64 St, int Na, i64 Sa)
{
  constexpr int Lag = 6;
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


/* CDF 9/7 lifting of a set of lines (long lines: the fused sweep) */
template <typename Real> static void
LiftLines(bool Forward, Real* P, int N, i64 St, int Na, i64 Sa)
{
  if (N < 2 || Na <= 0)
    return;
  if (N >= 16)
  {
    FusedLift(Forward, P, N, St, Na, Sa);
    return;
  }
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
UseF32Transform(f64 Tolerance, f64 Range, bool F64Input, bool Centered)
{
  if (F64Input && !Centered) // (float64 data not centered: always in f64)
    return false;
  const int S = F64Input ? 12 : Centered ? 16 : 15;
  return Range > 0 && Tolerance >= ldexp(Range, -S);
}


static constexpr int LanesX_ = 32;  // lines lifted together along X (transposed into a buffer)
static constexpr int TileYZ_ = 256; // samples along X per tile of the lines along Y or Z


/* ExtLeft/ExtRight on a half line that holds the samples of one parity at stride S: H[0] is the
sample next to the boundary, H[-+S] the next one of the same parity, ... (same arithmetic) */
template <typename Real> static idx2_Inline Real
ExtLeftS(const Real* H, i64 S, int N)
{
  if (N >= 6)
    return 3 * H[0] - 3 * H[S] + H[2 * S];
  if (N >= 4)
    return 2 * H[0] - H[S];
  return H[0];
}


template <typename Real> static idx2_Inline Real
ExtRightS(const Real* H, i64 S, int N)
{
  if (N >= 6)
    return 3 * H[0] - 3 * H[-S] + H[-2 * S];
  if (N >= 4)
    return 2 * H[0] - H[-S];
  return H[0];
}


template <typename Real> static idx2_Inline Real
ExtLeftH(const Real* H, int N)
{
  return ExtLeftS(H, 1, N);
}


template <typename Real> static idx2_Inline Real
ExtRightH(const Real* H, int J, int N)
{
  return ExtRightS(H + J, 1, N);
}


/* One lifting step of a line of N samples split into its even (E, (N + 1) / 2) and odd (O, N / 2)
samples: the targets of the given parity get Coef * (left + right neighbor). Same arithmetic and
boundary extension as StepRow, but on contiguous arrays (vectorizes without shuffles). */
template <typename Real> static idx2_Inline void
StepEO(Real* idx2_Restrict E, Real* idx2_Restrict O, int N, int Parity, f64 CoefD)
{
  const Real Coef = Real(CoefD);
  const int NE = (N + 1) / 2, NO = N / 2;
  if (Parity)
  { // odd target 2k+1: neighbors E[k], E[k+1]
    const int NI = Min(NO, NE - 1);
    for (int K = 0; K < NI; ++K)
      O[K] += Coef * (E[K] + E[K + 1]);
    if (NO == NE) // N even: the last odd sample has no right neighbor
      O[NO - 1] += Coef * (E[NO - 1] + ExtRightH(E, NE - 1, N));
  }
  else
  { // even target 2k: neighbors O[k-1], O[k]
    E[0] += Coef * (ExtLeftH(O, N) + (NO > 0 ? O[0] : ExtRightH(O, NO - 1, N)));
    for (int K = 1; K < NO; ++K)
      E[K] += Coef * (O[K - 1] + O[K]);
    if (NE > NO && NE > 1) // N odd: the last even sample has no right neighbor
      E[NE - 1] += Coef * (O[NE - 2] + ExtRightH(O, NO - 1, N));
  }
}

template <typename Real> static idx2_Inline void
ScaleEO(Real* idx2_Restrict E, Real* idx2_Restrict O, int N, f64 EvenScale, f64 OddScale)
{
  const Real Se = Real(EvenScale), So = Real(OddScale);
  const int NE = (N + 1) / 2, NO = N / 2;
  for (int K = 0; K < NE; ++K)
    E[K] *= Se;
  for (int K = 0; K < NO; ++K)
    O[K] *= So;
}


/* All the CDF 9/7 lifting steps on the even (E) and odd (O) halves of a line of N samples */
template <typename Real> static idx2_Inline void
LiftEO(bool Forward, Real* idx2_Restrict E, Real* idx2_Restrict O, int N)
{
  if (Forward)
  {
    StepEO(E, O, N, 1, Alpha97_);
    StepEO(E, O, N, 0, Beta97_);
    StepEO(E, O, N, 1, Gamma97_);
    StepEO(E, O, N, 0, Delta97_);
    ScaleEO(E, O, N, 1.0 / K97_, K97_);
  }
  else
  {
    ScaleEO(E, O, N, K97_, 1.0 / K97_);
    StepEO(E, O, N, 0, -Delta97_);
    StepEO(E, O, N, 1, -Gamma97_);
    StepEO(E, O, N, 0, -Beta97_);
    StepEO(E, O, N, 1, -Alpha97_);
  }
}


/* Lift one contiguous line of N (>= 2) samples (CDF 9/7): split it into even and odd samples, lift
the halves, merge them back. Results are identical to LiftLines. */
template <typename Real> static void
LiftRowEO(bool Forward, Real* idx2_Restrict X, int N, Real* idx2_Restrict E, Real* idx2_Restrict O)
{
  const int NE = (N + 1) / 2, NO = N / 2;
  for (int K = 0; K < NO; ++K)
  {
    E[K] = X[2 * K];
    O[K] = X[2 * K + 1];
  }
  if (NE > NO)
    E[NE - 1] = X[N - 1];
  LiftEO(Forward, E, O, N);
  for (int K = 0; K < NO; ++K)
  {
    X[2 * K] = E[K];
    X[2 * K + 1] = O[K];
  }
  if (NE > NO)
    X[N - 1] = E[NE - 1];
}


/* Lines along X of one Z plane of the lattice. Contiguous lines are lifted one at a time on their even/odd halves;
otherwise groups of lines are transposed into a small buffer so the lifting vectorizes. */
template <typename Real> static void
LiftPlaneX(bool Forward, Real* Plane, const v3i& n3, i64 Sx, i64 Sy)
{
  int N = n3.X;
  if (Sx == 1 && N >= 2)
  {
    static thread_local std::vector<Real> EOBuf;
    if (i64(EOBuf.size()) < i64(N) + 2)
      EOBuf.resize(i64(N) + 2);
    Real* E = EOBuf.data();
    Real* O = E + (N + 1) / 2;
    for (int Y = 0; Y < n3.Y; ++Y)
      LiftRowEO(Forward, Plane + Y * Sy, N, E, O);
    return;
  }
  const int Lanes = LanesX_;
  static thread_local std::vector<Real> TBufL;
  if (i64(TBufL.size()) < i64(N) * Lanes)
    TBufL.resize(i64(N) * Lanes);
  Real* T = TBufL.data();
  for (int Y0 = 0; Y0 < n3.Y; Y0 += Lanes)
  {
    int Nl = Min(Lanes, n3.Y - Y0);
    Real* P = Plane + Y0 * Sy;
    for (int L = 0; L < Nl; ++L)
      for (int I = 0; I < N; ++I)
        T[I * Lanes + L] = P[L * Sy + I * Sx];
    for (int L = Nl; L < Lanes; ++L) // unused lanes: keep them finite (no NaN/denormal slowdowns)
      for (int I = 0; I < N; ++I)
        T[I * Lanes + L] = 0;
    LiftLines(Forward, T, N, Lanes, Lanes, 1);
    for (int L = 0; L < Nl; ++L)
      for (int I = 0; I < N; ++I)
        P[L * Sy + I * Sx] = T[I * Lanes + L];
  }
}


static constexpr int ZChunkBytes_ = 32768; // rows lifted together along Z


/* Lines along Y of one Z plane of the lattice, vector over X (tiles of X keep the working set in
cache) */
template <typename Real> static void
LiftPlaneY(bool Forward, Real* Plane, const v3i& n3, i64 Sx, i64 Sy)
{
  const int Tile = TileYZ_;
  for (int X0 = 0; X0 < n3.X; X0 += Tile)
    LiftLines(Forward, Plane + X0 * Sx, n3.Y, Sy, Min(Tile, n3.X - X0), Sx);
}


/* Lift along X and Y plane by plane (forward: X then Y; inverse: Y then X), so each plane is still in
cache for its second axis: one sweep over memory and one parallel region instead of two (the
result is the same as two LiftAxis calls) */
template <typename Real> static void
LiftAxesXY(bool Forward, Real* Base, const v3i& N3, const v3i& Valid3, int S)
{
  v3i n3((Valid3.X + S - 1) / S, (Valid3.Y + S - 1) / S, (Valid3.Z + S - 1) / S);
  i64 Sx = S, Sy = i64(N3.X) * S, Sz = i64(N3.X) * N3.Y * S;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Z > 1)
  for (int Z = 0; Z < n3.Z; ++Z)
  {
    Real* Plane = Base + Z * Sz;
    if (Forward)
    {
      LiftPlaneX(true, Plane, n3, Sx, Sy);
      LiftPlaneY(true, Plane, n3, Sx, Sy);
    }
    else
    {
      LiftPlaneY(false, Plane, n3, Sx, Sy);
      LiftPlaneX(false, Plane, n3, Sx, Sy);
    }
  }
}


/* Lift along axis D, on the lattice with stride S, restricted to the valid region */
template <typename Real> static void
LiftAxis(bool Forward, Real* Base, const v3i& N3, const v3i& Valid3, int S, int D)
{
  v3i n3((Valid3.X + S - 1) / S, (Valid3.Y + S - 1) / S, (Valid3.Z + S - 1) / S);
  i64 Sx = S, Sy = i64(N3.X) * S, Sz = i64(N3.X) * N3.Y * S;
  if (D == 0)
  {
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Z > 1)
    for (int Z = 0; Z < n3.Z; ++Z)
      LiftPlaneX(Forward, Base + Z * Sz, n3, Sx, Sy);
  }
  else if (D == 1)
  {
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Z > 1)
    for (int Z = 0; Z < n3.Z; ++Z)
      LiftPlaneY(Forward, Base + Z * Sz, n3, Sx, Sy);
  }
  else if (Sx == 1 && n3.X == N3.X)
  { // lines along Z, vector over whole X rows: a chunk of consecutive rows of a plane is contiguous,
    // so every lifting step streams long runs of memory (short runs one plane apart thrash DRAM
    // banks when planes are a power of two bytes apart)
    const int Ky = Max(1, Min(n3.Y, int(ZChunkBytes_ / (i64(n3.X) * i64(sizeof(Real))))));
    const int NC = (n3.Y + Ky - 1) / Ky;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && NC > 1)
    for (int C = 0; C < NC; ++C)
    {
      int Y0 = C * Ky, Y1 = Min(n3.Y, Y0 + Ky);
      LiftLines(Forward, Base + Y0 * Sy, n3.Z, Sz, (Y1 - Y0) * n3.X, 1);
    }
  }
  else
  { // lines along Z, vector over X
    const int Tile = TileYZ_;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Y > 1)
    for (int Y = 0; Y < n3.Y; ++Y)
      for (int X0 = 0; X0 < n3.X; X0 += Tile)
        LiftLines(Forward, Base + Y * Sy + X0 * Sx, n3.Z, Sz, Min(Tile, n3.X - X0), Sx);
  }
}


template <typename Real> static void
ForwardBrickLiftT(volume* Vol, const v3i& Valid3, int NPasses, int AxisMask)
{
  v3i N3 = Dims(*Vol);
  Real* Base = (Real*)Vol->Buffer.Data;
  for (int K = 0; K < NPasses; ++K)
  {
    int S = 1 << K;
    bool DoX = N3.X > 1 && (AxisMask & 1), DoY = N3.Y > 1 && (AxisMask & 2);
    if (DoX && DoY)
      LiftAxesXY(true, Base, N3, Valid3, S);
    else
    {
      if (DoX)
        LiftAxis(true, Base, N3, Valid3, S, 0);
      if (DoY)
        LiftAxis(true, Base, N3, Valid3, S, 1);
    }
    if (N3.Z > 1 && (AxisMask & 4))
      LiftAxis(true, Base, N3, Valid3, S, 2);
  }
}


void
ForwardBrickLift(volume* Vol, const v3i& Valid3, int NPasses, int AxisMask)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    ForwardBrickLiftT<f32>(Vol, Valid3, NPasses, AxisMask);
  else
    ForwardBrickLiftT<f64>(Vol, Valid3, NPasses, AxisMask);
}


template <typename Real> static void
InverseBrickLiftT(volume* Vol, const v3i& Valid3, int NPasses, int AxisMask)
{
  v3i N3 = Dims(*Vol);
  Real* Base = (Real*)Vol->Buffer.Data;
  for (int K = NPasses - 1; K >= 0; --K)
  {
    int S = 1 << K;
    if (N3.Z > 1 && (AxisMask & 4))
      LiftAxis(false, Base, N3, Valid3, S, 2);
    bool DoX = N3.X > 1 && (AxisMask & 1), DoY = N3.Y > 1 && (AxisMask & 2);
    if (DoX && DoY)
      LiftAxesXY(false, Base, N3, Valid3, S);
    else
    {
      if (DoY)
        LiftAxis(false, Base, N3, Valid3, S, 1);
      if (DoX)
        LiftAxis(false, Base, N3, Valid3, S, 0);
    }
  }
}


void
InverseBrickLift(volume* Vol, const v3i& Valid3, int NPasses, int AxisMask)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    InverseBrickLiftT<f32>(Vol, Valid3, NPasses, AxisMask);
  else
    InverseBrickLiftT<f64>(Vol, Valid3, NPasses, AxisMask);
}


/* (InverseBrickLiftT on boxes: the same order, Z then Y and X plane by plane, and the same line kernels: LiftLines along
Z in tiles of X, LiftPlaneY, LiftPlaneX, on the box's lines instead of the lattice's) */
template <typename Real> static void
InverseBrickLiftBoxesT(volume* Vol, int NPasses, int AxisMask, const int (*Lo)[3], const int (*Hi)[3])
{
  const v3i N3 = Dims(*Vol);
  Real* Base = (Real*)Vol->Buffer.Data;
  for (int K = NPasses - 1; K >= 0; --K)
  {
    const int *L = Lo[K], *H = Hi[K];
    if (H[0] < L[0] || H[1] < L[1] || H[2] < L[2])
      continue;
    const i64 S = i64(1) << K, Sx = S, Sy = i64(N3.X) * S, Sz = i64(N3.X) * N3.Y * S;
    const v3i n3(H[0] - L[0] + 1, H[1] - L[1] + 1, H[2] - L[2] + 1);
    Real* B = Base + L[0] * Sx + L[1] * Sy + L[2] * Sz;
    if (N3.Z > 1 && (AxisMask & 4))
    {
      const int Tile = TileYZ_;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Y > 1)
      for (int Y = 0; Y < n3.Y; ++Y)
        for (int X0 = 0; X0 < n3.X; X0 += Tile)
          LiftLines(false, B + Y * Sy + X0 * Sx, n3.Z, Sz, Min(Tile, n3.X - X0), Sx);
    }
    const bool DoX = N3.X > 1 && (AxisMask & 1), DoY = N3.Y > 1 && (AxisMask & 2);
    if (!DoX && !DoY)
      continue;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Z > 1)
    for (int Z = 0; Z < n3.Z; ++Z)
    {
      Real* Plane = B + Z * Sz;
      if (DoY)
        LiftPlaneY(false, Plane, n3, Sx, Sy);
      if (DoX)
        LiftPlaneX(false, Plane, n3, Sx, Sy);
    }
  }
}


void
InverseBrickLiftBoxes(volume* Vol, int NPasses, int AxisMask, const int (*Lo)[3], const int (*Hi)[3])
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    InverseBrickLiftBoxesT<f32>(Vol, NPasses, AxisMask, Lo, Hi);
  else
    InverseBrickLiftBoxesT<f64>(Vol, NPasses, AxisMask, Lo, Hi);
}


/* One lifting pass on the lattice with a stride per axis (Count3 samples per axis), lifting the axes of DoMask:
forward X and Y (plane by plane), then Z; inverse Z, then Y and X. The same arithmetic as ForwardBrickLift /
InverseBrickLift, whose passes stride all three axes. */
template <typename Real> static void
LiftPassT(bool Forward, volume* Vol, const v3i& n3, const v3i& S3, int DoMask)
{
  const v3i N3 = Dims(*Vol);
  Real* Base = (Real*)Vol->Buffer.Data;
  const i64 Sx = S3.X, Sy = i64(N3.X) * S3.Y, Sz = i64(N3.X) * N3.Y * S3.Z;
  const bool DoX = (DoMask & 1) != 0, DoY = (DoMask & 2) != 0, DoZ = (DoMask & 4) != 0;
  auto Xy = [&](bool Fw) {
    if (!DoX && !DoY)
      return;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Z > 1)
    for (int Z = 0; Z < n3.Z; ++Z)
    {
      Real* Plane = Base + Z * Sz;
      if (Fw)
      {
        if (DoX)
          LiftPlaneX(true, Plane, n3, Sx, Sy);
        if (DoY)
          LiftPlaneY(true, Plane, n3, Sx, Sy);
      }
      else
      {
        if (DoY)
          LiftPlaneY(false, Plane, n3, Sx, Sy);
        if (DoX)
          LiftPlaneX(false, Plane, n3, Sx, Sy);
      }
    }
  };
  auto Zl = [&](bool Fw) {
    if (!DoZ)
      return;
    if (Sx == 1 && Sy == n3.X)
    { // whole rows contiguous: chunks of consecutive rows
      const int Ky = Max(1, Min(n3.Y, int(ZChunkBytes_ / (i64(n3.X) * i64(sizeof(Real))))));
      const int NC = (n3.Y + Ky - 1) / Ky;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && NC > 1)
      for (int C = 0; C < NC; ++C)
      {
        int Y0 = C * Ky, Y1 = Min(n3.Y, Y0 + Ky);
        LiftLines(Fw, Base + Y0 * Sy, n3.Z, Sz, (Y1 - Y0) * n3.X, 1);
      }
    }
    else
    {
      const int Tile = TileYZ_;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && n3.Y > 1)
      for (int Y = 0; Y < n3.Y; ++Y)
        for (int X0 = 0; X0 < n3.X; X0 += Tile)
          LiftLines(Fw, Base + Y * Sy + X0 * Sx, n3.Z, Sz, Min(Tile, n3.X - X0), Sx);
    }
  };
  if (Forward)
  {
    Xy(true);
    Zl(true);
  }
  else
  {
    Zl(false);
    Xy(false);
  }
}


void
LiftPass(bool Forward, volume* Vol, const v3i& Count3, const v3i& Stride3, int DoMask)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    LiftPassT<f32>(Forward, Vol, Count3, Stride3, DoMask);
  else
    LiftPassT<f64>(Forward, Vol, Count3, Stride3, DoMask);
}


/* ------------------------------------------------------------------------------------------------
Basis norms (computed numerically from the lifting itself, so they match the transform exactly)
------------------------------------------------------------------------------------------------ */

static constexpr int MaxNormDepth_ = 40;
static constexpr int ExactNormDepth_ = 11;

struct basis_norm_table
{
  f64 Norms[2][MaxNormDepth_ + 1]; // [high][depth]
};


static f64
ComputeNorm(int Depth, bool High)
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
    LiftLines(false, Begin(X), N / S, S, 1, 1);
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
    for (int H = 0; H < 2; ++H)
    {
      T.Norms[H][0] = 1;
      for (int Dp = 1; Dp <= ExactNormDepth_; ++Dp)
        T.Norms[H][Dp] = ComputeNorm(Dp, H == 1);
      f64 Ratio = T.Norms[H][ExactNormDepth_] / T.Norms[H][ExactNormDepth_ - 1];
      for (int Dp = ExactNormDepth_ + 1; Dp <= MaxNormDepth_; ++Dp)
        T.Norms[H][Dp] = T.Norms[H][Dp - 1] * Ratio;
    }
    return T;
  }();
  return Table;
}


f64
BasisNorm(int Depth, bool High)
{
  Depth = Min(Max(Depth, 0), MaxNormDepth_);
  return GetNormTable().Norms[High ? 1 : 0][Depth];
}


/* Norms of the synthesis basis functions of every position of a line of N samples transformed with
D passes (with the boundary extension in use) */
static const f64*
GetLineNorms(int N, int D)
{
  static std::mutex Mutex;
  static std::map<std::pair<int, int>, std::vector<f64>> Cache;
  idx2_Assert(N >= 1 && D >= 0 && D < 20);
  std::lock_guard<std::mutex> Lock(Mutex);
  std::vector<f64>& Out = Cache[std::make_pair(N, D)];
  if (Out.empty())
  {
    Out.resize(N);
    std::vector<f64> X(N);
    const i64 P = i64(1) << D;
    /* the norm of the synthesis of an impulse at K. Whole: the line lifted whole; else a window of it around K (its
    ends at multiples of 2^D, or the line's ends): the synthesis spreads less than 4 2^D (each pass's 4 steps reach one
    sample of its stride further), so the window's samples past 16 2^D stay 0 and its ends' extension reads zeros, as
    the whole line's samples there; the zeros add exactly 0 to the sum. The same norm bit for bit, in O(2^D) instead
    of O(N) (the norms of a v7 stream's levels were ~25-35% of a one-part process) */
    auto Exact = [&](int K, bool Whole) {
      const i64 Rch = i64(16) << D;
      const i64 W0 = Whole || K - Rch <= 0 ? 0 : (K - Rch) / P * P;
      const i64 W1 = Whole ? i64(N) : std::min<i64>(N, (K + Rch + P) / P * P);
      std::fill(X.begin() + W0, X.begin() + W1, 0.0);
      X[K] = 1;
      for (int Ps = D - 1; Ps >= 0; --Ps)
      {
        int S = 1 << Ps;
        LiftLines(false, X.data() + W0, int((W1 - W0 + S - 1) / S), S, 1, 1);
      }
      f64 Sum = 0;
      for (i64 I = W0; I < W1; ++I)
        Sum += X[I] * X[I];
      return sqrt(Sum);
    };
    /* away from the ends the basis functions are translates of each other (period 2^D): the same operations on
    the same nonzero values (zeros add exactly 0), so the same norms bit for bit. Exact norms within a margin of
    64 * 2^D (far beyond the filters' reach) of each end and for one period, copies inside; checked against norms
    of the whole line lifted at a few positions (any difference: all of them from the whole line). Was O(N^2):
    ~0.2 s, serial, for N = 3072. */
    const i64 Mg = i64(64) << D;
    bool Done = false;
    if (N >= 2 * Mg + 4 * P)
    {
      for (i64 K = 0; K < Mg + P; ++K)
        Out[K] = Exact(int(K), false);
      for (i64 K = N - Mg; K < N; ++K)
        Out[K] = Exact(int(K), false);
      for (i64 K = Mg + P; K < N - Mg; ++K)
        Out[K] = Out[K - P];
      Done = true;
      for (i64 K : { i64(N / 2), i64(N / 2 + 1), i64(N - Mg - 1), i64(Mg + P + 1) })
        Done = Done && Exact(int(K), true) == Out[K];
    }
    else
    {
      for (int K = 0; K < N; ++K)
        Out[K] = Exact(K, false);
      Done = true;
      for (int K : { 0, N / 2, N - 1 })
        Done = Done && Exact(K, true) == Out[K];
    }
    if (!Done)
      for (int K = 0; K < N; ++K)
        Out[K] = Exact(K, true);
  }
  return Out.data();
}


/* Synthesis norms of the separable transform along an axis (N samples, Passes levels), in Mallat order (cached) */
static const f64*
GetMallatNorms(int N, int Passes)
{
  static std::mutex Mutex;
  static std::map<std::pair<int, int>, std::vector<f64>> Cache;
  std::lock_guard<std::mutex> Lock(Mutex);
  std::vector<f64>& Out = Cache[std::make_pair(N, Passes)];
  if (Out.empty())
  {
    Out.resize(N);
    f64* W = Out.data();
    const f64* Nu = GetLineNorms(N, Passes); // (locks the line-norm cache: a different mutex)
    for (int I = 0; I < N; ++I)
      W[I] = Nu[I];
    std::vector<f64> TmpV(N);
    f64* Tmp = TmpV.data();
    int E = N;
    for (int L = 0; L < Passes && E >= 2; ++L)
    {
      int H = (E + 1) / 2;
      for (int I = 0; I < E; ++I)
        Tmp[I] = W[I];
      for (int I = 0; I < E; ++I)
        W[(I & 1) ? H + I / 2 : I / 2] = Tmp[I];
      E = H;
    }
  }
  return Out.data();
}


void
SubbandAxisWeightsGlobal(int Level, const subband& S, const v3i& BrickDims3, const v3i& Origin3,
                         const v3i& LevelDims3, f64* W[3], int SepAxes, int SepPasses)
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
      const f64* Nu = GetMallatNorms(LevelDims3[A], SepPasses);
      for (int I = 0; I < D3[A]; ++I)
      {
        int K = Origin3[A] + F3[A] + I * S3[A];
        W[A][I] = K < LevelDims3[A] ? Nu[K] : 1.0;
      }
      continue;
    }
    bool High = S.LowHigh3[A] != 0;
    int Dp = S.Level3Rev[A] + (High ? 1 : 0);
    f64 Interior = BasisNorm(Dp, High);
    f64 Base = BasisNorm(Level + Dp, High) / Interior;
    int N = LevelDims3[A];
    const f64* Nu = GetLineNorms(N, Dp);
    for (int I = 0; I < D3[A]; ++I)
    {
      int K = Origin3[A] + F3[A] + I * S3[A];
      W[A][I] = Base * ((K < N) ? Nu[K] : Interior);
    }
  }
}


/* ------------------------------------------------------------------------------------------------
Separable axes: multi-level 1D lifting of whole lines, in Mallat order
------------------------------------------------------------------------------------------------ */

/* StepEO for Na lines at once: row K of the even (odd) half of the lines is at E + K * Rs
(O + K * Rs), with the Na lines contiguous in a row (same arithmetic as StepRow) */
template <typename Real> static idx2_Inline void
StepEOLanes(Real* idx2_Restrict E, Real* idx2_Restrict O, int N, int Parity, f64 CoefD, int Na, i64 Rs)
{
  const Real Coef = Real(CoefD);
  const int NE = (N + 1) / 2, NO = N / 2;
  if (Parity)
  {
    const int NI = Min(NO, NE - 1);
    for (int K = 0; K < NI; ++K)
    {
      Real* idx2_Restrict T = O + K * Rs;
      const Real* L = E + K * Rs;
      const Real* R = L + Rs;
      for (int A = 0; A < Na; ++A)
        T[A] += Coef * (L[A] + R[A]);
    }
    if (NO == NE)
    {
      Real* T = O + (NO - 1) * Rs;
      const Real* L = E + (NO - 1) * Rs;
      for (int A = 0; A < Na; ++A)
        T[A] += Coef * (L[A] + ExtRightS(E + (NE - 1) * Rs + A, Rs, N));
    }
  }
  else
  {
    for (int A = 0; A < Na; ++A)
      E[A] += Coef * (ExtLeftS(O + A, Rs, N) + O[A]);
    for (int K = 1; K < NO; ++K)
    {
      Real* idx2_Restrict T = E + K * Rs;
      const Real* L = O + (K - 1) * Rs;
      const Real* R = L + Rs;
      for (int A = 0; A < Na; ++A)
        T[A] += Coef * (L[A] + R[A]);
    }
    if (NE > NO && NE > 1)
    {
      Real* T = E + (NE - 1) * Rs;
      const Real* L = O + (NE - 2) * Rs;
      for (int A = 0; A < Na; ++A)
        T[A] += Coef * (L[A] + ExtRightS(O + (NO - 1) * Rs + A, Rs, N));
    }
  }
}


template <typename Real> static void
LiftEOLanes(bool Forward, Real* E, Real* O, int N, int Na, i64 Rs)
{
  const int NE = (N + 1) / 2, NO = N / 2;
  auto Scale = [&](f64 EvenScale, f64 OddScale) {
    const Real Se = Real(EvenScale), So = Real(OddScale);
    for (int K = 0; K < NE; ++K)
      for (int A = 0; A < Na; ++A)
        E[K * Rs + A] *= Se;
    for (int K = 0; K < NO; ++K)
      for (int A = 0; A < Na; ++A)
        O[K * Rs + A] *= So;
  };
  if (Forward)
  {
    StepEOLanes(E, O, N, 1, Alpha97_, Na, Rs);
    StepEOLanes(E, O, N, 0, Beta97_, Na, Rs);
    StepEOLanes(E, O, N, 1, Gamma97_, Na, Rs);
    StepEOLanes(E, O, N, 0, Delta97_, Na, Rs);
    Scale(1.0 / K97_, K97_);
  }
  else
  {
    Scale(K97_, 1.0 / K97_);
    StepEOLanes(E, O, N, 0, -Delta97_, Na, Rs);
    StepEOLanes(E, O, N, 1, -Gamma97_, Na, Rs);
    StepEOLanes(E, O, N, 0, -Beta97_, Na, Rs);
    StepEOLanes(E, O, N, 1, -Alpha97_, Na, Rs);
  }
}


/* One level of the separable transform along axis A in one sweep (CDF 9/7): forward = lift the lines
then move the even samples to the front (Mallat order); inverse = the reverse. Tiles of lines are
copied into a buffer in even/odd order, lifted there, and written back in the output order. */
template <typename Real> static void
LiftDeinterleave(bool Forward, Real* R, const v3i& D3, const v3i& E3, int A)
{
  const int N = E3[A], NE = (N + 1) / 2;
  if (A == 0)
  { // contiguous lines
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && E3.Z > 1)
    for (int Z = 0; Z < E3.Z; ++Z)
    {
      static thread_local std::vector<Real> Buf;
      if (i64(Buf.size()) < i64(N))
        Buf.resize(N);
      Real* E = Buf.data();
      Real* O = E + NE;
      for (int Y = 0; Y < E3.Y; ++Y)
      {
        Real* X = R + (i64(Z) * D3.Y + Y) * D3.X;
        if (Forward)
        {
          for (int I = 0; I < N; ++I)
            ((I & 1) ? O : E)[I / 2] = X[I];
          LiftEO(true, E, O, N);
          memcpy(X, E, N * sizeof(Real));
        }
        else
        {
          memcpy(E, X, N * sizeof(Real));
          LiftEO(false, E, O, N);
          for (int I = 0; I < N; ++I)
            X[I] = ((I & 1) ? O : E)[I / 2];
        }
      }
    }
    return;
  }
  const i64 St = A == 1 ? i64(D3.X) : i64(D3.X) * D3.Y;  // between samples of a line
  const i64 So = A == 1 ? i64(D3.X) * D3.Y : i64(D3.X); // along the outer axis
  const int NOut = A == 1 ? E3.Z : E3.Y;
  int Tile = int(Min(i64(256), Max(i64(16), (i64(256) << 10) / (i64(N) * i64(sizeof(Real))))));
  Tile &= ~7;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && NOut > 1)
  for (int Ou = 0; Ou < NOut; ++Ou)
  {
    static thread_local std::vector<Real> Buf;
    if (i64(Buf.size()) < i64(N) * Tile)
      Buf.resize(i64(N) * Tile);
    Real* E = Buf.data();
    Real* O = E + i64(NE) * Tile;
    for (int X0 = 0; X0 < E3.X; X0 += Tile)
    {
      const int Na = Min(Tile, E3.X - X0);
      Real* L = R + Ou * So + X0;
      if (Forward)
      {
        for (int I = 0; I < N; ++I)
          memcpy(((I & 1) ? O : E) + i64(I / 2) * Tile, L + I * St, Na * sizeof(Real));
        LiftEOLanes(true, E, O, N, Na, Tile);
        for (int J = 0; J < N; ++J)
          memcpy(L + J * St, E + i64(J) * Tile, Na * sizeof(Real));
      }
      else
      {
        for (int J = 0; J < N; ++J)
          memcpy(E + i64(J) * Tile, L + J * St, Na * sizeof(Real));
        LiftEOLanes(false, E, O, N, Na, Tile);
        for (int I = 0; I < N; ++I)
          memcpy(L + I * St, ((I & 1) ? O : E) + i64(I / 2) * Tile, Na * sizeof(Real));
      }
    }
  }
}


/* SeparableLift in one sweep: every pass of a tile of lines in a buffer (one read and one write of the volume
instead of one per pass; the same arithmetic). Forward may read its input from Src (float or double, minus Center:
the copy into the working array fused in); inverse adds AddC to every sample it writes. */
template <typename Real> static void
SeparableLiftSweepT(bool Forward, volume* Vol, int Axis, int NPasses, const void* Src, bool SrcF64, f64 Center,
                    f64 AddC)
{
  const v3i D3 = Dims(*Vol);
  Real* R = (Real*)Vol->Buffer.Data;
  const int N0 = D3[Axis];
  int Nk[32], NP = 0;
  for (int K = 0, N = N0; K < NPasses && N >= 2; ++K, N = (N + 1) / 2)
    Nk[NP++] = N;
  const Real Cr = Real(Center), Ar = Real(AddC);
  auto Load = [&](i64 Idx, Real* Dst, int Na) { // (Na samples from Idx: the array, or the source minus the center)
    if (Forward && Src)
    {
      if (SrcF64)
        for (int A = 0; A < Na; ++A)
          Dst[A] = Real(((const f64*)Src)[Idx + A]) - Cr;
      else
        for (int A = 0; A < Na; ++A)
          Dst[A] = Real(((const f32*)Src)[Idx + A]) - Cr;
    }
    else
      memcpy(Dst, R + Idx, size_t(Na) * sizeof(Real));
  };
  auto Store = [&](i64 Idx, const Real* S, int Na) {
    if (!Forward && AddC != 0)
      for (int A = 0; A < Na; ++A)
        R[Idx + A] = S[A] + Ar;
    else
      memcpy(R + Idx, S, size_t(Na) * sizeof(Real));
  };
  if (Axis == 0)
  { // contiguous lines
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && D3.Z > 1)
    for (int Z = 0; Z < D3.Z; ++Z)
    {
      static thread_local std::vector<Real> BufA, BufB;
      if (i64(BufA.size()) < i64(N0))
      {
        BufA.resize(N0);
        BufB.resize(N0);
      }
      Real* B = BufA.data();
      Real* T = BufB.data();
      for (int Y = 0; Y < D3.Y; ++Y)
      {
        const i64 Ix = (i64(Z) * D3.Y + Y) * D3.X;
        Load(Ix, B, N0);
        if (Forward)
          for (int K = 0; K < NP; ++K)
          {
            const int N = Nk[K], NE = (N + 1) / 2;
            for (int I = 0; I < N; ++I)
              T[(I & 1) ? NE + I / 2 : I / 2] = B[I];
            LiftEO(true, T, T + NE, N);
            memcpy(B, T, size_t(N) * sizeof(Real));
          }
        else
          for (int K = NP - 1; K >= 0; --K)
          {
            const int N = Nk[K], NE = (N + 1) / 2;
            LiftEO(false, B, B + NE, N);
            for (int I = 0; I < N; ++I)
              T[I] = (I & 1) ? B[NE + I / 2] : B[I / 2];
            memcpy(B, T, size_t(N) * sizeof(Real));
          }
        Store(Ix, B, N0);
      }
    }
    return;
  }
  const i64 St = Axis == 1 ? i64(D3.X) : i64(D3.X) * D3.Y;  // between samples of a line
  const i64 So = Axis == 1 ? i64(D3.X) * D3.Y : i64(D3.X); // along the outer axis
  const int NOut = Axis == 1 ? D3.Z : D3.Y;
  int Tile = int(Min(i64(256), Max(i64(16), (i64(128) << 10) / (i64(N0) * i64(sizeof(Real))))));
  Tile &= ~7;
#pragma omp parallel for num_threads(LiftThreads_) schedule(dynamic) if (LiftThreads_ > 1 && NOut > 1)
  for (int Ou = 0; Ou < NOut; ++Ou)
  {
    static thread_local std::vector<Real> BufA, BufB;
    if (i64(BufA.size()) < i64(N0) * Tile)
    {
      BufA.resize(i64(N0) * Tile);
      BufB.resize(i64(N0) * Tile);
    }
    Real* B = BufA.data();
    Real* T = BufB.data();
    for (int X0 = 0; X0 < D3.X; X0 += Tile)
    {
      const int Na = Min(Tile, D3.X - X0);
      const i64 L0 = i64(Ou) * So + X0;
      for (int J = 0; J < N0; ++J)
        Load(L0 + J * St, B + i64(J) * Tile, Na);
      if (Forward)
        for (int K = 0; K < NP; ++K)
        {
          const int N = Nk[K], NE = (N + 1) / 2;
          for (int I = 0; I < N; ++I)
            memcpy(T + i64((I & 1) ? NE + I / 2 : I / 2) * Tile, B + i64(I) * Tile, size_t(Na) * sizeof(Real));
          LiftEOLanes(true, T, T + i64(NE) * Tile, N, Na, Tile);
          for (int J = 0; J < N; ++J)
            memcpy(B + i64(J) * Tile, T + i64(J) * Tile, size_t(Na) * sizeof(Real));
        }
      else
        for (int K = NP - 1; K >= 0; --K)
        {
          const int N = Nk[K], NE = (N + 1) / 2;
          LiftEOLanes(false, B, B + i64(NE) * Tile, N, Na, Tile);
          for (int I = 0; I < N; ++I)
            memcpy(T + i64(I) * Tile, B + i64((I & 1) ? NE + I / 2 : I / 2) * Tile, size_t(Na) * sizeof(Real));
          for (int J = 0; J < N; ++J)
            memcpy(B + i64(J) * Tile, T + i64(J) * Tile, size_t(Na) * sizeof(Real));
        }
      for (int J = 0; J < N0; ++J)
        Store(L0 + J * St, B + i64(J) * Tile, Na);
    }
  }
}


void
SeparableLiftSweep(bool Forward, volume* Vol, int Axis, int NPasses, const void* Src, bool SrcF64, f64 Center, f64 AddC)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    SeparableLiftSweepT<f32>(Forward, Vol, Axis, NPasses, Src, SrcF64, Center, AddC);
  else
    SeparableLiftSweepT<f64>(Forward, Vol, Axis, NPasses, Src, SrcF64, Center, AddC);
}


/* Multi-level 1D lifting along one axis of a whole volume, with the result in Mallat order along that
axis (the low pass first, then the high-pass bands from coarse to fine), so that every scale is a
contiguous range of positions */
template <typename Real> static void
SeparableLiftT(bool Forward, volume* Vol, int Axis, int NPasses)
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
      LiftDeinterleave(true, R, D3, Ext[K], Axis);
    }
  }
  else
  {
    for (int K = NPasses - 1; K >= 0; --K)
      if (Ext[K][Axis] >= 2)
        LiftDeinterleave(false, R, D3, Ext[K], Axis);
  }
}


void
SeparableLift(bool Forward, volume* Vol, int Axis, int NPasses)
{
  idx2_Assert(Vol->Type == dtype::float64 || Vol->Type == dtype::float32);
  if (Vol->Type == dtype::float32)
    SeparableLiftT<f32>(Forward, Vol, Axis, NPasses);
  else
    SeparableLiftT<f64>(Forward, Vol, Axis, NPasses);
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
  Resize(&T->RasterLeaf, T->NLeaves);
  for (int I = 0; I < T->NLeaves; ++I)
    T->RasterLeaf[T->LeafOffset[I]] = u32(I);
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
  Br->Lo = nullptr;
}


/* Refill's other cases: a forward reader near or past the end of its stream, a backward reader */
static void
RefillSlow(bit_reader* R)
{
  if (!R->Lo)
  { // past the end, Ptr keeps advancing (never dereferenced) so that ReaderBitPos stays exact
    while (R->NBits <= 56)
    {
      u64 B = R->Ptr < R->End ? *R->Ptr : 0;
      ++R->Ptr;
      R->Buf |= B << R->NBits;
      R->NBits += 8;
    }
  }
  else if (R->Ptr - R->Lo >= 8)
  { // the 8 bytes below Ptr, the highest bit first
    u64 W;
    memcpy(&W, R->Ptr - 8, 8);
    R->Buf |= BitReverse64(W) << R->NBits;
    int Bytes = (63 - R->NBits) >> 3;
    R->Ptr -= Bytes;
    R->NBits += Bytes * 8;
  }
  else
  { // zeros below Lo
    while (R->NBits <= 56)
    {
      u64 B = R->Ptr > R->Lo ? BitReverse64(*--R->Ptr) >> 56 : 0;
      R->Buf |= B << R->NBits;
      R->NBits += 8;
    }
  }
}


/* Make sure the buffer holds at least 57 bits (zeros are read past the end of the stream) */
static idx2_Inline void
Refill(bit_reader* R)
{
  if (R->Ptr + 8 <= R->End) // (never for a backward reader: End = Lo <= Ptr)
  {
    u64 W;
    memcpy(&W, R->Ptr, 8);
    R->Buf |= W << R->NBits; // the extra bits of the partial byte are re-loaded identically later
    int Bytes = (63 - R->NBits) >> 3;
    R->Ptr += Bytes;
    R->NBits += Bytes * 8;
  }
  else
    RefillSlow(R);
}


void
InitReadBackAt(bit_reader* Br, const u8* Base, i64 EndBitPos)
{
  Br->Ptr = Base + ((EndBitPos + 7) >> 3);
  Br->End = Base;
  Br->Buf = 0;
  Br->NBits = 0;
  Br->Lo = Base;
  if (int Skip = int((8 - (EndBitPos & 7)) & 7))
  { // the bits of the top byte above EndBitPos
    RefillSlow(Br);
    Br->Buf >>= Skip;
    Br->NBits -= Skip;
  }
}


void
InitReadAt(bit_reader* Br, const u8* Base, const u8* End, i64 BitPos)
{
  InitRead(Br, Base + (BitPos >> 3), End);
  if (int Skip = int(BitPos & 7))
  {
    Refill(Br);
    Br->Buf >>= Skip;
    Br->NBits -= Skip;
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
  Dealloc(&Ws->Mags);
  Dealloc(&Ws->Signs);
  for (int I = 0; I < 10; ++I)
    Dealloc(&Ws->Ors[I]);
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

/* Transpose the 8x8 bit matrix held in X (bit j of byte i <-> bit i of byte j) */
static idx2_Inline u64
Transpose8x8(u64 X)
{
  u64 T = (X ^ (X >> 7)) & 0x00AA00AA00AA00AAull;
  X = X ^ T ^ (T << 7);
  T = (X ^ (X >> 14)) & 0x0000CCCC0000CCCCull;
  X = X ^ T ^ (T << 14);
  T = (X ^ (X >> 28)) & 0x00000000F0F0F0F0ull;
  X = X ^ T ^ (T << 28);
  return X;
}

static idx2_Inline int
PlaneBucket(int Ep)
{
  return Ep <= 2 ? Ep : Ep <= 4 ? 3 : Ep <= 7 ? 4 : 5;
}

/* ------------------------------------------------------------------------------------------------
Joint significance coding: for every significant internal node (plane Ps), the decisions of its children
at each plane B = Ps .. cut form one symbol: the mask of the candidates (the existing children not significant
above B) that become significant at B. All the masks of a node come first (each in the stream of its plane), then
the children's subtrees, in order. Leaf groups: per plane, the mask of the candidates, then the signs of the
newly significant leaves, then the refinement bits (bit B) of the leaves significant above B. Context of a
mask: the children's height above the leaves (<= 7), Ps - B (<= 7), the number of candidates, the bucket of Ps.
A mask is coded with the context's static Huffman code (sig_model) or raw (the last candidate is implied at B = Ps
when no earlier one is set). Leaf groups: the symbol at Ps - 1 also holds the first refinement bits of the leaves
significant at Ps (joint first refinement). The streams of each plane keep the property that a decoder stopping at any plane
reads exactly the bits of the planes above (precision progressive).
------------------------------------------------------------------------------------------------ */
#if defined(_MSC_VER)
static idx2_Inline int
Popcnt(u32 V)
{
  return int(__popcnt(V));
}
static idx2_Inline int
Tzcnt(u32 V)
{
  unsigned long I;
  _BitScanForward(&I, V);
  return int(I);
}
#else
static idx2_Inline int
Popcnt(u32 V)
{
  return __builtin_popcount(V);
}
static idx2_Inline int
Tzcnt(u32 V)
{
  return __builtin_ctz(V);
}
#endif

static idx2_Inline void
EmitMask(const sig_model& M, bit_writer* W, int Ctx, u32 Mask, int NCand, bool AtPs)
{
  if (M.Has[Ctx])
  {
    const int L = M.Len[Ctx][Mask];
    if (L)
    {
      PutBits(W, M.Code[Ctx][Mask], L);
      return;
    }
    PutBits(W, M.Code[Ctx][SigEsc], M.Len[Ctx][SigEsc]);
    PutBits(W, Mask, NCand);
    return;
  }
  const u32 Low = Mask & ((1u << (NCand - 1)) - 1);
  if (AtPs && !Low)
    PutBits(W, 0, NCand - 1); // the last candidate is implied
  else
    PutBits(W, Mask, NCand);
}


static idx2_Inline u32
ReadMask(const sig_model& M, bit_reader* R, int Ctx, int NCand, bool AtPs)
{
  if (M.Has[Ctx])
  {
    const u32 E = M.Tab[M.TabOff[Ctx] + u32(Peek(R, M.MaxLen[Ctx]))];
    Consume(R, int(E >> 9));
    const u32 Sym = E & 511;
    if (Sym != SigEsc)
      return Sym;
    const u32 V = u32(Peek(R, NCand));
    Consume(R, NCand);
    return V;
  }
  if (AtPs)
  {
    const u32 V = u32(Peek(R, NCand - 1));
    Consume(R, NCand - 1);
    if (!V)
      return 1u << (NCand - 1);
    return V | (u32(Get(R)) << (NCand - 1));
  }
  const u32 V = u32(Peek(R, NCand));
  Consume(R, NCand);
  return V;
}


/* Compress[M][V]: the bits of V at the positions set in M, packed (pext); Expand[M][X]: the low bits of X
scattered to the positions set in M (pdep). Tables: pext/pdep are microcoded on some CPUs. */
struct bit_tables
{
  u8 Compress[256][256];
  u8 Expand[256][256];
};

static const bit_tables&
GetBitTables()
{
  static const bit_tables* Tb = []() {
    bit_tables* T = new bit_tables;
    for (int M = 0; M < 256; ++M)
      for (int V = 0; V < 256; ++V)
      {
        int C = 0, E = 0, J = 0;
        for (int K = 0; K < 8; ++K)
          if ((M >> K) & 1)
          {
            C |= ((V >> K) & 1) << J;
            E |= ((V >> J) & 1) << K;
            ++J;
          }
        T->Compress[M][V] = u8(C);
        T->Expand[M][V] = u8(E);
      }
    return T;
  }();
  return *Tb;
}


/* node (Depth, Node) is significant from plane Ps (relative to the cut) */
template <bool Count> static void
EncNodeJ(tree_ctx& C, const sig_coder* Sc, int Depth, int Node, int Ps)
{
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
  const sig_model* M = Sc->Model; // (null when counting)
  /* Pb[B]: the children whose plane mask has bit B (leaves: bit B of the magnitude; internal nodes: the
  children whose significance plane is B) */
  u8 Pb[64];
  int Pl[8];
  if (Leaves)
  {
    u64 Mg[8] = {};
    for (int K = 0; K < Ne; ++K)
      Mg[K] = C.Mags[Ch[K]];
    for (int B0 = 0; B0 <= Ps; B0 += 8)
    {
      u64 X = 0;
      for (int K = 0; K < Ne; ++K)
        X |= ((Mg[K] >> B0) & 0xFF) << (8 * K);
      X = Transpose8x8(X); // byte J: the leaves with bit B0 + J set
      memcpy(Pb + B0, &X, 8);
    }
  }
  else
  {
    memset(Pb, 0, size_t(Ps) + 1);
    for (int K = 0; K < Ne; ++K)
    {
      const u64 Or = C.Ors[Depth + 1][Ch[K]];
      Pl[K] = Or ? Msb(Or) : -1;
      if (Pl[K] >= 0)
        Pb[Pl[K]] |= u8(1u << K);
    }
  }
  u32 SignBits = 0;
  if (Leaves)
    for (int K = 0; K < Ne; ++K)
      SignBits |= u32(C.Signs[Ch[K]]) << K;
  int LastSign = 0; // the sign of the group's last leaf that became significant (0: none, 1: +, 2: -)
  u32 Sig = 0; // the children significant above the current plane
  for (int B = Ps; B >= 0; --B)
  {
    const u32 Bv = Pb[B];
    const bool Joint = Leaves && B == Ps - 1; // (leaves) joint first refinement at Ps - 1
    if (Sig == All && !Joint)
    {
      if (!Leaves || Count)
        break; // nothing more to code (internal) or to count
      PutBits(&C.W[C.Group[B]], Bv, Ne); // refinement bits only
      continue;
    }
    const u32 Cand = All & ~Sig, Newly = Bv & Cand; // (a leaf not significant above B: bit B = significance)
    const int NCand = Popcnt(Cand);
    int Ctx, Width = NCand;
    u32 Mask = Bt.Compress[Cand][Newly];
    if (Joint)
    { // + the first refinement bits of the leaves significant at Ps (all of Sig)
      Ctx = RefJCtx(NCand, Psb);
      Mask |= u32(Bt.Compress[Sig][Bv]) << NCand;
      Width += Popcnt(Sig);
    }
    else
      Ctx = SigCtx(Hc, Min(Ps - B, 7), NCand, Psb);
    if constexpr (Count)
    {
      ++Sc->Counts->N[Ctx][Mask];
      Sc->Counts->Used[Ctx] = 1;
      if (Leaves && Newly)
      {
        const int SCtx = SignCtx(Popcnt(Newly), LastSign);
        ++Sc->Counts->N[SCtx][Bt.Compress[Newly][SignBits]];
        Sc->Counts->Used[SCtx] = 1;
      }
    }
    else
    {
      bit_writer* W = &C.W[C.Group[B]];
      EmitMask(*M, W, Ctx, Mask, Width, B == Ps);
      if (Leaves)
      {
        if (Newly)
        {
          const int Nn = Popcnt(Newly);
          if (M->AnySign)
            EmitMask(*M, W, SignCtx(Nn, LastSign), Bt.Compress[Newly][SignBits], Nn, false);
          else
            PutBits(W, Bt.Compress[Newly][SignBits], Nn);
        }
        if (Sig && !Joint)
          PutBits(W, Bt.Compress[Sig][Bv], Popcnt(Sig));
      }
    }
    if (Leaves && Newly && (Count || M->AnySign))
      LastSign = ((SignBits >> Msb(u32(Newly))) & 1) ? 2 : 1;
    Sig |= Newly;
  }
  if (!Leaves)
    for (int K = 0; K < Ne; ++K)
      if (Pl[K] >= 0)
        EncNodeJ<Count>(C, Sc, Depth + 1, Ch[K], Pl[K]);
}


/* (decoder) the state of one node's children over the planes */
struct dec_group
{
  tree_ctx* C;
  const sig_model* M;
  const bit_tables* Bt;
  int Ps, Hc, Psb, Ne;
  u32 All;
  u32 Sig = 0, SignBits = 0;
  int LastSign = 0;
  u8 Pb[64]; // (leaves) the leaves with bit B set
  int Pl[8] = { -1, -1, -1, -1, -1, -1, -1, -1 }; // (internal) the children's significance planes
};


/* One plane B of a group. AtPs: B = Ps (nothing significant yet; the last candidate may be implied); Joint
(leaves, B = Ps - 1, joint first refinement): the symbol also holds the first refinement bits of the leaves
significant at Ps. The first two planes are peeled off the loop: the other planes test neither. Returns false
when an internal group has nothing more to decode. */
template <bool Leaves, bool AtPs, bool Joint>
static idx2_Inline bool
DecPlaneJ(dec_group& G, int B)
{
  const bit_tables& Bt = *G.Bt;
  bit_reader* R = &G.C->R[G.C->Group[B]];
  if (!AtPs && !Joint && G.Sig == G.All)
  {
    if (!Leaves)
      return false;
    G.Pb[B] = u8(Peek(R, G.Ne)); // refinement bits only
    Consume(R, G.Ne);
    return true;
  }
  const u32 Cand = G.All & ~G.Sig;
  const int NCand = Popcnt(Cand);
  u32 Mask, Ref = 0;
  if constexpr (Joint)
  {
    const u32 Sym = ReadMask(*G.M, R, RefJCtx(NCand, G.Psb), NCand + Popcnt(G.Sig), false);
    Mask = Sym & ((1u << NCand) - 1);
    Ref = Bt.Expand[G.Sig][Sym >> NCand];
  }
  else
    Mask = ReadMask(*G.M, R, SigCtx(G.Hc, Min(G.Ps - B, 7), NCand, G.Psb), NCand, AtPs);
  const u32 Newly = Bt.Expand[Cand][Mask];
  if constexpr (Leaves)
  {
    if (Newly)
    {
      const int Nn = Popcnt(Newly);
      if (G.M->AnySign)
      {
        G.SignBits |= Bt.Expand[Newly][ReadMask(*G.M, R, SignCtx(Nn, G.LastSign), Nn, false)];
        G.LastSign = ((G.SignBits >> Msb(u32(Newly))) & 1) ? 2 : 1;
      }
      else
      {
        G.SignBits |= Bt.Expand[Newly][u32(Peek(R, Nn))];
        Consume(R, Nn);
      }
    }
    if constexpr (!AtPs && !Joint)
      if (G.Sig)
      {
        const int Ns = Popcnt(G.Sig);
        Ref = Bt.Expand[G.Sig][u32(Peek(R, Ns))];
        Consume(R, Ns);
      }
    G.Pb[B] = u8(Newly | Ref);
  }
  else
  {
    for (u32 Nm = Newly; Nm; Nm &= Nm - 1)
      G.Pl[Tzcnt(Nm)] = B;
  }
  G.Sig |= Newly;
  return true;
}


static void
DecNodeJ(tree_ctx& C, const sig_model* M, int Depth, int Node, int Ps);


template <bool Leaves>
static void
DecGroupJ(tree_ctx& C, const sig_model* M, int Depth, int Ps, const int* Ch, int Ne)
{
  const subband_tree& T = *C.T;
  dec_group G;
  G.C = &C;
  G.M = M;
  G.Bt = &GetBitTables();
  G.Ps = Ps;
  G.Hc = Min(T.Height - (Depth + 1), 7);
  G.Psb = PlaneBucket(Ps);
  G.Ne = Ne;
  G.All = (1u << Ne) - 1;
  const int Low = C.Low;
  int B = Ps;
  if (B >= Low)
    DecPlaneJ<Leaves, true, false>(G, B--);
  if constexpr (Leaves)
    if (B >= Low)
      DecPlaneJ<true, false, true>(G, B--);
  for (; B >= Low; --B)
    if (!DecPlaneJ<Leaves, false, false>(G, B))
      break;
  if constexpr (Leaves)
  { /* magnitudes from the plane bytes (8 planes at a time) */
    u64 Mg[8] = {};
    for (int B1 = Low; B1 <= Ps;)
    {
      const int B0 = B1, N8 = Min(8, Ps - B1 + 1);
      u64 X = 0;
      memcpy(&X, G.Pb + B0, size_t(N8));
      X = Transpose8x8(X); // byte K: the bits of leaf K for planes B0 .. B0 + 7
      for (int K = 0; K < Ne; ++K)
        Mg[K] |= ((X >> (8 * K)) & 0xFF) << B0;
      B1 += N8;
    }
    for (int K = 0; K < Ne; ++K)
    {
      C.Mags[Ch[K]] = Mg[K];
      C.Signs[Ch[K]] = u8((G.SignBits >> K) & 1);
    }
  }
  else
  {
    for (int K = 0; K < Ne; ++K)
      if (G.Pl[K] >= 0)
        DecNodeJ(C, M, Depth + 1, Ch[K], G.Pl[K]);
  }
}


static void
DecNodeJ(tree_ctx& C, const sig_model* M, int Depth, int Node, int Ps)
{
  const subband_tree& T = *C.T;
  const int Nc = T.NChildren[Depth];
  const int C0 = Node * Nc;
  int Ch[8], Ne = 0;
  for (int I = 0; I < Nc; ++I)
    if (C.Full || NodeExists(C, Depth + 1, C0 + I))
      Ch[Ne++] = C0 + I;
  if (Depth + 1 == T.Height)
    DecGroupJ<true>(C, M, Depth, Ps, Ch, Ne);
  else
    DecGroupJ<false>(C, M, Depth, Ps, Ch, Ne);
}


/* ------------------------------------------------------------------------------------------------
Huffman models of the masks
------------------------------------------------------------------------------------------------ */
/* Huffman code lengths of the symbols with nonzero weight (length-limited by scaling the weights) */
static void
HuffmanLengths(const f64* W, int N, int MaxLen, u8* Len)
{
  std::vector<f64> Wt(W, W + N);
  for (int Try = 0; Try < 64; ++Try)
  {
    std::vector<std::pair<f64, int>> Heap; // (weight, node)
    std::vector<int> Parent;
    for (int I = 0; I < N; ++I)
      if (Wt[I] > 0)
      {
        Heap.push_back({ -Wt[I], int(Parent.size()) });
        Parent.push_back(-1);
      }
    std::vector<int> SymOf;
    for (int I = 0; I < N; ++I)
      if (Wt[I] > 0)
        SymOf.push_back(I);
    for (int I = 0; I < N; ++I)
      Len[I] = 0;
    if (SymOf.size() == 1)
    {
      Len[SymOf[0]] = 1;
      return;
    }
    std::make_heap(Heap.begin(), Heap.end());
    while (Heap.size() > 1)
    {
      std::pop_heap(Heap.begin(), Heap.end());
      auto A = Heap.back();
      Heap.pop_back();
      std::pop_heap(Heap.begin(), Heap.end());
      auto B = Heap.back();
      Heap.pop_back();
      int P = int(Parent.size());
      Parent.push_back(-1);
      Parent[A.second] = P;
      Parent[B.second] = P;
      Heap.push_back({ A.first + B.first, P });
      std::push_heap(Heap.begin(), Heap.end());
    }
    int Longest = 0;
    for (size_t J = 0; J < SymOf.size(); ++J)
    {
      int D = 0;
      for (int Nd = int(J); Parent[Nd] >= 0; Nd = Parent[Nd])
        ++D;
      Len[SymOf[J]] = u8(D);
      Longest = Max(Longest, D);
    }
    if (Longest <= MaxLen)
      return;
    /* too long: raise the weights of the rarest symbols to a floor (doubled at every try); the frequent
    symbols keep their weights, so their codes barely change */
    f64 Tot = 0;
    for (int I = 0; I < N; ++I)
      Tot += Wt[I];
    const f64 Floor = Tot * ldexp(1.0, -(MaxLen - 1)) * f64(u64(1) << Min(Try, 40));
    for (int I = 0; I < N; ++I)
      if (Wt[I] > 0 && Wt[I] < Floor)
        Wt[I] = Floor;
  }
}


void
FinishSigModel(sig_model* Mo)
{
  Mo->Tab.clear();
  Mo->AnySign = false;
  for (int Ctx = SigNCtx; Ctx < RefJCtx0; ++Ctx)
    Mo->AnySign = Mo->AnySign || Mo->Has[Ctx];
  for (int Ctx = 0; Ctx < SigNCtxAll; ++Ctx)
  {
    if (!Mo->Has[Ctx])
      continue;
    const int NSym = (1 << SigCtxBits(Ctx));
    /* canonical codes: by (length, symbol); the escape symbol comes last */
    std::vector<std::pair<int, int>> Order; // (length, symbol)
    int MaxL = 0;
    for (int S = 0; S <= NSym; ++S)
    {
      const int Sym = S == NSym ? SigEsc : S;
      if (Mo->Len[Ctx][Sym])
      {
        Order.push_back({ Mo->Len[Ctx][Sym], S });
        MaxL = Max(MaxL, int(Mo->Len[Ctx][Sym]));
      }
    }
    std::sort(Order.begin(), Order.end());
    u32 Code = 0;
    int PrevLen = Order.empty() ? 0 : Order[0].first;
    for (auto& [L, S] : Order)
    {
      Code <<= (L - PrevLen);
      PrevLen = L;
      u32 Rev = 0;
      for (int I = 0; I < L; ++I)
        Rev |= ((Code >> I) & 1) << (L - 1 - I);
      const int Sym = S == NSym ? SigEsc : S;
      Mo->Code[Ctx][Sym] = u16(Rev);
      ++Code;
    }
    Mo->MaxLen[Ctx] = u8(MaxL);
    Mo->TabOff[Ctx] = u32(Mo->Tab.size());
    Mo->Tab.resize(Mo->Tab.size() + (size_t(1) << MaxL), 0);
    u16* Tb = &Mo->Tab[Mo->TabOff[Ctx]];
    for (auto& [L, S] : Order)
    {
      const int Sym = S == NSym ? SigEsc : S;
      for (u32 J = Mo->Code[Ctx][Sym]; J < (1u << MaxL); J += (1u << L))
        Tb[J] = u16(Sym | (L << 9));
    }
  }
}


/* Huffman code lengths of NSym symbols plus an escape (index NSym) from counts; the escape's weight is the
number of symbols seen once (Good-Turing estimate of the mass of the unseen ones) */
static void
CodeLengths(const f64* Cnt, int NSym, u8* L)
{
  f64 W[257] = {};
  int NUsed = 0, N1 = 0;
  for (int S = 0; S < NSym; ++S)
  {
    W[S] = Cnt[S];
    NUsed += Cnt[S] > 0;
    N1 += Cnt[S] == 1;
  }
  W[NSym] = NUsed < NSym ? Max(1.0, f64(N1)) : 0;
  for (int S = 0; S <= NSym; ++S)
    L[S] = 0;
  HuffmanLengths(W, NSym + 1, SigMaxLen, L);
}


/* bits to code the counts Cnt with lengths L (escaped symbols: escape + raw mask) */
static f64
CostWith(const u8* L, int NSym, int NCand, const f64* Cnt)
{
  f64 C = 0;
  for (int S = 0; S < NSym; ++S)
    if (Cnt[S] > 0)
      C += Cnt[S] * (L[S] ? f64(L[S]) : L[NSym] ? f64(L[NSym] + NCand) : 1e30);
  return C;
}


void
BuildSigModel(const sig_counts& A, const sig_counts* B, f64 Scale, sig_model* Mo, const sig_model* Prior)
{
  f64 SignRaw = 0, SignSaved = 0; // (estimates over the sign contexts)
  const int NT = GetLiftThreads();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 32) reduction(+ : SignRaw, SignSaved) if (NT > 1)
  for (int Ctx = 0; Ctx < SigNCtxAll; ++Ctx)
  {
    Mo->Has[Ctx] = false;
    Mo->Choice[Ctx] = 0;
    const int NCand = SigCtxBits(Ctx);
    if (NCand == 0)
      continue;
    const int NSym = 1 << NCand;
    f64 Ca[257] = {}, Cb[257] = {}, Ct[257] = {};
    f64 Tot = 0;
    int NUsed = 0;
    for (int S = 0; S < NSym; ++S)
    {
      Ca[S] = f64(A.N[Ctx][S]);
      Cb[S] = B ? f64(B->N[Ctx][S]) : 0;
      Ct[S] = Ca[S] + Cb[S];
      Tot += Ct[S];
      NUsed += Ct[S] > 0;
    }
    if (Tot == 0)
      continue;
    u8 L[257];
    CodeLengths(Ct, NSym, L);
    /* the cost of each choice on the whole data (the counts are of a sample of 1 / Scale): raw bits, the default
    model's codes, codes made from the sample + their table (~5 bits per code length). With two halves of a
    sample, stored codes are judged by cross validation (codes from one half on the other half): judged on the
    counts they come from, they look better than they are on the rest of the data. */
    const f64 Raw = Tot * NCand * Scale;
    f64 Stored = 0;
    if (B)
    {
      u8 La[257], Lb[257];
      CodeLengths(Ca, NSym, La);
      CodeLengths(Cb, NSym, Lb);
      Stored = CostWith(La, NSym, NCand, Cb) + CostWith(Lb, NSym, NCand, Ca);
    }
    else
      Stored = CostWith(L, NSym, NCand, Ct);
    Stored = Stored * Scale + 5.0 * (NUsed + 1) + 8;
    f64 ByPrior = 1e300;
    if (Prior && Prior->Has[Ctx])
      ByPrior = CostWith(Prior->Len[Ctx], NSym, NCand, Ct) * Scale + 1;
    /* the prior's escape is at SigEsc, not NSym: */
    if (Prior && Prior->Has[Ctx] && NSym != SigEsc)
    {
      u8 Lp[257];
      for (int S = 0; S < NSym; ++S)
        Lp[S] = Prior->Len[Ctx][S];
      Lp[NSym] = Prior->Len[Ctx][SigEsc];
      ByPrior = CostWith(Lp, NSym, NCand, Ct) * Scale + 1;
    }
    /* signs: coded only for a real gain (>= 3%): coded signs cost encoding and decoding time (raw signs are written
    in one go when no sign context has codes) */
    const f64 RawRef = IsSignCtx(Ctx) ? Raw * 0.97 : Raw;
    if (IsSignCtx(Ctx))
      SignRaw += Raw;
    if (RawRef <= Stored && RawRef <= ByPrior)
      continue;
    if (IsSignCtx(Ctx))
      SignSaved += Raw - Min(Stored, ByPrior);
    Mo->Has[Ctx] = true;
    if (ByPrior <= Stored)
    {
      Mo->Choice[Ctx] = 1;
      for (int S = 0; S < NSym; ++S)
        Mo->Len[Ctx][S] = Prior->Len[Ctx][S];
      Mo->Len[Ctx][SigEsc] = Prior->Len[Ctx][SigEsc];
      continue;
    }
    Mo->Choice[Ctx] = 2;
    for (int S = 0; S < NSym; ++S)
      Mo->Len[Ctx][S] = L[S];
    Mo->Len[Ctx][SigEsc] = L[NSym];
  }
  /* sign coding is all or nothing: once a sign context has codes, every sign goes through the model (slower); it
  must save >= 2% of the sign bits (Miranda: 10-20%; most other data: ~0) */
  if (SignSaved < 0.02 * SignRaw)
    for (int Ctx = SigNCtx; Ctx < RefJCtx0; ++Ctx)
    {
      Mo->Has[Ctx] = false;
      Mo->Choice[Ctx] = 0;
    }
  FinishSigModel(Mo);
}


bool
TrainSigPrior(const char* Dir, const char* Out)
{
  /* every dump counts the same (normalized to its total), then scaled to integers. Dumps: the mask contexts, then
  the joint first refinement contexts (IDX2_SIG_DUMP); the signs have no codes. */
  const int NC = SigNCtx + RefJNCtx;
  std::vector<f64> Sum(size_t(NC) * 257, 0.0);
  std::vector<u32> N(size_t(NC) * 257);
  int NFiles = 0;
  std::vector<std::string> Files;
  for (const auto& Ent : std::filesystem::directory_iterator(Dir))
    if (Ent.path().extension() == ".cnt")
      Files.push_back(Ent.path().string());
  std::sort(Files.begin(), Files.end());
  for (const std::string& F : Files)
  {
    FILE* Fp = fopen(F.c_str(), "rb");
    if (!Fp)
      continue;
    f64 Scale = 1;
    bool Ok = fread(&Scale, sizeof(Scale), 1, Fp) == 1 && fread(N.data(), sizeof(u32), N.size(), Fp) == N.size();
    fclose(Fp);
    if (!Ok)
      continue;
    f64 Tot = 0;
    for (u32 V : N)
      Tot += V;
    if (Tot <= 0)
      continue;
    for (size_t I = 0; I < N.size(); ++I)
      Sum[I] += f64(N[I]) / Tot;
    ++NFiles;
  }
  if (!NFiles)
    return false;
  std::unique_ptr<sig_counts> Cnt(new sig_counts());
  f64 Tot = 0;
  for (f64 V : Sum)
    Tot += V;
  for (int I = 0; I < NC; ++I)
  {
    const int C = I < SigNCtx ? I : RefJCtx0 + (I - SigNCtx);
    for (int S = 0; S < 257; ++S)
    {
      f64 V = Sum[size_t(I) * 257 + S] / Tot * 2147483648.0;
      Cnt->N[C][S] = V > 0 ? u32(Max(1.0, V + 0.5)) : 0;
    }
  }
  std::unique_ptr<sig_model> Mo(new sig_model());
  BuildSigModel(*Cnt, nullptr, 1e9, Mo.get());
  std::vector<u8> Bytes;
  EncodeSigModel12(*Mo, &Bytes, 0);
  FILE* Fp = fopen(Out, "wb");
  if (!Fp)
    return false;
  fwrite(Bytes.data(), 1, Bytes.size(), Fp);
  fclose(Fp);
  int NHas = 0;
  for (int C = 0; C < SigNCtxAll; ++C)
    NHas += Mo->Has[C];
  printf("default significance model: %d dumps, %d contexts, %zu bytes -> %s\n", NFiles, NHas, Bytes.size(), Out);
  return true;
}


subband_code
EncodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, int Cut, int Bpc, f64 Rounding,
                  const sig_coder& Sc)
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

  if (Sc.Counts)
  { /* count the masks only */
    if (T.Height > 0)
      EncNodeJ<true>(C, &Sc, 0, 0, P);
    Res.Empty = false;
    Res.TopAbs = i16(TopAbs);
    Res.CutAbs = i16(CutAbs);
    return Res;
  }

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
    EncNodeJ<false>(C, &Sc, 0, 0, P);
  }

  Res.Empty = false;
  Res.TopAbs = i16(TopAbs);
  Res.CutAbs = i16(CutAbs);
  Res.NGroups = NGroups;
  Res.TopKey = TopKey;
  return Res;
}

void
DecodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, i16 TopAbs, i16 CutAbs, i16 LowAbs,
                  int Bpc, f64 RecOffset, f64 Rounding, const sig_model& Model)
{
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
    DecNodeJ(C, &Model, 0, 0, P);
  }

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
}


} // namespace idx2

