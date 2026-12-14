/* idx2 GPU codec (see idx2Gpu.h): stream v7 (progressive off, Source/Core/idx2V7Format.h) and the units of the v1.2
files (progressive on, idx2GpuV12.cuh). Layout and arithmetic follow the CPU code (Source/Core/idx2Plan.h: the plan;
the transform: CDF 9/7 lifting per level with polynomial boundary extension, separable axes; weights, quantizer):
- encoder: the value range and centre (KMinMax), per level the fused lifting (KLift3F 3D / KLift2D(W) XY, the detail
  coefficients unit-major plus the per-unit maxima), then KEncode5 per unit (node planes, raw tails, frame counts),
  then Compress7 (idx2GpuV7.cuh): the warps (K7Cand, K7Warps), the tails moved in place (KMove7), the exponent table
  (KSegTab7, K7TopTable), the frame records and the histogram (KRecord7), the model (K7Model1-3), the symbols
  (KRansEnc7), the warp directory and the segments (K7Tail, KGather7);
- decoder (Decompress7): the exponent table (KTopTableDec, KSegTablesDec7, KNEList7), the model and the warp directory
  (host), the decoding tables (K7DTabs), the symbols (KBfs7), the coefficients (KRecon), the inverse lifting (KLift3J /
  KLift2D, the per-axis kernels for the coarsest and small levels, KSepAll for the separable axes). */

#include "idx2Gpu.h"

#include "../Core/idx2Plan.h"
#include "../Core/idx2V7Format.h"

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <cuda/functional>
#include <cuda/std/functional>

#include <algorithm>
#include <array>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <map>

namespace idx2gpu
{

#include "idx2GpuBits.cuh"

#define CK(x)                                                                                        \
  do                                                                                                 \
  {                                                                                                  \
    cudaError_t E_ = (x);                                                                            \
    if (E_ != cudaSuccess)                                                                           \
    {                                                                                                \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(E_), __FILE__, __LINE__);       \
      return false;                                                                                  \
    }                                                                                                \
  } while (0)

constexpr int MaxNP = 32;    // planes per unit (P <= 31: magnitudes fit in 32 bits)

constexpr double Alpha97 = -1.586134342059924;
constexpr double Beta97 = -0.052980118572961;
constexpr double Gamma97 = 0.882911075530934;
constexpr double Delta97 = 0.443506852043971;
constexpr double K97 = 1.230174104914001;

/* Double-float number (hi + lo, ~48-bit mantissa): the high-precision transform on GPUs with slow FP64 (the FP32 pipes
do the arithmetic). Error-free transforms with explicit FMAs (not contracted or reassociated by the compiler). */
struct df64
{
  float hi, lo;
  df64() = default;
  __host__ __device__ constexpr df64(float H, float L) : hi(H), lo(L) {}
  __host__ __device__ constexpr df64(double D) : hi(float(D)), lo(float(D - double(float(D)))) {}
  __host__ __device__ constexpr df64(float F) : hi(F), lo(0.f) {}
  __host__ __device__ df64(int I) : df64(double(I)) {}
  __host__ __device__ explicit operator double() const { return double(hi) + double(lo); }
  __host__ __device__ explicit operator float() const { return hi + lo; }
};

#if defined(__CUDA_ARCH__)
#define DF_ADD(a, b) __fadd_rn(a, b)
#define DF_SUB(a, b) __fsub_rn(a, b)
#define DF_MUL(a, b) __fmul_rn(a, b)
#else
#define DF_ADD(a, b) ((a) + (b))
#define DF_SUB(a, b) ((a) - (b))
#define DF_MUL(a, b) ((a) * (b))
#endif

/* (the _rn intrinsics are never contracted into FMAs: the error terms stay exact) */
__host__ __device__ __forceinline__ df64
QuickTwoSum(float A, float B) // |A| >= |B|
{
  const float S = DF_ADD(A, B);
  return df64(S, DF_SUB(B, DF_SUB(S, A)));
}

__host__ __device__ __forceinline__ df64
operator+(df64 A, df64 B)
{
  const float S = DF_ADD(A.hi, B.hi), Bb = DF_SUB(S, A.hi);
  float E = DF_ADD(DF_SUB(A.hi, DF_SUB(S, Bb)), DF_SUB(B.hi, Bb));
  E = DF_ADD(E, DF_ADD(A.lo, B.lo));
  return QuickTwoSum(S, E);
}

__host__ __device__ __forceinline__ df64
operator-(df64 A)
{
  return df64(-A.hi, -A.lo);
}

__host__ __device__ __forceinline__ df64
operator-(df64 A, df64 B)
{
  return A + (-B);
}

__host__ __device__ __forceinline__ df64
operator*(df64 A, df64 B)
{
  const float P = DF_MUL(A.hi, B.hi);
  float E = fmaf(A.hi, B.hi, -P);
  E = fmaf(A.hi, B.lo, E);
  E = fmaf(A.lo, B.hi, E);
  return QuickTwoSum(P, E);
}

__host__ __device__ __forceinline__ df64& operator+=(df64& A, df64 B) { return A = A + B; }
__host__ __device__ __forceinline__ df64& operator-=(df64& A, df64 B) { return A = A - B; }
__host__ __device__ __forceinline__ df64& operator*=(df64& A, df64 B) { return A = A * B; }
__host__ __device__ __forceinline__ bool operator<(df64 A, df64 B) { return A.hi < B.hi || (A.hi == B.hi && A.lo < B.lo); }
__host__ __device__ __forceinline__ bool operator>(df64 A, df64 B) { return B < A; }

__host__ __device__ __forceinline__ df64
Abs(df64 A)
{
  return A.hi < 0.f ? -A : A;
}

/* floor(A) for 0 <= A, saturated to Max (float arithmetic only: hi carries the integer part above 2^24) */
__device__ __forceinline__ uint32_t
FloorU32(df64 A, uint32_t Max)
{
  const float H = A.hi, L = A.lo;
  if (!(H < 4294967296.f))
    return Max;
  int64_t M;
  if (H >= 16777216.f) // H is an integer
    M = int64_t(__float2uint_rz(H)) + __float2int_rd(L);
  else
  {
    const float Fh = floorf(H);
    M = int64_t(__float2uint_rz(Fh)) + __float2int_rd(__fadd_rn(__fsub_rn(H, Fh), L));
  }
  return M < 0 ? 0u : uint32_t(min(int64_t(Max), M));
}

/* v + Off in the wider of the two types, converted to To */
template <typename To, typename Ti> __device__ __forceinline__ To
AddOff(Ti V, double Off)
{
  if (sizeof(To) > sizeof(Ti))
    return To(V) + To(Off);
  return To(V + Ti(Off));
}

/* AddOff with OffF = float(Off) converted on the host: for float + float the compiler otherwise rematerializes the FP64
conversion float(Off) from the constant bank next to every use (KLift3F: 28% FP64-pipe activity) */
template <typename To, typename Ti> __device__ __forceinline__ To
AddOffF(Ti V, double Off, float OffF)
{
  if constexpr (sizeof(To) == 4 && sizeof(Ti) == 4)
    return To(V + OffF);
  else
    return AddOff<To, Ti>(V, Off);
}



/* ------------------------------------------------------------------------------------------------
Lifting: a block holds NL lines of n samples in shared memory (position-major: sh[p * NLp + line]); the
lifting steps run in parallel over the positions of one parity.
------------------------------------------------------------------------------------------------ */

template <typename Real> __device__ __forceinline__ Real
ExtL(const Real* X, int NLp, int N)
{ // position -1 from positions 1, 3, 5 (order 2), as ExtLeft
  Real A = X[1 * NLp];
  if (N >= 6)
    return Real(3) * A - Real(3) * X[3 * NLp] + X[5 * NLp];
  if (N >= 4)
    return Real(2) * A - X[3 * NLp];
  return A;
}

/* lifting step / scaling on the lattice of stride St (positions I * St, I < N) of NL lines in shared memory */
template <typename Real> __device__ __forceinline__ void
LiftStepShS(Real* Sh, int N, int NL, int NLp, int St, int Parity, Real Coef)
{
  const int Half = Parity ? N / 2 : (N + 1) / 2;
  const int S = St * NLp;
  const bool P2 = (NL & (NL - 1)) == 0;
  const int Lnl = __ffs(NL) - 1;
  for (int Idx = threadIdx.x; Idx < Half * NL; Idx += blockDim.x)
  {
    const int Li = P2 ? Idx & (NL - 1) : Idx % NL, K = P2 ? Idx >> Lnl : Idx / NL, I = 2 * K + Parity;
    Real* X = Sh + Li;
    Real L, R;
    if (I > 0)
      L = X[(I - 1) * S];
    else
    {
      Real A = X[1 * S];
      L = N >= 6 ? Real(3) * A - Real(3) * X[3 * S] + X[5 * S] : (N >= 4 ? Real(2) * A - X[3 * S] : A);
    }
    if (I + 1 < N)
      R = X[(I + 1) * S];
    else
    {
      Real A = X[(N - 2) * S];
      R = N >= 6 ? Real(3) * A - Real(3) * X[(N - 4) * S] + X[(N - 6) * S] : (N >= 4 ? Real(2) * A - X[(N - 4) * S] : A);
    }
    X[I * S] += Coef * (L + R);
  }
  __syncthreads();
}

template <typename Real> __device__ __forceinline__ void
ScaleShS(Real* Sh, int N, int NL, int NLp, int St, Real Even, Real Odd)
{
  const bool P2 = (NL & (NL - 1)) == 0;
  const int Lnl = __ffs(NL) - 1;
  for (int Idx = threadIdx.x; Idx < N * NL; Idx += blockDim.x)
  {
    const int Li = P2 ? Idx & (NL - 1) : Idx % NL, I = P2 ? Idx >> Lnl : Idx / NL;
    Sh[I * St * NLp + Li] *= (I & 1) ? Odd : Even;
  }
  __syncthreads();
}

/* LiftStepShS / ScaleShS for 32 lines and 256 threads: a thread keeps its line (lane) and the positions of its warp
(K = warp + 8 j: a pointer stepped by 16 positions), the two line-end items are peeled (the polynomial extensions);
the same operations on the same values */
template <typename Real> __device__ __forceinline__ void
LiftStepSh32(Real* Sh, int N, int NLp, int St, int Parity, Real Coef)
{
  const int Li = threadIdx.x & 31, W = threadIdx.x >> 5;
  const int Half = Parity ? N / 2 : (N + 1) / 2;
  const int S = St * NLp;
  Real* X = Sh + Li;
  auto Generic = [&](int I) {
    Real L, R;
    if (I > 0)
      L = X[(I - 1) * S];
    else
    {
      Real A = X[1 * S];
      L = N >= 6 ? Real(3) * A - Real(3) * X[3 * S] + X[5 * S] : (N >= 4 ? Real(2) * A - X[3 * S] : A);
    }
    if (I + 1 < N)
      R = X[(I + 1) * S];
    else
    {
      Real A = X[(N - 2) * S];
      R = N >= 6 ? Real(3) * A - Real(3) * X[(N - 4) * S] + X[(N - 6) * S] : (N >= 4 ? Real(2) * A - X[(N - 4) * S] : A);
    }
    X[I * S] += Coef * (L + R);
  };
  const int KLo = Parity ? 0 : 1;                                        // interior: I = 2 K + Parity > 0 ..
  const int KHi = (2 * (Half - 1) + Parity + 1 < N) ? Half : Half - 1;  // .. and I + 1 < N
  if (Half > 0)
  {
    if (!Parity && W == 0)
      Generic(0);
    if (KHi < Half && (Half - 1) % 8 == W && !(Half - 1 == 0 && !Parity))
      Generic(2 * (Half - 1) + Parity);
  }
  int K = W < KLo ? W + 8 : W;
  Real* P = X + (2 * K + Parity) * S;
  for (; K < KHi; K += 8, P += 16 * S)
  {
    const Real L = P[-S], R = P[S];
    P[0] += Coef * (L + R);
  }
  __syncthreads();
}

template <typename Real> __device__ __forceinline__ void
ScaleSh32(Real* Sh, int N, int NLp, int St, Real Even, Real Odd)
{
  const int Li = threadIdx.x & 31, W = threadIdx.x >> 5;
  const int S = St * NLp;
  const Real F = (W & 1) ? Odd : Even; // I = W + 8 j: the parity of W
  Real* P = Sh + Li + W * S;
  for (int I = W; I < N; I += 8, P += 8 * S)
    P[0] *= F;
  __syncthreads();
}

/* Lines: line l = (i, j) with i = l % Ni, j = l / Ni starts at Base + i * Si + j * Sj; its samples are Sa
apart. Mode 0: natural order; 1 (forward separable): stored in Mallat order (even samples first);
2 (inverse separable): loaded from Mallat order. XMajor: consecutive positions are contiguous in memory
(the load/store loops run along positions); otherwise consecutive lines are contiguous. */
template <typename Real> __global__ void
KLift(Real* Base, int N, int64_t Sa, int Ni, int64_t Si, int64_t Sj, int64_t NLines, int NL, int Forward,
      int Mode, int XMajor)
{ // (per-line base addresses once per block, shift indexing for power-of-two line counts: the 64-bit div/mod and the
  // integer divisions per element made it ALU-bound)
  extern __shared__ unsigned char SmemRaw[];
  Real* Sh = (Real*)SmemRaw;
  __shared__ int64_t LBase[64]; // NL <= 64
  const int NLp = NL + 1;
  const int64_t L0 = int64_t(blockIdx.x) * NL;
  const int Nl = int(min(int64_t(NL), NLines - L0));
  const int H = (N + 1) / 2;
  if (threadIdx.x < Nl)
  {
    const int64_t L = L0 + threadIdx.x;
    LBase[threadIdx.x] = (L % Ni) * Si + (L / Ni) * Sj;
  }
  __syncthreads();
  const bool P2 = !XMajor && (Nl & (Nl - 1)) == 0;
  const int Lnl = __ffs(Nl) - 1;
  for (int Idx = threadIdx.x; Idx < Nl * N; Idx += blockDim.x)
  {
    int Li, P;
    if (XMajor) { Li = Idx / N; P = Idx % N; }
    else if (P2) { Li = Idx & (Nl - 1); P = Idx >> Lnl; }
    else { Li = Idx % Nl; P = Idx / Nl; }
    const int Q = (Mode == 2) ? ((P & 1) ? H + (P >> 1) : (P >> 1)) : P;
    Sh[P * NLp + Li] = Base[LBase[Li] + Q * Sa];
  }
  __syncthreads();
  if (Forward)
  {
    LiftStepShS(Sh, N, Nl, NLp, 1, 1, Real(Alpha97));
    LiftStepShS(Sh, N, Nl, NLp, 1, 0, Real(Beta97));
    LiftStepShS(Sh, N, Nl, NLp, 1, 1, Real(Gamma97));
    LiftStepShS(Sh, N, Nl, NLp, 1, 0, Real(Delta97));
    ScaleShS(Sh, N, Nl, NLp, 1, Real(1.0 / K97), Real(K97));
  }
  else
  {
    ScaleShS(Sh, N, Nl, NLp, 1, Real(K97), Real(1.0 / K97));
    LiftStepShS(Sh, N, Nl, NLp, 1, 0, Real(-Delta97));
    LiftStepShS(Sh, N, Nl, NLp, 1, 1, Real(-Gamma97));
    LiftStepShS(Sh, N, Nl, NLp, 1, 0, Real(-Beta97));
    LiftStepShS(Sh, N, Nl, NLp, 1, 1, Real(-Alpha97));
  }
  for (int Idx = threadIdx.x; Idx < Nl * N; Idx += blockDim.x)
  {
    int Li, P;
    if (XMajor) { Li = Idx / N; P = Idx % N; }
    else if (P2) { Li = Idx & (Nl - 1); P = Idx >> Lnl; }
    else { Li = Idx % Nl; P = Idx / Nl; }
    const int Q = (Mode == 1) ? ((P & 1) ? H + (P >> 1) : (P >> 1)) : P;
    Base[LBase[Li] + Q * Sa] = Sh[P * NLp + Li];
  }
}


/* Separable axis: every pass of the 1D multi-level transform of NL lines in one launch. The passes work in place on
the lattices of stride 2^k (as the coarsest level does); the Mallat order is applied when storing (forward) or
loading (inverse): position p of pass j = ctz(p) (q = p >> j odd) goes to ceil(Ext[j] / 2) + q / 2, the final
low pass p >> Kp to p >> Kp. Type conversion and centring of the input (forward) or output (inverse). */
template <typename Ti, typename To, typename Real> __global__ void
KSepAll(const Ti* In, To* Out, int N, int64_t Sa, int Ni, int64_t Si, int64_t Sj, int64_t NLines, int NL, int NPasses,
        int Forward, int XMajor, double OffInD, double OffOutD, int64_t OSa, int64_t OSi, int64_t OSj, int64_t OOff,
        bool Fast32 = true)
{ // Fast32: the 32-line path (LiftStepSh32) when the shape allows
  extern __shared__ unsigned char SmemRaw[];
  const double OffIn = -OffInD, OffOut = OffOutD;
  const int NLp = NL + 1;
  Real* A = (Real*)SmemRaw;
  const int64_t L0 = int64_t(blockIdx.x) * NL;
  const int Nl = int(min(int64_t(NL), NLines - L0));
  __shared__ int Ext[32];       // extent of each pass
  __shared__ int64_t LBase[32], OBase[32]; // address of each line in In and Out (NL <= 32)
  int E = N, Kp = 0;
  for (int K = 0; K < NPasses; ++K)
  {
    if (threadIdx.x == 0)
      Ext[K] = E;
    if (E >= 2)
      Kp = K + 1;
    E = (E + 1) / 2;
  }
  if (threadIdx.x < Nl)
  {
    const int64_t L = L0 + threadIdx.x;
    LBase[threadIdx.x] = (L % Ni) * Si + (L / Ni) * Sj;
    OBase[threadIdx.x] = (L % Ni) * OSi + (L / Ni) * OSj + OOff;
  }
  __syncthreads();
  const bool P2 = !XMajor && (Nl & (Nl - 1)) == 0;
  const int Lnl = __ffs(Nl) - 1;
  auto Mallat = [&](int P) -> int {
    if (P == 0)
      return 0;
    const int J = min(Kp, __ffs(P) - 1);
    if (J >= Kp)
      return P >> Kp;
    const int Q = P >> J;
    return ((Ext[J] + 1) >> 1) + (Q >> 1);
  };
  if (Nl == 32 && blockDim.x == 256 && !XMajor && N <= 256 && Fast32)
  { /* 32 lines, 256 threads: a thread keeps line Li = lane and positions P = warp + 8 j (incremental addresses,
    the Mallat order from a table) */
    __shared__ int MQ[256]; // (static shared memory counts against the 96 KB the launches request)
    for (int P = threadIdx.x; P < N; P += blockDim.x)
      MQ[P] = Mallat(P);
    const int Li = threadIdx.x & 31, W = threadIdx.x >> 5;
    const Ti* Src = In + LBase[Li];
    __syncthreads();
    constexpr int LB = 8;
    for (int P0 = W; P0 < N; P0 += 8 * LB)
    {
      Ti Vl[LB];
#pragma unroll
      for (int K = 0; K < LB; ++K)
      {
        const int P = P0 + 8 * K;
        if (P < N)
          Vl[K] = Src[int64_t(Forward ? P : MQ[P]) * Sa];
      }
#pragma unroll
      for (int K = 0; K < LB; ++K)
      {
        const int P = P0 + 8 * K;
        if (P < N)
          A[P * NLp + Li] = AddOff<Real, Ti>(Vl[K], OffIn);
      }
    }
    __syncthreads();
    if (Forward)
      for (int K = 0; K < Kp; ++K)
      {
        const int Nk = Ext[K], St = 1 << K;
        LiftStepSh32(A, Nk, NLp, St, 1, Real(Alpha97));
        LiftStepSh32(A, Nk, NLp, St, 0, Real(Beta97));
        LiftStepSh32(A, Nk, NLp, St, 1, Real(Gamma97));
        LiftStepSh32(A, Nk, NLp, St, 0, Real(Delta97));
        ScaleSh32(A, Nk, NLp, St, Real(1.0 / K97), Real(K97));
      }
    else
      for (int K = Kp - 1; K >= 0; --K)
      {
        const int Nk = Ext[K], St = 1 << K;
        ScaleSh32(A, Nk, NLp, St, Real(K97), Real(1.0 / K97));
        LiftStepSh32(A, Nk, NLp, St, 0, Real(-Delta97));
        LiftStepSh32(A, Nk, NLp, St, 1, Real(-Gamma97));
        LiftStepSh32(A, Nk, NLp, St, 0, Real(-Beta97));
        LiftStepSh32(A, Nk, NLp, St, 1, Real(-Alpha97));
      }
    To* Dst = Out + OBase[Li];
    for (int P = W; P < N; P += 8)
      Dst[int64_t(Forward ? MQ[P] : P) * OSa] = AddOff<To, Real>(A[P * NLp + Li], OffOut);
    return;
  }
  constexpr int LB = 8; // loads in flight per thread before their shared-memory stores
  for (int I0 = threadIdx.x; I0 < Nl * N; I0 += LB * blockDim.x)
  {
    Ti Vl[LB];
    int Sp[LB];
#pragma unroll
    for (int K = 0; K < LB; ++K)
    {
      const int Idx = I0 + K * blockDim.x;
      Sp[K] = -1;
      if (Idx < Nl * N)
      {
        int Li, P;
        if (XMajor) { Li = Idx / N; P = Idx % N; }
        else if (P2) { Li = Idx & (Nl - 1); P = Idx >> Lnl; }
        else { Li = Idx % Nl; P = Idx / Nl; }
        const int Q = Forward ? P : Mallat(P);
        Vl[K] = In[LBase[Li] + int64_t(Q) * Sa];
        Sp[K] = P * NLp + Li;
      }
    }
#pragma unroll
    for (int K = 0; K < LB; ++K)
      if (Sp[K] >= 0)
        A[Sp[K]] = AddOff<Real, Ti>(Vl[K], OffIn);
  }
  __syncthreads();
  if (Forward)
  {
    for (int K = 0; K < Kp; ++K)
    {
      const int Nk = Ext[K], St = 1 << K;
      LiftStepShS(A, Nk, Nl, NLp, St, 1, Real(Alpha97));
      LiftStepShS(A, Nk, Nl, NLp, St, 0, Real(Beta97));
      LiftStepShS(A, Nk, Nl, NLp, St, 1, Real(Gamma97));
      LiftStepShS(A, Nk, Nl, NLp, St, 0, Real(Delta97));
      ScaleShS(A, Nk, Nl, NLp, St, Real(1.0 / K97), Real(K97));
    }
  }
  else
  {
    for (int K = Kp - 1; K >= 0; --K)
    {
      const int Nk = Ext[K], St = 1 << K;
      ScaleShS(A, Nk, Nl, NLp, St, Real(K97), Real(1.0 / K97));
      LiftStepShS(A, Nk, Nl, NLp, St, 0, Real(-Delta97));
      LiftStepShS(A, Nk, Nl, NLp, St, 1, Real(-Gamma97));
      LiftStepShS(A, Nk, Nl, NLp, St, 0, Real(-Beta97));
      LiftStepShS(A, Nk, Nl, NLp, St, 1, Real(-Alpha97));
    }
  }
  for (int Idx = threadIdx.x; Idx < Nl * N; Idx += blockDim.x)
  {
    int Li, P;
    if (XMajor) { Li = Idx / N; P = Idx % N; }
    else if (P2) { Li = Idx & (Nl - 1); P = Idx >> Lnl; }
    else { Li = Idx % Nl; P = Idx / Nl; }
    const int Q = Forward ? Mallat(P) : P;
    Out[OBase[Li] + int64_t(Q) * OSa] = AddOff<To, Real>(A[P * NLp + Li], OffOut);
  }
}

template <typename Real> __global__ void
KExtractLowPass(const Real* A, const int3 D, Real* B, const int3 N, const int3 S)
{
  int64_t Total = int64_t(N.x) * N.y * N.z;
  for (int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; I < Total; I += int64_t(gridDim.x) * blockDim.x)
  {
    int X = int(I % N.x);
    int64_t R = I / N.x;
    int Y = int(R % N.y), Z = int(R / N.y);
    B[I] = A[(int64_t(Z) * S.z * D.y + int64_t(Y) * S.y) * D.x + int64_t(X) * S.x];
  }
}

template <typename Real> __global__ void
KInsertLowPass(Real* A, const int3 D, const Real* B, const int3 N, const int3 S)
{
  int64_t Total = int64_t(N.x) * N.y * N.z;
  for (int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; I < Total; I += int64_t(gridDim.x) * blockDim.x)
  {
    int X = int(I % N.x);
    int64_t R = I / N.x;
    int Y = int(R % N.y), Z = int(R / N.y);
    A[(int64_t(Z) * S.z * D.y + int64_t(Y) * S.y) * D.x + int64_t(X) * S.x] = B[I];
  }
}

template <typename To, typename Ti> __global__ void
KConvert(To* Dst, const Ti* Src, int64_t N, double Off = 0)
{
  for (int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; I < N; I += int64_t(gridDim.x) * blockDim.x)
    Dst[I] = AddOff<To, Ti>(Src[I], Off);
}

/* the output grid of a downsampled or region decode: Out[x, y, z] (dims N) = Src[F + (x, y, z) * St] + Off (Src: dims D) */
template <typename To, typename Ti> __global__ void
KSample(To* Out, const int3 N, const Ti* Src, const int3 D, const int3 F, const int3 St, double Off)
{
  const int64_t Total = int64_t(N.x) * N.y * N.z;
  for (int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; I < Total; I += int64_t(gridDim.x) * blockDim.x)
  {
    const int X = int(I % N.x);
    const int64_t R = I / N.x;
    const int Y = int(R % N.y), Z = int(R / N.y);
    Out[I] = AddOff<To, Ti>(Src[(int64_t(F.z + Z * St.z) * D.y + (F.y + Y * St.y)) * D.x + F.x + int64_t(X) * St.x], Off);
  }
}


/* (a part) a level's window W (dims WD, first position WLo of the level) gathered into a compact array: the positions
from the level array A (dims LD), the low pass (the positions even along the halved axes: Sd = 2 there) from the
coarser level's lifted window P (dims PD, first position PLo; zero past it); P null (the coarsest level): all from A */
template <typename Real> __global__ void
KWinGather(Real* W, const int3 WD, const int3 WLo, const Real* A, const int3 LD, const Real* P, const int3 PD,
           const int3 PLo, const int3 Sd)
{
  const int64_t Total = int64_t(WD.x) * WD.y * WD.z;
  for (int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; I < Total; I += int64_t(gridDim.x) * blockDim.x)
  {
    const int X = int(I % WD.x);
    const int64_t R = I / WD.x;
    const int Y = int(R % WD.y), Z = int(R / WD.y);
    const int Gx = WLo.x + X, Gy = WLo.y + Y, Gz = WLo.z + Z;
    if (P && Gx % Sd.x == 0 && Gy % Sd.y == 0 && Gz % Sd.z == 0)
    {
      const int Px = Gx / Sd.x - PLo.x, Py = Gy / Sd.y - PLo.y, Pz = Gz / Sd.z - PLo.z;
      W[I] = (Px >= 0 && Px < PD.x && Py >= 0 && Py < PD.y && Pz >= 0 && Pz < PD.z)
               ? P[(int64_t(Pz) * PD.y + Py) * PD.x + Px]
               : Real(0);
    }
    else
      W[I] = A[(int64_t(Gz) * LD.y + Gy) * LD.x + Gx];
  }
}


/* ------------------------------------------------------------------------------------------------
Fused one-level 3D lifting (single pass per level). A block owns an XY tile (TX x TY interior, 4-sample
halo on the lifted axes) and streams through z. Forward: per z-slice, X then Y lifting in shared memory,
then each interior column feeds a streaming Z lifting (in-place in a 16-slot ring per column, steps
scheduled lazily so that every step sees the same operands as the CPU's whole-line lifting, including the
order-2 polynomial extension at both ends). Inverse: Z first on every column of the halo tile, then per
output slice Y and X. Same arithmetic as KLift/StepRow (bit-identical with --fmad=false).
------------------------------------------------------------------------------------------------ */

constexpr int ZRing = 16;

template <typename Real> __device__ __forceinline__ Real
ZAt(const Real* Rg, int NT, int P)
{
  return Rg[(P & (ZRing - 1)) * NT];
}

template <typename Real> __device__ __forceinline__ Real
ZExtL(const Real* Rg, int NT, int N)
{
  Real A = ZAt(Rg, NT, 1);
  if (N >= 6)
    return Real(3) * A - Real(3) * ZAt(Rg, NT, 3) + ZAt(Rg, NT, 5);
  if (N >= 4)
    return Real(2) * A - ZAt(Rg, NT, 3);
  return A;
}

template <typename Real> __device__ __forceinline__ Real
ZExtR(const Real* Rg, int NT, int N)
{
  Real A = ZAt(Rg, NT, N - 2);
  if (N >= 6)
    return Real(3) * A - Real(3) * ZAt(Rg, NT, N - 4) + ZAt(Rg, NT, N - 6);
  if (N >= 4)
    return Real(2) * A - ZAt(Rg, NT, N - 4);
  return A;
}

/* lifting of the rows (Dir 0) or columns (Dir 1) of a tile segment in shared memory: T[y * Ld + x], tile
extent (TX + 8) x (TY + 8); the segment covers global positions [G0, G0 + W) of a line of N samples, lines
[L0, L0 + Nl) are processed. Positions whose neighbours are outside the segment (and not at the line ends)
are left as they are (halo). Items map to threads with compile-time divisors. */
template <typename Real, int TX, int TY, int NB, int Dir> __device__ __forceinline__ void
TileStep(Real* T, int G0, int W, int N, int L0, int Nl, int Q, Real C)
{
  constexpr int Ld = TX + 9, EX = TX + 8, EY = TY + 8, SS = EY * Ld;
  constexpr int HalfP = Dir == 0 ? EX / 2 : EY / 2; // positions of one parity (max)
  constexpr int NLines = Dir == 0 ? EY : EX;
  const int First = ((G0 & 1) == Q) ? 0 : 1;
  for (int Item = threadIdx.x; Item < HalfP * NLines * NB; Item += blockDim.x)
  {
    int Line, I2;
    if (Dir == 0) { Line = Item / HalfP; I2 = Item % HalfP; }
    else { Line = Item % (NLines * NB); I2 = Item / (NLines * NB); }
    const int Bs = Line / NLines;
    Line -= Bs * NLines;
    const int I = First + 2 * I2;
    if (I >= W || Line >= Nl)
      continue;
    const int Li = L0 + Line, G = G0 + I;
    Real* X = (Dir == 0 ? T + Li * Ld : T + Li) + Bs * SS;
    constexpr int S = Dir == 0 ? 1 : Ld;
    Real L, R;
    if (I > 0)
      L = X[(I - 1) * S];
    else if (G == 0)
    { // ExtL from positions 1, 3, 5 (local = global here)
      Real A = X[1 * S];
      L = N >= 6 ? Real(3) * A - Real(3) * X[3 * S] + X[5 * S] : (N >= 4 ? Real(2) * A - X[3 * S] : A);
    }
    else
      continue;
    if (I + 1 < W)
      R = X[(I + 1) * S];
    else if (G + 1 == N)
    {
      Real A = X[(I - 1) * S]; // N - 2
      R = N >= 6 ? Real(3) * A - Real(3) * X[(I - 3) * S] + X[(I - 5) * S] : (N >= 4 ? Real(2) * A - X[(I - 3) * S] : A);
    }
    else
      continue;
    X[I * S] += C * (L + R);
  }
  __syncthreads();
}

template <typename Real, int TX, int TY, int NB, int Dir> __device__ __forceinline__ void
TileScale(Real* T, int G0, int W, int L0, int Nl, Real Even, Real Odd)
{
  constexpr int Ld = TX + 9, EX = TX + 8, EY = TY + 8, SS = EY * Ld;
  constexpr int NP = Dir == 0 ? EX : EY, NLines = Dir == 0 ? EY : EX;
  for (int Item = threadIdx.x; Item < NP * NLines * NB; Item += blockDim.x)
  {
    int Line, I;
    if (Dir == 0) { Line = Item / NP; I = Item % NP; }
    else { Line = Item % (NLines * NB); I = Item / (NLines * NB); }
    const int Bs = Line / NLines;
    Line -= Bs * NLines;
    if (I >= W || Line >= Nl)
      continue;
    const int Li = L0 + Line;
    Real& V = Dir == 0 ? T[Bs * SS + Li * Ld + I] : T[Bs * SS + I * Ld + Li];
    V *= ((G0 + I) & 1) ? Odd : Even;
  }
  __syncthreads();
}

template <typename Real, int TX, int TY, int NB, int Dir> __device__ __forceinline__ void
TileLift(Real* T, int G0, int W, int N, int L0, int Nl, bool Fwd)
{
  if (N < 2)
    return;
  if (Fwd)
  {
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 1, Real(Alpha97));
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 0, Real(Beta97));
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 1, Real(Gamma97));
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 0, Real(Delta97));
    TileScale<Real, TX, TY, NB, Dir>(T, G0, W, L0, Nl, Real(1.0 / K97), Real(K97));
  }
  else
  {
    TileScale<Real, TX, TY, NB, Dir>(T, G0, W, L0, Nl, Real(K97), Real(1.0 / K97));
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 0, Real(-Delta97));
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 1, Real(-Gamma97));
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 0, Real(-Beta97));
    TileStep<Real, TX, TY, NB, Dir>(T, G0, W, N, L0, Nl, 1, Real(-Alpha97));
  }
}

/* whole-line lifting in registers of a segment that touches neither line end (the halo positions without both
neighbours are left as they are, as in TileStep); local parity = global parity (the segment starts at an even
position) */
template <typename Real, int W> __device__ __forceinline__ void
RegLift(Real (&X)[W], bool Fwd)
{
  if (Fwd)
  {
#pragma unroll
    for (int I = 1; I + 1 < W; I += 2) X[I] += Real(Alpha97) * (X[I - 1] + X[I + 1]);
#pragma unroll
    for (int I = 2; I + 1 < W; I += 2) X[I] += Real(Beta97) * (X[I - 1] + X[I + 1]);
#pragma unroll
    for (int I = 1; I + 1 < W; I += 2) X[I] += Real(Gamma97) * (X[I - 1] + X[I + 1]);
#pragma unroll
    for (int I = 2; I + 1 < W; I += 2) X[I] += Real(Delta97) * (X[I - 1] + X[I + 1]);
#pragma unroll
    for (int I = 0; I < W; ++I) X[I] *= (I & 1) ? Real(K97) : Real(1.0 / K97);
  }
  else
  {
#pragma unroll
    for (int I = 0; I < W; ++I) X[I] *= (I & 1) ? Real(1.0 / K97) : Real(K97);
#pragma unroll
    for (int I = 2; I + 1 < W; I += 2) X[I] += Real(-Delta97) * (X[I - 1] + X[I + 1]);
#pragma unroll
    for (int I = 1; I + 1 < W; I += 2) X[I] += Real(-Gamma97) * (X[I - 1] + X[I + 1]);
#pragma unroll
    for (int I = 2; I + 1 < W; I += 2) X[I] += Real(-Beta97) * (X[I - 1] + X[I + 1]);
#pragma unroll
    for (int I = 1; I + 1 < W; I += 2) X[I] += Real(-Alpha97) * (X[I - 1] + X[I + 1]);
  }
}

/* interior tiles: rows (Dir 0) or columns (Dir 1) [L0, L0 + Nl) of NB slices, one line per thread */
template <typename Real, int TX, int TY, int NB, int Dir> __device__ __forceinline__ void
RegLiftTile(Real* T, int L0, int Nl, bool Fwd)
{
  constexpr int Ld = TX + 9, SS = (TY + 8) * Ld, W = Dir == 0 ? TX + 8 : TY + 8;
  for (int Item = threadIdx.x; Item < Nl * NB; Item += blockDim.x)
  {
    const int Bs = Item / Nl, Li = L0 + Item % Nl;
    Real* P = T + Bs * SS + (Dir == 0 ? Li * Ld : Li);
    constexpr int S = Dir == 0 ? 1 : Ld;
    Real X[W];
#pragma unroll
    for (int I = 0; I < W; ++I) X[I] = P[I * S];
    RegLift<Real, W>(X, Fwd);
#pragma unroll
    for (int I = 0; I < W; ++I) P[I * S] = X[I];
  }
  __syncthreads();
}

/* table-driven Z lifting: ops of group K (after sample K entered the ring; group N: the tail). Op: (kind << 16)
| position, kind 0..3: lifting step, 4: emit. Built on the host (BuildZSched) with the same lazy schedule. */
template <typename Real, typename EmitF> __device__ __forceinline__ void
ZRun(const int* ZStart, const int* ZOps, int K, int N, const Real* C, Real* Rg, int NT, EmitF&& Emit)
{
  const int B = __ldg(&ZStart[K]), E = __ldg(&ZStart[K + 1]);
  for (int O = B; O < E; ++O)
  {
    const int Op = __ldg(&ZOps[O]);
    const int Kind = Op >> 16, P = Op & 0xFFFF;
    if (Kind == 4)
    {
      Emit(P);
      continue;
    }
    Real L = P > 0 ? ZAt(Rg, NT, P - 1) : ZExtL(Rg, NT, N);
    Real R = P + 1 < N ? ZAt(Rg, NT, P + 1) : ZExtR(Rg, NT, N);
    const Real Cf = Kind == 0 ? C[0] : Kind == 1 ? C[1] : Kind == 2 ? C[2] : C[3];
    Rg[(P & (ZRing - 1)) * NT] += Cf * (L + R);
  }
}

/* the detail coefficients of a level in unit-major raster layout (KRecon writes each non-empty unit's
leaves contiguously, x fastest over the subband grid; empty units are not written). Valid for levels whose subbands are
the parity classes of the brick on the lifted axes (Exps == nullptr: the level array layout) */
struct dense_desc
{
  const uint8_t* Exps;
  int64_t SubOff[8]; // per parity code (bit a: odd on lifted axis a): the subband's first unit, relative to the level's
  int SubU[8];       // ... and global (for Exps)
  int Lb[3];         // log2 of the brick dims
  int Ls[3];         // log2 of the subband dims
  int NBx, NBy, NL;  // bricks along x, y; leaves per unit
};

struct lift3_args
{
  int Nx, Ny, Nz; // level dims
  int Axes;       // lifted axes (bit a: axis a)
  int64_t Isx, Isy, Isz; // forward: input element strides (low pass of the finer level: 2 on lifted axes)
  int Lx, Ly, Lz; // inverse: low-pass array dims
  const int* ZStart; // Z schedule (BuildZSched) for Nz
  const int* ZOps;
  double Off;        // forward: subtracted from the input; inverse: added to the output
  dense_desc Dn;     // inverse: the coefficient layout
  int TileY0 = 0, OutY0 = 0, OutNy = 0; // KLift2D: first tile row; output row y -> y - OutY0 in planes of OutNy rows
  int ZKa = 0, ZKb = -1, ZPar = 0; // Z schedule steady range [ZKa, ZKb]: groups K of parity ZPar run the fixed
                                   // pattern (steps 0..3 at K - 1 .. K - 4, emit K - 4, K - 3), the others nothing
  float OffF = 0;                  // float(Off) (AddOffF)
  uint32_t* UMax = nullptr;        // forward: max |coefficient| per unit (float bits, atomicMax), unit map in Dn
  void* DnW = nullptr;             // forward (XY levels): detail coefficients unit-major (map in Dn), low pass to LowW
  void* LowW = nullptr;            // ... compact low pass, LwX x LwY per slice
  int LwX = 0, LwY = 0;
  int ZChunk = 0; // KLift3F: output slices per block along z (blockIdx.z; 0: the whole line)
  int ZCk0 = 0;   // KLift3F: z chunk of blockIdx.z = 0 (slab launches)
};

template <typename Real> __device__ __forceinline__ float
AbsF(Real V)
{
  return fabsf(float(V));
}

/* forward lifting, per-unit maxima: lanes hold the max |coefficient| of their column (one row y, x = x0 + lane) over a
z range of one brick; lanes of the same brick and x parity are combined, one atomic per (brick, x parity). Z: a slice
of the brick row, Zpar: the z parity of the values (lifted z). Uniform per warp (shuffles). */
__device__ __forceinline__ void
UnitMaxWarp(const lift3_args& A, int X, int Y, int Z, int Zpar, float M)
{
  const int Lane = threadIdx.x & 31;
  const int Bw = min(32, 1 << A.Dn.Lb[0]);
  for (int Mk = 2; Mk < Bw; Mk <<= 1)
    M = fmaxf(M, __shfl_xor_sync(0xFFFFFFFFu, M, Mk));
  if (M > 0.f && (Lane & (Bw - 1)) < 2)
  {
    const int Code = ((A.Axes & 1) ? (X & 1) : 0) | ((A.Axes & 2) ? (Y & 1) << 1 : 0) | ((A.Axes & 4) ? Zpar << 2 : 0);
    if (Code)
    {
      const int Bk = (X >> A.Dn.Lb[0]) + A.Dn.NBx * ((Y >> A.Dn.Lb[1]) + A.Dn.NBy * (Z >> A.Dn.Lb[2]));
      atomicMax(&A.UMax[A.Dn.SubU[Code] + Bk], __float_as_uint(M));
    }
  }
}

/* the same for one lane (columns that do not fill a warp row) */
__device__ __forceinline__ void
UnitMaxLane(const lift3_args& A, int X, int Y, int Z, int Zpar, float M)
{
  if (!(M > 0.f))
    return;
  const int Code = ((A.Axes & 1) ? (X & 1) : 0) | ((A.Axes & 2) ? (Y & 1) << 1 : 0) | ((A.Axes & 4) ? Zpar << 2 : 0);
  if (Code)
  {
    const int Bk = (X >> A.Dn.Lb[0]) + A.Dn.NBx * ((Y >> A.Dn.Lb[1]) + A.Dn.NBy * (Z >> A.Dn.Lb[2]));
    atomicMax(&A.UMax[A.Dn.SubU[Code] + Bk], __float_as_uint(M));
  }
}

/* Z lifting after sample K entered the ring: the steady pattern in straight-line code, the table elsewhere (same ops,
same order) */
template <typename Real, typename EmitF> __device__ __forceinline__ void
ZStep(const lift3_args& A, int K, const Real* C, Real* Rg, int NT, EmitF&& Emit)
{
  if (K >= A.ZKa && K <= A.ZKb)
  {
    if ((K & 1) == A.ZPar)
    {
      Rg[((K - 1) & (ZRing - 1)) * NT] += C[0] * (ZAt(Rg, NT, K - 2) + ZAt(Rg, NT, K));
      Rg[((K - 2) & (ZRing - 1)) * NT] += C[1] * (ZAt(Rg, NT, K - 3) + ZAt(Rg, NT, K - 1));
      Rg[((K - 3) & (ZRing - 1)) * NT] += C[2] * (ZAt(Rg, NT, K - 4) + ZAt(Rg, NT, K - 2));
      Rg[((K - 4) & (ZRing - 1)) * NT] += C[3] * (ZAt(Rg, NT, K - 5) + ZAt(Rg, NT, K - 3));
      Emit(K - 4);
      Emit(K - 3);
    }
  }
  else
    ZRun(A.ZStart, A.ZOps, K, A.Nz, C, Rg, NT, Emit);
}

/* Inverse lifting input at a fixed (x, y) for any z: the low pass (Low, at the even positions of the lifted axes) or
the detail coefficient (level array or the unit-major dense layout). The x, y parts are precomputed; for the dense
layout the coefficient bases of the two z parities are cached per brick row along z (the unit-empty test included). */
template <typename Real> struct coef_slot
{
  const Real* B0; // coefficients, even z (level array: the column base)
  const Real* B1; // odd z (nullptr: empty unit)
  int Lxy;        // low-pass xy offset, -1: not a low-pass column
  int Bxy, CodeXY, Rxy, Bz; // dense: brick (x, y part), subband code bits (x, y), raster offset (x, y), cached brick z
};

template <typename Real> __device__ __forceinline__ void
SlotInit(coef_slot<Real>& S, const lift3_args& A, const Real* C, int X, int Y)
{
  const int Sx = (A.Axes & 1) ? 1 : 0, Sy = (A.Axes & 2) ? 1 : 0;
  S.Lxy = ((!Sx || !(X & 1)) && (!Sy || !(Y & 1))) ? (Y >> Sy) * A.Lx + (X >> Sx) : -1;
  S.Bz = -1;
  if (!A.Dn.Exps)
  {
    S.B0 = S.B1 = C + (int64_t(Y) * A.Nx + X);
    S.Bxy = S.CodeXY = S.Rxy = 0;
    return;
  }
  const dense_desc& D = A.Dn;
  const int Qx = X & ((1 << D.Lb[0]) - 1), Qy = Y & ((1 << D.Lb[1]) - 1);
  S.CodeXY = (Sx ? (Qx & 1) : 0) | (Sy ? (Qy & 1) << 1 : 0);
  S.Bxy = (X >> D.Lb[0]) + D.NBx * (Y >> D.Lb[1]);
  S.Rxy = (Sx ? Qx >> 1 : Qx) + ((Sy ? Qy >> 1 : Qy) << D.Ls[0]);
  S.B0 = S.B1 = nullptr;
}

template <typename Real> __device__ __forceinline__ Real
SlotGet(coef_slot<Real>& S, const lift3_args& A, const Real* C, const Real* Low, int K)
{
  const int Sz = (A.Axes & 4) ? 1 : 0;
  if (S.Lxy >= 0 && (!Sz || !(K & 1)))
    return Low[int64_t(K >> Sz) * (int64_t(A.Lx) * A.Ly) + S.Lxy];
  if (!A.Dn.Exps)
    return S.B0[int64_t(K) * A.Nx * A.Ny];
  const dense_desc& D = A.Dn;
  const int Bz = K >> D.Lb[2];
  if (Bz != S.Bz)
  { // a new brick row along z: the two parities' units
    S.Bz = Bz;
    const int Bk = S.Bxy + D.NBx * D.NBy * Bz;
#pragma unroll
    for (int Zp = 0; Zp < 2; ++Zp)
    {
      const int Code = S.CodeXY | (Sz ? Zp << 2 : 0);
      const Real* P = nullptr;
      if (Code && __ldg(&D.Exps[D.SubU[Code] + Bk]))
        P = C + ((D.SubOff[Code] + Bk) * D.NL + S.Rxy);
      if (Zp == 0)
        S.B0 = P;
      else
        S.B1 = P;
    }
  }
  const int Qz = K & ((1 << D.Lb[2]) - 1);
  const Real* P = (Sz && (Qz & 1)) ? S.B1 : S.B0;
  return P ? P[(Sz ? Qz >> 1 : Qz) << (D.Ls[0] + D.Ls[1])] : Real(0);
}

/* Forward: In (type Ti, strided) -> Out (dense Real, level dims); NB z-slices per round of tile lifting. DN: the
detail coefficients unit-major instead (A.DnW, map in A.Dn, as KLift2D's), the low pass compact to A.LowW (LwX x LwY
per z pair) */
template <typename Ti, typename Real, int TX, int TY, int NB, bool UM = false, bool DN = false, bool V4 = false>
__global__ void __launch_bounds__(TX * TY, sizeof(Real) == 4 ? 2 : 1)
KLift3F(const Ti* In, Real* Out, lift3_args A)
{
  extern __shared__ unsigned char SmemRaw[];
  constexpr int NT = TX * TY;
  const int Hx = (A.Axes & 1) && A.Nx >= 2 ? 4 : 0, Hy = (A.Axes & 2) && A.Ny >= 2 ? 4 : 0;
  const bool LiftZ = (A.Axes & 4) && A.Nz >= 2;
  const int X0 = blockIdx.x * TX, Y0 = blockIdx.y * TY;
  // segments: 4-sample halo; a tile at the far end starts at <= N - 12 so that the right extension (N - 2, N - 4,
  // N - 6) sees samples that are still exact after the 4 steps
  const int Gx0 = Hx ? max(0, min(X0 - Hx, A.Nx - 12)) : X0, Gx1 = min(A.Nx, X0 + TX + Hx);
  const int Gy0 = Hy ? max(0, min(Y0 - Hy, A.Ny - 12)) : Y0, Gy1 = min(A.Ny, Y0 + TY + Hy);
  const int Wx = Gx1 - Gx0, Wy = Gy1 - Gy0;
  // interior tile: full halo on both lifted axes, the segments touch neither line end (register path)
  // per axis: full halo, the segment touches neither line end (register path along that axis)
  const bool InX = Hx && Gx0 == X0 - 4 && Gx1 == X0 + TX + 4 && Gx1 < A.Nx;
  const bool InY = Hy && Gy0 == Y0 - 4 && Gy1 == Y0 + TY + 4 && Gy1 < A.Ny;
  constexpr int Ld = TX + 8 + 1, SS = (TY + 8) * Ld;
  const Real Cz[4] = { Real(Alpha97), Real(Beta97), Real(Gamma97), Real(Delta97) };
  Real* T = (Real*)SmemRaw;   // [NB][(TY + 8) * Ld]
  const int Tid = threadIdx.x, Tx = Tid % TX, Ty = Tid / TX;
  constexpr int RS = NT;      // ring stride
  Real* Rg = T + NB * SS + Tid; // [ZRing * NT]
  const int X = X0 + Tx, Y = Y0 + Ty;
  /* z chunk: outputs [Z0, Z1) from inputs [Zs, Ze). An interior start enters 8 samples early in the steady range (the
  values at Z0 and beyond depend on samples >= Z0 - 5 only, so they are the whole line's, bit for bit); an end before
  the line's leaves the steady range only after Z1 - 1 is emitted (at Z1 + 4 at the latest) */
  int Z0 = 0, Z1 = A.Nz, Zs = 0, Ze = A.Nz;
  if (A.ZChunk > 0)
  {
    Z0 = (blockIdx.z + A.ZCk0) * A.ZChunk;
    Z1 = min(A.Nz, Z0 + A.ZChunk);
    Zs = Z0 - 8 >= A.ZKa ? Z0 - 8 : 0;
    Ze = Z1 + 5 <= A.ZKb ? Z1 + 5 : A.Nz;
  }
  const bool Mine = X < A.Nx && Y < A.Ny;
  const int64_t Plane = int64_t(A.Nx) * A.Ny;
  Real* const OutCol = Out + (int64_t(Y) * A.Nx + X); // this thread's column
  float Mx0 = 0.f, Mx1 = 0.f; // UMax: this column's max |coefficient| in the current z brick (even, odd z)
  const int Bzm = (1 << A.Dn.Lb[2]) - 1;
  Real* D0 = nullptr; // DN: this column's destination at even z (detail unit or compact low pass), odd z
  Real* D1 = nullptr;
  int64_t DzStep = 0, LPl = 0; // DN: one brick row along z; a compact low-pass plane
  int LsXY = 0, Lb2 = 0;
  bool LowCol = false; // DN: even z of this column is low pass
  if constexpr (DN)
  {
    const dense_desc& D = A.Dn;
    const int Sx = (A.Axes & 1) ? 1 : 0, Sy = (A.Axes & 2) ? 1 : 0;
    const int Qx = X & ((1 << D.Lb[0]) - 1), Qy = Y & ((1 << D.Lb[1]) - 1);
    const int CodeXY = (Sx ? (Qx & 1) : 0) | (Sy ? (Qy & 1) << 1 : 0);
    const int Bxy = (X >> D.Lb[0]) + D.NBx * (Y >> D.Lb[1]);
    const int Rxy = (Sx ? Qx >> 1 : Qx) + ((Sy ? Qy >> 1 : Qy) << D.Ls[0]);
    LsXY = D.Ls[0] + D.Ls[1];
    Lb2 = D.Lb[2];
    DzStep = int64_t(D.NBx) * D.NBy * D.NL;
    LPl = int64_t(A.LwX) * A.LwY;
    LowCol = CodeXY == 0;
    D1 = (Real*)A.DnW + ((D.SubOff[CodeXY | 4] + Bxy) * D.NL + Rxy);
    D0 = LowCol ? (Real*)A.LowW + (int64_t(Y >> Sy) * A.LwX + (X >> Sx)) : (Real*)A.DnW + ((D.SubOff[CodeXY] + Bxy) * D.NL + Rxy);
  }
  auto Store = [&](int O, Real V) {
    if constexpr (DN)
    {
      if (!(O & 1) && LowCol)
        D0[int64_t(O >> 1) * LPl] = V;
      else
        ((O & 1) ? D1 : D0)[int64_t(O >> Lb2) * DzStep + (((O & Bzm) >> 1) << LsXY)] = V;
    }
    else
      OutCol[O * Plane] = V;
  };
  auto EmitV = [&](int O, Real Raw) {
    if (O < Z0 || O >= Z1)
      return; // (block-uniform)
    if (Mine)
    {
      const Real V = Raw * ((O & 1) ? Real(K97) : Real(1.0 / K97));
      Store(O, V);
      if (UM)
      {
        if (O & 1)
          Mx1 = fmaxf(Mx1, AbsF(V));
        else
          Mx0 = fmaxf(Mx0, AbsF(V));
      }
    }
    if (UM && ((O & Bzm) == Bzm || O + 1 == A.Nz))
    { // the brick row along z is complete (emits are in order, block-uniform)
      UnitMaxWarp(A, X, Y, O, 0, Mx0);
      UnitMaxWarp(A, X, Y, O, 1, Mx1);
      Mx0 = Mx1 = 0.f;
    }
  };
  auto Emit = [&](int O) { EmitV(O, ZAt(Rg, RS, O)); };
  constexpr int PF = V4 ? 1 : ((TX + 8) * (TY + 8) + NT - 1) / NT;
  const Ti* Ip[PF]; // the next batch's first slice, per prefetch slot (advanced by NB slices per batch)
  int SmI[PF];
  /* the prefetched samples: raw when the input type has the working type's size (the centring is applied at the
  shared-memory store, a batch later: applied here, the warp waited for DRAM at the prefetch) */
  constexpr bool RawPf = sizeof(Ti) == sizeof(Real);
  using pf_t = std::conditional_t<RawPf, Ti, Real>;
  pf_t Pf[V4 ? 1 : NB][PF];
  const int64_t BIsz = int64_t(NB) * A.Isz;
  /* V4 (float input, Isx = 1, rows 16-byte aligned: host-checked): the window rows as float4, PF4 slots per thread
  over the (slice, row, quad) items of a batch. The scalar loads of the 40 x 24 window (two per thread and slice,
  rows straddling cache lines) throttled the load/store unit: with the X/Y lifting skipped the halo loads still cost
  0.3 ms of Nyx's 1.6, the lifting 0.1 */
  constexpr int PF4 = V4 ? (NB * (TY + 8) * ((TX + 8) / 4) + NT - 1) / NT : 1;
  const float4* Ip4[PF4];
  int Sm4[PF4], Bs4[PF4];
  float4 Pf4[PF4];
  const int64_t BIsz4 = int64_t(NB) * A.Isz / 4;
  auto Prefetch = [&](int K0) {
    if constexpr (V4)
    {
#pragma unroll
      for (int J = 0; J < PF4; ++J)
      {
        if (Sm4[J] >= 0 && K0 + Bs4[J] < Ze)
          Pf4[J] = *Ip4[J];
        Ip4[J] += BIsz4;
      }
      return;
    }
#pragma unroll
    for (int Bs = 0; Bs < NB; ++Bs)
#pragma unroll
      for (int J = 0; J < PF; ++J)
        if (SmI[J] >= 0 && K0 + Bs < Ze)
        {
          if constexpr (RawPf)
            Pf[Bs][J] = Ip[J][Bs * A.Isz];
          else
            Pf[Bs][J] = AddOffF<Real, Ti>(Ip[J][Bs * A.Isz], -A.Off, -A.OffF);
        }
#pragma unroll
    for (int J = 0; J < PF; ++J)
      Ip[J] += BIsz;
  };
  if constexpr (V4)
  {
    const int Wq = Wx >> 2, Per = Wy * Wq;
#pragma unroll
    for (int J = 0; J < PF4; ++J)
    {
      const int It = Tid + J * NT;
      Sm4[J] = -1;
      Bs4[J] = NB;
      Ip4[J] = (const float4*)In;
      if (It < NB * Per)
      {
        const int Bs = It / Per, Rm = It - Bs * Per, R = Rm / Wq, Q = Rm - R * Wq;
        Sm4[J] = Bs * SS + R * Ld + 4 * Q;
        Bs4[J] = Bs;
        Ip4[J] = (const float4*)(In + (int64_t(Gx0 + 4 * Q) + int64_t(Gy0 + R) * A.Isy + int64_t(Zs + Bs) * A.Isz));
      }
    }
  }
  else
  {
#pragma unroll
    for (int J = 0; J < PF; ++J)
    {
      int Idx = Tid + J * NT;
      SmI[J] = -1;
      Ip[J] = In;
      if (Idx < Wx * Wy)
      {
        int Iy = Idx / Wx, Ix = Idx % Wx;
        SmI[J] = Iy * Ld + Ix;
        Ip[J] = In + (int64_t(Gx0 + Ix) * A.Isx + int64_t(Gy0 + Iy) * A.Isy + int64_t(Zs) * A.Isz);
      }
    }
  }
  Prefetch(Zs);
  for (int K0 = Zs; K0 < Ze; K0 += NB)
  {
    const int Nb = min(NB, Ze - K0);
    if constexpr (V4)
    {
#pragma unroll
      for (int J = 0; J < PF4; ++J)
        if (Sm4[J] >= 0 && Bs4[J] < Nb)
        {
          Real* P = T + Sm4[J];
          P[0] = AddOffF<Real, Ti>(Pf4[J].x, -A.Off, -A.OffF);
          P[1] = AddOffF<Real, Ti>(Pf4[J].y, -A.Off, -A.OffF);
          P[2] = AddOffF<Real, Ti>(Pf4[J].z, -A.Off, -A.OffF);
          P[3] = AddOffF<Real, Ti>(Pf4[J].w, -A.Off, -A.OffF);
        }
      if (K0 + NB < Ze)
        Prefetch(K0 + NB);
      __syncthreads();
    }
    else
    {
#pragma unroll
      for (int Bs = 0; Bs < NB; ++Bs)
#pragma unroll
        for (int J = 0; J < PF; ++J)
          if (SmI[J] >= 0 && Bs < Nb)
          {
            if constexpr (RawPf)
              T[Bs * SS + SmI[J]] = AddOffF<Real, Ti>(Pf[Bs][J], -A.Off, -A.OffF);
            else
              T[Bs * SS + SmI[J]] = Pf[Bs][J];
          }
      if (K0 + NB < Ze)
        Prefetch(K0 + NB);
      __syncthreads();
    }
    if (InX)
      RegLiftTile<Real, TX, TY, NB, 0>(T, 0, Wy, true);
    else if (Hx)
      TileLift<Real, TX, TY, NB, 0>(T, Gx0, Wx, A.Nx, 0, Wy, true);
    if (InY)
      RegLiftTile<Real, TX, TY, NB, 1>(T, X0 - Gx0, min(TX, A.Nx - X0), true);
    else if (Hy)
      TileLift<Real, TX, TY, NB, 1>(T, Gy0, Wy, A.Ny, X0 - Gx0, min(TX, A.Nx - X0), true);
    Real V[NB];
#pragma unroll
    for (int Bs = 0; Bs < NB; ++Bs)
      V[Bs] = Mine ? T[Bs * SS + (Y - Gy0) * Ld + (X - Gx0)] : Real(0);
    __syncthreads();
#pragma unroll
    for (int Bs = 0; Bs < NB; ++Bs)
    {
      if (Bs >= Nb)
        break;
      const int K = K0 + Bs;
      if (LiftZ)
      {
        Rg[(K & (ZRing - 1)) * RS] = V[Bs];
        if (UM && K >= A.ZKa && K <= A.ZKb)
        { // ZStep's steady pattern with the maxima inline: the pair (K - 4, K - 3) has the parities (ZPar, !ZPar); a
          // brick row ends at an odd z: after the pair when ZPar = 0, between its samples when ZPar = 1
          if ((K & 1) == A.ZPar)
          {
            Rg[((K - 1) & (ZRing - 1)) * RS] += Cz[0] * (ZAt(Rg, RS, K - 2) + ZAt(Rg, RS, K));
            Rg[((K - 2) & (ZRing - 1)) * RS] += Cz[1] * (ZAt(Rg, RS, K - 3) + ZAt(Rg, RS, K - 1));
            Rg[((K - 3) & (ZRing - 1)) * RS] += Cz[2] * (ZAt(Rg, RS, K - 4) + ZAt(Rg, RS, K - 2));
            Rg[((K - 4) & (ZRing - 1)) * RS] += Cz[3] * (ZAt(Rg, RS, K - 5) + ZAt(Rg, RS, K - 3));
            const bool Out1 = K - 4 >= Z0 && K - 4 < Z1, Out2 = K - 3 >= Z0 && K - 3 < Z1; // (block-uniform)
            const Real V1 = Out1 ? ZAt(Rg, RS, K - 4) * (A.ZPar ? Real(K97) : Real(1.0 / K97)) : Real(0);
            const Real V2 = Out2 ? ZAt(Rg, RS, K - 3) * (A.ZPar ? Real(1.0 / K97) : Real(K97)) : Real(0);
            if (Mine)
            {
              if (Out1)
                Store(K - 4, V1);
              if (Out2)
                Store(K - 3, V2);
            }
            if (A.ZPar)
            {
              Mx1 = fmaxf(Mx1, AbsF(V1));
              if (((K - 4) & Bzm) == Bzm && Out1)
              {
                UnitMaxWarp(A, X, Y, K - 4, 0, Mx0);
                UnitMaxWarp(A, X, Y, K - 4, 1, Mx1);
                Mx0 = Mx1 = 0.f;
              }
              Mx0 = fmaxf(Mx0, AbsF(V2));
            }
            else
            {
              Mx0 = fmaxf(Mx0, AbsF(V1));
              Mx1 = fmaxf(Mx1, AbsF(V2));
              if (((K - 3) & Bzm) == Bzm && Out2)
              {
                UnitMaxWarp(A, X, Y, K - 3, 0, Mx0);
                UnitMaxWarp(A, X, Y, K - 3, 1, Mx1);
                Mx0 = Mx1 = 0.f;
              }
            }
          }
        }
        else
          ZStep(A, K, Cz, Rg, RS, Emit);
      }
      else if (Mine && !DN) // (DN: z is lifted)
        Out[K * Plane + int64_t(Y) * A.Nx + X] = V[Bs];
    }
  }
  if (LiftZ && Ze == A.Nz)
    ZRun(A.ZStart, A.ZOps, A.Nz, A.Nz, Cz, Rg, RS, Emit);
}

/* Inverse with the forward kernel's structure: per input z-slice the Y then X inverse in the tile (halo), then
the Z inverse streaming on the interior columns only. The axis order differs from the CPU's (Z, Y, X), so the
result differs from it by float rounding only. Input: detail Coef + low pass Low (even lifted positions). */
template <typename To, typename Real, int TX, int TY, int NB> __global__ void __launch_bounds__(TX * TY, 2)
KLift3J(const Real* Coef, const Real* Low, To* Out, lift3_args A)
{
  extern __shared__ unsigned char SmemRaw[];
  constexpr int NT = TX * TY;
  const int Hx = (A.Axes & 1) && A.Nx >= 2 ? 4 : 0, Hy = (A.Axes & 2) && A.Ny >= 2 ? 4 : 0;
  const bool LiftZ = (A.Axes & 4) && A.Nz >= 2;
  const int X0 = blockIdx.x * TX, Y0 = blockIdx.y * TY;
  const int Gx0 = Hx ? max(0, min(X0 - Hx, A.Nx - 12)) : X0, Gx1 = min(A.Nx, X0 + TX + Hx);
  const int Gy0 = Hy ? max(0, min(Y0 - Hy, A.Ny - 12)) : Y0, Gy1 = min(A.Ny, Y0 + TY + Hy);
  const int Wx = Gx1 - Gx0, Wy = Gy1 - Gy0;
  // per axis: full halo, the segment touches neither line end (register path along that axis)
  const bool InX = Hx && Gx0 == X0 - 4 && Gx1 == X0 + TX + 4 && Gx1 < A.Nx;
  const bool InY = Hy && Gy0 == Y0 - 4 && Gy1 == Y0 + TY + 4 && Gy1 < A.Ny;
  constexpr int Ld = TX + 8 + 1, SS = (TY + 8) * Ld;
  const Real Cz[4] = { Real(-Delta97), Real(-Gamma97), Real(-Beta97), Real(-Alpha97) };
  Real* T = (Real*)SmemRaw;
  Real* Ring = T + NB * SS;
  const int Tid = threadIdx.x, Tx = Tid % TX, Ty = Tid / TX;
  const int X = X0 + Tx, Y = Y0 + Ty;
  const bool Mine = X < A.Nx && Y < A.Ny;
  Real* Rg = Ring + Tid;
  const int64_t Plane = int64_t(A.Nx) * A.Ny, LPlane = int64_t(A.Lx) * A.Ly;
  const int Sx = (A.Axes & 1) ? 1 : 0, Sy = (A.Axes & 2) ? 1 : 0, Sz = (A.Axes & 4) ? 1 : 0;
  To* const OutCol = Out + (int64_t(Y) * A.Nx + X); // this thread's column
  auto Emit = [&](int O) {
    if (Mine)
      OutCol[O * Plane] = AddOff<To, Real>(ZAt(Rg, NT, O), A.Off);
  };
  constexpr int PF = ((TX + 8) * (TY + 8) + NT - 1) / NT;
  int SmI[PF];
  coef_slot<Real> Sl[PF];
  Real Pf[NB][PF];
  auto Fetch = [&](int J, int K) -> Real { return SlotGet(Sl[J], A, Coef, Low, K); };
  auto Prefetch = [&](int K0) {
#pragma unroll
    for (int Bs = 0; Bs < NB; ++Bs)
#pragma unroll
      for (int J = 0; J < PF; ++J)
        if (SmI[J] >= 0 && K0 + Bs < A.Nz)
          Pf[Bs][J] = Fetch(J, K0 + Bs);
  };
#pragma unroll
  for (int J = 0; J < PF; ++J)
  {
    int Idx = Tid + J * NT;
    SmI[J] = -1;
    SlotInit(Sl[J], A, Coef, Gx0, Gy0);
    if (Idx < Wx * Wy)
    {
      int Iy = Idx / Wx, Ix = Idx % Wx;
      SmI[J] = Iy * Ld + Ix;
      SlotInit(Sl[J], A, Coef, Gx0 + Ix, Gy0 + Iy);
    }
  }
  Prefetch(0);
  for (int K0 = 0; K0 < A.Nz; K0 += NB)
  {
    const int Nb = min(NB, A.Nz - K0);
#pragma unroll
    for (int Bs = 0; Bs < NB; ++Bs)
#pragma unroll
      for (int J = 0; J < PF; ++J)
        if (SmI[J] >= 0 && Bs < Nb)
          T[Bs * SS + SmI[J]] = Pf[Bs][J];
    if (K0 + NB < A.Nz)
      Prefetch(K0 + NB);
    __syncthreads();
    if (InY)
      RegLiftTile<Real, TX, TY, NB, 1>(T, 0, Wx, false);
    else if (Hy)
      TileLift<Real, TX, TY, NB, 1>(T, Gy0, Wy, A.Ny, 0, Wx, false);
    if (InX)
      RegLiftTile<Real, TX, TY, NB, 0>(T, Y0 - Gy0, min(TY, A.Ny - Y0), false);
    else if (Hx)
      TileLift<Real, TX, TY, NB, 0>(T, Gx0, Wx, A.Nx, Y0 - Gy0, min(TY, A.Ny - Y0), false);
    Real V[NB];
#pragma unroll
    for (int Bs = 0; Bs < NB; ++Bs)
      V[Bs] = Mine ? T[Bs * SS + (Y - Gy0) * Ld + (X - Gx0)] : Real(0);
    __syncthreads();
#pragma unroll
    for (int Bs = 0; Bs < NB; ++Bs)
    {
      if (Bs >= Nb)
        break;
      const int K = K0 + Bs;
      if (LiftZ)
      {
        Rg[(K & (ZRing - 1)) * NT] = V[Bs] * ((K & 1) ? Real(1.0 / K97) : Real(K97));
        ZStep(A, K, Cz, Rg, NT, Emit);
      }
      else if (Mine)
        Out[K * Plane + int64_t(Y) * A.Nx + X] = AddOff<To, Real>(V[Bs], A.Off);
    }
  }
  if (LiftZ)
    ZRun(A.ZStart, A.ZOps, A.Nz, A.Nz, Cz, Rg, NT, Emit);
}

/* Levels lifted in X and Y only (a separable or flat Z): large XY tiles (TX x TY interior, 4-sample halo), NB
z-slices per round, cooperative loads and stores (no Z ring). Forward: In (Ti, strided) -> Out (Real); inverse:
Coef + Low (low pass at the even XY positions) -> Out (To); the offset is subtracted (forward) / added (inverse). */
template <typename Ti, typename To, typename Real, int TX, int TY, int NB, bool Fwd> __global__ void __launch_bounds__(512)
KLift2D(const Ti* In, const Real* Low, To* Out, lift3_args A)
{
  extern __shared__ unsigned char SmemRaw[];
  const int Hx = (A.Axes & 1) && A.Nx >= 2 ? 4 : 0, Hy = (A.Axes & 2) && A.Ny >= 2 ? 4 : 0;
  const int X0 = blockIdx.x * TX, Y0 = (blockIdx.y + A.TileY0) * TY;
  const int Gx0 = Hx ? max(0, min(X0 - Hx, A.Nx - 12)) : X0, Gx1 = min(A.Nx, X0 + TX + Hx);
  const int Gy0 = Hy ? max(0, min(Y0 - Hy, A.Ny - 12)) : Y0, Gy1 = min(A.Ny, Y0 + TY + Hy);
  const int Wx = Gx1 - Gx0, Wy = Gy1 - Gy0;
  // per axis: full halo, the segment touches neither line end (register path along that axis)
  const bool InX = Hx && Gx0 == X0 - 4 && Gx1 == X0 + TX + 4 && Gx1 < A.Nx;
  const bool InY = Hy && Gy0 == Y0 - 4 && Gy1 == Y0 + TY + 4 && Gy1 < A.Ny;
  constexpr int Ld = TX + 8 + 1, SS = (TY + 8) * Ld;
  Real* T = (Real*)SmemRaw; // [NB][(TY + 8) * Ld]
  const int Tid = threadIdx.x, NT = blockDim.x;
  const int64_t Plane = int64_t(A.Nx) * A.Ny, LPlane = int64_t(A.Lx) * A.Ly;
  const int64_t OPlane = int64_t(A.Nx) * (A.OutNy ? A.OutNy : A.Ny); // output planes (a band buffer: fewer rows)
  const int Sx = (A.Axes & 1) ? 1 : 0, Sy = (A.Axes & 2) ? 1 : 0;
  const int Ox = X0 - Gx0, Nox = min(TX, A.Nx - X0), Oy = Y0 - Gy0, Noy = min(TY, A.Ny - Y0);
  for (int K0 = blockIdx.z * NB; K0 < A.Nz; K0 += gridDim.z * NB) // z-slices are independent here
  {
    const int Nb = min(NB, A.Nz - K0);
    for (int Idx = Tid; Idx < Wx * Wy; Idx += NT)
    { // one (x, y) per item, its NB slices (the address and coefficient-layout work once per item)
      const int Iy = Idx / Wx, Ix = Idx - Iy * Wx;
      const int X = Gx0 + Ix, Y = Gy0 + Iy;
      Real* Td = T + (Iy * Ld + Ix);
      if (Fwd)
      {
        const Ti* Src = In + (int64_t(X) * A.Isx + int64_t(Y) * A.Isy + int64_t(K0) * A.Isz);
#pragma unroll
        for (int Bs = 0; Bs < NB; ++Bs)
          if (Bs < Nb)
            Td[Bs * SS] = AddOffF<Real, Ti>(Src[Bs * A.Isz], -A.Off, -A.OffF);
      }
      else
      {
        coef_slot<Real> Sl;
        SlotInit(Sl, A, (const Real*)In, X, Y);
        if (!Low)
          Sl.Lxy = -1; // the low pass is in In
#pragma unroll
        for (int Bs = 0; Bs < NB; ++Bs)
          if (Bs < Nb)
            Td[Bs * SS] = SlotGet(Sl, A, (const Real*)In, Low, K0 + Bs);
      }
    }
    __syncthreads();
    if (Fwd)
    {
      if (InX)
        RegLiftTile<Real, TX, TY, NB, 0>(T, 0, Wy, true);
      else if (Hx)
        TileLift<Real, TX, TY, NB, 0>(T, Gx0, Wx, A.Nx, 0, Wy, true);
      if (InY)
        RegLiftTile<Real, TX, TY, NB, 1>(T, Ox, Nox, true);
      else if (Hy)
        TileLift<Real, TX, TY, NB, 1>(T, Gy0, Wy, A.Ny, Ox, Nox, true);
    }
    else
    {
      if (InY)
        RegLiftTile<Real, TX, TY, NB, 1>(T, 0, Wx, false);
      else if (Hy)
        TileLift<Real, TX, TY, NB, 1>(T, Gy0, Wy, A.Ny, 0, Wx, false);
      if (InX)
        RegLiftTile<Real, TX, TY, NB, 0>(T, Oy, Noy, false);
      else if (Hx)
        TileLift<Real, TX, TY, NB, 0>(T, Gx0, Wx, A.Nx, Oy, Noy, false);
    }
    for (int Idx = Tid; Idx < Nox * Noy; Idx += NT)
    {
      const int Jy = Idx / Nox, Jx = Idx - Jy * Nox;
      const Real* Ts = T + ((Oy + Jy) * Ld + Ox + Jx);
      To* Dst = Out + (K0 * OPlane + int64_t(Y0 + Jy - A.OutY0) * A.Nx + X0 + Jx);
      float Mi = 0.f;
      int64_t Ps = OPlane; // slice stride of the destination
      if (Fwd && A.DnW)
      { // unit-major detail coefficients / compact low pass (z is not lifted here: the batch is in one brick row)
        const int X = X0 + Jx, Y = Y0 + Jy;
        const int Qx = X & ((1 << A.Dn.Lb[0]) - 1), Qy = Y & ((1 << A.Dn.Lb[1]) - 1);
        const int Code = (Sx ? (Qx & 1) : 0) | (Sy ? (Qy & 1) << 1 : 0);
        if (Code == 0)
        {
          Ps = int64_t(A.LwX) * A.LwY;
          Dst = (To*)A.LowW + (int64_t(K0) * Ps + int64_t(Y >> Sy) * A.LwX + (X >> Sx));
        }
        else
        {
          const int Bk = (X >> A.Dn.Lb[0]) + A.Dn.NBx * ((Y >> A.Dn.Lb[1]) + A.Dn.NBy * (K0 >> A.Dn.Lb[2]));
          const int R = (Sx ? Qx >> 1 : Qx) + ((Sy ? Qy >> 1 : Qy) << A.Dn.Ls[0]) +
                        ((K0 & ((1 << A.Dn.Lb[2]) - 1)) << (A.Dn.Ls[0] + A.Dn.Ls[1]));
          Ps = int64_t(1) << (A.Dn.Ls[0] + A.Dn.Ls[1]);
          Dst = (To*)A.DnW + ((A.Dn.SubOff[Code] + Bk) * int64_t(A.Dn.NL) + R);
        }
      }
#pragma unroll
      for (int Bs = 0; Bs < NB; ++Bs)
        if (Bs < Nb)
        {
          const Real V = Ts[Bs * SS];
          Dst[Bs * Ps] = Fwd ? To(V) : AddOff<To, Real>(V, A.Off);
          if (Fwd)
            Mi = fmaxf(Mi, AbsF(V));
        }
      if (Fwd && A.UMax)
      { // z is not lifted here: the batch's slices belong to one brick row
        if (Nox == TX)
          UnitMaxWarp(A, X0 + Jx, Y0 + Jy, K0, 0, Mi); // a warp = one tile row
        else
          UnitMaxLane(A, X0 + Jx, Y0 + Jy, K0, 0, Mi);
      }
    }
    __syncthreads();
  }
}

/* XY levels, forward, float: a block = a strip of 120 columns x a tile of TY rows of one slice. Its window is 128
columns (4-sample halos; a lane holds 4 consecutive samples: one 16-byte load) x TY + 8 rows. X: a warp per row in
registers (neighbours by shuffles); Y: a thread per column, TY + 8 values in registers. Windows at a line end are
aligned to it (they start at 0 / end at N): the polynomial extensions read fixed lanes / registers; the other halo
samples are not updated (as RegLift). Same operations as KLift2D's RegLift / TileLift. Needs Nx % 4 == 0, Nx >= 256,
16-byte aligned rows, the band's window [Yd0, Yd0 + TY + 8) inside its input rows. */
__device__ __forceinline__ void
XLiftRow(float4& Q, int Lane, bool Lx, bool Rx)
{
  float E0 = Q.x, E1 = Q.y, E2 = Q.z, E3 = Q.w; // positions 4 lane + 0..3 (E0 even)
  auto Odd = [&](float C) {
    const float N0 = __shfl_down_sync(0xFFFFFFFFu, E0, 1);
    const float P2 = __shfl_up_sync(0xFFFFFFFFu, E2, 1);
    E1 += C * (E0 + E2);
    if (Lane < 31)
      E3 += C * (E2 + N0);
    else if (Rx) // position N - 1: right extension from N - 2, N - 4, N - 6
      E3 += C * (E2 + (3.0f * E2 - 3.0f * E0 + P2));
  };
  auto Even = [&](float C) {
    const float P3 = __shfl_up_sync(0xFFFFFFFFu, E3, 1);
    const float N1 = __shfl_down_sync(0xFFFFFFFFu, E1, 1);
    if (Lane > 0)
      E0 += C * (P3 + E1);
    else if (Lx) // position 0: left extension from 1, 3, 5
      E0 += C * ((3.0f * E1 - 3.0f * E3 + N1) + E1);
    E2 += C * (E1 + E3);
  };
  Odd(float(Alpha97));
  Even(float(Beta97));
  Odd(float(Gamma97));
  Even(float(Delta97));
  Q = make_float4(E0 * float(1.0 / K97), E1 * float(K97), E2 * float(1.0 / K97), E3 * float(K97));
}

/* a column of W values (row Yd0 + i in V[i], Yd0 of parity Py); Ty / By: the window starts / ends the line */
template <int W, int Py> __device__ __forceinline__ void
YLiftCol(float (&V)[W], bool Ty, bool By)
{
  auto Step = [&](int P, float C) {
#pragma unroll
    for (int I = P ^ Py; I < W; I += 2)
    {
      if (I == 0)
      {
        if (Ty)
          V[0] += C * ((3.0f * V[1] - 3.0f * V[3] + V[5]) + V[1]);
      }
      else if (I == W - 1)
      {
        if (By)
          V[W - 1] += C * (V[W - 2] + (3.0f * V[W - 2] - 3.0f * V[W - 4] + V[W - 6]));
      }
      else
        V[I] += C * (V[I - 1] + V[I + 1]);
    }
  };
  Step(1, float(Alpha97));
  Step(0, float(Beta97));
  Step(1, float(Gamma97));
  Step(0, float(Delta97));
#pragma unroll
  for (int I = 0; I < W; ++I)
    V[I] *= ((I ^ Py) & 1) ? float(K97) : float(1.0 / K97);
}

template <int TY> __global__ void __launch_bounds__(128)
KLift2DW(const float* In, float* Out, lift3_args A, int B0, int B1)
{
  constexpr int W = TY + 8, RW = (W + 3) / 4; // window rows, rows per warp
  __shared__ float4 Sm4[W * 32];
  const float* Sm = (const float*)Sm4;
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5, Tid = threadIdx.x;
  const int K = blockIdx.z;
  const int Xo0 = blockIdx.x * 120, Xo1 = min(A.Nx, Xo0 + 120);
  const int Xd0 = min(max(0, Xo0 - 4), A.Nx - 128);
  const bool Lx = Xd0 == 0, Rx = Xd0 + 128 == A.Nx;
  const int Yb = min(A.Ny, B1 + 4);
  const int Yo0 = B0 + blockIdx.y * TY, Yo1 = min(B1, Yo0 + TY);
  const int Yd0 = min(max(0, Yo0 - 4), Yb - W);
  const bool Ty = Yd0 == 0, By = Yd0 + W == A.Ny;
  /* X: rows Wi, Wi + 4, ... of the window */
  const float* Src = In + (int64_t(K) * A.Isz + int64_t(Yd0) * A.Isy + Xd0 + 4 * Lane);
  float4 Q[RW];
#pragma unroll
  for (int I = 0; I < RW; ++I)
    if (Wi + 4 * I < W)
      Q[I] = __ldg((const float4*)(Src + int64_t(Wi + 4 * I) * A.Isy));
#pragma unroll
  for (int I = 0; I < RW; ++I)
    if (Wi + 4 * I < W)
    {
      if (A.Off != 0.0)
        Q[I] = make_float4(Q[I].x - A.OffF, Q[I].y - A.OffF, Q[I].z - A.OffF, Q[I].w - A.OffF);
      XLiftRow(Q[I], Lane, Lx, Rx);
      Sm4[(Wi + 4 * I) * 32 + Lane] = Q[I];
    }
  __syncthreads();
  /* Y: a thread per column (back into the window) */
  {
    float V[W];
#pragma unroll
    for (int I = 0; I < W; ++I)
      V[I] = Sm[I * 128 + Tid];
    if (Yd0 & 1)
      YLiftCol<W, 1>(V, Ty, By);
    else
      YLiftCol<W, 0>(V, Ty, By);
#pragma unroll
    for (int I = 0; I < W; ++I)
      ((float*)Sm4)[I * 128 + Tid] = V[I];
  }
  __syncthreads();
  /* stores: a warp per row, a lane's 4 samples: even x (2) to one subband, odd x (2) to the other */
  const int X0 = Xd0 + 4 * Lane;
  if (X0 < Xo0 || X0 >= Xo1)
    return;
  const int Sx = (A.Axes & 1) ? 1 : 0, Sy = (A.Axes & 2) ? 1 : 0; // (both lifted here)
  (void)Sx;
  (void)Sy;
  const int64_t OPlane = int64_t(A.Nx) * (A.OutNy ? A.OutNy : A.Ny);
  const int Bwm = (1 << A.Dn.Lb[0]) - 1, Bhm = (1 << A.Dn.Lb[1]) - 1, Bzm = (1 << A.Dn.Lb[2]) - 1;
  const int Qx = X0 & Bwm;
  const int Bkx = (X0 >> A.Dn.Lb[0]) + A.Dn.NBx * A.Dn.NBy * (K >> A.Dn.Lb[2]);
  const int Rz = (K & Bzm) << (A.Dn.Ls[0] + A.Dn.Ls[1]);
  float Mx[4] = { 0.f, 0.f, 0.f, 0.f }; // UMax by code (x parity | y parity << 1) of the current brick row
  int BrY = -1;
  auto Flush = [&](int Yr) {
    const int Bk = Bkx + A.Dn.NBx * Yr;
#pragma unroll
    for (int C = 1; C < 4; ++C)
      if (Mx[C] > 0.f)
        atomicMax(&A.UMax[A.Dn.SubU[C] + Bk], __float_as_uint(Mx[C]));
  };
  for (int Y = Yo0 + Wi; Y < Yo1; Y += 4)
  {
    const float4 Q = Sm4[(Y - Yd0) * 32 + Lane];
    if (A.DnW)
    {
      const int Qy = Y & Bhm, Yp = Y & 1;
      const int Br = Y >> A.Dn.Lb[1];
      const int Bk = Bkx + A.Dn.NBx * Br;
      const int Rr = (Qx >> 1) + ((Qy >> 1) << A.Dn.Ls[0]) + Rz;
      float2* De;
      if (Yp == 0)
        De = (float2*)((float*)A.LowW + (int64_t(K) * (int64_t(A.LwX) * A.LwY) + int64_t(Y >> 1) * A.LwX + (X0 >> 1)));
      else
        De = (float2*)((float*)A.DnW + ((A.Dn.SubOff[2] + Bk) * int64_t(A.Dn.NL) + Rr));
      float2* Do = (float2*)((float*)A.DnW + ((A.Dn.SubOff[1 | (Yp << 1)] + Bk) * int64_t(A.Dn.NL) + Rr));
      *De = make_float2(Q.x, Q.z);
      *Do = make_float2(Q.y, Q.w);
      if (A.UMax)
      {
        if (Br != BrY)
        {
          if (BrY >= 0)
            Flush(BrY);
          Mx[0] = Mx[1] = Mx[2] = Mx[3] = 0.f;
          BrY = Br;
        }
        Mx[Yp << 1] = fmaxf(Mx[Yp << 1], fmaxf(fabsf(Q.x), fabsf(Q.z)));
        Mx[1 | (Yp << 1)] = fmaxf(Mx[1 | (Yp << 1)], fmaxf(fabsf(Q.y), fabsf(Q.w)));
      }
    }
    else
      *(float4*)(Out + (K * OPlane + int64_t(Y - A.OutY0) * A.Nx + X0)) = Q;
  }
  if (A.UMax && BrY >= 0)
    Flush(BrY);
}

template <typename Real, int TX, int TY, int NB> static size_t
Lift3SmemF()
{
  return sizeof(Real) * (size_t(NB) * (TY + 8) * (TX + 9) + size_t(ZRing) * TX * TY);
}



/* ------------------------------------------------------------------------------------------------
Coder
------------------------------------------------------------------------------------------------ */

struct coder_tables
{
  const uint16_t* InvLeaf; // per tree, raster index (x fastest over the subband grid) -> leaf index
  const subband_desc* Subbands;
  const tree_desc* Trees;
  const uint32_t* LeafPos;
  const chunk_desc* Chunks;
  const double* Weights;
  const float* WeightsF;    // float copies (float coder math)
  const float* InvWeightsF; // 1 / weight
  const df64* WeightsD;     // double-float copies (df64 transform)
  const df64* InvWeightsD;
};

struct level_args
{
  int3 LD;            // level dims
  int3 NB;            // bricks
  int3 BD;            // brick dims
  int ChunkBegin, NSub; // the chunks (subbands) of this level
};

/* Everything a thread block needs to address one unit */
struct unit_geo
{
  const tree_desc* T;
  const uint32_t* LeafPos;
  int SbV[3];
  bool Full;
  int64_t Base, Sx, Sy, Sz;   // level array addressing of the subband grid
  const double *Wx, *Wy, *Wz; // weights at subband index 0 (step Strd)
  const float *Wxf, *Wyf, *Wzf, *Ixf, *Iyf, *Izf;
  const df64 *Wxd, *Wyd, *Wzd, *Ixd, *Iyd, *Izd;
  int Stx, Sty, Stz;
  int Unit, Chunk;
};

__device__ __forceinline__ void
UnitGeo(const coder_tables& Tb, const level_args& La, int Bk, int Sub, unit_geo* G)
{
  const chunk_desc& C = Tb.Chunks[La.ChunkBegin + Sub];
  const subband_desc& S = Tb.Subbands[C.Sub];
  G->Chunk = La.ChunkBegin + Sub;
  G->Unit = C.UnitBase + Bk;
  G->T = &Tb.Trees[S.Tree];
  G->LeafPos = Tb.LeafPos + G->T->LeafPosBase;
  int Bx = Bk % La.NB.x, By = (Bk / La.NB.x) % La.NB.y, Bz = Bk / (La.NB.x * La.NB.y);
  int O[3] = { Bx * La.BD.x, By * La.BD.y, Bz * La.BD.z };
  int LDa[3] = { La.LD.x, La.LD.y, La.LD.z };
  int BDa[3] = { La.BD.x, La.BD.y, La.BD.z };
  bool Full = true;
  for (int A = 0; A < 3; ++A)
  {
    int Valid = min(BDa[A], LDa[A] - O[A]);
    int V = Valid <= S.From[A] ? 0 : min(S.Dims[A], (Valid - S.From[A] + S.Strd[A] - 1) >> (__ffs(S.Strd[A]) - 1));
    G->SbV[A] = V;
    Full = Full && V == S.Dims[A];
  }
  G->Full = Full;
  int64_t Fx = O[0] + S.From[0], Fy = O[1] + S.From[1], Fz = O[2] + S.From[2];
  G->Base = Fx + Fy * La.LD.x + Fz * int64_t(La.LD.x) * La.LD.y;
  G->Sx = S.Strd[0];
  G->Sy = int64_t(S.Strd[1]) * La.LD.x;
  G->Sz = int64_t(S.Strd[2]) * La.LD.x * La.LD.y;
  G->Wx = Tb.Weights + C.WBase[0] + Fx;
  G->Wy = Tb.Weights + C.WBase[1] + Fy;
  G->Wz = Tb.Weights + C.WBase[2] + Fz;
  G->Wxf = Tb.WeightsF + C.WBase[0] + Fx;
  G->Wyf = Tb.WeightsF + C.WBase[1] + Fy;
  G->Wzf = Tb.WeightsF + C.WBase[2] + Fz;
  G->Ixf = Tb.InvWeightsF + C.WBase[0] + Fx;
  G->Iyf = Tb.InvWeightsF + C.WBase[1] + Fy;
  G->Izf = Tb.InvWeightsF + C.WBase[2] + Fz;
  G->Wxd = Tb.WeightsD + C.WBase[0] + Fx;
  G->Wyd = Tb.WeightsD + C.WBase[1] + Fy;
  G->Wzd = Tb.WeightsD + C.WBase[2] + Fz;
  G->Ixd = Tb.InvWeightsD + C.WBase[0] + Fx;
  G->Iyd = Tb.InvWeightsD + C.WBase[1] + Fy;
  G->Izd = Tb.InvWeightsD + C.WBase[2] + Fz;
  G->Stx = S.Strd[0];
  G->Sty = S.Strd[1];
  G->Stz = S.Strd[2];
}

__device__ __forceinline__ bool
LeafValid(const unit_geo& G, uint32_t Pos)
{
  return int(Pos & 0x3FF) < G.SbV[0] && int((Pos >> 10) & 0x3FF) < G.SbV[1] && int((Pos >> 20) & 0x3FF) < G.SbV[2];
}

/* the subband-grid coordinates (x | y << 10 | z << 20) of raster position R (x fastest over the tree dims) */
__device__ __forceinline__ uint32_t
RasterPos5(const tree_desc& T, int R)
{
  const int Lx = 31 - __clz(T.D[0]), Lxy = Lx + 31 - __clz(T.D[1]);
  return uint32_t(R & (T.D[0] - 1)) | (uint32_t((R >> Lx) & (T.D[1] - 1)) << 10) | (uint32_t(R >> Lxy) << 20);
}

__device__ __forceinline__ bool
NodeExists(const unit_geo& G, int Depth, int Node)
{
  if (G.Full)
    return true;
  return LeafValid(G, __ldg(&G.LeafPos[int64_t(Node) * G.T->NodeLeaves[Depth]]));
}

/* Shared memory of the coder kernels */
constexpr int LPT = 16; // leaves per thread (bit-sliced in 16-bit masks)

static size_t
CoderSmemBytes(int BS, int MaxInternal)
{
  return 2 * 3 * 32 * 4 + 512 + (size_t(MaxInternal) * MaxNP / 32 + 2) * 4 + size_t(MaxNP) * BS * 2 + size_t(MaxInternal + 1) + 16;
}

/* gather the bits of X at the set bits of M (in order) / scatter them back */
__device__ __forceinline__ uint32_t
Pext(uint32_t X, uint32_t M)
{
  uint32_t R = 0;
  int N = 0;
  while (M)
  {
    int I = __ffs(M) - 1;
    R |= ((X >> I) & 1u) << N;
    ++N;
    M &= M - 1;
  }
  return R;
}

/* Write Len (<= 32) bits at bit offset Off of a zeroed word array */
__device__ __forceinline__ void
PutRun(uint32_t* W, uint64_t Off, uint32_t Bits, int Len)
{
  if (Len <= 0)
    return;
  uint64_t Wd = Off >> 5;
  int Sh = int(Off & 31);
  atomicOr(&W[Wd], Bits << Sh);
  if (Sh + Len > 32)
    atomicOr(&W[Wd + 1], Bits >> (32 - Sh));
}

__device__ __forceinline__ uint32_t GetRun(const uint32_t* W, uint64_t Off, int Len);

__device__ __forceinline__ uint32_t
GetRun(const uint32_t* W, uint64_t Off, int Len)
{
  if (Len <= 0)
    return 0;
  uint64_t Wd = Off >> 5;
  int Sh = int(Off & 31);
  uint64_t X = __ldg(&W[Wd]);
  if (Sh + Len > 32)
    X |= uint64_t(__ldg(&W[Wd + 1])) << 32;
  uint32_t R = uint32_t(X >> Sh);
  return Len == 32 ? R : (R & ((1u << Len) - 1));
}

__device__ __forceinline__ int
WarpExcl(int V, int* Tot)
{
  const int Lane = threadIdx.x & 31;
  int X = V;
#pragma unroll
  for (int D = 1; D < 32; D <<= 1)
  {
    int Y = __shfl_up_sync(0xFFFFFFFFu, X, D);
    if (Lane >= D)
      X += Y;
  }
  *Tot = __shfl_sync(0xFFFFFFFFu, X, 31);
  return X - V;
}

/* Block exclusive scan of two counters (layout: all A then all B); Buf: 3 * 32 ints (Buf[64] carries an
extra block-uniform value written before the call). One __syncthreads. */
__device__ __forceinline__ void
BlockScan2(int A, int B, int* Buf, int* OffA, int* OffB, int* TotA, int* TotB)
{
  const int Lane = threadIdx.x & 31, Warp = threadIdx.x >> 5, NW = blockDim.x >> 5;
  int Xa = A, Xb = B;
#pragma unroll
  for (int D = 1; D < 32; D <<= 1)
  {
    int Ya = __shfl_up_sync(0xFFFFFFFFu, Xa, D);
    int Yb = __shfl_up_sync(0xFFFFFFFFu, Xb, D);
    if (Lane >= D)
    {
      Xa += Ya;
      Xb += Yb;
    }
  }
  if (Lane == 31)
  {
    Buf[Warp] = Xa;
    Buf[32 + Warp] = Xb;
  }
  __syncthreads();
  int Pa = 0, Pb = 0, Ta = 0, Tb = 0;
  for (int W = 0; W < NW; ++W)
  {
    int Va = Buf[W], Vb = Buf[32 + W];
    if (W < Warp)
    {
      Pa += Va;
      Pb += Vb;
    }
    Ta += Va;
    Tb += Vb;
  }
  *OffA = Pa + Xa - A;
  *OffB = Pb + Xb - B;
  *TotA = Ta;
  *TotB = Tb;
}


struct enc_out
{
  uint8_t* Exps;         // per unit: 0 = empty, else Top - Cut + 1
  uint32_t* Sizes;       // [unit * MaxNP + p] bits written while coding plane Cut + p
  uint64_t* UnitBase;    // bit offset of the unit's streams in the scratch
  uint32_t* Scratch;
  uint64_t* Cursor;
  uint64_t ScratchBits;
  int* Error;
  uint32_t* NonEmpty = nullptr; // count of the level's non-empty units (the per-unit maxima heuristic)
  uint32_t* NFu = nullptr;      // frames (significant internal nodes) per depth of a unit [depth * NFuStride + unit]
  int NFuStride = 0, NFuDepths = 0;
  bool V7 = false; // stream v7 (KEncode5<Real, true>; false: the units only, progressive v1.2 encoding)
};

/* The internal-node segment of plane B (warp 0): for each depth 1 .. H - 1, [pass 1 bits][candidate bits].
Pass 1: the active children of significant parents that are not candidates (candidate: the last existing child
of a parent that became significant at B). Candidate bits: only for parents where an earlier child became
significant at B (otherwise the candidate is implied significant). Enc: Sig holds the final planes.
Returns the number of bits (warp-uniform). */


struct dec_in
{
  const uint8_t* Exps;
  const uint64_t* UnitOff;   // warp << 32 | the unit's first bit in the warp's tails
  double RecOffset;
  /* a warp's first 124 tail bytes come from its final rANS states (Carry7: 31 words per warp), the others are stored at
  bit PayBit7[warp] of Pay7 */
  const uint32_t* Carry7 = nullptr;
  const uint32_t* Pay7 = nullptr;
  const uint64_t* PayBit7 = nullptr;
};

/* v7: bits [P, P + L) (L <= 32) of warp W's tails: the first 992 from its final states, then the stored ones */
__device__ __forceinline__ uint32_t
GetTail7(const dec_in& In, uint32_t W, uint32_t P, int L)
{
  if (L <= 0)
    return 0u;
  const uint32_t* Cw = In.Carry7 + size_t(W) * 31;
  if (P + uint32_t(L) <= 992u)
    return GetRun(Cw, P, L);
  const uint64_t Pb = In.PayBit7[W];
  if (P >= 992u)
    return GetRun(In.Pay7, Pb + (P - 992u), L);
  const int Lo = int(992u - P);
  return GetRun(Cw, P, Lo) | (GetRun(In.Pay7, Pb, L - Lo) << Lo);
}

static inline double
NowS()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/* ------------------------------------------------------------------------------------------------
Version 5: exponent-first coding. Every node of a unit's tree has a plane V (-1: never significant; the root:
the unit's top plane; a leaf: the MSB of its magnitude). A unit is coded depth-first from the root: for each
significant internal node (plane Ep), a split-mask symbol (which existing children are significant; implied when
only one child exists), then for each significant child d = Ep - V (implied when Ep = 0, or for the last
significant child when no earlier one has d = 0). Contexts: class = min(height of the children, 7); masks:
(class, parent-plane bucket), d: (class, Ep). The symbols are rANS-coded in chains: one chain (one 32-bit state,
one lane) per range of consecutive units, 32 chains per warp interleaving their 16-bit words. The leaf tails (sign,
then the bits below the MSB) are raw, unit by unit, leaves in order.
------------------------------------------------------------------------------------------------ */
constexpr int RansQ = 12;   // probability bits
constexpr int RansL = 1 << 16;
/* per-unit node planes: the depths one after the other, each padded to 16 bytes (the leaves last) */
static void
NodeLayout(tree_desc* T)
{
  int B = 0;
  for (int D = 0; D <= T->Height; ++D)
  {
    T->VBase[D] = B;
    if (D < T->Height)
      B += ((T->NLeaves / T->NodeLeaves[D]) + 15) & ~15;
  }
  T->VStride = B + ((T->NLeaves + 15) & ~15);
}

__host__ __device__ __forceinline__ int
NodeDepthBase(const tree_desc& T, int Dp)
{
  return T.VBase[min(Dp, T.Height)];
}

__host__ __device__ __forceinline__ int
NodeLeafOff(const tree_desc& T)
{
  return T.VBase[T.Height];
}

__host__ __device__ __forceinline__ int
NodeStride(const tree_desc& T)
{
  return T.VStride;
}

/* Per-unit data of the symbol coder (host-built): node-plane offset, tree, valid extent (partial units) */
struct uinfo
{
  int64_t NodeOff;
  int Tree;
  uint32_t Sb; // SbV[0] | SbV[1] << 10 | SbV[2] << 20 | Full << 30
};

struct bfs_args
{ // (KClearLP, KRecord7)
  const uinfo* UI;
  const uint8_t* Exps;
  int8_t* V;
  const uint32_t* LeafPos;
  const tree_desc* Trees;
  int NTrees, NU;
};

/* exclusive block prefix (blockDim.x a multiple of 32, <= 1024); Sm: 32 ints */
__device__ __forceinline__ int
BlockExcl(int V, int* Tot, int* Sm)
{
  int Wt;
  const int E = WarpExcl(V, &Wt);
  const int Wi = threadIdx.x >> 5, NWi = blockDim.x >> 5;
  if ((threadIdx.x & 31) == 0)
    Sm[Wi] = Wt;
  __syncthreads();
  int Pre = 0, T = 0;
  for (int K = 0; K < NWi; ++K)
  {
    const int X = Sm[K];
    Pre += K < Wi ? X : 0;
    T += X;
  }
  __syncthreads();
  *Tot = T;
  return Pre + E;
}

/* decoder: the leaf-parent planes of the non-empty units to -1 (KBfs7 writes only the children of significant
nodes; a leaf parent left at -1 has an insignificant ancestor), one warp per unit */
__global__ void
KClearLP(bfs_args B)
{
  const int Lane = threadIdx.x & 31;
  const int U = int((blockIdx.x * int64_t(blockDim.x) + threadIdx.x) >> 5);
  if (U >= B.NU || !B.Exps[U])
    return;
  const uinfo Ui = B.UI[U];
  const tree_desc& T = B.Trees[Ui.Tree];
  if (T.Height < 2)
    return;
  const int N = ((T.NLeaves / T.NodeLeaves[T.Height - 1]) + 15) / 16;
  uint4* P = (uint4*)(B.V + Ui.NodeOff + T.VBase[T.Height - 1]);
  for (int I = Lane; I < N; I += 32)
    P[I] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
}

/* the leaf groups of a thread (2^LC leaves each, LPT >> LC groups): per group the largest plane of its leaves (-1:
none) and the smallest plane of its significant leaves (99: none), one byte per group */
template <int LC> __device__ __forceinline__ void
LeafGroupPlanesT(const int (&Lv)[LPT], uint64_t& MaxP, uint64_t& MinP)
{
  MaxP = 0;
  MinP = 0;
#pragma unroll
  for (int G = 0; G < (LPT >> LC); ++G)
  {
    int Mx = -1, Mn = 99;
#pragma unroll
    for (int C = 0; C < (1 << LC); ++C)
    {
      const int V = Lv[(G << LC) + C];
      Mx = max(Mx, V);
      Mn = V >= 0 ? min(Mn, V) : Mn;
    }
    MaxP |= uint64_t(uint8_t(int8_t(Mx))) << (8 * G);
    MinP |= uint64_t(uint8_t(Mn)) << (8 * G);
  }
}

__device__ __forceinline__ void
LeafGroupPlanes(const int (&Lv)[LPT], int Lcp, uint64_t& MaxP, uint64_t& MinP)
{
  switch (Lcp)
  {
    case 0: LeafGroupPlanesT<0>(Lv, MaxP, MinP); break;
    case 1: LeafGroupPlanesT<1>(Lv, MaxP, MinP); break;
    case 2: LeafGroupPlanesT<2>(Lv, MaxP, MinP); break;
    case 3: LeafGroupPlanesT<3>(Lv, MaxP, MinP); break;
    default: LeafGroupPlanesT<4>(Lv, MaxP, MinP); break;
  }
}

template <typename Real, bool V7 = false> __global__ void __launch_bounds__(256, 4)
KEncode5(const Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, enc_out Out, int8_t* VAll,
         uint32_t* Cnt, uint32_t* CntW, int SigBytes, const int* List, const int* ListCnt, const Real* Dense, int DenseFirst)
{ // V7: stream v7 (the first refinement bits in the leaf planes, the tails without them; a thread takes LPT leaves in
  // raster order: the tails in raster order, the leaf bytes staged by leaf index in shared memory after the
  // coefficients; the counts: frames per depth, lane steps = frames x children); false: the units only (node planes
  // and tails: progressive (v1.2) encoding)
  // Dense: the level's detail coefficients unit-major (raster over the subband grid), unit u at (u - DenseFirst) * leaves // List: the blocks (Bk * NSub + Sub) to code (the others are empty, written by KListEnc); block i codes List[i] // dynamic shared memory: [Sig: SigBytes][the weighted coefficients by leaf index (padded)]
  extern __shared__ unsigned char SmemRaw[];
  int8_t* Sig = (int8_t*)SmemRaw;
  Real* Vs = (Real*)(SmemRaw + SigBytes);
  __shared__ int Buf[96], Buf2[96];
  __shared__ double WarpMax[32];
  __shared__ float WarpMaxF[32];
  __shared__ int Root;
  __shared__ int SFrD[MaxDepth]; // frames per depth
  if (threadIdx.x < MaxDepth)
    SFrD[threadIdx.x] = 0;
  const int BS = blockDim.x, Tid = threadIdx.x, Warp = Tid >> 5;
  int Bi = blockIdx.x;
  if (List)
  {
    if (Bi >= *ListCnt)
      return;
    Bi = __ldg(&List[Bi]);
  }
  const int Sub = Bi % La.NSub, Bk = Bi / La.NSub;
  unit_geo G;
  UnitGeo(Tb, La, Bk, Sub, &G);
  const tree_desc& T = *G.T;
  const int NLeaves = T.NLeaves, H = T.Height;
  if (Dense)
  { // contiguous unit: the same gather with unit-major strides
    A = Dense;
    G.Base = int64_t(G.Unit - DenseFirst) * NLeaves;
    G.Sx = 1;
    G.Sy = T.D[0];
    G.Sz = int64_t(T.D[0]) * T.D[1];
  }
  constexpr bool FM = sizeof(Real) == 4;
  constexpr bool DF = std::is_same<Real, df64>::value;
  /* double-float (QG): the magnitudes are quantized in the gather (|v| 2^-cut + rounding, floored; clamped to the
  unit's top plane later, as FloorU32 with that bound would) and stored as 32 bits + a sign bit by leaf index: half
  the shared memory of the 8-byte values (4 blocks per SM instead of 2). The host sizes the shared memory alike. */
  const bool QG = DF && Cut > -120 && Cut < 120;
  uint32_t* Ms = (uint32_t*)(SmemRaw + SigBytes);
  uint32_t* NegW = Ms + (NLeaves + NLeaves / 32 + 32);
  const float SfQ = QG ? __int_as_float((127 - Cut) << 23) : 0.f; // 2^-Cut
  df64 MaxDg = df64(0.f); // QG: this thread's max |v| over its gathered values
  if (QG)
  {
    for (int I = Tid; I <= NLeaves / 32; I += BS)
      NegW[I] = 0u;
    __syncthreads();
  }
  auto PutV = [&](int I, Real V) {
    if constexpr (DF)
    {
      if (QG)
      {
        const df64 Av = Abs(df64(V));
        if (MaxDg < Av)
          MaxDg = Av;
        Ms[I + (I >> 5)] = FloorU32(df64(__fmul_rn(Av.hi, SfQ), __fmul_rn(Av.lo, SfQ)) + df64(float(Rounding)), 0xFFFFFFFFu);
        if (df64(V).hi < 0.f)
          atomicOr(&NegW[I >> 5], 1u << (I & 31));
        return;
      }
    }
    Vs[I + (I >> 5)] = V;
  };
  { /* gather in raster order of the subband grid (neighbouring lanes, neighbouring addresses), by leaf index */
    const int Lx = 31 - __clz(T.D[0]), Lxy = Lx + 31 - __clz(T.D[1]);
    const uint16_t* Inv = Tb.InvLeaf + T.InvBase;
    if ((BS & ((1 << Lxy) - 1)) == 0)
    { // x, y fixed per thread: the xy weight and address hoisted; z steps by BS >> Lxy
      const int X = Tid & (T.D[0] - 1), Y = (Tid >> Lx) & (T.D[1] - 1), Dz = BS >> Lxy;
      const bool XYIn = G.Full || (X < G.SbV[0] && Y < G.SbV[1]);
      const int64_t Axy = G.Base + X * G.Sx + Y * G.Sy;
      const float Wxyf = FM ? __ldg(&G.Wxf[X * G.Stx]) * __ldg(&G.Wyf[Y * G.Sty]) : 0.f;
      const double Wxy = (FM || DF) ? 0.0 : __ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty]);
      df64 WxyD = df64(0.f);
      if constexpr (DF)
        WxyD = G.Wxd[X * G.Stx] * G.Wyd[Y * G.Sty];
      if constexpr (FM)
      { // every load of the thread issued before the first use (one DRAM latency instead of LPT / 4)
        {
          float Raw[LPT];
          uint32_t Iv[LPT / 2];
#pragma unroll
          for (int K = 0; K < LPT; ++K)
          {
            const int R = Tid + K * BS, Z = (Tid >> Lxy) + K * Dz;
            Raw[K] = 0.f;
            if (R < NLeaves && XYIn && (G.Full || Z < G.SbV[2]))
              Raw[K] = float(A[Axy + Z * G.Sz]);
          }
#pragma unroll
          for (int K = 0; K < LPT; K += 2)
          {
            const int R = Tid + K * BS;
            Iv[K / 2] = V7 ? uint32_t(R) | (uint32_t(R + BS) << 16)
                           : (R < NLeaves ? uint32_t(__ldg(&Inv[R])) : 0u) | (R + BS < NLeaves ? uint32_t(__ldg(&Inv[R + BS])) << 16 : 0u);
          }
#pragma unroll
          for (int K = 0; K < LPT; ++K)
          {
            const int R = Tid + K * BS, Z = (Tid >> Lxy) + K * Dz;
            if (R < NLeaves)
            {
              const float W = XYIn && (G.Full || Z < G.SbV[2]) ? Wxyf * __ldg(&G.Wzf[Z * G.Stz]) : 0.f;
              PutV(int((Iv[K / 2] >> (16 * (K & 1))) & 0xFFFFu), Real(W * Raw[K]));
            }
          }
          goto Gathered;
        }
      }
#pragma unroll 4
      for (int R = Tid, Z = Tid >> Lxy; R < NLeaves; R += BS, Z += Dz)
      {
        Real V = Real(0);
        if (XYIn && (G.Full || Z < G.SbV[2]))
        {
          if constexpr (DF)
            V = Real((WxyD * G.Wzd[Z * G.Stz]) * df64(A[Axy + Z * G.Sz]));
          else if (FM)
            V = Real((Wxyf * __ldg(&G.Wzf[Z * G.Stz])) * float(A[Axy + Z * G.Sz]));
          else
            V = Real((Wxy * __ldg(&G.Wz[Z * G.Stz])) * double(A[Axy + Z * G.Sz]));
        }
        PutV(V7 ? R : int(__ldg(&Inv[R])), V);
      }
    }
    else
#pragma unroll 4
    for (int R = Tid; R < NLeaves; R += BS)
    {
      const int X = R & (T.D[0] - 1), Y = (R >> Lx) & (T.D[1] - 1), Z = R >> Lxy;
      Real V = Real(0);
      if (G.Full || (X < G.SbV[0] && Y < G.SbV[1] && Z < G.SbV[2]))
      {
        if (FM)
        {
          const float W = (__ldg(&G.Wxf[X * G.Stx]) * __ldg(&G.Wyf[Y * G.Sty])) * __ldg(&G.Wzf[Z * G.Stz]);
          V = Real(W * float(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]));
        }
        else if constexpr (DF)
          V = Real(((G.Wxd[X * G.Stx] * G.Wyd[Y * G.Sty]) * G.Wzd[Z * G.Stz]) * df64(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]));
        else
        {
          const double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
          V = Real(W * double(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]));
        }
      }
      PutV(V7 ? R : int(__ldg(&Inv[R])), V);
    }
  }
Gathered:
  __syncthreads();
  float Vf[LPT];
  uint32_t Valid = 0;
  double MaxAbs = 0;
  float MaxF = 0;
  df64 MaxD = df64(0.f);
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    Vf[K] = 0;
    const int I = Tid * LPT + K;
    if (I < NLeaves && (G.Full || LeafValid(G, V7 ? RasterPos5(T, I) : __ldg(&G.LeafPos[I]))))
    {
      if (QG)
      {
        Valid |= 1u << K;
        continue;
      }
      const Real V = Vs[I + (I >> 5)];
      if (FM)
      {
        Vf[K] = float(V);
        MaxF = fmaxf(MaxF, fabsf(Vf[K]));
      }
      else if constexpr (DF)
      {
        const df64 Av = Abs(df64(V));
        if (MaxD < Av)
          MaxD = Av;
      }
      else
        MaxAbs = fmax(MaxAbs, fabs(double(V)));
      Valid |= 1u << K;
    }
  }
  if constexpr (DF)
    MaxAbs = double(QG ? MaxDg : MaxD); // (invalid leaves gathered 0: the same maximum)
  if (FM)
  { // float maxima (exact: the max of floats is one of them, as double(max) = max of the doubles), every thread
    // reduces the warps' maxima itself (one barrier)
    for (int D = 16; D > 0; D >>= 1)
      MaxF = fmaxf(MaxF, __shfl_xor_sync(0xFFFFFFFFu, MaxF, D));
    if ((Tid & 31) == 0)
      WarpMaxF[Warp] = MaxF;
    __syncthreads();
    float M = 0.f;
    for (int W = 0; W < BS / 32; ++W)
      M = fmaxf(M, WarpMaxF[W]);
    MaxAbs = M;
  }
  else
  {
    for (int D = 16; D > 0; D >>= 1)
      MaxAbs = fmax(MaxAbs, __shfl_xor_sync(0xFFFFFFFFu, MaxAbs, D));
    if ((Tid & 31) == 0)
      WarpMax[Warp] = MaxAbs;
    __syncthreads();
    double M = 0;
    for (int W = 0; W < BS / 32; ++W)
      M = fmax(M, WarpMax[W]);
    MaxAbs = M;
  }
  int TopAbs = -100000;
  if (MaxAbs > 0)
  {
    int E;
    frexp(MaxAbs + Rounding * ldexp(1.0, Cut), &E);
    TopAbs = E - 1;
  }
  auto Empty = [&]() {
    if (Tid == 0)
    {
      Cnt[G.Unit] = 0;
      CntW[G.Unit] = 0;
      Out.Exps[G.Unit] = 0;
      for (int Pl = 0; Pl < MaxNP; ++Pl)
        Out.Sizes[int64_t(G.Unit) * MaxNP + Pl] = 0;
    }
  };
  if (!(MaxAbs > 0) || TopAbs < Cut)
  {
    Empty();
    return;
  }
  const int CutAbs = max(Cut, TopAbs - 61);
  const int P = TopAbs - CutAbs;
  if (P >= MaxNP || CutAbs != Cut)
  {
    if (Tid == 0)
      atomicExch(Out.Error, 1);
    Empty();
    return;
  }
  const double Scale = ldexp(1.0, -CutAbs);
  uint32_t M[LPT];
  uint32_t Neg = 0;
  const uint32_t MMax = P >= 31 ? 0xFFFFFFFFu : ((2u << P) - 1u);
  if (QG)
  { // magnitudes quantized in the gather (CutAbs = Cut here)
    const uint32_t Nw = (NegW[(Tid * LPT) >> 5] >> ((Tid * LPT) & 31)) & ((LPT >= 32) ? 0xFFFFFFFFu : ((1u << LPT) - 1u));
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      M[K] = 0;
      if ((Valid >> K) & 1)
      {
        const int I = Tid * LPT + K;
        M[K] = min(Ms[I + (I >> 5)], MMax);
        Neg |= ((Nw >> K) & 1u) << K;
      }
    }
  }
  else if (DF && CutAbs > -120 && CutAbs < 120)
  { // double-float: |v| 2^-cut + rounding (exact scaling), floor in float arithmetic
    const float Sf = __int_as_float((127 - CutAbs) << 23); // 2^-CutAbs
    const df64 Rd = df64(float(Rounding));
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      M[K] = 0;
      if ((Valid >> K) & 1)
      {
        const df64 V = df64(Vs[Tid * LPT + K + ((Tid * LPT + K) >> 5)]);
        const df64 Av = Abs(V);
        M[K] = FloorU32(df64(__fmul_rn(Av.hi, Sf), __fmul_rn(Av.lo, Sf)) + Rd, MMax);
        if (V.hi < 0.f)
          Neg |= 1u << K;
      }
    }
  }
  else if (FM && P <= 22)
  {
    const float Sf = float(Scale), Rf = float(Rounding);
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      M[K] = min(uint32_t(fabsf(Vf[K]) * Sf + Rf), MMax);
      if (Vf[K] < 0)
        Neg |= 1u << K;
    }
  }
  else
  {
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      M[K] = 0;
      if ((Valid >> K) & 1)
      {
        double V;
        if (!FM)
          V = double(Vs[Tid * LPT + K + ((Tid * LPT + K) >> 5)]);
        else
        {
          uint32_t Pos = V7 ? RasterPos5(T, Tid * LPT + K) : __ldg(&G.LeafPos[Tid * LPT + K]);
          int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
          double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
          V = W * double(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]);
        }
        M[K] = min(uint32_t(int64_t(fabs(V) * Scale + Rounding)), MMax);
        if (V < 0)
          Neg |= 1u << K;
      }
    }
  }
  int Lv[LPT]; // leaf planes
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    Lv[K] = ((Valid >> K) & 1) && M[K] ? 31 - __clz(M[K]) : -1;
  /* v7: the leaf bytes (plane | 0x40 | the refinement bit << 5; 0xFF: insignificant) by leaf index in shared memory,
  then this thread's leaves in leaf order (LvL) for the node planes */
  uint8_t* LB = (uint8_t*)SmemRaw + SigBytes +
                (((QG ? 4 * size_t(NLeaves + NLeaves / 32 + 32) + 4 * size_t(NLeaves / 32 + 1)
                      : sizeof(Real) * size_t(NLeaves + NLeaves / 32 + 32)) + 15) & ~size_t(15));
  int LvL[LPT];
  if (V7)
  {
    const uint16_t* Inv = Tb.InvLeaf + T.InvBase;
    uint32_t Ir[LPT / 2]; // (the thread's 16 raster -> leaf entries: two 16-byte loads when whole)
    if (Tid * LPT + 16 <= NLeaves)
    {
      const uint4 A0 = __ldg((const uint4*)(Inv + Tid * LPT)), A1 = __ldg((const uint4*)(Inv + Tid * LPT + 8));
      Ir[0] = A0.x; Ir[1] = A0.y; Ir[2] = A0.z; Ir[3] = A0.w;
      Ir[4] = A1.x; Ir[5] = A1.y; Ir[6] = A1.z; Ir[7] = A1.w;
    }
    else
#pragma unroll
      for (int K = 0; K < LPT / 2; ++K)
      {
        const int R = Tid * LPT + 2 * K;
        Ir[K] = (R < NLeaves ? uint32_t(__ldg(&Inv[R])) : 0u) | (R + 1 < NLeaves ? uint32_t(__ldg(&Inv[R + 1])) << 16 : 0u);
      }
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      const int R = Tid * LPT + K;
      if (R < NLeaves)
      {
        uint32_t Bv = uint32_t(uint8_t(int8_t(Lv[K])));
        if (Lv[K] >= 1)
          Bv |= 0x40u | (((M[K] >> (Lv[K] - 1)) & 1u) << 5);
        LB[(Ir[K >> 1] >> (16 * (K & 1))) & 0xFFFFu] = uint8_t(Bv);
      }
    }
    __syncthreads();
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      const int I = Tid * LPT + K;
      const uint32_t Bv = I < NLeaves ? LB[I] : 0xFFu;
      LvL[K] = Bv == 0xFFu ? -1 : int(Bv & 31u);
    }
  }
  else
  {
#pragma unroll
    for (int K = 0; K < LPT; ++K)
      LvL[K] = Lv[K];
  }
  /* internal planes: leaf parents (groups of Ncp leaves of this thread), then the max of the children */
  uint64_t GMax = ~uint64_t(0), GMin = 0; // per leaf group: the largest plane, the smallest significant plane
  if (H > 0)
  {
    const int Ncp = T.NChildren[H - 1], Lcp = __ffs(Ncp) - 1; // a power of two
    const int NL = max(0, min(LPT, NLeaves - Tid * LPT)), NG = (NL + Ncp - 1) >> Lcp;
    const int PB = T.NodeBase[H - 1] + ((Tid * LPT) >> Lcp);
    LeafGroupPlanes(LvL, Lcp, GMax, GMin);
    for (int Gi = 0; Gi < NG; ++Gi)
      Sig[PB + Gi] = int8_t(uint8_t(GMax >> (8 * Gi)));
  }
  __syncthreads();
  for (int Dp = H - 2; Dp >= 0; --Dp)
  {
    const int Nd = T.NodeBase[Dp + 1] - T.NodeBase[Dp], Nc = T.NChildren[Dp];
    for (int J = Tid; J < Nd; J += BS)
    {
      int S = -1;
      for (int C = 0; C < Nc; ++C)
        S = max(S, int(Sig[T.NodeBase[Dp + 1] + J * Nc + C]));
      Sig[T.NodeBase[Dp] + J] = int8_t(S);
    }
    __syncthreads();
  }
  if (Tid == 0)
    Root = H > 0 ? int(Sig[0]) : Lv[0];
  __syncthreads();
  if (Root < 0)
  {
    Empty();
    return;
  }
  { // node planes
    const chunk_desc& Cd = Tb.Chunks[G.Chunk];
    int8_t* Vu = VAll + Cd.NodeBase + int64_t(G.Unit - Cd.UnitBase) * NodeStride(T);
    for (int Dp = 0; Dp < H; ++Dp)
    {
      int8_t* Vd = Vu + NodeDepthBase(T, Dp);
      for (int J = Tid; J < T.NodeBase[Dp + 1] - T.NodeBase[Dp]; J += BS)
        Vd[J] = Sig[T.NodeBase[Dp] + J];
    }
    if (Tid * LPT < NLeaves)
    {
      uint32_t W[4] = { 0, 0, 0, 0 };
      if (V7)
      {
        if (Tid * LPT + 16 <= NLeaves)
        {
          const uint4 Q = *(const uint4*)(LB + Tid * LPT);
          W[0] = Q.x; W[1] = Q.y; W[2] = Q.z; W[3] = Q.w;
        }
        else
          for (int K = 0; Tid * LPT + K < NLeaves; ++K)
            W[K >> 2] |= uint32_t(LB[Tid * LPT + K]) << (8 * (K & 3));
      }
      else
#pragma unroll
      for (int K = 0; K < LPT; ++K)
        W[K >> 2] |= uint32_t(uint8_t(int8_t(Lv[K]))) << (8 * (K & 3));
      *(uint4*)(Vu + NodeLeafOff(T) + Tid * LPT) = make_uint4(W[0], W[1], W[2], W[3]);
    }
  }
  int Nb = 0, Off, Tot;
  {
    if constexpr (V7)
    { /* v7: the frames (significant internal nodes) of each depth */
      for (int Dp = 0; Dp < H; ++Dp)
      {
        const int Nd = T.NodeBase[Dp + 1] - T.NodeBase[Dp];
        int Fl = 0;
        for (int J = Tid; J < Nd; J += BS)
          Fl += Sig[T.NodeBase[Dp] + J] >= 0 ? 1 : 0;
        const int Fw = int(__reduce_add_sync(0xFFFFFFFFu, unsigned(Fl)));
        if ((Tid & 31) == 0 && Fw)
          atomicAdd(&SFrD[Dp], Fw);
      }
    }
    /* the tail bits (sign + bits below the MSB per significant leaf; v7: without the first refinement bit) */
#pragma unroll
    for (int K = 0; K < LPT; ++K)
      Nb += V7 ? (H > 0 ? Lv[K] + (Lv[K] < 1 ? 1 : 0) : 1 + Lv[K]) : Lv[K] >= 0 ? 1 + Lv[K] : 0;
    int O1, T1;
    BlockScan2(0, Nb, Buf2, &O1, &Off, &T1, &Tot); // (its barrier also completes SFrD)
    if (Tid == 0 && V7)
    { // (symbols <= lane steps = frames x children: the words' bound and the warps' cost)
      uint32_t W7 = 0;
      for (int Dp = 0; Dp < H && Dp < MaxDepth; ++Dp)
        W7 += uint32_t(SFrD[Dp]) * uint32_t(T.NChildren[Dp]);
      Cnt[G.Unit] = W7;
      CntW[G.Unit] = W7;
    }
    if (V7 && Out.NFu && Tid < Out.NFuDepths)
      Out.NFu[int64_t(Tid) * Out.NFuStride + G.Unit] = uint32_t(SFrD[Tid]);
  }
  __shared__ uint64_t SBase;
  const uint64_t Words = (uint64_t(Tot) + 31) / 32;
  if (Tid == 0)
  {
    SBase = atomicAdd((unsigned long long*)Out.Cursor, (unsigned long long)(Words * 32));
    if (SBase + Words * 32 > Out.ScratchBits)
      atomicExch(Out.Error, 2);
  }
  __syncthreads();
  const uint64_t UBase = SBase;
  if (UBase + Words * 32 > Out.ScratchBits)
    return;
  /* the tails packed in shared memory (the coefficient buffer is free), then copied out */
  uint32_t* Tw = (uint32_t*)Vs;
  for (int W = Tid; W < int(Words); W += BS)
    Tw[W] = 0;
  __syncthreads();
  uint64_t Pw = uint64_t(Off);
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    if (Lv[K] >= 0)
    { // sign, then the bits below the MSB (v7, H > 0: below the first refinement bit, which a symbol carries: 1 + E =
      // max(plane, 1))
      const int E = V7 ? (H > 0 ? max(Lv[K], 1) - 1 : Lv[K]) : Lv[K];
      const uint32_t Mant = M[K] & ((1u << E) - 1u);
      PutRun(Tw, Pw, ((Neg >> K) & 1u) | (Mant << 1), 1 + E);
      Pw += 1 + E;
    }
  __syncthreads();
  for (int W = Tid; W < int(Words); W += BS)
    Out.Scratch[UBase / 32 + W] = Tw[W];
  if (Tid == 0)
  {
    Out.Exps[G.Unit] = uint8_t(Root + 1);
    if (Out.NonEmpty)
      atomicAdd(Out.NonEmpty, 1u);
    Out.Sizes[int64_t(G.Unit) * MaxNP] = uint32_t(Tot);
    for (int Pl = 1; Pl < MaxNP; ++Pl)
      Out.Sizes[int64_t(G.Unit) * MaxNP + Pl] = 0;
    Out.UnitBase[G.Unit] = UBase;
  }
}

/* Decoder: the magnitudes of a unit from its leaf planes and tails, dequantized and scattered */
template <typename Real> __device__ __forceinline__ void
ReconUnit(Real* A, const coder_tables& Tb, const level_args& La, int Cut, double Rounding, const dec_in& In,
          const int8_t* VAll, int Mode, Real* Dense, int DenseFirst, int Bi, int3 BLo = make_int3(0, 0, 0),
          int3 BHi = make_int3(-1, -1, -1))
{ // (BLo..BHi, when BHi.x >= 0: a part's lifting box, level coordinates: the values outside it are not written) // thread t takes raster positions t LPT .. (the tails in raster order), its leaf bytes staged in shared memory // Dense: unit-major raster output (empty units are not written) // Mode 0: every unit; 1: the empty units only (zeros); 2: the non-empty units only // dynamic shared memory: the unit's values by leaf index (padded), written out leaf by leaf (coalesced)
  extern __shared__ unsigned char SmemRaw[];
  Real* Vs = (Real*)SmemRaw;
  __shared__ int Buf[96];
  const int Tid = threadIdx.x;
  const int Sub = Bi % La.NSub, Bk = Bi / La.NSub;
  unit_geo G;
  UnitGeo(Tb, La, Bk, Sub, &G);
  const tree_desc& T = *G.T;
  const int NLeaves = T.NLeaves, H = T.Height;
  const int E = In.Exps[G.Unit];
  if ((Mode == 1 && E) || (Mode == 2 && !E) || (Dense && !E))
    return;
  /* write-out in raster order of the subband grid (x fastest): neighbouring lanes, neighbouring addresses */
  const int Lx = 31 - __clz(T.D[0]), Lxy = Lx + 31 - __clz(T.D[1]);
  /* (a box: the subband grid's index ranges inside it, [Ix0, Ix1] per axis; the grid's first position and stride per
  axis from its chunk's subband) */
  int3 Ix0 = make_int3(0, 0, 0), Ix1 = make_int3(T.D[0] - 1, T.D[1] - 1, T.D[2] - 1);
  if (BHi.x >= 0)
  {
    const subband_desc& Sd = Tb.Subbands[Tb.Chunks[G.Chunk].Sub];
    const int Bx = Bk % La.NB.x, By = (Bk / La.NB.x) % La.NB.y, Bz = Bk / (La.NB.x * La.NB.y);
    const int F[3] = { Bx * La.BD.x + Sd.From[0], By * La.BD.y + Sd.From[1], Bz * La.BD.z + Sd.From[2] };
    const int Lo[3] = { BLo.x, BLo.y, BLo.z }, Hi[3] = { BHi.x, BHi.y, BHi.z };
    int I0[3], I1[3];
    for (int Ax = 0; Ax < 3; ++Ax)
    {
      const int St = Sd.Strd[Ax];
      I0[Ax] = Lo[Ax] <= F[Ax] ? 0 : (Lo[Ax] - F[Ax] + St - 1) / St;
      I1[Ax] = Hi[Ax] < F[Ax] ? -1 : (Hi[Ax] - F[Ax]) / St;
    }
    Ix0 = make_int3(I0[0], I0[1], I0[2]);
    Ix1 = make_int3(I1[0], I1[1], I1[2]);
  }
  auto Out = [&](int R, Real V) {
    const int X = R & (T.D[0] - 1), Y = (R >> Lx) & (T.D[1] - 1), Z = R >> Lxy;
    if ((G.Full || (X < G.SbV[0] && Y < G.SbV[1] && Z < G.SbV[2])) && X >= Ix0.x && X <= Ix1.x && Y >= Ix0.y &&
        Y <= Ix1.y && Z >= Ix0.z && Z <= Ix1.z)
      A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz] = V;
  };
  if (E == 0)
  {
#pragma unroll 4
    for (int R = Tid; R < NLeaves; R += blockDim.x)
      Out(R, Real(0));
    return;
  }
  /* float math (FMd): the weights are applied in the raster-order write-out (x, y fixed per thread), so the leaf
  positions are needed only for partial units or the double math */
  const bool FMd = sizeof(Real) == 4 && E - 1 <= 22;
  const bool NeedPos = !G.Full || !FMd;
  uint32_t Pos[LPT];
  uint32_t Valid = 0;
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    const int R = Tid * LPT + K; // (the raster position's coordinates)
    Pos[K] = (NeedPos && R < NLeaves) ? uint32_t(R & (T.D[0] - 1)) | (uint32_t((R >> Lx) & (T.D[1] - 1)) << 10) |
                                          (uint32_t(R >> Lxy) << 20)
                                      : 0u;
  }
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    if (Tid * LPT + K < NLeaves && (G.Full || LeafValid(G, Pos[K])))
      Valid |= 1u << K;
  int Lv[LPT];
  uint32_t Jr = 0, JrB = 0; // leaves whose bit plane - 1 came in a symbol, and its values
  if (H == 0)
  {
#pragma unroll
    for (int K = 0; K < LPT; ++K)
      Lv[K] = K == 0 && Tid == 0 ? E - 1 : -1;
  }
  else
  {
    uint4 W = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    uint32_t Ok = 0; // leaves whose ancestors are all significant (the planes below an insignificant node are not written)
    uint32_t Ir[LPT / 2]; // (this thread's raster positions' leaf indices, loaded first: their latency beside W's)
    {
      const uint16_t* Inv = Tb.InvLeaf + T.InvBase;
      if (Tid * LPT + 16 <= NLeaves)
      {
        const uint4 A0 = __ldg((const uint4*)(Inv + Tid * LPT)), A1 = __ldg((const uint4*)(Inv + Tid * LPT + 8));
        Ir[0] = A0.x; Ir[1] = A0.y; Ir[2] = A0.z; Ir[3] = A0.w;
        Ir[4] = A1.x; Ir[5] = A1.y; Ir[6] = A1.z; Ir[7] = A1.w;
      }
      else
      {
#pragma unroll
        for (int K = 0; K < LPT / 2; ++K)
        {
          const int R = Tid * LPT + 2 * K;
          Ir[K] = (R < NLeaves ? uint32_t(__ldg(&Inv[R])) : 0u) | (R + 1 < NLeaves ? uint32_t(__ldg(&Inv[R + 1])) << 16 : 0u);
        }
      }
    }
    if (Tid * LPT < NLeaves)
    {
      const chunk_desc& Cd = Tb.Chunks[G.Chunk];
      const int8_t* Vu = VAll + Cd.NodeBase + int64_t(G.Unit - Cd.UnitBase) * NodeStride(T);
      W = *(const uint4*)(Vu + NodeLeafOff(T) + Tid * LPT);
      const int Ncp = T.NChildren[H - 1];
      const int8_t* Lp = Vu + T.VBase[H - 1] + (Tid * LPT) / Ncp;
      for (int K0 = 0; K0 < LPT; K0 += Ncp)
        if (H == 1 || (Tid * LPT + K0 < NLeaves && Lp[K0 / Ncp] >= 0))
          Ok |= ((1u << Ncp) - 1u) << K0;
    }
    uint32_t Ws[4] = { W.x, W.y, W.z, W.w };
    { /* the leaf bytes (0xFF below an insignificant leaf parent) to shared memory (aliasing the values, written after
      the scan's barrier), then this thread's raster positions */
      uint8_t* Ls = (uint8_t*)SmemRaw;
#pragma unroll
      for (int K = 0; K < LPT; ++K)
        if (!((Ok >> K) & 1))
          Ws[K >> 2] |= 0xFFu << (8 * (K & 3));
      if (Tid * LPT < NLeaves)
      {
        if (Tid * LPT + 16 <= NLeaves)
          *(uint4*)(Ls + Tid * LPT) = make_uint4(Ws[0], Ws[1], Ws[2], Ws[3]);
        else
          for (int K = 0; Tid * LPT + K < NLeaves; ++K)
            Ls[Tid * LPT + K] = uint8_t(Ws[K >> 2] >> (8 * (K & 3)));
      }
      __syncthreads();
#pragma unroll
      for (int K = 0; K < LPT; ++K)
      {
        const int R = Tid * LPT + K;
        const uint32_t Bv = R < NLeaves ? uint32_t(Ls[(Ir[K >> 1] >> (16 * (K & 1))) & 0xFFFFu]) : 0xFFu;
        Ws[K >> 2] = (Ws[K >> 2] & ~(0xFFu << (8 * (K & 3)))) | (Bv << (8 * (K & 3)));
      }
      Ok = 0xFFFFFFFFu;
    }
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      const uint32_t Bv = (Ws[K >> 2] >> (8 * (K & 3))) & 0xFFu;
      Lv[K] = ((Ok >> K) & 1) ? int(int8_t(uint8_t(Bv))) : -1;
      if (Lv[K] >= 0)
      { // bit 6: the first refinement bit came in a symbol, its value in bit 5
        Jr |= ((Bv >> 6) & 1u) << K;
        JrB |= ((Bv >> 5) & 1u) << K;
        Lv[K] = int(Bv & 31u);
      }
    }
  }
  int Nb = 0;
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    if (!((Valid >> K) & 1))
      Lv[K] = -1;
    Nb += Lv[K] >= 0 ? 1 + Lv[K] - int((Jr >> K) & 1u) : 0;
  }
  int Off, Od, Tot, Td;
  BlockScan2(Nb, 0, Buf, &Off, &Od, &Tot, &Td);
  const uint64_t Uo = In.UnitOff[G.Unit];
  uint64_t Pr = uint64_t(uint32_t(Uo)) + Off;
  uint32_t Rr[LPT]; // the tails (independent loads)
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    const int L = Lv[K] >= 0 ? 1 + Lv[K] - int((Jr >> K) & 1u) : 0;
    Rr[K] = L ? GetTail7(In, uint32_t(Uo >> 32), uint32_t(Pr), L) : 0u;
    Pr += L;
  }
  const double Scale = ldexp(1.0, Cut);
  const double Bias = In.RecOffset - Rounding;
  const float ScaleF = float(Scale), BiasF = float(Bias);
  constexpr bool DF = std::is_same<Real, df64>::value;
  const df64 BiasD = DF ? df64(Bias) : df64(0.f);
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    const int I = Tid * LPT + K;
    Real Val = Real(0);
    if (((Valid >> K) & 1) && Lv[K] >= 0)
    {
      const int X = Pos[K] & 0x3FF, Y = (Pos[K] >> 10) & 0x3FF, Z = (Pos[K] >> 20) & 0x3FF;
      const int Eb = Lv[K];
      const uint32_t R = Rr[K];
      uint32_t Mg = (1u << Eb) | (Eb ? (R >> 1) & ((1u << Eb) - 1u) : 0u);
      if ((Jr >> K) & 1u) // (Eb >= 1) bit Eb - 1 from the symbol, the tail holds the bits below it
        Mg = (1u << Eb) | (((JrB >> K) & 1u) << (Eb - 1)) | ((R >> 1) & ((1u << (Eb - 1)) - 1u));
      const bool Ng = R & 1u;
      if (FMd)
      { // ((m + bias) scale), weighted at the write-out
        const float Vv = (float(Mg) + BiasF) * ScaleF;
        Val = Real(Ng ? -Vv : Vv);
      }
      else if constexpr (DF)
      { // ((m + bias) 2^cut) (1/wx)(1/wy)(1/wz), m split exactly into two floats
        df64 Vv = (QuickTwoSum(float(Mg & 0xFFFFFF00u), float(Mg & 0xFFu)) + BiasD) * df64(ScaleF);
        if (Ng)
          Vv = -Vv;
        Val = Real(Vv * ((G.Ixd[X * G.Stx] * G.Iyd[Y * G.Sty]) * G.Izd[Z * G.Stz]));
      }
      else
      {
        double Vv = (double(Mg) + Bias) * Scale;
        if (Ng)
          Vv = -Vv;
        double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
        Val = Real(Vv / W);
      }
    }
    if (I < NLeaves)
      Vs[I + (I >> 5)] = Val;
  }
  __syncthreads();
  auto Weighted = [&](int R, Real V) -> Real { // FMd: v * ((1/wx 1/wy) 1/wz)
    if (!FMd)
      return V;
    const int X = R & (T.D[0] - 1), Y = (R >> Lx) & (T.D[1] - 1), Z = R >> Lxy;
    return Real(float(V) * ((__ldg(&G.Ixf[X * G.Stx]) * __ldg(&G.Iyf[Y * G.Sty])) * __ldg(&G.Izf[Z * G.Stz])));
  };
  if (Dense)
  {
    Real* Du = Dense + int64_t(G.Unit - DenseFirst) * NLeaves;
#pragma unroll 4
    for (int R = Tid; R < NLeaves; R += blockDim.x)
      Du[R] = Weighted(R, Vs[R + (R >> 5)]);
    return;
  }
#pragma unroll 4
  for (int R = Tid; R < NLeaves; R += blockDim.x)
    Out(R, Weighted(R, Vs[R + (R >> 5)]));
}

/* one block per unit (List == nullptr), or blocks looping over the listed blocks (the non-empty units of a dense
level: an empty unit writes nothing there) */
template <typename Real> __global__ void
KRecon(Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, dec_in In, const int8_t* VAll, int Mode,
       Real* Dense, int DenseFirst, const int* List, const int* ListCnt, int3 BLo = make_int3(0, 0, 0),
       int3 BHi = make_int3(-1, -1, -1))
{ // (BLo..BHi: a part's lifting box (DecodeWindows), the values outside it not written; BHi.x < 0: every value)
  if (!List)
  {
    ReconUnit<Real>(A, Tb, La, Cut, Rounding, In, VAll, Mode, Dense, DenseFirst, int(blockIdx.x), BLo, BHi);
    return;
  }
  const int N = *ListCnt;
  for (int I = blockIdx.x; I < N; I += gridDim.x)
  {
    ReconUnit<Real>(A, Tb, La, Cut, Rounding, In, VAll, Mode, Dense, DenseFirst, __ldg(&List[I]), BLo, BHi);
    __syncthreads(); // shared memory reused by the next unit
  }
}

/* encoder: the blocks (Bk * NSub + Sub) of a level whose unit may be non-empty (max |coefficient| x the largest weight
of the subband >= Thr, the smallest magnitude that quantizes to a nonzero value, with a margin); the others get the
outputs of an empty unit (as KEncode5's Empty) */
__global__ void
KListEnc(coder_tables Tb, level_args La, const uint32_t* UMax, const float* WMax, float Thr, int NBlocks, int* List,
         int* ListCnt, uint32_t* Cnt, uint32_t* CntW, uint8_t* Exps)
{
  const int B = blockIdx.x * blockDim.x + threadIdx.x;
  bool On = false;
  if (B < NBlocks)
  {
    const int Sub = B % La.NSub, Bk = B / La.NSub, C = La.ChunkBegin + Sub;
    const int U = Tb.Chunks[C].UnitBase + Bk;
    On = !(__uint_as_float(UMax[U]) * WMax[C] < Thr);
    if (!On)
    { // (the level's Sizes rows are zeroed by a memset)
      Cnt[U] = 0;
      CntW[U] = 0;
      Exps[U] = 0;
    }
  }
  const unsigned M = __ballot_sync(0xFFFFFFFFu, On);
  int Base = 0;
  if ((threadIdx.x & 31) == 0 && M)
    Base = atomicAdd(ListCnt, __popc(M));
  Base = __shfl_sync(0xFFFFFFFFu, Base, 0);
  if (On)
    List[Base + __popc(M & ((1u << (threadIdx.x & 31)) - 1u))] = B;
}

/* KListEnc for the units of brick rows [By0, By0 + NByB) x [Bz0, Bz0 + NBzB) (every subband, x brick) */
__global__ void
KListBand(coder_tables Tb, level_args La, const uint32_t* UMax, const float* WMax, float Thr, int By0, int NByB, int Bz0,
          int NBzB, int* List, int* ListCnt, uint32_t* Cnt, uint32_t* CntW, uint8_t* Exps)
{
  const int NBlk = La.NSub * La.NB.x * NByB * NBzB;
  const int J = blockIdx.x * blockDim.x + threadIdx.x;
  bool On = false;
  int B = 0;
  if (J < NBlk)
  {
    const int Sub = J % La.NSub;
    int R = J / La.NSub;
    const int Bx = R % La.NB.x;
    R /= La.NB.x;
    const int By = By0 + R % NByB, Bz = Bz0 + R / NByB;
    const int Bk = Bx + La.NB.x * (By + La.NB.y * Bz), C = La.ChunkBegin + Sub;
    B = Bk * La.NSub + Sub;
    const int U = Tb.Chunks[C].UnitBase + Bk;
    On = !(__uint_as_float(UMax[U]) * WMax[C] < Thr);
    if (!On)
    {
      Cnt[U] = 0;
      CntW[U] = 0;
      Exps[U] = 0;
    }
  }
  const unsigned M = __ballot_sync(0xFFFFFFFFu, On);
  int Base = 0;
  if ((threadIdx.x & 31) == 0 && M)
    Base = atomicAdd(ListCnt, __popc(M));
  Base = __shfl_sync(0xFFFFFFFFu, Base, 0);
  if (On)
    List[Base + __popc(M & ((1u << (threadIdx.x & 31)) - 1u))] = B;
}

/* the blocks (Bk * NSub + Sub) of a level whose unit is not empty */
__global__ void
KListUnits(coder_tables Tb, level_args La, const uint8_t* Exps, int NBlocks, int* List, int* Cnt)
{
  const int B = blockIdx.x * blockDim.x + threadIdx.x;
  bool On = false;
  if (B < NBlocks)
  {
    const int Sub = B % La.NSub, Bk = B / La.NSub;
    On = Exps[Tb.Chunks[La.ChunkBegin + Sub].UnitBase + Bk] != 0;
  }
  const unsigned M = __ballot_sync(0xFFFFFFFFu, On);
  int Base = 0;
  if ((threadIdx.x & 31) == 0 && M)
    Base = atomicAdd(Cnt, __popc(M));
  Base = __shfl_sync(0xFFFFFFFFu, Base, 0);
  if (On)
    List[Base + __popc(M & ((1u << (threadIdx.x & 31)) - 1u))] = B;
}

/* ------------------------------------------------------------------------------------------------
Container kernels
------------------------------------------------------------------------------------------------ */

/* Container tables: per segment of SegUnits units, the exponents (BIC of exp + 1) then the bit counts of
the non-empty units (BIC of bits + 1); the bit lengths of the segments are coded by one top-level BIC tree.
Binary interpolative coding in Teuhola's sequential form with bottom-short minimal binary codes, as in
new-codec (Moffat 2024, "Binary Interpolative Coding Revisited"; Teuhola 2008). */
constexpr int SegUnits = 64;

struct bit_sink
{
  uint32_t* W; // nullptr: count only
  uint64_t Pos;
};

__device__ __forceinline__ void
Put(bit_sink& S, uint32_t Bits, int Len)
{
  if (S.W)
    PutRun(S.W, S.Pos, Bits, Len);
  S.Pos += uint64_t(Len);
}

struct bit_src
{
  const uint32_t* W;
  uint64_t Pos;
};

__device__ __forceinline__ uint32_t
Get(bit_src& S, int Len)
{
  uint32_t V = GetRun(S.W, S.Pos, Len);
  S.Pos += uint64_t(Len);
  return V;
}

__device__ __forceinline__ void
GammaPut(bit_sink& S, uint32_t X) // X >= 1
{
  int K = 31 - __clz(X);
  Put(S, 1u << K, K + 1);
  if (K)
    Put(S, X & ((1u << K) - 1u), K);
}

__device__ __forceinline__ uint32_t
GammaGet(bit_src& S)
{
  uint32_t Peek = GetRun(S.W, S.Pos, 32);
  int K = __ffs(Peek) - 1;
  S.Pos += uint64_t(K + 1);
  return K ? ((1u << K) | Get(S, K)) : 1u;
}

/* V in [1, R] */
__device__ __forceinline__ void
BsbinPut(bit_sink& S, uint32_t V, uint32_t R)
{
  if (R <= 1)
    return;
  const int K = 32 - __clz(R - 1);
  const uint32_t Short = uint32_t((uint64_t(1) << K) - R);
  if (V <= Short)
    Put(S, V - 1, K - 1);
  else
  {
    const uint32_t L = V - 1 - Short;
    Put(S, ((L & 1u) << (K - 1)) | (Short + (L >> 1)), K);
  }
}

__device__ __forceinline__ uint32_t
BsbinGet(bit_src& S, uint32_t R)
{
  if (R <= 1)
    return 1;
  const int K = 32 - __clz(R - 1);
  const uint32_t Short = uint32_t((uint64_t(1) << K) - R);
  const uint32_t X = K > 1 ? Get(S, K - 1) : 0u;
  if (X < Short)
    return X + 1;
  const uint32_t L = ((X - Short) << 1) | Get(S, 1);
  return L + Short + 1;
}

/* T[N - 1 .. 2N - 2] = leaves (>= 1) on input; internal nodes are filled */
__device__ void
BicPut(bit_sink& S, uint32_t* T, int N)
{
  if (N <= 0)
    return;
  for (int P = N - 2; P >= 0; --P)
    T[P] = T[2 * P + 1] + T[2 * P + 2] - 1;
  GammaPut(S, T[0]);
  for (int P = 0; P + 1 < N; ++P)
  {
    const uint32_t Pa = T[P], L = T[2 * P + 1], R = T[2 * P + 2];
    BsbinPut(S, L <= R ? R - L + 1 : L - R, Pa);
  }
}

__device__ void
BicGet(bit_src& S, uint32_t* T, int N)
{
  if (N <= 0)
    return;
  T[0] = GammaGet(S);
  for (int P = 0; P + 1 < N; ++P)
  {
    const uint32_t Pa = T[P], V = BsbinGet(S, Pa);
    const uint32_t L = ((V + Pa) & 1u) == 0 ? 1 + (Pa - V) / 2 : (Pa + V + 1) / 2;
    T[2 * P + 1] = L;
    T[2 * P + 2] = Pa - L + 1;
  }
}

__device__ __forceinline__ int
BsbinLen(uint32_t V, uint32_t R);

/* BicPut by one warp (N <= 64, T in shared memory, leaves T[N - 1 ..] set): sums, code lengths, warp prefix, the codes
written at Pos (Out zeroed; nullptr: count only); returns the bit count */
__device__ int
WarpBicPut(uint32_t* T, int N, uint32_t* Out, uint64_t Pos)
{
  const int Lane = threadIdx.x & 31;
  if (N <= 0)
    return 0;
  __syncwarp();
  if (N >= 2)
    for (int D = 31 - __clz(N - 1); D >= 0; --D)
    {
      const int P = (1 << D) - 1 + Lane;
      if (Lane < (1 << D) && P <= N - 2)
        T[P] = T[2 * P + 1] + T[2 * P + 2] - 1;
      __syncwarp();
    }
  /* entries 2 lane, 2 lane + 1: 0 = gamma(T[0]), 1 + P = bsbin of node P */
  uint32_t V[2], R[2];
  int Ln[2];
#pragma unroll
  for (int J = 0; J < 2; ++J)
  {
    const int E = 2 * Lane + J;
    Ln[J] = 0;
    V[J] = 0;
    R[J] = 0;
    if (E < N)
    {
      if (E == 0)
      {
        V[J] = T[0];
        Ln[J] = 2 * (31 - __clz(T[0])) + 1;
      }
      else
      {
        const int P = E - 1;
        const uint32_t L = T[2 * P + 1], Rr = T[2 * P + 2];
        R[J] = T[P];
        V[J] = L <= Rr ? Rr - L + 1 : L - Rr;
        Ln[J] = BsbinLen(V[J], R[J]);
      }
    }
  }
  int Tot;
  const int Ex = WarpExcl(Ln[0] + Ln[1], &Tot);
  if (Out)
  {
    bit_sink S{ Out, Pos + uint64_t(Ex) };
#pragma unroll
    for (int J = 0; J < 2; ++J)
      if (2 * Lane + J < N)
      {
        if (2 * Lane + J == 0)
          GammaPut(S, V[J]);
        else
          BsbinPut(S, V[J], R[J]);
      }
  }
  __syncwarp();
  return Tot;
}

__device__ __forceinline__ int
BsbinLen(uint32_t V, uint32_t R)
{
  if (R <= 1)
    return 0;
  const int K = 32 - __clz(R - 1);
  return V <= uint32_t((uint64_t(1) << K) - R) ? K - 1 : K;
}

/* the top-level tree (segment bit lengths) = BicPut, one block: sums level by level, code lengths, block prefix, all
codes written at once (Out zeroed); Out == nullptr: count only. The tree is in shared memory when it fits. */
__device__ __forceinline__ void
TopTableBody(const uint32_t* SegLen, int NSeg, uint32_t* T, uint32_t* Out, uint64_t* TopBits, int* Sc)
{
  const int N = NSeg;
  if (N <= 0)
  {
    if (threadIdx.x == 0)
      *TopBits = 0;
    return;
  }
  for (int I = threadIdx.x; I < N; I += blockDim.x)
    T[N - 1 + I] = SegLen[I] + 1;
  __syncthreads();
  if (N >= 2)
    for (int D = 31 - __clz(N - 1); D >= 0; --D) // internal nodes 0 .. N - 2, level D: 2^D - 1 .. 2^(D + 1) - 2
    {
      const int P0 = (1 << D) - 1, P1 = min((2 << D) - 2, N - 2);
      for (int P = P0 + threadIdx.x; P <= P1; P += blockDim.x)
        T[P] = T[2 * P + 1] + T[2 * P + 2] - 1;
      __syncthreads();
    }
  /* entries: 0 = gamma(T[0]), 1 + P = bsbin of node P */
  const int NE = N, Ipt = (NE + blockDim.x - 1) / blockDim.x, E0 = min(NE, int(threadIdx.x) * Ipt), E1 = min(NE, E0 + Ipt);
  auto Entry = [&](int E, uint32_t* V, uint32_t* R) -> int {
    if (E == 0)
    {
      *V = T[0];
      return 2 * (31 - __clz(T[0])) + 1;
    }
    const int P = E - 1;
    const uint32_t Pa = T[P], L = T[2 * P + 1], Rr = T[2 * P + 2];
    *V = L <= Rr ? Rr - L + 1 : L - Rr;
    *R = Pa;
    return BsbinLen(*V, Pa);
  };
  int Loc = 0;
  for (int E = E0; E < E1; ++E)
  {
    uint32_t V, R = 0;
    Loc += Entry(E, &V, &R);
  }
  int Tot;
  const int Ex = BlockExcl(Loc, &Tot, Sc);
  if (Out)
  {
    bit_sink S{ Out, uint64_t(Ex) };
    for (int E = E0; E < E1; ++E)
    {
      uint32_t V, R = 0;
      Entry(E, &V, &R);
      if (E == 0)
        GammaPut(S, V);
      else
        BsbinPut(S, V, R);
    }
  }
  if (threadIdx.x == 0)
    *TopBits = uint64_t(Tot);
}

__global__ void __launch_bounds__(1024)
KTopTable(const uint32_t* SegLen, int NSeg, uint32_t* Tree, uint32_t* Out, uint64_t* TopBits)
{
  extern __shared__ uint32_t TSm[];
  __shared__ int Sc[32];
  TopTableBody(SegLen, NSeg, Tree ? Tree : TSm, Out, TopBits, Sc);
}

/* block exclusive scan of 64-bit values (blockDim a multiple of 32, <= 1024); Sm: 32 entries */
__device__ __forceinline__ uint64_t
BlockExcl64(uint64_t V, uint64_t* Tot, uint64_t* Sm)
{
  const int Lane = threadIdx.x & 31, W = threadIdx.x >> 5, NW = (blockDim.x + 31) >> 5;
  uint64_t X = V;
  for (int D = 1; D < 32; D <<= 1)
  {
    const uint64_t Y = __shfl_up_sync(0xFFFFFFFFu, X, D);
    if (Lane >= D)
      X += Y;
  }
  if (Lane == 31)
    Sm[W] = X;
  __syncthreads();
  if (W == 0)
  {
    uint64_t S = Lane < NW ? Sm[Lane] : 0;
    for (int D = 1; D < 32; D <<= 1)
    {
      const uint64_t Y = __shfl_up_sync(0xFFFFFFFFu, S, D);
      if (Lane >= D)
        S += Y;
    }
    Sm[Lane] = S;
  }
  __syncthreads();
  const uint64_t Base = W ? Sm[W - 1] : 0;
  *Tot = Sm[NW - 1];
  __syncthreads();
  return Base + X - V;
}

__device__ __forceinline__ int
GammaLen(uint32_t V)
{
  return 2 * (31 - __clz(V)) + 1;
}

/* decoder: sequential (truncated binary codes), one thread, the tree in shared memory when it fits */
__global__ void
KTopTableDec(const uint32_t* In, int NSeg, uint32_t* Tree, uint32_t* SegLen, uint64_t* TopBits, int NWords)
{ // NWords > 0: the table bits are staged in shared memory after the tree (a chain of dependent reads otherwise)
  extern __shared__ uint32_t TSm[];
  uint32_t* T = Tree ? Tree : TSm;
  uint32_t* Bits = TSm + (Tree ? 0 : 2 * NSeg);
  for (int I = threadIdx.x; I < NWords; I += blockDim.x)
    Bits[I] = __ldg(&In[I]);
  if (NWords)
    __syncthreads();
  if (threadIdx.x == 0)
  {
    if (NWords)
    { // BicGet with shared-memory reads
      uint64_t Pos = 0;
      auto Run = [&](int Len) -> uint32_t {
        if (Len <= 0)
          return 0u;
        const uint64_t Wd = Pos >> 5;
        const int Sh = int(Pos & 31);
        uint64_t X = Bits[Wd];
        if (Sh + Len > 32)
          X |= uint64_t(Bits[Wd + 1]) << 32;
        Pos += uint64_t(Len);
        const uint32_t R = uint32_t(X >> Sh);
        return Len == 32 ? R : (R & ((1u << Len) - 1u));
      };
      if (NSeg > 0)
      {
        { // gamma
          const uint64_t Wd = Pos >> 5;
          const int Sh = int(Pos & 31);
          const uint64_t X = (uint64_t(Bits[Wd]) | (uint64_t(Bits[Wd + 1]) << 32)) >> Sh;
          const int K = __ffs(uint32_t(X)) - 1;
          Pos += uint64_t(K + 1);
          T[0] = K ? ((1u << K) | Run(K)) : 1u;
        }
        for (int P = 0; P + 1 < NSeg; ++P)
        {
          const uint32_t Pa = T[P];
          uint32_t V = 1;
          if (Pa > 1)
          {
            const int K = 32 - __clz(Pa - 1);
            const uint32_t Short = uint32_t((uint64_t(1) << K) - Pa);
            const uint32_t X = K > 1 ? Run(K - 1) : 0u;
            V = X < Short ? X + 1 : (((X - Short) << 1) | Run(1)) + Short + 1;
          }
          const uint32_t L = ((V + Pa) & 1u) == 0 ? 1 + (Pa - V) / 2 : (Pa + V + 1) / 2;
          T[2 * P + 1] = L;
          T[2 * P + 2] = Pa - L + 1;
        }
      }
      *TopBits = Pos;
    }
    else
    {
      bit_src S{ In, 0 };
      BicGet(S, T, NSeg);
      *TopBits = S.Pos;
    }
  }
  __syncthreads();
  for (int I = threadIdx.x; I < NSeg; I += blockDim.x)
    SegLen[I] = T[NSeg - 1 + I] - 1;
}

/* the encoder's state resets in one launch: cursor, error flag, non-empty counts, frame counts */
__global__ void
KReset(uint64_t* Cursor, int* Err, uint32_t* NonEmpty, int NNe, uint32_t* NFu, int64_t NNFu)
{
  const int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (I == 0)
  {
    *Cursor = 0;
    *Err = 0;
  }
  if (I < NNe)
    NonEmpty[I] = 0;
  for (int64_t J = I; J < NNFu; J += int64_t(gridDim.x) * blockDim.x)
    NFu[J] = 0;
}

/* per block: min, max, sum (in the input type per thread; the sum only centres the data) */
template <typename T> __global__ void
KMinMax(const T* X, int64_t N, double* Out, int Every)
{ // Out[5 gridDim]: the first sample (as T), for one read of everything
  T Lo = X[0], Hi = X[0];
  T Sm = 0, Sq = 0;
  const T X0 = X[0]; // sums of (x - x0): no cancellation for offset data
  // a sample: one chunk of blockDim elements out of every Every chunks (the statistics only centre the data and choose
  // the transform precision); Out[.. + 4] counts the samples
  int64_t Cnt = 0;
  const int64_t Step = int64_t(Every) * blockDim.x; // elements between consecutive chunks
  for (int64_t C = blockIdx.x; C * Step < N; C += 4 * int64_t(gridDim.x))
  { // 4 chunks' loads in flight, accumulated in the order of the chunks (as one at a time)
    T Vv[4];
    bool Ok[4];
#pragma unroll
    for (int J = 0; J < 4; ++J)
    {
      const int64_t Cj = C + J * int64_t(gridDim.x), I = Cj * Step + threadIdx.x;
      Ok[J] = Cj * Step < N && I < N;
      Vv[J] = Ok[J] ? X[I] : T(0);
    }
#pragma unroll
    for (int J = 0; J < 4; ++J)
      if (Ok[J])
      {
        const T V = Vv[J];
        Lo = V < Lo ? V : Lo;
        Hi = V > Hi ? V : Hi;
        const T Dv = V - X0;
        Sm += Dv;
        Sq += Dv * Dv;
        ++Cnt;
      }
  }
  typedef cub::BlockReduce<double, 256> reduce_t;
  __shared__ typename reduce_t::TempStorage T1, T2, T3, T4;
  double L = reduce_t(T1).Reduce(double(Lo), cuda::minimum<>{});
  double H = reduce_t(T2).Reduce(double(Hi), cuda::maximum<>{});
  double U = reduce_t(T3).Sum(double(Sm));
  double Q = reduce_t(T4).Sum(double(Sq));
  __shared__ typename reduce_t::TempStorage T5;
  double Nc = reduce_t(T5).Sum(double(Cnt));
  if (threadIdx.x == 0)
  {
    Out[5 * blockIdx.x] = L;
    Out[5 * blockIdx.x + 1] = H;
    Out[5 * blockIdx.x + 2] = U;
    Out[5 * blockIdx.x + 3] = Q;
    Out[5 * blockIdx.x + 4] = Nc;
    if (blockIdx.x == 0)
      *(T*)(Out + 5 * gridDim.x) = X0;
  }
}


/* ------------------------------------------------------------------------------------------------
Host side
------------------------------------------------------------------------------------------------ */


/* Z streaming schedule (lazy evaluation of the 4 lifting steps, same rules as the validated reference): for
each received sample K (and a final group N), the steps to run and the samples to emit */
static void
BuildZSched(int N, bool Fwd, std::vector<int>* Start, std::vector<int>* Ops)
{
  const int Q[4] = { Fwd ? 1 : 0, Fwd ? 0 : 1, Fwd ? 1 : 0, Fwd ? 0 : 1 };
  int Nx[4] = { Q[0], Q[1], Q[2], Q[3] };
  int R = 0, O = 0;
  auto Avail = [&](int Upto) {
    int A = R;
    for (int K = 0; K < Upto; ++K)
      if (Nx[K] < N)
        A = std::min(A, Nx[K]);
    return A;
  };
  auto Advance = [&]() {
    bool Prog = true;
    while (Prog)
    {
      Prog = false;
      for (int K = 0; K < 4; ++K)
      {
        int P = Nx[K];
        if (P >= N)
          continue;
        int Need = (P + 1 >= N) ? N : P + 2;
        if (P == 0)
          Need = std::max(Need, std::min(N, 6));
        if (Avail(K) < Need)
          continue;
        if (K > 0 && P >= N - 7 && Nx[K - 1] < N)
          continue;
        Ops->push_back((K << 16) | P);
        Nx[K] = P + 2;
        Prog = true;
      }
    }
    int A = Avail(4);
    while (O < A)
      Ops->push_back((4 << 16) | O++);
  };
  Start->clear();
  Ops->clear();
  for (int K = 0; K < N; ++K)
  {
    Start->push_back(int(Ops->size()));
    R = K + 1;
    Advance();
  }
  Start->push_back(int(Ops->size()));
  Advance();
  Start->push_back(int(Ops->size()));
}

#include "idx2GpuV7.cuh"
#include "idx2GpuV12.cuh"

/* (v1.2) exact range and the sum of every 1021st value (the CPU encoder's centre sample): per block partials
[Lo, Hi, Sum, Ns] */
template <typename T>
__global__ void
KStats12(const T* In, int64_t N, double* Out)
{
  __shared__ double S[4][256];
  double Lo = 1e300, Hi = -1e300, Sum = 0, Ns = 0;
  for (int64_t I = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; I < N; I += int64_t(gridDim.x) * blockDim.x)
  {
    const double V = double(In[I]);
    Lo = V < Lo ? V : Lo;
    Hi = V > Hi ? V : Hi;
  }
  for (int64_t K = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; K * 1021 < N; K += int64_t(gridDim.x) * blockDim.x)
  {
    Sum += double(In[K * 1021]);
    Ns += 1;
  }
  S[0][threadIdx.x] = Lo;
  S[1][threadIdx.x] = Hi;
  S[2][threadIdx.x] = Sum;
  S[3][threadIdx.x] = Ns;
  __syncthreads();
  for (int H = blockDim.x / 2; H > 0; H /= 2)
  {
    if (threadIdx.x < H)
    {
      S[0][threadIdx.x] = min(S[0][threadIdx.x], S[0][threadIdx.x + H]);
      S[1][threadIdx.x] = max(S[1][threadIdx.x], S[1][threadIdx.x + H]);
      S[2][threadIdx.x] += S[2][threadIdx.x + H];
      S[3][threadIdx.x] += S[3][threadIdx.x + H];
    }
    __syncthreads();
  }
  if (threadIdx.x < 4)
    Out[blockIdx.x * 4 + threadIdx.x] = S[threadIdx.x][0];
}

struct codec_impl
{
  host_plan Plan;
  bool HavePlan = false;
  int PlanDims[3] = { 0, 0, 0 };
  int PlanSep = -2, PlanLevels = -1, PlanF64 = -1;
  /* device tables */
  subband_desc* DSub = nullptr;
  tree_desc* DTrees = nullptr;
  uint32_t* DLeafPos = nullptr;
  chunk_desc* DChunks = nullptr;
  double* DWeights = nullptr;
  float* DWeightsF = nullptr;
  float* DInvWeightsF = nullptr;
  df64* DWeightsD = nullptr;
  df64* DInvWeightsD = nullptr;
  int* DUnitChunk = nullptr;
  /* work */
  void* Levels[MaxLevels] = {};
  size_t LevelBytes[MaxLevels] = {};
  void* Rec[MaxLevels] = {};  // fused inverse: reconstruction of each level >= 1
  void* Tmp0 = nullptr;       // separable axes: level-0 working array
  int* DZ = nullptr;          // Z schedules: per (N, direction): [start (N + 2)][ops]
  std::map<std::pair<int, int>, std::pair<int64_t, int64_t>> ZOff;
  std::map<std::pair<int, int>, std::array<int, 3>> ZSteady; // steady range of the Z schedule (lift3_args::ZKa ..)
  uint8_t* DExps = nullptr;
  uint32_t* DSizes = nullptr;
  uint64_t* DUnitBase = nullptr;
  uint32_t* DScratch = nullptr;
  uint64_t ScratchBits = 0;
  uint64_t* DCursor = nullptr;
  int* DError = nullptr;
  uint32_t* DTot = nullptr;     // bits per unit
  uint64_t* DUnitOff = nullptr; // payload bit offset per unit
  uint32_t* DSegLen = nullptr;
  uint64_t* DSegOff = nullptr;
  uint32_t* DTopTree = nullptr;
  uint64_t* DTopBits = nullptr;
  uint8_t* DRaw = nullptr; // the payload (encoder: the carried words; decoder: the carried bytes, then the stored ones)
  double* DMinMax = nullptr;
  void* DCubTmp = nullptr;
  size_t CubTmpBytes = 0;
  uint8_t* DOut = nullptr;
  size_t OutCap = 0;
  stream_header Hdr;
  double Std = 0; // standard deviation of the input (last Compress)
  std::string Err;
  char StatsBuf[512] = {};

  ~codec_impl()
  {
    Free();
    FreeV7();
    if (HPin)
      cudaFreeHost(HPin);
    if (HPinM)
      cudaFreeHost(HPinM);
    if (EvM)
      cudaEventDestroy(EvM);
    cudaFree(DList);
    cudaFree(DListCnt);
    cudaFree(DBandCnt);
    cudaFree(DSample);
    cudaFree(DWin);
    cudaFree(DWinList);
    for (int L = 0; L < MaxLevels; ++L)
      cudaFree(DDenseL[L]);
    cudaFree(DUMax);
    cudaFree(DWMax);
    cudaFree(DNonEmpty);
    if (EvMove)
      cudaEventDestroy(EvMove);
    if (SMove)
      cudaStreamDestroy(SMove);
    if (SEnc)
    {
      for (int L = 0; L < MaxLevels; ++L)
        cudaEventDestroy(EvLev[L]);
      cudaEventDestroy(EvJoin);
      cudaStreamDestroy(SEnc);
    }
    if (SBand)
    {
      for (cudaEvent_t E : EvBand)
        cudaEventDestroy(E);
      cudaStreamDestroy(SBand);
    }
  }
  /* encoder: second stream for the per-level coder (overlaps the next level's lifting) */
  cudaStream_t SEnc = nullptr;
  cudaEvent_t EvLev[MaxLevels] = {}, EvJoin = nullptr;
  /* encoder bands: the z transform of band b + 1 (stream SBand) overlaps the XY lifting of band b (two buffers) */
  cudaStream_t SBand = nullptr;
  cudaEvent_t EvBand[5] = {};
  bool BandInit()
  {
    if (SBand)
      return true;
    if (cudaStreamCreateWithFlags(&SBand, cudaStreamNonBlocking) != cudaSuccess)
    {
      SBand = nullptr;
      return false;
    }
    for (cudaEvent_t& E : EvBand)
      cudaEventCreateWithFlags(&E, cudaEventDisableTiming);
    return true;
  }
  bool OvlInit()
  {
    if (SEnc)
      return true;
    if (cudaStreamCreateWithFlags(&SEnc, cudaStreamNonBlocking) != cudaSuccess)
    {
      SEnc = nullptr;
      return false;
    }
    for (int L = 0; L < MaxLevels; ++L)
      cudaEventCreateWithFlags(&EvLev[L], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&EvJoin, cudaEventDisableTiming);
    return true;
  }
  /* the high-precision transform in double-float on GPUs with slow FP64 */
  int Df64 = -1;
  bool UseDf64()
  {
    if (Df64 < 0)
    {
      int Dev = 0, R = 1;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&R, cudaDevAttrSingleToDoublePrecisionPerfRatio, Dev);
      Df64 = R > 4 ? 1 : 0;
    }
    return Df64 == 1;
  }
  /* pinned staging for small device-to-host reads (pageable copies serialize at ~7 us each) */
  uint8_t* HPin = nullptr;
  size_t PinCap = 0;
  uint8_t* Pin(size_t Bytes)
  {
    if (Bytes > PinCap)
    {
      if (HPin)
        cudaFreeHost(HPin);
      PinCap = std::max<size_t>(Bytes, 1 << 20);
      if (cudaMallocHost(&HPin, PinCap) != cudaSuccess)
      {
        HPin = nullptr;
        PinCap = 0;
      }
    }
    return HPin;
  }

  void FreeTables()
  {
    cudaFree(DSub); cudaFree(DTrees); cudaFree(DLeafPos); cudaFree(DChunks); cudaFree(DWeights); cudaFree(DWeightsF); cudaFree(DInvWeightsF); cudaFree(DWeightsD); cudaFree(DInvWeightsD); cudaFree(DUnitChunk);
    DSub = nullptr; DTrees = nullptr; DLeafPos = nullptr; DChunks = nullptr; DWeights = nullptr; DWeightsF = nullptr; DInvWeightsF = nullptr; DWeightsD = nullptr; DInvWeightsD = nullptr; DUnitChunk = nullptr;
  }
  void Free()
  {
    FreeTables();
    for (int L = 0; L < MaxLevels; ++L)
    {
      cudaFree(Levels[L]);
      Levels[L] = nullptr;
      cudaFree(Rec[L]);
      Rec[L] = nullptr;
      LevelBytes[L] = 0;
    }
    cudaFree(DExps); cudaFree(DSizes); cudaFree(DUnitBase); cudaFree(DScratch); cudaFree(DCursor); cudaFree(DError);
    cudaFree(DTot); cudaFree(DUnitOff); cudaFree(DSegLen); cudaFree(DSegOff); cudaFree(DTopTree); cudaFree(DTopBits); cudaFree(DMinMax);
    cudaFree(DCubTmp); cudaFree(DOut); cudaFree(Tmp0); Tmp0 = nullptr; cudaFree(DZ); DZ = nullptr; ZOff.clear();
    cudaFree(DRaw);
    DRaw = nullptr;
    DExps = nullptr; DSizes = nullptr; DUnitBase = nullptr; DScratch = nullptr; DCursor = nullptr; DError = nullptr;
    DTot = nullptr; DUnitOff = nullptr; DSegLen = nullptr; DSegOff = nullptr; DTopTree = nullptr; DTopBits = nullptr; DMinMax = nullptr;
    DCubTmp = nullptr; DOut = nullptr; OutCap = 0; CubTmpBytes = 0;
    FreeV7Plan();
    FreeUnits();
  }

  template <typename T> bool Upload(T** D, const std::vector<T>& H)
  {
    CK(cudaMalloc(D, std::max<size_t>(1, H.size()) * sizeof(T)));
    if (!H.empty())
      CK(cudaMemcpy(*D, H.data(), H.size() * sizeof(T), cudaMemcpyHostToDevice));
    return true;
  }

  int PlanSepBrick = 0; // the brick size along separable axes (the stream records it)
  bool SetupPlan(const int Dims[3], bool F64, int Sep, int NLevels, int SepBrick = 0)
  {
    if (SepBrick <= 0)
      SepBrick = DefaultSepBrick();
    if (HavePlan && PlanDims[0] == Dims[0] && PlanDims[1] == Dims[1] && PlanDims[2] == Dims[2] && PlanSep == Sep &&
        PlanLevels == NLevels && PlanF64 == int(F64) && PlanSepBrick == SepBrick)
      return true;
    Free();
    HavePlan = false;
    PlanSepBrick = SepBrick;
    if (!BuildPlan(Dims, F64, Sep, NLevels, &Plan, SepBrick))
    {
      Err = "BuildPlan failed";
      return false;
    }
    const plan_desc& D = Plan.Desc;
    if (D.Wavelet != 1)
    {
      Err = "only CDF 9/7 is implemented";
      return false;
    }
    if (!SetupUnits())
      return false;
    std::vector<int> UnitChunk(D.NUnits);
    for (int C = 0; C < D.NChunks; ++C)
      for (int U = 0; U < Plan.Chunks[C].NUnits; ++U)
        UnitChunk[Plan.Chunks[C].UnitBase + U] = C;
    if (!Upload(&DSub, Plan.Subbands) || !Upload(&DTrees, Plan.Trees) || !Upload(&DLeafPos, Plan.LeafPos) ||
        !Upload(&DChunks, Plan.Chunks) || !Upload(&DWeights, Plan.Weights) ||
        !Upload(&DWeightsF, std::vector<float>(Plan.Weights.begin(), Plan.Weights.end())) ||
        !Upload(&DInvWeightsF, [&] { std::vector<float> V(Plan.Weights.size()); for (size_t I = 0; I < V.size(); ++I)
                                       V[I] = Plan.Weights[I] != 0 ? float(1.0 / Plan.Weights[I]) : 0.f; return V; }()) || !Upload(&DUnitChunk, UnitChunk) ||
        !Upload(&DWeightsD, std::vector<df64>(Plan.Weights.begin(), Plan.Weights.end())) ||
        !Upload(&DInvWeightsD, [&] { std::vector<df64> V(Plan.Weights.size()); for (size_t I = 0; I < V.size(); ++I)
                                       V[I] = df64(Plan.Weights[I] != 0 ? 1.0 / Plan.Weights[I] : 0.0); return V; }()))
      return false;
    for (int L = 0; L < D.NLevels; ++L)
    {
      const int* LD = D.Levels[L].D;
      LevelBytes[L] = size_t(LD[0]) * LD[1] * LD[2] * sizeof(double);
      CK(cudaMalloc(&Levels[L], LevelBytes[L]));
      if (L > 0)
        CK(cudaMalloc(&Rec[L], LevelBytes[L]));
    }
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    CK(cudaMalloc(&DExps, D.NUnits));
    CK(cudaMalloc(&DSizes, size_t(D.NUnits) * MaxNP * 4));
    CK(cudaMalloc(&DUnitBase, size_t(D.NUnits) * 8));
    ScratchBits = uint64_t(std::max<int64_t>(NVals * 56, int64_t(1) << 24)); // per-unit upper bounds (padded units)
    CK(cudaMalloc(&DScratch, ScratchBits / 8 + 64));
    CK(cudaMalloc(&DCursor, 8));
    CK(cudaMalloc(&DError, 4));
    if (D.SepAxes)
      CK(cudaMalloc(&Tmp0, LevelBytes[0]));
    { // Z schedules of the fused levels
      std::vector<int> All, St, Op;
      for (int L = 0; L < D.NLevels; ++L)
        for (int F = 0; F < 2; ++F)
        {
          int N = D.Levels[L].D[2];
          if (N < 2 || ZOff.count({ N, F }))
            continue;
          BuildZSched(N, F == 1, &St, &Op);
          { /* the longest run of groups K < N matching the steady pattern (active parity) or empty (other parity) */
            int Best[3] = { 0, -1, 0 };
            for (int Par = 0; Par < 2; ++Par)
            {
              int Ka = -1;
              for (int K = 0; K <= N; ++K)
              {
                bool Ok = K < N;
                if (Ok)
                {
                  const int B = St[K], E = St[K + 1];
                  if ((K & 1) != Par)
                    Ok = B == E;
                  else
                  {
                    const int Want[6] = { (0 << 16) | (K - 1), (1 << 16) | (K - 2), (2 << 16) | (K - 3),
                                          (3 << 16) | (K - 4), (4 << 16) | (K - 4), (4 << 16) | (K - 3) };
                    Ok = E - B == 6 && K >= 6 && K + 2 < N;
                    for (int J = 0; Ok && J < 6; ++J)
                      Ok = Op[B + J] == Want[J];
                  }
                }
                if (Ok && Ka < 0)
                  Ka = K;
                if (!Ok && Ka >= 0)
                {
                  if (K - 1 - Ka > Best[1] - Best[0])
                  {
                    Best[0] = Ka;
                    Best[1] = K - 1;
                    Best[2] = Par;
                  }
                  Ka = -1;
                }
              }
            }
            ZSteady[{ N, F }] = { Best[0], Best[1], Best[2] };
          }
          int64_t S0 = int64_t(All.size());
          All.insert(All.end(), St.begin(), St.end());
          int64_t O0 = int64_t(All.size());
          All.insert(All.end(), Op.begin(), Op.end());
          ZOff[{ N, F }] = { S0, O0 };
        }
      if (!All.empty() && !Upload(&DZ, All))
        return false;
    }
    const int NSeg = (D.NUnits + SegUnits - 1) / SegUnits;
    CK(cudaMalloc(&DTot, size_t(D.NUnits) * 4));
    CK(cudaMalloc(&DUnitOff, size_t(D.NUnits) * 8));
    CK(cudaMalloc(&DSegLen, size_t(NSeg) * 4));
    CK(cudaMalloc(&DSegOff, size_t(NSeg) * 8));
    CK(cudaMalloc(&DTopTree, size_t(2 * NSeg) * 4));
    CK(cudaMalloc(&DTopBits, 8));
    CK(cudaMalloc(&DMinMax, 5 * 1024 * 8 + 8)); // (then the first sample)
    size_t T1 = 0, T2 = 0;
    cub::DeviceScan::ExclusiveScan(nullptr, T1, (uint32_t*)nullptr, (uint64_t*)nullptr, cuda::std::plus<>{}, uint64_t(0), int(D.NUnits));
    cub::DeviceScan::ExclusiveScan(nullptr, T2, (uint32_t*)nullptr, (uint64_t*)nullptr, cuda::std::plus<>{}, uint64_t(0), NSeg);
    CubTmpBytes = std::max(T1, T2);
    CK(cudaMalloc(&DCubTmp, CubTmpBytes));
    OutCap = ScratchBits / 8 + size_t(D.NUnits) * 16 + 4096;
    CK(cudaMalloc(&DOut, OutCap));
    CK(cudaMalloc(&DRaw, ScratchBits / 8 + 128)); // the payload: the carried bytes, then (decoder) the stored ones
    for (int A = 0; A < 3; ++A)
      PlanDims[A] = Dims[A];
    PlanSep = Sep;
    PlanLevels = NLevels;
    PlanF64 = int(F64);
    HavePlan = true;
    if (getenv("IDX2GPU_PLANDUMP"))
    { // debug: the chunks and their trees
      const plan_desc& D = Plan.Desc;
      fprintf(stderr, "plan: dims %d %d %d brick %d %d %d levels %d axes %d sep %d units %d\n", D.Dims[0], D.Dims[1],
              D.Dims[2], D.BrickD[0], D.BrickD[1], D.BrickD[2], D.NLevels, D.Axes, D.SepAxes, D.NUnits);
      for (int L = 0; L < D.NLevels; ++L)
        fprintf(stderr, "  level %d: %d %d %d bricks %d %d %d\n", L, D.Levels[L].D[0], D.Levels[L].D[1], D.Levels[L].D[2],
                D.Levels[L].NB[0], D.Levels[L].NB[1], D.Levels[L].NB[2]);
      for (int C = 0; C < D.NChunks; ++C)
      {
        const chunk_desc& Cd = Plan.Chunks[C];
        const subband_desc& Sb = Plan.Subbands[Cd.Sub];
        const tree_desc& T = Plan.Trees[Sb.Tree];
        fprintf(stderr, "  chunk %d: level %d units %d from %d %d %d strd %d %d %d dims %d %d %d tree %d x %d x %d leaves %d "
                "height %d children", C, Cd.Level, Cd.NUnits, Sb.From[0], Sb.From[1], Sb.From[2], Sb.Strd[0], Sb.Strd[1],
                Sb.Strd[2], Sb.Dims[0], Sb.Dims[1], Sb.Dims[2], T.D[0], T.D[1], T.D[2], T.NLeaves, T.Height);
        for (int Dp = 0; Dp < T.Height; ++Dp)
          fprintf(stderr, " %d", T.NChildren[Dp]);
        fprintf(stderr, "\n");
      }
    }
    return true;
  }

  /* lifting of one level array (or the separable axes of level 0) */
  template <typename Real> bool LiftLines(Real* Base, int N, int64_t Sa, int Ni, int64_t Si, int Nj, int64_t Sj,
                                          bool Forward, int Mode, bool XMajor, cudaStream_t S)
  {
    if (N < 2 || Ni <= 0 || Nj <= 0)
      return true;
    const int64_t NLines = int64_t(Ni) * Nj;
    constexpr int NLy = 8, NLx = 2048; // (lines per block: y-major; x-major: NLx / N)
    int NL = XMajor ? std::max(1, std::min(32, NLx / N)) : NLy;
    const size_t MaxSmem = 96 * 1024;
    while (NL > 1 && size_t(N) * (NL + 1) * sizeof(Real) > MaxSmem)
      NL /= 2;
    size_t Smem = size_t(N) * (NL + 1) * sizeof(Real);
    if (Smem > MaxSmem)
    {
      Err = "line too long for the shared-memory lifting";
      return false;
    }
    CK(cudaFuncSetAttribute(KLift<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(MaxSmem)));
    int64_t NB = (NLines + NL - 1) / NL;
    KLift<Real><<<unsigned(NB), 256, Smem, S>>>(Base, N, Sa, Ni, Si, Sj, NLines, NL, Forward ? 1 : 0, Mode, XMajor ? 1 : 0);
    CK(cudaGetLastError());
    return true;
  }

  template <typename Real> bool LiftLevel(Real* A, const int* D, int Passes, int Axes, bool Forward, cudaStream_t S)
  {
    auto Pass = [&](int K) -> bool {
      int St = 1 << K;
      int n0 = (D[0] + St - 1) / St, n1 = (D[1] + St - 1) / St, n2 = (D[2] + St - 1) / St;
      int64_t sx = St, sy = int64_t(D[0]) * St, sz = int64_t(D[0]) * D[1] * St;
      bool DoX = D[0] > 1 && (Axes & 1), DoY = D[1] > 1 && (Axes & 2), DoZ = D[2] > 1 && (Axes & 4);
      if (Forward)
      {
        if (DoX && !LiftLines(A, n0, sx, n1, sy, n2, sz, true, 0, St == 1, S)) return false;
        if (DoY && !LiftLines(A, n1, sy, n0, sx, n2, sz, true, 0, false, S)) return false;
        if (DoZ && !LiftLines(A, n2, sz, n0, sx, n1, sy, true, 0, false, S)) return false;
      }
      else
      {
        if (DoZ && !LiftLines(A, n2, sz, n0, sx, n1, sy, false, 0, false, S)) return false;
        if (DoY && !LiftLines(A, n1, sy, n0, sx, n2, sz, false, 0, false, S)) return false;
        if (DoX && !LiftLines(A, n0, sx, n1, sy, n2, sz, false, 0, St == 1, S)) return false;
      }
      return true;
    };
    if (Forward)
    {
      for (int K = 0; K < Passes; ++K)
        if (!Pass(K)) return false;
    }
    else
    {
      for (int K = Passes - 1; K >= 0; --K)
        if (!Pass(K)) return false;
    }
    return true;
  }

  template <typename Real> bool SeparableLift(Real* A, const int* D, int Axis, int NPasses, bool Forward, cudaStream_t S)
  {
    int Ext[32];
    int E = D[Axis];
    for (int K = 0; K < NPasses; ++K)
    {
      Ext[K] = E;
      E = (E + 1) / 2;
    }
    int64_t St[3] = { 1, int64_t(D[0]), int64_t(D[0]) * D[1] };
    int O1 = Axis == 0 ? 1 : 0, O2 = Axis == 2 ? 1 : 2;
    auto One = [&](int K) -> bool {
      int N = Ext[K];
      return LiftLines(A, N, St[Axis], D[O1], St[O1], D[O2], St[O2], Forward, Forward ? 1 : 2, Axis == 0, S);
    };
    if (Forward)
    {
      for (int K = 0; K < NPasses; ++K)
      {
        if (Ext[K] < 2) break;
        if (!One(K)) return false;
      }
    }
    else
    {
      for (int K = NPasses - 1; K >= 0; --K)
      {
        if (Ext[K] < 2) continue;
        if (!One(K)) return false;
      }
    }
    return true;
  }

  coder_tables Tables() const
  {
    coder_tables T;
    T.InvLeaf = DInvLeaf;
    T.Subbands = DSub;
    T.Trees = DTrees;
    T.LeafPos = DLeafPos;
    T.Chunks = DChunks;
    T.Weights = DWeights;
    T.WeightsF = DWeightsF;
    T.InvWeightsF = DInvWeightsF;
    T.WeightsD = DWeightsD;
    T.InvWeightsD = DInvWeightsD;
    return T;
  }

  level_args LevelArgs(int L) const
  {
    const plan_desc& D = Plan.Desc;
    level_args La;
    const level_desc& Lv = D.Levels[L];
    La.LD = make_int3(Lv.D[0], Lv.D[1], Lv.D[2]);
    La.NB = make_int3(Lv.NB[0], Lv.NB[1], Lv.NB[2]);
    La.BD = make_int3(D.BrickD[0], D.BrickD[1], D.BrickD[2]);
    La.ChunkBegin = -1;
    La.NSub = 0;
    for (int C = 0; C < D.NChunks; ++C)
      if (Plan.Chunks[C].Level == L)
      {
        if (La.ChunkBegin < 0)
          La.ChunkBegin = C;
        ++La.NSub;
      }
    return La;
  }

  /* block size and shared memory of the coder kernels on level L */
  void CoderLaunch(int L, int* BS, size_t* Smem) const
  {
    int MaxLeaves = 1, MaxInternal = 1;
    for (int C = 0; C < Plan.Desc.NChunks; ++C)
      if (Plan.Chunks[C].Level == L)
      {
        const tree_desc& T = Plan.Trees[Plan.Subbands[Plan.Chunks[C].Sub].Tree];
        MaxLeaves = std::max(MaxLeaves, T.NLeaves);
        MaxInternal = std::max(MaxInternal, T.NodeBase[T.Height]);
      }
    int B = std::max(32, (MaxLeaves + LPT - 1) / LPT);
    B = (B + 31) / 32 * 32;
    B = std::min(1024, B);
    *BS = B;
    *Smem = CoderSmemBytes(B, MaxInternal);
  }

  /* fused forward lifting of one level: In (strided, type Ti) -> Out (dense, level dims) */
  template <typename Ti, typename Real> bool Lift3F(const Ti* In, int64_t Isx, int64_t Isy, int64_t Isz, Real* Out,
                                                    const int* LD, int Axes, cudaStream_t S, double Off = 0)
  {
    constexpr int TX = 32, TY = 16, NB = sizeof(Real) == 4 ? 4 : 2;
    lift3_args A{ LD[0], LD[1], LD[2], Axes, Isx, Isy, Isz, 0, 0, 0, nullptr, nullptr, Off };
    A.OffF = float(Off);
    if (UMaxArm)
    { // per-unit maxima of this level (EncodeLevel codes the candidate units only)
      A.UMax = DUMax;
      A.Dn = UMaxDn;
    }
    if (LD[2] >= 2)
    {
      auto Z = ZOff.at({ LD[2], 1 });
      A.ZStart = DZ + Z.first;
      A.ZOps = DZ + Z.second;
      {
        const std::array<int, 3>& Zs = ZSteady.at({ LD[2], 1 });
        A.ZKa = Zs[0];
        A.ZKb = Zs[1];
        A.ZPar = Zs[2];
      }
    }
    if (!(A.Axes & 4) || LD[2] < 2)
    { // XY levels: large tiles, no Z ring
      constexpr int TX2 = 32, TY2 = 32, NB2 = sizeof(Real) == 4 ? 4 : 2;
      const size_t Sm2 = sizeof(Real) * size_t(NB2) * (TY2 + 8) * (TX2 + 9);
      CK(cudaFuncSetAttribute(KLift2D<Ti, Real, Real, TX2, TY2, NB2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm2)));
      dim3 G2((LD[0] + TX2 - 1) / TX2, (LD[1] + TY2 - 1) / TY2, (LD[2] + NB2 - 1) / NB2);
      if (DenseArm)
      { // unit-major detail coefficients and a compact low pass (the next level's input)
        A.Dn = DenseDn;
        A.DnW = DenseW;
        A.LowW = DenseLow;
        A.LwX = (A.Axes & 1) ? (LD[0] + 1) / 2 : LD[0];
        A.LwY = (A.Axes & 2) ? (LD[1] + 1) / 2 : LD[1];
      }
      if (FBandRows)
      { // the tile rows of output rows [FBandY0, FBandY0 + FBandRows) (In: the band's input, global rows)
        A.TileY0 = FBandY0 / TY2;
        G2.y = (std::min(FBandRows, LD[1] - FBandY0) + TY2 - 1) / TY2;
      }
      if constexpr (std::is_same<Ti, float>::value && std::is_same<Real, float>::value)
      {
        constexpr int TYW = 32;
        const int B0 = FBandRows ? FBandY0 : 0, B1 = FBandRows ? std::min(LD[1], FBandY0 + FBandRows) : LD[1];
        const int Ya = FBandRows ? std::max(0, std::min(B0 - 4, LD[1] - 12)) : 0, Yb = std::min(LD[1], B1 + 4);
        const bool Ok = (A.Axes & 3) == 3 && A.Isx == 1 && A.Isy % 4 == 0 && A.Isz % 4 == 0 && LD[0] % 4 == 0 &&
                        LD[0] >= 256 && Yb - Ya >= TYW + 8 && (uintptr_t(In) & 15) == 0 && LD[1] >= 2 * TYW;
        if (Ok)
        { // warp rows + thread columns in registers (no shared-memory lifting, no divisions)
          dim3 GW((LD[0] + 119) / 120, (B1 - B0 + TYW - 1) / TYW, LD[2]);
          KLift2DW<TYW><<<GW, 128, 0, S>>>((const float*)In, (float*)Out, A, B0, B1);
          CK(cudaGetLastError());
          return true;
        }
      }
      KLift2D<Ti, Real, Real, TX2, TY2, NB2, true><<<G2, 512, Sm2, S>>>(In, nullptr, Out, A);
      CK(cudaGetLastError());
      return true;
    }
    constexpr bool V4T = std::is_same<Ti, float>::value && std::is_same<Real, float>::value;
    // the window rows as float4: x contiguous, every row start (Gx0: X0 - 4, 0 or Nx - 12) 16-byte aligned
    const bool V4 = V4T && Isx == 1 && LD[0] % 4 == 0 && Isy % 4 == 0 && Isz % 4 == 0 && (uintptr_t(In) & 15) == 0;
    const size_t Sm = Lift3SmemF<Real, TX, TY, NB>();
    dim3 Gd((LD[0] + TX - 1) / TX, (LD[1] + TY - 1) / TY);
    { /* z chunks (a block per tile and chunk): whole-line blocks ran 1.8 waves on Nyx (SMs idle ~26% of the time) */
      // 96 slices (Nyx: 2.15 -> 1.68 ms; 64: 1.72, 128: 1.76; Miranda 1.18 -> 0.78 ms), else 64, 32; chunks of whole
      // brick rows (the per-unit maxima are flushed per brick row)
      for (int ZC : { 96, 64, 32 })
        if (ZC % std::max(1, Plan.Desc.BrickD[2]) == 0 && (A.Axes & 4) && LD[2] >= 2 * ZC && A.ZKa + 8 <= ZC &&
            A.ZKb >= LD[2] - ZC)
        {
          A.ZChunk = ZC;
          Gd.z = unsigned((LD[2] + ZC - 1) / ZC);
          break;
        }
    }
    if (DenseArm && (A.Axes & 4) && LD[2] >= 2)
    { // unit-major detail coefficients and a compact low pass (z pairs)
      A.Dn = DenseDn;
      A.DnW = DenseW;
      A.LowW = DenseLow;
      A.LwX = (A.Axes & 1) ? (LD[0] + 1) / 2 : LD[0];
      A.LwY = (A.Axes & 2) ? (LD[1] + 1) / 2 : LD[1];
    }
    auto Go = [&](auto Um, auto Dn) -> bool { // (the per-unit maxima cost ~5% of the kernel: a separate instance)
      constexpr bool U = decltype(Um)::value, D = decltype(Dn)::value;
      if constexpr (V4T)
        if (V4)
        {
          CK(cudaFuncSetAttribute(KLift3F<Ti, Real, TX, TY, NB, U, D, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
          KLift3F<Ti, Real, TX, TY, NB, U, D, true><<<Gd, TX * TY, Sm, S>>>(In, Out, A);
          return true;
        }
      CK(cudaFuncSetAttribute(KLift3F<Ti, Real, TX, TY, NB, U, D>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
      KLift3F<Ti, Real, TX, TY, NB, U, D><<<Gd, TX * TY, Sm, S>>>(In, Out, A);
      return true;
    };
    const bool Dense = DenseArm && (A.Axes & 4) && LD[2] >= 2;
    const bool Ok = Dense && A.UMax ? Go(std::true_type{}, std::true_type{})
                    : Dense         ? Go(std::false_type{}, std::true_type{})
                    : A.UMax        ? Go(std::true_type{}, std::false_type{})
                                    : Go(std::false_type{}, std::false_type{});
    if (!Ok)
      return false;
    CK(cudaGetLastError());
    return true;
  }
  int BandY0 = 0, BandRows = 0; // XY inverse of a band of rows (multiple of 32) into a band buffer (0: whole level)
  int FBandY0 = 0, FBandRows = 0; // XY forward of a band of output rows (multiple of 32) from a band buffer
  /* encoder, XY levels: KLift2D writes the detail coefficients unit-major (DDenseL[L], as the decoder's KRecon) and the
  low pass compact (Levels[L]): KEncode5 reads units contiguously, the next level reads a compact low pass */
  bool DenseArm = false;
  dense_desc DenseDn = {};
  void* DenseW = nullptr;
  void* DenseLow = nullptr;
  bool LvEncDense[MaxLevels] = {};
  int EncDenseFirst[MaxLevels] = {};
  template <typename Real> bool EncDenseLevel(int L)
  {
    const plan_desc& D = Plan.Desc;
    int First = 0;
    if (((D.Axes & 4) && D.Levels[L].D[2] < 2) || !DenseLevel(L, &DenseDn, &First, true))
      return false;
    const level_args La = LevelArgs(L);
    const size_t Need = size_t(DenseDn.NL) * size_t(La.NB.x * La.NB.y * La.NB.z) * La.NSub * sizeof(Real);
    if (Need > DenseBytesL[L])
    {
      cudaFree(DDenseL[L]);
      DenseBytesL[L] = Need;
      CK(cudaMalloc(&DDenseL[L], Need));
    }
    DenseW = DDenseL[L];
    DenseLow = Levels[L];
    EncDenseFirst[L] = First;
    DenseArm = true;
    return true;
  }

  /* encoder, separable z on an XY level 0 (mirror of the decoder's bands): per band of rows, the z forward of the band
  (with the XY lifting's halo rows) into an L2-sized buffer, then the XY forward of the band's tile rows from it; the
  buffer is reused, so the z-transformed volume does not go through DRAM. Same arithmetic as the whole-volume path. */
  template <typename Ti, typename Real> bool EncodeBands(const Ti* In, Real* Out, cudaStream_t S, double C0, int Rows)
  {
    const plan_desc& D = Plan.Desc;
    const int* LD = D.Levels[0].D;
    const int Nx = LD[0], Ny = LD[1], Nz = LD[2];
    const int BufRows = Rows + 16;
    Real* T0 = (Real*)Tmp0;
    const int N = Nz;
    const size_t MaxSmem = 96 * 1024;
    int NL = 32;
    while (NL > 8 && size_t(N) * (NL + 1) * sizeof(Real) > 24 * 1024)
      NL /= 2;
    while (NL > 1 && size_t(N) * (NL + 1) * sizeof(Real) > MaxSmem)
      NL /= 2;
    const size_t Smem = size_t(N) * (NL + 1) * sizeof(Real);
    if (Smem > MaxSmem)
    {
      Err = "separable axis too long for the shared-memory transform";
      return false;
    }
    CK(cudaFuncSetAttribute(KSepAll<Ti, Real, Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(MaxSmem)));
    const bool Persist = true; // the band buffer in L2 (persisting window)
    const bool Two = BandInit(); // (per codec: a second codec's band stream and events are its own)
    const size_t BufE = size_t(BufRows) * Nx * Nz; // elements of one band buffer
    const size_t Bb = (Two ? 2 : 1) * BufE * sizeof(Real);
    if (Persist)
    { // keep the band buffer in L2 (persisting window)
      int Dev = 0, MaxP = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&MaxP, cudaDevAttrMaxPersistingL2CacheSize, Dev);
      cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min<size_t>(Bb, size_t(MaxP)));
      cudaStreamAttrValue Av = {};
      Av.accessPolicyWindow.base_ptr = T0;
      Av.accessPolicyWindow.num_bytes = Bb;
      Av.accessPolicyWindow.hitRatio = std::min(1.0f, float(double(MaxP) / double(std::max<size_t>(Bb, 1))));
      Av.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
      Av.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
      cudaStreamSetAttribute(S, cudaStreamAttributeAccessPolicyWindow, &Av);
      if (Two)
        cudaStreamSetAttribute(SBand, cudaStreamAttributeAccessPolicyWindow, &Av);
    }
    const int Hy = (D.Axes & 2) && Ny >= 2 ? 4 : 0;
    bool Ok = true;
    cudaStream_t SZ = Two ? SBand : S; // the z transforms
    const bool BE = BandEnc && Two && BandEncOk<Real>(0, Rows); // level 0 coded per band on SEnc
    const int NBands = (Ny + Rows - 1) / Rows;
    if (Two)
    { // SBand (and SEnc) start after everything enqueued on S so far
      CK(cudaEventRecord(EvBand[4], S));
      CK(cudaStreamWaitEvent(SBand, EvBand[4], 0));
      if (BE)
        CK(cudaStreamWaitEvent(SEnc, EvBand[4], 0));
    }
    int Band = 0;
    for (int Y0 = 0; Y0 < Ny && Ok; Y0 += Rows, ++Band)
    {
      const int Bf = Two ? (Band & 1) : 0;
      Real* T0 = (Real*)Tmp0 + Bf * BufE;
      if (Two && Band >= 2) // the buffer's previous band is lifted
        CK(cudaStreamWaitEvent(SBand, EvBand[2 + Bf], 0));
      const int Nr = std::min(Rows, Ny - Y0);
      const int Ya = Hy ? std::max(0, std::min(Y0 - Hy, Ny - 12)) : Y0; // the rows the band's tiles read (halo, far-end rule)
      const int Yb = Hy ? std::min(Ny, Y0 + Nr + Hy) : Y0 + Nr;
      if (Yb - Ya > BufRows)
      {
        Err = "band buffer too small";
        return false;
      }
      const int64_t NLines = int64_t(Nx) * (Yb - Ya);
      KSepAll<Ti, Real, Real><<<unsigned((NLines + NL - 1) / NL), 256, Smem, SZ>>>(
          In + int64_t(Ya) * Nx, T0, N, int64_t(Nx) * Ny, Nx, 1, Nx, NLines, NL, D.SepPasses, 1, 0, C0, 0.0,
          int64_t(Nx) * BufRows, 1, Nx, 0);
      CK(cudaGetLastError());
      if (Two)
      {
        CK(cudaEventRecord(EvBand[Bf], SBand));
        CK(cudaStreamWaitEvent(S, EvBand[Bf], 0));
      }
      FBandY0 = Y0;
      FBandRows = Rows;
      Ok = Lift3F<Real, Real>(T0 - int64_t(Ya) * Nx, 1, Nx, int64_t(Nx) * BufRows, Out, LD, D.Axes, S);
      FBandRows = 0;
      if (Two)
        CK(cudaEventRecord(EvBand[2 + Bf], S));
      if (BE && Ok)
      { // the band's units: complete (coefficients, maxima)
        CK(cudaStreamWaitEvent(SEnc, EvBand[2 + Bf], 0));
        Ok = EncodeBandUnits<Real>(0, Y0, Nr, Band, NBands, SEnc);
      }
    }
    if (BE)
      LvEncDone[0] = Ok;
    if (Persist)
    {
      cudaStreamAttrValue Av = {};
      Av.accessPolicyWindow.num_bytes = 0;
      cudaStreamSetAttribute(S, cudaStreamAttributeAccessPolicyWindow, &Av);
      if (Two)
        cudaStreamSetAttribute(SBand, cudaStreamAttributeAccessPolicyWindow, &Av);
      cudaCtxResetPersistingL2Cache();
    }
    return Ok;
  }
  /* rows per band of EncodeBands (0: no bands) */
  int EncBandRows() const
  {
    constexpr double BandMB = 40.0; // (the band buffer)
    const plan_desc& D = Plan.Desc;
    if (!(D.SepAxes == 4 && !(D.Axes & 4) && D.NLevels > 1))
      return 0;
    const int* LD = D.Levels[0].D;
    static int L2 = 0;
    if (!L2)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&L2, cudaDevAttrL2CacheSize, Dev);
    }
    constexpr double MinL2 = 3.0; // (bands only for levels above 3 x L2)
    if (double(LD[0]) * LD[1] * LD[2] * 4 < MinL2 * L2)
      return 0; // the z-transformed volume mostly stays in L2 anyway (Hurricane): the halo rows would cost more
    const double RowBytes = double(LD[0]) * LD[2] * 8; // (the larger Real: the buffer must fit Tmp0 either way)
    int Rows = std::max(32, int(BandMB * 1048576.0 / RowBytes) / 32 * 32);
    if (Rows + 16 >= LD[1])
      return 0; // one band: the whole-volume path
    return Rows;
  }
  /* fused inverse lifting of one level: Coef (detail) + Low (low pass, dims LL) -> Out (type To) */
  template <typename To, typename Real> bool Lift3I(const Real* Coef, const Real* Low, const int* LL, To* Out, const int* LD,
                                                    int Axes, cudaStream_t S, double Off = 0)
  {
    const bool UseDn = CurDense;
    CurDense = false;
    if (UseDn)
      Coef = (const Real*)DDense;
    if (!(Axes & 4) || LD[2] < 2)
    { // XY levels: large tiles, no Z ring
      constexpr int TX2 = 32, TY2 = 32, NB2 = sizeof(Real) == 4 ? 4 : 2;
      lift3_args A{ LD[0], LD[1], LD[2], Axes, 0, 0, 0, LL[0], LL[1], LL[2], nullptr, nullptr, Off };
      A.OffF = float(Off);
      if (UseDn)
        A.Dn = CurDn;
      const size_t Sm2 = sizeof(Real) * size_t(NB2) * (TY2 + 8) * (TX2 + 9);
      CK(cudaFuncSetAttribute(KLift2D<Real, To, Real, TX2, TY2, NB2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm2)));
      dim3 G2((LD[0] + TX2 - 1) / TX2, (LD[1] + TY2 - 1) / TY2, (LD[2] + NB2 - 1) / NB2);
      if (BandRows)
      { // rows [BandY0, BandY0 + BandRows) into a buffer of BandRows rows
        A.TileY0 = BandY0 / TY2;
        A.OutY0 = BandY0;
        A.OutNy = BandRows;
        G2.y = (std::min(BandRows, LD[1] - BandY0) + TY2 - 1) / TY2;
      }
      KLift2D<Real, To, Real, TX2, TY2, NB2, false><<<G2, 512, Sm2, S>>>(Coef, Low, Out, A);
      CK(cudaGetLastError());
      return true;
    }
    { // same structure as the forward kernel (XY then Z)
      constexpr int TX = 32, TY = 16, NB = sizeof(Real) == 4 ? 4 : 2;
      lift3_args A{ LD[0], LD[1], LD[2], Axes, 0, 0, 0, LL[0], LL[1], LL[2], nullptr, nullptr, Off };
      A.OffF = float(Off);
      if (UseDn)
        A.Dn = CurDn;
      if (LD[2] >= 2)
      {
        auto Z = ZOff.at({ LD[2], 0 });
        A.ZStart = DZ + Z.first;
        A.ZOps = DZ + Z.second;
        {
          const std::array<int, 3>& Zs = ZSteady.at({ LD[2], 0 });
          A.ZKa = Zs[0];
          A.ZKb = Zs[1];
          A.ZPar = Zs[2];
        }
      }
      const size_t Sm = Lift3SmemF<Real, TX, TY, NB>();
      CK(cudaFuncSetAttribute(KLift3J<To, Real, TX, TY, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
      dim3 Gd((LD[0] + TX - 1) / TX, (LD[1] + TY - 1) / TY);
      KLift3J<To, Real, TX, TY, NB><<<Gd, TX * TY, Sm, S>>>(Coef, Low, Out, A);
      CK(cudaGetLastError());
      return true;
    }
  }

  /* all passes of the separable transform along Axis in one launch (In -> Out, may alias) */
  template <typename Ti, typename To, typename Real> bool SepAll(const Ti* In, To* Out, const int* D, int Axis, int NPasses,
                                                                 bool Forward, cudaStream_t S, double OffIn = 0, double OffOut = 0,
                                                                 const int64_t* OStr = nullptr, int64_t OOff = 0)
  { // OStr: output element strides (x, y, z) when they differ from the input's (OOff: output offset)
    const int N = D[Axis];
    if (N < 2)
    {
      if ((const void*)In != (const void*)Out)
        KConvert<To, Ti><<<1024, 256, 0, S>>>(Out, In, int64_t(D[0]) * D[1] * D[2], OffOut - OffIn);
      return true;
    }
    int64_t St[3] = { 1, int64_t(D[0]), int64_t(D[0]) * D[1] };
    int O1 = Axis == 0 ? 1 : 0, O2 = Axis == 2 ? 1 : 2;
    const bool XMajor = Axis == 0;
    const size_t MaxSmem = 96 * 1024;
    int NL = XMajor ? std::max(1, std::min(32, 2048 / N)) : 32; // z/y lines: 32 consecutive x (128-byte rows)
    while (NL > 8 && size_t(N) * (NL + 1) * sizeof(Real) > 24 * 1024)
      NL /= 2;
    while (NL > 1 && size_t(N) * (NL + 1) * sizeof(Real) > MaxSmem)
      NL /= 2;
    size_t Smem = size_t(N) * (NL + 1) * sizeof(Real);
    if (Smem > MaxSmem)
    {
      Err = "separable axis too long for the shared-memory transform";
      return false;
    }
    CK(cudaFuncSetAttribute(KSepAll<Ti, To, Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(MaxSmem)));
    const int64_t NLines = int64_t(D[O1]) * D[O2];
    const int64_t* Os = OStr ? OStr : St;
    KSepAll<Ti, To, Real><<<unsigned((NLines + NL - 1) / NL), 256, Smem, S>>>(In, Out, N, St[Axis], D[O1], St[O1], St[O2],
                                                                                NLines, NL, NPasses, Forward ? 1 : 0, XMajor ? 1 : 0,
                                                                                OffIn, OffOut, Os[Axis], Os[O1], Os[O2], OOff);
    CK(cudaGetLastError());
    return true;
  }

  /* inverse z of a band (dims Db = {nx, rows in this band, nz}; the buffer's planes hold BufRows rows) -> Out */
  template <typename Real, typename To> bool SepAllBand(const Real* In, To* Out, const int* Db, int BufRows, int NPasses,
                                                        cudaStream_t S, double OffOut, const int64_t* OStr, int64_t OOff)
  {
    const int N = Db[2];
    const size_t MaxSmem = 96 * 1024;
    int NL = 32;
    while (NL > 8 && size_t(N) * (NL + 1) * sizeof(Real) > 24 * 1024)
      NL /= 2;
    while (NL > 1 && size_t(N) * (NL + 1) * sizeof(Real) > MaxSmem)
      NL /= 2;
    const size_t Smem = size_t(N) * (NL + 1) * sizeof(Real);
    if (Smem > MaxSmem)
    {
      Err = "separable axis too long for the shared-memory transform";
      return false;
    }
    CK(cudaFuncSetAttribute(KSepAll<Real, To, Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(MaxSmem)));
    const int64_t NLines = int64_t(Db[0]) * Db[1];
    const int64_t Sa = int64_t(Db[0]) * BufRows;
    KSepAll<Real, To, Real><<<unsigned((NLines + NL - 1) / NL), 256, Smem, S>>>(In, Out, N, Sa, Db[0], 1, Db[0], NLines, NL,
                                                                                 NPasses, 0, 0, 0.0, OffOut, OStr[2], OStr[0],
                                                                                 OStr[1], OOff);
    CK(cudaGetLastError());
    return true;
  }

  /* a 3D-lifted level with too few XY tiles for the streaming kernel (each tile is one block that walks all z):
  the per-axis kernels are faster */
  bool SmallLevel(int L, bool Enc = false) const
  { // encoder: KLift3F now runs z chunks, so a 128-tile level (Nyx's 256^3) is faster through it than XY tiles + Z per
    // axis (encode +2.8-4.5%; Miranda's 72-tile level 1 is not); the decoder keeps 256 (its KLift3I path: -2..-5%)
    const int Thr = Enc ? 100 : 256;
    const plan_desc& D = Plan.Desc;
    const int* LD = D.Levels[L].D;
    if (L == 0 || !(D.Axes & 4) || LD[2] < 2)
      return false;
    return int64_t((LD[0] + 31) / 32) * ((LD[1] + 15) / 16) < Thr;
  }

  template <typename Real> bool EncodeFused(const void* DIn, cudaStream_t S)
  {
    const plan_desc& D = Plan.Desc;
    const double C0 = Hdr.Center; // the data are centred before the transform
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    const void* Src = DIn;
    int SrcKind = D.F64Input ? 2 : 1; // 1: float, 2: double, 3: Real working array
    const int BandR = EncBandRows();
    if (D.SepAxes && !BandR)
    {
      Real* T0 = (Real*)Tmp0;
      bool First = true;
      for (int Ax = 0; Ax < 3; ++Ax)
        if (D.SepAxes & (1 << Ax))
        {
          bool Ok = !First ? SepAll<Real, Real, Real>(T0, T0, D.Levels[0].D, Ax, D.SepPasses, true, S)
                  : D.F64Input ? SepAll<double, Real, Real>((const double*)DIn, T0, D.Levels[0].D, Ax, D.SepPasses, true, S, C0)
                               : SepAll<float, Real, Real>((const float*)DIn, T0, D.Levels[0].D, Ax, D.SepPasses, true, S, C0);
          if (!Ok)
            return false;
          First = false;
        }
      Src = T0;
      SrcKind = 3;
    }
    int64_t Isx = 1, Isy = D.Levels[0].D[0], Isz = int64_t(D.Levels[0].D[0]) * D.Levels[0].D[1];
    const bool Ovl = OvlInit();
    bool PrevCompact = false; // Src holds the finer level's compact low pass
    for (int L = 0; L < D.NLevels; ++L)
    {
      const level_desc& Lv = D.Levels[L];
      Real* A = (Real*)Levels[L];
      LvUMax[L] = false;
      LvEncDense[L] = false;
      if (L > 0 && L + 1 < D.NLevels && SmallLevel(L, true) && Lv.Passes == 1)
      { // small 3D level: XY tiles over every slice (strided read of the finer level's low pass), then Z per axis
        if (!Lift3F<Real, Real>((const Real*)Src, Isx, Isy, Isz, A, Lv.D, D.Axes & 3, S) ||
            !LiftLevel(A, Lv.D, 1, D.Axes & 4, true, S))
          return false;
      }
      else if (L + 1 < D.NLevels && !SmallLevel(L, true))
      {
        LvUMax[L] = UMaxLevel(L, S);
        LvEncDense[L] = EncDenseLevel<Real>(L);
        if (L == 0 && BandR)
        {
          BandEnc = Ovl;
          const bool Ok0 = D.F64Input ? EncodeBands<double, Real>((const double*)DIn, A, S, C0, BandR)
                                      : EncodeBands<float, Real>((const float*)DIn, A, S, C0, BandR);
          BandEnc = false;
          UMaxArm = false;
          DenseArm = false;
          if (!Ok0)
            return false;
        }
        auto Lift = [&]() {
          return SrcKind == 1 ? Lift3F<float, Real>((const float*)Src, Isx, Isy, Isz, A, Lv.D, D.Axes, S, C0)
               : SrcKind == 2 ? Lift3F<double, Real>((const double*)Src, Isx, Isy, Isz, A, Lv.D, D.Axes, S, C0)
                              : Lift3F<Real, Real>((const Real*)Src, Isx, Isy, Isz, A, Lv.D, D.Axes, S);
        };
        bool Ok = true;
        if (!(L == 0 && BandR))
          Ok = Lift();
        UMaxArm = false;
        DenseArm = false;
        if (!Ok)
          return false;
      }
      else
      { // coarsest or small level: gather, then the per-axis kernels (in place)
        if (L == 0)
        {
          if (SrcKind == 1)
            KConvert<Real, float><<<1024, 256, 0, S>>>(A, (const float*)Src, NVals, -C0);
          else if (SrcKind == 2)
            KConvert<Real, double><<<1024, 256, 0, S>>>(A, (const double*)Src, NVals, -C0);
          else
            KConvert<Real, Real><<<1024, 256, 0, S>>>(A, (const Real*)Src, NVals);
        }
        else
        {
          const level_desc& Pv = D.Levels[L - 1];
          int3 Sd = make_int3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
          int3 Pd = make_int3(Pv.D[0], Pv.D[1], Pv.D[2]);
          if (PrevCompact)
          { // the finer level left its low pass compact: a copy
            Sd = make_int3(1, 1, 1);
            Pd = make_int3(Lv.D[0], Lv.D[1], Lv.D[2]);
          }
          KExtractLowPass<Real><<<1024, 256, 0, S>>>((const Real*)Src, Pd, A, make_int3(Lv.D[0], Lv.D[1], Lv.D[2]), Sd);
        }
        if (!LiftLevel(A, Lv.D, Lv.Passes, D.Axes, true, S))
          return false;
      }
      if (Ovl)
      { // the level's coder runs on the second stream while the next level is lifted
        CK(cudaEventRecord(EvLev[L], S));
        CK(cudaStreamWaitEvent(SEnc, EvLev[L], 0));
      }
      if (!EncodeLevel<Real>(L, Ovl ? SEnc : S))
        return false;
      Src = A;
      SrcKind = 3;
      if (LvEncDense[L])
      { // the compact low pass (in Levels[L])
        const int Lx = (D.Axes & 1) ? (Lv.D[0] + 1) / 2 : Lv.D[0], Ly = (D.Axes & 2) ? (Lv.D[1] + 1) / 2 : Lv.D[1];
        Isx = 1;
        Isy = Lx;
        Isz = int64_t(Lx) * Ly;
        PrevCompact = true;
      }
      else
      {
        Isx = (D.Axes & 1) ? 2 : 1;
        Isy = int64_t(Lv.D[0]) * ((D.Axes & 2) ? 2 : 1);
        Isz = int64_t(Lv.D[0]) * Lv.D[1] * ((D.Axes & 4) ? 2 : 1);
        PrevCompact = false;
      }
    }
    if (Ovl)
    {
      CK(cudaEventRecord(EvJoin, SEnc));
      CK(cudaStreamWaitEvent(S, EvJoin, 0));
    }
    return true;
  }

  /* the output of a decode: level Level's reconstruction (after the inverse along the separable axes) sampled at From +
  i * Strd (that level's coordinates), Dims samples; the finer levels are not reconstructed */
  struct out_grid
  {
    int Level = 0;
    int From[3] = { 0, 0, 0 }, Dims[3] = { 0, 0, 0 }, Strd[3] = { 1, 1, 1 };
  };
  void* DSample = nullptr; // a sampled level-0 output: the whole volume first
  size_t SampleBytes = 0;

  template <typename Real> bool DecodeFused(void* DOutV, cudaStream_t S, const dec_in& In, const out_grid* G = nullptr)
  {
    const plan_desc& D = Plan.Desc;
    const double C0 = Hdr.Center;
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    const Real* Low = nullptr;
    const int* LL = nullptr;
    const int Lo = G ? G->Level : 0; // the finest level reconstructed
    bool Whole = Lo == 0;            // the output is the volume
    if (G)
    {
      if (Lo < 0 || Lo >= D.NLevels)
      {
        Err = "decoding: the output level is not a level of the layout";
        return false;
      }
      const int* OD = D.Levels[Lo].D;
      for (int A = 0; A < 3; ++A)
      {
        if (G->Dims[A] < 1 || G->Strd[A] < 1 || G->From[A] < 0 ||
            int64_t(G->From[A]) + int64_t(G->Dims[A] - 1) * G->Strd[A] >= OD[A])
        {
          Err = "decoding: the output grid is outside the level";
          return false;
        }
        Whole = Whole && G->From[A] == 0 && G->Strd[A] == 1 && G->Dims[A] == D.Dims[A];
      }
    }
    void* DOutG = DOutV; // the caller's output (the grid)
    if (!Whole && Lo == 0)
    { // full resolution along the transform axes, sampled along another one or cut (a region): the volume first
      const size_t B = size_t(NVals) * (D.F64Input ? 8 : 4);
      if (B > SampleBytes)
      {
        cudaFree(DSample);
        DSample = nullptr;
        SampleBytes = 0;
        CK(cudaMalloc(&DSample, B));
        SampleBytes = B;
      }
      DOutV = DSample;
    }
    const bool Ovl = !V12Dec && OvlInit();
    if (Ovl)
    { // the per-level reconstructions (coarse to fine) on the second stream, overlapping the lifting
      CK(cudaEventRecord(EvJoin, S));
      CK(cudaStreamWaitEvent(SEnc, EvJoin, 0));
      for (int L = D.NLevels - 1; L >= Lo; --L)
      {
        if (!DecodeLevel<Real>(L, (Real*)Levels[L], In, SEnc))
          return false;
        CK(cudaEventRecord(EvLev[L], SEnc));
      }
    }
    for (int L = D.NLevels - 1; L >= Lo; --L)
    {
      const level_desc& Lv = D.Levels[L];
      Real* A = (Real*)Levels[L];
      if (Ovl)
      {
        CK(cudaStreamWaitEvent(S, EvLev[L], 0));
        UseLevelDense(L);
      }
      else if (V12Dec)
        UseLevelDense(L); // (KDecode12 wrote the level arrays)
      else if (!DecodeLevel<Real>(L, A, In, S))
        return false;
      if (L + 1 == D.NLevels)
      { // coarsest level: in place with the per-axis kernels
        if (!LiftLevel(A, Lv.D, Lv.Passes, D.Axes, false, S))
          return false;
        if (L == 0)
        {
          if (D.SepAxes)
          {
            for (int Ax = 2; Ax >= 0; --Ax)
              if (D.SepAxes & (1 << Ax))
                if (!SeparableLift(A, D.Levels[0].D, Ax, D.SepPasses, false, S))
                  return false;
          }
          if (D.F64Input)
            KConvert<double, Real><<<1024, 256, 0, S>>>((double*)DOutV, A, NVals, C0);
          else
            KConvert<float, Real><<<1024, 256, 0, S>>>((float*)DOutV, A, NVals, C0);
        }
        Low = A;
        LL = Lv.D;
        continue;
      }
      if (L > 0 && SmallLevel(L) && Lv.Passes == 1 && !CurDense)
      { // small 3D level (mirror of the encoder): insert the low pass, Z in place, then the XY tile kernel -> Rec[L]
        int3 Sd = make_int3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
        KInsertLowPass<Real><<<1024, 256, 0, S>>>(A, make_int3(Lv.D[0], Lv.D[1], Lv.D[2]), Low, make_int3(LL[0], LL[1], LL[2]), Sd);
        if (!LiftLevel(A, Lv.D, 1, D.Axes & 4, false, S) ||
            !Lift3I<Real, Real>(A, nullptr, Lv.D, (Real*)Rec[L], Lv.D, D.Axes & 3, S))
          return false;
        Low = (const Real*)Rec[L];
        LL = Lv.D;
        continue;
      }
      if (L > 0 && SmallLevel(L))
      { // few XY tiles: insert the low pass, then the per-axis kernels in place
        int3 Sd = make_int3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
        KInsertLowPass<Real><<<1024, 256, 0, S>>>(A, make_int3(Lv.D[0], Lv.D[1], Lv.D[2]), Low, make_int3(LL[0], LL[1], LL[2]), Sd);
        if (!LiftLevel(A, Lv.D, Lv.Passes, D.Axes, false, S))
          return false;
        Low = A;
        LL = Lv.D;
        continue;
      }
      if (L > 0)
      {
        if (!Lift3I<Real, Real>(A, Low, LL, (Real*)Rec[L], Lv.D, D.Axes, S))
          return false;
        Low = (const Real*)Rec[L];
        LL = Lv.D;
        continue;
      }
      constexpr double BandMB = 40.0; // (the band buffer)
      if (D.SepAxes == 4 && !(D.Axes & 4))
      { // separable z on an XY level: per band of rows, the XY inverse into an L2-sized buffer (reused, so it is not
        // written back), then the z inverse from it to the output
        Real* T0 = (Real*)Tmp0;
        const int* LD = Lv.D;
        const double RowBytes = double(LD[0]) * LD[2] * sizeof(Real);
        int Rows = std::max(32, int(BandMB * 1048576.0 / RowBytes) / 32 * 32);
        Rows = std::min(Rows, (LD[1] + 31) / 32 * 32);
        const bool Dense0 = CurDense; // (Lift3I consumes the flag: set it for every band)
        { // keep the band buffer in L2 (persisting window)
          int Dev = 0, MaxP = 0;
          cudaGetDevice(&Dev);
          cudaDeviceGetAttribute(&MaxP, cudaDevAttrMaxPersistingL2CacheSize, Dev);
          const size_t Bb = size_t(Rows) * size_t(RowBytes);
          cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min<size_t>(Bb, size_t(MaxP)));
          cudaStreamAttrValue Av = {};
          Av.accessPolicyWindow.base_ptr = T0;
          Av.accessPolicyWindow.num_bytes = Bb;
          Av.accessPolicyWindow.hitRatio = std::min(1.0f, float(double(MaxP) / double(std::max<size_t>(Bb, 1))));
          Av.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
          Av.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
          cudaStreamSetAttribute(S, cudaStreamAttributeAccessPolicyWindow, &Av);
        }
        for (int Y0 = 0; Y0 < LD[1]; Y0 += Rows)
        {
          const int Nr = std::min(Rows, LD[1] - Y0);
          BandY0 = Y0;
          BandRows = Rows;
          CurDense = Dense0;
          const bool Ok1 = Lift3I<Real, Real>(A, Low, LL, T0, LD, D.Axes, S);
          BandRows = 0;
          if (!Ok1)
            return false;
          const int Db[3] = { LD[0], Nr, LD[2] };
          const int64_t Os[3] = { 1, int64_t(LD[0]), int64_t(LD[0]) * LD[1] };
          const int64_t Oo = int64_t(Y0) * LD[0];
          bool Ok = D.F64Input ? SepAllBand<Real, double>(T0, (double*)DOutV, Db, Rows, D.SepPasses, S, C0, Os, Oo)
                               : SepAllBand<Real, float>(T0, (float*)DOutV, Db, Rows, D.SepPasses, S, C0, Os, Oo);
          if (!Ok)
            return false;
        }
        {
          cudaStreamAttrValue Av = {};
          Av.accessPolicyWindow.num_bytes = 0;
          cudaStreamSetAttribute(S, cudaStreamAttributeAccessPolicyWindow, &Av);
          cudaCtxResetPersistingL2Cache();
        }
      }
      else if (D.SepAxes)
      {
        Real* T0 = (Real*)Tmp0;
        if (!Lift3I<Real, Real>(A, Low, LL, T0, Lv.D, D.Axes, S))
          return false;
        int LastAx = -1;
        for (int Ax = 0; Ax < 3; ++Ax)
          if (D.SepAxes & (1 << Ax))
            LastAx = Ax; // the first axis of the forward transform is the last of the inverse
        int FirstAx = -1;
        for (int Ax = 2; Ax >= 0; --Ax)
          if (D.SepAxes & (1 << Ax))
            FirstAx = Ax;
        for (int Ax = 2; Ax >= 0; --Ax)
          if (D.SepAxes & (1 << Ax))
          {
            bool Ok = Ax != FirstAx ? SepAll<Real, Real, Real>(T0, T0, D.Levels[0].D, Ax, D.SepPasses, false, S)
                    : D.F64Input ? SepAll<Real, double, Real>(T0, (double*)DOutV, D.Levels[0].D, Ax, D.SepPasses, false, S, 0, C0)
                                 : SepAll<Real, float, Real>(T0, (float*)DOutV, D.Levels[0].D, Ax, D.SepPasses, false, S, 0, C0);
            if (!Ok)
              return false;
          }
        (void)LastAx;
      }
      else if (D.F64Input)
      {
        if (!Lift3I<double, Real>(A, Low, LL, (double*)DOutV, Lv.D, D.Axes, S, C0))
          return false;
      }
      else if (!Lift3I<float, Real>(A, Low, LL, (float*)DOutV, Lv.D, D.Axes, S, C0))
        return false;
    }
    if (!Whole)
    {
      const int3 N = make_int3(G->Dims[0], G->Dims[1], G->Dims[2]);
      const int3 F = make_int3(G->From[0], G->From[1], G->From[2]), St = make_int3(G->Strd[0], G->Strd[1], G->Strd[2]);
      if (Lo > 0)
      { // level Lo's reconstruction (Low, dims LL; a scratch array): the inverse along the separable axes (the
        // decomposition's last step: it commutes with the levels' axes), then the grid's samples
        Real* Lw = const_cast<Real*>(Low);
        for (int Ax = 2; Ax >= 0; --Ax)
          if (D.SepAxes & (1 << Ax))
            if (!SeparableLift(Lw, LL, Ax, D.SepPasses, false, S))
              return false;
        const int3 Ld = make_int3(LL[0], LL[1], LL[2]);
        if (D.F64Input)
          KSample<double, Real><<<1024, 256, 0, S>>>((double*)DOutG, N, Lw, Ld, F, St, C0);
        else
          KSample<float, Real><<<1024, 256, 0, S>>>((float*)DOutG, N, Lw, Ld, F, St, C0);
      }
      else
      {
        const int3 Vd = make_int3(D.Dims[0], D.Dims[1], D.Dims[2]);
        if (D.F64Input)
          KSample<double, double><<<1024, 256, 0, S>>>((double*)DOutG, N, (const double*)DOutV, Vd, F, St, 0.0);
        else
          KSample<float, float><<<1024, 256, 0, S>>>((float*)DOutG, N, (const float*)DOutV, Vd, F, St, 0.0);
      }
    }
    CK(cudaGetLastError());
    return true;
  }

  /* (a part whose lifting boxes are a small share of the levels) the boxes only (idx2V7Format.h: part_plan): per
  level the units of the window's bricks (those meeting the box) reconstructed into the level array (KRecon over a
  list; the others are not written), the box gathered into a compact array with the coarser box's low pass
  (KWinGather), lifted there by the per-axis kernels (LiftLevel); then the separable axes on the finest box and the
  output grid's samples with the center (KSample) */
  void* DWin = nullptr;
  size_t WinBytes = 0;
  int* DWinList = nullptr;
  size_t WinListCap = 0;
  template <typename Real> bool DecodeWindows(void* DOut, cudaStream_t S, const dec_in& In, const idx2v7::part_plan& Pp)
  {
    const plan_desc& D = Plan.Desc;
    const int NL = D.NLevels, Sl = Pp.Sl;
    int WD[MaxLevels][3];
    size_t WOff[MaxLevels] = {}, Tot = 0;
    std::vector<int> Li;
    int LOff[MaxLevels + 1] = {};
    for (int L = Sl; L < NL; ++L)
    {
      for (int A = 0; A < 3; ++A)
        WD[L][A] = Pp.BHi[L][A] - Pp.BLo[L][A] + 1;
      WOff[L] = Tot;
      Tot += size_t(WD[L][0]) * WD[L][1] * WD[L][2];
      /* the window's units: block indices brick x subbands + subband (KRecon's), bricks x fastest */
      const level_args La = LevelArgs(L);
      LOff[L] = int(Li.size());
      for (int Bz = Pp.Lo[L][2] / La.BD.z; Bz <= Pp.Hi[L][2] / La.BD.z; ++Bz)
        for (int By = Pp.Lo[L][1] / La.BD.y; By <= Pp.Hi[L][1] / La.BD.y; ++By)
          for (int Bx = Pp.Lo[L][0] / La.BD.x; Bx <= Pp.Hi[L][0] / La.BD.x; ++Bx)
          {
            const int Bk = (Bz * La.NB.y + By) * La.NB.x + Bx;
            for (int Sb = 0; Sb < La.NSub; ++Sb)
              Li.push_back(Bk * La.NSub + Sb);
          }
    }
    const int NLi = int(Li.size());
    for (int L = Sl; L < NL; ++L) // (the counts after the lists)
      Li.push_back((L + 1 < NL ? LOff[L + 1] : NLi) - LOff[L]);
    if (Tot * sizeof(Real) > WinBytes)
    {
      cudaFree(DWin);
      DWin = nullptr;
      WinBytes = 0;
      CK(cudaMalloc(&DWin, Tot * sizeof(Real)));
      WinBytes = Tot * sizeof(Real);
    }
    if (Li.size() > WinListCap)
    {
      cudaFree(DWinList);
      DWinList = nullptr;
      WinListCap = 0;
      CK(cudaMalloc(&DWinList, Li.size() * 4));
      WinListCap = Li.size();
    }
    CK(cudaMemcpyAsync(DWinList, Li.data(), Li.size() * 4, cudaMemcpyHostToDevice, S));
    static int NSM = 0;
    if (!NSM)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, Dev);
    }
    const size_t SmR = sizeof(Real) * (size_t(D.MaxLeaves) + D.MaxLeaves / 32 + 32);
    CK(cudaFuncSetAttribute(KRecon<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(std::max<size_t>(SmR, 1))));
    Real* W = (Real*)DWin;
    const int3 Sd = make_int3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
    for (int L = NL - 1; L >= Sl; --L)
    {
      const level_args La = LevelArgs(L);
      int BS;
      size_t Smem;
      CoderLaunch(L, &BS, &Smem);
      const int N = (L + 1 < NL ? LOff[L + 1] : NLi) - LOff[L];
      if (N > 0)
        KRecon<Real><<<unsigned(std::min(N, 8 * NSM)), BS, SmR, S>>>(
          (Real*)Levels[L], Tables(), La, Hdr.Cut, Hdr.Rounding64 / 64.0, In, DV, 0, nullptr, 0, DWinList + LOff[L],
          DWinList + NLi + (L - Sl), make_int3(Pp.BLo[L][0], Pp.BLo[L][1], Pp.BLo[L][2]),
          make_int3(Pp.BHi[L][0], Pp.BHi[L][1], Pp.BHi[L][2])); // (only the box: KWinGather reads nothing else)
      const int3 Wd = make_int3(WD[L][0], WD[L][1], WD[L][2]), WLo = make_int3(Pp.BLo[L][0], Pp.BLo[L][1], Pp.BLo[L][2]);
      const bool Coarsest = L + 1 == NL;
      const int3 Pd = Coarsest ? make_int3(1, 1, 1) : make_int3(WD[L + 1][0], WD[L + 1][1], WD[L + 1][2]);
      const int3 PLo = Coarsest ? make_int3(0, 0, 0) : make_int3(Pp.BLo[L + 1][0], Pp.BLo[L + 1][1], Pp.BLo[L + 1][2]);
      const int64_t NW = int64_t(Wd.x) * Wd.y * Wd.z;
      KWinGather<Real><<<unsigned(std::min<int64_t>((NW + 255) / 256, 8192)), 256, 0, S>>>(
        W + WOff[L], Wd, WLo, (const Real*)Levels[L], La.LD, Coarsest ? nullptr : W + WOff[L + 1], Pd, PLo, Sd);
      if (!LiftLevel(W + WOff[L], WD[L], D.Levels[L].Passes, D.Axes, false, S))
        return false;
    }
    Real* Ws = W + WOff[Sl];
    for (int Ax = 2; Ax >= 0; --Ax) // (all passes of an axis in one kernel, as the whole decoding's level 0)
      if (D.SepAxes & (1 << Ax))
        if (!SepAll<Real, Real, Real>(Ws, Ws, WD[Sl], Ax, D.SepPasses, false, S))
          return false;
    const int3 N = make_int3(Pp.Dims[0], Pp.Dims[1], Pp.Dims[2]);
    const int3 F = make_int3(Pp.LFrom[0] - Pp.BLo[Sl][0], Pp.LFrom[1] - Pp.BLo[Sl][1], Pp.LFrom[2] - Pp.BLo[Sl][2]);
    const int3 St = make_int3(Pp.LStrd[0], Pp.LStrd[1], Pp.LStrd[2]), Wd = make_int3(WD[Sl][0], WD[Sl][1], WD[Sl][2]);
    if (D.F64Input)
      KSample<double, Real><<<1024, 256, 0, S>>>((double*)DOut, N, Ws, Wd, F, St, Hdr.Center);
    else
      KSample<float, Real><<<1024, 256, 0, S>>>((float*)DOut, N, Ws, Wd, F, St, Hdr.Center);
    CK(cudaGetLastError());
    return true;
  }

  /* level 0 coded band by band inside EncodeBands (stream SEnc, after the band's XY lifting: its units and maxima are
  complete, the coefficients still in L2); EncodeLevel(0) then does nothing */
  bool BandEnc = false;   // armed by EncodeFused for EncodeBands
  bool LvEncDone[MaxLevels] = {};
  int* DBandCnt = nullptr; // per band: list counts
  int BandCntCap = 0;
  int BandListOff = 0;     // next band's list segment
  template <typename Real> bool BandEncOk(int L, int Rows) const
  { // per-band coding applies: UMax list, dense coefficients, bands of whole brick rows
    const level_args La = LevelArgs(L);
    const double Rd = Plan.Desc.Rounding64 / 64.0;
    const double Thr = 0.999 * (1.0 - Rd) * std::ldexp(1.0, Hdr.Cut);
    return std::is_same<Real, float>::value && SEnc && LvUMax[L] && LvEncDense[L] && Thr > 1e-30 && Thr < 1e30 &&
           La.BD.y > 0 && Rows % La.BD.y == 0; // (df64: slower, 3.8% at SCALE 1e-6)
  }
  template <typename Real> bool EncodeBandUnits(int L, int Y0, int Nr, int Band, int NBands, cudaStream_t SE)
  { // the units of output rows [Y0, Y0 + Nr)
    const level_args La = LevelArgs(L);
    int BS;
    size_t Smem;
    CoderLaunch(L, &BS, &Smem);
    const int NBk = La.NB.x * La.NB.y * La.NB.z, NBl = NBk * La.NSub;
    const int SigBytes = (Plan.Desc.MaxNodes + 16 + 15) / 16 * 16;
    size_t SmE = size_t(SigBytes) + sizeof(Real) * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32);
    if (std::is_same<Real, df64>::value && Hdr.Cut > -120 && Hdr.Cut < 120) // KEncode5's QG layout
      SmE = size_t(SigBytes) + 4 * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32) +
            4 * (size_t(Plan.Desc.MaxLeaves) / 32 + 1);
    const double Rd = Plan.Desc.Rounding64 / 64.0;
    const double Thr = 0.999 * (1.0 - Rd) * std::ldexp(1.0, Hdr.Cut);
    if (EncOut.V7) // (v7: the leaf bytes by leaf index after the coefficients)
      SmE += size_t(Plan.Desc.MaxLeaves) + 32;
    if (Band == 0)
    {
      CK(cudaFuncSetAttribute(KEncode5<Real, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      CK(cudaFuncSetAttribute(KEncode5<Real, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      if (!DList)
      {
        CK(cudaMalloc(&DList, size_t(std::max(1, Plan.Desc.NUnits)) * 4));
        CK(cudaMalloc(&DListCnt, MaxLevels * 4));
      }
      if (NBands > BandCntCap)
      {
        cudaFree(DBandCnt);
        BandCntCap = NBands;
        CK(cudaMalloc(&DBandCnt, size_t(BandCntCap) * 4));
      }
      CK(cudaMemsetAsync(DBandCnt, 0, size_t(NBands) * 4, SE));
      CK(cudaMemsetAsync(EncOut.Sizes + int64_t(UMaxFirst[L]) * MaxNP, 0, size_t(NBl) * MaxNP * 4, SE));
      BandListOff = 0;
    }
    const int Bd = La.BD.y, NBd = La.NB.y;
    const int B0 = Y0 / Bd, B1 = std::min(NBd, (Y0 + Nr + Bd - 1) / Bd);
    if (B1 <= B0)
      return true;
    const int By0 = B0, NByB = B1 - B0, Bz0 = 0, NBzB = La.NB.z;
    const int NBlk = La.NSub * La.NB.x * NByB * NBzB;
    int* List = DList + UMaxFirst[L] + BandListOff;
    BandListOff += NBlk;
    KListBand<<<unsigned((NBlk + 255) / 256), 256, 0, SE>>>(Tables(), La, DUMax, DWMax, float(Thr), By0, NByB, Bz0, NBzB,
                                                             List, DBandCnt + Band, DCnt, DCnt + Plan.Desc.NUnits, EncOut.Exps);
    enc_out Eo = EncOut;
    Eo.NonEmpty = DNonEmpty + L;
    Eo.NFu = DNFu;
    Eo.NFuStride = Plan.Desc.NUnits;
    Eo.NFuDepths = NFuDepths;
    (Eo.V7 ? KEncode5<Real, true> : KEncode5<Real, false>)<<<unsigned(NBlk), BS, SmE, SE>>>(
      (const Real*)Levels[L], Tables(), La, Hdr.Cut, Rd, Eo, DV, DCnt, DCnt + Plan.Desc.NUnits, SigBytes, List,
      DBandCnt + Band, (const Real*)DDenseL[L], EncDenseFirst[L]);
    CK(cudaGetLastError());
    return true;
  }

  template <typename Real> bool EncodeLevel(int L, cudaStream_t S)
  {
    if (LvEncDone[L])
    {
      LvEncDone[L] = false;
      return true;
    }
    level_args La = LevelArgs(L);
    int BS;
    size_t Smem;
    CoderLaunch(L, &BS, &Smem);
    int NBk = La.NB.x * La.NB.y * La.NB.z;
    {
      const int SigBytes = (Plan.Desc.MaxNodes + 16 + 15) / 16 * 16;
      size_t SmE = size_t(SigBytes) + sizeof(Real) * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32);
      if (std::is_same<Real, df64>::value && Hdr.Cut > -120 && Hdr.Cut < 120) // KEncode5's QG layout
        SmE = size_t(SigBytes) + 4 * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32) +
              4 * (size_t(Plan.Desc.MaxLeaves) / 32 + 1);
      if (EncOut.V7) // (v7: the leaf bytes by leaf index after the coefficients)
        SmE += size_t(Plan.Desc.MaxLeaves) + 32;
      CK(cudaFuncSetAttribute(KEncode5<Real, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      CK(cudaFuncSetAttribute(KEncode5<Real, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      const int* List = nullptr;
      const int* ListCnt = nullptr;
      const double Rd = Plan.Desc.Rounding64 / 64.0;
      const double Thr = 0.999 * (1.0 - Rd) * std::ldexp(1.0, Hdr.Cut); // |w c| below: quantizes to 0
      if (LvUMax[L] && Thr > 1e-30 && Thr < 1e30)
      { // the units that may be non-empty (from the lifting's maxima); the others are written as empty
        const int NBl = NBk * La.NSub;
        if (!DList)
        {
          CK(cudaMalloc(&DList, size_t(std::max(1, Plan.Desc.NUnits)) * 4));
          CK(cudaMalloc(&DListCnt, MaxLevels * 4));
        }
        CK(cudaMemsetAsync(DListCnt + L, 0, 4, S));
        CK(cudaMemsetAsync(EncOut.Sizes + int64_t(UMaxFirst[L]) * MaxNP, 0, size_t(NBl) * MaxNP * 4, S));
        KListEnc<<<unsigned((NBl + 255) / 256), 256, 0, S>>>(Tables(), La, DUMax, DWMax, float(Thr), NBl, DList + UMaxFirst[L],
                                                             DListCnt + L, DCnt, DCnt + Plan.Desc.NUnits, EncOut.Exps);
        List = DList + UMaxFirst[L];
        ListCnt = DListCnt + L;
        if (getenv("IDX2GPU_UMAXSTAT"))
        { // debug: the candidate fraction of the level
          int Hc = 0;
          cudaMemcpyAsync(&Hc, ListCnt, 4, cudaMemcpyDeviceToHost, S);
          cudaStreamSynchronize(S);
          fprintf(stderr, "umax level %d: %d of %d units coded (%.3f), tol/std 2^%.2f\n", L, Hc, NBl, double(Hc) / NBl,
                  std::log2(Hdr.Tolerance / std::max(Std, 1e-300)));
        }
      }
      enc_out Eo = EncOut;
      Eo.NonEmpty = DNonEmpty + L;
      Eo.NFu = DNFu;
      Eo.NFuStride = Plan.Desc.NUnits;
      Eo.NFuDepths = NFuDepths;
      (Eo.V7 ? KEncode5<Real, true> : KEncode5<Real, false>)<<<unsigned(NBk * La.NSub), BS, SmE, S>>>(
        (const Real*)Levels[L], Tables(), La, Hdr.Cut, Rd, Eo, DV, DCnt, DCnt + Plan.Desc.NUnits, SigBytes, List, ListCnt,
        LvEncDense[L] ? (const Real*)DDenseL[L] : nullptr, EncDenseFirst[L]);
      CK(cudaGetLastError());
      return true;
    }
  }

  template <typename Real> bool DecodeLevel(int L, Real* A, const dec_in& In, cudaStream_t S)
  {
    return ReconLevel<Real>(L, A, In, S, 0);
  }

  /* encoder: per-unit max |coefficient| from the forward lifting (levels made of parity subbands): KEncode5 codes only
  the units that may be non-empty */
  uint32_t* DUMax = nullptr;
  float* DWMax = nullptr; // per chunk: the largest weight of its positions (x 1.001)
  bool UMaxArm = false;
  uint32_t* DNonEmpty = nullptr;        // per level, counted by KEncode5
  dense_desc UMaxDn = {};
  bool LvUMax[MaxLevels] = {};
  int UMaxFirst[MaxLevels] = {};
  bool UMaxLevel(int L, cudaStream_t S)
  {
    const plan_desc& D = Plan.Desc;
    int First = 0;
    if (!DenseLevel(L, &UMaxDn, &First, true))
      return false;
    const int NB2 = 4; // KLift2D slices per batch (float; 2 for double): a batch must stay in one brick row
    if (!(D.Axes & 4) && (D.BrickD[2] % NB2) != 0)
      return false;
    if (!DUMax)
    {
      CK(cudaMalloc(&DUMax, size_t(std::max(1, D.NUnits)) * 4));
      std::vector<float> Wm(D.NChunks, 0.f);
      for (int C = 0; C < D.NChunks; ++C)
      {
        const chunk_desc& Cd = Plan.Chunks[C];
        const subband_desc& Sb = Plan.Subbands[Cd.Sub];
        const level_desc& Lv = D.Levels[Cd.Level];
        double W = 1;
        for (int A = 0; A < 3; ++A)
        {
          double Mx = 0;
          const int St = std::max(1, Sb.Strd[A]);
          for (int P = 0; P < Lv.D[A]; ++P)
            if (((P - Sb.From[A]) % St + St) % St == 0)
              Mx = std::max(Mx, std::fabs(Plan.Weights[Cd.WBase[A] + P]));
          W *= Mx;
        }
        Wm[C] = float(W * 1.001);
      }
      if (!Upload(&DWMax, Wm))
        return false;
    }
    const level_args La = LevelArgs(L);
    const int NU = La.NB.x * La.NB.y * La.NB.z * La.NSub;
    UMaxFirst[L] = First;
    CK(cudaMemsetAsync(DUMax + First, 0, size_t(NU) * 4, S));
    UMaxArm = true;
    return true;
  }

  /* decoder: unit-major detail coefficients for the inverse lifting (levels made of parity subbands) */
  void* DDense = nullptr;
  int* DList = nullptr;    // KRecon: the non-empty units of a dense level
  int* DListCnt = nullptr; // per level
  bool CurDense = false; // the next Lift3I reads DDense with CurDn
  dense_desc CurDn = {};
  void* DDenseL[MaxLevels] = {};
  size_t DenseBytesL[MaxLevels] = {};
  bool LvDense[MaxLevels] = {};
  dense_desc LvDn[MaxLevels] = {};
  void UseLevelDense(int L)
  { // the next Lift3I reads level L's dense coefficients (if any)
    CurDense = LvDense[L];
    CurDn = LvDn[L];
    DDense = DDenseL[L];
  }
  bool DenseLevel(int L, dense_desc* Dd, int* First, bool Enc = false) const
  {
    const plan_desc& D = Plan.Desc;
    if (L + 1 >= D.NLevels || SmallLevel(L, Enc))
      return false;
    const int* BD = D.BrickD;
    *Dd = dense_desc();
    for (int C = 0; C < 8; ++C)
    {
      Dd->SubOff[C] = -1;
      Dd->SubU[C] = 0;
    }
    int F = -1, NL = -1, Ls[3] = { 0, 0, 0 };
    for (const chunk_desc& Cd : Plan.Chunks)
    {
      if (Cd.Level != L)
        continue;
      if (F < 0)
        F = Cd.UnitBase;
      const subband_desc& Sb = Plan.Subbands[Cd.Sub];
      const tree_desc& T = Plan.Trees[Sb.Tree];
      int Code = 0;
      for (int A = 0; A < 3; ++A)
      {
        const bool Lifted = (D.Axes >> A) & 1;
        const int Dm = Lifted ? BD[A] / 2 : BD[A];
        if ((BD[A] & (BD[A] - 1)) || Sb.Dims[A] != Dm || (Dm & (Dm - 1)) || T.D[A] != Dm ||
            Sb.Strd[A] != (Lifted ? 2 : 1) || Sb.From[A] < 0 || Sb.From[A] > (Lifted ? 1 : 0))
          return false;
        Code |= Sb.From[A] << A;
        int Lg = 0;
        while ((1 << Lg) < Dm)
          ++Lg;
        Ls[A] = Lg;
      }
      if (Code == 0 || Dd->SubOff[Code] >= 0 || (NL >= 0 && NL != T.NLeaves))
        return false;
      NL = T.NLeaves;
      Dd->SubOff[Code] = Cd.UnitBase - F;
      Dd->SubU[Code] = Cd.UnitBase;
    }
    if (NL < 0)
      return false;
    for (int A = 0; A < 3; ++A)
    {
      int Lg = 0;
      while ((1 << Lg) < BD[A])
        ++Lg;
      Dd->Lb[A] = Lg;
      Dd->Ls[A] = Ls[A];
    }
    Dd->NBx = D.Levels[L].NB[0];
    Dd->NBy = D.Levels[L].NB[1];
    Dd->NL = NL;
    Dd->Exps = DExps;
    *First = F;
    return true;
  }

  template <typename Real> bool ReconLevel(int L, Real* A, const dec_in& In, cudaStream_t S, int Mode)
  {
    level_args La = LevelArgs(L);
    int BS;
    size_t Smem;
    CoderLaunch(L, &BS, &Smem);
    const int NBk = La.NB.x * La.NB.y * La.NB.z;
    const size_t SmR = Mode == 1 ? 0 : sizeof(Real) * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32);
    auto* KRec = KRecon<Real>;
    CK(cudaFuncSetAttribute(KRec, cudaFuncAttributeMaxDynamicSharedMemorySize, int(std::max<size_t>(SmR, 1))));
    Real* Dense = nullptr;
    int First = 0;
    LvDense[L] = false;
    if (Mode != 1 && DenseLevel(L, &LvDn[L], &First))
    { // one buffer per level: the levels' reconstructions may run ahead of the lifting (second stream)
      const size_t Need = size_t(LvDn[L].NL) * size_t(NBk * La.NSub) * sizeof(Real);
      if (Need > DenseBytesL[L])
      {
        cudaFree(DDenseL[L]);
        DenseBytesL[L] = Need;
        CK(cudaMalloc(&DDenseL[L], Need));
      }
      Dense = (Real*)DDenseL[L];
      LvDense[L] = true;
    }
    UseLevelDense(L);
    if (Dense)
    { // the non-empty units only, by a grid that fills the GPU once
      const int NBl = NBk * La.NSub;
      if (!DList)
      {
        CK(cudaMalloc(&DList, size_t(std::max(1, Plan.Desc.NUnits)) * 4));
        CK(cudaMalloc(&DListCnt, MaxLevels * 4));
      }
      CK(cudaMemsetAsync(DListCnt + L, 0, 4, S));
      KListUnits<<<unsigned((NBl + 255) / 256), 256, 0, S>>>(Tables(), La, In.Exps, NBl, DList, DListCnt + L);
      static int NSM = 0;
      if (!NSM)
      {
        int Dev = 0;
        cudaGetDevice(&Dev);
        cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, Dev);
      }
      KRec<<<unsigned(std::min(NBl, 8 * NSM)), BS, SmR, S>>>(A, Tables(), La, Hdr.Cut, Hdr.Rounding64 / 64.0, In,
                                                             DV, Mode, Dense, First, DList, DListCnt + L,
                                                             make_int3(0, 0, 0), make_int3(-1, -1, -1));
    }
    else
      KRec<<<unsigned(NBk * La.NSub), BS, SmR, S>>>(A, Tables(), La, Hdr.Cut, Hdr.Rounding64 / 64.0, In, DV, Mode,
                                                    Dense, First, nullptr, nullptr, make_int3(0, 0, 0),
                                                    make_int3(-1, -1, -1)); // (every value)
    CK(cudaGetLastError());
    return true;
  }

  enc_out EncOut;

  /* ---------------- the units: node planes (DV), symbol counts and lane steps per unit (DCnt) ---------------- */
  int64_t TotNodes = 0;
  int8_t* DV = nullptr;
  uint16_t* DInvLeaf = nullptr;
  uint32_t* DCnt = nullptr;
  int NChains = 0; // (the last stream's rANS warps)

  void FreeUnits()
  {
    cudaFree(DV); cudaFree(DInvLeaf); cudaFree(DCnt);
    DV = nullptr; DInvLeaf = nullptr; DCnt = nullptr;
    FreeBfs();
  }

  bool SetupUnits()
  {
    const plan_desc& D = Plan.Desc;
    int64_t NB = 0;
    std::vector<uint16_t> Inv;
    for (tree_desc& T : Plan.Trees)
    {
      NodeLayout(&T);
      T.InvBase = int64_t((Inv.size() + 7) / 8 * 8); // (16-byte aligned: the v7 decoder reads 8 entries at once)
      Inv.resize(size_t(T.InvBase) + T.NLeaves, 0);
      for (int I = 0; I < T.NLeaves; ++I)
      {
        const uint32_t P = Plan.LeafPos[T.LeafPosBase + I];
        const int X = P & 0x3FF, Y = (P >> 10) & 0x3FF, Z = (P >> 20) & 0x3FF;
        Inv[T.InvBase + X + T.D[0] * (Y + int64_t(T.D[1]) * Z)] = uint16_t(I);
      }
    }
    if (!Upload(&DInvLeaf, Inv))
      return false;
    for (chunk_desc& Cd : Plan.Chunks)
    {
      const tree_desc& T = Plan.Trees[Plan.Subbands[Cd.Sub].Tree];
      Cd.NodeBase = NB;
      NB += int64_t(Cd.NUnits) * NodeStride(T);
    }
    TotNodes = NB;
    const size_t NU = size_t(D.NUnits);
    CK(cudaMalloc(&DV, size_t(TotNodes) + 64));
    CK(cudaMalloc(&DCnt, NU * 8)); // [lane steps][lane steps (the warps' cost)] per unit
    return SetupUnitInfo();
  }

  /* ---- breadth-first symbol coder ---- */
  uinfo* DUI = nullptr;
  int MaxFr = 1;
  uint64_t* DFront = nullptr;
  int* DRecCtr = nullptr;      // KRecord7's work counter
  uint32_t* DNFu = nullptr;    // frames per depth of each unit, depth-major (KEncode5)
  int NFuDepths = 0;           // the trees' largest height (depths with internal nodes)

  bool SetupUnitInfo()
  {
    const plan_desc& D = Plan.Desc;
    std::vector<uinfo> UI(std::max(1, D.NUnits));
    MaxFr = 1;
    for (const tree_desc& T : Plan.Trees)
      for (int Dp = 0; Dp < T.Height; ++Dp)
        MaxFr = std::max(MaxFr, T.NLeaves / T.NodeLeaves[Dp]);
    for (const chunk_desc& Cd : Plan.Chunks)
    {
      const level_desc& Lv = D.Levels[Cd.Level];
      const subband_desc& S = Plan.Subbands[Cd.Sub];
      const tree_desc& T = Plan.Trees[S.Tree];
      for (int Bk = 0; Bk < Cd.NUnits; ++Bk)
      {
        const int Bx = Bk % Lv.NB[0], By = (Bk / Lv.NB[0]) % Lv.NB[1], Bz = Bk / (Lv.NB[0] * Lv.NB[1]);
        const int O[3] = { Bx * D.BrickD[0], By * D.BrickD[1], Bz * D.BrickD[2] };
        uint32_t Sb = 0;
        bool Full = true;
        for (int A = 0; A < 3; ++A)
        {
          const int Valid = std::min(D.BrickD[A], Lv.D[A] - O[A]);
          const int V = Valid <= S.From[A] ? 0 : std::min(S.Dims[A], (Valid - S.From[A] + S.Strd[A] - 1) / S.Strd[A]);
          Sb |= uint32_t(V) << (10 * A);
          Full = Full && V == S.Dims[A];
        }
        uinfo& U = UI[Cd.UnitBase + Bk];
        U.NodeOff = Cd.NodeBase + int64_t(Bk) * T.VStride;
        U.Tree = S.Tree;
        U.Sb = Sb | (Full ? 1u << 30 : 0u);
      }
    }
    if (!Upload(&DUI, UI))
      return false;
    return true;
  }
  void FreeBfs()
  {
    cudaFree(DUI); cudaFree(DFront);
    DUI = nullptr; DFront = nullptr;
  }
  bool FrontAlloc()
  {
    if (!DFront)
      CK(cudaMalloc(&DFront, 2 * size_t(Plan.Desc.NUnits) * MaxFr * 8 + 64));
    return true;
  }
  bfs_args BfsArgs() const
  {
    bfs_args B = {};
    B.UI = DUI;
    B.Exps = DExps;
    B.V = DV;
    B.LeafPos = DLeafPos;
    B.Trees = DTrees;
    B.NTrees = int(Plan.Trees.size());
    B.NU = Plan.Desc.NUnits;
    return B;
  }

  /* Compress7: the side stream (the carried tails, the exponent table and the stored tails) while S codes the
  records, the model and the symbols */
  cudaStream_t SMove = nullptr;
  cudaEvent_t EvMove = nullptr;
  bool MoveInit()
  {
    if (SMove)
      return true;
    if (cudaStreamCreateWithFlags(&SMove, cudaStreamNonBlocking) != cudaSuccess)
    {
      SMove = nullptr;
      return false;
    }
    cudaEventCreateWithFlags(&EvMove, cudaEventDisableTiming);
    return true;
  }
  /* the model bytes of a stream copied to pinned memory on S (Decompress7 parses them while the exponent table
  decodes) */
  uint8_t* HPinM = nullptr;
  size_t HPinMCap = 0;
  cudaEvent_t EvM = nullptr;
  bool CopyModel(const uint8_t* DM, size_t Bytes, cudaStream_t S)
  {
    if (Bytes > HPinMCap)
    {
      if (HPinM)
        cudaFreeHost(HPinM);
      HPinMCap = Bytes + (64 << 10);
      if (cudaMallocHost(&HPinM, HPinMCap) != cudaSuccess)
      {
        HPinM = nullptr;
        HPinMCap = 0;
        Err = "pinned allocation failed";
        return false;
      }
    }
    if (!EvM)
      CK(cudaEventCreateWithFlags(&EvM, cudaEventDisableTiming));
    if (Bytes)
      CK(cudaMemcpyAsync(HPinM, DM, Bytes, cudaMemcpyDeviceToHost, S));
    CK(cudaEventRecord(EvM, S));
    return true;
  }
  /* the encoder's state resets (independent of the value range): enqueued by Compress before it waits for KMinMax */
  bool PreSetDone = false;
  bool UnitsOnly = false; // (progressive v1.2 encoding: the units only)

  /* ---------------- progressive (v1.2) encoding: units on the device, then the CPU format's plane streams ---------------- */
  bool V12Stats(const void* DIn, const int Dims[3], bool F64, double* Lo, double* Hi, double* Mean, cudaStream_t S)
  {
    const int64_t N = int64_t(Dims[0]) * Dims[1] * Dims[2];
    const int NB = 512;
    double* DSt = nullptr;
    CK(cudaMalloc(&DSt, size_t(NB) * 4 * 8));
    if (F64)
      KStats12<double><<<NB, 256, 0, S>>>((const double*)DIn, N, DSt);
    else
      KStats12<float><<<NB, 256, 0, S>>>((const float*)DIn, N, DSt);
    std::vector<double> H(size_t(NB) * 4);
    CK(cudaMemcpyAsync(H.data(), DSt, H.size() * 8, cudaMemcpyDeviceToHost, S));
    CK(cudaStreamSynchronize(S));
    cudaFree(DSt);
    double L = 1e300, Hh = -1e300, Sum = 0, Ns = 0;
    for (int B = 0; B < NB; ++B)
    {
      L = std::min(L, H[size_t(B) * 4]);
      Hh = std::max(Hh, H[size_t(B) * 4 + 1]);
      Sum += H[size_t(B) * 4 + 2];
      Ns += H[size_t(B) * 4 + 3];
    }
    *Lo = L;
    *Hi = Hh;
    *Mean = Ns > 0 ? Sum / Ns : 0.0;
    return true;
  }
  bool V12Units(const void* DIn, const int Dims[3], bool F64, int SepAxes, int NLevels, int SepBrick, double Tolerance,
                int Cut, double Center, double Lo, double Hi, bool F32, cudaStream_t S)
  {
    if (!SetupPlan(Dims, F64, SepAxes, NLevels, SepBrick))
      return false;
    const plan_desc& D = Plan.Desc;
    Hdr = stream_header();
    for (int A = 0; A < 3; ++A)
      Hdr.Dims[A] = D.Dims[A];
    Hdr.F64Input = D.F64Input;
    Hdr.Min = Lo;
    Hdr.Max = Hi;
    Hdr.Center = Center;
    Hdr.F32Transform = F32 ? 1 : 0;
    Hdr.SepAxes = PlanSep;
    Hdr.NLevels = PlanLevels;
    Hdr.Cut = Cut;
    Hdr.Rounding64 = D.Rounding64;
    Hdr.RecOffset = D.RecOffset;
    Hdr.Tolerance = Tolerance;
    Hdr.NUnits = D.NUnits;
    Hdr.NChunks = D.NChunks;
    PreSetDone = false;
    UnitsOnly = true;
    CK(cudaMemsetAsync(DError, 0, 4, S));
    const bool Ok = F32 ? EncodeT<float>(DIn, Tolerance, S) : UseDf64() ? EncodeT<df64>(DIn, Tolerance, S)
                                                                       : EncodeT<double>(DIn, Tolerance, S);
    UnitsOnly = false;
    if (!Ok)
      return false;
    int He = 0;
    CK(cudaMemcpyAsync(&He, DError, 4, cudaMemcpyDeviceToHost, S));
    CK(cudaStreamSynchronize(S));
    if (He)
    {
      Err = He == 2 ? "scratch overflow" : "more than 32 bit planes in a unit (not supported yet)";
      return false;
    }
    if (!DUI && !SetupUnitInfo())
      return false;
    return true;
  }
  /* shared memory of KCode12 for the plan's largest tree */
  size_t V12Smem() const
  {
    int NL = 1, NI = 1;
    for (const tree_desc& T : Plan.Trees)
    {
      NL = std::max(NL, T.NLeaves);
      NI = std::max(NI, T.Height > 0 ? T.NodeBase[T.Height] : 0);
    }
    const size_t Stage = (size_t(56) * NI + 64) / 32 + 2;
    return size_t(NL) * 4 + (size_t(NL) / 32 + 1) * 4 + size_t(NI) * 4 + 16 + Stage * 4;
  }
  v12_args V12Args() const
  {
    v12_args A = {};
    A.UI = DUI;
    A.Exps = DExps;
    A.V = DV;
    A.LeafPos = DLeafPos;
    A.Trees = DTrees;
    A.Scratch = DScratch;
    A.UnitBase = DUnitBase;
    A.NU = Plan.Desc.NUnits;
    A.Cut = Hdr.Cut;
    return A;
  }
  bool V12Count(const uint8_t* SampleH, int JR, int Signs, uint32_t* Cnt, cudaStream_t S)
  {
    const int NU = Plan.Desc.NUnits;
    for (const tree_desc& T : Plan.Trees)
      if (T.NLeaves > 4096 || (T.Height > 0 && T.NodeBase[T.Height] > v12::MaxNI))
      {
        Err = "v1.2 encoding: a tree too large for KCode12";
        return false;
      }
    uint8_t* DS = nullptr;
    unsigned* DC = nullptr;
    const size_t NC = size_t(2) * v12::NCtxAll * v12::NSym;
    CK(cudaMalloc(&DS, size_t(std::max(NU, 1))));
    CK(cudaMalloc(&DC, NC * 4));
    CK(cudaMemcpyAsync(DS, SampleH, size_t(NU), cudaMemcpyHostToDevice, S));
    CK(cudaMemsetAsync(DC, 0, NC * 4, S));
    v12_args A = V12Args();
    A.SampleH = DS;
    A.Cnt = DC;
    A.CountJR = JR;
    A.CountSigns = Signs;
    const size_t Sm = V12Smem();
    CK(cudaFuncSetAttribute(KCode12<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
    if (NU)
      KCode12<0><<<unsigned(NU), 128, Sm, S>>>(A);
    CK(cudaGetLastError());
    CK(cudaMemcpyAsync(Cnt, DC, NC * 4, cudaMemcpyDeviceToHost, S));
    CK(cudaStreamSynchronize(S));
    cudaFree(DS);
    cudaFree(DC);
    return true;
  }
  bool V12Code(const uint8_t* Has, const uint8_t* Len, const uint16_t* Code, int AnySign, int JointRef, const uint8_t* ULevel,
               const uint8_t* USb, const uint64_t* UBrick, const int* Order, std::vector<uint8_t>* Rec,
               std::vector<uint64_t>* Off, cudaStream_t S)
  {
    const int NU = Plan.Desc.NUnits;
    /* the internal nodes of each tree in preorder */
    std::vector<uint16_t> Pre;
    std::vector<int> PreBase;
    for (const tree_desc& T : Plan.Trees)
    {
      PreBase.push_back(int(Pre.size()));
      if (T.Height == 0)
        continue;
      std::vector<std::pair<int, int>> Stk(1, { 0, 0 });
      while (!Stk.empty())
      {
        const std::pair<int, int> Nd = Stk.back();
        Stk.pop_back();
        Pre.push_back(uint16_t(T.NodeBase[Nd.first] + Nd.second));
        if (Nd.first + 1 < T.Height)
          for (int C = T.NChildren[Nd.first] - 1; C >= 0; --C)
            Stk.push_back({ Nd.first + 1, Nd.second * T.NChildren[Nd.first] + C });
      }
    }
    Pre.push_back(0);
    const size_t NC = size_t(v12::NCtxAll) * v12::NSym;
    uint8_t *DHas = nullptr, *DLen = nullptr, *DUL = nullptr, *DUS = nullptr, *DRec = nullptr;
    uint16_t *DCode = nullptr, *DPre = nullptr;
    uint64_t *DUB = nullptr, *DOff = nullptr;
    uint32_t* DBits = nullptr;
    int* DPB = nullptr;
    const size_t NUs = size_t(std::max(NU, 1));
    CK(cudaMalloc(&DHas, v12::NCtxAll));
    CK(cudaMalloc(&DLen, NC));
    CK(cudaMalloc(&DCode, NC * 2));
    CK(cudaMalloc(&DUL, NUs));
    CK(cudaMalloc(&DUS, NUs));
    CK(cudaMalloc(&DUB, NUs * 8));
    CK(cudaMalloc(&DOff, NUs * 8));
    CK(cudaMalloc(&DBits, NUs * 32 * 4));
    CK(cudaMalloc(&DPre, Pre.size() * 2));
    CK(cudaMalloc(&DPB, PreBase.size() * 4));
    CK(cudaMemcpyAsync(DHas, Has, v12::NCtxAll, cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DLen, Len, NC, cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DCode, Code, NC * 2, cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DUL, ULevel, size_t(NU), cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DUS, USb, size_t(NU), cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DUB, UBrick, size_t(NU) * 8, cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DPre, Pre.data(), Pre.size() * 2, cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DPB, PreBase.data(), PreBase.size() * 4, cudaMemcpyHostToDevice, S));
    CK(cudaMemsetAsync(DBits, 0, NUs * 32 * 4, S));
    v12_args A = V12Args();
    A.Pre = DPre;
    A.PreBase = DPB;
    A.Has = DHas;
    A.Len = DLen;
    A.Code = DCode;
    A.AnySign = AnySign;
    A.JointRef = JointRef;
    A.Bits = DBits;
    A.ULevel = DUL;
    A.USb = DUS;
    A.UBrick = DUB;
    const size_t Sm = V12Smem();
    CK(cudaFuncSetAttribute(KCode12<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
    CK(cudaFuncSetAttribute(KCode12<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
    if (NU)
      KCode12<1><<<unsigned(NU), 128, Sm, S>>>(A);
    CK(cudaGetLastError());
    std::vector<uint32_t> Bits(NUs * 32);
    std::vector<uint8_t> Ex(NUs);
    CK(cudaMemcpyAsync(Bits.data(), DBits, Bits.size() * 4, cudaMemcpyDeviceToHost, S));
    CK(cudaMemcpyAsync(Ex.data(), DExps, size_t(NU), cudaMemcpyDeviceToHost, S));
    CK(cudaStreamSynchronize(S));
    /* the records in the given order: 15 bytes, then per group (u32 bits, bytes) */
    std::vector<uint64_t> RecOff(NUs, 0);
    Off->assign(size_t(NU) + 1, 0);
    uint64_t O = 0;
    for (int K = 0; K < NU; ++K)
    {
      const int U = Order[K];
      RecOff[size_t(U)] = O;
      (*Off)[size_t(K)] = O;
      uint64_t Sz = 15;
      const int E = Ex[size_t(U)];
      for (int G = 0; G < E; ++G)
        Sz += 4 + (uint64_t(Bits[size_t(U) * 32 + G]) + 7) / 8;
      O += Sz;
    }
    (*Off)[size_t(NU)] = O;
    CK(cudaMalloc(&DRec, size_t(O) + 16));
    CK(cudaMemcpyAsync(DOff, RecOff.data(), NUs * 8, cudaMemcpyHostToDevice, S));
    A.RecOff = DOff;
    A.Rec = DRec;
    if (NU)
      KCode12<2><<<unsigned(NU), 128, Sm, S>>>(A);
    CK(cudaGetLastError());
    Rec->resize(size_t(O));
    CK(cudaMemcpyAsync(Rec->data(), DRec, size_t(O), cudaMemcpyDeviceToHost, S));
    CK(cudaStreamSynchronize(S));
    cudaFree(DHas); cudaFree(DLen); cudaFree(DCode); cudaFree(DUL); cudaFree(DUS); cudaFree(DUB); cudaFree(DOff);
    cudaFree(DBits); cudaFree(DPre); cudaFree(DPB); cudaFree(DRec);
    return true;
  }
  /* ---------------- progressive (v1.2) decoding ---------------- */
  bool V12Dec = false; // DecodeFused: the level arrays are written (KDecode12)
  uint8_t* V12Pinned = nullptr; // the chunks on the host (pinned, reused)
  size_t V12PinnedBytes = 0;
  uint8_t* V12DBytes = nullptr; // ... on the device
  size_t V12DBytesCap = 0;
  uint8_t* V12HostBuffer(size_t N)
  {
    if (N > V12PinnedBytes)
    {
      cudaFreeHost(V12Pinned);
      V12Pinned = nullptr;
      V12PinnedBytes = 0;
      const size_t Cap = N + N / 4;
      if (cudaHostAlloc((void**)&V12Pinned, Cap, cudaHostAllocDefault) != cudaSuccess)
        return nullptr;
      V12PinnedBytes = Cap;
    }
    return V12Pinned;
  }
  template <typename T> bool V12Up(T** D, const T* H, size_t N, cudaStream_t S)
  {
    CK(cudaMalloc(D, std::max<size_t>(N, 1) * sizeof(T)));
    if (N)
      CK(cudaMemcpyAsync(*D, H, N * sizeof(T), cudaMemcpyHostToDevice, S));
    return true;
  }
  bool V12Decode(const v12_dec_desc& J, void* DOut, cudaStream_t S)
  {
    if (!SetupPlan(J.Dims, J.F64, J.SepAxes, J.NLevels, J.SepBrick))
      return false;
    const plan_desc& D = Plan.Desc;
    if (D.NLevels != J.NLevels || D.BrickD[0] != J.BrickDims[0] || D.BrickD[1] != J.BrickDims[1] ||
        D.BrickD[2] != J.BrickDims[2] || (D.SepAxes && D.SepPasses != J.SepPasses))
    {
      Err = "v1.2 decoding: the GPU layout differs from the file's (levels, brick size or separable passes)";
      return false;
    }
    Hdr = stream_header();
    for (int A = 0; A < 3; ++A)
      Hdr.Dims[A] = D.Dims[A];
    Hdr.F64Input = D.F64Input;
    Hdr.Center = J.Center;
    Hdr.F32Transform = J.F32 ? 1 : 0;
    Hdr.SepAxes = PlanSep;
    Hdr.NLevels = PlanLevels;
    Hdr.Rounding64 = J.Rounding64;
    Hdr.RecOffset = J.RecOffset;
    Hdr.NUnits = D.NUnits;
    Hdr.NChunks = D.NChunks;
    /* per tree: the internal nodes in preorder (D12ItemDesc) */
    std::vector<uint64_t> ItemD;
    std::vector<int> ItemB;
    int MaxNI = 1;
    for (const tree_desc& T : Plan.Trees)
    {
      ItemB.push_back(int(ItemD.size()));
      if (T.Height == 0)
        continue;
      const int H = T.Height, NI = T.NodeBase[H];
      MaxNI = std::max(MaxNI, NI);
      int Sz[MaxDepth + 1] = {}; // items in the subtree of a node of depth d
      Sz[H - 1] = 1;
      for (int D = H - 2; D >= 0; --D)
        Sz[D] = 1 + T.NChildren[D] * Sz[D + 1];
      if (NI > 65535 || Sz[0] != NI)
      {
        Err = "v1.2 decoding: an unexpected tree";
        return false;
      }
      std::vector<std::pair<int, int>> Stk(1, { 0, 0 });
      while (!Stk.empty())
      {
        const std::pair<int, int> Nd = Stk.back();
        Stk.pop_back();
        const int D = Nd.first, Nc = T.NChildren[D];
        ItemD.push_back(D12ItemDesc(Nd.second, D, Nc, D + 1 < H ? Sz[D + 1] : 0, D + 1 < H ? T.NodeLeaves[D + 1] : 1));
        if (D + 1 < H)
          for (int C = Nc - 1; C >= 0; --C)
            Stk.push_back({ D + 1, Nd.second * Nc + C });
      }
    }
    ItemD.push_back(0);
    /* the tasks by key span: 32 or 64 keys (one or two per lane) */
    std::vector<int> T1, T2;
    int MaxTB = 1;
    for (int T = 0; T < J.NTasks; ++T)
    {
      MaxTB = std::max(MaxTB, J.TaskUnit0[T + 1] - J.TaskUnit0[T]);
      const int Span = J.TaskKeyHi[T] - J.TaskKeyLo[T] + 1;
      if (Span <= 32)
        T1.push_back(T);
      else if (Span <= 64)
        T2.push_back(T);
      else
      {
        Err = "v1.2 decoding: a brick spans more than 64 bit planes";
        return false;
      }
    }
    int R = 64;
    while (R < MaxNI + 64 + 1)
      R *= 2;
    /* uploads */
    uint8_t *DBytes = nullptr, *DHas = nullptr, *DMaxLen = nullptr;
    int8_t *DUL = nullptr, *DUS = nullptr;
    int *DB3 = nullptr, *DTU = nullptr, *DTK = nullptr, *DT1 = nullptr, *DT2 = nullptr, *DPB = nullptr, *DErr = nullptr;
    uint16_t *DUV = nullptr, *DTab = nullptr;
    int16_t *DKH = nullptr, *DKL = nullptr;
    uint64_t* DKO = nullptr;
    int64_t* DKB = nullptr;
    uint32_t* DTabOff = nullptr;
    uint64_t* DItemD = nullptr;
    d12_unit* DUnits = nullptr;
    auto FreeAll = [&]() {
      cudaFree(DHas); cudaFree(DMaxLen); cudaFree(DUL); cudaFree(DUS); cudaFree(DB3); cudaFree(DTU);
      cudaFree(DTK); cudaFree(DT1); cudaFree(DT2); cudaFree(DPB); cudaFree(DErr); cudaFree(DUV); cudaFree(DTab);
      cudaFree(DKH); cudaFree(DKL); cudaFree(DKO); cudaFree(DKB); cudaFree(DTabOff); cudaFree(DItemD);
      cudaFree(DUnits);
    };
    const size_t NU = size_t(J.NUnits), NT = size_t(J.NTasks), NK = size_t(J.NKeys);
    if (J.NBytes > V12DBytesCap)
    { // (reused)
      cudaFree(V12DBytes);
      V12DBytesCap = J.NBytes + J.NBytes / 4;
      CK(cudaMalloc(&V12DBytes, V12DBytesCap));
    }
    CK(cudaMemcpyAsync(V12DBytes, J.Bytes, J.NBytes, cudaMemcpyHostToDevice, S));
    DBytes = V12DBytes;
    const bool Up = V12Up(&DHas, J.Has, size_t(v12::NCtxAll), S) &&
                    V12Up(&DMaxLen, J.MaxLen, size_t(v12::NCtxAll), S) && V12Up(&DTabOff, J.TabOff, size_t(v12::NCtxAll), S) &&
                    V12Up(&DTab, J.Tab, J.NTab, S) && V12Up(&DUL, J.ULevel, NU, S) && V12Up(&DUS, J.USb, NU, S) &&
                    V12Up(&DB3, J.UBrick3, 3 * NU, S) && V12Up(&DUV, J.UV, NU, S) && V12Up(&DTU, J.TaskUnit0, NT + 1, S) &&
                    V12Up(&DKH, J.TaskKeyHi, NT, S) && V12Up(&DKL, J.TaskKeyLo, NT, S) && V12Up(&DTK, J.TaskKey0, NT + 1, S) &&
                    V12Up(&DKO, J.KeyOff, NK, S) && V12Up(&DKB, J.KeyBit, NK, S) && V12Up(&DT1, T1.data(), T1.size(), S) &&
                    V12Up(&DT2, T2.data(), T2.size(), S) && V12Up(&DItemD, ItemD.data(), ItemD.size(), S) &&
                    V12Up(&DPB, ItemB.data(), ItemB.size(), S);
    if (!Up)
    {
      FreeAll();
      return false;
    }
    CK(cudaMalloc(&DUnits, std::max<size_t>(NU, 1) * sizeof(d12_unit)));
    CK(cudaMalloc(&DErr, 4));
    CK(cudaMemsetAsync(DErr, 0, 4, S));
    /* the units' geometry */
    d12_geo_args G = {};
    G.Tb = Tables();
    for (int L = 0; L < D.NLevels; ++L)
      G.La[L] = LevelArgs(L);
    G.NLevels = D.NLevels;
    G.NU = int(NU);
    G.ULevel = DUL;
    G.USb = DUS;
    G.UBrick3 = DB3;
    G.UV = DUV;
    G.Out = DUnits;
    G.Error = DErr;
    if (NU)
      KGeo12<<<unsigned((NU + 127) / 128), 128, 0, S>>>(G);
    CK(cudaGetLastError());
    const bool Ok = J.F32 ? V12DecodeT<float>(J, DOut, S, DUnits, DTU, DKH, DKL, DTK, DKO, DKB, DBytes, DHas, DMaxLen,
                                                DTabOff, DTab, DItemD, DPB, DT1, int(T1.size()), DT2, int(T2.size()),
                                                MaxNI, R, MaxTB)
                  : UseDf64()
                    ? V12DecodeT<df64>(J, DOut, S, DUnits, DTU, DKH, DKL, DTK, DKO, DKB, DBytes, DHas, DMaxLen, DTabOff,
                                       DTab, DItemD, DPB, DT1, int(T1.size()), DT2, int(T2.size()), MaxNI, R, MaxTB)
                    : V12DecodeT<double>(J, DOut, S, DUnits, DTU, DKH, DKL, DTK, DKO, DKB, DBytes, DHas, DMaxLen,
                                         DTabOff, DTab, DItemD, DPB, DT1, int(T1.size()), DT2, int(T2.size()), MaxNI,
                                         R, MaxTB);
    int He = 0;
    cudaMemcpyAsync(&He, DErr, 4, cudaMemcpyDeviceToHost, S);
    cudaStreamSynchronize(S);
    FreeAll();
    if (Ok && He)
    {
      Err = "v1.2 decoding: a unit outside the GPU layout";
      return false;
    }
    return Ok;
  }
  template <typename Real>
  bool V12DecodeT(const v12_dec_desc& J, void* DOut, cudaStream_t S, const d12_unit* DUnits, const int* DTU,
                  const int16_t* DKH, const int16_t* DKL, const int* DTK, const uint64_t* DKO, const int64_t* DKB,
                  const uint8_t* DBytes, const uint8_t* DHas, const uint8_t* DMaxLen, const uint32_t* DTabOff,
                  const uint16_t* DTab, const uint64_t* DItemD, const int* DPB, const int* DT1, int N1, const int* DT2,
                  int N2, int MaxNI, int R, int MaxTB)
  {
    const plan_desc& D = Plan.Desc;
    static const bool Prof = getenv("IDX2GPU_V12PROF") != nullptr;
    cudaEvent_t Ev[4] = {};
    if (Prof)
    {
      for (int K = 0; K < 4; ++K)
        cudaEventCreate(&Ev[K]);
      cudaEventRecord(Ev[0], S);
    }
    const int Lo = std::max(0, std::min(J.OutLevel, D.NLevels - 1)); // (the finer levels are not decoded)
    for (int L = 0; L < D.NLevels; ++L)
    { // (units without data stay zero)
      const int* LD = D.Levels[L].D;
      if (L >= Lo)
        CK(cudaMemsetAsync(Levels[L], 0, size_t(LD[0]) * LD[1] * LD[2] * sizeof(Real), S));
      LvDense[L] = false;
    }
    d12_args A = {};
    A.Bytes = DBytes;
    A.NBytes = std::max<size_t>(J.NBytes, 16);
    A.TaskUnit0 = DTU;
    A.KeyHi = DKH;
    A.KeyLo = DKL;
    A.TaskKey0 = DTK;
    A.KeyOff = DKO;
    A.KeyBit = DKB;
    A.Units = DUnits;
    A.Trees = DTrees;
    A.LeafPos = DLeafPos;
    A.ItemD = DItemD;
    A.ItemBase = DPB;
    A.Has = DHas;
    A.MaxLen = DMaxLen;
    A.TabOff = DTabOff;
    A.Tab = DTab;
    A.AnySign = J.AnySign;
    A.JointRef = J.JointRef;
    A.MinBitPlane = J.MinBitPlane;
    A.CutDec = J.CutDec;
    A.MaxNI = MaxNI;
    A.R = R;
    A.MaxTB = MaxTB;
    A.RecOffset = J.RecOffset;
    A.Rounding = J.Rounding64 / 64.0;
    A.Weights = DWeights;
    A.InvWeightsF = DInvWeightsF;
    A.InvWeightsD = DInvWeightsD;
    for (int L = 0; L < D.NLevels; ++L)
      A.Levels[L] = Levels[L];
    if (Prof)
      cudaEventRecord(Ev[1], S);
    if (N1)
    {
      A.Tasks = DT1;
      A.NTasks = N1;
      A.PerWarp = D12WarpSmem(MaxTB, R, 1);
      const size_t Sm = 4096 + 4 * size_t(A.PerWarp);
      CK(cudaFuncSetAttribute(KDecode12<Real, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
      KDecode12<Real, 1><<<unsigned((N1 + 3) / 4), 128, Sm, S>>>(A);
      CK(cudaGetLastError());
    }
    if (N2)
    {
      A.Tasks = DT2;
      A.NTasks = N2;
      A.PerWarp = D12WarpSmem(MaxTB, R, 2);
      const size_t Sm = 4096 + 4 * size_t(A.PerWarp);
      CK(cudaFuncSetAttribute(KDecode12<Real, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
      KDecode12<Real, 2><<<unsigned((N2 + 3) / 4), 128, Sm, S>>>(A);
      CK(cudaGetLastError());
    }
    if (const char* Dump = getenv("IDX2GPU_DUMP_LEVELS"))
    { // debug: the decoded coefficients of each level
      for (int L = Lo; L < D.NLevels; ++L)
      {
        const int* LD = D.Levels[L].D;
        const size_t Nl = size_t(LD[0]) * LD[1] * LD[2];
        std::vector<Real> Hb(Nl);
        cudaMemcpyAsync(Hb.data(), Levels[L], Nl * sizeof(Real), cudaMemcpyDeviceToHost, S);
        cudaStreamSynchronize(S);
        std::string Fn = std::string(Dump) + ".dec." + std::to_string(L) + ".raw";
        if (FILE* Fo = fopen(Fn.c_str(), "wb"))
        {
          fwrite(Hb.data(), sizeof(Real), Nl, Fo);
          fclose(Fo);
        }
      }
    }
    if (Prof)
      cudaEventRecord(Ev[2], S);
    V12Dec = true;
    dec_in In = {};
    out_grid G;
    G.Level = J.OutLevel;
    for (int K = 0; K < 3; ++K)
    {
      G.From[K] = J.OutFrom[K];
      G.Dims[K] = J.OutDims[K];
      G.Strd[K] = J.OutStrd[K];
    }
    const bool Ok = DecodeFused<Real>(DOut, S, In, &G);
    V12Dec = false;
    if (Prof)
    {
      cudaEventRecord(Ev[3], S);
      cudaEventSynchronize(Ev[3]);
      float T[3];
      for (int K = 0; K < 3; ++K)
        cudaEventElapsedTime(&T[K], Ev[K], Ev[K + 1]);
      fprintf(stderr, "v12dec: memset %.3f ms, KDecode12 %.3f ms (%d + %d tasks, R %d, max NI %d), inverse %.3f ms\n",
              T[0], T[1], N1, N2, R, MaxNI, T[2]);
      for (int K = 0; K < 4; ++K)
        cudaEventDestroy(Ev[K]);
    }
    return Ok;
  }
  void PreSetup(cudaStream_t S)
  {
    const plan_desc& D = Plan.Desc;
    if (!DNonEmpty)
      cudaMalloc(&DNonEmpty, MaxLevels * 4);
    if (!DNFu)
    { // per-unit frame counts by depth (zero for the units KEncode5 leaves empty)
      NFuDepths = 1;
      for (const tree_desc& T : Plan.Trees)
        NFuDepths = std::max(NFuDepths, T.Height);
      cudaMalloc(&DNFu, size_t(std::max(D.NUnits, 1)) * NFuDepths * 4);
    }
    const int64_t NN = int64_t(std::max(D.NUnits, 1)) * NFuDepths;
    KReset<<<unsigned(std::min<int64_t>(512, (NN + 255) / 256)), 256, 0, S>>>(DCursor, DError, DNonEmpty, MaxLevels, DNFu,
                                                                            NN);
    PreSetDone = true;
  }
  template <typename Real> bool EncodeT(const void* DIn, double Tol, cudaStream_t S)
  {
    EncOut.V7 = !UnitsOnly; // (v1.2 encoding: the units only)
    if (!PreSetDone)
      PreSetup(S);
    PreSetDone = false;
    EncOut.Exps = DExps;
    EncOut.Sizes = DSizes;
    EncOut.UnitBase = DUnitBase;
    EncOut.Scratch = DScratch;
    EncOut.Cursor = DCursor;
    EncOut.ScratchBits = ScratchBits;
    EncOut.Error = DError;
    return EncodeFused<Real>(DIn, S);
  }

  /* ---------------- stream v7 (decoder) ---------------- */
  int* DOrd7 = nullptr;           // v7 unit -> plan unit (per plan)
  uint64_t* DCodeW7D = nullptr; // decoder: the code weights (NormCodes)
  uint32_t *DNEFlag7 = nullptr, *DNEPre7 = nullptr; // decoder: the non-empty units (flags, prefix, list)
  int* DNEList7 = nullptr;
  void* DCubD7 = nullptr;
  size_t CubD7Bytes = 0;
  uint8_t* HPin7 = nullptr;       // staging: the decoding tables and the warp directory (one upload)
  size_t HPin7Cap = 0;
  uint8_t* DTabs7 = nullptr;
  size_t DTabs7Cap = 0;
  cudaEvent_t EvPin7 = nullptr;
  dec7_tabs DecTabs7 = {};
  int SmBfs7 = 0;
  /* per plan (with DOrd7): per v7 position its Full flag, the allowed warp starts (brick starts; column starts in
  column order), the levels' first positions and their first cut, the key bases (constant); a bound on the frames */
  uint8_t* DFull7 = nullptr;
  int *DCuts7 = nullptr, *DLvStart7 = nullptr, *DLvCut7 = nullptr, *DKBase7 = nullptr, *DFullPre7 = nullptr;
  int NLv7 = 0, NCuts7 = 0;
  uint64_t FramesMax7 = 0;
  idx2v7::layout Ly7; // (per plan, host) the v7 layout: the units' bricks for parts
  void FreeV7Plan()
  {
    Ly7 = idx2v7::layout();
    cudaFree(DOrd7); cudaFree(DFull7); cudaFree(DCuts7); cudaFree(DLvStart7); cudaFree(DLvCut7); cudaFree(DFullPre7);
    cudaFree(DNEFlag7); cudaFree(DNEPre7); cudaFree(DNEList7); cudaFree(DCubD7);
    DNEFlag7 = nullptr; DNEPre7 = nullptr; DNEList7 = nullptr; DCubD7 = nullptr; CubD7Bytes = 0;
    DOrd7 = nullptr; DFull7 = nullptr; DCuts7 = nullptr; DLvStart7 = nullptr; DLvCut7 = nullptr; DFullPre7 = nullptr;
    FreeEnc7();
  }
  bool SetupV7Plan(const stream_header& Hd)
  {
    if (DOrd7)
      return true;
    idx2v7::layout Ly;
    const int NU = Plan.Desc.NUnits;
    if (!idx2v7::BuildLayout(Hd.Dims, Hd.F64Input != 0, Hd.SepAxes, Hd.NLevels, Hd.Reserved6[1], &Ly) ||
        Ly.Plan.Desc.NUnits != NU)
    {
      Err = "v7 layout failed";
      return false;
    }
    std::vector<uint8_t> Full(static_cast<size_t>(NU));
    std::vector<int> Cuts;
    /* warps start at any unit (a dense brick of a coarse level holds ~1000 steps: the warps must split bricks to
    balance; the CPU decoder takes a level whose warps do not start at its columns by its generic path) */
    for (int I = 0; I < NU; ++I)
    {
      Full[size_t(I)] = Ly.U[size_t(Ly.Ord[size_t(I)])].Full ? 1 : 0;
      Cuts.push_back(I);
    }
    const std::vector<int> Ls = idx2v7::LevelStarts(Ly);
    NLv7 = int(Ls.size()) - 1;
    std::vector<int> Lc(Ls.size());
    for (size_t L = 0; L < Ls.size(); ++L)
      Lc[L] = int(std::lower_bound(Cuts.begin(), Cuts.end(), Ls[L]) - Cuts.begin());
    NCuts7 = int(Cuts.size());
    FramesMax7 = 0;
    for (const chunk_desc& Cd : Plan.Chunks)
    {
      const tree_desc& T = Plan.Trees[size_t(Plan.Subbands[size_t(Cd.Sub)].Tree)];
      FramesMax7 += uint64_t(Cd.NUnits) * uint64_t(T.NodeBase[T.Height]);
    }
    std::vector<int> FullPre(size_t(NU) + 1, 0);
    for (int I = 0; I < NU; ++I)
      FullPre[size_t(I) + 1] = FullPre[size_t(I)] + Full[size_t(I)];
    if (!Upload(&DOrd7, Ly.Ord) || !Upload(&DFull7, Full) || !Upload(&DCuts7, Cuts) || !Upload(&DLvStart7, Ls) ||
        !Upload(&DLvCut7, Lc) || !Upload(&DFullPre7, FullPre))
      return false;
    if (!DKBase7)
    {
      const idx2v7::key_tab& Kt = idx2v7::Keys();
      bool KbOk = Kt.NKeys == NKeys7;
      for (int H = 0; H < 4 && KbOk; ++H)
        for (int P = 0; P < idx2v7::NPsc && KbOk; ++P)
          KbOk = KeyBase7(H, P) == Kt.Base[size_t(idx2v7::CtxOf(H, P, 0))];
      if (!KbOk)
      {
        Err = "v7 key table mismatch";
        return false;
      }
      if (!Upload(&DKBase7, Kt.Base))
        return false;
    }
    Ly7 = std::move(Ly);
    return true;
  }
  /* ---------------- stream v7 (encoder) ---------------- */
  uint8_t* DE7 = nullptr;
  uint32_t *DTot7 = nullptr, *DCost7 = nullptr, *DTBw7 = nullptr, *DNFuE7 = nullptr, *DGS7 = nullptr, *DHist7 = nullptr;
  uint32_t *DFC7 = nullptr, *DNWords7 = nullptr, *DStates7 = nullptr, *DSWords7 = nullptr;
  uint64_t *DTailPre7 = nullptr, *DCostPre7 = nullptr, *DPayOff7 = nullptr, *DRec7 = nullptr, *DSegOff7 = nullptr;
  uint32_t* DTSegLen7 = nullptr; // the exponent table: per segment its bits (NSeg + 1)
  uint64_t* DTSegOff7 = nullptr;
  /* the model on the device: code weights, per key its code, per context its entry length / alphabet / previous used
  context / bit offset, the model's bytes */
  uint64_t* DCodeW7 = nullptr;
  uint8_t *DCodes7 = nullptr, *DAu7 = nullptr;
  uint32_t *DLen07 = nullptr, *DMBytes7 = nullptr;
  int* DPrevC7 = nullptr;
  uint64_t* DOffC7 = nullptr;
  static constexpr int MCapW7 = 40960; // (model words: <= 1920 contexts x ~560 bits)
  int *DWarpU7 = nullptr, *DEncPos7 = nullptr, *DCand7 = nullptr, *DNC7 = nullptr;
  int* DBigCnt7 = nullptr;      // (KRecord7's work items: [0] the count)
  uint64_t* DRecIt7 = nullptr;  // (KRecord7's work items: units, chunks of big units)
  size_t RecIt7Cap = 0;
  uint64_t* DCandT7 = nullptr;
  uint2* DFTab7 = nullptr;           // (the entries per frequency)
  cudaEvent_t EvCarry7 = nullptr;    // (the side stream's carried words: KRansEnc7 waits)
  lay7* DLay7 = nullptr;
  uint2* DETab7 = nullptr;
  uint8_t* DMBits7 = nullptr;
  uint16_t* DWords7 = nullptr;
  size_t Words7Cap = 0;
  void* DCub7 = nullptr;
  size_t Cub7Bytes = 0;
  void* DCub7b = nullptr; // (the side stream's scans)
  size_t Cub7bBytes = 0;
  uint8_t* HPinE7 = nullptr; // the histogram (D2H), the frequencies and the model bits (H2D), scalars
  int MaxW7 = 0;
  void FreeEnc7()
  {
    cudaFree(DE7); cudaFree(DTot7); cudaFree(DCost7); cudaFree(DTBw7); cudaFree(DNFuE7); cudaFree(DGS7);
    cudaFree(DFC7); cudaFree(DNWords7); cudaFree(DStates7); cudaFree(DSWords7); cudaFree(DTailPre7); cudaFree(DCostPre7);
    cudaFree(DPayOff7); cudaFree(DRec7); cudaFree(DSegOff7); cudaFree(DWarpU7); cudaFree(DEncPos7); cudaFree(DCand7); DCand7 = nullptr; cudaFree(DLay7);
    cudaFree(DNC7); DNC7 = nullptr; cudaFree(DCandT7); DCandT7 = nullptr; cudaFree(DFTab7); DFTab7 = nullptr;
    cudaFree(DBigCnt7); DBigCnt7 = nullptr; cudaFree(DRecIt7); DRecIt7 = nullptr; RecIt7Cap = 0;
    if (EvCarry7)
      cudaEventDestroy(EvCarry7);
    EvCarry7 = nullptr;
    cudaFree(DETab7); cudaFree(DMBits7); cudaFree(DWords7); cudaFree(DCub7); cudaFree(DCub7b); DCub7b = nullptr; cudaFree(DHist7);
    cudaFree(DTSegLen7); cudaFree(DTSegOff7); DTSegLen7 = nullptr; DTSegOff7 = nullptr;
    cudaFree(DCodeW7); cudaFree(DCodes7); cudaFree(DAu7); cudaFree(DLen07); cudaFree(DMBytes7); cudaFree(DPrevC7); cudaFree(DOffC7);
    DCodeW7 = nullptr; DCodes7 = DAu7 = nullptr; DLen07 = DMBytes7 = nullptr; DPrevC7 = nullptr; DOffC7 = nullptr;
    DE7 = nullptr; DTot7 = DCost7 = DTBw7 = DNFuE7 = DGS7 = DFC7 = DNWords7 = DStates7 = DSWords7 = DHist7 = nullptr;
    DTailPre7 = DCostPre7 = DPayOff7 = DRec7 = DSegOff7 = nullptr; DWarpU7 = DEncPos7 = nullptr; DLay7 = nullptr;
    DETab7 = nullptr; DMBits7 = nullptr; DWords7 = nullptr; Words7Cap = 0; DCub7 = nullptr; Cub7Bytes = 0;
  }
  bool SetupEnc7()
  {
    if (DE7)
      return true;
    const int NU = Plan.Desc.NUnits, ND = std::max(NFuDepths, 1);
    static int NSM = 0;
    if (!NSM)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, Dev);
      NSM = std::max(NSM, 1);
    }
    MaxW7 = 16 * NSM; // (the most warps: one wave of the decoder)
    const int NWm = MaxW7 + NLv7 + 1;
    CK(cudaMalloc(&DE7, size_t(NU) + 16));
    CK(cudaMalloc(&DTot7, (size_t(NU) + 1) * 4));
    CK(cudaMalloc(&DCost7, (size_t(NU) + 1) * 4));
    CK(cudaMalloc(&DTailPre7, (size_t(NU) + 1) * 8));
    CK(cudaMalloc(&DCostPre7, (size_t(NU) + 1) * 8));
    CK(cudaMalloc(&DWarpU7, size_t(NWm) * 4));
    CK(cudaMalloc(&DCand7, size_t(NWm) * 4));
    CK(cudaMalloc(&DCandT7, size_t(NWm) * 8));
    CK(cudaMalloc(&DNC7, 4));
    CK(cudaMalloc(&DBigCnt7, 16));
    CK(cudaMalloc(&DFTab7, size_t((1 << RansQ) + 1) * 8));
    K7FTab<<<unsigned(((1 << RansQ) + 1 + 255) / 256), 256>>>(DFTab7);
    CK(cudaGetLastError());
    CK(cudaEventCreateWithFlags(&EvCarry7, cudaEventDisableTiming));
    CK(cudaMalloc(&DTBw7, size_t(NWm) * 4));
    CK(cudaMalloc(&DPayOff7, size_t(NWm) * 8));
    CK(cudaMalloc(&DLay7, sizeof(lay7)));
    CK(cudaMalloc(&DEncPos7, size_t(NU) * 4));
    CK(cudaMalloc(&DNFuE7, size_t(NU) * ND * 4));
    CK(cudaMalloc(&DGS7, (size_t(NU) * ND + 1) * 4));
    CK(cudaMalloc(&DRec7, std::max<uint64_t>(FramesMax7, 1) * 8 + 64));
    CK(cudaMalloc(&DHist7, size_t(NKeys7) * 4));
    CK(cudaMalloc(&DFC7, size_t(NKeys7) * 4));
    CK(cudaMalloc(&DETab7, size_t(32768) * 8)); // (keys < NKeys7; key 0x7FFF: an absent child, the zero entry)
    CK(cudaMemset(DETab7, 0, size_t(32768) * 8));
    CK(cudaMalloc(&DMBits7, 1 << 20));
    CK(cudaMalloc(&DNWords7, size_t(NWm) * 4));
    CK(cudaMalloc(&DStates7, size_t(NWm) * 32 * 4));
    CK(cudaMalloc(&DSWords7, size_t(NWm) * 4));
    CK(cudaMalloc(&DSegOff7, size_t(NWm) * 8));
    {
      const int NSeg = (NU + SegUnits - 1) / SegUnits;
      CK(cudaMalloc(&DTSegLen7, (size_t(NSeg) + 1) * 4));
      CK(cudaMalloc(&DTSegOff7, (size_t(NSeg) + 1) * 8));
    }
    {
      const uint64_t* Cw = idx2v7::CodeWeights();
      CK(cudaMalloc(&DCodeW7, 128 * 8));
      CK(cudaMemcpy(DCodeW7, Cw, 128 * 8, cudaMemcpyHostToDevice));
      CK(cudaMalloc(&DCodes7, size_t(NKeys7)));
      CK(cudaMalloc(&DAu7, size_t(idx2v7::NCtx)));
      CK(cudaMalloc(&DLen07, size_t(idx2v7::NCtx) * 4));
      CK(cudaMalloc(&DPrevC7, size_t(idx2v7::NCtx) * 4));
      CK(cudaMalloc(&DOffC7, size_t(idx2v7::NCtx) * 8));
      CK(cudaMalloc(&DMBytes7, 4));
    }
    { /* the words: at most one per lane step (<= the children of the internal nodes), 2 per warp of slack */
      uint64_t Ls = 0;
      for (const chunk_desc& Cd : Plan.Chunks)
      {
        const tree_desc& T = Plan.Trees[size_t(Plan.Subbands[size_t(Cd.Sub)].Tree)];
        Ls += uint64_t(Cd.NUnits) * uint64_t(std::max(T.NNodes - 1, 0));
      }
      Words7Cap = Ls + 2 * uint64_t(NWm) + 64;
      CK(cudaMalloc(&DWords7, Words7Cap * 2));
    }
    size_t T1 = 0, T2 = 0, T3 = 0;
    {
      auto In = thrust::make_transform_iterator(thrust::counting_iterator<int>(0), ct_in{ nullptr, nullptr, nullptr, nullptr, NU });
      auto Out = thrust::make_transform_output_iterator(
        thrust::make_zip_iterator(thrust::make_tuple((uint64_t*)nullptr, (uint64_t*)nullptr)), ct_split{});
      cub::DeviceScan::ExclusiveScan(nullptr, T1, In, Out, ct_plus{}, ct_pair{ 0, 0 }, NU + 1);
    }
    cub::DeviceScan::InclusiveSum(nullptr, T2, (uint32_t*)nullptr, (uint32_t*)nullptr, NU * ND);
    const int NSeg = (NU + SegUnits - 1) / SegUnits;
    cub::DeviceScan::ExclusiveScan(nullptr, T3, (uint32_t*)nullptr, (uint64_t*)nullptr, cuda::std::plus<>{}, uint64_t(0), NSeg + 1);
    Cub7Bytes = std::max(T1, std::max(T2, T3));
    CK(cudaMalloc(&DCub7, Cub7Bytes));
    Cub7bBytes = T3;
    CK(cudaMalloc(&DCub7b, std::max<size_t>(Cub7bBytes, 16)));
    CK(cudaMemset(DGS7, 0, 4));
    if (!HPinE7 && cudaMallocHost(&HPinE7, size_t(NKeys7) * 8 + (2 << 20)) != cudaSuccess)
    {
      HPinE7 = nullptr;
      Err = "pinned allocation failed";
      return false;
    }
    return true;
  }
  /* after EncodeT (KEncode5<Real, true>): the v7 stream into DOut; returns its size (0: error) */
  size_t Compress7(stream_header& Hd, cudaStream_t S, const uint8_t** DOutP)
  {
    static const bool HostT = getenv("IDX2GPU_HOSTT") != nullptr;
    const double T0 = HostT ? NowS() : 0;
    const plan_desc& D = Plan.Desc;
    const int NU = D.NUnits, ND = std::max(NFuDepths, 1), NSeg = (NU + SegUnits - 1) / SegUnits;
    Hd.Version = 7;
    Hd.Flags = idx2v7::StreamFlags; // (1 | full units first | state words in the directory)
    for (int K = 0; K < 7; ++K)
      Hd.Reserved6[K] = 0;
    Hd.Reserved6[1] = PlanSepBrick;
    if (!SetupV7Plan(Hd) || !SetupEnc7())
      return 0;
    const int NWm = MaxW7 + NLv7;
    constexpr int MinCost = 7200; // (lane steps per warp at least; smaller warps: +2..6% size)
    /* v7 order, scans */
    if (!DRecCtr)
      CK(cudaMalloc(&DRecCtr, 4));
    size_t Tb = Cub7Bytes;
    { /* one scan: the units' (tail bits, lane steps) gathered in v7 order, scanned as pairs */
      auto In = thrust::make_transform_iterator(thrust::counting_iterator<int>(0), ct_in{ DOrd7, DExps, DSizes, DCnt + NU, NU });
      auto Out = thrust::make_transform_output_iterator(thrust::make_zip_iterator(thrust::make_tuple(DTailPre7, DCostPre7)),
                                                        ct_split{});
      CK(cub::DeviceScan::ExclusiveScan(DCub7, Tb, In, Out, ct_plus{}, ct_pair{ 0, 0 }, NU + 1, S));
    }
    /* the warps (the payload at 224, then the exponent table, the model, the symbols) */
    K7Cand<<<unsigned((NWm + 7) / 8), 256, 0, S>>>(DCostPre7, DLvStart7, DLvCut7, NLv7, DCuts7, NCuts7, NU, MaxW7,
                                                   uint64_t(MinCost), NWm, DCand7, DHist7, DRecCtr,
                                                   DTSegLen7 + NSeg, DTailPre7, DCandT7, DNC7, (uint32_t*)DRaw, NWm * 31 + 16,
                                                   DBigCnt7, (uint32_t*)DMBits7, MCapW7);
    const uint64_t PayOff0 = (sizeof(stream_header) + 15) / 16 * 16;
    K7Warps<<<1, 1024, size_t(NWm + 1) * 8, S>>>(DTailPre7, DCand7, DCandT7, DNC7, NWm, NU, DWarpU7, DTBw7, DPayOff7, DLay7,
                                                 PayOff0);
    static int NSMr = 0;
    if (!NSMr)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSMr, cudaDevAttrMultiProcessorCount, Dev);
    }
    /* the side stream: the carried tails (KMove7 part 1: KRansEnc7 waits for EvCarry7), then the exponent table
    (sizes, place, zeroed region, codes) and the stored tails (part 2: memory bound) while S codes the records, the
    model and the symbols */
    const size_t TopSm = size_t(2 * NSeg) * 4 <= 48 * 1024 ? size_t(2 * NSeg) * 4 : 0;
    uint32_t* TopTree = TopSm ? nullptr : DTopTree;
    const bool Side = MoveInit();
    cudaStream_t SS = Side ? SMove : S;
    if (Side)
    {
      CK(cudaEventRecord(EvMove, S));
      CK(cudaStreamWaitEvent(SMove, EvMove, 0));
    }
    KMove7<<<unsigned(std::max(1, NSMr) * 16), 256, 0, SS>>>(DScratch, DUnitBase, DOrd7, DTailPre7, DWarpU7, DPayOff7,
                                                             DLay7, (uint32_t*)DRaw, DOut, NU, 1);
    if (Side)
      CK(cudaEventRecord(EvCarry7, SMove));
    /* S: the full-first order, the record offsets (issued before the side stream's table); on sparse data (a record
    warp's fair share below 2048 lane steps) the units above BigF7 x the fair share split into 64-node chunks for
    KRecord7 (at 1e-2 one unit of ~500 frames was the kernel's time: 27 -> 21 us at Miranda) */
    constexpr int BigF7 = 2;
    if (!DRecIt7 || RecIt7Cap < size_t(NU) * 64)
    { /* (the chunks: at most 64 per unit) */
      cudaFree(DRecIt7);
      RecIt7Cap = size_t(NU) * 64;
      CK(cudaMalloc(&DRecIt7, RecIt7Cap * 8));
    }
    K7Order<<<unsigned((NU + 255) / 256), 256, 0, S>>>(DWarpU7, DLay7, DOrd7, DFullPre7, DFull7, NU, ND, DNFu, DEncPos7,
                                                        DNFuE7, DCnt + NU, DCostPre7, NSMr * 32, BigF7, DUI, DTrees,
                                                        DRecIt7, DBigCnt7);
    Tb = Cub7Bytes;
    CK(cub::DeviceScan::InclusiveSum(DCub7, Tb, DNFuE7, DGS7 + 1, NU * ND, S)); // (GS7[0] = 0 from the start)
    /* the frame records and the histogram */
    {
      const size_t TS = Plan.Trees.size() * sizeof(tree_desc);
      const size_t SmR = size_t(Hist7Words) * 4 + Pad16(size_t(idx2v7::NCtx) * 4) + TS;
      CK(cudaFuncSetAttribute(KRecord7<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmR)));
      CK(cudaFuncSetAttribute(KRecord7<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmR)));
      /* 16-byte records of keys (KRansEnc7 skips the contexts) up to KeyRecMax frames (beyond, the records' traffic
      costs KRecord7 more than KRansEnc7 saves: Scale 1e-4, 9.4M frames: +61 us) */
      constexpr uint64_t KeyRecMax = 4000000;
      static unsigned long long* DRStat7 = nullptr;
      if (getenv("IDX2GPU_V7RSTAT") && !DRStat7)
        CK(cudaMalloc(&DRStat7, size_t(NSMr) * 32 * 64));
      (DRStat7 ? KRecord7<true> : KRecord7<false>)<<<unsigned(NSMr), 1024, SmR, S>>>(BfsArgs(), DEncPos7, DGS7, DKBase7, DHist7, DRec7, DRecCtr, ND,
                                                  std::min<uint64_t>(FramesMax7 / 2, KeyRecMax),
                                                  DLay7, DRecIt7, DBigCnt7, DBigCnt7 + 1, DRStat7);
      CK(cudaGetLastError());
      if (DRStat7)
      { /* debug (IDX2GPU_V7RSTAT=<csv>): per record warp */
        std::vector<unsigned long long> H(size_t(NSMr) * 32 * 8);
        CK(cudaMemcpyAsync(H.data(), DRStat7, H.size() * 8, cudaMemcpyDeviceToHost, S));
        CK(cudaStreamSynchronize(S));
        if (FILE* Fo = fopen(getenv("IDX2GPU_V7RSTAT"), "w"))
        {
          fprintf(Fo, "warp,setup,loop,units,frames,maxclk,maxframes,flush\n");
          for (int W = 0; W < NSMr * 32; ++W)
            fprintf(Fo, "%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", W, H[W * 8], H[W * 8 + 1], H[W * 8 + 2], H[W * 8 + 3],
                    H[W * 8 + 4], H[W * 8 + 5], H[W * 8 + 6]);
          fclose(Fo);
        }
      }
    }
    KSegTab7<<<unsigned((NSeg + 3) / 4), 128, 0, SS>>>(DOrd7, DExps, NU, NSeg, nullptr, DLay7, nullptr, nullptr, DTSegLen7);
    Tb = Cub7bBytes;
    CK(cub::DeviceScan::ExclusiveScan(DCub7b, Tb, DTSegLen7, DTSegOff7, cuda::std::plus<>{}, uint64_t(0), NSeg + 1, SS));
    KTopTable<<<1, 1024, TopSm, SS>>>(DTSegLen7, NSeg, TopTree, nullptr, DTopBits);
    K7Lay1<<<1, 1, 0, SS>>>(DLay7, DTopBits, DTSegOff7, NSeg);
    K7Zero<<<256, 256, 0, SS>>>(DOut, DLay7, 0, OutCap, nullptr, 0);
    K7Ends<<<unsigned((NU + 255) / 256), 256, 0, SS>>>(DTailPre7, DWarpU7, DPayOff7, DLay7, DOut, NU);
    K7TopTable<<<1, 1024, TopSm, SS>>>(DTSegLen7, NSeg, TopTree, DOut, DLay7, DTopBits);
    KSegTab7<<<unsigned((NSeg + 3) / 4), 128, 0, SS>>>(DOrd7, DExps, NU, NSeg, DOut, DLay7, DTopBits, DTSegOff7, nullptr);
    KMove7<<<unsigned(std::max(1, NSMr) * 8), 256, 0, SS>>>(DScratch, DUnitBase, DOrd7, DTailPre7, DWarpU7, DPayOff7,
                                                            DLay7, (uint32_t*)DRaw, DOut, NU, 2);
    if (Side)
      CK(cudaEventRecord(EvMove, SMove));
    /* the model (codes, frequencies, entries, bits) */
    K7Model1<<<unsigned((idx2v7::NCtx + 7) / 8), 256, 0, S>>>(DHist7, DKBase7, DCodeW7, DCodes7, DETab7, DLen07, DAu7,
                                                               DFTab7);
    K7Model2<<<1, 1024, 0, S>>>(DLen07, DPrevC7, DOffC7, (uint32_t*)DMBits7, MCapW7, DMBytes7);
    K7Model3<<<unsigned((idx2v7::NCtx + 7) / 8), 256, 0, S>>>(DLen07, DPrevC7, DOffC7, DAu7, DCodes7, DKBase7,
                                                               (uint32_t*)DMBits7);
    CK(cudaGetLastError());
    const double T1 = HostT ? NowS() : 0, T2 = T1;
    /* the symbols */
    if (Side)
      CK(cudaStreamWaitEvent(S, EvCarry7, 0)); // (the carried words: the states' start)
    static const char* EStatF = getenv("IDX2GPU_V7ESTAT");
    if (!EStatF)
      KRansEnc7<<<unsigned((NWm + 3) / 4), 128, 0, S>>>(DRec7, DGS7, DWarpU7, DLay7, NU, ND, DETab7, DKBase7,
                                                        (const uint32_t*)DRaw, DCostPre7, DWords7, DNWords7, DStates7, DSWords7);
    else
    { /* debug: per warp rounds, steps, full rounds, clocks, setup clocks, frames, words, units */
      unsigned long long* DSt = nullptr;
      CK(cudaMalloc(&DSt, size_t(NWm) * 96));
      CK(cudaMemsetAsync(DSt, 0, size_t(NWm) * 96, S));
      KRansEnc7S<<<unsigned((NWm + 3) / 4), 128, 0, S>>>(DRec7, DGS7, DWarpU7, DLay7, NU, ND, DETab7, DKBase7,
                                                         (const uint32_t*)DRaw, DCostPre7, DWords7, DNWords7, DStates7, DSWords7,
                                                         DSt);
      std::vector<unsigned long long> H(size_t(NWm) * 12);
      CK(cudaMemcpyAsync(H.data(), DSt, H.size() * 8, cudaMemcpyDeviceToHost, S));
      CK(cudaStreamSynchronize(S));
      cudaFree(DSt);
      if (FILE* Fo = fopen(EStatF, "w"))
      {
        fprintf(Fo, "warp,rounds,steps,full,clk,setup,frames,words,units,ckpre,cksteps,ckwords\n");
        for (int W = 0; W < NWm; ++W)
          if (H[W * 12 + 3])
            fprintf(Fo, "%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", W, H[W * 12], H[W * 12 + 1], H[W * 12 + 2],
                    H[W * 12 + 3], H[W * 12 + 4], H[W * 12 + 5], H[W * 12 + 6], H[W * 12 + 7], H[W * 12 + 8], H[W * 12 + 9],
                    H[W * 12 + 10]);
        fclose(Fo);
      }
    }
    CK(cudaGetLastError());
    /* the model region, the segments, the header */
    uint64_t* Tl = (uint64_t*)Pin(256);
    if (!Tl)
      return 0;
    if (Side)
      CK(cudaStreamWaitEvent(S, EvMove, 0)); // (the table, the stored tails)
    K7Tail<<<1, 1024, 0, S>>>(DNWords7, DSWords7, DWarpU7, DTBw7, DLay7, DMBits7, DMBytes7, DOut, OutCap, DSegOff7, Hd, Tl);
    KGather7<<<unsigned(NWm), 128, 0, S>>>(DStates7, DNWords7, DSWords7, DSegOff7, DWarpU7, DCostPre7, DWords7, DLay7, DOut,
                                           DMBits7);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(S));
    if (Tl[4])
    {
      Err = "output overflow";
      return 0;
    }
    Hd.TotalBytes = Tl[0];
    Hd.ModelBytes = Tl[1];
    Hd.SymOffset = Tl[2];
    Hd.SymBytes = Tl[3];
    Hd.PayloadOffset = Tl[6];
    Hd.PayloadBits = Tl[7] * 8;
    Hd.TableBits = Tl[8];
    Hd.TableOffset = Tl[10];
    Hd.ModelOffset = Tl[9];
    NChains = int(Tl[5]);
    if (HostT)
      fprintf(stderr, "v7 enc host: launch %.1f us, wait %.1f us, model %.1f us, rest + wait %.1f us (%d warps)\n",
              (T1 - T0) * 1e6, 0.0, (T2 - T1) * 1e6, (NowS() - T2) * 1e6, NChains);
    if (HostT)
    { /* (debug) the units: all, with frames (KRecord7's list), big; the frames */
      int Bc[3] = { 0, 0, 0 };
      uint32_t Fr = 0;
      CK(cudaMemcpy(Bc, DBigCnt7, 12, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(&Fr, DGS7 + int64_t(ND) * NU, 4, cudaMemcpyDeviceToHost));
      fprintf(stderr, "v7 enc units %d, with frames %d, big %d; frames %u\n", NU, Bc[2] + Bc[0], Bc[0], Fr);
    }
    *DOutP = DOut;
    return size_t(Hd.TotalBytes);
  }
  void FreeV7()
  {
    FreeV7Plan();
    cudaFree(DTabs7); DTabs7 = nullptr; DTabs7Cap = 0;
    if (HPin7)
      cudaFreeHost(HPin7);
    HPin7 = nullptr; HPin7Cap = 0;
  }
  /* Part (not null): a part of the volume (idx2V7Format.h: PlanPart), into DOut's output grid: only the warps
  holding a unit of a window decode (a list for KBfs7), the others' units are made empty (KZeroWarps7); then either
  the lifting boxes only (DecodeWindows: a small part) or the levels from the finest one decoded up reconstructed and
  lifted whole (DecodeFused's grid) */
  bool Decompress7(const uint8_t* DComp, const stream_header& Hd, void* DOut, cudaStream_t S,
                   const idx2v7::part* Part = nullptr)
  {
    static const bool HostT = getenv("IDX2GPU_HOSTT") != nullptr;
    const double T0 = HostT ? NowS() : 0;
    if (!SetupPlan(Hd.Dims, Hd.F64Input != 0, Hd.SepAxes, Hd.NLevels, Hd.Reserved6[1]))
      return false;
    Hdr = Hd;
    const plan_desc& D = Plan.Desc;
    const int NU = D.NUnits, NSeg = (NU + SegUnits - 1) / SegUnits;
    if (!SetupV7Plan(Hd))
      return false;
    idx2v7::part_plan Pp;
    if (Part && !idx2v7::PlanPart(D, *Part, &Pp, &Err))
      return false;
    if (Part && Pp.Whole)
      Part = nullptr;
    /* the model bytes to the host (parsed while the exponent table decodes) */
    if (!CopyModel(DComp + Hd.ModelOffset, size_t(Hd.ModelBytes), S))
      return false;
    const uint32_t* Tab = (const uint32_t*)(DComp + Hd.TableOffset);
    {
      const size_t TopSm = size_t(2 * NSeg) * 4 <= 48 * 1024 ? size_t(2 * NSeg) * 4 : 0;
      const int TabWords = int((Hd.TableBits + 31) / 32) + 2;
      const bool Stage = TopSm && TopSm + size_t(TabWords) * 4 <= 96 * 1024;
      const size_t Sm = Stage ? TopSm + size_t(TabWords) * 4 : TopSm;
      if (Sm > 48 * 1024)
        CK(cudaFuncSetAttribute(KTopTableDec, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
      KTopTableDec<<<1, 256, Sm, S>>>(Tab, NSeg, TopSm ? nullptr : DTopTree, DSegLen, DTopBits, Stage ? TabWords : 0);
    }
    size_t TmpBytes = CubTmpBytes;
    cub::DeviceScan::ExclusiveScan(DCubTmp, TmpBytes, DSegLen, DSegOff, cuda::std::plus<>{}, uint64_t(0), NSeg, S);
    if (!DCodeW7D)
    {
      CK(cudaMalloc(&DCodeW7D, 128 * 8));
      CK(cudaMemcpy(DCodeW7D, idx2v7::CodeWeights(), 128 * 8, cudaMemcpyHostToDevice));
    }
    if (!DNEFlag7)
    {
      CK(cudaMalloc(&DNEFlag7, (size_t(NU) + 1) * 4));
      CK(cudaMalloc(&DNEPre7, (size_t(NU) + 1) * 4));
      CK(cudaMalloc(&DNEList7, size_t(std::max(NU, 1)) * 4));
      cub::DeviceScan::ExclusiveSum(nullptr, CubD7Bytes, DNEFlag7, DNEPre7, NU + 1);
      CK(cudaMalloc(&DCubD7, std::max<size_t>(CubD7Bytes, 16)));
    }
    KSegTablesDec7<<<(NSeg + 127) / 128, 128, 0, S>>>(Tab, DTopBits, DSegOff, NU, NSeg, DOrd7, DExps, DNEFlag7);
    {
      size_t Tn = CubD7Bytes;
      CK(cub::DeviceScan::ExclusiveSum(DCubD7, Tn, DNEFlag7, DNEPre7, NU + 1, S));
      KNEList7<<<unsigned((NU + 255) / 256), 256, 0, S>>>(DNEFlag7, DNEPre7, NU, DNEList7);
    }
    if (cudaEventSynchronize(EvM) != cudaSuccess)
    {
      Err = "model copy failed";
      return false;
    }
    const double T1 = HostT ? NowS() : 0;
    /* the warp directory */
    const uint8_t* M = HPinM;
    const size_t MB = size_t(Hd.ModelBytes);
    size_t Pos = 0;
    const int NW = int(idx2v7::GetVar(M, MB, Pos));
    if (NW < 1 || NW > NU)
    {
      Err = "v7 stream: bad warp count";
      return false;
    }
    constexpr int NC = idx2v7::NCtx;
    const size_t CumMax = size_t(NC) * 132 + 64, LutMax = size_t(NC) * 256 + 64;
    /* staging: [Off][WarpU][SegOff][PayBit][TailB][Cum][Lut] (the LUTs right after the used cumulative entries: one
    upload of the used bytes) */
    const size_t OOff = 0, OWu = Pad16(size_t(NC) * 4), OSeg = OWu + Pad16(size_t(NW + 1) * 4);
    const size_t OPay = OSeg + Pad16(size_t(NW + 1) * 8), OTb = OPay + Pad16(size_t(NW) * 8);
    const size_t OWl = OTb + Pad16(size_t(NW) * 4); // (a part: the decoded warps, then the others)
    const size_t ODesc = OWl + (Part ? Pad16(size_t(NW) * 4) : 0), OCodes = ODesc + Pad16(size_t(NC) * 16);
    const size_t Need = OCodes + Pad16(size_t(NC) * 66) + Pad16(CumMax * 2) + Pad16(LutMax) + 64;
    if (EvPin7)
      CK(cudaEventSynchronize(EvPin7)); // (the previous upload from the staging area)
    if (Need > HPin7Cap)
    {
      if (HPin7)
        cudaFreeHost(HPin7);
      HPin7Cap = Need + (1 << 20);
      if (cudaMallocHost(&HPin7, HPin7Cap) != cudaSuccess)
      {
        HPin7 = nullptr;
        HPin7Cap = 0;
        Err = "pinned allocation failed";
        return false;
      }
    }
    if (Need > DTabs7Cap)
    {
      cudaFree(DTabs7);
      DTabs7Cap = Need + (1 << 20);
      CK(cudaMalloc(&DTabs7, DTabs7Cap));
    }
    uint32_t* HOff = (uint32_t*)(HPin7 + OOff);
    int* Wu = (int*)(HPin7 + OWu);
    uint64_t* SegO = (uint64_t*)(HPin7 + OSeg);
    uint64_t* PayB = (uint64_t*)(HPin7 + OPay);
    uint32_t* TailB = (uint32_t*)(HPin7 + OTb);
    const uint8_t* Pay = DComp + Hd.PayloadOffset;
    const uint32_t* Pay4 = (const uint32_t*)(uintptr_t(Pay) & ~uintptr_t(3));
    const uint64_t Mis = uint64_t(uintptr_t(Pay) & 3) * 8;
    Wu[0] = 0;
    SegO[0] = 0;
    uint64_t PayOff = 0;
    for (int W = 0; W < NW; ++W)
    {
      Wu[W + 1] = Wu[W] + int(idx2v7::GetVar(M, MB, Pos));
      const uint32_t NWd = uint32_t(idx2v7::GetVar(M, MB, Pos));
      const uint32_t TB = uint32_t(idx2v7::GetVar(M, MB, Pos));
      const uint32_t SW = uint32_t(idx2v7::GetVar(M, MB, Pos));
      SegO[W + 1] = SegO[W] + 16 + uint64_t(SW) * 4 + uint64_t((NWd + 1) / 2) * 4;
      PayB[W] = Mis + PayOff * 8;
      PayOff += TB - std::min<uint32_t>(TB, uint32_t(idx2v7::CarryBytes));
      TailB[W] = TB;
    }
    if (Wu[NW] != NU || Pos > MB || Hd.SymOffset + SegO[NW] > Hd.TotalBytes || Hd.PayloadOffset + PayOff > Hd.TotalBytes)
    {
      Err = "v7 stream: bad warp directory";
      return false;
    }
    int NWd = NW; // (the warps decoded: a part's list WL[0 .. NWd), the others after it)
    int* WL = (int*)(HPin7 + OWl);
    if (Part)
    {
      const std::vector<uint8_t> Need = idx2v7::PartWarps(Ly7, Pp, Wu, NW);
      NWd = 0;
      for (int W = 0; W < NW; ++W)
        if (Need[size_t(W)])
          WL[NWd++] = W;
      for (int W = 0, K = NWd; W < NW; ++W)
        if (!Need[size_t(W)])
          WL[K++] = W;
      if (HostT)
        fprintf(stderr, "v7 part: %d of %d warps, finest level %d\n", NWd, NW, Pp.Sl);
    }
    /* the model: the used contexts' codes (a fast reader), their places in the cumulative and LUT tables (the LUT
    bits per context within the shared-memory budget); the frequencies, cumulative tables and LUTs by K7DTabs */
    const double Ta = HostT ? NowS() : 0;
    uint4* HDesc = (uint4*)(HPin7 + ODesc);
    uint8_t* HCodes = HPin7 + OCodes;
    int NUsed = 0;
    uint32_t NCodes = 0;
    static thread_local std::vector<int> UCx, UA, UBits;
    {
      static thread_local std::vector<uint8_t> MLoc; // (a copy: reads of the pinned buffer were slow)
      MLoc.assign(M + Pos, M + MB);
      MLoc.resize(MLoc.size() + 16, 0);
      const uint8_t *Bp = MLoc.data(), *Be = MLoc.data() + (MB - Pos);
      uint64_t Bf = 0;
      int Nb = 0;
      auto Fill = [&]() {
        while (Nb <= 56)
        {
          Bf |= uint64_t(Bp < Be ? *Bp : 0) << Nb;
          ++Bp;
          Nb += 8;
        }
      };
      auto Get = [&](int K) -> uint32_t {
        if (Nb < K)
          Fill();
        const uint32_t V = uint32_t(Bf & ((uint64_t(1) << K) - 1u));
        Bf >>= K;
        Nb -= K;
        return V;
      };
      auto Gamma = [&]() -> uint32_t {
        if (Nb < 57)
          Fill();
        const int Z = int(__builtin_ctzll(Bf | (uint64_t(1) << 63)));
        if (Z > 27)
          return 0u; // (corrupt)
        Bf >>= Z + 1;
        Nb -= Z + 1;
        return (1u << Z) | Get(Z);
      };
      const uint32_t Nu = Gamma() - 1u;
      if (Nu > uint32_t(NC))
      {
        Err = "v7 model: bad context count";
        return false;
      }
      NUsed = int(Nu);
      UCx.resize(size_t(NUsed));
      UA.resize(size_t(NUsed));
      UBits.resize(size_t(NUsed));
      int Prev = -1;
      for (int I = 0; I < NUsed; ++I)
      {
        const int Cx = Prev + int(Gamma());
        const int A = int(Gamma());
        if (Cx <= Prev || Cx >= NC || A < 1 || A > idx2v7::Alphabet(Cx) || Bp > Be + 16)
        {
          Err = "v7 model: bad context";
          return false;
        }
        Prev = Cx;
        UCx[size_t(I)] = Cx;
        UA[size_t(I)] = A;
        int B = 0;
        while ((1 << B) < A)
          ++B;
        UBits[size_t(I)] = B;
        uint8_t* Q = HCodes + NCodes;
        for (int Sy = 0; Sy < A;)
        { // (a run of absent symbols is a run of zero bits: taken at once)
          if (Nb < 16)
            Fill();
          int Z = Bf ? int(__builtin_ctzll(Bf)) : 64;
          Z = std::min(std::min(Z, Nb - 8), A - Sy);
          if (Z > 0)
          {
            memset(Q + Sy, 0, size_t(Z));
            Sy += Z;
            Bf >>= Z;
            Nb -= Z;
            continue;
          }
          Q[Sy++] = uint8_t((Bf >> 1) & 127u);
          Bf >>= 8;
          Nb -= 8;
        }
        NCodes += uint32_t(A);
      }
      if (Bp > Be + 8)
      {
        Err = "v7 model: truncated";
        return false;
      }
    }
    const double Tb2 = HostT ? NowS() : 0;
    /* the cumulative tables: A + 1 entries per context (the last symbol has a code: the tables end there) */
    size_t NCumE = 0;
    for (int I = 0; I < NUsed; ++I)
      NCumE += size_t(UA[size_t(I)] + 1);
    if (NCumE + 8 > 65535)
    {
      Err = "v7 model: tables too large";
      return false;
    }
    const size_t TS = Plan.Trees.size() * sizeof(tree_desc);
    constexpr int SmMax = 99 * 1024; // (the shared memory budget of KBfs7's tables)
    size_t NLutE = 0;
    {
      const long Fixed = long(Pad16(TS) + 32 * Ring7 * 2 + Pad16(size_t(NC) * 4) + Pad16((NCumE + 8 + 1) / 2 * 4)) + 64;
      const long Budget = std::min(long(SmMax) - Fixed, 65535L);
      int Ext = -3;
      for (int K = 3; K >= -3; --K)
      {
        long Tot = 0;
        for (int I = 0; I < NUsed; ++I)
          Tot += std::max(8L, 1L << std::max(1, std::min(UBits[size_t(I)] + K, 8)));
        if (Tot <= Budget)
        {
          Ext = K;
          break;
        }
      }
      memset(HOff, 0, size_t(NC) * 4);
      uint32_t CumO = 0, CodeO = 0;
      for (int I = 0; I < NUsed; ++I)
      {
        const int A = UA[size_t(I)], Lb2 = std::max(1, std::min(UBits[size_t(I)] + Ext, 8));
        if (NLutE / 8 > 8191)
        {
          Err = "v7 model: tables too large";
          return false;
        }
        HOff[UCx[size_t(I)]] = CumO | uint32_t((NLutE / 8) << 16) | (uint32_t(Lb2 - 1) << 29);
        HDesc[I] = make_uint4(uint32_t(A), CumO, uint32_t(NLutE), uint32_t(Lb2) | (CodeO << 8));
        CumO += uint32_t(A + 1);
        CodeO += uint32_t(A);
        NLutE += size_t(std::max(8, 1 << Lb2));
      }
    }
    const double Tc = HostT ? NowS() : 0;
    const size_t OCumD = Pad16(OCodes + NCodes), OLut = OCumD + Pad16((NCumE + 8) * 2);
    if (OLut + NLutE + 64 > DTabs7Cap)
    {
      Err = "v7 decoder: table buffer";
      return false;
    }
    CK(cudaMemcpyAsync(DTabs7, HPin7, OCodes + NCodes, cudaMemcpyHostToDevice, S));
    if (!EvPin7)
      CK(cudaEventCreateWithFlags(&EvPin7, cudaEventDisableTiming));
    CK(cudaEventRecord(EvPin7, S));
    if (NUsed)
      K7DTabs<<<unsigned((NUsed + 7) / 8), 256, 0, S>>>((const uint4*)(DTabs7 + ODesc), NUsed, DTabs7 + OCodes, DCodeW7D,
                                                         (uint16_t*)(DTabs7 + OCumD), DTabs7 + OLut, uint32_t(NCumE));
    DecTabs7.Off = (const uint32_t*)(DTabs7 + OOff);
    DecTabs7.Cum = (const uint16_t*)(DTabs7 + OCumD);
    DecTabs7.Lut = DTabs7 + OLut;
    DecTabs7.CumN = int((NCumE + 8 + 1) / 2 * 2);
    DecTabs7.LutN = int((NLutE + 3) / 4 * 4);
    DecTabs7.NCtx = NC;
    static int NSM = 0;
    if (!NSM)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, Dev);
      NSM = std::max(NSM, 1);
    }
    /* one block per SM (the tables in shared memory): every warp in one wave (a 143rd block of 2273 warps ran alone,
    doubling the kernel) */
    const int WPB = std::min(32, std::max(4, (NWd + NSM - 1) / NSM));
    const size_t SmTab = Pad16(size_t(NC) * 4) + Pad16(size_t((DecTabs7.CumN + 1) / 2) * 4) +
                         Pad16(size_t((DecTabs7.LutN + 3) / 4) * 4);
    const size_t SmFix = Pad16(TS) + size_t(WPB) * Ring7 * 2;
    DecTabs7.InShared = SmTab + SmFix <= size_t(SmMax) ? 1 : 0;
    SmBfs7 = int((DecTabs7.InShared ? SmTab : 0) + SmFix);
    if (HostT)
      fprintf(stderr, "v7 decoder: %d warps, %u contexts, cum %d lut %d -> %zu bytes, shared %d (%d bytes)\n", NW,
              unsigned(NUsed), DecTabs7.CumN, DecTabs7.LutN, SmTab, DecTabs7.InShared, SmBfs7);
    if (HostT)
      fprintf(stderr, "v7 host: setup + table launch %.1f us, directory + model %.1f us (directory %.1f, codes %.1f, "
                      "frequencies %.1f, LUTs %.1f)\n", (T1 - T0) * 1e6, (NowS() - T1) * 1e6, (Ta - T1) * 1e6,
              (Tb2 - Ta) * 1e6, (Tc - Tb2) * 1e6, (NowS() - Tc) * 1e6);
    /* the symbols: node planes to DV, the units' first tail bits, the warps' carried tail bytes */
    if (!FrontAlloc())
      return false;
    CK(cudaMemsetAsync(DRaw, 0, size_t(NW) * 124 + 64, S));
    {
      bfs_args Ba = BfsArgs();
      KClearLP<<<unsigned((int64_t(NU) * 32 + 255) / 256), 256, 0, S>>>(Ba);
    }
    const int* DWL = (const int*)(DTabs7 + OWl);
    if (Part && NWd < NW) // (the warps not decoded: empty units)
      KZeroWarps7<<<unsigned(std::min(NW - NWd, 4096)), 128, 0, S>>>(DWL + NWd, NW - NWd, (const int*)(DTabs7 + OWu),
                                                                       DOrd7, DExps);
    bfs7_args B7 = {};
    B7.UI = DUI;
    B7.Exps = DExps;
    B7.V = DV;
    B7.LeafPos = DLeafPos;
    B7.Trees = DTrees;
    B7.NTrees = int(Plan.Trees.size());
    B7.NU = NU;
    B7.NW = NWd;
    B7.WList = Part ? DWL : nullptr;
    B7.MaxFr = MaxFr;
    B7.WarpU = (const int*)(DTabs7 + OWu);
    B7.Ord = DOrd7;
    B7.Front = DFront;
    B7.Region = DComp + Hd.SymOffset;
    B7.SegOff = (const uint64_t*)(DTabs7 + OSeg);
    B7.TailB = (const uint32_t*)(DTabs7 + OTb);
    B7.Carry = (uint32_t*)DRaw;
    B7.UBits = DTot;
    B7.UnitOff = DUnitOff;
    B7.NEList = DNEList7;
    B7.NEPre = DNEPre7;
    B7.Error = DError;
    static const char* StatF = getenv("IDX2GPU_V7STAT");
    unsigned long long* DStat = nullptr;
    if (StatF)
    {
      CK(cudaMalloc(&DStat, size_t(NW) * 64));
      CK(cudaMemsetAsync(DStat, 0, size_t(NW) * 64, S));
      B7.Dbg = DStat;
    }
    auto* KB = DStat ? (DecTabs7.InShared ? KBfs7<true, true> : KBfs7<false, true>)
                     : (DecTabs7.InShared ? KBfs7<true, false> : KBfs7<false, false>);
    CK(cudaFuncSetAttribute(KB, cudaFuncAttributeMaxDynamicSharedMemorySize, SmBfs7));
    if (NWd)
      KB<<<unsigned((NWd + WPB - 1) / WPB), 32 * WPB, SmBfs7, S>>>(B7, DecTabs7);
    CK(cudaGetLastError());
    if (DStat)
    { /* debug: per warp rounds, steps, active lane steps, searches, clocks, units, frames */
      std::vector<unsigned long long> H(size_t(NW) * 8);
      CK(cudaMemcpyAsync(H.data(), DStat, H.size() * 8, cudaMemcpyDeviceToHost, S));
      CK(cudaStreamSynchronize(S));
      cudaFree(DStat);
      if (FILE* Fo = fopen(StatF, "w"))
      {
        fprintf(Fo, "warp,rounds,steps,act,search,clk,units,frames\n");
        for (int W = 0; W < NW; ++W)
          fprintf(Fo, "%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", W, H[W * 8], H[W * 8 + 1], H[W * 8 + 2], H[W * 8 + 3],
                  H[W * 8 + 4], H[W * 8 + 5], H[W * 8 + 6]);
        fclose(Fo);
      }
    }
    /* the values and the inverse transform */
    dec_in In;
    In.Exps = DExps;
    In.UnitOff = DUnitOff;
    In.RecOffset = Hd.RecOffset;
    In.Carry7 = (const uint32_t*)DRaw;
    In.Pay7 = Pay4;
    In.PayBit7 = (const uint64_t*)(DTabs7 + OPay);
    out_grid G;
    if (Part)
    {
      G.Level = Pp.Sl;
      for (int A = 0; A < 3; ++A)
      {
        G.From[A] = Pp.LFrom[A];
        G.Dims[A] = Pp.Dims[A];
        G.Strd[A] = Pp.LStrd[A];
      }
    }
    const out_grid* Gp = Part ? &G : nullptr;
    if (Part)
    { /* the lifting boxes only when the output level's box is under 0.4 of that level, else the whole levels' fused
      kernels (RTX 6000 Ada, Nyx / Hurricane / SCALE / Miranda 1e-4 / 1e-6: boxes -25..-74% at 0.005-0.1 of the level,
      -3..-42% at 0.13-0.36 (SCALE's eighth at 0.27: +2%), -15..+49% at 0.51-0.53: the per-axis kernels pass over a
      box once per axis and pass) */
      const int* LDs = D.Levels[Pp.Sl].D;
      const double Fr = double(Pp.BHi[Pp.Sl][0] - Pp.BLo[Pp.Sl][0] + 1) * (Pp.BHi[Pp.Sl][1] - Pp.BLo[Pp.Sl][1] + 1) *
                        (Pp.BHi[Pp.Sl][2] - Pp.BLo[Pp.Sl][2] + 1) / (double(LDs[0]) * LDs[1] * LDs[2]);
      const bool Win = Fr < 0.4;
      if (HostT)
        fprintf(stderr, "v7 part: output level box %.3f of the level: %s\n", Fr, Win ? "boxes" : "whole levels");
      if (Win)
        return Hd.F32Transform ? DecodeWindows<float>(DOut, S, In, Pp)
             : UseDf64()       ? DecodeWindows<df64>(DOut, S, In, Pp)
                               : DecodeWindows<double>(DOut, S, In, Pp);
    }
    return Hd.F32Transform ? DecodeFused<float>(DOut, S, In, Gp)
         : UseDf64()       ? DecodeFused<df64>(DOut, S, In, Gp)
                           : DecodeFused<double>(DOut, S, In, Gp);
  }
};


codec::codec() : I(new codec_impl) {}
bool codec::V12Stats(const void* DIn, const int Dims[3], bool F64, double* Lo, double* Hi, double* Mean, cudaStream_t S)
{
  return I->V12Stats(DIn, Dims, F64, Lo, Hi, Mean, S);
}
bool codec::V12Units(const void* DIn, const int Dims[3], bool F64, int SepAxes, int NLevels, int SepBrick,
                     double Tolerance, int Cut, double Center, double Lo, double Hi, bool F32, cudaStream_t S)
{
  return I->V12Units(DIn, Dims, F64, SepAxes, NLevels, SepBrick, Tolerance, Cut, Center, Lo, Hi, F32, S);
}
const host_plan& codec::Plan() const { return I->Plan; }
bool codec::V12Decode(const v12_dec_desc& J, void* DOut, cudaStream_t S) { return I->V12Decode(J, DOut, S); }
uint8_t* codec::V12HostBuffer(size_t N) { return I->V12HostBuffer(N); }
bool codec::V12Count(const uint8_t* SampleH, int JR, int Signs, uint32_t* Cnt, cudaStream_t S)
{
  return I->V12Count(SampleH, JR, Signs, Cnt, S);
}
bool codec::V12Code(const uint8_t* Has, const uint8_t* Len, const uint16_t* Code, int AnySign, int JointRef,
                    const uint8_t* ULevel, const uint8_t* USb, const uint64_t* UBrick, const int* Order,
                    std::vector<uint8_t>* Rec, std::vector<uint64_t>* Off, cudaStream_t S)
{
  return I->V12Code(Has, Len, Code, AnySign, JointRef, ULevel, USb, UBrick, Order, Rec, Off, S);
}
codec::~codec() { delete I; }
const stream_header& codec::Header() const { return I->Hdr; }
std::string codec::Stats() const { return I->StatsBuf; }
std::string codec::Error() const { return I->Err; }

bool
codec::Init(const int Dims[3], bool F64Input, int SepAxes, int NLevels)
{
  return I->SetupPlan(Dims, F64Input, SepAxes, NLevels);
}


size_t
codec::Compress(const void* DIn, double Tolerance, cudaStream_t S, const uint8_t** DOut)
{
  codec_impl& C = *I;
  if (!C.HavePlan)
    return 0;
  const plan_desc& D = C.Plan.Desc;
  const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
  /* value range (for the header and the precision choice) */
  {
    const int NB = 1024;
    // a sample of 1 chunk of 256 values in 64 (16: 2x the kernel time on Nyx, the same centre and precision choice to
    // ~0.01%; the streams differ by ~0.0005%)
    const int Every = 64;
    if (C.DCursor)
      C.PreSetup(S); // (before: the host's wait for the statistics then ends with them)
    if (D.F64Input)
      KMinMax<double><<<NB, 256, 0, S>>>((const double*)DIn, NVals, C.DMinMax, Every);
    else
      KMinMax<float><<<NB, 256, 0, S>>>((const float*)DIn, NVals, C.DMinMax, Every);
    /* the partials and the first sample in one pinned read (pageable reads blocked ~30 us); the encoder's resets are
    enqueued first so that they run while the host waits */
    double* H = (double*)C.Pin(size_t(5 * NB) * 8 + 64);
    if (!H)
      return 0;
    cudaMemcpyAsync(H, C.DMinMax, 5 * NB * 8 + 8, cudaMemcpyDeviceToHost, S); // (with the first sample)
    cudaStreamSynchronize(S);
    double X0 = 0;
    if (D.F64Input)
      memcpy(&X0, H + 5 * NB, 8);
    else
    {
      float X0f;
      memcpy(&X0f, H + 5 * NB, 4);
      X0 = X0f;
    }
    double Lo = H[0], Hi = H[1], Sum = 0, Sq = 0, Ns = 0;
    for (int B = 0; B < NB; ++B)
    {
      Lo = std::min(Lo, H[5 * B]);
      Hi = std::max(Hi, H[5 * B + 1]);
      Sum += H[5 * B + 2];
      Sq += H[5 * B + 3];
      Ns += H[5 * B + 4];
    }
    Ns = std::max(Ns, 1.0);
    const double Md = Sum / Ns; // mean of x - x0 (sampled)
    C.Hdr = stream_header();
    C.Hdr.Min = Lo;
    C.Hdr.Max = Hi;
    C.Hdr.Center = std::min(Hi, std::max(Lo, X0 + Md));
    C.Std = std::sqrt(std::max(0.0, Sq / Ns - Md * Md));
  }
  stream_header& Hd = C.Hdr;
  for (int A = 0; A < 3; ++A)
    Hd.Dims[A] = D.Dims[A];
  Hd.F64Input = D.F64Input;
  { // float transform (of the centred data) unless the tolerance is small relative to the standard deviation
    // (measured: float costs <= 0.03 dB at tol >= std 2^-15 for float data; float64 inputs lose sooner: 2^-12)
    const int Shift = D.F64Input ? 14 : 17; // (decode speed for <= ~2% at equal PSNR)
    Hd.F32Transform = (Tolerance >= std::ldexp(C.Std, -Shift)) ? 1 : 0;
  }
  Hd.SepAxes = C.PlanSep;
  Hd.NLevels = C.PlanLevels;
  Hd.Cut = CutFromTolerance(Tolerance);
  Hd.Rounding64 = D.Rounding64;
  Hd.RecOffset = D.RecOffset;
  Hd.Tolerance = Tolerance;
  Hd.NUnits = D.NUnits;
  Hd.NChunks = D.NChunks;
  bool Ok = Hd.F32Transform ? C.EncodeT<float>(DIn, Tolerance, S)
          : C.UseDf64()      ? C.EncodeT<df64>(DIn, Tolerance, S)
                             : C.EncodeT<double>(DIn, Tolerance, S);
  if (!Ok)
    return 0;
  const size_t B7 = C.Compress7(Hd, S, DOut);
  if (B7)
    snprintf(C.StatsBuf, sizeof(C.StatsBuf), "v7 units %d f32tform %d tol/std 2^%.2f sep %d levels %d tables %llu model %llu "
             "symbols %llu (%d warps) payload %llu bytes", D.NUnits, Hd.F32Transform,
             std::log2(Hd.Tolerance / std::max(C.Std, 1e-300)), D.SepAxes, D.NLevels,
             (unsigned long long)((Hd.TableBits + 7) / 8), (unsigned long long)Hd.ModelBytes,
             (unsigned long long)Hd.SymBytes, C.NChains, (unsigned long long)(Hd.PayloadBits / 8));
  return B7;
}


bool
codec::Decompress(const uint8_t* DComp, size_t Bytes, void* DOut, cudaStream_t S, const stream_header* Header)
{
  codec_impl& C = *I;
  stream_header Hd;
  if (Header)
    Hd = *Header;
  else
  {
    if (cudaMemcpy(&Hd, DComp, sizeof(Hd), cudaMemcpyDeviceToHost) != cudaSuccess)
      return false;
  }
  if (Hd.Magic != stream_header().Magic || Hd.TotalBytes > Bytes)
  {
    C.Err = "bad header";
    return false;
  }
  if (Hd.Version != 7 || Hd.Flags != idx2v7::StreamFlags)
  {
    C.Err = "unsupported stream (only version 7, flags 7)";
    return false;
  }
  return C.Decompress7(DComp, Hd, DOut, S);
}

bool
codec::DecompressPart(const uint8_t* DComp, size_t Bytes, const idx2v7::part& P, void* DOut, cudaStream_t S,
                      const stream_header* Header)
{
  codec_impl& C = *I;
  stream_header Hd;
  if (Header)
    Hd = *Header;
  else if (cudaMemcpy(&Hd, DComp, sizeof(Hd), cudaMemcpyDeviceToHost) != cudaSuccess)
    return false;
  if (Hd.Magic != stream_header().Magic || Hd.TotalBytes > Bytes)
  {
    C.Err = "bad header";
    return false;
  }
  if (Hd.Version != 7 || Hd.Flags != idx2v7::StreamFlags)
  {
    C.Err = "unsupported stream (only version 7, flags 7)";
    return false;
  }
  return C.Decompress7(DComp, Hd, DOut, S, &P);
}

} // namespace idx2gpu
