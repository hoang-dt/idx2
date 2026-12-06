/* idx2 v1.1 GPU codec (see idx2Gpu.h). Layout and arithmetic follow the CPU code:
- lifting: idx2BrickCoder.cpp (StepRow, ExtLeft/ExtRight order 2, ScaleStep, ForwardBrickLiftT, SeparableLiftT)
- coder: EncodeSubbandTree / DecodeSubbandTree (same nodes, same bits, same implied bits), bits of a plane
  reordered: [refinement][depth 1 pass 1][depth 1 pass 2]...[leaf pass 1][leaf pass 2][signs]. Pass 1 holds
  the significance bits of the active nodes that cannot be implied, pass 2 those of the last children of
  newly significant parents that are not implied (some earlier sibling became significant).
Compressed buffer: [header][exponent per unit (u8)][size width per (chunk, plane) (u8)][packed sizes]
[payload: the (chunk, plane, unit) streams concatenated bit-exactly]. */

#include "idx2Gpu.h"

#if IDX2_GPU_NVCOMP
#include <nvcomp/ans.h>
#endif
#include "../Core/idx2Plan.h"
#include "../Core/idx2V6.h"
namespace v6 = idx2v6;
namespace dset = idx2v6::dset;

#include <cub/cub.cuh>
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

#include "idx2GpuV6Frame.cuh"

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
constexpr int MaxSeg = 16;   // segments per plane (2 * height + 2)
constexpr int MaxLPT = 16;   // leaves per thread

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

template <typename Real> __device__ __forceinline__ Real
ExtR(const Real* X, int NLp, int N)
{ // position N from positions N - 2, N - 4, N - 6, as ExtRight
  Real A = X[(N - 2) * NLp];
  if (N >= 6)
    return Real(3) * A - Real(3) * X[(N - 4) * NLp] + X[(N - 6) * NLp];
  if (N >= 4)
    return Real(2) * A - X[(N - 4) * NLp];
  return A;
}

template <typename Real> __device__ __forceinline__ void
LiftStepSh(Real* Sh, int N, int NL, int NLp, int Parity, Real Coef)
{
  const int Half = Parity ? N / 2 : (N + 1) / 2;
  for (int Idx = threadIdx.x; Idx < Half * NL; Idx += blockDim.x)
  {
    int Li = Idx % NL, K = Idx / NL, I = 2 * K + Parity;
    Real* X = Sh + Li;
    Real L = I > 0 ? X[(I - 1) * NLp] : ExtL(X, NLp, N);
    Real R = I + 1 < N ? X[(I + 1) * NLp] : ExtR(X, NLp, N);
    X[I * NLp] += Coef * (L + R);
  }
  __syncthreads();
}

template <typename Real> __device__ __forceinline__ void
ScaleSh(Real* Sh, int N, int NL, int NLp, Real Even, Real Odd)
{
  for (int Idx = threadIdx.x; Idx < N * NL; Idx += blockDim.x)
  {
    int Li = Idx % NL, I = Idx / NL;
    Sh[I * NLp + Li] *= (I & 1) ? Odd : Even;
  }
  __syncthreads();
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


/* ------------------------------------------------------------------------------------------------
Fused one-level 3D lifting (single pass per level). A block owns an XY tile (TX x TY interior, 4-sample
halo on the lifted axes) and streams through z. Forward: per z-slice, X then Y lifting in shared memory,
then each interior column feeds a streaming Z lifting (in-place in a 16-slot ring per column, steps
scheduled lazily so that every step sees the same operands as the CPU's whole-line lifting, including the
order-2 polynomial extension at both ends). Inverse: Z first on every column of the halo tile, then per
output slice Y and X. Same arithmetic as KLift/StepRow (bit-identical with --fmad=false).
------------------------------------------------------------------------------------------------ */

constexpr int ZRing = 16;

template <typename Real> struct zsteps
{
  int Q[4];     // parity updated by each step
  Real C[4];    // coefficients
};

/* streaming state (block-uniform) */
struct zstate
{
  int N, R, O; // line length, samples received, samples emitted
  int Nx[4];   // next position of each step
};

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

__device__ __forceinline__ int
ZAvail(const zstate& S, int Upto)
{ // samples (prefix) on which steps 1 .. Upto are complete
  int A = S.R;
  for (int K = 0; K < Upto; ++K)
    if (S.Nx[K] < S.N)
      A = min(A, S.Nx[K]);
  return A;
}

/* run every step that can run; Emit(o) for each sample that became final. Rg: this thread's ring. */
template <typename Real, typename EmitF> __device__ __forceinline__ void
ZAdvance(zstate& S, const zsteps<Real>& St, Real* Rg, int NT, EmitF&& Emit)
{
  const int N = S.N;
  bool Prog = true;
  while (Prog)
  {
    Prog = false;
#pragma unroll
    for (int K = 0; K < 4; ++K)
    {
      const int P = S.Nx[K];
      if (P >= N)
        continue;
      const int Av = ZAvail(S, K);
      int Need = (P + 1 >= N) ? N : P + 2;
      if (P == 0)
        Need = max(Need, min(N, 6));
      if (Av < Need)
        continue;
      if (K > 0 && P >= N - 7 && S.Nx[K - 1] < N)
        continue; // the previous step's right extension still needs this parity's samples
      Real L = P > 0 ? ZAt(Rg, NT, P - 1) : ZExtL(Rg, NT, N);
      Real Rr = P + 1 < N ? ZAt(Rg, NT, P + 1) : ZExtR(Rg, NT, N);
      Rg[(P & (ZRing - 1)) * NT] += St.C[K] * (L + Rr);
      S.Nx[K] = P + 2;
      Prog = true;
    }
  }
  const int Av = ZAvail(S, 4);
  while (S.O < Av)
  {
    Emit(S.O);
    ++S.O;
  }
}

__device__ __forceinline__ void
ZInit(zstate& S, int N, const int* Q)
{
  S.N = N;
  S.R = 0;
  S.O = 0;
  for (int K = 0; K < 4; ++K)
    S.Nx[K] = Q[K];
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

/* v5 decoder: the detail coefficients of a level in unit-major raster layout (KRecon writes each non-empty unit's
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
  int Skip = 0;   // KLift3F debug (timing only): bit 0 skips the X lifting, bit 1 the Y lifting (halos still loaded)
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

/* a detail coefficient of the level at (X, Y, K) */
template <typename Real> __device__ __forceinline__ Real
CoefAt(const Real* C, const lift3_args& A, int X, int Y, int K)
{
  if (!A.Dn.Exps)
    return C[int64_t(K) * A.Nx * A.Ny + int64_t(Y) * A.Nx + X];
  const dense_desc& D = A.Dn;
  const int Qx = X & ((1 << D.Lb[0]) - 1), Qy = Y & ((1 << D.Lb[1]) - 1), Qz = K & ((1 << D.Lb[2]) - 1);
  const int Bk = (X >> D.Lb[0]) + D.NBx * ((Y >> D.Lb[1]) + D.NBy * (K >> D.Lb[2]));
  const bool Ax = A.Axes & 1, Ay = A.Axes & 2, Az = A.Axes & 4;
  const int Code = (Ax ? (Qx & 1) : 0) | (Ay ? (Qy & 1) << 1 : 0) | (Az ? (Qz & 1) << 2 : 0);
  if (!__ldg(&D.Exps[D.SubU[Code] + Bk]))
    return Real(0);
  const int R = (Ax ? Qx >> 1 : Qx) + ((Ay ? Qy >> 1 : Qy) << D.Ls[0]) + ((Az ? Qz >> 1 : Qz) << (D.Ls[0] + D.Ls[1]));
  return C[(D.SubOff[Code] + Bk) * D.NL + R];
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
    if (A.Skip & 1)
      ;
    else if (InX)
      RegLiftTile<Real, TX, TY, NB, 0>(T, 0, Wy, true);
    else if (Hx)
      TileLift<Real, TX, TY, NB, 0>(T, Gx0, Wx, A.Nx, 0, Wy, true);
    if (A.Skip & 2)
      ;
    else if (InY)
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

/* Inverse: coefficients Coef (dense Real, level dims) with the low pass taken from Low (dims Lx, Ly, Lz) at
the even positions of the lifted axes -> Out (type To, dense); output slices are lifted in batches of NB */
template <typename To, typename Real, int TX, int TY, int NB> __global__ void __launch_bounds__((TX + 8) * (TY + 8))
KLift3I(const Real* Coef, const Real* Low, To* Out, lift3_args A)
{
  extern __shared__ unsigned char SmemRaw[];
  constexpr int NT = (TX + 8) * (TY + 8);
  const int Hx = (A.Axes & 1) && A.Nx >= 2 ? 4 : 0, Hy = (A.Axes & 2) && A.Ny >= 2 ? 4 : 0;
  const bool LiftZ = (A.Axes & 4) && A.Nz >= 2;
  const int X0 = blockIdx.x * TX, Y0 = blockIdx.y * TY;
  const int Gx0 = Hx ? max(0, min(X0 - Hx, A.Nx - 12)) : X0, Gx1 = min(A.Nx, X0 + TX + Hx);
  const int Gy0 = Hy ? max(0, min(Y0 - Hy, A.Ny - 12)) : Y0, Gy1 = min(A.Ny, Y0 + TY + Hy);
  const int Wx = Gx1 - Gx0, Wy = Gy1 - Gy0;
  // interior tile: full halo on both lifted axes, the segments touch neither line end (register path)
  // per axis: full halo, the segment touches neither line end (register path along that axis)
  const bool InX = Hx && Gx0 == X0 - 4 && Gx1 == X0 + TX + 4 && Gx1 < A.Nx;
  const bool InY = Hy && Gy0 == Y0 - 4 && Gy1 == Y0 + TY + 4 && Gy1 < A.Ny;
  constexpr int Ld = TX + 8 + 1, SS = (TY + 8) * Ld;
  const Real Cz[4] = { Real(-Delta97), Real(-Gamma97), Real(-Beta97), Real(-Alpha97) };
  Real* T = (Real*)SmemRaw;
  Real* Ring = T + NB * SS;
  const int Tid = threadIdx.x, Ix = Tid % (TX + 8), Iy = Tid / (TX + 8);
  const bool Col = Ix < Wx && Iy < Wy;
  const int X = Gx0 + Ix, Y = Gy0 + Iy;
  Real* Rg = Ring + Tid;
  const int64_t Plane = int64_t(A.Nx) * A.Ny, LPlane = int64_t(A.Lx) * A.Ly;
  const int Sx = (A.Axes & 1) ? 1 : 0, Sy = (A.Axes & 2) ? 1 : 0, Sz = (A.Axes & 4) ? 1 : 0;
  const int Ox = X0 - Gx0, Nox = min(TX, A.Nx - X0), Oy = Y0 - Gy0, Noy = min(TY, A.Ny - Y0);
  int Pend = 0, PendO = 0; // slices waiting in T (block-uniform): PendO .. PendO + Pend - 1
  auto Flush = [&]() {
    if (!Pend)
      return;
    __syncthreads();
    if (InY)
      RegLiftTile<Real, TX, TY, NB, 1>(T, 0, Wx, false);
    else if (Hy)
      TileLift<Real, TX, TY, NB, 1>(T, Gy0, Wy, A.Ny, 0, Wx, false);
    if (InX)
      RegLiftTile<Real, TX, TY, NB, 0>(T, Oy, Noy, false);
    else if (Hx)
      TileLift<Real, TX, TY, NB, 0>(T, Gx0, Wx, A.Nx, Oy, Noy, false);
    for (int Idx = Tid; Idx < Nox * Noy * Pend; Idx += NT)
    {
      int Bs = Idx / (Nox * Noy), R = Idx - Bs * (Nox * Noy);
      int Jy = R / Nox, Jx = R % Nox;
      Out[(PendO + Bs) * Plane + int64_t(Y0 + Jy) * A.Nx + X0 + Jx] = AddOff<To, Real>(T[Bs * SS + (Oy + Jy) * Ld + Ox + Jx], A.Off);
    }
    __syncthreads();
    PendO += Pend;
    Pend = 0;
  };
  auto Slice = [&](int O, Real V) { // V: this column's sample at z = O after the Z inverse
    if (Col)
      T[Pend * SS + Iy * Ld + Ix] = V;
    ++Pend;
    if (Pend == NB)
      Flush();
  };
  auto Emit = [&](int O) { Slice(O, ZAt(Rg, NT, O)); };
  auto Fetch = [&](int K) -> Real {
    if (!Col)
      return Real(0);
    const bool IsLow = (!Sx || !(X & 1)) && (!Sy || !(Y & 1)) && (!Sz || !(K & 1));
    return IsLow ? Low[int64_t(K >> Sz) * LPlane + int64_t(Y >> Sy) * A.Lx + (X >> Sx)] : Coef[K * Plane + int64_t(Y) * A.Nx + X];
  };
  Real Next = Fetch(0);
  for (int K = 0; K < A.Nz; ++K)
  {
    Real V = Next;
    if (K + 1 < A.Nz)
      Next = Fetch(K + 1);
    if (LiftZ)
    {
      Rg[(K & (ZRing - 1)) * NT] = V * ((K & 1) ? Real(1.0 / K97) : Real(K97));
      ZStep(A, K, Cz, Rg, NT, Emit);
    }
    else
      Slice(K, V);
  }
  if (LiftZ)
    ZRun(A.ZStart, A.ZOps, A.Nz, A.Nz, Cz, Rg, NT, Emit);
  Flush();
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

template <typename Real, int TX, int TY, int NB> static size_t
Lift3SmemI()
{
  return sizeof(Real) * (size_t(NB) * (TY + 8) * (TX + 9) + size_t(ZRing) * (TX + 8) * (TY + 8));
}



/* ------------------------------------------------------------------------------------------------
Coder
------------------------------------------------------------------------------------------------ */

struct coder_tables
{
  const uint16_t* InvLeaf; // v5: per tree, raster index (x fastest over the subband grid) -> leaf index
  const subband_desc* Subbands;
  const tree_desc* Trees;
  const uint32_t* LeafPos;
  const chunk_desc* Chunks;
  const double* Weights;
  const float* WeightsF;    // float copies (float coder math)
  const float* InvWeightsF; // 1 / weight
  const df64* WeightsD;     // double-float copies (df64 transform)
  const df64* InvWeightsD;
  int BalFr, BalSy; // encoder: warp-partition weight per unit = frames (BalFr + max d count) + BalSy symbols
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

__device__ __forceinline__ bool
NodeExists(const unit_geo& G, int Depth, int Node)
{
  if (G.Full)
    return true;
  return LeafValid(G, __ldg(&G.LeafPos[int64_t(Node) * G.T->NodeLeaves[Depth]]));
}

/* Whether node (Depth, Node) is the last existing child of its parent */
__device__ __forceinline__ bool
IsLastChild(const unit_geo& G, int Depth, int Node)
{
  int Nc = G.T->NChildren[Depth - 1];
  int I = Node % Nc;
  if (G.Full)
    return I == Nc - 1;
  for (int J = Node + 1; J < Node - I + Nc; ++J)
    if (NodeExists(G, Depth, J))
      return false;
  return NodeExists(G, Depth, Node);
}

__device__ __forceinline__ int
Msb32(uint32_t M)
{
  return M ? 31 - __clz(M) : -1;
}

/* Shared memory of the coder kernels */
constexpr int LPT = 16; // leaves per thread (bit-sliced in 16-bit masks)

struct coder_smem
{
  uint16_t* PW;  // bit plane words: PW[b * BS + t] = bit b of the 16 magnitudes of thread t
  int8_t* Sig;   // significance plane of the internal nodes (NodeBase indexed, depths < Height), -1: not yet
  int* Buf;      // [2][3][32]: block scan buffers (two, alternating)
  uint8_t* Lut;  // [512] pext/pdep nibble tables
  uint32_t* IBuf; // encoder: the unit's internal-node bits (all planes)
};

__device__ __forceinline__ void
CoderSmem(unsigned char* Raw, int BS, int MaxInternal, coder_smem* S)
{
  size_t Off = 0;
  S->Buf = (int*)(Raw + Off);
  Off += 2 * 3 * 32 * 4;
  S->Lut = (uint8_t*)(Raw + Off);
  Off += 512;
  S->IBuf = (uint32_t*)(Raw + Off);
  Off += (size_t(MaxInternal) * MaxNP / 32 + 2) * 4;
  S->PW = (uint16_t*)(Raw + Off);
  Off += size_t(MaxNP) * BS * 2;
  S->Sig = (int8_t*)(Raw + Off);
}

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

__device__ __forceinline__ uint32_t
Pdep(uint32_t X, uint32_t M)
{
  uint32_t R = 0;
  int N = 0;
  while (M)
  {
    int I = __ffs(M) - 1;
    R |= ((X >> N) & 1u) << I;
    ++N;
    M &= M - 1;
  }
  return R;
}

/* branch-free pext/pdep of 16-bit masks with 4-bit tables (shared memory: Lut[0..255] pext, Lut[256..511] pdep,
index mask * 16 + bits) */
__device__ __forceinline__ void
FillLut(uint8_t* Lut)
{
  for (int I = threadIdx.x; I < 256; I += blockDim.x)
  {
    const uint32_t M = I >> 4, X = I & 15;
    Lut[I] = uint8_t(Pext(X, M));
    Lut[256 + I] = uint8_t(Pdep(X, M));
  }
}

__device__ __forceinline__ uint32_t
Pext16(const uint8_t* Lut, uint32_t X, uint32_t M)
{
  uint32_t R = 0;
  int N = 0;
#pragma unroll
  for (int K = 0; K < 4; ++K)
  {
    const uint32_t Mk = (M >> (4 * K)) & 15u, Xk = (X >> (4 * K)) & 15u;
    R |= uint32_t(Lut[Mk * 16 + Xk]) << N;
    N += __popc(Mk);
  }
  return R;
}

__device__ __forceinline__ uint32_t
Pdep16(const uint8_t* Lut, uint32_t V, uint32_t M)
{
  uint32_t R = 0;
#pragma unroll
  for (int K = 0; K < 4; ++K)
  {
    const uint32_t Mk = (M >> (4 * K)) & 15u;
    R |= uint32_t(Lut[256 + Mk * 16 + (V & 15u)]) << (4 * K);
    V >>= __popc(Mk);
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

/* stream bit i of a reversed region ending at End is at End - 1 - i: bits [Pos, Pos + Len) of the stream */
__device__ __forceinline__ uint32_t
GetRunRev(const uint32_t* W, uint64_t End, uint64_t Pos, int Len)
{
  if (Len <= 0)
    return 0;
  return __brev(GetRun(W, End - Pos - uint64_t(Len), Len)) >> (32 - Len);
}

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

/* BlockScan2 among the first Nt threads (named barrier 1) */
__device__ __forceinline__ void
BlockScan2N(int A, int B, int* Buf, int Nt, int* OffA, int* OffB, int* TotA, int* TotB)
{
  const int Lane = threadIdx.x & 31, Warp = threadIdx.x >> 5, NW = Nt >> 5;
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
  asm volatile("bar.sync 1, %0;" ::"r"(Nt) : "memory");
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

__device__ int GHistOn;
__device__ unsigned long long GHist[8 * 64 * 64]; // study: [class][parent plane][d]
__device__ unsigned long long GHist2[8 * 32 * 256]; // study: [class][parent plane][mask of significant children]
__device__ unsigned long long GHist3[8 * 64 * 64]; // study: [class][parent plane][d of significant children, not implied]

struct enc_out
{
  uint8_t* Exps;         // per unit: 0 = empty, else Top - Cut + 1
  uint32_t* Sizes;       // [unit * MaxNP + p] bits written while coding plane Cut + p
  uint64_t* UnitBase;    // bit offset of the unit's streams in the scratch
  uint32_t* Scratch;
  uint64_t* Cursor;
  uint64_t ScratchBits;
  int* Error;
  uint32_t* NonEmpty = nullptr; // v5: count of the level's non-empty units (the per-unit maxima heuristic)
  uint32_t* NFu = nullptr;      // v5: frames (significant internal nodes) per depth of a unit [depth * NFuStride + unit]
  int NFuStride = 0, NFuDepths = 0;
  int Stop = 0; // debug (timing only): KEncode5 returns after phase Stop (1 gather, 2 quantize, 3 tree, 4 planes, 5 counts)
  int V6 = 0;   // stream v6: v6 symbol counts, joint first refinement flags in the leaf planes, tails without those bits
  int JR = 1;   // v6: joint first refinement
};

/* Last existing child of internal group Gi at depth Dp (child index, -1: none) */
__device__ __forceinline__ int
LastChildOf(const unit_geo& G, int Dp, int Gi, int Nc)
{
  if (G.Full)
    return Nc - 1;
  for (int C = Nc - 1; C >= 0; --C)
    if (NodeExists(G, Dp, Gi * Nc + C))
      return C;
  return -1;
}

/* The internal-node segment of plane B (warp 0): for each depth 1 .. H - 1, [pass 1 bits][candidate bits].
Pass 1: the active children of significant parents that are not candidates (candidate: the last existing child
of a parent that became significant at B). Candidate bits: only for parents where an earlier child became
significant at B (otherwise the candidate is implied significant). Enc: Sig holds the final planes.
Returns the number of bits (warp-uniform). */
/* masks of the children of group Gi (depth Dp): existing, significant above B, significant at B (encoder) */
__device__ __forceinline__ void
GroupMasks(const unit_geo& G, int Dp, int Gi, int Nc, const int8_t* SigC, int B, uint32_t* Ex, uint32_t* Above,
           uint32_t* At)
{
  uint32_t E = 0, Ab = 0, A = 0;
  for (int Ch = 0; Ch < Nc; ++Ch)
  {
    const int J = Gi * Nc + Ch;
    const int Sv = SigC[J];
    if (!G.Full && !NodeExists(G, Dp, J))
      continue;
    E |= 1u << Ch;
    Ab |= uint32_t(Sv > B) << Ch;
    A |= uint32_t(Sv == B) << Ch;
  }
  *Ex = E;
  *Above = Ab;
  *At = A;
}

template <bool Enc>
__device__ __forceinline__ int
InternalSegment(const unit_geo& G, int H, int NLeaves, int B, int8_t* Sig, uint32_t* Wr, const uint32_t* Rd, uint64_t C0,
                uint64_t REnd = 0)
{
  const tree_desc& T = *G.T;
  const int Lane = threadIdx.x & 31;
  uint64_t C = C0;
  for (int Dp = 1; Dp < H; ++Dp)
  {
    const int Nc = T.NChildren[Dp - 1], Ngr = (NLeaves / T.NodeLeaves[Dp]) / Nc, Kg = (Ngr + 31) / 32;
    const int G0 = Lane * Kg, G1 = min(Ngr, G0 + Kg);
    const int PBase = T.NodeBase[Dp - 1];
    int8_t* SigC = Sig + T.NodeBase[Dp];
    /* pass 1 counts */
    int N1 = 0;
    for (int Gi = G0; Gi < G1; ++Gi)
    {
      const int Ps = Sig[PBase + Gi];
      if (Ps < B)
        continue;
      uint32_t Ex, Ab, At;
      GroupMasks(G, Dp, Gi, Nc, SigC, B, &Ex, &Ab, &At);
      const uint32_t Cand = Ps == B && Ex ? (1u << (31 - __clz(Ex))) : 0u;
      N1 += __popc(Ex & ~Ab & ~Cand);
    }
    int T1, O1 = WarpExcl(N1, &T1);
    uint64_t Pos = C + O1;
    auto Rb = [&](uint64_t Ps, int Ln) -> uint32_t { return REnd ? GetRunRev(Rd, REnd, Ps, Ln) : GetRun(Rd, Ps, Ln); };
    uint32_t LaneBits = (!Enc && N1 <= 32) ? Rb(Pos, N1) : 0u;
    uint32_t FlagG = 0, CandG = 0; // groups (relative to G0): a child significant in pass 1 / parent new at B
    for (int Gi = G0; Gi < G1; ++Gi)
    {
      const int Ps = Sig[PBase + Gi];
      if (Ps < B)
        continue;
      uint32_t Ex, Ab, At;
      GroupMasks(G, Dp, Gi, Nc, SigC, B, &Ex, &Ab, &At);
      const uint32_t Cand = Ps == B && Ex ? (1u << (31 - __clz(Ex))) : 0u;
      const uint32_t P1 = Ex & ~Ab & ~Cand;
      const int N = __popc(P1);
      uint32_t New;
      if (Enc)
      {
        New = At & P1;
        PutRun(Wr, Pos, Pext(At, P1), N);
      }
      else
      {
        uint32_t Bits;
        if (N1 <= 32)
        { // this lane's pass-1 bits were read at once
          Bits = LaneBits;
          LaneBits = N < 32 ? LaneBits >> N : 0u;
        }
        else
          Bits = Rb(Pos, N);
        New = Pdep(Bits, P1);
        for (uint32_t M = New; M; M &= M - 1)
          SigC[Gi * Nc + __ffs(M) - 1] = int8_t(B);
      }
      Pos += N;
      if (New)
        FlagG |= 1u << (Gi - G0);
      if (Cand)
        CandG |= 1u << (Gi - G0);
    }
    /* candidates */
    const int N2 = __popc(FlagG & CandG);
    int T2, O2 = WarpExcl(N2, &T2);
    Pos = C + T1 + O2;
    uint32_t CandBits = (!Enc && N2 <= 32) ? Rb(Pos, N2) : 0u;
    int CandN = 0;
    for (uint32_t M = CandG; M; M &= M - 1)
    {
      const int Gi = G0 + __ffs(M) - 1;
      uint32_t Ex, Ab, At;
      GroupMasks(G, Dp, Gi, Nc, SigC, B, &Ex, &Ab, &At);
      const int J = Gi * Nc + (31 - __clz(Ex));
      if ((FlagG >> (Gi - G0)) & 1)
      {
        if (Enc)
          PutRun(Wr, Pos, uint32_t(SigC[J] == B), 1);
        else if (N2 <= 32 ? ((CandBits >> CandN) & 1u) : Rb(Pos, 1))
          SigC[J] = int8_t(B);
        ++Pos;
        ++CandN;
      }
      else if (!Enc)
        SigC[J] = int8_t(B); // implied
    }
    C += uint64_t(T1 + T2);
    __syncwarp();
  }
  return int(C - C0);
}

/* Encoder: the bits of one internal depth Dp of plane B (warp-level), Phase 0: count (returns the depth's total
and keeps the lane offsets); Phase 1: write at C (the start of this depth's bits). Sig holds the final planes. */
__device__ __forceinline__ int
EncDepth(const unit_geo& G, int Dp, int NLeaves, int B, const int8_t* Sig, uint32_t* Wr, uint64_t C, int Phase,
         int* O1s, int* T1s, int* O2s)
{
  const tree_desc& T = *G.T;
  const int Lane = threadIdx.x & 31;
  const int Nc = T.NChildren[Dp - 1], Ngr = (NLeaves / T.NodeLeaves[Dp]) / Nc, Kg = (Ngr + 31) / 32;
  const int G0 = Lane * Kg, G1 = min(Ngr, G0 + Kg);
  const int PBase = T.NodeBase[Dp - 1];
  const int8_t* SigC = Sig + T.NodeBase[Dp];
  int N1 = 0, N2 = 0;
  uint64_t Pos = C + *O1s, Pos2 = C + *T1s + *O2s;
  for (int Gi = G0; Gi < G1; ++Gi)
  {
    const int Ps = Sig[PBase + Gi];
    if (Ps < B)
      continue;
    uint32_t Ex, Ab, At;
    GroupMasks(G, Dp, Gi, Nc, SigC, B, &Ex, &Ab, &At);
    const uint32_t Cand = Ps == B && Ex ? (1u << (31 - __clz(Ex))) : 0u;
    const uint32_t P1 = Ex & ~Ab & ~Cand;
    const int N = __popc(P1);
    const bool Flag = (At & P1) != 0;
    if (Phase == 1)
    {
      PutRun(Wr, Pos, Pext(At, P1), N);
      Pos += N;
      if (Cand && Flag)
        PutRun(Wr, Pos2++, uint32_t((At & Cand) != 0), 1);
    }
    N1 += N;
    N2 += (Cand && Flag) ? 1 : 0;
  }
  if (Phase == 0)
  {
    int T1, T2;
    *O1s = WarpExcl(N1, &T1);
    *O2s = WarpExcl(N2, &T2);
    *T1s = T1;
    return T1 + T2;
  }
  return 0;
}

/* Decoder: the internal-node bits of plane B (one warp), read from the reversed region ending at REnd at stream
position C0. SigM[parent] = mask of the parent's children already significant. Returns the number of bits. */
__device__ __forceinline__ int
DecInternal(const unit_geo& G, int H, int NLeaves, int B, int8_t* Sig, uint8_t* SigM, const uint32_t* Rd, uint64_t REnd,
            uint64_t C0)
{
  const tree_desc& T = *G.T;
  const int Lane = threadIdx.x & 31;
  uint64_t C = C0;
  for (int Dp = 1; Dp < H; ++Dp)
  {
    const int Nc = T.NChildren[Dp - 1], Ngr = (NLeaves / T.NodeLeaves[Dp]) / Nc, Kg = (Ngr + 31) / 32;
    const int G0 = Lane * Kg, G1 = min(Ngr, G0 + Kg);
    const int PBase = T.NodeBase[Dp - 1];
    int8_t* SigC = Sig + T.NodeBase[Dp];
    const uint32_t Full = (1u << Nc) - 1u;
    auto ExOf = [&](int Gi) -> uint32_t {
      if (G.Full)
        return Full;
      uint32_t E = 0;
      for (int Ch = 0; Ch < Nc; ++Ch)
        if (NodeExists(G, Dp, Gi * Nc + Ch))
          E |= 1u << Ch;
      return E;
    };
    int N1 = 0, NC = 0;
    for (int Gi = G0; Gi < G1; ++Gi)
    {
      const int Ps = Sig[PBase + Gi];
      if (Ps < B)
        continue;
      const uint32_t Ex = ExOf(Gi);
      const uint32_t Cand = Ps == B && Ex ? (1u << (31 - __clz(Ex))) : 0u;
      N1 += __popc(Ex & ~uint32_t(SigM[PBase + Gi]) & ~Cand);
    }
    int T1, O1 = WarpExcl(N1, &T1);
    uint64_t Pos = C + O1;
    uint32_t LaneBits = N1 <= 32 ? GetRunRev(Rd, REnd, Pos, N1) : 0u;
    uint32_t FlagG = 0, CandG = 0;
    for (int Gi = G0; Gi < G1; ++Gi)
    {
      const int Ps = Sig[PBase + Gi];
      if (Ps < B)
        continue;
      const uint32_t Ex = ExOf(Gi);
      const uint32_t Ab = SigM[PBase + Gi];
      const uint32_t Cand = Ps == B && Ex ? (1u << (31 - __clz(Ex))) : 0u;
      const uint32_t P1 = Ex & ~Ab & ~Cand;
      const int N = __popc(P1);
      uint32_t Bits;
      if (N1 <= 32)
      {
        Bits = LaneBits;
        LaneBits = N < 32 ? LaneBits >> N : 0u;
      }
      else
        Bits = GetRunRev(Rd, REnd, Pos, N);
      Pos += N;
      const uint32_t New = Pdep(Bits, P1);
      if (New)
      {
        SigM[PBase + Gi] = uint8_t(Ab | New);
        for (uint32_t M = New; M; M &= M - 1)
          SigC[Gi * Nc + __ffs(M) - 1] = int8_t(B);
        FlagG |= 1u << (Gi - G0);
      }
      if (Cand)
      {
        CandG |= 1u << (Gi - G0);
        NC += (New != 0);
      }
    }
    int T2, O2 = WarpExcl(NC, &T2);
    Pos = C + T1 + O2;
    uint32_t CandBits = NC <= 32 ? GetRunRev(Rd, REnd, Pos, NC) : 0u;
    int CandN = 0;
    for (uint32_t M = CandG; M; M &= M - 1)
    {
      const int Gi = G0 + __ffs(M) - 1;
      const uint32_t Ex = ExOf(Gi);
      const int Ch = 31 - __clz(Ex);
      bool Bit = true; // implied unless an earlier child became significant at B
      if ((FlagG >> (Gi - G0)) & 1)
      {
        Bit = NC <= 32 ? ((CandBits >> CandN) & 1u) : GetRunRev(Rd, REnd, Pos + CandN, 1);
        ++CandN;
      }
      if (Bit)
      {
        SigC[Gi * Nc + Ch] = int8_t(B);
        SigM[PBase + Gi] |= uint8_t(1u << Ch);
      }
    }
    C += uint64_t(T1 + T2);
    __syncwarp();
  }
  return int(C - C0);
}

/* Encoder: every internal-node bit of the unit at once (the final significance planes are known). Stream order:
plane P .. 0, depth 1 .. H - 1, [pass 1 of the groups in order][candidate bits of the groups in order]. Each thread
counts a contiguous range of (plane, depth, pass, group) entries, one block scan gives the offsets, then the bits go
to IBuf. PlaneBits[b] = internal bits of plane b. Returns the total (block-uniform). */
__device__ int
EncInternalAll(const unit_geo& G, int H, int NLeaves, int P, const int8_t* Sig, uint32_t* IBuf, int* Buf, int* PlaneBits)
{
  const tree_desc& T = *G.T;
  const int Tid = threadIdx.x, BS = blockDim.x;
  int GB[MaxDepth + 1]; // first group of each depth (groups: parents at depth Dp - 1)
  int Gt = 0;
  for (int Dp = 1; Dp < H; ++Dp)
  {
    GB[Dp] = Gt;
    Gt += (NLeaves / T.NodeLeaves[Dp]) / T.NChildren[Dp - 1];
  }
  GB[H] = Gt;
  const int NE = (P + 1) * 2 * Gt;
  const int Ce = (NE + BS - 1) / BS, E0 = min(NE, Tid * Ce), E1 = min(NE, E0 + Ce);
  auto Entry = [&](int I, uint32_t* Bits, int* Ent) -> int { // number of bits of entry I (and the bits)
    const int Pl = I / (2 * Gt), R = I - Pl * 2 * Gt;
    const int B = P - Pl;
    int Dp = 1;
    while (R >= 2 * GB[Dp + 1])
      ++Dp;
    const int Ngr = GB[Dp + 1] - GB[Dp], Rr = R - 2 * GB[Dp];
    const int Pass = Rr / Ngr, Gi = Rr - Pass * Ngr;
    *Ent = B;
    const int Ps = Sig[T.NodeBase[Dp - 1] + Gi];
    if (Ps < B)
      return 0;
    const int Nc = T.NChildren[Dp - 1];
    uint32_t Ex, Ab, At;
    GroupMasks(G, Dp, Gi, Nc, Sig + T.NodeBase[Dp], B, &Ex, &Ab, &At);
    const uint32_t Cand = Ps == B && Ex ? (1u << (31 - __clz(Ex))) : 0u;
    const uint32_t P1 = Ex & ~Ab & ~Cand;
    if (Pass == 0)
    {
      *Bits = Pext(At, P1);
      return __popc(P1);
    }
    if (Cand && (At & P1))
    {
      *Bits = (At & Cand) ? 1u : 0u;
      return 1;
    }
    return 0;
  };
  int Cnt = 0;
  for (int I = E0; I < E1; ++I)
  {
    uint32_t Bits;
    int B;
    const int N = Entry(I, &Bits, &B);
    if (N)
      atomicAdd(&PlaneBits[B], N);
    Cnt += N;
  }
  int Off, Dummy, Tot, Td;
  BlockScan2(Cnt, 0, Buf, &Off, &Dummy, &Tot, &Td);
  uint64_t Pos = uint64_t(Off);
  for (int I = E0; I < E1; ++I)
  {
    uint32_t Bits = 0;
    int B;
    const int N = Entry(I, &Bits, &B);
    if (N)
    {
      PutRun(IBuf, Pos, Bits, N);
      Pos += N;
    }
  }
  return Tot;
}

/* Leaf state of a thread: 16 leaves [16 t, 16 t + 16), groups of Ncp siblings (Ncp | 16) */
struct leaf_state
{
  uint32_t Valid, Last;
  int Ncp, NG, PBase; // groups of this thread, index of the parent of its first group
};

__device__ __forceinline__ void
LeafMasks(const leaf_state& L, int H, int P, int B, const int8_t* Sig, uint32_t* Open, uint32_t* Eq)
{
  uint32_t O = 0, E = 0;
  const uint32_t GM0 = (1u << L.Ncp) - 1u;
  for (int G = 0; G < L.NG; ++G)
  {
    int Ps = H > 0 ? Sig[L.PBase + G] : P;
    uint32_t Gm = GM0 << (G * L.Ncp);
    if (Ps >= B)
      O |= Gm;
    if (Ps == B)
      E |= Gm;
  }
  *Open = O;
  *Eq = E;
}

__device__ __forceinline__ uint32_t
GroupFlags(const leaf_state& L, uint32_t New1)
{
  uint32_t F = 0;
  const uint32_t GM0 = (1u << L.Ncp) - 1u;
  for (int G = 0; G < L.NG; ++G)
  {
    uint32_t Gm = GM0 << (G * L.Ncp);
    if (New1 & Gm)
      F |= Gm;
  }
  return F;
}

__device__ __forceinline__ void
LeafSetup(const unit_geo& G, int NLeaves, int H, int Tid, uint32_t Valid, leaf_state* L)
{
  const tree_desc& T = *G.T;
  L->Valid = Valid;
  L->Ncp = H > 0 ? T.NChildren[H - 1] : 1;
  int NL = max(0, min(LPT, NLeaves - Tid * LPT));
  L->NG = (NL + L->Ncp - 1) / L->Ncp;
  L->PBase = H > 0 ? T.NodeBase[H - 1] + (Tid * LPT) / L->Ncp : 0;
  uint32_t Last = 0;
  const uint32_t GM0 = (1u << L->Ncp) - 1u;
  for (int Gi = 0; Gi < L->NG; ++Gi)
  {
    uint32_t Vm = Valid & (GM0 << (Gi * L->Ncp));
    if (Vm)
      Last |= 1u << (31 - __clz(Vm));
  }
  L->Last = Last;
}

/* Ownership: thread t owns the leaves [16 t, 16 t + 16) (whole sibling groups). Plane B stream:
[internal segment (warp 0)][L1: per thread, signs of the leaves that became significant at B + 1, refinement
bits, pass-1 bits][L2: per thread, candidate bits]; after plane 0, a last segment with the signs of the leaves
that became significant at 0. Every per-thread count is known to the decoder before it reads the segment. */
template <typename Real> __global__ void
KEncode(const Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, enc_out Out)
{
  extern __shared__ unsigned char SmemRaw[];
  const int BS = blockDim.x, Tid = threadIdx.x, Warp = Tid >> 5;
  const int Sub = blockIdx.x % La.NSub, Bk = blockIdx.x / La.NSub;
  unit_geo G;
  UnitGeo(Tb, La, Bk, Sub, &G);
  const tree_desc& T = *G.T;
  const int NLeaves = T.NLeaves, H = T.Height;
  coder_smem Sm;
  CoderSmem(SmemRaw, BS, T.NodeBase[H], &Sm);
  FillLut(Sm.Lut);
  __shared__ double WarpMax[32];

  /* gather, weight, max (float math for a float transform; double for a double transform) */
  constexpr bool FM = sizeof(Real) == 4;
  float Vf[LPT];
  uint32_t Valid = 0;
  double MaxAbs = 0;
  float MaxF = 0;
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    Vf[K] = 0;
    int I = Tid * LPT + K;
    if (I < NLeaves)
    {
      uint32_t Pos = __ldg(&G.LeafPos[I]);
      if (G.Full || LeafValid(G, Pos))
      {
        int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
        if (FM)
        {
          float W = (__ldg(&G.Wxf[X * G.Stx]) * __ldg(&G.Wyf[Y * G.Sty])) * __ldg(&G.Wzf[Z * G.Stz]);
          Vf[K] = W * float(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]);
          MaxF = fmaxf(MaxF, fabsf(Vf[K]));
        }
        else
        {
          double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
          double V = W * double(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]);
          MaxAbs = fmax(MaxAbs, fabs(V));
        }
        Valid |= 1u << K;
      }
    }
  }
  if (FM)
    MaxAbs = MaxF;
  for (int D = 16; D > 0; D >>= 1)
    MaxAbs = fmax(MaxAbs, __shfl_xor_sync(0xFFFFFFFFu, MaxAbs, D));
  if ((Tid & 31) == 0)
    WarpMax[Warp] = MaxAbs;
  __syncthreads();
  if (Tid == 0)
  {
    double M = 0;
    for (int W = 0; W < BS / 32; ++W)
      M = fmax(M, WarpMax[W]);
    WarpMax[0] = M;
  }
  __syncthreads();
  MaxAbs = WarpMax[0];
  int TopAbs = -100000;
  if (MaxAbs > 0)
  {
    int E;
    frexp(MaxAbs + Rounding * ldexp(1.0, Cut), &E);
    TopAbs = E - 1;
  }
  if (!(MaxAbs > 0) || TopAbs < Cut)
  {
    if (Tid == 0)
    {
      Out.Exps[G.Unit] = 0;
      for (int Pl = 0; Pl < MaxNP; ++Pl)
        Out.Sizes[int64_t(G.Unit) * MaxNP + Pl] = 0;
    }
    return;
  }
  const int CutAbs = max(Cut, TopAbs - 61);
  const int P = TopAbs - CutAbs;
  if (P >= MaxNP || CutAbs != Cut)
  {
    if (Tid == 0)
    {
      atomicExch(Out.Error, 1);
      Out.Exps[G.Unit] = 0;
      for (int Pl = 0; Pl < MaxNP; ++Pl)
        Out.Sizes[int64_t(G.Unit) * MaxNP + Pl] = 0;
    }
    return;
  }
  /* quantize (as the CPU: u64(i64(|v| * 2^-CutAbs + Rounding))), bit planes; float when the planes fit */
  const double Scale = ldexp(1.0, -CutAbs);
  uint32_t M[LPT];
  uint32_t Neg = 0;
  const uint32_t MMax = P >= 31 ? 0xFFFFFFFFu : ((2u << P) - 1u);
  if (FM && P <= 22)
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
  { // double: recompute the weighted values
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      M[K] = 0;
      if ((Valid >> K) & 1)
      {
        uint32_t Pos = __ldg(&G.LeafPos[Tid * LPT + K]);
        int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
        double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
        double V = W * double(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]);
        M[K] = min(uint32_t(int64_t(fabs(V) * Scale + Rounding)), MMax);
        if (V < 0)
          Neg |= 1u << K;
      }
    }
  }
  for (int B = 0; B <= P; ++B)
  {
    uint32_t W = 0;
#pragma unroll
    for (int K = 0; K < LPT; ++K)
      W |= ((M[K] >> B) & 1u) << K;
    Sm.PW[B * BS + Tid] = uint16_t(W);
  }
  leaf_state L;
  LeafSetup(G, NLeaves, H, Tid, Valid, &L);
  /* significance planes of the internal nodes: leaf parents from the bit planes, then max of the children */
  if (H > 0)
  {
    uint32_t Done = 0;
    const uint32_t GM0 = (1u << L.Ncp) - 1u;
    for (int B = P; B >= 0; --B)
    {
      uint32_t W = Sm.PW[B * BS + Tid];
      for (int Gi = 0; Gi < L.NG; ++Gi)
        if (!((Done >> Gi) & 1) && (W & (GM0 << (Gi * L.Ncp))))
        {
          Sm.Sig[L.PBase + Gi] = int8_t(B);
          Done |= 1u << Gi;
        }
    }
    for (int Gi = 0; Gi < L.NG; ++Gi)
      if (!((Done >> Gi) & 1))
        Sm.Sig[L.PBase + Gi] = -1;
  }
  __syncthreads();
  for (int Dp = H - 2; Dp >= 0; --Dp)
  {
    int Nd = NLeaves / T.NodeLeaves[Dp], Nc = T.NChildren[Dp];
    for (int J = Tid; J < Nd; J += BS)
    {
      int S = -1;
      for (int C = 0; C < Nc; ++C)
        S = max(S, int(Sm.Sig[T.NodeBase[Dp + 1] + J * Nc + C]));
      Sm.Sig[T.NodeBase[Dp] + J] = int8_t(S);
    }
    __syncthreads();
  }
  const int NInternal = T.NodeBase[H];
  if (GHistOn)
  { // study: (class, parent plane, d = parent - child plane (parent + 1: never)) of every coded node
    for (int Dp = 1; Dp < H; ++Dp)
    {
      const int Nc = T.NChildren[Dp - 1], Nd = NLeaves / T.NodeLeaves[Dp];
      for (int J = Tid; J < Nd; J += BS)
      {
        if (!NodeExists(G, Dp, J))
          continue;
        const int Ps = Sm.Sig[T.NodeBase[Dp - 1] + J / Nc];
        if (Ps < 0)
          continue;
        const int Sc = Sm.Sig[T.NodeBase[Dp] + J];
        if (IsLastChild(G, Dp, J))
        {
          bool Other = false;
          for (int C = J - J % Nc; C < J; ++C)
            Other = Other || (NodeExists(G, Dp, C) && Sm.Sig[T.NodeBase[Dp] + C] == Ps);
          if (!Other)
            continue; // implied
        }
        const int D = Sc < 0 ? Ps + 1 : Ps - Sc;
        atomicAdd(&GHist[(H - Dp) * 4096 + Ps * 64 + D], 1ull);
      }
    }
    for (int K = 0; K < LPT; ++K)
    {
      if (!((Valid >> K) & 1))
        continue;
      const int Gi = K / L.Ncp;
      const int Ps = H > 0 ? Sm.Sig[L.PBase + Gi] : P;
      if (Ps < 0)
        continue;
      const int Sc = M[K] ? 31 - __clz(M[K]) : -1;
      if (H > 0 && ((L.Last >> K) & 1))
      {
        bool Other = false;
        for (int C = Gi * L.Ncp; C < K; ++C)
          Other = Other || (((Valid >> C) & 1) && M[C] && 31 - __clz(M[C]) == Ps);
        if (!Other)
          continue;
      }
      const int D = Sc < 0 ? Ps + 1 : Ps - Sc;
      atomicAdd(&GHist[Ps * 64 + D], 1ull);
    }
  }

  /* reserve an upper bound of the unit's bits (word aligned, zeroed by this block) */
  uint64_t UBase;
  {
    __shared__ uint64_t SBase;
    __shared__ int SValid;
    if (Tid == 0)
      SValid = 0;
    __syncthreads();
    atomicAdd(&SValid, __popc(Valid));
    __syncthreads();
    const uint64_t Bound = uint64_t(P + 1) * uint64_t(SValid + NInternal) + uint64_t(SValid) + 64;
    const uint64_t Words = (Bound + 31) / 32;
    if (Tid == 0)
    {
      SBase = atomicAdd((unsigned long long*)Out.Cursor, (unsigned long long)(Words * 32));
      if (SBase + Words * 32 > Out.ScratchBits)
        atomicExch(Out.Error, 2);
    }
    __syncthreads();
    UBase = SBase;
    if (UBase + Words * 32 > Out.ScratchBits)
      return;
    for (uint64_t W = Tid; W < Words; W += BS)
      Out.Scratch[UBase / 32 + W] = 0;
    for (int W = Tid; W < (NInternal * (P + 1) + 63) / 32; W += BS)
      Sm.IBuf[W] = 0;
    __syncthreads();
  }

  uint64_t Cur = UBase; // leaf stream (forward); the internal-node bits go to IBuf, appended reversed at the end
  __shared__ int PlaneInt[MaxNP];
  if (Tid < MaxNP)
    PlaneInt[Tid] = 0;
  __syncthreads();
  int IntCur = H >= 2 ? EncInternalAll(G, H, NLeaves, P, Sm.Sig, Sm.IBuf, Sm.Buf + 96, PlaneInt) : 0;
  __syncthreads(); // PlaneInt complete
  uint32_t SigL = 0, SignPrev = 0;
  int BufI = 0;
  for (int B = P; B >= 0; --B)
  {
    int* Buf = Sm.Buf + BufI * 96;
    BufI ^= 1;
    const uint32_t W = Sm.PW[B * BS + Tid];
    uint32_t Open, Eq;
    LeafMasks(L, H, P, B, Sm.Sig, &Open, &Eq);
    const uint32_t Act = Open & L.Valid & ~SigL;
    const uint32_t Cand = Act & L.Last & Eq;
    const uint32_t P1 = Act & ~Cand;
    const uint32_t New1 = W & P1;
    const uint32_t Fl = GroupFlags(L, New1);
    const uint32_t C2 = Cand & Fl;
    const uint32_t New = New1 | (Cand & ~Fl) | (W & C2);
    const int Ns = __popc(SignPrev), Np = __popc(P1), N2 = __popc(C2);
    const int Lw = B + 2; // per leaf significant at B + 1: its sign and its B + 1 refinement bits
    const uint32_t R2 = Pext16(Sm.Lut, W, C2);
    int O1, O2, T1, T2;
    BlockScan2(Ns * Lw + Np, N2, Buf, &O1, &O2, &T1, &T2);
    const int In = H >= 2 ? PlaneInt[B] : 0;
    {
      uint64_t Pw = Cur + O1;
      const uint32_t Low = (B + 1) >= 32 ? 0xFFFFFFFFu : ((1u << (B + 1)) - 1u);
#pragma unroll
      for (int K = 0; K < LPT; ++K)
        if ((SignPrev >> K) & 1)
        {
          const uint32_t V = ((Neg >> K) & 1u) | ((M[K] & Low) << 1);
          PutRun(Out.Scratch, Pw, V, Lw);
          Pw += Lw;
        }
      PutRun(Out.Scratch, Pw, Pext16(Sm.Lut, W, P1), Np);
    }
    PutRun(Out.Scratch, Cur + T1 + O2, R2, N2);
    if (Tid == 0)
      Out.Sizes[int64_t(G.Unit) * MaxNP + (B + CutAbs - Cut)] = uint32_t(In + T1 + T2);
    Cur += uint64_t(T1 + T2);
    SigL |= New;
    SignPrev = New;
  }
  { // signs of the leaves that became significant at plane 0
    int* Buf = Sm.Buf + BufI * 96;
    const int Ns = __popc(SignPrev);
    int O1, O2, T1, T2;
    BlockScan2(Ns, 0, Buf, &O1, &O2, &T1, &T2);
    PutRun(Out.Scratch, Cur + O1, Pext16(Sm.Lut, Neg, SignPrev), Ns); // B = -1: sign only
    Cur += uint64_t(T1);
    __syncthreads(); // IBuf complete
    const uint64_t End = Cur + uint64_t(IntCur);
    for (int J = Tid; J * 32 < IntCur; J += BS)
    {
      const int Len = min(32, IntCur - J * 32);
      const uint32_t V = Len == 32 ? Sm.IBuf[J] : (Sm.IBuf[J] & ((1u << Len) - 1u));
      PutRun(Out.Scratch, End - uint64_t(J) * 32 - Len, __brev(V) >> (32 - Len), Len);
    }
    if (Tid == 0)
    {
      Out.Sizes[int64_t(G.Unit) * MaxNP + (CutAbs - Cut)] += uint32_t(T1);
      Out.UnitBase[G.Unit] = UBase;
      Out.Exps[G.Unit] = uint8_t(TopAbs - Cut + 1);
      for (int Pl = P + 1; Pl < MaxNP; ++Pl)
        Out.Sizes[int64_t(G.Unit) * MaxNP + Pl] = 0;
    }
  }
}


struct dec_in
{
  const uint8_t* Exps;
  const uint64_t* UnitOff;   // bit offset of each unit's streams in the payload
  const uint32_t* UnitBits;  // bits of each unit
  const uint32_t* Payload;
  double RecOffset;
  int Stats, Level; // unused (statistics of the former layout)
  const uint32_t* Payload1 = nullptr; // v5: payload words >= PayWs (the stored part, read in place in the stream)
  uint64_t PayWs = ~uint64_t(0);      // ... words below: Payload (the bytes the rANS states carry)
  int V6 = 0;                         // v6: leaf planes carry the joint first refinement bits
};

/* GetRun over a payload split at word Ws: words [0, Ws) in W0, the others at W1 + (w - Ws) */
__device__ __forceinline__ uint32_t
GetRun2(const uint32_t* W0, const uint32_t* W1, uint64_t Ws, uint64_t Off, int Len)
{
  if (Len <= 0)
    return 0;
  const uint64_t Wd = Off >> 5;
  const int Sh = int(Off & 31);
  uint64_t X = __ldg(Wd < Ws ? W0 + Wd : W1 + (Wd - Ws));
  if (Sh + Len > 32)
    X |= uint64_t(__ldg(Wd + 1 < Ws ? W0 + Wd + 1 : W1 + (Wd + 1 - Ws))) << 32;
  const uint32_t R = uint32_t(X >> Sh);
  return Len == 32 ? R : (R & ((1u << Len) - 1));
}

constexpr int StatCls = 40;
constexpr int StatRel = 8;
__device__ unsigned long long GStats[MaxLevels * StatRel * StatCls * 2];

template <typename Real> __global__ void
KDecode(Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, dec_in In)
{ // blockDim.x = BS + 32: BS leaf threads (named barrier 1) and one warp for the internal nodes
  extern __shared__ unsigned char SmemRaw[];
  const int BS = blockDim.x - 32, Tid = threadIdx.x;
  __shared__ int IntDone, LeafDone;
  const int Sub = blockIdx.x % La.NSub, Bk = blockIdx.x / La.NSub;
  unit_geo G;
  UnitGeo(Tb, La, Bk, Sub, &G);
  const int E = In.Exps[G.Unit];
  if (E == 0)
  { // empty unit: zeros (the level array is not cleared beforehand)
    const int NL = G.T->NLeaves;
    for (int I = Tid; I < NL; I += blockDim.x)
    {
      uint32_t Pos = __ldg(&G.LeafPos[I]);
      if (G.Full || LeafValid(G, Pos))
      {
        int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
        A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz] = Real(0);
      }
    }
    return;
  }
  const tree_desc& T = *G.T;
  const int NLeaves = T.NLeaves, H = T.Height;
  coder_smem Sm;
  CoderSmem(SmemRaw, BS, T.NodeBase[H], &Sm);
  const int TopAbs = Cut + E - 1, CutAbs = Cut, P = TopAbs - CutAbs;
  const int NInternal = T.NodeBase[H];
  FillLut(Sm.Lut);
  for (int J = Tid; J < NInternal; J += blockDim.x)
  {
    Sm.Sig[J] = J == 0 ? int8_t(P) : int8_t(-1);
    ((uint8_t*)Sm.IBuf)[J] = 0;
  }
  if (Tid == 0)
  {
    IntDone = P + 1;
    LeafDone = P + 1;
  }
  uint32_t Valid = 0;
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    int I = Tid * LPT + K;
    if (Tid < BS && I < NLeaves && (G.Full || LeafValid(G, __ldg(&G.LeafPos[I]))))
      Valid |= 1u << K;
  }
  leaf_state L;
  LeafSetup(G, NLeaves, H, Tid, Valid, &L);
  uint64_t Cur = In.UnitOff[G.Unit];
  const uint64_t UEnd = Cur + In.UnitBits[G.Unit];
  { // pull the unit's bits into L1 (one load per 128-byte line, all threads in parallel)
    const uint64_t W0 = Cur >> 5, W1 = (UEnd + 31) >> 5;
    uint32_t Acc = 0;
    for (uint64_t W = (W0 & ~uint64_t(31)) + uint64_t(Tid) * 32; W < W1; W += uint64_t(blockDim.x) * 32)
      Acc ^= __ldg(&In.Payload[W]);
    asm volatile("" ::"r"(Acc));
  }
  __syncthreads();
  if (Tid >= BS)
  { // the internal-node warp: all planes, reading the reversed region at the end of the unit, ahead of the leaves
    if (H >= 2)
    {
      uint64_t IPos = 0;
      for (int B = P; B >= 0; --B)
      {
        if (In.Stats == 8) // debug: lock-step with the leaves
          while (*(volatile int*)&LeafDone > B + 1)
            __nanosleep(20);
        if (In.Stats == 7) // debug: the previous internal decoder
          IPos += uint64_t(InternalSegment<false>(G, H, NLeaves, B, Sm.Sig, nullptr, In.Payload, IPos, UEnd));
        else
          IPos += uint64_t(DecInternal(G, H, NLeaves, B, Sm.Sig, (uint8_t*)Sm.IBuf, In.Payload, UEnd, IPos));
        __threadfence_block(); // every lane's Sig writes before the flag
        __syncwarp();
        if ((Tid & 31) == 0)
          *(volatile int*)&IntDone = B;
      }
    }
    return;
  }
  uint32_t* Mags = (uint32_t*)Sm.PW; // decoder: magnitudes [k * BS + t] (same size as the encoder's bit planes)
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    Mags[K * BS + Tid] = 0;
  uint32_t SigL = 0, SignPrev = 0, Neg = 0;
  for (int B = P; B >= 0; --B)
  {
    int* Buf = Sm.Buf + 96; // second scan of the plane (the first uses Sm.Buf): consecutive scans alternate
    if (H >= 2)
    {
      while (*(volatile int*)&IntDone > B)
        __nanosleep(20);
      __threadfence_block();
    }
    uint32_t Open, Eq;
    LeafMasks(L, H, P, B, Sm.Sig, &Open, &Eq);
    const uint32_t Act = Open & L.Valid & ~SigL;
    const uint32_t Cand = Act & L.Last & Eq;
    const uint32_t P1 = Act & ~Cand;
    const int Ns = __popc(SignPrev), Np = __popc(P1);
    const int Lw = B + 2;
    int O1, O2, T1, T2;
    int* Buf2 = Sm.Buf; // first scan of the plane
    BlockScan2N(Ns * Lw + Np, 0, Buf2, BS, &O1, &O2, &T1, &T2);
    uint64_t Pr = Cur + O1;
    for (uint32_t Mk = SignPrev; Mk; Mk &= Mk - 1)
    { // leaves significant at B + 1: sign, then the B + 1 low bits of the magnitude
      const int K = __ffs(Mk) - 1;
      const uint32_t V = GetRun(In.Payload, Pr, Lw);
      Pr += Lw;
      Neg |= (V & 1u) << K;
      Mags[K * BS + Tid] = (1u << (B + 1)) | (V >> 1);
    }
    const uint32_t New1 = Pdep16(Sm.Lut, GetRun(In.Payload, Pr, Np), P1);
    const uint32_t Fl = GroupFlags(L, New1);
    const uint32_t C2 = Cand & Fl;
    const int N2 = __popc(C2);
    int O3, O4, T3, T4;
    BlockScan2N(N2, 0, Buf, BS, &O3, &O4, &T3, &T4);
    const uint32_t R2 = GetRun(In.Payload, Cur + T1 + O3, N2);
    const uint32_t New = New1 | (Cand & ~Fl) | Pdep16(Sm.Lut, R2, C2);
    Cur += uint64_t(T1 + T3);
    SigL |= New;
    SignPrev = New;
    if (Tid == 0)
      *(volatile int*)&LeafDone = B;
  }
  {
    int* Buf = Sm.Buf; // follows a second scan
    const int Ns = __popc(SignPrev);
    int O1, O2, T1, T2;
    BlockScan2N(Ns, 0, Buf, BS, &O1, &O2, &T1, &T2);
    Neg |= Pdep16(Sm.Lut, GetRun(In.Payload, Cur + O1, Ns), SignPrev);
    for (uint32_t Mk = SignPrev; Mk; Mk &= Mk - 1)
      Mags[(__ffs(Mk) - 1) * BS + Tid] = 1u;
  }
  /* magnitudes from the bit planes, dequantize and scatter (as DecodeSubbandTree + DecodeSubbandV11) */
  uint32_t M[LPT];
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    M[K] = Mags[K * BS + Tid];
  const double Scale = ldexp(1.0, CutAbs);
  const double Bias = In.RecOffset - Rounding;
  const bool FMd = sizeof(Real) == 4 && P <= 22;
  const float ScaleF = float(Scale), BiasF = float(Bias);
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    int I = Tid * LPT + K;
    if (!((Valid >> K) & 1))
      continue;
    uint32_t Pos = __ldg(&G.LeafPos[I]);
    int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
    if (M[K] == 0)
    {
      A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz] = Real(0);
      continue;
    }
    if (FMd)
    {
      float Iw = (__ldg(&G.Ixf[X * G.Stx]) * __ldg(&G.Iyf[Y * G.Sty])) * __ldg(&G.Izf[Z * G.Stz]);
      float Vv = (float(M[K]) + BiasF) * ScaleF * Iw;
      A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz] = Real(((Neg >> K) & 1) ? -Vv : Vv);
      continue;
    }
    double Vv = (double(M[K]) + Bias) * Scale;
    if ((Neg >> K) & 1)
      Vv = -Vv;
    double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
    A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz] = Real(Vv / W);
  }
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
constexpr int NDCtx = 256;  // d contexts: class * 32 + Ep
constexpr int DStride = 34; // cumulative frequencies per d context (d <= 31: 33 used)
constexpr int NMCtx = 48;   // mask contexts: class * 6 + bucket(Ep)
constexpr int MStride = 258;
constexpr int DLutBits = 7, MLutBits = 8; // decoder slot -> first candidate symbol (finer buckets: shorter search)
constexpr int CumMBase = NDCtx * DStride; // the mask tables follow the d tables
constexpr int NCum = CumMBase + NMCtx * MStride;
constexpr int HistN = NDCtx * 32 + NMCtx * 256; // histogram keys: d: ctx * 32 + d; masks: NDCtx * 32 + ctx * 256 + m
constexpr int LutMBase = NDCtx << DLutBits;
constexpr int NLut = LutMBase + (NMCtx << MLutBits);

__host__ __device__ __forceinline__ int
EpBucket(int Ep)
{
  return Ep <= 2 ? Ep : Ep <= 4 ? 3 : Ep <= 7 ? 4 : 5;
}

/* per-unit node planes: the depths one after the other, each padded to 16 bytes (the leaves last) */
static void
V5Layout(tree_desc* T)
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
V5DepthBase(const tree_desc& T, int Dp)
{
  return T.VBase[min(Dp, T.Height)];
}

__host__ __device__ __forceinline__ int
V5LeafOff(const tree_desc& T)
{
  return T.VBase[T.Height];
}

__host__ __device__ __forceinline__ int
V5Stride(const tree_desc& T)
{
  return T.VStride;
}

struct v5_args
{
  coder_tables Tb;
  int NTrees;
  const level_args* La; // per level (device memory)
  const int* UnitChunk;
  const uint8_t* Exps;
  int8_t* V;
  int NU;
};

/* what the symbol coder needs of a unit: its tree and the valid extent of its subband grid (partial units) */
struct v5_geo
{
  const tree_desc* T;
  const uint32_t* LeafPos;
  int SbV[3];
  bool Full;
};

/* Trees: the tree table to point into (shared memory copy, or A.Tb.Trees) */
__device__ __forceinline__ int8_t*
V5Unit(const v5_args& A, int U, v5_geo* G, const tree_desc* Trees)
{
  const int C = A.UnitChunk[U];
  const chunk_desc& Cd = A.Tb.Chunks[C];
  const level_args& La = A.La[Cd.Level];
  const subband_desc& S = A.Tb.Subbands[Cd.Sub];
  const int Bk = U - Cd.UnitBase;
  const int Bx = Bk % La.NB.x, By = (Bk / La.NB.x) % La.NB.y, Bz = Bk / (La.NB.x * La.NB.y);
  const int O[3] = { Bx * La.BD.x, By * La.BD.y, Bz * La.BD.z };
  const int LDa[3] = { La.LD.x, La.LD.y, La.LD.z }, BDa[3] = { La.BD.x, La.BD.y, La.BD.z };
  bool Full = true;
  for (int Ax = 0; Ax < 3; ++Ax)
  {
    const int Valid = min(BDa[Ax], LDa[Ax] - O[Ax]);
    const int V = Valid <= S.From[Ax] ? 0 : min(S.Dims[Ax], (Valid - S.From[Ax] + S.Strd[Ax] - 1) / S.Strd[Ax]);
    G->SbV[Ax] = V;
    Full = Full && V == S.Dims[Ax];
  }
  G->Full = Full;
  G->T = Trees + S.Tree;
  G->LeafPos = A.Tb.LeafPos + G->T->LeafPosBase;
  return A.V + Cd.NodeBase + int64_t(Bk) * G->T->VStride;
}

__device__ __forceinline__ bool
V5Exists(const v5_geo& G, int Dp, int J)
{
  if (G.Full)
    return true;
  const uint32_t Pos = __ldg(&G.LeafPos[Dp >= G.T->Height ? int64_t(J) : int64_t(J) * G.T->NodeLeaves[Dp]]);
  return int(Pos & 0x3FF) < G.SbV[0] && int((Pos >> 10) & 0x3FF) < G.SbV[1] && int((Pos >> 20) & 0x3FF) < G.SbV[2];
}

/* copy of the tree table in shared memory */
__device__ __forceinline__ void
V5LoadTrees(const v5_args& A, tree_desc* Sm)
{
  const int N = A.NTrees * int(sizeof(tree_desc) / 4);
  for (int I = threadIdx.x; I < N; I += blockDim.x)
    ((uint32_t*)Sm)[I] = ((const uint32_t*)A.Tb.Trees)[I];
}

/* Per-unit data of the symbol coder (host-built): node-plane offset, tree, valid extent (partial units) */
struct uinfo
{
  int64_t NodeOff;
  int Tree;
  uint32_t Sb; // SbV[0] | SbV[1] << 10 | SbV[2] << 20 | Full << 30
};

/* container scalars for one host read: top-table bits, last segment offset, last unit offset, last segment length,
last unit total, error flag, symbol total */
__global__ void
KScalars(const uint64_t* TopBits, const uint64_t* LastSegOff, const uint64_t* LastUnitOff, const uint32_t* LastSegLen,
         const uint32_t* LastTot, const int* Err, const uint64_t* TotSym, uint64_t* Out)
{
  if (threadIdx.x == 0)
  {
    Out[0] = *TopBits;
    Out[1] = *LastSegOff;
    Out[2] = *LastUnitOff;
    Out[3] = *LastSegLen;
    Out[4] = *LastTot;
    Out[5] = uint64_t(*Err);
    Out[6] = TotSym ? *TotSym : 0;
  }
}

__global__ void
KPassTot(const uint32_t* Cnt, const uint64_t* Base, int NU, uint64_t* Tot)
{
  *Tot = NU ? Base[NU - 1] + Cnt[NU - 1] : 0;
}

__host__ __device__ __forceinline__ int
HistKey(int Cx, int Sy)
{
  return Cx < NDCtx ? Cx * 32 + Sy : NDCtx * 32 + (Cx - NDCtx) * 256 + Sy;
}

/* encoder: (context, symbol) packed in 16 bits: d symbols Cx * 32 + d (the histogram key), split masks
0x8000 | (Cx - NDCtx) << 8 | mask */
__device__ __forceinline__ uint16_t
PackSym(int Cx, int Sy)
{
  return Cx < NDCtx ? uint16_t((Cx << 5) | Sy) : uint16_t(0x8000 | ((Cx - NDCtx) << 8) | Sy);
}

__device__ __forceinline__ int
PackedKey(uint32_t P)
{
  return (P & 0x8000u) ? NDCtx * 32 + int(P & 0x7FFFu) : int(P);
}

/* encoder: histogram of (context, symbol) (warp-aggregated shared-memory counts) */
__global__ void __launch_bounds__(1024)
KHist(const uint16_t* Pk, const uint64_t* Tot, unsigned* Hist, int HistAgg)
{
  extern __shared__ unsigned Hs[]; // [HistN]
  for (int I = threadIdx.x; I < HistN; I += blockDim.x)
    Hs[I] = 0;
  __syncthreads();
  const uint64_t N = *Tot;
  const uint64_t Step = uint64_t(gridDim.x) * blockDim.x * 8;
  for (uint64_t I = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8; I < N; I += Step)
  {
    if (I + 8 <= N)
    { // 8 symbols: one 128-bit load
      const uint4 Q = *(const uint4*)(Pk + I);
      const uint32_t W[4] = { Q.x, Q.y, Q.z, Q.w };
      if (HistAgg == 0)
      {
#pragma unroll
        for (int K = 0; K < 4; ++K)
        {
          atomicAdd(&Hs[PackedKey(W[K] & 0xFFFFu)], 1u);
          atomicAdd(&Hs[PackedKey(W[K] >> 16)], 1u);
        }
      }
      else if (HistAgg == 1)
      { // runs of equal keys within the thread's 8 symbols: one atomic per run (hot keys contend otherwise)
        uint32_t Cur = W[0] & 0xFFFFu, Cn = 0;
#pragma unroll
        for (int K = 0; K < 8; ++K)
        {
          const uint32_t P = (W[K >> 1] >> (16 * (K & 1))) & 0xFFFFu;
          if (P != Cur)
          {
            atomicAdd(&Hs[PackedKey(Cur)], Cn);
            Cur = P;
            Cn = 0;
          }
          ++Cn;
        }
        atomicAdd(&Hs[PackedKey(Cur)], Cn);
      }
      else
      { // equal keys of the warp aggregated (one atomic per distinct key and symbol slot)
        const unsigned Am = __activemask();
#pragma unroll
        for (int K = 0; K < 8; ++K)
        {
          const uint32_t P = (W[K >> 1] >> (16 * (K & 1))) & 0xFFFFu;
          const unsigned Mm = __match_any_sync(Am, P);
          if ((threadIdx.x & 31) == __ffs(Mm) - 1)
            atomicAdd(&Hs[PackedKey(P)], unsigned(__popc(Mm)));
        }
      }
    }
    else
      for (uint64_t J = I; J < N; ++J)
        atomicAdd(&Hs[PackedKey(Pk[J])], 1u);
  }
  __syncthreads();
  for (int I = threadIdx.x; I < HistN; I += blockDim.x)
    if (Hs[I])
      atomicAdd(&Hist[I], Hs[I]);
}

/* encoder model, one warp per context: normalized 12-bit frequencies (every symbol seen keeps >= 1; the excess is
taken from the largest frequencies, the deficit given to the most frequent symbol), cumulative table, presence flag */
__global__ void __launch_bounds__(32)
KNormFreq(const unsigned* Hist, uint16_t* Cum, uint8_t* Pres, uint2* STab, uint4* ETab)
{
  const int Cx = blockIdx.x, Lane = threadIdx.x;
  const bool Dc = Cx < NDCtx;
  const int N = Dc ? (Cx & 31) + 1 : 256, St = Dc ? DStride : MStride;
  uint16_t* Cm = Cum + (Dc ? Cx * DStride : CumMBase + (Cx - NDCtx) * MStride);
  unsigned C[8];
  int F[8];
  uint64_t Tot = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    C[K] = Sy < N ? Hist[HistKey(Cx, Sy)] : 0u;
    Tot += C[K];
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
    Tot += __shfl_xor_sync(0xFFFFFFFFu, Tot, D);
  if (Lane == 0)
    Pres[Cx] = Tot != 0;
  if (!Tot)
  {
    for (int S = Lane; S < St; S += 32)
      Cm[S] = uint16_t(S == 0 ? 0 : 1 << RansQ);
    return;
  }
  int Sum = 0;
  uint64_t BigKey = 0; // the first most frequent symbol: (count << 32) | ~symbol
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    const int Sy = Lane + 32 * K;
    F[K] = C[K] ? int(max(uint64_t(1), (uint64_t(C[K]) * (1u << RansQ) + Tot / 2) / Tot)) : 0;
    Sum += F[K];
    if (Sy < N)
      BigKey = max(BigKey, (uint64_t(C[K]) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(Sy)));
  }
#pragma unroll
  for (int D = 16; D > 0; D >>= 1)
  {
    Sum += __shfl_xor_sync(0xFFFFFFFFu, Sum, D);
    BigKey = max(BigKey, __shfl_xor_sync(0xFFFFFFFFu, BigKey, D));
  }
  while (Sum > (1 << RansQ))
  { // the first largest frequency > 1
    uint32_t Key = 0;
#pragma unroll
    for (int K = 0; K < 8; ++K)
      if (F[K] > 1)
        Key = max(Key, (uint32_t(F[K]) << 16) | (0xFFFFu - uint32_t(Lane + 32 * K)));
#pragma unroll
    for (int D = 16; D > 0; D >>= 1)
      Key = max(Key, __shfl_xor_sync(0xFFFFFFFFu, Key, D));
    const int B = int(0xFFFFu - (Key & 0xFFFFu)), Fb = int(Key >> 16);
    const int Take = min(Sum - (1 << RansQ), Fb - 1);
#pragma unroll
    for (int K = 0; K < 8; ++K)
      if (Lane + 32 * K == B)
        F[K] -= Take;
    Sum -= Take;
  }
  const int Big = int(0xFFFFFFFFu - uint32_t(BigKey & 0xFFFFFFFFu));
#pragma unroll
  for (int K = 0; K < 8; ++K)
    if (Lane + 32 * K == Big)
      F[K] += (1 << RansQ) - Sum;
  int Acc = 0;
#pragma unroll
  for (int K = 0; K < 8; ++K)
  {
    int Tk;
    const int Ex = WarpExcl(F[K], &Tk);
    const int Sy = Lane + 32 * K;
    if (Sy < St)
      Cm[Sy] = uint16_t(Sy < N ? Acc + Ex : (1 << RansQ));
    if (Sy < N && F[K])
    { // exact division by F (Granlund-Montgomery, 33-bit magic as 32 bits + add-and-shift)
      const uint32_t Fd = uint32_t(F[K]);
      const int L = Fd > 1 ? 32 - __clz(Fd - 1) : 0;
      const uint32_t Mg = uint32_t(((uint64_t(1) << 32) * ((uint64_t(1) << L) - Fd)) / Fd + 1);
      STab[HistKey(Cx, Sy)] = make_uint2(Mg, uint32_t(Acc + Ex) | (Fd << 12) | (uint32_t(L) << 25));
      if (ETab) // (magic, emit threshold (f << 20) - 1 (f = 4096: never), cum, 4096 - f | shifts)
        ETab[HistKey(Cx, Sy)] = make_uint4(Mg, (Fd << (32 - RansQ)) - 1u, uint32_t(Acc + Ex),
                                           ((1u << RansQ) - Fd) | (uint32_t(min(L, 1)) << 16) | (uint32_t(max(L - 1, 0)) << 24));
    }
    Acc += Tk;
  }
  for (int S = 256 + Lane; S < St; S += 32)
    Cm[S] = uint16_t(1 << RansQ);
}

/* warp k starts at the first unit whose symbols start at or after k * Total / NW; WarpU[NW] = NU */
__global__ void
KChains(const uint64_t* Base, int NU, const uint64_t* Tot, int NW, int* WarpU)
{
  const int K = blockIdx.x * blockDim.x + threadIdx.x;
  if (K > NW)
    return;
  if (K == 0 || K == NW)
  {
    WarpU[K] = K == 0 ? 0 : NU;
    return;
  }
  const uint64_t Tg = uint64_t((double(*Tot) * K) / NW);
  int Lo = 0, Hi = NU; // first U with Base[U] >= Tg
  while (Lo < Hi)
  {
    const int M = (Lo + Hi) >> 1;
    if (Base[M] < Tg)
      Lo = M + 1;
    else
      Hi = M;
  }
  WarpU[K] = Lo;
}

__device__ __forceinline__ uint64_t
ChainSym(const uint64_t* Base, const uint64_t* Tot, int NU, int U)
{
  return U >= NU ? *Tot : Base[U];
}

struct bfs_args
{
  const uinfo* UI;
  const uint8_t* Exps;
  int8_t* V;
  const uint32_t* LeafPos;
  const tree_desc* Trees;
  int NTrees, NU, NW, MaxFr;
  const int* WarpU;
  uint64_t* Front; // [2][NU * MaxFr] frames (unit << 32 | node << 8 | plane)
  /* decoder */
  const uint8_t* Region;
  const uint64_t* SegOff;
  const uint16_t* Cum;
  const uint8_t* Lut;
  /* encoder */
  const uint64_t* Base;
  const uint64_t* Tot;
  uint32_t* StepMask;
  uint8_t* Sym;
  uint16_t* Ctx;
  uint32_t* NSteps;
  /* the first 31 x 32 bits per warp of the tails payload ride in the rANS states (encoder: initial states; decoder:
  written back from the final states) */
  uint32_t* Carry;
  unsigned long long* Dbg; // debug (IDX2GPU_WARPSTAT): per warp [frames, KRansEnc cycles, KBfs decode cycles]
  unsigned long long* Study; // debug (IDX2GPU_STUDY): per (class, Ep) [nodes, sig, insig, sum d], then masks [.][256]
};

__device__ __forceinline__ uint64_t
LoadKids8(const int8_t* P, int Nc)
{
  if (Nc == 8)
    return *(const uint64_t*)P;
  uint64_t K = ~uint64_t(0);
  for (int C = 0; C < Nc; ++C)
    K = (K & ~(uint64_t(0xFF) << (8 * C))) | (uint64_t(uint8_t(P[C])) << (8 * C));
  return K;
}

/* Breadth-first coding of the units of one warp: the frames (significant internal nodes) of one depth, 32 at a time
(lane l takes frame r * 32 + l): one step for the split masks, then steps for the children's d until every lane is
done; the significant internal children form the next depth's frames. Each step is one rANS symbol per active lane
(lane = state). Dec: decode (tables in shared memory) and write the children's planes; else: record the steps
(StepMask, and the active lanes' symbols and contexts in order) for KRansEnc. */
template <bool Dec> __global__ void __launch_bounds__(1024)
KBfs(bfs_args B)
{
  extern __shared__ uint32_t SmemW[];
  uint16_t* Cm = (uint16_t*)SmemW;
  uint8_t* Lut = (uint8_t*)(Cm + (Dec ? NCum : 0));
  tree_desc* Trees = (tree_desc*)(Lut + (Dec ? NLut : 0));
  if (Dec)
  {
    for (int I = threadIdx.x; I < NCum / 2; I += blockDim.x)
      ((uint32_t*)Cm)[I] = ((const uint32_t*)B.Cum)[I];
    for (int I = threadIdx.x; I < NLut / 4; I += blockDim.x)
      ((uint32_t*)Lut)[I] = ((const uint32_t*)B.Lut)[I];
  }
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  __syncthreads();
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
  const long long C0 = clock64();
  const int U0 = B.WarpU[Wp], U1 = B.WarpU[Wp + 1];
  uint64_t* FA = B.Front + int64_t(U0) * B.MaxFr;
  uint64_t* FB = B.Front + int64_t(B.NU) * B.MaxFr + int64_t(U0) * B.MaxFr;
  /* rANS decoder state */
  uint32_t X = 0, W0 = 0, W1 = 0, W2 = 0;
  int Ptr = 0, WB = 0, NWd = 0;
  const uint16_t* Wd16 = nullptr;
  /* encoder state */
  uint64_t SymPos = 0, S0 = 0;
  uint32_t NSt = 0;
  if (Dec)
  {
    /* warp segment: [32 nibbles: state bits - 17][the states without their top bit, LSB first, 32-bit padded][words] */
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
  else
  {
    S0 = ChainSym(B.Base, B.Tot, B.NU, U0);
    SymPos = S0;
  }
  /* one warp step: Act lanes code one symbol of context Cx (encoder: Sy) */
  auto Step = [&](bool Act, int Cx, int Sy) -> int {
    if (!Dec)
    {
      const unsigned M = __ballot_sync(0xFFFFFFFFu, Act);
      if (M)
      {
        if (Lane == 0)
          B.StepMask[S0 + NSt] = M;
        if (Act)
        {
          const uint64_t I = SymPos + __popc(M & LtM);
          B.Ctx[I] = PackSym(Cx, Sy);
        }
        SymPos += __popc(M);
        ++NSt;
      }
      return Sy;
    }
    int S = 0;
    if (Act)
    {
      const uint32_t Slot = X & ((1u << RansQ) - 1u);
      const uint16_t* Cc;
      if (Cx < NDCtx)
      {
        Cc = Cm + Cx * DStride;
        S = Lut[(Cx << DLutBits) | (Slot >> (RansQ - DLutBits))];
      }
      else
      {
        Cc = Cm + CumMBase + (Cx - NDCtx) * MStride;
        S = Lut[LutMBase + ((Cx - NDCtx) << MLutBits) + (Slot >> (RansQ - MLutBits))];
      }
      while (Cc[S + 1] <= Slot)
        ++S;
      X = (uint32_t(Cc[S + 1]) - Cc[S]) * (X >> RansQ) + Slot - Cc[S];
    }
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
    return S;
  };
  /* depth 0: the roots of the non-empty units */
  int NF = 0;
  for (int R = U0; R < U1; R += 32)
  {
    const int U = R + Lane;
    int E = 0;
    if (U < U1)
    {
      E = B.Exps[U];
      if (E && Trees[B.UI[U].Tree].Height < 1)
        E = 0;
    }
    const unsigned M = __ballot_sync(0xFFFFFFFFu, E != 0);
    if (E)
      FA[NF + __popc(M & LtM)] = (uint64_t(uint32_t(U)) << 32) | uint64_t(E - 1);
    NF += __popc(M);
  }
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
      const int U = int(F >> 32), Node = int((F >> 8) & 0xFFFFFu), Ep = int(F & 0xFF);
      int Nc = 0, H = 0, Cls = 0;
      uint32_t Ex = 0;
      int8_t* Pk = nullptr; // the children's planes
      if (Has)
      {
        const tree_desc& T = Trees[Ui.Tree];
        H = T.Height;
        Nc = T.NChildren[D];
        Cls = min(H - D - 1, 7);
        Pk = B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc;
        Ex = (1u << Nc) - 1u;
        if (!(Ui.Sb >> 30))
        { // partial unit: the children whose first leaf lies inside the valid extent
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
      const uint64_t K = (!Dec && Has) ? LoadKids8(Pk, Nc) : ~uint64_t(0);
      /* split mask */
      const bool NeedM = Has && (Ex & (Ex - 1));
      int TrueM = 0;
      if (!Dec && NeedM)
        for (int C = 0; C < Nc; ++C)
          if (((Ex >> C) & 1) && int8_t(K >> (8 * C)) >= 0)
            TrueM |= 1 << C;
      uint32_t Msk = Ex;
      {
        const int Sy = Step(NeedM, NDCtx + Cls * 6 + EpBucket(Ep), TrueM);
        if (NeedM)
          Msk = uint32_t(Sy);
      }
      /* d of the significant children (default: d = 0, i.e. the parent's plane) */
      uint64_t Bm = 0;
      for (int C = 0; C < 8; ++C)
        if ((Msk >> C) & 1)
          Bm |= uint64_t(0xFF) << (8 * C);
      uint64_t Kd = (~Bm) | (Bm & (uint64_t(uint8_t(Ep)) * 0x0101010101010101ull));
      uint32_t Rem = Ep > 0 ? Msk : 0u;
      bool Z = false;
      for (;;)
      {
        if (Rem && !(Rem & (Rem - 1)) && !Z)
          Rem = 0; // implied: the last significant child with no earlier d = 0
        const bool Act = Rem != 0;
        if (!__any_sync(0xFFFFFFFFu, Act))
          break;
        const int C = Act ? __ffs(Rem) - 1 : 0;
        const int TrueD = (!Dec && Act) ? Ep - int(int8_t(K >> (8 * C))) : 0;
        const int Sy = Step(Act, Cls * 32 + Ep, TrueD);
        if (Act)
        {
          Kd = (Kd & ~(uint64_t(0xFF) << (8 * C))) | (uint64_t(uint8_t(int8_t(Ep - Sy))) << (8 * C));
          Z = Z || Sy == 0;
          Rem &= Rem - 1;
        }
      }
      if (Dec && Has)
      {
        if (Nc == 8)
          *(uint64_t*)Pk = Kd;
        else
          for (int C = 0; C < Nc; ++C)
            Pk[C] = int8_t(Kd >> (8 * C));
      }
      if (I + 32 < NF)
        Un = B.UI[int(Fn >> 32)];
      /* the next depth's frames */
      const uint32_t Push = (Has && D + 1 < H) ? Msk : 0u;
      int Tn;
      int O = NN + WarpExcl(__popc(Push), &Tn);
      for (uint32_t M = Push; M; M &= M - 1)
      {
        const int C = __ffs(M) - 1;
        FB[O++] = (uint64_t(uint32_t(U)) << 32) | (uint64_t(Node * Nc + C) << 8) | uint64_t(uint8_t(int8_t(Kd >> (8 * C))));
      }
      NN += Tn;
    }
    uint64_t* Tmp = FA;
    FA = FB;
    FB = Tmp;
    NF = NN;
  }
  if (!Dec && Lane == 0)
    B.NSteps[Wp] = NSt;
  if (Dec)
    PutRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, X & 0x7FFFFFFFu, 31);
  if (Dec && B.Dbg && Lane == 0)
    B.Dbg[int64_t(Wp) * 3 + 2] = (unsigned long long)(clock64() - C0);
}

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

/* encoder: the steps of KBfs<false> (same order: depth by depth, rounds of 32 frames, a split-mask step then d steps)
recorded by one block per warp: its 8 warps take 8 consecutive rounds, block prefixes place their steps, symbols and
next-depth frames (no sequential dependency in the encoder) */
__global__ void __launch_bounds__(256)
KRecord(bfs_args B)
{
  extern __shared__ uint32_t SmemW[];
  tree_desc* Trees = (tree_desc*)SmemW;
  __shared__ int Sc[32];
  __shared__ int RSt[8], RSy[8], RPu[8];
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  __syncthreads();
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x;
  const int U0 = B.WarpU[Wp], U1 = B.WarpU[Wp + 1];
  uint64_t* FA = B.Front + int64_t(U0) * B.MaxFr;
  uint64_t* FB = B.Front + int64_t(B.NU) * B.MaxFr + int64_t(U0) * B.MaxFr;
  const uint64_t S0 = ChainSym(B.Base, B.Tot, B.NU, U0);
  /* depth 0: the roots of the non-empty units */
  int NF = 0;
  for (int R = U0; R < U1; R += blockDim.x)
  {
    const int U = R + threadIdx.x;
    int E = 0;
    if (U < U1)
    {
      E = B.Exps[U];
      if (E && Trees[B.UI[U].Tree].Height < 1)
        E = 0;
    }
    int T;
    const int O = BlockExcl(E != 0, &T, Sc);
    if (E)
      FA[NF + O] = (uint64_t(uint32_t(U)) << 32) | uint64_t(E - 1);
    NF += T;
  }
  uint32_t StepOff = 0, SymOff = 0;
  unsigned long long NFr = 0;
  for (int D = 0; NF > 0; ++D)
  {
    __syncthreads(); // the frames written by other threads
    int NN = 0;
    for (int T0 = 0; T0 < NF; T0 += blockDim.x)
    {
      const int I = T0 + threadIdx.x;
      const bool Has = I < NF;
      int U = 0, Node = 0, Ep = 0, Nc = 0, H = 0, Cls = 0;
      uint32_t Ex = 0;
      uint64_t K = ~uint64_t(0);
      if (Has)
      {
        const uint64_t F = FA[I];
        U = int(F >> 32);
        Node = int((F >> 8) & 0xFFFFFu);
        Ep = int(F & 0xFF);
        const uinfo Ui = B.UI[U];
        const tree_desc& T = Trees[Ui.Tree];
        H = T.Height;
        Nc = T.NChildren[D];
        Cls = min(H - D - 1, 7);
        K = LoadKids8(B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc, Nc);
        Ex = (1u << Nc) - 1u;
        if (!(Ui.Sb >> 30))
        { // partial unit: the children whose first leaf lies inside the valid extent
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
      const bool NeedM = Has && (Ex & (Ex - 1));
      uint32_t Sig = 0; // the existing significant children
      for (int C = 0; C < Nc; ++C)
        if (((Ex >> C) & 1) && int8_t(K >> (8 * C)) >= 0)
          Sig |= 1u << C;
      const uint32_t Msk = NeedM ? Sig : Ex;
      /* number of d symbols: all significant children but the last unless an earlier d is 0 */
      int Nd = 0;
      if (Has && Ep > 0 && Msk)
      {
        bool Z = false;
        for (uint32_t R = Msk; R; R &= R - 1)
        {
          if (!(R & (R - 1)) && !Z)
            break;
          const int C = __ffs(R) - 1;
          Z = Z || int(int8_t(K >> (8 * C))) == Ep;
          ++Nd;
        }
      }
      const uint32_t Push = (Has && D + 1 < H) ? Msk : 0u;
      if (B.Study && Has)
      {
        unsigned long long* St = B.Study + (Cls * 32 + Ep) * 4;
        int Sd = 0;
        for (uint32_t R = Sig; R; R &= R - 1)
          Sd += Ep - int(int8_t(K >> (8 * (__ffs(R) - 1))));
        atomicAdd(St, 1ull);
        atomicAdd(St + 1, (unsigned long long)__popc(Sig));
        atomicAdd(St + 2, (unsigned long long)__popc(Ex & ~Sig));
        atomicAdd(St + 3, (unsigned long long)Sd);
        if (NeedM)
          atomicAdd(B.Study + 8 * 32 * 4 + (Cls * 32 + Ep) * 256 + Sig, 1ull);
      }
      const unsigned MM = __ballot_sync(0xFFFFFFFFu, NeedM);
      const int NdMax = __reduce_max_sync(0xFFFFFFFFu, unsigned(Nd));
      const int NdSum = __reduce_add_sync(0xFFFFFFFFu, unsigned(Nd));
      int Pt;
      const int Pex = WarpExcl(__popc(Push), &Pt);
      if (Lane == 0)
      {
        RSt[Wi] = (MM ? 1 : 0) + NdMax;
        RSy[Wi] = __popc(MM) + NdSum;
        RPu[Wi] = Pt;
      }
      __syncthreads();
      int St0 = 0, Sy0 = 0, Pu0 = 0, StT = 0, SyT = 0, PuT = 0;
      for (int W = 0; W < int(blockDim.x >> 5); ++W)
      {
        const int A = RSt[W], Bs = RSy[W], Cp = RPu[W];
        if (W < Wi)
        {
          St0 += A;
          Sy0 += Bs;
          Pu0 += Cp;
        }
        StT += A;
        SyT += Bs;
        PuT += Cp;
      }
      __syncthreads();
      uint64_t StB = S0 + StepOff + St0, SyB = S0 + SymOff + Sy0;
      if (MM)
      {
        if (Lane == 0)
          B.StepMask[StB] = MM;
        if (NeedM)
        {
          const uint64_t J = SyB + __popc(MM & LtM);
          B.Ctx[J] = PackSym(NDCtx + Cls * 6 + EpBucket(Ep), int(Sig));
        }
        ++StB;
        SyB += __popc(MM);
      }
      uint32_t Rem = Msk;
      for (int J = 0; J < NdMax; ++J)
      {
        const bool Act = J < Nd;
        const unsigned M = __ballot_sync(0xFFFFFFFFu, Act);
        if (Lane == 0)
          B.StepMask[StB] = M;
        if (Act)
        {
          const int C = __ffs(Rem) - 1;
          const uint64_t Q = SyB + __popc(M & LtM);
          B.Ctx[Q] = PackSym(Cls * 32 + Ep, Ep - int(int8_t(K >> (8 * C))));
          Rem &= Rem - 1;
        }
        ++StB;
        SyB += __popc(M);
      }
      int O = NN + Pu0 + Pex;
      for (uint32_t M = Push; M; M &= M - 1)
      {
        const int C = __ffs(M) - 1;
        FB[O++] = (uint64_t(uint32_t(U)) << 32) | (uint64_t(Node * Nc + C) << 8) | uint64_t(uint8_t(int8_t(K >> (8 * C))));
      }
      StepOff += StT;
      SymOff += SyT;
      NN += PuT;
    }
    uint64_t* Tmp = FA;
    FA = FB;
    FB = Tmp;
    NFr += NF;
    NF = NN;
  }
  if (threadIdx.x == 0)
  {
    B.NSteps[Wp] = StepOff;
    if (B.Dbg)
      B.Dbg[int64_t(Wp) * 3] = NFr;
  }
}

/* decoder: the leaf-parent planes of the non-empty units to -1 (KBfs writes only the children of significant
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

/* rANS encoder, one warp per warp of KBfs: its recorded steps backwards (words backwards into Words[S0 ..)); chunks
of CS steps staged in shared memory (CS * 256 bytes per warp: 16 steps let 2272 warps run in one wave) */
template <int CS> __global__ void __launch_bounds__(128)
KRansEnc(bfs_args B, const uint2* STab, uint16_t* Words, uint32_t* NWords, uint32_t* States)
{
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
  const uint64_t S0 = ChainSym(B.Base, B.Tot, B.NU, B.WarpU[Wp]), S1 = ChainSym(B.Base, B.Tot, B.NU, B.WarpU[Wp + 1]);
  uint16_t* W = Words + S0;
  int Ptr = int(S1 - S0);
  uint64_t P = S1;
  const long long C0 = clock64();
  uint32_t X = 0x80000000u | GetRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, 31);
  const int NSt = int(B.NSteps[Wp]);
  __shared__ uint2 SbAll[4][CS * 32]; // a chunk of CS steps: <= CS * 32 symbols
  uint2* Sb = SbAll[threadIdx.x >> 5];
  for (int K1 = NSt; K1 > 0; K1 -= CS)
  {
    const int K0 = max(0, K1 - CS), Nk = K1 - K0;
    const unsigned Mj = Lane < Nk ? B.StepMask[S0 + K0 + Lane] : 0u; // lane j: the mask of step K0 + j
    int Tc;
    const int Ex = WarpExcl(__popc(Mj), &Tc);
    const uint64_t Pc = P - uint64_t(Tc);
#pragma unroll 4
    for (int I = Lane; I < Tc; I += 32)
      Sb[I] = __ldg(&STab[PackedKey(B.Ctx[Pc + I])]);
    __syncwarp();
    for (int J = Nk - 1; J >= 0; --J)
    {
      const unsigned M = __shfl_sync(0xFFFFFFFFu, Mj, J);
      const int Off = __shfl_sync(0xFFFFFFFFu, Ex, J);
      const bool Act = (M >> Lane) & 1;
      uint2 E = make_uint2(0, 0);
      if (Act)
        E = Sb[Off + __popc(M & LtM)];
      const uint32_t F = (E.y >> 12) & 0x1FFFu;
      const bool Emit = Act && uint64_t(X) >= (uint64_t(F) << (32 - RansQ));
      const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Emit);
      Ptr -= __popc(Bm);
      if (Emit)
      {
        W[Ptr + __popc(Bm & LtM)] = uint16_t(X & 0xFFFFu);
        X >>= 16;
      }
      if (Act)
      { // x' = (x / f) * 2^12 + x % f + c = x + c + q (2^12 - f)
        const int L = int(E.y >> 25);
        const uint32_t T = __umulhi(E.x, X);
        const uint32_t Q = (T + ((X - T) >> min(L, 1))) >> max(L - 1, 0);
        X = X + (E.y & 0xFFFu) + Q * ((1u << RansQ) - F);
      }
    }
    P = Pc;
    __syncwarp();
  }
  States[int64_t(Wp) * 32 + Lane] = X;
  int SbT;
  WarpExcl(31 - __clz(X), &SbT); // stored state bits (the top bit is implied)
  if (Lane == 0)
  {
    NWords[Wp] = uint32_t(S1 - S0) - uint32_t(Ptr); // the words are at W[Ptr ..]
    B.NSteps[Wp] = uint32_t(SbT);                    // (no longer needed: reused for the state bits)
    if (B.Dbg)
      B.Dbg[int64_t(Wp) * 3 + 1] = (unsigned long long)(clock64() - C0);
  }
}

/* KRansEnc with the loads software-pipelined: while a chunk is encoded, the next chunk's symbols (contexts, from DRAM)
are in flight to registers and the chunk after it has its step masks loading; only the table lookups (L2) of the
current chunk wait. Same steps, same words as KRansEnc. */
template <int CS> __global__ void __launch_bounds__(128)
KRansEncP(bfs_args B, const uint2* STab, uint16_t* Words, uint32_t* NWords, uint32_t* States)
{
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
  const uint64_t S0 = ChainSym(B.Base, B.Tot, B.NU, B.WarpU[Wp]), S1 = ChainSym(B.Base, B.Tot, B.NU, B.WarpU[Wp + 1]);
  uint16_t* W = Words + S0;
  int Ptr = int(S1 - S0);
  const long long C0 = clock64();
  uint32_t X = 0x80000000u | GetRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, 31);
  const int NSt = int(B.NSteps[Wp]);
  __shared__ uint2 SbAll[4][CS * 32];
  uint2* Sb = SbAll[threadIdx.x >> 5];
  auto Lo = [&](int K1x) { return max(0, K1x - CS); };
  auto LoadMask = [&](int K1x) -> unsigned { // lane j: the mask of step Lo(K1x) + j of the chunk ending at K1x
    const int K0x = Lo(K1x);
    return (K1x > 0 && Lane < K1x - K0x) ? B.StepMask[S0 + K0x + Lane] : 0u;
  };
  unsigned Mj = LoadMask(NSt);
  int Tc;
  int Ex = WarpExcl(__popc(Mj), &Tc);
  uint64_t Pc = S1 - uint64_t(Tc);
  uint32_t Cx[CS]; // the current chunk's packed contexts, symbol Lane + 32 i
#pragma unroll
  for (int I = 0; I < CS; ++I)
    Cx[I] = Lane + 32 * I < Tc ? uint32_t(B.Ctx[Pc + Lane + 32 * I]) : 0u;
  unsigned MjN = LoadMask(Lo(NSt));
  for (int K1 = NSt; K1 > 0;)
  {
    const int K0 = Lo(K1), Nk = K1 - K0;
#pragma unroll
    for (int I = 0; I < CS; ++I)
      if (Lane + 32 * I < Tc)
        Sb[Lane + 32 * I] = __ldg(&STab[PackedKey(Cx[I])]);
    // the next chunk: its symbols' contexts into registers, the masks of the one after it
    int TcN;
    const int ExN = WarpExcl(__popc(MjN), &TcN);
    const uint64_t PcN = Pc - uint64_t(TcN);
#pragma unroll
    for (int I = 0; I < CS; ++I)
      Cx[I] = Lane + 32 * I < TcN ? uint32_t(B.Ctx[PcN + Lane + 32 * I]) : 0u;
    const unsigned MjNN = LoadMask(Lo(K0));
    __syncwarp();
    for (int J = Nk - 1; J >= 0; --J)
    {
      const unsigned M = __shfl_sync(0xFFFFFFFFu, Mj, J);
      const int Off = __shfl_sync(0xFFFFFFFFu, Ex, J);
      const bool Act = (M >> Lane) & 1;
      uint2 E = make_uint2(0, 0);
      if (Act)
        E = Sb[Off + __popc(M & LtM)];
      const uint32_t F = (E.y >> 12) & 0x1FFFu;
      const bool Emit = Act && uint64_t(X) >= (uint64_t(F) << (32 - RansQ));
      const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Emit);
      Ptr -= __popc(Bm);
      if (Emit)
      {
        W[Ptr + __popc(Bm & LtM)] = uint16_t(X & 0xFFFFu);
        X >>= 16;
      }
      if (Act)
      { // x' = (x / f) * 2^12 + x % f + c = x + c + q (2^12 - f)
        const int L = int(E.y >> 25);
        const uint32_t T = __umulhi(E.x, X);
        const uint32_t Q = (T + ((X - T) >> min(L, 1))) >> max(L - 1, 0);
        X = X + (E.y & 0xFFFu) + Q * ((1u << RansQ) - F);
      }
    }
    __syncwarp();
    K1 = K0;
    Mj = MjN;
    Ex = ExN;
    Tc = TcN;
    Pc = PcN;
    MjN = MjNN;
  }
  States[int64_t(Wp) * 32 + Lane] = X;
  int SbT;
  WarpExcl(31 - __clz(X), &SbT); // stored state bits (the top bit is implied)
  if (Lane == 0)
  {
    NWords[Wp] = uint32_t(S1 - S0) - uint32_t(Ptr); // the words are at W[Ptr ..]
    B.NSteps[Wp] = uint32_t(SbT);                    // (no longer needed: reused for the state bits)
    if (B.Dbg)
      B.Dbg[int64_t(Wp) * 3 + 1] = (unsigned long long)(clock64() - C0);
  }
}

/* encoder: the symbols of one frame (a significant internal node of depth D, plane Ep), as KRecord derives them:
the split mask (NeedM: more than one existing child), the d count and the d values (5 bits each, child order) */
__device__ __forceinline__ void
FrameSyms(const bfs_args& B, const tree_desc& T, const uinfo& Ui, int D, int Node, int Ep, int* Cls, uint32_t* Sig,
          bool* NeedM, int* Nd, uint64_t* Dd)
{
  const int H = T.Height, Nc = T.NChildren[D];
  *Cls = min(H - D - 1, 7);
  const uint64_t K = LoadKids8(B.V + Ui.NodeOff + T.VBase[D + 1] + Node * Nc, Nc);
  uint32_t Ex = (1u << Nc) - 1u;
  if (!(Ui.Sb >> 30))
  { // partial unit: the children whose first leaf lies inside the valid extent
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
  *NeedM = (Ex & (Ex - 1)) != 0;
  { // the children with plane >= 0 (sign bit clear; absent children are 0xFF): the bytes' top bits gathered
    const uint64_t Ng = ~K & 0x8080808080808080ull;
    const uint32_t Lo = uint32_t(Ng) >> 7, Hi = uint32_t(Ng >> 32) >> 7; // bits 0, 8, 16, 24
    *Sig = ((((Lo * 0x204081u) >> 21) & 0xFu) | ((((Hi * 0x204081u) >> 21) & 0xFu) << 4)) & Ex;
  }
  const uint32_t Sg = *Sig;
  const uint32_t Msk = *NeedM ? Sg : Ex;
  int N = 0;
  uint64_t Dv = 0;
  if (Ep > 0 && Msk)
  {
    bool Z = false;
    for (uint32_t R = Msk; R; R &= R - 1)
    {
      if (!(R & (R - 1)) && !Z)
        break;
      const int C = __ffs(R) - 1;
      const int Vc = int(int8_t(K >> (8 * C)));
      Z = Z || Vc == Ep;
      Dv |= uint64_t(uint32_t(Ep - Vc) & 31u) << (5 * N);
      ++N;
    }
  }
  *Nd = N;
  *Dd = Dv;
}

/* one rANS step of a warp (lane = chain): the active lanes encode the symbol of table entry E; words backwards */
__device__ __forceinline__ void
RansStep(bool Act, uint2 E, uint32_t& X, int& Ptr, uint16_t* W, unsigned LtM)
{
  const uint32_t F = (E.y >> 12) & 0x1FFFu;
  const bool Emit = Act && uint64_t(X) >= (uint64_t(F) << (32 - RansQ));
  const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Emit);
  Ptr -= __popc(Bm);
  if (Emit)
  {
    W[Ptr + __popc(Bm & LtM)] = uint16_t(X & 0xFFFFu);
    X >>= 16;
  }
  if (Act)
  { // x' = (x / f) * 2^12 + x % f + c = x + c + q (2^12 - f)
    const int L = int(E.y >> 25);
    const uint32_t T = __umulhi(E.x, X);
    const uint32_t Q = (T + ((X - T) >> min(L, 1))) >> max(L - 1, 0);
    X = X + (E.y & 0xFFFu) + Q * ((1u << RansQ) - F);
  }
}

/* Encoder symbol stage from the node planes (replaces KRecord + KHist + KRansEnc; same words). In KRecord's
breadth-first order the frames (significant internal nodes) of depth D of a rANS warp are its units' significant
nodes of depth D in (unit, node) order: the records are kept depth-major, units in order within a depth, so a warp's
list of depth D is contiguous. KEncode5 counts the frames per depth of each unit (NFu, depth-major), one exclusive
scan of NFu gives every unit's first record of each depth (GS), KRecordV (unit-parallel) writes one record per frame
(its symbols packed) and the histogram, KRansEncR streams a warp's records backwards. Record: Ep (5 bits) | Cls << 5 | NeedM << 8 |
Sig << 9 | Nd << 17 (4 bits: up to 8) | d_j << (21 + 5 j). */
__device__ __forceinline__ uint64_t
PackFrame(int Ep, int Cls, bool NeedM, uint32_t Sig, int Nd, uint64_t Dd)
{
  return uint64_t(Ep & 31) | (uint64_t(Cls) << 5) | (uint64_t(NeedM) << 8) | (uint64_t(Sig & 0xFF) << 9) |
         (uint64_t(Nd) << 17) | (Dd << 21);
}

/* the records of the frames (a warp per unit, the units spread over the grid) and the histogram (one block of 32
warps per SM, the histogram in shared memory) */
__global__ void __launch_bounds__(1024)
KRecordV(bfs_args B, unsigned* Hist, const uint32_t* GS, uint64_t* Rec, int* Ctr, int Batch, int NoHist, int Compact = 1)
{ // Compact: the significant nodes of a depth are queued per warp and framed 32 at a time (were framed in place with
  // the other lanes of the 32-node chunk idle: ~14% of the lanes busy at Nyx 1e-4)
  __shared__ int WQ[32][64]; // per warp: (node << 8) | plane
  extern __shared__ unsigned Hs[]; // [HistN], then the trees
  tree_desc* Trees = (tree_desc*)(Hs + HistN);
  for (int I = threadIdx.x; I < HistN; I += blockDim.x)
    Hs[I] = 0;
  for (int I = threadIdx.x; I < B.NTrees * int(sizeof(tree_desc) / 4); I += blockDim.x)
    ((uint32_t*)Trees)[I] = ((const uint32_t*)B.Trees)[I];
  __syncthreads();
  const int Lane = threadIdx.x & 31, Wi = threadIdx.x >> 5;
  const unsigned LtM = (1u << Lane) - 1u;
  for (;;)
  { // the next units (dynamic: unit costs vary widely; Batch 32 when most units are empty)
    int Ub = 0;
    if (Lane == 0)
      Ub = atomicAdd(Ctr, Batch);
    Ub = __shfl_sync(0xFFFFFFFFu, Ub, 0);
    if (Ub >= B.NU)
      break;
    const int Ul = Ub + Lane;
    const int El = Lane < Batch && Ul < B.NU ? B.Exps[Ul] : 0;
    for (unsigned NE = __ballot_sync(0xFFFFFFFFu, El != 0); NE; NE &= NE - 1)
    {
    const int Li = __ffs(NE) - 1, U = Ub + Li;
    const int E = __shfl_sync(0xFFFFFFFFu, El, Li);
    const uinfo Ui = B.UI[U];
    const tree_desc& T = Trees[Ui.Tree];
    const int H = T.Height;
    for (int D = 0; D < H; ++D)
    {
      const uint64_t Base = GS[int64_t(D) * B.NU + U];
      const int ND = T.NLeaves / T.NodeLeaves[D];
      const int8_t* Vd = B.V + Ui.NodeOff + T.VBase[D];
      int Run = 0;
      if (Compact)
      {
        int* Qw = WQ[Wi];
        int Qn = 0;
        auto Frame = [&](int Cnt) { // frames of queue entries 0 .. Cnt - 1 (Cnt <= 32), records Run ..
          if (Lane < Cnt)
          {
            const int Pk = Qw[Lane], N = Pk >> 8, Ep = Pk & 0xFF;
            int Cls, Nd;
            uint32_t Sig;
            bool NeedM;
            uint64_t Dd;
            FrameSyms(B, T, Ui, D, N, Ep, &Cls, &Sig, &NeedM, &Nd, &Dd);
            if (!NoHist)
            {
              if (NeedM)
                atomicAdd(&Hs[HistKey(NDCtx + Cls * 6 + EpBucket(Ep), int(Sig))], 1u);
              for (int J = 0; J < Nd; ++J)
                atomicAdd(&Hs[HistKey(Cls * 32 + Ep, int((Dd >> (5 * J)) & 31))], 1u);
            }
            Rec[Base + Run + Lane] = PackFrame(Ep, Cls, NeedM, Sig, Nd, Dd);
          }
          Run += Cnt;
        };
        for (int N0 = 0; N0 < ND; N0 += 32)
        {
          const int N = N0 + Lane;
          const int Ep = N < ND ? (D == 0 ? E - 1 : int(Vd[N])) : -1;
          const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Ep >= 0);
          if (Ep >= 0)
            Qw[Qn + __popc(Bm & LtM)] = (N << 8) | Ep;
          Qn += __popc(Bm);
          __syncwarp();
          if (Qn >= 32)
          {
            Frame(32);
            const int Rest = Lane < Qn - 32 ? Qw[32 + Lane] : 0;
            __syncwarp();
            if (Lane < Qn - 32)
              Qw[Lane] = Rest;
            Qn -= 32;
            __syncwarp();
          }
        }
        if (Qn)
          Frame(Qn);
        __syncwarp();
        continue;
      }
      for (int N0 = 0; N0 < ND; N0 += 32)
      {
        const int N = N0 + Lane;
        const int Ep = N < ND ? (D == 0 ? E - 1 : int(Vd[N])) : -1;
        const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Ep >= 0);
        if (Ep >= 0)
        {
          int Cls, Nd;
          uint32_t Sig;
          bool NeedM;
          uint64_t Dd;
          FrameSyms(B, T, Ui, D, N, Ep, &Cls, &Sig, &NeedM, &Nd, &Dd);
          if (!NoHist)
          {
            if (NeedM)
              atomicAdd(&Hs[HistKey(NDCtx + Cls * 6 + EpBucket(Ep), int(Sig))], 1u);
            for (int J = 0; J < Nd; ++J)
              atomicAdd(&Hs[HistKey(Cls * 32 + Ep, int((Dd >> (5 * J)) & 31))], 1u);
          }
          Rec[Base + Run + __popc(Bm & LtM)] = PackFrame(Ep, Cls, NeedM, Sig, Nd, Dd);
        }
        Run += __popc(Bm);
      }
    }
    }
  }
  __syncthreads();
  for (int I = threadIdx.x; I < HistN; I += blockDim.x)
    if (Hs[I])
      atomicAdd(&Hist[I], Hs[I]);
}

/* the table entries of a round's symbols (lane: its frame's d symbols, then the mask) */
__device__ __forceinline__ void
RoundTab(uint64_t R, bool Has, const uint4* ETab, uint4 (&E)[9])
{
  const int Ep = int(R & 31), Cls = int((R >> 5) & 7), Nd = Has ? int((R >> 17) & 15) : 0;
  const bool NeedM = Has && ((R >> 8) & 1);
  const int Kd = (Cls * 32 + Ep) * 32;
  const uint32_t Dh = uint32_t(R >> 21), Dl = uint32_t(R >> 41); // d_0..5, d_4..7 (5 bits each)
#pragma unroll
  for (int J = 0; J < 8; ++J)
    E[J] = J < Nd ? __ldg(&ETab[Kd + int(((J < 6 ? Dh >> (5 * J) : Dl >> (5 * (J - 4)))) & 31)]) : make_uint4(0, 0, 0, 0);
  E[8] = NeedM ? __ldg(&ETab[HistKey(NDCtx + Cls * 6 + EpBucket(Ep), int((R >> 9) & 0xFF))]) : make_uint4(0, 0, 0, 0);
}

/* KRansEncR's step: table entry (magic, emit threshold, cum, 4096 - f | shifts), no branches; WP: the warp's next
word slot + 1 */
__device__ __forceinline__ void
RansStepE(bool Act, const uint4& E, uint32_t& X, uint16_t*& WP, unsigned LtM)
{
  const bool Emit = Act && X > E.y;
  const unsigned Bm = __ballot_sync(0xFFFFFFFFu, Emit);
  WP -= __popc(Bm);
  if (Emit)
    WP[__popc(Bm & LtM)] = uint16_t(X & 0xFFFFu);
  const uint32_t Xs = Emit ? X >> 16 : X;
  const uint32_t T = __umulhi(E.x, Xs);
  const uint32_t Q = (T + ((Xs - T) >> ((E.w >> 16) & 0xFF))) >> (E.w >> 24);
  const uint32_t Xn = Xs + E.z + Q * (E.w & 0xFFFFu);
  X = Act ? Xn : Xs;
}

/* rANS encoder over the records: a warp's rounds (32 frames, lane l = frame 32 r + l) from the deepest depth and the
last round backwards; a round's d steps from the last, then its split-mask step. Software-pipelined: the records two
rounds ahead and the table entries one round ahead are in flight while a round is encoded. */
__global__ void __launch_bounds__(128)
KRansEncR(bfs_args B, const uint4* ETab, uint16_t* Words, uint32_t* NWords, uint32_t* States, const uint32_t* GS,
          int NDepth, const uint64_t* Rec)
{
  const int Lane = threadIdx.x & 31;
  const unsigned LtM = (1u << Lane) - 1u;
  const int Wp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (Wp >= B.NW)
    return;
  const int U0 = B.WarpU[Wp], U1 = B.WarpU[Wp + 1];
  const uint64_t S0 = ChainSym(B.Base, B.Tot, B.NU, U0), S1 = ChainSym(B.Base, B.Tot, B.NU, U1);
  uint16_t* WP = Words + S1; // words backwards from the end of the warp's region
  const long long C0 = clock64();
  uint32_t X = 0x80000000u | GetRun(B.Carry, uint64_t(Wp * 32 + Lane) * 31, 31);
  const uint32_t BaseL = Lane < NDepth ? GS[int64_t(Lane) * B.NU + U0] : 0; // lane d: the warp's list of depth d
  const int NfL = Lane < NDepth ? int(GS[int64_t(Lane) * B.NU + U1] - BaseL) : 0;
  /* round positions (depth, round) backwards; D < 0: done */
  auto Prev = [&](int& D, int& R) {
    if (R > 0)
    {
      --R;
      return;
    }
    for (--D; D >= 0; --D)
    {
      const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, D);
      if (Nf)
      {
        R = (Nf - 1) >> 5;
        return;
      }
    }
  };
  auto Load = [&](int D, int R, bool& Has) -> uint64_t {
    Has = false;
    if (D < 0)
      return 0;
    const int Nf = __shfl_sync(0xFFFFFFFFu, NfL, D);
    const uint32_t Bs = __shfl_sync(0xFFFFFFFFu, BaseL, D);
    Has = 32 * R + Lane < Nf;
    return Has ? __ldg(&Rec[uint64_t(Bs) + 32 * R + Lane]) : 0;
  };
  int Da = NDepth, Ra = 0;
  Prev(Da, Ra); // the round to encode
  int Db = Da, Rb = Ra;
  Prev(Db, Rb); // the next one
  bool HasA, HasB;
  const uint64_t RecA = Load(Da, Ra, HasA);
  uint64_t RecB = Load(Db, Rb, HasB);
  uint4 Ea[9];
  RoundTab(RecA, HasA, ETab, Ea);
  uint64_t RA = RecA;
  unsigned long long NStepW = 0, NRound = 0; // (debug: IDX2GPU_WARPSTAT)
  while (Da >= 0)
  {
    int Dc = Db, Rc = Rb;
    Prev(Dc, Rc);
    bool HasC;
    const uint64_t RecC = Load(Dc, Rc, HasC); // two rounds ahead
    uint4 Eb[9];
    RoundTab(RecB, HasB, ETab, Eb); // one round ahead
    {
      const int Nd = HasA ? int((RA >> 17) & 15) : 0;
      const bool NeedM = HasA && ((RA >> 8) & 1);
      const int NdMax = __reduce_max_sync(0xFFFFFFFFu, unsigned(Nd));
      const unsigned MM = __ballot_sync(0xFFFFFFFFu, NeedM);
      NStepW += unsigned(NdMax + (MM ? 1 : 0));
      ++NRound;
#pragma unroll
      for (int J = 7; J >= 0; --J)
        if (J < NdMax)
          RansStepE(J < Nd, Ea[J], X, WP, LtM);
      if (MM)
        RansStepE(NeedM, Ea[8], X, WP, LtM);
    }
    Da = Db;
    Ra = Rb;
    HasA = HasB;
    RA = RecB;
#pragma unroll
    for (int J = 0; J < 9; ++J)
      Ea[J] = Eb[J];
    Db = Dc;
    Rb = Rc;
    HasB = HasC;
    RecB = RecC;
  }
  States[int64_t(Wp) * 32 + Lane] = X;
  int SbT;
  WarpExcl(31 - __clz(X), &SbT); // stored state bits (the top bit is implied)
  if (Lane == 0)
  {
    NWords[Wp] = uint32_t((Words + S1) - WP); // the words are at WP ..
    B.NSteps[Wp] = uint32_t(SbT);
    if (B.Dbg)
    {
      B.Dbg[int64_t(Wp) * 3] = NStepW | (NRound << 32);
      B.Dbg[int64_t(Wp) * 3 + 1] = (unsigned long long)(clock64() - C0);
    }
  }
  (void)S0;
}

/* encoder, end of a v5 Compress on the device (no host round trip after the rANS pass): the warps' segment offsets
(SegOff), the model region at ModelOffset ([u32 warps][varint: first-unit deltas of warps 1 ..][varint per warp:
words, state words][the tables, serialized by the host into Tab]), the zero padding, the symbol offset and total size
(Tail: total, model bytes, symbol offset, symbol bytes, overflow) patched into the header. One block. */
__global__ void __launch_bounds__(1024)
KTailModel(const uint32_t* Nw, const uint32_t* Sb, const int* Cu, int NW, const uint8_t* Tab, int TabBytes, uint8_t* Out,
           uint64_t ModelOffset, uint64_t OutCap, uint64_t* SegOff, uint64_t* Tail, int HTotal, int HModelB, int HSymOff,
           int HSymB, const int* TabBytesD = nullptr, volatile uint64_t* TailH = nullptr)
{ // TabBytesD: the table size from KTables (-1: overflow); TailH: Tail also in mapped pinned memory
  if (TabBytesD)
    TabBytes = max(0, *TabBytesD);
  __shared__ int Buf[96];
  __shared__ uint64_t SScal[4];
  const int Tid = threadIdx.x, NT = blockDim.x;
  const int Per = (NW + NT - 1) / NT, K0 = min(NW, Tid * Per), K1 = min(NW, K0 + Per);
  auto VarLen = [](uint32_t V) { int L = 1; while (V >= 128) { V >>= 7; ++L; } return L; };
  auto PutVar = [](uint8_t* P, uint32_t V) {
    while (V >= 128)
    {
      *P++ = uint8_t(V | 128);
      V >>= 7;
    }
    *P = uint8_t(V);
  };
  auto SegB = [&](int K) -> uint64_t { return 16 + uint64_t((Sb[K] + 31) / 32) * 4 + uint64_t((Nw[K] + 1) / 2) * 4; };
  /* segment bytes (in 16-byte units) and the varint bytes of both lists, one scan of each pair */
  int SegU = 0, LenA = 0, LenB = 0;
  for (int K = K0; K < K1; ++K)
  {
    SegU += int(SegB(K) / 4); // (multiples of 4 bytes)
    if (K >= 1)
      LenA += VarLen(uint32_t(Cu[K] - Cu[K - 1]));
    LenB += VarLen(Nw[K]) + VarLen((Sb[K] + 31) / 32);
  }
  int OffSeg, OffA, TotSeg, TotA;
  BlockScan2(SegU, LenA, Buf, &OffSeg, &OffA, &TotSeg, &TotA);
  int OffB, TotB, Dummy0, Dummy1;
  __syncthreads();
  BlockScan2(LenB, 0, Buf, &OffB, &Dummy0, &TotB, &Dummy1);
  const uint64_t ModelB = 4 + uint64_t(TotA) + uint64_t(TotB) + uint64_t(TabBytes);
  const uint64_t SymOff = (ModelOffset + ModelB + 15) / 16 * 16, SymB = uint64_t(TotSeg) * 4;
  const uint64_t Total = (SymOff + SymB + 7) / 8 * 8;
  const bool Over = Total > OutCap || (TabBytesD && *TabBytesD < 0);
  if (Tid == 0)
  {
    SScal[0] = Total;
    Tail[0] = Total;
    Tail[1] = ModelB;
    Tail[2] = SymOff;
    Tail[3] = SymB;
    Tail[4] = Over ? 1 : 0;
    if (TailH)
    {
      TailH[0] = Total;
      TailH[1] = ModelB;
      TailH[2] = SymOff;
      TailH[3] = SymB;
      TailH[4] = Over ? 1 : 0;
      __threadfence_system();
    }
  }
  if (Over)
    return;
  /* segment offsets */
  uint64_t O = uint64_t(OffSeg) * 4;
  for (int K = K0; K < K1; ++K)
  {
    SegOff[K] = O;
    O += SegB(K);
  }
  if (Tid == NT - 1)
    SegOff[NW] = SymB;
  /* the model */
  uint8_t* M = Out + ModelOffset;
  if (Tid == 0)
    *(uint32_t*)M = uint32_t(NW);
  uint8_t* PA = M + 4 + OffA;
  for (int K = K0; K < K1; ++K)
    if (K >= 1)
    {
      const uint32_t V = uint32_t(Cu[K] - Cu[K - 1]);
      PutVar(PA, V);
      PA += VarLen(V);
    }
  uint8_t* PB = M + 4 + TotA + OffB;
  for (int K = K0; K < K1; ++K)
  {
    PutVar(PB, Nw[K]);
    PB += VarLen(Nw[K]);
    const uint32_t S = (Sb[K] + 31) / 32;
    PutVar(PB, S);
    PB += VarLen(S);
  }
  uint8_t* PT = M + 4 + TotA + TotB;
  for (int I = Tid; I < TabBytes; I += NT)
    PT[I] = Tab[I];
  for (uint64_t I = ModelOffset + ModelB + Tid; I < SymOff; I += NT) // padding
    Out[I] = 0;
  for (uint64_t I = SymOff + SymB + Tid; I < Total; I += NT)
    Out[I] = 0;
  if (Tid == 0)
  { // the header's sizes
    *(uint64_t*)(Out + HTotal) = Total;
    *(uint64_t*)(Out + HModelB) = ModelB;
    *(uint64_t*)(Out + HSymOff) = SymOff;
    *(uint64_t*)(Out + HSymB) = SymB;
  }
}

/* gather the warps' segments (32 states, then the words padded to 4 bytes) into the symbol region (SymOff: the
region's offset in Dst, read on the device; each segment is zeroed first) */
__global__ void
KRansGather(bfs_args B, const uint16_t* Words, const uint32_t* NWords, const uint32_t* States, const uint64_t* SegOff,
            uint8_t* Dst, const uint64_t* SymOff)
{
  const int Wp = blockIdx.x;
  if (SymOff)
  {
    if (SymOff[4])
      return; // overflow
    Dst += SymOff[2];
  }
  uint32_t* D = (uint32_t*)(Dst + SegOff[Wp]);
  for (uint64_t I = threadIdx.x; I < (SegOff[Wp + 1] - SegOff[Wp]) / 4; I += blockDim.x)
    D[I] = 0;
  __syncthreads();
  if (threadIdx.x < 32)
  {
    const int Lane = threadIdx.x;
    const uint32_t X = States[int64_t(Wp) * 32 + Lane];
    const int Lb = 32 - __clz(X);
    atomicOr(&D[Lane >> 3], uint32_t(Lb - 17) << (4 * (Lane & 7)));
    int SbT;
    const int SbO = WarpExcl(Lb - 1, &SbT);
    PutRun(D + 4, uint64_t(SbO), X & ((1u << (Lb - 1)) - 1u), Lb - 1);
  }
  const uint32_t Nw = NWords[Wp];
  const uint64_t S1 = ChainSym(B.Base, B.Tot, B.NU, B.WarpU[Wp + 1]);
  const uint16_t* Src = Words + S1 - Nw;
  uint16_t* Dw = (uint16_t*)(D + 4 + (B.NSteps[Wp] + 31) / 32);
  for (uint32_t I = threadIdx.x; I < Nw; I += blockDim.x)
    Dw[I] = Src[I];
  if (threadIdx.x == 0 && (Nw & 1))
    Dw[Nw] = 0;
}

/* Encoder v5: quantize a unit, its node planes to VAll, the tails to the scratch (Sizes[unit * MaxNP] = tail bits).
V6: stream v6 (counts of the v6 symbols, joint refinement flags, tails without those bits); a template parameter so
that the v5 instance is master's code (no v6 branches, registers or stack) */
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

/* v6: the leaves whose plane is >= 1 and their group's plane (ParP: per group, a byte) */
template <int LC> __device__ __forceinline__ uint32_t
LeafEqMaskT(const int (&Lv)[LPT], uint64_t ParP)
{
  uint32_t M = 0;
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    if (Lv[K] >= 1 && Lv[K] == int(int8_t(uint8_t(ParP >> (8 * (K >> LC))))))
      M |= 1u << K;
  return M;
}

__device__ __forceinline__ uint32_t
LeafEqMask(const int (&Lv)[LPT], int Lcp, uint64_t ParP)
{
  switch (Lcp)
  {
    case 0: return LeafEqMaskT<0>(Lv, ParP);
    case 1: return LeafEqMaskT<1>(Lv, ParP);
    case 2: return LeafEqMaskT<2>(Lv, ParP);
    case 3: return LeafEqMaskT<3>(Lv, ParP);
    default: return LeafEqMaskT<4>(Lv, ParP);
  }
}
template <typename Real, int VM = 0> __global__ void __launch_bounds__(256, 4)
KEncode5(const Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, enc_out Out, int8_t* VAll,
         uint32_t* Cnt, uint32_t* CntW, int SigBytes, const int* List, const int* ListCnt, const Real* Dense, int DenseFirst)
{ // VM: 0 stream v5, 1 v6 (per-plane masks), 2 v6 with symbol set D (idx2V6.h dset)
  constexpr bool V6 = VM >= 1, VD = VM == 2; // Dense: the level's detail coefficients unit-major (raster over the subband grid), unit u at (u - DenseFirst) * leaves // List: the blocks (Bk * NSub + Sub) to code (the others are empty, written by KListEnc); block i codes List[i] // dynamic shared memory: [Sig: SigBytes][the weighted coefficients by leaf index (padded)]
  extern __shared__ unsigned char SmemRaw[];
  int8_t* Sig = (int8_t*)SmemRaw;
  Real* Vs = (Real*)(SmemRaw + SigBytes);
  __shared__ int Buf[96], Buf2[96];
  __shared__ double WarpMax[32];
  __shared__ float WarpMaxF[32];
  __shared__ int Root;
  __shared__ int SFr, SMxd; // frames (significant internal nodes) and the largest d count of a frame
  __shared__ int SSt;       // v6: the frames' steps (lane occupancy of the rANS warps)
  __shared__ int SMxD[MaxDepth]; // v6: the longest frame (steps) of each depth
  __shared__ int SFrD[MaxDepth]; // frames per depth
  const int WFr = Tb.BalFr, WSy = Tb.BalSy;    // warp-partition weight: frames (WFr + max d) + WSy symbols
  if (threadIdx.x == 0)
  {
    SFr = 0;
    SMxd = 0;
    SSt = 0;
  }
  if (threadIdx.x < MaxDepth)
  {
    SFrD[threadIdx.x] = 0;
    SMxD[threadIdx.x] = 0;
  }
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
  if (Out.Stop == -1 && Dense)
    G.Full = true; // debug (timing only): partial units as full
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
            Iv[K / 2] = (R < NLeaves ? uint32_t(__ldg(&Inv[R])) : 0u) | (R + BS < NLeaves ? uint32_t(__ldg(&Inv[R + BS])) << 16 : 0u);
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
        PutV(__ldg(&Inv[R]), V);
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
      PutV(__ldg(&Inv[R]), V);
    }
  }
Gathered:
  __syncthreads();
  if (Out.Stop == 1)
    return;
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
    if (I < NLeaves && (G.Full || LeafValid(G, __ldg(&G.LeafPos[I]))))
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
  else if (FM && (P <= 22 || Out.Stop == -2)) // (-2: debug, timing only)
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
          uint32_t Pos = __ldg(&G.LeafPos[Tid * LPT + K]);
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
  if (Out.Stop == 2)
    return;
  int Lv[LPT]; // leaf planes
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    Lv[K] = ((Valid >> K) & 1) && M[K] ? 31 - __clz(M[K]) : -1;
  /* internal planes: leaf parents (groups of Ncp leaves of this thread), then the max of the children */
  uint64_t GMax = ~uint64_t(0), GMin = 0; // per leaf group: the largest plane, the smallest significant plane
  if (H > 0)
  {
    const int Ncp = T.NChildren[H - 1], Lcp = __ffs(Ncp) - 1; // a power of two
    const int NL = max(0, min(LPT, NLeaves - Tid * LPT)), NG = (NL + Ncp - 1) >> Lcp;
    const int PB = T.NodeBase[H - 1] + ((Tid * LPT) >> Lcp);
    LeafGroupPlanes(Lv, Lcp, GMax, GMin);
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
  if (Out.Stop == 3)
    return;
  /* v6: the leaves whose first refinement bit (bit plane - 1) goes into a joint symbol: plane == the parent's plane >= 1 */
  uint32_t JrM = 0; // (set D: every leaf with plane >= 1 when H > 0, tested on the planes)
  if (!VD && V6 && Out.JR && H > 0) // (the group's plane: GMax; H == 1: the root's, the same)
    JrM = LeafEqMask(Lv, __ffs(T.NChildren[H - 1]) - 1, GMax);
  { // node planes
    const chunk_desc& Cd = Tb.Chunks[G.Chunk];
    int8_t* Vu = VAll + Cd.NodeBase + int64_t(G.Unit - Cd.UnitBase) * V5Stride(T);
    for (int Dp = 0; Dp < H; ++Dp)
    {
      int8_t* Vd = Vu + V5DepthBase(T, Dp);
      for (int J = Tid; J < T.NodeBase[Dp + 1] - T.NodeBase[Dp]; J += BS)
        Vd[J] = Sig[T.NodeBase[Dp] + J];
    }
    if (Tid * LPT < NLeaves)
    {
      uint32_t W[4] = { 0, 0, 0, 0 };
#pragma unroll
      for (int K = 0; K < LPT; ++K)
      {
        uint32_t Bv = uint32_t(uint8_t(int8_t(Lv[K])));
        if (VD ? Lv[K] >= 1 : ((JrM >> K) & 1u) != 0)
          Bv |= 0x40u | (((M[K] >> (Lv[K] - 1)) & 1u) << 5);
        W[K >> 2] |= Bv << (8 * (K & 3));
      }
      *(uint4*)(Vu + V5LeafOff(T) + Tid * LPT) = make_uint4(W[0], W[1], W[2], W[3]);
    }
  }
  if (Out.Stop == 4)
    return;
  int Nb = 0, Off, Tot;
  { /* symbols of the unit (as KBfs codes them): a split mask per significant internal node with > 1 existing
    child, a d per significant child unless implied */
    auto Dcount = [&](int Ep, uint32_t Msk, const int* Vc) -> int {
      if (Ep <= 0 || !Msk)
        return 0;
      const int L = 31 - __clz(Msk);
      bool Zx = false;
      for (int C = 0; C < L; ++C)
        Zx = Zx || (((Msk >> C) & 1) && Vc[C] == Ep);
      return __popc(Msk) - (Zx ? 0 : 1);
    };
    int Cn = 0, Fr = 0, Mxd = 0, St = 0, MxD = 0; // (MxD: v6, the longest frame of the current depth)
    for (int Dp = 0; Dp + 1 < H; ++Dp)
    {
      const int Nc = T.NChildren[Dp], Nd = T.NodeBase[Dp + 1] - T.NodeBase[Dp];
      const int Fr0 = Fr;
      for (int J = Tid; J < Nd; J += BS)
      {
        const int Ep = Sig[T.NodeBase[Dp] + J];
        if (Ep < 0)
          continue;
        int Vc[8];
        uint32_t Ex = 0, Msk = 0;
        for (int C = 0; C < Nc; ++C)
        {
          Vc[C] = Sig[T.NodeBase[Dp + 1] + J * Nc + C];
          if (G.Full || NodeExists(G, Dp + 1, J * Nc + C))
          {
            Ex |= 1u << C;
            if (Vc[C] >= 0)
              Msk |= 1u << C;
          }
        }
        if constexpr (VD)
        { // set D: M0 (> 1 existing child), the significant others (Ep >= 1), their d (Ep >= 2)
          uint32_t M0 = 0;
          for (int C = 0; C < Nc; ++C)
            M0 |= uint32_t(((Ex >> C) & 1u) && Vc[C] == Ep) << C;
          const uint32_t R = Ex & ~M0;
          const int HM = __popc(Ex) >= 2 ? 1 : 0, HS = (R && Ep >= 1) ? 1 : 0, Nd = Ep >= 2 ? __popc(Msk & R) : 0;
          const int Ns = HM + HS + Nd, Sp = Nd ? 2 + Nd : HS ? 2 : HM; // (symbols, steps)
          Cn += Ns;
          ++Fr;
          Mxd = max(Mxd, Sp);
          MxD = max(MxD, Sp);
          St += Sp;
          continue;
        }
        else if constexpr (V6)
        { // v6: one symbol per plane while a candidate is left (the single child's mask at Ps is implied)
          int MinP = 99;
          bool Ins = false;
          for (int C = 0; C < Nc; ++C)
            if ((Ex >> C) & 1u)
            {
              if (Vc[C] >= 0)
                MinP = min(MinP, Vc[C]);
              else
                Ins = true;
            }
          const int Last = v6::FrameLastStep(Ep, min(H - Dp - 1, 3), Ex, false, MinP, Ins);
          Cn += Last < 0 ? 0 : Last + 1 - (__popc(Ex) == 1 ? 1 : 0);
          ++Fr;
          Mxd = max(Mxd, Last + 1);
          MxD = max(MxD, Last + 1);
          St += Last + 1;
          continue;
        }
        const int Nd = Dcount(Ep, Msk, Vc);
        Cn += ((Ex & (Ex - 1)) ? 1 : 0) + Nd;
        ++Fr;
        Mxd = max(Mxd, Nd);
      }
      const int Fw = int(__reduce_add_sync(0xFFFFFFFFu, unsigned(Fr - Fr0)));
      const int Mw = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(MxD)));
      if ((Tid & 31) == 0 && Fw)
      {
        atomicAdd(&SFrD[Dp], Fw);
        atomicMax(&SMxD[Dp], Mw);
      }
      MxD = 0;
    }
    if (H > 0)
    {
      const int Fr0 = Fr;
      const int Ncp = T.NChildren[H - 1], Lcp = __ffs(Ncp) - 1;
      const int NL = max(0, min(LPT, NLeaves - Tid * LPT)), NG = (NL + Ncp - 1) >> Lcp;
      const int PB = T.NodeBase[H - 1] + ((Tid * LPT) >> Lcp);
      uint32_t SigM = 0, EqM = 0; // leaves: significant; equal to their parent's plane
#pragma unroll
      for (int K = 0; K < LPT; ++K)
      {
        const int Ep = H == 1 ? Root : int(Sig[PB + (K >> Lcp)]);
        if (((Valid >> K) & 1) && Lv[K] >= 0)
          SigM |= 1u << K;
        if (Lv[K] == Ep)
          EqM |= 1u << K;
      }
      for (int Gi = 0; Gi < NG; ++Gi)
      {
        const int Ep = H == 1 ? Root : int(Sig[PB + Gi]);
        if (Ep < 0)
          continue;
        const uint32_t Gm = ((1u << Ncp) - 1u) << (Gi * Ncp);
        const uint32_t Ex = Valid & Gm, Msk = SigM & Gm;
        if constexpr (VD)
        { // set D: M0, the significant others, their d (Ep >= 2), the refinement bits of M0 (Ep >= 1)
          const uint32_t ExG = Ex >> (Gi * Ncp), M0 = (EqM & Ex) >> (Gi * Ncp), R = ExG & ~M0;
          const uint32_t SR = (Msk >> (Gi * Ncp)) & R;
          const int HM = __popc(ExG) >= 2 ? 1 : 0, HS = Ep >= 1 ? 1 : 0; // (S with the refinement bits of M0)
          const int Nd = Ep >= 2 ? __popc(SR) : 0;
          const int Ns = HM + HS + Nd, Sp = Nd ? 2 + Nd : HS ? 2 : HM; // (symbols, steps)
          Cn += Ns;
          ++Fr;
          Mxd = max(Mxd, Sp);
          MxD = max(MxD, Sp);
          St += Sp;
          continue;
        }
        else if constexpr (V6)
        {
          const int MinP = int(uint8_t(GMin >> (8 * Gi))); // (the significant leaves of the group: Msk)
          const uint32_t ExG = Ex >> (Gi * Ncp);
          const int Last = v6::FrameLastStep(Ep, 0, ExG, Out.JR != 0, MinP, (Ex & ~Msk) != 0);
          Cn += Last < 0 ? 0 : Last + 1 - (__popc(ExG) == 1 ? 1 : 0);
          ++Fr;
          Mxd = max(Mxd, Last + 1);
          MxD = max(MxD, Last + 1);
          St += Last + 1;
          continue;
        }
        Cn += (Ex & (Ex - 1)) ? 1 : 0;
        ++Fr;
        if (Ep > 0 && Msk)
        {
          const uint32_t Last = 1u << (31 - __clz(Msk));
          const int Nd = __popc(Msk) - ((EqM & Msk & ~Last) ? 0 : 1);
          Cn += Nd;
          Mxd = max(Mxd, Nd);
        }
      }
      const int Fw = int(__reduce_add_sync(0xFFFFFFFFu, unsigned(Fr - Fr0)));
      const int Mw = int(__reduce_max_sync(0xFFFFFFFFu, unsigned(MxD)));
      if ((Tid & 31) == 0 && Fw)
      {
        atomicAdd(&SFrD[H - 1], Fw);
        atomicMax(&SMxD[H - 1], Mw);
      }
    }
    /* one scan: symbol counts and tail bits (sign + bits below the MSB per significant leaf) */
#pragma unroll
    for (int K = 0; K < LPT; ++K)
      Nb += VD ? (H > 0 ? Lv[K] + (Lv[K] < 1 ? 1 : 0) : 1 + Lv[K]) : Lv[K] >= 0 ? 1 + Lv[K] - int((JrM >> K) & 1u) : 0;
    Fr = __reduce_add_sync(0xFFFFFFFFu, unsigned(Fr));
    Mxd = __reduce_max_sync(0xFFFFFFFFu, unsigned(Mxd));
    St = __reduce_add_sync(0xFFFFFFFFu, unsigned(St));
    if ((Tid & 31) == 0)
    {
      atomicAdd(&SFr, Fr);
      atomicMax(&SMxd, Mxd);
      atomicAdd(&SSt, St);
    }
    int O1, T1;
    BlockScan2(Cn, Nb, Buf2, &O1, &Off, &T1, &Tot); // (its barrier also completes SFr, SMxd)
    if (Tid == 0)
    {
      Cnt[G.Unit] = uint32_t(T1);
      uint32_t W6 = 0; // v6: per depth, frames x (2 + the longest frame): ~ the warp steps (rounds take their longest frame)
      if constexpr (V6)
        for (int Dp = 0; Dp < H && Dp < MaxDepth; ++Dp)
          W6 += uint32_t(SFrD[Dp]) * uint32_t(2 + SMxD[Dp]);
      CntW[G.Unit] = V6 ? W6 : uint32_t(SFr * (WFr + SMxd)) + uint32_t(T1) * WSy; // ~ decoder cycles (fit: steps, symbols, frames)
    }
    if (Out.NFu && Tid < Out.NFuDepths)
      Out.NFu[int64_t(Tid) * Out.NFuStride + G.Unit] = uint32_t(SFrD[Tid]);
  }
  if (Out.Stop == 5)
    return;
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
    { // sign, then the bits below the MSB (v6: below the first refinement bit when a joint symbol carries it)
      // (set D, H > 0: 1 + E = max(plane, 1): the sign and the bits below the first refinement bit)
      const int E = VD ? (H > 0 ? max(Lv[K], 1) - 1 : Lv[K]) : Lv[K] - int((JrM >> K) & 1u);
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

/* Decoder v5: the magnitudes of a unit from its leaf planes and tails, dequantized and scattered */
template <typename Real, bool V6 = false> __device__ __forceinline__ void
ReconUnit(Real* A, const coder_tables& Tb, const level_args& La, int Cut, double Rounding, const dec_in& In,
          const int8_t* VAll, int Mode, Real* Dense, int DenseFirst, int Bi)
{ // Dense: unit-major raster output (empty units are not written) // Mode 0: every unit; 1: the empty units only (zeros); 2: the non-empty units only // dynamic shared memory: the unit's values by leaf index (padded), written out leaf by leaf (coalesced)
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
  auto Out = [&](int R, Real V) {
    const int X = R & (T.D[0] - 1), Y = (R >> Lx) & (T.D[1] - 1), Z = R >> Lxy;
    if (G.Full || (X < G.SbV[0] && Y < G.SbV[1] && Z < G.SbV[2]))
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
    Pos[K] = (NeedPos && Tid * LPT + K < NLeaves) ? __ldg(&G.LeafPos[Tid * LPT + K]) : 0u;
#pragma unroll
  for (int K = 0; K < LPT; ++K)
    if (Tid * LPT + K < NLeaves && (G.Full || LeafValid(G, Pos[K])))
      Valid |= 1u << K;
  int Lv[LPT];
  uint32_t Jr = 0, JrB = 0; // v6: leaves whose bit plane - 1 came in a joint symbol, and its values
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
    if (Tid * LPT < NLeaves)
    {
      const chunk_desc& Cd = Tb.Chunks[G.Chunk];
      const int8_t* Vu = VAll + Cd.NodeBase + int64_t(G.Unit - Cd.UnitBase) * V5Stride(T);
      W = *(const uint4*)(Vu + V5LeafOff(T) + Tid * LPT);
      const int Ncp = T.NChildren[H - 1];
      const int8_t* Lp = Vu + T.VBase[H - 1] + (Tid * LPT) / Ncp;
      for (int K0 = 0; K0 < LPT; K0 += Ncp)
        if (H == 1 || (Tid * LPT + K0 < NLeaves && Lp[K0 / Ncp] >= 0))
          Ok |= ((1u << Ncp) - 1u) << K0;
    }
    const uint32_t Ws[4] = { W.x, W.y, W.z, W.w };
#pragma unroll
    for (int K = 0; K < LPT; ++K)
    {
      const uint32_t Bv = (Ws[K >> 2] >> (8 * (K & 3))) & 0xFFu;
      Lv[K] = ((Ok >> K) & 1) ? int(int8_t(uint8_t(Bv))) : -1;
      if (V6 && Lv[K] >= 0)
      { // v6: bit 6: the first refinement bit came in a joint symbol, its value in bit 5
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
  uint64_t Pr = In.UnitOff[G.Unit] + Off;
  uint32_t Rr[LPT]; // the tails (independent loads)
#pragma unroll
  for (int K = 0; K < LPT; ++K)
  {
    const int L = Lv[K] >= 0 ? 1 + Lv[K] - int((Jr >> K) & 1u) : 0;
    Rr[K] = L ? GetRun2(In.Payload, In.Payload1, In.PayWs, Pr, L) : 0u;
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
      if ((Jr >> K) & 1u) // (Eb >= 1) bit Eb - 1 from the joint symbol, the tail holds the bits below it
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
  const uint16_t* Inv = Tb.InvLeaf + T.InvBase;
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
    {
      const int I = __ldg(&Inv[R]);
      Du[R] = Weighted(R, Vs[I + (I >> 5)]);
    }
    return;
  }
#pragma unroll 4
  for (int R = Tid; R < NLeaves; R += blockDim.x)
  {
    const int I = __ldg(&Inv[R]);
    Out(R, Weighted(R, Vs[I + (I >> 5)]));
  }
}

/* one block per unit (List == nullptr), or blocks looping over the listed blocks (the non-empty units of a dense
level: an empty unit writes nothing there) */
template <typename Real, bool V6 = false> __global__ void
KRecon(Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, dec_in In, const int8_t* VAll, int Mode,
       Real* Dense, int DenseFirst, const int* List, const int* ListCnt)
{
  if (!List)
  {
    ReconUnit<Real, V6>(A, Tb, La, Cut, Rounding, In, VAll, Mode, Dense, DenseFirst, int(blockIdx.x));
    return;
  }
  const int N = *ListCnt;
  for (int I = blockIdx.x; I < N; I += gridDim.x)
  {
    ReconUnit<Real, V6>(A, Tb, La, Cut, Rounding, In, VAll, Mode, Dense, DenseFirst, __ldg(&List[I]));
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

/* total bits of each unit (planes 0 .. E - 1) */
__global__ void
KUnitTotals(const uint32_t* Sizes, const uint8_t* Exps, int NU, uint32_t* Tot)
{
  const int U = blockIdx.x * blockDim.x + threadIdx.x;
  if (U >= NU)
    return;
  const int E = Exps[U];
  uint32_t T = 0;
  for (int Pl = 0; Pl < E; ++Pl)
    T += Sizes[int64_t(U) * MaxNP + Pl];
  Tot[U] = T;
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

/* one warp per segment (the exponent tree, then the totals of the non-empty units); Out == nullptr: count the bits
into SegLen */
__global__ void __launch_bounds__(128)
KSegTablesW(const uint8_t* Exps, const uint32_t* Tot, int NU, int NSeg, uint32_t* Out, const uint64_t* TopBits,
            const uint64_t* SegOff, uint32_t* SegLen)
{
  __shared__ uint32_t TAll[4][2 * SegUnits];
  const int Lane = threadIdx.x & 31;
  const int Sg = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (Sg >= NSeg)
    return;
  uint32_t* T = TAll[threadIdx.x >> 5];
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  const uint64_t Pos = Out ? *TopBits + SegOff[Sg] : 0;
  uint32_t E[2], Tt[2];
#pragma unroll
  for (int J = 0; J < 2; ++J)
  {
    const int I = Lane + 32 * J;
    E[J] = I < N ? Exps[U0 + I] : 0u;
    Tt[J] = I < N ? Tot[U0 + I] : 0u;
    if (I < N)
      T[N - 1 + I] = E[J] + 1;
  }
  const int B1 = WarpBicPut(T, N, Out, Pos);
  /* the non-empty units' totals, in unit order */
  const unsigned M0 = __ballot_sync(0xFFFFFFFFu, E[0] != 0), M1 = __ballot_sync(0xFFFFFFFFu, E[1] != 0);
  const int M = __popc(M0) + __popc(M1);
  const unsigned LtM = (1u << Lane) - 1u;
  if (E[0])
    T[M - 1 + __popc(M0 & LtM)] = Tt[0] + 1;
  if (E[1])
    T[M - 1 + __popc(M0) + __popc(M1 & LtM)] = Tt[1] + 1;
  const int B2 = WarpBicPut(T, M, Out, Pos + uint64_t(B1));
  if (!Out && Lane == 0)
    SegLen[Sg] = uint32_t(B1 + B2);
}

/* one thread per segment; Out == nullptr: count the bits into SegLen */
__global__ void
KSegTables(const uint8_t* Exps, const uint32_t* Tot, int NU, int NSeg, uint32_t* Out, const uint64_t* TopBits,
           const uint64_t* SegOff, uint32_t* SegLen)
{
  const int Sg = blockIdx.x * blockDim.x + threadIdx.x;
  if (Sg >= NSeg)
    return;
  uint32_t T[2 * SegUnits];
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  bit_sink S{ Out, Out ? *TopBits + SegOff[Sg] : 0 };
  int M = 0;
  for (int I = 0; I < N; ++I)
  {
    const uint32_t E = Exps[U0 + I];
    T[N - 1 + I] = E + 1;
    M += E != 0;
  }
  BicPut(S, T, N);
  int J = 0;
  for (int I = 0; I < N; ++I)
    if (Exps[U0 + I])
      T[M - 1 + J++] = Tot[U0 + I] + 1;
  BicPut(S, T, M);
  if (!Out)
    SegLen[Sg] = uint32_t(S.Pos);
}

__global__ void
KSegTablesDec(const uint32_t* In, const uint64_t* TopBits, const uint64_t* SegOff, int NU, int NSeg, uint8_t* Exps,
              uint32_t* Tot)
{
  const int Sg = blockIdx.x * blockDim.x + threadIdx.x;
  if (Sg >= NSeg)
    return;
  uint32_t T[2 * SegUnits];
  uint8_t Ex[SegUnits];
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  bit_src S{ In, *TopBits + SegOff[Sg] };
  BicGet(S, T, N);
  int M = 0;
  for (int I = 0; I < N; ++I)
  {
    Ex[I] = uint8_t(T[N - 1 + I] - 1);
    Exps[U0 + I] = Ex[I];
    M += Ex[I] != 0;
  }
  BicGet(S, T, M);
  int J = 0;
  for (int I = 0; I < N; ++I)
    Tot[U0 + I] = Ex[I] ? T[M - 1 + J++] - 1 : 0u;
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

/* ---- the encoder's container counts in three launches (were KUnitTotals, KSegTablesW, KTopTable, four cub scans,
two KPassTot, KScalars: ~14 tiny launches on the critical path) ---- */

/* a warp per segment: the units' totals (KUnitTotals), the segment's table bits (KSegTablesW, count), the segment's sums
of the unit totals, symbol counts, step estimates (SegSum[0 / NSeg / 2 NSeg + Sg]) */
__global__ void __launch_bounds__(128)
KSegCount(const uint32_t* Sizes, const uint8_t* Exps, const uint32_t* Cnt, const uint32_t* CntW, int NU, int NSeg,
          uint32_t* Tot, uint32_t* SegLen, uint64_t* SegSum, const uint32_t* NFu, int NFuDepths)
{ // NFu (depth-major, stride NU): the segment's frame sums per depth in SegSum[(3 + D) NSeg + Sg]
  __shared__ uint32_t TAll[4][2 * SegUnits];
  const int Lane = threadIdx.x & 31;
  const int Sg = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (Sg >= NSeg)
    return;
  uint32_t* T = TAll[threadIdx.x >> 5];
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  uint32_t E[2], Tt[2];
  uint64_t STot = 0, SCnt = 0, SCntW = 0;
#pragma unroll
  for (int J = 0; J < 2; ++J)
  {
    const int I = Lane + 32 * J;
    E[J] = I < N ? Exps[U0 + I] : 0u;
    uint32_t Tv = 0;
    if (I < N)
    {
      for (int Pl = 0; Pl < int(E[J]); ++Pl)
        Tv += Sizes[int64_t(U0 + I) * MaxNP + Pl];
      Tot[U0 + I] = Tv;
      T[N - 1 + I] = E[J] + 1;
      SCnt += Cnt[U0 + I];
      SCntW += CntW[U0 + I];
    }
    Tt[J] = Tv;
    STot += Tv;
  }
  const int B1 = WarpBicPut(T, N, nullptr, 0);
  const unsigned M0 = __ballot_sync(0xFFFFFFFFu, E[0] != 0), M1 = __ballot_sync(0xFFFFFFFFu, E[1] != 0);
  const int M = __popc(M0) + __popc(M1);
  const unsigned LtM = (1u << Lane) - 1u;
  if (E[0])
    T[M - 1 + __popc(M0 & LtM)] = Tt[0] + 1;
  if (E[1])
    T[M - 1 + __popc(M0) + __popc(M1 & LtM)] = Tt[1] + 1;
  const int B2 = WarpBicPut(T, M, nullptr, 0);
  for (int D = 16; D > 0; D >>= 1)
  {
    STot += __shfl_xor_sync(0xFFFFFFFFu, STot, D);
    SCnt += __shfl_xor_sync(0xFFFFFFFFu, SCnt, D);
    SCntW += __shfl_xor_sync(0xFFFFFFFFu, SCntW, D);
  }
  if (Lane == 0)
  {
    SegLen[Sg] = uint32_t(B1 + B2);
    SegSum[Sg] = STot;
    SegSum[NSeg + Sg] = SCnt;
    SegSum[2 * NSeg + Sg] = SCntW;
  }
  for (int D = 0; D < NFuDepths; ++D)
  {
    uint32_t F = 0;
#pragma unroll
    for (int J = 0; J < 2; ++J)
    {
      const int I = Lane + 32 * J;
      if (I < N)
        F += NFu[int64_t(D) * NU + U0 + I];
    }
    F = __reduce_add_sync(0xFFFFFFFFu, F);
    if (Lane == 0)
      SegSum[int64_t(3 + D) * NSeg + Sg] = F;
  }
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

/* exclusive scan of N values into Out (one block); returns the total */
template <typename T> __device__ __forceinline__ uint64_t
BlockScanArr(const T* A, int N, uint64_t* Out, uint64_t* Sm)
{
  uint64_t Carry = 0;
  for (int I0 = 0; I0 < N; I0 += blockDim.x)
  {
    const int I = I0 + threadIdx.x;
    const uint64_t V = I < N ? uint64_t(A[I]) : 0;
    uint64_t Tt;
    const uint64_t E = BlockExcl64(V, &Tt, Sm);
    if (I < N)
      Out[I] = Carry + E;
    Carry += Tt;
  }
  return Carry;
}

/* one block: the top table's bits (KTopTable, count), the segment offsets, the segment bases of the unit totals,
symbol counts, step estimates (SegBase as SegSum), the totals (TotSym, BaseWTot) and the container scalars (KScalars) */
__global__ void __launch_bounds__(1024)
KTailTop(const uint32_t* SegLen, int NSeg, uint32_t* Tree, const uint64_t* SegSum, const uint32_t* Tot, int NU,
         const int* Err, uint64_t* SegOff, uint64_t* SegBase, uint64_t* TopBits, uint64_t* TotSym, uint64_t* BaseWTot,
         volatile uint64_t* Scal, const uint32_t* NonEmpty, volatile uint32_t* NonEmptyH, int NFuDepths, uint32_t* GS)
{ // Scal, NonEmptyH: mapped pinned memory (the host reads them after an event); GS[NU NFuDepths]: the frame total
  // (the depth-major frame offsets: segment bases of every depth, carried across depths)
  extern __shared__ uint32_t TSm[];
  __shared__ int Sc[32];
  __shared__ uint64_t Sm64[32];
  TopTableBody(SegLen, NSeg, Tree ? Tree : TSm, nullptr, TopBits, Sc);
  __syncthreads();
  const uint64_t TSeg = BlockScanArr(SegLen, NSeg, SegOff, Sm64);
  const uint64_t TTot = BlockScanArr(SegSum, NSeg, SegBase, Sm64);
  const uint64_t TCnt = BlockScanArr(SegSum + NSeg, NSeg, SegBase + NSeg, Sm64);
  const uint64_t TCntW = BlockScanArr(SegSum + 2 * NSeg, NSeg, SegBase + 2 * NSeg, Sm64);
  uint64_t FCarry = 0;
  for (int D = 0; D < NFuDepths; ++D)
  {
    uint64_t* Sb = SegBase + int64_t(3 + D) * NSeg;
    const uint64_t T = BlockScanArr(SegSum + int64_t(3 + D) * NSeg, NSeg, Sb, Sm64);
    for (int I = threadIdx.x; I < NSeg; I += blockDim.x)
      Sb[I] += FCarry;
    FCarry += T;
  }
  if (GS && threadIdx.x == 0)
    GS[int64_t(NU) * NFuDepths] = uint32_t(FCarry);
  if (threadIdx.x == 0)
  {
    *TotSym = TCnt;
    *BaseWTot = TCntW;
    const uint32_t LastTot = NU ? Tot[NU - 1] : 0u, LastSeg = NSeg ? SegLen[NSeg - 1] : 0u;
    Scal[0] = *TopBits;
    Scal[1] = TSeg - LastSeg;  // SegOff[NSeg - 1]
    Scal[2] = TTot - LastTot;  // UnitOff[NU - 1]
    Scal[3] = LastSeg;
    Scal[4] = LastTot;
    Scal[5] = uint64_t(*Err);
    Scal[6] = TCnt;
  }
  if (NonEmpty && threadIdx.x < MaxLevels)
    NonEmptyH[threadIdx.x] = NonEmpty[threadIdx.x];
  __threadfence_system();
}

/* the model's frequency tables serialized on the device (the host's fast_bits writer: LSB-first codes; per context:
a presence bit; d contexts: Gamma(f + 1) per symbol; mask contexts: Gamma(nonzero count), then per nonzero symbol
Gamma(gap to the previous one), Gamma(f); d contexts of plane 0 are skipped). One block of 1024 threads: a warp per
context, a block scan of the context lengths, codes or-ed into zeroed words. Out: TabCap words; *Bytes: the size. */
__device__ __forceinline__ int
GammaLen(uint32_t V)
{
  return 2 * (31 - __clz(V)) + 1;
}

__device__ __forceinline__ void
OrBits(uint32_t* W, uint64_t P, uint32_t Code, int Len)
{ // Len <= 32
  const uint32_t I = uint32_t(P >> 5), O = uint32_t(P & 31);
  atomicOr(&W[I], Code << O);
  if (O + Len > 32)
    atomicOr(&W[I + 1], Code >> (32 - O));
}

__device__ __forceinline__ uint32_t
GammaCode(uint32_t V)
{ // (V & (2^N - 1)) << (N + 1) | 2^N, 2N + 1 bits
  const int N = 31 - __clz(V);
  return ((V & ((1u << N) - 1u)) << (N + 1)) | (1u << N);
}

__global__ void __launch_bounds__(1024)
KTables(const uint16_t* Cum, const uint8_t* Pres, uint32_t* Out, int TabCapWords, int* Bytes)
{
  constexpr int NC = NDCtx + NMCtx;
  __shared__ uint32_t Len[NC];
  __shared__ uint64_t Off[NC];
  __shared__ uint64_t Sm64[32];
  const int Lane = threadIdx.x & 31, W = threadIdx.x >> 5, NWp = blockDim.x >> 5;
  /* one context by one warp: Mode 0 lengths only, 1 write at Off[Cx] */
  auto Ctx = [&](int Cx, bool Write) -> uint32_t {
    const bool Dc = Cx < NDCtx;
    if (Dc && (Cx & 31) == 0)
      return 0;
    const uint64_t P0 = Write ? Off[Cx] : 0;
    if (!Pres[Cx])
      return 1; // a zero bit (the words are zeroed)
    if (Write && Lane == 0)
      OrBits(Out, P0, 1u, 1);
    const uint16_t* Cm = Cum + (Dc ? size_t(Cx) * DStride : CumMBase + size_t(Cx - NDCtx) * MStride);
    uint64_t Pos = 1;
    if (Dc)
    {
      const int N = (Cx & 31) + 1;
      const uint32_t V = Lane < N ? uint32_t(Cm[Lane + 1] - Cm[Lane]) + 1u : 1u;
      const int L = Lane < N ? GammaLen(V) : 0;
      int Tl;
      const int Ex = WarpExcl(L, &Tl);
      if (Write && L)
        OrBits(Out, P0 + Pos + uint64_t(Ex), GammaCode(V), L);
      return uint32_t(Pos + Tl);
    }
    uint32_t M[8];
    int Nz = 0;
#pragma unroll
    for (int K = 0; K < 8; ++K)
    {
      const int Sy = 32 * K + Lane;
      M[K] = __ballot_sync(0xFFFFFFFFu, Cm[Sy + 1] != Cm[Sy]);
      Nz += __popc(M[K]);
    }
    const int Lz = GammaLen(uint32_t(Nz));
    if (Write && Lane == 0)
      OrBits(Out, P0 + Pos, GammaCode(uint32_t(Nz)), Lz);
    Pos += uint64_t(Lz);
    int Prev = -1; // the last nonzero symbol of the previous groups
#pragma unroll
    for (int K = 0; K < 8; ++K)
    {
      const int Sy = 32 * K + Lane;
      const bool On = (M[K] >> Lane) & 1u;
      const uint32_t Below = M[K] & ((1u << Lane) - 1u);
      const int Pv = Below ? 32 * K + (31 - __clz(Below)) : Prev;
      const uint32_t Gp = uint32_t(Sy - Pv), F = uint32_t(Cm[Sy + 1] - Cm[Sy]);
      const int L1 = On ? GammaLen(Gp) : 0, L2 = On ? GammaLen(F) : 0;
      int Tl;
      const int Ex = WarpExcl(L1 + L2, &Tl);
      if (Write && On)
      {
        OrBits(Out, P0 + Pos + uint64_t(Ex), GammaCode(Gp), L1);
        OrBits(Out, P0 + Pos + uint64_t(Ex + L1), GammaCode(F), L2);
      }
      Pos += uint64_t(Tl);
      if (M[K])
        Prev = 32 * K + (31 - __clz(M[K]));
    }
    return uint32_t(Pos);
  };
  for (int Cx = W; Cx < NC; Cx += NWp)
  {
    const uint32_t L = Ctx(Cx, false);
    if (Lane == 0)
      Len[Cx] = L;
  }
  __syncthreads();
  uint64_t Total = 0;
  {
    uint64_t Carry = 0;
    for (int I0 = 0; I0 < NC; I0 += blockDim.x)
    {
      const int I = I0 + threadIdx.x;
      const uint64_t V = I < NC ? uint64_t(Len[I]) : 0;
      uint64_t Tt;
      const uint64_t E = BlockExcl64(V, &Tt, Sm64);
      if (I < NC)
        Off[I] = Carry + E;
      Carry += Tt;
    }
    Total = Carry;
  }
  const uint64_t NeedW = (Total + 31) / 32 + 1;
  const int NWords = NeedW < uint64_t(TabCapWords) ? int(NeedW) : TabCapWords;
  for (int I = threadIdx.x; I < NWords; I += blockDim.x)
    Out[I] = 0;
  __syncthreads();
  if ((Total + 31) / 32 + 1 <= uint64_t(TabCapWords))
    for (int Cx = W; Cx < NC; Cx += NWp)
      Ctx(Cx, true);
  if (threadIdx.x == 0)
    *Bytes = (Total + 31) / 32 + 1 <= uint64_t(TabCapWords) ? int((Total + 7) / 8) : -1;
}

/* a warp per segment: the units' exclusive offsets of the totals, symbol counts, step estimates */
__global__ void __launch_bounds__(128)
KUnitOffsets(const uint32_t* Tot, const uint32_t* Cnt, const uint32_t* CntW, int NU, int NSeg, const uint64_t* SegBase,
             uint64_t* UnitOff, uint64_t* Base, uint64_t* BaseW, const uint32_t* NFu, int NFuDepths, uint32_t* GS)
{ // GS[D NU + U]: the exclusive depth-major prefix of NFu (KRecordV's record offsets)
  const int Lane = threadIdx.x & 31;
  const int Sg = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (Sg >= NSeg)
    return;
  const int U0 = Sg * SegUnits, N = min(SegUnits, NU - U0);
  const uint32_t* Src[3] = { Tot, Cnt, CntW };
  uint64_t* Dst[3] = { UnitOff, Base, BaseW };
#pragma unroll
  for (int A = 0; A < 3; ++A)
  {
    uint64_t Carry = SegBase[int64_t(A) * NSeg + Sg];
#pragma unroll
    for (int J = 0; J < 2; ++J)
    {
      const int I = Lane + 32 * J;
      const uint64_t V = I < N ? uint64_t(Src[A][U0 + I]) : 0;
      uint64_t X = V;
      for (int D = 1; D < 32; D <<= 1)
      {
        const uint64_t Y = __shfl_up_sync(0xFFFFFFFFu, X, D);
        if (Lane >= D)
          X += Y;
      }
      if (I < N)
        Dst[A][U0 + I] = Carry + X - V;
      Carry += __shfl_sync(0xFFFFFFFFu, X, 31);
    }
  }
  if (GS)
    for (int D = 0; D < NFuDepths; ++D)
    {
      uint32_t Carry = uint32_t(SegBase[int64_t(3 + D) * NSeg + Sg]);
#pragma unroll
      for (int J = 0; J < 2; ++J)
      {
        const int I = Lane + 32 * J;
        const uint32_t V = I < N ? NFu[int64_t(D) * NU + U0 + I] : 0u;
        uint32_t X = V;
        for (int Dd = 1; Dd < 32; Dd <<= 1)
        {
          const uint32_t Y = __shfl_up_sync(0xFFFFFFFFu, X, Dd);
          if (Lane >= Dd)
            X += Y;
        }
        if (I < N)
          GS[int64_t(D) * NU + U0 + I] = Carry + X - V;
        Carry += __shfl_sync(0xFFFFFFFFu, X, 31);
      }
    }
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

/* ANS chunk descriptors (compression): chunk i of the raw payload -> slot i of the output area */
__global__ void
KAnsChunks(uint8_t* Raw, uint64_t RawBytes, uint32_t CS, int NC, uint8_t* Slots, uint64_t SlotBytes, void** PIn,
           size_t* InSz, void** POut)
{
  for (int I = blockIdx.x * blockDim.x + threadIdx.x; I < NC; I += gridDim.x * blockDim.x)
  {
    PIn[I] = Raw + uint64_t(I) * CS;
    InSz[I] = size_t(min(uint64_t(CS), RawBytes - uint64_t(I) * CS));
    POut[I] = Slots + uint64_t(I) * SlotBytes;
  }
}

/* gather the compressed chunks behind the size table (one block per chunk) */
__global__ void
KAnsGather(void* const* POut, const size_t* CompSz, const uint64_t* Off, uint8_t* Dst, uint32_t* SizeTab)
{
  const int I = blockIdx.x;
  const uint8_t* Src = (const uint8_t*)POut[I];
  const size_t N = CompSz[I];
  if (threadIdx.x == 0)
    SizeTab[I] = uint32_t(N);
  const uint64_t D = Off[I];
  for (size_t J = threadIdx.x * 16; J < N; J += blockDim.x * 16)
  {
    if (J + 16 <= N)
      *(uint4*)(Dst + D + J) = *(const uint4*)(Src + J);
    else
      for (size_t K = J; K < N; ++K)
        Dst[D + K] = Src[K];
  }
}

/* ANS chunk descriptors (decompression), one thread: offsets from the size table */
__global__ void
KAnsDecChunks(const uint8_t* Pay, int NC, uint64_t RawBytes, uint32_t CS, uint8_t* Raw, const void** PIn, size_t* InSz,
              size_t* OutCap, void** POut)
{
  const uint32_t* SizeTab = (const uint32_t*)Pay;
  uint64_t Off = (uint64_t(NC) * 4 + 15) / 16 * 16;
  for (int I = 0; I < NC; ++I)
  {
    PIn[I] = Pay + Off;
    InSz[I] = SizeTab[I];
    OutCap[I] = size_t(min(uint64_t(CS), RawBytes - uint64_t(I) * CS));
    POut[I] = Raw + uint64_t(I) * CS;
    Off += (uint64_t(SizeTab[I]) + 15) / 16 * 16;
  }
}

/* Copy each unit's streams (contiguous in the scratch, planes from the top) to the payload: one warp per unit */
__global__ void
KMoveUnits(const uint32_t* Scratch, const uint64_t* UnitBase, const uint32_t* Tot, const uint64_t* UnitOff,
           uint32_t* Payload, int NU)
{
  const int Lane = threadIdx.x & 31;
  const int U = int((blockIdx.x * int64_t(blockDim.x) + threadIdx.x) >> 5);
  if (U >= NU)
    return;
  const uint32_t N = Tot[U];
  const uint64_t Src = UnitBase[U], Dst = UnitOff[U];
  for (uint32_t B = Lane * 32u; B < N; B += 32u * 32u)
  {
    int Len = int(min(32u, N - B));
    PutRun(Payload, Dst + B, GetRun(Scratch, Src + B, Len), Len);
  }
}

/* v5 encoder: the two end words of every non-empty unit's payload range zeroed (KMoveUnits2 ORs into them); words
[0, Ws) are in W0 (the bytes the rANS states carry), the others at W1 + (w - Ws) (the stored payload, in the output) */
__global__ void
KUnitEnds(const uint32_t* Tot, const uint64_t* UnitOff, uint32_t* W0, uint32_t* W1, uint64_t Ws, int NU)
{
  const int U = blockIdx.x * blockDim.x + threadIdx.x;
  if (U >= NU)
    return;
  const uint32_t N = Tot[U];
  if (!N)
    return;
  const uint64_t D0 = UnitOff[U], Wa = D0 >> 5, Wl = (D0 + N - 1) >> 5;
  (Wa < Ws ? W0[Wa] : W1[Wa - Ws]) = 0u;
  (Wl < Ws ? W0[Wl] : W1[Wl - Ws]) = 0u;
}

/* v5 encoder: the units' tail bits from the scratch into the payload, one warp per unit, word by word: words inside
the unit's bit range are stored, its two end words (shared with the neighbours) ORed. Part 1: only the words < Ws (the
carried words, which KRansEncR reads), part 2: only the others, 0: all */
__global__ void
KMoveUnits2(const uint32_t* Scratch, const uint64_t* UnitBase, const uint32_t* Tot, const uint64_t* UnitOff,
            uint32_t* W0, uint32_t* W1, uint64_t Ws, int NU, int Part = 0)
{
  const int Lane = threadIdx.x & 31;
  const int NWp = int((gridDim.x * int64_t(blockDim.x)) >> 5); // (part 2: a small grid, warps loop over the units)
  for (int U = int((blockIdx.x * int64_t(blockDim.x) + threadIdx.x) >> 5); U < NU; U += NWp)
  {
  const uint32_t N = Tot[U];
  if (!N)
    continue;
  const uint64_t Src = UnitBase[U], D0 = UnitOff[U], D1 = D0 + N;
  uint64_t Wa = D0 >> 5, Wb = (D1 + 31) >> 5;
  if (Part == 1)
    Wb = min(Wb, Ws);
  else if (Part == 2)
    Wa = max(Wa, Ws);
  for (uint64_t W = Wa + Lane; W < Wb; W += 32)
  {
    const uint64_t B0 = W << 5;
    uint32_t* Dw = W < Ws ? W0 + W : W1 + (W - Ws);
    if (B0 >= D0 && B0 + 32 <= D1)
      *Dw = GetRun(Scratch, Src + (B0 - D0), 32);
    else
    {
      const uint64_t Lo = max(B0, D0), Hi = min(B0 + 32, D1);
      atomicOr(Dw, GetRun(Scratch, Src + (Lo - D0), int(Hi - Lo)) << int(Lo - B0));
    }
  }
  }
}

/* the encoder's state resets in one launch (were 4 memsets): cursor, error flag, non-empty counts, frame counts */
__global__ void
KReset(uint64_t* Cursor, int* Err, uint32_t* NonEmpty, int NNe, uint32_t* NFu, int64_t NNFu, unsigned* Hist, int NHist,
       int* RecCtr)
{ // (also KRecordV's histogram and unit counter)
  const int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x;
  if (I == 0)
  {
    *Cursor = 0;
    *Err = 0;
    if (RecCtr)
      *RecCtr = 0;
  }
  if (Hist)
    for (int64_t J = I; J < NHist; J += int64_t(gridDim.x) * blockDim.x)
      Hist[J] = 0;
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

#include "idx2GpuV6.cuh"
#include "idx2GpuV6D.cuh"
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
  bool Fused = true;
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
  /* lossless stage */
  uint32_t AnsCS = 1u << 20;      // largest chunk (1 state per lane, 16 sub-chunks)
  uint32_t AnsCSMin = 1u << 18;   // smallest chunk (small payloads: more chunks for the decoder's parallelism)
#if IDX2_GPU_NVCOMP
  nvcompBatchedANSCompressOpts_t AnsCo = nvcompBatchedANSCompressDefaultOpts;
#endif
  uint8_t* DRaw = nullptr;   // raw payload (compression input / decompression output)
  void** DAnsPtrs = nullptr; // [3 * NCmax]: in, out, (spare)
  size_t* DAnsSz = nullptr;  // [3 * NCmax]: in sizes, out sizes, capacities
  uint64_t* DAnsOff = nullptr;
  void* DAnsStatus = nullptr; // nvcompStatus_t[NCmax]
  void* DAnsTemp = nullptr;
  size_t AnsTempBytes = 0, AnsSlotBytes = 0;
  int64_t AnsNCMax = 0;
  bool AnsOk = false;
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
    FreeV6();
    if (HPin)
      cudaFreeHost(HPin);
    if (HPinUp)
      cudaFreeHost(HPinUp);
    cudaFree(DTabStage);
    cudaFree(DTabBytes);
    cudaFree(DTail);
    cudaFree(DScal);
    cudaFree(DList);
    cudaFree(DListCnt);
    cudaFree(DSegSum);
    cudaFree(DBandCnt);
    for (int L = 0; L < MaxLevels; ++L)
      cudaFree(DDenseL[L]);
    cudaFree(DUMax);
    cudaFree(DWMax);
    cudaFree(DNonEmpty);
    if (EvModel)
      cudaEventDestroy(EvModel);
    if (EvScal)
      cudaEventDestroy(EvScal);
    if (EvMove)
      cudaEventDestroy(EvMove);
    if (SMove)
      cudaStreamDestroy(SMove);
    if (EvTab)
    {
      cudaEventDestroy(EvTab);
      cudaEventDestroy(EvTab0);
    }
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
  uint64_t* DScal = nullptr; // KScalars output
  uint64_t* DSegSum = nullptr; // KSegCount: per-segment sums [3 NSeg], then KTailTop's segment bases [3 NSeg]
  int SegSumCap = 0;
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
  /* the high-precision transform in double-float on GPUs with slow FP64 (IDX2GPU_DF64=0/1 forces it) */
  int Df64 = -1;
  bool UseDf64(const char* Force = nullptr)
  {
    if (Force)
      return atoi(Force) != 0;
    if (Df64 < 0)
    {
      const char* E = getenv("IDX2GPU_DF64");
      int Dev = 0, R = 1;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&R, cudaDevAttrSingleToDoublePrecisionPerfRatio, Dev);
      Df64 = E ? (atoi(E) ? 1 : 0) : (R > 4 ? 1 : 0);
#if defined(IDX2_GPU_NOFMAD)
      if (!E)
        Df64 = 0; // bit-exact with the CPU: native double
#endif
    }
    return Df64 == 1;
  }
  /* pinned staging for the encoder's small uploads (warp offsets, model, header): pageable host-to-device copies
  block the host ~5-10 us each */
  uint8_t* HPinUp = nullptr;
  size_t PinUpCap = 0;
  uint8_t* PinUpModel = nullptr; // the model bytes (in HPinUp)
  bool DevTail = false;           // v5 in place: KTailModel ends the Compress (sizes read once at the end)
  uint8_t* DTabStage = nullptr;   // the serialized tables (host -> device, or KTables)
  int* DTabBytes = nullptr;       // KTables: their size
  cudaEvent_t EvTab = nullptr, EvTab0 = nullptr; // KTables on SEnc: done; its inputs ready
  bool DevTab = false;            // this Compress: the tables by KTables (no model read back)
  size_t TabStageCap = 0;
  int TabBytesH = 0;
  uint64_t* DTail = nullptr;      // KTailModel: total, model bytes, symbol offset, symbol bytes, overflow
  uint8_t* PinUp(size_t Bytes)
  {
    if (Bytes > PinUpCap)
    {
      if (HPinUp)
        cudaFreeHost(HPinUp);
      PinUpCap = std::max<size_t>(Bytes, 1 << 20);
      if (cudaMallocHost(&HPinUp, PinUpCap) != cudaSuccess)
      {
        HPinUp = nullptr;
        PinUpCap = 0;
      }
    }
    return HPinUp;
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
    cudaFree(DRaw); cudaFree(DAnsPtrs); cudaFree(DAnsSz); cudaFree(DAnsOff); cudaFree(DAnsTemp); cudaFree(DAnsStatus);
    DRaw = nullptr; DAnsPtrs = nullptr; DAnsSz = nullptr; DAnsOff = nullptr; DAnsTemp = nullptr; DAnsStatus = nullptr; AnsOk = false;
    DExps = nullptr; DSizes = nullptr; DUnitBase = nullptr; DScratch = nullptr; DCursor = nullptr; DError = nullptr;
    DTot = nullptr; DUnitOff = nullptr; DSegLen = nullptr; DSegOff = nullptr; DTopTree = nullptr; DTopBits = nullptr; DMinMax = nullptr;
    DCubTmp = nullptr; DOut = nullptr; OutCap = 0; CubTmpBytes = 0;
    FreeV5();
    if (S2)
    {
      cudaStreamDestroy(S2); cudaEventDestroy(Ev0); cudaEventDestroy(Ev1);
      S2 = nullptr; Ev0 = nullptr; Ev1 = nullptr;
    }
  }

  template <typename T> bool Upload(T** D, const std::vector<T>& H)
  {
    CK(cudaMalloc(D, std::max<size_t>(1, H.size()) * sizeof(T)));
    if (!H.empty())
      CK(cudaMemcpy(*D, H.data(), H.size() * sizeof(T), cudaMemcpyHostToDevice));
    return true;
  }

  int PlanSepBrick = 0; // the brick size along separable axes (v6 streams record it)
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
    if (!SetupV5())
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
            static const bool NoSteady = getenv("IDX2GPU_ZSTEADY") && atoi(getenv("IDX2GPU_ZSTEADY")) == 0;
            if (NoSteady)
              Best[0] = 0, Best[1] = -1;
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
    Fused = !(getenv("IDX2GPU_FUSED") && atoi(getenv("IDX2GPU_FUSED")) == 0);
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
#if IDX2_GPU_NVCOMP
    {
      if (const char* E = getenv("IDX2GPU_ANS_CS"))
        AnsCS = uint32_t(atol(E));
      AnsCo = nvcompBatchedANSCompressDefaultOpts;
      AnsCo.states_per_lane = 1;
      AnsCo.max_sub_chunk_count = 16;
      if (const char* E = getenv("IDX2GPU_ANS_STATES"))
        AnsCo.states_per_lane = uint8_t(atoi(E));
      if (const char* E = getenv("IDX2GPU_ANS_SUB"))
        AnsCo.max_sub_chunk_count = uint8_t(atoi(E));
      const uint64_t RawCap = ScratchBits / 8 + 64;
      AnsNCMax = int64_t((RawCap + AnsCSMin - 1) / AnsCSMin);
      CK(cudaMalloc(&DRaw, RawCap + 64));
      CK(cudaMalloc(&DAnsPtrs, size_t(AnsNCMax) * 3 * sizeof(void*)));
      CK(cudaMalloc(&DAnsSz, size_t(AnsNCMax) * 3 * sizeof(size_t)));
      CK(cudaMalloc(&DAnsOff, size_t(AnsNCMax) * 8));
      CK(cudaMalloc(&DAnsStatus, size_t(AnsNCMax) * sizeof(nvcompStatus_t)));
      nvcompBatchedANSCompressOpts_t Co = AnsCo;
      nvcompBatchedANSDecompressOpts_t Do = nvcompBatchedANSDecompressDefaultOpts;
      size_t Tc = 0, Td = 0, Mo = 0;
      bool Ok = nvcompBatchedANSCompressGetTempSize(AnsNCMax, AnsCS, Co, &Tc, RawCap, 0) == nvcompSuccess &&
                nvcompBatchedANSDecompressGetTempSize(AnsNCMax, AnsCS, Do, &Td, RawCap, 0) == nvcompSuccess &&
                nvcompBatchedANSCompressGetMaxOutputChunkSize(AnsCS, Co, &Mo) == nvcompSuccess;
      AnsSlotBytes = (Mo + 255) / 256 * 256;
      AnsTempBytes = std::max<size_t>(std::max(Tc, Td), 256);
      CK(cudaMalloc(&DAnsTemp, AnsTempBytes));
      AnsOk = Ok;
    }
#endif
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
    static const int NLy = getenv("IDX2GPU_NLY") ? atoi(getenv("IDX2GPU_NLY")) : 8;
    static const int NLx = getenv("IDX2GPU_NLX") ? atoi(getenv("IDX2GPU_NLX")) : 2048;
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
    static const int BalFr = getenv("IDX2GPU_BALFR") ? atoi(getenv("IDX2GPU_BALFR")) : 6;
    static const int BalSy = getenv("IDX2GPU_BALSY") ? atoi(getenv("IDX2GPU_BALSY")) : 1;
    T.BalFr = BalFr;
    T.BalSy = BalSy;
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
    static const int AxMask = getenv("IDX2GPU_LIFTAXES") ? atoi(getenv("IDX2GPU_LIFTAXES")) : 7; // debug (timing only)
    lift3_args A{ LD[0], LD[1], LD[2], Axes & AxMask, Isx, Isy, Isz, 0, 0, 0, nullptr, nullptr, Off };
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
      static const bool Wrp = !(getenv("IDX2GPU_L2DW") && atoi(getenv("IDX2GPU_L2DW")) == 0);
      if constexpr (std::is_same<Ti, float>::value && std::is_same<Real, float>::value)
      {
        constexpr int TYW = 32;
        const int B0 = FBandRows ? FBandY0 : 0, B1 = FBandRows ? std::min(LD[1], FBandY0 + FBandRows) : LD[1];
        const int Ya = FBandRows ? std::max(0, std::min(B0 - 4, LD[1] - 12)) : 0, Yb = std::min(LD[1], B1 + 4);
        const bool Ok = Wrp && (A.Axes & 3) == 3 && A.Isx == 1 && A.Isy % 4 == 0 && A.Isz % 4 == 0 && LD[0] % 4 == 0 &&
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
    static const bool V4E = !(getenv("IDX2GPU_L3V4") && atoi(getenv("IDX2GPU_L3V4")) == 0);
    constexpr bool V4T = std::is_same<Ti, float>::value && std::is_same<Real, float>::value;
    // the window rows as float4: x contiguous, every row start (Gx0: X0 - 4, 0 or Nx - 12) 16-byte aligned
    const bool V4 = V4T && V4E && Isx == 1 && LD[0] % 4 == 0 && Isy % 4 == 0 && Isz % 4 == 0 && (uintptr_t(In) & 15) == 0;
    const size_t Sm = Lift3SmemF<Real, TX, TY, NB>();
    dim3 Gd((LD[0] + TX - 1) / TX, (LD[1] + TY - 1) / TY);
    static const int SkipE = getenv("IDX2GPU_L3SKIP") ? atoi(getenv("IDX2GPU_L3SKIP")) : 0; // debug (timing only)
    A.Skip = SkipE;
    { /* z chunks (a block per tile and chunk): whole-line blocks ran 1.8 waves on Nyx (SMs idle ~26% of the time) */
      // 96 slices (Nyx: 2.15 -> 1.68 ms; 64: 1.72, 128: 1.76; Miranda 1.18 -> 0.78 ms), else 64, 32; chunks of whole
      // brick rows (the per-unit maxima are flushed per brick row)
      static const int ZCe = getenv("IDX2GPU_ZCHUNK") ? atoi(getenv("IDX2GPU_ZCHUNK")) : -1;
      for (int ZC : { 96, 64, 32 })
      {
        if (ZCe >= 0)
          ZC = ZCe;
        if (ZC > 0 && ZC % std::max(1, Plan.Desc.BrickD[2]) == 0 && (A.Axes & 4) && LD[2] >= 2 * ZC &&
            A.ZKa + 8 <= ZC && A.ZKb >= LD[2] - ZC)
        {
          A.ZChunk = ZC;
          Gd.z = unsigned((LD[2] + ZC - 1) / ZC);
          break;
        }
        if (ZCe >= 0)
          break;
      }
    }
    if (FSlabNz > 0)
    { // output slices [FSlabZ0, FSlabZ0 + FSlabNz): one z chunk (SlabOk checked the chunk rules)
      A.ZChunk = FSlabNz;
      A.ZCk0 = FSlabZ0 / FSlabNz;
      Gd.z = 1;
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
  int FSlabZ0 = 0, FSlabNz = 0;   // KLift3F forward of a slab of output slices (EncodeFused: 3D levels coded per slab)
  cudaEvent_t EvSlab[2] = {};
  /* slices per slab for coding a 3D level slab by slab (0: no slabs): the KEncode5 of slab s (stream SEnc) reads its
  coefficients from L2 while KLift3F lifts slab s + 1 */
  template <typename Real> int SlabSize(int L)
  {
    static const int SlabE = getenv("IDX2GPU_SLAB") ? atoi(getenv("IDX2GPU_SLAB")) : 0;
    const plan_desc& D = Plan.Desc;
    const int* LD = D.Levels[L].D;
    if (SlabE <= 0 || !(D.Axes & 4) || !(D.Axes & 3) || LD[2] < 2 * SlabE || !SEnc)
      return 0;
    const level_args La = LevelArgs(L);
    const double Rd = Plan.Desc.Rounding64 / 64.0;
    const double Thr = 0.999 * (1.0 - Rd) * std::ldexp(1.0, Hdr.Cut);
    if (!std::is_same<Real, float>::value || !V5 || !LvUMax[L] || !LvEncDense[L] || !(Thr > 1e-30 && Thr < 1e30) ||
        La.BD.z <= 0 || SlabE % La.BD.z != 0)
      return 0;
    auto It = ZSteady.find({ LD[2], 1 });
    if (It == ZSteady.end() || !(It->second[0] + 8 <= SlabE && It->second[1] >= LD[2] - SlabE))
      return 0;
    if (!EvSlab[0])
      for (cudaEvent_t& E : EvSlab)
        cudaEventCreateWithFlags(&E, cudaEventDisableTiming);
    return SlabE;
  }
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
    static const bool On = !(getenv("IDX2GPU_EDENSE") && atoi(getenv("IDX2GPU_EDENSE")) == 0);
    static const bool On3 = !(getenv("IDX2GPU_EDENSE3") && atoi(getenv("IDX2GPU_EDENSE3")) == 0); // 3D levels (KLift3F)
    const plan_desc& D = Plan.Desc;
    int First = 0;
    if (!On || !V5 || ((D.Axes & 4) && (!On3 || D.Levels[L].D[2] < 2)) || !DenseLevel(L, &DenseDn, &First, true))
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
    static const bool Persist = !(getenv("IDX2GPU_BANDL2") && atoi(getenv("IDX2GPU_BANDL2")) == 0);
    static const bool TwoEnv = !(getenv("IDX2GPU_BAND2") && atoi(getenv("IDX2GPU_BAND2")) == 0);
    const bool Two = TwoEnv && BandInit(); // (per codec: a second codec's band stream and events are its own)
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
    static const double BandMB = getenv("IDX2GPU_EBANDMB") ? atof(getenv("IDX2GPU_EBANDMB")) : 40.0;
    const plan_desc& D = Plan.Desc;
    if (!(D.SepAxes == 4 && !(D.Axes & 4) && D.NLevels > 1 && BandMB > 0))
      return 0;
    const int* LD = D.Levels[0].D;
    static int L2 = 0;
    if (!L2)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&L2, cudaDevAttrL2CacheSize, Dev);
    }
    static const double MinL2 = getenv("IDX2GPU_EBANDL2X") ? atof(getenv("IDX2GPU_EBANDL2X")) : 3.0;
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
    static const bool Exact = getenv("IDX2GPU_EXACT_INV") && atoi(getenv("IDX2GPU_EXACT_INV"));
    const bool UseDn = CurDense;
    CurDense = false;
    if (UseDn)
      Coef = (const Real*)DDense;
    if (!Exact && (!(Axes & 4) || LD[2] < 2))
    { // XY levels: large tiles, no Z ring
      constexpr int TX2 = 32, TY2 = 32, NB2 = sizeof(Real) == 4 ? 4 : 2;
      static const int AxMask3 = getenv("IDX2GPU_LIFTAXES") ? atoi(getenv("IDX2GPU_LIFTAXES")) : 7;
      lift3_args A{ LD[0], LD[1], LD[2], Axes & AxMask3, 0, 0, 0, LL[0], LL[1], LL[2], nullptr, nullptr, Off };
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
    if (!Exact)
    { // same structure as the forward kernel (XY then Z)
      constexpr int TX = 32, TY = 16, NB = sizeof(Real) == 4 ? 4 : 2;
      static const int AxMask2 = getenv("IDX2GPU_LIFTAXES") ? atoi(getenv("IDX2GPU_LIFTAXES")) : 7;
      lift3_args A{ LD[0], LD[1], LD[2], Axes & AxMask2, 0, 0, 0, LL[0], LL[1], LL[2], nullptr, nullptr, Off };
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
    constexpr int TX = 32, TY = sizeof(Real) == 4 ? 16 : 8, NB = sizeof(Real) == 4 ? 4 : 1;
    static const int AxMask = getenv("IDX2GPU_LIFTAXES") ? atoi(getenv("IDX2GPU_LIFTAXES")) : 7; // debug (timing only)
    lift3_args A{ LD[0], LD[1], LD[2], Axes & AxMask, 0, 0, 0, LL[0], LL[1], LL[2], nullptr, nullptr, Off };
    A.OffF = float(Off);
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
    const size_t Sm = Lift3SmemI<Real, TX, TY, NB>();
    CK(cudaFuncSetAttribute(KLift3I<To, Real, TX, TY, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
    dim3 Gd((LD[0] + TX - 1) / TX, (LD[1] + TY - 1) / TY);
    KLift3I<To, Real, TX, TY, NB><<<Gd, (TX + 8) * (TY + 8), Sm, S>>>(Coef, Low, Out, A);
    CK(cudaGetLastError());
    return true;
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
    static const int ThrE = getenv("IDX2GPU_SMALL") ? atoi(getenv("IDX2GPU_SMALL")) : 100;
    static const int ThrD = getenv("IDX2GPU_SMALLD") ? atoi(getenv("IDX2GPU_SMALLD")) : 256;
    const int Thr = Enc ? ThrE : ThrD;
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
    static const bool OvlEnv = !(getenv("IDX2GPU_ENCOVL") && atoi(getenv("IDX2GPU_ENCOVL")) == 0);
    const bool Ovl = OvlEnv && V5 && OvlInit();
    bool PrevCompact = false; // Src holds the finer level's compact low pass
    for (int L = 0; L < D.NLevels; ++L)
    {
      const level_desc& Lv = D.Levels[L];
      Real* A = (Real*)Levels[L];
      LvUMax[L] = false;
      LvEncDense[L] = false;
      static const bool SmallXY = !(getenv("IDX2GPU_SMALLXY") && atoi(getenv("IDX2GPU_SMALLXY")) == 0);
      if (SmallXY && L > 0 && L + 1 < D.NLevels && SmallLevel(L, true) && Lv.Passes == 1)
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
          static const bool BandE = !(getenv("IDX2GPU_BANDENC") && atoi(getenv("IDX2GPU_BANDENC")) == 0);
          BandEnc = BandE && Ovl;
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
        const int Slab = (L == 0 && BandR) || !Ovl ? 0 : SlabSize<Real>(L);
        bool Ok = true;
        if (Slab)
        { // slab by slab: KLift3F (S), then the slab's units on SEnc (their coefficients and maxima are complete)
          CK(cudaEventRecord(EvLev[L], S)); // (SEnc after the level's resets on S)
          CK(cudaStreamWaitEvent(SEnc, EvLev[L], 0));
          const int NSl = (Lv.D[2] + Slab - 1) / Slab;
          for (int Sl = 0; Sl < NSl && Ok; ++Sl)
          {
            FSlabZ0 = Sl * Slab;
            FSlabNz = Slab;
            Ok = Lift();
            FSlabNz = 0;
            if (!Ok)
              break;
            CK(cudaEventRecord(EvSlab[Sl & 1], S));
            CK(cudaStreamWaitEvent(SEnc, EvSlab[Sl & 1], 0));
            Ok = EncodeBandUnits<Real>(L, Sl * Slab, Slab, Sl, NSl, SEnc, true);
          }
          LvEncDone[L] = Ok;
        }
        else if (!(L == 0 && BandR))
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

  template <typename Real> bool DecodeFused(void* DOutV, cudaStream_t S, const dec_in& In)
  {
    const plan_desc& D = Plan.Desc;
    const double C0 = Hdr.Center;
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    const Real* Low = nullptr;
    const int* LL = nullptr;
    static const bool OvlEnv = !(getenv("IDX2GPU_DECOVL") && atoi(getenv("IDX2GPU_DECOVL")) == 0);
    const bool Ovl = OvlEnv && Hdr.Version >= 5 && !ReconSplit && !V12Dec && OvlInit();
    if (Ovl)
    { // the per-level reconstructions (coarse to fine) on the second stream, overlapping the lifting
      CK(cudaEventRecord(EvJoin, S));
      CK(cudaStreamWaitEvent(SEnc, EvJoin, 0));
      for (int L = D.NLevels - 1; L >= 0; --L)
      {
        if (!DecodeLevel<Real>(L, (Real*)Levels[L], In, SEnc))
          return false;
        CK(cudaEventRecord(EvLev[L], SEnc));
      }
    }
    for (int L = D.NLevels - 1; L >= 0; --L)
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
      static const bool SmallXY = !(getenv("IDX2GPU_SMALLXY") && atoi(getenv("IDX2GPU_SMALLXY")) == 0);
      if (SmallXY && L > 0 && SmallLevel(L) && Lv.Passes == 1 && !CurDense)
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
      static const double BandMB = getenv("IDX2GPU_BANDMB") ? atof(getenv("IDX2GPU_BANDMB")) : 40.0;
      if (D.SepAxes == 4 && !(D.Axes & 4) && BandMB > 0)
      { // separable z on an XY level: per band of rows, the XY inverse into an L2-sized buffer (reused, so it is not
        // written back), then the z inverse from it to the output
        Real* T0 = (Real*)Tmp0;
        const int* LD = Lv.D;
        const double RowBytes = double(LD[0]) * LD[2] * sizeof(Real);
        int Rows = std::max(32, int(BandMB * 1048576.0 / RowBytes) / 32 * 32);
        Rows = std::min(Rows, (LD[1] + 31) / 32 * 32);
        const bool Dense0 = CurDense; // (Lift3I consumes the flag: set it for every band)
        static const bool Persist = !(getenv("IDX2GPU_BANDL2") && atoi(getenv("IDX2GPU_BANDL2")) == 0);
        if (Persist)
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
        if (Persist)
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
    return std::is_same<Real, float>::value && V5 && SEnc && LvUMax[L] && LvEncDense[L] && Thr > 1e-30 && Thr < 1e30 &&
           La.BD.y > 0 && Rows % La.BD.y == 0; // (df64: slower, 3.8% at SCALE 1e-6)
  }
  template <typename Real> bool EncodeBandUnits(int L, int Y0, int Nr, int Band, int NBands, cudaStream_t SE, bool Zb = false)
  { // the units of output rows [Y0, Y0 + Nr) (Zb: slices)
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
    if (Band == 0)
    {
      CK(cudaFuncSetAttribute(KEncode5<Real, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      CK(cudaFuncSetAttribute(KEncode5<Real, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      CK(cudaFuncSetAttribute(KEncode5<Real, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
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
    const int Bd = Zb ? La.BD.z : La.BD.y, NBd = Zb ? La.NB.z : La.NB.y;
    const int B0 = Y0 / Bd, B1 = std::min(NBd, (Y0 + Nr + Bd - 1) / Bd);
    if (B1 <= B0)
      return true;
    const int By0 = Zb ? 0 : B0, NByB = Zb ? La.NB.y : B1 - B0, Bz0 = Zb ? B0 : 0, NBzB = Zb ? B1 - B0 : La.NB.z;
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
    static const int E5Stop = getenv("IDX2GPU_E5STOP") ? atoi(getenv("IDX2GPU_E5STOP")) : 0; // debug (timing only)
    Eo.Stop = E5Stop;
    (Eo.V6 == 2 ? KEncode5<Real, 2> : Eo.V6 ? KEncode5<Real, 1> : KEncode5<Real, 0>)<<<unsigned(NBlk), BS, SmE, SE>>>(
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
    if (V5)
    {
      const int SigBytes = (Plan.Desc.MaxNodes + 16 + 15) / 16 * 16;
      size_t SmE = size_t(SigBytes) + sizeof(Real) * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32);
      if (std::is_same<Real, df64>::value && Hdr.Cut > -120 && Hdr.Cut < 120) // KEncode5's QG layout
        SmE = size_t(SigBytes) + 4 * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32) +
              4 * (size_t(Plan.Desc.MaxLeaves) / 32 + 1);
      CK(cudaFuncSetAttribute(KEncode5<Real, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      CK(cudaFuncSetAttribute(KEncode5<Real, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
      CK(cudaFuncSetAttribute(KEncode5<Real, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmE)));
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
      static const int E5Stop = getenv("IDX2GPU_E5STOP") ? atoi(getenv("IDX2GPU_E5STOP")) : 0; // debug (timing only)
      Eo.Stop = E5Stop;
      (Eo.V6 == 2 ? KEncode5<Real, 2> : Eo.V6 ? KEncode5<Real, 1> : KEncode5<Real, 0>)<<<unsigned(NBk * La.NSub), BS, SmE, S>>>(
        (const Real*)Levels[L], Tables(), La, Hdr.Cut, Rd, Eo, DV, DCnt, DCnt + Plan.Desc.NUnits, SigBytes, List, ListCnt,
        LvEncDense[L] ? (const Real*)DDenseL[L] : nullptr, EncDenseFirst[L]);
      CK(cudaGetLastError());
      return true;
    }
    CK(cudaFuncSetAttribute(KEncode<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    KEncode<Real><<<unsigned(NBk * La.NSub), BS, Smem, S>>>((const Real*)Levels[L], Tables(), La, Hdr.Cut,
                                                            Plan.Desc.Rounding64 / 64.0, EncOut);
    CK(cudaGetLastError());
    return true;
  }

  template <typename Real> bool DecodeLevel(int L, Real* A, const dec_in& In, cudaStream_t S)
  {
    level_args La = LevelArgs(L);
    int BS;
    size_t Smem;
    CoderLaunch(L, &BS, &Smem);
    int NBk = La.NB.x * La.NB.y * La.NB.z;
    if (Hdr.Version >= 5)
      return ReconLevel<Real>(L, A, In, S, ReconSplit ? 2 : 0);
    CK(cudaFuncSetAttribute(KDecode<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    KDecode<Real><<<unsigned(NBk * La.NSub), BS + 32, Smem, S>>>(A, Tables(), La, Hdr.Cut, Hdr.Rounding64 / 64.0, In);
    CK(cudaGetLastError());
    return true;
  }

  /* encoder: per-unit max |coefficient| from the forward lifting (levels made of parity subbands): KEncode5 codes only
  the units that may be non-empty */
  uint32_t* DUMax = nullptr;
  float* DWMax = nullptr; // per chunk: the largest weight of its positions (x 1.001)
  bool UMaxArm = false;
  uint32_t* DNonEmpty = nullptr;        // per level, counted by KEncode5
  double LastFrac[MaxLevels] = {};      // non-empty fraction of each level in the previous Compress (-1: none)
  bool HaveFrac = false;
  dense_desc UMaxDn = {};
  bool LvUMax[MaxLevels] = {};
  int UMaxFirst[MaxLevels] = {};
  bool UMaxLevel(int L, cudaStream_t S)
  {
    static const bool On = !(getenv("IDX2GPU_UMAX") && atoi(getenv("IDX2GPU_UMAX")) == 0);
    const plan_desc& D = Plan.Desc;
    int First = 0;
    if (!On || !V5 || !DenseLevel(L, &UMaxDn, &First, true))
      return false;
    static const double Gate = getenv("IDX2GPU_UMAXGATE") ? atof(getenv("IDX2GPU_UMAXGATE")) : 0.9;
    if ((D.Axes & 4) && D.Levels[L].D[2] >= 2 && HaveFrac && LastFrac[L] > Gate)
      return false; // 3D lifting (KLift3F): the maxima cost ~2% of it; the last Compress found almost no empty units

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

  /* v5 decoder: unit-major detail coefficients for the inverse lifting (levels made of parity subbands) */
  void* DDense = nullptr;
  size_t DenseBytes = 0;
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
    static const bool Off = (getenv("IDX2GPU_DENSE") && atoi(getenv("IDX2GPU_DENSE")) == 0) ||
                            (getenv("IDX2GPU_EXACT_INV") && atoi(getenv("IDX2GPU_EXACT_INV")));
    const plan_desc& D = Plan.Desc;
    if ((Off && !Enc) || L + 1 >= D.NLevels || SmallLevel(L, Enc))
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

  /* v5 decoder: the empty units of every level are written (zeros) on a second stream while the symbols decode */
  cudaStream_t S2 = nullptr;
  cudaEvent_t Ev0 = nullptr, Ev1 = nullptr;
  bool ReconSplit = false;
  template <typename Real> bool ReconLevel(int L, Real* A, const dec_in& In, cudaStream_t S, int Mode)
  {
    level_args La = LevelArgs(L);
    int BS;
    size_t Smem;
    CoderLaunch(L, &BS, &Smem);
    const int NBk = La.NB.x * La.NB.y * La.NB.z;
    const size_t SmR = Mode == 1 ? 0 : sizeof(Real) * (size_t(Plan.Desc.MaxLeaves) + Plan.Desc.MaxLeaves / 32 + 32);
    CK(cudaFuncSetAttribute(KRecon<Real, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(std::max<size_t>(SmR, 1))));
    CK(cudaFuncSetAttribute(KRecon<Real, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(std::max<size_t>(SmR, 1))));
    auto* KRec = In.V6 ? KRecon<Real, true> : KRecon<Real, false>;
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
    static const bool ListOn = !(getenv("IDX2GPU_RECONLIST") && atoi(getenv("IDX2GPU_RECONLIST")) == 0);
    if (Dense && ListOn)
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
                                                             DV, Mode, Dense, First, DList, DListCnt + L);
    }
    else
      KRec<<<unsigned(NBk * La.NSub), BS, SmR, S>>>(A, Tables(), La, Hdr.Cut, Hdr.Rounding64 / 64.0, In, DV, Mode,
                                                    Dense, First, nullptr, nullptr);
    CK(cudaGetLastError());
    return true;
  }

  enc_out EncOut;

  /* ---------------- version 5 (exponent-first, chains of units) ---------------- */
  bool V5 = true;
  int64_t TotNodes = 0;
  int8_t* DV = nullptr;
  uint16_t* DInvLeaf = nullptr;
  level_args* DLaArr = nullptr;
  uint8_t* DSymB = nullptr;
  uint16_t* DCtxB = nullptr;
  uint16_t* DWordsB = nullptr;
  uint32_t* DCnt = nullptr;
  uint64_t* DBase = nullptr;
  uint64_t* DBaseW = nullptr;
  unsigned long long* DWarpStat = nullptr; // debug (IDX2GPU_WARPSTAT=file)
  unsigned long long* DStudy = nullptr;    // debug (IDX2GPU_STUDY=file)
  std::vector<unsigned long long> HWarpStat;  // encoder side: steps, symbols, units per warp // encoder: prefix of the per-unit step estimates (warp partition) [NU + 1]
  uint64_t* DTotSym = nullptr;
  unsigned* DHist = nullptr;
  uint16_t* DCum = nullptr;
  uint8_t* DLut = nullptr;
  int* DChainU = nullptr;
  uint32_t* DNWords = nullptr;
  uint32_t* DStates = nullptr;
  uint64_t* DSegOffB = nullptr;
  size_t ChainCap = 0;
  std::vector<uint8_t> Model; // encoder: the model region
  uint64_t SymBytes = 0;      // encoder: bytes of the symbol region
  int NChains = 0;
  std::vector<uint16_t> HCum;
  std::vector<uint8_t> HPres; // encoder: context present
  uint8_t* DPres = nullptr;
  cudaEvent_t EvModel = nullptr;
  uint2* DSTab = nullptr; // encoder: (division magic, cum | freq << 12 | shift << 25) by histogram key
  uint4* DETab = nullptr; // encoder (KRansEncR): (magic, emit threshold, cum, 4096 - freq | shifts)
  std::vector<uint8_t> HLut;

  void BuildLut()
  { // slot bucket -> first candidate symbol, per context
    HLut.assign(NLut, 0);
    for (int Cx = 0; Cx < NDCtx + NMCtx; ++Cx)
    {
      const bool Dc = Cx < NDCtx;
      const uint16_t* C = &HCum[Dc ? size_t(Cx) * DStride : CumMBase + size_t(Cx - NDCtx) * MStride];
      const int Bits = Dc ? DLutBits : MLutBits, NS = Dc ? 32 : 256;
      uint8_t* L = &HLut[Dc ? size_t(Cx) << DLutBits : LutMBase + (size_t(Cx - NDCtx) << MLutBits)];
      int Sy = 0;
      for (int B = 0; B < (1 << Bits); ++B)
      {
        const uint32_t Slot = uint32_t(B) << (RansQ - Bits);
        while (Sy < NS - 1 && C[Sy + 1] <= Slot)
          ++Sy;
        L[B] = uint8_t(Sy);
      }
    }
  }

  void FreeV5()
  {
    cudaFree(DV); cudaFree(DInvLeaf); DInvLeaf = nullptr; cudaFree(DLaArr); DLaArr = nullptr; cudaFree(DSymB); cudaFree(DCtxB); cudaFree(DWordsB); cudaFree(DCnt); cudaFree(DBase); cudaFree(DBaseW); DBaseW = nullptr; cudaFree(DTotSym);
    cudaFree(DHist); cudaFree(DCum); cudaFree(DPres); DPres = nullptr; cudaFree(DSTab); DSTab = nullptr; cudaFree(DETab); DETab = nullptr; cudaFree(DLut); cudaFree(DChainU); cudaFree(DNWords); cudaFree(DStates); cudaFree(DSegOffB);
    DV = nullptr; DSymB = nullptr; DCtxB = nullptr; DWordsB = nullptr; DCnt = nullptr; DBase = nullptr; DTotSym = nullptr;
    DHist = nullptr; DCum = nullptr; DLut = nullptr; DChainU = nullptr; DNWords = nullptr; DStates = nullptr; DSegOffB = nullptr;
    ChainCap = 0;
    FreeBfs();
  }

  bool SetupV5()
  {
    const plan_desc& D = Plan.Desc;
    int64_t NB = 0;
    std::vector<uint16_t> Inv;
    for (tree_desc& T : Plan.Trees)
    {
      V5Layout(&T);
      T.InvBase = int64_t(Inv.size());
      Inv.resize(Inv.size() + T.NLeaves, 0);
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
      NB += int64_t(Cd.NUnits) * V5Stride(T);
    }
    TotNodes = NB;
    {
      std::vector<level_args> Las(std::max(1, D.NLevels));
      for (int L = 0; L < D.NLevels; ++L)
        Las[L] = LevelArgs(L);
      if (!Upload(&DLaArr, Las))
        return false;
    }
    const size_t NU = size_t(D.NUnits), NS = 2 * size_t(TotNodes) + 64; // symbols <= nodes + internal nodes
    CK(cudaMalloc(&DV, size_t(TotNodes) + 64));
    CK(cudaMalloc(&DCnt, NU * 8));      // [symbols][step estimates] per unit
    CK(cudaMalloc(&DBaseW, NU * 8 + 8)); // prefix of the step estimates, then their total
    CK(cudaMalloc(&DBase, NU * 8));
    CK(cudaMalloc(&DTotSym, 8));
    CK(cudaMalloc(&DHist, HistN * 4));
    CK(cudaMalloc(&DCum, NCum * 2));
    CK(cudaMalloc(&DPres, NDCtx + NMCtx));
    CK(cudaMalloc(&DSTab, HistN * 8));
    CK(cudaMalloc(&DETab, HistN * 16));
    CK(cudaMalloc(&DLut, NLut));
    (void)NS;
    return SetupUnitInfo();
  }

  bool ChainAlloc(size_t N)
  {
    if (N <= ChainCap)
      return true;
    cudaFree(DChainU); cudaFree(DNWords); cudaFree(DStates); cudaFree(DSegOffB); cudaFree(DNSteps);
    ChainCap = std::max<size_t>((N + 31) / 32 * 32, 1024);

    CK(cudaMalloc(&DNSteps, (ChainCap / 32 + 1) * 4));
    CK(cudaMalloc(&DChainU, (ChainCap + 1) * 4));
    CK(cudaMalloc(&DNWords, ChainCap / 32 * 4 + 4));
    CK(cudaMalloc(&DStates, ChainCap * 4));
    CK(cudaMalloc(&DSegOffB, (ChainCap / 32 + 1) * 8));
    return true;
  }

  v5_args V5Args() const
  {
    v5_args A;
    A.Tb = Tables();
    A.La = DLaArr;
    A.NTrees = int(Plan.Trees.size());
    A.UnitChunk = DUnitChunk;
    A.Exps = DExps;
    A.V = DV;
    A.NU = Plan.Desc.NUnits;
    return A;
  }

  /* normalized 12-bit frequencies of N symbols (every symbol seen keeps >= 1) */
  static void NormFreq(const unsigned* C, int N, uint16_t* F)
  {
    uint64_t Tot = 0;
    for (int S = 0; S < N; ++S)
      Tot += C[S];
    for (int S = 0; S < N; ++S)
      F[S] = 0;
    if (!Tot)
      return;
    int Sum = 0, Big = 0;
    for (int S = 0; S < N; ++S)
    {
      if (C[S])
        F[S] = uint16_t(std::max<uint64_t>(1, (uint64_t(C[S]) * (1u << RansQ) + Tot / 2) / Tot));
      Sum += F[S];
      if (C[S] > C[Big])
        Big = S;
    }
    while (Sum > (1 << RansQ))
    { // take from the largest frequencies
      int B = -1;
      for (int S = 0; S < N; ++S)
        if (F[S] > 1 && (B < 0 || F[S] > F[B]))
          B = S;
      const int Take = std::min(Sum - (1 << RansQ), F[B] - 1);
      F[B] = uint16_t(F[B] - Take);
      Sum -= Take;
    }
    F[Big] = uint16_t(F[Big] + ((1 << RansQ) - Sum));
  }

  /* the same LSB-first stream as bit_writer through a 64-bit accumulator (one write per gamma code): the encoder's
  tables (bit_writer took 60-85 us per Compress, on the critical path at high tolerances) */
  struct fast_bits
  {
    std::vector<uint64_t> W;
    uint64_t Acc = 0;
    int NA = 0;
    size_t NW = 0;
    void Init(size_t MaxWords)
    {
      if (W.size() < MaxWords)
        W.resize(MaxWords);
      NW = 0;
      Acc = 0;
      NA = 0;
    }
    void Put(uint64_t V, int N) // N <= 40
    {
      Acc |= V << NA;
      NA += N;
      if (NA >= 64)
      {
        W[NW++] = Acc;
        NA -= 64;
        Acc = V >> (N - NA);
      }
    }
    void Gamma(uint32_t V) // V >= 1: N zeros, a one, the N bits below the top one
    {
      const int N = 31 - __builtin_clz(V);
      Put((uint64_t(V & ((1u << N) - 1u)) << (N + 1)) | (uint64_t(1) << N), 2 * N + 1);
    }
    size_t Bytes() const { return (NW * 64 + size_t(NA) + 7) / 8; }
    const uint8_t* Data()
    {
      if (NA)
        W[NW] = Acc; // (the partial word, not counted in NW)
      return (const uint8_t*)W.data();
    }
  };
  fast_bits FBw;
  struct bit_writer
  { // LSB first
    std::vector<uint64_t> W;
    uint64_t Pos = 0;
    void Put(uint32_t V, int N)
    {
      if (N <= 0)
        return;
      const uint64_t X = uint64_t(V & (N >= 32 ? 0xFFFFFFFFu : ((1u << N) - 1u)));
      const size_t I = size_t(Pos >> 6);
      const int O = int(Pos & 63);
      if (I + 2 > W.size())
        W.resize(std::max<size_t>(1024, W.size() * 2), 0);
      W[I] |= X << O;
      if (O + N > 64)
        W[I + 1] |= X >> (64 - O);
      Pos += uint64_t(N);
    }
    void Gamma(uint32_t V) // V >= 1
    {
      int N = 31 - __builtin_clz(V);
      Put(1u << N, N + 1); // N zeros, then a one
      Put(V & ((1u << N) - 1u), N);
    }
    size_t Bytes() const { return size_t((Pos + 7) / 8); }
    const uint8_t* Data() const { return (const uint8_t*)W.data(); }
  };
  struct bit_reader
  {
    const uint8_t* B;
    size_t Size;
    uint64_t Pos;
    uint64_t Peek64() const
    {
      const size_t By = size_t(Pos >> 3);
      uint64_t V = 0;
      if (By + 8 <= Size)
        memcpy(&V, B + By, 8);
      else
        for (size_t K = By; K < Size; ++K)
          V |= uint64_t(B[K]) << (8 * (K - By));
      return V >> (Pos & 7);
    }
    uint32_t Get(int N)
    {
      if (N <= 0)
        return 0;
      const uint32_t V = uint32_t(Peek64()) & (N >= 32 ? 0xFFFFFFFFu : ((1u << N) - 1u));
      Pos += uint64_t(N);
      return V;
    }
    uint32_t Gamma()
    {
      const uint64_t P = Peek64(); // (at least 57 valid bits)
      const int N = P ? std::min(32, __builtin_ctzll(P)) : 32;
      if (N <= 28)
      {
        Pos += uint64_t(2 * N + 1);
        return (1u << N) | (uint32_t(P >> (N + 1)) & ((1u << N) - 1u));
      }
      Pos += uint64_t(N + 1);
      return (1u << N) | Get(N);
    }
  };

  /* bit_reader's bits (LSB first) through a 64-bit buffer: a gamma code costs a count and two shifts, one refill per
  ~56 bits (ParseModel6's tables: the gamma codes are a serial dependency chain) */
  struct fast_bit_reader
  {
    const uint8_t* B;
    size_t Size, Byte = 0;
    uint64_t Buf = 0; // the next Avail bits; above them, the next bytes' bits or zeros
    int Avail = 0;
    fast_bit_reader(const uint8_t* D, size_t N) : B(D), Size(N) { Refill(); }
    void Refill()
    {
      if (Byte + 8 <= Size)
      {
        uint64_t V;
        memcpy(&V, B + Byte, 8);
        Buf |= V << Avail;
        const int Take = (63 - Avail) >> 3;
        Byte += size_t(Take);
        Avail += 8 * Take;
      }
      else
        while (Avail <= 56)
        {
          Buf |= uint64_t(Byte < Size ? B[Byte] : 0) << Avail; // (zeros past the end, as bit_reader)
          ++Byte;
          Avail += 8;
        }
    }
    uint32_t Get1()
    {
      if (Avail < 1)
        Refill();
      const uint32_t V = uint32_t(Buf & 1u);
      Buf >>= 1;
      --Avail;
      return V;
    }
    uint32_t Gamma()
    { // codes of up to 25 bits (values < 2^13: the model's frequencies, gaps, counts) from the buffer, refilled below
      // 25 bits (every few codes); longer codes bit by bit
      if (Avail < 25)
        Refill();
      const int N = Buf ? __builtin_ctzll(Buf) : 64;
      if (N <= 12)
      { // (2 N + 1 <= 25 <= Avail)
        const uint64_t T = Buf >> (N + 1);
        Buf = T >> N;
        Avail -= 2 * N + 1;
        return (1u << N) | (uint32_t(T) & ((1u << N) - 1u));
      }
      int Z = 0; // long codes (not in valid models): bit by bit, as bit_reader
      while (Z < 32 && !Get1())
        ++Z;
      uint32_t V = 0;
      for (int K = 0; K < Z; ++K)
        V |= Get1() << K;
      return Z < 32 ? (1u << Z) | V : V;
    }
  };

  /* one table: [present][d tables: gamma(f + 1) per symbol | masks: gamma(nonzero), (gamma(gap + 1), gamma(f)) each] */
  static void PutTable(bit_writer& Bw, const uint16_t* F, int N, bool Sparse)
  {
    bool Any = false;
    for (int S = 0; S < N; ++S)
      Any = Any || F[S];
    Bw.Put(Any ? 1 : 0, 1);
    if (!Any)
      return;
    if (!Sparse)
    {
      for (int S = 0; S < N; ++S)
        Bw.Gamma(F[S] + 1u);
      return;
    }
    int Nz = 0;
    for (int S = 0; S < N; ++S)
      Nz += F[S] != 0;
    Bw.Gamma(uint32_t(Nz));
    int Prev = -1;
    for (int S = 0; S < N; ++S)
      if (F[S])
      {
        Bw.Gamma(uint32_t(S - Prev));
        Bw.Gamma(F[S]);
        Prev = S;
      }
  }
  static bool GetTable(bit_reader& Br, uint16_t* F, int N, bool Sparse)
  {
    for (int S = 0; S < N; ++S)
      F[S] = 0;
    if (!Br.Get(1))
      return false;
    if (!Sparse)
    {
      for (int S = 0; S < N; ++S)
        F[S] = uint16_t(Br.Gamma() - 1);
      return true;
    }
    const int Nz = int(Br.Gamma());
    int Prev = -1;
    for (int I = 0; I < Nz; ++I)
    {
      Prev += int(Br.Gamma());
      const uint32_t V = Br.Gamma();
      if (Prev >= 0 && Prev < N)
        F[Prev] = uint16_t(V);
    }
    return true;
  }
  /* cumulative table of context Cx from frequencies (absent: a valid table that is never used) */
  void SetCum(int Cx, const uint16_t* F, bool Present)
  {
    const bool Dc = Cx < NDCtx;
    const int N = Dc ? 32 : 256, St = Dc ? DStride : MStride;
    uint16_t* Cm = &HCum[Dc ? size_t(Cx) * DStride : CumMBase + size_t(Cx - NDCtx) * MStride];
    int Acc = 0;
    for (int S = 0; S < St; ++S)
    {
      Cm[S] = uint16_t(Present ? Acc : (S == 0 ? 0 : 1 << RansQ));
      if (S < N && Present)
        Acc += F[S];
    }
  }

  /* ---- breadth-first symbol coder ---- */
  uinfo* DUI = nullptr;
  int MaxFr = 1;
  uint64_t* DFront = nullptr;
  uint32_t* DStepMask = nullptr;
  uint32_t* DNSteps = nullptr;
  uint32_t* DGS = nullptr;     // encoder: exclusive scan of NFu (depth-major): a unit's first record of a depth
  uint64_t* DRec = nullptr;    // one record per frame
  uint16_t* DKeys6 = nullptr;  // v6: every symbol's compact key (KRecordV6 -> KRansEncK6)
  size_t KeyCap6 = 0;
  uint32_t* DKeyCtr6 = nullptr;
  bool V6Keys = !(getenv("IDX2GPU_V6KEYS") && atoi(getenv("IDX2GPU_V6KEYS")) == 0);
  int RecAhead = getenv("IDX2GPU_RECAHEAD") ? atoi(getenv("IDX2GPU_RECAHEAD")) : 0; // KRecordV6: grab units one ahead
  // KRecordV6: 1 = a lane per (frame, step), runs of equal keys counted once; 3 = the same, a count per key (-6..-8%:
  // runs are 2-3% of the keys); 0 = a lane per frame
  int RecFlat = getenv("IDX2GPU_RECFLAT") ? atoi(getenv("IDX2GPU_RECFLAT")) : 3;
  int* DRecCtr = nullptr;      // KRecordV's unit counter
  uint32_t* DNFu = nullptr;    // frames per depth of each unit, depth-major (KEncode5)
  int NFuDepths = 0;           // the trees' largest height (depths with internal nodes)
  size_t RecCap = 0;
  size_t SymCap = 0;
  int* DErrV5 = nullptr;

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
    CK(cudaMalloc(&DErrV5, 4));
    return true;
  }
  void FreeBfs()
  {
    cudaFree(DUI); cudaFree(DFront); cudaFree(DStepMask); cudaFree(DNSteps); cudaFree(DErrV5);
    DUI = nullptr; DFront = nullptr; DStepMask = nullptr; DNSteps = nullptr; DErrV5 = nullptr; SymCap = 0;
  }
  bool FrontAlloc()
  {
    if (!DFront)
      CK(cudaMalloc(&DFront, 2 * size_t(Plan.Desc.NUnits) * MaxFr * 8 + 64));
    return true;
  }
  bool SymAlloc(size_t N)
  {
    if (N <= SymCap)
      return true;
    cudaFree(DSymB); cudaFree(DCtxB); cudaFree(DWordsB); cudaFree(DStepMask);
    SymCap = std::max<size_t>(N + N / 8, 1 << 20);
    CK(cudaMalloc(&DSymB, SymCap));
    CK(cudaMalloc(&DCtxB, SymCap * 2));
    CK(cudaMalloc(&DWordsB, SymCap * 2));
    CK(cudaMalloc(&DStepMask, SymCap * 4));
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
    B.NW = NChains;
    B.MaxFr = MaxFr;
    B.WarpU = DChainU;
    B.Front = DFront;
    B.SegOff = DSegOffB;
    B.Cum = DCum;
    B.Lut = DLut;
    B.Base = DBase;
    B.Tot = DTotSym;
    B.StepMask = DStepMask;
    B.Sym = DSymB;
    B.Ctx = DCtxB;
    B.NSteps = DNSteps;
    B.Dbg = DWarpStat;
    B.Study = DStudy;
    return B;
  }

  /* encoder: the symbol offsets of the units (counts from KEncode5) and their total (to TotSymH at the next sync) */
  uint64_t TotSymH = 0;
  std::vector<uint64_t> HOff;
  void CountSymbols(cudaStream_t S)
  {
    size_t TmpBytes = CubTmpBytes;
    cub::DeviceScan::ExclusiveScan(DCubTmp, TmpBytes, DCnt, DBase, cuda::std::plus<>{}, uint64_t(0), Plan.Desc.NUnits, S);
    KPassTot<<<1, 1, 0, S>>>(DCnt, DBase, Plan.Desc.NUnits, DTotSym);
    TmpBytes = CubTmpBytes;
    const int NU = Plan.Desc.NUnits;
    cub::DeviceScan::ExclusiveScan(DCubTmp, TmpBytes, DCnt + NU, DBaseW, cuda::std::plus<>{}, uint64_t(0), NU, S);
    KPassTot<<<1, 1, 0, S>>>(DCnt + NU, DBaseW, NU, DBaseW + NU);
  }

  /* encoder: the symbols of every unit (counts from KEncode5 in DCnt), the model, the rANS warps (the region is
  gathered later by GatherSymbols) */
  /* rANS warps for Tot symbols (32 states each, ~40 bytes of directory and flush): enough to fill the GPU (WarpFill)
  while the overhead stays ~0.5% (a warp per WarpSyms symbols, ~22 bytes each), and chains of at most ~WarpBits / 2
  symbols per warp */
  int ChainCount(uint64_t Tot) const
  {
    const int NU = Plan.Desc.NUnits;
    static const double WarpBits = getenv("IDX2GPU_RANS_WARPBITS") ? atof(getenv("IDX2GPU_RANS_WARPBITS")) : 131072.0;
    static const double WarpSyms = getenv("IDX2GPU_RANS_WARPSYMS") ? atof(getenv("IDX2GPU_RANS_WARPSYMS")) : 1800.0;
    static const double WarpFill = getenv("IDX2GPU_RANS_WARPFILL") ? atof(getenv("IDX2GPU_RANS_WARPFILL")) : 2272.0; // 16 warps x 142 SMs: one wave of the decoder
    const double Nw0 = std::max(double(Tot) * 2.0 / WarpBits, std::min(double(Tot) / WarpSyms, WarpFill));
    return NU ? int(std::min<double>(std::max(1.0, std::floor(Nw0 + 0.5)), double(NU))) : 0;
  }

  /* the records and the histogram (KRecordV): independent of the rANS warps, so Compress may enqueue them (and the
  model) before it reads the container scalars */
  bool EnsureRec()
  { // KRecordV's buffers (NFuDepths known: PreSetup)
    if (DGS)
      return true;
    const int NU = Plan.Desc.NUnits;
    size_t Cap = 0;
    for (const chunk_desc& Cd : Plan.Chunks)
      Cap += size_t(Cd.NUnits) * Plan.Trees[Plan.Subbands[Cd.Sub].Tree].NodeBase[Plan.Trees[Plan.Subbands[Cd.Sub].Tree].Height];
    RecCap = Cap + 32;
    CK(cudaMalloc(&DGS, (size_t(std::max(NU, 1)) * NFuDepths + 1) * 4));
    CK(cudaMalloc(&DRec, RecCap * 8));
    CK(cudaMalloc(&DRecCtr, 4));
    return true;
  }
  /* KRecordV6 (Hist null: the records and keys only, a second run when the first's keys did not fit) */
  bool LaunchRecordV6(cudaStream_t S, unsigned* Hist, uint64_t NeedKeys)
  {
    static int NSMv = 0;
    if (!NSMv)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSMv, cudaDevAttrMultiProcessorCount, Dev);
    }
    const size_t TS = Plan.Trees.size() * sizeof(tree_desc);
    if (V6Keys)
    {
      const size_t Want = std::max<size_t>(size_t(NeedKeys), RecCap * 2) + 1024;
      if (Want > KeyCap6 && (NeedKeys || !DKeys6))
      {
        cudaFree(DKeys6);
        KeyCap6 = std::max(Want, KeyCap6 + KeyCap6 / 4);
        CK(cudaMalloc(&DKeys6, KeyCap6 * 2));
      }
    }
    if (!Hist)
      CK(cudaMemsetAsync(DRecCtr, 0, 4, S));
    const size_t Sm6 = size_t(V6HistWords) * 4 + V6Pad16(sizeof(v6_bits)) + TS;
    CK(cudaFuncSetAttribute(KRecordV6, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm6)));
    KRecordV6<<<unsigned(NSMv), 1024, Sm6, S>>>(BfsArgs(), Hist, DGS, DRec, DRecCtr, V6JR, V6Keys ? DKeys6 : nullptr,
                                                  uint64_t(KeyCap6), RecAhead, RecFlat);
    CK(cudaGetLastError());
    return true;
  }
  bool LaunchRecordV(cudaStream_t S, uint64_t NeedKeys = 0)
  {
    const int NU = Plan.Desc.NUnits;
    const size_t TS = Plan.Trees.size() * sizeof(tree_desc);
    static int NSMv = 0;
    if (!NSMv)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSMv, cudaDevAttrMultiProcessorCount, Dev);
    }
    if (!EnsureRec() || !ScanGS(S))
      return false;
    if (!RecZeroed)
      CK(cudaMemsetAsync(DRecCtr, 0, 4, S));
    static const bool V6NoHist = getenv("IDX2GPU_V6NOHIST") != nullptr; // (debug: KRecordV6 timing without the histogram)
    if (V6D)
    { // set D: the 16-byte records and the histogram (no keys)
      if (RecDCap < RecCap)
      {
        cudaFree(DRecD);
        RecDCap = RecCap;
        CK(cudaMalloc(&DRecD, RecDCap * 9 + 64)); // (8-byte records, then a byte per record)
      }
      const size_t SmD = V6Pad16(size_t(VDHistWords) * 4) + V6Pad16(sizeof(v6_bits)) + TS;
      CK(cudaFuncSetAttribute(KRecordD, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SmD)));
      KRecordD<<<unsigned(NSMv), 1024, SmD, S>>>(BfsArgs(), V6NoHist ? nullptr : DHist6, DGS, DRecD,
                                                  (uint8_t*)(DRecD + RecDCap), DRecCtr);
      CK(cudaGetLastError());
      return true;
    }
    if (V6)
      return LaunchRecordV6(S, V6NoHist ? nullptr : DHist6, NeedKeys);
    const size_t Sm = HistN * 4 + TS;
    CK(cudaFuncSetAttribute(KRecordV, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
    static const int NoHist = getenv("IDX2GPU_NOHIST") ? atoi(getenv("IDX2GPU_NOHIST")) : 0; // debug: timing only
    const int Batch = 1; // (32 units per grab: one warp got 32 dense coarse units, 0.6 ms at 1e-2)
    KRecordV<<<unsigned(NSMv), 1024, Sm, S>>>(BfsArgs(), DHist, DGS, DRec, DRecCtr, Batch, NoHist);
    CK(cudaGetLastError());
    return true;
  }
  /* every unit's first record of each depth (unless the fused tail computed them): GS[0] = 0, GS[i + 1] = the
  inclusive sum of NFu (depth-major) */
  bool ScanGS(cudaStream_t S)
  {
    const int NU = Plan.Desc.NUnits;
    if (!GSReady)
    {
      const int Nn = NU * NFuDepths;
      size_t Need = 0;
      cub::DeviceScan::InclusiveSum(nullptr, Need, DNFu, DGS + 1, Nn);
      if (Need > CubTmpBytes)
      {
        cudaFree(DCubTmp);
        CubTmpBytes = Need;
        CK(cudaMalloc(&DCubTmp, CubTmpBytes));
      }
      size_t Tb = CubTmpBytes;
      CK(cudaMemsetAsync(DGS, 0, 4, S));
      cub::DeviceScan::InclusiveSum(DCubTmp, Tb, DNFu, DGS + 1, Nn, S);
    }
    GSReady = false;
    return true;
  }
  cudaEvent_t EvScal = nullptr; // Compress: the container scalars are read
  /* Compress: the stored tails (KMoveUnits2 part 2: DRAM bound, a small grid) on their own stream while KChains and
  KRansEncR (latency bound) run; the carried words (part 1) stay on S before them; S waits for EvMove at the end */
  cudaStream_t SMove = nullptr;
  cudaEvent_t EvMove = nullptr;
  bool MoveJoin = false; // Compress: S waits for EvMove before the end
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
  bool PreRec = false;        // RecordPre ran (EncodeSymbols skips the records, the histogram and the model read)
  uint8_t* PreRecPnC = nullptr; // the model tables (pinned, read by RecordPre)
  bool LaunchTables(cudaStream_t S)
  {
    constexpr size_t Cap = 160 * 1024; // > the largest table (~92 KB: every context present, every symbol coded)
    if (TabStageCap < Cap)
    {
      cudaFree(DTabStage);
      TabStageCap = Cap;
      CK(cudaMalloc(&DTabStage, TabStageCap));
    }
    if (!DTabBytes)
      CK(cudaMalloc(&DTabBytes, 8)); // (bytes, set D: MaxPs)
    cudaStream_t ST = S;
    if (SEnc)
    { // one block: on the coder stream, off the critical path (joined by Compress before KTailModel)
      if (!EvTab)
      {
        CK(cudaEventCreateWithFlags(&EvTab, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&EvTab0, cudaEventDisableTiming));
      }
      CK(cudaEventRecord(EvTab0, S));
      CK(cudaStreamWaitEvent(SEnc, EvTab0, 0));
      ST = SEnc;
    }
    if (V6)
    {
      KTabScan6<<<1, 1024, 0, ST>>>(DLen6, DTabOff6, (uint32_t*)DTabStage, int(TabStageCap / 4), DTabBytes, V6D ? 1 : 0,
                                    DPres6);
      KTabWrite6<<<unsigned((V6SetNCtx(V6D) + 7) / 8), 256, 0, ST>>>(DCum6, DPres6, DTabOff6, (uint32_t*)DTabStage,
                                                                      DTabBytes, V6D ? DPriorD : DPrior6, V6D ? 1 : 0);
    }
    else
      KTables<<<1, 1024, 0, ST>>>(DCum, DPres, (uint32_t*)DTabStage, int(TabStageCap / 4), DTabBytes);
    CK(cudaGetLastError());
    if (SEnc)
      CK(cudaEventRecord(EvTab, SEnc));
    return true;
  }
  bool RecordPre(cudaStream_t S)
  {
    if (V6)
    { // the records, the histogram, the model and its tables, all on the device
      if (!SetupV6())
        return false;
      CK(cudaMemsetAsync(DHist6, 0, size_t(V6D ? dset::NKeys : v6::NHKeys) * 4, S));
      if (!LaunchRecordV(S))
        return false;
      KNormFreq6<<<V6SetNCtx(V6D), 32, 0, S>>>(DHist6, V6D ? DPriorD : DPrior6, DCum6, DPres6, DETab6, DLen6, V6Prior,
                                                V6D ? 1 : 0, V6D ? DETabD : nullptr);
      DevTab = true;
      if (!LaunchTables(S))
        return false;
      PreRec = true;
      return true;
    }
    if (!RecZeroed)
      CK(cudaMemsetAsync(DHist, 0, HistN * 4, S));
    if (!LaunchRecordV(S))
      return false;
    KNormFreq<<<NDCtx + NMCtx, 32, 0, S>>>(DHist, DCum, DPres, DSTab, DETab);
    static const bool DevT = !(getenv("IDX2GPU_DEVTAB") && atoi(getenv("IDX2GPU_DEVTAB")) == 0);
    DevTab = DevT;
    if (DevTab)
    { // the tables serialized on the device: nothing read back, no host wait for the model
      if (!LaunchTables(S))
        return false;
      PreRec = true;
      return true;
    }
    uint8_t* Pn = Pin(4096 + size_t(NCum) * 2 + NDCtx + NMCtx);
    if (!Pn)
      return false;
    PreRecPnC = Pn + 4096; // (the container scalars use the first bytes)
    CK(cudaMemcpyAsync(PreRecPnC, DCum, size_t(NCum) * 2, cudaMemcpyDeviceToHost, S));
    CK(cudaMemcpyAsync(PreRecPnC + size_t(NCum) * 2, DPres, NDCtx + NMCtx, cudaMemcpyDeviceToHost, S));
    if (!EvModel)
      CK(cudaEventCreateWithFlags(&EvModel, cudaEventDisableTiming));
    CK(cudaEventRecord(EvModel, S));
    PreRec = true;
    return true;
  }
  bool EncodeSymbols(cudaStream_t S, uint32_t* Payload)
  {
    const int NU = Plan.Desc.NUnits;
    const uint64_t Tot = TotSymH; // CountSymbols, read back with the container tables
    NChains = ChainCount(Tot);
    const int NW = NChains;
    /* IDX2GPU_RANSV=0: symbols recorded by KRecord (KHist, KRansEncP) instead of regenerated from the node planes */
    static const bool RansV = !(getenv("IDX2GPU_RANSV") && atoi(getenv("IDX2GPU_RANSV")) == 0);
    if (!ChainAlloc(size_t(std::max(NW, 1)) * 32) || !SymAlloc(size_t(Tot) + 64) || (!RansV && !FrontAlloc()))
      return false;
    if (getenv("IDX2GPU_WARPSTAT"))
    {
      cudaFree(DWarpStat);
      CK(cudaMalloc(&DWarpStat, (size_t(NW) + 1) * 3 * 8));
      CK(cudaMemset(DWarpStat, 0, (size_t(NW) + 1) * 3 * 8));
    }
    if (!PreRec)
      CK(cudaMemsetAsync(DHist, 0, HistN * 4, S));
    static const char* StudyF = getenv("IDX2GPU_STUDY");
    constexpr size_t StudyN = 8 * 32 * 4 + 8 * 32 * 256;
    if (StudyF)
    {
      if (!DStudy)
        CK(cudaMalloc(&DStudy, StudyN * 8));
      CK(cudaMemsetAsync(DStudy, 0, StudyN * 8, S));
    }
    if (NW)
    {
      /* warps cut on the estimated steps (rounds take 1 + the largest d count of their frames: units with sparse
      significance have few symbols per step), IDX2GPU_STEPBAL=0: on the symbols */
      static const bool StepBal = !(getenv("IDX2GPU_STEPBAL") && atoi(getenv("IDX2GPU_STEPBAL")) == 0);
      if (StepBal)
        KChains<<<unsigned((NW + 256) / 256), 256, 0, S>>>(DBaseW, NU, DBaseW + NU, NW, DChainU);
      else
        KChains<<<unsigned((NW + 256) / 256), 256, 0, S>>>(DBase, NU, DTotSym, NW, DChainU);
      const bfs_args Ba = BfsArgs();
      const size_t TS = Plan.Trees.size() * sizeof(tree_desc);
      static const bool OldRec = getenv("IDX2GPU_OLDREC") && atoi(getenv("IDX2GPU_OLDREC"));
      static int NSMv = 0;
      if (!NSMv)
      {
        int Dev = 0;
        cudaGetDevice(&Dev);
        cudaDeviceGetAttribute(&NSMv, cudaDevAttrMultiProcessorCount, Dev);
      }
      if (RansV)
      { // the frames from the node planes: lists per (warp, depth), records, histogram (no recorded symbols)
        if (!PreRec && !LaunchRecordV(S, Tot))
          return false;
        if (PreRec && V6 && !V6D && V6Keys && Tot > KeyCap6 && !LaunchRecordV6(S, nullptr, Tot))
          return false; // (the keys did not fit: records and keys again)
      }
      else if (OldRec)
        KBfs<false><<<unsigned((NW + 3) / 4), 128, TS, S>>>(Ba);
      else
        KRecord<<<unsigned(NW), 256, TS, S>>>(Ba);
      CK(cudaFuncSetAttribute(KHist, cudaFuncAttributeMaxDynamicSharedMemorySize, HistN * 4));
      static int NSMh = 0;
      if (!NSMh)
      {
        int Dev = 0;
        cudaGetDevice(&Dev);
        cudaDeviceGetAttribute(&NSMh, cudaDevAttrMultiProcessorCount, Dev);
      }
      static const int HistB = getenv("IDX2GPU_HISTB") ? atoi(getenv("IDX2GPU_HISTB")) : 1024;
      static const int HistAgg = getenv("IDX2GPU_HISTAGG") ? atoi(getenv("IDX2GPU_HISTAGG")) : 0;
      if (RansV)
        ;
      else if (HistB == 256)
        KHist<<<256, 256, HistN * 4, S>>>(DCtxB, DTotSym, DHist, HistAgg);
      else // one block of 32 warps per SM: one wave (80 KB of shared memory: one block per SM)
        KHist<<<unsigned(NSMh), 1024, HistN * 4, S>>>(DCtxB, DTotSym, DHist, HistAgg);
      CK(cudaGetLastError());
      if (StudyF)
      { // debug: tolerance, the node statistics, the masks by exact Ep, the symbol histogram
        std::vector<unsigned long long> Hs(StudyN);
        std::vector<unsigned> Hh(HistN);
        CK(cudaStreamSynchronize(S));
        CK(cudaMemcpy(Hs.data(), DStudy, StudyN * 8, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(Hh.data(), DHist, HistN * 4, cudaMemcpyDeviceToHost));
        if (FILE* Fo = fopen(StudyF, "ab"))
        {
          const double Tl = Hdr.Tolerance;
          fwrite(&Tl, 8, 1, Fo);
          fwrite(Hs.data(), 8, StudyN, Fo);
          fwrite(Hh.data(), 4, HistN, Fo);
          fclose(Fo);
        }
      }
    }
    if (getenv("IDX2GPU_TIMING") && NW)
    { // debug: steps vs symbols (lane activity of the rANS steps)
      std::vector<uint32_t> Ns(NW);
      cudaMemcpy(Ns.data(), DNSteps, size_t(NW) * 4, cudaMemcpyDeviceToHost);
      uint64_t St = 0, Mx = 0;
      for (uint32_t V : Ns)
      {
        St += V;
        Mx = std::max<uint64_t>(Mx, V);
      }
      fprintf(stderr, "symbols %llu warps %d steps %llu (max %llu per warp) activity %.3f\n", (unsigned long long)Tot, NW,
              (unsigned long long)St, (unsigned long long)Mx, double(Tot) / (32.0 * double(std::max<uint64_t>(St, 1))));
    }
    static const char* WarpStat = getenv("IDX2GPU_WARPSTAT");
    if (WarpStat && NW)
    {
      std::vector<uint32_t> Ns(NW);
      std::vector<int> Wu(NW + 1);
      std::vector<uint64_t> Bh(NU);
      cudaMemcpy(Ns.data(), DNSteps, size_t(NW) * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(Wu.data(), DChainU, size_t(NW + 1) * 4, cudaMemcpyDeviceToHost);
      cudaMemcpy(Bh.data(), DBase, size_t(NU) * 8, cudaMemcpyDeviceToHost);
      HWarpStat.assign(size_t(NW) * 3, 0);
      for (int K = 0; K < NW; ++K)
      {
        HWarpStat[K * 3] = Ns[K];
        HWarpStat[K * 3 + 1] = (Wu[K + 1] < NU ? Bh[Wu[K + 1]] : Tot) - Bh[Wu[K]];
        HWarpStat[K * 3 + 2] = Wu[K + 1] - Wu[K];
      }
    }
    HCum.resize(NCum);
    HPres.resize(NDCtx + NMCtx);
    const size_t PinB = size_t(NW) * 12 + 4 + size_t(NCum) * 2 + HPres.size();
    uint8_t* Pn = PreRec ? HPin : Pin(PinB);
    if (!Pn)
      return false;
    uint8_t* PnC = PreRec ? PreRecPnC : Pn + size_t(NW) * 12 + 4;
    if (!PreRec)
    {
      DevTab = false;
      KNormFreq<<<NDCtx + NMCtx, 32, 0, S>>>(DHist, DCum, DPres, DSTab, RansV ? DETab : nullptr);
      CK(cudaMemcpyAsync(PnC, DCum, size_t(NCum) * 2, cudaMemcpyDeviceToHost, S));
      CK(cudaMemcpyAsync(PnC + size_t(NCum) * 2, DPres, HPres.size(), cudaMemcpyDeviceToHost, S));
      if (!EvModel)
        CK(cudaEventCreateWithFlags(&EvModel, cudaEventDisableTiming));
      CK(cudaEventRecord(EvModel, S));
    }
    PreRec = false;
    std::vector<uint32_t> Nw(std::max(1, NW)), Sb(std::max(1, NW));
    const bool Dev = DevTail; // the end of the Compress on the device (KTailModel): no wait for the rANS pass
    std::vector<int> Cu(NW + 1);
    if (NW)
    {
      bfs_args Ba = BfsArgs();
      Ba.Carry = Payload;
      static const int RCs = getenv("IDX2GPU_RANSCS") ? atoi(getenv("IDX2GPU_RANSCS")) : 116; // 116: KRansEncP<16> (pipelined loads)
      if (V6D)
        KRansEncD<<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DETabD, DWordsB, DNWords, DStates, DGS, NFuDepths, DRecD,
                                                          (const uint8_t*)(DRecD + RecDCap));
      else if (V6 && V6Keys)
      { // IDX2GPU_K6DEEP=0: KRansEncK6 (rounds pipelined one deep)
        static const bool Deep = !(getenv("IDX2GPU_K6DEEP") && atoi(getenv("IDX2GPU_K6DEEP")) == 0);
        if (Deep)
          KRansEncK6D<<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DETab6, DWordsB, DNWords, DStates, DGS, NFuDepths, DRec,
                                                             DKeys6);
        else
          KRansEncK6<<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DETab6, DWordsB, DNWords, DStates, DGS, NFuDepths, DRec,
                                                            DKeys6);
      }
      else if (V6)
        KRansEncR6<<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DETab6, DWordsB, DNWords, DStates, DGS, NFuDepths, DRec,
                                                          V6JR);
      else if (RansV)
      {
        KRansEncR<<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DETab, DWordsB, DNWords, DStates, DGS, NFuDepths, DRec);
      }
      else if (RCs == 32)
        KRansEnc<32><<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DSTab, DWordsB, DNWords, DStates);
      else if (RCs == 116)
        KRansEncP<16><<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DSTab, DWordsB, DNWords, DStates);
      else if (RCs == 108)
        KRansEncP<8><<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DSTab, DWordsB, DNWords, DStates);
      else
        KRansEnc<16><<<unsigned((NW + 3) / 4), 128, 0, S>>>(Ba, DSTab, DWordsB, DNWords, DStates);
      CK(cudaGetLastError());
      if (!Dev)
      {
        CK(cudaMemcpyAsync(Pn, DNWords, size_t(NW) * 4, cudaMemcpyDeviceToHost, S));
        CK(cudaMemcpyAsync(Pn + size_t(NW) * 4, DNSteps, size_t(NW) * 4, cudaMemcpyDeviceToHost, S));
        CK(cudaMemcpyAsync(Pn + size_t(NW) * 8, DChainU, size_t(NW + 1) * 4, cudaMemcpyDeviceToHost, S));
      }
    }
    static const bool HostT = getenv("IDX2GPU_HOSTT") != nullptr; // debug: host times of the symbol stage
    if (DevTab && Dev)
    { // KTables serialized them (RecordPre); KTailModel reads their size on the device
      TabBytesH = 0;
      PinUpModel = nullptr;
      return PinUp(1024) != nullptr; // (Compress stages the header there)
    }
    DevTab = false;
    const double Ht0 = HostT ? NowS() : 0;
    CK(cudaEventSynchronize(EvModel)); // the model tables (the rANS pass is still running)
    const double Ht1 = HostT ? NowS() : 0;
    memcpy(HCum.data(), PnC, size_t(NCum) * 2);
    memcpy(HPres.data(), PnC + size_t(NCum) * 2, HPres.size());
    /* the tables (frequencies from the cumulative tables; PutTable's format) */
    fast_bits& Bw = FBw;
    Bw.Init(size_t(NDCtx + NMCtx) * 256 + 64);
    for (int Cx = 0; Cx < NDCtx + NMCtx; ++Cx)
    {
      const bool Dc = Cx < NDCtx;
      if (Dc && (Cx & 31) == 0) // d contexts of plane 0 are never coded
        continue;
      if (!HPres[Cx])
      {
        Bw.Put(0, 1);
        continue;
      }
      Bw.Put(1, 1);
      const int N = Dc ? (Cx & 31) + 1 : 256;
      const uint16_t* Cm = &HCum[Dc ? size_t(Cx) * DStride : CumMBase + size_t(Cx - NDCtx) * MStride];
      if (Dc)
        for (int Sy = 0; Sy < N; ++Sy)
          Bw.Gamma(uint32_t(Cm[Sy + 1] - Cm[Sy]) + 1u);
      else
      {
        int Nz = 0;
        for (int Sy = 0; Sy < N; ++Sy)
          Nz += Cm[Sy + 1] != Cm[Sy];
        Bw.Gamma(uint32_t(Nz));
        int Prev = -1;
        for (int Sy = 0; Sy < N; ++Sy)
          if (Cm[Sy + 1] != Cm[Sy])
          {
            Bw.Gamma(uint32_t(Sy - Prev));
            Bw.Gamma(uint32_t(Cm[Sy + 1] - Cm[Sy]));
            Prev = Sy;
          }
      }
    }
    const double Ht2 = HostT ? NowS() : 0;
    if (Dev)
    { // the tables to the device; KTailModel assembles the model region
      const size_t Tb = Bw.Bytes();
      uint8_t* Up = PinUp(Tb + 64 + 1024); // (the header follows the tables)
      if (!Up)
        return false;
      memcpy(Up, Bw.Data(), Tb);
      if (Tb > TabStageCap)
      {
        cudaFree(DTabStage);
        TabStageCap = std::max<size_t>(Tb, 1 << 18);
        CK(cudaMalloc(&DTabStage, TabStageCap));
      }
      CK(cudaMemcpyAsync(DTabStage, Up, Tb, cudaMemcpyHostToDevice, S));
      TabBytesH = int(Tb);
      PinUpModel = nullptr;
      if (HostT)
        fprintf(stderr, "symbols host: model wait %.1f us, tables %.1f us (device tail)\n", (Ht1 - Ht0) * 1e6, (Ht2 - Ht1) * 1e6);
      return true;
    }
    CK(cudaStreamSynchronize(S));
    const double Ht3 = HostT ? NowS() : 0;
    if (NW)
    {
      memcpy(Nw.data(), Pn, size_t(NW) * 4);
      memcpy(Sb.data(), Pn + size_t(NW) * 4, size_t(NW) * 4);
      memcpy(Cu.data(), Pn + size_t(NW) * 8, size_t(NW + 1) * 4);
    }
    std::vector<uint64_t>& Off = HOff; // kept: read by the asynchronous upload
    Off.assign(NW + 1, 0);
    uint64_t O = 0;
    for (int K = 0; K < NW; ++K)
    {
      Off[K] = O;
      O += 16 + uint64_t((Sb[K] + 31) / 32) * 4 + uint64_t((Nw[K] + 1) / 2) * 4;
    }
    Off[NW] = O;
    SymBytes = O;
    /* model region: [u32 warps][varint: first-unit deltas of warps 1 ..][varint per warp: words, state words][tables] */
    Model.clear();
    Model.reserve(size_t(NW) * 15 + Bw.Bytes() + 64);
    auto PutU32 = [&](uint32_t V) {
      for (int B = 0; B < 4; ++B)
        Model.push_back(uint8_t(V >> (8 * B)));
    };
    auto PutVar = [&](uint32_t V) {
      while (V >= 128)
      {
        Model.push_back(uint8_t(V | 128));
        V >>= 7;
      }
      Model.push_back(uint8_t(V));
    };
    PutU32(uint32_t(NW));
    for (int K = 1; K < NW; ++K)
      PutVar(uint32_t(Cu[K] - Cu[K - 1]));
    for (int K = 0; K < NW; ++K)
    {
      PutVar(Nw[K]);
      PutVar((Sb[K] + 31) / 32);
    }
    {
      const uint8_t* Td = Bw.Data();
      Model.insert(Model.end(), Td, Td + Bw.Bytes());
    }
    { // uploads from pinned memory: the warp offsets now, the model and the header by Compress
      const size_t OffB = size_t(NW + 1) * 8, ModB = (Model.size() + 15) / 16 * 16;
      uint8_t* Up = PinUp(OffB + ModB + 1024);
      if (!Up)
        return false;
      memcpy(Up, Off.data(), OffB);
      memcpy(Up + OffB, Model.data(), Model.size());
      PinUpModel = Up + OffB;
      if (NW)
        CK(cudaMemcpyAsync(DSegOffB, Up, OffB, cudaMemcpyHostToDevice, S));
    }
    if (HostT)
      fprintf(stderr, "symbols host: model wait %.1f us, tables %.1f us, rANS wait %.1f us, offsets+model %.1f us\n",
              (Ht1 - Ht0) * 1e6, (Ht2 - Ht1) * 1e6, (Ht3 - Ht2) * 1e6, (NowS() - Ht3) * 1e6);
    return true;
  }

  void GatherSymbols(uint8_t* Dst, cudaStream_t S, const uint64_t* SymOff = nullptr)
  {
    if (NChains)
      KRansGather<<<unsigned(NChains), 256, 0, S>>>(BfsArgs(), DWordsB, DNWords, DStates, DSegOffB, Dst, SymOff);
  }

  /* decoder: parse the model region (host copy) */
  bool ParseModel(const std::vector<uint8_t>& M, cudaStream_t S)
  {
    size_t Pos = 0;
    auto GetU32 = [&]() -> uint32_t {
      uint32_t V = 0;
      for (int B = 0; B < 4; ++B)
        V |= uint32_t(Pos < M.size() ? M[Pos++] : 0) << (8 * B);
      return V;
    };
    auto GetVar = [&]() -> uint32_t {
      uint32_t V = 0;
      for (int Sh = 0; Sh < 35 && Pos < M.size(); Sh += 7)
      {
        const uint8_t B = M[Pos++];
        V |= uint32_t(B & 127) << Sh;
        if (!(B & 128))
          break;
      }
      return V;
    };
    NChains = int(GetU32());
    const int NW = NChains;
    std::vector<int> Cu(NW + 1);
    Cu[0] = 0;
    for (int K = 1; K < NW; ++K)
      Cu[K] = Cu[K - 1] + int(GetVar());
    Cu[NW] = Plan.Desc.NUnits;
    std::vector<uint64_t> Off(NW + 1);
    uint64_t O = 0;
    for (int K = 0; K < NW; ++K)
    {
      const uint32_t Nw = GetVar(), Sw = GetVar();
      Off[K] = O;
      O += 16 + uint64_t(Sw) * 4 + uint64_t((Nw + 1) / 2) * 4;
    }
    Off[NW] = O;
    bit_reader Br{ M.data() + Pos, M.size() - Pos, 0 };
    HCum.assign(NCum, 0);
    for (int Cx = 0; Cx < NDCtx + NMCtx; ++Cx)
    {
      const bool Dc = Cx < NDCtx;
      const int N = Dc ? (Cx & 31) + 1 : 256;
      uint16_t F[256] = {};
      bool Pr = false;
      if (!(Dc && (Cx & 31) == 0))
        Pr = GetTable(Br, F, N, !Dc);
      if (Pr)
      {
        int Sum = 0;
        for (int Sy = 0; Sy < N; ++Sy)
          Sum += F[Sy];
        if (Sum != (1 << RansQ))
        {
          Err = "v5 model: bad frequency table";
          return false;
        }
      }
      SetCum(Cx, F, Pr);
    }
    if (!ChainAlloc(size_t(std::max(NW, 1)) * 32) || !FrontAlloc())
      return false;
    CK(cudaMemcpyAsync(DCum, HCum.data(), HCum.size() * 2, cudaMemcpyHostToDevice, S));
    BuildLut();
    CK(cudaMemcpyAsync(DLut, HLut.data(), HLut.size(), cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DChainU, Cu.data(), Cu.size() * 4, cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DSegOffB, Off.data(), Off.size() * 8, cudaMemcpyHostToDevice, S));
    CK(cudaStreamSynchronize(S)); // the host vectors are temporaries
    return true;
  }

  /* decoder: all the warps in one kernel (node planes -> DV) */
  bool DecodeSymbols(const uint8_t* Region, cudaStream_t S)
  {
    if (!NChains)
      return true;
    bfs_args Ba = BfsArgs();
    Ba.Region = Region;
    Ba.Carry = (uint32_t*)DRaw;
    const int Sm = NCum * 2 + NLut + int(Plan.Trees.size() * sizeof(tree_desc));
    CK(cudaFuncSetAttribute(KBfs<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, Sm));
    KClearLP<<<unsigned((int64_t(Plan.Desc.NUnits) * 32 + 255) / 256), 256, 0, S>>>(Ba);
    /* warps per block (they share one copy of the tables, which allows one block per SM): about one block per SM */
    static const int WPBEnv = getenv("IDX2GPU_BFS_WPB") ? atoi(getenv("IDX2GPU_BFS_WPB")) : 0;
    static int NSM = 0;
    if (!NSM)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, Dev);
      NSM = std::max(NSM, 1);
    }
    const int WPB = WPBEnv ? WPBEnv : std::min(32, std::max(4, (NChains + NSM - 1) / NSM)); // one wave (one block per SM, <= 1024 threads)
    KBfs<true><<<unsigned((NChains + WPB - 1) / WPB), 32 * WPB, Sm, S>>>(Ba);
    if (const char* Ws = getenv("IDX2GPU_WARPSTAT"))
      if (DWarpStat && HWarpStat.size() == size_t(NChains) * 3)
      {
        std::vector<unsigned long long> D(size_t(NChains) * 3);
        cudaMemcpy(D.data(), DWarpStat, D.size() * 8, cudaMemcpyDeviceToHost);
        if (FILE* F = fopen(Ws, "w"))
        {
          fprintf(F, "warp,steps,symbols,units,frames,enc_clk,dec_clk\n");
          for (int K = 0; K < NChains; ++K)
            fprintf(F, "%d,%llu,%llu,%llu,%llu,%llu,%llu\n", K, HWarpStat[K * 3], HWarpStat[K * 3 + 1], HWarpStat[K * 3 + 2],
                    D[K * 3], D[K * 3 + 1], D[K * 3 + 2]);
          fclose(F);
        }
      }
    CK(cudaGetLastError());
    return true;
  }

  /* ---------------- version 6 (see Source/Core/idx2V6.h, idx2GpuV6.cuh) ---------------- */
  bool V6 = false;
  bool V6D = false; // v6 with symbol set D (Flags bit 1; default, IDX2GPU_V6D=0: the per-plane masks)
  int V6JR = 1;
  static constexpr int NKeysMax6 = v6::NHKeys > dset::NKeys ? v6::NHKeys : dset::NKeys;
  static constexpr int NCtxMax6 = v6::NCtx > dset::NCtx ? v6::NCtx : dset::NCtx;
  uint16_t* DPriorD = nullptr; // set D: the default model's frequencies by compact key
  uint64_t* DRecD = nullptr;   // set D: the 9-byte frame records (KRecordD -> KRansEncD)
  uint4* DETabD = nullptr;     // set D: KRansEncD's entries by compact key (KRansEncR's 16-byte format)
  size_t RecDCap = 0;
  unsigned* DHist6 = nullptr;  // encoder: histogram by compact key
  uint16_t* DCum6 = nullptr;   // encoder: frequencies (256 per context)
  uint8_t* DPres6 = nullptr;   // encoder: context present
  uint2* DETab6 = nullptr;     // encoder: KRansEncR6 / K6 entries by compact key (RansStepE6)
  uint32_t* DLen6 = nullptr;   // encoder: serialized table lengths (bits)
  uint64_t* DTabOff6 = nullptr; // encoder: their offsets
  uint32_t* DOff6 = nullptr;   // decoder: per context cumulative | LUT offsets
  uint16_t* DDCum6 = nullptr;  // decoder: packed cumulative tables
  uint8_t* DLut6 = nullptr;    // decoder: packed LUTs
  size_t DCumCap6 = 0, DLutCap6 = 0;
  v6_dec_tabs DecTabs6 = {};
  int SmBfs6 = 0;
  uint16_t* DPrior6 = nullptr; // the default model's frequencies by compact key
  int V6Prior = 1;             // encoder: the default model may be chosen (IDX2GPU_V6PRIOR=0: stored tables only)
  bool SetupV6()
  {
    if (DHist6)
      return true;
    CK(cudaMalloc(&DPrior6, size_t(v6::NHKeys) * 2));
    CK(cudaMemcpy(DPrior6, v6::PriorFreq, size_t(v6::NHKeys) * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&DPriorD, size_t(dset::NKeys) * 2));
    CK(cudaMalloc(&DETabD, size_t(dset::NKeys) * 16));
    CK(cudaMemcpy(DPriorD, dset::PriorFreq, size_t(dset::NKeys) * 2, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&DHist6, size_t(NKeysMax6) * 4));
    CK(cudaMalloc(&DCum6, size_t(NCtxMax6) * 256 * 2));
    CK(cudaMalloc(&DPres6, NCtxMax6));
    CK(cudaMalloc(&DETab6, size_t(NKeysMax6) * 8));
    CK(cudaMalloc(&DLen6, size_t(NCtxMax6) * 4));
    CK(cudaMalloc(&DTabOff6, size_t(NCtxMax6) * 8));
    CK(cudaMalloc(&DOff6, size_t(NCtxMax6) * 4));
    return true;
  }
  void FreeV6()
  {
    cudaFree(DHist6); cudaFree(DCum6); cudaFree(DPres6); cudaFree(DETab6); cudaFree(DOff6); cudaFree(DDCum6); cudaFree(DLut6);
    cudaFree(DLen6); cudaFree(DTabOff6); DLen6 = nullptr; DTabOff6 = nullptr;
    cudaFree(DPrior6); DPrior6 = nullptr;
    cudaFree(DPriorD); DPriorD = nullptr;
    cudaFree(DETabD); DETabD = nullptr;
    cudaFree(DRecD); DRecD = nullptr; RecDCap = 0;
    cudaFree(DTabs6); DTabs6 = nullptr; DTabs6Cap = 0;
    if (HPin6)
      cudaFreeHost(HPin6);
    HPin6 = nullptr;
    HPin6Cap = 0;
    if (EvPin6)
      cudaEventDestroy(EvPin6);
    EvPin6 = nullptr;
    DHist6 = nullptr; DCum6 = nullptr; DPres6 = nullptr; DETab6 = nullptr; DOff6 = nullptr; DDCum6 = nullptr; DLut6 = nullptr;
    DCumCap6 = DLutCap6 = 0;
  }
  /* decoder: the default model's tables per context (cumulative N + 1 entries, LUT 2^LB entries), built once */
  std::vector<uint16_t> DefCum6S[2];
  std::vector<uint8_t> DefLut6S[2];
  std::vector<int> DefCumOff6S[2], DefLutOff6S[2]; // per set, per context (-1: the default model has no table)
  std::vector<int> DefNS[2], DefLbS[2];           // per set, per context: the table's symbols and LUT bits
  std::vector<int> DCumOff, DCumN;                // set D parse: per context its cumulative table's offset, symbols
  /* set D: the LUT of a cumulative table (bucket b: the first symbol whose range reaches b << (RansQ - Lb)), by counts
  of the symbols' first buckets and a prefix sum */
  static void LutFromCum(const uint16_t* Cc, int N, int Lb, uint8_t* Lt)
  {
    const int NB = 1 << Lb, Sh = RansQ - Lb;
    uint16_t Cnt[257];
    memset(Cnt, 0, size_t(NB + 1) * 2);
    const uint32_t Rd = (1u << Sh) - 1u;
    for (int Sy = 1; Sy < N; ++Sy)
      ++Cnt[std::min<uint32_t>((uint32_t(Cc[Sy]) + Rd) >> Sh, uint32_t(NB))];
    uint32_t Run = 0;
    for (int Bk = 0; Bk < NB; ++Bk)
    {
      Run += Cnt[Bk];
      Lt[Bk] = uint8_t(Run);
    }
  }
  /* decoder: one pinned staging area for the tables and the warp directory (uploaded in one copy, no host wait) */
  uint8_t* HPin6 = nullptr;
  size_t HPin6Cap = 0;
  uint8_t* DTabs6 = nullptr;
  size_t DTabs6Cap = 0;
  cudaEvent_t EvPin6 = nullptr; // the last upload from HPin6
  /* set D: a table's symbols up to the last one with a frequency, LUT bits from that count */
  static void V6DTrunc(const uint16_t* F, int* N, int* Lb)
  {
    int Nt = *N;
    while (Nt > 1 && !F[Nt - 1])
      --Nt;
    int B = 0;
    while ((1 << B) < Nt)
      ++B;
    *N = Nt;
    *Lb = std::min(B + 1, 7);
  }
  static void CumLut6(int N, int Lb, const uint16_t* F, uint16_t* Cum, uint8_t* Lut)
  {
    int Acc = 0;
    for (int Sy = 0; Sy < N; ++Sy)
    {
      Cum[Sy] = uint16_t(Acc);
      Acc += F[Sy];
    }
    Cum[N] = uint16_t(1 << RansQ);
    int Sy = 0;
    for (int B = 0; B < (1 << Lb); ++B)
    {
      const uint32_t Slot = uint32_t(B) << (RansQ - Lb);
      while (Sy < N - 1 && Cum[Sy + 1] <= Slot)
        ++Sy;
      Lut[B] = uint8_t(Sy);
    }
  }
  void BuildDefTabs6(int DSet)
  {
    std::vector<uint16_t>& DefCum6 = DefCum6S[DSet];
    std::vector<uint8_t>& DefLut6 = DefLut6S[DSet];
    std::vector<int>& DefCumOff6 = DefCumOff6S[DSet];
    std::vector<int>& DefLutOff6 = DefLutOff6S[DSet];
    const int NC = V6SetNCtx(DSet);
    const uint16_t* Prior = DSet ? dset::PriorFreq : v6::PriorFreq;
    DefCumOff6.assign(NC, -1);
    DefLutOff6.assign(NC, -1);
    DefNS[DSet].assign(NC, 0);
    DefLbS[DSet].assign(NC, 0);
    DefCum6.clear();
    DefLut6.clear();
    for (int Cx = 0; Cx < NC; ++Cx)
    {
      int Bits;
      const int KB = V6SetBase(DSet, Cx, &Bits);
      if (KB < 0)
        continue;
      int N = 1 << Bits, Lb = std::min(Bits + 1, 7);
      int Sum = 0;
      for (int Sy = 0; Sy < N; ++Sy)
        Sum += Prior[KB + Sy];
      if (Sum != (1 << RansQ))
        continue;
      if (DSet)
        V6DTrunc(&Prior[KB], &N, &Lb);
      DefNS[DSet][Cx] = N;
      DefLbS[DSet][Cx] = Lb;
      DefCumOff6[Cx] = int(DefCum6.size());
      DefLutOff6[Cx] = int(DefLut6.size());
      DefCum6.resize(DefCum6.size() + N + 1);
      DefLut6.resize(DefLut6.size() + (size_t(1) << Lb));
      CumLut6(N, Lb, &Prior[KB], &DefCum6[DefCumOff6[Cx]], &DefLut6[DefLutOff6[Cx]]);
    }
  }
  /* decoder: the model region of a v6 stream (v5's warp directory, then per possible context a table: idx2V6.h) */
  bool ParseModel6(const std::vector<uint8_t>& Mv, cudaStream_t S)
  {
    return ParseModel6(Mv.data(), Mv.size(), S);
  }
  /* the model bytes of a v6 stream copied to pinned memory on S (Decompress parses them while the unit tables decode) */
  uint8_t* HPinM6 = nullptr;
  size_t HPinM6Cap = 0;
  cudaEvent_t EvM6 = nullptr;
  bool CopyModel6(const uint8_t* DM, size_t Bytes, cudaStream_t S)
  {
    if (Bytes > HPinM6Cap)
    {
      if (HPinM6)
        cudaFreeHost(HPinM6);
      HPinM6Cap = Bytes + (64 << 10);
      if (cudaMallocHost(&HPinM6, HPinM6Cap) != cudaSuccess)
      {
        HPinM6 = nullptr;
        HPinM6Cap = 0;
        Err = "pinned allocation failed";
        return false;
      }
    }
    if (!EvM6)
      CK(cudaEventCreateWithFlags(&EvM6, cudaEventDisableTiming));
    if (Bytes)
      CK(cudaMemcpyAsync(HPinM6, DM, Bytes, cudaMemcpyDeviceToHost, S));
    CK(cudaEventRecord(EvM6, S));
    return true;
  }
  bool ParseModel6(const uint8_t* MData, size_t MSize, cudaStream_t S)
  {
    struct model_bytes
    {
      const uint8_t* D;
      size_t N;
      size_t size() const { return N; }
      const uint8_t* data() const { return D; }
      uint8_t operator[](size_t I) const { return D[I]; }
    } M{ MData, MSize };
    static const bool HostT = getenv("IDX2GPU_HOSTT") != nullptr;
    const double T0 = HostT ? NowS() : 0;
    size_t Pos = 0;
    auto GetU32 = [&]() -> uint32_t {
      uint32_t V = 0;
      for (int B = 0; B < 4; ++B)
        V |= uint32_t(Pos < M.size() ? M[Pos++] : 0) << (8 * B);
      return V;
    };
    auto GetVar = [&]() -> uint32_t {
      uint32_t V = 0;
      for (int Sh = 0; Sh < 35 && Pos < M.size(); Sh += 7)
      {
        const uint8_t B = M[Pos++];
        V |= uint32_t(B & 127) << Sh;
        if (!(B & 128))
          break;
      }
      return V;
    };
    if (!SetupV6())
      return false;
    const int DSet = (Hdr.Flags & 2) ? 1 : 0, NC = V6SetNCtx(DSet);
    const uint16_t* PriorF = DSet ? dset::PriorFreq : v6::PriorFreq;
    if (DefCumOff6S[DSet].empty())
      BuildDefTabs6(DSet);
    const std::vector<uint16_t>& DefCum6 = DefCum6S[DSet];
    const std::vector<uint8_t>& DefLut6 = DefLut6S[DSet];
    const std::vector<int>& DefCumOff6 = DefCumOff6S[DSet];
    const std::vector<int>& DefLutOff6 = DefLutOff6S[DSet];
    NChains = int(GetU32());
    const int NW = NChains;
    /* staging layout: [Off: NCtx u32][LB: NCtx u8][Cum: u16][Lut: u8][Cu: (NW + 1) int][SegOff: (NW + 1) u64], each
    16-aligned */
    const size_t CumMax = size_t(NKeysMax6 + NCtxMax6) + 8, LutMax = size_t(NCtxMax6) * 128 + 16;
    const size_t OOff = 0, OLB = V6Pad16(size_t(NCtxMax6) * 4), OCum = OLB + V6Pad16(size_t(NCtxMax6));
    const size_t OLut = OCum + V6Pad16(CumMax * 2);
    const size_t OCu = OLut + V6Pad16(LutMax), OSeg = OCu + V6Pad16(size_t(NW + 1) * 4);
    const size_t Need = OSeg + size_t(NW + 1) * 8 + 16;
    if (EvPin6)
      CK(cudaEventSynchronize(EvPin6)); // (the previous upload from the staging area)
    if (Need > HPin6Cap)
    {
      if (HPin6)
        cudaFreeHost(HPin6);
      HPin6Cap = Need + (1 << 20);
      if (cudaMallocHost(&HPin6, HPin6Cap) != cudaSuccess)
      {
        HPin6 = nullptr;
        HPin6Cap = 0;
        Err = "pinned allocation failed";
        return false;
      }
    }
    if (Need > DTabs6Cap)
    {
      cudaFree(DTabs6);
      DTabs6Cap = Need + (1 << 20);
      CK(cudaMalloc(&DTabs6, DTabs6Cap));
    }
    uint32_t* HOff = (uint32_t*)(HPin6 + OOff);
    uint8_t* HLB = HPin6 + OLB;
    uint16_t* Cum = (uint16_t*)(HPin6 + OCum);
    uint8_t* Lut = HPin6 + OLut;
    int* Cu = (int*)(HPin6 + OCu);
    uint64_t* Off = (uint64_t*)(HPin6 + OSeg);
    Cu[0] = 0;
    for (int K = 1; K < NW; ++K)
      Cu[K] = Cu[K - 1] + int(GetVar());
    Cu[NW] = Plan.Desc.NUnits;
    uint64_t O = 0;
    for (int K = 0; K < NW; ++K)
    {
      const uint32_t Nw = GetVar(), Sw = GetVar();
      Off[K] = O;
      O += 16 + uint64_t(Sw) * 4 + uint64_t((Nw + 1) / 2) * 4;
    }
    Off[NW] = O;
    fast_bit_reader Br(M.data() + Pos, M.size() - Pos);
    memset(HOff, 0, size_t(NC) * 4);
    memset(HLB, 0, size_t(NC));
    size_t NCumE = 0, NLutE = 0;
    static const std::vector<uint8_t> PossibleS[2] = { [] {
      std::vector<uint8_t> P(size_t(v6::NCtx));
      for (int Cx = 0; Cx < v6::NCtx; ++Cx)
        P[size_t(Cx)] = V6CtxPossible(Cx) ? 1 : 0;
      return P;
    }(), [] {
      std::vector<uint8_t> P(size_t(dset::NCtx));
      for (int Cx = 0; Cx < dset::NCtx; ++Cx)
      {
        int Bits;
        P[size_t(Cx)] = dset::KeyBase(Cx, &Bits) >= 0 ? 1 : 0;
      }
      return P;
    }() };
    const std::vector<uint8_t>& Possible = PossibleS[DSet];
    if (DSet)
    {
      DCumOff.assign(size_t(NC), 0);
      DCumN.assign(size_t(NC), 0);
    }
    const int MaxPs = DSet ? int(Br.Gamma()) - 1 : 99;
    for (int Cx = 0; Cx < NC; ++Cx)
    {
      if (!Possible[size_t(Cx)] || (DSet && dset::CtxMinPs(Cx) > MaxPs))
        continue;
      if (!Br.Get1())
        continue; // absent
      int CBits;
      const int KB = V6SetBase(DSet, Cx, &CBits);
      const int N = 1 << CBits;
      int Lb = std::min(CBits + 1, 7);
      if (NCumE > 65535 || NLutE > 65535)
      {
        Err = "v6 model: tables too large";
        return false;
      }
      HOff[Cx] = uint32_t(NCumE) | uint32_t(NLutE << 16);
      uint16_t F[256];
      if (Br.Get1())
      { /* stored: gamma(nonzero), (gamma(gap), gamma(f)) per nonzero symbol. The tables with fixed-length loops only
        (loops of data-dependent short lengths cost a branch miss each, ~30 cycles a symbol): the cumulative table in
        one pass; LUT bucket b = CumLut6's symbol = the number of symbols s in 1 .. N - 1 with Cum[s] <= b << (RansQ - Lb),
        counted by the first bucket of each s, then summed */
        uint16_t* Cc = Cum + NCumE;
        uint8_t* Lt = Lut + NLutE;
        const int Nz = int(Br.Gamma());
        memset(F, 0, size_t(N) * 2);
        int Prev = -1;
        uint32_t Acc = 0;
        bool Bad = false;
        for (int I = 0; I < Nz; ++I)
        {
          Prev += int(Br.Gamma());
          const uint32_t V = Br.Gamma();
          Bad = Bad || Prev >= N || V > (1u << RansQ);
          F[Prev & 255] = uint16_t(V);
          Acc += V;
        }
        if (Bad || Acc != (1u << RansQ))
        {
          Err = "v6 model: bad frequency table";
          return false;
        }
        int Nt = N; // (set D: up to the last symbol with a frequency)
        if (DSet)
        { // (the cumulative table only: the LUTs after the parse)
          Nt = std::max(Prev + 1, 1);
          uint32_t C = 0;
          for (int Sy = 0; Sy < Nt; ++Sy)
          {
            Cc[Sy] = uint16_t(C);
            C += F[Sy];
          }
          Cc[Nt] = uint16_t(C);
          DCumOff[Cx] = int(NCumE);
          DCumN[Cx] = Nt;
          NCumE += size_t(Nt + 1);
          continue;
        }
        HLB[Cx] = uint8_t(Lb);
        HOff[Cx] = uint32_t(NCumE) | uint32_t(NLutE << 16);
        const int NB = 1 << Lb, Sh = RansQ - Lb;
        uint32_t C = 0;
        for (int Sy = 0; Sy < Nt; ++Sy)
        {
          Cc[Sy] = uint16_t(C);
          C += F[Sy];
        }
        Cc[Nt] = uint16_t(C);
        uint8_t Cnt[129];
        memset(Cnt, 0, size_t(NB) + 1);
        const uint32_t Rd = (1u << Sh) - 1u;
        for (int Sy = 1; Sy < Nt; ++Sy)
          ++Cnt[std::min<uint32_t>((uint32_t(Cc[Sy]) + Rd) >> Sh, uint32_t(NB))];
        uint32_t Run = 0;
        for (int Bk = 0; Bk < NB; ++Bk)
        {
          Run += Cnt[Bk];
          Lt[Bk] = uint8_t(Run);
        }
        NCumE += size_t(Nt + 1);
        NLutE += size_t(NB);
        continue;
      }
      else
      { // the default model, patched
        const int Np = int(Br.Gamma()) - 1;
        if (Np == 0 && DefCumOff6[Cx] >= 0 && DSet)
        { // as built: copied (the cumulative table)
          const int Nd = DefNS[DSet][Cx];
          memcpy(Cum + NCumE, &DefCum6[DefCumOff6[Cx]], size_t(Nd + 1) * 2);
          DCumOff[Cx] = int(NCumE);
          DCumN[Cx] = Nd;
          NCumE += size_t(Nd + 1);
          continue;
        }
        if (Np == 0 && DefCumOff6[Cx] >= 0)
        { // as built: copied
          const int Nd = DefNS[DSet][Cx], Ld = DefLbS[DSet][Cx];
          HLB[Cx] = uint8_t(Ld);
          memcpy(Cum + NCumE, &DefCum6[DefCumOff6[Cx]], size_t(Nd + 1) * 2);
          memcpy(Lut + NLutE, &DefLut6[DefLutOff6[Cx]], size_t(1) << Ld);
          NCumE += size_t(Nd + 1);
          NLutE += size_t(1) << Ld;
          continue;
        }
        int Big = 0;
        for (int Sy = 0; Sy < N; ++Sy)
        {
          F[Sy] = PriorF[KB + Sy];
          if (F[Sy] > F[Big])
            Big = Sy;
        }
        int Prev = -1;
        for (int I = 0; I < Np; ++I)
        {
          Prev += int(Br.Gamma());
          if (Prev >= 0 && Prev < N)
            F[Prev] = 1;
        }
        F[Big] = uint16_t(F[Big] - Np);
      }
      int Sum = 0;
      for (int Sy = 0; Sy < N; ++Sy)
        Sum += F[Sy];
      if (Sum != (1 << RansQ))
      {
        Err = "v6 model: bad frequency table";
        return false;
      }
      int Nt = N;
      if (DSet)
      {
        V6DTrunc(F, &Nt, &Lb);
        uint16_t* Cc = Cum + NCumE;
        uint32_t C = 0;
        for (int Sy = 0; Sy < Nt; ++Sy)
        {
          Cc[Sy] = uint16_t(C);
          C += F[Sy];
        }
        Cc[Nt] = uint16_t(C);
        DCumOff[Cx] = int(NCumE);
        DCumN[Cx] = Nt;
        NCumE += size_t(Nt + 1);
        continue;
      }
      HLB[Cx] = uint8_t(Lb);
      CumLut6(Nt, Lb, F, Cum + NCumE, Lut + NLutE);
      NCumE += size_t(Nt + 1);
      NLutE += size_t(1) << Lb;
    }
    const size_t TS = Plan.Trees.size() * sizeof(tree_desc);
    const size_t SmBits = V6Pad16(sizeof(v6_bits));
    static const int SmMax = getenv("IDX2GPU_V6SM") ? atoi(getenv("IDX2GPU_V6SM")) : 99 * 1024;
    if (DSet)
    { /* the LUTs: up to 4x the symbols' buckets (8 bits at most) while the tables fit the shared-memory budget;
      Off = cumulative offset | LUT offset / 8 << 16 | (LUT bits - 1) << 29 */
      if (NCumE > 65535)
      {
        Err = "v6 model: tables too large";
        return false;
      }
      const long Fixed = long(SmBits + TS + V6Pad16(size_t(NC) * 4) + V6Pad16((NCumE + 1) / 2 * 4)) + 64;
      const long Budget = std::min(long(SmMax) - Fixed, 65535L);
      /* extra LUT bits per kind of context, most generous first: leaf d contexts (most of the steps), M and leaf S,
      the others (internal nodes); 8 bits at most */
      static const int Ext[][3] = { { 3, 2, 1 }, { 2, 2, 1 }, { 2, 1, 1 }, { 2, 1, 0 }, { 2, 0, 0 }, { 1, 1, 0 }, { 1, 0, 0 },
                                    { 1, 0, -1 }, { 0, 0, -1 }, { 0, -1, -2 }, { -1, -1, -2 }, { -2, -2, -3 } };
      constexpr int NExt = int(sizeof(Ext) / sizeof(Ext[0]));
      auto Kind = [](int Cx) -> int {
        if (Cx < dset::NM)
          return 1;
        if (Cx < dset::NM + dset::NS)
          return 2;
        if (Cx < dset::NM + dset::NS + dset::NSF)
          return 1;
        return (Cx - dset::NM - dset::NS - dset::NSF) < dset::NPsc * dset::NPrev * dset::NN0 ? 0 : 2; // (Hc 0 first)
      };
      auto LbOf = [&](int Cx, int K) {
        int B = 0;
        while ((1 << B) < DCumN[Cx])
          ++B;
        return std::max(1, std::min(B + Ext[K][Kind(Cx)], 8));
      };
      int Choice = NExt - 1;
      for (int K = 0; K < NExt; ++K)
      {
        long Tot = 0;
        for (int Cx = 0; Cx < NC; ++Cx)
          if (DCumN[Cx] > 0)
            Tot += std::max(8L, 1L << LbOf(Cx, K));
        if (Tot <= Budget || K == NExt - 1)
        {
          Choice = K;
          break;
        }
      }
      NLutE = 0;
      for (int Cx = 0; Cx < NC; ++Cx)
        if (DCumN[Cx] > 0)
        {
          const int Lb2 = LbOf(Cx, Choice);
          if (NLutE / 8 > 8191)
          {
            Err = "v6 model: tables too large";
            return false;
          }
          LutFromCum(Cum + DCumOff[Cx], DCumN[Cx], Lb2, Lut + NLutE);
          HOff[Cx] = uint32_t(DCumOff[Cx]) | uint32_t((NLutE / 8) << 16) | (uint32_t(Lb2 - 1) << 29);
          NLutE += size_t(std::max(8, 1 << Lb2));
          DCumN[Cx] = 0;
        }
    }
    if (!ChainAlloc(size_t(std::max(NW, 1)) * 32) || !FrontAlloc())
      return false;
    CK(cudaMemcpyAsync(DTabs6, HPin6, Need, cudaMemcpyHostToDevice, S));
    CK(cudaMemcpyAsync(DChainU, DTabs6 + OCu, size_t(NW + 1) * 4, cudaMemcpyDeviceToDevice, S));
    CK(cudaMemcpyAsync(DSegOffB, DTabs6 + OSeg, size_t(NW + 1) * 8, cudaMemcpyDeviceToDevice, S));
    if (!EvPin6)
      CK(cudaEventCreateWithFlags(&EvPin6, cudaEventDisableTiming));
    CK(cudaEventRecord(EvPin6, S));
    DecTabs6.Off = (const uint32_t*)(DTabs6 + OOff);
    DecTabs6.LB = DTabs6 + OLB;
    DecTabs6.Cum = (const uint16_t*)(DTabs6 + OCum);
    DecTabs6.Lut = DTabs6 + OLut;
    DecTabs6.CumN = int((NCumE + 1) / 2 * 2);
    DecTabs6.LutN = int((NLutE + 3) / 4 * 4);
    DecTabs6.NCtx = NC;
    const size_t SmTab = V6Pad16(size_t(NC) * 4) + V6Pad16(size_t((DecTabs6.CumN + 1) / 2) * 4) +
                         V6Pad16(size_t((DecTabs6.LutN + 3) / 4) * 4);
    DecTabs6.InShared = SmBits + SmTab + TS <= size_t(SmMax) ? 1 : 0;
    SmBfs6 = int(SmBits + (DecTabs6.InShared ? SmTab : 0) + TS);
    if (getenv("IDX2GPU_V6DBG"))
      fprintf(stderr, "v6 decoder tables: cum %d lut %d -> %zu bytes, shared %d (%d bytes)\n", DecTabs6.CumN,
              DecTabs6.LutN, SmTab, DecTabs6.InShared, SmBfs6);
    if (HostT)
      fprintf(stderr, "v6 model parse (host): %.1f us\n", (NowS() - T0) * 1e6);
    return true;
  }
  /* decoder: all the warps in one kernel (node planes -> DV) */
  bool DecodeSymbols6(const uint8_t* Region, cudaStream_t S)
  {
    if (!NChains)
      return true;
    bfs_args Ba = BfsArgs();
    Ba.Region = Region;
    Ba.Carry = (uint32_t*)DRaw;
    const bool DSet = (Hdr.Flags & 2) != 0;
    if (DSet)
      CK(cudaFuncSetAttribute(DecTabs6.InShared ? KBfsD<true> : KBfsD<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              SmBfs6));
    else if (DecTabs6.InShared)
      CK(cudaFuncSetAttribute(KBfs6<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmBfs6));
    else
      CK(cudaFuncSetAttribute(KBfs6<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SmBfs6));
    KClearLP<<<unsigned((int64_t(Plan.Desc.NUnits) * 32 + 255) / 256), 256, 0, S>>>(Ba);
    static const int WPBEnv = getenv("IDX2GPU_BFS_WPB") ? atoi(getenv("IDX2GPU_BFS_WPB")) : 0;
    static int NSM = 0;
    if (!NSM)
    {
      int Dev = 0;
      cudaGetDevice(&Dev);
      cudaDeviceGetAttribute(&NSM, cudaDevAttrMultiProcessorCount, Dev);
      NSM = std::max(NSM, 1);
    }
    const int WPB = WPBEnv ? WPBEnv : std::min(32, std::max(4, (NChains + NSM - 1) / NSM));
    if (DSet)
    {
#if defined(IDX2GPU_VDSTAT)
      unsigned long long Z4[4] = {};
      cudaMemcpyToSymbol(GVDStat, Z4, sizeof(Z4));
#endif
      (DecTabs6.InShared ? KBfsD<true> : KBfsD<false>)<<<unsigned((NChains + WPB - 1) / WPB), 32 * WPB, SmBfs6, S>>>(
        Ba, DecTabs6);
#if defined(IDX2GPU_VDSTAT)
      cudaMemcpyFromSymbol(Z4, GVDStat, sizeof(Z4));
      fprintf(stderr, "KBfsD: decodes %llu, search iterations %.4f per decode\n", Z4[0],
              double(Z4[1]) / double(std::max(1ull, Z4[0])));
#endif
    }
    else if (DecTabs6.InShared)
      KBfs6<true><<<unsigned((NChains + WPB - 1) / WPB), 32 * WPB, SmBfs6, S>>>(Ba, DecTabs6, (Hdr.Flags & 1) ? 1 : 0);
    else
      KBfs6<false><<<unsigned((NChains + WPB - 1) / WPB), 32 * WPB, SmBfs6, S>>>(Ba, DecTabs6, (Hdr.Flags & 1) ? 1 : 0);
    if (const char* Ws = getenv("IDX2GPU_WARPSTAT"))
      if (DWarpStat && HWarpStat.size() == size_t(NChains) * 3)
      {
        std::vector<unsigned long long> Dw(size_t(NChains) * 3);
        cudaMemcpy(Dw.data(), DWarpStat, Dw.size() * 8, cudaMemcpyDeviceToHost);
        if (FILE* F = fopen(Ws, "w"))
        {
          fprintf(F, "warp,steps,symbols,units,frames,enc_clk,dec_clk\n");
          for (int K = 0; K < NChains; ++K)
            fprintf(F, "%d,%llu,%llu,%llu,%llu,%llu,%llu\n", K, HWarpStat[K * 3], HWarpStat[K * 3 + 1],
                    HWarpStat[K * 3 + 2], Dw[K * 3], Dw[K * 3 + 1], Dw[K * 3 + 2]);
          fclose(F);
        }
      }
    CK(cudaGetLastError());
    return true;
  }

  /* the encoder's state resets (independent of the value range): enqueued by Compress before it waits for KMinMax */
  bool PreSetDone = false;
  bool ForceV5 = false; // (progressive v1.2 encoding: the v5 units)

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
    if (!Fused)
    {
      Err = "v1.2 encoding needs the fused pipeline";
      return false;
    }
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
    RecZeroed = GSReady = false;
    PreSetDone = false;
    ForceV5 = true;
    CK(cudaMemsetAsync(DError, 0, 4, S));
    const bool Ok = F32 ? EncodeT<float>(DIn, Tolerance, S) : UseDf64() ? EncodeT<df64>(DIn, Tolerance, S)
                                                                       : EncodeT<double>(DIn, Tolerance, S);
    ForceV5 = false;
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
    if (!Fused)
    {
      Err = "v1.2 decoding needs the fused pipeline";
      return false;
    }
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
        Err = "v1.2 decoding: a brick group spans more than 64 bit planes";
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
                  : UseDf64(getenv("IDX2GPU_DF64D"))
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
    for (int L = 0; L < D.NLevels; ++L)
    { // (units without data stay zero)
      const int* LD = D.Levels[L].D;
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
      for (int L = 0; L < D.NLevels; ++L)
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
    const bool Ok = DecodeFused<Real>(DOut, S, In);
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
  bool RecZeroed = false; // this Compress: KReset zeroed DHist and DRecCtr
  bool GSReady = false;   // this Compress: the fused tail computed DGS
  bool V5Rec = true;      // (DHist exists: SetupV5)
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
    const bool RecZ = V5Rec && EnsureRec(); // KRecordV's histogram and counter zeroed here
    KReset<<<unsigned(std::min<int64_t>(512, (std::max<int64_t>(NN, HistN) + 255) / 256)), 256, 0, S>>>(
      DCursor, DError, DNonEmpty, MaxLevels, DNFu, NN, RecZ ? DHist : nullptr, HistN, RecZ ? DRecCtr : nullptr);
    RecZeroed = RecZ;
    PreSetDone = true;
  }
  template <typename Real> bool EncodeT(const void* DIn, double Tol, cudaStream_t S)
  {
    const plan_desc& D = Plan.Desc;
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    V5 = Fused && !(getenv("IDX2GPU_V4") && atoi(getenv("IDX2GPU_V4")));
    { /* IDX2GPU_V6=0: stream v5 (default v6); IDX2GPU_V6JR=0: v6 without joint first refinement symbols */
      static const bool V6E = !(getenv("IDX2GPU_V6") && atoi(getenv("IDX2GPU_V6")) == 0);
      static const int V6JRE = getenv("IDX2GPU_V6JR") ? atoi(getenv("IDX2GPU_V6JR")) : 1;
      static const bool V6DE = !(getenv("IDX2GPU_V6D") && atoi(getenv("IDX2GPU_V6D")) == 0); // (set D unless 0)
      V6 = V5 && V6E && !ForceV5;
      V6D = V6 && V6DE;
      V6JR = V6JRE ? 1 : 0;
      static const bool V6PriorE = !(getenv("IDX2GPU_V6PRIOR") && atoi(getenv("IDX2GPU_V6PRIOR")) == 0);
      V6Prior = V6PriorE ? 1 : 0;
      EncOut.V6 = V6D ? 2 : V6 ? 1 : 0;
      EncOut.JR = V6JR;
    }
    if (Fused)
    {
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
    Real* A0 = (Real*)Levels[0];
    if (D.F64Input)
      KConvert<Real, double><<<1024, 256, 0, S>>>(A0, (const double*)DIn, NVals, -Hdr.Center);
    else
      KConvert<Real, float><<<1024, 256, 0, S>>>(A0, (const float*)DIn, NVals, -Hdr.Center);
    CK(cudaGetLastError());
    for (int Ax = 0; Ax < 3; ++Ax)
      if (D.SepAxes & (1 << Ax))
        if (!SeparableLift(A0, D.Levels[0].D, Ax, D.SepPasses, true, S))
          return false;
    CK(cudaMemsetAsync(DCursor, 0, 8, S));
    CK(cudaMemsetAsync(DError, 0, 4, S));
    enc_out Out;
    Out.Exps = DExps;
    Out.Sizes = DSizes;
    Out.UnitBase = DUnitBase;
    Out.Scratch = DScratch;
    Out.Cursor = DCursor;
    Out.ScratchBits = ScratchBits;
    Out.Error = DError;
    EncOut = Out;
    const double Rounding = D.Rounding64 / 64.0;
    for (int L = 0; L < D.NLevels; ++L)
    {
      Real* A = (Real*)Levels[L];
      const level_desc& Lv = D.Levels[L];
      if (!LiftLevel(A, Lv.D, Lv.Passes, D.Axes, true, S))
        return false;
      if (const char* Dump = getenv("IDX2GPU_DUMP_LEVELS"))
      { // debug: the coefficients of each level after its forward transform
        size_t Nl = size_t(Lv.D[0]) * Lv.D[1] * Lv.D[2];
        std::vector<Real> Hb(Nl);
        cudaMemcpyAsync(Hb.data(), A, Nl * sizeof(Real), cudaMemcpyDeviceToHost, S);
        cudaStreamSynchronize(S);
        std::string Fn = std::string(Dump) + "." + std::to_string(L) + ".raw";
        if (FILE* Fo = fopen(Fn.c_str(), "wb"))
        {
          fwrite(Hb.data(), sizeof(Real), Nl, Fo);
          fclose(Fo);
        }
      }
      level_args La = LevelArgs(L);
      int BS;
      size_t Smem;
      CoderLaunch(L, &BS, &Smem);
      CK(cudaFuncSetAttribute(KEncode<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
      int NBk = La.NB.x * La.NB.y * La.NB.z;
      KEncode<Real><<<unsigned(NBk * La.NSub), BS, Smem, S>>>(A, Tables(), La, Hdr.Cut, Rounding, Out);
      CK(cudaGetLastError());
      if (L + 1 < D.NLevels)
      {
        const level_desc& Nx = D.Levels[L + 1];
        int3 Sd = make_int3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
        KExtractLowPass<Real><<<1024, 256, 0, S>>>(A, make_int3(Lv.D[0], Lv.D[1], Lv.D[2]), (Real*)Levels[L + 1],
                                                    make_int3(Nx.D[0], Nx.D[1], Nx.D[2]), Sd);
        CK(cudaGetLastError());
      }
    }
    return true;
  }

  template <typename Real> bool DecodeT(void* DOutV, const uint8_t* DComp, cudaStream_t S)
  {
    const plan_desc& D = Plan.Desc;
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    dec_in In;
    In.Exps = DExps;
    In.UnitOff = DUnitOff;
    In.UnitBits = DTot;
    In.Payload = Hdr.Lossless ? (const uint32_t*)DRaw : (const uint32_t*)(DComp + Hdr.PayloadOffset);
    In.Stats = getenv("IDX2GPU_STATS") ? atoi(getenv("IDX2GPU_STATS")) : 0;
    if (In.Stats)
    {
      static unsigned long long Zero[MaxLevels * StatRel * StatCls * 2] = {};
      cudaMemcpyToSymbolAsync(GStats, Zero, sizeof(Zero), 0, cudaMemcpyHostToDevice, S);
    }
    In.RecOffset = Hdr.RecOffset;
    In.V6 = Hdr.Version == 6;
    const double Rounding = Hdr.Rounding64 / 64.0;
    if (Hdr.Version >= 5)
    {
      if (!Fused)
      {
        Err = "v5 streams need the fused path";
        return false;
      }
      static const bool Split = getenv("IDX2GPU_RECON_SPLIT") && atoi(getenv("IDX2GPU_RECON_SPLIT")) == 1;
      ReconSplit = Split;
      if (Split)
      {
        if (!S2)
        {
          CK(cudaStreamCreateWithFlags(&S2, cudaStreamNonBlocking));
          CK(cudaEventCreateWithFlags(&Ev0, cudaEventDisableTiming));
          CK(cudaEventCreateWithFlags(&Ev1, cudaEventDisableTiming));
        }
        CK(cudaEventRecord(Ev0, S)); // the unit exponents are decoded
        CK(cudaStreamWaitEvent(S2, Ev0, 0));
        for (int L = 0; L < D.NLevels; ++L)
          if (!ReconLevel<Real>(L, (Real*)Levels[L], In, S2, 1))
            return false;
        CK(cudaEventRecord(Ev1, S2));
      }
      const uint64_t Rb = (Hdr.PayloadBits + 7) / 8;
      const uint64_t Carried = std::min<uint64_t>(uint64_t(NChains) * 124, Rb);
      CK(cudaMemsetAsync(DRaw, 0, Carried + 64, S));
      static const bool InPlaceD = !(getenv("IDX2GPU_INPLACE") && atoi(getenv("IDX2GPU_INPLACE")) == 0);
      const bool Split2 = InPlaceD && Carried % 4 == 0 && Rb > Carried; // the stored part read in place
      if (Rb > Carried && !Split2)
        CK(cudaMemcpyAsync(DRaw + Carried, DComp + Hdr.PayloadOffset, Rb - Carried, cudaMemcpyDeviceToDevice, S));
      if (!(Hdr.Version == 6 ? DecodeSymbols6(DComp + Hdr.SymOffset, S) : DecodeSymbols(DComp + Hdr.SymOffset, S)))
        return false;
      if (Split)
        CK(cudaStreamWaitEvent(S, Ev1, 0));
      In.Payload = (const uint32_t*)DRaw;
      In.Payload1 = nullptr;
      In.PayWs = ~uint64_t(0);
      if (Split2)
      {
        In.Payload1 = (const uint32_t*)(DComp + Hdr.PayloadOffset);
        In.PayWs = Carried / 4;
      }
    }
    if (Fused)
      return DecodeFused<Real>(DOutV, S, In);
    for (int L = D.NLevels - 1; L >= 0; --L)
    {
      Real* A = (Real*)Levels[L];
      const level_desc& Lv = D.Levels[L];
      CK(cudaMemsetAsync(A, 0, size_t(Lv.D[0]) * Lv.D[1] * Lv.D[2] * sizeof(Real), S));
      if (L + 1 < D.NLevels)
      {
        const level_desc& Nx = D.Levels[L + 1];
        int3 Sd = make_int3((D.Axes & 1) ? 2 : 1, (D.Axes & 2) ? 2 : 1, (D.Axes & 4) ? 2 : 1);
        KInsertLowPass<Real><<<1024, 256, 0, S>>>(A, make_int3(Lv.D[0], Lv.D[1], Lv.D[2]), (const Real*)Levels[L + 1],
                                                   make_int3(Nx.D[0], Nx.D[1], Nx.D[2]), Sd);
        CK(cudaGetLastError());
      }
      level_args La = LevelArgs(L);
      int BS;
      size_t Smem;
      CoderLaunch(L, &BS, &Smem);
      CK(cudaFuncSetAttribute(KDecode<Real>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
      int NBk = La.NB.x * La.NB.y * La.NB.z;
      In.Level = L;
      KDecode<Real><<<unsigned(NBk * La.NSub), BS + 32, Smem, S>>>(A, Tables(), La, Hdr.Cut, Rounding, In);
      CK(cudaGetLastError());
      if (const char* Dump = getenv("IDX2GPU_DUMP_DEC"))
      { // debug: the level array after decoding its units (before the inverse transform)
        size_t Nl = size_t(Lv.D[0]) * Lv.D[1] * Lv.D[2];
        std::vector<Real> Hb(Nl);
        cudaMemcpyAsync(Hb.data(), A, Nl * sizeof(Real), cudaMemcpyDeviceToHost, S);
        cudaStreamSynchronize(S);
        std::string Fn = std::string(Dump) + "." + std::to_string(L) + ".raw";
        if (FILE* Fo = fopen(Fn.c_str(), "wb"))
        {
          fwrite(Hb.data(), sizeof(Real), Nl, Fo);
          fclose(Fo);
        }
      }
      if (!LiftLevel(A, Lv.D, Lv.Passes, D.Axes, false, S))
        return false;
    }
    if (In.Stats)
    { // print: level top class ones total (binary entropy gain is computed offline)
      static unsigned long long H[MaxLevels * StatRel * StatCls * 2];
      cudaMemcpyFromSymbolAsync(H, GStats, sizeof(H), 0, cudaMemcpyDeviceToHost, S);
      cudaStreamSynchronize(S);
      for (int I = 0; I < MaxLevels * StatRel * StatCls; ++I)
        if (H[2 * I + 1])
          printf("stat %d %d %d %llu %llu\n", I / (StatRel * StatCls), (I / StatCls) % StatRel, I % StatCls, H[2 * I], H[2 * I + 1]);
    }
    Real* A0 = (Real*)Levels[0];
    for (int Ax = 2; Ax >= 0; --Ax)
      if (D.SepAxes & (1 << Ax))
        if (!SeparableLift(A0, D.Levels[0].D, Ax, D.SepPasses, false, S))
          return false;
    if (D.F64Input)
      KConvert<double, Real><<<1024, 256, 0, S>>>((double*)DOutV, A0, NVals, Hdr.Center);
    else
      KConvert<float, Real><<<1024, 256, 0, S>>>((float*)DOutV, A0, NVals, Hdr.Center);
    CK(cudaGetLastError());
    return true;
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
    static const int Every = getenv("IDX2GPU_STATS_EVERY") ? atoi(getenv("IDX2GPU_STATS_EVERY")) : 64;
    C.RecZeroed = C.GSReady = false; // (set again by this Compress's PreSetup / fused tail)
    if (C.Fused && C.DCursor)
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
    static const int ShiftEnv = getenv("IDX2GPU_F32_SHIFT") ? atoi(getenv("IDX2GPU_F32_SHIFT")) : 0;
    const int Shift = ShiftEnv ? ShiftEnv : (D.F64Input ? 14 : 17); // (decode speed for <= ~2% at equal PSNR)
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
  static const char* HistFile = getenv("IDX2GPU_HIST");
  if (HistFile)
  {
    static std::vector<unsigned long long> Z(8 * 32 * 256);
    const int On = 1;
    cudaMemcpyToSymbol(GHist, Z.data(), 8 * 64 * 64 * 8);
    cudaMemcpyToSymbol(GHist2, Z.data(), 8 * 32 * 256 * 8);
    cudaMemcpyToSymbol(GHist3, Z.data(), 8 * 64 * 64 * 8);
    cudaMemcpyToSymbol(GHistOn, &On, 4);
  }
  bool Ok = Hd.F32Transform ? C.EncodeT<float>(DIn, Tolerance, S)
          : C.UseDf64()      ? C.EncodeT<df64>(DIn, Tolerance, S)
                             : C.EncodeT<double>(DIn, Tolerance, S);
  if (!Ok)
    return 0;
  Hd.Version = C.V6 ? 6 : C.V5 ? 5 : 4;
  Hd.Flags = C.V6 ? (C.V6JR ? 1 : 0) | (C.V6D ? 2 : 0) : 0;
  Hd.Reserved6[0] = C.V6 ? int32_t(C.V6D ? dset::PriorHash : v6::PriorHash) : 0; // the default model (stream v6)
  Hd.Reserved6[1] = C.V6 ? C.PlanSepBrick : 0;              // the brick size along separable axes
  if (HistFile)
  {
    std::vector<unsigned long long> Hh(8 * 64 * 64);
    const int Off = 0;
    cudaStreamSynchronize(S);
    cudaMemcpyFromSymbol(Hh.data(), GHist, Hh.size() * 8);
    std::vector<unsigned long long> H2(8 * 32 * 256), H3(Hh.size());
    cudaMemcpyFromSymbol(H2.data(), GHist2, H2.size() * 8);
    cudaMemcpyFromSymbol(H3.data(), GHist3, H3.size() * 8);
    cudaMemcpyToSymbol(GHistOn, &Off, 4);
    if (FILE* Fo = fopen(HistFile, "ab"))
    {
      fwrite(&Tolerance, 8, 1, Fo);
      fwrite(Hh.data(), 8, Hh.size(), Fo);
      fwrite(H2.data(), 8, H2.size(), Fo);
      fwrite(H3.data(), 8, H3.size(), Fo);
      fclose(Fo);
    }
  }
  const int NU = D.NUnits, NSeg = (NU + SegUnits - 1) / SegUnits;
  if (const char* Dump = getenv("IDX2GPU_DUMP_SIZES"))
  { // debug: per-unit plane sizes [unit * 32 + plane] and exponents
    std::vector<uint32_t> Hs(size_t(NU) * MaxNP);
    std::vector<uint8_t> Ex(NU);
    cudaMemcpy(Hs.data(), C.DSizes, Hs.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(Ex.data(), C.DExps, NU, cudaMemcpyDeviceToHost);
    if (FILE* Fo = fopen(Dump, "wb"))
    {
      fwrite(Hs.data(), 4, Hs.size(), Fo);
      fwrite(Ex.data(), 1, Ex.size(), Fo);
      fclose(Fo);
    }
  }
  /* table sizes (count passes), payload offsets */
  const size_t TopSm = size_t(2 * NSeg) * 4 <= 48 * 1024 ? size_t(2 * NSeg) * 4 : 0; // tree in shared memory
  uint32_t* TopTree = TopSm ? nullptr : C.DTopTree;
  uint64_t Last[3];
  uint32_t LastLen[2];
  int HErr = 0;
  if (!C.DScal && cudaMalloc(&C.DScal, 64) != cudaSuccess)
    return 0;
  static const bool TailF = !(getenv("IDX2GPU_TAILF") && atoi(getenv("IDX2GPU_TAILF")) == 0);
  uint64_t* Sc = (uint64_t*)C.Pin(4096 + size_t(NCum) * 2 + NDCtx + NMCtx); // (RecordPre's model area follows)
  if (!Sc)
    return 0;
  if (C.V5 && TailF)
  { // three launches (KSegCount, KTailTop, KUnitOffsets); the scalars written straight to pinned memory
    const int NA = 3 + C.NFuDepths; // per-segment arrays: totals, symbols, step estimates, frames per depth
    if (NSeg * NA > C.SegSumCap)
    {
      cudaFree(C.DSegSum);
      C.SegSumCap = NSeg * NA;
      CK(cudaMalloc(&C.DSegSum, size_t(C.SegSumCap) * 2 * 8));
    }
    uint64_t* SegBase = C.DSegSum + size_t(NA) * NSeg;
    uint32_t* GS = (C.DNFu && C.EnsureRec()) ? C.DGS : nullptr; // (KRecordV's offsets)
    KSegCount<<<unsigned((NSeg + 3) / 4), 128, 0, S>>>(C.DSizes, C.DExps, C.DCnt, C.DCnt + NU, NU, NSeg, C.DTot, C.DSegLen,
                                                        C.DSegSum, C.DNFu, GS ? C.NFuDepths : 0);
    KTailTop<<<1, 1024, TopSm, S>>>(C.DSegLen, NSeg, TopTree, C.DSegSum, C.DTot, NU, C.DError, C.DSegOff, SegBase,
                                    C.DTopBits, C.DTotSym, C.DBaseW + NU, Sc, C.DNonEmpty, (uint32_t*)(Sc + 8),
                                    GS ? C.NFuDepths : 0, GS);
    KUnitOffsets<<<unsigned((NSeg + 3) / 4), 128, 0, S>>>(C.DTot, C.DCnt, C.DCnt + NU, NU, NSeg, SegBase, C.DUnitOff,
                                                           C.DBase, C.DBaseW, C.DNFu, GS ? C.NFuDepths : 0, GS);
    C.GSReady = GS != nullptr;
  }
  else
  {
    KUnitTotals<<<(NU + 255) / 256, 256, 0, S>>>(C.DSizes, C.DExps, NU, C.DTot);
    KSegTablesW<<<(NSeg + 3) / 4, 128, 0, S>>>(C.DExps, C.DTot, NU, NSeg, nullptr, nullptr, nullptr, C.DSegLen);
    KTopTable<<<1, 1024, TopSm, S>>>(C.DSegLen, NSeg, TopTree, nullptr, C.DTopBits);
    size_t TmpBytes = C.CubTmpBytes;
    cub::DeviceScan::ExclusiveScan(C.DCubTmp, TmpBytes, C.DSegLen, C.DSegOff, cuda::std::plus<>{}, uint64_t(0), NSeg, S);
    TmpBytes = C.CubTmpBytes;
    cub::DeviceScan::ExclusiveScan(C.DCubTmp, TmpBytes, C.DTot, C.DUnitOff, cuda::std::plus<>{}, uint64_t(0), NU, S);
    if (C.V5)
      C.CountSymbols(S);
    KScalars<<<1, 32, 0, S>>>(C.DTopBits, C.DSegOff + NSeg - 1, C.DUnitOff + NU - 1, C.DSegLen + NSeg - 1, C.DTot + NU - 1,
                              C.DError, C.V5 ? C.DTotSym : nullptr, C.DScal);
  }
  if (!(C.V5 && TailF))
  {
    cudaMemcpyAsync(Sc, C.DScal, 7 * 8, cudaMemcpyDeviceToHost, S);
    if (C.V5 && C.DNonEmpty)
      cudaMemcpyAsync(Sc + 8, C.DNonEmpty, MaxLevels * 4, cudaMemcpyDeviceToHost, S);
  }
  { /* v5 in place: the records, the histogram and the model are enqueued before the scalars are waited for (they do not
    depend on them), so the GPU keeps working while the host sets the rest up */
    static const bool PreR = !(getenv("IDX2GPU_PREREC") && atoi(getenv("IDX2GPU_PREREC")) == 0) &&
                             !(getenv("IDX2GPU_RANSV") && atoi(getenv("IDX2GPU_RANSV")) == 0) &&
                             !(getenv("IDX2GPU_INPLACE") && atoi(getenv("IDX2GPU_INPLACE")) == 0) &&
                             !(getenv("IDX2GPU_DEVTAIL") && atoi(getenv("IDX2GPU_DEVTAIL")) == 0);
    if (C.V5 && PreR)
    {
      if (!C.EvScal)
        cudaEventCreateWithFlags(&C.EvScal, cudaEventDisableTiming);
      cudaEventRecord(C.EvScal, S);
      if (!C.RecordPre(S))
        return 0;
      cudaEventSynchronize(C.EvScal);
    }
    else
      cudaStreamSynchronize(S);
  }
  if (C.V5 && C.DNonEmpty)
  { // the levels' non-empty fractions (the next Compress decides on the per-unit maxima with them)
    const uint32_t* Ne = (const uint32_t*)(Sc + 8);
    for (int L = 0; L < D.NLevels; ++L)
    {
      const level_desc& Lv = D.Levels[L];
      int NuL = 0;
      for (const chunk_desc& Cd : C.Plan.Chunks)
        if (Cd.Level == L)
          NuL += Cd.NUnits;
      C.LastFrac[L] = NuL ? double(Ne[L]) / NuL : 1.0;
      (void)Lv;
    }
    C.HaveFrac = true;
  }
  Last[0] = Sc[0];
  Last[1] = Sc[1];
  Last[2] = Sc[2];
  LastLen[0] = uint32_t(Sc[3]);
  LastLen[1] = uint32_t(Sc[4]);
  HErr = int(Sc[5]);
  if (C.V5)
    C.TotSymH = Sc[6];
  if (HErr)
  {
    C.Err = HErr == 2 ? "scratch overflow" : "more than 32 bit planes in a unit (not supported yet)";
    return 0;
  }
  Hd.TableBits = Last[0] + Last[1] + LastLen[0];
  Hd.PayloadBits = Last[2] + LastLen[1];
  Hd.TableOffset = (sizeof(stream_header) + 7) / 8 * 8;
  Hd.PayloadOffset = (Hd.TableOffset + (Hd.TableBits + 7) / 8 + 15) / 16 * 16; // 16: ANS chunk alignment
  uint64_t Carried = 0; // v5: payload bytes carried by the rANS states
  static const bool InPlace = !(getenv("IDX2GPU_INPLACE") && atoi(getenv("IDX2GPU_INPLACE")) == 0);
  if (C.V5 && InPlace)
  { /* the stored tails (all but the first bytes, which the rANS states carry) moved in place right after the tables,
    then the model and the symbols (their sizes are known after the rANS pass); the header gives every offset */
    const uint64_t Rb = (Hd.PayloadBits + 7) / 8;
    const uint64_t CarryB = uint64_t(C.ChainCount(C.TotSymH)) * 124;
    Carried = std::min<uint64_t>(CarryB, Rb);
    const uint64_t Ws = (Carried % 4 == 0) ? Carried / 4 : (Rb + 3) / 4; // words [0, Ws): the carried bytes
    if (Hd.PayloadOffset + (Rb - Carried) + 16 > C.OutCap)
    {
      C.Err = "output overflow";
      return 0;
    }
    uint32_t* W1 = (uint32_t*)(C.DOut + Hd.PayloadOffset);
    /* the stored words (all but the carried ones) moved on a side stream while the symbols are coded: KRecordV fills
    the register file, KRansEncR leaves room (IDX2GPU_MOVEOVL=0: on S) */
    static const bool MoveE = !(getenv("IDX2GPU_MOVEOVL") && atoi(getenv("IDX2GPU_MOVEOVL")) == 0);
    const bool MoveOvl = MoveE && C.MoveInit();
    cudaMemsetAsync(C.DRaw, 0, std::min<uint64_t>(C.ScratchBits / 8, CarryB + 64), S);
    KUnitEnds<<<unsigned((NU + 255) / 256), 256, 0, S>>>(C.DTot, C.DUnitOff, (uint32_t*)C.DRaw, W1, Ws, NU);
    const unsigned MvB = unsigned((int64_t(NU) * 32 + 255) / 256);
    if (MoveOvl)
    {
      CK(cudaEventRecord(C.EvMove, S));
      CK(cudaStreamWaitEvent(C.SMove, C.EvMove, 0));
      static int NSMm = 0;
      if (!NSMm)
      {
        int Dev = 0;
        cudaGetDevice(&Dev);
        cudaDeviceGetAttribute(&NSMm, cudaDevAttrMultiProcessorCount, Dev);
      }
      static const int MvPer = getenv("IDX2GPU_MOVEBLK") ? atoi(getenv("IDX2GPU_MOVEBLK")) : 4; // blocks per SM
      const unsigned MvB2 = std::min(MvB, unsigned(std::max(1, NSMm * MvPer)));
      KMoveUnits2<<<MvB2, 256, 0, C.SMove>>>(C.DScratch, C.DUnitBase, C.DTot, C.DUnitOff, (uint32_t*)C.DRaw, W1, Ws, NU, 2);
      CK(cudaEventRecord(C.EvMove, C.SMove)); // (S waits before KTailModel)
      KMoveUnits2<<<MvB, 256, 0, S>>>(C.DScratch, C.DUnitBase, C.DTot, C.DUnitOff, (uint32_t*)C.DRaw, W1, Ws, NU, 1);
    }
    else
      KMoveUnits2<<<MvB, 256, 0, S>>>(C.DScratch, C.DUnitBase, C.DTot, C.DUnitOff, (uint32_t*)C.DRaw, W1, Ws, NU);
    C.MoveJoin = MoveOvl;
    static const bool DevT = !(getenv("IDX2GPU_DEVTAIL") && atoi(getenv("IDX2GPU_DEVTAIL")) == 0);
    C.DevTail = DevT && !Hd.Lossless;
    if (!C.EncodeSymbols(S, (uint32_t*)C.DRaw))
      return 0;
    Hd.ModelOffset = (Hd.PayloadOffset + Rb - Carried + 15) / 16 * 16;
    if (C.DevTail)
    { // the sizes come from KTailModel (read at the end)
      Hd.ModelBytes = Hd.SymOffset = Hd.SymBytes = 0;
      Hd.TotalBytes = Hd.ModelOffset;
    }
    else
    {
      Hd.ModelBytes = C.Model.size();
      Hd.SymOffset = (Hd.ModelOffset + Hd.ModelBytes + 15) / 16 * 16;
      Hd.SymBytes = C.SymBytes;
      Hd.TotalBytes = (Hd.SymOffset + Hd.SymBytes + 7) / 8 * 8;
    }
  }
  else if (C.V5)
  { // the tails payload first (the rANS states start from its first bits), then the symbols
    const uint64_t Rb = (Hd.PayloadBits + 7) / 8;
    cudaMemsetAsync(C.DRaw, 0, std::min<uint64_t>(C.ScratchBits / 8, std::max<uint64_t>(Rb, uint64_t(NU) * 124) + 64), S);
    KMoveUnits<<<unsigned((int64_t(NU) * 32 + 255) / 256), 256, 0, S>>>(C.DScratch, C.DUnitBase, C.DTot, C.DUnitOff,
                                                                       (uint32_t*)C.DRaw, NU);
    if (!C.EncodeSymbols(S, (uint32_t*)C.DRaw))
      return 0;
    Carried = std::min<uint64_t>(uint64_t(C.NChains) * 124, Rb);
    Hd.ModelOffset = Hd.PayloadOffset;
    Hd.ModelBytes = C.Model.size();
    Hd.SymOffset = (Hd.ModelOffset + Hd.ModelBytes + 15) / 16 * 16;
    Hd.SymBytes = C.SymBytes;
    Hd.PayloadOffset = (Hd.SymOffset + Hd.SymBytes + 15) / 16 * 16;
  }
  if (!(C.V5 && InPlace))
    Hd.TotalBytes = (Hd.PayloadOffset + (Hd.PayloadBits + 7) / 8 - Carried + 7) / 8 * 8;
  if (Hd.TotalBytes > C.OutCap)
  {
    C.Err = "output overflow";
    return 0;
  }
  const char* AnsEnv = getenv("IDX2GPU_ANS");
  Hd.Lossless = (C.AnsOk && !(AnsEnv && atoi(AnsEnv) == 0) && !C.V5) ? 1 : 0;
  const uint64_t RawBytes = (Hd.PayloadBits + 7) / 8;
  uint8_t* PayDst = C.DOut + Hd.PayloadOffset;
  if (Hd.Lossless)
  {
    PayDst = C.DRaw;
    cudaMemsetAsync(C.DRaw, 0, (RawBytes + 7) / 8 * 8 + 8, S);
  }
  if (C.V5 && InPlace)
  { // everything but the stored tails (written in place, their last word included)
    const uint64_t PayEnd = Hd.PayloadOffset + (RawBytes - Carried);
    cudaMemsetAsync(C.DOut + Hd.TableOffset, 0, Hd.PayloadOffset - Hd.TableOffset, S);
    const uint64_t Z0 = std::max<uint64_t>(PayEnd, Hd.PayloadOffset + (RawBytes - Carried + 3) / 4 * 4);
    if (C.DevTail)
    { // up to the model (KTailModel zeroes its padding, KRansGather its segments)
      if (Hd.ModelOffset > Z0)
        cudaMemsetAsync(C.DOut + Z0, 0, Hd.ModelOffset - Z0, S);
    }
    else if (Hd.TotalBytes > Z0)
      cudaMemsetAsync(C.DOut + Z0, 0, Hd.TotalBytes - Z0, S);
  }
  else
    cudaMemsetAsync(C.DOut + Hd.TableOffset, 0, Hd.TotalBytes - Hd.TableOffset, S);
  if (C.MoveJoin)
  {
    CK(cudaStreamWaitEvent(S, C.EvMove, 0)); // the stored tails (on SMove)
    C.MoveJoin = false;
  }
  uint32_t* Tab = (uint32_t*)(C.DOut + Hd.TableOffset);
  KTopTable<<<1, 1024, TopSm, S>>>(C.DSegLen, NSeg, TopTree, Tab, C.DTopBits);
  KSegTablesW<<<(NSeg + 3) / 4, 128, 0, S>>>(C.DExps, C.DTot, NU, NSeg, Tab, C.DTopBits, C.DSegOff, C.DSegLen);
  if (!C.V5)
    KMoveUnits<<<unsigned((int64_t(NU) * 32 + 255) / 256), 256, 0, S>>>(C.DScratch, C.DUnitBase, C.DTot, C.DUnitOff,
                                                                       (uint32_t*)PayDst, NU);
  if (C.V5)
  {
    if (RawBytes > Carried && !InPlace)
      cudaMemcpyAsync(PayDst, C.DRaw + Carried, RawBytes - Carried, cudaMemcpyDeviceToDevice, S);
    if (C.DevTail)
    { // the header (its sizes patched by KTailModel), the model, the symbols; one read of the sizes at the end
      uint8_t* Hp = C.HPinUp + (C.TabBytesH + 63) / 64 * 64; // after the tables (their upload may be pending)
      memcpy(Hp, &Hd, sizeof(stream_header));
      cudaMemcpyAsync(C.DOut, Hp, sizeof(stream_header), cudaMemcpyHostToDevice, S);
      if (!C.DTail)
        CK(cudaMalloc(&C.DTail, 8 * 8));
      const int NW = C.NChains;
      uint64_t* Tl = (uint64_t*)C.Pin(64); // (KTailModel writes the sizes there too: mapped pinned memory)
      if (C.DevTab && C.EvTab)
        CK(cudaStreamWaitEvent(S, C.EvTab, 0)); // KTables (on SEnc)
      KTailModel<<<1, 1024, 0, S>>>(C.DNWords, C.DNSteps, C.DChainU, NW, C.DTabStage, C.TabBytesH, C.DOut, Hd.ModelOffset,
                                    C.OutCap, C.DSegOffB, C.DTail, int(offsetof(stream_header, TotalBytes)),
                                    int(offsetof(stream_header, ModelBytes)), int(offsetof(stream_header, SymOffset)),
                                    int(offsetof(stream_header, SymBytes)), C.DevTab ? C.DTabBytes : nullptr, Tl);
      C.GatherSymbols(C.DOut, S, C.DTail);
      cudaStreamSynchronize(S);
      if (Tl[4])
      {
        C.Err = "output overflow";
        return 0;
      }
      Hd.TotalBytes = Tl[0];
      Hd.ModelBytes = Tl[1];
      Hd.SymOffset = Tl[2];
      Hd.SymBytes = Tl[3];
    }
    else
    {
      if (Hd.ModelBytes)
        cudaMemcpyAsync(C.DOut + Hd.ModelOffset, C.PinUpModel ? C.PinUpModel : C.Model.data(), Hd.ModelBytes,
                        cudaMemcpyHostToDevice, S);
      C.GatherSymbols(C.DOut + Hd.SymOffset, S);
    }
  }
#if IDX2_GPU_NVCOMP
  if (Hd.Lossless)
  {
    uint32_t CS = C.AnsCSMin;
    while (CS < C.AnsCS && RawBytes / CS > 256)
      CS *= 2;
    if (getenv("IDX2GPU_ANS_CS"))
      CS = C.AnsCS;
    const int NC = int((RawBytes + CS - 1) / CS);
    if (NC > C.AnsNCMax || uint64_t(NC) * C.AnsSlotBytes > C.ScratchBits / 8)
    {
      C.Err = "ANS buffers too small";
      return 0;
    }
    void** PIn = C.DAnsPtrs;
    void** POut = C.DAnsPtrs + C.AnsNCMax;
    size_t* InSz = C.DAnsSz;
    size_t* OutSz = C.DAnsSz + C.AnsNCMax;
    KAnsChunks<<<(NC + 255) / 256, 256, 0, S>>>(C.DRaw, RawBytes, CS, NC, (uint8_t*)C.DScratch, C.AnsSlotBytes, PIn, InSz, POut);
    nvcompStatus_t St = nvcompBatchedANSCompressAsync((const void* const*)PIn, InSz, CS, NC, C.DAnsTemp, C.AnsTempBytes,
                                                      POut, OutSz, C.AnsCo, nullptr, S);
    if (St != nvcompSuccess)
    {
      C.Err = "nvcomp ANS compression failed";
      return 0;
    }
    std::vector<size_t> Hc(NC);
    std::vector<uint64_t> Ho(NC);
    cudaMemcpyAsync(Hc.data(), OutSz, NC * sizeof(size_t), cudaMemcpyDeviceToHost, S);
    cudaStreamSynchronize(S);
    uint64_t Off = (uint64_t(NC) * 4 + 15) / 16 * 16;
    for (int I = 0; I < NC; ++I)
    {
      Ho[I] = Off;
      Off += (Hc[I] + 15) / 16 * 16;
    }
    Hd.AnsChunks = uint64_t(NC);
    Hd.AnsChunkBytes = CS;
    Hd.TotalBytes = (Hd.PayloadOffset + Off + 7) / 8 * 8;
    if (Hd.TotalBytes > C.OutCap)
    {
      C.Err = "output overflow";
      return 0;
    }
    cudaMemcpyAsync(C.DAnsOff, Ho.data(), NC * 8, cudaMemcpyHostToDevice, S);
    KAnsGather<<<NC, 256, 0, S>>>(POut, OutSz, C.DAnsOff, C.DOut + Hd.PayloadOffset, (uint32_t*)(C.DOut + Hd.PayloadOffset));
  }
#endif
  if (C.V5 && C.DevTail)
    ; // (uploaded before KTailModel)
  else if (C.V5 && C.PinUpModel)
  { // the header from the pinned upload buffer (after the model bytes)
    uint8_t* Hp = C.PinUpModel + (Hd.ModelBytes + 15) / 16 * 16;
    memcpy(Hp, &Hd, sizeof(stream_header));
    cudaMemcpyAsync(C.DOut, Hp, sizeof(stream_header), cudaMemcpyHostToDevice, S);
  }
  else
    cudaMemcpyAsync(C.DOut, &Hd, sizeof(stream_header), cudaMemcpyHostToDevice, S);
  cudaStreamSynchronize(S);
  C.PinUpModel = nullptr;
  cudaError_t E = cudaGetLastError();
  if (E != cudaSuccess)
  {
    C.Err = cudaGetErrorString(E);
    return 0;
  }
  snprintf(C.StatsBuf, sizeof(C.StatsBuf), "v%u units %d chunks %d f32tform %d std %.6g center %.6g tol/std 2^%.2f sep %d/%d levels %d header %llu tables %llu model %llu symbols %llu (%d chains) payload %llu bytes (stored %llu, ans %d)",
           Hd.Version, D.NUnits, D.NChunks, Hd.F32Transform, C.Std, Hd.Center, std::log2(Hd.Tolerance / std::max(C.Std, 1e-300)),
           D.SepAxes, D.SepPasses, D.NLevels, (unsigned long long)Hd.TableOffset,
           (unsigned long long)((Hd.TableBits + 7) / 8), (unsigned long long)Hd.ModelBytes, (unsigned long long)Hd.SymBytes,
           C.V5 ? C.NChains : 0, (unsigned long long)((Hd.PayloadBits + 7) / 8),
           (unsigned long long)(Hd.TotalBytes - Hd.PayloadOffset), Hd.Lossless);
  *DOut = C.DOut;
  return size_t(Hd.TotalBytes);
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
  if (!C.SetupPlan(Hd.Dims, Hd.F64Input != 0, Hd.SepAxes, Hd.NLevels, Hd.Version == 6 ? Hd.Reserved6[1] : 0))
    return false;
  C.Hdr = Hd;
  const plan_desc& D = C.Plan.Desc;
  const int NU = D.NUnits, NSeg = (NU + SegUnits - 1) / SegUnits;
  if (Hd.Version == 5)
  {
    std::vector<uint8_t> M(Hd.ModelBytes);
    if (Hd.ModelBytes && cudaMemcpy(M.data(), DComp + Hd.ModelOffset, Hd.ModelBytes, cudaMemcpyDeviceToHost) != cudaSuccess)
      return false;
    if (!C.ParseModel(M, S))
      return false;
  }
  else if (Hd.Version == 6)
  { /* the model bytes to the host now, parsed below while the unit tables decode */
    if (uint32_t(Hd.Reserved6[0]) != ((Hd.Flags & 2) ? dset::PriorHash : v6::PriorHash))
    {
      C.Err = "v6 stream coded with another default model";
      return false;
    }
    if (!C.CopyModel6(DComp + Hd.ModelOffset, size_t(Hd.ModelBytes), S))
      return false;
  }
  else if (Hd.Version != 4)
  {
    C.Err = "unsupported stream version";
    return false;
  }
  const uint32_t* Tab = (const uint32_t*)(DComp + Hd.TableOffset);
  if (Hd.Lossless)
  {
#if IDX2_GPU_NVCOMP
    const int NC = int(Hd.AnsChunks);
    const uint64_t RawBytes = (Hd.PayloadBits + 7) / 8;
    if (!C.AnsOk || NC > C.AnsNCMax || Hd.AnsChunkBytes > C.AnsCS || Hd.AnsChunkBytes < C.AnsCSMin)
    {
      C.Err = "ANS stream not supported by this build";
      return false;
    }
    const void** PIn = (const void**)C.DAnsPtrs;
    void** POut = C.DAnsPtrs + C.AnsNCMax;
    size_t* InSz = C.DAnsSz;
    size_t* Cap = C.DAnsSz + C.AnsNCMax;
    size_t* Act = C.DAnsSz + 2 * C.AnsNCMax;
    KAnsDecChunks<<<1, 1, 0, S>>>(DComp + Hd.PayloadOffset, NC, RawBytes, Hd.AnsChunkBytes, C.DRaw, PIn, InSz, Cap, POut);
    nvcompBatchedANSDecompressOpts_t Do = nvcompBatchedANSDecompressDefaultOpts;
    if (nvcompBatchedANSDecompressAsync(PIn, InSz, Cap, Act, NC, C.DAnsTemp, C.AnsTempBytes, POut, Do, (nvcompStatus_t*)C.DAnsStatus, S) !=
        nvcompSuccess)
    {
      C.Err = "nvcomp ANS decompression failed";
      return false;
    }
#else
    C.Err = "built without nvCOMP";
    return false;
#endif
  }
  {
    const size_t TopSm = size_t(2 * NSeg) * 4 <= 48 * 1024 ? size_t(2 * NSeg) * 4 : 0;
    const int TabWords = int((Hd.TableBits + 31) / 32) + 2;
    const bool Stage = TopSm && TopSm + size_t(TabWords) * 4 <= 96 * 1024;
    const size_t Sm = Stage ? TopSm + size_t(TabWords) * 4 : TopSm;
    if (Sm > 48 * 1024)
      CK(cudaFuncSetAttribute(KTopTableDec, cudaFuncAttributeMaxDynamicSharedMemorySize, int(Sm)));
    KTopTableDec<<<1, 256, Sm, S>>>(Tab, NSeg, TopSm ? nullptr : C.DTopTree, C.DSegLen, C.DTopBits, Stage ? TabWords : 0);
  }
  size_t TmpBytes = C.CubTmpBytes;
  cub::DeviceScan::ExclusiveScan(C.DCubTmp, TmpBytes, C.DSegLen, C.DSegOff, cuda::std::plus<>{}, uint64_t(0), NSeg, S);
  KSegTablesDec<<<(NSeg + 127) / 128, 128, 0, S>>>(Tab, C.DTopBits, C.DSegOff, NU, NSeg, C.DExps, C.DTot);
  TmpBytes = C.CubTmpBytes;
  cub::DeviceScan::ExclusiveScan(C.DCubTmp, TmpBytes, C.DTot, C.DUnitOff, cuda::std::plus<>{}, uint64_t(0), NU, S);
  if (Hd.Version == 6)
  { // (the unit tables are decoding on S meanwhile)
    if (cudaEventSynchronize(C.EvM6) != cudaSuccess || !C.ParseModel6(C.HPinM6, size_t(Hd.ModelBytes), S))
      return false;
  }
  bool Ok = Hd.F32Transform ? C.DecodeT<float>(DOut, DComp, S)
          : C.UseDf64(getenv("IDX2GPU_DF64D")) ? C.DecodeT<df64>(DOut, DComp, S)
                             : C.DecodeT<double>(DOut, DComp, S);
  return Ok;
}

} // namespace idx2gpu
