/* idx2 v1.1 GPU codec (see idx2Gpu.h). Layout and arithmetic follow the CPU code:
- lifting: idx2BrickCoder.cpp (StepRow, ExtLeft/ExtRight order 2, ScaleStep, ForwardBrickLiftT, SeparableLiftT)
- coder: EncodeSubbandTree / DecodeSubbandTree (same nodes, same bits, same implied bits), bits of a plane
  reordered: [refinement][depth 1 pass 1][depth 1 pass 2]...[leaf pass 1][leaf pass 2][signs]. Pass 1 holds
  the significance bits of the active nodes that cannot be implied, pass 2 those of the last children of
  newly significant parents that are not implied (some earlier sibling became significant).
Compressed buffer: [header][exponent per unit (u8)][size width per (chunk, plane) (u8)][packed sizes]
[payload: the (chunk, plane, unit) streams concatenated bit-exactly]. */

#include "idx2Gpu.h"
#include "idx2GpuTypes.h"

#include <cub/cub.cuh>
#include <cuda/functional>
#include <cuda/std/functional>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace idx2gpu
{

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

/* Lines: line l = (i, j) with i = l % Ni, j = l / Ni starts at Base + i * Si + j * Sj; its samples are Sa
apart. Mode 0: natural order; 1 (forward separable): stored in Mallat order (even samples first);
2 (inverse separable): loaded from Mallat order. XMajor: consecutive positions are contiguous in memory
(the load/store loops run along positions); otherwise consecutive lines are contiguous. */
template <typename Real> __global__ void
KLift(Real* Base, int N, int64_t Sa, int Ni, int64_t Si, int64_t Sj, int64_t NLines, int NL, int Forward,
      int Mode, int XMajor)
{
  extern __shared__ unsigned char SmemRaw[];
  Real* Sh = (Real*)SmemRaw;
  const int NLp = NL + 1;
  const int64_t L0 = int64_t(blockIdx.x) * NL;
  const int Nl = int(min(int64_t(NL), NLines - L0));
  const int H = (N + 1) / 2;
  for (int Idx = threadIdx.x; Idx < Nl * N; Idx += blockDim.x)
  {
    int Li, P;
    if (XMajor) { Li = Idx / N; P = Idx % N; }
    else { Li = Idx % Nl; P = Idx / Nl; }
    int64_t L = L0 + Li;
    const Real* Src = Base + (L % Ni) * Si + (L / Ni) * Sj;
    int Q = (Mode == 2) ? ((P & 1) ? H + (P >> 1) : (P >> 1)) : P;
    Sh[P * NLp + Li] = Src[Q * Sa];
  }
  __syncthreads();
  if (Forward)
  {
    LiftStepSh(Sh, N, Nl, NLp, 1, Real(Alpha97));
    LiftStepSh(Sh, N, Nl, NLp, 0, Real(Beta97));
    LiftStepSh(Sh, N, Nl, NLp, 1, Real(Gamma97));
    LiftStepSh(Sh, N, Nl, NLp, 0, Real(Delta97));
    ScaleSh(Sh, N, Nl, NLp, Real(1.0 / K97), Real(K97));
  }
  else
  {
    ScaleSh(Sh, N, Nl, NLp, Real(K97), Real(1.0 / K97));
    LiftStepSh(Sh, N, Nl, NLp, 0, Real(-Delta97));
    LiftStepSh(Sh, N, Nl, NLp, 1, Real(-Gamma97));
    LiftStepSh(Sh, N, Nl, NLp, 0, Real(-Beta97));
    LiftStepSh(Sh, N, Nl, NLp, 1, Real(-Alpha97));
  }
  for (int Idx = threadIdx.x; Idx < Nl * N; Idx += blockDim.x)
  {
    int Li, P;
    if (XMajor) { Li = Idx / N; P = Idx % N; }
    else { Li = Idx % Nl; P = Idx / Nl; }
    int64_t L = L0 + Li;
    Real* Dst = Base + (L % Ni) * Si + (L / Ni) * Sj;
    int Q = (Mode == 1) ? ((P & 1) ? H + (P >> 1) : (P >> 1)) : P;
    Dst[Q * Sa] = Sh[P * NLp + Li];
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
KConvert(To* Dst, const Ti* Src, int64_t N)
{
  for (int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; I < N; I += int64_t(gridDim.x) * blockDim.x)
    Dst[I] = To(Src[I]);
}


/* ------------------------------------------------------------------------------------------------
Coder
------------------------------------------------------------------------------------------------ */

struct coder_tables
{
  const subband_desc* Subbands;
  const tree_desc* Trees;
  const uint32_t* LeafPos;
  const chunk_desc* Chunks;
  const double* Weights;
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
    int V = Valid <= S.From[A] ? 0 : min(S.Dims[A], (Valid - S.From[A] + S.Strd[A] - 1) / S.Strd[A]);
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
struct coder_smem
{
  uint32_t* Mags;    // transposed: leaf (t, k) at [k * BS + t]
  int8_t* Sig;       // significance plane of the internal nodes (NodeBase indexed, depths < Height)
  uint8_t* Flag;     // per internal node: some non-last child became significant at this plane
  int* WarpSums;     // [MaxSeg][32]
  int* SegBase;      // [MaxSeg + 1]
};

__device__ __forceinline__ void
CoderSmem(unsigned char* Raw, int BS, int MaxLeaves, int MaxInternal, coder_smem* S)
{
  size_t Off = 0;
  S->Mags = (uint32_t*)(Raw + Off);
  Off += size_t(BS) * MaxLPT * 4;
  S->WarpSums = (int*)(Raw + Off);
  Off += size_t(MaxSeg) * 32 * 4;
  S->SegBase = (int*)(Raw + Off);
  Off += size_t(MaxSeg + 1) * 4;
  S->Sig = (int8_t*)(Raw + Off);
  Off += size_t(MaxInternal + 1);
  S->Flag = (uint8_t*)(Raw + Off);
}

static size_t
CoderSmemBytes(int BS, int MaxInternal)
{
  return size_t(BS) * MaxLPT * 4 + size_t(MaxSeg) * 32 * 4 + size_t(MaxSeg + 1) * 4 + 2 * size_t(MaxInternal + 1) + 16;
}

/* Exclusive block scan of NS counters per thread. Out[s] = offset of this thread's bits in segment s,
counted from the start of the plane stream (segments are consecutive). Returns the total. */
__device__ __forceinline__ int
BlockScanSegs(const int* C, int NS, int* Out, coder_smem& Sm)
{
  const int Lane = threadIdx.x & 31, Warp = threadIdx.x >> 5, NW = (blockDim.x + 31) >> 5;
  int Incl[MaxSeg];
#pragma unroll
  for (int S = 0; S < MaxSeg; ++S)
  {
    if (S >= NS)
      break;
    int V = C[S];
#pragma unroll
    for (int D = 1; D < 32; D <<= 1)
    {
      int U = __shfl_up_sync(0xFFFFFFFFu, V, D);
      if (Lane >= D)
        V += U;
    }
    Incl[S] = V;
    if (Lane == 31)
      Sm.WarpSums[S * 32 + Warp] = V;
  }
  __syncthreads();
  if (threadIdx.x == 0)
  {
    int Acc = 0;
    for (int S = 0; S < NS; ++S)
    {
      Sm.SegBase[S] = Acc;
      for (int W = 0; W < NW; ++W)
      {
        int V = Sm.WarpSums[S * 32 + W];
        Sm.WarpSums[S * 32 + W] = Acc;
        Acc += V;
      }
    }
    Sm.SegBase[NS] = Acc;
  }
  __syncthreads();
  for (int S = 0; S < NS; ++S)
    Out[S] = Sm.WarpSums[S * 32 + Warp] + Incl[S] - C[S];
  int Total = Sm.SegBase[NS];
  __syncthreads();
  return Total;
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

struct enc_out
{
  uint8_t* Exps;         // per unit: 0 = empty, else Top - Cut + 1
  uint32_t* Sizes;       // [unit * MaxNP + p] bits of plane Cut + p
  uint64_t* UnitBase;    // bit offset of the unit's streams in the scratch
  uint32_t* Scratch;
  uint64_t* Cursor;
  uint64_t ScratchBits;
  int* Error;
};

/* Ownership: thread t owns the leaves [t * KH, (t + 1) * KH) and the nodes [t * Kd, (t + 1) * Kd) of
depth d (Kd = ceil(Nd / BS)), so that each segment's bits come out in node order. */
template <typename Real> __global__ void
KEncode(const Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, enc_out Out)
{
  extern __shared__ unsigned char SmemRaw[];
  const int BS = blockDim.x, Tid = threadIdx.x;
  const int Sub = blockIdx.x % La.NSub, Bk = blockIdx.x / La.NSub;
  unit_geo G;
  UnitGeo(Tb, La, Bk, Sub, &G);
  const tree_desc& T = *G.T;
  const int NLeaves = T.NLeaves, H = T.Height;
  const int KH = (NLeaves + BS - 1) / BS;
  coder_smem Sm;
  CoderSmem(SmemRaw, BS, NLeaves, T.NodeBase[H], &Sm);
  __shared__ double WarpMax[32];

  /* gather, weight, max */
  double V[MaxLPT];
  uint16_t Valid = 0;
  double MaxAbs = 0;
#pragma unroll
  for (int K = 0; K < MaxLPT; ++K)
  {
    V[K] = 0;
    int I = Tid * KH + K;
    if (K < KH && I < NLeaves)
    {
      uint32_t Pos = __ldg(&G.LeafPos[I]);
      if (G.Full || LeafValid(G, Pos))
      {
        int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
        double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
        V[K] = W * double(A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz]);
        MaxAbs = fmax(MaxAbs, fabs(V[K]));
        Valid |= uint16_t(1u << K);
      }
    }
  }
  for (int D = 16; D > 0; D >>= 1)
    MaxAbs = fmax(MaxAbs, __shfl_xor_sync(0xFFFFFFFFu, MaxAbs, D));
  if ((Tid & 31) == 0)
    WarpMax[Tid >> 5] = MaxAbs;
  __syncthreads();
  if (Tid == 0)
  {
    double M = 0;
    for (int W = 0; W < (BS + 31) / 32; ++W)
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
      for (int P = 0; P < MaxNP; ++P)
        Out.Sizes[int64_t(G.Unit) * MaxNP + P] = 0;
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
  /* quantize (as the CPU: u64(i64(|v| * 2^-CutAbs + Rounding))) */
  const double Scale = ldexp(1.0, -CutAbs);
  uint32_t M[MaxLPT];
  uint16_t Neg = 0;
#pragma unroll
  for (int K = 0; K < MaxLPT; ++K)
  {
    M[K] = 0;
    if (K < KH)
    {
      M[K] = uint32_t(int64_t(fabs(V[K]) * Scale + Rounding));
      if (V[K] < 0)
        Neg |= uint16_t(1u << K);
      Sm.Mags[K * BS + Tid] = M[K];
    }
  }
  __syncthreads();

  /* significance planes of the internal nodes (max of the children) */
  for (int Dp = H - 1; Dp >= 0; --Dp)
  {
    int Nd = NLeaves / T.NodeLeaves[Dp], Nc = T.NChildren[Dp];
    for (int J = Tid; J < Nd; J += BS)
    {
      int S = -1;
      for (int C = 0; C < Nc; ++C)
      {
        int Ch = J * Nc + C;
        int Cs;
        if (Dp + 1 == H)
          Cs = Msb32(Sm.Mags[(Ch % KH) * BS + Ch / KH]);
        else
          Cs = Sm.Sig[T.NodeBase[Dp + 1] + Ch];
        S = max(S, Cs);
      }
      Sm.Sig[T.NodeBase[Dp] + J] = int8_t(S);
    }
    __syncthreads();
  }

  /* per-thread flags that do not depend on the plane */
  uint16_t LastLeaf = 0;
  if (H > 0)
  {
#pragma unroll
    for (int K = 0; K < MaxLPT; ++K)
    {
      int I = Tid * KH + K;
      if (K < KH && I < NLeaves && ((Valid >> K) & 1) && IsLastChild(G, H, I))
        LastLeaf |= uint16_t(1u << K);
    }
  }
  const int NS = 2 * H + 2;
  const int NInternal = T.NodeBase[H];

  /* two passes over the planes: count (sizes, reserve), then emit */
  uint64_t UBase = 0;
  for (int Pass = 0; Pass < 2; ++Pass)
  {
    uint64_t PlaneOff = 0; // bit offset of the current plane stream in the unit's region
    for (int B = P; B >= 0; --B)
    {
      /* flags: a non-last child became significant at B -> its parent's pass-2 child needs a bit */
      for (int J = Tid; J < NInternal; J += BS)
        Sm.Flag[J] = 0;
      __syncthreads();
      for (int Dp = 1; Dp <= H; ++Dp)
      {
        int Nd = NLeaves / T.NodeLeaves[Dp], Ncp = T.NChildren[Dp - 1];
        for (int J = Tid; J < Nd; J += BS)
        {
          int S = (Dp == H) ? Msb32(Sm.Mags[(J % KH) * BS + J / KH]) : Sm.Sig[T.NodeBase[Dp] + J];
          if (S == B && NodeExists(G, Dp, J) && !IsLastChild(G, Dp, J))
            Sm.Flag[T.NodeBase[Dp - 1] + J / Ncp] = 1;
        }
      }
      __syncthreads();
      int Cnt[MaxSeg];
      uint32_t Run[MaxSeg];
#pragma unroll
      for (int S = 0; S < MaxSeg; ++S)
      {
        Cnt[S] = 0;
        Run[S] = 0;
      }
      auto Add = [&](int S, uint32_t Bit) {
        Run[S] |= Bit << Cnt[S];
        ++Cnt[S];
      };
      /* internal depths 1 .. H - 1 */
      for (int Dp = 1; Dp < H; ++Dp)
      {
        int Nd = NLeaves / T.NodeLeaves[Dp], Kd = (Nd + BS - 1) / BS, Ncp = T.NChildren[Dp - 1];
        for (int J = Tid * Kd; J < min(Nd, (Tid + 1) * Kd); ++J)
        {
          if (!NodeExists(G, Dp, J))
            continue;
          int Pn = T.NodeBase[Dp - 1] + J / Ncp;
          int Ps = Sm.Sig[Pn], S = Sm.Sig[T.NodeBase[Dp] + J];
          if (Ps < B || S > B)
            continue;
          bool Cand = Ps == B && IsLastChild(G, Dp, J);
          if (!Cand)
            Add(1 + 2 * (Dp - 1), S == B);
          else if (Sm.Flag[Pn])
            Add(2 + 2 * (Dp - 1), S == B);
        }
      }
      /* leaves */
      if (H > 0)
      {
        int Ncp = T.NChildren[H - 1];
#pragma unroll
        for (int K = 0; K < MaxLPT; ++K)
        {
          int I = Tid * KH + K;
          if (K >= KH || I >= NLeaves || !((Valid >> K) & 1))
            continue;
          int S = Msb32(M[K]);
          if (S > B)
          {
            Add(0, (M[K] >> B) & 1);
            continue;
          }
          int Pn = T.NodeBase[H - 1] + I / Ncp;
          int Ps = Sm.Sig[Pn];
          if (Ps < B)
            continue;
          bool Cand = Ps == B && ((LastLeaf >> K) & 1);
          if (!Cand)
            Add(1 + 2 * (H - 1), S == B);
          else if (Sm.Flag[Pn])
            Add(2 + 2 * (H - 1), S == B);
          if (S == B)
            Add(NS - 1, (Neg >> K) & 1);
        }
      }
      else
      { // a single coefficient: significant at P (implied), sign, then refinement
        if (Tid == 0)
        {
          if (B < P)
            Add(0, (M[0] >> B) & 1);
          else
            Add(NS - 1, Neg & 1);
        }
      }
      int Off[MaxSeg];
      int Total = BlockScanSegs(Cnt, NS, Off, Sm);
      if (Pass == 1)
      {
        for (int S = 0; S < NS; ++S)
          PutRun(Out.Scratch, UBase + PlaneOff + Off[S], Run[S], Cnt[S]);
      }
      else if (Tid == 0)
        Out.Sizes[int64_t(G.Unit) * MaxNP + (B + CutAbs - Cut)] = uint32_t(Total);
      PlaneOff += uint64_t(Total);
    }
    if (Pass == 0)
    {
      __shared__ uint64_t SBase;
      if (Tid == 0)
      {
        SBase = atomicAdd((unsigned long long*)Out.Cursor, (unsigned long long)PlaneOff);
        if (SBase + PlaneOff > Out.ScratchBits)
          atomicExch(Out.Error, 2);
        Out.UnitBase[G.Unit] = SBase;
        Out.Exps[G.Unit] = uint8_t(TopAbs - Cut + 1);
        for (int Pl = P + 1; Pl < MaxNP; ++Pl)
          Out.Sizes[int64_t(G.Unit) * MaxNP + Pl] = 0;
      }
      __syncthreads();
      UBase = SBase;
      if (UBase + PlaneOff > Out.ScratchBits)
        return;
    }
  }
}


struct dec_in
{
  const uint8_t* Exps;
  const uint64_t* Offsets;   // [(chunk, plane, unit) flattened] bit offset of the stream in the payload
  const uint32_t* Payload;
  int NP;
  double RecOffset;
};

template <typename Real> __global__ void
KDecode(Real* A, coder_tables Tb, level_args La, int Cut, double Rounding, dec_in In)
{
  extern __shared__ unsigned char SmemRaw[];
  const int BS = blockDim.x, Tid = threadIdx.x;
  const int Sub = blockIdx.x % La.NSub, Bk = blockIdx.x / La.NSub;
  unit_geo G;
  UnitGeo(Tb, La, Bk, Sub, &G);
  const int E = In.Exps[G.Unit];
  if (E == 0)
    return;
  const tree_desc& T = *G.T;
  const int NLeaves = T.NLeaves, H = T.Height;
  const int KH = (NLeaves + BS - 1) / BS;
  coder_smem Sm;
  CoderSmem(SmemRaw, BS, NLeaves, T.NodeBase[H], &Sm);
  const int TopAbs = Cut + E - 1, CutAbs = Cut, P = TopAbs - CutAbs;
  const int NInternal = T.NodeBase[H];
  for (int J = Tid; J < NInternal; J += BS)
    Sm.Sig[J] = -1;
  uint16_t Valid = 0, LastLeaf = 0;
  uint32_t M[MaxLPT];
#pragma unroll
  for (int K = 0; K < MaxLPT; ++K)
  {
    M[K] = 0;
    int I = Tid * KH + K;
    if (K < KH && I < NLeaves)
    {
      uint32_t Pos = __ldg(&G.LeafPos[I]);
      if (G.Full || LeafValid(G, Pos))
      {
        Valid |= uint16_t(1u << K);
        if (H > 0 && IsLastChild(G, H, I))
          LastLeaf |= uint16_t(1u << K);
      }
    }
  }
  __syncthreads();
  if (H > 0 && Tid == 0)
    Sm.Sig[0] = int8_t(P);
  if (H == 0 && Tid == 0)
    M[0] = 1u << P;
  uint16_t Neg = 0;
  const int NS = 2 * H + 2;
  const int64_t C0 = Tb.Chunks[G.Chunk].UnitBase, NU = Tb.Chunks[G.Chunk].NUnits;
  for (int B = P; B >= 0; --B)
  {
    const int Pl = B + CutAbs - Cut;
    const uint64_t SOff = In.Offsets[C0 * In.NP + int64_t(Pl) * NU + (G.Unit - C0)];
    uint64_t Seg = SOff; // start of the current segment
    for (int J = Tid; J < NInternal; J += BS)
      Sm.Flag[J] = 0;
    __syncthreads();
    int Cnt[MaxSeg], Off[MaxSeg];
    /* refinement */
    {
      int C = 0;
#pragma unroll
      for (int K = 0; K < MaxLPT; ++K)
        if (K < KH && (M[K] >> (B + 1)))
          ++C;
      Cnt[0] = C;
      int Tot = BlockScanSegs(Cnt, 1, Off, Sm);
      uint32_t R = GetRun(In.Payload, Seg + Off[0], C);
      int N = 0;
#pragma unroll
      for (int K = 0; K < MaxLPT; ++K)
        if (K < KH && (M[K] >> (B + 1)))
        {
          M[K] |= ((R >> N) & 1u) << B;
          ++N;
        }
      Seg += uint64_t(Tot);
    }
    for (int Dp = 1; Dp <= H; ++Dp)
    {
      const int Nd = NLeaves / T.NodeLeaves[Dp], Kd = (Nd + BS - 1) / BS, Ncp = T.NChildren[Dp - 1];
      const bool Leaf = Dp == H;
      for (int Ps2 = 0; Ps2 < 2; ++Ps2)
      {
        /* pass 1: active non-candidates; pass 2: candidates of parents with an earlier significant child
        (the others are implied) */
        int C = 0;
        if (Leaf)
        {
#pragma unroll
          for (int K = 0; K < MaxLPT; ++K)
          {
            int I = Tid * KH + K;
            if (K >= KH || I >= NLeaves || !((Valid >> K) & 1) || (M[K] >> (B + 1)))
              continue;
            if (Ps2 == 1 && M[K])
              continue; // already decided in pass 1 (only candidates reach pass 2)
            int Pn = T.NodeBase[H - 1] + I / Ncp;
            int PsV = Sm.Sig[Pn];
            if (PsV < B)
              continue;
            bool Cand = PsV == B && ((LastLeaf >> K) & 1);
            if (Ps2 == 0 ? !Cand : (Cand && Sm.Flag[Pn]))
              ++C;
          }
        }
        else
        {
          for (int J = Tid * Kd; J < min(Nd, (Tid + 1) * Kd); ++J)
          {
            if (!NodeExists(G, Dp, J))
              continue;
            int Pn = T.NodeBase[Dp - 1] + J / Ncp;
            int PsV = Sm.Sig[Pn], S = Sm.Sig[T.NodeBase[Dp] + J];
            if (PsV < B || S > B || (Ps2 == 1 && S == B))
              continue;
            bool Cand = PsV == B && IsLastChild(G, Dp, J);
            if (Ps2 == 0 ? !Cand : (Cand && Sm.Flag[Pn]))
              ++C;
          }
        }
        Cnt[0] = C;
        int Tot = BlockScanSegs(Cnt, 1, Off, Sm);
        uint32_t R = GetRun(In.Payload, Seg + Off[0], C);
        int N = 0;
        if (Leaf)
        {
#pragma unroll
          for (int K = 0; K < MaxLPT; ++K)
          {
            int I = Tid * KH + K;
            if (K >= KH || I >= NLeaves || !((Valid >> K) & 1) || (M[K] >> (B + 1)))
              continue;
            if (Ps2 == 1 && M[K])
              continue;
            int Pn = T.NodeBase[H - 1] + I / Ncp;
            int PsV = Sm.Sig[Pn];
            if (PsV < B)
              continue;
            bool Cand = PsV == B && ((LastLeaf >> K) & 1);
            bool Bit;
            if (Ps2 == 0)
            {
              if (Cand)
                continue;
              Bit = (R >> N++) & 1u;
              if (Bit)
                Sm.Flag[Pn] = 1;
            }
            else
            {
              if (!Cand)
                continue;
              Bit = Sm.Flag[Pn] ? ((R >> N++) & 1u) : true;
            }
            if (Bit)
              M[K] |= 1u << B;
          }
        }
        else
        {
          for (int J = Tid * Kd; J < min(Nd, (Tid + 1) * Kd); ++J)
          {
            if (!NodeExists(G, Dp, J))
              continue;
            int Pn = T.NodeBase[Dp - 1] + J / Ncp;
            int PsV = Sm.Sig[Pn], S = Sm.Sig[T.NodeBase[Dp] + J];
            if (PsV < B || S > B || (Ps2 == 1 && S == B))
              continue;
            bool Cand = PsV == B && IsLastChild(G, Dp, J);
            bool Bit;
            if (Ps2 == 0)
            {
              if (Cand)
                continue;
              Bit = (R >> N++) & 1u;
              if (Bit)
                Sm.Flag[Pn] = 1;
            }
            else
            {
              if (!Cand)
                continue;
              Bit = Sm.Flag[Pn] ? ((R >> N++) & 1u) : true;
            }
            if (Bit)
              Sm.Sig[T.NodeBase[Dp] + J] = int8_t(B);
          }
        }
        __syncthreads();
        Seg += uint64_t(Tot);
      }
    }
    /* signs of the newly significant leaves */
    {
      int C = 0;
#pragma unroll
      for (int K = 0; K < MaxLPT; ++K)
        if (K < KH && (M[K] >> B) == 1u)
          ++C;
      Cnt[0] = C;
      int Tot = BlockScanSegs(Cnt, 1, Off, Sm);
      uint32_t R = GetRun(In.Payload, Seg + Off[0], C);
      int N = 0;
#pragma unroll
      for (int K = 0; K < MaxLPT; ++K)
        if (K < KH && (M[K] >> B) == 1u)
        {
          if ((R >> N) & 1u)
            Neg |= uint16_t(1u << K);
          ++N;
        }
      Seg += uint64_t(Tot);
    }
    (void)NS;
  }
  /* dequantize and scatter (as DecodeSubbandTree + the scatter of DecodeSubbandV11, Low = 0) */
  const double Scale = ldexp(1.0, CutAbs);
  const double Bias = In.RecOffset - Rounding;
#pragma unroll
  for (int K = 0; K < MaxLPT; ++K)
  {
    int I = Tid * KH + K;
    if (K >= KH || I >= NLeaves || !((Valid >> K) & 1) || M[K] == 0)
      continue;
    uint32_t Pos = __ldg(&G.LeafPos[I]);
    int X = Pos & 0x3FF, Y = (Pos >> 10) & 0x3FF, Z = (Pos >> 20) & 0x3FF;
    double Vv = (double(M[K]) + Bias) * Scale;
    if ((Neg >> K) & 1)
      Vv = -Vv;
    double W = (__ldg(&G.Wx[X * G.Stx]) * __ldg(&G.Wy[Y * G.Sty])) * __ldg(&G.Wz[Z * G.Stz]);
    A[G.Base + X * G.Sx + Y * G.Sy + Z * G.Sz] = Real(Vv / W);
  }
}


/* ------------------------------------------------------------------------------------------------
Container kernels
------------------------------------------------------------------------------------------------ */

/* Dense (chunk, plane, unit) array of stream sizes, and per (chunk, plane) max size */
__global__ void
KFlattenSizes(const uint32_t* Sizes, const chunk_desc* Chunks, int NChunks, int NP, uint32_t* Flat, uint32_t* MaxSize)
{
  const int Cp = blockIdx.x; // chunk * NP + plane
  const int C = Cp / NP, Pl = Cp % NP;
  const chunk_desc Cd = Chunks[C];
  uint32_t Mx = 0;
  for (int U = threadIdx.x; U < Cd.NUnits; U += blockDim.x)
  {
    uint32_t S = Sizes[int64_t(Cd.UnitBase + U) * MaxNP + Pl];
    Flat[int64_t(Cd.UnitBase) * NP + int64_t(Pl) * Cd.NUnits + U] = S;
    Mx = max(Mx, S);
  }
  typedef cub::BlockReduce<uint32_t, 256> reduce_t;
  __shared__ typename reduce_t::TempStorage Tmp;
  uint32_t R = reduce_t(Tmp).Reduce(Mx, cuda::maximum<>{});
  if (threadIdx.x == 0)
    MaxSize[Cp] = R;
}

__global__ void
KWidths(const uint32_t* MaxSize, const chunk_desc* Chunks, int NCp, int NP, uint8_t* Widths, uint64_t* TableBits)
{
  for (int Cp = blockIdx.x * blockDim.x + threadIdx.x; Cp < NCp; Cp += gridDim.x * blockDim.x)
  {
    uint32_t M = MaxSize[Cp];
    int W = M ? 32 - __clz(M) : 0;
    Widths[Cp] = uint8_t(W);
    TableBits[Cp] = uint64_t(W) * Chunks[Cp / NP].NUnits;
  }
}

__global__ void
KTableBitsFromWidths(const uint8_t* Widths, const chunk_desc* Chunks, int NCp, int NP, uint64_t* TableBits)
{
  for (int Cp = blockIdx.x * blockDim.x + threadIdx.x; Cp < NCp; Cp += gridDim.x * blockDim.x)
    TableBits[Cp] = uint64_t(Widths[Cp]) * Chunks[Cp / NP].NUnits;
}

__global__ void
KPackSizes(const uint32_t* Flat, const uint8_t* Widths, const uint64_t* TableOff, const chunk_desc* Chunks, int NChunks,
           int NP, uint32_t* Table)
{
  const int Cp = blockIdx.x;
  const int C = Cp / NP, Pl = Cp % NP;
  const int W = Widths[Cp];
  if (W == 0)
    return;
  const chunk_desc Cd = Chunks[C];
  for (int U = threadIdx.x; U < Cd.NUnits; U += blockDim.x)
    PutRun(Table, TableOff[Cp] + uint64_t(U) * W, Flat[int64_t(Cd.UnitBase) * NP + int64_t(Pl) * Cd.NUnits + U], W);
}

__global__ void
KUnpackSizes(const uint32_t* Table, const uint8_t* Widths, const uint64_t* TableOff, const chunk_desc* Chunks, int NChunks,
             int NP, uint32_t* Flat)
{
  const int Cp = blockIdx.x;
  const int C = Cp / NP, Pl = Cp % NP;
  const int W = Widths[Cp];
  const chunk_desc Cd = Chunks[C];
  for (int U = threadIdx.x; U < Cd.NUnits; U += blockDim.x)
    Flat[int64_t(Cd.UnitBase) * NP + int64_t(Pl) * Cd.NUnits + U] = W ? GetRun(Table, TableOff[Cp] + uint64_t(U) * W, W) : 0;
}

/* Move the streams from the unit-major scratch to the (chunk, plane, unit) payload: one warp per unit,
planes from the top */
__global__ void
KMovePayload(const uint32_t* Scratch, const uint64_t* UnitBase, const uint8_t* Exps, const uint32_t* Sizes,
             const chunk_desc* Chunks, int NChunks, int NP, int Cut, const uint64_t* Offsets, uint32_t* Payload,
             int NUnitsTotal, const int* UnitChunk)
{
  const int Lane = threadIdx.x & 31;
  const int U = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (U >= NUnitsTotal)
    return;
  const int E = Exps[U];
  if (E == 0)
    return;
  const int P = E - 1; // planes 0 .. P (relative to Cut)
  const chunk_desc Cd = Chunks[UnitChunk[U]];
  uint64_t Src = UnitBase[U];
  for (int Pl = P; Pl >= 0; --Pl)
  {
    const uint32_t N = Sizes[int64_t(U) * MaxNP + Pl];
    const uint64_t Dst = Offsets[int64_t(Cd.UnitBase) * NP + int64_t(Pl) * Cd.NUnits + (U - Cd.UnitBase)];
    for (uint32_t B = Lane * 32u; B < N; B += 32u * 32u)
    {
      int Len = int(min(32u, N - B));
      PutRun(Payload, Dst + B, GetRun(Scratch, Src + B, Len), Len);
    }
    Src += N;
  }
}

template <typename T> __global__ void
KMinMax(const T* X, int64_t N, double* Out)
{
  double Lo = 1e308, Hi = -1e308;
  for (int64_t I = blockIdx.x * int64_t(blockDim.x) + threadIdx.x; I < N; I += int64_t(gridDim.x) * blockDim.x)
  {
    double V = double(X[I]);
    Lo = fmin(Lo, V);
    Hi = fmax(Hi, V);
  }
  typedef cub::BlockReduce<double, 256> reduce_t;
  __shared__ typename reduce_t::TempStorage T1, T2;
  double L = reduce_t(T1).Reduce(Lo, cuda::minimum<>{});
  double H = reduce_t(T2).Reduce(Hi, cuda::maximum<>{});
  if (threadIdx.x == 0)
  {
    Out[2 * blockIdx.x] = L;
    Out[2 * blockIdx.x + 1] = H;
  }
}


/* ------------------------------------------------------------------------------------------------
Host side
------------------------------------------------------------------------------------------------ */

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
  int* DUnitChunk = nullptr;
  /* work */
  void* Levels[MaxLevels] = {};
  size_t LevelBytes[MaxLevels] = {};
  uint8_t* DExps = nullptr;
  uint32_t* DSizes = nullptr;
  uint64_t* DUnitBase = nullptr;
  uint32_t* DScratch = nullptr;
  uint64_t ScratchBits = 0;
  uint64_t* DCursor = nullptr;
  int* DError = nullptr;
  uint32_t* DFlat = nullptr;
  uint64_t* DOffsets = nullptr;
  uint32_t* DMaxSize = nullptr;
  uint64_t* DTableBits = nullptr;
  uint64_t* DTableOff = nullptr;
  double* DMinMax = nullptr;
  void* DCubTmp = nullptr;
  size_t CubTmpBytes = 0;
  uint8_t* DOut = nullptr;
  size_t OutCap = 0;
  stream_header Hdr;
  std::string Err;
  char StatsBuf[512] = {};

  ~codec_impl() { Free(); }

  void FreeTables()
  {
    cudaFree(DSub); cudaFree(DTrees); cudaFree(DLeafPos); cudaFree(DChunks); cudaFree(DWeights); cudaFree(DUnitChunk);
    DSub = nullptr; DTrees = nullptr; DLeafPos = nullptr; DChunks = nullptr; DWeights = nullptr; DUnitChunk = nullptr;
  }
  void Free()
  {
    FreeTables();
    for (int L = 0; L < MaxLevels; ++L)
    {
      cudaFree(Levels[L]);
      Levels[L] = nullptr;
      LevelBytes[L] = 0;
    }
    cudaFree(DExps); cudaFree(DSizes); cudaFree(DUnitBase); cudaFree(DScratch); cudaFree(DCursor); cudaFree(DError);
    cudaFree(DFlat); cudaFree(DOffsets); cudaFree(DMaxSize); cudaFree(DTableBits); cudaFree(DTableOff); cudaFree(DMinMax);
    cudaFree(DCubTmp); cudaFree(DOut);
    DExps = nullptr; DSizes = nullptr; DUnitBase = nullptr; DScratch = nullptr; DCursor = nullptr; DError = nullptr;
    DFlat = nullptr; DOffsets = nullptr; DMaxSize = nullptr; DTableBits = nullptr; DTableOff = nullptr; DMinMax = nullptr;
    DCubTmp = nullptr; DOut = nullptr; OutCap = 0; CubTmpBytes = 0;
  }

  template <typename T> bool Upload(T** D, const std::vector<T>& H)
  {
    CK(cudaMalloc(D, std::max<size_t>(1, H.size()) * sizeof(T)));
    if (!H.empty())
      CK(cudaMemcpy(*D, H.data(), H.size() * sizeof(T), cudaMemcpyHostToDevice));
    return true;
  }

  bool SetupPlan(const int Dims[3], bool F64, int Sep, int NLevels)
  {
    if (HavePlan && PlanDims[0] == Dims[0] && PlanDims[1] == Dims[1] && PlanDims[2] == Dims[2] && PlanSep == Sep &&
        PlanLevels == NLevels && PlanF64 == int(F64))
      return true;
    Free();
    HavePlan = false;
    if (!BuildPlan(Dims, F64, Sep, NLevels, &Plan))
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
    std::vector<int> UnitChunk(D.NUnits);
    for (int C = 0; C < D.NChunks; ++C)
      for (int U = 0; U < Plan.Chunks[C].NUnits; ++U)
        UnitChunk[Plan.Chunks[C].UnitBase + U] = C;
    if (!Upload(&DSub, Plan.Subbands) || !Upload(&DTrees, Plan.Trees) || !Upload(&DLeafPos, Plan.LeafPos) ||
        !Upload(&DChunks, Plan.Chunks) || !Upload(&DWeights, Plan.Weights) || !Upload(&DUnitChunk, UnitChunk))
      return false;
    for (int L = 0; L < D.NLevels; ++L)
    {
      const int* LD = D.Levels[L].D;
      LevelBytes[L] = size_t(LD[0]) * LD[1] * LD[2] * sizeof(double);
      CK(cudaMalloc(&Levels[L], LevelBytes[L]));
    }
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    CK(cudaMalloc(&DExps, D.NUnits));
    CK(cudaMalloc(&DSizes, size_t(D.NUnits) * MaxNP * 4));
    CK(cudaMalloc(&DUnitBase, size_t(D.NUnits) * 8));
    ScratchBits = uint64_t(std::max<int64_t>(NVals * 40, int64_t(1) << 24));
    CK(cudaMalloc(&DScratch, ScratchBits / 8 + 64));
    CK(cudaMalloc(&DCursor, 8));
    CK(cudaMalloc(&DError, 4));
    CK(cudaMalloc(&DFlat, size_t(D.NUnits) * MaxNP * 4));
    CK(cudaMalloc(&DOffsets, size_t(D.NUnits) * MaxNP * 8));
    CK(cudaMalloc(&DMaxSize, size_t(D.NChunks) * MaxNP * 4));
    CK(cudaMalloc(&DTableBits, size_t(D.NChunks) * MaxNP * 8));
    CK(cudaMalloc(&DTableOff, size_t(D.NChunks) * MaxNP * 8));
    CK(cudaMalloc(&DMinMax, 2 * 1024 * 8));
    size_t T1 = 0, T2 = 0;
    cub::DeviceScan::ExclusiveScan(nullptr, T1, (uint32_t*)nullptr, (uint64_t*)nullptr, cuda::std::plus<>{}, uint64_t(0), int(D.NUnits * MaxNP));
    cub::DeviceScan::ExclusiveSum(nullptr, T2, (uint64_t*)nullptr, (uint64_t*)nullptr, int(D.NChunks * MaxNP));
    CubTmpBytes = std::max(T1, T2);
    CK(cudaMalloc(&DCubTmp, CubTmpBytes));
    OutCap = ScratchBits / 8 + size_t(D.NUnits) * (MaxNP * 4 + 1) + 4096;
    CK(cudaMalloc(&DOut, OutCap));
    for (int A = 0; A < 3; ++A)
      PlanDims[A] = Dims[A];
    PlanSep = Sep;
    PlanLevels = NLevels;
    PlanF64 = int(F64);
    HavePlan = true;
    return true;
  }

  /* lifting of one level array (or the separable axes of level 0) */
  template <typename Real> bool LiftLines(Real* Base, int N, int64_t Sa, int Ni, int64_t Si, int Nj, int64_t Sj,
                                          bool Forward, int Mode, bool XMajor, cudaStream_t S)
  {
    if (N < 2 || Ni <= 0 || Nj <= 0)
      return true;
    const int64_t NLines = int64_t(Ni) * Nj;
    int NL = XMajor ? std::max(1, std::min(32, 4096 / N)) : 32;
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
    T.Subbands = DSub;
    T.Trees = DTrees;
    T.LeafPos = DLeafPos;
    T.Chunks = DChunks;
    T.Weights = DWeights;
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
    int B = std::max(64, (MaxLeaves + MaxLPT - 1) / MaxLPT);
    B = (B + 31) / 32 * 32;
    B = std::min(1024, B);
    *BS = B;
    *Smem = CoderSmemBytes(B, MaxInternal);
  }

  template <typename Real> bool EncodeT(const void* DIn, double Tol, cudaStream_t S)
  {
    const plan_desc& D = Plan.Desc;
    const int64_t NVals = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
    Real* A0 = (Real*)Levels[0];
    if (D.F64Input)
      KConvert<Real, double><<<1024, 256, 0, S>>>(A0, (const double*)DIn, NVals);
    else
      KConvert<Real, float><<<1024, 256, 0, S>>>(A0, (const float*)DIn, NVals);
    CK(cudaGetLastError());
    for (int Ax = 0; Ax < 3; ++Ax)
      if (D.SepAxes & (1 << Ax))
        if (!SeparableLift(A0, D.Levels[0].D, Ax, D.SepPasses, true, S))
          return false;
    CK(cudaMemsetAsync(DCursor, 0, 8, S));
    CK(cudaMemsetAsync(DError, 0, 4, S));
    CK(cudaMemsetAsync(DScratch, 0, ScratchBits / 8 + 64, S));
    enc_out Out;
    Out.Exps = DExps;
    Out.Sizes = DSizes;
    Out.UnitBase = DUnitBase;
    Out.Scratch = DScratch;
    Out.Cursor = DCursor;
    Out.ScratchBits = ScratchBits;
    Out.Error = DError;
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
    In.Exps = DComp + Hdr.ExpOffset;
    In.Offsets = DOffsets;
    In.Payload = (const uint32_t*)(DComp + Hdr.PayloadOffset);
    In.NP = Hdr.NPlanes;
    In.RecOffset = Hdr.RecOffset;
    const double Rounding = Hdr.Rounding64 / 64.0;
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
      KDecode<Real><<<unsigned(NBk * La.NSub), BS, Smem, S>>>(A, Tables(), La, Hdr.Cut, Rounding, In);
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
    Real* A0 = (Real*)Levels[0];
    for (int Ax = 2; Ax >= 0; --Ax)
      if (D.SepAxes & (1 << Ax))
        if (!SeparableLift(A0, D.Levels[0].D, Ax, D.SepPasses, false, S))
          return false;
    if (D.F64Input)
      KConvert<double, Real><<<1024, 256, 0, S>>>((double*)DOutV, A0, NVals);
    else
      KConvert<float, Real><<<1024, 256, 0, S>>>((float*)DOutV, A0, NVals);
    CK(cudaGetLastError());
    return true;
  }
};


codec::codec() : I(new codec_impl) {}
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
    if (D.F64Input)
      KMinMax<double><<<NB, 256, 0, S>>>((const double*)DIn, NVals, C.DMinMax);
    else
      KMinMax<float><<<NB, 256, 0, S>>>((const float*)DIn, NVals, C.DMinMax);
    std::vector<double> H(2 * NB);
    cudaMemcpyAsync(H.data(), C.DMinMax, 2 * NB * 8, cudaMemcpyDeviceToHost, S);
    cudaStreamSynchronize(S);
    double Lo = H[0], Hi = H[1];
    for (int B = 1; B < NB; ++B)
    {
      Lo = std::min(Lo, H[2 * B]);
      Hi = std::max(Hi, H[2 * B + 1]);
    }
    C.Hdr = stream_header();
    C.Hdr.Min = Lo;
    C.Hdr.Max = Hi;
  }
  stream_header& Hd = C.Hdr;
  for (int A = 0; A < 3; ++A)
    Hd.Dims[A] = D.Dims[A];
  Hd.F64Input = D.F64Input;
  Hd.F32Transform = (!D.F64Input && UseF32(Tolerance, Hd.Max - Hd.Min)) ? 1 : 0;
  Hd.SepAxes = C.PlanSep;
  Hd.NLevels = C.PlanLevels;
  Hd.Cut = CutFromTolerance(Tolerance);
  Hd.Rounding64 = D.Rounding64;
  Hd.RecOffset = D.RecOffset;
  Hd.Tolerance = Tolerance;
  Hd.NUnits = D.NUnits;
  Hd.NChunks = D.NChunks;
  bool Ok = Hd.F32Transform ? C.EncodeT<float>(DIn, Tolerance, S) : C.EncodeT<double>(DIn, Tolerance, S);
  if (!Ok)
    return 0;
  /* number of planes: max exponent */
  std::vector<uint8_t> Ex(D.NUnits);
  cudaMemcpyAsync(Ex.data(), C.DExps, D.NUnits, cudaMemcpyDeviceToHost, S);
  int HErr = 0;
  cudaMemcpyAsync(&HErr, C.DError, 4, cudaMemcpyDeviceToHost, S);
  cudaStreamSynchronize(S);
  if (HErr)
  {
    C.Err = HErr == 2 ? "scratch overflow" : "more than 32 bit planes in a unit (not supported yet)";
    return 0;
  }
  if (const char* Dump = getenv("IDX2GPU_DUMP_SIZES"))
  { // debug: per-unit plane sizes [unit * 32 + plane] and exponents
    std::vector<uint32_t> Hs(size_t(D.NUnits) * MaxNP);
    cudaMemcpy(Hs.data(), C.DSizes, Hs.size() * 4, cudaMemcpyDeviceToHost);
    if (FILE* Fo = fopen(Dump, "wb"))
    {
      fwrite(Hs.data(), 4, Hs.size(), Fo);
      fwrite(Ex.data(), 1, Ex.size(), Fo);
      fclose(Fo);
    }
  }
  int NP = 1;
  for (uint8_t E : Ex)
    NP = std::max(NP, int(E));
  Hd.NPlanes = NP;
  const int NCp = D.NChunks * NP;
  /* sizes: dense (chunk, plane, unit), widths, table offsets, payload offsets */
  KFlattenSizes<<<NCp, 256, 0, S>>>(C.DSizes, C.DChunks, D.NChunks, NP, C.DFlat, C.DMaxSize);
  size_t TmpBytes = C.CubTmpBytes;
  /* output layout */
  Hd.ExpOffset = (sizeof(stream_header) + 7) / 8 * 8;
  Hd.WidthOffset = (Hd.ExpOffset + D.NUnits + 7) / 8 * 8;
  Hd.SizeOffset = (Hd.WidthOffset + NCp + 7) / 8 * 8;
  uint8_t* Widths = C.DOut + Hd.WidthOffset;
  KWidths<<<(NCp + 255) / 256, 256, 0, S>>>(C.DMaxSize, C.DChunks, NCp, NP, Widths, C.DTableBits);
  cub::DeviceScan::ExclusiveSum(C.DCubTmp, TmpBytes, C.DTableBits, C.DTableOff, NCp, S);
  TmpBytes = C.CubTmpBytes;
  cub::DeviceScan::ExclusiveScan(C.DCubTmp, TmpBytes, C.DFlat, C.DOffsets, cuda::std::plus<>{}, uint64_t(0), int(int64_t(D.NUnits) * NP), S);
  uint64_t Last[4];
  cudaMemcpyAsync(&Last[0], C.DTableOff + NCp - 1, 8, cudaMemcpyDeviceToHost, S);
  cudaMemcpyAsync(&Last[1], C.DTableBits + NCp - 1, 8, cudaMemcpyDeviceToHost, S);
  cudaMemcpyAsync(&Last[2], C.DOffsets + int64_t(D.NUnits) * NP - 1, 8, cudaMemcpyDeviceToHost, S);
  uint32_t LastSize = 0;
  cudaMemcpyAsync(&LastSize, C.DFlat + int64_t(D.NUnits) * NP - 1, 4, cudaMemcpyDeviceToHost, S);
  cudaStreamSynchronize(S);
  Hd.SizeBits = Last[0] + Last[1];
  Hd.PayloadBits = Last[2] + LastSize;
  Hd.PayloadOffset = (Hd.SizeOffset + (Hd.SizeBits + 7) / 8 + 7) / 8 * 8;
  Hd.TotalBytes = (Hd.PayloadOffset + (Hd.PayloadBits + 7) / 8 + 7) / 8 * 8;
  if (Hd.TotalBytes > C.OutCap)
  {
    C.Err = "output overflow";
    return 0;
  }
  cudaMemsetAsync(C.DOut + Hd.SizeOffset, 0, Hd.TotalBytes - Hd.SizeOffset, S);
  cudaMemcpyAsync(C.DOut + Hd.ExpOffset, C.DExps, D.NUnits, cudaMemcpyDeviceToDevice, S);
  KPackSizes<<<NCp, 256, 0, S>>>(C.DFlat, Widths, C.DTableOff, C.DChunks, D.NChunks, NP, (uint32_t*)(C.DOut + Hd.SizeOffset));
  KMovePayload<<<unsigned((int64_t(D.NUnits) * 32 + 255) / 256), 256, 0, S>>>(
    C.DScratch, C.DUnitBase, C.DExps, C.DSizes, C.DChunks, D.NChunks, NP, Hd.Cut, C.DOffsets,
    (uint32_t*)(C.DOut + Hd.PayloadOffset), D.NUnits, C.DUnitChunk);
  cudaMemcpyAsync(C.DOut, &Hd, sizeof(stream_header), cudaMemcpyHostToDevice, S);
  cudaStreamSynchronize(S);
  cudaError_t E = cudaGetLastError();
  if (E != cudaSuccess)
  {
    C.Err = cudaGetErrorString(E);
    return 0;
  }
  snprintf(C.StatsBuf, sizeof(C.StatsBuf), "units %d chunks %d planes %d f32tform %d header+exps+widths %llu sizes %llu payload %llu bytes",
           D.NUnits, D.NChunks, NP, Hd.F32Transform, (unsigned long long)Hd.SizeOffset,
           (unsigned long long)((Hd.SizeBits + 7) / 8), (unsigned long long)((Hd.PayloadBits + 7) / 8));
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
  if (!C.SetupPlan(Hd.Dims, Hd.F64Input != 0, Hd.SepAxes, Hd.NLevels))
    return false;
  C.Hdr = Hd;
  const plan_desc& D = C.Plan.Desc;
  const int NP = Hd.NPlanes, NCp = D.NChunks * NP;
  const uint8_t* Widths = DComp + Hd.WidthOffset;
  KTableBitsFromWidths<<<(NCp + 255) / 256, 256, 0, S>>>(Widths, C.DChunks, NCp, NP, C.DTableBits);
  size_t TmpBytes = C.CubTmpBytes;
  cub::DeviceScan::ExclusiveSum(C.DCubTmp, TmpBytes, C.DTableBits, C.DTableOff, NCp, S);
  KUnpackSizes<<<NCp, 256, 0, S>>>((const uint32_t*)(DComp + Hd.SizeOffset), Widths, C.DTableOff, C.DChunks, D.NChunks, NP, C.DFlat);
  TmpBytes = C.CubTmpBytes;
  cub::DeviceScan::ExclusiveScan(C.DCubTmp, TmpBytes, C.DFlat, C.DOffsets, cuda::std::plus<>{}, uint64_t(0), int(int64_t(D.NUnits) * NP), S);
  bool Ok = Hd.F32Transform ? C.DecodeT<float>(DOut, DComp, S) : C.DecodeT<double>(DOut, DComp, S);
  return Ok;
}

} // namespace idx2gpu
