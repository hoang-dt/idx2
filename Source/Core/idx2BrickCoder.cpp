#include "idx2BrickCoder.h"
#include "Assert.h"
#include "BitOps.h"
#include "Math.h"
#include "Memory.h"
#include <math.h>
#include <stdlib.h>
#include <mutex>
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
static idx2_Inline f64
ExtLeft(const f64* X1, i64 St, int N, int Order)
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
static idx2_Inline f64
ExtRight(const f64* Xm, i64 St, int N, int Order)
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
static idx2_Inline void
LiftStep(f64* idx2_Restrict P, int N, i64 St, int Na, i64 Sa, int Start, f64 Coef)
{
  const int Order = (Start & 1) ? ExtOrderPredict_ : ExtOrderUpdate_;
  for (int I = Start; I < N; I += 2)
  {
    f64* X = P + I * St;
    if (I > 0 && I + 1 < N)
    { // interior
      const f64* L = X - St;
      const f64* R = X + St;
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
        f64* Xa = X + A * Sa;
        f64 L = I > 0 ? Xa[-St] : ExtLeft(P + St + A * Sa, St, N, Order);
        f64 R = I + 1 < N ? Xa[St] : ExtRight(P + (N - 2) * St + A * Sa, St, N, Order);
        Xa[0] += Coef * (L + R);
      }
    }
  }
}


static idx2_Inline void
ScaleStep(f64* idx2_Restrict P, int N, i64 St, int Na, i64 Sa, f64 EvenScale, f64 OddScale)
{
  for (int I = 0; I < N; ++I)
  {
    f64* X = P + I * St;
    f64 S = (I & 1) ? OddScale : EvenScale;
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


static void
LiftLines(bool Forward, wavelet_kind Kind, f64* P, int N, i64 St, int Na, i64 Sa)
{
  if (N < 2 || Na <= 0)
    return;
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


/* Lift along axis D, on the lattice with stride S, restricted to the valid region */
static void
LiftAxis(bool Forward, wavelet_kind Kind, f64* Base, const v3i& N3, const v3i& Valid3, int S, int D)
{
  v3i n3((Valid3.X + S - 1) / S, (Valid3.Y + S - 1) / S, (Valid3.Z + S - 1) / S);
  i64 Sx = S, Sy = i64(N3.X) * S, Sz = i64(N3.X) * N3.Y * S;
  if (D == 0)
  { // lines along X, vector over Y
    for (int Z = 0; Z < n3.Z; ++Z)
      LiftLines(Forward, Kind, Base + Z * Sz, n3.X, Sx, n3.Y, Sy);
  }
  else if (D == 1)
  { // lines along Y, vector over X
    for (int Z = 0; Z < n3.Z; ++Z)
      LiftLines(Forward, Kind, Base + Z * Sz, n3.Y, Sy, n3.X, Sx);
  }
  else
  { // lines along Z, vector over X
    for (int Y = 0; Y < n3.Y; ++Y)
      LiftLines(Forward, Kind, Base + Y * Sy, n3.Z, Sz, n3.X, Sx);
  }
}


void
ForwardBrickLift(volume* Vol, const v3i& Valid3, int NPasses, wavelet_kind Kind)
{
  idx2_Assert(Vol->Type == dtype::float64);
  v3i N3 = Dims(*Vol);
  f64* Base = (f64*)Vol->Buffer.Data;
  for (int K = 0; K < NPasses; ++K)
  {
    int S = 1 << K;
    for (int D = 0; D < 3; ++D)
      if (N3[D] > 1)
        LiftAxis(true, Kind, Base, N3, Valid3, S, D);
  }
}


void
InverseBrickLift(volume* Vol, const v3i& Valid3, int NPasses, wavelet_kind Kind)
{
  idx2_Assert(Vol->Type == dtype::float64);
  v3i N3 = Dims(*Vol);
  f64* Base = (f64*)Vol->Buffer.Data;
  for (int K = NPasses - 1; K >= 0; --K)
  {
    int S = 1 << K;
    for (int D = 2; D >= 0; --D)
      if (N3[D] > 1)
        LiftAxis(false, Kind, Base, N3, Valid3, S, D);
  }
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
  static f64* Cache[2][257][12] = {};
  idx2_Assert(N >= 1 && N <= 256 && D >= 0 && D < 12);
  std::lock_guard<std::mutex> Lock(Mutex);
  f64*& Out = Cache[int(Kind)][N][D];
  if (!Out)
  {
    Out = new f64[N];
    f64* X = new f64[N];
    for (int K = 0; K < N; ++K)
    {
      for (int I = 0; I < N; ++I)
        X[I] = 0;
      X[K] = 1;
      for (int Ps = D - 1; Ps >= 0; --Ps)
      {
        int S = 1 << Ps;
        LiftLines(false, Kind, X, (N + S - 1) / S, S, 1, 1);
      }
      f64 Sum = 0;
      for (int I = 0; I < N; ++I)
        Sum += X[I] * X[I];
      Out[K] = sqrt(Sum);
    }
    delete[] X;
  }
  return Out;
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
Subband trees
------------------------------------------------------------------------------------------------ */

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
  v3i Nx((Sz.X + 1) / 2, (Sz.Y + 1) / 2, (Sz.Z + 1) / 2);
  for (int Cz = 0; Cz < (Sz.Z > 1 ? 2 : 1); ++Cz)
    for (int Cy = 0; Cy < (Sz.Y > 1 ? 2 : 1); ++Cy)
      for (int Cx = 0; Cx < (Sz.X > 1 ? 2 : 1); ++Cx)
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
    v3i Nx((Sz.X + 1) / 2, (Sz.Y + 1) / 2, (Sz.Z + 1) / 2);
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


static idx2_Inline void
Refill(bit_reader* R)
{
  if (R->Ptr + 8 <= R->End)
  {
    memcpy(&R->Buf, R->Ptr, 8);
    R->Ptr += 8;
    R->NBits = 64;
  }
  else
  {
    R->Buf = 0;
    int K = 0;
    while (R->Ptr < R->End)
      R->Buf |= u64(*R->Ptr++) << (8 * K++);
    R->NBits = 64; // past the end we read zeros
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


void
Dealloc(brick_coder_ws* Ws)
{
  Dealloc(&Ws->Vals);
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


static void
EncChildren(tree_ctx& C, int Depth, int Node, int Ps)
{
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


subband_code
EncodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, int Cut, int Bpc)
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
  frexp(MaxAbs, &E);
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
  {
    f64 V = Vals[I];
    Mags[I] = u64(fabs(V) * Scale);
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
DecChildren(tree_ctx& C, int Depth, int Node, int Ps)
{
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


void
DecodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, i16 TopAbs,
                  i16 CutAbs, i16 LowAbs, int Bpc, f64 RecOffset)
{
  const int N = T.NLeaves;
  Resize(&Ws->Vals, N);
  f64* Vals = &Ws->Vals[0];
  memset(Vals, 0, sizeof(f64) * N);
  if (LowAbs > TopAbs)
    return;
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
    DecChildren(C, 0, 0, P);
  }

  /* dequantize */
  f64 Scale = ldexp(1.0, CutAbs);
  f64 Bias = RecOffset * f64(u64(1) << Low);
  for (int I = 0; I < N; ++I)
  {
    u64 M = Mags[I];
    if (M)
    {
      f64 V = (f64(M) + Bias) * Scale;
      Vals[I] = C.Signs[I] ? -V : V;
    }
  }
}


} // namespace idx2
