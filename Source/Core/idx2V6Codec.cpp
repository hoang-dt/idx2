/* idx2 stream v6 on the CPU (see idx2V6Codec.h, idx2V6.h). The stream is the GPU codec's (idx2Gpu.cu, version 6):
- header (idx2Stream.h), then at TableOffset the unit tables: a top binary interpolative code (BIC) of the bit lengths
  of the segments of 64 units, then per segment the BIC of (exponent + 1) of its units and of (tail bits + 1) of its
  non-empty units;
- at PayloadOffset the leaf tails (unit by unit, leaves in tree order: sign, then the bits below the MSB except a first
  refinement bit carried by a joint symbol), without the bytes the rANS states carry (the first 124 bytes per warp:
  the states start from them, bits-back);
- at ModelOffset: u32 warps, varint first-unit deltas, per warp varint words / state words, then the tables (idx2V6.h);
- at SymOffset the warps' segments: 32 nibbles (state bits - 17), the states without their top bit (packed, 32-bit
  padded), the 16-bit words (32-bit padded).
The rANS warps code the frames of their units depth by depth, 32 per round (lane l: frame 32 r + l), one step per
plane; per step every active lane codes one symbol, the words are read / written in lane order. */

#include "idx2V6Codec.h"
#include "idx2V6.h"
#include "idx2Plan.h"
#include "idx2Stream.h"
#include "idx2BrickCoder.h"
#include "Common.h"
#include "Volume.h"
#include "Memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#if defined(IDX2V6_STUDY)
#include <mutex>
#include <unordered_map>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#define IDX2V6_SSE2 1
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#define IDX2V6_AVX2 1
#endif

namespace idx2v6
{

using namespace idx2gpu;
using idx2::v3i;

namespace
{

constexpr int SegUnitsC = 64;
constexpr int MaxNPC = 32;
constexpr uint32_t RansLC = 1u << 16;

/* ---------------- stage times (IDX2V6_PROF=1) ---------------- */

/* (X * R) >> 45 for 32-bit X, R <= 2^45 */
inline uint64_t
MulHi45(uint32_t X, uint64_t R)
{
#if defined(__SIZEOF_INT128__)
  return uint64_t(((unsigned __int128)X * R) >> 45);
#else
  const uint64_t Lo = uint64_t(X) * (R & 0xFFFFFFFFu), Hi = uint64_t(X) * (R >> 32);
  return (Hi + (Lo >> 32)) >> 13;
#endif
}

inline uint64_t
CyNow()
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  return __builtin_ia32_rdtsc();
#else
  return 0;
#endif
}

struct prof
{
  bool On = getenv("IDX2V6_PROF") != nullptr;
  std::chrono::steady_clock::time_point T0 = std::chrono::steady_clock::now();
  std::string Line;
  void Mark(const char* Name)
  {
    if (!On)
      return;
    const auto T1 = std::chrono::steady_clock::now();
    char B[64];
    snprintf(B, sizeof(B), " %s %.1f", Name, std::chrono::duration<double, std::milli>(T1 - T0).count());
    Line += B;
    T0 = T1;
  }
  void Print(const char* Tag)
  {
    if (On)
      fprintf(stderr, "%s ms:%s\n", Tag, Line.c_str());
  }
};

/* ---------------- bits (LSB first) ---------------- */

struct bit_out
{
  std::vector<uint64_t> W;
  uint64_t Pos = 0;
  void Put(uint64_t V, int N) // N <= 57
  {
    if (N <= 0)
      return;
    V &= N >= 64 ? ~uint64_t(0) : ((uint64_t(1) << N) - 1);
    const size_t I = size_t(Pos >> 6);
    const int O = int(Pos & 63);
    if (I + 2 > W.size())
      W.resize(std::max<size_t>(64, (I + 2) * 2), 0);
    W[I] |= V << O;
    if (O + N > 64)
      W[I + 1] |= V >> (64 - O);
    Pos += uint64_t(N);
  }
  void Gamma(uint32_t V) // V >= 1: N zeros, a one, the N bits below the top one
  {
    int N = 31;
    while (!((V >> N) & 1u))
      --N;
    Put(uint64_t(1) << N, N + 1);
    Put(V & ((1u << N) - 1u), N);
  }
  size_t Bytes() const { return size_t((Pos + 7) / 8); }
  const uint8_t* Data() const { return (const uint8_t*)W.data(); }
};

struct bit_in
{
  const uint8_t* B = nullptr;
  size_t Size = 0;
  uint64_t Pos = 0;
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
    const uint64_t P = Peek64();
    int N = 0;
    while (N < 32 && !((P >> N) & 1))
      ++N;
    Pos += uint64_t(N + 1);
    return (N >= 32 ? 0u : (1u << N)) | Get(N);
  }
};

inline int
Clz32(uint32_t V)
{
#if defined(__GNUC__) || defined(__clang__)
  return V ? __builtin_clz(V) : 32;
#else
  int N = 0;
  while (N < 32 && !(V & 0x80000000u))
  {
    V <<= 1;
    ++N;
  }
  return N;
#endif
}

inline int
Msb32(uint32_t V)
{
  return 31 - Clz32(V);
}

inline int
Ctz32(uint32_t V)
{
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(V);
#else
  int N = 0;
  while (!(V & 1u))
    V >>= 1, ++N;
  return N;
#endif
}

inline int
Popc32(uint32_t V)
{
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_popcount(V);
#else
  int N = 0;
  for (; V; V &= V - 1)
    ++N;
  return N;
#endif
}

/* bits [Off, Off + Len) (Len <= 32) of a word array (LSB first) */
inline uint32_t
GetRunC(const uint8_t* B, size_t Bytes, uint64_t Off, int Len)
{
  if (Len <= 0)
    return 0;
  const size_t By = size_t(Off >> 3);
  uint64_t V = 0;
  if (By + 8 <= Bytes)
    memcpy(&V, B + By, 8);
  else
    for (size_t K = By; K < Bytes; ++K)
      V |= uint64_t(B[K]) << (8 * (K - By));
  V >>= (Off & 7);
  return uint32_t(V) & (Len >= 32 ? 0xFFFFFFFFu : ((1u << Len) - 1u));
}

inline void
PutRunC(uint8_t* B, uint64_t Off, uint32_t Bits, int Len)
{ // B zeroed, with 8 bytes of slack
  if (Len <= 0)
    return;
  uint64_t V = uint64_t(Bits & (Len >= 32 ? 0xFFFFFFFFu : ((1u << Len) - 1u))) << (Off & 7);
  uint8_t* P = B + (Off >> 3);
  for (int K = 0; K < 5 && V; ++K, V >>= 8)
    P[K] |= uint8_t(V);
}

/* ---------------- binary interpolative coding (the GPU's BicPut / BicGet) ---------------- */

inline void
BsbinPutC(bit_out& S, uint32_t V, uint32_t R)
{
  if (R <= 1)
    return;
  const int K = 32 - Clz32(R - 1);
  const uint32_t Short = uint32_t((uint64_t(1) << K) - R);
  if (V <= Short)
    S.Put(V - 1, K - 1);
  else
  {
    const uint32_t L = V - 1 - Short;
    S.Put(((L & 1u) << (K - 1)) | (Short + (L >> 1)), K);
  }
}

inline uint32_t
BsbinGetC(bit_in& S, uint32_t R)
{
  if (R <= 1)
    return 1;
  const int K = 32 - Clz32(R - 1);
  const uint32_t Short = uint32_t((uint64_t(1) << K) - R);
  const uint32_t X = K > 1 ? S.Get(K - 1) : 0u;
  if (X < Short)
    return X + 1;
  const uint32_t L = ((X - Short) << 1) | S.Get(1);
  return L + Short + 1;
}

/* T[N - 1 .. 2N - 2] = the values (>= 1) */
void
BicPutC(bit_out& S, std::vector<uint32_t>& T, int N)
{
  if (N <= 0)
    return;
  for (int P = N - 2; P >= 0; --P)
    T[P] = T[2 * P + 1] + T[2 * P + 2] - 1;
  S.Gamma(T[0]);
  for (int P = 0; P + 1 < N; ++P)
  {
    const uint32_t Pa = T[P], L = T[2 * P + 1], R = T[2 * P + 2];
    BsbinPutC(S, L <= R ? R - L + 1 : L - R, Pa);
  }
}

void
BicGetC(bit_in& S, std::vector<uint32_t>& T, int N)
{
  if (N <= 0)
    return;
  T[0] = S.Gamma();
  for (int P = 0; P + 1 < N; ++P)
  {
    const uint32_t Pa = T[P], V = BsbinGetC(S, Pa);
    const uint32_t L = ((V + Pa) & 1u) == 0 ? 1 + (Pa - V) / 2 : (Pa + V + 1) / 2;
    T[2 * P + 1] = L;
    T[2 * P + 2] = Pa - L + 1;
  }
}

/* ---------------- layout ---------------- */

struct unit_geo
{
  int Chunk, Level, Tree;
  int O[3];   // origin of the brick in the level array
  int SbV[3]; // valid extent of the subband grid
  bool Full;
};

struct layout
{
  host_plan Plan;
  std::vector<unit_geo> U;
  std::vector<int64_t> NodeOff; // per unit: its node planes (NNodes of its tree)
  int64_t TotNodes = 0;
  std::vector<std::vector<uint32_t>> InvLeaf; // per tree: raster (x fastest over the tree dims) -> leaf
  int MaxH = 0;
};

bool
BuildLayout(const int Dims[3], bool F64, int SepAxes, int NLevels, int SepBrick, layout* Ly)
{
  if (!BuildPlan(Dims, F64, SepAxes, NLevels, &Ly->Plan, SepBrick))
    return false;
  const plan_desc& D = Ly->Plan.Desc;
  Ly->U.assign(size_t(D.NUnits), unit_geo());
  Ly->NodeOff.assign(size_t(D.NUnits) + 1, 0);
  for (const chunk_desc& Cd : Ly->Plan.Chunks)
  {
    const level_desc& Lv = D.Levels[Cd.Level];
    const subband_desc& S = Ly->Plan.Subbands[Cd.Sub];
    for (int Bk = 0; Bk < Cd.NUnits; ++Bk)
    {
      unit_geo& G = Ly->U[size_t(Cd.UnitBase + Bk)];
      const int B3[3] = { Bk % Lv.NB[0], (Bk / Lv.NB[0]) % Lv.NB[1], Bk / (Lv.NB[0] * Lv.NB[1]) };
      G.Chunk = int(&Cd - Ly->Plan.Chunks.data());
      G.Level = Cd.Level;
      G.Tree = S.Tree;
      G.Full = true;
      for (int A = 0; A < 3; ++A)
      {
        G.O[A] = B3[A] * D.BrickD[A];
        const int Valid = std::min(D.BrickD[A], Lv.D[A] - G.O[A]);
        G.SbV[A] = Valid <= S.From[A] ? 0 : std::min(S.Dims[A], (Valid - S.From[A] + S.Strd[A] - 1) / S.Strd[A]);
        G.Full = G.Full && G.SbV[A] == S.Dims[A];
      }
    }
  }
  int64_t O = 0;
  for (int U = 0; U < D.NUnits; ++U)
  {
    Ly->NodeOff[size_t(U)] = O;
    O += Ly->Plan.Trees[size_t(Ly->U[size_t(U)].Tree)].NNodes;
  }
  Ly->NodeOff[size_t(D.NUnits)] = O;
  Ly->TotNodes = O;
  Ly->InvLeaf.resize(Ly->Plan.Trees.size());
  for (size_t T = 0; T < Ly->Plan.Trees.size(); ++T)
  {
    const tree_desc& Td = Ly->Plan.Trees[T];
    Ly->MaxH = std::max(Ly->MaxH, Td.Height);
    std::vector<uint32_t>& Inv = Ly->InvLeaf[T];
    Inv.assign(size_t(Td.NLeaves), 0);
    for (int I = 0; I < Td.NLeaves; ++I)
    {
      const uint32_t P = Ly->Plan.LeafPos[size_t(Td.LeafPosBase + I)];
      const int X = P & 0x3FF, Y = (P >> 10) & 0x3FF, Z = (P >> 20) & 0x3FF;
      Inv[size_t(X + Td.D[0] * (Y + int64_t(Td.D[1]) * Z))] = uint32_t(I);
    }
  }
  return true;
}

/* whether child C of node Node (depth D) exists (partial units: its first leaf lies in the valid extent) */
inline bool
ChildExists(const layout& Ly, const unit_geo& G, const tree_desc& T, int D, int Node, int C)
{
  if (G.Full)
    return true;
  const int Nc = T.NChildren[D];
  const int Nl = D + 1 >= T.Height ? 1 : T.NodeLeaves[D + 1];
  const uint32_t Pos = Ly.Plan.LeafPos[size_t(T.LeafPosBase + int64_t(Node * Nc + C) * Nl)];
  return int(Pos & 0x3FF) < G.SbV[0] && int((Pos >> 10) & 0x3FF) < G.SbV[1] && int((Pos >> 20) & 0x3FF) < G.SbV[2];
}

/* ---------------- symbol tables ---------------- */

/* 64 KB compress / expand tables (pext / pdep are microcoded on Zen 2) and the compact key bases of the contexts */
struct sym_tabs
{
  uint8_t Cmp[65536]; // [Cand << 8 | V]: Compress8(Cand, V)
  uint8_t Exp[65536]; // [Cand << 8 | X]: Expand8(Cand, X)
  uint8_t Pop[256];
  uint64_t BM[256];       // byte I = 0xFF where bit I is set
  int32_t MKey[NMaskCtx];  // HKeyBase of each mask context (-1: never occurs)
  int32_t JKey[NJointCtx]; // HKeyBase of each joint context
  int32_t DKey[dset::NCtx]; // symbol set D: the key bases (-1: never occurs)
  uint8_t DBit[dset::NCtx]; // and the bits of the symbols
};

const sym_tabs&
SymTabs()
{
  static const sym_tabs* T = [] {
    sym_tabs* P = new sym_tabs;
    for (uint32_t C = 0; C < 256; ++C)
    {
      P->Pop[C] = uint8_t(Popc8(C));
      P->BM[C] = 0;
      for (int K = 0; K < 8; ++K)
        if ((C >> K) & 1u)
          P->BM[C] |= uint64_t(0xFF) << (8 * K);
      for (uint32_t V = 0; V < 256; ++V)
      {
        P->Cmp[C << 8 | V] = uint8_t(Compress8(C, V));
        P->Exp[C << 8 | V] = uint8_t(Expand8(C, V));
      }
    }
    for (int K = 0; K < NMaskCtx; ++K)
      P->MKey[K] = HKeyBase(K);
    for (int K = 0; K < NJointCtx; ++K)
      P->JKey[K] = HKeyBase(NMaskCtx + K);
    for (int K = 0; K < dset::NCtx; ++K)
    {
      int Bits = 0;
      P->DKey[K] = dset::KeyBase(K, &Bits);
      P->DBit[K] = uint8_t(Bits);
    }
    return P;
  }();
  return *T;
}

/* ---------------- the model ---------------- */

/* a symbol set: the per-plane masks (idx2V6.h) or set D (Flags bit 1) */
struct symset
{
  bool D = false;
  int NCtx = idx2v6::NCtx, NKeys = NHKeys;
  const uint16_t* Prior = PriorFreq;
  uint32_t Hash = PriorHash;
  int Base(int Cx, int* Bits) const
  {
    if (D)
    {
      *Bits = SymTabs().DBit[Cx];
      return SymTabs().DKey[Cx];
    }
    *Bits = CtxBits(Cx);
    return HKeyBase(Cx);
  }
};

symset
SymSet(bool D)
{
  symset S;
  if (D)
  {
    S.D = true;
    S.NCtx = dset::NCtx;
    S.NKeys = dset::NKeys;
    S.Prior = dset::PriorFreq;
    S.Hash = dset::PriorHash;
  }
  return S;
}

struct model_c
{
  std::vector<uint16_t> F;   // [NHKeys] frequencies of the coded tables (0: absent)
  std::vector<uint16_t> Cum; // [NHKeys] cumulative
  std::vector<uint8_t> Choice; // per context: 0 absent, 1 default, 2 stored
};

/* KNormFreq's normalization: every seen symbol >= 1, the excess taken from the largest, the deficit to the most
frequent (the first if tied) */
void
NormFreqC(const uint32_t* C, int N, uint16_t* F)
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
  {
    int B = -1;
    for (int S = 0; S < N; ++S)
      if (F[S] > 1 && (B < 0 || F[S] > F[B]))
        B = S;
    const int Take = std::min(Sum - (1 << RansQ), int(F[B]) - 1);
    F[B] = uint16_t(F[B] - Take);
    Sum -= Take;
  }
  F[Big] = uint16_t(F[Big] + ((1 << RansQ) - Sum));
}

inline int
GammaLenC(uint32_t V)
{
  return 2 * Msb32(V) + 1;
}

/* the model from the histogram: per context the stored table or the patched default, whichever is cheaper
(KNormFreq6), and its serialization (KTabWrite6) */
void
BuildModelC(const std::vector<uint32_t>& Hist, bool UsePrior, const symset& Ss, model_c* M, bit_out* Tab)
{
  M->F.assign(size_t(Ss.NKeys), 0);
  M->Cum.assign(size_t(Ss.NKeys), 0);
  M->Choice.assign(size_t(Ss.NCtx), 0);
  const uint16_t* PriorFreq = Ss.Prior;
  int MaxPs = 99;
  if (Ss.D)
  { // set D: only the contexts whose smallest Ps is <= the largest one with symbols
    MaxPs = 0;
    for (int Cx = 0; Cx < Ss.NCtx; ++Cx)
    {
      int Bits;
      const int KB = Ss.Base(Cx, &Bits);
      if (KB < 0)
        continue;
      bool Any = false;
      for (int S = 0; S < (1 << Bits) && !Any; ++S)
        Any = Hist[size_t(KB + S)] != 0;
      if (Any)
        MaxPs = std::max(MaxPs, dset::CtxMinPs(Cx));
    }
    Tab->Gamma(uint32_t(MaxPs + 1));
  }
  for (int Cx = 0; Cx < Ss.NCtx; ++Cx)
  {
    int Bits;
    const int KB = Ss.Base(Cx, &Bits);
    if (KB < 0 || (Ss.D && dset::CtxMinPs(Cx) > MaxPs))
      continue;
    const int N = 1 << Bits;
    const uint32_t* C = &Hist[size_t(KB)];
    uint64_t Tot = 0;
    for (int S = 0; S < N; ++S)
      Tot += C[S];
    if (!Tot)
    {
      Tab->Put(0, 1);
      continue;
    }
    uint16_t Fs[256];
    NormFreqC(C, N, Fs);
    /* the patched default */
    int NPatch = 0, DBs = 0, DBf = 0;
    for (int S = 0; S < N; ++S)
    {
      const int Fd = UsePrior ? PriorFreq[KB + S] : 0;
      NPatch += (C[S] && !Fd) ? 1 : 0;
      if (Fd > DBf)
      {
        DBf = Fd;
        DBs = S;
      }
    }
    const bool DefOk = UsePrior && DBf > NPatch;
    uint16_t Fd[256];
    double BitsS = 0, BitsD = 0;
    int LenS = 2, LenD = 2, Nz = 0, Prev = -1, PrevP = -1;
    for (int S = 0; S < N; ++S)
    {
      int D = UsePrior ? PriorFreq[KB + S] : 0;
      const bool Pt = C[S] && !D;
      if (Pt)
        D = 1;
      if (S == DBs)
        D -= NPatch;
      Fd[S] = uint16_t(std::max(D, 0));
      if (C[S])
      {
        BitsS += double(C[S]) * (RansQ - std::log2(double(Fs[S])));
        BitsD += double(C[S]) * (RansQ - std::log2(double(std::max(D, 1))));
      }
      if (Fs[S])
      {
        LenS += GammaLenC(uint32_t(S - Prev)) + GammaLenC(Fs[S]);
        Prev = S;
        ++Nz;
      }
      if (Pt)
      {
        LenD += GammaLenC(uint32_t(S - PrevP));
        PrevP = S;
      }
    }
    LenS += GammaLenC(uint32_t(Nz));
    LenD += GammaLenC(uint32_t(NPatch + 1));
    const bool UseD = DefOk && BitsD + LenD <= BitsS + LenS;
    M->Choice[size_t(Cx)] = UseD ? 1 : 2;
    const uint16_t* Fc = UseD ? Fd : Fs;
    int Acc = 0;
    for (int S = 0; S < N; ++S)
    {
      M->F[size_t(KB + S)] = Fc[S];
      M->Cum[size_t(KB + S)] = uint16_t(Acc);
      Acc += Fc[S];
    }
    /* serialized */
    Tab->Put(UseD ? 1u : 3u, 2);
    if (UseD)
    {
      Tab->Gamma(uint32_t(NPatch + 1));
      int Pv = -1;
      for (int S = 0; S < N; ++S)
        if (C[S] && !(UsePrior ? PriorFreq[KB + S] : 0))
        {
          Tab->Gamma(uint32_t(S - Pv));
          Pv = S;
        }
    }
    else
    {
      Tab->Gamma(uint32_t(Nz));
      int Pv = -1;
      for (int S = 0; S < N; ++S)
        if (Fs[S])
        {
          Tab->Gamma(uint32_t(S - Pv));
          Tab->Gamma(Fs[S]);
          Pv = S;
        }
    }
  }
}

/* decoder tables of a context: cumulative (N + 1), LUT (2^LB first symbols per bucket) */
struct dec_ctx
{
  int Off = -1, Lut = -1, LB = 0;
};

struct dec_model
{
  std::vector<uint16_t> Cum;
  std::vector<uint8_t> Lut;
  std::vector<dec_ctx> C;
};

/* the set-D decoder's tables: per context one 32-bit entry, the byte offset of its cumulative table in one arena << 5
| a context without a table (bit 4: a one-symbol dummy table) | the slot shift of its LUT (bits 0..3); the LUT bytes
are stored reversed before the cumulative table (LUT[i] at Cum - 1 - i), the cumulative table ends with 2 padding
entries (the search reads 3 boundaries at once) */
struct dec_tabs_d
{
  std::vector<uint32_t> E;
  std::vector<uint16_t> Arena; // (the LUT bytes read through uint8_t pointers)
};

void
DecTablesD(const dec_model& M, int LutBits, dec_tabs_d* T)
{
  T->E.assign(M.C.size(), 0);
  T->Arena.clear();
  auto Add = [&](const uint16_t* Cum, int N, int LB) -> uint32_t { // (Cum: N + 1 entries); the byte offset
    const int Nb = 1 << LB;
    const size_t O = (2 * T->Arena.size() + size_t(Nb) + 1) / 2; // (in uint16 units)
    T->Arena.resize(O + size_t(N + 3), 0);
    uint16_t* Cc = T->Arena.data() + O;
    uint8_t* Lb = (uint8_t*)Cc; // (the LUT: Lb[-1 - bucket])
    for (int S = 0; S <= N; ++S)
      Cc[S] = Cum[S];
    Cc[N + 1] = Cc[N + 2] = 0xFFFFu;
    int S = 0;
    for (int B = 0; B < Nb; ++B)
    {
      const uint32_t Slot = uint32_t(B) << (RansQ - LB);
      while (S < N - 1 && Cc[S + 1] <= Slot)
        ++S;
      Lb[-1 - B] = uint8_t(S);
    }
    return uint32_t(2 * O);
  };
  const uint16_t Dummy[2] = { 0, uint16_t(1u << RansQ) };
  const uint32_t DOff = Add(Dummy, 1, 0);
  for (size_t Cx = 0; Cx < M.C.size(); ++Cx)
  {
    const dec_ctx& C = M.C[Cx];
    if (C.Off < 0)
    {
      T->E[Cx] = DOff << 5 | 16u | uint32_t(RansQ);
      continue;
    }
    int Bits = 0; // (the alphabet: 2^Bits)
    if (Cx < dset::NCtx)
      dset::KeyBase(int(Cx), &Bits);
    const int LB = std::min(Bits + 1, LutBits);
    T->E[Cx] = Add(&M.Cum[size_t(C.Off)], 1 << Bits, LB) << 5 | uint32_t(RansQ - LB);
  }
  T->Arena.resize(T->Arena.size() + 4, 0);
}

bool
ParseModelC(bit_in& Br, const symset& Ss, dec_model* M, std::string* Err)
{
  M->Cum.clear();
  M->Lut.clear();
  M->C.assign(size_t(Ss.NCtx), dec_ctx());
  const uint16_t* PriorFreq = Ss.Prior;
  const int MaxPs = Ss.D ? int(Br.Gamma()) - 1 : 99;
  for (int Cx = 0; Cx < Ss.NCtx; ++Cx)
  {
    int Bits;
    const int KB = Ss.Base(Cx, &Bits);
    if (KB < 0 || (Ss.D && dset::CtxMinPs(Cx) > MaxPs) || !Br.Get(1))
      continue;
    const int N = 1 << Bits;
    uint16_t F[256] = {};
    if (Br.Get(1))
    {
      const int Nz = int(Br.Gamma());
      int Prev = -1;
      for (int I = 0; I < Nz; ++I)
      {
        Prev += int(Br.Gamma());
        const uint32_t V = Br.Gamma();
        if (Prev >= 0 && Prev < N)
          F[Prev] = uint16_t(V);
      }
    }
    else
    {
      int Big = 0;
      for (int S = 0; S < N; ++S)
      {
        F[S] = PriorFreq[KB + S];
        if (F[S] > F[Big])
          Big = S;
      }
      const int Np = int(Br.Gamma()) - 1;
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
    for (int S = 0; S < N; ++S)
      Sum += F[S];
    if (Sum != (1 << RansQ))
    {
      *Err = "v6 model: bad frequency table";
      return false;
    }
    dec_ctx& D = M->C[size_t(Cx)];
    D.Off = int(M->Cum.size());
    D.Lut = int(M->Lut.size());
    D.LB = std::min(Bits + 1, 7);
    int Acc = 0;
    for (int S = 0; S < N; ++S)
    {
      M->Cum.push_back(uint16_t(Acc));
      Acc += F[S];
    }
    M->Cum.push_back(uint16_t(1 << RansQ));
    M->Cum.push_back(0xFFFFu); // (padding: the set-D search reads up to 2 entries past the end)
    M->Cum.push_back(0xFFFFu);
    int S = 0;
    for (int B = 0; B < (1 << D.LB); ++B)
    {
      const uint32_t Slot = uint32_t(B) << (RansQ - D.LB);
      while (S < N - 1 && M->Cum[size_t(D.Off + S + 1)] <= Slot)
        ++S;
      M->Lut.push_back(uint8_t(S));
    }
  }
  return true;
}

/* ---------------- the warp partition (the GPU's ChainCount / KChains) ---------------- */

int
ChainCountC(uint64_t Tot, int NU, double WarpFill)
{
  static const double WarpBits = getenv("IDX2GPU_RANS_WARPBITS") ? atof(getenv("IDX2GPU_RANS_WARPBITS")) : 131072.0;
  static const double WarpSyms = getenv("IDX2GPU_RANS_WARPSYMS") ? atof(getenv("IDX2GPU_RANS_WARPSYMS")) : 1800.0;
  static const double FillEnv = getenv("IDX2GPU_RANS_WARPFILL") ? atof(getenv("IDX2GPU_RANS_WARPFILL")) : 2272.0;
  const double Fill = WarpFill > 0 ? WarpFill : FillEnv;
  const double Nw0 = std::max(double(Tot) * 2.0 / WarpBits, std::min(double(Tot) / WarpSyms, Fill));
  return NU ? int(std::min<double>(std::max(1.0, std::floor(Nw0 + 0.5)), double(NU))) : 0;
}

#if defined(IDX2V6_STUDY)
#include "idx2V6Study.inc"
#endif

/* ---------------- per-unit work of the encoder ---------------- */

constexpr int MaxDepthC = 16;

struct unit_out
{
  std::vector<uint32_t> Tail; // the unit's tail bits (word array)
  uint32_t TailBits = 0;
  uint8_t E = 0;
  uint32_t Syms = 0, Cost = 0;
  bool Err = false;
  std::vector<uint16_t> Keys; // the symbols (compact keys), frame by frame (depth by depth, nodes in order)
  std::vector<uint8_t> Fr;    // per frame: its last step + 1 (bits 0..5), the first step implied (bit 7)
  uint16_t NFr[MaxDepthC] = {}; // frames per depth
};

struct unit_ws
{
  uint64_t Cy[5] = {}; // (IDX2V6_PROF: cycles of gather, planes, frames, tails, the rest)
  std::vector<uint32_t> Mg;
  std::vector<uint8_t> Neg;
  std::vector<int8_t> V;
  std::vector<uint64_t> TW;   // the tail bits
  std::vector<uint16_t> Keys; // the symbols
  std::vector<uint8_t> Fr;    // the frames
};

/* set D: the steps of a frame (its byte: bit 0 M, bit 1 S, bits 2..4 the d count; steps M 0, S 1, d 2 + j) */
inline int
DStepsC(uint32_t Fl)
{
  return (Fl >> 2) ? 2 + int(Fl >> 2) : (Fl & 2) ? 2 : (Fl & 1) ? 1 : 0;
}

/* One unit: gather (raster order, weighted) to leaf order, quantize, node planes, the symbols of its frames (compact
keys + per frame (first step implied, last step)), the histogram, the tails. The symbols of a frame are coded at the
steps S0..Last (S0 = 1 when the first mask is implied: a single existing child), every step of that range codes one. */
template <typename Real> void
EncodeUnit(const layout& Ly, int U, const Real* A, const int LD[3], int Cut, double Rounding, bool JR, bool DS,
           int8_t* VOut, unit_out* Out, uint32_t* Hist, unit_ws& Ws)
{
  const sym_tabs& St = SymTabs();
  const unit_geo& G = Ly.U[size_t(U)];
  const tree_desc& T = Ly.Plan.Trees[size_t(G.Tree)];
  const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
  const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
  const int NL = T.NLeaves, H = T.Height;
  Out->E = 0;
  Out->TailBits = 0;
  Out->Tail.clear();
  Out->Syms = 0;
  Out->Cost = 0;
  Out->Keys.clear();
  Out->Fr.clear();
  memset(Out->NFr, 0, sizeof(Out->NFr));
  uint64_t C0 = CyNow();
  if (Ws.Mg.size() < size_t(NL))
  {
    Ws.Mg.resize(size_t(NL));
    Ws.Neg.resize(size_t(NL));
  }
  Ws.V.resize(size_t(T.NNodes));
  uint32_t* Mg = Ws.Mg.data();
  uint8_t* Neg = Ws.Neg.data();
  int8_t* Vu = Ws.V.data();
  int8_t* Lp = Vu + T.NodeBase[H];
  const double* Wx = &Ly.Plan.Weights[size_t(Cd.WBase[0])];
  const double* Wy = &Ly.Plan.Weights[size_t(Cd.WBase[1])];
  const double* Wz = &Ly.Plan.Weights[size_t(Cd.WBase[2])];
  const uint32_t* Inv = Ly.InvLeaf[size_t(G.Tree)].data();
  const double Scale = std::ldexp(1.0, -Cut);
  { /* empty units first (a read-only pass): every floor(|V| Scale + Rounding) is 0 (monotone in |V|) */
    double Mx = 0;
    const int Sx = S.Strd[0];
    for (int Z = 0; Z < G.SbV[2]; ++Z)
    {
      const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
      for (int Y = 0; Y < G.SbV[1]; ++Y)
      {
        const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
        const double Wyz = Wy[Py] * Wz[Pz];
        const Real* Row = A + (int64_t(Pz) * LD[1] + Py) * LD[0] + G.O[0] + S.From[0];
        const double* Wr = Wx + G.O[0] + S.From[0];
        for (int X = 0; X < G.SbV[0]; ++X)
        {
          const double Av = std::fabs((Wr[X * Sx] * Wyz) * double(Row[X * Sx]));
          Mx = Av > Mx ? Av : Mx;
        }
      }
    }
    if (!(Mx * Scale + Rounding >= 1.0))
    {
      Ws.Cy[0] += CyNow() - C0;
      return;
    }
  }
  if (size_t(G.SbV[0]) * size_t(G.SbV[1]) * size_t(G.SbV[2]) != size_t(NL))
  { // (leaves outside the valid extent)
    memset(Mg, 0, size_t(NL) * 4);
    memset(Neg, 0, size_t(NL));
  }
  /* gather in raster order, weighted, quantized, to leaf order (magnitude, sign) */
  uint32_t OrAll = 0;
  bool Big = false;
  for (int Z = 0; Z < G.SbV[2]; ++Z)
  {
    const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
    for (int Y = 0; Y < G.SbV[1]; ++Y)
    {
      const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
      const double Wyz = Wy[Py] * Wz[Pz];
      const Real* Row = A + (int64_t(Pz) * LD[1] + Py) * LD[0] + G.O[0] + S.From[0];
      const double* Wr = Wx + G.O[0] + S.From[0];
      const uint32_t* IRow = Inv + (int64_t(Z) * T.D[1] + Y) * T.D[0];
      const int Sx = S.Strd[0];
      for (int X = 0; X < G.SbV[0]; ++X)
      {
        const double Vv = (Wr[X * Sx] * Wyz) * double(Row[X * Sx]);
        double Q = std::fabs(Vv) * Scale + Rounding;
        if (!(Q < 4294967296.0))
        {
          Big = Big || Q == Q; // (NaN: zero)
          Q = 0;
        }
        const uint32_t M = uint32_t(Q);
        const uint32_t L = IRow[X];
        Mg[L] = M;
        Neg[L] = Vv < 0;
        OrAll |= M;
      }
    }
  }
  {
    const uint64_t C1 = CyNow();
    Ws.Cy[0] += C1 - C0;
    C0 = C1;
  }
  if (Big)
  {
    Out->Err = true; // more than 32 planes in a unit
    return;
  }
  if (!OrAll)
    return;
  const int Root = 31 - Clz32(OrAll);
  for (int I = 0; I < NL; ++I)
    Lp[I] = int8_t((31 - Clz32(Mg[I] | 1u)) - (Mg[I] == 0)); // (-1: zero)
  /* internal node planes: the max of the children */
  for (int D = H - 1; D >= 0; --D)
  {
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int8_t* Ch = Vu + T.NodeBase[D + 1];
    int8_t* Pn = Vu + T.NodeBase[D];
    if (Nc == 8)
      for (int J = 0; J < Nd; ++J, Ch += 8)
      {
        const int8_t A0 = std::max(Ch[0], Ch[1]), A1 = std::max(Ch[2], Ch[3]), A2 = std::max(Ch[4], Ch[5]),
                     A3 = std::max(Ch[6], Ch[7]);
        Pn[J] = std::max(std::max(A0, A1), std::max(A2, A3));
      }
    else
      for (int J = 0; J < Nd; ++J, Ch += Nc)
      {
        int8_t Mx = Ch[0];
        for (int C = 1; C < Nc; ++C)
          Mx = std::max(Mx, Ch[C]);
        Pn[J] = Mx;
      }
  }
  {
    const uint64_t C1 = CyNow();
    Ws.Cy[1] += C1 - C0;
    C0 = C1;
  }
  /* the frames: symbols, histogram, the warp-partition cost (per depth frames x (2 + the longest frame)) */
  size_t MaxK = 0;
  for (int D = 0; D < H; ++D)
    MaxK += size_t(T.NodeBase[D + 1] - T.NodeBase[D]) * size_t(DS ? 10 : Root + 2); // (set D: <= 10 per frame)
  if (Ws.Keys.size() < MaxK)
    Ws.Keys.resize(MaxK);
  if (Ws.Fr.size() < size_t(T.NNodes))
    Ws.Fr.resize(size_t(T.NNodes));
  uint16_t* Kp = Ws.Keys.data();
  uint8_t* Fp = Ws.Fr.data();
  uint8_t Nam1[34] = {}; // per plane + 1: the children whose plane it is ([0]: the insignificant children)
  uint32_t Cost = 0;
  for (int D = 0; D < H && DS; ++D)
  { /* symbol set D (idx2V6.h): M0, the significant others, their d, the refinement bits of M0 */
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int Hc = std::min(H - D - 1, 3);
    const bool Leafy = D + 1 == H;
    const uint32_t ExFull = (1u << Nc) - 1u;
    const uint8_t* Fp0 = Fp;
    int MaxSt = 0;
    auto PutD = [&](int Cx, uint32_t Sy) {
      const uint32_t Ky = uint32_t(St.DKey[Cx]) + Sy;
      *Kp++ = uint16_t(Ky);
      ++Hist[Ky];
    };
    for (int J = 0; J < Nd; ++J)
    {
      const int Ps = D == 0 ? Root : int(Vu[T.NodeBase[D] + J]);
      if (Ps < 0)
        continue;
      const int8_t* Pk = Vu + T.NodeBase[D + 1] + J * Nc;
#if defined(IDX2V6_AVX2)
      if (Leafy && Nc == 8 && G.Full)
      { /* a group of 8 existing leaves: M0, the significant leaves, the refinement bits from vector compares and
        shifts */
        const __m128i P8 = _mm_loadl_epi64((const __m128i*)Pk);
        const uint32_t M0 = uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi8(P8, _mm_set1_epi8(char(Ps))))) & 0xFFu;
        const uint32_t Sig = ~uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi8(P8, _mm_set1_epi8(-1)))) & 0xFFu;
        const int Psb = PlaneBucket(Ps);
        PutD(dset::CtxM(0, Psb, 8), M0);
        uint32_t Fl = 1;
        if (Ps >= 1)
        {
          const __m256i Mv = _mm256_loadu_si256((const __m256i*)(Mg + J * 8));
          const uint32_t Rf = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(
                                _mm256_slli_epi32(_mm256_srl_epi32(Mv, _mm_cvtsi32_si128(Ps - 1)), 31)))) & M0;
          const uint32_t R = 0xFFu & ~M0, SR = Sig & R;
          const int NR = St.Pop[R];
          PutD(dset::CtxSF(Psb, NR), St.Cmp[R << 8 | SR] | (uint32_t(St.Cmp[M0 << 8 | Rf]) << NR));
          Fl |= 2u;
          if (Ps >= 2 && SR)
          { // d: 2 (Ps - 1 - Pc) + bit Pc - 1 (Pc >= 1)
            const __m256i Sh = _mm256_sub_epi32(_mm256_cvtepi8_epi32(P8), _mm256_set1_epi32(1)); // (Pc - 1; -1: 0)
            const uint32_t Rb = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_srlv_epi32(Mv, Sh), 31))));
            const int Psc = dset::PsClass(Ps), N0b = dset::N0B(St.Pop[M0]);
            const uint32_t Kb = uint32_t(St.DKey[dset::CtxD(0, Psc, 0, N0b)]);
            const uint32_t Ks = uint32_t(St.DKey[dset::CtxD(0, Psc, 1, N0b)]) - Kb; // (the previous-d stride)
            uint32_t Pv = 0;
            for (uint32_t Rr = SR; Rr; Rr &= Rr - 1)
            {
              const int C = Ctz32(Rr);
              const uint32_t Dv = uint32_t(Ps - 1 - Pk[C]);
              const uint32_t Ky = Kb + Pv * Ks + 2 * Dv + ((Rb >> C) & 1u);
              *Kp++ = uint16_t(Ky);
              ++Hist[Ky];
              Pv = Dv < 3 ? Dv + 1 : 4;
            }
            Fl |= uint32_t(St.Pop[SR]) << 2;
          }
        }
        *Fp++ = uint8_t(Fl);
        MaxSt = std::max(MaxSt, DStepsC(Fl));
        continue;
      }
#endif
      uint32_t Ex = ExFull;
      if (!G.Full)
      {
        Ex = 0;
        for (int C = 0; C < Nc; ++C)
          if (ChildExists(Ly, G, T, D, J, C))
            Ex |= 1u << C;
      }
      uint32_t M0 = 0, Sig = 0;
      for (int C = 0; C < Nc; ++C)
        if ((Ex >> C) & 1u)
        {
          Sig |= uint32_t(Pk[C] >= 0) << C;
          M0 |= uint32_t(Pk[C] == Ps) << C;
        }
      const int NEx = St.Pop[Ex], Psb = PlaneBucket(Ps), N0 = St.Pop[M0];
      const uint16_t* K0 = Kp;
      auto Put = [&](int Cx, uint32_t Sy) {
        const uint32_t Ky = uint32_t(St.DKey[Cx]) + Sy;
        *Kp++ = uint16_t(Ky);
        ++Hist[Ky];
      };
      /* the steps: M 0, S 1, d 2 + j; Fr: bit 0 M, bit 1 S, bits 2..4 the d count */
      uint32_t Fl = 0;
      if (NEx >= 2)
      {
        Put(dset::CtxM(Hc, Psb, NEx), St.Cmp[Ex << 8 | M0]);
        Fl |= 1u;
      }
      const uint32_t R = Ex & ~M0, SR = Ps >= 1 ? Sig & R : 0u;
      if (Ps >= 1 && (Leafy || R))
      { // S (leaves: | the refinement bits of M0 << |R|)
        uint32_t Sy = St.Cmp[R << 8 | SR];
        if (Leafy)
        {
          uint32_t Rf = 0;
          for (uint32_t Mm = M0; Mm; Mm &= Mm - 1)
          {
            const int C = Ctz32(Mm);
            Rf |= ((Mg[J * Nc + C] >> (Ps - 1)) & 1u) << C;
          }
          Sy |= uint32_t(St.Cmp[M0 << 8 | Rf]) << St.Pop[R];
          Put(dset::CtxSF(Psb, St.Pop[R]), Sy);
        }
        else
          Put(dset::CtxS(Hc, Psb, St.Pop[R]), Sy);
        Fl |= 2u;
      }
      if (Ps >= 2 && SR)
      {
        const int Psc = dset::PsClass(Ps), N0b = dset::N0B(N0);
        int Pd = -1;
        for (uint32_t Rr = SR; Rr; Rr &= Rr - 1)
        {
          const int C = Ctz32(Rr), Pc = Pk[C], Dv = Ps - 1 - Pc;
          uint32_t Sy = uint32_t(Dv);
          if (Leafy)
            Sy = 2 * Sy + (Pc >= 1 ? (Mg[J * Nc + C] >> (Pc - 1)) & 1u : 0u);
          Put(dset::CtxD(Hc, Psc, dset::PrevB(Pd), N0b), Sy);
          Pd = Dv;
        }
        Fl |= uint32_t(St.Pop[SR]) << 2;
      }
      (void)K0;
      *Fp++ = uint8_t(Fl);
      MaxSt = std::max(MaxSt, DStepsC(Fl));
    }
    const int NF = int(Fp - Fp0);
    Out->NFr[D] = uint16_t(NF);
    Cost += uint32_t(NF) * uint32_t(2 + MaxSt);
  }
  for (int D = 0; D < H && !DS; ++D)
  {
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int Hc = std::min(H - D - 1, 3);
    const bool Leafy = D + 1 == H;
    const uint32_t ExFull = (1u << Nc) - 1u;
    const uint8_t* Fp0 = Fp;
    int MaxSt = 0;
    for (int J = 0; J < Nd; ++J)
    {
      const int Ps = D == 0 ? Root : int(Vu[T.NodeBase[D] + J]);
      if (Ps < 0)
        continue;
      const int8_t* Pk = Vu + T.NodeBase[D + 1] + J * Nc;
#if defined(IDX2V6_SSE2)
      if (Leafy && Nc == 8 && G.Full)
      { /* a leaf group of 8 existing leaves: new at plane B = the leaves whose plane is B */
        const __m128i P8 = _mm_loadl_epi64((const __m128i*)Pk);
        const __m128i Pu = _mm_add_epi8(P8, _mm_set1_epi8(1)); // 0: not significant
        const __m128i Z0 = _mm_cmpeq_epi8(Pu, _mm_setzero_si128());
        const bool Ins = (_mm_movemask_epi8(Z0) & 0xFF) != 0;
        __m128i Pm = _mm_or_si128(Pu, Z0);
        Pm = _mm_min_epu8(Pm, _mm_srli_epi64(Pm, 32));
        Pm = _mm_min_epu8(Pm, _mm_srli_epi64(Pm, 16));
        Pm = _mm_min_epu8(Pm, _mm_srli_epi64(Pm, 8));
        const int MinP = (_mm_cvtsi128_si32(Pm) & 0xFF) - 1;
        const int Last = FrameLastStep(Ps, 0, 0xFFu, JR, MinP, Ins);
        *Fp++ = uint8_t(Last + 1);
        MaxSt = std::max(MaxSt, Last + 1);
        const int Psb = PlaneBucket(Ps);
        const int32_t* MK = St.MKey + Psb;
        const __m128i One = _mm_set1_epi8(1);
        __m128i Bv = _mm_set1_epi8(char(Ps));
        uint32_t New = uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi8(P8, Bv))) & 0xFFu;
        {
          const uint32_t Ky = uint32_t(MK[8 * NPsb]) + St.Cmp[0xFF00u | New];
          *Kp++ = uint16_t(Ky);
          ++Hist[Ky];
        }
        uint32_t SigA = New;
        int Sx = 1;
        if (JR && Ps >= 1)
        { /* the joint step (Last >= 1) */
          Bv = _mm_sub_epi8(Bv, One);
          New = uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi8(P8, Bv))) & 0xFFu;
          uint32_t Ref = 0;
          for (uint32_t Mm = SigA; Mm; Mm &= Mm - 1)
          {
            const int C = Ctz32(Mm);
            Ref |= ((Mg[J * 8 + C] >> (Ps - 1)) & 1u) << C;
          }
          const uint32_t Cand = 0xFFu & ~SigA;
          const int NC = St.Pop[Cand];
          const uint32_t Vs = St.Cmp[Cand << 8 | New] | (uint32_t(St.Cmp[SigA << 8 | Ref]) << NC);
          const uint32_t Ky = uint32_t(St.JKey[NC * NPsb + Psb]) + Vs;
          *Kp++ = uint16_t(Ky);
          ++Hist[Ky];
          SigA |= New;
          Sx = 2;
        }
        for (; Sx <= Last; ++Sx)
        {
          Bv = _mm_sub_epi8(Bv, One);
          New = uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi8(P8, Bv))) & 0xFFu;
          const uint32_t Cand = 0xFFu & ~SigA;
          const uint32_t Ky = uint32_t(MK[((Sx < 3 ? Sx : 3) * NCandV + St.Pop[Cand]) * NPsb]) + St.Cmp[Cand << 8 | New];
          *Kp++ = uint16_t(Ky);
          ++Hist[Ky];
          SigA |= New;
        }
        continue;
      }
#endif
      uint32_t Ex = ExFull;
      if (!G.Full)
      {
        Ex = 0;
        for (int C = 0; C < Nc; ++C)
          if (ChildExists(Ly, G, T, D, J, C))
            Ex |= 1u << C;
      }
      int MinP = 99;
      for (int C = 0; C < Nc; ++C)
      {
        const int P = Pk[C];
        const uint32_t Bit = ((Ex >> C) & 1u) << C;
        Nam1[P + 1] = uint8_t(Nam1[P + 1] | Bit);
        MinP = (Bit && P >= 0 && P < MinP) ? P : MinP;
      }
      const bool Ins = Nam1[0] != 0;
      const int Last = FrameLastStep(Ps, Hc, Ex, JR, MinP, Ins);
      const int S0 = St.Pop[Ex] == 1 ? 1 : 0;
      *Fp++ = uint8_t((Last + 1) | (S0 << 7));
      MaxSt = std::max(MaxSt, Last + 1);
      const int Psb = PlaneBucket(Ps);
      const int32_t* MK = St.MKey + Hc * NS * NCandV * NPsb + Psb;
      uint32_t SigA = 0;
      int Sx = 0;
      if (S0)
      {
        SigA = Nam1[Ps + 1];
        Sx = 1;
      }
      if (JR && Leafy && Ps >= 1 && Last >= 1)
      {
        if (Sx == 0)
        {
          const uint32_t Cand = Ex;
          const uint32_t Ky = uint32_t(MK[St.Pop[Cand] * NPsb]) + St.Cmp[Cand << 8 | Nam1[Ps + 1]];
          *Kp++ = uint16_t(Ky);
          ++Hist[Ky];
          SigA = Nam1[Ps + 1];
        }
        /* the joint step: the candidates' mask at Ps - 1 and bit Ps - 1 of the leaves significant at Ps */
        uint32_t Ref = 0;
        for (uint32_t Mm = SigA; Mm; Mm &= Mm - 1)
        {
          const int C = Ctz32(Mm);
          Ref |= ((Mg[J * Nc + C] >> (Ps - 1)) & 1u) << C;
        }
        const uint32_t Cand = Ex & ~SigA;
        const int NC = St.Pop[Cand];
        const uint32_t Vs = St.Cmp[Cand << 8 | Nam1[Ps]] | (uint32_t(St.Cmp[SigA << 8 | Ref]) << NC);
        const uint32_t Ky = uint32_t(St.JKey[NC * NPsb + Psb]) + Vs;
        *Kp++ = uint16_t(Ky);
        ++Hist[Ky];
        SigA |= Nam1[Ps];
        Sx = 2;
      }
      for (; Sx <= Last; ++Sx)
      {
        const uint32_t Cand = Ex & ~SigA;
        const uint32_t New = Nam1[Ps - Sx + 1];
        const uint32_t Ky = uint32_t(MK[((Sx < 3 ? Sx : 3) * NCandV + St.Pop[Cand]) * NPsb]) + St.Cmp[Cand << 8 | New];
        *Kp++ = uint16_t(Ky);
        ++Hist[Ky];
        SigA |= New;
      }
      for (int C = 0; C < Nc; ++C)
        Nam1[Pk[C] + 1] = 0;
    }
    const int NF = int(Fp - Fp0);
    Out->NFr[D] = uint16_t(NF);
    Cost += uint32_t(NF) * uint32_t(2 + MaxSt);
  }
  Out->Keys.assign(Ws.Keys.data(), Kp);
  Out->Fr.assign(Ws.Fr.data(), Fp);
#if defined(IDX2V6_STUDY)
  v6study::Unit(Ly, G, T, Vu, Mg, Neg, Root, JR);
#endif
  {
    const uint64_t C1 = CyNow();
    Ws.Cy[2] += C1 - C0;
    C0 = C1;
  }
  /* joint first refinement flags in the leaf planes; the tails (the sign, then the bits below the MSB except the
  first refinement bit of a joint symbol) */
  const size_t NTw = (size_t(NL) * 33 + 63) / 64 + 2;
  if (Ws.TW.size() < NTw)
    Ws.TW.resize(NTw);
  uint64_t* Wp = Ws.TW.data();
  uint64_t Acc = 0;
  int NAcc = 0;
  auto Put = [&](uint64_t V, int N) { // N <= 33, V < 2^N
    Acc |= V << NAcc;
    NAcc += N;
    if (NAcc >= 64)
    {
      *Wp++ = Acc;
      NAcc -= 64;
      Acc = V >> (N - NAcc);
    }
  };
  if (H == 0)
  {
    const uint32_t M = Mg[0];
    Put(uint64_t(Neg[0]) | (uint64_t(M & ((1u << Root) - 1u)) << 1), 1 + Root);
    Lp[0] = int8_t(Root); // (no frames: the plane is the exponent)
  }
  else
  {
    const int NcL = T.NChildren[H - 1], NG = T.NodeBase[H] - T.NodeBase[H - 1];
    const int8_t* Par = Vu + T.NodeBase[H - 1];
    for (int J = 0; J < NG; ++J)
    {
      const int Pp = Par[J];
      if (Pp < 0)
        continue; // (no significant leaf in the group)
      const int Jb = (JR && Pp >= 1) ? Pp : 99; // (leaves at the parent's plane >= 1: joint refinement)
      for (int I = J * NcL, E1 = I + NcL; I < E1; ++I)
      {
        const int L = Lp[I];
        if (L < 0)
          continue;
        const uint32_t M = Mg[I];
        const bool Jf = DS ? L >= 1 : L == Jb; // (set D: every first refinement bit is in a symbol)
        const int Ec = L - int(Jf); // (raw bits below the MSB)
        Put(uint64_t(Neg[I]) | (uint64_t(M & ((1u << Ec) - 1u)) << 1), 1 + Ec);
        if (Jf)
          Lp[I] = int8_t(uint8_t(L) | 0x40u | (((M >> (L - 1)) & 1u) << 5));
      }
    }
  }
  const uint64_t TBits = uint64_t(Wp - Ws.TW.data()) * 64 + uint64_t(NAcc);
  *Wp = Acc;
  Out->E = uint8_t(Root + 1);
  Out->TailBits = uint32_t(TBits);
  Out->Tail.resize((TBits + 31) / 32 + 1, 0);
  memcpy(Out->Tail.data(), Ws.TW.data(), (TBits + 7) / 8);
  Out->Syms = uint32_t(Out->Keys.size());
  Out->Cost = Cost;
  if (VOut)
    memcpy(VOut, Vu, size_t(T.NNodes));
  Ws.Cy[3] += CyNow() - C0;
}

/* the units of a level, brick by brick (the subbands of a brick share its region of the level array) */
std::vector<int>
LevelUnits(const layout& Ly, int L)
{
  std::vector<const chunk_desc*> Cs;
  int NB = 0;
  for (const chunk_desc& Cd : Ly.Plan.Chunks)
    if (Cd.Level == L)
    {
      Cs.push_back(&Cd);
      NB = std::max(NB, Cd.NUnits);
    }
  std::vector<int> Us;
  static const int Order = getenv("IDX2V6_ORDER") ? atoi(getenv("IDX2V6_ORDER")) : 0;
  if (Order == 0)
  {
    for (const chunk_desc* Cd : Cs)
      for (int Bk = 0; Bk < Cd->NUnits; ++Bk)
        Us.push_back(Cd->UnitBase + Bk);
    return Us;
  }
  for (int Bk = 0; Bk < NB; ++Bk)
    for (const chunk_desc* Cd : Cs)
      if (Bk < Cd->NUnits)
        Us.push_back(Cd->UnitBase + Bk);
  return Us;
}

/* the low pass of a level (even positions along the transformed axes) */
template <typename Real> void
ExtractLow(const Real* A, const int D[3], Real* B, const int Dn[3], int Axes, int NT)
{
  const int S0 = (Axes & 1) ? 2 : 1, S1 = (Axes & 2) ? 2 : 1, S2 = (Axes & 4) ? 2 : 1;
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
  for (int Z = 0; Z < Dn[2]; ++Z)
    for (int Y = 0; Y < Dn[1]; ++Y)
    {
      const Real* Src = A + (int64_t(Z * S2) * D[1] + Y * S1) * D[0];
      Real* Dst = B + (int64_t(Z) * Dn[1] + Y) * Dn[0];
      for (int X = 0; X < Dn[0]; ++X)
        Dst[X] = Src[X * S0];
    }
}

template <typename Real> void
InsertLow(Real* A, const int D[3], const Real* B, const int Dn[3], int Axes, int NT)
{
  const int S0 = (Axes & 1) ? 2 : 1, S1 = (Axes & 2) ? 2 : 1, S2 = (Axes & 4) ? 2 : 1;
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
  for (int Z = 0; Z < Dn[2]; ++Z)
    for (int Y = 0; Y < Dn[1]; ++Y)
    {
      Real* Dst = A + (int64_t(Z * S2) * D[1] + Y * S1) * D[0];
      const Real* Src = B + (int64_t(Z) * Dn[1] + Y) * Dn[0];
      for (int X = 0; X < Dn[0]; ++X)
        Dst[X * S0] = Src[X];
    }
}

static void
DumpLevel(const char* Prefix, const char* Tag, int L, const void* Data, size_t Bytes)
{
  const std::string Fn = std::string(Prefix) + "." + Tag + ".L" + std::to_string(L) + ".raw";
  if (FILE* F = fopen(Fn.c_str(), "wb"))
  {
    fwrite(Data, 1, Bytes, F);
    fclose(F);
  }
}

static void
DumpUnits(const char* Fn, const layout& Ly, const int8_t* V, const uint8_t* E, const uint64_t* UnitOff,
          const uint8_t* Pay, size_t PayBytes)
{ // debug: per unit, its exponent, tail bits, a hash of its leaf bytes and of its tail bits
  FILE* F = fopen(Fn, "w");
  if (!F)
    return;
  for (size_t U = 0; U < Ly.U.size(); ++U)
  {
    const unit_geo& G = Ly.U[U];
    const tree_desc& T = Ly.Plan.Trees[size_t(G.Tree)];
    const int8_t* Lp = &V[size_t(Ly.NodeOff[U]) + size_t(T.NodeBase[T.Height])];
    uint64_t Hv = 1469598103934665603ull, Ht = Hv;
    for (int I = 0; I < T.NLeaves; ++I)
      Hv = (Hv ^ uint8_t(E[U] ? Lp[I] : -1)) * 1099511628211ull;
    for (uint64_t B = UnitOff[U]; B < UnitOff[U + 1]; B += 16)
      Ht = (Ht ^ GetRunC(Pay, PayBytes, B, int(std::min<uint64_t>(16, UnitOff[U + 1] - B)))) * 1099511628211ull;
    fprintf(F, "%zu %d %llu %016llx %016llx\n", U, int(E[U]), (unsigned long long)(UnitOff[U + 1] - UnitOff[U]),
            (unsigned long long)Hv, (unsigned long long)Ht);
  }
  fclose(F);
}

/* the frames of a warp at one depth: (unit, node, plane), in unit order then node order */
struct wframe
{
  int U, Node, Ps;
};

template <typename Real> bool
CompressT(const void* In, const int Dims[3], bool F64In, double Tolerance, const cpu_options& O, layout& Ly,
          stream_header* Hd, std::vector<uint8_t>* Out, std::string* Err)
{
  const plan_desc& D = Ly.Plan.Desc;
  const int NT = std::max(1, O.NThreads);
  const int64_t NV = int64_t(Dims[0]) * Dims[1] * Dims[2];
  const bool JR = O.JR != 0, DS = O.SymSet == 1;
  const symset Ss = SymSet(DS);
  idx2::SetLiftThreads(NT);
  prof Pf;
  /* the working array: the data minus the center */
  idx2::volume A0;
  idx2::Resize(&A0, v3i(Dims[0], Dims[1], Dims[2]), sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64);
  {
    Real* Dst = (Real*)A0.Buffer.Data;
    const Real C = Real(Hd->Center);
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
    for (int64_t I = 0; I < NV; ++I)
      Dst[I] = (F64In ? Real(((const double*)In)[I]) : Real(((const float*)In)[I])) - C;
  }
  const idx2::wavelet_kind Kind = idx2::wavelet_kind::Cdf97;
  for (int Ax = 0; Ax < 3; ++Ax)
    if (D.SepAxes & (1 << Ax))
      idx2::SeparableLift(true, &A0, Ax, D.SepPasses, Kind);
  Pf.Mark("center+sep");
  const int Cut = Hd->Cut;
  const double Rounding = D.Rounding64 / 64.0;
  const int NU = D.NUnits;
  const bool DumpU = getenv("IDX2V6_DUMPU") != nullptr;
  std::vector<int8_t> V; // (debug: every unit's node planes)
  if (DumpU)
    V.assign(size_t(Ly.TotNodes) + 16, int8_t(-1));
  std::vector<unit_out> Uo(static_cast<size_t>(NU));
  std::vector<std::vector<uint32_t>> HistT(size_t(NT), std::vector<uint32_t>(size_t(Ss.NKeys), 0));
  std::atomic<int> Bad(0);
  uint64_t CyTot[4] = {};
  idx2::volume Cur = A0;
  for (int L = 0; L < D.NLevels; ++L)
  {
    const level_desc& Lv = D.Levels[L];
    idx2::ForwardBrickLift(&Cur, v3i(Lv.D[0], Lv.D[1], Lv.D[2]), Lv.Passes, Kind, D.Axes);
    Pf.Mark("lift");
    if (const char* Dp = getenv("IDX2V6_DUMPL")) // debug: the coefficients of each level
      DumpLevel(Dp, "enc", L, Cur.Buffer.Data, size_t(Lv.D[0]) * Lv.D[1] * Lv.D[2] * sizeof(Real));
    /* the units of this level */
    const std::vector<int> Us = LevelUnits(Ly, L);
    const Real* Ar = (const Real*)Cur.Buffer.Data;
#pragma omp parallel num_threads(NT) if (NT > 1)
    {
      unit_ws Ws;
#ifdef _OPENMP
      const int Tid = omp_get_thread_num();
#else
      const int Tid = 0;
#endif
#pragma omp for schedule(dynamic, 4) nowait
      for (int64_t I = 0; I < int64_t(Us.size()); ++I)
      {
        const int U = Us[size_t(I)];
        EncodeUnit<Real>(Ly, U, Ar, Lv.D, Cut, Rounding, JR, DS, DumpU ? &V[size_t(Ly.NodeOff[size_t(U)])] : nullptr,
                         &Uo[size_t(U)], HistT[size_t(Tid)].data(), Ws);
        if (Uo[size_t(U)].Err)
          ++Bad;
      }
      if (Pf.On)
      {
#pragma omp critical
        for (int K = 0; K < 4; ++K)
          CyTot[K] += Ws.Cy[K];
      }
    }
    Pf.Mark("units");
    if (L + 1 < D.NLevels)
    {
      const level_desc& Nx = D.Levels[L + 1];
      idx2::volume Nv;
      idx2::Resize(&Nv, v3i(Nx.D[0], Nx.D[1], Nx.D[2]), Cur.Type);
      ExtractLow<Real>((const Real*)Cur.Buffer.Data, Lv.D, (Real*)Nv.Buffer.Data, Nx.D, D.Axes, NT);
      idx2::Dealloc(&Cur);
      Cur = Nv;
    }
  }
  idx2::Dealloc(&Cur);
  if (Bad)
  {
    *Err = "more than 32 bit planes in a unit (not supported yet)";
    return false;
  }
  /* the histogram, the model */
  std::vector<uint32_t> Hist(size_t(Ss.NKeys), 0);
  for (int T = 0; T < NT; ++T)
    for (int K = 0; K < Ss.NKeys; ++K)
      Hist[size_t(K)] += HistT[size_t(T)][size_t(K)];
  HistT.clear();
  if (const char* Tf = getenv("IDX2V6_HIST"))
  { // (training: the histogram by compact key, u32, appended)
    if (FILE* Fo = fopen(Tf, "ab"))
    {
      fwrite(Hist.data(), 4, Hist.size(), Fo);
      fclose(Fo);
    }
  }
  model_c Mo;
  bit_out TabBits;
  BuildModelC(Hist, O.UsePrior != 0, Ss, &Mo, &TabBits);
  /* per key: the frequency, the cumulative frequency, ceil(2^45 / frequency) (exact X / F = X * R >> 45 for 32-bit
  X and F <= 2^12: the error X * (R F - 2^45) < 2^44) */
  struct ekey
  {
    uint16_t F, Cm;
  };
  std::vector<ekey> EK(static_cast<size_t>(Ss.NKeys));
  for (int K = 0; K < Ss.NKeys; ++K)
    EK[size_t(K)] = { Mo.F[size_t(K)], Mo.Cum[size_t(K)] };
  std::vector<uint64_t> Rcp((size_t(1) << RansQ) + 1, 0);
  for (uint64_t F = 1; F <= (uint64_t(1) << RansQ); ++F)
    Rcp[size_t(F)] = ((uint64_t(1) << 45) + F - 1) / F;
  Pf.Mark("model");
  /* the payload: the tails, unit by unit */
  std::vector<uint64_t> UnitOff(size_t(NU) + 1, 0);
  uint64_t TotSym = 0;
  std::vector<uint64_t> BaseW(size_t(NU) + 1, 0);
  for (int U = 0; U < NU; ++U)
  {
    UnitOff[size_t(U) + 1] = UnitOff[size_t(U)] + Uo[size_t(U)].TailBits;
    TotSym += Uo[size_t(U)].Syms;
    BaseW[size_t(U) + 1] = BaseW[size_t(U)] + Uo[size_t(U)].Cost;
  }
  const uint64_t PayloadBits = UnitOff[size_t(NU)];
  const int NW = ChainCountC(TotSym, NU, O.WarpFill);
  const uint64_t Rb = (PayloadBits + 7) / 8;
  const uint64_t CarryCap = uint64_t(NW) * 124;
  std::vector<uint8_t> Pay((size_t(std::max(Rb, CarryCap)) + 16 + 7) / 8 * 8, 0);
  {
    uint64_t* Pw = (uint64_t*)Pay.data();
    const size_t NWd = size_t((PayloadBits + 63) / 64), Ch = size_t(1) << 15;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int64_t Ci = 0; Ci < int64_t((NWd + Ch - 1) / Ch); ++Ci)
    {
      const size_t C0 = size_t(Ci) * Ch, C1 = std::min(NWd, C0 + Ch);
      int U = int(std::upper_bound(UnitOff.begin(), UnitOff.end(), uint64_t(C0) * 64) - UnitOff.begin()) - 1;
      for (U = std::max(U, 0); U < NU && UnitOff[size_t(U)] < uint64_t(C1) * 64; ++U)
      {
        const unit_out& Uu = Uo[size_t(U)];
        if (!Uu.TailBits)
          continue;
        const uint64_t B0 = UnitOff[size_t(U)];
        const int Sh = int(B0 & 63);
        const size_t W0 = size_t(B0 >> 6), NSrc = (size_t(Uu.TailBits) + 63) / 64;
        const uint8_t* Src = (const uint8_t*)Uu.Tail.data();
        const size_t K0 = C0 > W0 + 1 ? C0 - W0 - 1 : 0, K1 = std::min(NSrc, C1 > W0 ? C1 - W0 : 0);
        for (size_t K = K0; K < K1; ++K)
        {
          uint64_t Vw;
          memcpy(&Vw, Src + 8 * K, 8);
          const size_t Dw = W0 + K;
          if (Dw >= C0)
            Pw[Dw] |= Vw << Sh;
          if (Sh && Dw + 1 < C1)
            Pw[Dw + 1] |= Vw >> (64 - Sh);
        }
      }
    }
  }
  Pf.Mark("payload");
  /* the warp partition: warp k starts at the first unit whose cost prefix reaches k Total / NW */
  std::vector<int> WarpU(size_t(NW) + 1, 0);
  for (int K = 1; K < NW; ++K)
  {
    const uint64_t Tg = uint64_t((double(BaseW[size_t(NU)]) * K) / NW);
    WarpU[size_t(K)] = int(std::lower_bound(BaseW.begin(), BaseW.begin() + NU, Tg) - BaseW.begin());
  }
  WarpU[size_t(NW)] = NU;
  /* the rANS warps (backwards: the words of a step in lane order, the steps in order, built reversed) */
  std::vector<std::vector<uint16_t>> WWords(static_cast<size_t>(NW));
  std::vector<std::array<uint32_t, 32>> WStates(static_cast<size_t>(NW));
  struct rframe
  {
    const uint16_t* K;
    int S0, Last;
    uint32_t Dm; // set D: the frame's byte (the symbols at steps 0, 1, 2 and the d count)
  };
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    std::vector<std::vector<rframe>> Dl(static_cast<size_t>(MaxDepthC));
    std::vector<uint16_t> Rev; // the words, reversed
#pragma omp for schedule(dynamic, 1)
    for (int W = 0; W < NW; ++W)
    {
      const int U0 = WarpU[size_t(W)], U1 = WarpU[size_t(W) + 1];
      uint32_t X[32];
      for (int Ln = 0; Ln < 32; ++Ln)
        X[Ln] = 0x80000000u | GetRunC(Pay.data(), Pay.size(), uint64_t(W * 32 + Ln) * 31, 31);
      /* the depth lists */
      int ND = 0;
      for (auto& L : Dl)
        L.clear();
      for (int U = U0; U < U1; ++U)
      {
        const unit_out& Uu = Uo[size_t(U)];
        if (!Uu.E)
          continue;
        const uint16_t* K = Uu.Keys.data();
        size_t F = 0;
        for (int D = 0; D < MaxDepthC && F < Uu.Fr.size(); ++D)
        {
          for (int I = 0; I < Uu.NFr[D]; ++I)
          {
            const uint8_t B = Uu.Fr[F++];
            if (DS)
            {
              const int NK = Popc32(B & 3u) + int(B >> 2);
              Dl[size_t(D)].push_back({ K, 0, 0, B }); // (set D: the steps from B)
              K += NK;
              continue;
            }
            const int S0 = B >> 7, Last = int(B & 63) - 1;
            Dl[size_t(D)].push_back({ K, S0, Last, 0 });
            K += std::max(0, Last - S0 + 1);
          }
          if (Uu.NFr[D])
            ND = std::max(ND, D + 1);
        }
      }
      size_t NSy = 32;
      for (int U = U0; U < U1; ++U)
        NSy += Uo[size_t(U)].Keys.size();
      if (Rev.size() < NSy)
        Rev.resize(NSy);
      uint16_t* Rp = Rev.data();
      for (int Dp = ND - 1; Dp >= 0; --Dp)
      {
        const std::vector<rframe>& Fl = Dl[size_t(Dp)];
        for (int R = (int(Fl.size()) - 1) >> 5; R >= 0; --R)
        {
          const rframe* F = Fl.data() + size_t(R) * 32;
          const int NLn = std::min(32, int(Fl.size()) - R * 32);
          if (DS)
          { /* set D: the d steps (the lanes with more than J d symbols code their J-th at step 2 + J), S (step 1), M
            (step 0); backwards: steps and lanes in reverse */
            const uint16_t* Kq[32];
            alignas(32) uint8_t Db[32] = {};
#if defined(IDX2V6_SSE2)
            if (R > 0) // (the keys of the next round: long out of the caches)
              for (int Ln = 0; Ln < 32; Ln += 2)
                _mm_prefetch((const char*)F[Ln - 32].K, _MM_HINT_T0);
#endif
            for (int Ln = 0; Ln < NLn; ++Ln)
            {
              const uint32_t B = F[Ln].Dm;
              Db[Ln] = uint8_t(B);
              Kq[Ln] = F[Ln].K + Popc32(B & 3u);
            }
            /* the lanes of each step: M, S, the J-th d (more than J d symbols) */
            uint32_t MmM = 0, MmS = 0, Act[8];
#if defined(IDX2V6_AVX2)
            {
              const __m256i Dv = _mm256_load_si256((const __m256i*)Db);
              MmM = uint32_t(_mm256_movemask_epi8(_mm256_slli_epi16(Dv, 7)));
              MmS = uint32_t(_mm256_movemask_epi8(_mm256_slli_epi16(Dv, 6)));
              const __m256i Nd = _mm256_and_si256(_mm256_srli_epi16(Dv, 2), _mm256_set1_epi8(0x3F));
              for (int J = 0; J < 8; ++J)
                Act[J] = uint32_t(_mm256_movemask_epi8(_mm256_cmpgt_epi8(Nd, _mm256_set1_epi8(char(J)))));
            }
#else
            for (int J = 0; J < 8; ++J)
              Act[J] = 0;
            for (int Ln = 0; Ln < NLn; ++Ln)
            {
              const uint32_t B = Db[Ln];
              MmM |= (B & 1u) << Ln;
              MmS |= ((B >> 1) & 1u) << Ln;
              for (int J = 0; J < 8; ++J)
                Act[J] |= uint32_t((B >> 2) > uint32_t(J)) << Ln;
            }
#endif
            /* the round's (lane, key) in coding order (d steps from the last, S, M; lanes from the last), filled from
            each step's end (lanes in increasing order: no bit-scan-reverse chain); then the states */
            uint32_t Sq[32 * 10];
            int Ns = 0;
            for (int J = 7; J >= 0; --J)
            {
              int P = Ns + Popc32(Act[J]);
              Ns = P;
              for (uint32_t Am = Act[J]; Am; Am &= Am - 1)
              {
                const int Ln = Ctz32(Am);
                Sq[--P] = uint32_t(Ln) << 16 | Kq[Ln][J];
              }
            }
            {
              int P = Ns + Popc32(MmS);
              Ns = P;
              for (uint32_t Am = MmS; Am; Am &= Am - 1)
              {
                const int Ln = Ctz32(Am);
                Sq[--P] = uint32_t(Ln) << 16 | F[Ln].K[F[Ln].Dm & 1u];
              }
            }
            {
              int P = Ns + Popc32(MmM);
              Ns = P;
              for (uint32_t Am = MmM; Am; Am &= Am - 1)
              {
                const int Ln = Ctz32(Am);
                Sq[--P] = uint32_t(Ln) << 16 | F[Ln].K[0];
              }
            }
            for (int I = 0; I < Ns; ++I)
            { // (branch-free: the renormalizations are data-dependent)
              const uint32_t Ln = Sq[I] >> 16;
              const ekey Ek = EK[Sq[I] & 0xFFFFu];
              uint32_t Xs = X[Ln];
              const uint32_t Rn = uint32_t(uint64_t(Xs) >= (uint64_t(Ek.F) << (32 - RansQ))); // (F = 1 << RansQ: never)
              *Rp = uint16_t(Xs);
              Rp += Rn;
              Xs >>= 16 * Rn;
              const uint32_t Qt = uint32_t(MulHi45(Xs, Rcp[Ek.F]));
              X[Ln] = (Qt << RansQ) + (Xs - Qt * uint32_t(Ek.F)) + Ek.Cm;
            }
            continue;
          }
          int MaxL = -1;
          uint32_t Enter[34] = {}, S0m = 0;
          for (int Ln = 0; Ln < NLn; ++Ln)
          {
            MaxL = std::max(MaxL, F[Ln].Last);
            if (F[Ln].Last >= 0)
              Enter[F[Ln].Last] |= 1u << Ln;
            S0m |= uint32_t(F[Ln].S0) << Ln;
          }
          uint32_t Act = 0;
          for (int St = MaxL; St >= 0; --St)
          {
            Act |= Enter[St];
            uint32_t Am0 = St == 0 ? Act & ~S0m : Act;
            if (DS && St < 2)
            { // set D: the lanes with a symbol at step St
              uint32_t Has = 0;
              for (uint32_t Am = Am0; Am; Am &= Am - 1)
                Has |= ((F[Ctz32(Am)].Dm >> St) & 1u) << Ctz32(Am);
              Am0 = Has;
            }
            for (uint32_t Am = Am0; Am; Am &= ~(1u << (31 - Clz32(Am))))
            {
              const int Ln = 31 - Clz32(Am);
              const rframe& Fr = F[Ln];
              const int Ki = !DS ? St - Fr.S0 : St < 2 ? Popc32(Fr.Dm & ((1u << St) - 1u)) : Popc32(Fr.Dm & 3u) + St - 2;
              const ekey& Ek = EK[Fr.K[Ki]];
              uint32_t Xs = X[Ln];
              const bool Rn = uint64_t(Xs) >= (uint64_t(Ek.F) << (32 - RansQ)); // (F = 1 << RansQ: never)
              *Rp = uint16_t(Xs);
              Rp += Rn;
              Xs = Rn ? Xs >> 16 : Xs;
              const uint32_t Qt = uint32_t(MulHi45(Xs, Rcp[Ek.F]));
              X[Ln] = (Qt << RansQ) + (Xs - Qt * uint32_t(Ek.F)) + Ek.Cm;
            }
          }
        }
      }
      WWords[size_t(W)].assign(std::reverse_iterator<uint16_t*>(Rp), std::reverse_iterator<uint16_t*>(Rev.data()));
      for (int Ln = 0; Ln < 32; ++Ln)
        WStates[size_t(W)][size_t(Ln)] = X[Ln];
    }
  }
  if (const char* Du = getenv("IDX2V6_DUMPU"))
  {
    std::vector<uint8_t> Es(static_cast<size_t>(NU));
    for (int U = 0; U < NU; ++U)
      Es[size_t(U)] = Uo[size_t(U)].E;
    DumpUnits((std::string(Du) + ".enc.txt").c_str(), Ly, V.data(), Es.data(), UnitOff.data(), Pay.data(), Pay.size());
  }
  Pf.Mark("rans");
  /* the tables (BIC) */
  const int NSeg = (NU + SegUnitsC - 1) / SegUnitsC;
  std::vector<bit_out> SegT(static_cast<size_t>(NSeg));
#pragma omp parallel for num_threads(NT) schedule(dynamic, 16) if (NT > 1)
  for (int Sg = 0; Sg < NSeg; ++Sg)
  {
    std::vector<uint32_t> T(2 * SegUnitsC);
    const int U0 = Sg * SegUnitsC, N = std::min(SegUnitsC, NU - U0);
    int M = 0;
    for (int I = 0; I < N; ++I)
    {
      T[size_t(N - 1 + I)] = Uo[size_t(U0 + I)].E + 1u;
      M += Uo[size_t(U0 + I)].E != 0;
    }
    BicPutC(SegT[size_t(Sg)], T, N);
    int J = 0;
    for (int I = 0; I < N; ++I)
      if (Uo[size_t(U0 + I)].E)
        T[size_t(M - 1 + J++)] = Uo[size_t(U0 + I)].TailBits + 1u;
    BicPutC(SegT[size_t(Sg)], T, M);
  }
  bit_out Tables;
  {
    std::vector<uint32_t> T(size_t(std::max(1, 2 * NSeg)));
    for (int Sg = 0; Sg < NSeg; ++Sg)
      T[size_t(NSeg - 1 + Sg)] = uint32_t(SegT[size_t(Sg)].Pos) + 1u;
    BicPutC(Tables, T, NSeg);
    for (int Sg = 0; Sg < NSeg; ++Sg)
    {
      const bit_out& Sb = SegT[size_t(Sg)];
      for (uint64_t P = 0; P < Sb.Pos; P += 32)
      {
        const int Ln = int(std::min<uint64_t>(32, Sb.Pos - P));
        Tables.Put(GetRunC(Sb.Data(), Sb.W.size() * 8, P, Ln), Ln);
      }
    }
  }
  /* the model region: warps, first-unit deltas, words / state words, tables */
  std::vector<uint8_t> Model;
  auto PutU32 = [&](uint32_t Vv) {
    for (int B = 0; B < 4; ++B)
      Model.push_back(uint8_t(Vv >> (8 * B)));
  };
  auto PutVar = [&](uint32_t Vv) {
    while (Vv >= 128)
    {
      Model.push_back(uint8_t(Vv | 128));
      Vv >>= 7;
    }
    Model.push_back(uint8_t(Vv));
  };
  std::vector<uint32_t> SbT(static_cast<size_t>(NW));
  for (int W = 0; W < NW; ++W)
  {
    uint32_t Sb = 0;
    for (int Ln = 0; Ln < 32; ++Ln)
      Sb += uint32_t(32 - Clz32(WStates[size_t(W)][size_t(Ln)]) - 1);
    SbT[size_t(W)] = Sb;
  }
  PutU32(uint32_t(NW));
  for (int K = 1; K < NW; ++K)
    PutVar(uint32_t(WarpU[size_t(K)] - WarpU[size_t(K) - 1]));
  for (int K = 0; K < NW; ++K)
  {
    PutVar(uint32_t(WWords[size_t(K)].size()));
    PutVar((SbT[size_t(K)] + 31) / 32);
  }
  Model.insert(Model.end(), TabBits.Data(), TabBits.Data() + TabBits.Bytes());
  /* the stream */
  Hd->TableBits = Tables.Pos;
  Hd->PayloadBits = PayloadBits;
  Hd->TableOffset = (sizeof(stream_header) + 7) / 8 * 8;
  Hd->PayloadOffset = (Hd->TableOffset + (Hd->TableBits + 7) / 8 + 15) / 16 * 16;
  const uint64_t Carried = std::min<uint64_t>(CarryCap, Rb);
  Hd->ModelOffset = (Hd->PayloadOffset + Rb - Carried + 15) / 16 * 16;
  Hd->ModelBytes = Model.size();
  Hd->SymOffset = (Hd->ModelOffset + Hd->ModelBytes + 15) / 16 * 16;
  uint64_t SymB = 0;
  std::vector<uint64_t> SegOff(size_t(NW) + 1, 0);
  for (int W = 0; W < NW; ++W)
  {
    SegOff[size_t(W)] = SymB;
    SymB += 16 + uint64_t((SbT[size_t(W)] + 31) / 32) * 4 + uint64_t((WWords[size_t(W)].size() + 1) / 2) * 4;
  }
  SegOff[size_t(NW)] = SymB;
  Hd->SymBytes = SymB;
  Hd->TotalBytes = (Hd->SymOffset + Hd->SymBytes + 7) / 8 * 8;
  Out->assign(size_t(Hd->TotalBytes), 0);
  uint8_t* Ob = Out->data();
  memcpy(Ob + Hd->TableOffset, Tables.Data(), Tables.Bytes());
  if (Rb > Carried)
    memcpy(Ob + Hd->PayloadOffset, Pay.data() + Carried, size_t(Rb - Carried));
  memcpy(Ob + Hd->ModelOffset, Model.data(), Model.size());
#pragma omp parallel for num_threads(NT) schedule(dynamic, 16) if (NT > 1)
  for (int W = 0; W < NW; ++W)
  {
    uint8_t* Sg = Ob + Hd->SymOffset + SegOff[size_t(W)];
    uint64_t SbO = 0;
    for (int Ln = 0; Ln < 32; ++Ln)
    {
      const uint32_t Xs = WStates[size_t(W)][size_t(Ln)];
      const int Lb = 32 - Clz32(Xs);
      Sg[Ln >> 1] |= uint8_t((Lb - 17) << (4 * (Ln & 1)));
      PutRunC(Sg + 16, SbO, Xs & ((1u << (Lb - 1)) - 1u), Lb - 1);
      SbO += uint64_t(Lb - 1);
    }
    uint8_t* Wd = Sg + 16 + (SbT[size_t(W)] + 31) / 32 * 4;
    const std::vector<uint16_t>& Ws = WWords[size_t(W)];
    if (!Ws.empty())
      memcpy(Wd, Ws.data(), Ws.size() * 2);
  }
  memcpy(Ob, Hd, sizeof(stream_header));
  Pf.Mark("tables+out");
  Pf.Print("v6 enc");
  if (Pf.On)
    fprintf(stderr, "v6 enc unit Mcycles: gather %.1f planes %.1f frames %.1f tails %.1f; symbols %.1f M\n", CyTot[0] / 1e6,
            CyTot[1] / 1e6, CyTot[2] / 1e6, CyTot[3] / 1e6, double(TotSym) / 1e6);
  return true;
}

/* ---------------- decoder ---------------- */

template <typename Real> bool
DecompressT(const uint8_t* In, size_t Bytes, const stream_header& Hd, layout& Ly, void* OutV, int NT, std::string* Err)
{
  const plan_desc& D = Ly.Plan.Desc;
  const int NU = D.NUnits;
  const bool JR = (Hd.Flags & 1) != 0, DS = (Hd.Flags & 2) != 0;
  const symset Ss = SymSet(DS);
  prof Pf;
  /* the unit tables */
  std::vector<uint8_t> Exps(size_t(NU), 0);
  std::vector<uint32_t> Tot(size_t(NU), 0);
  {
    bit_in Tb{ In + Hd.TableOffset, size_t((Hd.TableBits + 7) / 8) + 8, 0 };
    Tb.Size = std::min<size_t>(Tb.Size, Bytes - size_t(Hd.TableOffset));
    const int NSeg = (NU + SegUnitsC - 1) / SegUnitsC;
    std::vector<uint32_t> T(size_t(std::max(1, 2 * NSeg)));
    BicGetC(Tb, T, NSeg);
    std::vector<uint64_t> SegOff(size_t(NSeg) + 1, 0);
    for (int Sg = 0; Sg < NSeg; ++Sg)
      SegOff[size_t(Sg) + 1] = SegOff[size_t(Sg)] + (T[size_t(NSeg - 1 + Sg)] - 1);
    const uint64_t TopBits = Tb.Pos;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 16) if (NT > 1)
    for (int Sg = 0; Sg < NSeg; ++Sg)
    {
      bit_in S{ Tb.B, Tb.Size, TopBits + SegOff[size_t(Sg)] };
      std::vector<uint32_t> Ts(2 * SegUnitsC);
      const int U0 = Sg * SegUnitsC, N = std::min(SegUnitsC, NU - U0);
      BicGetC(S, Ts, N);
      int M = 0;
      for (int I = 0; I < N; ++I)
      {
        Exps[size_t(U0 + I)] = uint8_t(Ts[size_t(N - 1 + I)] - 1);
        M += Exps[size_t(U0 + I)] != 0;
      }
      BicGetC(S, Ts, M);
      int J = 0;
      for (int I = 0; I < N; ++I)
        Tot[size_t(U0 + I)] = Exps[size_t(U0 + I)] ? Ts[size_t(M - 1 + J++)] - 1 : 0u;
    }
  }
  std::vector<uint64_t> UnitOff(size_t(NU) + 1, 0);
  for (int U = 0; U < NU; ++U)
    UnitOff[size_t(U) + 1] = UnitOff[size_t(U)] + Tot[size_t(U)];
  /* the model region */
  const uint8_t* M = In + Hd.ModelOffset;
  size_t Pos = 0;
  auto GetU32 = [&]() -> uint32_t {
    uint32_t Vv = 0;
    for (int B = 0; B < 4; ++B)
      Vv |= uint32_t(Pos < Hd.ModelBytes ? M[Pos++] : 0) << (8 * B);
    return Vv;
  };
  auto GetVar = [&]() -> uint32_t {
    uint32_t Vv = 0;
    for (int Sh = 0; Sh < 35 && Pos < Hd.ModelBytes; Sh += 7)
    {
      const uint8_t B = M[Pos++];
      Vv |= uint32_t(B & 127) << Sh;
      if (!(B & 128))
        break;
    }
    return Vv;
  };
  const int NW = int(GetU32());
  std::vector<int> WarpU(size_t(NW) + 1, 0);
  for (int K = 1; K < NW; ++K)
    WarpU[size_t(K)] = WarpU[size_t(K) - 1] + int(GetVar());
  WarpU[size_t(NW)] = NU;
  std::vector<uint32_t> Nw(static_cast<size_t>(NW)), Sw(static_cast<size_t>(NW));
  std::vector<uint64_t> SegOff(size_t(NW) + 1, 0);
  for (int K = 0; K < NW; ++K)
  {
    Nw[size_t(K)] = GetVar();
    Sw[size_t(K)] = GetVar();
    SegOff[size_t(K) + 1] = SegOff[size_t(K)] + 16 + uint64_t(Sw[size_t(K)]) * 4 + uint64_t((Nw[size_t(K)] + 1) / 2) * 4;
  }
  std::unique_ptr<dec_model> Dm(new dec_model());
  {
    bit_in Br{ M + Pos, size_t(Hd.ModelBytes) - Pos, 0 };
    if (!ParseModelC(Br, Ss, Dm.get(), Err))
      return false;
  }
  dec_tabs_d DT;
  if (DS)
  {
    static const int LutBitsD = getenv("IDX2V6_DLUT") ? atoi(getenv("IDX2V6_DLUT")) : 9;
    DecTablesD(*Dm, LutBitsD, &DT);
  }
  /* set D: the d steps' table by (leaf, parent plane, symbol): the child's byte (plane | leaves at plane >= 1: 0x40 |
  refinement bit << 5) | a d beyond the parent's plane << 8 | the next d's context offset (previous-d bucket x NN0)
  << 16 */
  static const std::vector<uint32_t> DByte = [] {
    std::vector<uint32_t> T(2 * 32 * 64);
    for (int Lf = 0; Lf < 2; ++Lf)
      for (int P = 0; P < 32; ++P)
        for (int Sv = 0; Sv < 64; ++Sv)
        {
          const int Dv = Sv >> Lf, Pc0 = P - 1 - Dv, Pc = std::max(Pc0, 0);
          const uint32_t B = uint32_t(Pc) | ((Lf && Pc >= 1) ? 0x40u | (uint32_t(Sv & 1) << 5) : 0u);
          T[size_t((Lf * 32 + P) * 64 + Sv)] = B | (uint32_t(Pc0 < 0) << 8) | (uint32_t(dset::PrevB(Dv) * dset::NN0) << 16);
        }
    return T;
  }();
  Pf.Mark("tables+model");
  /* the symbols: the node planes of every unit */
  const sym_tabs& St = SymTabs();
  std::unique_ptr<int8_t[]> VBuf(new int8_t[size_t(Ly.TotNodes) + 16]); // (each warp clears its units' planes)
  int8_t* V = VBuf.get();
  const uint64_t Rb = (Hd.PayloadBits + 7) / 8;
  const uint64_t CarryCap = uint64_t(NW) * 124, Carried = std::min(CarryCap, Rb);
  const size_t PayBytes = size_t(std::max(Rb, CarryCap)) + 16;
  std::unique_ptr<uint8_t[]> PayBuf(new uint8_t[PayBytes]);
  uint8_t* Pay = PayBuf.get();
  memset(Pay, 0, size_t(CarryCap) + 16);
  std::atomic<int> Bad(0);
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    std::vector<wframe> FA, FB;
#pragma omp for schedule(dynamic, 1) nowait
    for (int W = 0; W < NW; ++W)
    {
      const int U0 = WarpU[size_t(W)], U1 = WarpU[size_t(W) + 1];
      memset(V + Ly.NodeOff[size_t(U0)], 0xFF, size_t(Ly.NodeOff[size_t(U1)] - Ly.NodeOff[size_t(U0)]));
      const uint8_t* Sg = In + Hd.SymOffset + SegOff[size_t(W)];
      uint32_t X[32];
      uint64_t SbO = 0;
      for (int Ln = 0; Ln < 32; ++Ln)
      {
        const int Lb = 17 + ((Sg[Ln >> 1] >> (4 * (Ln & 1))) & 15);
        X[Ln] = (1u << (Lb - 1)) | GetRunC(Sg + 16, size_t(Sw[size_t(W)]) * 4, SbO, Lb - 1);
        SbO += uint64_t(Lb - 1);
      }
      const uint16_t* Wd = (const uint16_t*)(Sg + 16 + size_t(Sw[size_t(W)]) * 4);
      const uint32_t NWd = Nw[size_t(W)];
      uint32_t Ptr = 0;
      FA.clear();
      for (int U = U0; U < U1; ++U)
        if (Exps[size_t(U)] && Ly.Plan.Trees[size_t(Ly.U[size_t(U)].Tree)].Height >= 1)
          FA.push_back({ U, 0, int(Exps[size_t(U)]) - 1 });
      const uint16_t Zero16 = 0;
      const uint16_t* WdS = NWd ? Wd : &Zero16;
      const uint32_t WLast = NWd ? NWd - 1 : 0;
      const uint32_t* DE = DT.E.data();
      const uint8_t* Ar = (const uint8_t*)DT.Arena.data();
      uint32_t Miss = 0;
      /* set D: one symbol of lane Ln in the context of entry E (DecTablesD); the CDF search counts 3 boundaries at once */
      auto DecE = [&](int Ln, uint32_t E) -> uint32_t {
        Miss |= E;
        const uint8_t* Cb = Ar + (E >> 5);
        const uint16_t* Cc = (const uint16_t*)Cb;
        const uint32_t Xs0 = X[Ln], Slot = Xs0 & ((1u << RansQ) - 1u);
        uint32_t Sv = Cb[-1 - int(Slot >> (E & 15u))];
        for (;;)
        {
          const uint32_t N = uint32_t(Cc[Sv + 1] <= Slot) + uint32_t(Cc[Sv + 2] <= Slot) + uint32_t(Cc[Sv + 3] <= Slot);
          Sv += N;
          if (N < 3)
            break;
        }
        const uint32_t C0 = Cc[Sv], Xs = (uint32_t(Cc[Sv + 1]) - C0) * (Xs0 >> RansQ) + Slot - C0;
        const uint32_t Rn = uint32_t(Xs < RansLC); // (branch-free: data-dependent)
        X[Ln] = (Xs << (16 * Rn)) | (uint32_t(WdS[Ptr < WLast ? Ptr : WLast]) & (0u - Rn)); // (a valid stream has the word)
        Ptr += Rn;
        return Sv;
      };
      for (int Dp = 0; !FA.empty(); ++Dp)
      {
        FB.clear();
        /* per unit (cached across consecutive frames): its tree, its node planes at depth Dp + 1, full or not */
        int CU = -1;
        const unit_geo* CG = nullptr;
        const tree_desc* CT = nullptr;
        int8_t* CBase = nullptr;
        int CNc = 0, CH = 0, CMB0 = 0;
        bool CJr = false;
        if (DS)
        { /* symbol set D, a round of 32 frames: M at step 0 (a single existing child: implied), S at 1 (leaves: with
          the refinement bits of M0), the d of the j-th significant other at 2 + j (the lanes of each d step are known
          after S); the children's bytes go straight to the node planes */
          int CHc = 0;
          uint32_t CLf = 0;
          for (size_t R = 0; R < FA.size(); R += 32)
          {
            const int NLn = int(std::min<size_t>(32, FA.size() - R));
            int8_t* Pk[32];
            const uint32_t* Dq[32]; // (d: the lane's context entries; Pd: the offset of the previous-d bucket)
            const uint32_t* Tb[32]; // (d: DByte of the lane's leaf flag and plane)
            uint32_t Ex[32], M0[32], Sig[32], Rem[32], Pd[32];
            int Ep[32], Hc[32], Nc[32];
            uint32_t LeafM = 0, Enter[9] = {}, Bd = 0;
            for (int Ln = 0; Ln < NLn; ++Ln)
            {
              const wframe& Wf = FA[R + size_t(Ln)];
              if (Wf.U != CU)
              {
                CU = Wf.U;
                CG = &Ly.U[size_t(CU)];
                CT = &Ly.Plan.Trees[size_t(CG->Tree)];
                CNc = CT->NChildren[Dp];
                CH = CT->Height;
                CBase = V + Ly.NodeOff[size_t(CU)] + CT->NodeBase[Dp + 1];
                CHc = std::min(CH - Dp - 1, 3);
                CLf = Dp + 1 == CH;
              }
              Ep[Ln] = Wf.Ps;
              Hc[Ln] = CHc;
              Nc[Ln] = CNc;
              Pk[Ln] = CBase + Wf.Node * CNc;
              LeafM |= CLf << Ln;
              uint32_t E = (1u << CNc) - 1u;
              if (!CG->Full)
              {
                E = 0;
                for (int C = 0; C < CNc; ++C)
                  if (ChildExists(Ly, *CG, *CT, Dp, Wf.Node, C))
                    E |= 1u << C;
              }
              Ex[Ln] = E;
            }
            for (int Ln = 0; Ln < NLn; ++Ln)
            { // step 0
              const uint32_t E = Ex[Ln];
              const int NEx = St.Pop[E];
              M0[Ln] = NEx >= 2 ? St.Exp[E << 8 | DecE(Ln, DE[dset::CtxM(Hc[Ln], PlaneBucket(Ep[Ln]), NEx)])] : E;
            }
            for (int Ln = 0; Ln < NLn; ++Ln)
            { // step 1; the bytes of M0 and of the significant others at plane 0, the d counts
              const uint32_t M = M0[Ln], Rr = Ex[Ln] & ~M;
              const int P = Ep[Ln];
              const uint32_t Lf = (LeafM >> Ln) & 1u;
              uint64_t K = ~St.BM[M] | (St.BM[M] & (uint64_t(uint32_t(P)) * 0x0101010101010101ull));
              uint32_t SR = 0;
              if (P >= 1 && (Lf || Rr))
              {
                const int NR = St.Pop[Rr], Psb = PlaneBucket(P);
                const uint32_t Sv = DecE(Ln, DE[Lf ? dset::CtxSF(Psb, NR) : dset::CtxS(Hc[Ln], Psb, NR)]);
                SR = St.Exp[Rr << 8 | (Sv & ((1u << NR) - 1u))];
                if (Lf) // (the refinement bits of M0: flags 0x40, value 0x20)
                  K |= (St.BM[M] & 0x4040404040404040ull) | (St.BM[St.Exp[M << 8 | (Sv >> NR)]] & 0x2020202020202020ull);
              }
              Sig[Ln] = M | SR;
              K &= ~(P == 1 ? St.BM[SR] : 0ull); // (at plane 0)
              if (Nc[Ln] == 8)
                memcpy(Pk[Ln], &K, 8);
              else
                for (int C = 0; C < Nc[Ln]; ++C)
                  Pk[Ln][C] = int8_t(uint8_t(K >> (8 * C)));
              const uint32_t Rm = P >= 2 ? SR : 0u;
              Rem[Ln] = Rm;
              Enter[St.Pop[Rm]] |= 1u << Ln;
              const int Pq = std::min(std::max(P, 2), 31);
              Dq[Ln] = DE + dset::CtxD(Hc[Ln], dset::PsClass(Pq), 0, dset::N0B(St.Pop[M]));
              Tb[Ln] = DByte.data() + (Lf * 32 + uint32_t(Pq)) * 64;
              Pd[Ln] = 0;
            }
            int MaxC = 8;
            while (MaxC > 0 && !Enter[MaxC])
              --MaxC;
            uint32_t Act[8];
            {
              uint32_t A = 0;
              for (int C = MaxC; C >= 1; --C)
              {
                A |= Enter[C];
                Act[C - 1] = A;
              }
            }
            for (int J = 0; J < MaxC; ++J)
              for (uint32_t Am = Act[J]; Am; Am &= Am - 1)
              { // step 2 + J
                const int Ln = Ctz32(Am);
                const uint32_t Sv = DecE(Ln, Dq[Ln][Pd[Ln]]);
                const uint32_t T = Tb[Ln][Sv & 63u];
                Bd |= T;
                Pd[Ln] = T >> 16;
                const uint32_t Rm = Rem[Ln];
                Rem[Ln] = Rm & (Rm - 1);
                Pk[Ln][Ctz32(Rm)] = int8_t(uint8_t(T));
              }
            if ((Bd & 0x100u) || (Miss & 16u))
              Bad = 1; // (a d beyond the parent's plane, a context without a table)
            if (LeafM != (NLn >= 32 ? 0xFFFFFFFFu : (1u << NLn) - 1u))
              for (int Ln = 0; Ln < NLn; ++Ln)
                if (!((LeafM >> Ln) & 1u))
                  for (uint32_t Mm = Sig[Ln]; Mm; Mm &= Mm - 1)
                  {
                    const int C = Ctz32(Mm);
                    FB.push_back({ FA[R + size_t(Ln)].U, FA[R + size_t(Ln)].Node * Nc[Ln] + C, int(uint8_t(Pk[Ln][C])) });
                  }
          }
        }
        else
        { // (the per-plane masks)
          for (size_t R = 0; R < FA.size(); R += 32)
          {
            struct lane
            {
              uint64_t Kd;
              uint32_t Cand, Sig;
              int Ep, Psb, MBase, Nc, H;
              bool JRf;
              int8_t* Pk;
            } Ls[32];
            const int NLn = int(std::min<size_t>(32, FA.size() - R));
            uint32_t Alive = NLn >= 32 ? 0xFFFFFFFFu : ((1u << NLn) - 1u);
            for (int Ln = 0; Ln < NLn; ++Ln)
            {
              lane& L = Ls[Ln];
              const wframe& Wf = FA[R + size_t(Ln)];
              if (Wf.U != CU)
              {
                CU = Wf.U;
                CG = &Ly.U[size_t(CU)];
                CT = &Ly.Plan.Trees[size_t(CG->Tree)];
                CNc = CT->NChildren[Dp];
                CH = CT->Height;
                CBase = V + Ly.NodeOff[size_t(CU)] + CT->NodeBase[Dp + 1];
                const int Hc = std::min(CH - Dp - 1, 3);
                CMB0 = Hc * NS * NCandV * NPsb;
                CJr = JR && Hc == 0;
              }
              L.Ep = Wf.Ps;
              L.H = CH;
              L.Nc = CNc;
              L.Pk = CBase + Wf.Node * CNc;
              uint32_t Ex = (1u << CNc) - 1u;
              if (!CG->Full)
              {
                Ex = 0;
                for (int C = 0; C < CNc; ++C)
                  if (ChildExists(Ly, *CG, *CT, Dp, Wf.Node, C))
                    Ex |= 1u << C;
              }
              L.Cand = Ex;
              L.Sig = 0;
              L.Kd = ~uint64_t(0);
              L.JRf = CJr && L.Ep >= 1;
              L.Psb = PlaneBucket(L.Ep);
              L.MBase = CMB0 + L.Psb;
            }
            for (int S = 0; Alive; ++S)
            {
              const int S3 = (S < 3 ? S : 3) * NCandV;
              for (uint32_t Am = Alive; Am; Am &= Am - 1)
              {
                const int Ln = Ctz32(Am);
                lane& L = Ls[Ln];
                const int Bp = L.Ep - S;
                const bool Joint = L.JRf && S == 1;
                if (Bp < 0 || (!L.Cand && !Joint))
                {
                  Alive &= ~(1u << Ln); // (done)
                  continue;
                }
                const int NC = St.Pop[L.Cand];
                uint32_t Newly;
                if (S == 0 && NC == 1)
                  Newly = L.Cand; // (implied)
                else
                {
                  const int Cx = Joint ? JointCtx(NC, L.Psb) : L.MBase + (S3 + NC) * NPsb;
                  const dec_ctx& C = Dm->C[Cx];
                  if (C.Off < 0)
                  {
                    Bad = 1;
                    Alive &= ~(1u << Ln);
                    continue;
                  }
                  const uint16_t* Cc = &Dm->Cum[size_t(C.Off)];
                  uint32_t Xs = X[Ln];
                  const uint32_t Slot = Xs & ((1u << RansQ) - 1u);
                  uint32_t Sv = Dm->Lut[size_t(C.Lut) + (Slot >> (RansQ - C.LB))];
                  while (Cc[Sv + 1] <= Slot)
                    ++Sv;
                  Xs = (uint32_t(Cc[Sv + 1]) - Cc[Sv]) * (Xs >> RansQ) + Slot - Cc[Sv];
                  const bool Rn = Xs < RansLC;
                  const uint32_t Wv = WdS[Ptr < WLast ? Ptr : WLast];
                  X[Ln] = Rn ? ((Xs << 16) | (Ptr < NWd ? Wv : 0u)) : Xs;
                  Ptr += Rn;
                  Newly = St.Exp[L.Cand << 8 | (Sv & ((1u << NC) - 1u))];
                  if (Joint)
                  {
                    const uint32_t Rf = St.Exp[L.Sig << 8 | (Sv >> NC)];
                    L.Kd |= (St.BM[L.Sig] & 0x4040404040404040ull) | (St.BM[Rf] & 0x2020202020202020ull);
                  }
                }
                const uint64_t Bm = St.BM[Newly];
                L.Kd = (L.Kd & ~Bm) | (Bm & (uint64_t(uint32_t(Bp)) * 0x0101010101010101ull));
                L.Sig |= Newly;
                L.Cand &= ~Newly;
              }
            }
            for (int Ln = 0; Ln < NLn; ++Ln)
            {
              const lane& L = Ls[Ln];
              if (L.Nc == 8)
                memcpy(L.Pk, &L.Kd, 8);
              else
                for (int C = 0; C < L.Nc; ++C)
                  L.Pk[C] = int8_t(uint8_t(L.Kd >> (8 * C)));
              if (Dp + 1 < L.H)
                for (uint32_t M = L.Sig; M; M &= M - 1)
                {
                  const int C = Ctz32(M);
                  FB.push_back({ FA[R + size_t(Ln)].U, FA[R + size_t(Ln)].Node * L.Nc + C, int(uint8_t(L.Kd >> (8 * C))) });
                }
            }
          }
        }
        std::swap(FA, FB);
      }
      for (int Ln = 0; Ln < 32; ++Ln)
        PutRunC(Pay, uint64_t(W * 32 + Ln) * 31, X[Ln] & 0x7FFFFFFFu, 31);
    }
    /* the rest of the payload */
    if (Rb > Carried)
    {
      const size_t N = size_t(Rb - Carried), Ch = (N + 255) / 256;
#pragma omp for schedule(static)
      for (int64_t K = 0; K < 256; ++K)
      {
        const size_t A = size_t(K) * Ch, B = std::min(N, A + Ch);
        if (A < B)
          memcpy(Pay + Carried + A, In + Hd.PayloadOffset + A, B - A);
      }
    }
  }
  memset(Pay + Rb, 0, PayBytes - size_t(Rb) > 16 ? 16 : PayBytes - size_t(Rb));
  if (Bad)
  {
    *Err = "v6 stream: a symbol of a context without a table";
    return false;
  }
  Pf.Mark("symbols");
  if (const char* Du = getenv("IDX2V6_DUMPU"))
    DumpUnits((std::string(Du) + ".dec.txt").c_str(), Ly, V, Exps.data(), UnitOff.data(), Pay, PayBytes);
  /* the levels, coarsest first: the units' coefficients, then the inverse lifting */
  std::vector<double> RWeights(Ly.Plan.Weights.size());
  for (size_t K = 0; K < RWeights.size(); ++K)
    RWeights[K] = 1.0 / Ly.Plan.Weights[K];
  const idx2::wavelet_kind Kind = idx2::wavelet_kind::Cdf97;
  const int Cut = Hd.Cut;
  const double Rounding = Hd.Rounding64 / 64.0, Bias = Hd.RecOffset - Rounding, ScaleC = std::ldexp(1.0, Cut);
  idx2::SetLiftThreads(NT);
  idx2::volume Prev;
  int PrevD[3] = { 0, 0, 0 };
  for (int L = D.NLevels - 1; L >= 0; --L)
  {
    const level_desc& Lv = D.Levels[L];
    idx2::volume Cur;
    idx2::Resize(&Cur, v3i(Lv.D[0], Lv.D[1], Lv.D[2]), sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64);
    Real* Ar = (Real*)Cur.Buffer.Data;
    memset(Ar, 0, size_t(Lv.D[0]) * Lv.D[1] * Lv.D[2] * sizeof(Real));
    if (L + 1 < D.NLevels)
    {
      InsertLow<Real>(Ar, Lv.D, (const Real*)Prev.Buffer.Data, PrevD, D.Axes, NT);
      idx2::Dealloc(&Prev);
    }
    const std::vector<int> Us = LevelUnits(Ly, L);
#pragma omp parallel num_threads(NT) if (NT > 1)
    {
      std::vector<double> Vals;
      const double* RW = RWeights.data();
#pragma omp for schedule(dynamic, 4)
      for (int64_t I = 0; I < int64_t(Us.size()); ++I)
      {
        const int U = Us[size_t(I)];
        const int E = Exps[size_t(U)];
        if (!E)
          continue;
        const unit_geo& G = Ly.U[size_t(U)];
        const tree_desc& T = Ly.Plan.Trees[size_t(G.Tree)];
        const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
        const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
        const int H = T.Height, NL = T.NLeaves;
        const int8_t* Lp = V + Ly.NodeOff[size_t(U)] + T.NodeBase[H];
        /* the leaf values in leaf order (the tails are in leaf order) */
        Vals.resize(size_t(NL));
        double* Va = Vals.data();
        uint64_t Pr = UnitOff[size_t(U)];
        if (H == 0)
        {
          const int Pl = E - 1;
          const uint32_t Rr = GetRunC(Pay, PayBytes, Pr, 1 + Pl);
          const uint32_t Mg = (1u << Pl) | ((Rr >> 1) & ((1u << Pl) - 1u));
          const double Vv = (double(Mg) + Bias) * ScaleC;
          Va[0] = (Rr & 1u) ? -Vv : Vv;
          for (int Lf = 1; Lf < NL; ++Lf)
            Va[Lf] = 0;
        }
        else
          for (int Lf = 0; Lf < NL; ++Lf)
          {
            const uint32_t B = uint8_t(Lp[Lf]);
            const uint32_t Sg = B != 0xFFu;
            const uint32_t Pl = B & 31u, Jr = (B >> 6) & 1u, JrB = (B >> 5) & 1u;
            const uint32_t Eb = Pl - Jr;
            const uint32_t N = Sg ? 1u + Eb : 0u;
            uint64_t Wv;
            memcpy(&Wv, Pay + (Pr >> 3), 8);
            const uint32_t Rr = uint32_t(Wv >> (Pr & 7));
            Pr += N;
            const uint32_t Mg = (1u << Pl) | ((Jr & JrB) << Eb) | ((Rr >> 1) & ((1u << Eb) - 1u));
            const double Vv = (double(Mg) + Bias) * ScaleC;
            Va[Lf] = Sg ? ((Rr & 1u) ? -Vv : Vv) : 0.0;
          }
        /* to raster order, unweighted */
        const double* RWx = RW + Cd.WBase[0];
        const double* RWy = RW + Cd.WBase[1];
        const double* RWz = RW + Cd.WBase[2];
        const uint32_t* Inv = Ly.InvLeaf[size_t(G.Tree)].data();
        const int Sx = S.Strd[0];
        for (int Z = 0; Z < G.SbV[2]; ++Z)
        {
          const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
          for (int Y = 0; Y < G.SbV[1]; ++Y)
          {
            const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
            const uint32_t* IRow = Inv + (int64_t(Z) * T.D[1] + Y) * T.D[0];
            Real* Row = Ar + (int64_t(Pz) * Lv.D[1] + Py) * Lv.D[0] + G.O[0] + S.From[0];
            const double* Rr = RWx + G.O[0] + S.From[0];
            const double Ryz = RWy[Py] * RWz[Pz];
            for (int X = 0; X < G.SbV[0]; ++X)
              Row[X * Sx] = Real(Va[IRow[X]] * (Rr[X * Sx] * Ryz));
          }
        }
      }
    }
    Pf.Mark("recon");
    idx2::InverseBrickLift(&Cur, v3i(Lv.D[0], Lv.D[1], Lv.D[2]), Lv.Passes, Kind, D.Axes);
    Pf.Mark("lift");
    Prev = Cur;
    for (int A = 0; A < 3; ++A)
      PrevD[A] = Lv.D[A];
  }
  for (int Ax = 2; Ax >= 0; --Ax)
    if (D.SepAxes & (1 << Ax))
      idx2::SeparableLift(false, &Prev, Ax, D.SepPasses, Kind);
  const int64_t NV = int64_t(D.Dims[0]) * D.Dims[1] * D.Dims[2];
  const Real* Src = (const Real*)Prev.Buffer.Data;
  const double C0 = Hd.Center;
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
  for (int64_t I = 0; I < NV; ++I)
  {
    if (D.F64Input)
      ((double*)OutV)[I] = double(Src[I]) + C0;
    else
      ((float*)OutV)[I] = float(double(Src[I]) + C0);
  }
  idx2::Dealloc(&Prev);
  Pf.Mark("sep+out");
  Pf.Print("v6 dec");
  return true;
}

} // namespace

bool
Peek(const uint8_t* In, size_t Bytes, int Dims[3], bool* F64Input)
{
  if (Bytes < sizeof(stream_header))
    return false;
  stream_header Hd;
  memcpy(&Hd, In, sizeof(Hd));
  if (Hd.Magic != stream_header().Magic || Hd.Version != 6)
    return false;
  for (int A = 0; A < 3; ++A)
    Dims[A] = Hd.Dims[A];
  *F64Input = Hd.F64Input != 0;
  return true;
}

bool
Compress(const void* In, const int Dims[3], bool F64Input, double Tolerance, const cpu_options& Oi,
         std::vector<uint8_t>* Out, std::string* Err)
{
  cpu_options O = Oi;
  if (const char* E = getenv("IDX2V6_DSET")) // (the symbol set: 1 set D (default), 0 the per-plane masks)
    O.SymSet = atoi(E);
  layout Ly;
  const int SepBrick = O.SepBrick > 0 ? O.SepBrick : DefaultSepBrick();
  if (!BuildLayout(Dims, F64Input, O.SepAxes, O.NLevels, SepBrick, &Ly))
  {
    *Err = "BuildPlan failed";
    return false;
  }
  const plan_desc& D = Ly.Plan.Desc;
  const int NT = std::max(1, O.NThreads);
  const int64_t NV = int64_t(Dims[0]) * Dims[1] * Dims[2];
  /* statistics: range (exact), mean and standard deviation (a sample of every 64th value) */
  double Lo = 0, Hi = 0, Sum = 0, Sq = 0;
  int64_t Ns = 0;
  {
    auto At = [&](int64_t I) { return F64Input ? ((const double*)In)[I] : double(((const float*)In)[I]); };
    Lo = Hi = At(0);
    const double X0 = At(0);
    /* sums per fixed block of 2^20 values, added in order: the same for any thread count */
    const int64_t BlkN = int64_t(1) << 20, NBlk = (NV + BlkN - 1) / BlkN;
    std::vector<double> BSum(static_cast<size_t>(NBlk)), BSq(static_cast<size_t>(NBlk));
#pragma omp parallel for num_threads(NT) schedule(static) reduction(min : Lo) reduction(max : Hi) if (NT > 1)
    for (int64_t Bk = 0; Bk < NBlk; ++Bk)
    {
      double S1 = 0, S2 = 0;
      for (int64_t I = Bk * BlkN, E = std::min(NV, I + BlkN); I < E; ++I)
      {
        const double V = At(I);
        Lo = std::min(Lo, V);
        Hi = std::max(Hi, V);
        if ((I & 63) == 0)
        {
          S1 += V - X0;
          S2 += (V - X0) * (V - X0);
        }
      }
      BSum[size_t(Bk)] = S1;
      BSq[size_t(Bk)] = S2;
    }
    for (int64_t Bk = 0; Bk < NBlk; ++Bk)
    {
      Sum += BSum[size_t(Bk)];
      Sq += BSq[size_t(Bk)];
    }
    Ns = std::max<int64_t>((NV + 63) / 64, 1);
    const double Md = Sum / double(Ns);
    stream_header Hd0;
    Hd0.Center = std::min(Hi, std::max(Lo, X0 + Md));
    Sum = Hd0.Center;
    Sq = std::sqrt(std::max(0.0, Sq / double(Ns) - Md * Md)); // (the standard deviation)
  }
  stream_header Hd;
  Hd.Version = 6;
  for (int A = 0; A < 3; ++A)
    Hd.Dims[A] = Dims[A];
  Hd.F64Input = F64Input ? 1 : 0;
  Hd.Min = Lo;
  Hd.Max = Hi;
  Hd.Center = Sum;
  {
    static const int ShiftEnv = getenv("IDX2GPU_F32_SHIFT") ? atoi(getenv("IDX2GPU_F32_SHIFT")) : 0;
    const int Shift = ShiftEnv ? ShiftEnv : (F64Input ? 14 : 17);
    Hd.F32Transform = (Tolerance >= std::ldexp(Sq, -Shift)) ? 1 : 0;
  }
  Hd.SepAxes = O.SepAxes;
  Hd.NLevels = O.NLevels;
  Hd.Cut = CutFromTolerance(Tolerance);
  Hd.Rounding64 = D.Rounding64;
  Hd.RecOffset = D.RecOffset;
  Hd.Tolerance = Tolerance;
  Hd.NUnits = D.NUnits;
  Hd.NChunks = D.NChunks;
  Hd.Flags = (O.JR ? 1 : 0) | (O.SymSet == 1 ? 2 : 0);
  Hd.Reserved6[0] = int32_t(SymSet(O.SymSet == 1).Hash);
  Hd.Reserved6[1] = SepBrick;
  const bool Ok = Hd.F32Transform ? CompressT<float>(In, Dims, F64Input, Tolerance, O, Ly, &Hd, Out, Err)
                                  : CompressT<double>(In, Dims, F64Input, Tolerance, O, Ly, &Hd, Out, Err);
#if defined(IDX2V6_STUDY)
  v6study::Report(Out->size());
#endif
  return Ok;
}

bool
Decompress(const uint8_t* In, size_t Bytes, void* Out, int NThreads, std::string* Err)
{
  if (Bytes < sizeof(stream_header))
  {
    *Err = "truncated stream";
    return false;
  }
  stream_header Hd;
  memcpy(&Hd, In, sizeof(Hd));
  if (Hd.Magic != stream_header().Magic || Hd.Version != 6 || Hd.TotalBytes > Bytes)
  {
    *Err = "not a v6 stream";
    return false;
  }
  if (uint32_t(Hd.Reserved6[0]) != SymSet((Hd.Flags & 2) != 0).Hash)
  {
    *Err = "v6 stream coded with another default model";
    return false;
  }
  layout Ly;
  if (!BuildLayout(Hd.Dims, Hd.F64Input != 0, Hd.SepAxes, Hd.NLevels, Hd.Reserved6[1], &Ly))
  {
    *Err = "BuildPlan failed";
    return false;
  }
  const int NT = std::max(1, NThreads);
  return Hd.F32Transform ? DecompressT<float>(In, Bytes, Hd, Ly, Out, NT, Err)
                         : DecompressT<double>(In, Bytes, Hd, Ly, Out, NT, Err);
}

} // namespace idx2v6
