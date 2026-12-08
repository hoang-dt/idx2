/* idx2 stream v7 (progressive off, CPU). The transform, the weights and the quantization are v6's (the same decoded
data); the coding of the units is new, built for fast CPU encoding and decoding:
- the whole pyramid lives in one array: the encoder lifts a working copy of the input in place (level L at stride 2^L
  along the transformed axes), the decoder writes every coefficient at its place in the output array and lifts it
  back in place (no level arrays, no per-call allocation of the volume's size besides the encoder's working copy);
- units are ordered level by level (finest first), brick by brick (x fastest), the subbands of a brick together;
- symbol set T: every existing child of a significant node gets one symbol, so a node (frame) always takes one step
  per child; contexts depend on the frame and on the previous siblings only.

Stream (idx2Stream.h header, Version 7, Flags 1):
- TableOffset (TableBits): the unit exponents E (bits of the largest quantized magnitude, 0 = an empty unit) in v7
  order: a binary interpolative code (BIC) of the bit lengths of the segments of 64 units, then per segment the BIC
  of E + 1.
- ModelOffset (ModelBytes): varint NW (warps), per warp varint units, varint 16-bit words, varint tail bytes; then
  the model (bit stream, see WriteModel).
- SymOffset (SymBytes): per warp 16 bytes of nibbles (state bits - 17), the 32 states without their top bit (packed,
  32-bit padded), the words (16-bit, 32-bit padded).
- PayloadOffset: per warp its tails without the first min(124, tail bytes) bytes (carried by its rANS states: lane l
  starts the encoder from bits [31 l, 31 l + 31) of the warp's tails, the decoder ends with them).

A warp is a range of units (empty ones included). Its frames (significant internal nodes) are coded depth by depth
(units in order, nodes in order), 32 per round (lane l: frame 32 r + l); step c of a round codes child c of every lane
whose frame has an existing child c: s = Ps - Pc (Ps: the frame's plane, Pc: the child's, -1 if insignificant), for
leaves 2 s + r (r: the bit below the leaf's top bit, Pc >= 1). Context: the child height (capped at 3), the class of
Ps, the previous existing sibling (none, s = 0, 1, 2, >= 3, insignificant), the siblings at Ps so far (0, 1, >= 2; 0 on
the last existing child: forced). rANS: 32-bit states, 16-bit words, 12-bit static frequencies; per step the words are
read in lane order. Tails, per unit in order, per significant leaf in leaf order: the sign, then the bits below r
(Pc - 1 bits; Pc = 0: none); a unit of a single coefficient: the sign and its Pc bits below the top bit. */

#include "idx2V7Codec.h"
#include "idx2Plan.h"
#include "idx2Stream.h"
#include "idx2BrickCoder.h"
#include "Common.h"
#include "Volume.h"
#include "Memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace idx2v7
{

using namespace idx2gpu;
using idx2::v3i;

namespace
{

constexpr int SegUnits = 64;
constexpr int RansQ = 12;
constexpr uint32_t RansL = 1u << 16;
constexpr int NLanes = 32;
constexpr int CarryBytes = 124; // 32 lanes x 31 bits
constexpr int MaxDepth7 = 16;

/* ---------------- contexts and keys ---------------- */

constexpr int NPsc = 20; // planes 0..15, then 16-19, 20-23, 24-27, 28-31
constexpr int NCs = 24;  // child states: previous sibling (6) x siblings at Ps so far (4)
constexpr int NCtx = 4 * NPsc * NCs;

inline int
PsClass(int Ps)
{
  return Ps <= 15 ? Ps : 16 + ((Ps - 16) >> 2);
}

inline int
PsClassMax(int C)
{
  return C <= 15 ? C : 19 + 4 * (C - 16);
}

inline int
CtxOf(int Hc, int Psc, int Cs)
{
  return (Hc * NPsc + Psc) * NCs + Cs;
}

/* symbols of a context: internal children s = 0 .. Ps + 1, leaves 2 s + r */
inline int
Alphabet(int Ctx)
{
  const int Hc = Ctx / (NPsc * NCs), M = PsClassMax((Ctx / NCs) % NPsc);
  return Hc ? M + 2 : 2 * M + 3;
}

/* the count part of a child state: 0 none at Ps so far, 1 none and the last existing child, 2 one, 3 more */
inline int
CountState(int Cnt, bool Last)
{
  return Cnt == 0 ? (Last ? 1 : 0) : Cnt == 1 ? 2 : 3;
}

/* the previous-sibling part: 0 none, 1 + min(s, 3), 5 insignificant */
inline int
PrevState(int S, int Pc)
{
  return Pc < 0 ? 5 : 1 + std::min(S, 3);
}

struct key_tab
{
  std::vector<int> Base; // per context: its first key
  int NKeys = 0;
};

const key_tab&
Keys()
{
  static const key_tab* K = [] {
    key_tab* T = new key_tab;
    T->Base.resize(NCtx);
    int B = 0;
    for (int C = 0; C < NCtx; ++C)
    {
      T->Base[size_t(C)] = B;
      B += Alphabet(C);
    }
    T->NKeys = B;
    return T;
  }();
  return *K;
}

/* ---------------- bits ---------------- */

inline int
Clz32(uint32_t V)
{
#if defined(__GNUC__) || defined(__clang__)
  return V ? __builtin_clz(V) : 32;
#else
  int N = 0;
  while (N < 32 && !(V & 0x80000000u))
    V <<= 1, ++N;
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

struct bit_out
{
  std::vector<uint64_t> W;
  uint64_t Pos = 0;
  void Put(uint64_t V, int N) // N <= 57
  {
    if (N <= 0)
      return;
    V &= (uint64_t(1) << N) - 1;
    const size_t I = size_t(Pos >> 6);
    const int O = int(Pos & 63);
    if (I + 2 > W.size())
      W.resize(std::max<size_t>(64, (I + 2) * 2), 0);
    W[I] |= V << O;
    if (O + N > 64)
      W[I + 1] |= V >> (64 - O);
    Pos += uint64_t(N);
  }
  void Gamma(uint32_t V) // V >= 1
  {
    const int N = 31 - Clz32(V);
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

/* binary interpolative coding (as v6) */
inline void
BsbinPut(bit_out& S, uint32_t V, uint32_t R)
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
BsbinGet(bit_in& S, uint32_t R)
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

void
BicPut(bit_out& S, std::vector<uint32_t>& T, int N) // T[N - 1 .. 2N - 2] = the values (>= 1)
{
  if (N <= 0)
    return;
  for (int P = N - 2; P >= 0; --P)
    T[size_t(P)] = T[size_t(2 * P + 1)] + T[size_t(2 * P + 2)] - 1;
  S.Gamma(T[0]);
  for (int P = 0; P + 1 < N; ++P)
  {
    const uint32_t Pa = T[size_t(P)], L = T[size_t(2 * P + 1)], R = T[size_t(2 * P + 2)];
    BsbinPut(S, L <= R ? R - L + 1 : L - R, Pa);
  }
}

void
BicGet(bit_in& S, std::vector<uint32_t>& T, int N)
{
  if (N <= 0)
    return;
  T[0] = S.Gamma();
  for (int P = 0; P + 1 < N; ++P)
  {
    const uint32_t Pa = T[size_t(P)], V = BsbinGet(S, Pa);
    const uint32_t L = ((V + Pa) & 1u) == 0 ? 1 + (Pa - V) / 2 : (Pa + V + 1) / 2;
    T[size_t(2 * P + 1)] = L;
    T[size_t(2 * P + 2)] = Pa - L + 1;
  }
}

void
PutVar(std::vector<uint8_t>& B, uint64_t V)
{
  while (V >= 128)
  {
    B.push_back(uint8_t(V | 128));
    V >>= 7;
  }
  B.push_back(uint8_t(V));
}

uint64_t
GetVar(const uint8_t* B, size_t N, size_t& Pos)
{
  uint64_t V = 0;
  for (int Sh = 0; Sh < 64 && Pos < N; Sh += 7)
  {
    const uint8_t X = B[Pos++];
    V |= uint64_t(X & 127) << Sh;
    if (!(X & 128))
      break;
  }
  return V;
}

/* bits [Off, Off + Len) (Len <= 32) of a byte array with >= 8 bytes of slack */
inline uint32_t
GetRun(const uint8_t* B, uint64_t Off, int Len)
{
  uint64_t V;
  memcpy(&V, B + (Off >> 3), 8);
  V >>= (Off & 7);
  return uint32_t(V) & (Len >= 32 ? 0xFFFFFFFFu : ((1u << Len) - 1u));
}

inline void
PutRun(uint8_t* B, uint64_t Off, uint32_t Bits, int Len) // B zeroed, >= 8 bytes of slack
{
  if (Len <= 0)
    return;
  uint64_t V = uint64_t(Bits & (Len >= 32 ? 0xFFFFFFFFu : ((1u << Len) - 1u))) << (Off & 7);
  uint8_t* P = B + (Off >> 3);
  for (int K = 0; K < 5 && V; ++K, V >>= 8)
    P[K] |= uint8_t(V);
}

/* ---------------- the model: per used context 7-bit log-scale frequency codes ---------------- */

/* weight of a code q >= 1: 16 x 2^((q - 1) / 8) */
const uint64_t*
CodeWeights()
{
  static const uint64_t* W = [] {
    uint64_t* T = new uint64_t[128];
    T[0] = 0;
    for (int Q = 1; Q < 128; ++Q)
      T[Q] = uint64_t(std::llround(16.0 * std::exp2(double(Q - 1) / 8.0)));
    return T;
  }();
  return W;
}

/* 12-bit frequencies from the codes (0: absent): every present symbol >= 1, the sum 4096 (integer arithmetic:
the same on both sides) */
void
NormCodes(const uint8_t* Q, int A, uint16_t* F)
{
  const uint64_t* W = CodeWeights();
  uint64_t S = 0;
  int Big = -1;
  for (int K = 0; K < A; ++K)
  {
    S += W[Q[K]];
    if (Q[K] && (Big < 0 || Q[K] > Q[Big]))
      Big = K;
  }
  for (int K = 0; K < A; ++K)
    F[K] = 0;
  if (Big < 0)
    return;
  int Tot = 0;
  for (int K = 0; K < A; ++K)
    if (Q[K])
    {
      F[K] = uint16_t(std::max<uint64_t>(1, (W[Q[K]] * 4096 + S / 2) / S));
      Tot += F[K];
    }
  int Ex = Tot - 4096;
  if (Ex < 0)
    F[Big] = uint16_t(F[Big] - Ex);
  while (Ex > 0)
  { // take from the largest (the first if tied)
    int B = 0;
    for (int K = 1; K < A; ++K)
      if (F[K] > F[B])
        B = K;
    const int T = std::min(Ex, int(F[B]) - 1);
    F[B] = uint16_t(F[B] - T);
    Ex -= T;
    if (T == 0)
      break;
  }
}

struct model
{
  std::vector<uint16_t> F, Cum;           // per key (the encoder)
  std::vector<int32_t> Off;               // per context: its decoder table in the arena (-1: none)
  std::vector<uint8_t> Arena;             // per context: a 128-entry LUT (slot >> 5 -> symbol), then Cum (A + 1)
  std::vector<uint8_t> NSym;              // per context: the symbols of its table (A)
};

/* the encoder's model from the histogram; writes it */
void
BuildModel(const std::vector<uint32_t>& Hist, model* M, bit_out* Out)
{
  const key_tab& Kt = Keys();
  M->F.assign(size_t(Kt.NKeys), 0);
  M->Cum.assign(size_t(Kt.NKeys), 0);
  std::vector<int> Used;
  std::vector<int> Au(NCtx, 0);
  for (int C = 0; C < NCtx; ++C)
  {
    const int A = Alphabet(C), B = Kt.Base[size_t(C)];
    int Last = -1;
    for (int S = 0; S < A; ++S)
      if (Hist[size_t(B + S)])
        Last = S;
    if (Last >= 0)
    {
      Used.push_back(C);
      Au[size_t(C)] = Last + 1;
    }
  }
  Out->Gamma(uint32_t(Used.size()) + 1);
  int Prev = -1;
  std::vector<uint8_t> Q(128);
  std::vector<uint16_t> F(128);
  for (int C : Used)
  {
    const int A = Au[size_t(C)], B = Kt.Base[size_t(C)];
    uint32_t Mx = 0;
    for (int S = 0; S < A; ++S)
      Mx = std::max(Mx, Hist[size_t(B + S)]);
    for (int S = 0; S < A; ++S)
    {
      const uint32_t H = Hist[size_t(B + S)];
      Q[size_t(S)] = H ? uint8_t(std::min(127L, std::max(1L, 127 + std::lround(8.0 * std::log2(double(H) / double(Mx))))))
                       : uint8_t(0);
    }
    NormCodes(Q.data(), A, F.data());
    uint16_t Cm = 0;
    for (int S = 0; S < A; ++S)
    {
      M->F[size_t(B + S)] = F[size_t(S)];
      M->Cum[size_t(B + S)] = Cm;
      Cm = uint16_t(Cm + F[size_t(S)]);
    }
    Out->Gamma(uint32_t(C - Prev));
    Prev = C;
    Out->Gamma(uint32_t(A));
    for (int S = 0; S < A; ++S)
    {
      Out->Put(Q[size_t(S)] ? 1 : 0, 1);
      if (Q[size_t(S)])
        Out->Put(Q[size_t(S)], 7);
    }
  }
}

/* the decoder's tables */
bool
ParseModel(bit_in& Br, model* M, std::string* Err)
{
  M->Off.assign(NCtx, -1);
  M->NSym.assign(NCtx, 0);
  M->Arena.clear();
  const uint32_t NU = Br.Gamma() - 1;
  int Prev = -1;
  std::vector<uint8_t> Q(128);
  std::vector<uint16_t> F(128);
  for (uint32_t I = 0; I < NU; ++I)
  {
    const int C = Prev + int(Br.Gamma());
    if (C < 0 || C >= NCtx || Br.Pos > uint64_t(Br.Size) * 8)
    {
      *Err = "v7 model: bad context";
      return false;
    }
    Prev = C;
    const int A = int(Br.Gamma());
    if (A < 1 || A > Alphabet(C))
    {
      *Err = "v7 model: bad alphabet";
      return false;
    }
    for (int S = 0; S < A; ++S)
      Q[size_t(S)] = Br.Get(1) ? uint8_t(Br.Get(7)) : uint8_t(0);
    NormCodes(Q.data(), A, F.data());
    const size_t O = M->Arena.size();
    M->Arena.resize(O + 128 + size_t(A + 2) * 2, 0);
    uint8_t* Lut = M->Arena.data() + O;
    uint16_t* Cum = (uint16_t*)(Lut + 128);
    uint16_t Cm = 0;
    for (int S = 0; S < A; ++S)
    {
      Cum[S] = Cm;
      Cm = uint16_t(Cm + F[size_t(S)]);
    }
    Cum[A] = 4096;
    Cum[A + 1] = 0xFFFF;
    int S = 0;
    for (int Bk = 0; Bk < 128; ++Bk)
    {
      while (Cum[S + 1] <= uint32_t(Bk * 32))
        ++S;
      Lut[Bk] = uint8_t(S);
    }
    M->Off[size_t(C)] = int32_t(O);
    M->NSym[size_t(C)] = uint8_t(A);
  }
  return true;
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
  std::vector<unit_geo> U;                    // by plan unit
  std::vector<int> Ord;                       // v7 order -> plan unit
  std::vector<std::vector<uint32_t>> InvLeaf; // per tree: raster (x fastest over the tree dims) -> leaf
  int St[MaxLevels][3];                       // per level: the stride of a level coordinate in the full array
  int TotPasses = 0;
};

bool
BuildLayout(const int Dims[3], bool F64, int SepAxes, int NLevels, int SepBrick, layout* Ly)
{
  if (!BuildPlan(Dims, F64, SepAxes, NLevels, &Ly->Plan, SepBrick))
    return false;
  const plan_desc& D = Ly->Plan.Desc;
  Ly->U.assign(size_t(D.NUnits), unit_geo());
  for (const chunk_desc& Cd : Ly->Plan.Chunks)
  {
    const level_desc& Lv = D.Levels[Cd.Level];
    const subband_desc& S = Ly->Plan.Subbands[size_t(Cd.Sub)];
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
  /* v7 order: levels finest first, bricks x fastest, the subbands of a brick together */
  Ly->Ord.clear();
  for (int L = 0; L < D.NLevels; ++L)
  {
    std::vector<const chunk_desc*> Cs;
    for (const chunk_desc& Cd : Ly->Plan.Chunks)
      if (Cd.Level == L)
        Cs.push_back(&Cd);
    const level_desc& Lv = D.Levels[L];
    const int NB = Lv.NB[0] * Lv.NB[1] * Lv.NB[2];
    for (int Bk = 0; Bk < NB; ++Bk)
      for (const chunk_desc* Cd : Cs)
        Ly->Ord.push_back(Cd->UnitBase + Bk);
    for (int A = 0; A < 3; ++A)
      Ly->St[L][A] = (D.Axes & (1 << A)) ? (1 << L) : 1;
  }
  if (int(Ly->Ord.size()) != D.NUnits)
    return false;
  Ly->TotPasses = D.NLevels - 1 + D.Levels[D.NLevels - 1].Passes;
  Ly->InvLeaf.resize(Ly->Plan.Trees.size());
  for (size_t T = 0; T < Ly->Plan.Trees.size(); ++T)
  {
    const tree_desc& Td = Ly->Plan.Trees[T];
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

/* existing children of node Node (depth D): their first leaf lies in the valid extent */
inline uint32_t
ExistMask(const layout& Ly, const unit_geo& G, const tree_desc& T, int D, int Node)
{
  const int Nc = T.NChildren[D];
  if (G.Full)
    return (1u << Nc) - 1u;
  const int Nl = D + 1 >= T.Height ? 1 : T.NodeLeaves[D + 1];
  uint32_t E = 0;
  for (int C = 0; C < Nc; ++C)
  {
    const uint32_t Pos = Ly.Plan.LeafPos[size_t(T.LeafPosBase + int64_t(Node * Nc + C) * Nl)];
    if (int(Pos & 0x3FF) < G.SbV[0] && int((Pos >> 10) & 0x3FF) < G.SbV[1] && int((Pos >> 20) & 0x3FF) < G.SbV[2])
      E |= 1u << C;
  }
  return E;
}

/* ---------------- the encoder's units ---------------- */

struct unit_out
{
  uint8_t E = 0;
  bool Err = false;
  uint32_t NSym = 0;
  uint16_t NFr[MaxDepth7] = {};
  std::vector<uint8_t> Fx;    // per frame (depth by depth, nodes in order): its existing children
  std::vector<uint16_t> Keys; // per frame: the keys of its existing children, in child order
  std::vector<uint64_t> Tail; // tail bits (LSB first)
  uint32_t TailBits = 0;
};

struct unit_ws
{
  std::vector<uint32_t> Mg;
  std::vector<uint8_t> Neg;
  std::vector<int8_t> V;
};

struct tail_out
{
  std::vector<uint64_t>* W;
  uint32_t Pos = 0;
  void Put(uint64_t V, int N) // N <= 33
  {
    const size_t I = Pos >> 6;
    const int O = int(Pos & 63);
    if (I + 2 > W->size())
      W->resize(std::max<size_t>(8, (I + 2) * 2), 0);
    (*W)[I] |= V << O;
    if (O && O + N > 64)
      (*W)[I + 1] |= V >> (64 - O);
    Pos += uint32_t(N);
  }
};

template <typename Real> void
EncodeUnit(const layout& Ly, int U, const Real* A, const int N[3], int Cut, double Rounding, unit_out* Out,
           uint32_t* Hist, unit_ws& Ws)
{
  const key_tab& Kt = Keys();
  const unit_geo& G = Ly.U[size_t(U)];
  const tree_desc& T = Ly.Plan.Trees[size_t(G.Tree)];
  const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
  const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
  const int* St = Ly.St[G.Level];
  const int NL = T.NLeaves, H = T.Height;
  Out->E = 0;
  Out->Err = false;
  Out->NSym = 0;
  memset(Out->NFr, 0, sizeof(Out->NFr));
  Out->Fx.clear();
  Out->Keys.clear();
  Out->Tail.clear();
  Out->TailBits = 0;
  if (Ws.Mg.size() < size_t(NL))
  {
    Ws.Mg.resize(size_t(NL));
    Ws.Neg.resize(size_t(NL));
  }
  Ws.V.resize(size_t(T.NNodes));
  uint32_t* Mg = Ws.Mg.data();
  uint8_t* Neg = Ws.Neg.data();
  int8_t* Vu = Ws.V.data();
  const double* Wx = &Ly.Plan.Weights[size_t(Cd.WBase[0])];
  const double* Wy = &Ly.Plan.Weights[size_t(Cd.WBase[1])];
  const double* Wz = &Ly.Plan.Weights[size_t(Cd.WBase[2])];
  const uint32_t* Inv = Ly.InvLeaf[size_t(G.Tree)].data();
  const double Scale = std::ldexp(1.0, -Cut);
  if (size_t(G.SbV[0]) * size_t(G.SbV[1]) * size_t(G.SbV[2]) != size_t(NL))
  {
    memset(Mg, 0, size_t(NL) * 4);
    memset(Neg, 0, size_t(NL));
  }
  uint32_t OrAll = 0;
  bool Big = false;
  for (int Z = 0; Z < G.SbV[2]; ++Z)
  {
    const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
    for (int Y = 0; Y < G.SbV[1]; ++Y)
    {
      const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
      const double Wyz = Wy[Py] * Wz[Pz];
      const Real* Row = A + (int64_t(Pz) * St[2] * N[1] + int64_t(Py) * St[1]) * N[0];
      const uint32_t* IRow = Inv + (int64_t(Z) * T.D[1] + Y) * T.D[0];
      for (int X = 0; X < G.SbV[0]; ++X)
      {
        const int Px = G.O[0] + S.From[0] + X * S.Strd[0];
        const double Vv = (Wx[Px] * Wyz) * double(Row[int64_t(Px) * St[0]]);
        double Q = std::fabs(Vv) * Scale + Rounding;
        if (!(Q < 4294967296.0))
        {
          Big = Big || Q == Q;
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
  if (Big)
  {
    Out->Err = true;
    return;
  }
  if (!OrAll)
    return;
  const int E = 32 - Clz32(OrAll);
  Out->E = uint8_t(E);
  tail_out To{ &Out->Tail };
  if (H == 0)
  { // a single coefficient: the sign and its bits below the top bit
    const int Pl = E - 1;
    To.Put(uint64_t(Neg[0]) | (uint64_t(Mg[0] & ((1u << Pl) - 1u)) << 1), 1 + Pl);
    Out->TailBits = To.Pos;
    return;
  }
  int8_t* Lp = Vu + T.NodeBase[H];
  for (int I = 0; I < NL; ++I)
    Lp[I] = int8_t((31 - Clz32(Mg[I] | 1u)) - (Mg[I] == 0));
  for (int D = H - 1; D >= 0; --D)
  {
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int8_t* Ch = Vu + T.NodeBase[D + 1];
    int8_t* Pn = Vu + T.NodeBase[D];
    for (int J = 0; J < Nd; ++J, Ch += Nc)
    {
      int8_t Mx = Ch[0];
      for (int C = 1; C < Nc; ++C)
        Mx = std::max(Mx, Ch[C]);
      Pn[J] = Mx;
    }
  }
  /* the frames */
  for (int D = 0; D < H; ++D)
  {
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int Hc = std::min(H - D - 1, 3);
    const bool Leaf = D + 1 == H;
    for (int J = 0; J < Nd; ++J)
    {
      const int Ps = Vu[T.NodeBase[D] + J];
      if (Ps < 0)
        continue;
      const uint32_t Ex = ExistMask(Ly, G, T, D, J);
      Out->Fx.push_back(uint8_t(Ex));
      ++Out->NFr[D];
      const int8_t* Pk = Vu + T.NodeBase[D + 1] + J * Nc;
      const int Last = 31 - Clz32(Ex);
      const int Cb = CtxOf(Hc, PsClass(Ps), 0);
      int Pv = 0, Cn = 0;
      for (int C = 0; C < Nc; ++C)
      {
        if (!((Ex >> C) & 1u))
          continue;
        const int Pc = Pk[C], Sv = Ps - Pc;
        int Sy = Sv;
        if (Leaf)
          Sy = 2 * Sv + (Pc >= 1 ? int((Mg[J * Nc + C] >> (Pc - 1)) & 1u) : 0);
        const int Ctx = Cb + Pv * 4 + CountState(Cn, C == Last);
        const uint16_t K = uint16_t(Kt.Base[size_t(Ctx)] + Sy);
        Out->Keys.push_back(K);
        ++Hist[K];
        Pv = PrevState(Sv, Pc);
        Cn += Sv == 0;
      }
    }
  }
  Out->NSym = uint32_t(Out->Keys.size());
  /* the tails: per significant leaf the sign and the bits below the refinement bit */
  for (int I = 0; I < NL; ++I)
  {
    const int Pl = Lp[I];
    if (Pl < 0)
      continue;
    const int Nb = Pl >= 1 ? Pl - 1 : 0;
    To.Put(uint64_t(Neg[I]) | (uint64_t(Mg[I] & ((1u << Nb) - 1u)) << 1), 1 + Nb);
  }
  Out->TailBits = To.Pos;
}

/* pass K of the in-place pyramid: level L = min(K, NLevels - 1), pass k = K - L inside it; as v6 (the level array
lifted at lattice stride 2^k along all its axes), placed at stride 2^L along the transformed axes */
inline void
PassGeometry(const plan_desc& D, int K, v3i* Count3, v3i* Stride3, int* DoMask)
{
  const int L = std::min(K, D.NLevels - 1), Kp = K - L;
  const level_desc& Lv = D.Levels[L];
  *DoMask = 0;
  for (int A = 0; A < 3; ++A)
  {
    (*Stride3)[A] = ((D.Axes & (1 << A)) ? (1 << L) : 1) << Kp;
    (*Count3)[A] = (Lv.D[A] + (1 << Kp) - 1) >> Kp;
    if ((D.Axes & (1 << A)) && Lv.D[A] > 1)
      *DoMask |= 1 << A;
  }
}

/* ---------------- stream helpers ---------------- */

inline bool
ValidHeader(const stream_header& Hd, size_t Bytes)
{
  return Hd.Magic == stream_header().Magic && Hd.Version == 7 && Hd.Flags == 1 && Hd.TotalBytes <= Bytes;
}

struct prof
{
  bool On = getenv("IDX2V7_PROF") != nullptr;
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

/* ---------------- compression ---------------- */

template <typename Real> bool
CompressT(const void* In, const int Dims[3], bool F64In, const cpu_options& O, layout& Ly, stream_header* Hd,
          std::vector<uint8_t>* Out, std::string* Err)
{
  const plan_desc& D = Ly.Plan.Desc;
  const int NT = std::max(1, O.NThreads);
  const int64_t NV = int64_t(Dims[0]) * Dims[1] * Dims[2];
  const key_tab& Kt = Keys();
  prof Pf;
  /* the working array: the data minus the center, lifted in place (all levels) */
  std::unique_ptr<Real[]> Work(new Real[size_t(NV)]);
  Real* A = Work.get();
  {
    const Real C = Real(Hd->Center);
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
    for (int64_t I = 0; I < NV; ++I)
      A[I] = (F64In ? Real(((const double*)In)[I]) : Real(((const float*)In)[I])) - C;
  }
  Pf.Mark("center");
  idx2::SetLiftThreads(NT);
  idx2::volume Vol(idx2::buffer((const idx2::byte*)A, NV * int64_t(sizeof(Real))), v3i(Dims[0], Dims[1], Dims[2]),
                   sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64);
  for (int Ax = 0; Ax < 3; ++Ax)
    if (D.SepAxes & (1 << Ax))
      idx2::SeparableLift(true, &Vol, Ax, D.SepPasses);
  for (int K = 0; K < Ly.TotPasses; ++K)
  {
    v3i C3, S3;
    int Dm = 0;
    PassGeometry(D, K, &C3, &S3, &Dm);
    idx2::LiftPass(true, &Vol, C3, S3, Dm);
  }
  Pf.Mark("lift");
  /* the units */
  const int NU = D.NUnits;
  const int Cut = Hd->Cut;
  const double Rounding = D.Rounding64 / 64.0;
  std::vector<unit_out> Uo(static_cast<size_t>(NU)); // (v7 order)
  std::vector<std::vector<uint32_t>> HistT(static_cast<size_t>(NT));
  std::atomic<int> Bad(0);
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    unit_ws Ws;
#ifdef _OPENMP
    const int Tid = omp_get_thread_num();
#else
    const int Tid = 0;
#endif
    std::vector<uint32_t>& Hi = HistT[size_t(Tid)];
    Hi.assign(size_t(Kt.NKeys), 0);
#pragma omp for schedule(dynamic, 8)
    for (int I = 0; I < NU; ++I)
    {
      EncodeUnit<Real>(Ly, Ly.Ord[size_t(I)], A, Dims, Cut, Rounding, &Uo[size_t(I)], Hi.data(), Ws);
      if (Uo[size_t(I)].Err)
        ++Bad;
    }
  }
  Work.reset();
  if (Bad)
  {
    *Err = "more than 32 bit planes in a unit (not supported)";
    return false;
  }
  Pf.Mark("units");
  std::vector<uint32_t> Hist(size_t(Kt.NKeys), 0);
  for (int T = 0; T < NT; ++T)
    for (int K = 0; K < Kt.NKeys; ++K)
      Hist[size_t(K)] += HistT[size_t(T)][size_t(K)];
  HistT.clear();
  model Mo;
  bit_out MBits;
  BuildModel(Hist, &Mo, &MBits);
  std::vector<uint64_t> Rcp((size_t(1) << RansQ) + 1, 0);
  for (uint64_t F = 1; F <= (uint64_t(1) << RansQ); ++F)
    Rcp[size_t(F)] = ((uint64_t(1) << 45) + F - 1) / F;
  /* the warps: ranges of units of about equal decoding work (symbols + coefficients / 4) */
  std::vector<uint64_t> Cost(size_t(NU) + 1, 0);
  uint64_t TotSym = 0;
  int NNe = 0;
  for (int I = 0; I < NU; ++I)
  {
    const unit_out& Uu = Uo[size_t(I)];
    const tree_desc& T = Ly.Plan.Trees[size_t(Ly.U[size_t(Ly.Ord[size_t(I)])].Tree)];
    Cost[size_t(I) + 1] = Cost[size_t(I)] + Uu.NSym + uint64_t(T.NLeaves) / 4;
    TotSym += Uu.NSym;
    NNe += Uu.E != 0;
  }
  int NW = int(std::max<uint64_t>(1, (TotSym + 32767) / 32768));
  NW = std::max(NW, std::min(64, std::max(1, NNe)));
  NW = std::min(NW, NU);
  std::vector<int> WarpU(size_t(NW) + 1, 0);
  for (int K = 1; K < NW; ++K)
  {
    const uint64_t Tg = uint64_t((double(Cost[size_t(NU)]) * K) / NW);
    int U = int(std::lower_bound(Cost.begin(), Cost.begin() + NU, Tg) - Cost.begin());
    WarpU[size_t(K)] = std::min(std::max(U, WarpU[size_t(K) - 1] + 1), NU - (NW - K));
  }
  WarpU[size_t(NW)] = NU;
  Pf.Mark("model");
  /* per warp: the tails (carried + stored), the rANS states and words */
  struct warp_out
  {
    std::vector<uint8_t> Tail; // all its tail bytes
    uint32_t TailBytes = 0;
    uint32_t X[NLanes];
    std::vector<uint16_t> Words;
  };
  std::vector<warp_out> Wo(static_cast<size_t>(NW));
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    struct wfr
    {
      const uint16_t* K;
      uint8_t Ex;
    };
    std::vector<std::vector<wfr>> Dl(MaxDepth7);
    std::vector<uint16_t> Rev;
#pragma omp for schedule(dynamic, 1)
    for (int W = 0; W < NW; ++W)
    {
      warp_out& Ww = Wo[size_t(W)];
      const int U0 = WarpU[size_t(W)], U1 = WarpU[size_t(W) + 1];
      /* the tails */
      uint64_t TB = 0;
      for (int U = U0; U < U1; ++U)
        TB += Uo[size_t(U)].TailBits;
      Ww.TailBytes = uint32_t((TB + 7) / 8);
      Ww.Tail.assign(std::max<size_t>(Ww.TailBytes, CarryBytes) + 16, 0);
      {
        uint64_t P = 0;
        for (int U = U0; U < U1; ++U)
        {
          const unit_out& Uu = Uo[size_t(U)];
          for (uint32_t B = 0; B < Uu.TailBits; B += 32)
          {
            const int Ln = int(std::min<uint32_t>(32, Uu.TailBits - B));
            const uint64_t Wv = Uu.Tail[B >> 6] >> (B & 63);
            PutRun(Ww.Tail.data(), P + B, uint32_t(Wv), Ln);
          }
          P += Uu.TailBits;
        }
      }
      uint32_t* X = Ww.X;
      for (int L = 0; L < NLanes; ++L)
        X[L] = 0x80000000u | GetRun(Ww.Tail.data(), uint64_t(L) * 31, 31);
      /* the depth lists */
      for (auto& L : Dl)
        L.clear();
      int ND = 0;
      size_t NSy = 0;
      for (int U = U0; U < U1; ++U)
      {
        const unit_out& Uu = Uo[size_t(U)];
        if (!Uu.E || Uu.Fx.empty())
          continue;
        const uint16_t* K = Uu.Keys.data();
        size_t F = 0;
        for (int Dp = 0; Dp < MaxDepth7; ++Dp)
        {
          for (int I = 0; I < Uu.NFr[Dp]; ++I)
          {
            const uint8_t Ex = Uu.Fx[F++];
            Dl[size_t(Dp)].push_back({ K, Ex });
            K += Popc32(Ex);
          }
          if (Uu.NFr[Dp])
            ND = std::max(ND, Dp + 1);
        }
        NSy += Uu.Keys.size();
      }
      Rev.clear();
      Rev.reserve(NSy / 2 + 16);
      for (int Dp = ND - 1; Dp >= 0; --Dp)
      {
        const std::vector<wfr>& Fl = Dl[size_t(Dp)];
        for (int R = (int(Fl.size()) - 1) / NLanes; R >= 0; --R)
        {
          const wfr* F = Fl.data() + size_t(R) * NLanes;
          const int NLn = std::min(NLanes, int(Fl.size()) - R * NLanes);
          uint32_t AllEx = 0;
          for (int L = 0; L < NLn; ++L)
            AllEx |= F[L].Ex;
          for (int C = 31 - Clz32(AllEx | 1u); C >= 0; --C)
            for (int L = NLn - 1; L >= 0; --L)
            {
              const uint32_t Ex = F[L].Ex;
              if (!((Ex >> C) & 1u))
                continue;
              const uint16_t K = F[L].K[Popc32(Ex & ((1u << C) - 1u))];
              const uint32_t Fq = Mo.F[K], Cm = Mo.Cum[K];
              uint32_t Xs = X[L];
              if (uint64_t(Xs) >= (uint64_t(Fq) << 20))
              {
                Rev.push_back(uint16_t(Xs & 0xFFFFu));
                Xs >>= 16;
              }
              const uint32_t Qt = uint32_t(MulHi45(Xs, Rcp[Fq]));
              X[L] = (Qt << RansQ) + (Xs - Qt * Fq) + Cm;
            }
        }
      }
      Ww.Words.assign(Rev.rbegin(), Rev.rend());
    }
  }
  Pf.Mark("rans");
  /* the unit table */
  bit_out Tables;
  {
    const int NSeg = (NU + SegUnits - 1) / SegUnits;
    std::vector<bit_out> SegT(static_cast<size_t>(NSeg));
    std::vector<uint32_t> T(2 * SegUnits);
    for (int Sg = 0; Sg < NSeg; ++Sg)
    {
      const int U0 = Sg * SegUnits, N = std::min(SegUnits, NU - U0);
      for (int I = 0; I < N; ++I)
        T[size_t(N - 1 + I)] = uint32_t(Uo[size_t(U0 + I)].E) + 1u;
      BicPut(SegT[size_t(Sg)], T, N);
    }
    std::vector<uint32_t> Tt(size_t(std::max(1, 2 * NSeg)));
    for (int Sg = 0; Sg < NSeg; ++Sg)
      Tt[size_t(NSeg - 1 + Sg)] = uint32_t(SegT[size_t(Sg)].Pos) + 1u;
    BicPut(Tables, Tt, NSeg);
    for (int Sg = 0; Sg < NSeg; ++Sg)
    {
      const bit_out& Sb = SegT[size_t(Sg)];
      for (uint64_t P = 0; P < Sb.Pos; P += 32)
      {
        const int Ln = int(std::min<uint64_t>(32, Sb.Pos - P));
        Tables.Put(GetRun(Sb.Data(), P, Ln), Ln);
      }
    }
  }
  /* the directory and the model */
  std::vector<uint8_t> Model;
  PutVar(Model, uint64_t(NW));
  for (int W = 0; W < NW; ++W)
  {
    PutVar(Model, uint64_t(WarpU[size_t(W) + 1] - WarpU[size_t(W)]));
    PutVar(Model, Wo[size_t(W)].Words.size());
    PutVar(Model, Wo[size_t(W)].TailBytes);
  }
  Model.insert(Model.end(), MBits.Data(), MBits.Data() + MBits.Bytes());
  /* the symbol segments and the payload */
  std::vector<uint64_t> SegOff(size_t(NW) + 1, 0), PayOff(size_t(NW) + 1, 0);
  std::vector<uint32_t> StateBits(static_cast<size_t>(NW), 0);
  for (int W = 0; W < NW; ++W)
  {
    const warp_out& Ww = Wo[size_t(W)];
    uint32_t Sb = 0;
    for (int L = 0; L < NLanes; ++L)
      Sb += uint32_t(32 - Clz32(Ww.X[L]) - 1);
    StateBits[size_t(W)] = Sb;
    SegOff[size_t(W) + 1] = SegOff[size_t(W)] + 16 + uint64_t((Sb + 31) / 32) * 4 + uint64_t((Ww.Words.size() + 1) / 2) * 4;
    PayOff[size_t(W) + 1] = PayOff[size_t(W)] + (Ww.TailBytes - std::min<uint32_t>(Ww.TailBytes, CarryBytes));
  }
  Hd->TableBits = Tables.Pos;
  Hd->TableOffset = (sizeof(stream_header) + 15) / 16 * 16;
  Hd->ModelOffset = (Hd->TableOffset + (Hd->TableBits + 7) / 8 + 15) / 16 * 16;
  Hd->ModelBytes = Model.size();
  Hd->SymOffset = (Hd->ModelOffset + Hd->ModelBytes + 15) / 16 * 16;
  Hd->SymBytes = SegOff[size_t(NW)];
  Hd->PayloadOffset = (Hd->SymOffset + Hd->SymBytes + 15) / 16 * 16;
  Hd->PayloadBits = PayOff[size_t(NW)] * 8;
  Hd->TotalBytes = Hd->PayloadOffset + PayOff[size_t(NW)];
  Out->assign(size_t(Hd->TotalBytes), 0);
  uint8_t* Ob = Out->data();
  memcpy(Ob + Hd->TableOffset, Tables.Data(), Tables.Bytes());
  memcpy(Ob + Hd->ModelOffset, Model.data(), Model.size());
#pragma omp parallel for num_threads(NT) schedule(dynamic, 16) if (NT > 1)
  for (int W = 0; W < NW; ++W)
  {
    const warp_out& Ww = Wo[size_t(W)];
    uint8_t* Sg = Ob + Hd->SymOffset + SegOff[size_t(W)];
    uint64_t SbO = 0;
    std::vector<uint8_t> Pk(size_t((StateBits[size_t(W)] + 31) / 32) * 4 + 8, 0);
    for (int L = 0; L < NLanes; ++L)
    {
      const uint32_t Xs = Ww.X[L];
      const int Lb = 32 - Clz32(Xs);
      Sg[L >> 1] |= uint8_t((Lb - 17) << (4 * (L & 1)));
      PutRun(Pk.data(), SbO, Xs & ((1u << (Lb - 1)) - 1u), Lb - 1);
      SbO += uint64_t(Lb - 1);
    }
    memcpy(Sg + 16, Pk.data(), size_t((StateBits[size_t(W)] + 31) / 32) * 4);
    uint8_t* Wd = Sg + 16 + (StateBits[size_t(W)] + 31) / 32 * 4;
    if (!Ww.Words.empty())
      memcpy(Wd, Ww.Words.data(), Ww.Words.size() * 2);
    const uint32_t Cb = std::min<uint32_t>(Ww.TailBytes, CarryBytes);
    if (Ww.TailBytes > Cb)
      memcpy(Ob + Hd->PayloadOffset + PayOff[size_t(W)], Ww.Tail.data() + Cb, Ww.TailBytes - Cb);
  }
  memcpy(Ob, Hd, sizeof(stream_header));
  Pf.Mark("out");
  Pf.Print("v7 enc");
  if (Pf.On)
    fprintf(stderr, "v7 bytes: total %llu tables %llu model %llu sym %llu payload %llu (symbols %llu, warps %d)\n",
            (unsigned long long)Hd->TotalBytes, (unsigned long long)((Hd->TableBits + 7) / 8),
            (unsigned long long)Hd->ModelBytes, (unsigned long long)Hd->SymBytes,
            (unsigned long long)PayOff[size_t(NW)], (unsigned long long)TotSym, NW);
  return true;
}

/* ---------------- decompression ---------------- */

struct dframe
{
  int U;    // v7 unit index
  int Node; // node index at its depth
  int Ps;
};

template <typename Real> bool
DecompressT(const uint8_t* In, size_t Bytes, const stream_header& Hd, layout& Ly, void* OutV, int NT, std::string* Err)
{
  const plan_desc& D = Ly.Plan.Desc;
  const int NU = D.NUnits;
  const int64_t NV = int64_t(Hd.Dims[0]) * Hd.Dims[1] * Hd.Dims[2];
  const int N3[3] = { Hd.Dims[0], Hd.Dims[1], Hd.Dims[2] };
  prof Pf;
  /* the unit exponents */
  std::vector<uint8_t> Exps(size_t(NU), 0);
  {
    bit_in Tb{ In + Hd.TableOffset, std::min<size_t>(size_t((Hd.TableBits + 7) / 8), Bytes - size_t(Hd.TableOffset)), 0 };
    const int NSeg = (NU + SegUnits - 1) / SegUnits;
    std::vector<uint32_t> T(size_t(std::max(1, 2 * NSeg)));
    BicGet(Tb, T, NSeg);
    std::vector<uint64_t> SegOff(size_t(NSeg) + 1, 0);
    for (int Sg = 0; Sg < NSeg; ++Sg)
      SegOff[size_t(Sg) + 1] = SegOff[size_t(Sg)] + (T[size_t(NSeg - 1 + Sg)] - 1);
    const uint64_t Top = Tb.Pos;
    std::vector<uint32_t> Ts(2 * SegUnits);
    for (int Sg = 0; Sg < NSeg; ++Sg)
    {
      bit_in S{ Tb.B, Tb.Size, Top + SegOff[size_t(Sg)] };
      const int U0 = Sg * SegUnits, N = std::min(SegUnits, NU - U0);
      BicGet(S, Ts, N);
      for (int I = 0; I < N; ++I)
        Exps[size_t(U0 + I)] = uint8_t(std::min<uint32_t>(33, Ts[size_t(N - 1 + I)] - 1));
    }
  }
  /* the directory, the model */
  const uint8_t* Mr = In + Hd.ModelOffset;
  size_t Pos = 0;
  const int NW = int(GetVar(Mr, Hd.ModelBytes, Pos));
  if (NW < 1 || NW > NU)
  {
    *Err = "v7 stream: bad warp count";
    return false;
  }
  std::vector<int> WarpU(size_t(NW) + 1, 0);
  std::vector<uint32_t> NWords(static_cast<size_t>(NW)), TailB(static_cast<size_t>(NW));
  for (int W = 0; W < NW; ++W)
  {
    WarpU[size_t(W) + 1] = WarpU[size_t(W)] + int(GetVar(Mr, Hd.ModelBytes, Pos));
    NWords[size_t(W)] = uint32_t(GetVar(Mr, Hd.ModelBytes, Pos));
    TailB[size_t(W)] = uint32_t(GetVar(Mr, Hd.ModelBytes, Pos));
  }
  if (WarpU[size_t(NW)] != NU)
  {
    *Err = "v7 stream: bad warp directory";
    return false;
  }
  model Mo;
  {
    bit_in Br{ Mr + Pos, size_t(Hd.ModelBytes) - Pos, 0 };
    if (!ParseModel(Br, &Mo, Err))
      return false;
  }
  std::vector<uint64_t> SegOff(size_t(NW) + 1, 0), PayOff(size_t(NW) + 1, 0);
  std::vector<uint32_t> StateBits(static_cast<size_t>(NW), 0);
  for (int W = 0; W < NW; ++W)
  {
    if (Hd.SymOffset + SegOff[size_t(W)] + 16 > Bytes)
    {
      *Err = "v7 stream: truncated";
      return false;
    }
    const uint8_t* Sg = In + Hd.SymOffset + SegOff[size_t(W)];
    uint32_t Sb = 0;
    for (int L = 0; L < NLanes; ++L)
      Sb += uint32_t(16 + ((Sg[L >> 1] >> (4 * (L & 1))) & 15));
    StateBits[size_t(W)] = Sb;
    SegOff[size_t(W) + 1] = SegOff[size_t(W)] + 16 + uint64_t((Sb + 31) / 32) * 4 + uint64_t((NWords[size_t(W)] + 1) / 2) * 4;
    PayOff[size_t(W) + 1] = PayOff[size_t(W)] + (TailB[size_t(W)] - std::min<uint32_t>(TailB[size_t(W)], CarryBytes));
  }
  if (Hd.SymOffset + SegOff[size_t(NW)] > Bytes || Hd.PayloadOffset + PayOff[size_t(NW)] > Bytes)
  {
    *Err = "v7 stream: truncated";
    return false;
  }
  Pf.Mark("tables");
  /* the output array as the transform's array */
  std::unique_ptr<Real[]> Tmp;
  Real* Ar = nullptr;
  if (sizeof(Real) == 8 && !Hd.F64Input)
  {
    Tmp.reset(new Real[size_t(NV)]);
    Ar = Tmp.get();
  }
  else
    Ar = (Real*)OutV; // (float transform of float64 data: the first half of the output)
  std::vector<double> RWeights(Ly.Plan.Weights.size());
  for (size_t K = 0; K < RWeights.size(); ++K)
    RWeights[K] = 1.0 / Ly.Plan.Weights[K];
  const int Cut = Hd.Cut;
  const double Rounding = Hd.Rounding64 / 64.0, Bias = Hd.RecOffset - Rounding, ScaleC = std::ldexp(1.0, Cut);
  std::atomic<int> Bad(0);
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    std::vector<dframe> FA, FB;
    std::vector<uint8_t> LeafB, Tails;
    std::vector<uint32_t> LeafOff;
    std::vector<double> Vals;
#pragma omp for schedule(dynamic, 1)
    for (int W = 0; W < NW; ++W)
    {
      const int U0 = WarpU[size_t(W)], U1 = WarpU[size_t(W) + 1];
      const uint8_t* Sg = In + Hd.SymOffset + SegOff[size_t(W)];
      uint32_t X[NLanes];
      {
        uint8_t Sp[128 + 16] = {}; // (the packed states, with slack)
        memcpy(Sp, Sg + 16, size_t((StateBits[size_t(W)] + 31) / 32) * 4);
        uint64_t SbO = 0;
        for (int L = 0; L < NLanes; ++L)
        {
          const int Lb = 17 + ((Sg[L >> 1] >> (4 * (L & 1))) & 15);
          X[L] = (1u << (Lb - 1)) | GetRun(Sp, SbO, Lb - 1);
          SbO += uint64_t(Lb - 1);
        }
      }
      const uint16_t* Wd = (const uint16_t*)(Sg + 16 + (StateBits[size_t(W)] + 31) / 32 * 4);
      const uint32_t NWd = NWords[size_t(W)];
      uint32_t Ptr = 0;
      /* the leaf bytes of the warp's units */
      LeafOff.assign(size_t(U1 - U0) + 1, 0);
      for (int U = U0; U < U1; ++U)
      {
        const tree_desc& T = Ly.Plan.Trees[size_t(Ly.U[size_t(Ly.Ord[size_t(U)])].Tree)];
        LeafOff[size_t(U - U0) + 1] = LeafOff[size_t(U - U0)] + (Exps[size_t(U)] && T.Height >= 1 ? uint32_t(T.NLeaves) : 0u);
      }
      LeafB.assign(LeafOff.back() + 8, 0xFF);
      FA.clear();
      for (int U = U0; U < U1; ++U)
        if (Exps[size_t(U)] && Ly.Plan.Trees[size_t(Ly.U[size_t(Ly.Ord[size_t(U)])].Tree)].Height >= 1)
          FA.push_back({ U, 0, int(Exps[size_t(U)]) - 1 });
      const uint8_t* Ar8 = Mo.Arena.data();
      const int32_t* Off = Mo.Off.data();
      bool WBad = false;
      for (int Dp = 0; !FA.empty() && !WBad; ++Dp)
      {
        FB.clear();
        for (size_t R = 0; R < FA.size(); R += NLanes)
        {
          const int NLn = int(std::min<size_t>(NLanes, FA.size() - R));
          uint32_t Ex[NLanes];
          int Last[NLanes], Ps[NLanes], Base[NLanes], Pv[NLanes], Cn[NLanes], Nc[NLanes];
          bool Lf[NLanes];
          int8_t Pk[NLanes][8];
          uint8_t* LfB[NLanes];
          uint32_t AllEx = 0;
          for (int L = 0; L < NLn; ++L)
          {
            const dframe& F = FA[R + size_t(L)];
            const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(F.U)])];
            const tree_desc& T = Ly.Plan.Trees[size_t(G.Tree)];
            Nc[L] = T.NChildren[Dp];
            Ex[L] = ExistMask(Ly, G, T, Dp, F.Node);
            AllEx |= Ex[L];
            Last[L] = 31 - Clz32(Ex[L]);
            Ps[L] = F.Ps;
            Lf[L] = Dp + 1 == T.Height;
            Base[L] = CtxOf(std::min(T.Height - Dp - 1, 3), PsClass(F.Ps), 0);
            Pv[L] = 0;
            Cn[L] = 0;
            LfB[L] = LeafB.data() + LeafOff[size_t(F.U - U0)] + size_t(F.Node) * size_t(Nc[L]);
            memset(Pk[L], -1, 8);
          }
          for (int C = 0; AllEx >> C; ++C)
            for (int L = 0; L < NLn; ++L)
            {
              if (!((Ex[L] >> C) & 1u))
                continue;
              const int32_t O = Off[Base[L] + Pv[L] * 4 + CountState(Cn[L], C == Last[L])];
              if (O < 0)
              {
                WBad = true;
                break;
              }
              const uint8_t* Tb = Ar8 + O;
              const uint16_t* Cm = (const uint16_t*)(Tb + 128);
              const uint32_t Xs = X[L], Slot = Xs & ((1u << RansQ) - 1u);
              uint32_t Sy = Tb[Slot >> 5];
              while (Cm[Sy + 1] <= Slot)
                ++Sy;
              const uint32_t C0 = Cm[Sy];
              uint32_t Xn = (uint32_t(Cm[Sy + 1]) - C0) * (Xs >> RansQ) + Slot - C0;
              if (Xn < RansL)
              {
                Xn = (Xn << 16) | (Ptr < NWd ? Wd[Ptr] : 0u);
                ++Ptr;
              }
              X[L] = Xn;
              const int Sv = Lf[L] ? int(Sy >> 1) : int(Sy);
              if (Sv > Ps[L] + 1)
              {
                WBad = true;
                break;
              }
              const int Pc = Ps[L] - Sv;
              Pk[L][C] = int8_t(Pc);
              if (Lf[L])
                LfB[L][C] = Pc < 0 ? uint8_t(0xFF) : uint8_t(Pc | (Pc >= 1 ? 0x40 | ((Sy & 1u) << 5) : 0));
              Pv[L] = PrevState(Sv, Pc);
              Cn[L] += Sv == 0;
            }
          for (int L = 0; L < NLn; ++L)
            if (!Lf[L])
              for (int C = 0; C < Nc[L]; ++C)
                if (Pk[L][C] >= 0)
                  FB.push_back({ FA[R + size_t(L)].U, FA[R + size_t(L)].Node * Nc[L] + C, Pk[L][C] });
        }
        std::swap(FA, FB);
      }
      if (WBad || Ptr > NWd)
      {
        Bad = 1;
        continue;
      }
      /* the tails: the carried bytes from the final states, then the stored ones */
      const uint32_t TB = TailB[size_t(W)], Cb = std::min<uint32_t>(TB, CarryBytes);
      Tails.assign(size_t(std::max<uint32_t>(TB, CarryBytes)) + 16, 0);
      for (int L = 0; L < NLanes; ++L)
        PutRun(Tails.data(), uint64_t(L) * 31, X[L] & 0x7FFFFFFFu, 31);
      if (TB > Cb)
        memcpy(Tails.data() + Cb, In + Hd.PayloadOffset + PayOff[size_t(W)], TB - Cb);
      memset(Tails.data() + TB, 0, Tails.size() - TB);
      /* the units: values in leaf order, then to their places */
      uint64_t Pr = 0;
      for (int U = U0; U < U1; ++U)
      {
        const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(U)])];
        const tree_desc& T = Ly.Plan.Trees[size_t(G.Tree)];
        const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
        const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
        const int* St = Ly.St[G.Level];
        const int E = Exps[size_t(U)], NL = T.NLeaves;
        Vals.resize(size_t(NL));
        double* Va = Vals.data();
        if (!E)
          memset(Va, 0, size_t(NL) * sizeof(double));
        else if (T.Height == 0)
        {
          const int Pl = E - 1;
          const uint32_t Rr = GetRun(Tails.data(), Pr, 1 + Pl);
          Pr += uint64_t(1 + Pl);
          const uint32_t Mg = (1u << Pl) | ((Rr >> 1) & ((1u << Pl) - 1u));
          const double Vv = (double(Mg) + Bias) * ScaleC;
          Va[0] = (Rr & 1u) ? -Vv : Vv;
          for (int I = 1; I < NL; ++I)
            Va[I] = 0;
        }
        else
        {
          const uint8_t* Lp = LeafB.data() + LeafOff[size_t(U - U0)];
          for (int I = 0; I < NL; ++I)
          {
            const uint32_t B = Lp[I];
            const uint32_t Sg1 = B != 0xFFu;
            const uint32_t Pl = B & 31u, Jr = (B >> 6) & 1u, JrB = (B >> 5) & 1u;
            const uint32_t Eb = Pl - Jr;
            const uint32_t Nb = Sg1 ? 1u + Eb : 0u;
            const uint32_t Rr = Nb ? GetRun(Tails.data(), Pr, 32) : 0u;
            Pr += Nb;
            const uint32_t Mg = (1u << Pl) | ((Jr & JrB) << Eb) | ((Rr >> 1) & ((1u << Eb) - 1u));
            const double Vv = (double(Mg) + Bias) * ScaleC;
            Va[I] = Sg1 ? ((Rr & 1u) ? -Vv : Vv) : 0.0;
          }
        }
        const double* RWx = RWeights.data() + Cd.WBase[0];
        const double* RWy = RWeights.data() + Cd.WBase[1];
        const double* RWz = RWeights.data() + Cd.WBase[2];
        const uint32_t* Inv = Ly.InvLeaf[size_t(G.Tree)].data();
        for (int Z = 0; Z < G.SbV[2]; ++Z)
        {
          const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
          for (int Y = 0; Y < G.SbV[1]; ++Y)
          {
            const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
            const uint32_t* IRow = Inv + (int64_t(Z) * T.D[1] + Y) * T.D[0];
            Real* Row = Ar + (int64_t(Pz) * St[2] * N3[1] + int64_t(Py) * St[1]) * N3[0];
            const double Ryz = RWy[Py] * RWz[Pz];
            for (int Xx = 0; Xx < G.SbV[0]; ++Xx)
            {
              const int Px = G.O[0] + S.From[0] + Xx * S.Strd[0];
              Row[int64_t(Px) * St[0]] = Real(Va[IRow[Xx]] * (RWx[Px] * Ryz));
            }
          }
        }
      }
      if (Pr > uint64_t(TB) * 8)
        Bad = 1;
    }
  }
  if (Bad)
  {
    *Err = "v7 stream: corrupt symbols or tails";
    return false;
  }
  Pf.Mark("units");
  /* the inverse transform in place */
  idx2::SetLiftThreads(NT);
  idx2::volume Vol(idx2::buffer((const idx2::byte*)Ar, NV * int64_t(sizeof(Real))), v3i(N3[0], N3[1], N3[2]),
                   sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64);
  for (int K = Ly.TotPasses - 1; K >= 0; --K)
  {
    v3i C3, S3;
    int Dm = 0;
    PassGeometry(D, K, &C3, &S3, &Dm);
    idx2::LiftPass(false, &Vol, C3, S3, Dm);
  }
  for (int Ax = 2; Ax >= 0; --Ax)
    if (D.SepAxes & (1 << Ax))
      idx2::SeparableLift(false, &Vol, Ax, D.SepPasses);
  Pf.Mark("lift");
  const double C0 = Hd.Center;
  if (sizeof(Real) == 4 && Hd.F64Input)
  { /* float transform of float64 data: expand in place from the end, in halving ranges (each range reads floats the
    previous ranges did not overwrite) */
    double* Od = (double*)OutV;
    const float* Fs = (const float*)OutV;
    int64_t Hi = NV;
    while (Hi > 1)
    { // (range [Lo, Hi) writes the float slots [2 Lo, 2 Hi), all >= Hi: read already or unused)
      const int64_t Lo = (Hi + 1) / 2;
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1 && Hi - Lo > 65536)
      for (int64_t I = Lo; I < Hi; ++I)
        Od[I] = double(Fs[I]) + C0;
      Hi = Lo;
    }
    if (NV > 0)
    {
      const float F0 = Fs[0];
      Od[0] = double(F0) + C0;
    }
  }
  else if (sizeof(Real) == 8 && !Hd.F64Input)
  {
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
    for (int64_t I = 0; I < NV; ++I)
      ((float*)OutV)[I] = float(double(Ar[I]) + C0);
  }
  else
  {
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
    for (int64_t I = 0; I < NV; ++I)
      Ar[I] = Real(double(Ar[I]) + C0);
  }
  Pf.Mark("out");
  Pf.Print("v7 dec");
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
  if (!ValidHeader(Hd, Bytes))
    return false;
  for (int A = 0; A < 3; ++A)
    Dims[A] = Hd.Dims[A];
  *F64Input = Hd.F64Input != 0;
  return true;
}

bool
Compress(const void* In, const int Dims[3], bool F64Input, double Tolerance, const cpu_options& O,
         std::vector<uint8_t>* Out, std::string* Err)
{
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
  /* statistics: range (exact), mean and standard deviation (every 64th value), as v6 */
  double Lo = 0, Hi = 0, Sum = 0, Sq = 0;
  {
    auto At = [&](int64_t I) { return F64Input ? ((const double*)In)[I] : double(((const float*)In)[I]); };
    Lo = Hi = At(0);
    const double X0 = At(0);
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
    const int64_t Ns = std::max<int64_t>((NV + 63) / 64, 1);
    const double Md = Sum / double(Ns);
    Sum = std::min(Hi, std::max(Lo, X0 + Md));
    Sq = std::sqrt(std::max(0.0, Sq / double(Ns) - Md * Md));
  }
  stream_header Hd;
  Hd.Version = 7;
  for (int A = 0; A < 3; ++A)
    Hd.Dims[A] = Dims[A];
  Hd.F64Input = F64Input ? 1 : 0;
  Hd.Min = Lo;
  Hd.Max = Hi;
  Hd.Center = Sum;
  Hd.F32Transform = (Tolerance >= std::ldexp(Sq, F64Input ? -14 : -17)) ? 1 : 0;
  Hd.SepAxes = O.SepAxes;
  Hd.NLevels = O.NLevels;
  Hd.Cut = CutFromTolerance(Tolerance);
  Hd.Rounding64 = D.Rounding64;
  Hd.RecOffset = D.RecOffset;
  Hd.Tolerance = Tolerance;
  Hd.NUnits = D.NUnits;
  Hd.NChunks = D.NChunks;
  Hd.Flags = 1;
  Hd.Reserved6[1] = SepBrick;
  return Hd.F32Transform ? CompressT<float>(In, Dims, F64Input, O, Ly, &Hd, Out, Err)
                         : CompressT<double>(In, Dims, F64Input, O, Ly, &Hd, Out, Err);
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
  if (!ValidHeader(Hd, Bytes))
  {
    *Err = "not a v7 stream";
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

} // namespace idx2v7
