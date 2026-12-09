/* idx2 stream v7 (progressive off, CPU). The transform, the weights and the quantization are v6's (the same decoded
data); the coding of the units is new, built for fast CPU encoding and decoding:
- the whole pyramid lives in one array: the encoder lifts a working copy of the input in place (level L at stride 2^L
  along the transformed axes), the decoder writes every coefficient at its place in the output array and lifts it
  back in place (no level arrays, no per-call allocation of the volume's size besides the encoder's working copy);
- units are ordered level by level (finest first), brick by brick (x fastest), the subbands of a brick together;
- symbol set T: every existing child of a significant node gets one symbol, so a node (frame) always takes one step
  per child; contexts depend on the frame and on the previous siblings only.

Stream (idx2Stream.h header, Version 7, Flags 1 or 3; bit 1: a warp's frames with its full units first):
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
#include "idx2V7Lift.h"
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
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <sys/mman.h>
#endif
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
  uint32_t HP[4][32];    // per child height class and plane: the first key of state 0 | the alphabet << 16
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
    for (int H = 0; H < 4; ++H)
      for (int P = 0; P < 32; ++P)
      {
        const int C = CtxOf(H, PsClass(P), 0);
        T->HP[H][P] = uint32_t(T->Base[size_t(C)]) | (uint32_t(Alphabet(C)) << 16);
      }
    return T;
  }();
  return *K;
}

/* ---------------- bits ---------------- */

inline uint64_t
CyNow()
{
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  return __builtin_ia32_rdtsc();
#else
  return 0;
#endif
}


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
  std::vector<uint16_t> F, Cum; // per key (the encoder)
  /* (decoder) per context at E32 + context x Stride: NBk entries, one per 2^BS slots: the symbol | frequency << 7 |
  cumulative << 20 when the 32 slots belong to one symbol, else the symbol of the first slot with frequency 0 (search
  the cumulative table that follows: A + 2 uint16); a context without a table decodes symbol 127 (invalid) */
  uint32_t* E32 = nullptr; // (a buffer of the decoding thread, kept across calls)
  int BS = 5, NBk = 128, Stride = 192; // (decoder) slots per bucket 2^BS, buckets, uint32 per context table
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
ParseModel(bit_in& Br, model* M, std::string* Err, int NT = 1)
{
  static const int BsEnv = getenv("IDX2V7_BS") ? std::max(0, std::min(7, atoi(getenv("IDX2V7_BS")))) : 3;
  M->BS = BsEnv;
  M->NBk = 4096 >> BsEnv;
  M->Stride = M->NBk + 64;
  static thread_local std::vector<uint32_t> E32B;
  E32B.resize(size_t(NCtx + 1) * size_t(M->Stride));
  M->E32 = E32B.data();
  /* the contexts' codes (sequential), then the tables (in parallel; contexts without a table decode symbol 127) */
  const uint32_t NU = Br.Gamma() - 1;
  if (getenv("IDX2V7_PROF"))
    fprintf(stderr, "v7 model: %u contexts used\n", NU);
  if (NU > uint32_t(NCtx))
  {
    *Err = "v7 model: bad context count";
    return false;
  }
  static thread_local std::vector<int16_t> CtxIx;   // per context: its index in the coded list, -1 none
  static thread_local std::vector<uint8_t> CodeQ;   // per coded context: 128 codes
  static thread_local std::vector<uint8_t> CodeA;   // per coded context: the alphabet
  CtxIx.assign(size_t(NCtx + 1), -1);
  CodeQ.resize(size_t(NU) * 128);
  CodeA.resize(NU);
  int Prev = -1;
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
    CtxIx[size_t(C)] = int16_t(I);
    CodeA[I] = uint8_t(A);
    uint8_t* Q = CodeQ.data() + size_t(I) * 128;
    for (int S = 0; S < A; ++S)
      Q[S] = Br.Get(1) ? uint8_t(Br.Get(7)) : uint8_t(0);
  }
  if (Br.Pos > uint64_t(Br.Size) * 8)
  {
    *Err = "v7 model: truncated";
    return false;
  }
  const int NBk = M->NBk, BS = M->BS, Stride = M->Stride;
  uint32_t* E32 = M->E32;
  const int16_t* CtxIxP = CtxIx.data(); // (the thread-local buffers by pointer: the pool threads have their own)
  const uint8_t *CodeQP = CodeQ.data(), *CodeAP = CodeA.data();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 32) if (NT > 1)
  for (int C = 0; C <= NCtx; ++C)
  {
    uint32_t* Tb = E32 + size_t(C) * size_t(Stride);
    const int I = CtxIxP[size_t(C)];
    if (I < 0)
    {
      for (int K = 0; K < NBk; ++K)
        Tb[K] = 127u | (4096u << 7);
      continue;
    }
    const int A = CodeAP[size_t(I)];
    uint16_t F[128], Cum[132];
    NormCodes(CodeQP + size_t(I) * 128, A, F);
    uint16_t Cm = 0;
    for (int S = 0; S < A; ++S)
    {
      Cum[S] = Cm;
      Cm = uint16_t(Cm + F[S]);
    }
    Cum[A] = 4096;
    Cum[A + 1] = 0xFFFF;
    int S = 0;
    for (int Bk = 0; Bk < NBk; ++Bk)
    {
      const uint32_t S0 = uint32_t(Bk) << BS, S1 = S0 + (1u << BS) - 1u;
      while (Cum[S + 1] <= S0)
        ++S;
      Tb[Bk] = Cum[S + 1] > S1 ? uint32_t(S) | (uint32_t(F[S]) << 7) | (uint32_t(Cum[S]) << 20) : uint32_t(S);
    }
    memcpy(Tb + NBk, Cum, size_t(A + 2) * 2);
  }
  return true;
}

/* AVX2 lane tables: per 8-bit mask the lanes as int32 masks, and the permutation that gives the k-th set lane the
k-th word */
alignas(32) static int32_t RevLut[256][8]; // (encoder) the set lanes of a mask, descending
/* CompLut[m]: the indices of the set bits of m (8 bits) first, in order (a compress by vpermd) */
alignas(32) static int32_t CompLut[256][8];
static const bool CompLutInit = [] {
  for (int M = 0; M < 256; ++M)
  {
    int K = 0;
    for (int B = 0; B < 8; ++B)
      if (M & (1 << B))
        CompLut[M][K++] = B;
    for (; K < 8; ++K)
      CompLut[M][K] = 0;
  }
  return true;
}();

static const bool RevLutInit = [] {
  for (int M = 0; M < 256; ++M)
  {
    int N = 0;
    for (int J = 7; J >= 0; --J)
      if ((M >> J) & 1)
        RevLut[M][N++] = J;
    while (N < 8)
      RevLut[M][N++] = 0;
  }
  return true;
}();
alignas(32) static int32_t MaskLut[256][8];
alignas(32) static int32_t PermLut[256][8];
static const bool LaneLutsInit = [] {
  for (int M = 0; M < 256; ++M)
  {
    int K = 0;
    for (int J = 0; J < 8; ++J)
    {
      MaskLut[M][J] = ((M >> J) & 1) ? -1 : 0;
      PermLut[M][J] = ((M >> J) & 1) ? K++ : 0;
    }
  }
  return true;
}();

/* the effect of a decoded symbol, by (Ps, symbol), leaves and internal children: bits 0-7 the leaf byte (plane |
refinement flag 0x40 | bit 0x20; 0xFF insignificant) or the child's plane (int8, -1 insignificant), bits 8-10 the
previous-sibling state of the next child, bit 11 at Ps, bit 12 invalid */
struct effect_tabs
{
  uint16_t Leaf[32 * 128], Inner[32 * 128];
};

const effect_tabs&
Effects()
{
  static const effect_tabs* E = [] {
    effect_tabs* T = new effect_tabs;
    for (int Ps = 0; Ps < 32; ++Ps)
      for (int Sy = 0; Sy < 128; ++Sy)
      {
        for (int Lf = 0; Lf < 2; ++Lf)
        {
          const int Sv = Lf ? Sy >> 1 : Sy, Pc = Ps - Sv;
          const bool Bad = Sv > Ps + 1;
          uint32_t B = Lf ? (Pc < 0 ? 0xFFu : uint32_t(Pc) | (Pc >= 1 ? 0x40u | (uint32_t(Sy & 1) << 5) : 0u))
                          : uint32_t(uint8_t(int8_t(std::max(Pc, -1))));
          if (Bad)
            B = Lf ? 0xFFu : 0xFFu;
          const uint32_t V = B | (uint32_t(PrevState(Sv, Pc < 0 ? -1 : Pc)) << 8) | (uint32_t(Sv == 0) << 11) |
                             (uint32_t(Bad) << 12);
          (Lf ? T->Leaf : T->Inner)[Ps * 128 + Sy] = uint16_t(V);
        }
      }
    return T;
  }();
  return *E;
}

/* per leaf byte (plane | refinement flag 0x40 | bit 0x20; 0xFF insignificant): the tail bits it takes (the sign and
the bits below the refinement bit), its magnitude without them, the mask of those bits, all ones if significant */
struct leaf_tab
{
  uint32_t Mg[256], Mk[256], Nb[256], Sg[256];
};

const leaf_tab&
LeafTab()
{
  static const leaf_tab* T = [] {
    leaf_tab* L = new leaf_tab;
    for (uint32_t B = 0; B < 256; ++B)
    {
      const uint32_t Pl = B & 31u, Jr = (B >> 6) & 1u, JrB = (B >> 5) & 1u, Eb = Pl - Jr;
      const bool Sig = B != 0xFFu && Pl >= Jr;
      L->Mg[B] = Sig ? (1u << Pl) | ((Jr & JrB) << Eb) : 0u;
      L->Mk[B] = Sig ? (1u << Eb) - 1u : 0u;
      L->Nb[B] = Sig ? 1u + Eb : 0u;
      L->Sg[B] = Sig ? 0xFFFFFFFFu : 0u;
    }
    return L;
  }();
  return *T;
}

/* V with the sign bit set when Neg & 1, zero unless Keep (all ones), without branches */
inline float
SignKeep(float V, uint32_t Neg, uint32_t Keep)
{
  uint32_t B;
  memcpy(&B, &V, 4);
  B = (B ^ ((Neg & 1u) << 31)) & Keep;
  memcpy(&V, &B, 4);
  return V;
}

inline double
SignKeep(double V, uint32_t Neg, uint32_t Keep)
{
  uint64_t B;
  memcpy(&B, &V, 8);
  B = (B ^ (uint64_t(Neg & 1u) << 63)) & (uint64_t(int64_t(int32_t(Keep))));
  memcpy(&V, &B, 8);
  return V;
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
  std::vector<uint8_t> BStart;                // per v7 unit: it starts a brick (its level's first subband)
  std::vector<uint8_t> CStart;                // per v7 unit: it starts a column of bricks (ColOrder), else = BStart
  std::vector<int> EncOrd;                    // the encoder's visiting order of the v7 units (bricks x fastest)
  bool ColOrder = false;                      // separable Z, XY levels: the bricks of a level column by column
                                              // (the decoder lifts a column's Z in cache)
  std::vector<std::vector<uint32_t>> InvLeaf; // per tree: raster (x fastest over the tree dims) -> leaf
  std::vector<std::vector<uint16_t>> LeafR;   // per tree: leaf -> raster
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
  /* v7 order: levels finest first, bricks x fastest (a separable Z with XY levels: columns of bricks along z, x fastest,
  then the bricks of a column), the subbands of a brick together */
  static const bool ColEnv = !getenv("IDX2V7_COLS") || atoi(getenv("IDX2V7_COLS")) != 0;
  static const bool Col3Env = getenv("IDX2V7_COLS3D") && atoi(getenv("IDX2V7_COLS3D")) != 0; // (3D: off: -11% decode at 1 thread, writes lose locality)
  Ly->ColOrder = ColEnv && ((D.SepAxes == 4 && !(D.Axes & 4)) || (Col3Env && !D.SepAxes && D.Axes == 7));
  Ly->Ord.clear();
  Ly->BStart.clear();
  Ly->CStart.clear();
  for (int L = 0; L < D.NLevels; ++L)
  {
    std::vector<const chunk_desc*> Cs;
    for (const chunk_desc& Cd : Ly->Plan.Chunks)
      if (Cd.Level == L)
        Cs.push_back(&Cd);
    const level_desc& Lv = D.Levels[L];
    const int NB = Lv.NB[0] * Lv.NB[1] * Lv.NB[2];
    for (int J = 0; J < NB; ++J)
    {
      int Bk = J, Bz = 0;
      if (Ly->ColOrder)
      {
        const int NC = Lv.NB[0] * Lv.NB[1], Col = J / Lv.NB[2];
        Bz = J % Lv.NB[2];
        Bk = Col + NC * Bz;
      }
      for (size_t I = 0; I < Cs.size(); ++I)
      {
        Ly->Ord.push_back(Cs[I]->UnitBase + Bk);
        Ly->BStart.push_back(I == 0);
        Ly->CStart.push_back(I == 0 && (!Ly->ColOrder || Bz == 0));
      }
    }
    for (int A = 0; A < 3; ++A)
      Ly->St[L][A] = (D.Axes & (1 << A)) ? (1 << L) : 1;
  }
  if (int(Ly->Ord.size()) != D.NUnits)
    return false;
  /* the encoder visits bricks x fastest (neighbors share the level array's rows), whatever the stream order */
  Ly->EncOrd.resize(Ly->Ord.size());
  {
    int U = 0;
    for (int L = 0; L < D.NLevels; ++L)
    {
      int NSub = 0;
      for (const chunk_desc& Cd : Ly->Plan.Chunks)
        NSub += Cd.Level == L;
      const level_desc& Lv = D.Levels[L];
      const int NB = Lv.NB[0] * Lv.NB[1] * Lv.NB[2], NC = Lv.NB[0] * Lv.NB[1];
      for (int Bk = 0; Bk < NB; ++Bk) // (x fastest)
      {
        const int J = Ly->ColOrder ? (Bk % NC) * Lv.NB[2] + Bk / NC : Bk; // (its place in the stream order)
        for (int S = 0; S < NSub; ++S)
          Ly->EncOrd[size_t(U + Bk * NSub + S)] = U + J * NSub + S;
      }
      U += NB * NSub;
    }
  }
  Ly->TotPasses = D.NLevels - 1 + D.Levels[D.NLevels - 1].Passes;
  Ly->InvLeaf.resize(Ly->Plan.Trees.size());
  Ly->LeafR.resize(Ly->Plan.Trees.size());
  for (size_t T = 0; T < Ly->Plan.Trees.size(); ++T)
  {
    const tree_desc& Td = Ly->Plan.Trees[T];
    if (Td.NLeaves > 65536)
      return false;
    std::vector<uint32_t>& Inv = Ly->InvLeaf[T];
    Inv.assign(size_t(Td.NLeaves), 0);
    Ly->LeafR[T].assign(size_t(Td.NLeaves), 0);
    for (int I = 0; I < Td.NLeaves; ++I)
    {
      const uint32_t P = Ly->Plan.LeafPos[size_t(Td.LeafPosBase + I)];
      const int X = P & 0x3FF, Y = (P >> 10) & 0x3FF, Z = (P >> 20) & 0x3FF;
      const int64_t R = X + Td.D[0] * (Y + int64_t(Td.D[1]) * Z);
      Inv[size_t(R)] = uint32_t(I);
      Ly->LeafR[T][size_t(I)] = uint16_t(R);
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

/* ---------------- scratch memory ---------------- */

/* Large buffers (the encoder's working copy, the coarse level arrays) are kept across calls: a fresh allocation of
the volume's size faults its pages at every call (marie under memory pressure: ~4.5 GB/s at 1 thread). A buffer
goes back to the pool when its scratch dies; the pool keeps up to 8 (the smallest are freed). */
struct scratch_pool
{
  std::mutex M;
  std::vector<std::pair<void*, size_t>> Free;
  ~scratch_pool()
  {
    for (auto& F : Free)
      free(F.first);
  }
};

scratch_pool&
Pool()
{
  static scratch_pool* P = new scratch_pool; // (never destroyed: other statics may release into it at exit)
  return *P;
}

struct scratch
{
  void* P = nullptr;
  size_t Cap = 0;
  explicit scratch(size_t Bytes)
  {
    if (!Bytes)
      return;
    scratch_pool& Sp = Pool();
    {
      std::lock_guard<std::mutex> G(Sp.M);
      int Best = -1;
      for (int I = 0; I < int(Sp.Free.size()); ++I)
        if (Sp.Free[size_t(I)].second >= Bytes && (Best < 0 || Sp.Free[size_t(I)].second < Sp.Free[size_t(Best)].second))
          Best = I;
      if (Best >= 0)
      {
        P = Sp.Free[size_t(Best)].first;
        Cap = Sp.Free[size_t(Best)].second;
        Sp.Free.erase(Sp.Free.begin() + Best);
        return;
      }
    }
    Cap = (Bytes + 64 + 63) / 64 * 64; // (64 bytes of slack: vector loads read past the end)
#if defined(__linux__)
    /* large buffers on 2 MB pages (madvise before the first touch): the brick-ordered accesses of the coders touch a
    4 KB page per row of a brick (TLB misses), and fewer page faults (IDX2V7_HUGESCR=0: off) */
    static const bool Huge = !getenv("IDX2V7_HUGESCR") || atoi(getenv("IDX2V7_HUGESCR")) != 0;
    const size_t HP = size_t(2) << 20;
    if (Huge && Cap >= 2 * HP)
    {
      Cap = (Cap + HP - 1) / HP * HP;
      P = aligned_alloc(HP, Cap);
      if (P)
        madvise(P, Cap, MADV_HUGEPAGE);
      return;
    }
#endif
    P = aligned_alloc(64, Cap);
  }
  ~scratch()
  {
    if (!P)
      return;
    scratch_pool& Sp = Pool();
    std::lock_guard<std::mutex> G(Sp.M);
    Sp.Free.push_back({ P, Cap });
    if (Sp.Free.size() > 8)
    {
      size_t Mi = 0;
      for (size_t I = 1; I < Sp.Free.size(); ++I)
        if (Sp.Free[I].second < Sp.Free[Mi].second)
          Mi = I;
      free(Sp.Free[Mi].first);
      Sp.Free.erase(Sp.Free.begin() + int64_t(Mi));
    }
  }
  scratch(const scratch&) = delete;
  scratch& operator=(const scratch&) = delete;
  template <typename T> T* As() const { return (T*)P; }
};

/* the low pass of a level (its even positions along the transformed axes) to / from the next level's array (v6) */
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
      int X = 0;
#if defined(__AVX2__)
      if (S0 == 2 && std::is_same<Real, float>::value)
        for (; X + 8 <= Dn[0] && 2 * X + 16 <= D[0]; X += 8)
        {
          const __m256 Lo = _mm256_loadu_ps((const float*)Src + 2 * X), Hi = _mm256_loadu_ps((const float*)Src + 2 * X + 8);
          _mm256_storeu_ps((float*)Dst + X, _mm256_castpd_ps(_mm256_permute4x64_pd(
                                               _mm256_castps_pd(_mm256_shuffle_ps(Lo, Hi, _MM_SHUFFLE(2, 0, 2, 0))), 0xD8)));
        }
      else if (S0 == 1)
      {
        memcpy(Dst, Src, size_t(Dn[0]) * sizeof(Real));
        X = Dn[0];
      }
#endif
      for (; X < Dn[0]; ++X)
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

/* the first v7 unit of each level (units are level-major), and the level of a v7 unit */
inline std::vector<int>
LevelStarts(const layout& Ly)
{
  const int NL = Ly.Plan.Desc.NLevels, NU = Ly.Plan.Desc.NUnits;
  std::vector<int> S(size_t(NL) + 1, NU);
  for (int I = NU - 1; I >= 0; --I)
    S[size_t(Ly.U[size_t(Ly.Ord[size_t(I)])].Level)] = I;
  for (int L = NL - 1; L >= 0; --L)
    S[size_t(L)] = std::min(S[size_t(L)], S[size_t(L) + 1]);
  return S;
}

/* ---------------- the encoder's units ---------------- */

struct unit_out
{
  uint8_t E = 0;
  bool Err = false;
  uint16_t Tid = 0; // the thread whose arena holds the outputs
  uint32_t NSym = 0, NFx = 0, TailBits = 0;
  uint16_t NFr[MaxDepth7] = {};
  size_t KeyOff = 0, FxOff = 0, TailOff = 0; // in the arena: keys, frames (existing children), tail words
};

/* per thread, kept across calls (no page faults after the first): the units' symbols (compact keys, frame by frame,
depth by depth), their frames' existing children, their tails (64-bit words, a unit starts a word) */
struct enc_arena
{
  std::vector<uint16_t> Keys;
  std::vector<uint8_t> Fx;
  std::vector<uint64_t> Tail;
  size_t NK = 0, NF = 0, NT = 0;
};

struct unit_ws
{
  std::vector<uint32_t> Mg;   // raster: magnitudes
  std::vector<uint8_t> Neg;   // raster: signs
  std::vector<int8_t> Pl;     // raster: planes (-1: zero)
  std::vector<uint8_t> RfL;   // tree order: the leaves' refinement bits
  std::vector<int8_t> V;      // node planes (tree order)
  std::vector<float> WxF;     // the unit's x weights
  std::vector<uint64_t> TailB; // (16^3 path) the tails of a unit's second half
  uint64_t Cy[10] = {};       // (IDX2V7_PROF) cycles: gather + quantize, planes, frames, tails (generic path);
                              // the same for the 16^3 path; units of the generic / 16^3 path
};

#if defined(__AVX2__)
/* the low bytes of 8 int32 lanes */
inline uint64_t
Pack8(__m256i V)
{
  const __m256i P = _mm256_packs_epi16(_mm256_packs_epi32(V, V), _mm256_setzero_si256());
  const __m256i Q = _mm256_permutevar8x32_epi32(P, _mm256_setr_epi32(0, 4, 0, 0, 0, 0, 0, 0));
  return uint64_t(_mm_cvtsi128_si64(_mm256_castsi256_si128(Q)));
}
#endif

#if defined(__AVX2__)
/* The encoder's fast path: a full unit of 16 x 16 x 16 (the tree of 4 levels of 8 children, leaves in Morton order,
x fastest), float level array, subband stride 1 or 2 along x. Planes in raster order with SIMD maxima per level
(a node's children are 2 x 2 x 2 at doubled coordinates), frames with their coordinates, the 8 symbols of a frame
in 16-bit SSE lanes (keys: the contexts of a (child height, plane class) are consecutive, with equal alphabets).
Returns false (nothing written) if a value needs 32 bits: the generic path takes the unit. */
inline uint64_t
Pairs4(const int8_t* P, int G, int R0)
{ // the 8 bytes of the 2 x 2 x 2 block at raster R0 of a grid of side G (child c = cx + 2 cy + 4 cz at byte c)
  uint16_t A, B, C, D;
  memcpy(&A, P + R0, 2);
  memcpy(&B, P + R0 + G, 2);
  memcpy(&C, P + R0 + G * G, 2);
  memcpy(&D, P + R0 + G + G * G, 2);
  return uint64_t(A) | (uint64_t(B) << 16) | (uint64_t(C) << 32) | (uint64_t(D) << 48);
}

bool
EncodeUnit16(const layout& Ly, const unit_geo& G, const float* A, const int N[3], int Cut, double Rounding,
             unit_out* Out, uint32_t* Hist, unit_ws& Ws, enc_arena& Ar)
{
  const key_tab& Kt = Keys();
  const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
  const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
  const double* Wx = &Ly.Plan.Weights[size_t(Cd.WBase[0])];
  const double* Wy = &Ly.Plan.Weights[size_t(Cd.WBase[1])];
  const double* Wz = &Ly.Plan.Weights[size_t(Cd.WBase[2])];
  const int Sx = S.Strd[0], Px0 = G.O[0] + S.From[0];
  if (Ws.Mg.size() < 4096 + 8)
  {
    Ws.Mg.resize(4096 + 8);
    Ws.Neg.resize(4096 + 8);
    Ws.Pl.resize(4096 + 8);
  }
  if (Ws.RfL.size() < 4096 + 8)
    Ws.RfL.resize(4096 + 8);
  uint32_t* MgR = Ws.Mg.data();
  uint8_t* NegR = Ws.Neg.data();
  int8_t* PlR = Ws.Pl.data();
  uint8_t* RfR = Ws.RfL.data(); // (raster here: the refinement bits)
  alignas(32) float WxF[16];
  for (int X = 0; X < 16; ++X)
    WxF[X] = float(Wx[Px0 + X * Sx]);
  const __m256 ScaleV = _mm256_set1_ps(float(std::ldexp(1.0, -Cut))), RoundV = _mm256_set1_ps(float(Rounding)),
               Lim = _mm256_set1_ps(2147483520.0f), AbsM = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256i KM = _mm256_set1_epi32(~0xFF), K127 = _mm256_set1_epi32(127), Zero = _mm256_setzero_si256(),
                One = _mm256_set1_epi32(1), K24m = _mm256_set1_epi32((1 << 24) - 1);
  const __m256 Wx0 = _mm256_load_ps(WxF), Wx1 = _mm256_load_ps(WxF + 8);
  __m256i OrV = Zero;
  uint32_t BigM = 0;
  const uint64_t CyA = CyNow();
  /* (rows of the unit's next plane prefetched while this plane is quantized: the rows sit at large strides, the
  hardware prefetchers do not follow; IDX2V7_ENCPF=0: off) */
  static const int EncPf = getenv("IDX2V7_ENCPF") ? atoi(getenv("IDX2V7_ENCPF")) : 1;
  for (int Z = 0; Z < 16; ++Z)
  {
    const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
    if (EncPf && Z + EncPf < 16)
    {
      const int Pzn = Pz + EncPf * S.Strd[2];
      for (int Y = 0; Y < 16; ++Y)
      {
        const char* Rn = (const char*)(A + (int64_t(Pzn) * N[1] + G.O[1] + S.From[1] + Y * S.Strd[1]) * N[0] + Px0);
        _mm_prefetch(Rn, _MM_HINT_T0);
        _mm_prefetch(Rn + 63, _MM_HINT_T0);
        if (Sx != 1)
          _mm_prefetch(Rn + 127, _MM_HINT_T0);
      }
    }
    for (int Y = 0; Y < 16; ++Y)
    {
      const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
      const __m256 WyzV = _mm256_set1_ps(float(Wy[Py] * Wz[Pz]));
      const float* Row = A + (int64_t(Pz) * N[1] + Py) * N[0] + Px0;
      const int R0 = (Z * 16 + Y) * 16;
      for (int H = 0; H < 2; ++H)
      {
        __m256 V8;
        if (Sx == 1)
          V8 = _mm256_loadu_ps(Row + 8 * H);
        else
        {
          const __m256 Lo = _mm256_loadu_ps(Row + 16 * H), Hi = _mm256_loadu_ps(Row + 16 * H + 8);
          V8 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(Lo, Hi, 0x88)), 0xD8));
        }
        const __m256 V = _mm256_mul_ps(V8, _mm256_mul_ps(H ? Wx1 : Wx0, WyzV));
        const __m256 Aq = _mm256_add_ps(_mm256_mul_ps(_mm256_and_ps(V, AbsM), ScaleV), RoundV);
        BigM |= uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(Aq, Lim, _CMP_GE_OQ)));
        const __m256i Q = _mm256_cvttps_epi32(Aq);
        _mm256_storeu_si256((__m256i*)(MgR + R0 + 8 * H), Q);
        OrV = _mm256_or_si256(OrV, Q);
        const __m256i Ngv = _mm256_srli_epi32(_mm256_castps_si256(V), 31);
        const __m256i Q2 = _mm256_blendv_epi8(Q, _mm256_and_si256(Q, KM), _mm256_cmpgt_epi32(Q, K24m));
        const __m256i Ex = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(Q2)), 23), K127);
        const __m256i Pl = _mm256_blendv_epi8(Ex, _mm256_set1_epi32(-1), _mm256_cmpeq_epi32(Q, Zero));
        const __m256i Ge1 = _mm256_cmpgt_epi32(Pl, Zero);
        const __m256i Rb = _mm256_and_si256(_mm256_and_si256(_mm256_srlv_epi32(Q, _mm256_sub_epi32(Pl, One)), One), Ge1);
        { // (the three byte rows in one packing: planes, signs, refinement bits)
          const __m256i B8 = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(_mm256_packs_epi32(Pl, Ngv), _mm256_packs_epi32(Rb, Rb)), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
          const __m128i Lo = _mm256_castsi256_si128(B8);
          _mm_storel_epi64((__m128i*)(PlR + R0 + 8 * H), Lo);
          _mm_storeh_pd((double*)(NegR + R0 + 8 * H), _mm_castsi128_pd(Lo));
          _mm_storel_epi64((__m128i*)(RfR + R0 + 8 * H), _mm256_extracti128_si256(B8, 1));
        }
      }
    }
  }
  if (BigM)
    return false;
  const uint64_t CyB = CyNow();
  Ws.Cy[4] += CyB - CyA;
  uint32_t OrAll = 0;
  {
    alignas(32) uint32_t O8[8];
    _mm256_store_si256((__m256i*)O8, OrV);
    for (int K = 0; K < 8; ++K)
      OrAll |= O8[K];
  }
  Out->E = 0;
  Out->Err = false;
  Out->NSym = Out->NFx = Out->TailBits = 0;
  memset(Out->NFr, 0, sizeof(Out->NFr));
  if (!OrAll)
    return true;
  const int E = 32 - Clz32(OrAll);
  Out->E = uint8_t(E);
  /* the planes of the levels: P3 (8^3) from the leaves, P2 (4^3), P1 (2^3) */
  alignas(16) int8_t P3[512 + 16], P2[64 + 16], P1[8 + 8];
  {
    const __m128i Odd = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    for (int Z = 0; Z < 8; ++Z)
      for (int Y = 0; Y < 8; ++Y)
      {
        const int8_t* B = PlR + (2 * Z * 16 + 2 * Y) * 16;
        const __m128i M = _mm_max_epi8(_mm_max_epi8(_mm_loadu_si128((const __m128i*)B), _mm_loadu_si128((const __m128i*)(B + 16))),
                                       _mm_max_epi8(_mm_loadu_si128((const __m128i*)(B + 256)), _mm_loadu_si128((const __m128i*)(B + 272))));
        const __m128i M2 = _mm_max_epi8(M, _mm_srli_epi16(M, 8));
        _mm_storel_epi64((__m128i*)(P3 + (Z * 8 + Y) * 8), _mm_shuffle_epi8(M2, Odd));
      }
    for (int Z = 0; Z < 4; ++Z)
      for (int Y = 0; Y < 4; ++Y)
        for (int X = 0; X < 4; ++X)
        {
          const int8_t* B = P3 + (2 * Z * 8 + 2 * Y) * 8 + 2 * X;
          P2[(Z * 4 + Y) * 4 + X] = std::max(std::max(std::max(B[0], B[1]), std::max(B[8], B[9])),
                                             std::max(std::max(B[64], B[65]), std::max(B[72], B[73])));
        }
    for (int C = 0; C < 8; ++C)
    {
      const int8_t* B = P2 + ((C >> 2) * 2 * 4 + ((C >> 1) & 1) * 2) * 4 + (C & 1) * 2;
      P1[C] = std::max(std::max(std::max(B[0], B[1]), std::max(B[4], B[5])),
                       std::max(std::max(B[16], B[17]), std::max(B[20], B[21])));
    }
  }
  const uint64_t CyC = CyNow();
  Ws.Cy[5] += CyC - CyB;
  /* the frames, depth by depth: coordinates (4 bits each) and plane; children 2 x 2 x 2 at doubled coordinates */
  if (Ar.Keys.size() < Ar.NK + 4681)
    Ar.Keys.resize(std::max(Ar.Keys.size() * 2, Ar.NK + 4681));
  if (Ar.Fx.size() < Ar.NF + 4681)
    Ar.Fx.resize(std::max(Ar.Fx.size() * 2, Ar.NF + 4681));
  uint16_t* Kp = Ar.Keys.data() + Ar.NK;
  uint8_t* Fp = Ar.Fx.data() + Ar.NF;
  Out->KeyOff = Ar.NK;
  Out->FxOff = Ar.NF;
  const uint16_t* const Kp0 = Kp;
  const uint8_t* const Fp0 = Fp;
  uint16_t FaP[512], FbP[512];
  int8_t FaS[512], FbS[512];
  int NFa = 1, NFb = 0;
  FaP[0] = 0;
  FaS[0] = int8_t(E - 1);
  const int8_t* Pd[5] = { nullptr, P1, P2, P3, PlR };
  const __m128i Lane = _mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7), IsLast = _mm_setr_epi16(0, 0, 0, 0, 0, 0, 0, 1);
  const __m128i One16 = _mm_set1_epi16(1), Two16 = _mm_set1_epi16(2), Three16 = _mm_set1_epi16(3),
                Five16 = _mm_set1_epi16(5), Zero16 = _mm_setzero_si128();
  (void)Lane;
  for (int D = 0; D < 4; ++D)
  {
    const int Gc = 2 << D; // (the children's grid side)
    const int8_t* Pc = Pd[D + 1];
    const bool Leaf = D == 3;
    const int Hc = 3 - D;
    NFb = 0;
    for (int F = 0; F < NFa; ++F)
    {
      const int X = FaP[F] & 15, Y = (FaP[F] >> 4) & 15, Z = FaP[F] >> 8, Ps = FaS[F];
      const int R0 = 2 * X + Gc * (2 * Y + Gc * 2 * Z);
      const uint64_t Pw = Pairs4(Pc, Gc, R0);
      const uint32_t Hp = Kt.HP[Hc][Ps];
      const int Al = int(Hp >> 16);
      const __m128i PcV = _mm_cvtepi8_epi16(_mm_cvtsi64_si128(int64_t(Pw)));
      const __m128i Sv = _mm_sub_epi16(_mm_set1_epi16(int16_t(Ps)), PcV);
      __m128i Sy = Sv;
      if (Leaf)
      {
        const uint64_t Rw = Pairs4((const int8_t*)RfR, 16, R0);
        Sy = _mm_add_epi16(_mm_add_epi16(Sv, Sv), _mm_cvtepu8_epi16(_mm_cvtsi64_si128(int64_t(Rw))));
      }
      const __m128i Insig = _mm_cmpgt_epi16(Zero16, PcV);
      const __m128i PvS = _mm_blendv_epi8(_mm_add_epi16(_mm_min_epi16(Sv, Three16), One16), Five16, Insig);
      const __m128i Pv = _mm_slli_si128(PvS, 2); // (the previous sibling's; none for child 0)
      __m128i Cn = _mm_and_si128(_mm_cmpeq_epi16(Sv, Zero16), One16);
      Cn = _mm_add_epi16(Cn, _mm_slli_si128(Cn, 2));
      Cn = _mm_add_epi16(Cn, _mm_slli_si128(Cn, 4));
      Cn = _mm_add_epi16(Cn, _mm_slli_si128(Cn, 8));
      Cn = _mm_min_epi16(_mm_slli_si128(Cn, 2), Two16); // (exclusive: at Ps before the child, capped)
      const __m128i Cs = _mm_blendv_epi8(_mm_add_epi16(Cn, One16), IsLast, _mm_cmpeq_epi16(Cn, Zero16));
      const __m128i Key = _mm_add_epi16(
        _mm_add_epi16(_mm_set1_epi16(int16_t(Hp & 0xFFFFu)),
                      _mm_mullo_epi16(_mm_add_epi16(_mm_slli_epi16(Pv, 2), Cs), _mm_set1_epi16(int16_t(Al)))),
        Sy);
      _mm_storeu_si128((__m128i*)Kp, Key);
      for (int C = 0; C < 8; ++C)
        ++Hist[size_t(Kp[C]) + (size_t(C & 1) << 15)];
      Kp += 8;
      *Fp++ = 0xFF;
      if (!Leaf)
      {
        uint32_t Sm = uint32_t(_mm_movemask_epi8(_mm_packs_epi16(_mm_cmpgt_epi16(PcV, _mm_set1_epi16(-1)), Zero16))) & 0xFFu;
        for (; Sm; Sm &= Sm - 1)
        {
          const int C = __builtin_ctz(Sm);
          FbP[NFb] = uint16_t((2 * X + (C & 1)) | ((2 * Y + ((C >> 1) & 1)) << 4) | ((2 * Z + (C >> 2)) << 8));
          FbS[NFb] = int8_t(uint8_t(Pw >> (8 * C)));
          ++NFb;
        }
      }
    }
    Out->NFr[D] = uint16_t(NFa);
    if (!Leaf)
    {
      memcpy(FaP, FbP, size_t(NFb) * 2);
      memcpy(FaS, FbS, size_t(NFb));
      NFa = NFb;
    }
  }
  (void)Five16;
  Out->NSym = uint32_t(Kp - Kp0);
  Out->NFx = uint32_t(Fp - Fp0);
  Ar.NK += Out->NSym;
  Ar.NF += Out->NFx;
  const uint64_t CyD = CyNow();
  Ws.Cy[6] += CyD - CyC;
  /* the tails, raster order: per row of 16 its widths and fields in AVX2 (0 bits for an insignificant position),
  then a branch-free bit writer (byte granular: at most 7 + 32 bits pending) */
  const size_t NTw = size_t(4096) * 33 / 64 + 4;
  if (Ar.Tail.size() < Ar.NT + NTw)
    Ar.Tail.resize(std::max(Ar.Tail.size() * 2, Ar.NT + NTw));
  uint64_t* Tw = Ar.Tail.data() + Ar.NT;
  Out->TailOff = Ar.NT;
  if (Ws.TailB.size() < NTw)
    Ws.TailB.resize(NTw);
  uint8_t* BpA = (uint8_t*)Tw;
  uint8_t* BpB = (uint8_t*)Ws.TailB.data();
  uint64_t AccA = 0, AccB = 0;
  uint32_t NbA = 0, NbB = 0;
  alignas(32) uint32_t Wd[32], Fv[32];
  auto Fields = [&](int R, uint32_t* Wo, uint32_t* Fo) { // (row R: widths, fields; 0 bits where insignificant)
    const int8_t* Pr = PlR + R * 16;
    for (int H = 0; H < 2; ++H)
    {
      const __m256i Pl = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(Pr + 8 * H)));
      const __m256i Sig = _mm256_cmpgt_epi32(Pl, _mm256_set1_epi32(-1));
      const __m256i Lb = _mm256_max_epi32(_mm256_sub_epi32(Pl, One), Zero);
      const __m256i Mg = _mm256_loadu_si256((const __m256i*)(MgR + R * 16 + 8 * H));
      const __m256i Ng = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(NegR + R * 16 + 8 * H)));
      const __m256i Lo = _mm256_and_si256(Mg, _mm256_sub_epi32(_mm256_sllv_epi32(One, Lb), One));
      _mm256_store_si256((__m256i*)(Wo + 8 * H), _mm256_and_si256(_mm256_add_epi32(Lb, One), Sig));
      _mm256_store_si256((__m256i*)(Fo + 8 * H), _mm256_and_si256(_mm256_or_si256(Ng, _mm256_slli_epi32(Lo, 1)), Sig));
    }
  };
  auto RowSig = [&](int R) {
    return _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_loadu_si128((const __m128i*)(PlR + R * 16)), _mm_set1_epi8(-1)));
  };
  static const bool PairTails = !getenv("IDX2V7_PAIRTAILS") || atoi(getenv("IDX2V7_PAIRTAILS")) != 0;
  for (int R = 0; R < 128; ++R)
  { /* two independent writers (two dependency chains): row R into the unit's words, row R + 128 into a buffer */
    const bool SA = RowSig(R) != 0, SB = RowSig(R + 128) != 0;
    if (!SA && !SB)
      continue;
    if (SA)
      Fields(R, Wd, Fv);
    else
    {
      memset(Wd, 0, 64);
      memset(Fv, 0, 64);
    }
    if (SB)
      Fields(R + 128, Wd + 16, Fv + 16);
    else
    {
      memset(Wd + 16, 0, 64);
      memset(Fv + 16, 0, 64);
    }
    if (PairTails)
    { /* adjacent fields paired in 64-bit lanes (field 2k at the low bits, 2k + 1 above it): 8 writer steps per row;
      a row with a pair wider than 56 bits (the writer keeps up to 7 bits pending; a shift by 64 is undefined) takes the
      per-field steps */
      alignas(32) uint64_t Cv[16], Cw[16];
      const __m256i Lo32 = _mm256_set1_epi64x(0xFFFFFFFFll), K56 = _mm256_set1_epi64x(56);
      __m256i Wide = _mm256_setzero_si256();
      for (int H = 0; H < 4; ++H)
      {
        const __m256i Fq = _mm256_load_si256((const __m256i*)(Fv + 8 * H)), Wq = _mm256_load_si256((const __m256i*)(Wd + 8 * H));
        const __m256i We = _mm256_and_si256(Wq, Lo32);
        const __m256i Ws = _mm256_add_epi64(We, _mm256_srli_epi64(Wq, 32));
        _mm256_store_si256((__m256i*)(Cv + 4 * H),
                           _mm256_or_si256(_mm256_and_si256(Fq, Lo32), _mm256_sllv_epi64(_mm256_srli_epi64(Fq, 32), We)));
        _mm256_store_si256((__m256i*)(Cw + 4 * H), Ws);
        Wide = _mm256_or_si256(Wide, _mm256_cmpgt_epi64(Ws, K56));
      }
      if (_mm256_testz_si256(Wide, Wide))
      {
        for (int X = 0; X < 8; ++X)
        {
          AccA |= Cv[X] << NbA;
          AccB |= Cv[8 + X] << NbB;
          NbA += uint32_t(Cw[X]);
          NbB += uint32_t(Cw[8 + X]);
          memcpy(BpA, &AccA, 8);
          memcpy(BpB, &AccB, 8);
          BpA += NbA >> 3;
          BpB += NbB >> 3;
          AccA >>= NbA & ~7u;
          AccB >>= NbB & ~7u;
          NbA &= 7u;
          NbB &= 7u;
        }
        continue;
      }
    }
    for (int X = 0; X < 16; ++X)
    {
      AccA |= uint64_t(Fv[X]) << NbA;
      AccB |= uint64_t(Fv[16 + X]) << NbB;
      NbA += Wd[X];
      NbB += Wd[16 + X];
      memcpy(BpA, &AccA, 8);
      memcpy(BpB, &AccB, 8);
      BpA += NbA >> 3;
      BpB += NbB >> 3;
      AccA >>= NbA & ~7u;
      AccB >>= NbB & ~7u;
      NbA &= 7u;
      NbB &= 7u;
    }
  }
  memcpy(BpA, &AccA, 8);
  memcpy(BpB, &AccB, 8);
  const uint64_t LenA = uint64_t(BpA - (uint8_t*)Tw) * 8 + NbA, LenB = uint64_t(BpB - (uint8_t*)Ws.TailB.data()) * 8 + NbB;
  { /* the second half appended at bit LenA (the words past the first half's bits hold zeros) */
    const uint64_t* Bw = Ws.TailB.data();
    const size_t W0 = size_t(LenA >> 6), NBw = size_t((LenB + 63) >> 6);
    const uint32_t Sh = uint32_t(LenA & 63);
    if (Sh == 0)
      memcpy(Tw + W0, Bw, NBw * 8);
    else
    {
      Tw[W0] &= (uint64_t(1) << Sh) - 1u;
      for (size_t I = 0; I < NBw; ++I)
      {
        Tw[W0 + I] |= Bw[I] << Sh;
        Tw[W0 + I + 1] = Bw[I] >> (64 - Sh);
      }
    }
  }
  const uint64_t TBits = LenA + LenB;
  Out->TailBits = uint32_t(TBits);
  Ar.NT += size_t((TBits + 63) / 64);
  Ws.Cy[7] += CyNow() - CyD;
  return true;
}
#endif

template <typename Real> void
EncodeUnit(const layout& Ly, int U, const Real* A, const int N[3], int Cut, double Rounding, unit_out* Out,
           uint32_t* Hist, unit_ws& Ws, enc_arena& Ar, uint16_t Tid)
{
  const key_tab& Kt = Keys();
  const unit_geo& G = Ly.U[size_t(U)];
  const tree_desc& T = Ly.Plan.Trees[size_t(G.Tree)];
  const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
  const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
  const int NL = T.NLeaves, H = T.Height, D0 = T.D[0], D1 = T.D[1];
  Out->Tid = Tid;
#if defined(__AVX2__)
  if (std::is_same<Real, float>::value && G.Full && T.D[0] == 16 && T.D[1] == 16 && T.D[2] == 16 &&
      (S.Strd[0] == 1 || S.Strd[0] == 2))
  {
    const bool Done = EncodeUnit16(Ly, G, (const float*)A, N, Cut, Rounding, Out, Hist, Ws, Ar);
    if (Done)
    {
      ++Ws.Cy[9];
      return;
    }
  }
#endif
  Out->E = 0;
  Out->Err = false;
  Out->NSym = Out->NFx = Out->TailBits = 0;
  memset(Out->NFr, 0, sizeof(Out->NFr));
  if (Ws.Mg.size() < size_t(NL) + 8)
  {
    Ws.Mg.resize(size_t(NL) + 8);
    Ws.Neg.resize(size_t(NL) + 8);
    Ws.Pl.resize(size_t(NL) + 8);
  }
  if (Ws.WxF.size() < size_t(D0) + 8)
    Ws.WxF.resize(size_t(D0) + 8);
  Ws.V.resize(size_t(T.NNodes));
  if (Ws.RfL.size() < size_t(NL))
    Ws.RfL.resize(size_t(NL));
  uint32_t* MgR = Ws.Mg.data();
  uint8_t* NegR = Ws.Neg.data();
  int8_t* PlR = Ws.Pl.data();
  int8_t* Vu = Ws.V.data();
  const double* Wx = &Ly.Plan.Weights[size_t(Cd.WBase[0])];
  const double* Wy = &Ly.Plan.Weights[size_t(Cd.WBase[1])];
  const double* Wz = &Ly.Plan.Weights[size_t(Cd.WBase[2])];
  const uint16_t* LeafR = Ly.LeafR[size_t(G.Tree)].data();
  const double Scale = std::ldexp(1.0, -Cut);
  const int Nx = G.SbV[0], Sx = S.Strd[0], Px0 = G.O[0] + S.From[0];
  if (size_t(G.SbV[0]) * size_t(G.SbV[1]) * size_t(G.SbV[2]) != size_t(NL))
  {
    memset(MgR, 0, size_t(NL) * 4);
    memset(NegR, 0, size_t(NL));
    memset(PlR, -1, size_t(NL));
  }
  for (int X = 0; X < Nx; ++X)
    Ws.WxF[size_t(X)] = float(Wx[Px0 + X * Sx]);
  uint64_t Cy0 = CyNow();
  /* gather (the level array), weight, quantize, in raster order over the tree dims: magnitude, sign, plane */
  uint32_t OrAll = 0;
  bool Big = false;
#if defined(__AVX2__)
  const bool Vec = std::is_same<Real, float>::value && (Nx & 7) == 0 && (Sx == 1 || Sx == 2);
  __m256i OrV = _mm256_setzero_si256();
#endif
  for (int Z = 0; Z < G.SbV[2]; ++Z)
  {
    const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
    for (int Y = 0; Y < G.SbV[1]; ++Y)
    {
      const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
      const double Wyz = Wy[Py] * Wz[Pz];
      const Real* Row = A + (int64_t(Pz) * N[1] + Py) * N[0] + Px0;
      const int64_t R0 = (int64_t(Z) * D1 + Y) * D0;
#if defined(__AVX2__)
      if (Vec)
      {
        const __m256 WyzV = _mm256_set1_ps(float(Wyz)), ScaleV = _mm256_set1_ps(float(Scale)),
                     RoundV = _mm256_set1_ps(float(Rounding)), Lim = _mm256_set1_ps(2147483520.0f),
                     AbsM = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256i K24 = _mm256_set1_epi32(1 << 24), KM = _mm256_set1_epi32(~0xFF), K127 = _mm256_set1_epi32(127),
                      Zero = _mm256_setzero_si256();
        uint32_t BigM = 0;
        for (int X0 = 0; X0 < Nx; X0 += 8)
        {
          __m256 V8;
          const float* Rf = (const float*)Row;
          if (Sx == 1)
            V8 = _mm256_loadu_ps(Rf + X0);
          else
          {
            const __m256 Lo = _mm256_loadu_ps(Rf + 2 * X0), Hi = _mm256_loadu_ps(Rf + 2 * X0 + 8);
            V8 = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(Lo, Hi, 0x88)), 0xD8));
          }
          const __m256 V = _mm256_mul_ps(V8, _mm256_mul_ps(_mm256_loadu_ps(Ws.WxF.data() + X0), WyzV));
          const __m256 Aq = _mm256_add_ps(_mm256_mul_ps(_mm256_and_ps(V, AbsM), ScaleV), RoundV);
          BigM |= uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(Aq, Lim, _CMP_GE_OQ)));
          const __m256i Q = _mm256_cvttps_epi32(Aq);
          _mm256_storeu_si256((__m256i*)(MgR + R0 + X0), Q);
          OrV = _mm256_or_si256(OrV, Q);
          const uint64_t Ng = Pack8(_mm256_srli_epi32(_mm256_castps_si256(V), 31));
          memcpy(NegR + R0 + X0, &Ng, 8);
          const __m256i Q2 = _mm256_blendv_epi8(Q, _mm256_and_si256(Q, KM), _mm256_cmpgt_epi32(Q, _mm256_sub_epi32(K24, _mm256_set1_epi32(1))));
          const __m256i Ex = _mm256_sub_epi32(_mm256_srli_epi32(_mm256_castps_si256(_mm256_cvtepi32_ps(Q2)), 23), K127);
          const __m256i Pl = _mm256_blendv_epi8(Ex, _mm256_set1_epi32(-1), _mm256_cmpeq_epi32(Q, Zero));
          const uint64_t Pp = Pack8(Pl);
          memcpy(PlR + R0 + X0, &Pp, 8);
        }
        if (!BigM)
          continue;
        /* (a value needs 32 bits: the row again, in double) */
      }
#endif
      for (int X = 0; X < Nx; ++X)
      {
        const double Vv = (Wx[Px0 + X * Sx] * Wyz) * double(Row[int64_t(X) * Sx]);
        double Q = std::fabs(Vv) * Scale + Rounding;
        if (!(Q < 4294967296.0))
        {
          Big = Big || Q == Q;
          Q = 0;
        }
        const uint32_t M = uint32_t(Q);
        MgR[R0 + X] = M;
        NegR[R0 + X] = Vv < 0;
        PlR[R0 + X] = int8_t((31 - Clz32(M | 1u)) - (M == 0));
        OrAll |= M;
      }
    }
  }
#if defined(__AVX2__)
  {
    alignas(32) uint32_t O8[8];
    _mm256_store_si256((__m256i*)O8, OrV);
    for (int K = 0; K < 8; ++K)
      OrAll |= O8[K];
  }
#endif
  {
    const uint64_t Cy1 = CyNow();
    Ws.Cy[0] += Cy1 - Cy0;
    Cy0 = Cy1;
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
  /* the tails go to the arena: at most NL x 33 bits */
  const size_t NTw = size_t(NL) * 33 / 64 + 2;
  if (Ar.Tail.size() < Ar.NT + NTw)
    Ar.Tail.resize(std::max(Ar.Tail.size() * 2, Ar.NT + NTw));
  uint64_t* Tw = Ar.Tail.data() + Ar.NT;
  Out->TailOff = Ar.NT;
  if (H == 0)
  { // a single coefficient: the sign and its bits below the top bit
    const int Pl = E - 1;
    Tw[0] = uint64_t(NegR[0]) | (uint64_t(MgR[0] & ((1u << Pl) - 1u)) << 1);
    Out->TailBits = uint32_t(1 + Pl);
    Ar.NT += 1;
    return;
  }
  /* the planes in tree order (leaves, then the internal nodes: the max of their children) */
  int8_t* Lp = Vu + T.NodeBase[H];
  uint8_t* RfL = Ws.RfL.data();
  for (int I = 0; I < NL; ++I)
  {
    const uint32_t R = LeafR[I];
    const int8_t P = PlR[R];
    Lp[I] = P;
    RfL[I] = uint8_t((MgR[R] >> ((P - 1) & 31)) & 1u); // (used only for P >= 1)
  }
  for (int D = H - 1; D >= 0; --D)
  {
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int8_t* Ch = Vu + T.NodeBase[D + 1];
    int8_t* Pn = Vu + T.NodeBase[D];
    if (Nc == 8)
      for (int J = 0; J < Nd; ++J, Ch += 8)
        Pn[J] = std::max(std::max(std::max(Ch[0], Ch[1]), std::max(Ch[2], Ch[3])),
                         std::max(std::max(Ch[4], Ch[5]), std::max(Ch[6], Ch[7])));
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
    const uint64_t Cy1 = CyNow();
    Ws.Cy[1] += Cy1 - Cy0;
    Cy0 = Cy1;
  }
  /* the frames: keys and existing children to the arena */
  if (Ar.Keys.size() < Ar.NK + size_t(T.NNodes))
    Ar.Keys.resize(std::max(Ar.Keys.size() * 2, Ar.NK + size_t(T.NNodes)));
  if (Ar.Fx.size() < Ar.NF + size_t(T.NNodes))
    Ar.Fx.resize(std::max(Ar.Fx.size() * 2, Ar.NF + size_t(T.NNodes)));
  uint16_t* Kp = Ar.Keys.data() + Ar.NK;
  uint8_t* Fp = Ar.Fx.data() + Ar.NF;
  Out->KeyOff = Ar.NK;
  Out->FxOff = Ar.NF;
  const uint16_t* const Kp0 = Kp;
  const uint8_t* const Fp0 = Fp;
  const int* KBase = Kt.Base.data();
  for (int D = 0; D < H; ++D)
  {
    const int Nd = T.NodeBase[D + 1] - T.NodeBase[D], Nc = T.NChildren[D];
    const int Hc = std::min(H - D - 1, 3);
    const bool Leaf = D + 1 == H;
    const uint32_t FullEx = (1u << Nc) - 1u;
    const int8_t* Pn = Vu + T.NodeBase[D];
    uint16_t NFrD = 0;
    for (int J = 0; J < Nd; ++J)
    {
      const int Ps = Pn[J];
      if (Ps < 0)
        continue;
      const uint32_t Ex = G.Full ? FullEx : ExistMask(Ly, G, T, D, J);
      *Fp++ = uint8_t(Ex);
      ++NFrD;
      const int8_t* Pk = Vu + T.NodeBase[D + 1] + J * Nc;
      const int Last = 31 - Clz32(Ex);
      const int* Kb = KBase + CtxOf(Hc, PsClass(Ps), 0);
      int Pv = 0, Cn = 0;
      for (int C = 0; C < Nc; ++C)
      {
        if (!((Ex >> C) & 1u))
          continue;
        const int Pc = Pk[C], Sv = Ps - Pc;
        int Sy = Sv;
        if (Leaf)
          Sy = 2 * Sv + (Pc >= 1 ? int(RfL[J * Nc + C]) : 0);
        const uint16_t K = uint16_t(Kb[Pv * 4 + CountState(Cn, C == Last)] + Sy);
        *Kp++ = K;
        ++Hist[size_t(K) + (size_t(C & 1) << 15)]; // (two copies: alternate children)
        Pv = PrevState(Sv, Pc);
        Cn += Sv == 0;
      }
    }
    Out->NFr[D] = NFrD;
  }
  Out->NSym = uint32_t(Kp - Kp0);
  Out->NFx = uint32_t(Fp - Fp0);
  Ar.NK += Out->NSym;
  Ar.NF += Out->NFx;
  {
    const uint64_t Cy1 = CyNow();
    Ws.Cy[2] += Cy1 - Cy0;
    Cy0 = Cy1;
  }
  /* the tails, in raster order over the valid extent: per significant leaf the sign and the bits below the
  refinement bit (64-bit accumulator) */
  uint64_t Acc = 0;
  int Nb = 0;
  uint64_t* Wp = Tw;
  for (int Z = 0; Z < G.SbV[2]; ++Z)
    for (int Y = 0; Y < G.SbV[1]; ++Y)
    {
      const int64_t R0 = (int64_t(Z) * D1 + Y) * D0;
      for (int X = 0; X < Nx; ++X)
      {
        const int Pl = PlR[R0 + X];
        const int Sg = Pl >= 0, Lb = Pl >= 1 ? Pl - 1 : 0, W = Sg * (1 + Lb);
        const uint64_t V = (uint64_t(NegR[R0 + X]) | (uint64_t(MgR[R0 + X] & ((1u << Lb) - 1u)) << 1)) & (0ull - uint64_t(Sg));
        Acc |= V << Nb;
        Nb += W;
        const int Fl = Nb >= 64;
        *Wp = Acc;
        Wp += Fl;
        Nb -= 64 * Fl;
        const uint64_t Carry = V >> ((W - Nb) & 63);
        Acc = Fl ? Carry : Acc; // (a flush: the bits of V that did not fit; none if Nb == 0)
      }
    }
  if (Nb)
    *Wp++ = Acc;
  Out->TailBits = uint32_t((Wp - Tw) * 64 - (Nb ? 64 - Nb : 0));
  Ar.NT += size_t(Wp - Tw);
  Ws.Cy[3] += CyNow() - Cy0;
  ++Ws.Cy[8];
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
  return Hd.Magic == stream_header().Magic && Hd.Version == 7 && (Hd.Flags == 1 || Hd.Flags == 3) && Hd.TotalBytes <= Bytes;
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

/* the v7 lifting kernels (idx2V7Lift: one pass over memory per call) for single-pass levels lifting X and Y;
IDX2V7_LIFT=0: idx2BrickCoder's Forward/InverseBrickLift */
inline bool
NewLift()
{
  static const bool On = !getenv("IDX2V7_LIFT") || atoi(getenv("IDX2V7_LIFT")) != 0;
  return On;
}

inline bool
NewLiftLevel(const plan_desc& D, int L)
{
  return NewLift() && D.Levels[L].Passes == 1 && (D.Axes & 3) == 3;
}

/* the separable multi-level lifting along Z of a whole array (in parallel over chunks of lanes) */
template <typename Real> void
SepLiftZ(bool Forward, Real* A, const int* N3, int NPasses, int NT, const void* Src, bool SrcF64, double Center, double AddC)
{
  const int64_t PS = int64_t(N3[0]) * N3[1];
  static const bool V2 = !getenv("IDX2V7_SEPV2") || atoi(getenv("IDX2V7_SEPV2")) != 0;
  const int64_t Ch = V2 ? 4 * int64_t(SepChunk(N3[2], int(sizeof(Real)))) : 2048; // (a task: whole chunks)
  const int64_t NCh = (PS + Ch - 1) / Ch;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
  for (int64_t C = 0; C < NCh; ++C)
    Lift97ZSep<Real>(Forward, A, N3[2], PS, NPasses, C * Ch, std::min(PS, (C + 1) * Ch), Src, SrcF64, Center, AddC);
}

/* XY planes, then Z (when lifted): forward (from Src minus Center when not null) or inverse (+ AddC at the end) */
template <typename Real> void
LiftLevel(bool Forward, Real* A, const int* LD, int Axes, int NT, const void* Src, bool SrcF64, double Center, double AddC,
          const low_pass<Real>* LL = nullptr)
{
  const int64_t PS = int64_t(LD[0]) * LD[1];
  const bool HasZ = (Axes & 4) && LD[2] > 1;
  /* lanes per Z task (IDX2V7_ZTASK; 4096: smaller tasks were slower, e.g. 256^3 at 16 threads 2.3 ms with 512 vs 1.3) */
  static const int ZTask = getenv("IDX2V7_ZTASK") ? atoi(getenv("IDX2V7_ZTASK")) : 0;
  const int64_t Ch = ZTask > 0 ? ZTask : 4096;
  const int64_t NCh = (PS + Ch - 1) / Ch;
  static const bool ZFirst = getenv("IDX2V7_INVZFIRST") && atoi(getenv("IDX2V7_INVZFIRST")) != 0;
  if (!Forward && HasZ && ZFirst)
  { // (inverse in the order of idx2BrickCoder: Z, then XY with the center; the low pass inserted first)
    if (LL && LL->P)
    {
      const int Dn[3] = { LL->NX, LL->NY, (LD[2] + 1) / 2 };
      InsertLow<Real>(A, LD, LL->P, Dn, Axes, NT);
    }
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int64_t C = 0; C < NCh; ++C)
      Lift97Z<Real>(false, A, LD[2], PS, C * Ch, std::min(PS, (C + 1) * Ch), 0);
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int Z = 0; Z < LD[2]; ++Z)
      Lift97XY<Real>(false, A, LD[0], LD[1], LD[0], PS, Z, Z + 1, nullptr, false, 0, AddC);
    return;
  }
  if (!Forward && HasZ)
  { // (inverse: XY first, then Z with the center)
    const uint64_t T0 = CyNow();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int Z = 0; Z < LD[2]; ++Z)
      Lift97XY<Real>(false, A, LD[0], LD[1], LD[0], PS, Z, Z + 1, nullptr, false, 0, 0, LL);
    const uint64_t T1 = CyNow();
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int64_t C = 0; C < NCh; ++C)
      Lift97Z<Real>(false, A, LD[2], PS, C * Ch, std::min(PS, (C + 1) * Ch), AddC);
    static const bool Prof = getenv("IDX2V7_PROF") != nullptr;
    if (Prof)
      fprintf(stderr, "v7 lift inv %dx%dx%d Mcycles: xy %.1f z %.1f\n", LD[0], LD[1], LD[2], (T1 - T0) / 1e6,
              (CyNow() - T1) / 1e6);
    return;
  }
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
  for (int Z = 0; Z < LD[2]; ++Z)
    Lift97XY<Real>(Forward, A, LD[0], LD[1], LD[0], PS, Z, Z + 1, Src, SrcF64, Center, Forward ? 0 : AddC,
                   Forward ? nullptr : LL);
  if (HasZ)
  {
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int64_t C = 0; C < NCh; ++C)
      Lift97Z<Real>(true, A, LD[2], PS, C * Ch, std::min(PS, (C + 1) * Ch), 0);
  }
}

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
  /* the working array: the data minus the center; level 0 lifted in place, the coarser levels in two scratch arrays
  (as v6: the same coefficients) */
  const int NLv = D.NLevels;
  auto LevelN = [&](int L) { return L < NLv ? size_t(D.Levels[L].D[0]) * D.Levels[L].D[1] * D.Levels[L].D[2] : size_t(0); };
  scratch WorkS(size_t(NV) * sizeof(Real)), SA(LevelN(1) * sizeof(Real)), SB(LevelN(2) * sizeof(Real));
  Real* A = WorkS.As<Real>();
  idx2::SetLiftThreads(NT);
  const idx2::dtype Dt = sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64;
  const bool FuseIn = !D.SepAxes && NewLiftLevel(D, 0); // (level 0's XY lifting reads the data minus the center)
  if (FuseIn)
    ;
  else if (!D.SepAxes)
  { /* the data minus the center */
    const Real C = Real(Hd->Center);
    if (F64In)
    {
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
      for (int64_t I = 0; I < NV; ++I)
        A[I] = Real(((const double*)In)[I]) - C;
    }
    else
    {
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
      for (int64_t I = 0; I < NV; ++I)
        A[I] = Real(((const float*)In)[I]) - C;
    }
  }
  else
  { /* the separable axes in one sweep each, the first one reading the data minus the center */
    idx2::volume Vol(idx2::buffer((const idx2::byte*)A, NV * int64_t(sizeof(Real))), v3i(Dims[0], Dims[1], Dims[2]), Dt);
    bool First = true;
    for (int Ax = 0; Ax < 3; ++Ax)
      if (D.SepAxes & (1 << Ax))
      {
        if (Ax == 2 && NewLift())
          SepLiftZ<Real>(true, A, Dims, D.SepPasses, NT, First ? In : nullptr, F64In, Hd->Center, 0);
        else
          idx2::SeparableLiftSweep(true, &Vol, Ax, D.SepPasses, First ? In : nullptr, F64In, Hd->Center);
        First = false;
      }
  }
  Pf.Mark("sep");
  /* the levels: lift, code the units, extract the low pass */
  const int NU = D.NUnits;
  const int Cut = Hd->Cut;
  const double Rounding = D.Rounding64 / 64.0;
  const std::vector<int> ULo = LevelStarts(Ly);
  std::vector<unit_out> Uo(static_cast<size_t>(NU)); // (v7 order)
  std::vector<enc_arena*> ArP(static_cast<size_t>(NT), nullptr);
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    static thread_local enc_arena Ta;
#ifdef _OPENMP
    ArP[size_t(omp_get_thread_num())] = &Ta;
#else
    ArP[0] = &Ta;
#endif
    Ta.NK = Ta.NF = Ta.NT = 0;
  }
  std::vector<std::vector<uint32_t>> HistT(static_cast<size_t>(NT));
  for (auto& Hi : HistT)
    Hi.assign(size_t(2) << 15, 0); // (two copies of 32768 keys)
  std::atomic<int> Bad(0);
  Real* Cur = A;
  uint64_t CyU[10] = {};
  for (int L = 0; L < NLv; ++L)
  {
    const level_desc& Lv = D.Levels[L];
    if (NewLiftLevel(D, L))
      LiftLevel<Real>(true, Cur, Lv.D, D.Axes, NT, L == 0 && FuseIn ? In : nullptr, F64In, Hd->Center, 0);
    else
    {
      idx2::volume Vl(idx2::buffer((const idx2::byte*)Cur, int64_t(LevelN(L) * sizeof(Real))), v3i(Lv.D[0], Lv.D[1], Lv.D[2]), Dt);
      idx2::ForwardBrickLift(&Vl, v3i(Lv.D[0], Lv.D[1], Lv.D[2]), Lv.Passes, D.Axes);
    }
    Pf.Mark("lift");
#pragma omp parallel num_threads(NT) if (NT > 1)
    {
      static thread_local unit_ws Ws;
      for (int K = 0; K < 10; ++K)
        Ws.Cy[K] = 0;
#ifdef _OPENMP
      const int Tid = omp_get_thread_num();
#else
      const int Tid = 0;
#endif
      uint32_t* Hi = HistT[size_t(Tid)].data();
#pragma omp for schedule(dynamic, 8) nowait
      for (int J = ULo[size_t(L)]; J < ULo[size_t(L) + 1]; ++J)
      {
        const int I = Ly.EncOrd[size_t(J)];
        EncodeUnit<Real>(Ly, Ly.Ord[size_t(I)], Cur, Lv.D, Cut, Rounding, &Uo[size_t(I)], Hi, Ws, *ArP[size_t(Tid)],
                         uint16_t(Tid));
        if (Uo[size_t(I)].Err)
          ++Bad;
      }
      for (int K = 0; K < 10; ++K)
        CyU[K] += Ws.Cy[K];
    }
    Pf.Mark("units");
    if (L + 1 < NLv)
    {
      Real* Nx = (L % 2 == 0) ? SA.As<Real>() : SB.As<Real>();
      ExtractLow<Real>(Cur, Lv.D, Nx, D.Levels[L + 1].D, D.Axes, NT);
      Cur = Nx;
    }
  }
  if (Bad)
  {
    *Err = "more than 32 bit planes in a unit (not supported)";
    return false;
  }
  std::vector<uint32_t> Hist(size_t(Kt.NKeys), 0);
  for (int T = 0; T < NT; ++T)
    for (int K = 0; K < Kt.NKeys; ++K)
      Hist[size_t(K)] += HistT[size_t(T)][size_t(K)] + HistT[size_t(T)][size_t(K) + (size_t(1) << 15)];
  HistT.clear();
  model Mo;
  bit_out MBits;
  BuildModel(Hist, &Mo, &MBits);
  std::vector<uint64_t> Rcp((size_t(1) << RansQ) + 1, 0);
  for (uint64_t F = 1; F <= (uint64_t(1) << RansQ); ++F)
    Rcp[size_t(F)] = ((uint64_t(1) << 45) + F - 1) / F;
  /* per key: frequency | cumulative << 16 (one load) */
  std::vector<uint32_t> FC(Mo.F.size());
  for (size_t K = 0; K < FC.size(); ++K)
    FC[K] = uint32_t(Mo.F[K]) | (uint32_t(Mo.Cum[K]) << 16);
  /* 1 / F in double (F <= 4096; [4096]: the no-symbol step) for the vector encoder's quotients */
  std::vector<double> RcpD((size_t(1) << RansQ) + 1, 0.0);
  for (size_t F = 1; F < RcpD.size(); ++F)
    RcpD[F] = 1.0 / double(F);
  static const bool RcpEnc = !getenv("IDX2V7_RCPENC") || atoi(getenv("IDX2V7_RCPENC")) != 0;
  static const bool VecEnc = !getenv("IDX2V7_VECENC") || atoi(getenv("IDX2V7_VECENC")) != 0;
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
  /* per level: its share of the warps (at least one), each a range of units of about equal decoding work */
  int NWt = int(std::max<uint64_t>(1, (TotSym + 32767) / 32768));
  NWt = std::max(NWt, std::min(64, std::max(1, NNe)));
  std::vector<int> WarpU;
  for (int L = 0; L < NLv; ++L)
  {
    const int U0 = ULo[size_t(L)], U1 = ULo[size_t(L) + 1];
    if (U0 >= U1)
      continue;
    /* warps start at bricks (the decoder writes a brick's rows with vector blends: one thread per brick), at columns of
    bricks in column order */
    std::vector<int> Bs;
    for (int U = U0; U < U1; ++U)
      if (Ly.CStart[size_t(U)])
        Bs.push_back(U);
    const uint64_t C0 = Cost[size_t(U0)], C1 = Cost[size_t(U1)];
    int Nl = int(std::llround(double(NWt) * double(C1 - C0) / double(std::max<uint64_t>(1, Cost[size_t(NU)]))));
    Nl = std::min(std::max(Nl, 1), int(Bs.size()));
    WarpU.push_back(U0);
    for (int K = 1; K < Nl; ++K)
    {
      const uint64_t Tg = C0 + uint64_t((double(C1 - C0) * K) / Nl);
      int J = int(std::lower_bound(Bs.begin(), Bs.end(), Tg, [&](int U, uint64_t V) { return Cost[size_t(U)] < V; }) -
                  Bs.begin());
      J = std::min(std::max(J, 1), int(Bs.size()) - 1);
      if (Bs[size_t(J)] > WarpU.back())
        WarpU.push_back(Bs[size_t(J)]);
    }
  }
  const int NW = int(WarpU.size());
  WarpU.push_back(NU);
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
    static thread_local std::vector<std::vector<wfr>> Dl(MaxDepth7);
    static thread_local std::vector<uint16_t> Rev;
    static thread_local std::vector<uint32_t> SoaT;
    static thread_local std::vector<double> SoaR;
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
          const uint64_t* Tw = ArP[Uu.Tid]->Tail.data() + Uu.TailOff;
          for (uint32_t B = 0; B < Uu.TailBits; B += 32)
          {
            const int Ln = int(std::min<uint32_t>(32, Uu.TailBits - B));
            const uint64_t Wv = Tw[B >> 6] >> (B & 63);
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
      const bool FullFirst = (Hd->Flags & 2) != 0;
      for (int Pass = FullFirst ? 0 : 1; Pass < 2; ++Pass)
      for (int U = U0; U < U1; ++U)
      {
        const unit_out& Uu = Uo[size_t(U)];
        if (!Uu.E || !Uu.NFx)
          continue;
        if (FullFirst && Ly.U[size_t(Ly.Ord[size_t(U)])].Full != (Pass == 0))
          continue; // (pass 0: the full units, pass 1: the others)
        const uint16_t* K = ArP[Uu.Tid]->Keys.data() + Uu.KeyOff;
        const uint8_t* Fxp = ArP[Uu.Tid]->Fx.data() + Uu.FxOff;
        size_t F = 0;
        for (int Dp = 0; Dp < MaxDepth7; ++Dp)
        {
          for (int I = 0; I < Uu.NFr[Dp]; ++I)
          {
            const uint8_t Ex = Fxp[F++];
            Dl[size_t(Dp)].push_back({ K, Ex });
            K += Popc32(Ex);
          }
          if (Uu.NFr[Dp])
            ND = std::max(ND, Dp + 1);
        }
        NSy += Uu.NSym;
      }
      Rev.resize(NSy + 16);
      uint16_t* Rw = Rev.data();
      size_t NRw = 0;
#if defined(__AVX2__)
      if (VecEnc)
      { /* steps (round, child) in reverse; per chunk of steps: (1) per lane its symbol's frequency | cumulative << 16
        (no symbol: 4096, a step that changes nothing); (2) the 4 x 8 lanes in AVX2: renormalization (x >= F << 20; the
        words of a vector in descending lane order), x + floor(x / F) (4096 - F) + cumulative (the quotient by a double
        division: x / F < 2^20 with a fraction <= 1 - 2^-12, so its rounding never reaches the next integer) */
        constexpr int SCh = 64;
        if (SoaT.size() < size_t(SCh) * NLanes)
          SoaT.resize(size_t(SCh) * NLanes);
        if (SoaR.size() < size_t(SCh) * NLanes)
          SoaR.resize(size_t(SCh) * NLanes);
        uint32_t* FcB = SoaT.data();
        double* RcB = SoaR.data(); // (1 / F per lane: the quotient floor(x / F) = floor((x + 1/2) / F) by a product, exact:
        // x / F < 2^20 is k / F from an integer (k < F), x + 1/2 keeps it 1 / (2 F) >= 2^-13 away, the error is ~2^-32)
        const double* RcpP = RcpD.data();
        __m256i Xv[4];
        for (int V = 0; V < 4; ++V)
          Xv[V] = _mm256_loadu_si256((const __m256i*)(X + 8 * V));
        int NSt = 0;
        const __m256i Sgn = _mm256_set1_epi32(int(0x80000000u)), K16 = _mm256_set1_epi32(0xFFFF),
                      KQ = _mm256_set1_epi32(1 << RansQ), One = _mm256_set1_epi32(1);
        const __m256d Two31 = _mm256_set1_pd(2147483648.0), Two31h = _mm256_set1_pd(2147483648.5);
        auto Flush = [&]() {
          for (int St = 0; St < NSt; ++St)
          {
            const size_t O = size_t(St) * NLanes;
            for (int V = 3; V >= 0; --V)
            {
              __m256i Xx = Xv[V];
              const __m256i Fc = _mm256_loadu_si256((const __m256i*)(FcB + O + 8 * V));
              const __m256i Fq = _mm256_and_si256(Fc, K16);
              const __m256i Th = _mm256_sub_epi32(_mm256_slli_epi32(Fq, 20), One); // ((F << 20) - 1, F = 4096: all ones)
              const __m256i Gt = _mm256_cmpgt_epi32(_mm256_xor_si256(Xx, Sgn), _mm256_xor_si256(Th, Sgn));
              const uint32_t M = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(Gt)));
              const __m256i Wv = _mm256_and_si256(
                _mm256_permutevar8x32_epi32(Xx, _mm256_load_si256((const __m256i*)RevLut[M])), K16);
              _mm_storeu_si128((__m128i*)(Rw + NRw),
                               _mm_packus_epi32(_mm256_castsi256_si128(Wv), _mm256_extracti128_si256(Wv, 1)));
              NRw += size_t(__builtin_popcount(M));
              Xx = _mm256_blendv_epi8(Xx, _mm256_srli_epi32(Xx, 16), Gt);
              const __m256i Sx = _mm256_xor_si256(Xx, Sgn);
              __m256i Q;
              if (RcpEnc)
              {
                const __m256d Xl = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(Sx)), Two31h);
                const __m256d Xh = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(Sx, 1)), Two31h);
                const __m128i Ql = _mm256_cvttpd_epi32(_mm256_mul_pd(Xl, _mm256_loadu_pd(RcB + O + 8 * V)));
                const __m128i Qh = _mm256_cvttpd_epi32(_mm256_mul_pd(Xh, _mm256_loadu_pd(RcB + O + 8 * V + 4)));
                Q = _mm256_set_m128i(Qh, Ql);
              }
              else
              {
                const __m256d Xl = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(Sx)), Two31);
                const __m256d Xh = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(Sx, 1)), Two31);
                const __m128i Ql = _mm256_cvttpd_epi32(_mm256_div_pd(Xl, _mm256_cvtepi32_pd(_mm256_castsi256_si128(Fq))));
                const __m128i Qh = _mm256_cvttpd_epi32(_mm256_div_pd(Xh, _mm256_cvtepi32_pd(_mm256_extracti128_si256(Fq, 1))));
                Q = _mm256_set_m128i(Qh, Ql);
              }
              Xx = _mm256_add_epi32(_mm256_add_epi32(Xx, _mm256_mullo_epi32(Q, _mm256_sub_epi32(KQ, Fq))),
                                    _mm256_srli_epi32(Fc, 16));
              Xv[V] = Xx;
            }
          }
          NSt = 0;
        };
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
            bool Full = NLn == NLanes;
            for (int L = 0; L < NLn && Full; ++L)
              Full = F[L].Ex == 0xFF;
            const uint16_t* Kl[NLanes];
            for (int L = 0; L < NLn; ++L)
              Kl[L] = F[L].K;
            for (int C = 31 - Clz32(AllEx | 1u); C >= 0; --C)
            {
              uint32_t* Fo = FcB + size_t(NSt) * NLanes;
              double* Ro = RcB + size_t(NSt) * NLanes;
              if (Full)
                for (int L = 0; L < NLanes; ++L)
                {
                  const uint32_t Fc = FC[Kl[L][C]];
                  Fo[L] = Fc;
                  Ro[L] = RcpP[Fc & 0xFFFFu];
                }
              else
                for (int L = 0; L < NLanes; ++L)
                {
                  const uint32_t Ex = L < NLn ? F[L].Ex : 0u;
                  const uint32_t Fc = ((Ex >> C) & 1u) ? FC[Kl[L][Popc32(Ex & ((1u << C) - 1u))]] : (1u << RansQ);
                  Fo[L] = Fc;
                  Ro[L] = RcpP[Fc & 0xFFFFu];
                }
              if (++NSt == SCh)
                Flush();
            }
          }
        }
        Flush();
        for (int V = 0; V < 4; ++V)
          _mm256_storeu_si256((__m256i*)(X + 8 * V), Xv[V]);
      }
      else
#endif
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
          bool AllFull = true; // (every lane: 8 children)
          for (int L = 0; L < NLn; ++L)
            AllFull = AllFull && F[L].Ex == 0xFF;
          for (int C = 31 - Clz32(AllEx | 1u); C >= 0; --C)
            for (int L = NLn - 1; L >= 0; --L)
            {
              const uint32_t Ex = F[L].Ex;
              if (!AllFull && !((Ex >> C) & 1u))
                continue;
              const uint16_t K = F[L].K[AllFull ? C : Popc32(Ex & ((1u << C) - 1u))];
              const uint32_t Fc = FC[K], Fq = Fc & 0xFFFFu, Cm = Fc >> 16;
              uint32_t Xs = X[L];
              const uint32_t Rn = uint64_t(Xs) >= (uint64_t(Fq) << 20);
              Rw[NRw] = uint16_t(Xs & 0xFFFFu);
              NRw += Rn;
              Xs >>= 16 * Rn;
              const uint32_t Qt = uint32_t(MulHi45(Xs, Rcp[Fq]));
              X[L] = (Qt << RansQ) + (Xs - Qt * Fq) + Cm;
            }
        }
      }
      Ww.Words.assign(std::reverse_iterator<const uint16_t*>(Rw + NRw), std::reverse_iterator<const uint16_t*>(Rw));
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
    fprintf(stderr, "v7 enc unit Mcycles (all threads): generic (%llu units) gather+quantize %.1f planes %.1f frames %.1f "
                    "tails %.1f | 16^3 (%llu units) quantize %.1f planes %.1f frames %.1f tails %.1f\n",
            (unsigned long long)CyU[8], double(CyU[0]) / 1e6, double(CyU[1]) / 1e6, double(CyU[2]) / 1e6,
            double(CyU[3]) / 1e6, (unsigned long long)CyU[9], double(CyU[4]) / 1e6, double(CyU[5]) / 1e6,
            double(CyU[6]) / 1e6, double(CyU[7]) / 1e6);
  if (Pf.On)
    fprintf(stderr, "v7 bytes: total %llu tables %llu model %llu sym %llu payload %llu (symbols %llu, warps %d)\n",
            (unsigned long long)Hd->TotalBytes, (unsigned long long)((Hd->TableBits + 7) / 8),
            (unsigned long long)Hd->ModelBytes, (unsigned long long)Hd->SymBytes,
            (unsigned long long)PayOff[size_t(NW)], (unsigned long long)TotSym, NW);
  return true;
}

/* ---------------- decompression ---------------- */

/* frame lists of the decoder (structure of arrays: unit, node, plane); resizes do not zero-fill */
struct ni32
{
  int32_t V;
  ni32() {}
  ni32(int32_t v) : V(v) {}
};
struct dframes
{
  std::vector<ni32> U, N, P;
  size_t size() const { return U.size(); }
  bool empty() const { return U.empty(); }
  void clear()
  {
    U.clear();
    N.clear();
    P.clear();
  }
  void resize(size_t S)
  {
    U.resize(S);
    N.resize(S);
    P.resize(S);
  }
  void push(int u, int n, int p)
  {
    U.push_back(u);
    N.push_back(n);
    P.push_back(p);
  }
  int32_t* Ud() { return (int32_t*)U.data(); }
  int32_t* Nd() { return (int32_t*)N.data(); }
  int32_t* Pd() { return (int32_t*)P.data(); }
};

struct dframe
{
  int U;    // v7 unit index
  int Node; // node index at its depth
  int Ps;
  dframe() {} // (vector resizes do not zero-fill)
  dframe(int u, int n, int p) : U(u), Node(n), Ps(p) {}
};

#if defined(__AVX2__)
/* the tail bits of N (a multiple of 32) leaf bytes: per significant leaf (byte != 0xFF) plane - refinement flag + 1 */
inline uint64_t
LeafTailBits(const uint8_t* L, int N)
{
  const __m256i KFF = _mm256_set1_epi8(-1), K31 = _mm256_set1_epi8(31), K1 = _mm256_set1_epi8(1);
  __m256i Acc = _mm256_setzero_si256();
  for (int I = 0; I < N; I += 32)
  {
    const __m256i B = _mm256_loadu_si256((const __m256i*)(L + I));
    const __m256i Jr = _mm256_and_si256(_mm256_srli_epi16(B, 6), K1); // (bit 6 of each byte)
    const __m256i W = _mm256_andnot_si256(_mm256_cmpeq_epi8(B, KFF),
                                          _mm256_add_epi8(_mm256_sub_epi8(_mm256_and_si256(B, K31), Jr), K1));
    Acc = _mm256_add_epi64(Acc, _mm256_sad_epu8(W, _mm256_setzero_si256()));
  }
  alignas(32) uint64_t T[4];
  _mm256_store_si256((__m256i*)T, Acc);
  return T[0] + T[1] + T[2] + T[3];
}

/* 8 values of a row of 16-leaf units (magnitudes below 2^31) from their leaf bytes and the tails at bit Pr */
inline __m256
Vals8(const uint8_t* L8, __m256 Wv, uint64_t& Pr, const uint8_t* Tp, __m256 BiasV)
{
  const __m256i Zero = _mm256_setzero_si256(), One = _mm256_set1_epi32(1), K31 = _mm256_set1_epi32(31),
                KFF = _mm256_set1_epi32(0xFF), K2v = _mm256_set1_epi32(2), K32 = _mm256_set1_epi32(32);
  const __m256i Bb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)L8));
  const __m256i Sig = _mm256_xor_si256(_mm256_cmpeq_epi32(Bb, KFF), _mm256_set1_epi32(-1));
  const __m256i Pl = _mm256_and_si256(Bb, K31);
  const __m256i Jr = _mm256_and_si256(_mm256_srli_epi32(Bb, 6), One);
  const __m256i Rb = _mm256_and_si256(_mm256_srli_epi32(Bb, 5), One);
  const __m256i Wd = _mm256_and_si256(_mm256_add_epi32(_mm256_sub_epi32(Pl, Jr), One), Sig);
  __m256i Sm = _mm256_add_epi32(Wd, _mm256_slli_si256(Wd, 4));
  Sm = _mm256_add_epi32(Sm, _mm256_slli_si256(Sm, 8));
  Sm = _mm256_add_epi32(Sm, _mm256_blend_epi32(Zero, _mm256_permutevar8x32_epi32(Sm, _mm256_set1_epi32(3)), 0xF0));
  const __m256i Off = _mm256_add_epi32(_mm256_sub_epi32(Sm, Wd), _mm256_set1_epi32(int(Pr & 7)));
  const uint8_t* Wb = Tp + (Pr >> 3);
  const __m256i W0 = _mm256_loadu_si256((const __m256i*)Wb), W1 = _mm256_loadu_si256((const __m256i*)(Wb + 4));
  const __m256i Dw = _mm256_srli_epi32(Off, 5), Sh = _mm256_and_si256(Off, K31);
  __m256i Val = _mm256_or_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(W0, Dw), Sh),
                                _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(W1, Dw), _mm256_sub_epi32(K32, Sh)));
  Val = _mm256_and_si256(Val, _mm256_sub_epi32(_mm256_sllv_epi32(One, Wd), One));
  Pr += uint32_t(_mm256_extract_epi32(Sm, 7));
  const __m256i Mg = _mm256_or_si256(_mm256_srli_epi32(_mm256_sllv_epi32(_mm256_add_epi32(K2v, Rb), Pl), 1),
                                     _mm256_srli_epi32(Val, 1));
  const __m256 F = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(Mg), BiasV), Wv);
  return _mm256_castsi256_ps(
    _mm256_and_si256(_mm256_xor_si256(_mm256_castps_si256(F), _mm256_slli_epi32(_mm256_and_si256(Val, One), 31)), Sig));
}
#endif

struct uinfo
{
  const unit_geo* G;
  const tree_desc* T;
  const uint16_t* LeafR;
  uint32_t LeafOff;
};

/* a column of bricks (3D, column order): its final planes to the level array */
struct col_ctx
{
  float *LA = nullptr, *CB = nullptr;
  int64_t RowY = 0, RowZ = 0, CRow = 0, CPl = 0;
  int O0 = 0, O1 = 0, Vx = 0, Vy = 0;
  static void Out(void* C, int Z)
  {
    const col_ctx& X = *(const col_ctx*)C;
    for (int Y = 0; Y < X.Vy; ++Y)
      memcpy(X.LA + int64_t(Z) * X.RowZ + (int64_t(X.O1) + Y) * X.RowY + X.O0, X.CB + Z * X.CPl + Y * X.CRow,
             size_t(X.Vx) * 4);
  }
};

/* a column of bricks (separable Z, column order): the final rows of its Z lifting (lanes y CRow + x) to the level array */
struct col_out
{
  float* LA;
  int64_t RowZ, RowY;
  int O0, O1, Vx, Vy, CRow;
  static void Out(void* C, int Z, int64_t L0, const float* Row, int Na)
  {
    const col_out& X = *(const col_out*)C;
    for (int64_t L = L0; L < L0 + Na; L += X.CRow)
    {
      const int Y = int(L / X.CRow);
      if (Y >= X.Vy)
        break;
      float* D = X.LA + int64_t(Z) * X.RowZ + (int64_t(X.O1) + Y) * X.RowY + X.O0;
      const float* S = Row + (L - L0);
      int I = 0;
#if defined(__AVX2__)
      for (; I + 8 <= X.Vx; I += 8)
        _mm256_storeu_ps(D + I, _mm256_loadu_ps(S + I));
#endif
      for (; I < X.Vx; ++I)
        D[I] = S[I];
    }
  }
};

/* a decoding thread's buffers */
struct dec_ws
{
  std::vector<uinfo> Ui;
  dframes FA, FB;
  std::vector<uint8_t> LeafB, Tails;
  std::vector<uint16_t> Wpad;
  std::vector<float> BrickBuf, ColBuf;
  lift_stream<float> ZS;
  col_ctx ColCtx;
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
  Pf.Mark("exps");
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
  Pf.Mark("dir");
  model Mo;
  {
    bit_in Br{ Mr + Pos, size_t(Hd.ModelBytes) - Pos, 0 };
    if (!ParseModel(Br, &Mo, Err, NT))
      return false;
  }
  Pf.Mark("model");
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
  if (Pf.On)
  {
    std::string Pl = "v7 plan: axes " + std::to_string(D.Axes) + " sep " + std::to_string(D.SepAxes) + " seppasses " +
                     std::to_string(D.SepPasses) + " brick " + std::to_string(D.BrickD[0]) + "x" + std::to_string(D.BrickD[1]) +
                     "x" + std::to_string(D.BrickD[2]);
    for (int L = 0; L < D.NLevels; ++L)
      Pl += " | L" + std::to_string(L) + " " + std::to_string(D.Levels[L].D[0]) + "x" + std::to_string(D.Levels[L].D[1]) +
            "x" + std::to_string(D.Levels[L].D[2]) + " p" + std::to_string(D.Levels[L].Passes);
    fprintf(stderr, "%s\n", Pl.c_str());
  }
  /* the arrays: level 0 is the output array (a scratch one for a double transform of float32 data; a float
  transform of float64 data uses the output's first half), the coarser levels two scratch arrays */
  const int NLv = D.NLevels;
  auto LevelN = [&](int L) { return L < NLv ? size_t(D.Levels[L].D[0]) * D.Levels[L].D[1] * D.Levels[L].D[2] : size_t(0); };
  scratch TmpS(sizeof(Real) == 8 && !Hd.F64Input ? size_t(NV) * sizeof(Real) : 0);
  Real* Ar = TmpS.P ? TmpS.As<Real>() : (Real*)OutV;
  /* every level its array (all levels are decoded first, then lifted coarse to fine) */
  std::vector<std::unique_ptr<scratch>> LvS(static_cast<size_t>(NLv));
  std::vector<Real*> LvA(static_cast<size_t>(NLv), nullptr);
  LvA[0] = Ar;
  for (int L = 1; L < NLv; ++L)
  {
    LvS[size_t(L)].reset(new scratch(LevelN(L) * sizeof(Real)));
    LvA[size_t(L)] = LvS[size_t(L)]->As<Real>();
  }
  /* the warps of each level (a warp never straddles levels) */
  const std::vector<int> ULo = LevelStarts(Ly);
  std::vector<int> WLo(size_t(NLv) + 1, NW);
  for (int W = NW - 1; W >= 0; --W)
  {
    const int L0 = Ly.U[size_t(Ly.Ord[size_t(WarpU[size_t(W)])])].Level,
              L1 = Ly.U[size_t(Ly.Ord[size_t(WarpU[size_t(W) + 1] - 1)])].Level;
    if (L0 != L1)
    {
      *Err = "v7 stream: a warp straddles two levels";
      return false;
    }
    WLo[size_t(L0)] = W;
  }
  for (int L = NLv - 1; L >= 0; --L)
    WLo[size_t(L)] = std::min(WLo[size_t(L)], WLo[size_t(L) + 1]);
  /* reciprocal weights (Real), the reconstruction offset */
  std::vector<Real> RW(Ly.Plan.Weights.size());
  for (size_t K = 0; K < RW.size(); ++K)
    RW[K] = Real(1.0 / Ly.Plan.Weights[K]);
  const int Cut = Hd.Cut;
  const double Rounding = Hd.Rounding64 / 64.0;
  const Real Bias = Real(Hd.RecOffset - Rounding), ScaleC = Real(std::ldexp(1.0, Cut));
  static const uint8_t CsT[3][2] = { { 0, 1 }, { 2, 2 }, { 3, 3 } }; // (count state by min(count, 2), last child)
  std::atomic<int> Bad(0);
  /* profile totals (IDX2V7_PROF): per warp in locals, added once per warp (shared atomics per round made the
  16-thread decoder ~1.5x slower) */
  std::atomic<uint64_t> ACyColZ(0), ACyColCp(0);
  std::atomic<uint64_t> ANVecAll(0), ANRowVecAll(0), ANRowScalAll(0), ACyLSetup(0), ACyLSteps(0), ACySym(0), ACyVal(0), ANSlowAll(0), ACyLeaf(0), ACyInner(0), ACyGen(0), ANLeafS(0), ANInnerS(0), ANGenS(0);
  static const bool ProfOn = getenv("IDX2V7_PROF") != nullptr;
  auto CyP = [&]() -> uint64_t { return ProfOn ? CyNow() : 0; };
  idx2::SetLiftThreads(NT);
  const idx2::dtype Dt = sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64;
  /* the center added by level 0's last lifting pass (the output is the transform's array; no separable axes, or a
  separable Z lifted per level in column order) */
  static const int ColDbgG = getenv("IDX2V7_COLDBG") ? atoi(getenv("IDX2V7_COLDBG")) : 0;
  /* column order: the separable Z per level (in the warps' columns: one pass over memory less; worth it when memory
  bound, with several threads) or one sweep at the end (IDX2V7_COLDBG=2, or fewer than IDX2V7_COLTHREADS threads) */
  static const int ColThreads = getenv("IDX2V7_COLTHREADS") ? atoi(getenv("IDX2V7_COLTHREADS")) : 4;
  /* (the final sweep also when few of level 0's units are non-empty: the warps skip the empty bricks then, the
  columns only the empty columns; IDX2V7_COLFILL: the least fraction of non-empty units for the columns) */
  double Fill0 = 1;
  {
    int Ne = 0;
    for (int U = ULo[0]; U < ULo[1]; ++U)
      Ne += Exps[size_t(U)] != 0;
    Fill0 = double(Ne) / double(std::max(1, ULo[1] - ULo[0]));
  }
  static const double ColFill = getenv("IDX2V7_COLFILL") ? atof(getenv("IDX2V7_COLFILL")) : 0.65;
  const bool PerLevelZ = Ly.ColOrder && D.SepAxes && ColDbgG != 2 && NT >= ColThreads && Fill0 >= ColFill;
  if (ProfOn)
    fprintf(stderr, "v7 dec level 0: %.3f of the units non-empty; separable Z %s\n", Fill0,
            !D.SepAxes ? "none" : PerLevelZ ? "per level (columns)" : "final sweep");
  static const bool NoFuseC = getenv("IDX2V7_NOFUSEC") && atoi(getenv("IDX2V7_NOFUSEC")) != 0;
  const bool FuseCenter = !NoFuseC && ((sizeof(Real) == 8) == (Hd.F64Input != 0)) && (!D.SepAxes || PerLevelZ) && NewLiftLevel(D, 0);
  /* per level: bricks assembled in a buffer (the subband units of a brick decoded into blocks of contiguous rows, the
  brick interleaved into the level array row by row: no read-modify-write) for float arrays, single-pass levels whose
  subbands sit at strides 1 / 2 with offsets 0 / 1, every warp made of whole bricks; their low pass (the next level)
  goes in during the lifting */
  std::vector<int> LvNSub(static_cast<size_t>(NLv), 0);
  std::vector<uint8_t> LvBrick(static_cast<size_t>(NLv), 0);
  for (int Lev = 0; Lev < NLv; ++Lev)
  {
    int NSubL = 0;
    bool BrickPath = std::is_same<Real, float>::value && D.Levels[Lev].Passes == 1;
    for (const chunk_desc& Cd : Ly.Plan.Chunks)
      if (Cd.Level == Lev)
      {
        ++NSubL;
        const subband_desc& Sd = Ly.Plan.Subbands[size_t(Cd.Sub)];
        for (int A = 0; A < 3; ++A)
        {
          const bool Tr = (D.Axes >> A) & 1;
          BrickPath = BrickPath && Sd.Strd[A] == (Tr ? 2 : 1) && Sd.From[A] >= 0 && Sd.From[A] <= (Tr ? 1 : 0) &&
                      Sd.Dims[A] * Sd.Strd[A] == D.BrickD[A];
        }
      }
    for (int W = WLo[size_t(Lev)]; W < WLo[size_t(Lev) + 1] && BrickPath; ++W)
      BrickPath = Ly.CStart[size_t(WarpU[size_t(W)])] && (WarpU[size_t(W) + 1] >= NU || Ly.CStart[size_t(WarpU[size_t(W) + 1])]) &&
                  (WarpU[size_t(W) + 1] - WarpU[size_t(W)]) % NSubL == 0;
    LvNSub[size_t(Lev)] = NSubL;
    LvBrick[size_t(Lev)] = BrickPath ? 1 : 0;
  }
  std::vector<int> WLev(static_cast<size_t>(NW), 0);
  for (int Lev = 0; Lev < NLv; ++Lev)
    for (int W = WLo[size_t(Lev)]; W < WLo[size_t(Lev) + 1]; ++W)
      WLev[size_t(W)] = Lev;
  /* empty bricks of brick-path levels lifted by Lift97XY first (no separable Z before it): not written by the warps,
  zero-filled by the XY lifting as their rows enter (IDX2V7_SKIPEMPTY=0: written) */
  std::vector<std::vector<uint8_t>> EmptyM(static_cast<size_t>(NLv));
  std::vector<std::array<int, 3>> NBv(static_cast<size_t>(NLv));
#if defined(__AVX2__)
  {
    static const bool SkipOff = getenv("IDX2V7_SKIPEMPTY") && atoi(getenv("IDX2V7_SKIPEMPTY")) == 0;
    static const bool ZFirstEnv = getenv("IDX2V7_INVZFIRST") && atoi(getenv("IDX2V7_INVZFIRST")) != 0;
    static const bool ColDbgE = getenv("IDX2V7_COLDBG") != nullptr || (getenv("IDX2V7_COL3D") && atoi(getenv("IDX2V7_COL3D")) != 0);
    const int* BD = D.BrickD;
    for (int Lev = 0; Lev < NLv && !SkipOff && !ZFirstEnv && !ColDbgE; ++Lev)
    {
      if (!LvBrick[size_t(Lev)] || !NewLiftLevel(D, Lev) || (PerLevelZ && D.Levels[Lev].Passes != 1))
        continue;
      const int* LD = D.Levels[Lev].D;
      std::array<int, 3>& Nb = NBv[size_t(Lev)];
      for (int A = 0; A < 3; ++A)
        Nb[size_t(A)] = (LD[A] + BD[A] - 1) / BD[A];
      std::vector<uint8_t>& Em = EmptyM[size_t(Lev)];
      Em.assign(size_t(Nb[0]) * size_t(Nb[1]) * size_t(Nb[2]), 1);
      for (int U = ULo[size_t(Lev)]; U < ULo[size_t(Lev) + 1]; ++U)
        if (Exps[size_t(U)])
        {
          const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(U)])];
          Em[(size_t(G.O[2] / BD[2]) * size_t(Nb[1]) + size_t(G.O[1] / BD[1])) * size_t(Nb[0]) + size_t(G.O[0] / BD[0])] = 0;
        }
      if (PerLevelZ)
      { /* (its separable Z in the warps' columns) a brick counts as empty when its whole column is */
        const size_t NC = size_t(Nb[0]) * size_t(Nb[1]);
        for (size_t C = 0; C < NC; ++C)
        {
          uint8_t All = 1;
          for (int Bz = 0; Bz < Nb[2]; ++Bz)
            All &= Em[size_t(Bz) * NC + C];
          for (int Bz = 0; Bz < Nb[2]; ++Bz)
            Em[size_t(Bz) * NC + C] = All;
        }
      }
    }
  }
#endif
  /* 3D plans in column order: the levels coarse to fine; a warp assembles its columns brick by brick (the low pass
  from the next level's reconstruction), lifts their z as the planes arrive, writes the final planes; then the level's
  XY lifting */
  /* (decoder only, off by default: the levels' barriers and the few warps of low rates cost more than the pass saved;
  IDX2V7_COL3D=1 turns it on) */
  static const bool Col3DOn = getenv("IDX2V7_COL3D") && atoi(getenv("IDX2V7_COL3D")) != 0;
  const bool Col3D = Ly.ColOrder && (D.Axes & 4) && !D.SepAxes && NewLift() && Col3DOn;
  /* 3D plans, several threads: level 0's XY lifting overlaps the decoding of its warps (a plane is lifted once the
  warps of its layer of bricks are done; the coarser levels decoded and lifted first; level 0's Z at the end)
  (IDX2V7_OVL=<threads>: opt-in; no gain at 16 threads (Nyx 2^-16: warps + XY + Z took their serial sum, the XY and
  the values share the memory bandwidth), -8% at 2^-8 (the coarse levels' few warps decoded apart)) */
  static const int OvlThreads = getenv("IDX2V7_OVL") ? atoi(getenv("IDX2V7_OVL")) : 0;
  static const bool ZFirstOvl = getenv("IDX2V7_INVZFIRST") && atoi(getenv("IDX2V7_INVZFIRST")) != 0;
  const bool Ovl = OvlThreads > 0 && NT >= OvlThreads && !Col3D && D.Axes == 7 && !D.SepAxes && NLv >= 2 && LvBrick[0] &&
                   NewLiftLevel(D, 0) && D.Levels[0].Passes == 1 && !ZFirstOvl && std::is_same<Real, float>::value &&
                   WLo[1] > WLo[0];
  std::vector<std::pair<int, int>> WRanges;
  if (Col3D)
    for (int Lev = NLv - 1; Lev >= 0; --Lev)
      WRanges.push_back({ WLo[size_t(Lev)], WLo[size_t(Lev) + 1] });
  else if (Ovl)
  {
    WRanges.push_back({ WLo[1], NW });
    WRanges.push_back({ WLo[0], WLo[1] });
  }
  else
    WRanges.push_back({ 0, NW });
  /* a level's low pass description for its XY lifting (the next level's reconstruction, its empty bricks) */
  auto MakeLp = [&](int Lev) {
    low_pass<Real> Lp;
    if (Lev + 1 < NLv && LvBrick[size_t(Lev)] && NewLiftLevel(D, Lev))
    {
      const int* Dn = D.Levels[Lev + 1].D;
      Lp.P = LvA[size_t(Lev) + 1];
      Lp.NX = Dn[0];
      Lp.NY = Dn[1];
      Lp.RowStride = Dn[0];
      Lp.PlaneStride = int64_t(Dn[0]) * Dn[1];
      Lp.ZShift = (D.Axes & 4) ? 1 : 0;
    }
    if (!EmptyM[size_t(Lev)].empty())
    {
      Lp.Empty = EmptyM[size_t(Lev)].data();
      Lp.BX = D.BrickD[0];
      Lp.BY = D.BrickD[1];
      Lp.BZ = D.BrickD[2];
      Lp.NBx = NBv[size_t(Lev)][0];
      Lp.NBy = NBv[size_t(Lev)][1];
    }
    return Lp;
  };
  /* the lifting of a level (after the next level's) */
  auto LiftOne = [&](int Lev) {
    Real* LA = LvA[size_t(Lev)];
    const int* LD = D.Levels[Lev].D;
    /* column order: the separable Z per level (it commutes with a single-pass XY lifting: before it, in the warps'
    columns for brick-path levels; a multi-pass level lifts a lattice strided along z too: after it) */
    const bool ZBefore = PerLevelZ && D.Levels[Lev].Passes == 1;
    if (ZBefore && (!LvBrick[size_t(Lev)] || ColDbgG == 1))
      SepLiftZ<Real>(false, LA, LD, D.SepPasses, NT, nullptr, false, 0, 0);
    const bool Fused = Lev + 1 < NLv && LvBrick[size_t(Lev)] && NewLiftLevel(D, Lev);
    if (Lev + 1 < NLv && !Fused)
      InsertLow<Real>(LA, LD, LvA[size_t(Lev) + 1], D.Levels[Lev + 1].D, D.Axes, NT);
    if (NewLiftLevel(D, Lev))
    {
      const low_pass<Real> Lp = MakeLp(Lev);
      LiftLevel<Real>(false, LA, LD, D.Axes, NT, nullptr, false, 0, Lev == 0 && FuseCenter ? Hd.Center : 0, &Lp);
    }
    else
    {
      idx2::volume Vl(idx2::buffer((const idx2::byte*)LA, int64_t(LevelN(Lev) * sizeof(Real))), v3i(LD[0], LD[1], LD[2]), Dt);
      idx2::InverseBrickLift(&Vl, v3i(LD[0], LD[1], LD[2]), D.Levels[Lev].Passes, D.Axes);
    }
    if (PerLevelZ && !ZBefore)
      SepLiftZ<Real>(false, LA, LD, D.SepPasses, NT, nullptr, false, 0, 0);
    if (Pf.On)
    {
      char Nm[16];
      snprintf(Nm, sizeof(Nm), "i%d", Lev);
      Pf.Mark(Nm);
    }
  };
  for (size_t Rg = 0; Rg < WRanges.size() && !Bad; ++Rg)
  {
  const int WA0 = WRanges[Rg].first, WA1 = WRanges[Rg].second;
  std::vector<uint64_t> BusyT(size_t(std::max(NT, 1)), 0), WarpsT(size_t(std::max(NT, 1)), 0);
  /* (IDX2V7_WARPSTAT=<file>: per warp words, tail bytes, coefficients, symbol / value cycles, units) */
  static const char* WStatF = getenv("IDX2V7_WARPSTAT");
  std::vector<std::array<uint64_t, 6>> WStat(WStatF ? size_t(NW) : 0);
  std::atomic<int> NextW(WA0);
  /* the warps handed out by decreasing estimated work (largest first: less imbalance at the end; IDX2V7_LPT=0: in
  order; the estimate: words + tail bytes / 2 + units x IDX2V7_LPTU) */
  static const bool LptOn = !getenv("IDX2V7_LPT") || atoi(getenv("IDX2V7_LPT")) != 0;
  static const int LptU = getenv("IDX2V7_LPTU") ? atoi(getenv("IDX2V7_LPTU")) : 64;
  std::vector<int> WOrd;
  if (LptOn && NT > 1 && !Ovl)
  {
    WOrd.resize(size_t(WA1 - WA0));
    std::vector<uint64_t> Ce(size_t(WA1 - WA0));
    for (int W = WA0; W < WA1; ++W)
    {
      WOrd[size_t(W - WA0)] = W;
      Ce[size_t(W - WA0)] = uint64_t(NWords[size_t(W)]) + TailB[size_t(W)] / 2 +
                            uint64_t(WarpU[size_t(W) + 1] - WarpU[size_t(W)]) * uint64_t(LptU);
    }
    std::stable_sort(WOrd.begin(), WOrd.end(), [&](int A, int B) { return Ce[size_t(A - WA0)] > Ce[size_t(B - WA0)]; });
  }
  /* (overlap, level 0) a layer of bricks: its warps not done yet; the planes handed out / lifted */
  const bool OvlR = Ovl && Rg == 1;
  const int* LD0 = D.Levels[0].D;
  const int NZ0 = LD0[2], BZ0 = D.BrickD[2], NSl = (NZ0 + BZ0 - 1) / BZ0;
  const int64_t PS0 = int64_t(LD0[0]) * LD0[1];
  std::unique_ptr<std::atomic<int>[]> SlabLeft(new std::atomic<int>[size_t(OvlR ? NSl : 1)]);
  std::vector<int> WSl0, WSl1;
  std::atomic<int> NextPlane(0), PlanesDone(0);
  low_pass<Real> Lp0;
  if (OvlR)
  {
    for (int S = 0; S < NSl; ++S)
      SlabLeft[size_t(S)].store(0);
    WSl0.resize(size_t(WA1 - WA0));
    WSl1.resize(size_t(WA1 - WA0));
    for (int W = WA0; W < WA1; ++W)
    { // (units in brick order, z slowest: the first and the last unit's layers)
      const int Ua = WarpU[size_t(W)], Ub = WarpU[size_t(W) + 1] - 1;
      const int S0 = Ly.U[size_t(Ly.Ord[size_t(Ua)])].O[2] / BZ0, S1 = Ly.U[size_t(Ly.Ord[size_t(Ub)])].O[2] / BZ0;
      WSl0[size_t(W - WA0)] = std::min(S0, S1);
      WSl1[size_t(W - WA0)] = std::max(S0, S1);
      for (int S = std::min(S0, S1); S <= std::max(S0, S1); ++S)
        SlabLeft[size_t(S)].fetch_add(1);
    }
    Lp0 = MakeLp(0);
  }
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    uint64_t ThrBusy = 0, ThrWarps = 0;
    /* the next warp (and, overlapping, the planes of level 0 whose layers are done) */
    int LastW = -1;
    auto NextWarp = [&]() -> int {
      if (OvlR && LastW >= 0)
        for (int S = WSl0[size_t(LastW - WA0)]; S <= WSl1[size_t(LastW - WA0)]; ++S)
          SlabLeft[size_t(S)].fetch_sub(1, std::memory_order_acq_rel);
      LastW = -1;
      for (;;)
      {
        if (OvlR)
        {
          int Z = NextPlane.load(std::memory_order_acquire);
          while (Z < NZ0 && SlabLeft[size_t(Z / BZ0)].load(std::memory_order_acquire) == 0)
          {
            if (NextPlane.compare_exchange_weak(Z, Z + 1, std::memory_order_acq_rel))
            {
              Lift97XY<Real>(false, LvA[0], LD0[0], LD0[1], LD0[0], PS0, Z, Z + 1, nullptr, false, 0, 0, &Lp0);
              PlanesDone.fetch_add(1, std::memory_order_acq_rel);
              Z = NextPlane.load(std::memory_order_acquire);
            }
          }
        }
        if (NextW.load(std::memory_order_relaxed) < WA1)
        {
          const int W = NextW.fetch_add(1, std::memory_order_relaxed);
          if (W < WA1)
          {
            LastW = WOrd.empty() ? W : WOrd[size_t(W - WA0)];
            return LastW;
          }
        }
        if (!OvlR || PlanesDone.load(std::memory_order_acquire) >= NZ0)
          return -1;
        _mm_pause();
      }
    };
    static thread_local dec_ws Dw; // (kept across levels and calls: no allocation, no page faults)
    std::vector<uinfo>& Ui = Dw.Ui;
    dframes &FA = Dw.FA, &FB = Dw.FB;
    std::vector<uint8_t>&LeafB = Dw.LeafB, &Tails = Dw.Tails;
    std::vector<uint16_t>& Wpad = Dw.Wpad;
    std::vector<float>& BrickBuf = Dw.BrickBuf;
    std::vector<float>& ColBuf = Dw.ColBuf;
    lift_stream<float>& ZS = Dw.ZS;
    col_ctx& ColCtx = Dw.ColCtx;
    for (int W; (W = NextWarp()) >= 0;)
    {
      const int Lev = WLev[size_t(W)];
      Real* LA = LvA[size_t(Lev)];
      const int* LD = D.Levels[Lev].D;
      const Real* LN = Col3D && Lev + 1 < NLv ? LvA[size_t(Lev) + 1] : nullptr; // (else the low pass goes in during the lifting)
      const int* LDN = Lev + 1 < NLv ? D.Levels[Lev + 1].D : nullptr;
      const int NSubL = LvNSub[size_t(Lev)];
      const bool BrickPath = LvBrick[size_t(Lev)] != 0;
      (void)LDN;
      const int U0 = WarpU[size_t(W)], U1 = WarpU[size_t(W) + 1], NWu = U1 - U0;
      const uint8_t* Sg = In + Hd.SymOffset + SegOff[size_t(W)];
      uint64_t NVecAll = 0, NRowVecAll = 0, NRowScalAll = 0, CyLSetup = 0, CyLSteps = 0, CySym = 0, CyVal = 0, NSlowAll = 0, CyLeaf = 0, CyInner = 0, CyGen = 0, NLeafS = 0, NInnerS = 0, NGenS = 0, CyColZ = 0, CyColCp = 0;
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
      const uint64_t Cy0 = CyP();
      static const uint16_t Zero16[1] = { 0 };
      const uint32_t NWd = NWords[size_t(W)];
      const uint16_t* Wd = NWd ? (const uint16_t*)(Sg + 16 + (StateBits[size_t(W)] + 31) / 32 * 4) : Zero16;
      const uint32_t WLast = NWd ? NWd - 1 : 0;
      uint32_t Ptr = 0;
      /* the warp's units; the leaf bytes of the non-empty ones in raster order (0xFF: insignificant) */
      Ui.resize(size_t(NWu));
      uint32_t LeafN = 0;
      FA.clear();
      /* WUni: every non-empty unit full, of one tree (then every round is uniform: no per-round scan). FullFirst
      streams: the frames of the full units first (roots, then by depth their children), NFullD of them at the depth:
      the rounds within them are uniform when the full units share one tree */
      bool WUni = true;
      const tree_desc* WTree = nullptr;
      const tree_desc* FTree = nullptr;
      bool FUni = true;
      const bool FullFirst = (Hd.Flags & 2) != 0;
      for (int U = 0; U < NWu; ++U)
      {
        uinfo& I = Ui[size_t(U)];
        I.G = &Ly.U[size_t(Ly.Ord[size_t(U0 + U)])];
        I.T = &Ly.Plan.Trees[size_t(I.G->Tree)];
        I.LeafR = Ly.LeafR[size_t(I.G->Tree)].data();
        I.LeafOff = LeafN;
        if (Exps[size_t(U0 + U)] && I.T->Height >= 1)
        {
          LeafN += uint32_t(I.T->NLeaves);
          if (!FullFirst || I.G->Full)
            FA.push(U, 0, int(Exps[size_t(U0 + U)]) - 1);
          if (!WTree)
            WTree = I.T;
          WUni = WUni && I.T == WTree && I.G->Full;
          if (I.G->Full)
          {
            if (!FTree)
              FTree = I.T;
            FUni = FUni && I.T == FTree;
          }
        }
      }
      size_t NFullD = FullFirst && FUni ? FA.size() : 0; // (the leading frames of the depth from full units)
      if (FullFirst)
        for (int U = 0; U < NWu; ++U)
        {
          const uinfo& I = Ui[size_t(U)];
          if (Exps[size_t(U0 + U)] && I.T->Height >= 1 && !I.G->Full)
            FA.push(U, 0, int(Exps[size_t(U0 + U)]) - 1);
        }
      static const bool UniOff = getenv("IDX2V7_WUNI") && atoi(getenv("IDX2V7_WUNI")) == 0;
      static const bool PushOff = getenv("IDX2V7_VPUSH") && atoi(getenv("IDX2V7_VPUSH")) == 0; // (vector push of frames)
      (void)CompLutInit;
      WUni = WUni && !UniOff;
      if (UniOff)
        NFullD = 0;
      LeafB.resize(size_t(LeafN) + 8);
      memset(LeafB.data(), 0xFF, LeafB.size());
      const uint32_t* E32 = Mo.E32;
      static const int GatherMode = getenv("IDX2V7_GATHER") ? atoi(getenv("IDX2V7_GATHER")) : 0;
      uint64_t NVecSteps = 0, NSlowVec = 0;
      const effect_tabs& Ef = Effects();
      uint32_t WBad = 0;
      /* the words with padding (the vector loads read up to 64 past the pointer) */
      Wpad.resize(size_t(NWd) + 64);
      if (NWd)
        memcpy(Wpad.data(), Wd, size_t(NWd) * 2);
      memset(Wpad.data() + NWd, 0, 64 * 2);
      const uint16_t* Wp = Wpad.data();
      /* one symbol of context Ctx (no renormalization): the symbol, the next state */
      const int TbS = Mo.Stride, TbB = Mo.BS, TbN = Mo.NBk;
      auto DecSym = [E32, TbS, TbB, TbN](int Ctx, uint32_t Xs, uint32_t* Xn) -> uint32_t {
        const uint32_t* Tb = E32 + size_t(Ctx) * size_t(TbS);
        const uint32_t Slot = Xs & ((1u << RansQ) - 1u);
        const uint32_t E = Tb[Slot >> TbB];
        uint32_t Sy = E & 127u, Fq = (E >> 7) & 0x1FFFu, Cm0 = E >> 20;
        if (Fq == 0)
        { // (the bucket's slots hold several symbols)
          const uint16_t* Cm = (const uint16_t*)(Tb + TbN);
          while (Cm[Sy + 1] <= Slot)
            ++Sy;
          Cm0 = Cm[Sy];
          Fq = uint32_t(Cm[Sy + 1]) - Cm0;
        }
        *Xn = Fq * (Xs >> RansQ) + Slot - Cm0;
        return Sy;
      };
      for (int Dp = 0; !FA.empty() && !WBad; ++Dp)
      {
        FB.resize(FA.size() * 8 + NLanes);
        size_t NB = 0, NFullN = 0;
        for (size_t R = 0; R < FA.size() && !WBad; R += NLanes)
        {
          const int NLn = int(std::min<size_t>(NLanes, FA.size() - R));
          const bool RUni = WUni || R + size_t(NLn) <= NFullD; // (every lane: a full unit of the one tree)
          const int32_t *FrU = FA.Ud() + R, *FrN = FA.Nd() + R, *FrP = FA.Pd() + R;
          int32_t *FbU = FB.Ud(), *FbN = FB.Nd(), *FbP = FB.Pd();
          const uinfo& I0 = Ui[size_t(FrU[0])];
          bool Uni = true, AllFull = I0.G->Full; // (Uni: every lane's unit has the same tree)
          if (RUni)
            AllFull = true;
          for (int L = 1; L < NLn && Uni && !RUni; ++L)
          {
            const uinfo& I = Ui[size_t(FrU[L])];
            Uni = I.T == I0.T;
            AllFull = AllFull && I.G->Full;
          }
          const uint64_t CyR = CyP();
#if defined(__AVX2__)
          static const bool NoVec = getenv("IDX2V7_NOVEC") && atoi(getenv("IDX2V7_NOVEC")) != 0;
          static const bool LeanOff = getenv("IDX2V7_LEAN") && atoi(getenv("IDX2V7_LEAN")) == 0;
          (void)LeanOff;
          if (Uni && !NoVec)
          { /* every lane: a unit of the same tree (the common case): 4 x 8 lanes in AVX2 registers; a step issues the
            gathers of its 4 vectors first (their latencies overlap), then the renormalizations in lane order, then the
            effects; per lane the existing children (partial units) */
            const tree_desc& T = *I0.T;
            const int Nc = T.NChildren[Dp];
            const bool Leaf = Dp + 1 == T.Height;
            const int Hc = std::min(T.Height - Dp - 1, 3);
            alignas(32) uint32_t CbV[NLanes], PsV[NLanes], StV[NLanes], CnV[NLanes], ExV[NLanes];
            alignas(32) int32_t PcV[8][NLanes];
            const uint32_t FullEx = (1u << Nc) - 1u;
            if (RUni && NLn == NLanes)
            { /* every lane: a full frame of the warp's tree */
              const uint32_t StF = (FullEx & (FullEx - 1u)) == 0 ? 1u : 0u;
              for (int L = 0; L < NLanes; ++L)
              {
                const int Ps = FrP[L];
                CbV[L] = uint32_t(CtxOf(Hc, PsClass(Ps), 0));
                PsV[L] = uint32_t(Ps);
              }
              const __m256i FeV = _mm256_set1_epi32(int(FullEx)), StFV = _mm256_set1_epi32(int(StF)), Z8 = _mm256_setzero_si256();
              for (int V = 0; V < 4; ++V)
              {
                _mm256_store_si256((__m256i*)(ExV + 8 * V), FeV);
                _mm256_store_si256((__m256i*)(StV + 8 * V), StFV);
                _mm256_store_si256((__m256i*)(CnV + 8 * V), Z8);
              }
            }
            else
            for (int L = 0; L < NLanes; ++L)
            {
              if (L < NLn)
              {
                CbV[L] = uint32_t(CtxOf(Hc, PsClass(FrP[L]), 0));
                PsV[L] = uint32_t(FrP[L]);
                const uinfo& I = Ui[size_t(FrU[L])];
                ExV[L] = AllFull || I.G->Full ? FullEx : ExistMask(Ly, *I.G, T, Dp, FrN[L]);
              }
              else
              {
                CbV[L] = 0;
                PsV[L] = 0;
                ExV[L] = 0;
              }
              StV[L] = (ExV[L] & (ExV[L] - 1u)) == 0 ? 1u : 0u; // (the first existing child is the only one: forced)
              CnV[L] = 0;
            }
            const int NV = (NLn + 7) >> 3;
            const uint64_t CyS0 = CyP();
            const __m256i Zero = _mm256_setzero_si256(), One = _mm256_set1_epi32(1), K4095 = _mm256_set1_epi32(4095),
                          K127 = _mm256_set1_epi32(127), K1FFF = _mm256_set1_epi32(0x1FFF), K2 = _mm256_set1_epi32(2),
                          K3 = _mm256_set1_epi32(3), K5 = _mm256_set1_epi32(5), KFF = _mm256_set1_epi32(0xFF),
                          K40 = _mm256_set1_epi32(0x40);
            __m256i Bad8 = Zero;
            bool Lean = Leaf && Nc == 8 && NLn == NLanes && !LeanOff; // (every lane: a full frame of 8 leaves)
            for (int L = 0; L < NLanes && Lean && !RUni; ++L)
              Lean = ExV[L] == 0xFFu;
            if (Lean)
            { /* full leaf frames: no inactive lanes, the last child known by the step */
              alignas(32) uint32_t Ps1V[NLanes];
              for (int L = 0; L < NLanes; ++L)
                Ps1V[L] = PsV[L] + 1u;
              const __m256i KTbS = _mm256_set1_epi32(TbS);
              const __m128i KBs = _mm_cvtsi32_si128(TbB);
              for (int C = 0; C < 8; ++C)
              {
                __m256i Ev[4];
                for (int V = 0; V < 4; ++V)
                {
                  const __m256i Ctx = _mm256_add_epi32(_mm256_load_si256((const __m256i*)(CbV + 8 * V)),
                                                       _mm256_load_si256((const __m256i*)(StV + 8 * V)));
                  const __m256i Ix = _mm256_add_epi32(
                    _mm256_mullo_epi32(Ctx, KTbS),
                    _mm256_srl_epi32(_mm256_and_si256(_mm256_loadu_si256((const __m256i*)(X + 8 * V)), K4095), KBs));
                  Ev[V] = _mm256_i32gather_epi32((const int*)E32, Ix, 4);
                }
                const __m256i NlC = C == 6 ? One : Zero; // (child 7 is the last: forced when none at Ps so far)
                for (int V = 0; V < 4; ++V)
                {
                  const int L0 = 8 * V;
                  const __m256i E = Ev[V], Xv = _mm256_loadu_si256((const __m256i*)(X + L0)), Slot = _mm256_and_si256(Xv, K4095);
                  __m256i Sy = _mm256_and_si256(E, K127);
                  __m256i Fq = _mm256_and_si256(_mm256_srli_epi32(E, 7), K1FFF);
                  __m256i Cm0 = _mm256_srli_epi32(E, 20);
                  const uint32_t Slow = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(Fq, Zero))));
                  ++NVecSteps;
                  if (Slow)
                  {
                    ++NSlowVec;
                    alignas(32) uint32_t SyT[8], FqT[8], CmT[8], SlT[8], CtT[8];
                    _mm256_store_si256((__m256i*)SyT, Sy);
                    _mm256_store_si256((__m256i*)FqT, Fq);
                    _mm256_store_si256((__m256i*)CmT, Cm0);
                    _mm256_store_si256((__m256i*)SlT, Slot);
                    _mm256_store_si256((__m256i*)CtT, _mm256_add_epi32(_mm256_load_si256((const __m256i*)(CbV + L0)),
                                                                       _mm256_load_si256((const __m256i*)(StV + L0))));
                    for (uint32_t M = Slow; M; M &= M - 1)
                    {
                      const int J = __builtin_ctz(M);
                      const uint16_t* Cm = (const uint16_t*)(E32 + size_t(CtT[J]) * size_t(TbS) + TbN);
                      uint32_t Sj = SyT[J];
                      while (Cm[Sj + 1] <= SlT[J])
                        ++Sj;
                      SyT[J] = Sj;
                      CmT[J] = Cm[Sj];
                      FqT[J] = uint32_t(Cm[Sj + 1]) - Cm[Sj];
                    }
                    Sy = _mm256_load_si256((const __m256i*)SyT);
                    Fq = _mm256_load_si256((const __m256i*)FqT);
                    Cm0 = _mm256_load_si256((const __m256i*)CmT);
                  }
                  const __m256i Xn = _mm256_add_epi32(_mm256_mullo_epi32(Fq, _mm256_srli_epi32(Xv, RansQ)),
                                                      _mm256_sub_epi32(Slot, Cm0));
                  const uint32_t Rm =
                    uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_srli_epi32(Xn, 16), Zero))));
                  const __m256i Wv = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(Wp + Ptr)));
                  const __m256i Pw = _mm256_permutevar8x32_epi32(Wv, _mm256_load_si256((const __m256i*)PermLut[Rm]));
                  _mm256_storeu_si256((__m256i*)(X + L0),
                                      _mm256_blendv_epi8(Xn, _mm256_or_si256(_mm256_slli_epi32(Xn, 16), Pw),
                                                         _mm256_load_si256((const __m256i*)MaskLut[Rm])));
                  Ptr += uint32_t(__builtin_popcount(Rm));
                  /* the effects (leaves) */
                  const __m256i Ps8 = _mm256_load_si256((const __m256i*)(PsV + L0));
                  const __m256i Sv = _mm256_srli_epi32(Sy, 1);
                  const __m256i Pc = _mm256_sub_epi32(Ps8, Sv);
                  const __m256i Insig = _mm256_cmpgt_epi32(Zero, Pc);
                  Bad8 = _mm256_or_si256(Bad8, _mm256_cmpgt_epi32(Sv, _mm256_load_si256((const __m256i*)(Ps1V + L0))));
                  const __m256i Pv = _mm256_blendv_epi8(_mm256_add_epi32(_mm256_min_epu32(Sv, K3), One), K5, Insig);
                  const __m256i Cn = _mm256_min_epu32(
                    _mm256_sub_epi32(_mm256_load_si256((const __m256i*)(CnV + L0)), _mm256_cmpeq_epi32(Sv, Zero)), K2);
                  _mm256_store_si256((__m256i*)(CnV + L0), Cn);
                  const __m256i Cs = _mm256_blendv_epi8(_mm256_add_epi32(Cn, One), NlC, _mm256_cmpeq_epi32(Cn, Zero));
                  _mm256_store_si256((__m256i*)(StV + L0), _mm256_add_epi32(_mm256_slli_epi32(Pv, 2), Cs));
                  const __m256i Add = _mm256_and_si256(
                    _mm256_or_si256(K40, _mm256_slli_epi32(_mm256_and_si256(Sy, One), 5)), _mm256_cmpgt_epi32(Pc, Zero));
                  _mm256_store_si256((__m256i*)(PcV[C] + L0), _mm256_blendv_epi8(_mm256_or_si256(Pc, Add), KFF, Insig));
                }
                if (Ptr > NWd)
                {
                  WBad = 1;
                  break;
                }
              }
            }
            else
            for (int C = 0; C < Nc; ++C)
            {
              __m256i Ev[4];
              /* (A) the lookups of the 4 vectors (only their results stay live: the rest is recomputed below) */
              for (int V = 0; V < NV; ++V)
              {
                const int L0 = V * 8;
                const __m256i Ctx = _mm256_add_epi32(_mm256_load_si256((const __m256i*)(CbV + L0)),
                                                     _mm256_load_si256((const __m256i*)(StV + L0)));
                const __m256i Ix = _mm256_add_epi32(
                  _mm256_mullo_epi32(Ctx, _mm256_set1_epi32(TbS)),
                  _mm256_srl_epi32(_mm256_and_si256(_mm256_loadu_si256((const __m256i*)(X + L0)), K4095), _mm_cvtsi32_si128(TbB)));
                if (GatherMode == 0)
                  Ev[V] = _mm256_i32gather_epi32((const int*)E32, Ix, 4);
                else
                { // (8 scalar loads: Zen 2's gather is microcoded)
                  alignas(32) uint32_t Ia[8];
                  _mm256_store_si256((__m256i*)Ia, Ix);
                  Ev[V] = _mm256_setr_epi32(int(E32[Ia[0]]), int(E32[Ia[1]]), int(E32[Ia[2]]), int(E32[Ia[3]]),
                                            int(E32[Ia[4]]), int(E32[Ia[5]]), int(E32[Ia[6]]), int(E32[Ia[7]]));
                }
              }
              /* (B) per vector in lane order: the next states with their renormalization, then (C) the effects */
              for (int V = 0; V < NV; ++V)
              {
                const int L0 = V * 8;
                const __m256i E = Ev[V], Xv = _mm256_loadu_si256((const __m256i*)(X + L0)),
                              Slot = _mm256_and_si256(Xv, K4095);
                const __m256i ActV = _mm256_cmpeq_epi32(
                  _mm256_and_si256(_mm256_srli_epi32(_mm256_load_si256((const __m256i*)(ExV + L0)), C), One), One);
                const uint32_t ActM = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(ActV)));
                __m256i Sy = _mm256_and_si256(E, K127);
                __m256i Fq = _mm256_and_si256(_mm256_srli_epi32(E, 7), K1FFF);
                __m256i Cm0 = _mm256_srli_epi32(E, 20);
                const uint32_t Slow =
                  uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(Fq, Zero)))) & ActM;
                ++NVecSteps;
                if (Slow)
                { // (lanes whose 32 slots hold several symbols)
                  ++NSlowVec;
                  alignas(32) uint32_t SyT[8], FqT[8], CmT[8], SlT[8], CtT[8];
                  _mm256_store_si256((__m256i*)SyT, Sy);
                  _mm256_store_si256((__m256i*)FqT, Fq);
                  _mm256_store_si256((__m256i*)CmT, Cm0);
                  _mm256_store_si256((__m256i*)SlT, Slot);
                  _mm256_store_si256((__m256i*)CtT, _mm256_add_epi32(_mm256_load_si256((const __m256i*)(CbV + L0)),
                                                                     _mm256_load_si256((const __m256i*)(StV + L0))));
                  for (uint32_t M = Slow; M; M &= M - 1)
                  {
                    const int J = __builtin_ctz(M);
                    const uint16_t* Cm = (const uint16_t*)(E32 + size_t(CtT[J]) * size_t(TbS) + TbN);
                    uint32_t Sj = SyT[J];
                    while (Cm[Sj + 1] <= SlT[J])
                      ++Sj;
                    SyT[J] = Sj;
                    CmT[J] = Cm[Sj];
                    FqT[J] = uint32_t(Cm[Sj + 1]) - Cm[Sj];
                  }
                  Sy = _mm256_load_si256((const __m256i*)SyT);
                  Fq = _mm256_load_si256((const __m256i*)FqT);
                  Cm0 = _mm256_load_si256((const __m256i*)CmT);
                }
                const __m256i Xn = _mm256_add_epi32(_mm256_mullo_epi32(Fq, _mm256_srli_epi32(Xv, RansQ)),
                                                    _mm256_sub_epi32(Slot, Cm0));
                const uint32_t Rm =
                  uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_srli_epi32(Xn, 16), Zero)))) &
                  ActM;
                const __m256i Wv = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(Wp + Ptr)));
                const __m256i Pw = _mm256_permutevar8x32_epi32(Wv, _mm256_load_si256((const __m256i*)PermLut[Rm]));
                const __m256i Xr = _mm256_or_si256(_mm256_slli_epi32(Xn, 16), Pw);
                __m256i Xf = _mm256_blendv_epi8(Xn, Xr, _mm256_load_si256((const __m256i*)MaskLut[Rm]));
                if (ActM != 0xFFu)
                  Xf = _mm256_blendv_epi8(Xv, Xf, ActV);
                Ptr += uint32_t(__builtin_popcount(Rm));
                _mm256_storeu_si256((__m256i*)(X + L0), Xf);
                /* the effects */
                const __m256i Ps8 = _mm256_load_si256((const __m256i*)(PsV + L0));
                const __m256i Sv = Leaf ? _mm256_srli_epi32(Sy, 1) : Sy;
                const __m256i Pc = _mm256_sub_epi32(Ps8, Sv);
                const __m256i Insig = _mm256_cmpgt_epi32(Zero, Pc);
                Bad8 = _mm256_or_si256(Bad8, _mm256_and_si256(_mm256_cmpgt_epi32(Sv, _mm256_add_epi32(Ps8, One)), ActV));
                const __m256i Pv = _mm256_blendv_epi8(_mm256_add_epi32(_mm256_min_epu32(Sv, K3), One), K5, Insig);
                const __m256i AtPs = _mm256_cmpeq_epi32(Sv, Zero);
                const __m256i Cn0 = _mm256_load_si256((const __m256i*)(CnV + L0));
                const __m256i Cn = _mm256_min_epu32(_mm256_sub_epi32(Cn0, AtPs), K2);
                /* the next existing child is the last one: Ex >> (C + 1) has one bit */
                const __m256i Rem = _mm256_srli_epi32(_mm256_load_si256((const __m256i*)(ExV + L0)), C + 1);
                const __m256i NlV = _mm256_and_si256(
                  _mm256_andnot_si256(_mm256_cmpeq_epi32(Rem, Zero),
                                      _mm256_cmpeq_epi32(_mm256_and_si256(Rem, _mm256_sub_epi32(Rem, One)), Zero)),
                  One);
                const __m256i Cs = _mm256_blendv_epi8(_mm256_add_epi32(Cn, One), NlV, _mm256_cmpeq_epi32(Cn, Zero));
                const __m256i St = _mm256_add_epi32(_mm256_slli_epi32(Pv, 2), Cs);
                if (ActM == 0xFFu)
                {
                  _mm256_store_si256((__m256i*)(CnV + L0), Cn);
                  _mm256_store_si256((__m256i*)(StV + L0), St);
                }
                else
                {
                  _mm256_store_si256((__m256i*)(CnV + L0), _mm256_blendv_epi8(Cn0, Cn, ActV));
                  _mm256_store_si256((__m256i*)(StV + L0),
                                     _mm256_blendv_epi8(_mm256_load_si256((const __m256i*)(StV + L0)), St, ActV));
                }
                if (Leaf)
                {
                  const __m256i Add = _mm256_and_si256(
                    _mm256_or_si256(K40, _mm256_slli_epi32(_mm256_and_si256(Sy, One), 5)), _mm256_cmpgt_epi32(Pc, Zero));
                  _mm256_store_si256((__m256i*)(PcV[C] + L0),
                                     _mm256_blendv_epi8(_mm256_or_si256(Pc, Add), KFF, _mm256_or_si256(Insig, _mm256_xor_si256(ActV, _mm256_set1_epi32(-1)))));
                }
                else
                  _mm256_store_si256((__m256i*)(PcV[C] + L0), _mm256_blendv_epi8(_mm256_set1_epi32(-1), Pc, ActV));
              }
              if (Ptr > NWd)
              {
                WBad = 1;
                break;
              }
            }
            WBad |= uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(Bad8)) != 0);
            const uint64_t CyS1 = CyP();
            if (Leaf)
            {
              CyLSetup += CyS0 - CyR;
              CyLSteps += CyS1 - CyS0;
            }
            if (Leaf && Nc == 8 && T.D[0] == 16 && T.D[1] == 16 && T.D[2] == 16)
              { /* 16^3 (leaves in Morton order): the 8 leaves of a node form a 2 x 2 x 2 block: 4 pairs of bytes */
                static const uint16_t* MortR = [] {
                  uint16_t* M = new uint16_t[512];
                  for (int J = 0; J < 512; ++J)
                  {
                    int X = 0, Y = 0, Z = 0;
                    for (int B = 0; B < 3; ++B)
                    {
                      X |= ((J >> (3 * B)) & 1) << B;
                      Y |= ((J >> (3 * B + 1)) & 1) << B;
                      Z |= ((J >> (3 * B + 2)) & 1) << B;
                    }
                    M[J] = uint16_t(2 * X + 16 * (2 * Y + 16 * 2 * Z));
                  }
                  return M;
                }();
                /* the 8 x 32 leaf bytes transposed: per lane its 8 children in one word (bytes, children in order) */
                alignas(32) uint64_t LB8[NLanes];
                const __m128i Tr4 = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                const __m256i Tr4x2 = _mm256_broadcastsi128_si256(Tr4);
                for (int V = 0; V < 4; ++V)
                {
                  auto Ld = [&](int C) { return _mm256_load_si256((const __m256i*)(PcV[C] + 8 * V)); };
                  const __m256i B0123 = _mm256_packus_epi16(_mm256_packs_epi32(Ld(0), Ld(1)), _mm256_packs_epi32(Ld(2), Ld(3)));
                  const __m256i B4567 = _mm256_packus_epi16(_mm256_packs_epi32(Ld(4), Ld(5)), _mm256_packs_epi32(Ld(6), Ld(7)));
                  const __m256i T0 = _mm256_shuffle_epi8(B0123, Tr4x2), T1 = _mm256_shuffle_epi8(B4567, Tr4x2);
                  const __m256i U0 = _mm256_unpacklo_epi32(T0, T1), U1 = _mm256_unpackhi_epi32(T0, T1);
                  _mm256_store_si256((__m256i*)(LB8 + 8 * V), _mm256_permute2x128_si256(U0, U1, 0x20));
                  _mm256_store_si256((__m256i*)(LB8 + 8 * V + 4), _mm256_permute2x128_si256(U0, U1, 0x31));
                }
                for (int L = 0; L < NLn; ++L)
                {
                  uint8_t* Lb = LeafB.data() + Ui[size_t(FrU[L])].LeafOff + MortR[FrN[L]];
                  const uint64_t Bv = LB8[L];
                  memcpy(Lb, &Bv, 2);
                  memcpy(Lb + 16, (const uint8_t*)&Bv + 2, 2);
                  memcpy(Lb + 256, (const uint8_t*)&Bv + 4, 2);
                  memcpy(Lb + 272, (const uint8_t*)&Bv + 6, 2);
                }
              }
              else if (Leaf)
              for (int L = 0; L < NLn; ++L)
              { // (the leaf bytes to their raster places; nonexistent children: 0xFF, as the buffer's fill)
                uint8_t* Lb = LeafB.data() + Ui[size_t(FrU[L])].LeafOff;
                const uint16_t* Lr = Ui[size_t(FrU[L])].LeafR + size_t(FrN[L]) * size_t(Nc);
                for (int C = 0; C < Nc; ++C)
                  Lb[Lr[C]] = uint8_t(PcV[C][L]);
              }
            else if (Nc == 8 && !PushOff)
            { /* per lane its 8 children (an 8 x 8 transpose of the planes), the significant ones compressed by a
              permutation table into the next lists */
              for (int V = 0; V < 4 && V * 8 < NLn; ++V)
              {
                __m256i Q[8];
                for (int C = 0; C < 8; ++C)
                  Q[C] = _mm256_load_si256((const __m256i*)(PcV[C] + 8 * V));
                const __m256i T0 = _mm256_unpacklo_epi32(Q[0], Q[1]), T1 = _mm256_unpackhi_epi32(Q[0], Q[1]);
                const __m256i T2 = _mm256_unpacklo_epi32(Q[2], Q[3]), T3 = _mm256_unpackhi_epi32(Q[2], Q[3]);
                const __m256i T4 = _mm256_unpacklo_epi32(Q[4], Q[5]), T5 = _mm256_unpackhi_epi32(Q[4], Q[5]);
                const __m256i T6 = _mm256_unpacklo_epi32(Q[6], Q[7]), T7 = _mm256_unpackhi_epi32(Q[6], Q[7]);
                const __m256i S0 = _mm256_unpacklo_epi64(T0, T2), S1 = _mm256_unpackhi_epi64(T0, T2);
                const __m256i S2 = _mm256_unpacklo_epi64(T1, T3), S3 = _mm256_unpackhi_epi64(T1, T3);
                const __m256i S4 = _mm256_unpacklo_epi64(T4, T6), S5 = _mm256_unpackhi_epi64(T4, T6);
                const __m256i S6 = _mm256_unpacklo_epi64(T5, T7), S7 = _mm256_unpackhi_epi64(T5, T7);
                __m256i Lc[8]; // (lane 8 V + j: its children 0..7)
                Lc[0] = _mm256_permute2x128_si256(S0, S4, 0x20);
                Lc[1] = _mm256_permute2x128_si256(S1, S5, 0x20);
                Lc[2] = _mm256_permute2x128_si256(S2, S6, 0x20);
                Lc[3] = _mm256_permute2x128_si256(S3, S7, 0x20);
                Lc[4] = _mm256_permute2x128_si256(S0, S4, 0x31);
                Lc[5] = _mm256_permute2x128_si256(S1, S5, 0x31);
                Lc[6] = _mm256_permute2x128_si256(S2, S6, 0x31);
                Lc[7] = _mm256_permute2x128_si256(S3, S7, 0x31);
                const __m256i Iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), Neg1 = _mm256_set1_epi32(-1);
                for (int J = 0; J < 8 && 8 * V + J < NLn; ++J)
                {
                  const int L = 8 * V + J;
                  const uint32_t M = uint32_t(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(Lc[J], Neg1))));
                  const __m256i Pm = _mm256_load_si256((const __m256i*)CompLut[M]);
                  _mm256_storeu_si256((__m256i*)(FbU + NB), _mm256_set1_epi32(FrU[L]));
                  _mm256_storeu_si256((__m256i*)(FbN + NB),
                                      _mm256_permutevar8x32_epi32(_mm256_add_epi32(_mm256_set1_epi32(FrN[L] * 8), Iota), Pm));
                  _mm256_storeu_si256((__m256i*)(FbP + NB), _mm256_permutevar8x32_epi32(Lc[J], Pm));
                  NB += size_t(__builtin_popcount(M));
                  if (R + size_t(L) + 1 == NFullD)
                    NFullN = NB;
                }
              }
            }
            else
              for (int L = 0; L < NLn; ++L)
              {
                for (int C = 0; C < Nc; ++C)
                {
                  const int32_t Pc = PcV[C][L];
                  FbU[NB] = FrU[L];
                  FbN[NB] = FrN[L] * Nc + C;
                  FbP[NB] = Pc;
                  NB += Pc >= 0;
                }
                if (R + size_t(L) + 1 == NFullD)
                  NFullN = NB;
              }
            (Leaf ? CyLeaf : CyInner) += CyP() - CyR;
            (Leaf ? NLeafS : NInnerS) += uint64_t(NLn) * uint64_t(Nc);
            continue;
          }
#endif
          /* the general case: per lane its tree, its existing children */
          uint32_t SyA[NLanes], XnA[NLanes];
          uint8_t St[NLanes], Cn[NLanes];
          int8_t Pk[NLanes][8];
          uint32_t Ex[NLanes];
          int Nc[NLanes], Cb[NLanes];
          const uint16_t* EfL[NLanes];
          bool Lf[NLanes];
          uint8_t* LfB[NLanes];
          const uint16_t* LfR[NLanes];
          uint32_t AllEx = 0, AnyInner = 0;
          for (int L = 0; L < NLn; ++L)
          {
            const uinfo& I = Ui[size_t(FrU[L])];
            const tree_desc& T = *I.T;
            const int N = T.NChildren[Dp];
            Nc[L] = N;
            Ex[L] = I.G->Full ? (1u << N) - 1u : ExistMask(Ly, *I.G, T, Dp, FrN[L]);
            AllEx |= Ex[L];
            Lf[L] = Dp + 1 == T.Height;
            AnyInner |= !Lf[L];
            Cb[L] = CtxOf(std::min(T.Height - Dp - 1, 3), PsClass(FrP[L]), 0);
            EfL[L] = (Lf[L] ? Ef.Leaf : Ef.Inner) + FrP[L] * 128;
            LfB[L] = LeafB.data() + I.LeafOff;
            LfR[L] = I.LeafR + size_t(FrN[L]) * size_t(N);
            St[L] = CsT[0][(Ex[L] & (Ex[L] - 1u)) == 0]; // (the first existing child may be the only one)
            Cn[L] = 0;
            memset(Pk[L], -1, 8);
          }
          for (int C = 0; (AllEx >> C) && !WBad; ++C)
          {
            uint32_t Act = 0;
            for (int L = 0; L < NLn; ++L)
              Act |= ((Ex[L] >> C) & 1u) << L;
            for (uint32_t M = Act; M; M &= M - 1)
            {
              const int L = __builtin_ctz(M);
              SyA[L] = DecSym(Cb[L] + St[L], X[L], &XnA[L]);
            }
            for (uint32_t M = Act; M; M &= M - 1)
            {
              const int L = __builtin_ctz(M);
              const uint32_t Xn = XnA[L], Rn = Xn < RansL;
              X[L] = (Xn << (16 * Rn)) | (uint32_t(Wp[Ptr < NWd ? Ptr : NWd]) & (0u - Rn));
              Ptr += Rn;
            }
            uint32_t Bt = 0;
            for (uint32_t M = Act; M; M &= M - 1)
            {
              const int L = __builtin_ctz(M);
              const uint32_t Tf = EfL[L][SyA[L]];
              if (Lf[L])
                LfB[L][LfR[L][C]] = uint8_t(Tf);
              else
                Pk[L][C] = int8_t(uint8_t(Tf));
              Bt |= Tf;
              const uint32_t Cq = Cn[L] + ((Tf >> 11) & 1u);
              Cn[L] = uint8_t(Cq > 2 ? 2 : Cq);
              const uint32_t Rem = Ex[L] >> (C + 1); // (the next existing child is the last one: Rem has one bit)
              St[L] = uint8_t(((Tf >> 8) & 7u) * 4 + CsT[Cn[L]][Rem && !(Rem & (Rem - 1u))]);
            }
            WBad |= ((Bt >> 12) & 1u) | uint32_t(Ptr > NWd);
          }
          if (AnyInner)
            for (int L = 0; L < NLn; ++L)
            {
              if (!Lf[L])
                for (int C = 0; C < Nc[L]; ++C)
                {
                  FbU[NB] = FrU[L];
                  FbN[NB] = FrN[L] * Nc[L] + C;
                  FbP[NB] = Pk[L][C];
                  NB += Pk[L][C] >= 0;
                }
              if (R + size_t(L) + 1 == NFullD)
                NFullN = NB;
            }
          CyGen += CyP() - CyR;
          NGenS += uint64_t(NLn) * 8;
        }
        FB.resize(NB);
        std::swap(FA, FB);
        NFullD = NFullN;
      }
      if (WBad || Ptr > NWd)
      {
        Bad = 1;
        continue;
      }
      const uint64_t Cy1 = CyP();
      CySym += Cy1 - Cy0;
      NSlowAll += NSlowVec;
      NGenS += NVecSteps * 0; // (kept)
      NVecAll += NVecSteps;
      /* the tails: the carried bytes from the final states, then the stored ones */
      const uint32_t TB = TailB[size_t(W)], Cb = std::min<uint32_t>(TB, CarryBytes);
      Tails.resize(size_t(std::max<uint32_t>(TB, CarryBytes)) + 64);
      memset(Tails.data(), 0, Tails.size());
      for (int L = 0; L < NLanes; ++L)
        PutRun(Tails.data(), uint64_t(L) * 31, X[L] & 0x7FFFFFFFu, 31);
      if (TB > Cb)
        memcpy(Tails.data() + Cb, In + Hd.PayloadOffset + PayOff[size_t(W)], TB - Cb);
      memset(Tails.data() + TB, 0, Tails.size() - TB);
      /* the units, in raster order: values to their places */
      const uint8_t* Tp = Tails.data();
      const leaf_tab& Lt = LeafTab();
      uint64_t NRowVec = 0, NRowScal = 0;
      const bool WarpSafe = Ly.BStart[size_t(U0)] && (U1 >= NU || Ly.BStart[size_t(U1)]); // (its bricks whole)
      alignas(32) Real Wr[1024];
      uint64_t Pr = 0;
#if defined(__AVX2__)
      if (BrickPath)
      {
        const int* BD = Ly.Plan.Desc.BrickD;
        const int Tx = D.Axes & 1, Ty = (D.Axes >> 1) & 1, Tz = (D.Axes >> 2) & 1;
        const int SB0 = BD[0] >> Tx, SB1 = BD[1] >> Ty, SB2 = BD[2] >> Tz;
        const int64_t BlkN = int64_t(SB0) * SB1 * SB2;
        BrickBuf.resize(size_t(BlkN) * 8 + 16);
        float* Blk = (float*)(((uintptr_t)BrickBuf.data() + 31) & ~uintptr_t(31));
        const int64_t RowY = LD[0], RowZ = int64_t(LD[0]) * LD[1];
        const __m256i Zero = _mm256_setzero_si256(), One = _mm256_set1_epi32(1), K31 = _mm256_set1_epi32(31),
                      KFF = _mm256_set1_epi32(0xFF);
        const __m256 BiasV = _mm256_set1_ps(float(Bias)), Two31 = _mm256_set1_ps(2147483648.0f);
        static const bool Rows16Off = getenv("IDX2V7_ROWS16") && atoi(getenv("IDX2V7_ROWS16")) == 0;
        static const bool PairOff = getenv("IDX2V7_PAIRS") && atoi(getenv("IDX2V7_PAIRS")) == 0;
        /* column order: a column of bricks assembled in a buffer (BD[0] x BD[1] x the level's planes), its separable Z
        lifted there, then written to the level array */
        static const bool ColDbg = getenv("IDX2V7_COLDBG") && atoi(getenv("IDX2V7_COLDBG")) != 0;
        const bool Cols3 = Col3D && D.Levels[Lev].Passes == 1;
        const bool Cols = (PerLevelZ && !ColDbg && D.Levels[Lev].Passes == 1) || Cols3; // (COLDBG=1: per level, not in columns)
        static const int ColLanes = getenv("IDX2V7_COLLANES") ? atoi(getenv("IDX2V7_COLLANES")) : 256;
        const int64_t CRow = BD[0], CPl = int64_t(BD[0]) * BD[1];
        if (Cols && ColBuf.size() < size_t(CPl) * size_t(LD[2]) + 16)
          ColBuf.resize(size_t(CPl) * size_t(LD[2]) + 16);
        float* CB = Cols ? ColBuf.data() : nullptr;
        /* split column layout (separable Z in columns, 32 x 32 bricks, the column full in x and y): a plane of the column
        buffer = per row pair 2j, 2j + 1: the even row's odd-x values (16), the odd row (32), at 48 j; then the even rows'
        even-x values (the LL positions: zeros, replaced by the next level during the XY lifting) at 768 + 16 j: the
        column's Z skips them (IDX2V7_SPLITCOL=0: off) */
        static const bool SplitOff = getenv("IDX2V7_SPLITCOL") && atoi(getenv("IDX2V7_SPLITCOL")) == 0;
        const bool SplitOK = Cols && !Cols3 && !SplitOff && Tx && Ty && BD[0] == 32 && BD[1] == 32;
        const uint8_t* EmL = EmptyM[size_t(Lev)].empty() || Cols3 || (Cols && !PerLevelZ) ? nullptr : EmptyM[size_t(Lev)].data();
        const std::array<int, 3>& NbL = NBv[size_t(Lev)];
        for (int Ub = 0; Ub < NWu; Ub += NSubL)
        {
          const unit_geo& Gb = *Ui[size_t(Ub)].G;
          if (EmL && EmL[(size_t(Gb.O[2] / BD[2]) * size_t(NbL[1]) + size_t(Gb.O[1] / BD[1])) * size_t(NbL[0]) + size_t(Gb.O[0] / BD[0])])
          { /* an empty brick (column order: an empty column, skipped whole): zero-filled by the lifting */
            if (Cols)
            {
              int Un = Ub + NSubL;
              while (Un < NWu && !Ly.CStart[size_t(U0 + Un)])
                Un += NSubL;
              Ub = Un - NSubL;
            }
            continue;
          }
          const int V0x = std::min(BD[0], LD[0] - Gb.O[0]), V0y = std::min(BD[1], LD[1] - Gb.O[1]),
                    V0z = std::min(BD[2], LD[2] - Gb.O[2]);
          const bool Split = SplitOK && V0x == 32 && V0y == 32;
          /* (the brick's rows of the level array prefetched for writing before its values are computed: their reads for
          ownership overlap; from IDX2V7_DSTPF threads, 4: +5% at 16 threads, -2% at 1) */
          static const int DstPf = getenv("IDX2V7_DSTPF") ? atoi(getenv("IDX2V7_DSTPF")) : 4;
          if (DstPf > 0 && NT >= DstPf && !Cols)
          { // (the brick's rows of the level array, for writing: their lines arrive while its values are computed)
            for (int Z = 0; Z < V0z; ++Z)
              for (int Y = 0; Y < V0y; ++Y)
              {
                const char* Dr = (const char*)((float*)LA + (int64_t(Gb.O[2]) + Z) * RowZ + (int64_t(Gb.O[1]) + Y) * RowY + Gb.O[0]);
                for (int B8 = 0; B8 < V0x * 4; B8 += 64)
                  __builtin_prefetch(Dr + B8, 1, 3);
              }
          }
          /* full bricks of 16-wide units with magnitudes below 2^31: the x-low / x-high units of each (y, z) parity
          decoded row by row together (their tails' starts from the leaf bytes), interleaved in registers, stored to
          the level array (or the column buffer): no brick buffer */
          bool PairDone = false;
          if (!PairOff && Tx && SB0 == 16 && V0x == BD[0] && V0y == BD[1] && V0z == BD[2] && NSubL <= 8)
          {
            int USb[8];
            uint64_t PrU[8];
            bool Ok = true;
            uint64_t P = Pr;
            for (int K = 0; K < 8; ++K)
              USb[K] = -1;
            for (int U = Ub; U < Ub + NSubL && Ok; ++U)
            {
              const uinfo& I = Ui[size_t(U)];
              const unit_geo& G = *I.G;
              const tree_desc& T = *I.T;
              const subband_desc& S = Ly.Plan.Subbands[size_t(Ly.Plan.Chunks[size_t(G.Chunk)].Sub)];
              const int E = Exps[size_t(U0 + U)];
              Ok = G.Full && G.SbV[0] == 16 && G.SbV[1] == SB1 && G.SbV[2] == SB2 && E <= 31 &&
                   (E == 0 || (T.Height >= 1 && T.D[0] == 16 && T.D[1] == SB1 && T.D[2] == SB2));
              const int Sb = (S.From[0] & Tx) | ((S.From[1] & Ty) << 1) | ((S.From[2] & Tz) << 2);
              USb[Sb] = U;
              PrU[Sb] = P;
              if (Ok && E)
                P += LeafTailBits(LeafB.data() + I.LeafOff, 16 * SB1 * SB2);
            }
            if (Ok)
            {
              float* DBaseP = Cols ? CB : (float*)LA + int64_t(Gb.O[1]) * RowY + Gb.O[0];
              /* (IDX2V7_VALNT=1, from IDX2V7_VALNTT threads (8): the brick's rows by streaming stores when 64-byte
              aligned, to the level array) */
              static const int ValNTEnv = getenv("IDX2V7_VALNT") ? atoi(getenv("IDX2V7_VALNT")) : 0;
              static const int ValNTT = getenv("IDX2V7_VALNTT") ? atoi(getenv("IDX2V7_VALNTT")) : 8;
              const bool ValNT = ValNTEnv && !Cols && NT >= ValNTT && !((uintptr_t)DBaseP & 63) && !(RowY & 15) && !(RowZ & 15);
              const int64_t PRowY = Cols ? CRow : RowY, PRowZ = Cols ? CPl : RowZ;
              const __m256 Zv = _mm256_setzero_ps();
              for (int Sp = 0; Sp < 8; Sp += 2) // (Sp: the y, z parity bits of the pair, x bit 0)
              {
                const int UA = USb[Sp], UB = USb[Sp | 1];
                if (UA < 0 && UB < 0)
                  continue;
                const int Sy = (Sp >> 1) & 1, Sz = (Sp >> 2) & 1;
                struct side
                {
                  bool On = false;
                  const uint8_t* L = nullptr;
                  const Real *RWy = nullptr, *RWz = nullptr;
                  int Py0 = 0, Pz0 = 0, Sy = 1, Sz = 1;
                  __m256 W0, W1;
                  uint64_t Pr = 0;
                } A, Bq;
                auto Init = [&](side& X, int U, int SbX) {
                  if (U < 0 || !Exps[size_t(U0 + U)])
                    return;
                  const uinfo& I = Ui[size_t(U)];
                  const unit_geo& G = *I.G;
                  const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
                  const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
                  const Real* RWx = RW.data() + Cd.WBase[0];
                  alignas(32) float Wx[16];
                  for (int Xx = 0; Xx < 16; ++Xx)
                    Wx[Xx] = float(RWx[G.O[0] + S.From[0] + Xx * S.Strd[0]] * ScaleC);
                  X.On = true;
                  X.L = LeafB.data() + I.LeafOff;
                  X.RWy = RW.data() + Cd.WBase[1];
                  X.RWz = RW.data() + Cd.WBase[2];
                  X.Py0 = G.O[1] + S.From[1];
                  X.Pz0 = G.O[2] + S.From[2];
                  X.Sy = S.Strd[1];
                  X.Sz = S.Strd[2];
                  X.W0 = _mm256_load_ps(Wx);
                  X.W1 = _mm256_load_ps(Wx + 8);
                  X.Pr = PrU[SbX];
                };
                Init(A, UA, Sp);
                Init(Bq, UB, Sp | 1);
                const bool LLA = UA < 0 && Sp == 0 && LN; // (the low pass: the next level's reconstruction)
                /* (the level array's rows of the next plane of the pass prefetched for writing while this plane is
                decoded: the writes' reads for ownership overlap; IDX2V7_VALPF=0: off) */
                static const int ValPf = getenv("IDX2V7_VALPF") ? atoi(getenv("IDX2V7_VALPF")) : 0;
                auto PfPlane = [&](int Zu2) {
                  const int Zb2 = Tz ? 2 * Zu2 + Sz : Zu2;
                  for (int Yu = 0; Yu < SB1; ++Yu)
                  {
                    const char* Q = (const char*)(DBaseP + (int64_t(Gb.O[2]) + Zb2) * PRowZ + int64_t(Ty ? 2 * Yu + Sy : Yu) * PRowY);
                    __builtin_prefetch(Q, 1, 3);
                    __builtin_prefetch(Q + 64, 1, 3);
                    if ((uintptr_t)Q & 63)
                      __builtin_prefetch(Q + 127, 1, 3);
                  }
                };
                const bool DoPf = ValPf && !Cols;
                if (DoPf)
                  PfPlane(0);
                for (int Zu = 0; Zu < SB2; ++Zu)
                {
                  const int Zb = Tz ? 2 * Zu + Sz : Zu;
                  if (DoPf && Zu + 1 < SB2)
                    PfPlane(Zu + 1);
                  for (int Yu = 0; Yu < SB1; ++Yu)
                  {
                    const int Yb = Ty ? 2 * Yu + Sy : Yu;
                    __m256 A0 = Zv, A1 = Zv, B0 = Zv, B1 = Zv;
                    if (LLA)
                    {
                      const float* Lr = (const float*)LN + ((int64_t(Gb.O[2] >> Tz) + Zu) * LDN[1] + (Gb.O[1] >> Ty) + Yu) * LDN[0] +
                                        (Gb.O[0] >> Tx);
                      A0 = _mm256_loadu_ps(Lr);
                      A1 = _mm256_loadu_ps(Lr + 8);
                    }
                    else if (A.On)
                    {
                      const __m256 Fv = _mm256_set1_ps(float(A.RWy[A.Py0 + Yu * A.Sy] * A.RWz[A.Pz0 + Zu * A.Sz]));
                      const uint8_t* Lr = A.L + (size_t(Zu) * SB1 + Yu) * 16;
                      A0 = Vals8(Lr, _mm256_mul_ps(A.W0, Fv), A.Pr, Tp, BiasV);
                      A1 = Vals8(Lr + 8, _mm256_mul_ps(A.W1, Fv), A.Pr, Tp, BiasV);
                    }
                    if (Bq.On)
                    {
                      const __m256 Fv = _mm256_set1_ps(float(Bq.RWy[Bq.Py0 + Yu * Bq.Sy] * Bq.RWz[Bq.Pz0 + Zu * Bq.Sz]));
                      const uint8_t* Lr = Bq.L + (size_t(Zu) * SB1 + Yu) * 16;
                      B0 = Vals8(Lr, _mm256_mul_ps(Bq.W0, Fv), Bq.Pr, Tp, BiasV);
                      B1 = Vals8(Lr + 8, _mm256_mul_ps(Bq.W1, Fv), Bq.Pr, Tp, BiasV);
                    }
                    if (Split && !Sy)
                    { // (an even row of a split column: the odd-x values (B), the even-x ones (A) to the LL block)
                      float* Pl = CB + (int64_t(Gb.O[2]) + Zb) * CPl;
                      _mm256_storeu_ps(Pl + 48 * (Yb >> 1), B0);
                      _mm256_storeu_ps(Pl + 48 * (Yb >> 1) + 8, B1);
                      _mm256_storeu_ps(Pl + 768 + 16 * (Yb >> 1), A0);
                      _mm256_storeu_ps(Pl + 768 + 16 * (Yb >> 1) + 8, A1);
                      continue;
                    }
                    float* Dst = Split ? CB + (int64_t(Gb.O[2]) + Zb) * CPl + 48 * (Yb >> 1) + 16
                                       : DBaseP + (int64_t(Gb.O[2]) + Zb) * PRowZ + int64_t(Yb) * PRowY;
                    const __m256 L0 = _mm256_unpacklo_ps(A0, B0), H0 = _mm256_unpackhi_ps(A0, B0);
                    const __m256 L1 = _mm256_unpacklo_ps(A1, B1), H1 = _mm256_unpackhi_ps(A1, B1);
                    if (ValNT)
                    { // (streaming: the row's two lines written whole, no read for ownership)
                      _mm256_stream_ps(Dst, _mm256_permute2f128_ps(L0, H0, 0x20));
                      _mm256_stream_ps(Dst + 8, _mm256_permute2f128_ps(L0, H0, 0x31));
                      _mm256_stream_ps(Dst + 16, _mm256_permute2f128_ps(L1, H1, 0x20));
                      _mm256_stream_ps(Dst + 24, _mm256_permute2f128_ps(L1, H1, 0x31));
                    }
                    else
                    {
                      _mm256_storeu_ps(Dst, _mm256_permute2f128_ps(L0, H0, 0x20));
                      _mm256_storeu_ps(Dst + 8, _mm256_permute2f128_ps(L0, H0, 0x31));
                      _mm256_storeu_ps(Dst + 16, _mm256_permute2f128_ps(L1, H1, 0x20));
                      _mm256_storeu_ps(Dst + 24, _mm256_permute2f128_ps(L1, H1, 0x31));
                    }
                  }
                }
                NRowVec += uint64_t(SB1) * SB2 * ((A.On ? 1 : 0) + (Bq.On ? 1 : 0));
              }
              Pr = P;
              PairDone = true;
            }
          }
          if (!PairDone)
          {
          for (int U = Ub; U < Ub + NSubL; ++U)
          {
            const uinfo& I = Ui[size_t(U)];
            const unit_geo& G = *I.G;
            const tree_desc& T = *I.T;
            const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
            const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
            const int Sb = (S.From[0] & Tx) | ((S.From[1] & Ty) << 1) | ((S.From[2] & Tz) << 2);
            float* B = Blk + Sb * BlkN;
            const int E = Exps[size_t(U0 + U)];
            const int Nx = G.SbV[0];
            if (!E)
            { // (a block of rows of SB0: one fill when the unit spans whole rows)
              if (Nx == SB0 && G.SbV[1] == SB1)
                memset(B, 0, size_t(SB0) * SB1 * size_t(G.SbV[2]) * 4);
              else
                for (int Z = 0; Z < G.SbV[2]; ++Z)
                  for (int Y = 0; Y < G.SbV[1]; ++Y)
                    memset(B + (int64_t(Z) * SB1 + Y) * SB0, 0, size_t(Nx) * 4);
              continue;
            }
            const Real* RWx = RW.data() + Cd.WBase[0];
            const Real* RWy = RW.data() + Cd.WBase[1];
            const Real* RWz = RW.data() + Cd.WBase[2];
            const int Px0 = G.O[0] + S.From[0];
            if (T.Height == 0)
            {
              const int Pl = E - 1;
              const uint32_t Rr = GetRun(Tp, Pr, 1 + Pl);
              Pr += uint64_t(1 + Pl);
              const uint32_t Mg = (1u << Pl) | ((Rr >> 1) & ((1u << Pl) - 1u));
              const float Vv = (float(Mg) + float(Bias)) *
                               float(RWx[Px0] * RWy[G.O[1] + S.From[1]] * RWz[G.O[2] + S.From[2]] * ScaleC);
              B[0] = (Rr & 1u) ? -Vv : Vv;
              continue;
            }
            for (int Xx = 0; Xx < Nx; ++Xx)
              Wr[Xx] = RWx[Px0 + Xx * S.Strd[0]] * ScaleC;
            /* (IDX2V7_VECPART=1: rows of any width in vectors of 8, a partial last vector with 0xFF (no bits) past the
            row and a masked store: 5% slower on Hurricane's 10-wide edge rows than one value at a time) */
            static const bool VecPart = getenv("IDX2V7_VECPART") && atoi(getenv("IDX2V7_VECPART")) != 0;
            const bool Vec = (Nx & 7) == 0 || VecPart;
            if (Nx == 16 && T.D[0] == 16 && E <= 31 && !Rows16Off)
            { /* rows of 16 leaves, magnitudes below 2^31 (signed conversion): one loop over the unit's rows */
              const __m256 Wx0 = _mm256_load_ps((const float*)Wr), Wx1 = _mm256_load_ps((const float*)Wr + 8);
              const __m256i K2v = _mm256_set1_epi32(2), K32 = _mm256_set1_epi32(32), KM1 = _mm256_set1_epi32(-1);
              auto Vals8 = [&](const uint8_t* L8, __m256 Wv) -> __m256 {
                const __m256i Bb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)L8));
                const __m256i Sig = _mm256_xor_si256(_mm256_cmpeq_epi32(Bb, KFF), KM1);
                const __m256i Pl = _mm256_and_si256(Bb, K31);
                const __m256i Jr = _mm256_and_si256(_mm256_srli_epi32(Bb, 6), One);
                const __m256i Rb = _mm256_and_si256(_mm256_srli_epi32(Bb, 5), One); // (set only with Jr)
                const __m256i Wd = _mm256_and_si256(_mm256_add_epi32(_mm256_sub_epi32(Pl, Jr), One), Sig);
                __m256i Sm = _mm256_add_epi32(Wd, _mm256_slli_si256(Wd, 4));
                Sm = _mm256_add_epi32(Sm, _mm256_slli_si256(Sm, 8));
                Sm = _mm256_add_epi32(Sm, _mm256_blend_epi32(Zero, _mm256_permutevar8x32_epi32(Sm, _mm256_set1_epi32(3)), 0xF0));
                const __m256i Off = _mm256_add_epi32(_mm256_sub_epi32(Sm, Wd), _mm256_set1_epi32(int(Pr & 7)));
                const uint8_t* Wb = Tp + (Pr >> 3);
                const __m256i W0 = _mm256_loadu_si256((const __m256i*)Wb), W1 = _mm256_loadu_si256((const __m256i*)(Wb + 4));
                const __m256i Dw = _mm256_srli_epi32(Off, 5), Sh = _mm256_and_si256(Off, K31);
                __m256i Val = _mm256_or_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(W0, Dw), Sh),
                                              _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(W1, Dw), _mm256_sub_epi32(K32, Sh)));
                Val = _mm256_and_si256(Val, _mm256_sub_epi32(_mm256_sllv_epi32(One, Wd), One));
                Pr += uint32_t(_mm256_extract_epi32(Sm, 7));
                /* the magnitude: (2 + r) << Pl >> 1 (Pl = 0: 1), then the bits below r */
                const __m256i Mg = _mm256_or_si256(_mm256_srli_epi32(_mm256_sllv_epi32(_mm256_add_epi32(K2v, Rb), Pl), 1),
                                                   _mm256_srli_epi32(Val, 1));
                const __m256 F = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(Mg), BiasV), Wv);
                return _mm256_castsi256_ps(_mm256_and_si256(
                  _mm256_xor_si256(_mm256_castps_si256(F), _mm256_slli_epi32(_mm256_and_si256(Val, One), 31)), Sig));
              };
              const uint8_t* Lb = LeafB.data() + I.LeafOff;
              for (int Z = 0; Z < G.SbV[2]; ++Z)
              {
                const Real Wz = RWz[G.O[2] + S.From[2] + Z * S.Strd[2]];
                const Real* Wyp = RWy + G.O[1] + S.From[1];
                float* Row = B + int64_t(Z) * SB1 * SB0;
                const uint8_t* Lz = Lb + size_t(Z) * T.D[1] * 16;
                for (int Y = 0; Y < G.SbV[1]; ++Y, Row += SB0, Lz += 16)
                {
                  const __m256 FyzV = _mm256_set1_ps(float(Wyp[Y * S.Strd[1]] * Wz));
                  const __m256 A0 = Vals8(Lz, _mm256_mul_ps(Wx0, FyzV));
                  const __m256 A1 = Vals8(Lz + 8, _mm256_mul_ps(Wx1, FyzV));
                  _mm256_storeu_ps(Row, A0);
                  _mm256_storeu_ps(Row + 8, A1);
                }
              }
              NRowVec += uint64_t(G.SbV[1]) * G.SbV[2];
              continue;
            }
            for (int Z = 0; Z < G.SbV[2]; ++Z)
            {
              const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
              for (int Y = 0; Y < G.SbV[1]; ++Y)
              {
                const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
                float* Row = B + (int64_t(Z) * SB1 + Y) * SB0;
                const float Fyz = float(RWy[Py] * RWz[Pz]);
                const uint8_t* Lb = LeafB.data() + I.LeafOff + (size_t(Z) * T.D[1] + Y) * T.D[0];
                if (Vec)
                {
                  ++NRowVec;
                  const __m256 FyzV = _mm256_set1_ps(Fyz);
                  for (int X0 = 0; X0 < Nx; X0 += 8)
                  {
                    const int Rn = std::min(8, Nx - X0);
                    const __m256i InRow = _mm256_cmpgt_epi32(_mm256_set1_epi32(Rn), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                    const __m256i Bb = _mm256_blendv_epi8(KFF, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(Lb + X0))), InRow);
                    const __m256i Sig = _mm256_xor_si256(_mm256_cmpeq_epi32(Bb, KFF), _mm256_set1_epi32(-1));
                    const __m256i Pl = _mm256_and_si256(Bb, K31);
                    const __m256i Jr = _mm256_and_si256(_mm256_srli_epi32(Bb, 6), One);
                    const __m256i JrB = _mm256_and_si256(_mm256_srli_epi32(Bb, 5), One);
                    const __m256i Eb = _mm256_sub_epi32(Pl, Jr);
                    const __m256i Wd = _mm256_and_si256(_mm256_add_epi32(Eb, One), Sig);
                    __m256i Sm = _mm256_add_epi32(Wd, _mm256_slli_si256(Wd, 4));
                    Sm = _mm256_add_epi32(Sm, _mm256_slli_si256(Sm, 8));
                    Sm = _mm256_add_epi32(
                      Sm, _mm256_blend_epi32(Zero, _mm256_permutevar8x32_epi32(Sm, _mm256_set1_epi32(3)), 0xF0));
                    const __m256i Off = _mm256_add_epi32(_mm256_sub_epi32(Sm, Wd), _mm256_set1_epi32(int(Pr & 7)));
                    const uint8_t* Wb = Tp + (Pr >> 3);
                    const __m256i W0 = _mm256_loadu_si256((const __m256i*)Wb), W1 = _mm256_loadu_si256((const __m256i*)(Wb + 4));
                    const __m256i Dw = _mm256_srli_epi32(Off, 5), Sh = _mm256_and_si256(Off, K31);
                    __m256i Val = _mm256_or_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(W0, Dw), Sh),
                                                  _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(W1, Dw),
                                                                    _mm256_sub_epi32(_mm256_set1_epi32(32), Sh)));
                    Val = _mm256_and_si256(Val, _mm256_sub_epi32(_mm256_sllv_epi32(One, Wd), One));
                    Pr += uint32_t(_mm256_extract_epi32(Sm, 7));
                    const __m256i Mg = _mm256_or_si256(
                      _mm256_or_si256(_mm256_sllv_epi32(One, Pl), _mm256_sllv_epi32(_mm256_and_si256(Jr, JrB), Eb)),
                      _mm256_srli_epi32(Val, 1));
                    __m256 F = _mm256_cvtepi32_ps(_mm256_and_si256(Mg, _mm256_set1_epi32(0x7FFFFFFF)));
                    F = _mm256_add_ps(F, _mm256_and_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(Zero, Mg)), Two31));
                    F = _mm256_mul_ps(_mm256_add_ps(F, BiasV), _mm256_mul_ps(_mm256_load_ps((const float*)Wr + X0), FyzV));
                    F = _mm256_castsi256_ps(_mm256_and_si256(
                      _mm256_xor_si256(_mm256_castps_si256(F), _mm256_slli_epi32(_mm256_and_si256(Val, One), 31)), Sig));
                    if (Rn == 8)
                      _mm256_storeu_ps(Row + X0, F);
                    else
                      _mm256_maskstore_ps(Row + X0, InRow, F);
                  }
                }
                else
                {
                  ++NRowScal;
                  for (int Xx = 0; Xx < Nx; ++Xx)
                  {
                    const uint32_t Bb = Lb[Xx];
                    uint64_t Wv;
                    memcpy(&Wv, Tp + (Pr >> 3), 8);
                    const uint32_t Rr = uint32_t(Wv >> (Pr & 7));
                    Pr += Lt.Nb[Bb];
                    const uint32_t Mg = Lt.Mg[Bb] | ((Rr >> 1) & Lt.Mk[Bb]);
                    Row[Xx] = SignKeep((float(int64_t(Mg)) + float(Bias)) * (float(Wr[Xx]) * Fyz), Rr, Lt.Sg[Bb]);
                  }
                }
              }
            }
          }
          /* the low pass from the next level */
          const int NLx = (V0x + Tx) >> Tx, NLy = (V0y + Ty) >> Ty, NLz = (V0z + Tz) >> Tz;
          if (LN)
            for (int Z = 0; Z < NLz; ++Z)
              for (int Y = 0; Y < NLy; ++Y)
                memcpy(Blk + (int64_t(Z) * SB1 + Y) * SB0,
                       LN + ((int64_t(Gb.O[2] >> Tz) + Z) * LDN[1] + (Gb.O[1] >> Ty) + Y) * LDN[0] + (Gb.O[0] >> Tx),
                       size_t(NLx) * 4);
          /* the brick, interleaved into the level array (column order: into the column's buffer) */
          static const bool NtStore = getenv("IDX2V7_NT") && atoi(getenv("IDX2V7_NT")) != 0;
          float* DBase = Cols ? CB : (float*)LA + int64_t(Gb.O[1]) * RowY + Gb.O[0];
          const int64_t DRowY = Cols ? CRow : RowY, DRowZ = Cols ? CPl : RowZ;
          for (int Z = 0; Z < V0z; ++Z)
          {
            const int Zb = Tz ? Z >> 1 : Z, Sz = Tz ? (Z & 1) << 2 : 0;
            for (int Y = 0; Y < V0y; ++Y)
            {
              const int Yb = Ty ? Y >> 1 : Y, Sy = Ty ? (Y & 1) << 1 : 0;
              float* Dst = DBase + (int64_t(Gb.O[2]) + Z) * DRowZ + int64_t(Y) * DRowY;
              const float* Ev = Blk + (Sy | Sz) * BlkN + (int64_t(Zb) * SB1 + Yb) * SB0;
              if (!Tx)
              {
                memcpy(Dst, Ev, size_t(V0x) * 4);
                continue;
              }
              const float* Od = Blk + (1 | Sy | Sz) * BlkN + (int64_t(Zb) * SB1 + Yb) * SB0;
              if (Split)
              { // (split column: see above)
                float* Pl = CB + (int64_t(Gb.O[2]) + Z) * CPl;
                if (!(Y & 1))
                {
                  memcpy(Pl + 48 * (Y >> 1), Od, 64);
                  memcpy(Pl + 768 + 16 * (Y >> 1), Ev, 64);
                  continue;
                }
                Dst = Pl + 48 * (Y >> 1) + 16;
              }
              int X = 0;
              if (NtStore && ((uintptr_t)Dst & 31) == 0)
                for (; X + 16 <= V0x; X += 16)
                { // (streaming stores: no read for ownership of the level array's lines)
                  const __m256 E0 = _mm256_loadu_ps(Ev + X / 2), O0 = _mm256_loadu_ps(Od + X / 2);
                  const __m256 Lo = _mm256_unpacklo_ps(E0, O0), Hi = _mm256_unpackhi_ps(E0, O0);
                  _mm256_stream_ps(Dst + X, _mm256_permute2f128_ps(Lo, Hi, 0x20));
                  _mm256_stream_ps(Dst + X + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
                }
              for (; X + 16 <= V0x; X += 16)
              {
                const __m256 E0 = _mm256_loadu_ps(Ev + X / 2), O0 = _mm256_loadu_ps(Od + X / 2);
                const __m256 Lo = _mm256_unpacklo_ps(E0, O0), Hi = _mm256_unpackhi_ps(E0, O0);
                _mm256_storeu_ps(Dst + X, _mm256_permute2f128_ps(Lo, Hi, 0x20));
                _mm256_storeu_ps(Dst + X + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
              }
              for (; X < V0x; ++X)
                Dst[X] = (X & 1) ? Od[X >> 1] : Ev[X >> 1];
            }
          }
          } // (!PairDone)
          if (Cols3)
          { /* the column's z lifting as its planes arrive; the final planes to the level array */
            if (Ly.CStart[size_t(U0 + Ub)])
            {
              ColCtx.LA = (float*)LA;
              ColCtx.CB = CB;
              ColCtx.RowY = RowY;
              ColCtx.RowZ = RowZ;
              ColCtx.CRow = CRow;
              ColCtx.CPl = CPl;
              ColCtx.O0 = Gb.O[0];
              ColCtx.O1 = Gb.O[1];
              ColCtx.Vx = V0x;
              ColCtx.Vy = V0y;
              ZS.Begin(CB, LD[2], CPl, int(CPl), &col_ctx::Out, &ColCtx);
            }
            ZS.Advance(Gb.O[2] + V0z);
          }
          else if (Cols && (Ub + NSubL >= NWu || Ly.CStart[size_t(U0 + Ub + NSubL)]))
          { /* the column's last brick: its separable Z, the final rows to the level array */
            /* (IDX2V7_COLOUT=1: the last pass writes the level array directly: 5-9% slower at 16 threads, the rows of a
            plane written in several visits) */
            static const bool ColOut = getenv("IDX2V7_COLOUT") && atoi(getenv("IDX2V7_COLOUT")) != 0;
            if (ColOut && ColLanes % CRow == 0)
            {
              col_out Co{ (float*)LA, RowZ, RowY, Gb.O[0], Gb.O[1], V0x, V0y, int(CRow) };
              Lift97ZSepInvOut(CB, LD[2], CPl, D.SepPasses, 0, CPl, ColLanes, &col_out::Out, &Co);
            }
            else
            {
              const uint64_t CyZ0 = CyP();
              Lift97ZSep<float>(false, CB, LD[2], CPl, D.SepPasses, 0, Split ? 768 : CPl, nullptr, false, 0, 0, ColLanes);
              const uint64_t CyZ1 = CyP();
              CyColZ += CyZ1 - CyZ0;
              /* (IDX2V7_COLNT=1: full 32-float rows at 32-byte aligned places by streaming stores, no read for ownership) */
              static const bool ColNT = getenv("IDX2V7_COLNT") && atoi(getenv("IDX2V7_COLNT")) != 0;
              /* (the rows of plane Z + ColPf prefetched for writing while plane Z is copied: their reads for ownership
              overlap; IDX2V7_COLPF=0: off) */
              static const int ColPf = getenv("IDX2V7_COLPF") ? atoi(getenv("IDX2V7_COLPF")) : 2;
              for (int Z = 0; Z < LD[2]; ++Z)
              {
                if (ColPf > 0 && Z + ColPf < LD[2])
                  for (int Y = 0; Y < V0y; ++Y)
                  {
                    const char* Pq = (const char*)((float*)LA + int64_t(Z + ColPf) * RowZ + (int64_t(Gb.O[1]) + Y) * RowY + Gb.O[0]);
                    __builtin_prefetch(Pq, 1, 3);
                    __builtin_prefetch(Pq + 64, 1, 3);
                    if (V0x * 4 > 128 - ((uintptr_t)Pq & 63))
                      __builtin_prefetch(Pq + 127, 1, 3);
                  }
                for (int Y = 0; Y < V0y; ++Y)
                {
                  float* Dr = (float*)LA + int64_t(Z) * RowZ + (int64_t(Gb.O[1]) + Y) * RowY + Gb.O[0];
                  if (Split)
                  { // (split column: an even row interleaved from its LL block and odd-x values, an odd row as is)
                    const float* Pl = CB + Z * CPl;
                    if (Y & 1)
                    {
                      const float* Sr = Pl + 48 * (Y >> 1) + 16;
                      for (int I = 0; I < 32; I += 8)
                        _mm256_storeu_ps(Dr + I, _mm256_loadu_ps(Sr + I));
                    }
                    else
                    {
                      const float *Ev = Pl + 768 + 16 * (Y >> 1), *Od = Pl + 48 * (Y >> 1);
                      for (int I = 0; I < 16; I += 8)
                      {
                        const __m256 E0 = _mm256_loadu_ps(Ev + I), O0 = _mm256_loadu_ps(Od + I);
                        const __m256 Lo = _mm256_unpacklo_ps(E0, O0), Hi = _mm256_unpackhi_ps(E0, O0);
                        _mm256_storeu_ps(Dr + 2 * I, _mm256_permute2f128_ps(Lo, Hi, 0x20));
                        _mm256_storeu_ps(Dr + 2 * I + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
                      }
                    }
                    continue;
                  }
                  const float* Sr = CB + Z * CPl + Y * CRow;
                  if (ColNT && V0x == 32 && !((uintptr_t)Dr & 31))
                  {
                    for (int I = 0; I < 32; I += 8)
                      _mm256_stream_ps(Dr + I, _mm256_loadu_ps(Sr + I));
                  }
                  else if (V0x == 32)
                  {
                    for (int I = 0; I < 32; I += 8)
                      _mm256_storeu_ps(Dr + I, _mm256_loadu_ps(Sr + I));
                  }
                  else
                    memcpy(Dr, Sr, size_t(V0x) * 4);
                }
              }
              if (ColNT)
                _mm_sfence();
              CyColCp += CyP() - CyZ1;
            }
          }
        }
      }
      else
#endif
      for (int U = 0; U < NWu && Pr <= uint64_t(TB) * 8; ++U)
      {
        const uinfo& I = Ui[size_t(U)];
        const unit_geo& G = *I.G;
        const tree_desc& T = *I.T;
        const chunk_desc& Cd = Ly.Plan.Chunks[size_t(G.Chunk)];
        const subband_desc& S = Ly.Plan.Subbands[size_t(Cd.Sub)];
        const int E = Exps[size_t(U0 + U)];
        const Real* RWx = RW.data() + Cd.WBase[0];
        const Real* RWy = RW.data() + Cd.WBase[1];
        const Real* RWz = RW.data() + Cd.WBase[2];
        const int Sx = S.Strd[0], Nx = G.SbV[0], Px0 = G.O[0] + S.From[0];
        const int64_t RowY = LD[0], RowZ = int64_t(LD[0]) * LD[1];
        if (!E)
        {
          for (int Z = 0; Z < G.SbV[2]; ++Z)
            for (int Y = 0; Y < G.SbV[1]; ++Y)
            {
              Real* Row = LA + int64_t(G.O[2] + S.From[2] + Z * S.Strd[2]) * RowZ +
                          int64_t(G.O[1] + S.From[1] + Y * S.Strd[1]) * RowY + Px0;
              for (int Xx = 0; Xx < Nx; ++Xx)
                Row[Xx * Sx] = 0;
            }
          continue;
        }
        if (T.Height == 0)
        { // a single coefficient (and nothing else in the unit)
          const int Pz = G.O[2] + S.From[2], Py = G.O[1] + S.From[1];
          const int Pl = E - 1;
          const uint32_t Rr = GetRun(Tp, Pr, 1 + Pl);
          Pr += uint64_t(1 + Pl);
          const uint32_t Mg = (1u << Pl) | ((Rr >> 1) & ((1u << Pl) - 1u));
          const Real Vv = (Real(Mg) + Bias) * (RWx[Px0] * RWy[Py] * RWz[Pz] * ScaleC);
          LA[int64_t(Pz) * RowZ + int64_t(Py) * RowY + Px0] = (Rr & 1u) ? -Vv : Vv;
          continue;
        }
        /* the x weights of the unit (with the scale), then per row times the y and z weights */
        for (int Xx = 0; Xx < Nx; ++Xx)
          Wr[Xx] = RWx[Px0 + Xx * Sx] * ScaleC;
        const int ValidX = std::min(Ly.Plan.Desc.BrickD[0], LD[0] - G.O[0]);
        const bool Vec = std::is_same<Real, float>::value && WarpSafe && (Nx & 7) == 0 &&
                         (Sx == 1 || (Sx == 2 && 2 * Nx <= ValidX));
        const int Par = Sx == 2 ? (Px0 - G.O[0]) & 1 : 0;
        for (int Z = 0; Z < G.SbV[2]; ++Z)
        {
          const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
          for (int Y = 0; Y < G.SbV[1]; ++Y)
          {
            const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
            Real* Row = LA + int64_t(Pz) * RowZ + int64_t(Py) * RowY + Px0;
            const Real Fyz = RWy[Py] * RWz[Pz];
            const uint8_t* Lb = LeafB.data() + I.LeafOff + (size_t(Z) * T.D[1] + Y) * T.D[0];
#if defined(__AVX2__)
            /* 8 leaves at a time: widths, their prefix sum, the fields from a 32-byte window of the tails (2
            permutations + 2 shifts per lane), the values; stride-2 rows: blended into the brick's own span (one
            thread per brick: the warp starts at a brick) */
            if (Vec)
            {
              ++NRowVec;
              const __m256i Zero = _mm256_setzero_si256(), One = _mm256_set1_epi32(1), K31 = _mm256_set1_epi32(31),
                            KFF = _mm256_set1_epi32(0xFF);
              const __m256 BiasV = _mm256_set1_ps(float(Bias)), Two31 = _mm256_set1_ps(2147483648.0f),
                           FyzV = _mm256_set1_ps(float(Fyz));
              float* Span = (float*)Row - Par;
              for (int X0 = 0; X0 < Nx; X0 += 8)
              {
                const __m256i B = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(Lb + X0)));
                const __m256i Sig = _mm256_xor_si256(_mm256_cmpeq_epi32(B, KFF), _mm256_set1_epi32(-1));
                const __m256i Pl = _mm256_and_si256(B, K31);
                const __m256i Jr = _mm256_and_si256(_mm256_srli_epi32(B, 6), One);
                const __m256i JrB = _mm256_and_si256(_mm256_srli_epi32(B, 5), One);
                const __m256i Eb = _mm256_sub_epi32(Pl, Jr);
                const __m256i Wd = _mm256_and_si256(_mm256_add_epi32(Eb, One), Sig);
                __m256i Sm = _mm256_add_epi32(Wd, _mm256_slli_si256(Wd, 4));
                Sm = _mm256_add_epi32(Sm, _mm256_slli_si256(Sm, 8));
                Sm = _mm256_add_epi32(
                  Sm, _mm256_blend_epi32(Zero, _mm256_permutevar8x32_epi32(Sm, _mm256_set1_epi32(3)), 0xF0));
                const __m256i Off = _mm256_add_epi32(_mm256_sub_epi32(Sm, Wd), _mm256_set1_epi32(int(Pr & 7)));
                const uint8_t* Wb = Tp + (Pr >> 3);
                const __m256i V0 = _mm256_loadu_si256((const __m256i*)Wb), V1 = _mm256_loadu_si256((const __m256i*)(Wb + 4));
                const __m256i Dw = _mm256_srli_epi32(Off, 5), Sh = _mm256_and_si256(Off, K31);
                __m256i Val = _mm256_or_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(V0, Dw), Sh),
                                              _mm256_sllv_epi32(_mm256_permutevar8x32_epi32(V1, Dw),
                                                                _mm256_sub_epi32(_mm256_set1_epi32(32), Sh)));
                Val = _mm256_and_si256(Val, _mm256_sub_epi32(_mm256_sllv_epi32(One, Wd), One));
                Pr += uint32_t(_mm256_extract_epi32(Sm, 7));
                const __m256i Mg = _mm256_or_si256(
                  _mm256_or_si256(_mm256_sllv_epi32(One, Pl), _mm256_sllv_epi32(_mm256_and_si256(Jr, JrB), Eb)),
                  _mm256_srli_epi32(Val, 1));
                __m256 F = _mm256_cvtepi32_ps(_mm256_and_si256(Mg, _mm256_set1_epi32(0x7FFFFFFF)));
                F = _mm256_add_ps(F, _mm256_and_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(Zero, Mg)), Two31));
                F = _mm256_mul_ps(_mm256_add_ps(F, BiasV), _mm256_mul_ps(_mm256_load_ps((const float*)Wr + X0), FyzV));
                F = _mm256_castsi256_ps(_mm256_and_si256(
                  _mm256_xor_si256(_mm256_castps_si256(F), _mm256_slli_epi32(_mm256_and_si256(Val, One), 31)), Sig));
                if (Sx == 1)
                  _mm256_storeu_ps(Span + X0, F);
                else
                {
                  float* Dp = Span + 2 * X0;
                  const __m256 P0 = _mm256_permutevar8x32_ps(F, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
                  const __m256 P1 = _mm256_permutevar8x32_ps(F, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7));
                  if (Par == 0)
                  {
                    _mm256_storeu_ps(Dp, _mm256_blend_ps(_mm256_loadu_ps(Dp), P0, 0x55));
                    _mm256_storeu_ps(Dp + 8, _mm256_blend_ps(_mm256_loadu_ps(Dp + 8), P1, 0x55));
                  }
                  else
                  {
                    _mm256_storeu_ps(Dp, _mm256_blend_ps(_mm256_loadu_ps(Dp), P0, 0xAA));
                    _mm256_storeu_ps(Dp + 8, _mm256_blend_ps(_mm256_loadu_ps(Dp + 8), P1, 0xAA));
                  }
                }
              }
              continue;
            }
#endif
            ++NRowScal;
            for (int Xx = 0; Xx < Nx; ++Xx)
            {
              const uint32_t B = Lb[Xx];
              uint64_t Wv;
              memcpy(&Wv, Tp + (Pr >> 3), 8);
              const uint32_t Rr = uint32_t(Wv >> (Pr & 7));
              Pr += Lt.Nb[B];
              const uint32_t Mg = Lt.Mg[B] | ((Rr >> 1) & Lt.Mk[B]);
              Row[Xx * Sx] = SignKeep((Real(int64_t(Mg)) + Bias) * (Wr[Xx] * Fyz), Rr, Lt.Sg[B]);
            }
          }
        }
      }
      if (Pr > uint64_t(TB) * 8)
        Bad = 1;
#if defined(__AVX2__)
      _mm_sfence(); // (any streaming stores of the warp visible before the lifting)
#endif
      CyVal += CyP() - Cy1;
      NRowVecAll += NRowVec;
      NRowScalAll += NRowScal;
      if (ProfOn)
      {
        ANVecAll += NVecAll;
        ANRowVecAll += NRowVecAll;
        ANRowScalAll += NRowScalAll;
        ACyLSetup += CyLSetup;
        ACyLSteps += CyLSteps;
        ACySym += CySym;
        ACyVal += CyVal;
        ANSlowAll += NSlowAll;
        ACyLeaf += CyLeaf;
        ACyInner += CyInner;
        ACyGen += CyGen;
        ANLeafS += NLeafS;
        ANInnerS += NInnerS;
        ANGenS += NGenS;
        ACyColZ += CyColZ;
        ACyColCp += CyColCp;
        ThrBusy += CySym + CyVal;
        ++ThrWarps;
        if (WStat.size())
        {
          uint64_t Nc = 0;
          for (int U = 0; U < NWu; ++U)
            Nc += uint64_t(Ui[size_t(U)].T->NLeaves);
          WStat[size_t(W)] = { NWords[size_t(W)], TailB[size_t(W)], Nc, CySym, CyVal, uint64_t(NWu) };
        }
      }
    }
    if (ProfOn)
    {
#ifdef _OPENMP
      const int Tn = omp_get_thread_num();
#else
      const int Tn = 0;
#endif
      if (Tn < int(BusyT.size()))
      {
        BusyT[size_t(Tn)] = ThrBusy;
        WarpsT[size_t(Tn)] = ThrWarps;
      }
    }
  }
  if (WStatF && WStat.size())
    if (FILE* Fw = fopen(WStatF, "w"))
    {
      for (const auto& X : WStat)
        fprintf(Fw, "%llu %llu %llu %llu %llu %llu\n", (unsigned long long)X[0], (unsigned long long)X[1], (unsigned long long)X[2],
                (unsigned long long)X[3], (unsigned long long)X[4], (unsigned long long)X[5]);
      fclose(Fw);
    }
  if (ProfOn)
  {
    uint64_t Mx = 0, Sm = 0, Mn = ~uint64_t(0);
    int Nt = 0;
    for (size_t I = 0; I < BusyT.size(); ++I)
      if (WarpsT[I])
      {
        Mx = std::max(Mx, BusyT[I]);
        Mn = std::min(Mn, BusyT[I]);
        Sm += BusyT[I];
        ++Nt;
      }
    if (Nt)
      fprintf(stderr, "v7 dec balance: %d warps, %d threads busy, Mcycles per thread max %.1f avg %.1f min %.1f\n", WA1 - WA0, Nt,
              double(Mx) / 1e6, double(Sm) / 1e6 / Nt, double(Mn) / 1e6);
  }
  if (Ovl && Rg == 0 && !Bad)
    for (int Lev = NLv - 1; Lev >= 1; --Lev)
      LiftOne(Lev);
  if (OvlR && !Bad)
  { /* level 0's Z (its XY done in the warp loop) with the center */
    const double AddC0 = FuseCenter ? Hd.Center : 0;
    constexpr int64_t Ch = 4096;
    const int64_t NCh = (PS0 + Ch - 1) / Ch;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int64_t C = 0; C < NCh; ++C)
      Lift97Z<Real>(false, LvA[0], NZ0, PS0, C * Ch, std::min(PS0, (C + 1) * Ch), AddC0);
    Pf.Mark("i0");
  }
  if (Col3D && !Bad)
  { /* the level just decoded: its XY lifting (its z in the warps' columns), else its whole lifting */
    const int Lev = NLv - 1 - int(Rg);
    Real* LA = LvA[size_t(Lev)];
    const int* LD = D.Levels[Lev].D;
    const double AddC = Lev == 0 && FuseCenter ? Hd.Center : 0;
    if (LvBrick[size_t(Lev)] && D.Levels[Lev].Passes == 1)
    {
      const int64_t PS = int64_t(LD[0]) * LD[1];
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
      for (int Z = 0; Z < LD[2]; ++Z)
        Lift97XY<Real>(false, LA, LD[0], LD[1], LD[0], PS, Z, Z + 1, nullptr, false, 0, AddC);
    }
    else
    {
      if (Lev + 1 < NLv)
        InsertLow<Real>(LA, LD, LvA[size_t(Lev) + 1], D.Levels[Lev + 1].D, D.Axes, NT);
      if (NewLiftLevel(D, Lev))
        LiftLevel<Real>(false, LA, LD, D.Axes, NT, nullptr, false, 0, AddC);
      else
      {
        idx2::volume Vl(idx2::buffer((const idx2::byte*)LA, int64_t(LevelN(Lev) * sizeof(Real))), v3i(LD[0], LD[1], LD[2]), Dt);
        idx2::InverseBrickLift(&Vl, v3i(LD[0], LD[1], LD[2]), D.Levels[Lev].Passes, D.Axes);
      }
    }
    if (Pf.On)
    {
      char Nm[16];
      snprintf(Nm, sizeof(Nm), "L%d", Lev);
      Pf.Mark(Nm);
    }
  }
  } // (warp ranges)
  Pf.Mark("decode");
  /* the lifting, coarse to fine (the low pass of a brick-path level inserted as its rows enter the XY lifting) */
  for (int Lev = NLv - 1; Lev >= 0 && !Bad && !Col3D && !Ovl; --Lev)
    LiftOne(Lev);
  if (Bad)
  {
    *Err = "v7 stream: corrupt symbols or tails";
    return false;
  }
  if (Pf.On)
    fprintf(stderr, "v7 dec units Mcycles (all threads): symbols %.1f values %.1f; rounds: leaf %.1f (%.1f M sym) inner "
                    "%.1f (%.1f M) general %.1f (%.1f M lane-steps); slow vectors %.2f M of %.2f M\n",
            double(ACySym) / 1e6, double(ACyVal) / 1e6, double(ACyLeaf) / 1e6, double(ANLeafS) / 1e6,
            double(ACyInner) / 1e6, double(ANInnerS) / 1e6, double(ACyGen) / 1e6, double(ANGenS) / 1e6,
            double(ANSlowAll) / 1e6, double(ANVecAll) / 1e6);
  if (Pf.On)
    fprintf(stderr, "v7 dec value rows: vector %.2f M scalar %.2f M; leaf rounds: setup %.1f steps %.1f Mcycles; column Z %.1f copy %.1f\n",
            double(ANRowVecAll) / 1e6, double(ANRowScalAll) / 1e6, double(ACyLSetup) / 1e6, double(ACyLSteps) / 1e6,
            double(ACyColZ) / 1e6, double(ACyColCp) / 1e6);
  /* the separable axes */
  idx2::volume Vol(idx2::buffer((const idx2::byte*)Ar, NV * int64_t(sizeof(Real))), v3i(N3[0], N3[1], N3[2]), Dt);
  const bool Direct = (sizeof(Real) == 8) == (Hd.F64Input != 0); // (the output is the transform's array)
  int LastSep = -1;
  for (int Ax = 0; Ax < 3 && LastSep < 0; ++Ax)
    if (D.SepAxes & (1 << Ax))
      LastSep = Ax;
  for (int Ax = 2; Ax >= 0 && !PerLevelZ; --Ax)
    if (D.SepAxes & (1 << Ax)) // (the last sweep adds the center when the output is the transform's array)
    {
      if (Ax == 2 && NewLift())
        SepLiftZ<Real>(false, Ar, N3, D.SepPasses, NT, nullptr, false, 0, Direct && Ax == LastSep ? Hd.Center : 0);
      else
        idx2::SeparableLiftSweep(false, &Vol, Ax, D.SepPasses, nullptr, false, 0, Direct && Ax == LastSep ? Hd.Center : 0);
    }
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
  else if ((LastSep < 0 || PerLevelZ) && !FuseCenter)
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

/* the range of values [I0, E) (finite data), into *Lo / *Hi (already holding a value of the range) */
void
MinMax(const void* In, bool F64, int64_t I0, int64_t E, double* Lo, double* Hi)
{
  int64_t I = I0;
  if (F64)
  {
    const double* P = (const double*)In;
    double L = *Lo, H = *Hi;
#if defined(__AVX2__)
    __m256d L4 = _mm256_set1_pd(L), H4 = L4, L4b = L4, H4b = L4;
    for (; I + 8 <= E; I += 8)
    {
      const __m256d A = _mm256_loadu_pd(P + I), B = _mm256_loadu_pd(P + I + 4);
      L4 = _mm256_min_pd(L4, A);
      H4 = _mm256_max_pd(H4, A);
      L4b = _mm256_min_pd(L4b, B);
      H4b = _mm256_max_pd(H4b, B);
    }
    alignas(32) double Lt[4], Ht[4];
    _mm256_store_pd(Lt, _mm256_min_pd(L4, L4b));
    _mm256_store_pd(Ht, _mm256_max_pd(H4, H4b));
    for (int K = 0; K < 4; ++K)
    {
      L = std::min(L, Lt[K]);
      H = std::max(H, Ht[K]);
    }
#endif
    for (; I < E; ++I)
    {
      L = std::min(L, P[I]);
      H = std::max(H, P[I]);
    }
    *Lo = L;
    *Hi = H;
    return;
  }
  const float* P = (const float*)In;
  float L = float(*Lo), H = float(*Hi);
#if defined(__AVX2__)
  __m256 L8 = _mm256_set1_ps(L), H8 = L8, L8b = L8, H8b = L8;
  for (; I + 16 <= E; I += 16)
  {
    const __m256 A = _mm256_loadu_ps(P + I), B = _mm256_loadu_ps(P + I + 8);
    L8 = _mm256_min_ps(L8, A);
    H8 = _mm256_max_ps(H8, A);
    L8b = _mm256_min_ps(L8b, B);
    H8b = _mm256_max_ps(H8b, B);
  }
  alignas(32) float Lt[8], Ht[8];
  _mm256_store_ps(Lt, _mm256_min_ps(L8, L8b));
  _mm256_store_ps(Ht, _mm256_max_ps(H8, H8b));
  for (int K = 0; K < 8; ++K)
  {
    L = std::min(L, Lt[K]);
    H = std::max(H, Ht[K]);
  }
#endif
  for (; I < E; ++I)
  {
    L = std::min(L, P[I]);
    H = std::max(H, P[I]);
  }
  *Lo = double(L);
  *Hi = double(H);
}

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
      const int64_t I0 = Bk * BlkN, E = std::min(NV, I0 + BlkN);
      double Lb = At(I0), Hb = Lb;
      MinMax(In, F64Input, I0, E, &Lb, &Hb);
      Lo = std::min(Lo, Lb);
      Hi = std::max(Hi, Hb);
      double S1 = 0, S2 = 0;
      for (int64_t I = (I0 + 63) & ~int64_t(63); I < E; I += 64)
      {
        const double V = At(I);
        S1 += V - X0;
        S2 += (V - X0) * (V - X0);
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
  /* flags: 1, + 2: a warp's frames with its full units first (IDX2V7_FULLFIRST=0: unit order) */
  static const bool FullFirstOff = getenv("IDX2V7_FULLFIRST") && atoi(getenv("IDX2V7_FULLFIRST")) == 0;
  Hd.Flags = FullFirstOff ? 1 : 3;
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
