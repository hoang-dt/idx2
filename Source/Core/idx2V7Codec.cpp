/* idx2 stream v7 (progressive off, CPU). The transform, the weights and the quantization are v6's (the same decoded
data); the coding of the units is new, built for fast CPU encoding and decoding:
- the whole pyramid lives in one array: the encoder lifts a working copy of the input in place (level L at stride 2^L
  along the transformed axes), the decoder writes every coefficient at its place in the output array and lifts it
  back in place (no level arrays, no per-call allocation of the volume's size besides the encoder's working copy);
- units are ordered level by level (finest first), brick by brick in v1.2's brick order (the plan's BrickOrder,
  idx2::GetLinearBrick: tiles at every scale, the bricks of a v1.2 chunk together; column order of a separable Z: the
  columns in that order of their x, y), the subbands of a brick together;
- symbol set T: every existing child of a significant node gets one symbol, so a node (frame) always takes one step
  per child; contexts depend on the frame and on the previous siblings only.

Stream (idx2Stream.h header, Version 7, Flags 15 = StreamFlags, the only variant; Flags 7, the older x-fastest brick
order, is refused):
- TableOffset (TableBits): the unit exponents E (bits of the largest quantized magnitude, 0 = an empty unit) in v7
  order: a binary interpolative code (BIC) of the bit lengths of the segments of 64 units, then per segment the BIC
  of E + 1.
- ModelOffset (ModelBytes): varint NW (warps), per warp varint units, varint 16-bit words, varint tail bytes, varint
  32-bit words of its packed states (a decoder finds the segments without reading them in sequence); then the model
  (bit stream, see WriteModel).
- SymOffset (SymBytes): per warp 16 bytes of nibbles (state bits - 17), the 32 states without their top bit (packed,
  32-bit padded), the words (16-bit, 32-bit padded).
- PayloadOffset: per warp its tails without the first min(124, tail bytes) bytes (carried by its rANS states: lane l
  starts the encoder from bits [31 l, 31 l + 31) of the warp's tails, the decoder ends with them).

A warp is a range of units (empty ones included). Its frames (significant internal nodes) are coded depth by depth
(per depth the frames of its full units first, then those of the others; units in order, nodes in order), 32 per
round (lane l: frame 32 r + l); step c of a round codes child c of every lane whose frame has an existing child c:
s = Ps - Pc (Ps: the frame's plane, Pc: the child's, -1 if insignificant), for leaves 2 s + r (r: the bit below the
leaf's top bit, Pc >= 1). Context: the child height (capped at 3), the class of Ps, the previous existing sibling
(none, s = 0, 1, 2, >= 3, insignificant), the siblings at Ps so far (0, 1, >= 2; 0 on the last existing child:
forced). rANS: 32-bit states, 16-bit words, 12-bit static frequencies; per step the words are
read in lane order. Tails, per unit in order, per significant leaf in leaf order: the sign, then the bits below r
(Pc - 1 bits; Pc = 0: none); a unit of a single coefficient: the sign and its Pc bits below the top bit. */

#include "idx2V7Codec.h"
#include "idx2V7Lift.h"
#include "idx2V7Format.h"
#include "idx2Plan.h"
#include "idx2Stream.h"
#include "idx2BrickCoder.h"
#include "idx2Lookup.h"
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
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__GNUC__)
#define IDX2V7_INLINE_LAMBDA __attribute__((always_inline)) // (after a lambda's parameter list)
#else
#define IDX2V7_INLINE_LAMBDA
#endif

namespace idx2v7
{

using namespace idx2gpu;
using idx2::v3i;

/* ---------------- the format pieces shared with the GPU codec (idx2V7Format.h) ---------------- */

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

/* binary interpolative coding (as v6) */
static inline void
BsbinPut(bit_out& S, uint32_t V, uint32_t R)
{
  if (R <= 1)
    return;
  const int K = 32 - Clz32H(R - 1);
  const uint32_t Short = uint32_t((uint64_t(1) << K) - R);
  if (V <= Short)
    S.Put(V - 1, K - 1);
  else
  {
    const uint32_t L = V - 1 - Short;
    S.Put(((L & 1u) << (K - 1)) | (Short + (L >> 1)), K);
  }
}

static inline uint32_t
BsbinGet(bit_in& S, uint32_t R)
{
  if (R <= 1)
    return 1;
  const int K = 32 - Clz32H(R - 1);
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

/* the encoder's model from the histogram: per key its frequency and cumulative; writes the model */
void
BuildModel(const std::vector<uint32_t>& Hist, std::vector<uint16_t>* Fo, std::vector<uint16_t>* Co, bit_out* Out)
{
  const key_tab& Kt = Keys();
  Fo->assign(size_t(Kt.NKeys), 0);
  Co->assign(size_t(Kt.NKeys), 0);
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
      (*Fo)[size_t(B + S)] = F[size_t(S)];
      (*Co)[size_t(B + S)] = Cm;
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

/* the model's codes */
bool
ParseModelCodes(bit_in& Br, model_codes* M, std::string* Err)
{
  const uint32_t NU = Br.Gamma() - 1;
  if (NU > uint32_t(NCtx))
  {
    *Err = "v7 model: bad context count";
    return false;
  }
  M->NUsed = NU;
  M->CtxIx.assign(size_t(NCtx + 1), -1);
  M->CodeQ.resize(size_t(NU) * 128);
  M->CodeA.resize(NU);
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
    M->CtxIx[size_t(C)] = int16_t(I);
    M->CodeA[I] = uint8_t(A);
    uint8_t* Q = M->CodeQ.data() + size_t(I) * 128;
    for (int S = 0; S < A; ++S)
      Q[S] = Br.Get(1) ? uint8_t(Br.Get(7)) : uint8_t(0);
  }
  if (Br.Pos > uint64_t(Br.Size) * 8)
  {
    *Err = "v7 model: truncated";
    return false;
  }
  return true;
}

std::vector<int>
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

/* the bricks of level L in v1.2's order (index: x fastest over the level's bricks): idx2::GetLinearBrick with the
plan's BrickOrder (the v1.2 file's BricksOrderStr), so v7's warps cover the same tiles as v1.2's chunks. Column order
(Cols): the order's bits without the z ones (v1.2 puts a separable axis' bits first) order the columns, a column's
bricks follow along z. The axes' bits are disjoint, so a brick's index is the OR of one table per axis; the bricks are
bucketed into the index's 2^Len slots (< 8 x the bricks) and read back in order. */
static bool
V12BrickOrder(const host_plan& Plan, int L, bool Cols, std::vector<int>* Out)
{
  const level_desc& Lv = Plan.Desc.Levels[L];
  const int N0 = Lv.NB[0], N1 = Lv.NB[1], N2 = Lv.NB[2], Nz = Cols ? 1 : N2;
  if (size_t(L) >= Plan.BrickOrder.size())
    return false;
  std::vector<char> O;
  int Bits[3] = { 0, 0, 0 };
  for (char C : Plan.BrickOrder[size_t(L)])
  {
    if (C < 'X' || C > 'Z')
      return false;
    if (Cols && C == 'Z')
      continue;
    O.push_back(C);
    ++Bits[C - 'X'];
  }
  const int NAx[3] = { N0, N1, Nz };
  for (int A = 0; A < 3; ++A) // (every coordinate must fit its axis' bits)
    if (NAx[A] > (1 << std::min(Bits[A], 30)) || O.size() > 62)
      return false;
  std::vector<uint64_t> T[3];
  for (int A = 0; A < 3; ++A)
  {
    T[A].resize(size_t(NAx[A]));
    for (int B = 0; B < NAx[A]; ++B)
    {
      idx2::v3i B3(0);
      B3[A] = B;
      T[A][size_t(B)] = idx2::GetLinearBrick(O.data(), int(O.size()), B3);
    }
  }
  const int NC = N0 * N1;
  auto Emit = [&](int K) {
    if (Cols)
      for (int Z = 0; Z < N2; ++Z)
        Out->push_back(K + NC * Z);
    else
      Out->push_back(K);
  };
  Out->clear();
  Out->reserve(size_t(N0) * N1 * N2);
  if (O.size() <= 24)
  {
    std::vector<int> Slot(size_t(1) << O.size(), -1);
    for (int Z = 0; Z < Nz; ++Z)
      for (int Y = 0; Y < N1; ++Y)
        for (int X = 0; X < N0; ++X)
          Slot[size_t(T[0][size_t(X)] | T[1][size_t(Y)] | T[2][size_t(Z)])] = X + N0 * (Y + N1 * Z);
    for (int K : Slot)
      if (K >= 0)
        Emit(K);
  }
  else
  { // (over 16M slots: sort the indices)
    std::vector<std::pair<uint64_t, int>> Ks;
    Ks.reserve(size_t(N0) * N1 * Nz);
    for (int Z = 0; Z < Nz; ++Z)
      for (int Y = 0; Y < N1; ++Y)
        for (int X = 0; X < N0; ++X)
          Ks.push_back({ T[0][size_t(X)] | T[1][size_t(Y)] | T[2][size_t(Z)], X + N0 * (Y + N1 * Z) });
    std::sort(Ks.begin(), Ks.end());
    for (const auto& P : Ks)
      Emit(P.second);
  }
  return Out->size() == size_t(N0) * N1 * N2;
}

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
    /* (per axis the brick's origin and the subband's valid extent, then the bricks x fastest: no per-unit division) */
    int O[3][64], V[3][64]; // (NB <= 64 per axis: else per unit)
    const bool Tab = Lv.NB[0] <= 64 && Lv.NB[1] <= 64 && Lv.NB[2] <= 64;
    for (int A = 0; A < 3 && Tab; ++A)
      for (int B = 0; B < Lv.NB[A]; ++B)
      {
        O[A][B] = B * D.BrickD[A];
        const int Valid = std::min(D.BrickD[A], Lv.D[A] - O[A][B]);
        V[A][B] = Valid <= S.From[A] ? 0 : std::min(S.Dims[A], (Valid - S.From[A] + S.Strd[A] - 1) / S.Strd[A]);
      }
    const int Ci = int(&Cd - Ly->Plan.Chunks.data());
    int B3[3] = { 0, 0, 0 };
    for (int Bk = 0; Bk < Cd.NUnits; ++Bk)
    {
      unit_geo& G = Ly->U[size_t(Cd.UnitBase + Bk)];
      G.Chunk = Ci;
      G.Level = Cd.Level;
      G.Tree = S.Tree;
      G.Full = true;
      for (int A = 0; A < 3; ++A)
      {
        if (Tab)
        {
          G.O[A] = O[A][B3[A]];
          G.SbV[A] = V[A][B3[A]];
        }
        else
        {
          G.O[A] = B3[A] * D.BrickD[A];
          const int Valid = std::min(D.BrickD[A], Lv.D[A] - G.O[A]);
          G.SbV[A] = Valid <= S.From[A] ? 0 : std::min(S.Dims[A], (Valid - S.From[A] + S.Strd[A] - 1) / S.Strd[A]);
        }
        G.Full = G.Full && G.SbV[A] == S.Dims[A];
      }
      if (++B3[0] == Lv.NB[0])
      {
        B3[0] = 0;
        if (++B3[1] == Lv.NB[1])
        {
          B3[1] = 0;
          ++B3[2];
        }
      }
    }
  }
  /* v7 order: levels finest first, the bricks of a level in v1.2's order (V12BrickOrder; a separable Z with XY levels:
  columns of bricks along z, the columns in v1.2's order of their x, y), the subbands of a brick together */
  Ly->ColOrder = D.SepAxes == 4 && !(D.Axes & 4);
  Ly->Ord.clear();
  Ly->BStart.clear();
  Ly->CStart.clear();
  Ly->Ord.reserve(size_t(D.NUnits));
  Ly->BStart.reserve(size_t(D.NUnits));
  Ly->CStart.reserve(size_t(D.NUnits));
  std::vector<std::vector<int>> LvOrd(size_t(D.NLevels)); // per level: its bricks (x fastest index) in v7 order
  for (int L = 0; L < D.NLevels; ++L)
  {
    std::vector<const chunk_desc*> Cs;
    for (const chunk_desc& Cd : Ly->Plan.Chunks)
      if (Cd.Level == L)
        Cs.push_back(&Cd);
    const level_desc& Lv = D.Levels[L];
    const int NB = Lv.NB[0] * Lv.NB[1] * Lv.NB[2], NC = Lv.NB[0] * Lv.NB[1];
    std::vector<int>& Bo = LvOrd[size_t(L)];
    if (!V12BrickOrder(Ly->Plan, L, Ly->ColOrder, &Bo))
      return false;
    for (int J = 0; J < NB; ++J)
    {
      const int Bk = Bo[size_t(J)], Bz = Bk / NC;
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
      const int NB = Lv.NB[0] * Lv.NB[1] * Lv.NB[2];
      std::vector<int> Pos(static_cast<size_t>(NB)); // (a brick's place in the stream order)
      for (int J = 0; J < NB; ++J)
        Pos[size_t(LvOrd[size_t(L)][size_t(J)])] = J;
      for (int Bk = 0; Bk < NB; ++Bk) // (x fastest)
        for (int S = 0; S < NSub; ++S)
          Ly->EncOrd[size_t(U + Bk * NSub + S)] = U + Pos[size_t(Bk)] * NSub + S;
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
  Ly->ULo = LevelStarts(*Ly);
  Ly->RWf.resize(Ly->Plan.Weights.size());
  Ly->RWd.resize(Ly->Plan.Weights.size());
  for (size_t K = 0; K < Ly->Plan.Weights.size(); ++K)
  {
    Ly->RWf[K] = float(1.0 / Ly->Plan.Weights[K]);
    Ly->RWd[K] = double(1.0 / Ly->Plan.Weights[K]);
  }
  return true;
}



bool
PlanPart(const plan_desc& D, const part& P, part_plan* Pp, std::string* Err)
{
  const int NL = D.NLevels, Lc = NL - 1;
  const int Axes = D.Axes;
  auto Shift = [&](int A, int L) { return ((Axes >> A) & 1) ? L : 0; };
  /* the output grid (the v1.2 decoder's GetGrid: the box clipped to the volume, its ends moved outward to multiples
  of the strides, no sample past the volume's end) */
  Pp->Whole = true;
  for (int A = 0; A < 3; ++A)
  {
    if (P.Down[A] < 0 || P.Down[A] > 30)
    {
      *Err = "downsampling must be 0..30";
      return false;
    }
    const int N = D.Dims[A], St = 1 << P.Down[A];
    const int F = std::max(0, P.First[A]), L = std::min(N - 1, P.Last[A]);
    if (F > L)
    {
      *Err = "the region is outside the volume (or empty)";
      return false;
    }
    const int64_t Lr = std::min<int64_t>((int64_t(L) + St - 1) / St * St, int64_t((N - 1) / St) * St);
    Pp->From[A] = F / St * St;
    Pp->Strd[A] = St;
    Pp->Dims[A] = int((Lr - Pp->From[A]) / St) + 1;
    Pp->Whole = Pp->Whole && Pp->From[A] == 0 && St == 1 && Pp->Dims[A] == N;
  }
  /* the finest level decoded: the least downsampling of the transformed axes, at most the coarsest level */
  int Sl = 31;
  for (int A = 0; A < 3; ++A)
    if ((Axes >> A) & 1)
      Sl = std::min(Sl, P.Down[A]);
  if (Sl == 31)
    Sl = 0;
  Sl = std::min(Sl, Lc);
  Pp->Sl = Sl;
  for (int A = 0; A < 3; ++A)
  {
    Pp->LFrom[A] = Pp->From[A] >> Shift(A, Sl);
    Pp->LStrd[A] = std::max(1, Pp->Strd[A] >> Shift(A, Sl));
  }
  /* per level from Sl: the lifting box from the exact positions (the output's on Sl), the coarser level's exact
  positions from the box (part_plan), the window */
  int ELo[3], EHi[3];
  for (int A = 0; A < 3; ++A)
  {
    const int* LD = D.Levels[Sl].D;
    ELo[A] = Pp->LFrom[A];
    EHi[A] = std::min(LD[A] - 1, Pp->LFrom[A] + (Pp->Dims[A] - 1) * Pp->LStrd[A]);
    if ((D.SepAxes >> A) & 1) // (the 1D transform along a separable axis needs the whole axis)
    {
      ELo[A] = 0;
      EHi[A] = LD[A] - 1;
    }
  }
  for (int L = 0; L < NL; ++L)
    for (int A = 0; A < 3; ++A)
    {
      const int LD = D.Levels[L].D[A], BD = D.BrickD[A];
      if (L < Sl)
      { // (not decoded)
        Pp->Lo[L][A] = Pp->BLo[L][A] = 0;
        Pp->Hi[L][A] = Pp->BHi[L][A] = -1;
      }
      else if (L == Lc)
      {
        Pp->Lo[L][A] = Pp->BLo[L][A] = 0;
        Pp->Hi[L][A] = Pp->BHi[L][A] = LD - 1;
      }
      else
      {
        int B0 = ELo[A], B1 = EHi[A];
        if (Shift(A, 1))
        { // (a lifted axis)
          B0 = std::max(0, (B0 & ~1) - PartMargin);
          B1 = std::min(LD - 1, ((B1 + 1) & ~1) + PartMargin - 1);
          if (B0 == 0 && B1 < LD - 1) // (the faces' extrapolation)
            B1 = std::min(LD - 1, std::max(B1, 7));
          if (B1 == LD - 1 && B0 > 0)
            B0 = std::max(0, std::min(B0, (LD - 9) & ~1));
          const int LC = D.Levels[L + 1].D[A];
          EHi[A] = std::min(LC - 1, B1 >> 1);
          ELo[A] = std::min(EHi[A], B0 == 0 ? 0 : (B0 >> 1) + 1);
        }
        Pp->BLo[L][A] = B0;
        Pp->BHi[L][A] = B1;
        Pp->Lo[L][A] = B0 / BD * BD;
        Pp->Hi[L][A] = std::min(LD - 1, (B1 / BD + 1) * BD - 1);
      }
    }
  /* the coarsest level's passes (a multi-pass level; ELo / EHi: its exact positions): per pass, from the finest, its
  box as a level's along the axes it lifts (the margin and face rules on its lattice, the next pass's exact positions
  the box's evens but its first, halved), its exact positions along the others (the next: their evens, halved) */
  Pp->CPasses = 0;
  if (D.Levels[Lc].Passes > 1 && D.Levels[Lc].Passes <= part_plan::MaxCPasses)
  {
    const int* LDc = D.Levels[Lc].D;
    const int P = D.Levels[Lc].Passes;
    Pp->CPasses = P;
    bool Empty = false;
    for (int A = 0; A < 3; ++A)
    {
      Pp->CULo[A] = LDc[A];
      Pp->CUHi[A] = -1;
    }
    for (int K = 0; K < P; ++K)
    {
      for (int A = 0; A < 3; ++A)
        Empty = Empty || ELo[A] > EHi[A];
      for (int A = 0; A < 3; ++A)
      {
        if (Empty)
        {
          Pp->CBLo[K][A] = 0;
          Pp->CBHi[K][A] = -1;
          continue;
        }
        const int N = (LDc[A] + (1 << K) - 1) >> K, Nn = (LDc[A] + (2 << K) - 1) >> (K + 1);
        int B0 = ELo[A], B1 = EHi[A];
        if (((Axes >> A) & 1) && LDc[A] > 1)
        {
          B0 = std::max(0, (B0 & ~1) - PartMargin);
          B1 = std::min(N - 1, ((B1 + 1) & ~1) + PartMargin - 1);
          if (B0 == 0 && B1 < N - 1)
            B1 = std::min(N - 1, std::max(B1, 7));
          if (B1 == N - 1 && B0 > 0)
            B0 = std::max(0, std::min(B0, (N - 9) & ~1));
          EHi[A] = std::min(Nn - 1, B1 >> 1);
          ELo[A] = std::min(EHi[A], B0 == 0 ? 0 : (B0 >> 1) + 1);
        }
        else
        {
          ELo[A] = (B0 + 1) >> 1;
          EHi[A] = std::min(Nn - 1, B1 >> 1);
        }
        Pp->CBLo[K][A] = B0;
        Pp->CBHi[K][A] = B1;
        Pp->CULo[A] = std::min(Pp->CULo[A], B0 << K);
        Pp->CUHi[A] = std::max(Pp->CUHi[A], B1 << K);
      }
    }
    for (int A = 0; A < 3; ++A)
    {
      const int BD = D.BrickD[A];
      Pp->CWLo[A] = Pp->CULo[A] / BD * BD;
      Pp->CWHi[A] = std::min(LDc[A] - 1, (Pp->CUHi[A] / BD + 1) * BD - 1);
    }
  }
  return true;
}

std::vector<uint8_t>
PartWarps(const layout& Ly, const part_plan& Pp, const int* WarpU, int NW)
{
  std::vector<uint8_t> Need(size_t(std::max(NW, 0)), 0);
  const int* BD = Ly.Plan.Desc.BrickD;
  for (int W = 0; W < NW; ++W)
  {
    if (WarpU[W] >= WarpU[W + 1] || Ly.U[size_t(Ly.Ord[size_t(WarpU[W])])].Level < Pp.Sl)
      continue; // (a warp lies in one level)
    for (int U = WarpU[W]; U < WarpU[W + 1] && !Need[size_t(W)]; ++U)
    {
      if (U > WarpU[W] && !Ly.BStart[size_t(U)])
        continue; // (the units of a brick share its origin)
      const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(U)])];
      Need[size_t(W)] = PartNeeds(Pp, BD, G.Level, G.O) ? 1 : 0;
    }
  }
  return Need;
}


/* the decoder's per-unit geometry, a function of the layout (built with it once per stream shape, SharedLayout): per
v7 unit the existing children of its nodes if partial (a byte per node at NodeBase[depth] + node, shared by the units
of a shape: tree and valid extent; the warps look them up instead of testing the children's positions per frame), its
brick's index in its level (x fastest) */
struct dec_geo
{
  std::vector<std::vector<uint8_t>> ExTabs;
  std::vector<const uint8_t*> UEx; // (nullptr: full, or no nodes)
  std::vector<int32_t> BrickIx;
};

static void
BuildDecGeo(const layout& Ly, dec_geo* G)
{
  const plan_desc& D = Ly.Plan.Desc;
  const int NU = D.NUnits;
  G->UEx.assign(size_t(NU), nullptr);
  G->BrickIx.assign(size_t(NU), 0);
  G->ExTabs.clear();
  std::map<std::array<int, 4>, int> Shapes;
  std::vector<int> TabOf(size_t(NU), -1);
  for (int U = 0; U < NU; ++U)
  {
    const unit_geo& Ug = Ly.U[size_t(Ly.Ord[size_t(U)])];
    const level_desc& Lv = D.Levels[Ug.Level];
    const int Nb0 = (Lv.D[0] + D.BrickD[0] - 1) / D.BrickD[0], Nb1 = (Lv.D[1] + D.BrickD[1] - 1) / D.BrickD[1];
    G->BrickIx[size_t(U)] = int32_t((int64_t(Ug.O[2] / D.BrickD[2]) * Nb1 + Ug.O[1] / D.BrickD[1]) * Nb0 + Ug.O[0] / D.BrickD[0]);
    const tree_desc& T = Ly.Plan.Trees[size_t(Ug.Tree)];
    if (Ug.Full || T.Height < 1)
      continue;
    const std::array<int, 4> K = { Ug.Tree, Ug.SbV[0], Ug.SbV[1], Ug.SbV[2] };
    auto It = Shapes.find(K);
    if (It == Shapes.end())
    {
      std::vector<uint8_t> Tab(size_t(T.NodeBase[T.Height]), 0);
      for (int Dd = 0; Dd < T.Height; ++Dd)
        for (int J = 0; J < T.NodeBase[Dd + 1] - T.NodeBase[Dd]; ++J)
          Tab[size_t(T.NodeBase[Dd] + J)] = uint8_t(ExistMask(Ly, Ug, T, Dd, J));
      It = Shapes.emplace(K, int(G->ExTabs.size())).first;
      G->ExTabs.push_back(std::move(Tab));
    }
    TabOf[size_t(U)] = It->second;
  }
  for (int U = 0; U < NU; ++U) // (pointers once the tables stop moving)
    if (TabOf[size_t(U)] >= 0)
      G->UEx[size_t(U)] = G->ExTabs[size_t(TabOf[size_t(U)])].data();
}

/* a stream shape's layout and the decoder's geometry of it */
struct dec_layout
{
  layout Ly;
  dec_geo DG;
};

namespace
{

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

/* (IDX2V7_TL=1) the decoder's parallel regions on a timeline: per region its start (the calling thread, before it),
each thread's entry and exit (its share done, before the region's barrier); printed per decode: wall, the threads'
wake-up delays, busy share, the tail after the median thread (TSC cycles at the TSC rate) */
struct tl_region
{
  const char* Name = "";
  uint64_t Start = 0;
  uint64_t Enter[64], Exit[64];
};
struct tl_log
{
  bool On = getenv("IDX2V7_TL") != nullptr;
  int NR = 0;
  uint64_t T0 = 0;
  std::chrono::steady_clock::time_point C0;
  tl_region R[16];
};
inline tl_log&
TL()
{
  static tl_log L;
  return L;
}
/* (Linux, OpenMP) the decoder's threads on one CPU each for the decode: with as many threads as CPUs in the
process's mask (taskset), threads woken from passive waits were stacked two on a CPU until the scheduler moved one
(the busy time of a 16-thread warp phase x1.2..1.5, wake-ups up to ms late); pinned: x0.68..0.90 decodes. CPUs of the
mask, distinct physical cores first; the threads' masks restored at the end. Not when OMP_PROC_BIND / OMP_PLACES /
GOMP_CPU_AFFINITY is set (the runtime places the threads), or when the mask has fewer CPUs than threads. Whole decodes
only (a part's pinning and unpinning, two system calls per thread, would be a large share of a small part). */
struct thread_binding
{
  int NT = 0;
#if defined(__linux__) && defined(_OPENMP)
  std::vector<int> Cpu;                // (per thread)
  std::vector<pthread_t> Th;           // (per thread)
  std::vector<cpu_set_t> Old;          // (per thread: its mask before)
  std::vector<uint8_t> Bound;          // (per thread)
#endif
  bool On = false;
  void Plan(int N)
  {
    NT = N;
#if defined(__linux__) && defined(_OPENMP)
    static const bool Allowed = !getenv("OMP_PROC_BIND") && !getenv("OMP_PLACES") && !getenv("GOMP_CPU_AFFINITY");
    On = false;
    if (!Allowed || N < 2)
      return;
    cpu_set_t M;
    CPU_ZERO(&M);
    if (sched_getaffinity(0, sizeof(M), &M) || CPU_COUNT(&M) < N)
      return;
    /* (the plan of the last mask and thread count kept: sysfs reads cost ~10 us each) */
    static std::mutex PlanMx;
    static cpu_set_t PlanM;
    static int PlanN = 0;
    static std::vector<int> PlanCpu;
    {
      std::lock_guard<std::mutex> Lk(PlanMx);
      if (PlanN == N && CPU_EQUAL(&PlanM, &M))
      {
        Cpu = PlanCpu;
        Th.assign(size_t(N), pthread_t());
        Old.assign(size_t(N), cpu_set_t());
        Bound.assign(size_t(N), 0);
        On = int(Cpu.size()) == N;
        return;
      }
    }
    /* distinct physical cores first (core id, package id from sysfs), then their siblings */
    std::vector<std::pair<int, int>> Cores; // (cpu, core key)
    for (int C = 0; C < CPU_SETSIZE; ++C)
      if (CPU_ISSET(C, &M))
      {
        int Key = C;
        char Pth[128];
        int Core = -1, Pkg = 0;
        snprintf(Pth, sizeof(Pth), "/sys/devices/system/cpu/cpu%d/topology/core_id", C);
        if (FILE* F = fopen(Pth, "r"))
        {
          if (fscanf(F, "%d", &Core) != 1)
            Core = -1;
          fclose(F);
        }
        snprintf(Pth, sizeof(Pth), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", C);
        if (FILE* F = fopen(Pth, "r"))
        {
          if (fscanf(F, "%d", &Pkg) != 1)
            Pkg = 0;
          fclose(F);
        }
        if (Core >= 0)
          Key = Pkg * 1000000 + Core;
        Cores.push_back({ C, Key });
      }
    Cpu.clear();
    std::vector<int> Seen;
    for (int Pass = 0; Pass < 2 && int(Cpu.size()) < N; ++Pass)
      for (const auto& X : Cores)
      {
        if (int(Cpu.size()) >= N)
          break;
        const bool New = std::find(Seen.begin(), Seen.end(), X.second) == Seen.end();
        if ((Pass == 0) != New || std::find(Cpu.begin(), Cpu.end(), X.first) != Cpu.end())
          continue;
        Cpu.push_back(X.first);
        Seen.push_back(X.second);
      }
    Th.assign(size_t(N), pthread_t());
    Old.assign(size_t(N), cpu_set_t());
    Bound.assign(size_t(N), 0);
    On = int(Cpu.size()) == N;
    std::lock_guard<std::mutex> Lk(PlanMx);
    PlanM = M;
    PlanN = N;
    PlanCpu = Cpu;
#endif
  }
  /* (in a parallel region) the calling thread to its CPU */
  void Bind()
  {
#if defined(__linux__) && defined(_OPENMP)
    if (!On)
      return;
    const int T = omp_get_thread_num();
    if (T >= NT || Bound[size_t(T)])
      return;
    Th[size_t(T)] = pthread_self();
    if (pthread_getaffinity_np(Th[size_t(T)], sizeof(cpu_set_t), &Old[size_t(T)]))
      return;
    cpu_set_t S;
    CPU_ZERO(&S);
    CPU_SET(Cpu[size_t(T)], &S);
    Bound[size_t(T)] = pthread_setaffinity_np(Th[size_t(T)], sizeof(S), &S) == 0;
#endif
  }
  /* (after the last region) the threads' masks back */
  void Restore()
  {
#if defined(__linux__) && defined(_OPENMP)
    if (!On)
      return;
    for (int T = 0; T < NT; ++T)
      if (Bound[size_t(T)])
      {
        pthread_setaffinity_np(Th[size_t(T)], sizeof(cpu_set_t), &Old[size_t(T)]);
        Bound[size_t(T)] = 0;
      }
#endif
  }
};

inline int
TlThread()
{
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}
inline int
TlBegin(const char* Name)
{
  tl_log& L = TL();
  if (!L.On || L.NR >= 16)
    return -1;
  tl_region& R = L.R[L.NR];
  R.Name = Name;
  memset(R.Enter, 0, sizeof(R.Enter));
  memset(R.Exit, 0, sizeof(R.Exit));
  R.Start = CyNow();
  return L.NR++;
}
inline void
TlEnter(int I)
{
  if (I >= 0 && TlThread() < 64)
    TL().R[I].Enter[TlThread()] = CyNow();
}
inline void
TlExit(int I)
{
  if (I >= 0 && TlThread() < 64)
    TL().R[I].Exit[TlThread()] = CyNow();
}
void
TlReset()
{
  tl_log& L = TL();
  if (!L.On) // (diagnostic only: concurrent decodes would race on the shared log)
    return;
  L.NR = 0;
  L.T0 = CyNow();
  L.C0 = std::chrono::steady_clock::now();
}
void
TlPrint(int NT)
{
  tl_log& L = TL();
  if (!L.On)
    return;
  const double Ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - L.C0).count();
  const double Us = Ns > 0 ? double(CyNow() - L.T0) / Ns * 1e3 : 3500; // (cycles per microsecond)
  double SumWall = 0, SumIdle = 0;
  std::string Out = "v7 tl (us):";
  for (int I = 0; I < L.NR; ++I)
  {
    const tl_region& R = L.R[I];
    std::vector<double> Wk, Bz, Ex;
    for (int T = 0; T < std::min(NT, 64); ++T)
      if (R.Enter[T] && R.Exit[T])
      {
        Wk.push_back(double(R.Enter[T] - R.Start) / Us);
        Bz.push_back(double(R.Exit[T] - R.Enter[T]) / Us);
        Ex.push_back(double(R.Exit[T] - R.Start) / Us);
      }
    if (Ex.empty())
      continue;
    std::sort(Wk.begin(), Wk.end());
    std::sort(Ex.begin(), Ex.end());
    double SB = 0;
    for (double B : Bz)
      SB += B;
    const double Wall = Ex.back(), Idle = Wall * double(NT) - SB;
    SumWall += Wall;
    SumIdle += Idle;
    char B[256];
    snprintf(B, sizeof(B), " | %s wall %.0f threads %d wake med %.0f max %.0f busy avg %.0f tail %.0f idle %.0f%%", R.Name,
             Wall, int(Ex.size()), Wk[Wk.size() / 2], Wk.back(), SB / double(Bz.size()), Ex.back() - Ex[Ex.size() / 2],
             100.0 * Idle / (Wall * double(NT)));
    Out += B;
  }
  char B[128];
  snprintf(B, sizeof(B), " | regions %.0f us, idle %.0f thread-us (%.0f%%)", SumWall, SumIdle,
           SumWall > 0 ? 100.0 * SumIdle / (SumWall * double(NT)) : 0.0);
  fprintf(stderr, "%s%s\n", Out.c_str(), B);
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
  idx2v7::BuildModel(Hist, &M->F, &M->Cum, Out);
}

/* the decoder's tables of the contexts, one by one (ParseModel with a model_fill: the caller fills them, e.g. in a
parallel region it runs anyway); E32 null: nothing to fill (the tables hold this model already) */
struct model_fill
{
  uint32_t* E32 = nullptr;
  uint8_t* StP = nullptr;
  const int16_t* CtxIx = nullptr;
  const uint8_t *CodeQ = nullptr, *CodeA = nullptr;
  int NBk = 0, BS = 0, Stride = 0;
  void Fill(int C) const;
};

/* the decoder's tables (Defer: filled by the caller, which must fill every context 0 .. NCtx before decoding) */
bool
ParseModel(bit_in& Br, model* M, std::string* Err, int NT = 1, model_fill* Defer = nullptr)
{
  M->BS = 3;
  M->NBk = 4096 >> 3;
  M->Stride = M->NBk + 64;
  if (Defer)
    *Defer = model_fill();
  /* the decoding thread's tables, kept across calls: per context what its table holds (0 unknown, 1 the "invalid"
  fill, 2 a model's table), and the model bytes they were built from: a call on the same model (parts of one stream)
  rebuilds nothing, another model refills only the contexts it does not use that held a table (the 4.4 MB of tables
  were 10-14% of a small part) */
  static thread_local std::unique_ptr<uint32_t[]> E32B; // (not zeroed: every context's table is written first)
  static thread_local size_t E32N = 0;
  static thread_local std::vector<uint8_t> E32St, LastModel;
  const size_t Need = size_t(NCtx + 1) * size_t(M->Stride);
  if (E32N != Need)
  {
    E32B.reset(new uint32_t[Need]);
    E32N = Need;
    E32St.assign(size_t(NCtx + 1), 0);
    LastModel.clear();
  }
  M->E32 = E32B.get();
  if (Br.Pos == 0 && !LastModel.empty() && LastModel.size() == Br.Size && !memcmp(LastModel.data(), Br.B, Br.Size))
    return true;
  LastModel.clear();
  /* the contexts' codes (sequential), then the tables (in parallel; contexts without a table decode symbol 127) */
  static thread_local model_codes Mc;
  if (!ParseModelCodes(Br, &Mc, Err))
    return false;
  if (getenv("IDX2V7_PROF"))
    fprintf(stderr, "v7 model: %u contexts used\n", Mc.NUsed);
  model_fill Mf; // (the thread-local buffers by pointer: the pool threads have their own)
  Mf.E32 = M->E32;
  Mf.StP = E32St.data();
  Mf.CtxIx = Mc.CtxIx.data();
  Mf.CodeQ = Mc.CodeQ.data();
  Mf.CodeA = Mc.CodeA.data();
  Mf.NBk = M->NBk;
  Mf.BS = M->BS;
  Mf.Stride = M->Stride;
  if (Br.Size > 0) // (Defer: the caller fills every context before it decodes)
    LastModel.assign(Br.B, Br.B + Br.Size);
  if (Defer)
  {
    *Defer = Mf;
    return true;
  }
#pragma omp parallel for num_threads(NT) schedule(dynamic, 32) if (NT > 1)
  for (int C = 0; C <= NCtx; ++C)
    Mf.Fill(C);
  return true;
}

void
model_fill::Fill(int C) const
{
  uint32_t* Tb = E32 + size_t(C) * size_t(Stride);
  const int I = CtxIx[size_t(C)];
  if (I < 0)
  {
    if (StP[C] != 1)
    {
      for (int K = 0; K < NBk; ++K)
        Tb[K] = 127u | (4096u << 7);
      StP[C] = 1;
    }
    return;
  }
  StP[C] = 2;
  const int A = CodeA[size_t(I)];
  uint16_t F[128], Cum[136];
  NormCodes(CodeQ + size_t(I) * 128, A, F);
  uint16_t Cm = 0;
  for (int S = 0; S < A; ++S)
  {
    Cum[S] = Cm;
    Cm = uint16_t(Cm + F[S]);
  }
  Cum[A] = 4096;
  Cum[A + 1] = Cum[A + 2] = Cum[A + 3] = 0xFFFF; // (sentinels: the searches read up to 3 entries ahead)
  int S = 0;
  for (int Bk = 0; Bk < NBk; ++Bk)
  {
    const uint32_t S0 = uint32_t(Bk) << BS, S1 = S0 + (1u << BS) - 1u;
    while (Cum[S + 1] <= S0)
      ++S;
    Tb[Bk] = Cum[S + 1] > S1 ? uint32_t(S) | (uint32_t(F[S]) << 7) | (uint32_t(Cum[S]) << 20) : uint32_t(S);
  }
  memcpy(Tb + NBk, Cum, size_t(A + 4) * 2);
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

/* the effect of a decoded symbol, by (Ps, symbol), leaves and internal children: bits 0-7 the leaf byte or the child's
plane (int8, -1 insignificant), bits 8-10 the previous-sibling state of the next child, bit 11 at Ps, bit 12 invalid.
A leaf byte: W | lead << 5, W the tail bits of the leaf (the sign and the bits below the leading ones), lead its
leading bits (plane Pc >= 1: W = Pc, lead = 2 + its refinement bit; plane 0: W = 1, lead = 1): magnitude
(lead << W | tail) >> 1, the sign the tail's bit 0; 0xFF insignificant (bytes of significant leaves are below 0x80) */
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
          uint32_t B = Lf ? (Pc < 0 ? 0xFFu : Pc >= 1 ? uint32_t(Pc) | 0x40u | (uint32_t(Sy & 1) << 5) : 0x21u)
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

/* per leaf byte (W | lead << 5, see effect_tabs; 0xFF insignificant): the tail bits it takes (W: the sign and the bits
below the leading ones), its magnitude without them, the mask of those bits, all ones if significant */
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
      const uint32_t W = B & 31u, Ld = B >> 5;
      const bool Sig = B < 0x80u && W >= 1 && Ld >= 1;
      L->Mg[B] = Sig ? Ld << (W - 1) : 0u;
      L->Mk[B] = Sig ? (1u << (W - 1)) - 1u : 0u;
      L->Nb[B] = Sig ? W : 0u;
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
    4 KB page per row of a brick (TLB misses), and fewer page faults */
    const size_t HP = size_t(2) << 20;
    if (Cap >= 2 * HP)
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
  hardware prefetchers do not follow) */
  constexpr int EncPf = 1;
  for (int Z = 0; Z < 16; ++Z)
  {
    const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
    if (Z + EncPf < 16)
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
  return Hd.Magic == stream_header().Magic && !StreamRefusal(Hd.Version, Hd.Flags) && Hd.TotalBytes <= Bytes;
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
    snprintf(B, sizeof(B), " %s %.2f", Name, std::chrono::duration<double, std::milli>(T1 - T0).count());
    Line += B;
    T0 = T1;
  }
  void Print(const char* Tag)
  {
    if (On)
      fprintf(stderr, "%s ms:%s\n", Tag, Line.c_str());
  }
};

/* the v7 lifting kernels (idx2V7Lift: one pass over memory per call) for single-pass levels lifting X and Y (other
levels: idx2BrickCoder's Forward/InverseBrickLift) */
inline bool
NewLiftLevel(const plan_desc& D, int L)
{
  return D.Levels[L].Passes == 1 && (D.Axes & 3) == 3;
}

/* the separable multi-level lifting along Z of a whole array (in parallel over chunks of lanes) */
template <typename Real> void
SepLiftZ(bool Forward, Real* A, const int* N3, int NPasses, int NT, const void* Src, bool SrcF64, double Center, double AddC)
{
  const int64_t PS = int64_t(N3[0]) * N3[1];
  const int64_t Ch = 4 * int64_t(SepChunk(N3[2], int(sizeof(Real)))); // (a task: whole chunks)
  const int64_t NCh = (PS + Ch - 1) / Ch;
  const int Ts = Forward ? -1 : TlBegin("sepz");
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    TlEnter(Ts);
#pragma omp for schedule(dynamic, 1) nowait
    for (int64_t C = 0; C < NCh; ++C)
      Lift97ZSep<Real>(Forward, A, N3[2], PS, NPasses, C * Ch, std::min(PS, (C + 1) * Ch), Src, SrcF64, Center, AddC);
    TlExit(Ts);
  }
}

/* XY planes, then Z (when lifted): forward (from Src minus Center when not null) or inverse (+ AddC at the end; with
OutD, Z lifted: the final values to OutD as double(value) + OutC) */
template <typename Real> void
LiftLevel(bool Forward, Real* A, const int* LD, int Axes, int NT, const void* Src, bool SrcF64, double Center, double AddC,
          const low_pass<Real>* LL = nullptr, double* OutD = nullptr, double OutC = 0)
{
  const int64_t PS = int64_t(LD[0]) * LD[1];
  const bool HasZ = (Axes & 4) && LD[2] > 1;
  /* lanes per Z task (4096: smaller tasks were slower, e.g. 256^3 at 16 threads 2.3 ms with 512 vs 1.3) */
  const int64_t Ch = 4096;
  const int64_t NCh = (PS + Ch - 1) / Ch;
  if (!Forward && HasZ && NT == 1 && LD[2] >= 32)
  { // (inverse, one thread: XY then Z in one sweep over z, the same values)
    Lift97XYZInv1<Real>(A, LD, LL, AddC, OutD, OutC);
    return;
  }
  if (!Forward && HasZ)
  { // (inverse: XY first, then Z with the center)
    const uint64_t T0 = CyNow();
    const int Ta = TlBegin("xy");
#pragma omp parallel num_threads(NT) if (NT > 1)
    {
      TlEnter(Ta);
#pragma omp for schedule(dynamic, 1) nowait
      for (int Z = 0; Z < LD[2]; ++Z)
        Lift97XY<Real>(false, A, LD[0], LD[1], LD[0], PS, Z, Z + 1, nullptr, false, 0, 0, LL, true);
      TlExit(Ta);
    }
    const uint64_t T1 = CyNow();
    const int Tb = TlBegin("z");
#pragma omp parallel num_threads(NT) if (NT > 1)
    {
      TlEnter(Tb);
#pragma omp for schedule(dynamic, 1) nowait
      for (int64_t C = 0; C < NCh; ++C) // (the planes scaled by the XY lifting's last writes)
        Lift97Z<Real>(false, A, LD[2], PS, C * Ch, std::min(PS, (C + 1) * Ch), AddC, OutD, OutC, NT >= 4, true);
      TlExit(Tb);
    }
    static const bool Prof = getenv("IDX2V7_PROF") != nullptr;
    if (Prof)
      fprintf(stderr, "v7 lift inv %dx%dx%d Mcycles: xy %.1f z %.1f\n", LD[0], LD[1], LD[2], (T1 - T0) / 1e6,
              (CyNow() - T1) / 1e6);
    return;
  }
  const int Tx = Forward ? -1 : TlBegin("xy");
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    TlEnter(Tx);
#pragma omp for schedule(dynamic, 1) nowait
    for (int Z = 0; Z < LD[2]; ++Z)
      Lift97XY<Real>(Forward, A, LD[0], LD[1], LD[0], PS, Z, Z + 1, Src, SrcF64, Center, Forward ? 0 : AddC,
                     Forward ? nullptr : LL);
    TlExit(Tx);
  }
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
        if (Ax == 2)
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
#if !defined(__AVX2__)
  std::vector<uint64_t> Rcp((size_t(1) << RansQ) + 1, 0);
  for (uint64_t F = 1; F <= (uint64_t(1) << RansQ); ++F)
    Rcp[size_t(F)] = ((uint64_t(1) << 45) + F - 1) / F;
#endif
  /* per key: frequency | cumulative << 16 (one load) */
  std::vector<uint32_t> FC(Mo.F.size());
  for (size_t K = 0; K < FC.size(); ++K)
    FC[K] = uint32_t(Mo.F[K]) | (uint32_t(Mo.Cum[K]) << 16);
  /* 1 / F in double (F <= 4096; [4096]: the no-symbol step) for the vector encoder's quotients */
  std::vector<double> RcpD((size_t(1) << RansQ) + 1, 0.0);
  for (size_t F = 1; F < RcpD.size(); ++F)
    RcpD[F] = 1.0 / double(F);
  /* the warps: ranges of units of about equal decoding work (symbols + coefficients / 4), one per 32768 symbols (no
  minimum count: a warp's 32 states cost ~140 bytes when they carry no tails, and the decoder spreads the value
  placement of large warps over its threads). With fewer symbols than coefficients / 4 (low rates), the coefficient
  term is scaled to the symbols' total: a warp's symbols are decoded serially, its values are not (unscaled, the
  empty units of level 0 took most warps at low rates, and one coarse warp most symbols) */
  std::vector<uint64_t> Cost(size_t(NU) + 1, 0);
  uint64_t TotSym = 0, TotC4 = 0;
  for (int I = 0; I < NU; ++I)
  {
    TotSym += Uo[size_t(I)].NSym;
    TotC4 += uint64_t(Ly.Plan.Trees[size_t(Ly.U[size_t(Ly.Ord[size_t(I)])].Tree)].NLeaves) / 4;
  }
  const uint64_t WSym = TotSym < TotC4 ? TotC4 : 1, WC4 = TotSym < TotC4 ? TotSym : 1; // (symbols x WSym + coefs / 4 x WC4)
  for (int I = 0; I < NU; ++I)
  {
    const unit_out& Uu = Uo[size_t(I)];
    const tree_desc& T = Ly.Plan.Trees[size_t(Ly.U[size_t(Ly.Ord[size_t(I)])].Tree)];
    Cost[size_t(I) + 1] = Cost[size_t(I)] + Uu.NSym * WSym + uint64_t(T.NLeaves) / 4 * WC4;
  }
  /* per level: its share of the warps (at least one), each a range of units of about equal decoding work */
  const int NWt = int(std::max<uint64_t>(1, (TotSym + 32767) / 32768));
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
    /* the cuts that make the level's largest warp the smallest (its bricks or columns kept whole): the least bound T
    for which packing the groups in order, a new warp whenever the next group would pass T, takes at most Nl warps
    (binary search on T). Cutting at equal-cost targets left warps up to 1.4x the mean on the coarse levels, whose few
    large bricks fall unevenly between targets (the GPU's KBfs7 and a 16-thread decode wait for the largest warp) */
    const int NG = int(Bs.size());
    auto GEnd = [&](int G) { return G + 1 < NG ? Cost[size_t(Bs[size_t(G) + 1])] : C1; };
    uint64_t Lo = 0;
    for (int G = 0; G < NG; ++G)
      Lo = std::max(Lo, GEnd(G) - Cost[size_t(Bs[size_t(G)])]);
    auto Pack = [&](uint64_t T, std::vector<int>* Cuts) {
      int N = 1;
      uint64_t S = C0;
      for (int G = 1; G < NG; ++G)
        if (GEnd(G) - S > T)
        {
          if (Cuts)
            Cuts->push_back(Bs[size_t(G)]);
          S = Cost[size_t(Bs[size_t(G)])];
          ++N;
        }
      return N;
    };
    uint64_t Hi = std::max(Lo, C1 - C0);
    while (Lo < Hi)
    {
      const uint64_t Mid = Lo + (Hi - Lo) / 2;
      if (Pack(Mid, nullptr) <= Nl)
        Hi = Mid;
      else
        Lo = Mid + 1;
    }
    WarpU.push_back(U0);
    Pack(Lo, &WarpU);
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
      for (int Pass = 0; Pass < 2; ++Pass)
      for (int U = U0; U < U1; ++U)
      {
        const unit_out& Uu = Uo[size_t(U)];
        if (!Uu.E || !Uu.NFx)
          continue;
        if (Ly.U[size_t(Ly.Ord[size_t(U)])].Full != (Pass == 0))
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
        const __m256d Two31h = _mm256_set1_pd(2147483648.5);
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
              const __m256d Xl = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(Sx)), Two31h);
              const __m256d Xh = _mm256_add_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(Sx, 1)), Two31h);
              const __m128i Ql = _mm256_cvttpd_epi32(_mm256_mul_pd(Xl, _mm256_loadu_pd(RcB + O + 8 * V)));
              const __m128i Qh = _mm256_cvttpd_epi32(_mm256_mul_pd(Xh, _mm256_loadu_pd(RcB + O + 8 * V + 4)));
              const __m256i Q = _mm256_set_m128i(Qh, Ql);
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
#else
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
#endif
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
  /* the directory and the model */
  std::vector<uint8_t> Model;
  PutVar(Model, uint64_t(NW));
  for (int W = 0; W < NW; ++W)
  {
    PutVar(Model, uint64_t(WarpU[size_t(W) + 1] - WarpU[size_t(W)]));
    PutVar(Model, Wo[size_t(W)].Words.size());
    PutVar(Model, Wo[size_t(W)].TailBytes);
    PutVar(Model, (StateBits[size_t(W)] + 31) / 32);
  }
  Model.insert(Model.end(), MBits.Data(), MBits.Data() + MBits.Bytes());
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
/* the tail bits of N (a multiple of 32) leaf bytes: per significant leaf (byte != 0xFF) its W (bits 0-4) */
inline uint64_t
LeafTailBits(const uint8_t* L, int N)
{
  const __m256i KFF = _mm256_set1_epi8(-1), K31 = _mm256_set1_epi8(31);
  __m256i Acc = _mm256_setzero_si256();
  for (int I = 0; I < N; I += 32)
  {
    const __m256i B = _mm256_loadu_si256((const __m256i*)(L + I));
    const __m256i W = _mm256_andnot_si256(_mm256_cmpeq_epi8(B, KFF), _mm256_and_si256(B, K31));
    Acc = _mm256_add_epi64(Acc, _mm256_sad_epu8(W, _mm256_setzero_si256()));
  }
  alignas(32) uint64_t T[4];
  _mm256_store_si256((__m256i*)T, Acc);
  return T[0] + T[1] + T[2] + T[3];
}

/* 8 table entries T[Ix] for the symbol steps, by 8 scalar loads: AVX2's gather (vpgatherdd) is microcoded on Zen 2,
and the steps are bound by their micro-ops more than by the lookups' latency (two hardware threads on one core:
x1.15..1.19 the leaf steps' throughput; two warps' steps interleaved in one thread: slower). 1 thread x0.976..0.989,
leaf steps x0.94..0.96 */
inline __m256i
Gather8(const uint32_t* T, __m256i Ix)
{
  const __m128i Lo = _mm256_castsi256_si128(Ix), Hi = _mm256_extracti128_si256(Ix, 1);
  const uint64_t A = uint64_t(_mm_cvtsi128_si64(Lo)), B = uint64_t(_mm_extract_epi64(Lo, 1)),
                 C = uint64_t(_mm_cvtsi128_si64(Hi)), D = uint64_t(_mm_extract_epi64(Hi, 1));
  __m128i R0 = _mm_cvtsi32_si128(int(T[uint32_t(A)]));
  R0 = _mm_insert_epi32(R0, int(T[A >> 32]), 1);
  R0 = _mm_insert_epi32(R0, int(T[uint32_t(B)]), 2);
  R0 = _mm_insert_epi32(R0, int(T[B >> 32]), 3);
  __m128i R1 = _mm_cvtsi32_si128(int(T[uint32_t(C)]));
  R1 = _mm_insert_epi32(R1, int(T[C >> 32]), 1);
  R1 = _mm_insert_epi32(R1, int(T[uint32_t(D)]), 2);
  R1 = _mm_insert_epi32(R1, int(T[D >> 32]), 3);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(R0), R1, 1);
}

/* 8 values of a row of 16-leaf units (magnitudes below 2^31) from their leaf bytes (W | lead << 5, 0xFF
insignificant) and the tails at bit Pr: magnitude (lead << W | tail) >> 1, the sign the tail's bit 0 */
inline __m256
Vals8(const uint8_t* L8, __m256 Wv, uint64_t& Pr, const uint8_t* Tp, __m256 BiasV)
{
  const __m256i Zero = _mm256_setzero_si256(), One = _mm256_set1_epi32(1), K31 = _mm256_set1_epi32(31),
                K32 = _mm256_set1_epi32(32), K80 = _mm256_set1_epi32(0x80);
  const __m256i Bb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)L8));
  const __m256i Sig = _mm256_cmpgt_epi32(K80, Bb);
  const __m256i Wd = _mm256_and_si256(_mm256_and_si256(Bb, K31), Sig);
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
  const __m256i Mg = _mm256_srli_epi32(_mm256_or_si256(_mm256_sllv_epi32(_mm256_srli_epi32(Bb, 5), Wd), Val), 1);
  const __m256 F = _mm256_mul_ps(_mm256_add_ps(_mm256_cvtepi32_ps(Mg), BiasV), Wv);
  return _mm256_castsi256_ps(_mm256_and_si256(_mm256_xor_si256(_mm256_castps_si256(F), _mm256_slli_epi32(Val, 31)), Sig));
}

/* the tail bits of 8 leaf bytes (as LeafTailBits) */
inline uint32_t
LeafTailBits8(const uint8_t* L8)
{
  const __m128i B = _mm_loadl_epi64((const __m128i*)L8);
  const __m128i W = _mm_andnot_si128(_mm_cmpeq_epi8(B, _mm_set1_epi8(-1)), _mm_and_si128(B, _mm_set1_epi8(31)));
  return uint32_t(_mm_cvtsi128_si32(_mm_sad_epu8(W, _mm_setzero_si128()))); // (the low 8 bytes' sum)
}
#endif

/* the tail bits of the leaf bytes [L, L + N) (a tree's padding leaves are 0xFF: none) */
inline uint64_t
LeafBits(const uint8_t* L, int64_t N, const leaf_tab& Lt)
{
  uint64_t P = 0;
  int64_t J = 0;
#if defined(__AVX2__)
  J = N & ~int64_t(31);
  if (J)
    P += LeafTailBits(L, int(J));
#endif
  for (; J < N; ++J)
    P += Lt.Nb[L[J]];
  return P;
}

/* the indices I in [0, N) whose positions O + I * S (S > 0) lie in [Lo, Hi]: [*A, *B] (none: *A > *B) */
inline void
InRange(int O, int S, int N, int Lo, int Hi, int* A, int* B)
{
  *A = Lo <= O ? 0 : (Lo - O + S - 1) / S;
  *B = Hi < O ? -1 : std::min(N - 1, (Hi - O) / S);
}

struct uinfo
{
  const unit_geo* G;
  const tree_desc* T;
  const uint16_t* LeafR;
  const uint8_t* Ex; // (a partial unit: its existing children per node, at T->NodeBase[depth] + node; null if full)
  uint32_t LeafOff;
};

/* a decoding thread's buffers (the units, frames, leaf bytes, tails and words of its warp; the brick and column
scratch of the value chunks it runs) */
struct dec_ws
{
  std::vector<uinfo> Ui;
  dframes FA, FB;
  std::vector<uint8_t> LeafB, Tails;
  std::vector<uint16_t> Wpad;
  std::vector<float> BrickBuf, ColBuf;
};

/* the OpenMP thread number (0 without OpenMP) */
inline int
ThreadId()
{
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

/* Row[2 i] = L[i], i < N, the odd samples kept (reads and writes no sample past Row[2 (N - 1)]) */
template <typename Real> inline void
PutEvenRow(Real* Row, const Real* L, int N)
{
  for (int I = 0; I < N; ++I)
    Row[2 * I] = L[I];
}
#if defined(__AVX2__)
inline void
PutEvenRow(float* Row, const float* L, int N)
{
  int I = 0;
  for (; I + 9 <= N; I += 8) // (Row[2 I .. 2 I + 15] read and written back)
  {
    const __m256 R0 = _mm256_loadu_ps(Row + 2 * I), R1 = _mm256_loadu_ps(Row + 2 * I + 8), Lv = _mm256_loadu_ps(L + I);
    const __m256 Od = _mm256_castpd_ps(
      _mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(R0, R1, _MM_SHUFFLE(3, 1, 3, 1))), 0xD8));
    const __m256 Lo = _mm256_unpacklo_ps(Lv, Od), Hi = _mm256_unpackhi_ps(Lv, Od);
    _mm256_storeu_ps(Row + 2 * I, _mm256_permute2f128_ps(Lo, Hi, 0x20));
    _mm256_storeu_ps(Row + 2 * I + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
  }
  for (; I < N; ++I)
    Row[2 * I] = L[I];
}
#endif

/* the inverse XY then Z lifting (LiftLevel's) of a box of N samples inside an array (rows RowS, planes PlS apart).
The Z lifting takes the lanes from the box's first to its last (with the array's columns between the box's rows: in
chunks of 4096 as LiftLevel's; one call per row of a small box was slower), lanes being independent */
template <typename Real> void
LiftBox(Real* A, const int* N, int64_t RowS, int64_t PlS, int Axes, int NT, double AddC)
{
  const bool HasZ = (Axes & 4) && N[2] > 1;
  const bool Thin = N[0] < 32 && N[1] >= 8; // (an x-slice's boxes: their X lifting with lanes along Y)
  /* (as LiftLevel: the Z lifting's scale stage applied by the XY lifting's last writes, the same products; the box's
  first plane is even, its planes' parities the level's) */
  const bool ZFuse = HasZ && !Thin;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
  for (int Z = 0; Z < N[2]; ++Z)
    if (Thin)
      Lift97XYThin<Real>(A, N[0], N[1], RowS, PlS, Z, Z + 1, HasZ ? 0 : AddC);
    else
      Lift97XY<Real>(false, A, N[0], N[1], RowS, PlS, Z, Z + 1, nullptr, false, 0, HasZ ? 0 : AddC, nullptr, ZFuse);
  if (HasZ)
  {
    const int64_t NL = int64_t(N[1] - 1) * RowS + N[0], Ch = 4096, NCh = (NL + Ch - 1) / Ch;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
    for (int64_t C = 0; C < NCh; ++C)
      Lift97Z<Real>(false, A, N[2], PlS, C * Ch, std::min(NL, (C + 1) * Ch), AddC, nullptr, 0, false, ZFuse);
  }
}

/* a part's windows (decoded), coarse to fine (part_plan): per level the low pass of its lifting box from the coarser
level's box (exact there), the box's inverse lifting with the whole level's kernels (levels LiftLevel does not lift:
the whole window, InverseBrickLift, the low pass zero past the coarser box), then the separable axes and the output
grid's samples. The center is added where the whole decoder adds it at full resolution (level 0's lifting without
separable axes, else the last separable sweep, for an output of the transform's type), so a full-resolution part
equals the whole decoding's samples when that one lifts the separable Z at the end (fewer than 4 threads); else at
the output, in double. */
/* the coarsest level's lifted samples, kept for the next parts of a stream (process-wide, the 2 most recent): every part
finer than the coarsest level decodes and lifts it whole (its warps and its multi-pass lifting: 15-40% of a small
part), and they depend only on the bytes a coarse_view lists: the header, the model region (the warp directory and
the model), the exponents of the level's units, its warps' symbol segments and tails. A hit compares them all. */
struct coarse_view
{
  const uint8_t* P[5];
  size_t N[5];
  int RealBytes;
  size_t ArrBytes;
};
struct coarse_entry
{
  std::vector<uint8_t> Key[5];
  int RealBytes = 0;
  size_t ArrBytes = 0;
  std::unique_ptr<scratch> Arr; // (the part's own array of the level, handed over: no copy; none: a stream seen once,
                                // whose first part lifted the level by boxes)
};
static std::mutex CoarseM;
static std::vector<std::shared_ptr<const coarse_entry>> CoarseC; // (the most recent last)
constexpr size_t CoarseMaxBytes = size_t(256) << 20;             // (an entry's key + samples at most)

static bool
CoarseSame(const coarse_entry& E, const coarse_view& V)
{
  bool Same = E.RealBytes == V.RealBytes && E.ArrBytes == V.ArrBytes;
  for (int K = 0; K < 5 && Same; ++K)
    Same = E.Key[K].size() == V.N[K] && (V.N[K] == 0 || !memcmp(E.Key[K].data(), V.P[K], V.N[K]));
  return Same;
}

static std::shared_ptr<const coarse_entry>
CoarseFind(const coarse_view& V)
{
  std::lock_guard<std::mutex> G(CoarseM);
  for (size_t I = 0; I < CoarseC.size(); ++I)
    if (CoarseSame(*CoarseC[I], V))
    {
      std::shared_ptr<const coarse_entry> H = CoarseC[I];
      CoarseC.erase(CoarseC.begin() + std::ptrdiff_t(I));
      CoarseC.push_back(H);
      return H;
    }
  return nullptr;
}

/* an entry (Arr: the lifted level; none: the stream marked as seen), in place of one with the same key */
static void
CoarseStore(const coarse_view& V, std::unique_ptr<scratch> Arr)
{
  size_t Tot = V.ArrBytes;
  for (int K = 0; K < 5; ++K)
    Tot += V.N[K];
  if (Tot > CoarseMaxBytes)
    return;
  std::shared_ptr<coarse_entry> E = std::make_shared<coarse_entry>();
  for (int K = 0; K < 5; ++K)
    E->Key[K].assign(V.P[K], V.P[K] + V.N[K]);
  E->RealBytes = V.RealBytes;
  E->ArrBytes = V.ArrBytes;
  E->Arr = std::move(Arr);
  std::lock_guard<std::mutex> G(CoarseM);
  for (size_t I = 0; I < CoarseC.size(); ++I)
    if (CoarseSame(*CoarseC[I], V))
    {
      CoarseC.erase(CoarseC.begin() + std::ptrdiff_t(I));
      break;
    }
  constexpr size_t MaxEntries = 2;
  if (CoarseC.size() >= MaxEntries)
    CoarseC.erase(CoarseC.begin());
  CoarseC.push_back(E);
}

/* decoded warps for the next parts of a stream (a repeated small part is mostly its warps' symbols): per stream (its
header and model region, compared exactly) the warps its parts decoded, each with its units' exponents and its symbol
segment (compared exactly at a lookup), its leaf bytes (+ 8 bytes 0xFF: read in place by a hit), its lanes' final
states and its units' first tail bits (a hit places its runs without counting the tail bits of the units before them).
A stream's first part only marks it (a one-off part copies nothing); 256 MB at most (the least recently used warps
dropped), the 2 most recent streams. */
struct warp_entry
{
  std::vector<uint8_t> Exps, Seg, Leaf;
  std::vector<uint64_t> UTail; // per unit its first tail bit, then the warp's tail bits
  uint32_t X[NLanes];
  uint64_t Tick = 0;
};
/* a stream's session, from its second part on (filled once, then read only): its warp directory (and where the model
codes start), every unit's exponent, the warps' segment / payload offsets and state lengths, per warp its level and
its bricks' bounding box (origins: the parts' quick test of a warp) */
struct warp_session
{
  int NW = 0;
  size_t ModelPos = 0;
  std::vector<int> WarpU;
  std::vector<uint32_t> NWords, TailB, SWords, StateBits;
  std::vector<uint8_t> Exps;
  std::vector<uint64_t> SegOff, PayOff;
  std::vector<std::array<int, 7>> Box; // (level, origin lo x y z, origin hi x y z)
};
struct warp_stream
{
  std::vector<uint8_t> Hd, Model, Table; // (the key: the header, the model region, the exponent table)
  std::unordered_map<int, std::shared_ptr<warp_entry>> W;
  std::shared_ptr<const warp_session> Ses;
};
static std::mutex WarpM;
static std::vector<std::shared_ptr<warp_stream>> WarpS; // (the most recent last)
static size_t WarpBytes = 0;
static uint64_t WarpTick = 0;
constexpr size_t WarpMaxBytes = size_t(256) << 20;

static size_t
WarpSize(const warp_entry& E)
{
  return E.Exps.size() + E.Seg.size() + E.Leaf.size() + E.UTail.size() * sizeof(uint64_t) + sizeof(warp_entry) + 64;
}

/* the stream's entry (*Seen: a part of it was decoded before; else the stream is marked now) */
static std::shared_ptr<warp_stream>
WarpStreamOf(const uint8_t* In, size_t Bytes, const stream_header& Hd, bool* Seen)
{
  const uint8_t* M = In + Hd.ModelOffset;
  const size_t Mn = size_t(Hd.ModelBytes);
  const uint8_t* Tb = In + Hd.TableOffset;
  const size_t Tn = std::min<size_t>(size_t((Hd.TableBits + 7) / 8), Bytes - size_t(Hd.TableOffset));
  std::lock_guard<std::mutex> G(WarpM);
  for (size_t I = 0; I < WarpS.size(); ++I)
  {
    const warp_stream& S = *WarpS[I];
    if (S.Hd.size() == sizeof(stream_header) && !memcmp(S.Hd.data(), In, sizeof(stream_header)) && S.Model.size() == Mn &&
        !memcmp(S.Model.data(), M, Mn) && S.Table.size() == Tn && !memcmp(S.Table.data(), Tb, Tn))
    {
      std::shared_ptr<warp_stream> H = WarpS[I];
      WarpS.erase(WarpS.begin() + std::ptrdiff_t(I));
      WarpS.push_back(H);
      *Seen = true;
      return H;
    }
  }
  *Seen = false;
  std::shared_ptr<warp_stream> S = std::make_shared<warp_stream>();
  S->Hd.assign(In, In + sizeof(stream_header));
  S->Model.assign(M, M + Mn);
  S->Table.assign(Tb, Tb + Tn);
  if (WarpS.size() >= 2)
  {
    for (const auto& KV : WarpS.front()->W)
      WarpBytes -= WarpSize(*KV.second);
    WarpS.erase(WarpS.begin());
  }
  WarpS.push_back(S);
  return S;
}

static std::shared_ptr<const warp_session>
WarpSessionOf(warp_stream& S)
{
  std::lock_guard<std::mutex> G(WarpM);
  return S.Ses;
}

static void
WarpSessionSet(warp_stream& S, std::shared_ptr<const warp_session> Ses)
{
  std::lock_guard<std::mutex> G(WarpM);
  if (!S.Ses)
    S.Ses = std::move(Ses);
}

static std::shared_ptr<const warp_entry>
WarpGet(warp_stream& S, int W, const uint8_t* Exps, int NWu, const uint8_t* Seg, size_t SegN, uint32_t LeafN)
{
  std::shared_ptr<warp_entry> E;
  {
    std::lock_guard<std::mutex> G(WarpM);
    auto It = S.W.find(W);
    if (It == S.W.end())
      return nullptr;
    E = It->second;
    E->Tick = ++WarpTick;
  }
  if (E->Exps.size() != size_t(NWu) || memcmp(E->Exps.data(), Exps, size_t(NWu)) || E->Seg.size() != SegN ||
      memcmp(E->Seg.data(), Seg, SegN) || E->Leaf.size() != size_t(LeafN) + 8 || E->UTail.size() != size_t(NWu) + 1)
    return nullptr; // (entries are read only once stored, but their Tick)
  return E;
}

/* Leaf: LeafN bytes + 8 bytes of padding (0xFF); UTail: NWu + 1 tail bit positions */
static void
WarpPut(warp_stream& S, int W, const uint8_t* Exps, int NWu, const uint8_t* Seg, size_t SegN, const uint8_t* Leaf,
        uint32_t LeafN, const uint32_t* X, std::vector<uint64_t>&& UTail)
{
  std::shared_ptr<warp_entry> E = std::make_shared<warp_entry>();
  E->Exps.assign(Exps, Exps + NWu);
  E->Seg.assign(Seg, Seg + SegN);
  E->Leaf.assign(Leaf, Leaf + size_t(LeafN) + 8);
  E->UTail = std::move(UTail);
  memcpy(E->X, X, sizeof(E->X));
  const size_t Sz = WarpSize(*E);
  if (Sz > WarpMaxBytes / 8)
    return;
  std::lock_guard<std::mutex> G(WarpM);
  bool Live = false;
  for (const auto& P : WarpS)
    Live = Live || P.get() == &S;
  if (!Live) // (the stream was dropped meanwhile)
    return;
  auto It = S.W.find(W);
  if (It != S.W.end())
  {
    WarpBytes -= WarpSize(*It->second);
    S.W.erase(It);
  }
  E->Tick = ++WarpTick;
  S.W[W] = E;
  WarpBytes += Sz;
  while (WarpBytes > WarpMaxBytes)
  { // (the least recently used warp of any stream)
    warp_stream* Ms = nullptr;
    int Mw = -1;
    uint64_t Mt = ~uint64_t(0);
    for (const auto& P : WarpS)
      for (const auto& KV : P->W)
        if (KV.second->Tick < Mt)
        {
          Mt = KV.second->Tick;
          Ms = P.get();
          Mw = KV.first;
        }
    if (!Ms)
      break;
    auto Jt = Ms->W.find(Mw);
    WarpBytes -= WarpSize(*Jt->second);
    Ms->W.erase(Jt);
  }
}

template <typename Real> void
FinishPart(const plan_desc& D, const stream_header& Hd, const part_plan& Pp, const std::vector<Real*>& LvW,
           const std::vector<std::array<int, 3>>& WinD, const std::vector<std::array<int, 3>>& WinO, void* OutV, int NT,
           bool CoarseLifted = false, bool CoarseBoxes = false)
{
  const int NLv = D.NLevels, Sl = Pp.Sl;
  const idx2::dtype Dt = sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64;
  const bool Direct = (sizeof(Real) == 8) == (Hd.F64Input != 0); // (the output has the transform's type)
  int LastSep = -1;
  for (int Ax = 0; Ax < 3 && LastSep < 0; ++Ax)
    if (D.SepAxes & (1 << Ax))
      LastSep = Ax;
  const bool CLift = Direct && Sl == 0 && LastSep < 0 && NewLiftLevel(D, 0);
  const bool CSep = Direct && Sl == 0 && LastSep >= 0;
  const int S0 = (D.Axes & 1) ? 2 : 1, S1 = (D.Axes & 2) ? 2 : 1, S2 = (D.Axes & 4) ? 2 : 1;
  int R0[3] = { 0, 0, 0 }, RN[3] = { 0, 0, 0 }; // (the lifted region of the level, window coordinates)
  for (int L = NLv - 1; L >= Sl; --L)
  {
    if (L == NLv - 1 && CoarseLifted)
      continue; // (lifted already: CoarseFind)
    Real* A = LvW[size_t(L)];
    const int* WD = WinD[size_t(L)].data();
    const int* Lo = WinO[size_t(L)].data(); // (the level array's first position: the window's, or the box's)
    const bool Box = NewLiftLevel(D, L);
    for (int Ax = 0; Ax < 3; ++Ax)
    {
      R0[Ax] = Box ? Pp.BLo[L][Ax] - Lo[Ax] : 0;
      RN[Ax] = Box ? Pp.BHi[L][Ax] - Pp.BLo[L][Ax] + 1 : WD[Ax];
    }
    const int64_t RowS = WD[0], PlS = int64_t(WD[0]) * WD[1];
    Real* B0 = A + int64_t(R0[2]) * PlS + int64_t(R0[1]) * RowS + R0[0];
    if (L + 1 < NLv)
    { /* the low pass (the even positions along the transformed axes: the region starts even) */
      const Real* P = LvW[size_t(L) + 1];
      const int* PD = WinD[size_t(L) + 1].data();
      const int *PLo = WinO[size_t(L) + 1].data(), *QLo = Pp.BLo[L + 1], *QHi = Pp.BHi[L + 1];
      const int NZ = (RN[2] + S2 - 1) / S2;
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
      for (int Zi = 0; Zi < NZ; ++Zi)
      {
        const int Z = Zi * S2, Cz = (Lo[2] + R0[2] + Z) / S2;
        for (int Y = 0; Y < RN[1]; Y += S1)
        {
          const int Cy = (Lo[1] + R0[1] + Y) / S1;
          Real* Row = B0 + int64_t(Z) * PlS + int64_t(Y) * RowS;
          const bool In = Cz >= QLo[2] && Cz <= QHi[2] && Cy >= QLo[1] && Cy <= QHi[1];
          const Real* PRow = In ? P + (int64_t(Cz - PLo[2]) * PD[1] + (Cy - PLo[1])) * PD[0] : nullptr;
          /* (the row's written samples K = 0.. NE - 1 at X = K S0, from Cx = Cx0 + K: [K0, K1) inside the coarser box,
          zeros around; was a division and two tests per sample, ~10% of an x-slice) */
          const int Cx0 = (Lo[0] + R0[0]) / S0, NE = (RN[0] + S0 - 1) / S0;
          const int K0 = In ? std::min(NE, std::max(0, QLo[0] - Cx0)) : NE;
          const int K1 = In ? std::max(K0, std::min(NE, QHi[0] - Cx0 + 1)) : NE;
          for (int K = 0; K < K0; ++K)
            Row[int64_t(K) * S0] = Real(0);
          if (K1 > K0)
          {
            const Real* Src = PRow + (Cx0 + K0 - PLo[0]);
            if (S0 == 2)
              PutEvenRow(Row + 2 * K0, Src, K1 - K0);
            else
              memcpy(Row + K0, Src, size_t(K1 - K0) * sizeof(Real));
          }
          for (int K = K1; K < NE; ++K)
            Row[int64_t(K) * S0] = Real(0);
        }
      }
    }
    if (Box)
      LiftBox<Real>(B0, RN, RowS, PlS, D.Axes, NT, L == 0 && CLift ? Hd.Center : 0);
    else
    {
      const v3i W3(WD[0], WD[1], WD[2]);
      idx2::volume Vl(idx2::buffer((const idx2::byte*)A, int64_t(WD[0]) * WD[1] * WD[2] * int64_t(sizeof(Real))), W3, Dt);
      if (L == NLv - 1 && CoarseBoxes) // (the coarsest level's passes by Pp's boxes: Pp.CBLo / CBHi)
        idx2::InverseBrickLiftBoxes(&Vl, D.Levels[L].Passes, D.Axes, Pp.CBLo, Pp.CBHi);
      else
        idx2::InverseBrickLift(&Vl, W3, D.Levels[L].Passes, D.Axes);
    }
  }
  /* the separable axes (whole in the region): Z by rows of the region, the others over the whole window; the last
  sweep with the center */
  Real* A = LvW[size_t(Sl)];
  const int* WD = WinD[size_t(Sl)].data();
  {
    const int64_t RowS = WD[0], PlS = int64_t(WD[0]) * WD[1];
    Real* B0 = A + int64_t(R0[2]) * PlS + int64_t(R0[1]) * RowS + R0[0];
    const v3i W3(WD[0], WD[1], WD[2]);
    idx2::volume Vol(idx2::buffer((const idx2::byte*)A, int64_t(WD[0]) * WD[1] * WD[2] * int64_t(sizeof(Real))), W3, Dt);
    for (int Ax = 2; Ax >= 0; --Ax)
      if (D.SepAxes & (1 << Ax))
      {
        const double Ac = CSep && Ax == LastSep ? Hd.Center : 0;
        if (Ax == 2)
        { // (the lanes from the region's first to its last, in SepLiftZ's chunks)
          const int64_t NL = int64_t(RN[1] - 1) * RowS + RN[0], Ch = 4 * int64_t(SepChunk(RN[2], int(sizeof(Real))));
          const int64_t NCh = (NL + Ch - 1) / Ch;
#pragma omp parallel for num_threads(NT) schedule(dynamic, 1) if (NT > 1)
          for (int64_t C = 0; C < NCh; ++C)
            Lift97ZSep<Real>(false, B0, RN[2], PlS, D.SepPasses, C * Ch, std::min(NL, (C + 1) * Ch), nullptr, false, 0, Ac);
        }
        else
          idx2::SeparableLiftSweep(false, &Vol, Ax, D.SepPasses, nullptr, false, 0, Ac);
      }
  }
  /* the output grid */
  const bool Added = CLift || CSep;
  const double C0 = Hd.Center;
  const int* N = Pp.Dims;
  const int F0 = Pp.LFrom[0] - WinO[size_t(Sl)][0], F1 = Pp.LFrom[1] - WinO[size_t(Sl)][1], F2 = Pp.LFrom[2] - WinO[size_t(Sl)][2];
  const int T0 = Pp.LStrd[0], T1 = Pp.LStrd[1], T2 = Pp.LStrd[2];
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
  for (int Z = 0; Z < N[2]; ++Z)
    for (int Y = 0; Y < N[1]; ++Y)
    {
      const Real* Src = A + (int64_t(F2 + Z * T2) * WD[1] + (F1 + Y * T1)) * WD[0] + F0;
      const int64_t O = (int64_t(Z) * N[1] + Y) * N[0];
      if (Hd.F64Input)
      {
        double* Dst = (double*)OutV + O;
        for (int X = 0; X < N[0]; ++X)
          Dst[X] = Added ? double(Src[int64_t(X) * T0]) : double(Src[int64_t(X) * T0]) + C0;
      }
      else
      {
        float* Dst = (float*)OutV + O;
        for (int X = 0; X < N[0]; ++X)
          Dst[X] = Added ? float(Src[int64_t(X) * T0]) : float(double(Src[int64_t(X) * T0]) + C0);
      }
    }
}

template <typename Real> bool
DecompressT(const uint8_t* In, size_t Bytes, const stream_header& Hd, const layout& Ly, const dec_geo& DG, void* OutV, int NT,
            std::string* Err, const part_plan* Pp = nullptr)
{
  const plan_desc& D = Ly.Plan.Desc;
  const int NU = D.NUnits;
  const int64_t NV = int64_t(Hd.Dims[0]) * Hd.Dims[1] * Hd.Dims[2];
  const int N3[3] = { Hd.Dims[0], Hd.Dims[1], Hd.Dims[2] };
  prof Pf;
  TlReset();
  thread_binding TBind; // (a whole decode: its threads one per CPU during the decode)
  if (!Pp)
    TBind.Plan(NT);
  struct restore_binding
  {
    thread_binding* B;
    ~restore_binding() { B->Restore(); }
  } RestoreTb{ &TBind };
  /* a part: the stream's entry in the warp cache (its warps' symbols, and from its second part on its session: the
  directory, the exponents, the warps' offsets and boxes); the part that finds no session fills it */
  bool WSeen = false;
  const std::shared_ptr<warp_stream> WStream = Pp ? WarpStreamOf(In, Bytes, Hd, &WSeen) : nullptr;
  const std::shared_ptr<const warp_session> Ses = WSeen ? WarpSessionOf(*WStream) : nullptr;
  const bool SesMake = WSeen && !Ses;
  /* the directory, the model */
  const uint8_t* Mr = In + Hd.ModelOffset;
  size_t Pos = Ses ? Ses->ModelPos : 0;
  const int NW = Ses ? Ses->NW : int(GetVar(Mr, Hd.ModelBytes, Pos));
  if (NW < 1 || NW > NU)
  {
    *Err = "v7 stream: bad warp count";
    return false;
  }
  std::vector<int> WarpU;
  std::vector<uint32_t> NWords, TailB, SWords;
  if (Ses)
  {
    WarpU = Ses->WarpU;
    NWords = Ses->NWords;
    TailB = Ses->TailB;
    SWords = Ses->SWords;
  }
  else
  {
    WarpU.assign(size_t(NW) + 1, 0);
    NWords.assign(size_t(NW), 0);
    TailB.assign(size_t(NW), 0);
    SWords.assign(size_t(NW), 0);
    for (int W = 0; W < NW; ++W)
    {
      WarpU[size_t(W) + 1] = WarpU[size_t(W)] + int(GetVar(Mr, Hd.ModelBytes, Pos));
      NWords[size_t(W)] = uint32_t(GetVar(Mr, Hd.ModelBytes, Pos));
      TailB[size_t(W)] = uint32_t(GetVar(Mr, Hd.ModelBytes, Pos));
      SWords[size_t(W)] = uint32_t(GetVar(Mr, Hd.ModelBytes, Pos));
    }
  }
  if (WarpU[size_t(NW)] != NU)
  {
    *Err = "v7 stream: bad warp directory";
    return false;
  }
  Pf.Mark("dir");
  /* a part: the warps holding a unit of a window (the others not decoded; with a session, a warp whose bricks' box
  misses its level's window is not looked at); the coarsest level cached (CoarseFind) when the part is finer */
  std::vector<uint8_t> WNeed;
  if (Ses)
  {
    WNeed.assign(size_t(NW), 0);
    for (int W = 0; W < NW; ++W)
    {
      const std::array<int, 7>& B = Ses->Box[size_t(W)];
      const int L = B[0];
      if (L < Pp->Sl || B[1] > Pp->Hi[L][0] || B[4] + D.BrickD[0] - 1 < Pp->Lo[L][0] || B[2] > Pp->Hi[L][1] ||
          B[5] + D.BrickD[1] - 1 < Pp->Lo[L][1] || B[3] > Pp->Hi[L][2] || B[6] + D.BrickD[2] - 1 < Pp->Lo[L][2])
        continue;
      for (int U = WarpU[size_t(W)]; U < WarpU[size_t(W) + 1] && !WNeed[size_t(W)]; ++U)
      {
        if (U > WarpU[size_t(W)] && !Ly.BStart[size_t(U)])
          continue;
        const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(U)])];
        WNeed[size_t(W)] = PartNeeds(*Pp, D.BrickD, G.Level, G.O) ? 1 : 0;
      }
    }
  }
  else if (Pp)
    WNeed = PartWarps(Ly, *Pp, WarpU.data(), NW);
  const bool CoarseUse = Pp && D.NLevels - 1 > Pp->Sl;
  /* the unit exponents (a part: the segments of its warps' units and of the coarsest level's, the key of its cache;
  all of them were 0.3 ms of a 1.4 ms part; a whole decode: all segments, decoded below in one parallel region with
  the model's tables) */
  std::vector<uint8_t> Exps;
  bit_in ExpTb{ nullptr, 0, 0 };
  int ExpNSeg = 0;
  std::vector<uint64_t> ExpSegOff;
  if (Ses)
    Exps = Ses->Exps;
  else
  {
    Exps.assign(size_t(NU), 0);
    bit_in Tb{ In + Hd.TableOffset, std::min<size_t>(size_t((Hd.TableBits + 7) / 8), Bytes - size_t(Hd.TableOffset)), 0 };
    const int NSeg = (NU + SegUnits - 1) / SegUnits;
    std::vector<uint32_t> T(size_t(std::max(1, 2 * NSeg)));
    BicGet(Tb, T, NSeg);
    std::vector<uint64_t> SegOff(size_t(NSeg) + 1, 0);
    for (int Sg = 0; Sg < NSeg; ++Sg)
      SegOff[size_t(Sg) + 1] = SegOff[size_t(Sg)] + (T[size_t(NSeg - 1 + Sg)] - 1);
    std::vector<uint8_t> SegNeed(Pp ? size_t(NSeg) : 0, 0);
    auto Mark = [&](int U0, int U1) {
      for (int Sg = U0 / SegUnits; Sg <= (U1 - 1) / SegUnits && U1 > U0; ++Sg)
        SegNeed[size_t(Sg)] = 1;
    };
    if (Pp)
    {
      for (int W = 0; W < NW; ++W)
        if (WNeed[size_t(W)])
          Mark(WarpU[size_t(W)], WarpU[size_t(W) + 1]);
      if (CoarseUse)
        Mark(Ly.ULo[size_t(D.NLevels - 1)], NU);
    }
    ExpTb = Tb; // (Pos: the segments' start)
    ExpNSeg = NSeg;
    ExpSegOff.swap(SegOff);
    std::vector<uint32_t> Ts(2 * SegUnits);
    for (int Sg = 0; Sg < NSeg && Pp; ++Sg)
    {
      if (!SesMake && !SegNeed[size_t(Sg)])
        continue;
      bit_in S{ Tb.B, Tb.Size, ExpTb.Pos + ExpSegOff[size_t(Sg)] };
      const int U0 = Sg * SegUnits, N = std::min(SegUnits, NU - U0);
      BicGet(S, Ts, N);
      for (int I = 0; I < N; ++I)
        Exps[size_t(U0 + I)] = uint8_t(std::min<uint32_t>(33, Ts[size_t(N - 1 + I)] - 1));
    }
  }
  Pf.Mark("exps");
  model Mo;
  model_fill Mf;
  {
    bit_in Br{ Mr + Pos, size_t(Hd.ModelBytes) - Pos, 0 };
    if (!ParseModel(Br, &Mo, Err, NT, Pp ? nullptr : &Mf))
      return false;
  }
  Pf.Mark("model");
  if (!Pp)
  { /* (one parallel region: the exponent segments, the contexts' tables unless they hold this model already) */
    const int Tm = TlBegin("expmodel");
#pragma omp parallel num_threads(NT) if (NT > 1)
    {
      TBind.Bind();
      TlEnter(Tm);
      std::vector<uint32_t> Ts(2 * SegUnits);
#pragma omp for schedule(dynamic, 1) nowait
      for (int Sg = 0; Sg < ExpNSeg; ++Sg)
      {
        bit_in S{ ExpTb.B, ExpTb.Size, ExpTb.Pos + ExpSegOff[size_t(Sg)] };
        const int U0 = Sg * SegUnits, N = std::min(SegUnits, NU - U0);
        BicGet(S, Ts, N);
        for (int I = 0; I < N; ++I)
          Exps[size_t(U0 + I)] = uint8_t(std::min<uint32_t>(33, Ts[size_t(N - 1 + I)] - 1));
      }
      if (Mf.E32)
      {
#pragma omp for schedule(dynamic, 32) nowait
        for (int C = 0; C <= NCtx; ++C)
          Mf.Fill(C);
      }
      TlExit(Tm);
    }
    Pf.Mark("expmodel");
  }
  /* the warps' segments from the directory (16 bytes of state lengths, the state words, the symbol words), their
  tails' payload; the state lengths read and checked for the warps decoded (a part's: reading every warp's was ~0.1
  ms of a small part; a whole decode: each warp checks its own, reading them here was a cache miss per warp, 0.4 ms
  of serial work at 3214 warps) */
  std::vector<uint64_t> SegOff, PayOff;
  std::vector<uint32_t> StateBits;
  if (Ses)
  {
    SegOff = Ses->SegOff;
    PayOff = Ses->PayOff;
    StateBits = Ses->StateBits;
  }
  else
  {
    SegOff.assign(size_t(NW) + 1, 0);
    PayOff.assign(size_t(NW) + 1, 0);
    StateBits.assign(size_t(NW), 0);
    for (int W = 0; W < NW; ++W)
    {
      if (SWords[size_t(W)] < 16 || SWords[size_t(W)] > 31) // (32 lanes of 16 .. 31 bits)
      {
        *Err = "v7 stream: bad warp directory (state words)";
        return false;
      }
      SegOff[size_t(W) + 1] = SegOff[size_t(W)] + 16 + uint64_t(SWords[size_t(W)]) * 4 + uint64_t((NWords[size_t(W)] + 1) / 2) * 4;
      PayOff[size_t(W) + 1] = PayOff[size_t(W)] + (TailB[size_t(W)] - std::min<uint32_t>(TailB[size_t(W)], CarryBytes));
    }
  }
  if (Hd.SymOffset + SegOff[size_t(NW)] > Bytes || Hd.PayloadOffset + PayOff[size_t(NW)] > Bytes)
  {
    *Err = "v7 stream: truncated";
    return false;
  }
  for (int W = 0; W < NW && !Ses && Pp; ++W) // (a whole decode: each warp checks its own, in parallel)
  {
    if (!SesMake && !WNeed[size_t(W)])
      continue;
    const uint8_t* Sg = In + Hd.SymOffset + SegOff[size_t(W)];
    uint32_t Sb = 0;
    for (int L = 0; L < NLanes; ++L)
      Sb += uint32_t(16 + ((Sg[L >> 1] >> (4 * (L & 1))) & 15));
    StateBits[size_t(W)] = Sb;
    if (SWords[size_t(W)] != (Sb + 31) / 32)
    {
      *Err = "v7 stream: bad warp directory (state words)";
      return false;
    }
  }
  if (SesMake)
  { // (this part's: every exponent and state length; the warps' boxes)
    std::shared_ptr<warp_session> Sn = std::make_shared<warp_session>();
    Sn->NW = NW;
    Sn->ModelPos = Pos;
    Sn->WarpU = WarpU;
    Sn->NWords = NWords;
    Sn->TailB = TailB;
    Sn->SWords = SWords;
    Sn->StateBits = StateBits;
    Sn->Exps = Exps;
    Sn->SegOff = SegOff;
    Sn->PayOff = PayOff;
    Sn->Box.resize(size_t(NW));
    for (int W = 0; W < NW; ++W)
    {
      std::array<int, 7>& B = Sn->Box[size_t(W)];
      B = { { 0, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, -1, -1, -1 } };
      for (int U = WarpU[size_t(W)]; U < WarpU[size_t(W) + 1]; ++U)
      {
        if (U > WarpU[size_t(W)] && !Ly.BStart[size_t(U)])
          continue;
        const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(U)])];
        B[0] = G.Level;
        for (int A = 0; A < 3; ++A)
        {
          B[1 + A] = std::min(B[1 + A], G.O[A]);
          B[4 + A] = std::max(B[4 + A], G.O[A]);
        }
      }
    }
    WarpSessionSet(*WStream, std::move(Sn));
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
  /* the arrays: level 0 is the output array (a scratch one when the transform's precision differs from the data's:
  a float transform of float64 data converts as level 0's Z lifting writes its final rows, OutZ, else in a last
  pass), the coarser levels scratch arrays */
  const int NLv = D.NLevels;
  auto LevelN = [&](int L) { return L < NLv ? size_t(D.Levels[L].D[0]) * D.Levels[L].D[1] * D.Levels[L].D[2] : size_t(0); };
  const bool F32of64 = sizeof(Real) == 4 && Hd.F64Input;
  scratch TmpS(!Pp && (sizeof(Real) == 8) != (Hd.F64Input != 0) ? size_t(NV) * sizeof(Real) : 0);
  Real* Ar = Pp ? nullptr : TmpS.P ? TmpS.As<Real>() : (Real*)OutV;
  const bool OutZ = !Pp && F32of64 && !D.SepAxes && NLv > 0 && NewLiftLevel(D, 0) && (D.Axes & 4) && D.Levels[0].D[2] > 1;
  /* every level its array (all levels are decoded first, then lifted coarse to fine); LvRow: per level the row and
  plane strides of its array. A part: the levels it decodes, their windows only (LvA: the base the warps address
  with level coordinates, LvW: the window's first sample) */
  std::vector<std::unique_ptr<scratch>> LvS(static_cast<size_t>(NLv));
  std::vector<Real*> LvA(static_cast<size_t>(NLv), nullptr), LvW(static_cast<size_t>(NLv), nullptr);
  std::vector<std::array<int64_t, 2>> LvRow(static_cast<size_t>(NLv));
  std::vector<std::array<int, 3>> WinD(static_cast<size_t>(NLv), std::array<int, 3>{ { 0, 0, 0 } });
  std::vector<std::array<int, 3>> WinO(static_cast<size_t>(NLv), std::array<int, 3>{ { 0, 0, 0 } });
  /* the levels whose values go to their arrays by streaming stores: all of a whole decode; a part's levels whose window
  is far larger than the caches (FinishPart reads it back from memory anyway: no reads for ownership; with plain stores
  the brick order decided how often the lines two neighbour bricks share were read from memory, Hurricane 1e-2 z-slices
  +5% in v1.2's order) */
  constexpr size_t StreamWinBytes = size_t(32) << 20;
  std::vector<char> LvStream(static_cast<size_t>(NLv), Pp ? 0 : 1);
  for (int L = 0; L < NLv; ++L)
    LvRow[size_t(L)] = { int64_t(D.Levels[L].D[0]), int64_t(D.Levels[L].D[0]) * D.Levels[L].D[1] };
  if (Pp)
    for (int L = Pp->Sl; L < NLv; ++L)
    {
      /* the level's array: its lifting box on the levels LiftBox lifts (rows y / z exactly: the only ones placed;
      along x out to the 16-sample halves the pair path places), else the window (whole bricks) */
      std::array<int, 3>& Wd = WinD[size_t(L)];
      std::array<int, 3>& Wo = WinO[size_t(L)];
      const bool Box = NewLiftLevel(D, L);
      for (int A = 0; A < 3; ++A)
      {
        int A0 = Pp->Lo[L][A], A1 = Pp->Hi[L][A];
        if (Box && A > 0)
        {
          A0 = Pp->BLo[L][A];
          A1 = Pp->BHi[L][A];
        }
        else if (Box && D.BrickD[0] % 16 == 0)
        {
          A0 = std::max(A0, Pp->BLo[L][0] & ~15);
          A1 = std::min(A1, Pp->BHi[L][0] | 15);
        }
        Wo[size_t(A)] = A0;
        Wd[size_t(A)] = A1 - A0 + 1;
      }
      const size_t WinBytes = size_t(Wd[0]) * size_t(Wd[1]) * size_t(Wd[2]) * sizeof(Real);
      LvS[size_t(L)].reset(new scratch(WinBytes));
      LvStream[size_t(L)] = WinBytes >= StreamWinBytes ? 1 : 0;
      LvW[size_t(L)] = LvS[size_t(L)]->As<Real>();
      LvRow[size_t(L)] = { int64_t(Wd[0]), int64_t(Wd[0]) * Wd[1] };
      const int64_t Off = int64_t(Wo[2]) * LvRow[size_t(L)][1] + int64_t(Wo[1]) * Wd[0] + Wo[0];
      LvA[size_t(L)] = (Real*)(uintptr_t(LvW[size_t(L)]) - uintptr_t(Off) * sizeof(Real));
    }
  else
  {
    LvA[0] = Ar;
    for (int L = 1; L < NLv; ++L)
    {
      LvS[size_t(L)].reset(new scratch(LevelN(L) * sizeof(Real)));
      LvA[size_t(L)] = LvS[size_t(L)]->As<Real>();
    }
  }
  /* the warps of each level (a warp never straddles levels) */
  const std::vector<int>& ULo = Ly.ULo;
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
  /* reciprocal weights (Real: the layout's, kept with it), the reconstruction offset */
  const Real* RWp = sizeof(Real) == 4 ? (const Real*)(const void*)Ly.RWf.data() : (const Real*)(const void*)Ly.RWd.data();
  struct rw_view
  {
    const Real* P;
    const Real* data() const { return P; }
  } RW{ RWp };
  const int Cut = Hd.Cut;
  const double Rounding = Hd.Rounding64 / 64.0;
  const Real Bias = Real(Hd.RecOffset - Rounding), ScaleC = Real(std::ldexp(1.0, Cut));
  static const uint8_t CsT[3][2] = { { 0, 1 }, { 2, 2 }, { 3, 3 } }; // (count state by min(count, 2), last child)
  std::atomic<int> Bad(0);
  /* profile totals (IDX2V7_PROF): per warp in locals, added once per warp (shared atomics per round made the
  16-thread decoder ~1.5x slower) */
  std::atomic<uint64_t> ACyColZ(0), ACyColCp(0);
  std::atomic<uint64_t> ANSplitW(0), ANChunks(0), ANChunksOther(0), ACyChunksOther(0); // (value chunks)
  std::atomic<uint64_t> ANVecAll(0), ANRowVecAll(0), ANRowScalAll(0), ACyLSetup(0), ACyLSteps(0), ACySym(0), ACyVal(0), ANSlowAll(0), ACyLeaf(0), ACyInner(0), ACyGen(0), ANLeafS(0), ANInnerS(0), ANGenS(0);
  static const bool ProfOn = getenv("IDX2V7_PROF") != nullptr;
  auto CyP = [&]() -> uint64_t { return ProfOn ? CyNow() : 0; };
  idx2::SetLiftThreads(NT);
  const idx2::dtype Dt = sizeof(Real) == 4 ? idx2::dtype::float32 : idx2::dtype::float64;
  /* column order: the separable Z per level (in the warps' columns: one pass over memory less; worth it when memory
  bound, with several threads) or one sweep at the end (fewer than 4 threads) */
  constexpr int ColThreads = 4;
  /* (the final sweep also when few of level 0's units are non-empty: the warps skip the empty bricks then, the
  columns only the empty columns; ColFill: the least fraction of non-empty units for the columns) */
  constexpr double ColFill = 0.65;
  double Fill0 = 1;
  if (!Pp) // (a part does not use it)
  {
    int Ne = 0;
    for (int U = ULo[0]; U < ULo[1]; ++U)
      Ne += Exps[size_t(U)] != 0;
    Fill0 = double(Ne) / double(std::max(1, ULo[1] - ULo[0]));
  }
  const bool PerLevelZ = !Pp && Ly.ColOrder && D.SepAxes && NT >= ColThreads && Fill0 >= ColFill;
  if (ProfOn)
    fprintf(stderr, "v7 dec level 0: %.3f of the units non-empty; separable Z %s\n", Fill0,
            !D.SepAxes ? "none" : PerLevelZ ? "per level (columns)" : "final sweep");
  /* the center added by level 0's last lifting pass (the output is the transform's array; no separable axes, or a
  separable Z lifted per level in column order) */
  const bool FuseCenter = !Pp && ((sizeof(Real) == 8) == (Hd.F64Input != 0)) && (!D.SepAxes || PerLevelZ) && NewLiftLevel(D, 0);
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
  Pf.Mark("misc");
  /* the existing children of the nodes of partial units (dec_geo, kept with the layout: the warps look them up instead
  of testing the children's positions per frame) */
  const std::vector<const uint8_t*>& UEx = DG.UEx;
  /* empty bricks of brick-path levels lifted by Lift97XY first (no separable Z before it): not written by the warps,
  zero-filled by the XY lifting as their rows enter */
  std::vector<std::vector<uint8_t>> EmptyM(static_cast<size_t>(NLv));
  std::vector<std::array<int, 3>> NBv(static_cast<size_t>(NLv));
#if defined(__AVX2__)
  {
    const int* BD = D.BrickD;
    for (int Lev = 0; Lev < NLv; ++Lev)
    {
      if (Pp || !LvBrick[size_t(Lev)] || !NewLiftLevel(D, Lev) || (PerLevelZ && D.Levels[Lev].Passes != 1))
        continue; // (a part: every brick of its windows written, empty ones as zeros)
      const int* LD = D.Levels[Lev].D;
      std::array<int, 3>& Nb = NBv[size_t(Lev)];
      for (int A = 0; A < 3; ++A)
        Nb[size_t(A)] = (LD[A] + BD[A] - 1) / BD[A];
      std::vector<uint8_t>& Em = EmptyM[size_t(Lev)];
      Em.assign(size_t(Nb[0]) * size_t(Nb[1]) * size_t(Nb[2]), 1);
      for (int U = ULo[size_t(Lev)]; U < ULo[size_t(Lev) + 1]; ++U)
        if (Exps[size_t(U)])
          Em[size_t(DG.BrickIx[size_t(U)])] = 0;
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
    if (ZBefore && !LvBrick[size_t(Lev)])
      SepLiftZ<Real>(false, LA, LD, D.SepPasses, NT, nullptr, false, 0, 0);
    const bool Fused = Lev + 1 < NLv && LvBrick[size_t(Lev)] && NewLiftLevel(D, Lev);
    if (Lev + 1 < NLv && !Fused)
      InsertLow<Real>(LA, LD, LvA[size_t(Lev) + 1], D.Levels[Lev + 1].D, D.Axes, NT);
    if (NewLiftLevel(D, Lev))
    {
      const low_pass<Real> Lp = MakeLp(Lev);
      LiftLevel<Real>(false, LA, LD, D.Axes, NT, nullptr, false, 0, Lev == 0 && FuseCenter ? Hd.Center : 0, &Lp,
                      Lev == 0 && OutZ ? (double*)OutV : nullptr, Hd.Center);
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
  std::vector<uint64_t> BusyT(size_t(std::max(NT, 1)), 0), WarpsT(size_t(std::max(NT, 1)), 0);
  /* (IDX2V7_WARPSTAT=<file>: per warp words, tail bytes, coefficients, symbol / value cycles, units) */
  static const char* WStatF = getenv("IDX2V7_WARPSTAT");
  std::vector<std::array<uint64_t, 6>> WStat(WStatF ? size_t(NW) : 0);
  std::atomic<int> NextW(0);
  /* the warps handed out by decreasing estimated work (largest first: less imbalance at the end; the estimate: words +
  tail bytes / 2 + units x 64) */
  std::vector<int> WOrd;
  /* (the warp cache: the stream's warps' symbols reused and stored when a part of it was decoded before; at its first
  part only the coarsest level's warps are stored: the next part decodes that level whole) */
  /* a part finer than the coarsest level: that level lifted, from the cache (its warps not decoded) or into it */
  std::shared_ptr<const coarse_entry> CoarseHit;
  coarse_view Cv{};
  if (CoarseUse)
  {
    const int Lc = NLv - 1, W0 = WLo[size_t(Lc)];
    Cv.P[0] = In;
    Cv.N[0] = sizeof(stream_header);
    Cv.P[1] = In + Hd.ModelOffset;
    Cv.N[1] = size_t(Hd.ModelBytes);
    Cv.P[2] = Exps.data() + ULo[size_t(Lc)];
    Cv.N[2] = size_t(NU - ULo[size_t(Lc)]);
    Cv.P[3] = In + Hd.SymOffset + SegOff[size_t(W0)];
    Cv.N[3] = size_t(SegOff[size_t(NW)] - SegOff[size_t(W0)]);
    Cv.P[4] = In + Hd.PayloadOffset + PayOff[size_t(W0)];
    Cv.N[4] = size_t(PayOff[size_t(NW)] - PayOff[size_t(W0)]);
    Cv.RealBytes = int(sizeof(Real));
    Cv.ArrBytes = LevelN(Lc) * sizeof(Real);
    CoarseHit = CoarseFind(Cv);
    if (CoarseHit && CoarseHit->Arr)
    { // (read only: its warps are not decoded, FinishPart neither lifts nor writes it)
      for (int W = W0; W < NW; ++W)
        WNeed[size_t(W)] = 0;
      LvW[size_t(Lc)] = CoarseHit->Arr->As<Real>();
    }
  }
  /* the coarsest level by its passes' boxes (Pp's CBLo / CBHi: a multi-pass level): at the first part of a stream (the
  cache marks the stream as seen; the next part decodes the level whole and stores it) and when the part's level is
  the coarsest. Its warps then those of the bricks under the boxes (CWLo..CWHi), its rows inside their span placed */
  const bool CoarseArr = CoarseHit && CoarseHit->Arr, CoarseSeen = CoarseHit && !CoarseHit->Arr;
  const bool CoarseBoxes = Pp && Pp->CPasses > 0 && !CoarseArr && !CoarseSeen;
  if (CoarseBoxes)
  {
    const int Lc = NLv - 1;
    const int* BD = D.BrickD;
    for (int W = WLo[size_t(Lc)]; W < NW; ++W)
    {
      bool Need = false;
      for (int U = WarpU[size_t(W)]; U < WarpU[size_t(W) + 1] && !Need; ++U)
      {
        if (U > WarpU[size_t(W)] && !Ly.BStart[size_t(U)])
          continue;
        const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(U)])];
        Need = true;
        for (int A = 0; A < 3; ++A)
          Need = Need && G.O[A] <= Pp->CWHi[A] && G.O[A] + BD[A] - 1 >= Pp->CWLo[A];
      }
      WNeed[size_t(W)] = Need ? 1 : 0;
    }
  }
  /* a part: per level the positions whose values are placed: the lifting box on the levels LiftBox lifts (FinishPart
  reads nothing else of them), the window on the others; the values of a window brick's other rows are skipped */
  int CLo[idx2gpu::MaxLevels][3] = {}, CHi[idx2gpu::MaxLevels][3] = {};
  if (Pp)
    for (int L = Pp->Sl; L < NLv; ++L)
      for (int A = 0; A < 3; ++A)
      {
        const bool Box = NewLiftLevel(D, L);
        CLo[L][A] = Box ? Pp->BLo[L][A] : Pp->Lo[L][A];
        CHi[L][A] = Box ? Pp->BHi[L][A] : Pp->Hi[L][A];
        if (L == NLv - 1 && CoarseBoxes)
        {
          CLo[L][A] = Pp->CULo[A];
          CHi[L][A] = Pp->CUHi[A];
        }
      }
  {
    for (int W = 0; W < NW; ++W)
      if (!Pp || WNeed[size_t(W)])
        WOrd.push_back(W);
    if (NT > 1)
    { /* (a whole decode: the coarse levels' warps first, their lifting then runs as work items during level 0's warps;
      a part lifts its boxes after the warps) */
      std::vector<uint64_t> Ce(static_cast<size_t>(NW));
      for (int W = 0; W < NW; ++W)
        Ce[size_t(W)] = uint64_t(NWords[size_t(W)]) + TailB[size_t(W)] / 2 + uint64_t(WarpU[size_t(W) + 1] - WarpU[size_t(W)]) * 64u;
      std::stable_sort(WOrd.begin(), WOrd.end(), [&](int A, int B) {
        const bool Ca = !Pp && WLev[size_t(A)] > 0, Cb = !Pp && WLev[size_t(B)] > 0;
        return Ca != Cb ? Ca : Ce[size_t(A)] > Ce[size_t(B)];
      });
    }
    else
    { /* one thread: per level the warps in x-fastest order of their first brick (the stream orders the bricks in v1.2's
      tiles: consecutive warps were y / z neighbours, which write other 4 KB pages of the level array; x neighbours
      write the same rows: Hurricane 2^-12 / 2^-16 -2% at 1 thread) */
      const int* BD = D.BrickD;
      std::vector<std::pair<int64_t, int>> Ks;
      Ks.reserve(WOrd.size());
      for (const int W : WOrd)
      {
        const unit_geo& G = Ly.U[size_t(Ly.Ord[size_t(WarpU[size_t(W)])])];
        const level_desc& Lv = D.Levels[G.Level];
        const int64_t B = (int64_t(G.O[2] / BD[2]) * Lv.NB[1] + G.O[1] / BD[1]) * Lv.NB[0] + G.O[0] / BD[0];
        Ks.push_back({ (int64_t(WLev[size_t(W)]) << 40) | B, W });
      }
      std::sort(Ks.begin(), Ks.end());
      for (size_t I = 0; I < Ks.size(); ++I)
        WOrd[I] = Ks[I].second;
    }
  }
  const int NHand = Pp ? int(WOrd.size()) : NW; // (the warps handed out)
  if (Pp && ProfOn)
  {
    std::string Wl;
    for (int L = Pp->Sl; L < NLv; ++L)
      Wl += " L" + std::to_string(L) + " [" + std::to_string(Pp->Lo[L][0]) + "-" + std::to_string(Pp->Hi[L][0]) + "]x[" +
            std::to_string(Pp->Lo[L][1]) + "-" + std::to_string(Pp->Hi[L][1]) + "]x[" + std::to_string(Pp->Lo[L][2]) +
            "-" + std::to_string(Pp->Hi[L][2]) + "]";
    fprintf(stderr, "v7 dec part: %d of %d warps, finest level %d, windows%s\n", NHand, NW, Pp->Sl, Wl.c_str());
  }
  /* with several threads, the lifting of the coarse levels (1 .. NLv - 1) runs inside the warp phase as work items
  (XY planes, Z / separable Z chunks of lanes, low pass planes, the old path's whole level), taken ahead of level 0's
  warps once ready: a level's first items after its warps and the next coarser level's lifting, the others after the
  level's previous kind of item (each item: the work of one iteration of the parallel loops of LiftOne: the same
  results). Level 0 is lifted after the warp phase. */
  const bool Overlap = !Pp && NT > 1 && NLv > 1;
  struct lphase
  {
    int Lev = 0, Kind = 0, N = 0;
    bool First = false;
    std::atomic<int> Next{ 0 }, Done{ 0 };
  };
  std::vector<std::unique_ptr<lphase>> Ph;
  std::vector<int> LastPh(static_cast<size_t>(NLv), -1);
  std::vector<low_pass<Real>> LpOf(static_cast<size_t>(NLv));
  std::unique_ptr<std::atomic<int>[]> LevLeft(new std::atomic<int>[size_t(NLv)]);
  for (int Lev = 0; Lev < NLv; ++Lev)
    LevLeft[size_t(Lev)] = WLo[size_t(Lev) + 1] - WLo[size_t(Lev)];
  auto SepCh = [&](const int* LD) { return 4 * int64_t(SepChunk(LD[2], int(sizeof(Real)))); };
  auto HasZOf = [&](int Lev) { return (D.Axes & 4) && D.Levels[Lev].D[2] > 1; };
  if (Overlap)
    for (int Lev = NLv - 1; Lev >= 1; --Lev)
    {
      const int* LD = D.Levels[Lev].D;
      const int64_t PS = int64_t(LD[0]) * LD[1];
      bool FirstOfLev = true;
      auto AddPh = [&](int Kind, int64_t N) {
        if (N <= 0)
          return;
        std::unique_ptr<lphase> P(new lphase);
        P->Lev = Lev;
        P->Kind = Kind;
        P->N = int(N);
        P->First = FirstOfLev;
        FirstOfLev = false;
        Ph.push_back(std::move(P));
      };
      const bool ZBefore = PerLevelZ && D.Levels[Lev].Passes == 1;
      if (ZBefore && !LvBrick[size_t(Lev)])
        AddPh(0, (PS + SepCh(LD) - 1) / SepCh(LD));
      const bool Fused = Lev + 1 < NLv && LvBrick[size_t(Lev)] && NewLiftLevel(D, Lev);
      if (Lev + 1 < NLv && !Fused)
        AddPh(1, D.Levels[Lev + 1].D[2]);
      if (NewLiftLevel(D, Lev))
      {
        LpOf[size_t(Lev)] = MakeLp(Lev);
        AddPh(2, LD[2]);
        if (HasZOf(Lev))
          AddPh(3, (PS + 4095) / 4096);
      }
      else
        AddPh(4, 1);
      if (PerLevelZ && !ZBefore)
        AddPh(5, (PS + SepCh(LD) - 1) / SepCh(LD));
      LastPh[size_t(Lev)] = int(Ph.size()) - 1;
    }
  const int NPh = int(Ph.size());
  auto PhReady = [&](int P) {
    const lphase& X = *Ph[size_t(P)];
    if (!X.First)
      return Ph[size_t(P) - 1]->Done.load(std::memory_order_acquire) == Ph[size_t(P) - 1]->N;
    if (LevLeft[size_t(X.Lev)].load(std::memory_order_acquire) != 0)
      return false;
    if (X.Lev + 1 >= NLv)
      return true;
    const lphase& Y = *Ph[size_t(LastPh[size_t(X.Lev) + 1])];
    return Y.Done.load(std::memory_order_acquire) == Y.N;
  };
  auto RunItem = [&](int P, int I) {
    const lphase& X = *Ph[size_t(P)];
    const int Lev = X.Lev;
    Real* LA = LvA[size_t(Lev)];
    const int* LD = D.Levels[Lev].D;
    const int64_t PS = int64_t(LD[0]) * LD[1];
    switch (X.Kind)
    {
      case 0:
      case 5:
      {
        const int64_t Ch = SepCh(LD);
        Lift97ZSep<Real>(false, LA, LD[2], PS, D.SepPasses, I * Ch, std::min(PS, (I + 1) * Ch), nullptr, false, 0, 0);
        break;
      }
      case 1:
      { // (InsertLow, plane I of the next level's array)
        const int* Dn = D.Levels[Lev + 1].D;
        const Real* B = LvA[size_t(Lev) + 1];
        const int S0 = (D.Axes & 1) ? 2 : 1, S1 = (D.Axes & 2) ? 2 : 1, S2 = (D.Axes & 4) ? 2 : 1;
        for (int Y = 0; Y < Dn[1]; ++Y)
        {
          Real* Dst = LA + (int64_t(I * S2) * LD[1] + Y * S1) * LD[0];
          const Real* Src = B + (int64_t(I) * Dn[1] + Y) * Dn[0];
          for (int Xx = 0; Xx < Dn[0]; ++Xx)
            Dst[Xx * S0] = Src[Xx];
        }
        break;
      }
      case 2:
        Lift97XY<Real>(false, LA, LD[0], LD[1], LD[0], PS, I, I + 1, nullptr, false, 0, 0, &LpOf[size_t(Lev)], HasZOf(Lev));
        break;
      case 3:
        Lift97Z<Real>(false, LA, LD[2], PS, int64_t(I) * 4096, std::min(PS, int64_t(I + 1) * 4096), 0, nullptr, 0, false, true);
        break;
      default:
      {
        idx2::volume Vl(idx2::buffer((const idx2::byte*)LA, int64_t(LevelN(Lev) * sizeof(Real))), v3i(LD[0], LD[1], LD[2]), Dt);
        idx2::InverseBrickLift(&Vl, v3i(LD[0], LD[1], LD[2]), D.Levels[Lev].Passes, D.Axes);
        break;
      }
    }
  };
  /* value chunks: the value placement (the coefficients to their places) is most of a warp's decoding work at low
  rates, where the warps are few. With several threads, a warp whose value work exceeds twice the total / (4 x
  threads) is cut into chunks of about that much work, at the starts of its groups (columns in column order, bricks
  on the brick path, else bricks of units); its owner decodes the symbols, then runs the chunks as tasks that the
  threads out of warps take. Chunk K of the warps: units [ChU[K], ChU[K + 1]); warp W's chunks: [ChLo[W], ChLo[W + 1]).
  Work estimate per group: on the brick path a group the warps skip (an empty brick / column) ~1, another one 4 per
  unit (written whole, values or zeros, then interleaved or lifted along Z) + 4 per non-empty unit; elsewhere (units
  written one by one) 1 per empty unit (zeros) and 8 per non-empty one. */
  std::vector<int> ChLo(size_t(NW) + 1, 0), ChU;
  {
    /* warp W's work; F(U, the work before U) at each group start U after the first */
    auto Walk = [&](int W, auto&& F) -> uint64_t {
      const int Lev = WLev[size_t(W)], NSubL = std::max(1, LvNSub[size_t(Lev)]);
      const int U0 = WarpU[size_t(W)], U1 = WarpU[size_t(W) + 1];
      const bool Brick = LvBrick[size_t(Lev)] != 0, Cols = Brick && PerLevelZ && D.Levels[Lev].Passes == 1;
      const bool Skips = Brick && !EmptyM[size_t(Lev)].empty();
      uint64_t Acc = 0, N = 0, Ne = 0;
      auto Close = [&]() {
        Acc += Brick ? (Skips && !Ne ? 1u : 4 * N + 4 * Ne) : (N - Ne) + 8 * Ne;
        N = Ne = 0;
      };
      for (int U = U0; U < U1; ++U)
      {
        const bool Start = Brick ? (Cols ? Ly.CStart[size_t(U)] : Ly.BStart[size_t(U)]) && (U - U0) % NSubL == 0
                                 : Ly.BStart[size_t(U)] != 0; // (brick path: NSubL units per brick)
        if (Start && N)
        {
          Close();
          F(U, Acc);
        }
        ++N;
        Ne += Exps[size_t(U)] != 0;
      }
      if (N)
        Close();
      return Acc;
    };
    ChU.reserve(size_t(NW) + 1);
    std::vector<uint64_t> WCost(NT > 1 ? size_t(NW) : 0, 0);
    uint64_t TotC = 0;
    for (size_t W = 0; W < WCost.size(); ++W) // (a part: its warps only)
      TotC += WCost[W] = Pp && !WNeed[W] ? 0 : Walk(int(W), [](int, uint64_t) {});
    const uint64_t Tgt = std::max<uint64_t>(64, TotC / (uint64_t(std::max(NT, 1)) * 4));
    for (int W = 0; W < NW; ++W)
    {
      ChLo[size_t(W)] = int(ChU.size());
      ChU.push_back(WarpU[size_t(W)]);
      if (WCost.empty() || WCost[size_t(W)] <= 2 * Tgt)
        continue;
      const uint64_t Wc = WCost[size_t(W)], Step = Wc / ((Wc + Tgt - 1) / Tgt);
      uint64_t Next = Step;
      Walk(W, [&](int U, uint64_t Acc) {
        if (Acc >= Next && Wc - Acc >= Step / 2)
        {
          ChU.push_back(U);
          Next = Acc + Step;
        }
      });
    }
    ChLo[size_t(NW)] = int(ChU.size());
    ChU.push_back(NU);
  }
  Pf.Mark("setup");
  const int Tw = TlBegin("warps");
#pragma omp parallel num_threads(NT) if (NT > 1)
  {
    TBind.Bind();
    TlEnter(Tw);
    uint64_t ThrBusy = 0, ThrWarps = 0;
    auto NextWarp = [&]() -> int {
      if (NextW.load(std::memory_order_relaxed) < NHand)
      {
        const int W = NextW.fetch_add(1, std::memory_order_relaxed);
        if (W < NHand)
          return WOrd.empty() ? W : WOrd[size_t(W)];
      }
      return -1;
    };
    static thread_local dec_ws Dw; // (kept across levels and calls: no allocation, no page faults)
    std::vector<uinfo>& Ui = Dw.Ui;
    dframes &FA = Dw.FA, &FB = Dw.FB;
    std::vector<uint8_t>&LeafB = Dw.LeafB, &Tails = Dw.Tails;
    std::vector<uint16_t>& Wpad = Dw.Wpad;
    for (int FirstOpen = 0;;)
    {
      int W = -1;
      if (Overlap)
      { /* a ready lifting item first, else a warp, else wait for the lifting items left */
        while (FirstOpen < NPh && Ph[size_t(FirstOpen)]->Next.load(std::memory_order_relaxed) >= Ph[size_t(FirstOpen)]->N)
          ++FirstOpen;
        int Pi = -1, It = -1;
        for (int P = FirstOpen; P < NPh && Pi < 0 && !Bad; ++P)
        {
          lphase& X = *Ph[size_t(P)];
          if (X.Next.load(std::memory_order_relaxed) >= X.N)
            continue;
          if (!PhReady(P))
            break;
          const int I = X.Next.fetch_add(1, std::memory_order_relaxed);
          if (I < X.N)
          {
            Pi = P;
            It = I;
          }
        }
        if (Pi >= 0)
        {
          RunItem(Pi, It);
          Ph[size_t(Pi)]->Done.fetch_add(1, std::memory_order_release);
          continue;
        }
        W = NextWarp();
        if (W < 0)
        {
          if (FirstOpen >= NPh || Bad)
            break;
#if defined(__AVX2__)
          _mm_pause();
#endif
          continue;
        }
      }
      else if ((W = NextWarp()) < 0)
        break;
      struct warp_done // (the warp's level counts it done on every way out of the body)
      {
        std::atomic<int>* C;
        ~warp_done() { C->fetch_sub(1, std::memory_order_release); }
      } WDone{ &LevLeft[size_t(WLev[size_t(W)])] };
      const int Lev = WLev[size_t(W)];
      Real* LA = LvA[size_t(Lev)];
      const int* LD = D.Levels[Lev].D;
      const int NSubL = LvNSub[size_t(Lev)];
      const bool BrickPath = LvBrick[size_t(Lev)] != 0;
      const int U0 = WarpU[size_t(W)], U1 = WarpU[size_t(W) + 1], NWu = U1 - U0;
      const uint8_t* Sg = In + Hd.SymOffset + SegOff[size_t(W)];
      uint64_t NVecAll = 0, CyLSetup = 0, CyLSteps = 0, CySym = 0, CyVal = 0, NSlowAll = 0, CyLeaf = 0, CyInner = 0, CyGen = 0, NLeafS = 0, NInnerS = 0, NGenS = 0;
      uint32_t X[NLanes];
      {
        if (!Pp)
        { // (a whole decode: the lanes' state bits checked against the directory's state words here)
          uint32_t Sb = 0;
          for (int L = 0; L < NLanes; ++L)
            Sb += uint32_t(16 + ((Sg[L >> 1] >> (4 * (L & 1))) & 15));
          if ((Sb + 31) / 32 != SWords[size_t(W)])
          {
            Bad = 1;
            continue;
          }
        }
        uint8_t Sp[128 + 16] = {}; // (the packed states, with slack)
        memcpy(Sp, Sg + 16, size_t(SWords[size_t(W)]) * 4);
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
      const uint16_t* Wd = NWd ? (const uint16_t*)(Sg + 16 + SWords[size_t(W)] * 4) : Zero16;
      uint32_t Ptr = 0;
      /* the warp's units; the leaf bytes of the non-empty ones in raster order (0xFF: insignificant) */
      Ui.resize(size_t(NWu));
      uint32_t LeafN = 0;
      FA.clear();
      /* WUni: every non-empty unit full, of one tree (then every round is uniform: no per-round scan). The frames of
      the full units come first (roots, then by depth their children), NFullD of them at the depth: the rounds within
      them are uniform when the full units share one tree */
      bool WUni = true;
      const tree_desc* WTree = nullptr;
      const tree_desc* FTree = nullptr;
      bool FUni = true;
      for (int U = 0; U < NWu; ++U)
      {
        uinfo& I = Ui[size_t(U)];
        I.G = &Ly.U[size_t(Ly.Ord[size_t(U0 + U)])];
        I.T = &Ly.Plan.Trees[size_t(I.G->Tree)];
        I.LeafR = Ly.LeafR[size_t(I.G->Tree)].data();
        I.Ex = UEx[size_t(U0 + U)];
        I.LeafOff = LeafN;
        if (Exps[size_t(U0 + U)] && I.T->Height >= 1)
        {
          LeafN += uint32_t(I.T->NLeaves);
          if (I.G->Full)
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
      size_t NFullD = FUni ? FA.size() : 0; // (the leading frames of the depth from full units)
      for (int U = 0; U < NWu; ++U)
      {
        const uinfo& I = Ui[size_t(U)];
        if (Exps[size_t(U0 + U)] && I.T->Height >= 1 && !I.G->Full)
          FA.push(U, 0, int(Exps[size_t(U0 + U)]) - 1);
      }
      (void)CompLutInit;
      /* a repeated part: the warp's symbols from the warp cache (its leaf bytes, read in place, and its lanes' final
      states; no frame left: the rounds below do nothing) */
      std::shared_ptr<const warp_entry> WHit;
      const bool WKeep = WStream && (WSeen || Lev == NLv - 1);
      if (WKeep)
        WHit = WarpGet(*WStream, W, Exps.data() + U0, NWu, Sg, size_t(SegOff[size_t(W) + 1] - SegOff[size_t(W)]), LeafN);
      if (WHit)
      {
        memcpy(X, WHit->X, sizeof(X));
        FA.clear();
      }
      else
      {
        LeafB.resize(size_t(LeafN) + 8);
        memset(LeafB.data(), 0xFF, LeafB.size());
      }
      const uint32_t* E32 = Mo.E32;
      uint64_t NVecSteps = 0, NSlowVec = 0;
      const effect_tabs& Ef = Effects();
      uint32_t WBad = 0;
      /* the words with padding (the vector loads read up to 64 past the pointer) */
      Wpad.resize(size_t(NWd) + 64);
      if (NWd && !WHit)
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
          Sy += uint32_t(Cm[Sy + 1] <= Slot) + uint32_t(Cm[Sy + 2] <= Slot) + uint32_t(Cm[Sy + 3] <= Slot);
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
          if (Uni)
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
                ExV[L] = AllFull || !I.Ex ? FullEx : uint32_t(I.Ex[T.NodeBase[Dp] + FrN[L]]);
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
                          K40 = _mm256_set1_epi32(0x40), K21 = _mm256_set1_epi32(0x21);
            __m256i Bad8 = Zero;
            bool Lean = Nc == 8 && NLn == NLanes; // (every lane: a full frame of 8 children)
            for (int L = 0; L < NLanes && Lean && !RUni; ++L)
              Lean = ExV[L] == 0xFFu;
            if (Lean && TbS * 24 < 65536)
            { /* full frames: no inactive lanes, the last child known by the step. The per-lane state (plane, the
              child state times the table stride, the count at Ps) and the effects in 16-bit lanes, two vectors of 16:
              W = packus_epi32(V 2w, V 2w + 1) holds, per 128-bit half, 4 lanes of the first vector then 4 of the
              second; unpacklo / unpackhi_epi16 with zero give the 32-bit vectors back in lane order */
              const __m256i KTbS = _mm256_set1_epi32(TbS);
              const __m128i KBs = _mm_cvtsi32_si128(TbB);
              const __m256i Z16 = _mm256_setzero_si256(), One16 = _mm256_set1_epi16(1), K2w = _mm256_set1_epi16(2),
                            K3w = _mm256_set1_epi16(3), K5w = _mm256_set1_epi16(5), KFFw = _mm256_set1_epi16(0xFF),
                            K40w = _mm256_set1_epi16(0x40), K21w = _mm256_set1_epi16(0x21), KTbSw = _mm256_set1_epi16(int16_t(TbS));
              __m256i CbT[4];
              for (int V = 0; V < 4; ++V)
                CbT[V] = _mm256_mullo_epi32(_mm256_load_si256((const __m256i*)(CbV + 8 * V)), KTbS);
              __m256i PsW[2], Ps1W[2], CnW[2], StT[2], Bad16 = Z16;
              for (int W = 0; W < 2; ++W)
              {
                PsW[W] = _mm256_packus_epi32(_mm256_load_si256((const __m256i*)(PsV + 16 * W)),
                                             _mm256_load_si256((const __m256i*)(PsV + 16 * W + 8)));
                Ps1W[W] = _mm256_add_epi16(PsW[W], One16);
                CnW[W] = Z16;
                StT[W] = Z16; // (every lane: 8 existing children, the first not forced: state 0)
              }
              __m256i PcW[8][2];
              for (int C = 0; C < 8; ++C)
              {
                __m256i Ev[4], StT32[4];
                for (int V = 0; V < 4; ++V)
                {
                  StT32[V] = (V & 1) ? _mm256_unpackhi_epi16(StT[V >> 1], Z16) : _mm256_unpacklo_epi16(StT[V >> 1], Z16);
                  const __m256i Ix = _mm256_add_epi32(
                    _mm256_add_epi32(CbT[V], StT32[V]),
                    _mm256_srl_epi32(_mm256_and_si256(_mm256_loadu_si256((const __m256i*)(X + 8 * V)), K4095), KBs));
                  Ev[V] = Gather8(E32, Ix);
                }
                __m256i SyV[4];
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
                    alignas(32) uint32_t SyT[8], SlT[8], CtT[8];
                    _mm256_store_si256((__m256i*)SyT, Sy);
                    _mm256_store_si256((__m256i*)SlT, Slot);
                    _mm256_store_si256((__m256i*)CtT, _mm256_add_epi32(CbT[V], StT32[V])); // (the context times TbS)
                    for (uint32_t M = Slow; M; M &= M - 1)
                    {
                      const int J = __builtin_ctz(M);
                      const uint16_t* Cm = (const uint16_t*)(E32 + size_t(CtT[J]) + TbN);
                      uint32_t Sj = SyT[J];
                      const uint32_t Sl = SlT[J]; // (Cum ascending: the boundaries within reach counted, no branches)
                      Sj += uint32_t(Cm[Sj + 1] <= Sl) + uint32_t(Cm[Sj + 2] <= Sl) + uint32_t(Cm[Sj + 3] <= Sl);
                      while (Cm[Sj + 1] <= Sl) // (a bucket of more than 4 symbols)
                        ++Sj;
                      const __m256i Mj = _mm256_load_si256((const __m256i*)MaskLut[1u << J]); // (lane J)
                      Sy = _mm256_blendv_epi8(Sy, _mm256_set1_epi32(int(Sj)), Mj);
                      Cm0 = _mm256_blendv_epi8(Cm0, _mm256_set1_epi32(int(Cm[Sj])), Mj);
                      Fq = _mm256_blendv_epi8(Fq, _mm256_set1_epi32(int(uint32_t(Cm[Sj + 1]) - Cm[Sj])), Mj);
                    }
                  }
                  SyV[V] = Sy;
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
                }
                /* the effects (leaves), 16 lanes per vector */
                const __m256i NlC = C == 6 ? One16 : Z16; // (child 7 is the last: forced when none at Ps so far)
                for (int W = 0; W < 2; ++W)
                {
                  const __m256i Sy = _mm256_packus_epi32(SyV[2 * W], SyV[2 * W + 1]);
                  const __m256i Sv = Leaf ? _mm256_srli_epi16(Sy, 1) : Sy;
                  const __m256i Pc = _mm256_sub_epi16(PsW[W], Sv);
                  const __m256i Insig = _mm256_cmpgt_epi16(Z16, Pc);
                  Bad16 = _mm256_or_si256(Bad16, _mm256_cmpgt_epi16(Sv, Ps1W[W]));
                  const __m256i Pv = _mm256_blendv_epi8(_mm256_add_epi16(_mm256_min_epu16(Sv, K3w), One16), K5w, Insig);
                  const __m256i Cn = _mm256_min_epu16(_mm256_sub_epi16(CnW[W], _mm256_cmpeq_epi16(Sv, Z16)), K2w);
                  CnW[W] = Cn;
                  const __m256i Cs = _mm256_blendv_epi8(_mm256_add_epi16(Cn, One16), NlC, _mm256_cmpeq_epi16(Cn, Z16));
                  StT[W] = _mm256_mullo_epi16(_mm256_add_epi16(_mm256_slli_epi16(Pv, 2), Cs), KTbSw);
                  if (Leaf)
                  {
                    const __m256i Add = _mm256_blendv_epi8(
                      K21w, _mm256_or_si256(K40w, _mm256_slli_epi16(_mm256_and_si256(Sy, One16), 5)), _mm256_cmpgt_epi16(Pc, Z16));
                    PcW[C][W] = _mm256_blendv_epi8(_mm256_or_si256(Pc, Add), KFFw, Insig);
                  }
                  else
                    PcW[C][W] = Pc; // (an internal child: its plane, negative if insignificant)
                }
                if (Ptr > NWd)
                {
                  WBad = 1;
                  break;
                }
              }
              WBad |= uint32_t(_mm256_movemask_epi8(Bad16) != 0);
              if (!WBad && Leaf) // (the leaf bytes back to 32-bit lanes in lane order, for the scatter below)
                for (int C = 0; C < 8; ++C)
                  for (int V = 0; V < 4; ++V)
                    _mm256_store_si256((__m256i*)(PcV[C] + 8 * V), (V & 1) ? _mm256_unpackhi_epi16(PcW[C][V >> 1], Z16)
                                                                             : _mm256_unpacklo_epi16(PcW[C][V >> 1], Z16));
              else if (!WBad) // (the children's planes, sign-extended, for the next frame list below)
                for (int C = 0; C < 8; ++C)
                  for (int V = 0; V < 4; ++V)
                    _mm256_store_si256((__m256i*)(PcV[C] + 8 * V),
                                       _mm256_srai_epi32((V & 1) ? _mm256_unpackhi_epi16(Z16, PcW[C][V >> 1])
                                                                 : _mm256_unpacklo_epi16(Z16, PcW[C][V >> 1]), 16));
            }
            else if (Lean && Leaf)
            { /* (the same with the state in 32-bit lanes: a table stride too large for 16-bit products) */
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
                  Ev[V] = Gather8(E32, Ix);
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
                    alignas(32) uint32_t SyT[8], SlT[8], CtT[8];
                    _mm256_store_si256((__m256i*)SyT, Sy);
                    _mm256_store_si256((__m256i*)SlT, Slot);
                    _mm256_store_si256((__m256i*)CtT, _mm256_add_epi32(_mm256_load_si256((const __m256i*)(CbV + L0)),
                                                                       _mm256_load_si256((const __m256i*)(StV + L0))));
                    for (uint32_t M = Slow; M; M &= M - 1)
                    {
                      const int J = __builtin_ctz(M);
                      const uint16_t* Cm = (const uint16_t*)(E32 + size_t(CtT[J]) * size_t(TbS) + TbN);
                      uint32_t Sj = SyT[J];
                      const uint32_t Sl = SlT[J]; // (Cum ascending: the boundaries within reach counted, no branches)
                      Sj += uint32_t(Cm[Sj + 1] <= Sl) + uint32_t(Cm[Sj + 2] <= Sl) + uint32_t(Cm[Sj + 3] <= Sl);
                      while (Cm[Sj + 1] <= Sl) // (a bucket of more than 4 symbols)
                        ++Sj;
                      const __m256i Mj = _mm256_load_si256((const __m256i*)MaskLut[1u << J]); // (lane J)
                      Sy = _mm256_blendv_epi8(Sy, _mm256_set1_epi32(int(Sj)), Mj);
                      Cm0 = _mm256_blendv_epi8(Cm0, _mm256_set1_epi32(int(Cm[Sj])), Mj);
                      Fq = _mm256_blendv_epi8(Fq, _mm256_set1_epi32(int(uint32_t(Cm[Sj + 1]) - Cm[Sj])), Mj);
                    }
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
                  const __m256i Add = _mm256_blendv_epi8(
                    K21, _mm256_or_si256(K40, _mm256_slli_epi32(_mm256_and_si256(Sy, One), 5)), _mm256_cmpgt_epi32(Pc, Zero));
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
                Ev[V] = Gather8(E32, Ix);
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
                  alignas(32) uint32_t SyT[8], SlT[8], CtT[8];
                  _mm256_store_si256((__m256i*)SyT, Sy);
                  _mm256_store_si256((__m256i*)SlT, Slot);
                  _mm256_store_si256((__m256i*)CtT, _mm256_add_epi32(_mm256_load_si256((const __m256i*)(CbV + L0)),
                                                                     _mm256_load_si256((const __m256i*)(StV + L0))));
                  for (uint32_t M = Slow; M; M &= M - 1)
                  {
                    const int J = __builtin_ctz(M);
                    const uint16_t* Cm = (const uint16_t*)(E32 + size_t(CtT[J]) * size_t(TbS) + TbN);
                    uint32_t Sj = SyT[J];
                    const uint32_t Sl = SlT[J]; // (Cum ascending: the boundaries within reach counted, no branches)
                    Sj += uint32_t(Cm[Sj + 1] <= Sl) + uint32_t(Cm[Sj + 2] <= Sl) + uint32_t(Cm[Sj + 3] <= Sl);
                    while (Cm[Sj + 1] <= Sl) // (a bucket of more than 4 symbols)
                      ++Sj;
                    const __m256i Mj = _mm256_load_si256((const __m256i*)MaskLut[1u << J]); // (lane J)
                    Sy = _mm256_blendv_epi8(Sy, _mm256_set1_epi32(int(Sj)), Mj);
                    Cm0 = _mm256_blendv_epi8(Cm0, _mm256_set1_epi32(int(Cm[Sj])), Mj);
                    Fq = _mm256_blendv_epi8(Fq, _mm256_set1_epi32(int(uint32_t(Cm[Sj + 1]) - Cm[Sj])), Mj);
                  }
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
                  const __m256i Add = _mm256_blendv_epi8(
                    K21, _mm256_or_si256(K40, _mm256_slli_epi32(_mm256_and_si256(Sy, One), 5)), _mm256_cmpgt_epi32(Pc, Zero));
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
                /* (the buffers' pointers in locals: the byte stores could alias the thread_local vectors, whose data
                pointers were otherwise reloaded per lane) */
                uint8_t* __restrict const LbP = LeafB.data();
                const uinfo* __restrict const UiP = Ui.data();
                const uint16_t* __restrict const MoR = MortR;
                /* (a unit's frames are consecutive in the list: the round's first and last lanes in one unit, all are) */
                const uint8_t* const Lb1 = NLn > 0 && FrU[0] == FrU[NLn - 1] ? LbP + UiP[FrU[0]].LeafOff : nullptr;
                if (Lb1 && NLn == NLanes && FrN[NLanes - 1] == FrN[0] + NLanes - 1 && !(FrN[0] & 31))
                { /* 32 consecutive nodes from a multiple of 32: a 4 x 4 x 2 block of nodes (Morton bits x0 y0 z0 x1 y1), 8 x 8 x 4
                  leaves. Per node row (y, z) of the block, its 4 nodes along x hold 4 pairs of bytes each (pair p: the leaves at
                  y + (p & 1), z + (p >> 1)): a 4 x 4 transpose of the pairs gives the 4 leaf row segments of 8 bytes */
                  uint8_t* const Bo = (uint8_t*)Lb1 + MoR[FrN[0]];
                  for (int Zn = 0; Zn < 2; ++Zn)
                    for (int Yn = 0; Yn < 4; ++Yn)
                    {
                      const int J = ((Yn & 1) << 1) | (Zn << 2) | ((Yn >> 1) << 4); // (the node at x 0; x 1: J + 1, 2: + 8, 3: + 9)
                      const __m128i A = _mm_set_epi64x(int64_t(LB8[J + 1]), int64_t(LB8[J]));
                      const __m128i B = _mm_set_epi64x(int64_t(LB8[J + 9]), int64_t(LB8[J + 8]));
                      const __m128i T0 = _mm_unpacklo_epi16(A, _mm_srli_si128(A, 8)), T1 = _mm_unpacklo_epi16(B, _mm_srli_si128(B, 8));
                      const __m128i U0 = _mm_unpacklo_epi32(T0, T1), U1 = _mm_unpackhi_epi32(T0, T1); // (pairs 0, 1 | 2, 3)
                      uint8_t* Q = Bo + (2 * Yn) * 16 + (2 * Zn) * 256;
                      _mm_storel_epi64((__m128i*)Q, U0);
                      _mm_storel_epi64((__m128i*)(Q + 16), _mm_srli_si128(U0, 8));
                      _mm_storel_epi64((__m128i*)(Q + 256), U1);
                      _mm_storel_epi64((__m128i*)(Q + 272), _mm_srli_si128(U1, 8));
                    }
                }
                else
                for (int L = 0; L < NLn; ++L)
                {
                  uint8_t* Lb = (Lb1 ? (uint8_t*)Lb1 : LbP + UiP[FrU[L]].LeafOff) + MoR[FrN[L]];
                  const uint64_t Bv = LB8[L];
                  const uint16_t B0 = uint16_t(Bv), B1 = uint16_t(Bv >> 16), B2 = uint16_t(Bv >> 32), B3 = uint16_t(Bv >> 48);
                  memcpy(Lb, &B0, 2);
                  memcpy(Lb + 16, &B1, 2);
                  memcpy(Lb + 256, &B2, 2);
                  memcpy(Lb + 272, &B3, 2);
                }
              }
              else if (Leaf)
              {
                uint8_t* __restrict const LbP = LeafB.data();
                const uinfo* __restrict const UiP = Ui.data();
                for (int L = 0; L < NLn; ++L)
                { // (the leaf bytes to their raster places; nonexistent children: 0xFF, as the buffer's fill)
                  uint8_t* Lb = LbP + UiP[FrU[L]].LeafOff;
                  const uint16_t* Lr = UiP[FrU[L]].LeafR + size_t(FrN[L]) * size_t(Nc);
                  for (int C = 0; C < Nc; ++C)
                    Lb[Lr[C]] = uint8_t(PcV[C][L]);
                }
              }
            else if (Nc == 8)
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
            Ex[L] = !I.Ex ? (1u << N) - 1u : uint32_t(I.Ex[T.NodeBase[Dp] + FrN[L]]);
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
      if (!WHit && (WBad || Ptr > NWd))
      {
        Bad = 1;
        continue;
      }
      /* the leaf bytes the values read: the cache entry's on a hit, else this warp's (stored in the cache below, with the
      units' first tail bits, when WKeep) */
      const uint8_t* const LbBase = WHit ? WHit->Leaf.data() : LeafB.data();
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
      /* the units, in raster order: values to their places. Values(UA, UB, Pr0): the warp's units [UA, UB) (whole
      bricks; whole columns in column order) from tail bit Pr0, the whole warp or one of its chunks, run by any thread
      (the scratch buffers are the running thread's; the leaf bytes and the tails the warp's, read only) */
      const uint8_t* Tp = Tails.data();
      const leaf_tab& Lt = LeafTab();
      /* the values go to the level array by streaming stores (written once, read again only by the lifting after all
      the warps: no read for ownership, no cache pollution): 1 thread x0.92..0.99, the caller's output buffer on 16-byte
      alignment too (16-byte streaming stores). A part: plain stores (its windows are read by FinishPart right after)
      unless the level's window is far larger than the caches (LvStream) */
      const bool VStream = LvStream[size_t(Lev)] != 0;
      auto Values = [&](const int UA, const int UB, const uint64_t Pr0) {
        std::vector<float>& BrickBuf = Dw.BrickBuf; // (the running thread's)
        std::vector<float>& ColBuf = Dw.ColBuf;
        uint64_t NRowVec = 0, NRowScal = 0, CyColZ = 0, CyColCp = 0;
        const bool WarpSafe = Ly.BStart[size_t(U0 + UA)] && (U0 + UB >= NU || Ly.BStart[size_t(U0 + UB)]); // (its bricks whole)
        alignas(32) Real Wr[1024];
        uint64_t Pr = Pr0;
        if (Pr0 > uint64_t(TB) * 8)
        {
          Bad = 1;
          return;
        }
        /* a part: the positions whose values are placed (CLo / CHi); a unit's rows (Y, Z) placed: [Ry0, Ry1] x [Rz0,
        Rz1], the tail bits of the others skipped (their leaves from the cursor Cur, leaf index); whole: every row */
        const int* KLo = Pp ? CLo[Lev] : nullptr;
        const int* KHi = Pp ? CHi[Lev] : nullptr;
        /* (a part: the level array's x range, its y / z ranges those of KLo / KHi; writes stay inside it) */
        const int AX0 = Pp ? WinO[size_t(Lev)][0] : 0, AX1 = Pp ? WinO[size_t(Lev)][0] + WinD[size_t(Lev)][0] - 1 : LD[0] - 1;
        auto Rows = [&](const unit_geo& G, const subband_desc& S, int& Ry0, int& Ry1, int& Rz0, int& Rz1) -> bool {
          Ry0 = 0;
          Ry1 = G.SbV[1] - 1;
          Rz0 = 0;
          Rz1 = G.SbV[2] - 1;
          if (!KLo)
            return true;
          InRange(G.O[1] + S.From[1], S.Strd[1], G.SbV[1], KLo[1], KHi[1], &Ry0, &Ry1);
          InRange(G.O[2] + S.From[2], S.Strd[2], G.SbV[2], KLo[2], KHi[2], &Rz0, &Rz1);
          return Ry0 == 0 && Ry1 == G.SbV[1] - 1 && Rz0 == 0 && Rz1 == G.SbV[2] - 1;
        };
#if defined(__AVX2__)
        if (BrickPath)
        {
          const int* BD = Ly.Plan.Desc.BrickD;
          const int Tx = D.Axes & 1, Ty = (D.Axes >> 1) & 1, Tz = (D.Axes >> 2) & 1;
          const int SB0 = BD[0] >> Tx, SB1 = BD[1] >> Ty, SB2 = BD[2] >> Tz;
          const int64_t BlkN = int64_t(SB0) * SB1 * SB2;
          BrickBuf.resize(size_t(BlkN) * 8 + 16);
          float* Blk = (float*)(((uintptr_t)BrickBuf.data() + 31) & ~uintptr_t(31));
          const int64_t RowY = LvRow[size_t(Lev)][0], RowZ = LvRow[size_t(Lev)][1];
          const __m256i Zero = _mm256_setzero_si256(), One = _mm256_set1_epi32(1), K31 = _mm256_set1_epi32(31),
                        KFF = _mm256_set1_epi32(0xFF);
          const __m256 BiasV = _mm256_set1_ps(float(Bias)), Two31 = _mm256_set1_ps(2147483648.0f);
          /* column order: a column of bricks assembled in a buffer (BD[0] x BD[1] x the level's planes), its separable Z
          lifted there, then written to the level array */
          const bool Cols = PerLevelZ && D.Levels[Lev].Passes == 1;
          constexpr int ColLanes = 256;
          const int64_t CRow = BD[0], CPl = int64_t(BD[0]) * BD[1];
          if (Cols && ColBuf.size() < size_t(CPl) * size_t(LD[2]) + 32)
            ColBuf.resize(size_t(CPl) * size_t(LD[2]) + 32);
          /* (on a 64-byte boundary: the column's Z lifting reads and writes its rows with 256-bit accesses, which the
          vector's 16-byte alignment split across cache lines in half of the heap layouts) */
          float* CB = Cols ? ColBuf.data() + ((64 - (uintptr_t(ColBuf.data()) & 63)) & 63) / 4 : nullptr;
          /* split column layout (separable Z in columns, 32 x 32 bricks, the column full in x and y): a plane of the column
          buffer = per row pair 2j, 2j + 1: the even row's odd-x values (16), the odd row (32), at 48 j; then the even rows'
          even-x values (the LL positions: zeros, replaced by the next level during the XY lifting) at 768 + 16 j: the
          column's Z skips them) */
          const bool SplitOK = Cols && Tx && Ty && BD[0] == 32 && BD[1] == 32;
          const uint8_t* EmL = EmptyM[size_t(Lev)].empty() ? nullptr : EmptyM[size_t(Lev)].data();
          const std::array<int, 3>& NbL = NBv[size_t(Lev)];
          for (int Ub = UA; Ub < UB; Ub += NSubL)
          {
            const unit_geo& Gb = *Ui[size_t(Ub)].G;
            if (EmL && EmL[(size_t(Gb.O[2] / BD[2]) * size_t(NbL[1]) + size_t(Gb.O[1] / BD[1])) * size_t(NbL[0]) + size_t(Gb.O[0] / BD[0])])
            { /* an empty brick (column order: an empty column, skipped whole): zero-filled by the lifting */
              if (Cols)
              {
                int Un = Ub + NSubL;
                while (Un < UB && !Ly.CStart[size_t(U0 + Un)])
                  Un += NSubL;
                Ub = Un - NSubL;
              }
              continue;
            }
            const int V0x = std::min(BD[0], LD[0] - Gb.O[0]), V0y = std::min(BD[1], LD[1] - Gb.O[1]),
                      V0z = std::min(BD[2], LD[2] - Gb.O[2]);
            const bool Split = SplitOK && V0x == 32 && V0y == 32;
            /* (the brick's rows of the level array prefetched for writing before its values are computed: their reads for
            ownership overlap; from 4 threads: +5% at 16 threads, -2% at 1) */
            /* (a part: the brick's rows placed, brick coordinates [By0, By1] x [Bz0, Bz1]) */
            const int By0 = KLo ? std::max(0, KLo[1] - Gb.O[1]) : 0, By1 = KLo ? std::min(V0y - 1, KHi[1] - Gb.O[1]) : V0y - 1;
            const int Bz0 = KLo ? std::max(0, KLo[2] - Gb.O[2]) : 0, Bz1 = KLo ? std::min(V0z - 1, KHi[2] - Gb.O[2]) : V0z - 1;
            const int Bx0 = KLo ? std::max(0, AX0 - Gb.O[0]) : 0, Bx1 = KLo ? std::min(V0x, AX1 + 1 - Gb.O[0]) : V0x; // ([Bx0, Bx1))
            if (NT >= 4 && !Cols && !VStream)
            { // (without streaming stores: the brick's rows of the level array prefetched for writing)
              for (int Z = Bz0; Z <= Bz1; ++Z)
                for (int Y = By0; Y <= By1; ++Y)
                {
                  const char* Dr = (const char*)((float*)LA + (int64_t(Gb.O[2]) + Z) * RowZ + (int64_t(Gb.O[1]) + Y) * RowY + Gb.O[0] + Bx0);
                  for (int B8 = 0; B8 < (Bx1 - Bx0) * 4; B8 += 64)
                    __builtin_prefetch(Dr + B8, 1, 3);
                }
            }
            /* bricks full in x and y (z: any valid planes) of 16-wide units with magnitudes below 2^31: the x-low /
            x-high units of each (y, z) parity decoded row by row together (their tails' starts from the leaf bytes),
            interleaved in registers, stored to the level array (or the column buffer): no brick buffer. (A unit cut in
            z keeps its subband's tree: the leaf bytes past its valid planes are 0xFF, no tail bits) */
            bool PairDone = false;
            if (Tx && SB0 == 16 && V0x == BD[0] && V0y == BD[1] && NSubL <= 8)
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
                Ok = G.SbV[0] == 16 && G.SbV[1] == SB1 && G.SbV[2] <= SB2 && E <= 31 &&
                     (E == 0 || (T.Height >= 1 && T.D[0] == 16 && T.D[1] == SB1 && T.D[2] == SB2));
                const int Sb = (S.From[0] & Tx) | ((S.From[1] & Ty) << 1) | ((S.From[2] & Tz) << 2);
                USb[Sb] = U;
                PrU[Sb] = P;
                if (Ok && E)
                  P += LeafTailBits(LbBase + I.LeafOff, 16 * SB1 * SB2);
              }
              if (Ok)
              {
                float* DBaseP = Cols ? CB : (float*)LA + int64_t(Gb.O[1]) * RowY + Gb.O[0];
                const int64_t PRowY = Cols ? CRow : RowY, PRowZ = Cols ? CPl : RowZ;
                const __m256 Zv = _mm256_setzero_ps();
                /* (a part: the row halves placed, x [0, 16) and [16, 32) of the brick; a skipped half's 8 leaves per
                side give only their tail bits) */
                const bool XH0 = !KLo || (Gb.O[0] + 15 >= KLo[0] && Gb.O[0] <= KHi[0]);
                const bool XH1 = !KLo || (Gb.O[0] + 31 >= KLo[0] && Gb.O[0] + 16 <= KHi[0]);
                for (int Sp = 0; Sp < 8; Sp += 2) // (Sp: the y, z parity bits of the pair, x bit 0)
                {
                  const int UA = USb[Sp], UB = USb[Sp | 1];
                  if (UA < 0 && UB < 0)
                    continue;
                  const int NZu = Ui[size_t(UA >= 0 ? UA : UB)].G->SbV[2]; // (the pair's valid planes)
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
                    X.L = LbBase + I.LeafOff;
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
                  /* (a part: the pair's rows placed; the others' tail bits skipped, rows Zu * SB1 + Yu from Cur) */
                  int Ry0 = 0, Ry1 = SB1 - 1, Rz0 = 0, Rz1 = NZu - 1;
                  if (KLo)
                  {
                    InRange(Gb.O[1] + (Ty ? Sy : 0), Ty ? 2 : 1, SB1, KLo[1], KHi[1], &Ry0, &Ry1);
                    InRange(Gb.O[2] + (Tz ? Sz : 0), Tz ? 2 : 1, NZu, KLo[2], KHi[2], &Rz0, &Rz1);
                  }
                  const bool AllRows = Ry0 == 0 && Ry1 == SB1 - 1 && Rz0 == 0 && Rz1 == NZu - 1;
                  /* (two instances, inlined: without clipping the whole decode's loop as it was, its tests folded away; a
                  lambda left out of line kept the tail position Pr in memory, -2% on Hurricane's whole decode) */
                  auto PairRows = [&](auto ClipT) IDX2V7_INLINE_LAMBDA {
                    constexpr bool Clip = decltype(ClipT)::value;
                    const bool H0 = !Clip || XH0, H1 = !Clip || XH1;
                    int64_t Cur = 0;
                    for (int Zu = Rz0; Zu <= Rz1; ++Zu)
                    {
                      const int Zb = Tz ? 2 * Zu + Sz : Zu;
                      for (int Yu = Ry0; Yu <= Ry1; ++Yu)
                      {
                        const int Yb = Ty ? 2 * Yu + Sy : Yu;
                        if constexpr (Clip)
                        {
                          const int64_t R = int64_t(Zu) * SB1 + Yu;
                          if (R > Cur)
                          {
                            if (A.On)
                              A.Pr += LeafBits(A.L + Cur * 16, (R - Cur) * 16, Lt);
                            if (Bq.On)
                              Bq.Pr += LeafBits(Bq.L + Cur * 16, (R - Cur) * 16, Lt);
                          }
                          Cur = R + 1;
                        }
                        __m256 A0 = Zv, A1 = Zv, B0 = Zv, B1 = Zv;
                        if (A.On)
                        {
                          const __m256 Fv = _mm256_set1_ps(float(A.RWy[A.Py0 + Yu * A.Sy] * A.RWz[A.Pz0 + Zu * A.Sz]));
                          const uint8_t* Lr = A.L + (size_t(Zu) * SB1 + Yu) * 16;
                          if (H0)
                            A0 = Vals8(Lr, _mm256_mul_ps(A.W0, Fv), A.Pr, Tp, BiasV);
                          else
                            A.Pr += LeafTailBits8(Lr);
                          if (H1)
                            A1 = Vals8(Lr + 8, _mm256_mul_ps(A.W1, Fv), A.Pr, Tp, BiasV);
                          else
                            A.Pr += LeafTailBits8(Lr + 8);
                        }
                        if (Bq.On)
                        {
                          const __m256 Fv = _mm256_set1_ps(float(Bq.RWy[Bq.Py0 + Yu * Bq.Sy] * Bq.RWz[Bq.Pz0 + Zu * Bq.Sz]));
                          const uint8_t* Lr = Bq.L + (size_t(Zu) * SB1 + Yu) * 16;
                          if (H0)
                            B0 = Vals8(Lr, _mm256_mul_ps(Bq.W0, Fv), Bq.Pr, Tp, BiasV);
                          else
                            Bq.Pr += LeafTailBits8(Lr);
                          if (H1)
                            B1 = Vals8(Lr + 8, _mm256_mul_ps(Bq.W1, Fv), Bq.Pr, Tp, BiasV);
                          else
                            Bq.Pr += LeafTailBits8(Lr + 8);
                        }
                        if (!Clip && Split && !Sy)
                        { // (an even row of a split column: the odd-x values (B), the even-x ones (A) to the LL block)
                          float* Pl = CB + (int64_t(Gb.O[2]) + Zb) * CPl;
                          _mm256_storeu_ps(Pl + 48 * (Yb >> 1), B0);
                          _mm256_storeu_ps(Pl + 48 * (Yb >> 1) + 8, B1);
                          _mm256_storeu_ps(Pl + 768 + 16 * (Yb >> 1), A0);
                          _mm256_storeu_ps(Pl + 768 + 16 * (Yb >> 1) + 8, A1);
                          continue;
                        }
                        float* Dst = !Clip && Split ? CB + (int64_t(Gb.O[2]) + Zb) * CPl + 48 * (Yb >> 1) + 16
                                                    : DBaseP + (int64_t(Gb.O[2]) + Zb) * PRowZ + int64_t(Yb) * PRowY;
                        if constexpr (!Clip)
                          if (VStream && !Cols && !(uintptr_t(Dst) & 15))
                          { // (to the level array: streaming stores, 16-byte ones on a 16-byte aligned row)
                            const __m256 L0 = _mm256_unpacklo_ps(A0, B0), Q0 = _mm256_unpackhi_ps(A0, B0);
                            const __m256 L1 = _mm256_unpacklo_ps(A1, B1), Q1 = _mm256_unpackhi_ps(A1, B1);
                            const __m256 S0 = _mm256_permute2f128_ps(L0, Q0, 0x20), S1 = _mm256_permute2f128_ps(L0, Q0, 0x31),
                                         S2 = _mm256_permute2f128_ps(L1, Q1, 0x20), S3 = _mm256_permute2f128_ps(L1, Q1, 0x31);
                            if (!(uintptr_t(Dst) & 31))
                            {
                              _mm256_stream_ps(Dst, S0);
                              _mm256_stream_ps(Dst + 8, S1);
                              _mm256_stream_ps(Dst + 16, S2);
                              _mm256_stream_ps(Dst + 24, S3);
                            }
                            else
                            {
                              _mm_stream_ps(Dst, _mm256_castps256_ps128(S0));
                              _mm_stream_ps(Dst + 4, _mm256_extractf128_ps(S0, 1));
                              _mm_stream_ps(Dst + 8, _mm256_castps256_ps128(S1));
                              _mm_stream_ps(Dst + 12, _mm256_extractf128_ps(S1, 1));
                              _mm_stream_ps(Dst + 16, _mm256_castps256_ps128(S2));
                              _mm_stream_ps(Dst + 20, _mm256_extractf128_ps(S2, 1));
                              _mm_stream_ps(Dst + 24, _mm256_castps256_ps128(S3));
                              _mm_stream_ps(Dst + 28, _mm256_extractf128_ps(S3, 1));
                            }
                            continue;
                          }
                        if (H0)
                        {
                          const __m256 L0 = _mm256_unpacklo_ps(A0, B0), Q0 = _mm256_unpackhi_ps(A0, B0);
                          _mm256_storeu_ps(Dst, _mm256_permute2f128_ps(L0, Q0, 0x20));
                          _mm256_storeu_ps(Dst + 8, _mm256_permute2f128_ps(L0, Q0, 0x31));
                        }
                        if (H1)
                        {
                          const __m256 L1 = _mm256_unpacklo_ps(A1, B1), Q1 = _mm256_unpackhi_ps(A1, B1);
                          _mm256_storeu_ps(Dst + 16, _mm256_permute2f128_ps(L1, Q1, 0x20));
                          _mm256_storeu_ps(Dst + 24, _mm256_permute2f128_ps(L1, Q1, 0x31));
                        }
                      }
                    }
                  };
                  if (AllRows && XH0 && XH1)
                    PairRows(std::false_type());
                  else
                    PairRows(std::true_type());
                  if (Ry1 >= Ry0 && Rz1 >= Rz0)
                    NRowVec += uint64_t(Ry1 - Ry0 + 1) * uint64_t(Rz1 - Rz0 + 1) * ((A.On ? 1 : 0) + (Bq.On ? 1 : 0));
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
              int Ry0, Ry1, Rz0, Rz1;
              const bool AllRows = Rows(G, S, Ry0, Ry1, Rz0, Rz1);
              /* (two instances: the whole decode's rows as they were; a part's, the skipped rows' tail bits counted) */
              auto UnitRows = [&](auto ClipT) IDX2V7_INLINE_LAMBDA {
                constexpr bool Clip = decltype(ClipT)::value;
                const uint8_t* Lu = LbBase + I.LeafOff;
                int64_t Cur = 0;
                auto SkipTo = [&](int64_t Li) { // (a part: the tail bits of the leaves [Cur, Li) skipped)
                  if (Li > Cur)
                    Pr += LeafBits(Lu + Cur, Li - Cur, Lt);
                };
                for (int Xx = 0; Xx < Nx; ++Xx)
                  Wr[Xx] = RWx[Px0 + Xx * S.Strd[0]] * ScaleC;
                /* rows in vectors of 8, the rest (Nx not a multiple of 8, magnitudes below 2^31: the same floats either
                way) one value at a time (a masked partial last vector was 5% slower on Hurricane's 10-wide edge rows than
                all ten one at a time) */
                const int NxV = (Nx & 7) == 0 || E <= 31 ? Nx & ~7 : 0;
                if (Nx == 16 && T.D[0] == 16 && E <= 31)
                { /* rows of 16 leaves, magnitudes below 2^31 (signed conversion): one loop over the unit's rows */
                  const __m256 Wx0 = _mm256_load_ps((const float*)Wr), Wx1 = _mm256_load_ps((const float*)Wr + 8);
                  auto Vals8L = [&](const uint8_t* L8, __m256 Wv) -> __m256 { return Vals8(L8, Wv, Pr, Tp, BiasV); };
                  for (int Z = Rz0; Z <= Rz1; ++Z)
                  {
                    const Real Wz = RWz[G.O[2] + S.From[2] + Z * S.Strd[2]];
                    const Real* Wyp = RWy + G.O[1] + S.From[1];
                    float* Row = B + (int64_t(Z) * SB1 + Ry0) * SB0;
                    const uint8_t* Lz = Lu + (size_t(Z) * T.D[1] + Ry0) * 16;
                    for (int Y = Ry0; Y <= Ry1; ++Y, Row += SB0, Lz += 16)
                    {
                      if constexpr (Clip)
                      {
                        SkipTo(Lz - Lu);
                        Cur = (Lz - Lu) + 16;
                      }
                      const __m256 FyzV = _mm256_set1_ps(float(Wyp[Y * S.Strd[1]] * Wz));
                      const __m256 A0 = Vals8L(Lz, _mm256_mul_ps(Wx0, FyzV));
                      const __m256 A1 = Vals8L(Lz + 8, _mm256_mul_ps(Wx1, FyzV));
                      _mm256_storeu_ps(Row, A0);
                      _mm256_storeu_ps(Row + 8, A1);
                    }
                  }
                  if constexpr (Clip)
                    SkipTo(T.NLeaves);
                  if (Ry1 >= Ry0 && Rz1 >= Rz0)
                    NRowVec += uint64_t(Ry1 - Ry0 + 1) * uint64_t(Rz1 - Rz0 + 1);
                  return;
                }
                for (int Z = Rz0; Z <= Rz1; ++Z)
                {
                  const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
                  for (int Y = Ry0; Y <= Ry1; ++Y)
                  {
                    const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
                    float* Row = B + (int64_t(Z) * SB1 + Y) * SB0;
                    const float Fyz = float(RWy[Py] * RWz[Pz]);
                    const int64_t Li = (int64_t(Z) * T.D[1] + Y) * T.D[0];
                    const uint8_t* Lb = Lu + Li;
                    if constexpr (Clip)
                    {
                      SkipTo(Li);
                      Cur = Li + Nx;
                    }
                    if (NxV)
                    {
                      ++NRowVec;
                      const __m256 FyzV = _mm256_set1_ps(Fyz);
                      for (int X0 = 0; X0 < NxV; X0 += 8)
                      {
                        const __m256i Bb = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(Lb + X0)));
                        const __m256i Sig = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x80), Bb); // (leaf bytes W | lead << 5, 0xFF)
                        const __m256i Wd = _mm256_and_si256(_mm256_and_si256(Bb, K31), Sig);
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
                        const __m256i Mg = _mm256_or_si256( // (lead << (W - 1): below 2^32 for W <= 31)
                          _mm256_sllv_epi32(_mm256_srli_epi32(Bb, 5), _mm256_sub_epi32(Wd, One)), _mm256_srli_epi32(Val, 1));
                        __m256 F = _mm256_cvtepi32_ps(_mm256_and_si256(Mg, _mm256_set1_epi32(0x7FFFFFFF)));
                        F = _mm256_add_ps(F, _mm256_and_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(Zero, Mg)), Two31));
                        F = _mm256_mul_ps(_mm256_add_ps(F, BiasV), _mm256_mul_ps(_mm256_load_ps((const float*)Wr + X0), FyzV));
                        F = _mm256_castsi256_ps(_mm256_and_si256(
                          _mm256_xor_si256(_mm256_castps_si256(F), _mm256_slli_epi32(_mm256_and_si256(Val, One), 31)), Sig));
                        _mm256_storeu_ps(Row + X0, F);
                      }
                    }
                    if (NxV < Nx)
                    {
                      ++NRowScal;
                      for (int Xx = NxV; Xx < Nx; ++Xx)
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
                if constexpr (Clip)
                  SkipTo(T.NLeaves);
              };
              if (AllRows)
                UnitRows(std::false_type());
              else
                UnitRows(std::true_type());
            }
            /* the brick, interleaved into the level array (column order: into the column's buffer; a part: its rows
            placed) */
            float* DBase = Cols ? CB : (float*)LA + int64_t(Gb.O[1]) * RowY + Gb.O[0];
            const int64_t DRowY = Cols ? CRow : RowY, DRowZ = Cols ? CPl : RowZ;
            for (int Z = Bz0; Z <= Bz1; ++Z)
            {
              const int Zb = Tz ? Z >> 1 : Z, Sz = Tz ? (Z & 1) << 2 : 0;
              for (int Y = By0; Y <= By1; ++Y)
              {
                const int Yb = Ty ? Y >> 1 : Y, Sy = Ty ? (Y & 1) << 1 : 0;
                float* Dst = DBase + (int64_t(Gb.O[2]) + Z) * DRowZ + int64_t(Y) * DRowY;
                const float* Ev = Blk + (Sy | Sz) * BlkN + (int64_t(Zb) * SB1 + Yb) * SB0;
                if (!Tx)
                {
                  if (Bx1 > Bx0)
                    memcpy(Dst + Bx0, Ev + Bx0, size_t(Bx1 - Bx0) * 4);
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
                int X = Bx0; // (a part: the array's columns; Bx0 is even)
                for (; X + 16 <= Bx1; X += 16)
                {
                  const __m256 E0 = _mm256_loadu_ps(Ev + X / 2), O0 = _mm256_loadu_ps(Od + X / 2);
                  const __m256 Lo = _mm256_unpacklo_ps(E0, O0), Hi = _mm256_unpackhi_ps(E0, O0);
                  _mm256_storeu_ps(Dst + X, _mm256_permute2f128_ps(Lo, Hi, 0x20));
                  _mm256_storeu_ps(Dst + X + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31));
                }
                for (; X < Bx1; ++X)
                  Dst[X] = (X & 1) ? Od[X >> 1] : Ev[X >> 1];
              }
            }
            } // (!PairDone)
            if (Cols && (Ub + NSubL >= UB || Ly.CStart[size_t(U0 + Ub + NSubL)]))
            { /* the column's last brick: its separable Z, the final rows to the level array (the last pass writing the
              level array directly was 5-9% slower at 16 threads: the rows of a plane written in several visits) */
              const uint64_t CyZ0 = CyP();
              Lift97ZSep<float>(false, CB, LD[2], CPl, D.SepPasses, 0, Split ? 768 : CPl, nullptr, false, 0, 0, ColLanes);
              const uint64_t CyZ1 = CyP();
              CyColZ += CyZ1 - CyZ0;
              /* (the rows of plane Z + ColPf prefetched for writing while plane Z is copied: their reads for ownership
              overlap; with streaming stores (VStream) no reads for ownership: no prefetch) */
              constexpr int ColPf = 2;
              /* 8 values to the level array: streaming stores (Al 2: 32-byte aligned, 1: 16-byte) or plain ones */
              auto St8 = [](float* Q, __m256 V, int Al) {
                if (Al == 2)
                  _mm256_stream_ps(Q, V);
                else if (Al == 1)
                {
                  _mm_stream_ps(Q, _mm256_castps256_ps128(V));
                  _mm_stream_ps(Q + 4, _mm256_extractf128_ps(V, 1));
                }
                else
                  _mm256_storeu_ps(Q, V);
              };
              for (int Z = 0; Z < LD[2]; ++Z)
              {
                if (!VStream && Z + ColPf < LD[2])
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
                  const int Al = !VStream ? 0 : !(uintptr_t(Dr) & 31) ? 2 : !(uintptr_t(Dr) & 15) ? 1 : 0;
                  if (Split)
                  { // (split column: an even row interleaved from its LL block and odd-x values, an odd row as is)
                    const float* Pl = CB + Z * CPl;
                    if (Y & 1)
                    {
                      const float* Sr = Pl + 48 * (Y >> 1) + 16;
                      for (int I = 0; I < 32; I += 8)
                        St8(Dr + I, _mm256_loadu_ps(Sr + I), Al);
                    }
                    else
                    {
                      const float *Ev = Pl + 768 + 16 * (Y >> 1), *Od = Pl + 48 * (Y >> 1);
                      for (int I = 0; I < 16; I += 8)
                      {
                        const __m256 E0 = _mm256_loadu_ps(Ev + I), O0 = _mm256_loadu_ps(Od + I);
                        const __m256 Lo = _mm256_unpacklo_ps(E0, O0), Hi = _mm256_unpackhi_ps(E0, O0);
                        St8(Dr + 2 * I, _mm256_permute2f128_ps(Lo, Hi, 0x20), Al);
                        St8(Dr + 2 * I + 8, _mm256_permute2f128_ps(Lo, Hi, 0x31), Al);
                      }
                    }
                    continue;
                  }
                  const float* Sr = CB + Z * CPl + Y * CRow;
                  if (V0x == 32)
                  {
                    for (int I = 0; I < 32; I += 8)
                      St8(Dr + I, _mm256_loadu_ps(Sr + I), Al);
                  }
                  else
                    memcpy(Dr, Sr, size_t(V0x) * 4);
                }
              }
              CyColCp += CyP() - CyZ1;
            }
          }
        }
        else
#endif
        for (int U = UA; U < UB && Pr <= uint64_t(TB) * 8; ++U)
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
          const int64_t RowY = LvRow[size_t(Lev)][0], RowZ = LvRow[size_t(Lev)][1];
          int Ry0, Ry1, Rz0, Rz1, Xa = 0, Xb = Nx - 1;
          const bool AllRows = Rows(G, S, Ry0, Ry1, Rz0, Rz1);
          if (KLo) // (the unit's columns inside the level array)
            InRange(Px0, Sx, Nx, AX0, AX1, &Xa, &Xb);
          const bool AllX = Xa == 0 && Xb == Nx - 1;
          if (!E)
          {
            for (int Z = Rz0; Z <= Rz1; ++Z)
              for (int Y = Ry0; Y <= Ry1; ++Y)
              {
                Real* Row = LA + int64_t(G.O[2] + S.From[2] + Z * S.Strd[2]) * RowZ +
                            int64_t(G.O[1] + S.From[1] + Y * S.Strd[1]) * RowY + Px0;
                for (int Xx = Xa; Xx <= Xb; ++Xx)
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
            if (!KLo || (Px0 >= AX0 && Px0 <= AX1 && Py >= KLo[1] && Py <= KHi[1] && Pz >= KLo[2] && Pz <= KHi[2]))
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
          /* (two instances: the whole decode's rows as they were; a part's, the skipped rows' tail bits counted) */
          auto UnitRows = [&](auto ClipT) IDX2V7_INLINE_LAMBDA {
            constexpr bool Clip = decltype(ClipT)::value;
            const uint8_t* Lu = LbBase + I.LeafOff;
            int64_t Cur = 0; // (a part: the leaves before Cur counted)
            for (int Z = Rz0; Z <= Rz1; ++Z)
            {
              const int Pz = G.O[2] + S.From[2] + Z * S.Strd[2];
              for (int Y = Ry0; Y <= Ry1; ++Y)
              {
                const int Py = G.O[1] + S.From[1] + Y * S.Strd[1];
                Real* Row = LA + int64_t(Pz) * RowZ + int64_t(Py) * RowY + Px0;
                const Real Fyz = RWy[Py] * RWz[Pz];
                const int64_t Li = (int64_t(Z) * T.D[1] + Y) * T.D[0];
                const uint8_t* Lb = Lu + Li;
                if constexpr (Clip)
                { // (the skipped rows' tail bits)
                  if (Li > Cur)
                    Pr += LeafBits(Lu + Cur, Li - Cur, Lt);
                  Cur = Li + Nx;
                }
#if defined(__AVX2__)
                /* 8 leaves at a time: widths, their prefix sum, the fields from a 32-byte window of the tails (2
                permutations + 2 shifts per lane), the values; stride-2 rows: blended into the brick's own span (one
                thread per brick: the warp starts at a brick); a part: rows whose columns all lie in the level array */
                if (Vec && (!Clip || AllX))
                {
                  ++NRowVec;
                  const __m256i Zero = _mm256_setzero_si256(), One = _mm256_set1_epi32(1), K31 = _mm256_set1_epi32(31);
                  const __m256 BiasV = _mm256_set1_ps(float(Bias)), Two31 = _mm256_set1_ps(2147483648.0f),
                               FyzV = _mm256_set1_ps(float(Fyz));
                  float* Span = (float*)Row - Par;
                  for (int X0 = 0; X0 < Nx; X0 += 8)
                  {
                    const __m256i B = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(Lb + X0)));
                    const __m256i Sig = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x80), B); // (leaf bytes W | lead << 5, 0xFF)
                    const __m256i Wd = _mm256_and_si256(_mm256_and_si256(B, K31), Sig);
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
                    const __m256i Mg = _mm256_or_si256( // (lead << (W - 1): below 2^32 for W <= 31)
                      _mm256_sllv_epi32(_mm256_srli_epi32(B, 5), _mm256_sub_epi32(Wd, One)), _mm256_srli_epi32(Val, 1));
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
                  if constexpr (Clip)
                    if (Xx < Xa || Xx > Xb)
                    { // (a column outside the level array: its tail bits only)
                      Pr += Lt.Nb[B];
                      continue;
                    }
                  uint64_t Wv;
                  memcpy(&Wv, Tp + (Pr >> 3), 8);
                  const uint32_t Rr = uint32_t(Wv >> (Pr & 7));
                  Pr += Lt.Nb[B];
                  const uint32_t Mg = Lt.Mg[B] | ((Rr >> 1) & Lt.Mk[B]);
                  Row[Xx * Sx] = SignKeep((Real(int64_t(Mg)) + Bias) * (Wr[Xx] * Fyz), Rr, Lt.Sg[B]);
                }
              }
            }
            if constexpr (Clip)
              if (T.NLeaves > Cur)
                Pr += LeafBits(Lu + Cur, T.NLeaves - Cur, Lt);
          };
          if (AllRows && AllX)
            UnitRows(std::false_type());
          else
            UnitRows(std::true_type());
        }
        if (Pr > uint64_t(TB) * 8)
          Bad = 1;
#if defined(__AVX2__)
        if (VStream)
          _mm_sfence();
#endif
        if (ProfOn)
        {
          ANRowVecAll += NRowVec;
          ANRowScalAll += NRowScal;
          ACyColZ += CyColZ;
          ACyColCp += CyColCp;
        }
      };
      const int Ch0 = ChLo[size_t(W)], Ch1 = ChLo[size_t(W) + 1];
      if (Pp)
      { /* a part: the runs of units whose bricks meet their level's window (cut at the warp's chunk starts), each from
        its first tail bit; the first run here, the others as tasks. The units' first tail bits: the cache entry's on a
        hit, else counted from the leaf bytes: of every unit when the warp goes to the cache (stored with it), else up to
        the end of the last unit in the window (the units after it place nothing) */
        std::vector<std::array<int, 2>> Ru; // (first unit, end)
        int A = -1, K = Ch0 + 1, LastIn = -1;
        for (int U = 0; U < NWu; ++U)
        {
          const bool Cut = K < Ch1 && U0 + U == ChU[size_t(K)];
          K += Cut ? 1 : 0;
          const bool InW = PartNeeds(*Pp, D.BrickD, Ui[size_t(U)].G->Level, Ui[size_t(U)].G->O);
          if (A >= 0 && (!InW || Cut))
          {
            Ru.push_back({ { A, U } });
            A = -1;
          }
          if (InW)
          {
            LastIn = U;
            if (A < 0)
              A = U;
          }
        }
        if (A >= 0)
          Ru.push_back({ { A, NWu } });
        std::vector<uint64_t> UTv;
        const uint64_t* UT = nullptr;
        uint64_t P = 0;
        if (WHit)
        {
          UT = WHit->UTail.data();
          P = UT[NWu];
        }
        else
        {
          const bool Put = WKeep;
          const int UEnd = Put ? NWu : LastIn + 1;
          UTv.resize(size_t(UEnd) + 1);
          for (int U = 0; U < UEnd; ++U)
          {
            UTv[size_t(U)] = P;
            const uinfo& I = Ui[size_t(U)];
            const int E = Exps[size_t(U0 + U)];
            if (!E)
              continue;
            if (I.T->Height == 0)
            { // (a single coefficient: its sign and Pc bits)
              P += uint64_t(E);
              continue;
            }
            const uint8_t* Lb = LbBase + I.LeafOff;
            const int N = I.T->NLeaves;
            int J = 0;
#if defined(__AVX2__)
            J = N & ~31;
            if (J)
              P += LeafTailBits(Lb, J);
#endif
            for (; J < N; ++J)
              P += Lt.Nb[Lb[J]];
          }
          UTv[size_t(UEnd)] = P;
          UT = UTv.data();
          if (Put && P <= uint64_t(TB) * 8)
            WarpPut(*WStream, W, Exps.data() + U0, NWu, Sg, size_t(SegOff[size_t(W) + 1] - SegOff[size_t(W)]), LeafB.data(),
                    LeafN, X, std::vector<uint64_t>(UTv));
        }
        if (P > uint64_t(TB) * 8)
          Bad = 1;
        else if (Ru.size() == 1)
          Values(Ru[0][0], Ru[0][1], UT[Ru[0][0]]);
        else if (Ru.size() > 1)
        {
#pragma omp taskgroup
          {
            for (size_t R = 1; R < Ru.size(); ++R)
            {
#pragma omp task default(shared) firstprivate(R)
              Values(Ru[R][0], Ru[R][1], UT[Ru[R][0]]);
            }
            Values(Ru[0][0], Ru[0][1], UT[Ru[0][0]]);
          }
        }
      }
      else if (Ch1 - Ch0 <= 1)
        Values(0, NWu, 0);
      else
      { /* a large warp: the tail offsets of its chunks (the tail bits of the units before them), its first chunk here,
        the others as tasks */
        std::vector<uint64_t> PrC(size_t(Ch1 - Ch0), 0);
        uint64_t P = 0;
        for (int U = 0, K = Ch0 + 1; U < NWu && K < Ch1; ++U)
        {
          if (U0 + U == ChU[size_t(K)])
            PrC[size_t(K++ - Ch0)] = P;
          const int E = Exps[size_t(U0 + U)];
          if (!E)
            continue;
          const uinfo& I = Ui[size_t(U)];
          if (I.T->Height == 0)
          { // (a single coefficient: its sign and Pc bits)
            P += uint64_t(E);
            continue;
          }
          const uint8_t* Lb = LbBase + I.LeafOff;
          const int N = I.T->NLeaves;
          int J = 0;
#if defined(__AVX2__)
          J = N & ~31;
          if (J)
            P += LeafTailBits(Lb, J);
#endif
          for (; J < N; ++J)
            P += Lt.Nb[Lb[J]];
        }
        const int Owner = ThreadId();
        if (ProfOn)
        {
          ++ANSplitW;
          ANChunks += uint64_t(Ch1 - Ch0);
        }
#pragma omp taskgroup
        {
          for (int K = Ch0 + 1; K < Ch1; ++K)
          {
#pragma omp task default(shared) firstprivate(K)
            {
              const uint64_t CyK = CyP();
              Values(ChU[size_t(K)] - U0, ChU[size_t(K) + 1] - U0, PrC[size_t(K - Ch0)]);
              if (ProfOn && ThreadId() != Owner)
              {
                ++ANChunksOther;
                ACyChunksOther += CyP() - CyK;
              }
            }
          }
          Values(0, ChU[size_t(Ch0) + 1] - U0, 0);
        }
      }
      CyVal += CyP() - Cy1;
      if (ProfOn)
      {
        ANVecAll += NVecAll;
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
    TlExit(Tw);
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
      fprintf(stderr, "v7 dec balance: %d warps, %d threads busy, Mcycles per thread max %.1f avg %.1f min %.1f\n", NW, Nt,
              double(Mx) / 1e6, double(Sm) / 1e6 / Nt, double(Mn) / 1e6);
  }
  Pf.Mark("decode");
  if (Pp)
  {
    if (Bad)
    {
      *Err = "v7 stream: corrupt symbols or tails";
      return false;
    }
    FinishPart<Real>(D, Hd, *Pp, LvW, WinD, WinO, OutV, NT, CoarseArr, CoarseBoxes);
    if (CoarseUse && !CoarseArr)
    { // (the coarsest level, lifted, is only read after its lifting: Sl is finer; by boxes: the stream marked as seen)
      std::unique_ptr<scratch> Arr;
      if (!CoarseBoxes)
        Arr = std::move(LvS[size_t(NLv - 1)]);
      CoarseStore(Cv, std::move(Arr));
    }
    if (ProfOn)
      fprintf(stderr, "v7 dec part coarsest level: %s%s\n",
              !CoarseUse ? "the part's level" : CoarseArr ? "cached" : CoarseSeen ? "decoded whole, stored" : "first part, marked",
              CoarseBoxes ? ", lifted by boxes" : "");
    Pf.Mark("lift+out");
    Pf.Print("v7 dec part");
    if (Pf.On)
      fprintf(stderr, "v7 dec part units Mcycles (all threads): symbols %.1f values %.1f; value rows: vector %.2f M scalar %.2f M\n",
              double(ACySym) / 1e6, double(ACyVal) / 1e6, double(ANRowVecAll) / 1e6, double(ANRowScalAll) / 1e6);
    return true;
  }
  /* the lifting, coarse to fine (the low pass of a brick-path level inserted as its rows enter the XY lifting) */
  for (int Lev = Overlap ? 0 : NLv - 1; Lev >= 0 && !Bad; --Lev)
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
  if (Pf.On)
    fprintf(stderr, "v7 dec value chunks: %llu warps split into %llu chunks, %llu chunks (%.1f Mcycles) run by other threads\n",
            (unsigned long long)ANSplitW, (unsigned long long)ANChunks, (unsigned long long)ANChunksOther,
            double(ACyChunksOther) / 1e6);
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
      if (Ax == 2)
        SepLiftZ<Real>(false, Ar, N3, D.SepPasses, NT, nullptr, false, 0, Direct && Ax == LastSep ? Hd.Center : 0);
      else
        idx2::SeparableLiftSweep(false, &Vol, Ax, D.SepPasses, nullptr, false, 0, Direct && Ax == LastSep ? Hd.Center : 0);
    }
  Pf.Mark("lift");
  const double C0 = Hd.Center;
  if (F32of64)
  { /* float transform of float64 data: converted by level 0's Z lifting (OutZ), else from the scratch array here */
    if (!OutZ)
    {
      double* Od = (double*)OutV;
      const float* Fs = (const float*)Ar;
#pragma omp parallel for num_threads(NT) schedule(static) if (NT > 1)
      for (int64_t I = 0; I < NV; ++I)
        Od[I] = double(Fs[I]) + C0;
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
  TlPrint(NT);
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

std::string
StreamError(const uint8_t* In, size_t Bytes)
{
  stream_header Hd;
  if (Bytes < sizeof(stream_header))
    return "truncated stream";
  memcpy(&Hd, In, sizeof(Hd));
  if (Hd.Magic != stream_header().Magic)
    return "not a v7 stream";
  if (const char* R = StreamRefusal(Hd.Version, Hd.Flags))
    return R;
  return Hd.TotalBytes <= Bytes ? "" : "truncated stream";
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
  Hd.Flags = StreamFlags;
  Hd.Reserved6[1] = SepBrick;
  return Hd.F32Transform ? CompressT<float>(In, Dims, F64Input, O, Ly, &Hd, Out, Err)
                         : CompressT<double>(In, Dims, F64Input, O, Ly, &Hd, Out, Err);
}

/* a stream shape's layout and the decoder's geometry of it, built once per process and shared (fields, time steps and
parts of one stream have the same shape; BuildLayout was 3-21% of a small part, 0.4 ms (500 x 500 x 100) .. 3 ms
(512^3) of a whole decode, serial): the 2 most recent shapes kept */
static std::shared_ptr<const dec_layout>
SharedLayout(const stream_header& Hd)
{
  struct entry
  {
    int Key[7];
    std::shared_ptr<const dec_layout> Ly;
  };
  static std::mutex M;
  static std::vector<entry> Cache; // (the most recent last)
  const int Key[7] = { int(Hd.Dims[0]), int(Hd.Dims[1]), int(Hd.Dims[2]), Hd.F64Input != 0 ? 1 : 0, int(Hd.SepAxes),
                       int(Hd.NLevels), int(Hd.Reserved6[1]) };
  {
    std::lock_guard<std::mutex> G(M);
    for (size_t I = 0; I < Cache.size(); ++I)
      if (!memcmp(Cache[I].Key, Key, sizeof(Key)))
      {
        entry E = Cache[I];
        Cache.erase(Cache.begin() + std::ptrdiff_t(I));
        Cache.push_back(E);
        return E.Ly;
      }
  }
  std::shared_ptr<dec_layout> Ly = std::make_shared<dec_layout>();
  if (!BuildLayout(Hd.Dims, Hd.F64Input != 0, Hd.SepAxes, Hd.NLevels, Hd.Reserved6[1], &Ly->Ly))
    return nullptr;
  BuildDecGeo(Ly->Ly, &Ly->DG);
  std::lock_guard<std::mutex> G(M);
  constexpr size_t MaxShapes = 2;
  if (Cache.size() >= MaxShapes)
    Cache.erase(Cache.begin());
  entry E;
  memcpy(E.Key, Key, sizeof(Key));
  E.Ly = Ly;
  Cache.push_back(E);
  return Ly;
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
    *Err = StreamError(In, Bytes);
    return false;
  }
  prof Pf;
  const std::shared_ptr<const dec_layout> Ly = SharedLayout(Hd);
  if (!Ly)
  {
    *Err = "BuildPlan failed";
    return false;
  }
  Pf.Mark("layout");
  Pf.Print("v7 dec pre");
  const int NT = std::max(1, NThreads);
  return Hd.F32Transform ? DecompressT<float>(In, Bytes, Hd, Ly->Ly, Ly->DG, Out, NT, Err)
                         : DecompressT<double>(In, Bytes, Hd, Ly->Ly, Ly->DG, Out, NT, Err);
}

/* a stream's header and layout */
static bool
OpenStream(const uint8_t* In, size_t Bytes, stream_header* Hd, std::shared_ptr<const dec_layout>* Ly, std::string* Err)
{
  if (Bytes < sizeof(stream_header))
  {
    *Err = "truncated stream";
    return false;
  }
  memcpy(Hd, In, sizeof(*Hd));
  if (!ValidHeader(*Hd, Bytes))
  {
    *Err = StreamError(In, Bytes);
    return false;
  }
  *Ly = SharedLayout(*Hd);
  if (!*Ly)
  {
    *Err = "BuildPlan failed";
    return false;
  }
  return true;
}

bool
PartGrid(const uint8_t* In, size_t Bytes, const part& P, int From[3], int Dims[3], int Strd[3], std::string* Err)
{
  stream_header Hd;
  std::shared_ptr<const dec_layout> Ly;
  part_plan Pp;
  if (!OpenStream(In, Bytes, &Hd, &Ly, Err) || !PlanPart(Ly->Ly.Plan.Desc, P, &Pp, Err))
    return false;
  for (int A = 0; A < 3; ++A)
  {
    From[A] = Pp.From[A];
    Dims[A] = Pp.Dims[A];
    Strd[A] = Pp.Strd[A];
  }
  return true;
}

bool
DecompressPart(const uint8_t* In, size_t Bytes, const part& P, void* Out, int NThreads, std::string* Err)
{
  stream_header Hd;
  std::shared_ptr<const dec_layout> Ly;
  part_plan Pp;
  if (!OpenStream(In, Bytes, &Hd, &Ly, Err) || !PlanPart(Ly->Ly.Plan.Desc, P, &Pp, Err))
    return false;
  const int NT = std::max(1, NThreads);
  const part_plan* Q = Pp.Whole ? nullptr : &Pp; // (the whole volume: the whole decoder)
  return Hd.F32Transform ? DecompressT<float>(In, Bytes, Hd, Ly->Ly, Ly->DG, Out, NT, Err, Q)
                         : DecompressT<double>(In, Bytes, Hd, Ly->Ly, Ly->DG, Out, NT, Err, Q);
}

} // namespace idx2v7
