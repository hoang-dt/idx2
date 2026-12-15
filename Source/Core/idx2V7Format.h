#pragma once

/* Stream v7: the pieces of the format shared by the CPU codec (idx2V7Codec.cpp) and the GPU codec (Source/Cuda):
constants, contexts and keys, bit streams, binary interpolative coding, varints, the model (codes, frequencies,
decoding tables) and the layout (the v7 order of the plan's units, the trees' leaf raster maps). The small helpers
compile for the device too (nvcc). The format has one variant: header Version 7, Flags 15 (StreamFlags). */

#include "idx2Plan.h"
#include "idx2V7Codec.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#define IDX2V7_HD __host__ __device__
#else
#define IDX2V7_HD
#endif

namespace idx2v7
{

constexpr int SegUnits = 64;      // units per segment of the exponent table
constexpr int RansQ = 12;         // frequency bits
constexpr uint32_t RansL = 1u << 16;
constexpr int NLanes = 32;        // rANS lanes per warp
constexpr int CarryBytes = 124;   // tail bytes carried by a warp's final states (32 lanes x 31 bits)
constexpr int MaxDepth7 = 16;
/* the header's Flags (the only variant): 1, + 2: per depth a warp's frames of its full units first, + 4: the warp
directory gives each warp's state words, + 8: the bricks of a level in v1.2's order (BuildLayout; 7: the older x-fastest
order, refused) */
constexpr uint32_t StreamFlags = 15;

/* why the decoders refuse a header's Version / Flags (nullptr: a stream they read) */
inline const char*
StreamRefusal(uint32_t Version, uint32_t Flags)
{
  if (Version == 7 && Flags == StreamFlags)
    return nullptr;
  if (Version == 7 && Flags == 7)
    return "a v7 stream of the older brick order (flags 7): re-encode it";
  return "unsupported stream (only version 7, flags 15)";
}

/* ---------------- contexts and keys ---------------- */

constexpr int NPsc = 20; // planes 0..15, then 16-19, 20-23, 24-27, 28-31
constexpr int NCs = 24;  // child states: previous sibling (6) x siblings at Ps so far (4)
constexpr int NCtx = 4 * NPsc * NCs;

IDX2V7_HD inline int
PsClass(int Ps)
{
  return Ps <= 15 ? Ps : 16 + ((Ps - 16) >> 2);
}

IDX2V7_HD inline int
PsClassMax(int C)
{
  return C <= 15 ? C : 19 + 4 * (C - 16);
}

IDX2V7_HD inline int
CtxOf(int Hc, int Psc, int Cs)
{
  return (Hc * NPsc + Psc) * NCs + Cs;
}

/* symbols of a context: internal children s = 0 .. Ps + 1, leaves 2 s + r */
IDX2V7_HD inline int
Alphabet(int Ctx)
{
  const int Hc = Ctx / (NPsc * NCs), M = PsClassMax((Ctx / NCs) % NPsc);
  return Hc ? M + 2 : 2 * M + 3;
}

/* the count part of a child state: 0 none at Ps so far, 1 none and the last existing child, 2 one, 3 more */
IDX2V7_HD inline int
CountState(int Cnt, bool Last)
{
  return Cnt == 0 ? (Last ? 1 : 0) : Cnt == 1 ? 2 : 3;
}

/* the previous-sibling part: 0 none, 1 + min(s, 3), 5 insignificant */
IDX2V7_HD inline int
PrevState(int S, int Pc)
{
  return Pc < 0 ? 5 : 1 + (S < 3 ? S : 3);
}

struct key_tab
{
  std::vector<int> Base; // per context: its first key
  int NKeys = 0;
  uint32_t HP[4][32];    // per child height class and plane: the first key of state 0 | the alphabet << 16
};

const key_tab&
Keys();

/* ---------------- bits ---------------- */

inline int
Clz32H(uint32_t V)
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
    const int N = 31 - Clz32H(V);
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

/* binary interpolative coding: T[N - 1 .. 2N - 2] = the values (>= 1), T of 2N - 1 entries */
void
BicPut(bit_out& S, std::vector<uint32_t>& T, int N);
void
BicGet(bit_in& S, std::vector<uint32_t>& T, int N);

void
PutVar(std::vector<uint8_t>& B, uint64_t V);
uint64_t
GetVar(const uint8_t* B, size_t N, size_t& Pos);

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
CodeWeights();

/* 12-bit frequencies from the codes (0: absent): every present symbol >= 1, the sum 4096 (integer arithmetic:
the same on both sides) */
void
NormCodes(const uint8_t* Q, int A, uint16_t* F);

/* the model's codes: per context its index in the coded list (-1: none), per coded context its alphabet and 128 codes */
struct model_codes
{
  std::vector<int16_t> CtxIx; // NCtx + 1
  std::vector<uint8_t> CodeA, CodeQ;
  uint32_t NUsed = 0;
};

/* the encoder's model from the key histogram (Keys().NKeys entries): frequency and cumulative per key; writes it */
void
BuildModel(const std::vector<uint32_t>& Hist, std::vector<uint16_t>* F, std::vector<uint16_t>* Cum, bit_out* Out);

/* reads the model's codes */
bool
ParseModelCodes(bit_in& Br, model_codes* M, std::string* Err);

/* ---------------- the layout ---------------- */

struct unit_geo
{
  int Chunk, Level, Tree;
  int O[3];   // origin of the brick in the level array
  int SbV[3]; // valid extent of the subband grid
  bool Full;
};

struct layout
{
  idx2gpu::host_plan Plan;
  std::vector<unit_geo> U;                    // by plan unit
  std::vector<int> Ord;                       // v7 order -> plan unit (per level the bricks in v1.2's order)
  std::vector<uint8_t> BStart;                // per v7 unit: it starts a brick (its level's first subband)
  std::vector<uint8_t> CStart;                // per v7 unit: it starts a column of bricks (ColOrder), else = BStart
  std::vector<int> EncOrd;                    // the encoder's visiting order of the v7 units (bricks x fastest)
  bool ColOrder = false;                      // separable Z, XY levels: the bricks of a level column by column, the
                                              // columns in v1.2's order of their x, y (the decoder lifts a column's
                                              // Z in cache)
  std::vector<std::vector<uint32_t>> InvLeaf; // per tree: raster (x fastest over the tree dims) -> leaf
  std::vector<std::vector<uint16_t>> LeafR;   // per tree: leaf -> raster
  int St[idx2gpu::MaxLevels][3];              // per level: the stride of a level coordinate in the full array
  int TotPasses = 0;
  std::vector<int> ULo;                       // per level (+ the end): its first v7 unit (LevelStarts)
  std::vector<float> RWf;                     // the decoder's reciprocal weights 1 / Plan.Weights, float / double
  std::vector<double> RWd;
};

bool
BuildLayout(const int Dims[3], bool F64, int SepAxes, int NLevels, int SepBrick, layout* Ly);

/* existing children of node Node (depth D): their first leaf lies in the valid extent */
inline uint32_t
ExistMask(const layout& Ly, const unit_geo& G, const idx2gpu::tree_desc& T, int D, int Node)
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

/* the first v7 unit of each level (units are level-major) */
std::vector<int>
LevelStarts(const layout& Ly);

/* ---------------- partial decoding (a part: idx2V7Codec.h) ---------------- */

/* The decoding of a part, as the v1.2 decoder's: the finest level decoded Sl (the least downsampling of the axes the
levels halve, at most the coarsest level), the output grid in level Sl's coordinates (From + i * Strd, i < Dims; the
full resolution along the axes the levels do not halve), and per level L >= Sl (level coordinates, inclusive):
- the exact positions Ex: the output's on level Sl (whole along the separable axes), on a coarser level the low pass
  the finer level's lifting box needs exact;
- the lifting box B = Ex widened by the inverse 9/7's reach (PartMargin; its first position even): lifted with
  boundary extension at its ends, it is exact on Ex;
- the window (Lo, Hi) = the bricks meeting B: what the warps decode;
the coarsest level whole (lifted whole). A warp is decoded when one of its units' bricks meets its level's window.
The reach (idx2V7Lift: the scale, then 4 steps reading the neighbors of the other parity, the ends extended by an
order-2 extrapolation from the 3 nearest samples of the other parity): a box [b, e] (b even) lifted alone is wrong
on [b, b + 3] and on (e - 3, e] ((e - 2, e] when e is odd), the error of a step's input reaching one sample further
per step; so B = [Ex's first even - 4, Ex's last rounded up to even + 3], and the coarser level's Ex is B's even
positions but its first (that one's error stays in [b, b + 3]), all of them from the volume's first sample. At a face
the extrapolation reads the samples 1, 3 and 5 away from the face, which must be right then: a box from the low face
(read before the steps 1 and 3; the input of step 3 wrong on (e - 2, e]) reaches sample 7 at least, a box to the high
face (LD odd: before the steps 1 and 3; LD even: before 2 and 4, the input of step 4 wrong on [b, b + 2]) starts at
LD - 9 (LD odd) / LD - 10 (LD even) at most. */
struct part_plan
{
  int From[3], Dims[3], Strd[3];   // the output grid, full-resolution coordinates (PartGrid)
  int Sl;
  int LFrom[3], LStrd[3];          // the output grid in level Sl's coordinates
  int Lo[idx2gpu::MaxLevels][3], Hi[idx2gpu::MaxLevels][3];   // windows (whole bricks)
  int BLo[idx2gpu::MaxLevels][3], BHi[idx2gpu::MaxLevels][3]; // lifting boxes
  bool Whole;                      // the whole volume at full resolution
  /* (CPU) the coarsest level's multi-pass lifting by boxes (InverseBrickLift: pass K on the lattice of stride 2^K
  along every axis): per pass the box of its lattice it lifts (indices, inclusive; CBHi < CBLo along an axis: nothing
  from that pass on), the level positions they span (CULo..CUHi) and their bricks (CWLo..CWHi). CPasses 0: none. */
  static constexpr int MaxCPasses = 32;
  int CPasses = 0;
  int CBLo[MaxCPasses][3], CBHi[MaxCPasses][3];
  int CULo[3], CUHi[3], CWLo[3], CWHi[3];
};
constexpr int PartMargin = 4;

bool
PlanPart(const idx2gpu::plan_desc& D, const part& P, part_plan* Pp, std::string* Err);

/* whether a part needs a unit: its brick (origin O in its level's array) meets its level's window */
inline bool
PartNeeds(const part_plan& Pp, const int BrickD[3], int Level, const int O[3])
{
  if (Level < Pp.Sl)
    return false;
  for (int A = 0; A < 3; ++A)
    if (O[A] > Pp.Hi[Level][A] || O[A] + BrickD[A] - 1 < Pp.Lo[Level][A])
      return false;
  return true;
}

/* per warp (WarpU: [NW + 1] first v7 unit of each warp): whether a part needs one of its units */
std::vector<uint8_t>
PartWarps(const layout& Ly, const part_plan& Pp, const int* WarpU, int NW);

} // namespace idx2v7
