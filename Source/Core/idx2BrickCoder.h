#pragma once

/*
The progressive (format 1.2) coder:
- Transform: separable CDF 9/7 lifting, each level of the hierarchy transformed as a whole (the bricks only
  partition the coefficients), with polynomial extension at the boundaries. The layout is interleaved and in place:
  after pass k (lattice stride 2^k), the low-pass coefficients sit on the even lattice points and the high-pass
  ones on the odd lattice points, so the subband grids are exactly those produced by BuildSubbands(BrickDims3, ...).
  Separable axes (whose depth differs from the others') are decomposed on their own first (1D, Mallat order).
- Coder: each (brick, subband) is coded by an octree set-partitioning bit-plane coder: one exponent (the top bit
  plane) per brick-subband, then the joint significance masks of every significant node's children (Huffman codes
  per context, see "Joint significance coding" in idx2BrickCoder.cpp), signs and refinement bits. Bits of bit plane
  B go to the stream of plane group B / BitPlanesPerChunk, so each group can be stored in its own chunk and
  decoding can stop at any group (precision progressive).
*/

#include "Common.h"
#include "Array.h"
#include "Volume.h"
#include "Wavelet.h"
#include <vector>


namespace idx2
{


/* Forward/inverse CDF 9/7 lifting of the valid region (Valid3) of a volume (f32 or f64). NPasses dyadic passes
are performed; pass k works on the lattice with stride 2^k. */
void
ForwardBrickLift(volume* Vol, const v3i& Valid3, int NPasses, int AxisMask = 7);

void
InverseBrickLift(volume* Vol, const v3i& Valid3, int NPasses, int AxisMask = 7);

/* InverseBrickLift of a whole volume restricted to boxes: pass K lifts only the box Lo[K]..Hi[K] of its lattice
(stride 2^K along every axis; indices, inclusive; empty along an axis: nothing), its lines cut to the box and lifted as
whole lines (the ends extended there): the boxes' interiors get InverseBrickLift's samples when each box holds the reach
of what the finer passes need (idx2v7::PlanPart's coarsest-level boxes) */
void
InverseBrickLiftBoxes(volume* Vol, int NPasses, int AxisMask, const int (*Lo)[3], const int (*Hi)[3]);

/* One pass of either on the lattice with a stride per axis (Count3 samples per axis): lifts the axes of DoMask
(the in-place pyramid of stream v7, whose levels may stride only some axes) */
void
LiftPass(bool Forward, volume* Vol, const v3i& Count3, const v3i& Stride3, int DoMask);


/* L2 norm of the 1D synthesis basis function at a given depth (1 = finest), low or high pass */
f64
BasisNorm(int Depth, bool High);


/* Per-axis weights of the coefficients of subband S of a brick on the given level: the weight of the coefficient
at (I, J, K) in the subband grid is W[0][I] * W[1][J] * W[2][K], the L2 norm of its synthesis basis function. The
brick starts at Origin3 in a level array of dims LevelDims3; the boundary corrections only apply at the edges of
the level array. Each W[D] has Dims(S.Grid)[D] entries. */
void
SubbandAxisWeightsGlobal(int Level, const subband& S, const v3i& BrickDims3, const v3i& Origin3,
                         const v3i& LevelDims3, f64* W[3], int SepAxes = 0, int SepPasses = 0);

/* Number of threads used by the lifting of large (global) arrays */
void
SetLiftThreads(int N);

/* Whether the transform can run in single precision: the rounding noise of f32 lifting must stay far below
the quantization step. The smallest tolerance kept in f32, as a power of 2 of the value range: not centered
(float32 data): 2^-15; Centered (the data minus their mean, format 1.2): float32 data 2^-16 (<= 0.034 dB
on 8 SDRBench fields; 2^-18 cost up to 0.5 dB), float64 data 2^-12 (Miranda density lost 0.11 dB at 2^-14: its
coarse coefficients stay large). */
bool
UseF32Transform(f64 Tolerance, f64 Range, bool F64Input = false, bool Centered = false);

int
GetLiftThreads();

/* Multi-level 1D lifting along one axis of a whole volume (the separable axes) */
void
SeparableLift(bool Forward, volume* Vol, int Axis, int NPasses);

/* The same in one sweep (all passes per tile of lines; the same results). Forward may read its input from Src
(float32 or float64, minus Center); inverse adds AddC to every sample it writes. */
void
SeparableLiftSweep(bool Forward, volume* Vol, int Axis, int NPasses, const void* Src = nullptr, bool SrcF64 = false,
                   f64 Center = 0, f64 AddC = 0);


/* Number of valid coefficients of a subband (grid) given the valid extent of the brick */
idx2_Inline v3i
SubbandValidDims(const grid& SbGrid, const v3i& Valid3)
{
  v3i F3 = From(SbGrid), S3 = Strd(SbGrid), D3 = Dims(SbGrid);
  v3i R3;
  for (int D = 0; D < 3; ++D)
    R3[D] = Valid3[D] <= F3[D] ? 0 : Min(D3[D], (Valid3[D] - F3[D] + S3[D] - 1) / S3[D]);
  return R3;
}


/* Octree over a subband of dims D3 (each a power of two). Leaves are enumerated depth-first. */
struct subband_tree
{
  v3i Dims3;
  int NLeaves = 0;
  int Height = 0;                        // depth of the leaves
  stack_array<int, 10> NodeLeaves;       // number of leaves under one node at each depth
  stack_array<int, 10> NChildren;        // number of children of a node at each depth
  array<u32> LeafPos;                    // packed (x | y << 10 | z << 20) of each leaf
  array<i32> LeafOffset;                 // x + y * Dims.X + z * Dims.X * Dims.Y
  array<u32> RasterLeaf;                 // inverse of LeafOffset: the leaf at each raster position
};

/* Thread-safe; trees are built once per distinct shape and never freed */
const subband_tree*
GetSubbandTree(const v3i& Dims3);


struct bit_writer
{
  u64* Data = nullptr; // storage (u64 words)
  i64 Cap = 0;         // capacity in words
  i64 NWords = 0;
  u64 Buf = 0;
  int NBits = 0;
};


struct bit_reader
{
  const u8* Ptr = nullptr;
  const u8* End = nullptr; // (a backward reader: Lo, so that Ptr + 8 <= End never holds)
  u64 Buf = 0;
  int NBits = 0;
  const u8* Lo = nullptr; // a backward reader: the stream's first byte (it reads the bytes below Ptr, down to Lo)
};


void
InitRead(bit_reader* Br, const u8* Begin, const u8* End);

/* Start reading at bit BitPos of the stream that begins at Base */
void
InitReadAt(bit_reader* Br, const u8* Base, const u8* End, i64 BitPos);

/* Read the bits of the stream that begins at Base backward: bit EndBitPos - 1 first, then EndBitPos - 2, ... (then
zeros below bit 0); the second brick of a pair is written that way (idx2Container12.h) */
void
InitReadBackAt(bit_reader* Br, const u8* Base, i64 EndBitPos);

/* Number of bits consumed from the stream that begins at Base (a forward reader) */
idx2_Inline i64
ReaderBitPos(const bit_reader& Br, const u8* Base)
{
  return i64(Br.Ptr - Base) * 8 - Br.NBits;
}


/* Per-thread scratch space for the coder */
struct brick_coder_ws
{
  array<f64> Vals;     // coefficient values in tree order
  array<u64> Mags;     // quantized magnitudes in tree order
  array<u8> Signs;     // signs in tree order
  array<u64> Ors[10];  // OR of the magnitudes of each node, per depth
  bit_writer Writers[64];
  bit_reader Readers[64];
};

void
Dealloc(brick_coder_ws* Ws);


/* Result of encoding one subband */
struct subband_code
{
  i16 TopAbs = 0;   // absolute top bit plane
  i16 CutAbs = 0;   // absolute lowest coded bit plane
  bool Empty = true;
  int NGroups = 0;  // number of plane groups (writers 0..NGroups-1, group 0 is the top group)
  i16 TopKey = 0;   // bit plane key of group 0
};


/* Joint significance coding (see "Joint significance coding" in idx2BrickCoder.cpp): the decisions of
a node's children at one plane form one symbol (a mask), coded with static Huffman codes per context. */
constexpr int SigNCtx = 8 * 8 * 9 * 6; // (children height, planes since the parent, candidates, parent plane bucket)
constexpr int SigEsc = 256;            // escape symbol: the mask follows raw
constexpr int SigMaxLen = 12;          // longest code

idx2_Inline int
SigCtx(int Hc, int R, int NCand, int Psb)
{
  return ((Hc * 8 + R) * 9 + NCand) * 6 + Psb;
}

idx2_Inline int
SigCtxCandidates(int Ctx)
{
  return (Ctx / 6) % 9;
}

/* Sign contexts (after the mask contexts): the signs of the leaves of a group that become significant at a plane,
as one symbol; context: how many (1..8), the sign of the group's last leaf that became significant before (none,
+, -) */
constexpr int SignNCtx = 8 * 3;

idx2_Inline int
SignCtx(int NNew, int Prev)
{
  return SigNCtx + (NNew - 1) * 3 + Prev;
}

/* Joint first refinement contexts (after the sign contexts): in a leaf group, at the plane
below the group's top plane Ps, the mask of the candidates and the first refinement bits of the leaves significant
at Ps form one symbol (candidates' bits low, refinement bits high; <= 8 bits). Context: the number of candidates,
the bucket of Ps. (A leaf that becomes significant at its group's top plane is usually in the lower half of its
range: p(1) ~ 0.25-0.3 for that bit.) */
constexpr int RefJCtx0 = SigNCtx + SignNCtx;
constexpr int RefJNCtx = 9 * 6;
constexpr int SigNCtxAll = RefJCtx0 + RefJNCtx;

idx2_Inline int
RefJCtx(int NCand, int Psb)
{
  return RefJCtx0 + NCand * 6 + Psb;
}

idx2_Inline bool
IsSignCtx(int Ctx)
{
  return Ctx >= SigNCtx && Ctx < RefJCtx0;
}

/* the number of bits of a context's symbols (candidates of a mask, signs; joint first refinement: up to 8) */
idx2_Inline int
SigCtxBits(int Ctx)
{
  return Ctx < SigNCtx ? SigCtxCandidates(Ctx) : Ctx < RefJCtx0 ? (Ctx - SigNCtx) / 3 + 1 : 8;
}

struct sig_counts
{
  u32 N[SigNCtxAll][257];
  u8 Used[SigNCtxAll]; // (encoder) the context was counted (the rows of the others are never touched)
};

struct sig_model
{
  bool Has[SigNCtxAll] = {};      // the context has codes (else: raw bits)
  u8 Choice[SigNCtxAll] = {};     // (model file) 0: raw, 1: the default model's codes, 2: stored code lengths
  u8 Len[SigNCtxAll][257] = {};   // code lengths (0: the symbol has no code and escapes)
  u16 Code[SigNCtxAll][257] = {}; // codes, bit-reversed (the first bit is the LSB)
  u8 MaxLen[SigNCtxAll] = {};
  u32 TabOff[SigNCtxAll] = {};
  std::vector<u16> Tab;           // decoding tables: entry = symbol | length << 9
  bool AnySign = false;           // a sign context has codes (else the signs are raw bits)
};

struct sig_coder
{
  const sig_model* Model = nullptr; // the codes (unused when counting)
  sig_counts* Counts = nullptr;     // set: only count the masks (nothing is written)
};

/* Huffman codes (length <= SigMaxLen) per context from the counts A (+ B) of a sample of 1 / Scale of the data:
per context the cheapest of raw masks, the default model's codes (Prior), codes made from the counts (with B, two
halves of the sample, judged by cross validation). */
void
BuildSigModel(const sig_counts& A, const sig_counts* B, f64 Scale, sig_model* Model, const sig_model* Prior = nullptr);

/* The default model compiled in (idx2SigPrior.cpp; null if none) and its identifier (stored in model files that
use it) */
const sig_model*
GetSigPrior();

u32
SigPriorHash();

/* Build the default model from count dumps (IDX2_SIG_DUMP files) in Dir, write it (model file format) to Out */
bool
TrainSigPrior(const char* Dir, const char* Out);

/* Fill the codes and decoding tables from Has / Len */
void
FinishSigModel(sig_model* Model);


/* Encode the values in Ws->Vals (tree order, already weighted; invalid leaves must be 0).
Cut is the absolute lowest bit plane to code (global), Bpc the number of bit planes per group, Rounding the
quantizer's rounding offset (in steps). Sc: the codes, or the counts to accumulate (nothing written). */
subband_code
EncodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, int Cut, int Bpc, f64 Rounding,
                  const sig_coder& Sc);

/* Bytes of the stream of group G after EncodeSubbandTree */
idx2_Inline i64
WriterBytes(const bit_writer& W)
{
  return W.NWords * 8 + (W.NBits + 7) / 8;
}

/* Copy the bytes of a writer (flushes the pending bits into the last word) */
const u8*
WriterData(bit_writer* W);


/* Decode one subband. Ws->Readers[0..NGroups-1] must be set up (group 0 = top group).
LowAbs is the absolute lowest plane to decode (>= the encoded cut, at a group boundary).
Writes the reconstructed (still weighted) values into Ws->Vals (tree order). */
void
DecodeSubbandTree(brick_coder_ws* Ws, const subband_tree& T, const v3i& Valid3, i16 TopAbs, i16 CutAbs, i16 LowAbs,
                  int Bpc, f64 RecOffset, f64 Rounding, const sig_model& Model);


/* plane keys: BpKey = (plane + bias) / Bpc */
idx2_Inline i16
PlaneKey(int PlaneAbs, int Bpc)
{
  return i16((PlaneAbs + 1024) / Bpc);
}


} // namespace idx2
