#pragma once

/* Plain data shared by the host plan (built with the idx2 core, compiled by the host compiler) and the
CUDA kernels. Everything here mirrors the CPU v1.1 layout (idx2Common / idx2BrickCoder): the same levels,
subbands, octrees and per-position weights, so that the GPU codes exactly the bits the CPU codes. */

#include <stdint.h>
#include <vector>

namespace idx2gpu
{

constexpr int MaxLevels = 16;
constexpr int MaxDepth = 12;

/* Octree of a subband of dims D (powers of two), as GetSubbandTree builds it: leaves are enumerated
depth-first (longest axes split first); the nodes of depth d are numbered in the same order, so the
children of node j of depth d are the nodes j * NChildren[d] .. + NChildren[d] - 1 of depth d + 1 */
struct tree_desc
{
  int D[3];
  int Height;                  // depth of the leaves (0: a single coefficient)
  int NLeaves;
  int NodeLeaves[MaxDepth];    // leaves under one node of depth d
  int NChildren[MaxDepth];     // children of a node of depth d
  int NodeBase[MaxDepth + 1];  // index of the first node of depth d in a per-unit node array
  int NNodes;                  // total nodes (all depths, leaves included)
  int64_t LeafPosBase;         // offset of the packed leaf positions (x | y << 10 | z << 20)
  int VBase[MaxDepth + 1];     // v5: offset of each depth in the per-unit node planes (VBase[Height]: the leaves)
  int VStride;                 // v5: bytes of a unit's node planes
  int64_t InvBase;             // v5: offset of the raster -> leaf table (x fastest over D)
};

/* A subband of a brick on some level: From/Strd/Dims of its grid inside the brick */
struct subband_desc
{
  int From[3], Strd[3], Dims[3];
  int Tree;
};

struct level_desc
{
  int D[3];        // dims of the level array
  int NB[3];       // bricks
  int Passes;      // lifting passes on this level (1, except the coarsest level)
};

/* A chunk: all bricks of one (level, subband); units are the bricks, in x-fastest order */
struct chunk_desc
{
  int Level, Sub;   // Sub = index into the subband table
  int UnitBase, NUnits;
  int64_t WBase[3]; // offsets of this subband's per-position weight tables (one per axis, level D[a] entries)
  int64_t NodeBase = 0; // v5: offset of the chunk's per-unit node planes (NodeStride bytes per unit)
};

struct plan_desc
{
  int Dims[3];
  int F64Input;      // input samples are float64
  int Wavelet;       // 1 = CDF 9/7 (0 = 5/3: not implemented on the GPU)
  int NLevels;
  int Axes;          // mask of the axes transformed by the levels
  int SepAxes, SepPasses;
  int BrickD[3];
  int NChunks, NUnits, NSubbands, NTrees;
  int MaxLeaves, MaxNodes;
  int Rounding64;
  double RecOffset;
  level_desc Levels[MaxLevels];
};

/* Host-side plan (tables uploaded to the GPU by the codec) */
struct host_plan
{
  plan_desc Desc;
  std::vector<subband_desc> Subbands;
  std::vector<tree_desc> Trees;
  std::vector<uint32_t> LeafPos;
  std::vector<chunk_desc> Chunks;
  std::vector<double> Weights;       // all per-level per-axis weight tables
  std::vector<double> SepNorms;      // unused (the separable axis weights are folded into Weights)
  std::vector<std::vector<char>> BrickOrder; // per level: v1.2's brick order (idx2_file::BricksOrderStr: the axes of a
                                             // brick index's bits, most significant first; idx2::GetLinearBrick)
};

/* Build the plan (layout only: independent of the data and of the tolerance). SepAxes: -1 = automatic
(the CPU's proposal rule, without its data-dependent trial), otherwise a mask. */
bool
BuildPlan(const int Dims[3], bool F64Input, int SepAxes, int NLevels, host_plan* Plan, int SepBrick = 0);

/* the brick size along separable axes that BuildPlan uses when not given (IDX2GPU_SEPBRICK, 16) */
int
DefaultSepBrick();

/* Lowest coded bit plane for a tolerance (same rule as the CPU: largest power of two <= tolerance) */
int
CutFromTolerance(double Tolerance);

/* Whether the CPU would run the transform of float32 data in single precision */
bool
UseF32(double Tolerance, double Range);

} // namespace idx2gpu
