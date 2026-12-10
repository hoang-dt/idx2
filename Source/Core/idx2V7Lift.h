#pragma once

/* CDF 9/7 lifting for stream v7: the arithmetic and boundary extension of idx2BrickCoder's LiftLines / LiftRowEO,
reorganized so that each call is one pass over memory:
- lines are lifted by a lag-1 pipeline (stage s of the lifting runs one row behind stage s - 1; a window of 7 rows
  stays in L1), the extrapolated neighbors of the first and last rows precomputed on copies of the 16 rows at each
  end (so the results equal the stage-by-stage lifting);
- the XY lifting of a plane runs the X lifting of a row as it enters (forward) or leaves (inverse) the Y pipeline;
- the input conversion and centering (forward) and the center add (inverse) ride along. */

#include <cstdint>
#include <vector>

namespace idx2v7
{

/* the next level's low pass (inverse): put at the even samples of the even rows of the planes (of the even planes when
ZShift = 1) as they enter the Y pipeline */
template <typename Real> struct low_pass
{
  const Real* P = nullptr;
  int64_t RowStride = 0, PlaneStride = 0;
  int NX = 0, NY = 0, ZShift = 0;
  /* (inverse) bricks of BX x BY x BZ positions the decoder did not write (all zero): one byte per brick (1: empty), x
  fastest, NBx x NBy per layer of bricks; their row segments are zero-filled as the rows enter */
  const uint8_t* Empty = nullptr;
  int BX = 0, BY = 0, BZ = 0, NBx = 0, NBy = 0;
};

/* X and Y lifting of the planes [Z0, Z1) of an NX x NY x ... array (x fastest, rows RowStride elements apart, planes
PlaneStride), in place. Forward: X then Y; when Src is not null, a row is first read from Src (same layout, float32 or
float64 per SrcF64) minus Center. Inverse: Y then X (LL: the next level's low pass, inserted first); AddC (when not 0)
added to the final values (float rows: in float); ZScale: the final values multiplied by the inverse Z lifting's scale
of their plane (its first stage: the Z lifting then runs with PreScaled). */
template <typename Real>
void Lift97XY(bool Forward, Real* A, int NX, int NY, int64_t RowStride, int64_t PlaneStride, int Z0, int Z1,
              const void* Src, bool SrcF64, double Center, double AddC, const low_pass<Real>* LL = nullptr,
              bool ZScale = false);

/* Lift97XY's inverse (no low pass) of planes [Z0, Z1) only NX < 32 wide: per plane the Y lifting, then the X lifting
with the plane transposed (a lane per row: Pipe instead of a short LiftRowX per row; the same arithmetic, bit for bit),
then AddC. */
template <typename Real>
void Lift97XYThin(Real* A, int NX, int NY, int64_t RowStride, int64_t PlaneStride, int Z0, int Z1, double AddC);

/* Z lifting of the lanes [L0, L1) of each of the NZ planes (PlaneStride elements apart), in place, in chunks of
lanes; AddC (when not 0, inverse) added to the final values. Inverse with OutD (AddC 0): the final values go to OutD
(same layout) as double(value) + OutC instead of back to A (OutStream: by streaming stores). Inverse with PreScaled:
the planes are scaled already (Lift97XY's ZScale): no scale stage. */
template <typename Real>
void Lift97Z(bool Forward, Real* A, int NZ, int64_t PlaneStride, int64_t L0, int64_t L1, double AddC,
             double* OutD = nullptr, double OutC = 0, bool OutStream = false, bool PreScaled = false);

/* the inverse lifting of a level with Z (LD: its dims) on one thread: XY (Lift97XY with the low pass LL, ZScale) then Z
(Lift97Z, PreScaled, AddC / OutD as there) in one sweep over z: 2 planes XY lifted at a time (the first time 16),
then the Z pipelines advanced through the planes ready (in cache). The same values as the two passes; with threads
the two passes are faster (a slab's planes XY lifted on one CCX, read by Z tasks on all). Nyx 2^-8 .. 2^-16 x0.96 ..
0.98, Miranda x0.91 .. 0.93 (1 thread, homer) */
template <typename Real>
void Lift97XYZInv1(Real* A, const int* LD, const low_pass<Real>* LL, double AddC, double* OutD, double OutC);

/* Separable multi-level lifting along Z (idx2BrickCoder's SeparableLiftSweep along Z: after pass k the low band first,
pass k + 1 on it) of the lanes [L0, L1) of each plane, in chunks of lanes kept in a buffer across the passes (one
read and one write of the array). Forward: the input read from Src (same layout, float32 / float64 per SrcF64)
minus Center when Src is not null. Inverse: AddC (when not 0) added to the final values. */
template <typename Real>
void Lift97ZSep(bool Forward, Real* A, int NZ, int64_t PlaneStride, int NPasses, int64_t L0, int64_t L1,
                const void* Src, bool SrcF64, double Center, double AddC, int ChunkLanes = 0);

/* the chunk of lanes of Lift97ZSep for NZ planes (its buffers in about half of L2) */
int SepChunk(int NZ, int RealBytes);

} // namespace idx2v7
