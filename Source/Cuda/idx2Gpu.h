#pragma once

/* idx2 v1.1 on the GPU: the same transform (global CDF 9/7 lifting per level with polynomial boundary
extension, separable axes), the same weights, quantizer and octree bit-plane coder as the CPU v1.1, with
the bits of each bit plane reordered so that a thread block can decode a coding unit with prefix sums
(refinement bits, then significance bits depth by depth, then signs). The set of coded bits is the CPU's.

Data stay on the GPU: Compress takes a device array (float or double) and produces a device buffer;
Decompress the reverse. */

#include <cstddef>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "../Core/idx2Stream.h"

namespace idx2gpu
{



struct codec_impl;

class codec
{
public:
  codec();
  ~codec();
  /* Plan the layout for an array (x fastest). SepAxes: -1 = the CPU's automatic proposal. */
  bool Init(const int Dims[3], bool F64Input, int SepAxes = -1, int NLevels = 0);
  /* Compress a device array; returns the size of the compressed buffer (0 on error) and its device
  address (owned by the codec, valid until the next call) */
  size_t Compress(const void* DIn, double Tolerance, cudaStream_t S, const uint8_t** DOut);
  /* Decompress a buffer produced by Compress (the header is read from the device unless given) */
  bool Decompress(const uint8_t* DComp, size_t Bytes, void* DOut, cudaStream_t S,
                  const stream_header* Header = nullptr);
  const stream_header& Header() const;
  std::string Stats() const;
  std::string Error() const;

private:
  codec_impl* I;
};

} // namespace idx2gpu
