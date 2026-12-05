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

namespace idx2gpu
{

struct stream_header
{
  uint32_t Magic = 0x32584449; // "IDX2"
  uint32_t Version = 4;
  int32_t Dims[3] = { 0, 0, 0 };
  int32_t F64Input = 0;
  int32_t F32Transform = 1;
  int32_t SepAxes = 0;     // as chosen at encoding (mask)
  int32_t NLevels = 0;     // as chosen at encoding (0 = automatic)
  int32_t Cut = 0;         // lowest coded bit plane (absolute)
  int32_t Rounding64 = 21;
  int32_t NUnits = 0, NChunks = 0;
  double RecOffset = 0.5;
  double Tolerance = 0;
  double Min = 0, Max = 0;
  uint64_t TableOffset = 0, PayloadOffset = 0; // bytes; tables: BIC-coded exponents and bits per unit
  uint64_t TableBits = 0, PayloadBits = 0, TotalBytes = 0;
  /* lossless stage: the payload bytes coded with nvCOMP ANS (byte symbols) in chunks of AnsChunkBytes; the
  payload region then holds uint32 compressed sizes[AnsChunks], padded to 16 bytes, then the chunks (each at
  a 16-byte aligned offset) */
  int32_t Lossless = 0;
  uint32_t AnsChunkBytes = 0;
  uint64_t AnsChunks = 0;
  double Center = 0; // subtracted before the transform (the mean), added back after the inverse
  /* Version 5 (exponent-first): the node planes are coded as rANS symbols (model region: pass/segment table and
  the frequency tables; symbol region: per segment 32 states then the 16-bit words); the payload holds the tails
  (sign + bits below the MSB of every significant coefficient), unit by unit */
  uint64_t ModelOffset = 0, ModelBytes = 0, SymOffset = 0, SymBytes = 0;
  /* Version 6 (progressive off, see Source/Core/idx2V6.h): v5's layout with the CPU v1.2 significance symbols.
  Flags bit 0: joint first refinement symbols */
  int32_t Flags = 0;
  int32_t Reserved6[7] = {};
};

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
