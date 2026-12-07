#pragma once

/* The idx2 stream, progressive off (version 6: the CPU and the GPU codecs both encode and decode it; symbols, contexts
and the model: Source/Core/idx2V6.h): a fixed header, then the regions it addresses (unit tables at TableOffset, the
stored leaf tails at PayloadOffset, the model region at ModelOffset, the rANS segments at SymOffset). Only Version 6
with Flags 3 (joint first refinement, symbol set D) is written and read. */

#include <cstddef>
#include <cstdint>

namespace idx2gpu
{

struct stream_header
{
  uint32_t Magic = 0x32584449; // "IDX2"
  uint32_t Version = 6;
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
  uint64_t TableOffset = 0, PayloadOffset = 0; // bytes; tables: BIC-coded exponents and tail bits per unit
  uint64_t TableBits = 0, PayloadBits = 0, TotalBytes = 0;
  int32_t Reserved0 = 0;  // (0)
  uint32_t Reserved1 = 0; // (0)
  uint64_t Reserved2 = 0; // (0)
  double Center = 0;      // subtracted before the transform (the mean), added back after the inverse
  /* the model region (the warp directory, then the frequency tables) and the symbol region (per rANS warp: 32 states,
  then the 16-bit words); the payload holds the leaf tails (the sign and the bits below the first refinement bit),
  unit by unit, without the bytes the rANS states carry */
  uint64_t ModelOffset = 0, ModelBytes = 0, SymOffset = 0, SymBytes = 0;
  int32_t Flags = 0;         // bit 0: joint first refinement, bit 1: symbol set D (always 3)
  int32_t Reserved6[7] = {}; // [0] the default model's hash, [1] the brick size along separable axes
};

} // namespace idx2gpu
