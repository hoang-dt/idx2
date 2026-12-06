#pragma once

/* idx2 stream v6 (progressive off) on the CPU: compression and decompression of the stream the GPU codec writes and
reads (Source/Core/idx2V6.h, idx2Stream.h). Either side decodes the other's streams. */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace idx2v6
{

struct cpu_options
{
  int NThreads = 1;
  int SepAxes = -1;   // separable axes (-1: the plan's automatic choice)
  int NLevels = 0;    // levels (0: automatic)
  int SepBrick = 0;   // bricks along separable axes (0: the default, 16)
  int JR = 1;         // joint first refinement symbols
  int UsePrior = 1;   // the default model may be chosen per context
  int SymSet = 1;     // 1: symbol set D (idx2V6.h; header Flags bit 1), 0: the per-plane masks
  double WarpFill = 0; // rANS warps wanted (0: the GPU's default)
};

/* Compress a host array (x fastest, float or double) with an absolute tolerance. */
bool
Compress(const void* In, const int Dims[3], bool F64Input, double Tolerance, const cpu_options& O,
         std::vector<uint8_t>* Out, std::string* Err);

/* Decompress a v6 stream (written by the CPU or the GPU codec) into a host array of the stream's input type
(float or double, Dims of the header). */
bool
Decompress(const uint8_t* In, size_t Bytes, void* Out, int NThreads, std::string* Err);

/* The stream's dims and input type (false: not a v6 stream) */
bool
Peek(const uint8_t* In, size_t Bytes, int Dims[3], bool* F64Input);

} // namespace idx2v6
