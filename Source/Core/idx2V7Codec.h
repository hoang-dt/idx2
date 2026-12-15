#pragma once

/* idx2 stream v7 (progressive off, CPU): the v6 transform, weights and quantization (the same decoded data as v6), a
coding of the units built for fast CPU encoding and decoding (idx2V7Codec.cpp). One variant: header Version 7, Flags 15
(idx2v7::StreamFlags); the GPU codec (Source/Cuda) writes and reads the same streams. */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace idx2v7
{

struct cpu_options
{
  int NThreads = 1;
  int SepAxes = -1;  // separable axes (-1: the plan's automatic choice)
  int NLevels = 0;   // levels (0: automatic)
  int SepBrick = 0;  // bricks along separable axes (0: the default, 16)
};

/* Compress a host array (x fastest, float or double) with an absolute tolerance. */
bool
Compress(const void* In, const int Dims[3], bool F64Input, double Tolerance, const cpu_options& O,
         std::vector<uint8_t>* Out, std::string* Err);

/* Decompress a v7 stream into a host array of the stream's input type (float or double, Dims of the header). */
bool
Decompress(const uint8_t* In, size_t Bytes, void* Out, int NThreads, std::string* Err);

/* The stream's dims and input type (false: not a v7 stream) */
bool
Peek(const uint8_t* In, size_t Bytes, int Dims[3], bool* F64Input);

/* Why a buffer is not a stream these decoders read ("" when it is one): e.g. a stream of the older brick order */
std::string
StreamError(const uint8_t* In, size_t Bytes);

/* A part of the volume to decode (idx2App's --first / --last / --downsampling, as the v1.2 decoder reads them): the
box [First, Last] (inclusive, full-resolution coordinates, clipped to the volume) sampled every 2^Down[a] samples
along axis a. The output grid (PartGrid) is the v1.2 decoder's: the box's ends rounded outward to multiples of the
strides, within the volume. The coarsest resolution the levels give is 2^(levels - 1); stronger downsampling samples
that level. Only the warps holding a brick of a level's window are decoded (idx2V7Format.h: PlanPart). */
struct part
{
  int First[3] = { 0, 0, 0 };
  int Last[3] = { 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF };
  int Down[3] = { 0, 0, 0 };
};

/* The output grid of a part of a stream's volume: samples From + i * Strd (i < Dims, full-resolution coordinates) */
bool
PartGrid(const uint8_t* In, size_t Bytes, const part& P, int From[3], int Dims[3], int Strd[3], std::string* Err);

/* Decompress a part into a host array of the stream's input type holding its output grid (x fastest) */
bool
DecompressPart(const uint8_t* In, size_t Bytes, const part& P, void* Out, int NThreads, std::string* Err);

} // namespace idx2v7
