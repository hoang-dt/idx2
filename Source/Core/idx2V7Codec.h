#pragma once

/* idx2 stream v7 (progressive off, CPU): the v6 transform, weights and quantization (the same decoded data as v6), a
coding of the units built for fast CPU encoding and decoding (idx2V7Codec.cpp). One variant: header Version 7, Flags 7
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

} // namespace idx2v7
