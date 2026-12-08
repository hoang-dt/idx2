/* tthresh timed in memory (cb_common.h): its compress() / decompress() (the src headers, unchanged) with the file I/O
redirected to memory by macros defined before the headers are included:
- the input "file" (ifstream) reads from the in-memory input: tthresh copies it into its own buffer and casts it to
  double, as it does from a file (the copy is tthresh's own design: a memory copy, small next to its compress);
- the compressed "file" (fopen / fwrite / fread on a FILE*) is an open_memstream buffer, read back with fmemopen;
- the decompressed "file" (ofstream) writes the cast samples into the caller's array.
Settings as the tthresh tool: -t float|double -s nx ny nz -p <psnr> (target psnr); OpenMP threads = --threads.
Built like the tool (-O3 -DNDEBUG -fopenmp, -I external for Eigen; -std=c++14 instead of the tool's c++11). */

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>

#include <Eigen/Dense>
#include <omp.h>

#include "cb_common.h"

namespace cbt
{
const unsigned char* In = nullptr; // the input "file"
size_t InBytes = 0;
char* Comp = nullptr; // the compressed "file" (open_memstream)
size_t CompBytes = 0;
unsigned char* Out = nullptr; // the decompressed "file"
size_t OutBytes = 0;
} // namespace cbt


/* the input file: a seekable stream over cbt::In */
struct cb_membuf : std::streambuf
{
  cb_membuf(const unsigned char* B, size_t N) { setg((char*)B, (char*)B, (char*)B + N); }
  pos_type seekoff(off_type Off, std::ios_base::seekdir Dir, std::ios_base::openmode) override
  {
    char* P = Dir == std::ios_base::beg ? eback() : Dir == std::ios_base::cur ? gptr() : egptr();
    P += Off;
    if (P < eback() || P > egptr())
      return pos_type(off_type(-1));
    setg(eback(), P, egptr());
    return pos_type(P - eback());
  }
  pos_type seekpos(pos_type Pos, std::ios_base::openmode M) override
  {
    return seekoff(off_type(Pos), std::ios_base::beg, M);
  }
};

struct cb_ifstream : std::istream
{
  cb_membuf Buf;
  cb_ifstream(const char*, std::ios_base::openmode = std::ios_base::in)
    : std::istream(nullptr)
    , Buf(cbt::In, cbt::InBytes)
  {
    rdbuf(&Buf);
  }
  bool is_open() const { return cbt::In != nullptr; }
  void close() {}
};

/* the decompressed file: writes into cbt::Out */
struct cb_ofstream
{
  size_t Pos = 0;
  cb_ofstream(const char*, std::ios_base::openmode = std::ios_base::out) {}
  cb_ofstream& write(const char* S, std::streamsize N)
  {
    if (Pos + size_t(N) <= cbt::OutBytes)
      memcpy(cbt::Out + Pos, S, size_t(N));
    Pos += size_t(N);
    return *this;
  }
  void close() {}
};

/* the compressed file */
static FILE*
cb_fopen(const char*, const char* Mode)
{
  if (Mode[0] == 'w')
  {
    free(cbt::Comp);
    cbt::Comp = nullptr;
    cbt::CompBytes = 0;
    return open_memstream(&cbt::Comp, &cbt::CompBytes);
  }
  return fmemopen(cbt::Comp, cbt::CompBytes, "rb");
}

#define ifstream cb_ifstream
#define ofstream cb_ofstream
#define fopen cb_fopen
#include "tthresh.hpp"
#include "compress.hpp"
#include "decompress.hpp"
#include "Slice.hpp"
#undef ifstream
#undef ofstream
#undef fopen


static cb::result
Point(const cb::input& In, double Psnr, int Reps)
{
  cb::result R;
  std::vector<unsigned char> Out(In.Bytes(), 0);
  cbt::In = In.Raw.data();
  cbt::InBytes = In.Bytes();
  cbt::Out = Out.data();
  cbt::OutBytes = Out.size();
  const std::string Type = In.F64 ? "double" : "float";
  /* tthresh prints its sizes to stdout: silence it inside the timed runs */
  std::streambuf* Cout = std::cout.rdbuf();
  std::ostringstream Sink;
  cb::Time(
    Reps, &R,
    [&] {
      dimensions D;
      D.s = { uint32_t(In.Dims[0]), uint32_t(In.Dims[1]), uint32_t(In.Dims[2]) };
      zs.total_written_bytes = 0;
      std::cout.rdbuf(Sink.rdbuf());
      double* Data = compress(D, "in", "comp", Type, psnr, Psnr, 0, false, false);
      std::cout.rdbuf(Cout);
      delete[] Data;
      return cbt::CompBytes;
    },
    [&](bool) { Sink.str(""); },
    [&] {
      /* reads the last compressed stream (cbt::Comp, kept after its fclose) through fmemopen */
      dimensions D;
      D.s = { uint32_t(In.Dims[0]), uint32_t(In.Dims[1]), uint32_t(In.Dims[2]) };
      std::vector<Slice> Cutout;
      std::cout.rdbuf(Sink.rdbuf());
      decompress(D, "comp", "out", nullptr, Cutout, false, false, false);
      std::cout.rdbuf(Cout);
      return true;
    },
    [&](bool) { Sink.str(""); });
  std::cout.rdbuf(Cout);
  if (R.Err.empty())
    cb::Measure(In, Out.data(), &R);
  return R;
}


int
main(int Argc, char** Argv)
{
  const cb::args A = cb::Parse(Argc, Argv, "tthresh");
  omp_set_num_threads(A.Threads);
  return cb::Main(A, [&](double P) { return Point(A.In, P, A.Reps); });
}
