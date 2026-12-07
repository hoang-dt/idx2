/* SZx timed in memory (cb_common.h): the szx tool's calls. compress = SZx_fast_compress_args(fastMode, type, data,
ABS error bound, r = (0, 0, nz, ny, nx)) (the library allocates the stream); decompress = SZx_fast_decompress (the
library allocates the output: SZx's API has no caller-array variant). --mode-arg: fastMode (2 = blocked serial,
3 = blocked OpenMP, as the earlier runs: 2 at 1 thread, 3 at 16 threads). */

#include "szx.h"

#include "cb_common.h"

#include <omp.h>


static cb::result
Point(const cb::input& In, double Eb, int Reps, int FastMode)
{
  cb::result R;
  const int Type = In.F64 ? SZx_DOUBLE : SZx_FLOAT;
  const size_t R3 = size_t(In.Dims[2]), R2 = size_t(In.Dims[1]), R1 = size_t(In.Dims[0]);
  unsigned char* Stream = nullptr;
  size_t Size = 0;
  void* Dec = nullptr;
  cb::Time(
    Reps, &R,
    [&] {
      Stream = SZx_fast_compress_args(FastMode, Type, (void*)In.Raw.data(), &Size, ABS, float(Eb), 0.f, 0.f, 0.f, 0,
                                      0, R3, R2, R1);
      return Stream ? Size : size_t(0);
    },
    [&](bool Last) {
      if (!Last)
      {
        free(Stream);
        Stream = nullptr;
      }
    },
    [&] {
      Dec = SZx_fast_decompress(FastMode, Type, Stream, Size, 0, 0, R3, R2, R1);
      return Dec != nullptr;
    },
    [&](bool Last) {
      if (!Last)
      {
        free(Dec);
        Dec = nullptr;
      }
    });
  if (R.Err.empty())
    cb::Measure(In, Dec, &R);
  free(Stream);
  free(Dec);
  return R;
}


int
main(int Argc, char** Argv)
{
  /* --fast-mode is taken off the arguments before the common parser */
  int FastMode = 2;
  std::vector<char*> Args;
  for (int I = 0; I < Argc; ++I)
  {
    if (!strcmp(Argv[I], "--fast-mode") && I + 1 < Argc)
      FastMode = atoi(Argv[++I]);
    else
      Args.push_back(Argv[I]);
  }
  const cb::args A = cb::Parse(int(Args.size()), Args.data(), "szx");
  omp_set_num_threads(A.Threads);
  return cb::Main(A, [&](double Eb) { return Point(A.In, Eb, A.Reps, FastMode); });
}
