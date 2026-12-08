/* SZ3 timed in memory (cb_common.h): the sz3 tool's settings (Config(nz, ny, nx), ABS error bound, defaults
otherwise). compress = SZ_compress into a buffer of SZ_compress_size_bound bytes (allocated once); decompress =
SZ_decompress into the caller's array. Built like the sz3 tool (-O3 -DNDEBUG -fopenmp, SZ3_DEBUG_TIMINGS=0). */

#include "SZ3/api/sz.hpp"

#include "cb_common.h"

#include <exception>


template <class T>
static cb::result
Point(const cb::input& In, double Eb, int Reps)
{
  cb::result R;
  SZ3::Config Conf(size_t(In.Dims[2]), size_t(In.Dims[1]), size_t(In.Dims[0]));
  Conf.errorBoundMode = SZ3::EB_ABS;
  Conf.absErrorBound = Eb;
  const size_t Cap = SZ3::SZ_compress_size_bound<T>(Conf);
  std::vector<char> Stream(Cap);
  std::vector<unsigned char> Out(In.Bytes(), 0);
  size_t Size = 0;
  try
  {
    cb::Time(
      Reps, &R,
      [&] {
        Size = SZ_compress<T>(Conf, In.As<T>(), Stream.data(), Cap);
        return Size;
      },
      [](bool) {},
      [&] {
        SZ3::Config D;
        T* Dec = (T*)Out.data();
        SZ_decompress<T>(D, Stream.data(), Size, Dec);
        return Dec == (T*)Out.data();
      },
      [](bool) {});
  }
  catch (const std::exception& E)
  {
    R.Err = E.what();
    return R;
  }
  if (R.Err.empty())
    cb::Measure(In, Out.data(), &R);
  return R;
}


int
main(int Argc, char** Argv)
{
  const cb::args A = cb::Parse(Argc, Argv, "sz3");
  return cb::Main(A, [&](double Eb) {
    return A.In.F64 ? Point<double>(A.In, Eb, A.Reps) : Point<float>(A.In, Eb, A.Reps);
  });
}
