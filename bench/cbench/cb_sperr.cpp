/* SPERR timed in memory (cb_common.h): the sperr3d tool's calls (SPERR3D_OMP_C / _D, chunks 256^3, --omp threads).
compress = encoder setup + compress + get_encoded_bitstream; decompress = decoder setup + use_bitstream +
decompress + release_decoded_data (SPERR decodes to double; for float32 inputs the conversion to float into the
caller's array is timed too: sperr3d --decomp_f does the same conversion before writing). --param psnr | pwe. */

#include "SPERR3D_OMP_C.h"
#include "SPERR3D_OMP_D.h"

#include "cb_common.h"

#include <memory>


static cb::result
Point(const cb::input& In, const std::string& Param, double Q, int Threads, int Reps)
{
  cb::result R;
  const sperr::dims_type Dims = { size_t(In.Dims[0]), size_t(In.Dims[1]), size_t(In.Dims[2]) };
  const sperr::dims_type Chunks = { 256, 256, 256 };
  sperr::vec8_type Stream;
  sperr::vecd_type Dec;
  std::vector<unsigned char> Out(In.F64 ? 0 : In.Bytes(), 0);
  cb::Time(
    Reps, &R,
    [&] {
      auto E = std::make_unique<sperr::SPERR3D_OMP_C>();
      E->set_dims_and_chunks(Dims, Chunks);
      E->set_num_threads(Threads);
      if (Param == "pwe")
        E->set_tolerance(Q);
      else
        E->set_psnr(Q);
      const auto Rtn = In.F64 ? E->compress(In.As<double>(), In.N) : E->compress(In.As<float>(), In.N);
      if (Rtn != sperr::RTNType::Good)
        return size_t(0);
      Stream = E->get_encoded_bitstream();
      return Stream.size();
    },
    [](bool) {},
    [&] {
      auto D = std::make_unique<sperr::SPERR3D_OMP_D>();
      D->set_num_threads(Threads);
      D->use_bitstream(Stream.data(), Stream.size());
      if (D->decompress(Stream.data(), false) != sperr::RTNType::Good)
        return false;
      Dec = D->release_decoded_data();
      if (Dec.size() != In.N)
        return false;
      if (!In.F64)
        std::copy(Dec.begin(), Dec.end(), (float*)Out.data());
      return true;
    },
    [](bool) {});
  if (R.Err.empty())
    cb::Measure(In, In.F64 ? (const void*)Dec.data() : (const void*)Out.data(), &R);
  return R;
}


int
main(int Argc, char** Argv)
{
  const cb::args A = cb::Parse(Argc, Argv, "sperr");
  return cb::Main(A, [&](double Q) { return Point(A.In, A.Param, Q, A.Threads, A.Reps); });
}
