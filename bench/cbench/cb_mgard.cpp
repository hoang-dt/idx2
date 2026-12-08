/* MGARD-X timed in memory (cb_common.h): the mgard-x tool's settings for "-z ... -dim 3 nz ny nx -em abs -s 0
-l huffman-zstd -d serial -v 0" (launch_compress's Config). compress = mgard_x::compress into a pre-allocated buffer
of 2x the input (allocated once, as the tool); decompress = mgard_x::decompress into the caller's array with the same
Config (as the tool's own decompress after compressing). The earlier whole-command runs timed "mgard-x -z", which
also decompresses and computes error statistics after compressing. */

#include "compress_x.hpp"

#include "cb_common.h"

#include <limits>


static mgard_x::Config
ToolConfig()
{
  mgard_x::Config C;
  C.log_level = mgard_x::log::ERR;
  C.fuse_decompose_quantize = true; // (kernel fusion on: no -nkf)
  C.fuse_dequantize_recompose = true;
  C.decomposition = mgard_x::decomposition_type::MultiDim;
  C.num_local_refactoring_level = mgard_x::Config().num_local_refactoring_level;
  C.num_global_refactoring_level = mgard_x::Config().num_global_refactoring_level;
  C.projection_mode = mgard_x::compression_projection_mode_type::Auto;
  C.enable_roi = false;
  C.domain_decomposition_mode = mgard_x::domain_decomposition_mode_type::Auto;
  C.cpu_mode = mgard_x::cpu_parallelization_mode::INTRA_BLOCK;
  C.estimate_outlier_ratio = 1.0;
  C.dev_type = mgard_x::device_type::SERIAL;
  C.auto_pin_host_buffers = true;
  C.max_memory_footprint = std::numeric_limits<mgard_x::SIZE>::max();
  C.huff_dict_size = 8192;
  C.adjust_shape = false;
  C.auto_cache_release = false;
  C.lossless = mgard_x::lossless_type::Huffman_Zstd;
  return C;
}


static cb::result
Point(const cb::input& In, double Tol, int Reps)
{
  cb::result R;
  const mgard_x::Config C = ToolConfig();
  const std::vector<mgard_x::SIZE> Shape = { mgard_x::SIZE(In.Dims[2]), mgard_x::SIZE(In.Dims[1]),
                                             mgard_x::SIZE(In.Dims[0]) };
  const mgard_x::data_type Type = In.F64 ? mgard_x::data_type::Double : mgard_x::data_type::Float;
  const size_t Cap = In.Bytes() * 2;
  std::vector<unsigned char> Stream(Cap), Out(In.Bytes(), 0);
  size_t Size = 0;
  cb::Time(
    Reps, &R,
    [&] {
      void* P = Stream.data();
      Size = Cap;
      const auto S = mgard_x::compress(3, Type, Shape, Tol, 0.0, mgard_x::error_bound_type::ABS, In.Raw.data(), P,
                                       Size, C, true);
      return S == mgard_x::compress_status_type::Success ? Size : size_t(0);
    },
    [](bool) {},
    [&] {
      void* P = Out.data();
      return mgard_x::decompress(Stream.data(), Size, P, C, true) == mgard_x::compress_status_type::Success;
    },
    [](bool) {});
  if (R.Err.empty())
    cb::Measure(In, Out.data(), &R);
  return R;
}


int
main(int Argc, char** Argv)
{
  const cb::args A = cb::Parse(Argc, Argv, "mgard");
  const int Rc = cb::Main(A, [&](double Tol) { return Point(A.In, Tol, A.Reps); });
  mgard_x::release_cache(ToolConfig());
  return Rc;
}
