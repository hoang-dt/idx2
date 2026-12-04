// Timing and rate-distortion harness for cuSZ (pSZ 0.19) through its C API.
// Data stay on the GPU: the timed compression is process + archive on a reused context (the error bound is
// passed in absolute mode, so the value-range reduction is not timed); the timed decompression is process.
// Output: one JSON line per (pipeline, error bound).
// Usage: cusz_bench <file> <nx> <ny> <nz> <f32|f64> <reps> <pipelines,comma> <rel eb> [<rel eb> ...]
//   pipelines: lrz, spl, hicr, hitp
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "cusz.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static bool ppl_of(const std::string& n, psz_ppl* p)
{
  if (n == "lrz") *p = {Lorenzo, HistGeneric, HFR_PBKC, CodecNull};
  else if (n == "spl") *p = {SplineY25, HistGeneric, HFR_PBKC, CodecNull};
  else if (n == "hicr") *p = {SplineY25, HistGeneric, HF_r2, LC_RTR};
  else if (n == "hitp") *p = {SplineY25, HistNull, LC_TCMS, LC_BITR};
  else return false;
  return true;
}

template <typename T>
static int run(const char* file, size_t nx, size_t ny, size_t nz, int reps, std::vector<std::string> ppls, std::vector<double> ebs)
{
  const size_t n = nx * ny * nz;
  std::vector<T> h(n), hd(n);
  FILE* f = fopen(file, "rb");
  if (!f || fread(h.data(), sizeof(T), n, f) != n) { fprintf(stderr, "cannot read %s\n", file); return 1; }
  fclose(f);
  double lo = h[0], hi = h[0];
  for (size_t i = 0; i < n; ++i) { lo = std::min(lo, double(h[i])); hi = std::max(hi, double(h[i])); }
  const double range = hi - lo;
  T *d_in, *d_out;
  CK(cudaMalloc(&d_in, n * sizeof(T)));
  CK(cudaMalloc(&d_out, n * sizeof(T)));
  CK(cudaMemcpy(d_in, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
  cudaStream_t s;
  CK(cudaStreamCreate(&s));
  const psz_dtype dt = sizeof(T) == 4 ? F4 : F8;
  for (const auto& pn : ppls)
    for (double rel : ebs)
    {
      psz_ppl ppl;
      if (!ppl_of(pn, &ppl)) { fprintf(stderr, "unknown pipeline %s\n", pn.c_str()); return 1; }
      const double eb = rel * range;
      psz_ctx* m = ppl.codec2 == CodecNull ? psz_compress_init(dt, {nx, ny, nz}, s) : psz_compress_init_3stage(dt, {nx, ny, nz}, s);
      if (!m) { printf("{\"codec\":\"cuSZ-%s\",\"rel_eb\":%g,\"error\":\"init\"}\n", pn.c_str(), rel); continue; }
      psz_header header;
      uint8_t* d_comp = nullptr;
      size_t comp_len = 0;
      std::vector<double> tc;
      int stat = 0;
      for (int r = 0; r < reps + 1 && stat == 0; ++r)
      { // first run is a warm-up
        if (r > 0) psz_compress_reset(m);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        if constexpr (sizeof(T) == 4) stat = psz_compress_process_float(m, ppl, eb, (float*)d_in);
        else stat = psz_compress_process_double(m, ppl, eb, (double*)d_in);
        if (stat == 0) stat = psz_compress_archive(m, &header, &d_comp, &comp_len);
        CK(cudaStreamSynchronize(s));
        CK(cudaDeviceSynchronize());
        double t1 = now();
        if (r > 0) tc.push_back(t1 - t0);
      }
      if (stat != 0) { printf("{\"codec\":\"cuSZ-%s\",\"rel_eb\":%g,\"error\":\"compress %d\"}\n", pn.c_str(), rel, stat); psz_free(m); continue; }
      // archive copy (the context owns d_comp); the header is kept on the host
      uint8_t* d_arch;
      CK(cudaMalloc(&d_arch, comp_len));
      CK(cudaMemcpy(d_arch, d_comp, comp_len, cudaMemcpyDeviceToDevice));
      psz_free(m);
      std::vector<double> td;
      for (int r = 0; r < reps + 1; ++r)
      {
        psz_ctx* dm = psz_decompress_init(&header, s);
        CK(cudaDeviceSynchronize());
        double t0 = now();
        if constexpr (sizeof(T) == 4) stat = psz_decompress_process_float(dm, d_arch, pszheader_compressed_bytes(&header), (float*)d_out);
        else stat = psz_decompress_process_double(dm, d_arch, pszheader_compressed_bytes(&header), (double*)d_out);
        CK(cudaStreamSynchronize(s));
        CK(cudaDeviceSynchronize());
        double t1 = now();
        if (r > 0) td.push_back(t1 - t0);
        psz_free(dm);
      }
      CK(cudaMemcpy(hd.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost));
      CK(cudaFree(d_arch));
      double se = 0, me = 0;
      for (size_t i = 0; i < n; ++i) { double e = double(hd[i]) - double(h[i]); se += e * e; me = std::max(me, std::fabs(e)); }
      double rmse = std::sqrt(se / n), psnr = 20 * std::log10(range / rmse);
      double bytes = double(pszheader_filesize(&header));
      std::sort(tc.begin(), tc.end());
      std::sort(td.begin(), td.end());
      double mb = n * sizeof(T) / 1e6;
      printf("{\"codec\":\"cuSZ-%s\",\"rel_eb\":%g,\"bytes\":%.0f,\"bpv\":%.6f,\"psnr\":%.4f,\"maxerr\":%.6g,\"range\":%.9g,"
             "\"enc_s\":%.6f,\"dec_s\":%.6f,\"enc_gbs\":%.3f,\"dec_gbs\":%.3f}\n",
             pn.c_str(), rel, bytes, 8 * bytes / n, psnr, me, range, tc[0], td[0], mb / tc[0] / 1e3, mb / td[0] / 1e3);
      fflush(stdout);
    }
  return 0;
}

int main(int argc, char** argv)
{
  if (argc < 9) { fprintf(stderr, "usage: cusz_bench file nx ny nz f32|f64 reps ppl,ppl eb [eb...]\n"); return 1; }
  std::vector<std::string> ppls;
  std::string p = argv[7];
  for (size_t a = 0, b; a <= p.size(); a = b + 1) { b = p.find(',', a); if (b == std::string::npos) b = p.size(); ppls.push_back(p.substr(a, b - a)); }
  std::vector<double> ebs;
  for (int i = 8; i < argc; ++i) ebs.push_back(atof(argv[i]));
  size_t nx = atol(argv[2]), ny = atol(argv[3]), nz = atol(argv[4]);
  int reps = atoi(argv[6]);
  if (std::string(argv[5]) == "f64") return run<double>(argv[1], nx, ny, nz, reps, ppls, ebs);
  return run<float>(argv[1], nx, ny, nz, reps, ppls, ebs);
}
