#pragma once

/* Timing harness shared by the cb_* programs: one compressor per program, timed with the data in memory under the
same rules as idx2Bench (Source/Applications/idx2Bench.cpp), so that idx2 and the other codecs are measured alike:

- the raw field is read into memory before anything is timed; nothing touches the file system inside a timer;
- a timed compress takes the in-memory input and leaves its stream in memory (each library's own API call);
- a timed decompress takes that stream and leaves the samples, in the input's type, in memory: into a caller array
  (pre-touched, reused) where the library's API takes one, else into the library's own allocation;
- per point: a warm-up compress, <reps> timed compresses, a warm-up decompress, <reps> timed decompresses; the best
  and the median of the timed runs are reported (the warm-up is listed first in enc_all / dec_all);
- a timed run whose stream size differs from the warm-up's is an error (the input must not be modified).

Usage: cb_<codec> <raw file> <nx> <ny> <nz> <f32|f64> --field <name> --param <name> --values v1,v2,...
                  [--rel 1 (values x the value range)] [--threads T] [--reps R] [--tag t] [--mode m]
Output: one line "@@ {json}" per value, with idx2Bench's keys (plus param, value, maxerr). */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>


namespace cb
{


inline double
NowMs()
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}


struct input
{
  std::string Path, Name;
  int Dims[3] = {}; // x (fastest), y, z
  bool F64 = false;
  size_t N = 0; // values
  std::vector<unsigned char> Raw;
  double Lo = 0, Hi = 0;
  size_t Bytes() const { return Raw.size(); }
  template <class T> const T* As() const { return (const T*)Raw.data(); }
};


struct args
{
  input In;
  std::string Param = "tol", Tag, Mode;
  std::vector<double> Values;
  bool Rel = false;
  int Threads = 1, Reps = 3;
};


inline void
Usage(const char* Prog)
{
  fprintf(stderr,
          "usage: %s <raw file> <nx> <ny> <nz> <f32|f64> --field <name> --param <name> --values v1,v2,... "
          "[--rel 1] [--threads T] [--reps R] [--tag t] [--mode m]\n",
          Prog);
  exit(1);
}


inline args
Parse(int Argc, char** Argv, const char* Codec)
{
  if (Argc < 6)
    Usage(Argv[0]);
  args A;
  A.Tag = A.Mode = Codec;
  A.In.Path = Argv[1];
  A.In.Dims[0] = atoi(Argv[2]);
  A.In.Dims[1] = atoi(Argv[3]);
  A.In.Dims[2] = atoi(Argv[4]);
  A.In.F64 = !strcmp(Argv[5], "f64");
  if (!A.In.F64 && strcmp(Argv[5], "f32"))
    Usage(Argv[0]);
  for (int I = 6; I + 1 < Argc; I += 2)
  {
    const std::string K = Argv[I], V = Argv[I + 1];
    if (K == "--field")
      A.In.Name = V;
    else if (K == "--param")
      A.Param = V;
    else if (K == "--rel")
      A.Rel = atoi(V.c_str()) != 0;
    else if (K == "--threads")
      A.Threads = atoi(V.c_str());
    else if (K == "--reps")
      A.Reps = atoi(V.c_str());
    else if (K == "--tag")
      A.Tag = V;
    else if (K == "--mode")
      A.Mode = V;
    else if (K == "--values")
    {
      for (const char* C = V.c_str(); *C;)
      {
        char* E = nullptr;
        A.Values.push_back(strtod(C, &E));
        C = *E == ',' ? E + 1 : E;
      }
    }
    else
      Usage(Argv[0]);
  }
  if (A.Values.empty() || A.Reps < 1 || A.Threads < 1)
    Usage(Argv[0]);

  /* read the input (not timed) */
  input& In = A.In;
  In.N = size_t(In.Dims[0]) * In.Dims[1] * In.Dims[2];
  In.Raw.resize(In.N * (In.F64 ? 8 : 4));
  FILE* Fp = fopen(In.Path.c_str(), "rb");
  if (!Fp || fread(In.Raw.data(), 1, In.Raw.size(), Fp) != In.Raw.size())
  {
    fprintf(stderr, "cannot read %zu bytes from %s\n", In.Raw.size(), In.Path.c_str());
    exit(1);
  }
  fclose(Fp);
  In.Lo = 1e300;
  In.Hi = -1e300;
  for (size_t I = 0; I < In.N; ++I)
  {
    const double X = In.F64 ? In.As<double>()[I] : In.As<float>()[I];
    In.Lo = std::min(In.Lo, X);
    In.Hi = std::max(In.Hi, X);
  }
  if (In.Name.empty())
    In.Name = In.Path;
  return A;
}


/* the timings and the result of one point */
struct result
{
  std::vector<double> Enc, Dec; // (ms; [0] = the warm-up)
  size_t Bytes = 0;
  double Psnr = 0, MaxErr = 0;
  std::string Err;
};


/* PSNR as idx2Bench: 20 log10(value range) - 10 log10(MSE) */
inline void
Measure(const input& In, const void* Out, result* R)
{
  double Se = 0, Me = 0;
  for (size_t I = 0; I < In.N; ++I)
  {
    const double A = In.F64 ? In.As<double>()[I] : In.As<float>()[I];
    const double B = In.F64 ? ((const double*)Out)[I] : ((const float*)Out)[I];
    Se += (A - B) * (A - B);
    Me = std::max(Me, std::fabs(A - B));
  }
  const double Mse = Se / double(In.N);
  R->Psnr = Mse > 0 ? 20 * log10(In.Hi - In.Lo) - 10 * log10(Mse) : 999;
  R->MaxErr = Me;
}


/* Compress() -> stream bytes (0 = failure) and Decompress() -> success are timed; Done() (not timed) is called
after each run, e.g. to free what the library allocated. */
template <class enc, class enc_done, class dec, class dec_done>
void
Time(int Reps, result* R, enc Compress, enc_done EncDone, dec Decompress, dec_done DecDone)
{
  for (int I = 0; I <= Reps; ++I)
  {
    const double T0 = NowMs();
    const size_t B = Compress();
    const double T1 = NowMs();
    if (!B)
    {
      R->Err = "compress failed";
      return;
    }
    if (I > 0 && B != R->Bytes)
    {
      R->Err = "stream size changed between runs";
      return;
    }
    R->Bytes = B;
    R->Enc.push_back(T1 - T0);
    EncDone(I == Reps);
  }
  for (int I = 0; I <= Reps; ++I)
  {
    const double T0 = NowMs();
    const bool Ok = Decompress();
    const double T1 = NowMs();
    if (!Ok)
    {
      R->Err = "decompress failed";
      return;
    }
    R->Dec.push_back(T1 - T0);
    DecDone(I == Reps);
  }
}


inline void
Print(const args& A, double Value, double Param, const result& R)
{
  auto Stats = [](const std::vector<double>& V, double* Best, double* Med) {
    std::vector<double> T(V.begin() + (V.size() > 1 ? 1 : 0), V.end());
    std::sort(T.begin(), T.end());
    *Best = T.empty() ? 0 : T[0];
    *Med = T.empty() ? 0 : (T.size() % 2 ? T[T.size() / 2] : 0.5 * (T[T.size() / 2 - 1] + T[T.size() / 2]));
  };
  auto List = [](const std::vector<double>& V) {
    std::string S = "[";
    for (size_t I = 0; I < V.size(); ++I)
    {
      char B[32];
      snprintf(B, sizeof(B), "%s%.3f", I ? "," : "", V[I]);
      S += B;
    }
    return S + "]";
  };
  double Eb = 0, Em = 0, Db = 0, Dm = 0;
  Stats(R.Enc, &Eb, &Em);
  Stats(R.Dec, &Db, &Dm);
  const input& In = A.In;
  printf("@@ {\"tag\":\"%s\",\"mode\":\"%s\",\"field\":\"%s\",\"dims\":[%d,%d,%d],\"f64\":%d,\"threads\":%d,"
         "\"param\":\"%s\",\"value\":%.9g,\"arg\":%.17g,\"range\":%.17g,\"raw_bytes\":%zu,\"bytes\":%zu,"
         "\"psnr\":%.4f,\"maxerr\":%.6g,\"enc_ms\":%.3f,\"enc_med_ms\":%.3f,\"dec_ms\":%.3f,\"dec_med_ms\":%.3f,"
         "\"enc_all\":%s,\"dec_all\":%s,\"error\":\"%s\"}\n",
         A.Tag.c_str(), A.Mode.c_str(), In.Name.c_str(), In.Dims[0], In.Dims[1], In.Dims[2], In.F64 ? 1 : 0,
         A.Threads, A.Param.c_str(), Value, Param, In.Hi - In.Lo, In.Bytes(), R.Bytes, R.Psnr, R.MaxErr, Eb, Em,
         Db, Dm, List(R.Enc).c_str(), List(R.Dec).c_str(), R.Err.c_str());
  fflush(stdout);
}


/* runs Point(arg) for every value: arg = value (x the value range with --rel 1) */
template <class point>
int
Main(const args& A, point Point)
{
  for (double V : A.Values)
  {
    const double Arg = A.Rel ? V * (A.In.Hi - A.In.Lo) : V;
    result R = Point(Arg);
    Print(A, V, Arg, R);
  }
  return 0;
}


} // namespace cb
