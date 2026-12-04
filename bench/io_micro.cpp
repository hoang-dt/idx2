// Microbenchmark: ways to read/write a large raw file on Linux (mmap faults, MAP_POPULATE, fread/fwrite).
// Build: g++ -O2 -o io_micro io_micro.cpp ; Run: ./io_micro <input file> <output dir>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static double Now()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
  const char* In = argv[1];
  std::string Out = std::string(argv[2]) + "/io_micro_out.raw";
  struct stat St;
  stat(In, &St);
  size_t N = St.st_size;
  volatile double Sink = 0;
  for (int Pop = 0; Pop < 2; ++Pop)
  { // read via mmap
    double T = Now();
    int Fd = open(In, O_RDONLY);
    const double* P = (const double*)mmap(0, N, PROT_READ, MAP_SHARED | (Pop ? MAP_POPULATE : 0), Fd, 0);
    double S = 0;
    for (size_t I = 0; I < N / 8; I += 1)
      S += P[I];
    Sink = S;
    munmap((void*)P, N);
    close(Fd);
    printf("read mmap%s: %.3f s\n", Pop ? "+populate" : "", Now() - T);
  }
  {
    double T = Now();
    FILE* F = fopen(In, "rb");
    double* B = (double*)malloc(N);
    fread(B, 1, N, F);
    fclose(F);
    double S = 0;
    for (size_t I = 0; I < N / 8; ++I)
      S += B[I];
    Sink = S;
    free(B);
    printf("read fread: %.3f s\n", Now() - T);
  }
  for (int Mode = 0; Mode < 4; ++Mode)
  { // write: 0 fallocate+mmap, 1 ftruncate+mmap, 2 ftruncate+mmap populate, 3 malloc+fwrite
    unlink(Out.c_str());
    double T = Now();
    if (Mode < 3)
    {
      int Fd = open(Out.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
      if (Mode == 0)
        posix_fallocate(Fd, 0, N);
      else
        ftruncate(Fd, N);
      double* P = (double*)mmap(0, N, PROT_READ | PROT_WRITE, MAP_SHARED | (Mode == 2 ? MAP_POPULATE : 0), Fd, 0);
      for (size_t I = 0; I < N / 8; ++I)
        P[I] = double(I);
      msync(P, N, MS_ASYNC);
      munmap(P, N);
      close(Fd);
    }
    else
    {
      double* B = (double*)malloc(N);
      for (size_t I = 0; I < N / 8; ++I)
        B[I] = double(I);
      FILE* F = fopen(Out.c_str(), "wb");
      fwrite(B, 1, N, F);
      fclose(F);
      free(B);
    }
    const char* Names[] = { "fallocate+mmap", "ftruncate+mmap", "ftruncate+mmap+populate", "malloc+fwrite" };
    printf("write %s: %.3f s\n", Names[Mode], Now() - T);
  }
  unlink(Out.c_str());
  return Sink == 12345.678;
}
