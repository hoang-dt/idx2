#include "InputOutput.h"
#include "Assert.h"
#include "MemFiles.h"
#include "Memory.h"
#include "ScopeGuard.h"

#include <algorithm>
#include <atomic>
#include <errno.h>
#include <string.h>
#if defined(__linux__)
#include <sys/types.h>
#endif


namespace idx2
{


/* ---------------- in-memory files ---------------- */

static std::atomic<mem_files*> MemFiles_{ nullptr };


std::string
mem_files::Normalize(const char* Name)
{
  std::string Out;
  const bool Abs = Name[0] == '/';
  std::vector<std::string> Parts;
  for (const char* C = Name; *C;)
  {
    const char* E = C;
    while (*E && *E != '/' && *E != '\\')
      ++E;
    const std::string Part(C, E);
    if (Part == ".." && !Parts.empty() && Parts.back() != "..")
      Parts.pop_back();
    else if (!Part.empty() && Part != ".")
      Parts.push_back(Part);
    C = *E ? E + 1 : E;
  }
  if (Abs)
    Out = "/";
  for (size_t I = 0; I < Parts.size(); ++I)
    Out += (I ? "/" : "") + Parts[I];
  return Out;
}


size_t
mem_files::Bytes()
{
  std::lock_guard<std::mutex> Lock(Mutex);
  size_t N = 0;
  for (const auto& F : Files)
    N += F.second.size();
  return N;
}


void
mem_files::Clear()
{
  std::lock_guard<std::mutex> Lock(Mutex);
  Files.clear();
}


mem_files*
GetMemFiles()
{
  return MemFiles_.load();
}


#if defined(__linux__)
namespace
{
struct mem_cookie
{
  std::vector<unsigned char>* V;
  size_t Pos;
  bool Append;
};

ssize_t
MemRead(void* C, char* Buf, size_t N)
{
  mem_cookie* K = (mem_cookie*)C;
  const size_t Size = K->V->size();
  const size_t M = K->Pos < Size ? std::min(N, Size - K->Pos) : 0;
  if (M)
    memcpy(Buf, K->V->data() + K->Pos, M);
  K->Pos += M;
  return ssize_t(M);
}

ssize_t
MemWrite(void* C, const char* Buf, size_t N)
{
  mem_cookie* K = (mem_cookie*)C;
  if (K->Append)
    K->Pos = K->V->size();
  if (K->Pos + N > K->V->size())
    K->V->resize(K->Pos + N);
  memcpy(K->V->data() + K->Pos, Buf, N);
  K->Pos += N;
  return ssize_t(N);
}

int
MemSeek(void* C, off64_t* Off, int Whence)
{
  mem_cookie* K = (mem_cookie*)C;
  const i64 Base = Whence == SEEK_SET ? 0 : Whence == SEEK_CUR ? i64(K->Pos) : i64(K->V->size());
  const i64 P = Base + i64(*Off);
  if (P < 0)
    return -1;
  K->Pos = size_t(P);
  *Off = off64_t(P);
  return 0;
}

int
MemClose(void* C)
{
  delete (mem_cookie*)C;
  return 0;
}
} // namespace
#endif


bool
SetMemFiles(mem_files* Files)
{
#if defined(__linux__)
  MemFiles_.store(Files);
  return true;
#else
  return Files == nullptr;
#endif
}


FILE*
FOpen(cstr FileName, cstr Mode)
{
#if defined(__linux__)
  mem_files* M = MemFiles_.load();
  if (!M)
    return fopen(FileName, Mode);
  const std::string Key = mem_files::Normalize(FileName);
  std::vector<unsigned char>* V = nullptr;
  {
    std::lock_guard<std::mutex> Lock(M->Mutex);
    if (Mode[0] == 'r')
    {
      auto It = M->Files.find(Key);
      if (It == M->Files.end())
      {
        errno = ENOENT;
        return nullptr;
      }
      V = &It->second;
    }
    else
    {
      V = &M->Files[Key];
      if (Mode[0] == 'w')
        V->clear();
    }
  }
  mem_cookie* K = new mem_cookie{ V, 0, Mode[0] == 'a' };
  cookie_io_functions_t Io = { MemRead, MemWrite, MemSeek, MemClose };
  FILE* Fp = fopencookie(K, Mode, Io);
  if (!Fp)
  {
    delete K;
    return nullptr;
  }
  /* buffered: glibc reads cookie streams through the stdio buffer (an unbuffered stream reads a byte per call) */
  setvbuf(Fp, nullptr, _IOFBF, 1 << 15);
  return Fp;
#else
  return fopen(FileName, Mode);
#endif
}



error<>
ReadFile(cstr FileName, buffer* Buf)
{
  idx2_Assert((Buf->Data && Buf->Bytes) || (!Buf->Data && !Buf->Bytes));

  FILE* Fp = FOpen(FileName, "rb");
  idx2_CleanUp(if (Fp) fclose(Fp));
  if (!Fp)
    return idx2_Error(err_code::FileOpenFailed, "%s", FileName);

  /* Determine the file size */
  if (idx2_FSeek(Fp, 0, SEEK_END))
    return idx2_Error(err_code::FileSeekFailed, "%s", FileName);
  i64 Size = 0;
  if ((Size = idx2_FTell(Fp)) == -1)
    return idx2_Error(err_code::FileTellFailed, "%s", FileName);
  if (idx2_FSeek(Fp, 0, SEEK_SET))
    return idx2_Error(err_code::FileSeekFailed, "%s", FileName);
  if (Buf->Bytes < Size)
    AllocBuf(Buf, Size);

  /* Read file contents */
  idx2_CleanUp(1, DeallocBuf(Buf));
  if (fread(Buf->Data, size_t(Size), 1, Fp) != 1)
    return idx2_Error(err_code::FileReadFailed, "%s", FileName);

  idx2_DismissCleanUp(1);
  return idx2_Error(err_code::NoError);
}


error<>
WriteBuffer(cstr FileName, const buffer& Buf)
{
  idx2_Assert(Buf.Data && Buf.Bytes);

  FILE* Fp = FOpen(FileName, "wb");
  idx2_CleanUp(if (Fp) fclose(Fp));
  if (!Fp)
    return idx2_Error(err_code::FileCreateFailed, "%s", FileName);

  /* Read file contents */
  if (fwrite(Buf.Data, size_t(Buf.Bytes), 1, Fp) != 1)
    return idx2_Error(err_code::FileWriteFailed, "%s", FileName);
  return idx2_Error(err_code::NoError);
}


} // namespace idx2
