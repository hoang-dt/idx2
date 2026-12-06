#pragma once

/* In-memory files (see FOpen in InputOutput.h): a benchmark sets a store with SetMemFiles, then the encoders
write their files into it and the decoders read them from it. */

#include <map>
#include <mutex>
#include <string>
#include <vector>


namespace idx2
{


struct mem_files
{
  std::mutex Mutex;
  std::map<std::string, std::vector<unsigned char>> Files; // (node-based: a file stays put while others are added)

  static std::string Normalize(const char* Name);
  size_t Bytes(); // the total size of the files
  void Clear();
};


} // namespace idx2
