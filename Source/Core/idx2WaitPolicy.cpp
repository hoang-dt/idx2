/* OMP_WAIT_POLICY=passive for every program that links idx2, unless the user set a policy.

The encoder and decoder run many short OpenMP regions (per level, subband or brick group) with serial work between
them. Under libgomp's default policy the idle OpenMP threads spin after each region, and any other thread that wants
one of the cores (another process, or idx2's own pool threads) preempts a thread that the next barrier waits for: on
a shared 32-core machine, 16-thread encodes and decodes were up to 1.7x slower than with OMP_WAIT_POLICY=passive
(geometric mean over 16 points; how much depends on the other users' load) and the same run repeated could take up
to 4-6x longer. Codecs whose parallel regions last seconds do not care.

libgomp reads the variable in its constructor, before the constructors of the program and of every library that
depends on libgomp run: setting it from a constructor or at the first call is too late. Functions in an executable's
.preinit_array run earlier, but glibc only sets environ after them (to the environment array the kernel passed),
so a setenv there is lost. So SetPassiveWaitPolicy puts "OMP_WAIT_POLICY=passive" into that array itself, in the
slot of a variable no library reads while starting up ("_", the command path that shells set, or SHLVL / OLDPWD),
and RestoreEnvironment, the program's first constructor (after the libraries' constructors), puts the variable back
and sets OMP_WAIT_POLICY=passive the normal way (LLVM's libomp reads it at the first parallel region; child
processes inherit it). Without such a variable (env -i) the policy stays libgomp's default.

.preinit_array is allowed only in executables. This file is compiled into idx2Core only when idx2Core is a static
library on an ELF platform, and Source/Core/CMakeLists.txt makes executables that link idx2Core pull it in
(--undefined=idx2_WaitPolicyHook); shared libraries and Python modules that link idx2 do not get it (set
OMP_WAIT_POLICY=passive in the environment that starts the process). Define IDX2_NO_WAIT_POLICY to leave the
policy alone. */

#if defined(__ELF__) && !defined(IDX2_NO_WAIT_POLICY)
#include <stdlib.h>
#include <string.h>

static char PassiveEntry[] = "OMP_WAIT_POLICY=passive";
static char** BorrowedSlot = nullptr; // the slot of the kernel's environment array that holds PassiveEntry
static char* BorrowedEntry = nullptr; // the variable it held

static bool
StartsWith(const char* S, const char* Prefix)
{
  return strncmp(S, Prefix, strlen(Prefix)) == 0;
}

static void
SetPassiveWaitPolicy(int, char**, char** Envp)
{
  if (!Envp)
    return;
  char** Slot = nullptr;
  for (char** E = Envp; *E; ++E)
  {
    if (StartsWith(*E, "OMP_WAIT_POLICY="))
      return; // the user's choice
    if (!Slot && (StartsWith(*E, "_=") || StartsWith(*E, "SHLVL=") || StartsWith(*E, "OLDPWD=")))
      Slot = E;
  }
  if (!Slot)
    return;
  BorrowedSlot = Slot;
  BorrowedEntry = *Slot;
  *Slot = PassiveEntry;
}

__attribute__((constructor(101))) static void
RestoreEnvironment()
{
  if (!BorrowedSlot)
    return;
  if (*BorrowedSlot == PassiveEntry)
    *BorrowedSlot = BorrowedEntry;
  BorrowedSlot = nullptr;
  setenv("OMP_WAIT_POLICY", "passive", 0);
}

extern "C"
{
__attribute__((used, section(".preinit_array"))) void (*idx2_WaitPolicyHook)(int, char**, char**) =
  &SetPassiveWaitPolicy;
}
#endif
