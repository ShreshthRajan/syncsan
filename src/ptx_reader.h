// Opt-in, host-only PTX provenance. Read the dump of *this* function's loaded
// module. A symbol, PC or even a hash of .text alone is not a valid cache key.
#pragma once
#include "common.h"
#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <map>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace ptx_reader {
struct Site { std::string sass, ptx; };
using Sites = std::map<uint32_t, Site>;

inline bool parse(std::istream& in, const std::string& name, Sites& sites, bool detail = false) {
  std::string version, symbol, end, extra;
  uint32_t count;
  if (!(in >> version >> symbol >> count) || version != (detail ? "syncsan-ptx-v2" : "syncsan-ptx-v1") || symbol != name || count > 1048576)
    return false;
  Sites tmp;
  for (uint32_t i = 0; i < count; ++i) {
    uint64_t pc;
    Site site;
    if (!(in >> pc >> site.sass >> site.ptx) || pc > UINT32_MAX || pc % 16) return false;
    const bool shared = site.ptx == "ld.relaxed.cta.shared.u32" || site.ptx == "ld.acquire.cta.shared.u32" ||
                        (detail && site.ptx == "ld.shared.u32");
    const bool store = detail && (site.ptx == "st.shared.u32" || site.ptx == "st.relaxed.cta.shared.u32" ||
                                  site.ptx == "st.release.cta.shared.u32");
    const bool global = site.ptx == "ld.global.cg.u32" || site.ptx == "ld.relaxed.gpu.global.u32";
    if (!(shared && (site.sass == "LDS" || site.sass == "LDS.U")) &&
        !(store && site.sass == "STS") && !(global && site.sass == "LDG.E.STRONG.GPU")) return false;
    if (!tmp.emplace(static_cast<uint32_t>(pc), site).second) return false;
  }
  if (!(in >> end) || end != "end" || (in >> extra) || !in.eof() || in.bad()) return false;
  sites.swap(tmp);
  return true;
}

// Do not pass the instrumented application's LD_PRELOAD to Python or nvdisasm.
// Use a fresh private directory for both files; the child receives no shell input.
template <class Dump>
bool read(const std::string& reader, const std::string& symbol, Dump dump, Sites& sites, bool detail = false) {
  sites.clear();
  char dir[] = "/tmp/syncsan-ptx-XXXXXX";
  const char* path = std::getenv("PATH");
  if (reader.empty() || reader[0] != '/' || !path || !mkdtemp(dir)) return false;
  const std::string cubin = std::string(dir) + "/loaded.cubin", reply = std::string(dir) + "/sites";
  bool ok = false;
  if (dump(cubin.c_str())) {
    const std::string env_path = std::string("PATH=") + path;
    const char* args[] = {"python3", "-I", reader.c_str(), cubin.c_str(), "--runtime", symbol.c_str(), reply.c_str(),
                          detail ? "--shared" : nullptr, nullptr};
    const char* env[] = {env_path.c_str(), "CUDA_VISIBLE_DEVICES=", "LC_ALL=C", nullptr};
    pid_t pid;
    if (!posix_spawnp(&pid, args[0], nullptr, nullptr, const_cast<char**>(args), const_cast<char**>(env))) {
      int status = 0;
      pid_t result;
      do { result = waitpid(pid, &status, 0); } while (result < 0 && errno == EINTR);
      if (result == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        std::ifstream in(reply);
        ok = parse(in, symbol, sites, detail);
      }
    }
  }
  unlink(reply.c_str());
  unlink(cubin.c_str());
  rmdir(dir);
  return ok;
}

// Apply only a complete match at the original PC, before any NVBit hoisting.
inline uint32_t refine(const Sites& sites, uint32_t pc, const std::string& op, int size, uint32_t flags, bool detail = false) {
  auto it = sites.find(pc);
  if (it == sites.end() || it->second.sass != op || size != 4) return flags;
  if (flags == ACC_STRONG && it->second.ptx == "ld.global.cg.u32") return 0;
  if (flags == ACC_SHARED && it->second.ptx == "ld.relaxed.cta.shared.u32") return flags | ACC_DEFER_SHARED;
  if (detail) {
    const auto& ptx = it->second.ptx;
    if (flags == ACC_SHARED && ptx == "ld.acquire.cta.shared.u32") return flags | ACC_STRONG;
    if (flags == ACC_SHARED && ptx == "ld.shared.u32") return flags | ACC_PLAIN_SHARED;
    if (flags == (ACC_SHARED | ACC_WRITE)) {
      if (ptx == "st.shared.u32") return flags | ACC_PLAIN_SHARED;
      if (ptx == "st.relaxed.cta.shared.u32" || ptx == "st.release.cta.shared.u32") return flags | ACC_STRONG;
    }
  }
  return flags;
}
}  // namespace ptx_reader
