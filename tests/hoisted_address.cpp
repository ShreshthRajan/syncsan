// CPU only: c++ -std=c++14 -fsyntax-only tests/hoisted_address.cpp
#include "../src/common.h"

enum class Modifier { Plain, U64, X4, X8, X16 };
constexpr auto x8 = hoist_stride(Modifier::X8);
static_assert(hoisted_address(x8 | ACC_SHARED, 530, 0, 0, 0, 0) == 0x1090, "LDS.64 [R40.X8]");
static_assert((hoisted_address(x8, 530, 0, 0, 0, 0) & ~3ULL) != 0x210, "old false alias");
static_assert(hoisted_address(hoist_stride(Modifier::X4), 7, 0, 9, 1, -4u) == 0x100000021ULL, "unscaled UR and signed offset");
static_assert(hoisted_address(hoist_stride(Modifier::X16), 0xffffffff, 0, 1, 0, 0) == 0xffffffff1ULL, "wide multiply");
static_assert(hoisted_address(hoist_stride(Modifier::Plain), 2, 0, 0, 0, -3u) == UINT64_MAX, "negative displacement");
static_assert(hoisted_address(hoist_stride(Modifier::U64), 5, 2, 7, 1, 4) == 0x300000010ULL, "64-bit base and UR");
static_assert(hoisted_address(x8 | ACC_PRED_NEG | ACC_WRITE | ACC_NC, 2, 0, 0, 0, 0) == 16, "flags do not affect stride");
static_assert(((x8 | ACC_PRED_NEG | ACC_SHARED) & ~(ACC_PRED_NEG | HOIST_MASK)) == ACC_SHARED, "strip hoisting metadata");
