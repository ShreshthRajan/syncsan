// A fiber's saved stack and the switch between two of them. ucontext, whose switch makes two system calls, except on x86-64
// without sanitizers, where a few pushes and pops do.
#pragma once
#include <cstdint>
#include <ucontext.h>
#include <vector>
#if defined(__x86_64__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
struct FiberContext { void* sp = nullptr; };
extern "C" void fiber_swap(void** from, void* to);
asm(".text\n.globl fiber_swap\n.type fiber_swap,@function\nfiber_swap:\n"
    "push %rbp\npush %rbx\npush %r12\npush %r13\npush %r14\npush %r15\nmov %rsp,(%rdi)\nmov %rsi,%rsp\n"
    "pop %r15\npop %r14\npop %r13\npop %r12\npop %rbx\npop %rbp\nret\n.size fiber_swap,.-fiber_swap\n");
inline void fiber_make(FiberContext& c, std::vector<char>& stack, void (*entry)()) {
  uintptr_t top = (reinterpret_cast<uintptr_t>(stack.data()) + stack.size()) & ~uintptr_t(15);
  void** p = reinterpret_cast<void**>(top) - 2;    // entry finds the stack as after a call
  *p = reinterpret_cast<void*>(entry); for (int i = 0; i < 6; ++i) *--p = nullptr;
  c.sp = p;
}
inline void fiber_switch(FiberContext& from, FiberContext& to) { fiber_swap(&from.sp, to.sp); }
#else
struct FiberContext { ucontext_t u; };
inline void fiber_make(FiberContext& c, std::vector<char>& stack, void (*entry)()) {
  getcontext(&c.u); c.u.uc_stack.ss_sp = stack.data(); c.u.uc_stack.ss_size = stack.size(); c.u.uc_link = nullptr; makecontext(&c.u, entry, 0);
}
inline void fiber_switch(FiberContext& from, FiberContext& to) { swapcontext(&from.u, &to.u); }
#endif
