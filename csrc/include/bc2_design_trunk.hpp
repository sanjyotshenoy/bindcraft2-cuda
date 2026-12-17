#pragma once

#include <cstddef>
#include <cstdint>

namespace bc2 {

struct DesignGraphStats {
  uint64_t fwd_captures = 0;
  uint64_t bwd_captures = 0;
  uint64_t fwd_launches = 0;
  uint64_t bwd_launches = 0;
};

struct DesignMemoryStats {
  uint64_t latched_keep_bytes = 0;
  uint64_t keep_held_bytes = 0;
  uint64_t arena_held_bytes = 0;
  uint64_t stack_input_bytes = 0;
  uint64_t kept_blocks = 0;
  uint64_t graded_blocks = 0;
  uint64_t total_blocks = 0;
  uint64_t ckpt_stride = 1;
  bool sub_remat = false;
  bool bf16_carry = false;
  bool cueq_enabled = false;
  bool cueq_sm120 = false;
};

// Returns XLA_FFI_Handler* for registration with jax.ffi.register_ffi_target("bc2_af2_design_fwd", ...).
void* get_design_fwd_ffi_handler();

// Returns XLA_FFI_Handler* for registration with jax.ffi.register_ffi_target("bc2_af2_design_bwd", ...).
void* get_design_bwd_ffi_handler();

// Returns XLA_FFI_Handler* for registration with jax.ffi.register_ffi_target("bc2_af2_design_fwd_batched", ...).
void* get_design_fwd_batched_ffi_handler();

// Returns XLA_FFI_Handler* for registration with jax.ffi.register_ffi_target("bc2_af2_design_bwd_batched", ...).
void* get_design_bwd_batched_ffi_handler();

// Releases transient design workspace (CUDA graphs, staging, Stack msaIn/pairIn, VMM ARENA/keep physical pages)
// while keeping immutable resident checkpoint weights loaded on GPU.
void release_design_workspace();

// Returns approximate bytes currently held by the transient design workspace (ARENA + Stack inputs/keep).
size_t design_workspace_bytes();

// Returns cumulative whole-step CUDA Graph capture/launch counters since last workspace release.
DesignGraphStats design_graph_stats();

// Returns current design workspace keep/remat/cuEquivariance telemetry.
DesignMemoryStats design_memory_stats();

// Returns current (free_bytes, total_bytes) from cudaMemGetInfo on the active GPU.
void cuda_mem_info(size_t& free_bytes, size_t& total_bytes);

}  // namespace bc2
