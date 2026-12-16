#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bc2 {

struct CheckpointMeta {
  bool is_multimer = true;
  bool has_templates = true;
  bool has_pae = true;
  int n_extra_blocks = 4;
  int n_main_blocks = 48;
  int n_tmpl_blocks = 2;
  int tmpl_heads = 4;
  int tmpl_factor = 2;
  int tmpl_att_heads = 0;
  int tmpl_att_dim = 0;
  int tmpl_row_features = 34;
  int msa_classes = 22;
  float position_scale = 20.0f;
};

struct HostTensor {
  const void* data = nullptr;
  size_t numel = 0;
  bool is_int32 = false;
};

class WeightPool {
 public:
  WeightPool();
  ~WeightPool();

  WeightPool(const WeightPool&) = delete;
  WeightPool& operator=(const WeightPool&) = delete;

  void set_residue_tables(const std::unordered_map<std::string, HostTensor>& tables);
  bool has_residue_tables() const;
  int load_checkpoint(const std::string& name, const CheckpointMeta& meta,
                      const std::unordered_map<std::string, HostTensor>& params);
  int get_model_id(const std::string& name) const;
  bool has_model(const std::string& name) const;
  std::vector<std::string> loaded_models() const;
  void unload_all();

  struct Impl;
  Impl* impl() const { return impl_; }

 private:
  Impl* impl_ = nullptr;
};

WeightPool& global_weight_pool();

// Returns an XLA_FFI_Handler* for registration with jax.ffi.register_ffi_target("bc2_af2_forward", ...).
void* get_forward_ffi_handler();

}  // namespace bc2
