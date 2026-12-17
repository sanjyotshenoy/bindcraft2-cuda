#include "bc2_val_predictor.hpp"
#include "bc2_design_trunk.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <string>
#include <unordered_map>

namespace nb = nanobind;

namespace {

using CpuArray = nb::ndarray<nb::numpy, nb::c_contig, nb::device::cpu>;

struct ConvertedTensorDict {
  std::vector<CpuArray> owners;
  std::unordered_map<std::string, bc2::HostTensor> views;
};

ConvertedTensorDict convert_tensor_dict(const nb::dict& d) {
  ConvertedTensorDict out;
  out.owners.reserve(d.size());
  out.views.reserve(d.size());
  for (auto item : d) {
    std::string key = nb::cast<std::string>(item.first);
    CpuArray arr = nb::cast<CpuArray>(item.second);
    bc2::HostTensor ht{};
    ht.data = arr.data();
    ht.numel = arr.size();
    auto dt = arr.dtype();
    if (dt == nb::dtype<float>()) {
      ht.is_int32 = false;
    } else if (dt == nb::dtype<int32_t>()) {
      ht.is_int32 = true;
    } else {
      throw std::invalid_argument("Unsupported dtype for tensor '" + key + "' (expected float32 or int32)");
    }
    out.owners.push_back(std::move(arr));
    out.views.emplace(std::move(key), ht);
  }
  return out;
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "Native CUDA AlphaFold 2 engine + XLA FFI bindings for BindCraft2";

  nb::class_<bc2::CheckpointMeta>(m, "CheckpointMeta")
      .def(nb::init<>())
      .def_rw("is_multimer", &bc2::CheckpointMeta::is_multimer)
      .def_rw("has_templates", &bc2::CheckpointMeta::has_templates)
      .def_rw("has_pae", &bc2::CheckpointMeta::has_pae)
      .def_rw("n_extra_blocks", &bc2::CheckpointMeta::n_extra_blocks)
      .def_rw("n_main_blocks", &bc2::CheckpointMeta::n_main_blocks)
      .def_rw("n_tmpl_blocks", &bc2::CheckpointMeta::n_tmpl_blocks)
      .def_rw("tmpl_heads", &bc2::CheckpointMeta::tmpl_heads)
      .def_rw("tmpl_factor", &bc2::CheckpointMeta::tmpl_factor)
      .def_rw("tmpl_att_heads", &bc2::CheckpointMeta::tmpl_att_heads)
      .def_rw("tmpl_att_dim", &bc2::CheckpointMeta::tmpl_att_dim)
      .def_rw("tmpl_row_features", &bc2::CheckpointMeta::tmpl_row_features)
      .def_rw("msa_classes", &bc2::CheckpointMeta::msa_classes)
      .def_rw("position_scale", &bc2::CheckpointMeta::position_scale);

  m.def("set_residue_tables", [](const nb::dict& tables) {
    auto conv = convert_tensor_dict(tables);
    bc2::global_weight_pool().set_residue_tables(conv.views);
  });

  m.def("has_residue_tables", []() {
    return bc2::global_weight_pool().has_residue_tables();
  });

  m.def("load_checkpoint", [](const std::string& name, const bc2::CheckpointMeta& meta, const nb::dict& params) {
    auto conv = convert_tensor_dict(params);
    return bc2::global_weight_pool().load_checkpoint(name, meta, conv.views);
  });

  m.def("get_model_id", [](const std::string& name) {
    return bc2::global_weight_pool().get_model_id(name);
  });

  m.def("has_model", [](const std::string& name) {
    return bc2::global_weight_pool().has_model(name);
  });

  m.def("loaded_models", []() {
    return bc2::global_weight_pool().loaded_models();
  });

  m.def("unload_all", []() {
    bc2::global_weight_pool().unload_all();
  });

  m.def("release_design_workspace", []() {
    bc2::release_design_workspace();
  });

  m.def("design_workspace_bytes", []() {
    return bc2::design_workspace_bytes();
  });

  m.def("cuda_mem_info", []() {
    size_t fr = 0, tot = 0;
    bc2::cuda_mem_info(fr, tot);
    return nb::make_tuple(fr, tot);
  });

  m.def("design_graph_stats", []() {
    bc2::DesignGraphStats st = bc2::design_graph_stats();
    nb::dict d;
    d["fwd_captures"] = st.fwd_captures;
    d["bwd_captures"] = st.bwd_captures;
    d["fwd_launches"] = st.fwd_launches;
    d["bwd_launches"] = st.bwd_launches;
    return d;
  });

  m.def("design_memory_stats", []() {
    bc2::DesignMemoryStats st = bc2::design_memory_stats();
    nb::dict d;
    d["latched_keep_bytes"] = st.latched_keep_bytes;
    d["keep_held_bytes"] = st.keep_held_bytes;
    d["arena_held_bytes"] = st.arena_held_bytes;
    d["stack_input_bytes"] = st.stack_input_bytes;
    d["kept_blocks"] = st.kept_blocks;
    d["graded_blocks"] = st.graded_blocks;
    d["total_blocks"] = st.total_blocks;
    d["ckpt_stride"] = st.ckpt_stride;
    d["sub_remat"] = st.sub_remat;
    d["bf16_carry"] = st.bf16_carry;
    d["cueq_enabled"] = st.cueq_enabled;
    d["cueq_sm120"] = st.cueq_sm120;
    return d;
  });

  m.def("forward_ffi_capsule", []() {
    return nb::capsule(bc2::get_forward_ffi_handler(), "xla._CUSTOM_CALL_TARGET");
  });

  m.def("design_fwd_ffi_capsule", []() {
    return nb::capsule(bc2::get_design_fwd_ffi_handler(), "xla._CUSTOM_CALL_TARGET");
  });

  m.def("design_bwd_ffi_capsule", []() {
    return nb::capsule(bc2::get_design_bwd_ffi_handler(), "xla._CUSTOM_CALL_TARGET");
  });

  m.def("design_fwd_batched_ffi_capsule", []() {
    return nb::capsule(bc2::get_design_fwd_batched_ffi_handler(), "xla._CUSTOM_CALL_TARGET");
  });

  m.def("design_bwd_batched_ffi_capsule", []() {
    return nb::capsule(bc2::get_design_bwd_batched_ffi_handler(), "xla._CUSTOM_CALL_TARGET");
  });
}
