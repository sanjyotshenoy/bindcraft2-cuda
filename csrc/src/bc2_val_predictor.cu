#include "bc2_val_predictor.hpp"

#include <cuda_runtime.h>
#include <xla/ffi/api/ffi.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "af2.cuh"
#include "af2io.cuh"
#include "af2sm.cuh"
#include "af2tmpl.cuh"

namespace bc2 {

namespace g = grad;
namespace ffi = xla::ffi;

void invalidate_design_tape_locked();
void reset_design_graphs_locked();

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

inline void ensure_growable_arena_locked() {
  if (!g::ARENA.base && g::ARENA.chunks.empty()) {
    g::ARENA.growable();
  }
}

__global__ void pairMaskK(const float* __restrict__ seqMask, float* __restrict__ pairMask, int L) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)L * L;
  if (idx >= total) return;
  int i = (int)(idx / L);
  int j = (int)(idx % L);
  pairMask[idx] = seqMask[i] * seqMask[j];
}

__global__ void atom37MaskK(const int* __restrict__ aatype, const float* __restrict__ seqMask,
                            const float* __restrict__ table37, float* __restrict__ outMask, int L) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)L * 37;
  if (idx >= total) return;
  int i = (int)(idx / 37);
  int a = (int)(idx % 37);
  int aa = aatype[i];
  aa = aa < 0 ? 0 : (aa > 20 ? 20 : aa);
  outMask[idx] = table37[aa * 37 + a] * seqMask[i];
}

struct ResidentCheckpoint {
  std::string name;
  CheckpointMeta meta;
  g::af2::Embedder emb;
  g::af2::Templates tmpl;
  g::af2::TemplateRows tmplRows;
  g::af2::Stack extraStack;
  g::af2::Stack mainStack;
  g::af2::StructureModule sm;
  g::af2::Heads heads;
  std::vector<void*> device_allocs;

  ~ResidentCheckpoint() {
    for (void* p : device_allocs) {
      if (p) cudaFree(p);
    }
  }
};

struct DeviceResidueTables {
  bool ready = false;
  float* defaultFrames = nullptr;
  float* litPos = nullptr;
  float* atom14Mask = nullptr;
  float* atom37Mask = nullptr;
  int* atom14Group = nullptr;
  int* atom37To14 = nullptr;

  void release() {
    for (void* p : std::vector<void*>{defaultFrames, litPos, atom14Mask, atom37Mask, atom14Group, atom37To14}) {
      if (p) cudaFree(p);
    }
    defaultFrames = litPos = atom14Mask = atom37Mask = nullptr;
    atom14Group = atom37To14 = nullptr;
    ready = false;
  }

  ~DeviceResidueTables() { release(); }
};

}  // namespace

struct WeightPool::Impl {
  mutable std::mutex mu;
  DeviceResidueTables tables;
  std::vector<std::unique_ptr<ResidentCheckpoint>> checkpoints;
  std::unordered_map<std::string, int> name_to_id;
  cudaEvent_t last_done_event = nullptr;
  cudaStream_t last_stream = nullptr;

  ~Impl() {
    if (last_done_event) cudaEventDestroy(last_done_event);
  }

  ResidentCheckpoint* get_by_id_locked(int id) const {
    if (id < 0 || id >= (int)checkpoints.size() || !checkpoints[id]) {
      return nullptr;
    }
    return checkpoints[id].get();
  }
};

WeightPool::WeightPool() : impl_(new Impl()) {}
WeightPool::~WeightPool() { delete impl_; }

void WeightPool::set_residue_tables(const std::unordered_map<std::string, HostTensor>& tables) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->tables.release();

  auto upload_f32 = [&](const char* key, size_t expected) -> float* {
    auto it = tables.find(key);
    if (it == tables.end()) throw std::runtime_error(std::string("Missing residue table: ") + key);
    if (it->second.is_int32 || it->second.numel != expected) {
      throw std::runtime_error(std::string("Residue table shape/dtype mismatch for: ") + key);
    }
    float* d = nullptr;
    check_cuda(cudaMalloc(&d, expected * sizeof(float)), "cudaMalloc residue table f32");
    check_cuda(cudaMemcpy(d, it->second.data, expected * sizeof(float), cudaMemcpyHostToDevice),
               "cudaMemcpy residue table f32");
    return d;
  };
  auto upload_i32 = [&](const char* key, size_t expected) -> int* {
    auto it = tables.find(key);
    if (it == tables.end()) throw std::runtime_error(std::string("Missing residue table: ") + key);
    if (!it->second.is_int32 || it->second.numel != expected) {
      throw std::runtime_error(std::string("Residue table shape/dtype mismatch for: ") + key);
    }
    int* d = nullptr;
    check_cuda(cudaMalloc(&d, expected * sizeof(int)), "cudaMalloc residue table i32");
    check_cuda(cudaMemcpy(d, it->second.data, expected * sizeof(int), cudaMemcpyHostToDevice),
               "cudaMemcpy residue table i32");
    return d;
  };

  impl_->tables.defaultFrames = upload_f32("default_frames", 21 * 8 * 4 * 4);
  impl_->tables.litPos = upload_f32("lit_pos", 21 * 14 * 3);
  impl_->tables.atom14Mask = upload_f32("atom14_mask", 21 * 14);
  impl_->tables.atom37Mask = upload_f32("atom37_mask", 21 * 37);
  impl_->tables.atom14Group = upload_i32("atom14_group", 21 * 14);
  impl_->tables.atom37To14 = upload_i32("atom37_to_14", 21 * 37);
  impl_->tables.ready = true;
}

bool WeightPool::has_residue_tables() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->tables.ready;
}

int WeightPool::load_checkpoint(const std::string& name, const CheckpointMeta& meta,
                                const std::unordered_map<std::string, HostTensor>& params) {
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto existing = impl_->name_to_id.find(name);
  if (existing != impl_->name_to_id.end()) {
    return existing->second;
  }

  auto ckpt = std::make_unique<ResidentCheckpoint>();
  ckpt->name = name;
  ckpt->meta = meta;

  // Two-pass single-slab GPU upload: replaces ~3,400 individual cudaMalloc/cudaMemcpy calls per
  // checkpoint with ONE 16B-aligned contiguous slab allocation and ONE H2D copy.
  struct PendingBind {
    std::string key;
    g::Param* param;
    const void* src;
    size_t len;
    size_t offset;
  };
  std::vector<PendingBind> pending;
  pending.reserve(4096);
  size_t total_floats = 0;

  auto bind_param = [&](const std::string& key, g::Param& p, size_t expected_len) {
    auto it = params.find(key);
    if (it == params.end()) {
      throw std::runtime_error("Checkpoint '" + name + "' missing parameter: " + key);
    }
    if (it->second.is_int32 || it->second.numel != expected_len) {
      std::ostringstream oss;
      oss << "Checkpoint '" << name << "' parameter '" << key << "' size mismatch: got "
          << it->second.numel << ", expected " << expected_len;
      throw std::runtime_error(oss.str());
    }
    const size_t aligned_off = (total_floats + 3ull) & ~3ull;  // 16-byte alignment for float4 loads
    pending.push_back(PendingBind{key, &p, it->second.data, expected_len, aligned_off});
    total_floats = aligned_off + expected_len;
  };

  ckpt->emb.multimer = meta.is_multimer;
  g::af2::forEachParam(ckpt->emb, bind_param);

  if (meta.has_templates) {
    g::af2::forEachParam(ckpt->tmpl, meta.is_multimer, meta.n_tmpl_blocks, meta.tmpl_heads,
                         meta.tmpl_factor, meta.tmpl_att_heads, meta.tmpl_att_dim, bind_param);
    g::af2::forEachParam(ckpt->tmplRows, meta.tmpl_row_features, bind_param);
  }

  ckpt->extraStack.blocks.resize(meta.n_extra_blocks);
  for (int k = 0; k < meta.n_extra_blocks; ++k) {
    g::af2::Block& b = ckpt->extraStack.blocks[k];
    b.extra = true;
    b.Cm = ckpt->emb.Ce;
    b.opmFirst = meta.is_multimer;
    b.dropout = false;
    g::af2::forEachParam(b, [&](const std::string& nm, g::Param& p, size_t len) {
      bind_param("evoformer/extra_msa_stack/" + nm + "@" + std::to_string(k), p, len);
    });
  }

  ckpt->mainStack.blocks.resize(meta.n_main_blocks);
  for (int k = 0; k < meta.n_main_blocks; ++k) {
    g::af2::Block& b = ckpt->mainStack.blocks[k];
    b.extra = false;
    b.Cm = ckpt->emb.C;
    b.opmFirst = meta.is_multimer;
    b.dropout = false;
    g::af2::forEachParam(b, [&](const std::string& nm, g::Param& p, size_t len) {
      bind_param("evoformer/evoformer_iteration/" + nm + "@" + std::to_string(k), p, len);
    });
  }

  ckpt->sm.positionScale = meta.position_scale;
  ckpt->sm.dropRate = 0.0f;
  ckpt->sm.stopRotGradient = false;
  g::af2::forEachParam(ckpt->sm, bind_param);

  ckpt->heads.hasPae = meta.has_pae;
  ckpt->heads.msaClasses = meta.msa_classes;
  g::af2::forEachParam(ckpt->heads, bind_param);

  const size_t total_bytes = std::max<size_t>(1, total_floats) * sizeof(float);
  float* dev_slab = nullptr;
  const char* uma_env = std::getenv("BC2_UNIFIED_MEM_ADVISE");
  bool use_managed = (uma_env != nullptr && uma_env[0] == '1');
  if (use_managed) {
    int dev = 0;
    int concurrent_managed = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&concurrent_managed, cudaDevAttrConcurrentManagedAccess, dev);
    if (concurrent_managed) {
      check_cuda(cudaMallocManaged(&dev_slab, total_bytes), ("cudaMallocManaged slab " + name).c_str());
      ckpt->device_allocs.push_back(dev_slab);
      for (const auto& item : pending) {
        std::memcpy(dev_slab + item.offset, item.src, item.len * sizeof(float));
      }
#if CUDART_VERSION >= 13000
      cudaMemLocation loc{cudaMemLocationTypeDevice, dev};
      cudaMemAdvise(dev_slab, total_bytes, cudaMemAdviseSetReadMostly, loc);
      cudaMemAdvise(dev_slab, total_bytes, cudaMemAdviseSetPreferredLocation, loc);
#else
      cudaMemAdvise(dev_slab, total_bytes, cudaMemAdviseSetReadMostly, dev);
      cudaMemAdvise(dev_slab, total_bytes, cudaMemAdviseSetPreferredLocation, dev);
#endif
    } else {
      use_managed = false;
    }
  }
  if (!use_managed) {
    std::vector<float> host_slab(std::max<size_t>(1, total_floats), 0.0f);
    for (const auto& item : pending) {
      std::memcpy(host_slab.data() + item.offset, item.src, item.len * sizeof(float));
    }
    check_cuda(cudaMalloc(&dev_slab, total_bytes), ("cudaMalloc slab " + name).c_str());
    ckpt->device_allocs.push_back(dev_slab);
    check_cuda(cudaMemcpy(dev_slab, host_slab.data(), total_bytes, cudaMemcpyHostToDevice),
               ("cudaMemcpy slab " + name).c_str());
  }
  for (const auto& item : pending) {
    item.param->name = item.key;
    item.param->n = item.len;
    item.param->w = dev_slab + item.offset;
    item.param->g = nullptr;  // Frozen inference weights: no gradient buffers allocated.
  }

  // Pre-cast & pre-pack frozen Evoformer BF16 weights once at load time (default on).
  const char* cache_bf16_env = std::getenv("BC2_CACHE_BF16_WEIGHTS");
  const bool cache_bf16 = !(cache_bf16_env && cache_bf16_env[0] == '0' && cache_bf16_env[1] == '\0');
  if (cache_bf16) {
    cudaStream_t prev_stream = g::STREAM;
    g::STREAM = 0;
    for (auto& b : ckpt->extraStack.blocks) {
      g::af2::cacheFrozenBf16Block(b, ckpt->device_allocs);
    }
    for (auto& b : ckpt->mainStack.blocks) {
      g::af2::cacheFrozenBf16Block(b, ckpt->device_allocs);
    }
    check_cuda(cudaStreamSynchronize(0), "cudaStreamSynchronize cacheFrozenBf16Block");
    g::STREAM = prev_stream;
  }

  int id = (int)impl_->checkpoints.size();
  impl_->checkpoints.push_back(std::move(ckpt));
  impl_->name_to_id[name] = id;
  return id;
}

int WeightPool::get_model_id(const std::string& name) const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  auto it = impl_->name_to_id.find(name);
  if (it == impl_->name_to_id.end()) {
    throw std::runtime_error("Checkpoint not loaded in BC2WeightPool: " + name);
  }
  return it->second;
}

bool WeightPool::has_model(const std::string& name) const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->name_to_id.find(name) != impl_->name_to_id.end();
}

std::vector<std::string> WeightPool::loaded_models() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  std::vector<std::string> out;
  out.reserve(impl_->checkpoints.size());
  for (const auto& c : impl_->checkpoints) {
    if (c) out.push_back(c->name);
  }
  return out;
}

void WeightPool::unload_all() {
  std::lock_guard<std::mutex> lock(impl_->mu);
  reset_design_graphs_locked();
  impl_->checkpoints.clear();
  impl_->name_to_id.clear();
  impl_->tables.release();
}

WeightPool& global_weight_pool() {
  static WeightPool pool;
  return pool;
}

namespace {

ffi::Error bc2_forward_impl(
    cudaStream_t stream,
    ffi::BufferR2<ffi::F32> target_feat,        // [L, 21]
    ffi::BufferR3<ffi::F32> msa_feat,           // [N, L, 49]
    ffi::BufferR1<ffi::S32> aatype,             // [L]
    ffi::BufferR1<ffi::S32> residue_index,      // [L]
    ffi::BufferR2<ffi::S32> offset,             // [L, L]
    ffi::BufferR1<ffi::S32> asym_id,            // [L]
    ffi::BufferR1<ffi::S32> entity_id,          // [L]
    ffi::BufferR1<ffi::S32> sym_id,             // [L]
    ffi::BufferR1<ffi::F32> seq_mask,           // [L]
    ffi::BufferR2<ffi::F32> msa_mask,           // [N, L]
    ffi::BufferR2<ffi::S32> template_aatype,    // [T, L]
    ffi::BufferR4<ffi::F32> template_pos,       // [T, L, 37, 3]
    ffi::BufferR3<ffi::F32> template_mask,      // [T, L, 37]
    ffi::BufferR3<ffi::F32> template_1d_feat,   // [T, L, RF]
    ffi::BufferR2<ffi::F32> template_1d_mask,   // [T, L]
    int32_t model_id,
    int32_t num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    ffi::ResultBufferR3<ffi::F32> out_atom37,     // [L, 37, 3]
    ffi::ResultBufferR2<ffi::F32> out_atom37_mask,// [L, 37]
    ffi::ResultBufferR2<ffi::F32> out_plddt,      // [L, 50]
    ffi::ResultBufferR3<ffi::F32> out_pae,        // [L, L, 64]
    ffi::ResultBufferR3<ffi::F32> out_distogram,  // [L, L, 64]
    ffi::ResultBufferR2<ffi::F32> out_exp_res     // [L, 37]
) {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);

  ResidentCheckpoint* ckpt = pool.impl()->get_by_id_locked(model_id);
  if (!ckpt) {
    return ffi::Error::InvalidArgument("Invalid model_id passed to bc2_af2_forward");
  }
  if (!pool.impl()->tables.ready) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                      "Residue geometry tables not initialized in BC2WeightPool");
  }

  const int L = (int)target_feat.dimensions()[0];
  const int N = (int)msa_feat.dimensions()[0];
  const int T = ckpt->meta.has_templates ? (int)template_aatype.dimensions()[0] : 0;
  const int E = 1;  // BindCraft2 passes 1 zero-masked extra-MSA row.
  const size_t pairs = (size_t)L * L;

  if ((int)target_feat.dimensions()[1] != 21 || (int)msa_feat.dimensions()[1] != L ||
      (int)msa_feat.dimensions()[2] != 49) {
    return ffi::Error::InvalidArgument("Unexpected target_feat or msa_feat dimensions");
  }
  if (ckpt->meta.has_templates && (int)template_1d_feat.dimensions()[2] != ckpt->meta.tmpl_row_features) {
    return ffi::Error::InvalidArgument("template_1d_feat feature width mismatch for checkpoint");
  }

  // Event-ordered cross-stream synchronization before reusing global arena/cuBLAS scratch (zero host sync).
  if (pool.impl()->last_done_event != nullptr && pool.impl()->last_stream != stream) {
    cudaError_t werr = cudaStreamWaitEvent(stream, pool.impl()->last_done_event, 0);
    if (werr != cudaSuccess) {
      return ffi::Error::Internal(std::string("cudaStreamWaitEvent failed: ") + cudaGetErrorString(werr));
    }
  }
  if (pool.impl()->last_done_event == nullptr) {
    cudaError_t eerr = cudaEventCreateWithFlags(&pool.impl()->last_done_event, cudaEventDisableTiming);
    if (eerr != cudaSuccess) {
      return ffi::Error::Internal(std::string("cudaEventCreateWithFlags failed: ") + cudaGetErrorString(eerr));
    }
  }

  // Bind grad core globals cleanly to XLA's active CUDA stream.
  invalidate_design_tape_locked();
  g::STREAM = stream;
  g::init();
  ensure_growable_arena_locked();
  g::setStream(stream);
  g::setBf16(use_bf16);
  g::ARENA.reset();

  // Outer scope keeps static per-call buffers alive across all recycle passes.
  g::Scratch callScope;

  float* pairMask = g::ARENA.get(pairs);
  pairMaskK<<<g::blocks(pairs), 256, 0, stream>>>(seq_mask.typed_data(), pairMask, L);

  // Zero extra-MSA buffers (E = 1, BindCraft2 design/refold uses all-zero extra_msa_mask).
  int* extraMsa = reinterpret_cast<int*>(g::ARENA.zeros((size_t)E * L));
  float* extraHasDel = g::ARENA.zeros((size_t)E * L);
  float* extraDelVal = g::ARENA.zeros((size_t)E * L);
  float* extraMask = g::ARENA.zeros((size_t)E * L);

  // Precompute static template pair features F_t [L*L, 88] and template 1D rows [T, L, 256] once.
  std::vector<const float*> tmplPairFeats;
  float* tmplRowsAct = nullptr;
  if (ckpt->meta.has_templates && T > 0) {
    tmplPairFeats.reserve(T);
    const bool applyInterchainMask = mask_template_interchain;
    for (int t = 0; t < T; ++t) {
      float* F = g::ARENA.get(pairs * 88);
      g::af2::tmplPairFeatK<<<g::blocks(pairs), 256, 0, stream>>>(
          template_aatype.typed_data() + (size_t)t * L,
          template_pos.typed_data() + (size_t)t * L * 111,
          template_mask.typed_data() + (size_t)t * L * 37,
          F, L, ckpt->meta.is_multimer, asym_id.typed_data(), applyInterchainMask);
      tmplPairFeats.push_back(F);
    }
    tmplRowsAct = g::ARENA.get((size_t)T * L * 256);
    g::af2::rowsForward(ckpt->tmplRows, template_1d_feat.typed_data(), tmplRowsAct, (size_t)T * L);
  }

  // Recycled state initialized to zeros (BindCraft2 af2.py:192).
  float* prevRow = g::ARENA.zeros((size_t)L * 256);
  float* prevPair = g::ARENA.zeros(pairs * 128);
  float* prevPos = g::ARENA.zeros((size_t)L * 111);

  g::af2::ResidueTables resTables{};
  resTables.defaultFrames = pool.impl()->tables.defaultFrames;
  resTables.litPos = pool.impl()->tables.litPos;
  resTables.atom14Mask = pool.impl()->tables.atom14Mask;
  resTables.atom37Mask = pool.impl()->tables.atom37Mask;
  resTables.atom14Group = pool.impl()->tables.atom14Group;
  resTables.atom37To14 = pool.impl()->tables.atom37To14;
  resTables.aatype = aatype.typed_data();

  g::af2::EmbedInputs embIn{};
  embIn.L = L;
  embIn.N = N;
  embIn.E = E;
  embIn.msaFeat = msa_feat.typed_data();
  embIn.aatype = aatype.typed_data();
  embIn.ri = residue_index.typed_data();
  embIn.asym = asym_id.typed_data();
  embIn.entity = entity_id.typed_data();
  embIn.sym = sym_id.typed_data();
  embIn.extraMsa = extraMsa;
  embIn.hasDel = extraHasDel;
  embIn.delVal = extraDelVal;
  embIn.prevRow = prevRow;
  embIn.prevPair = prevPair;
  embIn.prevPos = prevPos;
  embIn.targetFeat = target_feat.typed_data();
  embIn.offset = offset.typed_data();

  const int totalPasses = std::max(1, num_recycle + 1);
  const int nEff = N + (ckpt->meta.has_templates ? T : 0);

  for (int pass = 0; pass < totalPasses; ++pass) {
    g::Scratch passScope;
    const bool isLast = (pass == totalPasses - 1);
    g::setBf16(use_bf16);

    float* msa = g::ARENA.get((size_t)N * L * 256);
    float* pair = g::ARENA.get(pairs * 128);
    float* extra = g::ARENA.get((size_t)E * L * 64);

    g::af2::embedForward(ckpt->emb, embIn, msa, pair, extra);

    if (ckpt->meta.has_templates && T > 0) {
      g::af2::templatesForward(ckpt->tmpl, tmplPairFeats, pair, pairMask, L, pair);
    }

    float* extraOut = g::ARENA.get((size_t)E * L * 64);
    float* pairAfterExtra = g::ARENA.get(pairs * 128);
    ckpt->extraStack.forwardPingPong(extra, pair, extraMask, pairMask, extraOut, pairAfterExtra, E, L);

    const float* mainMsaIn = msa;
    const float* mainMsaMask = msa_mask.typed_data();
    if (ckpt->meta.has_templates && T > 0) {
      float* msaCat = g::ARENA.get((size_t)nEff * L * 256);
      float* maskCat = g::ARENA.get((size_t)nEff * L);
      cudaMemcpyAsync(msaCat, msa, (size_t)N * L * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(msaCat + (size_t)N * L * 256, tmplRowsAct, (size_t)T * L * 256 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(maskCat, msa_mask.typed_data(), (size_t)N * L * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(maskCat + (size_t)N * L, template_1d_mask.typed_data(), (size_t)T * L * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
      mainMsaIn = msaCat;
      mainMsaMask = maskCat;
    }

    float* msaOut = g::ARENA.get((size_t)nEff * L * 256);
    float* pairOut = g::ARENA.get(pairs * 128);
    ckpt->mainStack.forwardPingPong(mainMsaIn, pairAfterExtra, mainMsaMask, pairMask, msaOut, pairOut, nEff, L);

    float* single = g::ARENA.get((size_t)L * 384);
    ckpt->heads.single.forward(msaOut, single, L);

    // Match BindCraft2 precision boundary: Structure Module & confidence heads run in FP32.
    g::setBf16(false);

    g::af2::SmRun sr{};
    g::af2::smForward(ckpt->sm, sr, single, pairOut, seq_mask.typed_data(), resTables, L);

    if (!isLast) {
      cudaMemcpyAsync(prevRow, msaOut, (size_t)L * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(prevPair, pairOut, pairs * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(prevPos, sr.pos37, (size_t)L * 111 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    } else {
      g::af2::HeadOut ho{};
      g::af2::headsForward(ckpt->heads, msaOut, pairOut, sr.acts[ckpt->sm.iterations], L, N, ho);

      cudaMemcpyAsync(out_atom37->typed_data(), sr.pos37, (size_t)L * 111 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
      atom37MaskK<<<g::blocks((size_t)L * 37), 256, 0, stream>>>(
          aatype.typed_data(), seq_mask.typed_data(), pool.impl()->tables.atom37Mask,
          out_atom37_mask->typed_data(), L);
      cudaMemcpyAsync(out_plddt->typed_data(), ho.plddt, (size_t)L * 50 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
      if (ho.pae) {
        cudaMemcpyAsync(out_pae->typed_data(), ho.pae, pairs * 64 * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
      } else {
        cudaMemsetAsync(out_pae->typed_data(), 0, pairs * 64 * sizeof(float), stream);
      }
      cudaMemcpyAsync(out_distogram->typed_data(), ho.distogram, pairs * 64 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(out_exp_res->typed_data(), ho.resolved, (size_t)L * 37 * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
    }
  }

  cudaEventRecord(pool.impl()->last_done_event, stream);
  pool.impl()->last_stream = stream;

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("CUDA error in bc2_af2_forward: ") + cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_forward_handler,
    bc2_forward_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR2<ffi::F32>>()   // target_feat
        .Arg<ffi::BufferR3<ffi::F32>>()   // msa_feat
        .Arg<ffi::BufferR1<ffi::S32>>()   // aatype
        .Arg<ffi::BufferR1<ffi::S32>>()   // residue_index
        .Arg<ffi::BufferR2<ffi::S32>>()   // offset
        .Arg<ffi::BufferR1<ffi::S32>>()   // asym_id
        .Arg<ffi::BufferR1<ffi::S32>>()   // entity_id
        .Arg<ffi::BufferR1<ffi::S32>>()   // sym_id
        .Arg<ffi::BufferR1<ffi::F32>>()   // seq_mask
        .Arg<ffi::BufferR2<ffi::F32>>()   // msa_mask
        .Arg<ffi::BufferR2<ffi::S32>>()   // template_aatype
        .Arg<ffi::BufferR4<ffi::F32>>()   // template_pos
        .Arg<ffi::BufferR3<ffi::F32>>()   // template_mask
        .Arg<ffi::BufferR3<ffi::F32>>()   // template_1d_feat
        .Arg<ffi::BufferR2<ffi::F32>>()   // template_1d_mask
        .Attr<int32_t>("model_id")
        .Attr<int32_t>("num_recycle")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_atom37
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_atom37_mask
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_plddt
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_pae
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_distogram
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_exp_res
);

}  // namespace

void* get_forward_ffi_handler() {
  return reinterpret_cast<void*>(bc2_af2_forward_handler);
}

}  // namespace bc2
