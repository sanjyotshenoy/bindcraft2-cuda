#include "bc2_design_trunk.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace bc2 {

namespace {

__global__ void writeInt32PairK(int32_t* dst, int32_t lo, int32_t hi) {
  dst[0] = lo;
  dst[1] = hi;
}

__global__ void unpackI32PairToU64K(uint64_t* dst, const int32_t* src) {
  *dst = ((uint64_t)(uint32_t)src[0]) | (((uint64_t)(uint32_t)src[1]) << 32);
}

int32_t* pinned_i32_pair_host() {
  static int32_t* ptr = []() {
    int32_t* p = nullptr;
    if (cudaMallocHost(&p, 2 * sizeof(int32_t)) != cudaSuccess) {
      return (int32_t*)nullptr;
    }
    p[0] = 0;
    p[1] = 0;
    return p;
  }();
  return ptr;
}

uint64_t read_u64_from_i32_pair(const int32_t* dev_pair, cudaStream_t stream) {
  int32_t fallback[2] = {0, 0};
  int32_t* pinned = pinned_i32_pair_host();
  int32_t* dst = pinned ? pinned : fallback;
  cudaMemcpyAsync(dst, dev_pair, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  return ((uint64_t)(uint32_t)dst[0]) | (((uint64_t)(uint32_t)dst[1]) << 32);
}

bool env_flag_enabled(const char* name, bool default_val = false) {
  const char* val = std::getenv(name);
  if (val == nullptr || val[0] == '\0') return default_val;
  return val[0] == '1' || val[0] == 't' || val[0] == 'T';
}

void apply_block_cfg(std::vector<g::af2::Block>& blocks, bool dropout, uint64_t seed, uint64_t salt, bool bf16_res,
                     const uint64_t* drop_seed_dev_ptr = nullptr) {
  for (size_t i = 0; i < blocks.size(); ++i) {
    const uint64_t block_salt = (salt * 0x9e3779b97f4a7c15ull) ^ (uint64_t)i;
    blocks[i].dropout = dropout;
    blocks[i].dropSeed = (dropout && !drop_seed_dev_ptr) ? g::af2::mix64(seed ^ block_salt) : 0ull;
    blocks[i].dropSeedPtr =
        (dropout && drop_seed_dev_ptr) ? reinterpret_cast<const unsigned long long*>(drop_seed_dev_ptr) : nullptr;
    blocks[i].dropSalt = dropout ? block_salt : 0ull;
    blocks[i].bf16Res = bf16_res && !blocks[i].extra;
  }
}

g::af2::StructureModule make_sm_for_pass(const g::af2::StructureModule& base, bool dropout, uint64_t seed,
                                         uint64_t salt, const uint64_t* drop_seed_dev_ptr = nullptr) {
  g::af2::StructureModule sm = base;
  const uint64_t sm_salt = salt * 0xbf58476d1ce4e5b9ull;
  sm.dropRate = dropout ? 0.1f : 0.0f;
  sm.dropSeed = (dropout && !drop_seed_dev_ptr) ? g::af2::mix64(seed ^ sm_salt) : 0ull;
  sm.dropSeedPtr =
      (dropout && drop_seed_dev_ptr) ? reinterpret_cast<const unsigned long long*>(drop_seed_dev_ptr) : nullptr;
  sm.dropSalt = dropout ? sm_salt : 0ull;
  return sm;
}

void trim_default_cuda_mempool() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return;
  cudaMemPool_t pool = nullptr;
  if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool != nullptr) {
    (void)cudaMemPoolTrimTo(pool, 0);
  }
}

size_t estimate_working_set_bytes(int L, bool sub_remat = false, int B = 1) {
  // Empirical 1-block backward + Structure Module + recycle arena peak + 3 GiB safety headroom.
  const size_t pairs = (size_t)B * (size_t)L * (size_t)L;
  const size_t per_pair = sub_remat ? (size_t)5500ull : (size_t)20000ull;
  return pairs * per_pair + ((size_t)3 << 30);
}

size_t resolve_keep_budget(const g::af2::Stack& stack, int L, bool sub_remat, size_t ckpt_stride, int B = 1) {
  if (const char* env = std::getenv("BC2_KEEP_BYTES")) {
    char* end = nullptr;
    unsigned long long val = std::strtoull(env, &end, 10);
    if (end && end != env) return (size_t)val;
  }
  if (sub_remat || ckpt_stride > 1) return 0;
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return 0;
  const size_t avail = fr + stack.keep.held();
  const bool high_vram = tot >= ((size_t)64 << 30);
  const size_t extra_cushion = high_vram ? ((size_t)5 << 30) : ((size_t)3 << 30);
  const size_t reserve = estimate_working_set_bytes(L, false, B) + extra_cushion;
  if (avail <= reserve) return 0;
  const size_t headroom = avail - reserve;

  // Default lean Pareto budget: avoids hoarding 28-70 GiB for marginal whole-block saves while
  // still funding graded attention-output keep (highest ms saved per GiB). Users can opt into
  // legacy aggressive 65% VRAM retention via BC2_MAX_KEEP=1 or explicit BC2_KEEP_CAP_GIB=<N>.
  const bool max_keep = env_flag_enabled("BC2_MAX_KEEP", false);
  const size_t default_lean_cap = (high_vram && L > 320) ? ((size_t)7 << 30) : ((size_t)4 << 30);
  size_t cap = max_keep
      ? (high_vram ? std::min((tot * 65) / 100, (size_t)64 << 30) : ((size_t)12 << 30))
      : default_lean_cap;
  if (const char* cap_env = std::getenv("BC2_KEEP_CAP_GIB")) {
    char* end = nullptr;
    unsigned long long gib = std::strtoull(cap_env, &end, 10);
    if (end && end != cap_env) cap = (size_t)gib << 30;
  }
  const size_t scaled = max_keep ? (high_vram ? ((headroom * 3) / 4) : (headroom / 2)) : (headroom / 2);
  return std::min(scaled, cap);
}

struct RematPolicy {
  bool bf16_carry = false;
  bool sub_remat = false;
  size_t ckpt_stride = 1;
  bool use_staging = true;
};

struct GraphKey {
  int32_t model_id = -1;
  int B = 1;
  int L = 0;
  int N = 0;
  int T = 0;
  int RF = 0;
  int num_recycle = 0;
  bool use_bf16 = true;
  bool mask_template_interchain = true;
  bool dropout = false;
  bool bf16_res = false;
  bool bf16_carry = false;
  bool sub_remat = false;
  int cueq_mode = 0;
  bool factored_opm = true;
  bool deterministic = false;
  size_t ckpt_stride = 1;

  bool operator==(const GraphKey& o) const {
    return model_id == o.model_id && B == o.B && L == o.L && N == o.N && T == o.T && RF == o.RF &&
           num_recycle == o.num_recycle && use_bf16 == o.use_bf16 &&
           mask_template_interchain == o.mask_template_interchain && dropout == o.dropout &&
           bf16_res == o.bf16_res && bf16_carry == o.bf16_carry && sub_remat == o.sub_remat &&
           cueq_mode == o.cueq_mode && factored_opm == o.factored_opm && deterministic == o.deterministic &&
           ckpt_stride == o.ckpt_stride;
  }
};

struct GraphKeyHash {
  size_t operator()(const GraphKey& k) const noexcept {
    uint64_t h = (uint64_t)(uint32_t)k.model_id;
    h = g::af2::mix64(h ^ ((uint64_t)(uint32_t)k.B << 7));
    h = g::af2::mix64(h ^ ((uint64_t)(uint32_t)k.L << 1));
    h = g::af2::mix64(h ^ ((uint64_t)(uint32_t)k.N << 2));
    h = g::af2::mix64(h ^ ((uint64_t)(uint32_t)k.T << 3));
    h = g::af2::mix64(h ^ ((uint64_t)(uint32_t)k.RF << 4));
    h = g::af2::mix64(h ^ ((uint64_t)(uint32_t)k.num_recycle << 5));
    h = g::af2::mix64(h ^ ((uint64_t)k.ckpt_stride << 6));
    uint64_t flags = (k.use_bf16 ? 1u : 0u) | (k.mask_template_interchain ? 2u : 0u) |
                     (k.bf16_res ? 4u : 0u) | (k.bf16_carry ? 8u : 0u) | (k.sub_remat ? 16u : 0u) |
                     ((uint64_t)(k.cueq_mode & 3) << 5) | (k.factored_opm ? 128u : 0u) |
                     (k.dropout ? 256u : 0u) | (k.deterministic ? 512u : 0u);
    return (size_t)g::af2::mix64(h ^ flags);
  }
};

struct ShapeKey {
  int B = 1;
  int L = 0;
  int N = 0;
  int T = 0;
  int RF = 0;
  bool use_bf16 = true;
  bool bf16_res = false;
  bool bf16_carry = false;
  bool sub_remat = false;
  size_t ckpt_stride = 1;
  bool use_staging = true;
  bool is_multimer = true;
  bool has_templates = true;
  bool has_pae = true;

  bool operator==(const ShapeKey& o) const {
    return B == o.B && L == o.L && N == o.N && T == o.T && RF == o.RF && use_bf16 == o.use_bf16 &&
           bf16_res == o.bf16_res && bf16_carry == o.bf16_carry && sub_remat == o.sub_remat &&
           ckpt_stride == o.ckpt_stride && use_staging == o.use_staging &&
           is_multimer == o.is_multimer && has_templates == o.has_templates &&
           has_pae == o.has_pae;
  }
};

struct CachedGraphPair {
  bool warmed_fwd = false;
  bool warmed_bwd = false;
  cudaGraphExec_t fwd_exec = nullptr;
  cudaGraphExec_t bwd_exec = nullptr;

  void destroy() {
    if (fwd_exec) {
      cudaGraphExecDestroy(fwd_exec);
      fwd_exec = nullptr;
    }
    if (bwd_exec) {
      cudaGraphExecDestroy(bwd_exec);
      bwd_exec = nullptr;
    }
    warmed_fwd = false;
    warmed_bwd = false;
  }
};

// Fixed-address device staging buffers so whole-step CUDA Graphs remain valid across
// JAX optimizer steps where XLA passes fresh device buffer addresses each iteration.
struct DesignStaging {
  int B = 0, L = 0, N = 0, T = 0, RF = 0;
  std::vector<void*> allocs;

  // Forward inputs (per-trajectory B-batched: target_feat, msa_feat, aatype; rest shared across B)
  float* target_feat = nullptr;       // [B, L, 21]
  float* msa_feat = nullptr;          // [B, N, L, 49]
  int* aatype = nullptr;              // [B, L]
  int* residue_index = nullptr;       // [L]
  int* offset = nullptr;              // [L, L]
  int* asym_id = nullptr;             // [L]
  int* entity_id = nullptr;           // [L]
  int* sym_id = nullptr;              // [L]
  float* seq_mask = nullptr;          // [L]
  float* msa_mask = nullptr;          // [N, L]
  int* template_aatype = nullptr;     // [T, L]
  float* template_pos = nullptr;      // [T, L, 37, 3]
  float* template_mask = nullptr;     // [T, L, 37]
  float* template_1d_feat = nullptr;  // [T, L, RF]
  float* template_1d_mask = nullptr;  // [T, L]

  // Forward outputs (all B-batched)
  float* out_atom37 = nullptr;        // [B, L, 37, 3]
  float* out_atom37_mask = nullptr;   // [B, L, 37]
  float* out_plddt = nullptr;         // [B, L, 50]
  float* out_pae = nullptr;           // [B, L, L, 64]
  float* out_distogram = nullptr;     // [B, L, L, 64]
  float* out_exp_res = nullptr;       // [B, L, 37]
  float* out_prev_row = nullptr;      // [B, L, 256]
  float* out_prev_pair = nullptr;     // [B, L, L, 128]
  float* out_prev_pos = nullptr;      // [B, L, 37, 3]

  // Backward cotangents & outputs (all B-batched)
  float* g_atom37 = nullptr;          // [B, L, 37, 3]
  float* g_plddt = nullptr;           // [B, L, 50]
  float* g_pae = nullptr;             // [B, L, L, 64]
  float* g_distogram = nullptr;       // [B, L, L, 64]
  float* g_exp_res = nullptr;         // [B, L, 37]
  float* out_d_target_feat = nullptr; // [B, L, 21]
  float* out_d_msa_feat = nullptr;    // [B, N, L, 49]
  uint64_t* drop_seed_u64 = nullptr;  // [1] device-side seed for graph-replayed dropout

  void release() {
    for (void* p : allocs) {
      if (p) cudaFree(p);
    }
    allocs.clear();
    B = L = N = T = RF = 0;
    target_feat = msa_feat = seq_mask = msa_mask = nullptr;
    aatype = residue_index = offset = asym_id = entity_id = sym_id = nullptr;
    template_aatype = nullptr;
    template_pos = template_mask = template_1d_feat = template_1d_mask = nullptr;
    out_atom37 = out_atom37_mask = out_plddt = out_pae = out_distogram = out_exp_res = nullptr;
    out_prev_row = out_prev_pair = out_prev_pos = nullptr;
    g_atom37 = g_plddt = g_pae = g_distogram = g_exp_res = nullptr;
    out_d_target_feat = out_d_msa_feat = nullptr;
    drop_seed_u64 = nullptr;
  }

  template <typename TPtr>
  TPtr* alloc_n(size_t count) {
    TPtr* p = nullptr;
    if (count == 0) count = 1;
    check_cuda(cudaMalloc(&p, count * sizeof(TPtr)), "cudaMalloc DesignStaging");
    allocs.push_back(p);
    return p;
  }

  void ensure(int B_, int L_, int N_, int T_, int RF_) {
    if (B == B_ && L == L_ && N == N_ && T == T_ && RF == RF_ && !allocs.empty()) return;
    release();
    B = B_;
    L = L_;
    N = N_;
    T = T_;
    RF = RF_;
    const size_t pairs = (size_t)L * L;
    const size_t bL = (size_t)B * L;
    const size_t bPairs = (size_t)B * pairs;

    target_feat = alloc_n<float>(bL * 21);
    msa_feat = alloc_n<float>(bL * N * 49);
    aatype = alloc_n<int>(bL);
    residue_index = alloc_n<int>(L);
    offset = alloc_n<int>(pairs);
    asym_id = alloc_n<int>(L);
    entity_id = alloc_n<int>(L);
    sym_id = alloc_n<int>(L);
    seq_mask = alloc_n<float>(L);
    msa_mask = alloc_n<float>((size_t)N * L);
    template_aatype = alloc_n<int>((size_t)std::max(1, T) * L);
    template_pos = alloc_n<float>((size_t)std::max(1, T) * L * 111);
    template_mask = alloc_n<float>((size_t)std::max(1, T) * L * 37);
    template_1d_feat = alloc_n<float>((size_t)std::max(1, T) * L * std::max(1, RF));
    template_1d_mask = alloc_n<float>((size_t)std::max(1, T) * L);

    out_atom37 = alloc_n<float>(bL * 111);
    out_atom37_mask = alloc_n<float>(bL * 37);
    out_plddt = alloc_n<float>(bL * 50);
    out_pae = alloc_n<float>(bPairs * 64);
    out_distogram = alloc_n<float>(bPairs * 64);
    out_exp_res = alloc_n<float>(bL * 37);
    out_prev_row = alloc_n<float>(bL * 256);
    out_prev_pair = alloc_n<float>(bPairs * 128);
    out_prev_pos = alloc_n<float>(bL * 111);

    g_atom37 = alloc_n<float>(bL * 111);
    g_plddt = alloc_n<float>(bL * 50);
    g_pae = alloc_n<float>(bPairs * 64);
    g_distogram = alloc_n<float>(bPairs * 64);
    g_exp_res = alloc_n<float>(bL * 37);
    out_d_target_feat = alloc_n<float>(bL * 21);
    out_d_msa_feat = alloc_n<float>(bL * N * 49);
    drop_seed_u64 = alloc_n<uint64_t>(1);
  }
};

// Single reusable design workspace shared across all resident checkpoints.
struct DesignTape {
  bool valid = false;
  int64_t tape_id = 0;
  int64_t pending_fwd_count = 0;
  int32_t model_id = -1;
  int B = 1;
  int L = 0;
  int N = 0;
  int T = 0;
  int E = 1;
  bool use_bf16 = true;
  bool mask_template_interchain = true;
  bool dropout = false;
  uint64_t drop_seed = 0;
  const uint64_t* drop_seed_dev_ptr = nullptr;
  uint64_t* drop_seed_scratch = nullptr;
  bool bf16_res = false;
  bool bf16_carry = false;
  bool sub_remat = false;
  size_t ckpt_stride = 1;

  bool has_shape = false;
  ShapeKey active_shape{};
  size_t latched_keep_bytes = 0;
  size_t last_kept_blocks = 0;
  size_t last_graded_blocks = 0;
  size_t last_total_blocks = 0;
  bool last_used_whole_graph = false;
  int32_t host_tape_model_id = -1;
  bool host_tape_dropout = false;
  GraphKey last_graph_key{};
  DesignStaging staging;
  std::unordered_map<GraphKey, CachedGraphPair, GraphKeyHash> graphs;
  DesignGraphStats graph_stats{};

  g::af2::Stack extraWork;
  g::af2::Stack mainWork;

  // Arena-resident pointers saved from the final differentiable pass:
  float* pairMask = nullptr;             // [B, L, L]
  int* extraMsa = nullptr;               // [E, L]
  float* extraHasDel = nullptr;          // [E, L]
  float* extraDelVal = nullptr;          // [E, L]
  float* extraMask = nullptr;            // [B, E, L]
  std::vector<const float*> tmplPairFeats;
  float* tmplRowsAct = nullptr;
  float* pairBeforeTmpl = nullptr;       // [B, L, L, 128]
  float* mainMsaMask = nullptr;          // [B, nEff, L]
  float* single = nullptr;               // [B, L, 384]

  std::vector<g::af2::TemplatesSave> tmplSaves;
  std::vector<g::af2::SmRun> smRuns;
  std::vector<g::af2::HeadSave> headSaves;
  std::vector<g::af2::HeadOut> headOuts;

  void clear_graphs() {
    for (auto& kv : graphs) {
      kv.second.destroy();
    }
    graphs.clear();
    last_used_whole_graph = false;
    graph_stats = DesignGraphStats{};
  }

  ~DesignTape() {
    clear_graphs();
    staging.release();
    if (drop_seed_scratch) {
      cudaFree(drop_seed_scratch);
      drop_seed_scratch = nullptr;
    }
  }

  uint64_t* ensure_drop_seed_scratch() {
    if (!drop_seed_scratch) {
      check_cuda(cudaMalloc(&drop_seed_scratch, sizeof(uint64_t)), "cudaMalloc drop_seed_scratch");
    }
    return drop_seed_scratch;
  }
};

DesignTape& global_design_tape() {
  static DesignTape tape;
  return tape;
}

std::atomic<int64_t> g_next_tape_id{1};

// Runs the single differentiable forward pass (given recycled prevRow/prevPair/prevPos)
// for `B` trajectories sharing target geometry/templates and populates `tape` in g::ARENA.
void run_differentiable_pass_locked(
    DesignTape& tape,
    ResidentCheckpoint& ckpt,
    const DeviceResidueTables& tables,
    cudaStream_t stream,
    const float* target_feat,
    const float* msa_feat,
    const int* aatype,
    const int* residue_index,
    const int* offset,
    const int* asym_id,
    const int* entity_id,
    const int* sym_id,
    const float* seq_mask,
    const float* msa_mask,
    const int* template_aatype,
    const float* template_pos,
    const float* template_mask,
    const float* template_1d_feat,
    const float* template_1d_mask,
    const float* prevRow,
    const float* prevPair,
    const float* prevPos,
    int B, int L, int N, int T,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    uint64_t drop_seed,
    bool bf16_res,
    bool bf16_carry,
    bool sub_remat,
    size_t ckpt_stride,
    size_t keep_budget,
    const uint64_t* drop_seed_dev_ptr = nullptr) {
  const int E = 1;
  const size_t pairs = (size_t)L * L;
  const size_t bPairs = (size_t)B * pairs;
  const int nEff = N + (ckpt.meta.has_templates ? T : 0);

  g::setBf16(use_bf16);
  g::ARENA.reset();

  tape.valid = false;
  tape.B = B;
  tape.L = L;
  tape.N = N;
  tape.T = T;
  tape.E = E;
  tape.use_bf16 = use_bf16;
  tape.mask_template_interchain = mask_template_interchain;
  tape.dropout = dropout;
  tape.drop_seed = drop_seed;
  tape.drop_seed_dev_ptr = drop_seed_dev_ptr;
  tape.bf16_res = bf16_res;
  tape.bf16_carry = bf16_carry;
  tape.sub_remat = sub_remat;
  tape.ckpt_stride = ckpt_stride;

  tape.pairMask = g::ARENA.get(bPairs);
  pairMaskK<<<g::blocks(pairs), 256, 0, stream>>>(seq_mask, tape.pairMask, L);
  for (int b = 1; b < B; ++b) {
    cudaMemcpyAsync(tape.pairMask + (size_t)b * pairs, tape.pairMask, pairs * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream);
  }

  tape.extraMsa = reinterpret_cast<int*>(g::ARENA.zeros((size_t)E * L));
  tape.extraHasDel = g::ARENA.zeros((size_t)E * L);
  tape.extraDelVal = g::ARENA.zeros((size_t)E * L);
  tape.extraMask = g::ARENA.zeros((size_t)B * E * L);

  // Target template features are shared across all B trajectories: computed ONCE!
  tape.tmplPairFeats.clear();
  tape.tmplRowsAct = nullptr;
  if (ckpt.meta.has_templates && T > 0) {
    tape.tmplPairFeats.reserve(T);
    for (int t = 0; t < T; ++t) {
      float* F = g::ARENA.get(pairs * 88);
      g::af2::tmplPairFeatK<<<g::blocks(pairs), 256, 0, stream>>>(
          template_aatype + (size_t)t * L,
          template_pos + (size_t)t * L * 111,
          template_mask + (size_t)t * L * 37,
          F, L, ckpt.meta.is_multimer, asym_id, mask_template_interchain);
      tape.tmplPairFeats.push_back(F);
    }
    tape.tmplRowsAct = g::ARENA.get((size_t)T * L * 256);
    g::af2::rowsForward(ckpt.tmplRows, template_1d_feat, tape.tmplRowsAct, (size_t)T * L);
  }

  float* msa = g::ARENA.get((size_t)B * N * L * 256);
  float* pair = g::ARENA.get(bPairs * 128);
  float* extra = g::ARENA.get((size_t)B * E * L * 64);

  tape.pairBeforeTmpl = (ckpt.meta.has_templates && T > 0) ? g::ARENA.get(bPairs * 128) : nullptr;
  tape.tmplSaves.clear();
  if (ckpt.meta.has_templates && T > 0) tape.tmplSaves.resize(B);

  for (int b = 0; b < B; ++b) {
    g::af2::EmbedInputs embIn{};
    embIn.L = L;
    embIn.N = N;
    embIn.E = E;
    embIn.msaFeat = msa_feat + (size_t)b * N * L * 49;
    embIn.aatype = aatype + (size_t)b * L;
    embIn.ri = residue_index;
    embIn.asym = asym_id;
    embIn.entity = entity_id;
    embIn.sym = sym_id;
    embIn.extraMsa = tape.extraMsa;
    embIn.hasDel = tape.extraHasDel;
    embIn.delVal = tape.extraDelVal;
    embIn.prevRow = prevRow + (size_t)b * L * 256;
    embIn.prevPair = prevPair + (size_t)b * pairs * 128;
    embIn.prevPos = prevPos + (size_t)b * L * 111;
    embIn.targetFeat = target_feat + (size_t)b * L * 21;
    embIn.offset = offset;

    float* msaB = msa + (size_t)b * N * L * 256;
    float* pairB = pair + (size_t)b * pairs * 128;
    float* extraB = extra + (size_t)b * E * L * 64;
    g::af2::embedForward(ckpt.emb, embIn, msaB, pairB, extraB);

    if (ckpt.meta.has_templates && T > 0) {
      float* pbtB = tape.pairBeforeTmpl + (size_t)b * pairs * 128;
      cudaMemcpyAsync(pbtB, pairB, pairs * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      tape.tmplSaves[b] = g::af2::templatesForward(ckpt.tmpl, tape.tmplPairFeats, pbtB,
                                                   tape.pairMask, L, pairB);
    }
  }

  // Batched 4-block Extra-MSA Stack (1 fused pass across all B trajectories).
  tape.extraWork.blocks = ckpt.extraStack.blocks;
  apply_block_cfg(tape.extraWork.blocks, dropout, drop_seed, 1ull, false, drop_seed_dev_ptr);
  tape.extraWork.keepBytes = 0;
  tape.extraWork.bf16Carry = bf16_carry;
  tape.extraWork.subRemat = sub_remat;
  tape.extraWork.ckptStride = 1;
  tape.extraWork.gradedKeep = false;
  tape.extraWork.graphs = false;
  tape.extraWork.forward(extra, pair, tape.extraMask, tape.pairMask, E, L, B);

  const float* mainMsaIn = msa;
  if ((ckpt.meta.has_templates && T > 0) || B > 1) {
    float* msaCat = (ckpt.meta.has_templates && T > 0) ? g::ARENA.get((size_t)B * nEff * L * 256) : nullptr;
    float* maskCat = g::ARENA.get((size_t)B * nEff * L);
    for (int b = 0; b < B; ++b) {
      if (msaCat) {
        cudaMemcpyAsync(msaCat + (size_t)b * nEff * L * 256,
                        msa + (size_t)b * N * L * 256,
                        (size_t)N * L * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(msaCat + ((size_t)b * nEff + N) * L * 256,
                        tape.tmplRowsAct,
                        (size_t)T * L * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      }
      cudaMemcpyAsync(maskCat + (size_t)b * nEff * L,
                      msa_mask,
                      (size_t)N * L * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      if (ckpt.meta.has_templates && T > 0) {
        cudaMemcpyAsync(maskCat + ((size_t)b * nEff + N) * L,
                        template_1d_mask,
                        (size_t)T * L * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      }
    }
    if (msaCat) mainMsaIn = msaCat;
    tape.mainMsaMask = maskCat;
  } else {
    tape.mainMsaMask = const_cast<float*>(msa_mask);
  }

  // Batched 48-block Main Evoformer Stack (1 fused pass across all B trajectories — amortizes all 93M weights B-fold!).
  tape.mainWork.blocks = ckpt.mainStack.blocks;
  apply_block_cfg(tape.mainWork.blocks, dropout, drop_seed, 2ull, bf16_res, drop_seed_dev_ptr);
  tape.mainWork.keepBytes = keep_budget;
  tape.mainWork.bf16Carry = bf16_carry;
  tape.mainWork.subRemat = sub_remat;
  tape.mainWork.ckptStride = ckpt_stride;
  tape.mainWork.gradedKeep = use_bf16 && !sub_remat && ckpt_stride == 1;
  tape.mainWork.graphs = env_flag_enabled("BC2_ENABLE_CUDA_GRAPHS", false) && ckpt_stride == 1;
  tape.mainWork.forward(mainMsaIn, tape.extraWork.pairIn.back(), tape.mainMsaMask, tape.pairMask, nEff, L, B);
  tape.last_kept_blocks = tape.mainWork.keptBlocks();
  tape.last_graded_blocks = tape.mainWork.graded;
  tape.last_total_blocks = tape.mainWork.blocks.size();

  const float* msaOut = tape.mainWork.msaIn.back();
  const float* pairOut = tape.mainWork.pairIn.back();

  tape.single = g::ARENA.get((size_t)B * L * 384);
  tape.smRuns.assign(B, g::af2::SmRun{});
  tape.headSaves.assign(B, g::af2::HeadSave{});
  tape.headOuts.assign(B, g::af2::HeadOut{});

  // Match BindCraft2 precision boundary: Structure Module & confidence heads run in FP32.
  g::setBf16(false);

  for (int b = 0; b < B; ++b) {
    const float* msaOutB = msaOut + (size_t)b * nEff * L * 256;
    const float* pairOutB = pairOut + (size_t)b * pairs * 128;
    float* singleB = tape.single + (size_t)b * L * 384;
    ckpt.heads.single.forward(msaOutB, singleB, L);

    g::af2::ResidueTables resTables{};
    resTables.defaultFrames = tables.defaultFrames;
    resTables.litPos = tables.litPos;
    resTables.atom14Mask = tables.atom14Mask;
    resTables.atom37Mask = tables.atom37Mask;
    resTables.atom14Group = tables.atom14Group;
    resTables.atom37To14 = tables.atom37To14;
    resTables.aatype = aatype + (size_t)b * L;

    g::af2::StructureModule smPass =
        make_sm_for_pass(ckpt.sm, dropout, drop_seed, 3ull + 17ull * (uint64_t)b, drop_seed_dev_ptr);
    g::af2::smForward(smPass, tape.smRuns[b], singleB, pairOutB, seq_mask, resTables, L);

    tape.headSaves[b] = g::af2::headsForward(ckpt.heads, msaOutB, pairOutB,
                                             tape.smRuns[b].acts[ckpt.sm.iterations],
                                             L, N, tape.headOuts[b]);
  }
  tape.valid = true;
}

// Runs recycles + final differentiable pass + copies outputs into target device pointers.
// 100% capture-safe when called on fixed staging pointers after warmup/prepare.
void run_design_fwd_body_locked(
    DesignTape& tape,
    ResidentCheckpoint& ckpt,
    const DeviceResidueTables& tables,
    cudaStream_t stream,
    const float* target_feat,
    const float* msa_feat,
    const int* aatype,
    const int* residue_index,
    const int* offset,
    const int* asym_id,
    const int* entity_id,
    const int* sym_id,
    const float* seq_mask,
    const float* msa_mask,
    const int* template_aatype,
    const float* template_pos,
    const float* template_mask,
    const float* template_1d_feat,
    const float* template_1d_mask,
    int B, int L, int N, int T,
    int num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    uint64_t drop_seed,
    bool bf16_res,
    bool bf16_carry,
    bool sub_remat,
    size_t ckpt_stride,
    size_t keep_budget,
    float* out_atom37,
    float* out_atom37_mask,
    float* out_plddt,
    float* out_pae,
    float* out_distogram,
    float* out_exp_res,
    float* out_prev_row,
    float* out_prev_pair,
    float* out_prev_pos,
    const uint64_t* drop_seed_dev_ptr = nullptr) {
  const int E = 1;
  const size_t pairs = (size_t)L * L;
  const size_t bPairs = (size_t)B * pairs;

  g::setBf16(use_bf16);

  // Initialize recycled outputs to zero on stream.
  cudaMemsetAsync(out_prev_row, 0, (size_t)B * L * 256 * sizeof(float), stream);
  cudaMemsetAsync(out_prev_pair, 0, bPairs * 128 * sizeof(float), stream);
  cudaMemsetAsync(out_prev_pos, 0, (size_t)B * L * 111 * sizeof(float), stream);

  // Run `num_recycle` stopped forward-only passes (zero saved activations, ping-pong buffers).
  if (num_recycle > 0) {
    g::ARENA.reset();
    g::Scratch recycleScope;

    float* pairMask = g::ARENA.get(bPairs);
    pairMaskK<<<g::blocks(pairs), 256, 0, stream>>>(seq_mask, pairMask, L);
    for (int b = 1; b < B; ++b) {
      cudaMemcpyAsync(pairMask + (size_t)b * pairs, pairMask, pairs * sizeof(float),
                      cudaMemcpyDeviceToDevice, stream);
    }
    int* extraMsa = reinterpret_cast<int*>(g::ARENA.zeros((size_t)E * L));
    float* extraHasDel = g::ARENA.zeros((size_t)E * L);
    float* extraDelVal = g::ARENA.zeros((size_t)E * L);
    float* extraMask = g::ARENA.zeros((size_t)B * E * L);

    std::vector<const float*> tmplPairFeats;
    float* tmplRowsAct = nullptr;
    if (ckpt.meta.has_templates && T > 0) {
      tmplPairFeats.reserve(T);
      for (int t = 0; t < T; ++t) {
        float* F = g::ARENA.get(pairs * 88);
        g::af2::tmplPairFeatK<<<g::blocks(pairs), 256, 0, stream>>>(
            template_aatype + (size_t)t * L,
            template_pos + (size_t)t * L * 111,
            template_mask + (size_t)t * L * 37,
            F, L, ckpt.meta.is_multimer, asym_id, mask_template_interchain);
        tmplPairFeats.push_back(F);
      }
      tmplRowsAct = g::ARENA.get((size_t)T * L * 256);
      g::af2::rowsForward(ckpt.tmplRows, template_1d_feat, tmplRowsAct, (size_t)T * L);
    }

    const int nEff = N + (ckpt.meta.has_templates ? T : 0);
    float* mainMsaMaskBuf = nullptr;
    if ((ckpt.meta.has_templates && T > 0) || B > 1) {
      mainMsaMaskBuf = g::ARENA.get((size_t)B * nEff * L);
      for (int b = 0; b < B; ++b) {
        cudaMemcpyAsync(mainMsaMaskBuf + (size_t)b * nEff * L, msa_mask,
                        (size_t)N * L * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (ckpt.meta.has_templates && T > 0) {
          cudaMemcpyAsync(mainMsaMaskBuf + ((size_t)b * nEff + N) * L, template_1d_mask,
                          (size_t)T * L * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
      }
    }
    const float* mainMsaMask = mainMsaMaskBuf ? mainMsaMaskBuf : msa_mask;

    g::af2::Stack recycleExtra;
    g::af2::Stack recycleMain;
    const bool customBlocks = dropout || bf16_res;
    if (customBlocks) {
      recycleExtra.blocks = ckpt.extraStack.blocks;
      recycleMain.blocks = ckpt.mainStack.blocks;
    }
    for (int r = 0; r < num_recycle; ++r) {
      g::Scratch passSc;
      g::setBf16(use_bf16);

      float* msa = g::ARENA.get((size_t)B * N * L * 256);
      float* pair = g::ARENA.get(bPairs * 128);
      float* extra = g::ARENA.get((size_t)B * E * L * 64);
      for (int b = 0; b < B; ++b) {
        g::af2::EmbedInputs embIn{};
        embIn.L = L; embIn.N = N; embIn.E = E;
        embIn.msaFeat = msa_feat + (size_t)b * N * L * 49;
        embIn.aatype = aatype + (size_t)b * L;
        embIn.ri = residue_index;
        embIn.asym = asym_id;
        embIn.entity = entity_id;
        embIn.sym = sym_id;
        embIn.extraMsa = extraMsa;
        embIn.hasDel = extraHasDel;
        embIn.delVal = extraDelVal;
        embIn.prevRow = out_prev_row + (size_t)b * L * 256;
        embIn.prevPair = out_prev_pair + (size_t)b * pairs * 128;
        embIn.prevPos = out_prev_pos + (size_t)b * L * 111;
        embIn.targetFeat = target_feat + (size_t)b * L * 21;
        embIn.offset = offset;
        g::af2::embedForward(ckpt.emb, embIn, msa + (size_t)b * N * L * 256,
                             pair + (size_t)b * pairs * 128, extra + (size_t)b * E * L * 64);
        if (ckpt.meta.has_templates && T > 0) {
          float* pairB = pair + (size_t)b * pairs * 128;
          g::af2::templatesForward(ckpt.tmpl, tmplPairFeats, pairB, pairMask, L, pairB);
        }
      }

      float* extraOut = g::ARENA.get((size_t)B * E * L * 64);
      float* pairAfterExtra = g::ARENA.get(bPairs * 128);
      if (customBlocks) {
        apply_block_cfg(recycleExtra.blocks, dropout, drop_seed, (uint64_t)(100 + 2 * r), false, drop_seed_dev_ptr);
        recycleExtra.forwardPingPong(extra, pair, extraMask, pairMask, extraOut, pairAfterExtra, E, L, B);
      } else {
        ckpt.extraStack.forwardPingPong(extra, pair, extraMask, pairMask, extraOut, pairAfterExtra, E, L, B);
      }

      const float* mainMsaIn = msa;
      if (ckpt.meta.has_templates && T > 0) {
        float* msaCat = g::ARENA.get((size_t)B * nEff * L * 256);
        for (int b = 0; b < B; ++b) {
          cudaMemcpyAsync(msaCat + (size_t)b * nEff * L * 256,
                          msa + (size_t)b * N * L * 256,
                          (size_t)N * L * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
          cudaMemcpyAsync(msaCat + ((size_t)b * nEff + N) * L * 256,
                          tmplRowsAct,
                          (size_t)T * L * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        }
        mainMsaIn = msaCat;
      }

      float* msaOut = g::ARENA.get((size_t)B * nEff * L * 256);
      float* pairOut = g::ARENA.get(bPairs * 128);
      if (customBlocks) {
        apply_block_cfg(recycleMain.blocks, dropout, drop_seed, (uint64_t)(101 + 2 * r), bf16_res, drop_seed_dev_ptr);
        recycleMain.forwardPingPong(mainMsaIn, pairAfterExtra, mainMsaMask, pairMask, msaOut, pairOut, nEff, L, B);
      } else {
        ckpt.mainStack.forwardPingPong(mainMsaIn, pairAfterExtra, mainMsaMask, pairMask, msaOut, pairOut, nEff, L, B);
      }

      g::setBf16(false);
      float* single = g::ARENA.get((size_t)L * 384);
      for (int b = 0; b < B; ++b) {
        const float* msaOutB = msaOut + (size_t)b * nEff * L * 256;
        const float* pairOutB = pairOut + (size_t)b * pairs * 128;
        ckpt.heads.single.forward(msaOutB, single, L);

        g::af2::ResidueTables resTables{};
        resTables.defaultFrames = tables.defaultFrames;
        resTables.litPos = tables.litPos;
        resTables.atom14Mask = tables.atom14Mask;
        resTables.atom37Mask = tables.atom37Mask;
        resTables.atom14Group = tables.atom14Group;
        resTables.atom37To14 = tables.atom37To14;
        resTables.aatype = aatype + (size_t)b * L;

        g::Scratch smSc;
        g::af2::SmRun sr{};
        g::af2::StructureModule smRec = make_sm_for_pass(ckpt.sm, dropout, drop_seed,
                                                         (uint64_t)(200 + r) + 17ull * (uint64_t)b, drop_seed_dev_ptr);
        g::af2::smForward(smRec, sr, single, pairOutB, seq_mask, resTables, L);

        cudaMemcpyAsync(out_prev_row + (size_t)b * L * 256, msaOutB, (size_t)L * 256 * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(out_prev_pos + (size_t)b * L * 111, sr.pos37, (size_t)L * 111 * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
      }
      cudaMemcpyAsync(out_prev_pair, pairOut, bPairs * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }
  }

  // Final differentiable pass: populates `tape` in g::ARENA for backward.
  run_differentiable_pass_locked(
      tape, ckpt, tables, stream,
      target_feat, msa_feat, aatype, residue_index, offset, asym_id, entity_id, sym_id,
      seq_mask, msa_mask, template_aatype, template_pos, template_mask, template_1d_feat,
      template_1d_mask, out_prev_row, out_prev_pair, out_prev_pos,
      B, L, N, T, use_bf16, mask_template_interchain, dropout, drop_seed, bf16_res, bf16_carry,
      sub_remat, ckpt_stride, keep_budget, drop_seed_dev_ptr);

  // Copy outputs into destination buffers.
  for (int b = 0; b < B; ++b) {
    cudaMemcpyAsync(out_atom37 + (size_t)b * L * 111, tape.smRuns[b].pos37,
                    (size_t)L * 111 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    atom37MaskK<<<g::blocks((size_t)L * 37), 256, 0, stream>>>(
        aatype + (size_t)b * L, seq_mask, tables.atom37Mask, out_atom37_mask + (size_t)b * L * 37, L);
    cudaMemcpyAsync(out_plddt + (size_t)b * L * 50, tape.headOuts[b].plddt,
                    (size_t)L * 50 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (tape.headOuts[b].pae) {
      cudaMemcpyAsync(out_pae + (size_t)b * pairs * 64, tape.headOuts[b].pae,
                      pairs * 64 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    } else {
      cudaMemsetAsync(out_pae + (size_t)b * pairs * 64, 0, pairs * 64 * sizeof(float), stream);
    }
    cudaMemcpyAsync(out_distogram + (size_t)b * pairs * 64, tape.headOuts[b].distogram,
                    pairs * 64 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_exp_res + (size_t)b * L * 37, tape.headOuts[b].resolved,
                    (size_t)L * 37 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  }
}

// Runs frozen-weight backward from `tape` into `out_d_target_feat` and `out_d_msa_feat`.
// 100% capture-safe when called on fixed staging pointers after matching forward.
void run_design_bwd_body_locked(
    DesignTape& tape,
    ResidentCheckpoint& ckpt,
    const DeviceResidueTables& tables,
    cudaStream_t stream,
    const float* target_feat,
    const float* msa_feat,
    const int* aatype,
    const float* seq_mask,
    const float* g_atom37,
    const float* g_plddt,
    const float* g_pae,
    const float* g_distogram,
    const float* g_exp_res,
    int B, int L, int N, int T,
    bool use_bf16,
    float* out_d_target_feat,
    float* out_d_msa_feat) {
  const int E = 1;
  const size_t pairs = (size_t)L * L;
  const size_t bPairs = (size_t)B * pairs;
  const int nEff = N + (ckpt.meta.has_templates ? T : 0);

  g::Scratch bwdScope;

  // 1. Confidence heads + Structure Module backward in FP32 (matching BindCraft2 precision boundary).
  g::setBf16(false);

  const float* msaOut = tape.mainWork.msaIn.back();
  const float* pairOut = tape.mainWork.pairIn.back();

  float* dm = g::ARENA.zeros((size_t)B * nEff * L * 256);
  float* dz = g::ARENA.zeros(bPairs * 128);
  float* dact = g::ARENA.get((size_t)L * 384);
  float* dsingle = g::ARENA.get((size_t)L * 384);

  for (int b = 0; b < B; ++b) {
    cudaMemsetAsync(dact, 0, (size_t)L * 384 * sizeof(float), stream);
    cudaMemsetAsync(dsingle, 0, (size_t)L * 384 * sizeof(float), stream);

    const float* msaOutB = msaOut + (size_t)b * nEff * L * 256;
    const float* pairOutB = pairOut + (size_t)b * pairs * 128;
    float* dmB = dm + (size_t)b * nEff * L * 256;
    float* dzB = dz + (size_t)b * pairs * 128;

    g::af2::HeadOut dHeads{};
    dHeads.plddt = const_cast<float*>(g_plddt + (size_t)b * L * 50);
    dHeads.pae = ckpt.meta.has_pae ? const_cast<float*>(g_pae + (size_t)b * pairs * 64) : nullptr;
    dHeads.distogram = const_cast<float*>(g_distogram + (size_t)b * pairs * 64);
    dHeads.resolved = const_cast<float*>(g_exp_res + (size_t)b * L * 37);
    dHeads.maskedMsa = nullptr;

    g::af2::headsBackward(ckpt.heads, tape.headSaves[b], msaOutB, pairOutB,
                          tape.smRuns[b].acts[ckpt.sm.iterations],
                          L, N, dHeads, nullptr, dmB, dzB, dact);

    g::af2::ResidueTables resTables{};
    resTables.defaultFrames = tables.defaultFrames;
    resTables.litPos = tables.litPos;
    resTables.atom14Mask = tables.atom14Mask;
    resTables.atom37Mask = tables.atom37Mask;
    resTables.atom14Group = tables.atom14Group;
    resTables.atom37To14 = tables.atom37To14;
    resTables.aatype = aatype + (size_t)b * L;

    g::af2::StructureModule smBwd = make_sm_for_pass(ckpt.sm, tape.dropout, tape.drop_seed,
                                                     3ull + 17ull * (uint64_t)b, tape.drop_seed_dev_ptr);
    g::af2::smBackward(smBwd, tape.smRuns[b], seq_mask, resTables,
                       /*dtraj=*/nullptr, /*dactLast=*/dact, /*dunAll=*/nullptr, /*danglesAll=*/nullptr,
                       /*dpos14=*/nullptr, /*dpos37=*/g_atom37 + (size_t)b * L * 111, /*dframes=*/nullptr,
                       dsingle, dzB);

    ckpt.heads.single.backward(msaOutB, dsingle, dmB, L, true);
  }

  // 2. Batched 48-block Evoformer frozen-weight backward (1 fused pass across all B trajectories!).
  g::setBf16(use_bf16);
  tape.mainWork.backward(tape.mainMsaMask, tape.pairMask, dm, dz);

  // 3. Batched 4-block Extra-MSA pair backward.
  float* de = g::ARENA.zeros((size_t)B * E * L * 64);
  tape.extraWork.backward(tape.extraMask, tape.pairMask, de, dz);

  // 4. Template embedder backward + Embedder input backward per trajectory.
  for (int b = 0; b < B; ++b) {
    float* dmB = dm + (size_t)b * nEff * L * 256;
    float* dzB = dz + (size_t)b * pairs * 128;
    if (ckpt.meta.has_templates && T > 0) {
      float* dzBeforeTmpl = g::cloneR(dzB, pairs * 128);
      g::af2::templatesBackward(ckpt.tmpl, tape.tmplPairFeats, tape.tmplSaves[b],
                                tape.pairBeforeTmpl + (size_t)b * pairs * 128,
                                tape.pairMask, dzB, dzBeforeTmpl);
      dzB = dzBeforeTmpl;
    }

    g::af2::EmbedInputs embIn{};
    embIn.L = L; embIn.N = N; embIn.E = E;
    embIn.msaFeat = msa_feat + (size_t)b * N * L * 49;
    embIn.aatype = aatype + (size_t)b * L;
    embIn.targetFeat = target_feat + (size_t)b * L * 21;
    g::af2::embedBackwardInputs(ckpt.emb, embIn, dmB, dzB,
                                out_d_msa_feat + (size_t)b * N * L * 49,
                                out_d_target_feat + (size_t)b * L * 21);
  }
}

void release_design_workspace_locked(DesignTape& tape) {
  tape.valid = false;
  tape.pending_fwd_count = 0;
  tape.host_tape_model_id = -1;
  tape.host_tape_dropout = false;
  tape.drop_seed_dev_ptr = nullptr;
  tape.clear_graphs();
  tape.staging.release();
  tape.extraWork.releaseBuffers();
  tape.mainWork.releaseBuffers();
  g::ARENA.unmapPhysical();
  tape.has_shape = false;
  tape.latched_keep_bytes = 0;
  tape.last_kept_blocks = 0;
  tape.last_graded_blocks = 0;
  tape.last_total_blocks = 0;
  trim_default_cuda_mempool();
}

RematPolicy ensure_shape_and_stacks_locked(
    DesignTape& tape,
    const ResidentCheckpoint& ckpt,
    int B, int L, int N, int T, int RF,
    bool use_bf16, bool bf16_res, bool want_whole_graph) {
  const int E = 1;
  const int nEff = N + (ckpt.meta.has_templates ? T : 0);
  const size_t nMain = (size_t)ckpt.meta.n_main_blocks;

  const char* carry_env = std::getenv("BC2_BF16_CARRY");
  const bool explicit_carry = (carry_env != nullptr && carry_env[0] != '\0');
  const bool explicit_carry_val =
      use_bf16 && explicit_carry && (carry_env[0] == '1' || carry_env[0] == 't' || carry_env[0] == 'T');

  const char* remat_env = std::getenv("BC2_SUB_REMAT");
  const bool explicit_remat = (remat_env != nullptr && remat_env[0] != '\0');
  const bool explicit_remat_val =
      explicit_remat && (remat_env[0] == '1' || remat_env[0] == 't' || remat_env[0] == 'T');

  const char* stride_env = std::getenv("BC2_CKPT_STRIDE");
  const bool explicit_stride = (stride_env != nullptr && stride_env[0] != '\0');
  size_t explicit_stride_val = 1;
  if (explicit_stride) {
    char* end = nullptr;
    unsigned long long v = std::strtoull(stride_env, &end, 10);
    if (end && end != stride_env && v >= 1) explicit_stride_val = std::min((size_t)v, nMain);
  }

  if (tape.has_shape) {
    const ShapeKey& cur = tape.active_shape;
    const bool base_matches =
        cur.B == B && cur.L == L && cur.N == N && cur.T == T && cur.RF == RF && cur.use_bf16 == use_bf16 &&
        cur.bf16_res == bf16_res && cur.is_multimer == ckpt.meta.is_multimer &&
        cur.has_templates == ckpt.meta.has_templates && cur.has_pae == ckpt.meta.has_pae;
    if (base_matches && (!explicit_carry || cur.bf16_carry == explicit_carry_val) &&
        (!explicit_remat || cur.sub_remat == explicit_remat_val) &&
        (!explicit_stride || cur.ckpt_stride == explicit_stride_val)) {
      return RematPolicy{cur.bf16_carry, cur.sub_remat, cur.ckpt_stride, cur.use_staging};
    }
  }

  release_design_workspace_locked(tape);

  bool bf16_carry = explicit_carry_val;
  bool sub_remat = explicit_remat_val;
  size_t ckpt_stride = explicit_stride ? explicit_stride_val : 1;

  if (env_flag_enabled("BC2_AUTO_LOW_VRAM", true)) {
    size_t fr = 0, tot = 0;
    if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
      const size_t nm = (size_t)B * (size_t)nEff * (size_t)L * 256ull;
      const size_t np = (size_t)B * (size_t)L * (size_t)L * 128ull;
      const size_t ne = (size_t)B * (size_t)E * (size_t)L * 64ull;
      const size_t extra_bytes_fp32 = (size_t)(ckpt.meta.n_extra_blocks + 1) * (ne + np) * sizeof(float);
      const size_t extra_bytes_bf16 = 2 * (ne + np) * sizeof(float) +
                                      (size_t)ckpt.meta.n_extra_blocks * (ne + np) * 2ull;
      auto stack_bytes_for = [&](bool bc, size_t st) -> size_t {
        const size_t ex = bc ? extra_bytes_bf16 : extra_bytes_fp32;
        if (st > 1) {
          const size_t slots = (nMain + st - 1) / st + st;
          return ex + (bc ? (2 * (nm + np) * sizeof(float) + slots * (nm + np) * 2ull)
                          : ((slots + 1) * (nm + np) * sizeof(float)));
        }
        return ex + (bc ? (2 * (nm + np) * sizeof(float) + nMain * (nm + np) * 2ull)
                        : ((nMain + 1) * (nm + np) * sizeof(float)));
      };

      const size_t full_ws = estimate_working_set_bytes(L, false, B);
      const size_t sub_ws = estimate_working_set_bytes(L, true, B);
      const bool fits_tier0 = stack_bytes_for(bf16_carry, ckpt_stride) + full_ws <= fr;
      if (!fits_tier0 && !explicit_remat) {
        sub_remat = true;
      }
      const bool fits_tier1 = stack_bytes_for(bf16_carry, ckpt_stride) + (sub_remat ? sub_ws : full_ws) <= fr;
      if (!fits_tier1 && !explicit_carry && use_bf16) {
        bf16_carry = true;
        if (!explicit_remat) sub_remat = true;
      }
      const bool fits_tier2 = stack_bytes_for(bf16_carry, ckpt_stride) + (sub_remat ? sub_ws : full_ws) <= fr;
      if (!fits_tier2 && !explicit_stride) {
        if (!explicit_remat) sub_remat = true;
        ckpt_stride = 6;
        if (stack_bytes_for(bf16_carry, ckpt_stride) + sub_ws > fr) {
          ckpt_stride = 8;
        }
      }
    }
  }
  if (ckpt_stride > 1 && !explicit_remat) {
    sub_remat = true;
  }

  const bool use_staging = want_whole_graph && ((size_t)B * (size_t)L * (size_t)L < (size_t)768 * 768) && (ckpt_stride == 1);

  const ShapeKey sk{B, L, N, T, RF, use_bf16, bf16_res, bf16_carry, sub_remat, ckpt_stride, use_staging,
                    ckpt.meta.is_multimer, ckpt.meta.has_templates, ckpt.meta.has_pae};
  tape.active_shape = sk;
  tape.has_shape = true;
  if (use_staging) {
    tape.staging.ensure(B, L, N, T, RF);
  }
  tape.extraWork.blocks = ckpt.extraStack.blocks;
  tape.extraWork.bf16Carry = bf16_carry;
  tape.extraWork.subRemat = sub_remat;
  tape.extraWork.ckptStride = 1;
  tape.mainWork.blocks = ckpt.mainStack.blocks;
  tape.mainWork.bf16Carry = bf16_carry;
  tape.mainWork.subRemat = sub_remat;
  tape.mainWork.ckptStride = ckpt_stride;
  g::setBf16(use_bf16);
  tape.extraWork.prepare(E, L, B);
  tape.mainWork.prepare(nEff, L, B);
  tape.latched_keep_bytes = resolve_keep_budget(tape.mainWork, L, sub_remat, ckpt_stride, B);
  return RematPolicy{bf16_carry, sub_remat, ckpt_stride, use_staging};
}

ffi::Error bc2_design_fwd_common_locked(
    cudaStream_t stream,
    const float* target_feat_ptr,
    const float* msa_feat_ptr,
    const int* aatype_ptr,
    const int* residue_index_ptr,
    const int* offset_ptr,
    const int* asym_id_ptr,
    const int* entity_id_ptr,
    const int* sym_id_ptr,
    const float* seq_mask_ptr,
    const float* msa_mask_ptr,
    const int* template_aatype_ptr,
    const float* template_pos_ptr,
    const float* template_mask_ptr,
    const float* template_1d_feat_ptr,
    const float* template_1d_mask_ptr,
    const int32_t* drop_seed_ptr,
    int B, int L, int N, int T, int RF,
    int32_t model_id,
    int32_t num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    float* out_atom37_ptr,
    float* out_atom37_mask_ptr,
    float* out_plddt_ptr,
    float* out_pae_ptr,
    float* out_distogram_ptr,
    float* out_exp_res_ptr,
    float* out_prev_row_ptr,
    float* out_prev_pair_ptr,
    float* out_prev_pos_ptr,
    int32_t* out_tape_id_ptr) {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);

  ResidentCheckpoint* ckpt = pool.impl()->get_by_id_locked(model_id);
  if (!ckpt) {
    return ffi::Error::InvalidArgument("Invalid model_id passed to bc2_af2_design_fwd");
  }
  if (!pool.impl()->tables.ready) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                      "Residue geometry tables not initialized in BC2WeightPool");
  }
  const int Teff = ckpt->meta.has_templates ? T : 0;
  const int RFeff = ckpt->meta.has_templates ? RF : 1;
  const size_t pairs = (size_t)L * L;
  const size_t bL = (size_t)B * L;
  const size_t bPairs = (size_t)B * pairs;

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

  g::STREAM = stream;
  g::init();
  ensure_growable_arena_locked();
  g::setStream(stream);
  const bool det_mode = env_flag_enabled("BC2_DETERMINISTIC", false);
  g::setDeterministic(det_mode);

  const bool bf16_res = use_bf16 && env_flag_enabled("BC2_BF16_RES", false);
  const bool whole_graph_opt = env_flag_enabled("BC2_WHOLE_GRAPH", true) && (stream != nullptr);

  DesignTape& tape = global_design_tape();
  const RematPolicy rp = ensure_shape_and_stacks_locked(tape, *ckpt, B, L, N, Teff, RFeff, use_bf16, bf16_res, whole_graph_opt);
  const bool bf16_carry = rp.bf16_carry;
  const bool sub_remat = rp.sub_remat;
  const size_t ckpt_stride = rp.ckpt_stride;

  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (stream != nullptr) cudaStreamIsCapturing(stream, &cap_st);
  const bool can_whole_graph = whole_graph_opt && rp.use_staging && (cap_st == cudaStreamCaptureStatusNone);

  const int cueq_mode_now = g::cueq::activeModeFor(L, det_mode);
  const char* fopm_env = std::getenv("BC2_FACTORED_OPM");
  const bool factored_opm_now = !(fopm_env && fopm_env[0] == '0' && fopm_env[1] == '\0');
  const GraphKey gkey{model_id, B, L, N, Teff, RFeff, num_recycle, use_bf16, mask_template_interchain,
                      dropout, bf16_res, bf16_carry, sub_remat, cueq_mode_now, factored_opm_now, det_mode, ckpt_stride};
  CachedGraphPair& gpair = tape.graphs[gkey];

  auto copy_inputs_to_staging = [&]() {
    DesignStaging& st = tape.staging;
    cudaMemcpyAsync(st.target_feat, target_feat_ptr, bL * 21 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.msa_feat, msa_feat_ptr, bL * N * 49 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.aatype, aatype_ptr, bL * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.residue_index, residue_index_ptr, (size_t)L * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.offset, offset_ptr, pairs * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.asym_id, asym_id_ptr, (size_t)L * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.entity_id, entity_id_ptr, (size_t)L * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.sym_id, sym_id_ptr, (size_t)L * sizeof(int), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.seq_mask, seq_mask_ptr, (size_t)L * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.msa_mask, msa_mask_ptr, (size_t)N * L * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    if (Teff > 0) {
      cudaMemcpyAsync(st.template_aatype, template_aatype_ptr, (size_t)Teff * L * sizeof(int), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(st.template_pos, template_pos_ptr, (size_t)Teff * L * 111 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(st.template_mask, template_mask_ptr, (size_t)Teff * L * 37 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(st.template_1d_feat, template_1d_feat_ptr, (size_t)Teff * L * RFeff * sizeof(float), cudaMemcpyDeviceToDevice, stream);
      cudaMemcpyAsync(st.template_1d_mask, template_1d_mask_ptr, (size_t)Teff * L * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    }
    if (dropout) {
      unpackI32PairToU64K<<<1, 1, 0, stream>>>(st.drop_seed_u64, drop_seed_ptr);
    }
  };

  auto copy_outputs_from_staging = [&]() {
    DesignStaging& st = tape.staging;
    cudaMemcpyAsync(out_atom37_ptr, st.out_atom37, bL * 111 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_atom37_mask_ptr, st.out_atom37_mask, bL * 37 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_plddt_ptr, st.out_plddt, bL * 50 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_pae_ptr, st.out_pae, bPairs * 64 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_distogram_ptr, st.out_distogram, bPairs * 64 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_exp_res_ptr, st.out_exp_res, bL * 37 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_prev_row_ptr, st.out_prev_row, bL * 256 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_prev_pair_ptr, st.out_prev_pair, bPairs * 128 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_prev_pos_ptr, st.out_prev_pos, bL * 111 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  };

  bool used_whole_graph = false;
  // Only replay fwd_exec when its matched bwd_exec already exists (otherwise host ARENA/keep metadata
  // was reset by a prior backward and would be stale for a subsequent host-executed backward capture).
  if (can_whole_graph && gpair.fwd_exec != nullptr && gpair.bwd_exec == nullptr && gpair.warmed_bwd) {
    cudaGraphExecDestroy(gpair.fwd_exec);
    gpair.fwd_exec = nullptr;
  }
  const bool can_replay_fwd_graph = can_whole_graph && gpair.fwd_exec != nullptr && gpair.bwd_exec != nullptr;
  if (can_replay_fwd_graph) {
    copy_inputs_to_staging();
    cudaError_t lerr = cudaGraphLaunch(gpair.fwd_exec, stream);
    if (lerr != cudaSuccess) {
      return ffi::Error::Internal(std::string("cudaGraphLaunch(design_fwd) failed: ") + cudaGetErrorString(lerr));
    }
    copy_outputs_from_staging();
    tape.graph_stats.fwd_launches += 1;
    tape.valid = true;
    tape.B = B;
    tape.L = L;
    tape.N = N;
    tape.T = Teff;
    tape.use_bf16 = use_bf16;
    tape.mask_template_interchain = mask_template_interchain;
    tape.dropout = dropout;
    tape.drop_seed = 0;
    tape.drop_seed_dev_ptr = dropout ? tape.staging.drop_seed_u64 : nullptr;
    tape.bf16_res = bf16_res;
    tape.bf16_carry = bf16_carry;
    tape.sub_remat = sub_remat;
    tape.ckpt_stride = ckpt_stride;
    used_whole_graph = true;
  } else if (can_whole_graph && gpair.warmed_fwd && gpair.fwd_exec == nullptr) {
    DesignStaging& st = tape.staging;
    copy_inputs_to_staging();
    const uint64_t* dev_seed = dropout ? st.drop_seed_u64 : nullptr;
    cudaError_t berr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (berr == cudaSuccess) {
      run_design_fwd_body_locked(
          tape, *ckpt, pool.impl()->tables, stream,
          st.target_feat, st.msa_feat, st.aatype, st.residue_index, st.offset, st.asym_id,
          st.entity_id, st.sym_id, st.seq_mask, st.msa_mask, st.template_aatype, st.template_pos,
          st.template_mask, st.template_1d_feat, st.template_1d_mask,
          B, L, N, Teff, num_recycle, use_bf16, mask_template_interchain, dropout, 0ull, bf16_res, bf16_carry,
          sub_remat, ckpt_stride, tape.latched_keep_bytes,
          st.out_atom37, st.out_atom37_mask, st.out_plddt, st.out_pae, st.out_distogram, st.out_exp_res,
          st.out_prev_row, st.out_prev_pair, st.out_prev_pos, dev_seed);
      tape.host_tape_model_id = model_id;
      tape.host_tape_dropout = dropout;
      cudaGraph_t graph = nullptr;
      cudaError_t eerr = cudaStreamEndCapture(stream, &graph);
      if (eerr == cudaSuccess && graph != nullptr) {
        cudaError_t ierr = cudaGraphInstantiate(&gpair.fwd_exec, graph, 0);
        cudaGraphDestroy(graph);
        if (ierr == cudaSuccess && gpair.fwd_exec != nullptr) {
          cudaError_t lerr = cudaGraphLaunch(gpair.fwd_exec, stream);
          if (lerr != cudaSuccess) {
            return ffi::Error::Internal(std::string("cudaGraphLaunch(design_fwd first) failed: ") + cudaGetErrorString(lerr));
          }
          copy_outputs_from_staging();
          tape.graph_stats.fwd_captures += 1;
          tape.graph_stats.fwd_launches += 1;
          used_whole_graph = true;
        } else {
          (void)cudaGetLastError();
        }
      } else {
        (void)cudaGetLastError();
      }
    } else {
      (void)cudaGetLastError();
    }
    if (!used_whole_graph) {
      run_design_fwd_body_locked(
          tape, *ckpt, pool.impl()->tables, stream,
          target_feat_ptr, msa_feat_ptr, aatype_ptr, residue_index_ptr,
          offset_ptr, asym_id_ptr, entity_id_ptr, sym_id_ptr,
          seq_mask_ptr, msa_mask_ptr, template_aatype_ptr,
          template_pos_ptr, template_mask_ptr, template_1d_feat_ptr,
          template_1d_mask_ptr,
          B, L, N, Teff, num_recycle, use_bf16, mask_template_interchain, dropout, 0ull, bf16_res, bf16_carry,
          sub_remat, ckpt_stride, tape.latched_keep_bytes,
          out_atom37_ptr, out_atom37_mask_ptr, out_plddt_ptr,
          out_pae_ptr, out_distogram_ptr, out_exp_res_ptr,
          out_prev_row_ptr, out_prev_pair_ptr, out_prev_pos_ptr, dev_seed);
      tape.host_tape_model_id = model_id;
      tape.host_tape_dropout = dropout;
    }
  } else {
    uint64_t* dev_seed = nullptr;
    if (dropout) {
      dev_seed = can_whole_graph ? tape.staging.drop_seed_u64 : tape.ensure_drop_seed_scratch();
      unpackI32PairToU64K<<<1, 1, 0, stream>>>(dev_seed, drop_seed_ptr);
    }
    run_design_fwd_body_locked(
        tape, *ckpt, pool.impl()->tables, stream,
        target_feat_ptr, msa_feat_ptr, aatype_ptr, residue_index_ptr,
        offset_ptr, asym_id_ptr, entity_id_ptr, sym_id_ptr,
        seq_mask_ptr, msa_mask_ptr, template_aatype_ptr,
        template_pos_ptr, template_mask_ptr, template_1d_feat_ptr,
        template_1d_mask_ptr,
        B, L, N, Teff, num_recycle, use_bf16, mask_template_interchain, dropout, 0ull, bf16_res, bf16_carry,
        sub_remat, ckpt_stride, tape.latched_keep_bytes,
        out_atom37_ptr, out_atom37_mask_ptr, out_plddt_ptr,
        out_pae_ptr, out_distogram_ptr, out_exp_res_ptr,
        out_prev_row_ptr, out_prev_pair_ptr, out_prev_pos_ptr, dev_seed);
    tape.host_tape_model_id = model_id;
    tape.host_tape_dropout = dropout;
    if (can_whole_graph) {
      gpair.warmed_fwd = true;
    }
  }

  const uint64_t tid = (uint64_t)g_next_tape_id.fetch_add(1, std::memory_order_relaxed);
  tape.tape_id = (int64_t)tid;
  tape.model_id = model_id;
  tape.pending_fwd_count += 1;
  tape.last_graph_key = gkey;
  tape.last_used_whole_graph = used_whole_graph;

  writeInt32PairK<<<1, 1, 0, stream>>>(
      out_tape_id_ptr, (int32_t)(tid & 0xffffffffull), (int32_t)(tid >> 32));

  cudaEventRecord(pool.impl()->last_done_event, stream);
  pool.impl()->last_stream = stream;

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("CUDA error in bc2_af2_design_fwd: ") + cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

ffi::Error bc2_design_bwd_common_locked(
    cudaStream_t stream,
    const float* target_feat_ptr,
    const float* msa_feat_ptr,
    const int* aatype_ptr,
    const int* residue_index_ptr,
    const int* offset_ptr,
    const int* asym_id_ptr,
    const int* entity_id_ptr,
    const int* sym_id_ptr,
    const float* seq_mask_ptr,
    const float* msa_mask_ptr,
    const int* template_aatype_ptr,
    const float* template_pos_ptr,
    const float* template_mask_ptr,
    const float* template_1d_feat_ptr,
    const float* template_1d_mask_ptr,
    const float* prev_row_ptr,
    const float* prev_pair_ptr,
    const float* prev_pos_ptr,
    const int32_t* drop_seed_ptr,
    const int32_t* tape_id_ptr,
    const float* g_atom37_ptr,
    const float* g_plddt_ptr,
    const float* g_pae_ptr,
    const float* g_distogram_ptr,
    const float* g_exp_res_ptr,
    int B, int L, int N, int T, int RF,
    int32_t model_id,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    float* out_d_target_feat_ptr,
    float* out_d_msa_feat_ptr) {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);

  ResidentCheckpoint* ckpt = pool.impl()->get_by_id_locked(model_id);
  if (!ckpt) {
    return ffi::Error::InvalidArgument("Invalid model_id passed to bc2_af2_design_bwd");
  }
  if (!pool.impl()->tables.ready) {
    return ffi::Error(ffi::ErrorCode::kFailedPrecondition,
                      "Residue geometry tables not initialized in BC2WeightPool");
  }
  const int Teff = ckpt->meta.has_templates ? T : 0;
  const int RFeff = ckpt->meta.has_templates ? RF : 1;
  const size_t pairs = (size_t)L * L;
  const size_t bL = (size_t)B * L;
  const size_t bPairs = (size_t)B * pairs;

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

  g::STREAM = stream;
  g::init();
  ensure_growable_arena_locked();
  g::setStream(stream);
  g::setDeterministic(env_flag_enabled("BC2_DETERMINISTIC", false));

  const bool bf16_res = use_bf16 && env_flag_enabled("BC2_BF16_RES", false);
  const bool whole_graph_opt = env_flag_enabled("BC2_WHOLE_GRAPH", true) && (stream != nullptr);

  DesignTape& tape = global_design_tape();
  const RematPolicy rp = ensure_shape_and_stacks_locked(tape, *ckpt, B, L, N, Teff, RFeff, use_bf16, bf16_res, whole_graph_opt);
  const bool bf16_carry = rp.bf16_carry;
  const bool sub_remat = rp.sub_remat;
  const size_t ckpt_stride = rp.ckpt_stride;

  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  if (stream != nullptr) cudaStreamIsCapturing(stream, &cap_st);
  const bool can_whole_graph = whole_graph_opt && rp.use_staging && (cap_st == cudaStreamCaptureStatusNone);

  const bool meta_matches =
      tape.valid && tape.model_id == model_id && tape.B == B && tape.L == L && tape.N == N && tape.T == Teff &&
      tape.use_bf16 == use_bf16 && tape.mask_template_interchain == mask_template_interchain &&
      tape.dropout == dropout && tape.bf16_res == bf16_res && tape.bf16_carry == bf16_carry &&
      tape.sub_remat == sub_remat && tape.ckpt_stride == ckpt_stride;

  const bool single_state_live = meta_matches && (tape.pending_fwd_count == 1);
  bool tape_ready = single_state_live;
  if (!tape_ready && meta_matches) {
    int64_t req_tape_id = (int64_t)read_u64_from_i32_pair(tape_id_ptr, stream);
    tape_ready = (tape.tape_id == req_tape_id);
  }

  auto copy_cotangents_to_staging = [&]() {
    DesignStaging& st = tape.staging;
    cudaMemcpyAsync(st.g_atom37, g_atom37_ptr, bL * 111 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.g_plddt, g_plddt_ptr, bL * 50 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.g_pae, g_pae_ptr, bPairs * 64 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.g_distogram, g_distogram_ptr, bPairs * 64 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(st.g_exp_res, g_exp_res_ptr, bL * 37 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  };

  auto copy_grads_from_staging = [&]() {
    DesignStaging& st = tape.staging;
    cudaMemcpyAsync(out_d_target_feat_ptr, st.out_d_target_feat, bL * 21 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(out_d_msa_feat_ptr, st.out_d_msa_feat, bL * N * 49 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  };

  bool ran_whole_graph_bwd = false;
  if (can_whole_graph && tape_ready && tape.last_used_whole_graph) {
    auto it = tape.graphs.find(tape.last_graph_key);
    if (it != tape.graphs.end()) {
      CachedGraphPair& gpair = it->second;
      if (gpair.bwd_exec != nullptr) {
        copy_cotangents_to_staging();
        if (dropout) {
          unpackI32PairToU64K<<<1, 1, 0, stream>>>(tape.staging.drop_seed_u64, drop_seed_ptr);
        }
        cudaError_t lerr = cudaGraphLaunch(gpair.bwd_exec, stream);
        if (lerr != cudaSuccess) {
          return ffi::Error::Internal(std::string("cudaGraphLaunch(design_bwd) failed: ") + cudaGetErrorString(lerr));
        }
        copy_grads_from_staging();
        tape.graph_stats.bwd_launches += 1;
        ran_whole_graph_bwd = true;
      } else if (gpair.warmed_bwd && tape.host_tape_model_id == model_id && tape.host_tape_dropout == dropout) {
        DesignStaging& st = tape.staging;
        copy_cotangents_to_staging();
        if (dropout) {
          unpackI32PairToU64K<<<1, 1, 0, stream>>>(st.drop_seed_u64, drop_seed_ptr);
        }
        cudaError_t berr = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (berr == cudaSuccess) {
          run_design_bwd_body_locked(
              tape, *ckpt, pool.impl()->tables, stream,
              st.target_feat, st.msa_feat, st.aatype, st.seq_mask,
              st.g_atom37, st.g_plddt, st.g_pae, st.g_distogram, st.g_exp_res,
              B, L, N, Teff, use_bf16, st.out_d_target_feat, st.out_d_msa_feat);
          cudaGraph_t graph = nullptr;
          cudaError_t eerr = cudaStreamEndCapture(stream, &graph);
          if (eerr == cudaSuccess && graph != nullptr) {
            cudaError_t ierr = cudaGraphInstantiate(&gpair.bwd_exec, graph, 0);
            cudaGraphDestroy(graph);
            if (ierr == cudaSuccess && gpair.bwd_exec != nullptr) {
              cudaError_t lerr = cudaGraphLaunch(gpair.bwd_exec, stream);
              if (lerr != cudaSuccess) {
                return ffi::Error::Internal(std::string("cudaGraphLaunch(design_bwd first) failed: ") + cudaGetErrorString(lerr));
              }
              copy_grads_from_staging();
              tape.graph_stats.bwd_captures += 1;
              tape.graph_stats.bwd_launches += 1;
              ran_whole_graph_bwd = true;
            } else {
              (void)cudaGetLastError();
            }
          } else {
            (void)cudaGetLastError();
          }
        } else {
          (void)cudaGetLastError();
        }
      }
    }
  }

  if (!ran_whole_graph_bwd) {
    if (!tape_ready) {
      uint64_t* dev_seed = nullptr;
      if (dropout) {
        dev_seed = tape.ensure_drop_seed_scratch();
        unpackI32PairToU64K<<<1, 1, 0, stream>>>(dev_seed, drop_seed_ptr);
      }
      run_differentiable_pass_locked(
          tape, *ckpt, pool.impl()->tables, stream,
          target_feat_ptr, msa_feat_ptr, aatype_ptr, residue_index_ptr,
          offset_ptr, asym_id_ptr, entity_id_ptr, sym_id_ptr,
          seq_mask_ptr, msa_mask_ptr, template_aatype_ptr,
          template_pos_ptr, template_mask_ptr, template_1d_feat_ptr,
          template_1d_mask_ptr, prev_row_ptr, prev_pair_ptr,
          prev_pos_ptr, B, L, N, Teff, use_bf16, mask_template_interchain, dropout, 0ull,
          bf16_res, bf16_carry, sub_remat, ckpt_stride, tape.latched_keep_bytes, dev_seed);
      tape.host_tape_model_id = model_id;
      tape.host_tape_dropout = dropout;
    }

    run_design_bwd_body_locked(
        tape, *ckpt, pool.impl()->tables, stream,
        target_feat_ptr, msa_feat_ptr, aatype_ptr, seq_mask_ptr,
        g_atom37_ptr, g_plddt_ptr, g_pae_ptr, g_distogram_ptr,
        g_exp_res_ptr, B, L, N, Teff, use_bf16,
        out_d_target_feat_ptr, out_d_msa_feat_ptr);

    if (can_whole_graph && tape_ready) {
      auto it = tape.graphs.find(tape.last_graph_key);
      if (it != tape.graphs.end()) {
        it->second.warmed_bwd = true;
      }
    }
  }

  tape.valid = false;
  if (tape.pending_fwd_count > 0) tape.pending_fwd_count -= 1;
  g::ARENA.reset();

  cudaEventRecord(pool.impl()->last_done_event, stream);
  pool.impl()->last_stream = stream;

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    return ffi::Error::Internal(std::string("CUDA error in bc2_af2_design_bwd: ") + cudaGetErrorString(err));
  }
  return ffi::Error::Success();
}

ffi::Error bc2_design_fwd_impl(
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
    ffi::BufferR1<ffi::S32> drop_seed_buf,      // [2]
    int32_t model_id,
    int32_t num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR3<ffi::F32> out_atom37,
    ffi::ResultBufferR2<ffi::F32> out_atom37_mask,
    ffi::ResultBufferR2<ffi::F32> out_plddt,
    ffi::ResultBufferR3<ffi::F32> out_pae,
    ffi::ResultBufferR3<ffi::F32> out_distogram,
    ffi::ResultBufferR2<ffi::F32> out_exp_res,
    ffi::ResultBufferR2<ffi::F32> out_prev_row,
    ffi::ResultBufferR3<ffi::F32> out_prev_pair,
    ffi::ResultBufferR3<ffi::F32> out_prev_pos,
    ffi::ResultBufferR1<ffi::S32> out_tape_id) {
  const int L = (int)target_feat.dimensions()[0];
  const int N = (int)msa_feat.dimensions()[0];
  const int T = (int)template_aatype.dimensions()[0];
  const int RF = (int)template_1d_feat.dimensions()[2];
  if ((int)target_feat.dimensions()[1] != 21 || (int)msa_feat.dimensions()[1] != L ||
      (int)msa_feat.dimensions()[2] != 49) {
    return ffi::Error::InvalidArgument("Unexpected target_feat or msa_feat dimensions");
  }
  return bc2_design_fwd_common_locked(
      stream,
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      drop_seed_buf.typed_data(),
      /*B=*/1, L, N, T, RF, model_id, num_recycle, use_bf16, mask_template_interchain, dropout,
      out_atom37->typed_data(), out_atom37_mask->typed_data(), out_plddt->typed_data(),
      out_pae->typed_data(), out_distogram->typed_data(), out_exp_res->typed_data(),
      out_prev_row->typed_data(), out_prev_pair->typed_data(), out_prev_pos->typed_data(),
      out_tape_id->typed_data());
}

ffi::Error bc2_design_bwd_impl(
    cudaStream_t stream,
    ffi::BufferR2<ffi::F32> target_feat,
    ffi::BufferR3<ffi::F32> msa_feat,
    ffi::BufferR1<ffi::S32> aatype,
    ffi::BufferR1<ffi::S32> residue_index,
    ffi::BufferR2<ffi::S32> offset,
    ffi::BufferR1<ffi::S32> asym_id,
    ffi::BufferR1<ffi::S32> entity_id,
    ffi::BufferR1<ffi::S32> sym_id,
    ffi::BufferR1<ffi::F32> seq_mask,
    ffi::BufferR2<ffi::F32> msa_mask,
    ffi::BufferR2<ffi::S32> template_aatype,
    ffi::BufferR4<ffi::F32> template_pos,
    ffi::BufferR3<ffi::F32> template_mask,
    ffi::BufferR3<ffi::F32> template_1d_feat,
    ffi::BufferR2<ffi::F32> template_1d_mask,
    ffi::BufferR2<ffi::F32> prev_row,
    ffi::BufferR3<ffi::F32> prev_pair,
    ffi::BufferR3<ffi::F32> prev_pos,
    ffi::BufferR1<ffi::S32> drop_seed_buf,
    ffi::BufferR1<ffi::S32> tape_id_buf,
    ffi::BufferR3<ffi::F32> g_atom37,
    ffi::BufferR2<ffi::F32> g_plddt,
    ffi::BufferR3<ffi::F32> g_pae,
    ffi::BufferR3<ffi::F32> g_distogram,
    ffi::BufferR2<ffi::F32> g_exp_res,
    int32_t model_id,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR2<ffi::F32> out_d_target_feat,
    ffi::ResultBufferR3<ffi::F32> out_d_msa_feat) {
  const int L = (int)target_feat.dimensions()[0];
  const int N = (int)msa_feat.dimensions()[0];
  const int T = (int)template_aatype.dimensions()[0];
  const int RF = (int)template_1d_feat.dimensions()[2];
  return bc2_design_bwd_common_locked(
      stream,
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      prev_row.typed_data(), prev_pair.typed_data(), prev_pos.typed_data(),
      drop_seed_buf.typed_data(), tape_id_buf.typed_data(),
      g_atom37.typed_data(), g_plddt.typed_data(), g_pae.typed_data(),
      g_distogram.typed_data(), g_exp_res.typed_data(),
      /*B=*/1, L, N, T, RF, model_id, use_bf16, mask_template_interchain, dropout,
      out_d_target_feat->typed_data(), out_d_msa_feat->typed_data());
}

ffi::Error bc2_design_fwd_batched_impl(
    cudaStream_t stream,
    ffi::BufferR3<ffi::F32> target_feat,        // [B, L, 21]
    ffi::BufferR4<ffi::F32> msa_feat,           // [B, N, L, 49]
    ffi::BufferR2<ffi::S32> aatype,             // [B, L]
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
    ffi::BufferR1<ffi::S32> drop_seed_buf,      // [2]
    int32_t model_id,
    int32_t num_recycle,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR4<ffi::F32> out_atom37,       // [B, L, 37, 3]
    ffi::ResultBufferR3<ffi::F32> out_atom37_mask,  // [B, L, 37]
    ffi::ResultBufferR3<ffi::F32> out_plddt,        // [B, L, 50]
    ffi::ResultBufferR4<ffi::F32> out_pae,          // [B, L, L, 64]
    ffi::ResultBufferR4<ffi::F32> out_distogram,    // [B, L, L, 64]
    ffi::ResultBufferR3<ffi::F32> out_exp_res,      // [B, L, 37]
    ffi::ResultBufferR3<ffi::F32> out_prev_row,     // [B, L, 256]
    ffi::ResultBufferR4<ffi::F32> out_prev_pair,    // [B, L, L, 128]
    ffi::ResultBufferR4<ffi::F32> out_prev_pos,     // [B, L, 37, 3]
    ffi::ResultBufferR1<ffi::S32> out_tape_id) {    // [2]
  const int B = (int)target_feat.dimensions()[0];
  const int L = (int)target_feat.dimensions()[1];
  const int N = (int)msa_feat.dimensions()[1];
  const int T = (int)template_aatype.dimensions()[0];
  const int RF = (int)template_1d_feat.dimensions()[2];
  if (B < 1 || (int)target_feat.dimensions()[2] != 21 || (int)msa_feat.dimensions()[0] != B ||
      (int)msa_feat.dimensions()[2] != L || (int)msa_feat.dimensions()[3] != 49 ||
      (int)aatype.dimensions()[0] != B || (int)aatype.dimensions()[1] != L) {
    return ffi::Error::InvalidArgument("Unexpected batched target_feat / msa_feat / aatype dimensions");
  }
  return bc2_design_fwd_common_locked(
      stream,
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      drop_seed_buf.typed_data(),
      B, L, N, T, RF, model_id, num_recycle, use_bf16, mask_template_interchain, dropout,
      out_atom37->typed_data(), out_atom37_mask->typed_data(), out_plddt->typed_data(),
      out_pae->typed_data(), out_distogram->typed_data(), out_exp_res->typed_data(),
      out_prev_row->typed_data(), out_prev_pair->typed_data(), out_prev_pos->typed_data(),
      out_tape_id->typed_data());
}

ffi::Error bc2_design_bwd_batched_impl(
    cudaStream_t stream,
    ffi::BufferR3<ffi::F32> target_feat,        // [B, L, 21]
    ffi::BufferR4<ffi::F32> msa_feat,           // [B, N, L, 49]
    ffi::BufferR2<ffi::S32> aatype,             // [B, L]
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
    ffi::BufferR3<ffi::F32> prev_row,           // [B, L, 256]
    ffi::BufferR4<ffi::F32> prev_pair,          // [B, L, L, 128]
    ffi::BufferR4<ffi::F32> prev_pos,           // [B, L, 37, 3]
    ffi::BufferR1<ffi::S32> drop_seed_buf,      // [2]
    ffi::BufferR1<ffi::S32> tape_id_buf,        // [2]
    ffi::BufferR4<ffi::F32> g_atom37,           // [B, L, 37, 3]
    ffi::BufferR3<ffi::F32> g_plddt,            // [B, L, 50]
    ffi::BufferR4<ffi::F32> g_pae,              // [B, L, L, 64]
    ffi::BufferR4<ffi::F32> g_distogram,        // [B, L, L, 64]
    ffi::BufferR3<ffi::F32> g_exp_res,          // [B, L, 37]
    int32_t model_id,
    bool use_bf16,
    bool mask_template_interchain,
    bool dropout,
    ffi::ResultBufferR3<ffi::F32> out_d_target_feat,  // [B, L, 21]
    ffi::ResultBufferR4<ffi::F32> out_d_msa_feat) {   // [B, N, L, 49]
  const int B = (int)target_feat.dimensions()[0];
  const int L = (int)target_feat.dimensions()[1];
  const int N = (int)msa_feat.dimensions()[1];
  const int T = (int)template_aatype.dimensions()[0];
  const int RF = (int)template_1d_feat.dimensions()[2];
  return bc2_design_bwd_common_locked(
      stream,
      target_feat.typed_data(), msa_feat.typed_data(), aatype.typed_data(),
      residue_index.typed_data(), offset.typed_data(), asym_id.typed_data(),
      entity_id.typed_data(), sym_id.typed_data(), seq_mask.typed_data(),
      msa_mask.typed_data(), template_aatype.typed_data(), template_pos.typed_data(),
      template_mask.typed_data(), template_1d_feat.typed_data(), template_1d_mask.typed_data(),
      prev_row.typed_data(), prev_pair.typed_data(), prev_pos.typed_data(),
      drop_seed_buf.typed_data(), tape_id_buf.typed_data(),
      g_atom37.typed_data(), g_plddt.typed_data(), g_pae.typed_data(),
      g_distogram.typed_data(), g_exp_res.typed_data(),
      B, L, N, T, RF, model_id, use_bf16, mask_template_interchain, dropout,
      out_d_target_feat->typed_data(), out_d_msa_feat->typed_data());
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_fwd_handler,
    bc2_design_fwd_impl,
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
        .Arg<ffi::BufferR1<ffi::S32>>()   // drop_seed
        .Attr<int32_t>("model_id")
        .Attr<int32_t>("num_recycle")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_atom37
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_atom37_mask
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_plddt
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_pae
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_distogram
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_exp_res
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_prev_row
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_prev_pair
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_prev_pos
        .Ret<ffi::BufferR1<ffi::S32>>()   // out_tape_id
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_bwd_handler,
    bc2_design_bwd_impl,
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
        .Arg<ffi::BufferR2<ffi::F32>>()   // prev_row
        .Arg<ffi::BufferR3<ffi::F32>>()   // prev_pair
        .Arg<ffi::BufferR3<ffi::F32>>()   // prev_pos
        .Arg<ffi::BufferR1<ffi::S32>>()   // drop_seed
        .Arg<ffi::BufferR1<ffi::S32>>()   // tape_id
        .Arg<ffi::BufferR3<ffi::F32>>()   // g_atom37
        .Arg<ffi::BufferR2<ffi::F32>>()   // g_plddt
        .Arg<ffi::BufferR3<ffi::F32>>()   // g_pae
        .Arg<ffi::BufferR3<ffi::F32>>()   // g_distogram
        .Arg<ffi::BufferR2<ffi::F32>>()   // g_exp_res
        .Attr<int32_t>("model_id")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR2<ffi::F32>>()   // out_d_target_feat
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_d_msa_feat
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_fwd_batched_handler,
    bc2_design_fwd_batched_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR3<ffi::F32>>()   // target_feat [B, L, 21]
        .Arg<ffi::BufferR4<ffi::F32>>()   // msa_feat [B, N, L, 49]
        .Arg<ffi::BufferR2<ffi::S32>>()   // aatype [B, L]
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
        .Arg<ffi::BufferR1<ffi::S32>>()   // drop_seed
        .Attr<int32_t>("model_id")
        .Attr<int32_t>("num_recycle")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR4<ffi::F32>>()   // out_atom37 [B, L, 37, 3]
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_atom37_mask [B, L, 37]
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_plddt [B, L, 50]
        .Ret<ffi::BufferR4<ffi::F32>>()   // out_pae [B, L, L, 64]
        .Ret<ffi::BufferR4<ffi::F32>>()   // out_distogram [B, L, L, 64]
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_exp_res [B, L, 37]
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_prev_row [B, L, 256]
        .Ret<ffi::BufferR4<ffi::F32>>()   // out_prev_pair [B, L, L, 128]
        .Ret<ffi::BufferR4<ffi::F32>>()   // out_prev_pos [B, L, 37, 3]
        .Ret<ffi::BufferR1<ffi::S32>>()   // out_tape_id [2]
);

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    bc2_af2_design_bwd_batched_handler,
    bc2_design_bwd_batched_impl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::BufferR3<ffi::F32>>()   // target_feat [B, L, 21]
        .Arg<ffi::BufferR4<ffi::F32>>()   // msa_feat [B, N, L, 49]
        .Arg<ffi::BufferR2<ffi::S32>>()   // aatype [B, L]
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
        .Arg<ffi::BufferR3<ffi::F32>>()   // prev_row [B, L, 256]
        .Arg<ffi::BufferR4<ffi::F32>>()   // prev_pair [B, L, L, 128]
        .Arg<ffi::BufferR4<ffi::F32>>()   // prev_pos [B, L, 37, 3]
        .Arg<ffi::BufferR1<ffi::S32>>()   // drop_seed
        .Arg<ffi::BufferR1<ffi::S32>>()   // tape_id
        .Arg<ffi::BufferR4<ffi::F32>>()   // g_atom37 [B, L, 37, 3]
        .Arg<ffi::BufferR3<ffi::F32>>()   // g_plddt [B, L, 50]
        .Arg<ffi::BufferR4<ffi::F32>>()   // g_pae [B, L, L, 64]
        .Arg<ffi::BufferR4<ffi::F32>>()   // g_distogram [B, L, L, 64]
        .Arg<ffi::BufferR3<ffi::F32>>()   // g_exp_res [B, L, 37]
        .Attr<int32_t>("model_id")
        .Attr<bool>("use_bf16")
        .Attr<bool>("mask_template_interchain")
        .Attr<bool>("dropout")
        .Ret<ffi::BufferR3<ffi::F32>>()   // out_d_target_feat [B, L, 21]
        .Ret<ffi::BufferR4<ffi::F32>>()   // out_d_msa_feat [B, N, L, 49]
);

}  // namespace

void invalidate_design_tape_locked() {
  DesignTape& tape = global_design_tape();
  tape.valid = false;
  tape.pending_fwd_count = 0;
  tape.last_used_whole_graph = false;
}

void reset_design_graphs_locked() {
  DesignTape& tape = global_design_tape();
  release_design_workspace_locked(tape);
}

void release_design_workspace() {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);
  DesignTape& tape = global_design_tape();
  release_design_workspace_locked(tape);
}

size_t design_workspace_bytes() {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);
  DesignTape& tape = global_design_tape();
  size_t total = g::ARENA.held();
  if (tape.has_shape) {
    total += tape.mainWork.inputBytes() + tape.mainWork.keep.held();
    total += tape.extraWork.inputBytes() + tape.extraWork.keep.held();
  }
  return total;
}

DesignGraphStats design_graph_stats() {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);
  return global_design_tape().graph_stats;
}

DesignMemoryStats design_memory_stats() {
  auto& pool = global_weight_pool();
  std::lock_guard<std::mutex> lock(pool.impl()->mu);
  const DesignTape& tape = global_design_tape();
  DesignMemoryStats st{};
  st.latched_keep_bytes = tape.latched_keep_bytes;
  st.arena_held_bytes = g::ARENA.held();
  if (tape.has_shape) {
    st.keep_held_bytes = tape.mainWork.keep.held() + tape.extraWork.keep.held();
    st.stack_input_bytes = tape.mainWork.inputBytes() + tape.extraWork.inputBytes();
    st.kept_blocks = tape.last_kept_blocks;
    st.graded_blocks = tape.last_graded_blocks;
    st.total_blocks = tape.last_total_blocks;
    st.ckpt_stride = tape.active_shape.ckpt_stride;
    st.sub_remat = tape.active_shape.sub_remat;
    st.bf16_carry = tape.active_shape.bf16_carry;
  }
  st.cueq_enabled = g::cueq::enabled();
  st.cueq_sm120 = g::cueq::sm120Ready();
  return st;
}

void cuda_mem_info(size_t& free_bytes, size_t& total_bytes) {
  free_bytes = 0;
  total_bytes = 0;
  (void)cudaMemGetInfo(&free_bytes, &total_bytes);
}

void* get_design_fwd_ffi_handler() {
  return reinterpret_cast<void*>(bc2_af2_design_fwd_handler);
}

void* get_design_bwd_ffi_handler() {
  return reinterpret_cast<void*>(bc2_af2_design_bwd_handler);
}

void* get_design_fwd_batched_ffi_handler() {
  return reinterpret_cast<void*>(bc2_af2_design_fwd_batched_handler);
}

void* get_design_bwd_batched_ffi_handler() {
  return reinterpret_cast<void*>(bc2_af2_design_bwd_batched_handler);
}

}  // namespace bc2
