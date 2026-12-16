// Single CUDA translation unit unifying Phase 2 (BC2ValPredictor) and Phase 3 (BC2DesignTrunk)
// so grad/flash.cuh and grad/af2.cuh templates compile once and share WeightPool/ARENA cleanly.
#include "bc2_val_predictor.cu"
#include "bc2_design_trunk.cu"
