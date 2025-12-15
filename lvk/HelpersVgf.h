/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <lvk/LVK.h>

namespace lvk {

class VgfModel final {
 public:
  struct TensorInfo {
    Format format = Format_Invalid;
    uint32_t rank = 0;
    int64_t dimensions[LVK_MAX_TENSOR_RANK] = {};
    bool matches(ldr::Span<const int64_t> dims) const;
    TensorDesc toTensorDesc(VkTensorUsageFlagsARM usage = VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM,
                            VkTensorTilingARM tiling = VK_TENSOR_TILING_OPTIMAL_ARM) const;
  };

  VgfModel() = default;
  ~VgfModel();
  VgfModel(const VgfModel&) = delete;
  VgfModel& operator=(const VgfModel&) = delete;
  VgfModel(VgfModel&& other) noexcept;
  VgfModel& operator=(VgfModel&& other) noexcept;

  bool load(const void* data, size_t size);
  bool isValid() const;

  const char* getEntryPoint() const;
  const void* getSpirv() const;
  size_t getSpirvSize() const;
  uint32_t getNumInputs() const;
  uint32_t getNumOutputs() const;
  const TensorInfo& getInput(uint32_t index) const;
  const TensorInfo& getOutput(uint32_t index) const;
  int32_t findInput(ldr::Span<const int64_t> dims) const;
  int32_t findOutput(ldr::Span<const int64_t> dims) const;
  ldr::Span<const DataGraphConstant> getConstants() const;

  [[nodiscard]] Holder<DataGraphPipelineHandle> createDataGraphPipeline(IContext& ctx,
                                                                        const char* debugName = nullptr,
                                                                        Result* outResult = nullptr) const;
  [[nodiscard]] Holder<DataGraphPipelineHandle> createDataGraphPipeline(IContext& ctx,
                                                                        ldr::Span<const TensorHandle> inputs,
                                                                        ldr::Span<const TensorHandle> outputs,
                                                                        const char* debugName = nullptr,
                                                                        Result* outResult = nullptr) const;

 private:
  struct VgfModelImpl* pimpl_ = nullptr;
};

// a tensor aliasing a new storage buffer of its size, which shaders reach through the buffer's device address
[[nodiscard]] Holder<TensorHandle> createTensorWithBuffer(IContext& ctx,
                                                          const TensorDesc& desc,
                                                          Holder<BufferHandle>& outBuffer,
                                                          const char* debugName = nullptr,
                                                          Result* outResult = nullptr);

// an M x N x K shape of subgroup-scope cooperative matrices computing A * B + C; all 0 without one
struct CooperativeMatrixShape {
  uint32_t m = 0;
  uint32_t n = 0;
  uint32_t k = 0;
  uint32_t minSubgroupSize = 0; // of the device, never smaller than m
  uint32_t maxSharedMemorySize = 0; // of a compute workgroup on the device
};

// the networks fall back on VK_KHR_cooperative_matrix where VK_ARM_data_graph is missing; M is never larger than the smallest
// subgroup, so that a subgroup's own invocations can fill the rows of a tile. Prefers the widest tile no wider than `maxN` (wider
// ones waste shared memory on narrow layers), else a square one. The component types are given as the formats of their scalars:
// `Format_R_I8`, `Format_R_I32`, `Format_R_F16` or `Format_R_F32`
[[nodiscard]] CooperativeMatrixShape getCooperativeMatrixShape(IContext& ctx, Format typeA, Format typeB, Format typeC, uint32_t maxN = 0);

enum { LVK_MAX_MLP_LAYERS = 16 };
enum { LVK_MLP_TABLE_SIZE = 256 };

enum MlpActivation : uint32_t {
  MlpActivation_ReLU = 1,
  MlpActivation_Sigmoid = 2, // through a TABLE of `LVK_MLP_TABLE_SIZE` int8 entries
};

// a layer of an int8 network: an int8 matrix into int32 and a per-channel TOSA RESCALE back to int8; the pointers point into the
// blob given to parseMlp()
struct MlpLayer {
  uint32_t numInputs = 0;
  uint32_t numOutputs = 0;
  MlpActivation activation = MlpActivation_ReLU;
  int32_t outputZeroPoint = 0;
  const int8_t* weights = nullptr; // OHWI, H = W = 1
  const int32_t* biases = nullptr;
  const int32_t* multipliers = nullptr;
  const int8_t* shifts = nullptr;
  const int8_t* table = nullptr; // a sigmoid only
};

struct Mlp {
  uint32_t numInputs = 0;
  int32_t inputZeroPoint = 0;
  uint32_t numLayers = 0;
  MlpLayer layers[LVK_MAX_MLP_LAYERS] = {};
};

// an `MLPQ` blob (as `train_dfaoit.py` and `ARM_004_NeuralClouds` write it), little-endian: uint32 `MLPQ`, inputs, layers, input
// zero point; per layer uint32 outputs, activation, output zero point; then per layer the int8 weights (outputs x inputs), int32
// biases, int32 multipliers, int8 shifts and, for a sigmoid, its int8 table. The layers point into `data`, which has to outlive `outMlp`
[[nodiscard]] bool parseMlp(const void* data, size_t size, Mlp& outMlp);

// the multiplier and shift of a TOSA `scale32` RESCALE by `scale`: (value * multiplier + 2^(shift - 1)) >> shift, shift in [2, 62]
void getRescaleMultiplier(double scale, int32_t& outMultiplier, int8_t& outShift);

// `mlp` on the CPU, bit for bit as its TOSA graph runs it: `mlp.numInputs` int8 inputs into the int8 outputs of its last layer
void evaluateMlp(const Mlp& mlp, const int8_t* inputs, int8_t* outputs);

// SPIR-V of a TOSA integer graph (SPV_ARM_graph, TOSA.001000.1) over NHWC tensors [1, height, width, channels], written one
// operator at a time from the int8 graph input: an int8 1x1 CONV2D into int32 (the weights and biases of the i-th one are the
// graph constants 2i and 2i + 1), a per-channel RESCALE between int8 and int32, a TABLE of 256 int8 entries, an int32 ADD.
// Every call returns the id of its result, and `build()` writes the module whose output is the given value
class TosaGraphBuilder final {
 public:
  TosaGraphBuilder(uint32_t width, uint32_t height, uint32_t numInputs);
  ~TosaGraphBuilder();
  TosaGraphBuilder(const TosaGraphBuilder&) = delete;
  TosaGraphBuilder& operator=(const TosaGraphBuilder&) = delete;

  uint32_t input() const;
  uint32_t conv2d(uint32_t value, uint32_t numOutputs, int32_t inputZeroPoint);
  uint32_t rescale(uint32_t value, bool isInt32Output, const int32_t* multipliers, const int8_t* shifts, int32_t outputZeroPoint);
  uint32_t table(uint32_t value, const int8_t* entries);
  uint32_t add(uint32_t a, uint32_t b);
  // the layers of `mlp` one after another: per layer CONV2D, RESCALE and, for a sigmoid, TABLE (a ReLU needs no operator, as its
  // output zero point of -128 saturates)
  uint32_t mlp(uint32_t value, const Mlp& mlp);

  // the module, valid as long as the builder is
  [[nodiscard]] ldr::Span<const uint32_t> build(uint32_t output);

 private:
  struct TosaGraphBuilderImpl* pimpl_ = nullptr;
};

// a data graph pipeline running `mlp` from `input` to `output`, int8 tensors [1, height, width, channels]
[[nodiscard]] Holder<DataGraphPipelineHandle> createDataGraphPipelineFromMlp(IContext& ctx,
                                                                             const Mlp& mlp,
                                                                             TensorHandle input,
                                                                             TensorHandle output,
                                                                             const char* debugName = nullptr,
                                                                             Result* outResult = nullptr);

} // namespace lvk
