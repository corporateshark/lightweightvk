/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "HelpersVgf.h"

#include <cstring>
#include <string>
#include <vector>

#include <lvk/vulkan/VulkanUtils.h>
#include <vgf/decoder.hpp>

namespace lvk {

struct VgfModelImpl {
  std::vector<uint8_t> file;
  std::vector<uint32_t> spirv;
  std::string entryPoint;
  std::vector<VgfModel::TensorInfo> inputs;
  std::vector<VgfModel::TensorInfo> outputs;
  std::vector<DataGraphConstant> constants;
};

namespace {

bool isTensorFormatSupported(VkFormat format) {
  switch (format) {
  case VK_FORMAT_R8_UNORM:
  case VK_FORMAT_R8_UINT:
  case VK_FORMAT_R8_SINT:
  case VK_FORMAT_R16_UNORM:
  case VK_FORMAT_R16_SFLOAT:
  case VK_FORMAT_R16_UINT:
  case VK_FORMAT_R16_SINT:
  case VK_FORMAT_R32_UINT:
  case VK_FORMAT_R32_SINT:
  case VK_FORMAT_R32_SFLOAT:
    return true;
  default:
    return false;
  }
}

bool describeResource(const mlsdk::vgflib::ModelResourceTableDecoder& resources, uint32_t mrtIndex, VgfModel::TensorInfo& info) {
  if (mrtIndex >= resources.size()) {
    LLOGW("VGF: resource %u is outside the model resource table (%zu)\n", mrtIndex, resources.size());
    return false;
  }
  const mlsdk::vgflib::DataView<int64_t> shape = resources.getTensorShape(mrtIndex);
  if (!shape.size() || shape.size() > LVK_MAX_TENSOR_RANK) {
    LLOGW("VGF: resource %u has rank %zu, 1 to %u is supported\n", mrtIndex, shape.size(), (uint32_t)LVK_MAX_TENSOR_RANK);
    return false;
  }
  for (size_t i = 0; i != shape.size(); i++) {
    if (shape[i] <= 0) {
      LLOGW("VGF: resource %u has a non-positive dimension %lld\n", mrtIndex, (long long)shape[i]);
      return false;
    }
  }
  const VkFormat format = (VkFormat)resources.getVkFormat(mrtIndex);
  if (!isTensorFormatSupported(format)) {
    LLOGW("VGF: resource %u has an unsupported format %u\n", mrtIndex, (uint32_t)format);
    return false;
  }
  info = {.format = lvk::vkFormatToFormat(format), .rank = (uint32_t)shape.size()};
  for (uint32_t i = 0; i != info.rank; i++) {
    info.dimensions[i] = shape[i];
  }
  return true;
}

std::string shapeToString(const VgfModel::TensorInfo& info) {
  std::string shape;
  for (uint32_t i = 0; i != info.rank; i++) {
    shape += (shape.empty() ? "" : ", ") + std::to_string(info.dimensions[i]);
  }
  return shape;
}

int32_t findTensor(const std::vector<VgfModel::TensorInfo>& list, ldr::Span<const int64_t> dims) {
  for (size_t i = 0; i != list.size(); i++) {
    if (list[i].matches(dims)) {
      return (int32_t)i;
    }
  }
  return -1;
}

} // namespace

bool VgfModel::TensorInfo::matches(ldr::Span<const int64_t> dims) const {
  if (dims.size() != rank) {
    return false;
  }
  for (uint32_t i = 0; i != rank; i++) {
    if (dims[i] >= 0 && dims[i] != dimensions[i]) {
      return false;
    }
  }
  return true;
}

TensorDesc VgfModel::TensorInfo::toTensorDesc(VkTensorUsageFlagsARM usage, VkTensorTilingARM tiling) const {
  TensorDesc desc = {
      .format = format,
      .rank = rank,
      .tiling = tiling,
      .usage = usage,
  };
  for (uint32_t i = 0; i != rank; i++) {
    desc.dimensions[i] = dimensions[i];
  }
  return desc;
}

VgfModel::~VgfModel() {
  delete pimpl_;
}

VgfModel::VgfModel(VgfModel&& other) noexcept : pimpl_(other.pimpl_) {
  other.pimpl_ = nullptr;
}

VgfModel& VgfModel::operator=(VgfModel&& other) noexcept {
  std::swap(pimpl_, other.pimpl_);
  return *this;
}

bool VgfModel::load(const void* data, size_t size) {
  using namespace mlsdk::vgflib;

  delete pimpl_;
  pimpl_ = nullptr;

  if (!data || size < HeaderSize()) {
    LLOGW("VGF: invalid data\n");
    return false;
  }

  VgfModelImpl* impl = new VgfModelImpl();
  impl->file.assign(static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(data) + size);
  const uint8_t* bytes = impl->file.data();

  auto fail = [impl](const char* message) -> bool {
    LLOGW("VGF: %s\n", message);
    delete impl;
    return false;
  };

  const std::unique_ptr<HeaderDecoder> header = CreateHeaderDecoder(bytes, HeaderSize(), size);
  if (!header || !header->IsValid() || !header->CheckVersion()) {
    return fail("not a valid VGF file");
  }
  LLOGL("VGF: version %u.%u.%u\n", header->GetMajor(), header->GetMinor(), header->GetPatch());

  const std::unique_ptr<ModuleTableDecoder> modules =
      CreateModuleTableDecoder(bytes + header->GetModuleTableOffset(), header->GetModuleTableSize());
  const std::unique_ptr<ModelSequenceTableDecoder> sequence =
      CreateModelSequenceTableDecoder(bytes + header->GetModelSequenceTableOffset(), header->GetModelSequenceTableSize());
  const std::unique_ptr<ModelResourceTableDecoder> resources =
      CreateModelResourceTableDecoder(bytes + header->GetModelResourceTableOffset(), header->GetModelResourceTableSize());
  const std::unique_ptr<ConstantDecoder> constants =
      CreateConstantDecoder(bytes + header->GetConstantsOffset(), header->GetConstantsSize());
  if (!modules || !sequence || !resources || !constants) {
    return fail("cannot decode the file sections");
  }

  if (sequence->modelSequenceTableSize() != 1 || sequence->getSegmentType(0) != ModuleType::GRAPH) {
    return fail("expected exactly one graph segment");
  }
  const uint32_t segment = 0;
  const uint32_t moduleIdx = sequence->getSegmentModuleIndex(segment);
  if (moduleIdx >= modules->size()) {
    return fail("the graph segment references a module outside the module table");
  }
  if (!modules->isSPIRV(moduleIdx) || !modules->hasSPIRVCode(moduleIdx)) {
    return fail("the graph module has no SPIR-V code");
  }
  const DataView<uint32_t> code = modules->getSPIRVModuleCode(moduleIdx);
  impl->spirv.assign(code.begin(), code.end());
  impl->entryPoint = std::string(modules->getModuleEntryPoint(moduleIdx));
  if (impl->entryPoint.empty()) {
    impl->entryPoint = "main";
  }
  LLOGL("VGF: segment `%.*s`, module `%.*s`, entry point `%s`, %zu SPIR-V words\n",
        (int)sequence->getSegmentName(segment).size(),
        sequence->getSegmentName(segment).data(),
        (int)modules->getModuleName(moduleIdx).size(),
        modules->getModuleName(moduleIdx).data(),
        impl->entryPoint.c_str(),
        impl->spirv.size());

  auto collectTensors = [&](BindingSlotArrayHandle slots, std::vector<TensorInfo>& list, const char* kind) -> bool {
    for (uint32_t i = 0; i != sequence->getBindingsSize(slots); i++) {
      TensorInfo info = {};
      if (!describeResource(*resources, sequence->getBindingSlotMrtIndex(slots, i), info)) {
        return false;
      }
      LLOGL("VGF: %s %u: format %u, shape [%s]\n", kind, i, (uint32_t)info.format, shapeToString(info).c_str());
      list.push_back(info);
    }
    return true;
  };
  if (!collectTensors(sequence->getSegmentInputBindingSlotsHandle(segment), impl->inputs, "input") ||
      !collectTensors(sequence->getSegmentOutputBindingSlotsHandle(segment), impl->outputs, "output")) {
    return fail("cannot describe the graph inputs and outputs");
  }

  size_t constantsBytes = 0;
  const GraphConstantBindingArrayHandle bindings = sequence->getSegmentConstantBindingsHandle(segment);
  for (uint32_t i = 0; i != sequence->getGraphConstantBindingsSize(bindings); i++) {
    // the SPIR-V graph constant ID can differ from the index of its data in the constant section
    const GraphConstantBinding binding = sequence->getGraphConstantBinding(bindings, i);
    const uint32_t constIdx = binding.constantIndex;
    if (constIdx >= constants->size()) {
      LLOGW("VGF: constant %u is outside the constant section (%zu)\n", constIdx, constants->size());
      return fail("a constant is outside the constant section");
    }
    if (constants->isSparseConstant(constIdx)) {
      return fail("sparse constants are not supported");
    }
    TensorInfo info = {};
    if (!describeResource(*resources, constants->getConstantMrtIndex(constIdx), info)) {
      return fail("cannot describe a constant");
    }
    const DataView<uint8_t> constantData = constants->getConstant(constIdx);
    if (constantData.size() < getTensorDataSize(info.toTensorDesc())) {
      LLOGW("VGF: constant %u holds %zu bytes, its shape needs %llu\n",
            constIdx,
            constantData.size(),
            (unsigned long long)getTensorDataSize(info.toTensorDesc()));
      return fail("a constant is shorter than its shape");
    }
    DataGraphConstant c = {
        .id = binding.graphConstantId,
        .format = info.format,
        .rank = info.rank,
        .data = constantData.data(),
    };
    memcpy(c.dimensions, info.dimensions, sizeof(c.dimensions));
    impl->constants.push_back(c);
    constantsBytes += constantData.size();
  }
  LLOGL("VGF: %zu constants (%zu bytes)\n", impl->constants.size(), constantsBytes);

  pimpl_ = impl;
  return true;
}

bool VgfModel::isValid() const {
  return pimpl_;
}

const char* VgfModel::getEntryPoint() const {
  return pimpl_ ? pimpl_->entryPoint.c_str() : "";
}

const void* VgfModel::getSpirv() const {
  return pimpl_ ? pimpl_->spirv.data() : nullptr;
}

size_t VgfModel::getSpirvSize() const {
  return pimpl_ ? pimpl_->spirv.size() * sizeof(uint32_t) : 0;
}

uint32_t VgfModel::getNumInputs() const {
  return pimpl_ ? (uint32_t)pimpl_->inputs.size() : 0;
}

uint32_t VgfModel::getNumOutputs() const {
  return pimpl_ ? (uint32_t)pimpl_->outputs.size() : 0;
}

const VgfModel::TensorInfo& VgfModel::getInput(uint32_t index) const {
  static const TensorInfo kInvalid = {};
  return pimpl_ && index < pimpl_->inputs.size() ? pimpl_->inputs[index] : kInvalid;
}

const VgfModel::TensorInfo& VgfModel::getOutput(uint32_t index) const {
  static const TensorInfo kInvalid = {};
  return pimpl_ && index < pimpl_->outputs.size() ? pimpl_->outputs[index] : kInvalid;
}

int32_t VgfModel::findInput(ldr::Span<const int64_t> dims) const {
  return pimpl_ ? findTensor(pimpl_->inputs, dims) : -1;
}

int32_t VgfModel::findOutput(ldr::Span<const int64_t> dims) const {
  return pimpl_ ? findTensor(pimpl_->outputs, dims) : -1;
}

ldr::Span<const DataGraphConstant> VgfModel::getConstants() const {
  return pimpl_ ? ldr::Span<const DataGraphConstant>(pimpl_->constants.data(), pimpl_->constants.size())
                : ldr::Span<const DataGraphConstant>();
}

namespace {

Holder<DataGraphPipelineHandle> createPipeline(IContext& ctx,
                                               const VgfModelImpl& model,
                                               const std::vector<TensorDesc>& inputs,
                                               const std::vector<TensorDesc>& outputs,
                                               const char* debugName,
                                               Result* outResult) {
  const char* name = debugName ? debugName : "VGF data graph";
  const Holder<ShaderModuleHandle> sm =
      ctx.createShaderModule({model.spirv.data(), model.spirv.size() * sizeof(uint32_t), Stage_DataGraph, name});
  if (sm.empty()) {
    Result::setResult(outResult, Result::Code::RuntimeError, "Cannot create the graph module");
    return {};
  }
  return ctx.createDataGraphPipeline(
      {
          .smGraph = sm,
          .entryPoint = model.entryPoint.c_str(),
          .inputs = {inputs.data(), inputs.size()},
          .outputs = {outputs.data(), outputs.size()},
          .constants = {model.constants.data(), model.constants.size()},
          .debugName = name,
      },
      outResult);
}

bool describeBoundTensors(IContext& ctx,
                          const std::vector<VgfModel::TensorInfo>& infos,
                          ldr::Span<const TensorHandle> handles,
                          const char* what,
                          std::vector<TensorDesc>& outDescs,
                          Result* outResult) {
  if (handles.size() != infos.size()) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "The number of tensors does not match the model");
    LLOGW("VGF: the model has %u %ss, %u given\n", (uint32_t)infos.size(), what, (uint32_t)handles.size());
    return false;
  }
  outDescs.reserve(infos.size());
  for (size_t i = 0; i != infos.size(); i++) {
    TensorDesc desc = ctx.getTensorDesc(handles[i]);
    if (desc.format != infos[i].format || !infos[i].matches({desc.dimensions, desc.rank})) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "A tensor does not match the model");
      LLOGW("VGF: %s %u does not match the model\n", what, (uint32_t)i);
      return false;
    }
    desc.data = nullptr;
    outDescs.push_back(desc);
  }
  return true;
}

} // namespace

Holder<DataGraphPipelineHandle> VgfModel::createDataGraphPipeline(IContext& ctx, const char* debugName, Result* outResult) const {
  if (!pimpl_) {
    Result::setResult(outResult, Result::Code::RuntimeError, "The VGF model is not loaded");
    return {};
  }
  std::vector<TensorDesc> inputs;
  std::vector<TensorDesc> outputs;
  inputs.reserve(pimpl_->inputs.size());
  outputs.reserve(pimpl_->outputs.size());
  for (const TensorInfo& info : pimpl_->inputs) {
    inputs.push_back(info.toTensorDesc());
  }
  for (const TensorInfo& info : pimpl_->outputs) {
    outputs.push_back(info.toTensorDesc());
  }
  return createPipeline(ctx, *pimpl_, inputs, outputs, debugName, outResult);
}

Holder<DataGraphPipelineHandle> VgfModel::createDataGraphPipeline(IContext& ctx,
                                                                  ldr::Span<const TensorHandle> inputs,
                                                                  ldr::Span<const TensorHandle> outputs,
                                                                  const char* debugName,
                                                                  Result* outResult) const {
  if (!pimpl_) {
    Result::setResult(outResult, Result::Code::RuntimeError, "The VGF model is not loaded");
    return {};
  }
  std::vector<TensorDesc> inputDescs;
  std::vector<TensorDesc> outputDescs;
  if (!describeBoundTensors(ctx, pimpl_->inputs, inputs, "input", inputDescs, outResult) ||
      !describeBoundTensors(ctx, pimpl_->outputs, outputs, "output", outputDescs, outResult)) {
    return {};
  }
  return createPipeline(ctx, *pimpl_, inputDescs, outputDescs, debugName, outResult);
}

Holder<TensorHandle> createTensorWithBuffer(IContext& ctx,
                                            const TensorDesc& desc,
                                            Holder<BufferHandle>& outBuffer,
                                            const char* debugName,
                                            Result* outResult) {
  outBuffer = ctx.createBuffer({
      .usage = BufferUsageBits_Storage,
      .storage = StorageType_Device,
      .size = ctx.getTensorBufferSize(desc),
      .debugName = debugName,
  });
  return ctx.createTensorBufferAliasing(outBuffer, 0, desc, debugName, outResult);
}

namespace {

VkComponentTypeKHR formatToVkComponentType(Format format) {
  switch (format) {
  case Format_R_I8:
    return VK_COMPONENT_TYPE_SINT8_KHR;
  case Format_R_I32:
    return VK_COMPONENT_TYPE_SINT32_KHR;
  case Format_R_F16:
    return VK_COMPONENT_TYPE_FLOAT16_KHR;
  case Format_R_F32:
    return VK_COMPONENT_TYPE_FLOAT32_KHR;
  default:
    return VK_COMPONENT_TYPE_MAX_ENUM_KHR;
  }
}

} // namespace

CooperativeMatrixShape getCooperativeMatrixShape(IContext& ctx, Format typeA, Format typeB, Format typeC, uint32_t maxN) {
  if (!ctx.supportsCooperativeMatrix()) {
    return {};
  }
  const VkComponentTypeKHR componentA = formatToVkComponentType(typeA);
  const VkComponentTypeKHR componentB = formatToVkComponentType(typeB);
  const VkComponentTypeKHR componentC = formatToVkComponentType(typeC);
  const VkPhysicalDevice physicalDevice = getVkPhysicalDevice(&ctx);
  VkPhysicalDeviceVulkan13Properties properties13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES};
  VkPhysicalDeviceProperties2 properties2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &properties13};
  vkGetPhysicalDeviceProperties2(physicalDevice, &properties2);
  uint32_t count = 0;
  vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &count, nullptr);
  std::vector<VkCooperativeMatrixPropertiesKHR> properties(count, {.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
  vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(physicalDevice, &count, properties.data());
  CooperativeMatrixShape shape;
  for (const VkCooperativeMatrixPropertiesKHR& p : properties) {
    const bool isMatch = p.AType == componentA && p.BType == componentB && p.CType == componentC && p.ResultType == componentC &&
                         p.scope == VK_SCOPE_SUBGROUP_KHR && !p.saturatingAccumulation && p.MSize <= properties13.minSubgroupSize;
    const bool isNarrow = maxN && p.NSize <= maxN;
    const bool wasNarrow = maxN && shape.n <= maxN;
    const bool isSquareInstead = p.MSize == p.NSize && shape.m != shape.n;
    const bool isBetter = !shape.m || (isNarrow && !wasNarrow) ||
                          (isNarrow == wasNarrow && (isNarrow ? p.NSize > shape.n : isSquareInstead));
    if (isMatch && isBetter) {
      shape = {.m = p.MSize,
               .n = p.NSize,
               .k = p.KSize,
               .minSubgroupSize = properties13.minSubgroupSize,
               .maxSharedMemorySize = properties2.properties.limits.maxComputeSharedMemorySize};
    }
  }
  return shape;
}

namespace {

enum : uint32_t {
  kMlpMagic = 0x51504C4D, // 'MLPQ'
  kMlpHeaderWords = 4,
  kMlpLayerHeaderWords = 3,
};

} // namespace

bool parseMlp(const void* data, size_t size, Mlp& outMlp) {
  const uint8_t* bytes = static_cast<const uint8_t*>(data);
  uint32_t header[kMlpHeaderWords] = {};
  if (!data || size < sizeof(header)) {
    return false;
  }
  memcpy(header, bytes, sizeof(header));
  const uint32_t numLayers = header[2];
  const size_t headerSize = (kMlpHeaderWords + kMlpLayerHeaderWords * size_t(numLayers)) * sizeof(uint32_t);
  const bool isHeaderValid = header[0] == kMlpMagic && header[1] && numLayers && numLayers <= LVK_MAX_MLP_LAYERS && size >= headerSize;
  if (!isHeaderValid) {
    return false;
  }
  outMlp = {.numInputs = header[1], .inputZeroPoint = (int32_t)header[3], .numLayers = numLayers};
  const uint8_t* cursor = bytes + headerSize;
  const uint8_t* end = bytes + size;
  auto take = [&cursor, end](size_t numBytes) -> const uint8_t* {
    if (numBytes > size_t(end - cursor)) {
      return nullptr;
    }
    const uint8_t* start = cursor;
    cursor += numBytes;
    return start;
  };
  uint32_t numInputs = outMlp.numInputs;
  for (uint32_t i = 0; i != numLayers; i++) {
    uint32_t layerHeader[kMlpLayerHeaderWords] = {};
    memcpy(layerHeader, bytes + (kMlpHeaderWords + kMlpLayerHeaderWords * size_t(i)) * sizeof(uint32_t), sizeof(layerHeader));
    const uint32_t numOutputs = layerHeader[0];
    const uint32_t activation = layerHeader[1];
    const bool isSigmoid = activation == MlpActivation_Sigmoid;
    const MlpLayer layer = {
        .numInputs = numInputs,
        .numOutputs = numOutputs,
        .activation = (MlpActivation)activation,
        .outputZeroPoint = (int32_t)layerHeader[2],
        .weights = (const int8_t*)take(size_t(numOutputs) * numInputs),
        .biases = (const int32_t*)take(numOutputs * sizeof(int32_t)),
        .multipliers = (const int32_t*)take(numOutputs * sizeof(int32_t)),
        .shifts = (const int8_t*)take(numOutputs),
        .table = isSigmoid ? (const int8_t*)take(LVK_MLP_TABLE_SIZE) : nullptr,
    };
    const bool isActivationValid = activation == MlpActivation_ReLU || isSigmoid;
    const bool isValid = numOutputs && isActivationValid && layer.weights && layer.biases && layer.multipliers && layer.shifts &&
                         (!isSigmoid || layer.table);
    if (!isValid) {
      return false;
    }
    outMlp.layers[i] = layer;
    numInputs = numOutputs;
  }
  return true;
}

void getRescaleMultiplier(double scale, int32_t& outMultiplier, int8_t& outShift) {
  // scale = mantissa * 2^(31 - shift), mantissa in [0.5, 1)
  double mantissa = scale;
  int32_t shift = 31;
  while (mantissa >= 1.0) {
    mantissa *= 0.5;
    shift--;
  }
  while (mantissa > 0.0 && mantissa < 0.5) {
    mantissa *= 2.0;
    shift++;
  }
  // rounded to nearest, ties to even
  const double scaled = mantissa * double(1ll << 31);
  int64_t multiplier = (int64_t)scaled;
  const double fraction = scaled - double(multiplier);
  const bool isRoundedUp = fraction > 0.5 || (fraction == 0.5 && (multiplier & 1));
  multiplier += isRoundedUp ? 1 : 0;
  if (multiplier == (1ll << 31)) {
    multiplier /= 2;
    shift--;
  }
  outMultiplier = (int32_t)multiplier;
  outShift = (int8_t)(shift < 2 ? 2 : shift > 62 ? 62 : shift);
}

void evaluateMlp(const Mlp& mlp, const int8_t* inputs, int8_t* outputs) {
  std::vector<int32_t> values(inputs, inputs + mlp.numInputs);
  int32_t inputZeroPoint = mlp.inputZeroPoint;
  for (uint32_t l = 0; l != mlp.numLayers; l++) {
    const MlpLayer& layer = mlp.layers[l];
    std::vector<int32_t> next(layer.numOutputs);
    for (uint32_t o = 0; o != layer.numOutputs; o++) {
      int64_t acc = layer.biases[o];
      for (uint32_t i = 0; i != layer.numInputs; i++) {
        acc += int64_t(values[i] - inputZeroPoint) * layer.weights[size_t(o) * layer.numInputs + i];
      }
      const int64_t scaled =
          ((acc * layer.multipliers[o] + (int64_t(1) << (layer.shifts[o] - 1))) >> layer.shifts[o]) + layer.outputZeroPoint;
      const int32_t value = (int32_t)(scaled < -128 ? -128 : scaled > 127 ? 127 : scaled);
      next[o] = layer.activation == MlpActivation_Sigmoid ? layer.table[value + 128] : value;
    }
    values = std::move(next);
    inputZeroPoint = layer.outputZeroPoint;
  }
  for (size_t o = 0; o != values.size(); o++) {
    outputs[o] = (int8_t)values[o];
  }
}

namespace {

// the SPIR-V (spirv.core.grammar.json) and TOSA.001000.1 numbers the graph uses
enum : uint32_t {
  SpvMagicNumber = 0x07230203,
  SpvVersion1_6 = 0x00010600,
  SpvOpExtension = 10,
  SpvOpExtInstImport = 11,
  SpvOpExtInst = 12,
  SpvOpMemoryModel = 14,
  SpvOpCapability = 17,
  SpvOpTypeBool = 20,
  SpvOpTypeInt = 21,
  SpvOpTypeArray = 28,
  SpvOpTypePointer = 32,
  SpvOpConstantTrue = 41,
  SpvOpConstantFalse = 42,
  SpvOpConstant = 43,
  SpvOpConstantComposite = 44,
  SpvOpVariable = 59,
  SpvOpDecorate = 71,
  SpvOpTypeTensorARM = 4163,
  SpvOpGraphConstantARM = 4181,
  SpvOpGraphEntryPointARM = 4182,
  SpvOpGraphARM = 4183,
  SpvOpGraphInputARM = 4184,
  SpvOpGraphSetOutputARM = 4185,
  SpvOpGraphEndARM = 4186,
  SpvOpTypeGraphARM = 4190,
  SpvCapabilityShader = 1,
  SpvCapabilityInt8 = 39,
  SpvCapabilityTensorsARM = 4174,
  SpvCapabilityGraphARM = 4191,
  SpvCapabilityVulkanMemoryModel = 5345,
  SpvAddressingModelLogical = 0,
  SpvMemoryModelVulkan = 3,
  SpvStorageClassUniformConstant = 0,
  SpvDecorationBinding = 33,
  SpvDecorationDescriptorSet = 34,
  TOSA_CONV2D = 2,
  TOSA_ADD = 14,
  TOSA_TABLE = 30,
  TOSA_RESCALE = 65,
  kDeclarationBuckets = 4096,
};

void emit(std::vector<uint32_t>& out, uint32_t opcode, const std::vector<uint32_t>& operands) {
  out.push_back(uint32_t(operands.size() + 1) << 16 | opcode);
  out.insert(out.end(), operands.begin(), operands.end());
}

std::vector<uint32_t> literalString(const char* str) {
  const size_t length = strlen(str);
  std::vector<uint32_t> words(length / 4 + 1, 0u);
  memcpy(words.data(), str, length);
  return words;
}

} // namespace

struct TosaGraphBuilderImpl {
  struct Value {
    uint32_t element = 0;
    uint32_t channels = 0;
  };
  struct Declaration {
    std::vector<uint32_t> key; // opcode, result type, operands
    uint32_t id = 0;
  };

  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t nextId = 1;
  uint32_t tosa = 0;
  uint32_t int8 = 0;
  uint32_t int32 = 0;
  uint32_t input = 0;
  uint32_t constantId = 0;
  std::vector<Value> values; // of every value id
  std::vector<uint32_t> declarations;
  std::vector<uint32_t> body;
  std::vector<uint32_t> spirv;
  // types and constants are declared once: a type must be unique, and the graph repeats its zero points and shapes
  std::vector<Declaration> declared;
  std::vector<std::vector<uint32_t>> buckets = std::vector<std::vector<uint32_t>>(kDeclarationBuckets);

  uint32_t declare(uint32_t opcode, uint32_t resultType, const std::vector<uint32_t>& operands) {
    std::vector<uint32_t> key = {opcode, resultType};
    key.insert(key.end(), operands.begin(), operands.end());
    uint32_t hash = 2166136261u; // FNV-1a
    for (const uint32_t word : key) {
      hash = (hash ^ word) * 16777619u;
    }
    std::vector<uint32_t>& bucket = buckets[hash % kDeclarationBuckets];
    for (const uint32_t index : bucket) {
      if (declared[index].key == key) {
        return declared[index].id;
      }
    }
    const uint32_t id = nextId++;
    std::vector<uint32_t> words;
    if (resultType) {
      words.push_back(resultType);
    }
    words.push_back(id);
    words.insert(words.end(), operands.begin(), operands.end());
    emit(declarations, opcode, words);
    bucket.push_back((uint32_t)declared.size());
    declared.push_back({.key = std::move(key), .id = id});
    return id;
  }
  uint32_t constUint(uint32_t v) {
    return declare(SpvOpConstant, int32, {v});
  }
  uint32_t constInt8(int32_t v) {
    return declare(SpvOpConstant, int8, {uint32_t(uint8_t(v))});
  }
  uint32_t constBool(bool v) {
    return declare(v ? SpvOpConstantTrue : SpvOpConstantFalse, declare(SpvOpTypeBool, 0, {}), {});
  }
  uint32_t typeTensor(uint32_t element, const std::vector<uint32_t>& dims) {
    const uint32_t rank = constUint((uint32_t)dims.size());
    std::vector<uint32_t> ids;
    for (const uint32_t d : dims) {
      ids.push_back(constUint(d));
    }
    const uint32_t shape = declare(SpvOpConstantComposite, declare(SpvOpTypeArray, 0, {int32, rank}), ids);
    return declare(SpvOpTypeTensorARM, 0, {element, rank, shape});
  }
  uint32_t typeValue(uint32_t value) {
    return typeTensor(values[value].element, {1, height, width, values[value].channels});
  }
  uint32_t constTensor(uint32_t element, const std::vector<uint32_t>& ids) {
    return declare(SpvOpConstantComposite, typeTensor(element, {(uint32_t)ids.size()}), ids);
  }
  uint32_t zeroPoint(uint32_t element, int32_t v) {
    return constTensor(element, {element == int32 ? constUint((uint32_t)v) : constInt8(v)});
  }
  uint32_t newValue(uint32_t element, uint32_t channels) {
    const uint32_t id = nextId++;
    values.resize(nextId);
    values[id] = {.element = element, .channels = channels};
    return id;
  }
  uint32_t op(uint32_t element, uint32_t channels, uint32_t instruction, const std::vector<uint32_t>& operands) {
    const uint32_t type = typeTensor(element, {1, height, width, channels});
    const uint32_t id = newValue(element, channels);
    std::vector<uint32_t> words = {type, id, tosa, instruction};
    words.insert(words.end(), operands.begin(), operands.end());
    emit(body, SpvOpExtInst, words);
    return id;
  }
};

TosaGraphBuilder::TosaGraphBuilder(uint32_t width, uint32_t height, uint32_t numInputs) : pimpl_(new TosaGraphBuilderImpl) {
  pimpl_->width = width;
  pimpl_->height = height;
  pimpl_->tosa = pimpl_->nextId++;
  pimpl_->int8 = pimpl_->declare(SpvOpTypeInt, 0, {8, 0});
  pimpl_->int32 = pimpl_->declare(SpvOpTypeInt, 0, {32, 0});
  pimpl_->input = pimpl_->newValue(pimpl_->int8, numInputs);
}

TosaGraphBuilder::~TosaGraphBuilder() {
  delete pimpl_;
}

uint32_t TosaGraphBuilder::input() const {
  return pimpl_->input;
}

uint32_t TosaGraphBuilder::conv2d(uint32_t value, uint32_t numOutputs, int32_t inputZeroPoint) {
  TosaGraphBuilderImpl& g = *pimpl_;
  const uint32_t numInputs = g.values[value].channels;
  const uint32_t zero = g.constUint(0);
  const uint32_t one = g.constUint(1);
  const uint32_t stride = g.constTensor(g.int32, {one, one});
  const uint32_t weights = g.declare(SpvOpGraphConstantARM, g.typeTensor(g.int8, {numOutputs, 1, 1, numInputs}), {g.constantId++});
  const uint32_t biases = g.declare(SpvOpGraphConstantARM, g.typeTensor(g.int32, {numOutputs}), {g.constantId++});
  const uint32_t accumulatorInt32 = one;
  return g.op(g.int32,
              numOutputs,
              TOSA_CONV2D,
              {g.constTensor(g.int32, {zero, zero, zero, zero}),
               stride,
               stride,
               accumulatorInt32,
               g.constBool(false),
               value,
               weights,
               biases,
               g.zeroPoint(g.int8, inputZeroPoint),
               g.zeroPoint(g.int8, 0)});
}

uint32_t TosaGraphBuilder::rescale(uint32_t value,
                                   bool isInt32Output,
                                   const int32_t* multipliers,
                                   const int8_t* shifts,
                                   int32_t outputZeroPoint) {
  TosaGraphBuilderImpl& g = *pimpl_;
  const uint32_t channels = g.values[value].channels;
  const uint32_t element = isInt32Output ? g.int32 : g.int8;
  std::vector<uint32_t> multiplierIds;
  std::vector<uint32_t> shiftIds;
  for (uint32_t i = 0; i != channels; i++) {
    multiplierIds.push_back(g.constUint((uint32_t)multipliers[i]));
    shiftIds.push_back(g.constInt8(shifts[i]));
  }
  const uint32_t roundingSingle = g.constUint(1);
  return g.op(element,
              channels,
              TOSA_RESCALE,
              {g.constBool(true),
               roundingSingle,
               g.constBool(true),
               g.constBool(false),
               g.constBool(false),
               value,
               g.constTensor(g.int32, multiplierIds),
               g.constTensor(g.int8, shiftIds),
               g.zeroPoint(g.values[value].element, 0),
               g.zeroPoint(element, outputZeroPoint)});
}

uint32_t TosaGraphBuilder::table(uint32_t value, const int8_t* entries) {
  TosaGraphBuilderImpl& g = *pimpl_;
  std::vector<uint32_t> ids;
  for (uint32_t i = 0; i != LVK_MLP_TABLE_SIZE; i++) {
    ids.push_back(g.constInt8(entries[i]));
  }
  return g.op(g.int8, g.values[value].channels, TOSA_TABLE, {value, g.constTensor(g.int8, ids)});
}

uint32_t TosaGraphBuilder::add(uint32_t a, uint32_t b) {
  TosaGraphBuilderImpl& g = *pimpl_;
  return g.op(g.int32, g.values[a].channels, TOSA_ADD, {a, b});
}

uint32_t TosaGraphBuilder::mlp(uint32_t value, const Mlp& mlp) {
  int32_t zeroPoint = mlp.inputZeroPoint;
  for (uint32_t i = 0; i != mlp.numLayers; i++) {
    const MlpLayer& layer = mlp.layers[i];
    value = rescale(conv2d(value, layer.numOutputs, zeroPoint), false, layer.multipliers, layer.shifts, layer.outputZeroPoint);
    if (layer.activation == MlpActivation_Sigmoid) {
      value = table(value, layer.table);
    }
    zeroPoint = layer.outputZeroPoint;
  }
  return value;
}

ldr::Span<const uint32_t> TosaGraphBuilder::build(uint32_t output) {
  TosaGraphBuilderImpl& g = *pimpl_;
  const uint32_t varInput = g.nextId++;
  const uint32_t varOutput = g.nextId++;
  const uint32_t zero = g.constUint(0);
  const uint32_t typeInput = g.typeValue(g.input);
  const uint32_t typeOutput = g.typeValue(output);
  const uint32_t pointerInput = g.declare(SpvOpTypePointer, 0, {SpvStorageClassUniformConstant, typeInput});
  const uint32_t pointerOutput = g.declare(SpvOpTypePointer, 0, {SpvStorageClassUniformConstant, typeOutput});
  const uint32_t typeGraph = g.declare(SpvOpTypeGraphARM, 0, {1, typeInput, typeOutput});
  const uint32_t graph = g.nextId++;

  std::vector<uint32_t>& spirv = g.spirv;
  spirv = {SpvMagicNumber, SpvVersion1_6, 0, 0, 0};
  for (const uint32_t capability :
       {SpvCapabilityShader, SpvCapabilityInt8, SpvCapabilityTensorsARM, SpvCapabilityGraphARM, SpvCapabilityVulkanMemoryModel}) {
    emit(spirv, SpvOpCapability, {capability});
  }
  emit(spirv, SpvOpExtension, literalString("SPV_ARM_tensors"));
  emit(spirv, SpvOpExtension, literalString("SPV_ARM_graph"));
  std::vector<uint32_t> import = {g.tosa};
  for (const uint32_t w : literalString("TOSA.001000.1")) {
    import.push_back(w);
  }
  emit(spirv, SpvOpExtInstImport, import);
  emit(spirv, SpvOpMemoryModel, {SpvAddressingModelLogical, SpvMemoryModelVulkan});
  emit(spirv, SpvOpDecorate, {varInput, SpvDecorationDescriptorSet, 0});
  emit(spirv, SpvOpDecorate, {varInput, SpvDecorationBinding, 0});
  emit(spirv, SpvOpDecorate, {varOutput, SpvDecorationDescriptorSet, 0});
  emit(spirv, SpvOpDecorate, {varOutput, SpvDecorationBinding, 1});
  spirv.insert(spirv.end(), g.declarations.begin(), g.declarations.end());
  emit(spirv, SpvOpVariable, {pointerInput, varInput, SpvStorageClassUniformConstant});
  emit(spirv, SpvOpVariable, {pointerOutput, varOutput, SpvStorageClassUniformConstant});
  std::vector<uint32_t> entryPoint = {graph};
  for (const uint32_t w : literalString("main")) {
    entryPoint.push_back(w);
  }
  entryPoint.push_back(varInput);
  entryPoint.push_back(varOutput);
  emit(spirv, SpvOpGraphEntryPointARM, entryPoint);
  emit(spirv, SpvOpGraphARM, {typeGraph, graph});
  emit(spirv, SpvOpGraphInputARM, {typeInput, g.input, zero});
  spirv.insert(spirv.end(), g.body.begin(), g.body.end());
  emit(spirv, SpvOpGraphSetOutputARM, {output, zero});
  emit(spirv, SpvOpGraphEndARM, {});
  spirv[3] = g.nextId;
  return {spirv.data(), spirv.size()};
}

Holder<DataGraphPipelineHandle> createDataGraphPipelineFromMlp(IContext& ctx,
                                                               const Mlp& mlp,
                                                               TensorHandle input,
                                                               TensorHandle output,
                                                               const char* debugName,
                                                               Result* outResult) {
  // the pipeline is described by the tensors it gets bound to, which may be optimally tiled copies of the buffer-aliasing ones
  const TensorDesc boundInput = ctx.getTensorDesc(input);
  const TensorDesc boundOutput = ctx.getTensorDesc(output);
  const bool isShapeValid = mlp.numLayers && boundInput.rank == 4 && boundOutput.rank == 4 && boundInput.dimensions[3] == mlp.numInputs &&
                            boundOutput.dimensions[3] == mlp.layers[mlp.numLayers - 1].numOutputs;
  if (!isShapeValid) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "The tensors are not [1, height, width, channels] of the network");
    return {};
  }
  TosaGraphBuilder graph((uint32_t)boundInput.dimensions[2], (uint32_t)boundInput.dimensions[1], mlp.numInputs);
  const ldr::Span<const uint32_t> spirv = graph.build(graph.mlp(graph.input(), mlp));
  Result result;
  const Holder<ShaderModuleHandle> smGraph = ctx.createShaderModule({spirv.data(), spirv.size_bytes(), Stage_DataGraph, debugName}, &result);
  if (!result.isOk()) {
    Result::setResult(outResult, result);
    return {};
  }
  DataGraphConstant constants[2 * LVK_MAX_MLP_LAYERS];
  for (uint32_t i = 0; i != mlp.numLayers; i++) {
    const MlpLayer& layer = mlp.layers[i];
    constants[2 * i] = {
        .id = 2 * i,
        .format = Format_R_I8,
        .rank = 4,
        .dimensions = {layer.numOutputs, 1, 1, layer.numInputs},
        .data = layer.weights,
    };
    constants[2 * i + 1] = {
        .id = 2 * i + 1,
        .format = Format_R_I32,
        .rank = 1,
        .dimensions = {layer.numOutputs},
        .data = layer.biases,
    };
  }
  return ctx.createDataGraphPipeline(
      {
          .smGraph = smGraph,
          .inputs = {&boundInput, 1},
          .outputs = {&boundOutput, 1},
          .constants = {constants, 2 * size_t(mlp.numLayers)},
          .debugName = debugName,
      },
      outResult);
}

} // namespace lvk
