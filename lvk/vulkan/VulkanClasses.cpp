/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstring>
#include <vector>

#define VMA_IMPLEMENTATION
#define VOLK_IMPLEMENTATION

#include "VulkanClasses.h"
#include "VulkanUtils.h"

#include <glslang/Include/glslang_c_interface.h>
#include <ldrutils/lutils/ScopeExit.h>
#include <spirv_reflect.h>

#if defined(VK_USE_PLATFORM_METAL_EXT)
#include <vulkan/vulkan_metal.h>
#endif // VK_USE_PLATFORM_METAL_EXT

#ifndef VK_USE_PLATFORM_WIN32_KHR
#include <unistd.h>
#endif

// clang-format off
#if defined(LVK_WITH_TRACY_GPU)
  #include "tracy/TracyVulkan.hpp"
  #define LVK_PROFILER_GPU_ZONE(name, ctx, cmdBuffer, color) TracyVkZoneC(ctx->pimpl_->tracyVkCtx_, cmdBuffer, name, color)
#else
  #define LVK_PROFILER_GPU_ZONE(name, ctx, cmdBuffer, color)
#endif // LVK_WITH_TRACY_GPU
// clang-format on

#if !defined(__APPLE__)
#include <malloc.h>
#endif

uint32_t lvk::VulkanPipelineBuilder::numPipelinesCreated_ = 0;

static_assert(lvk::HWDeviceDesc::LVK_MAX_PHYSICAL_DEVICE_NAME_SIZE == VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
static_assert(lvk::Swizzle_Default == (uint32_t)VK_COMPONENT_SWIZZLE_IDENTITY);
static_assert(lvk::Swizzle_0 == (uint32_t)VK_COMPONENT_SWIZZLE_ZERO);
static_assert(lvk::Swizzle_1 == (uint32_t)VK_COMPONENT_SWIZZLE_ONE);
static_assert(lvk::Swizzle_R == (uint32_t)VK_COMPONENT_SWIZZLE_R);
static_assert(lvk::Swizzle_G == (uint32_t)VK_COMPONENT_SWIZZLE_G);
static_assert(lvk::Swizzle_B == (uint32_t)VK_COMPONENT_SWIZZLE_B);
static_assert(lvk::Swizzle_A == (uint32_t)VK_COMPONENT_SWIZZLE_A);
static_assert(lvk::ShadingRateCombinerOp_Keep == (uint32_t)VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR);
static_assert(lvk::ShadingRateCombinerOp_Replace == (uint32_t)VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR);
static_assert(lvk::ShadingRateCombinerOp_Min == (uint32_t)VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MIN_KHR);
static_assert(lvk::ShadingRateCombinerOp_Max == (uint32_t)VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MAX_KHR);
static_assert(lvk::ShadingRateCombinerOp_Mul == (uint32_t)VK_FRAGMENT_SHADING_RATE_COMBINER_OP_MUL_KHR);
static_assert(lvk::ColorComponentBit_R == (uint32_t)VK_COLOR_COMPONENT_R_BIT);
static_assert(lvk::ColorComponentBit_G == (uint32_t)VK_COLOR_COMPONENT_G_BIT);
static_assert(lvk::ColorComponentBit_B == (uint32_t)VK_COLOR_COMPONENT_B_BIT);
static_assert(lvk::ColorComponentBit_A == (uint32_t)VK_COLOR_COMPONENT_A_BIT);
static_assert(sizeof(lvk::AccelStructInstance) == sizeof(VkAccelerationStructureInstanceKHR));
static_assert(sizeof(lvk::mat3x4) == sizeof(VkTransformMatrixKHR));
static_assert(sizeof(lvk::ClearColorValue) == sizeof(VkClearColorValue));
static_assert(lvk::LVK_WHOLE_SIZE == VK_WHOLE_SIZE);
// ray-tracing stages must remain contiguous; `Stage_RayGen..Stage_Callable` is used as a range test
static_assert(lvk::Stage_AnyHit == lvk::Stage_RayGen + 1);
static_assert(lvk::Stage_ClosestHit == lvk::Stage_RayGen + 2);
static_assert(lvk::Stage_Miss == lvk::Stage_RayGen + 3);
static_assert(lvk::Stage_Intersection == lvk::Stage_RayGen + 4);
static_assert(lvk::Stage_Callable == lvk::Stage_RayGen + 5);

namespace {

const char* kDefaultValidationLayers[] = {"VK_LAYER_KHRONOS_validation"};

// These bindings should match GLSL declarations injected into shaders in VulkanContext::createShaderModule().
enum Bindings {
  kBinding_Textures = 0,
  kBinding_Samplers = 1,
  kBinding_StorageImages = 2,
  kBinding_YUVImages = 3,
  kBinding_AccelerationStructures = 4,
  kBinding_NumBindings = 5,
};

const uint32_t kDescriptorSet_InputAttachments = 1; // for VkDescriptorSetLayout in getVkPipeline()

VkDeviceSize getAlignedSize(uint64_t value, uint64_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

uint64_t getAlignedAddress(uint64_t addr, uint64_t align) {
  const uint64_t offs = addr % align;
  return offs ? addr + (align - offs) : addr;
}

void replaceAll(std::string& s, const char* oldStr, const char* newStr) {
  const size_t oldLen = strlen(oldStr);
  const size_t newLen = strlen(newStr);
  size_t offset = 0;
  while (const char* pos = strstr(s.c_str() + offset, oldStr)) {
    offset = pos - s.c_str();
    s.replace(offset, oldLen, newStr);
    offset += newLen;
  }
}

// Erases every "[...]" that immediately follows `varName` in `s`.
// Example: stripArrayIndex("kSamplersYUV[textureId]", "kSamplersYUV") rewrites "kSamplersYUV[textureId]" to "kSamplersYUV".
void stripArrayIndex(std::string& s, const char* varName) {
  const size_t nameLen = strlen(varName);
  size_t offset = 0;
  while (const char* pos = strstr(s.c_str() + offset, varName)) {
    offset = pos - s.c_str() + nameLen;
    if (offset < s.size() && s[offset] == '[') {
      const char* close = strchr(s.c_str() + offset, ']');
      if (close) {
        s.erase(offset, close - s.c_str() - offset + 1);
      }
    }
  }
}

VKAPI_ATTR VkBool32 VKAPI_CALL vulkanDebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT msgSeverity,
                                                   [[maybe_unused]] VkDebugUtilsMessageTypeFlagsEXT msgType,
                                                   const VkDebugUtilsMessengerCallbackDataEXT* cbData,
                                                   void* userData) {
  if (msgSeverity < VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
    return VK_FALSE;
  }

  const bool isError = (msgSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0;
  const bool isWarning = (msgSeverity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0;

  const size_t len = cbData->pMessage ? strlen(cbData->pMessage) : 128u;

  LVK_ASSERT(len < 65536);

  char* errorName = (char*)alloca(len + 1);
  int object = 0;
  void* handle = nullptr;
  char typeName[128] = {};
  void* messageID = nullptr;

#if defined(LVK_WITH_MINILOG)
  minilog::eLogLevel level = minilog::Log;
  if (isError) {
    lvk::VulkanContext* ctx = static_cast<lvk::VulkanContext*>(userData);
    level = ctx->config_.terminateOnValidationError ? minilog::FatalError : minilog::Warning;
  }
#endif // LVK_WITH_MINILOG

  if (!isError && !isWarning && cbData->pMessageIdName) {
    if (strcmp(cbData->pMessageIdName, "Loader Message") == 0) {
      return VK_FALSE;
    }
  }

  if (sscanf(cbData->pMessage,
             "Validation Error: [ %[^]] ] Object %i: handle = %p, type = %127s | MessageID = %p",
             errorName,
             &object,
             &handle,
             typeName,
             &messageID) >= 2) {
    const char* message = strrchr(cbData->pMessage, '|') + 1;

    MINILOG_LOG_PROC(level,
                     "%sValidation layer:\n Validation Error: %s \n Object %i: handle = %p, type = %s\n "
                     "MessageID = %p \n%s \n",
                     isError ? "\nERROR:\n" : "",
                     errorName,
                     object,
                     handle,
                     typeName,
                     messageID,
                     message);
  } else {
    MINILOG_LOG_PROC(level, "%sValidation layer:\n%s\n", isError ? "\nERROR:\n" : "", cbData->pMessage);
  }

  if (isError) {
    lvk::VulkanContext* ctx = static_cast<lvk::VulkanContext*>(userData);
    if (ctx->config_.terminateOnValidationError) {
      LVK_ASSERT(false);
      std::terminate();
    }
  }

  return VK_FALSE;
}

VkIndexType indexFormatToVkIndexType(lvk::IndexFormat fmt) {
  switch (fmt) {
  case lvk::IndexFormat_UI8:
    return VK_INDEX_TYPE_UINT8_EXT;
  case lvk::IndexFormat_UI16:
    return VK_INDEX_TYPE_UINT16;
  case lvk::IndexFormat_UI32:
    return VK_INDEX_TYPE_UINT32;
  };
  LVK_ASSERT(false);
  return VK_INDEX_TYPE_NONE_KHR;
}

VkPrimitiveTopology topologyToVkPrimitiveTopology(lvk::Topology t) {
  switch (t) {
  case lvk::Topology_Point:
    return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
  case lvk::Topology_Line:
    return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
  case lvk::Topology_LineStrip:
    return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
  case lvk::Topology_Triangle:
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  case lvk::Topology_TriangleStrip:
    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
  case lvk::Topology_Patch:
    return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
  }
  LVK_ASSERT_MSG(false, "Implement Topology = %u", (uint32_t)t);
  return VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
}

VkAttachmentLoadOp loadOpToVkAttachmentLoadOp(lvk::LoadOp a) {
  switch (a) {
  case lvk::LoadOp_Load:
    return VK_ATTACHMENT_LOAD_OP_LOAD;
  case lvk::LoadOp_Clear:
    return VK_ATTACHMENT_LOAD_OP_CLEAR;
  case lvk::LoadOp_DontCare:
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  case lvk::LoadOp_None:
    return VK_ATTACHMENT_LOAD_OP_NONE;
  case lvk::LoadOp_Invalid:
    LVK_ASSERT(false);
    return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
  }
  LVK_ASSERT(false);
  return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
}

VkAttachmentStoreOp storeOpToVkAttachmentStoreOp(lvk::StoreOp a) {
  switch (a) {
  case lvk::StoreOp_Store:
    return VK_ATTACHMENT_STORE_OP_STORE;
  case lvk::StoreOp_DontCare:
    return VK_ATTACHMENT_STORE_OP_DONT_CARE;
  case lvk::StoreOp_None:
    return VK_ATTACHMENT_STORE_OP_NONE;
  }
  LVK_ASSERT(false);
  return VK_ATTACHMENT_STORE_OP_DONT_CARE;
}

VkResolveModeFlagBits resolveModeToVkResolveModeFlagBits(lvk::ResolveMode mode, VkResolveModeFlags supported) {
  switch (mode) {
  case lvk::ResolveMode_None:
    return VK_RESOLVE_MODE_NONE;
  case lvk::ResolveMode_SampleZero:
    return VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
  case lvk::ResolveMode_Average:
    return supported & VK_RESOLVE_MODE_AVERAGE_BIT ? VK_RESOLVE_MODE_AVERAGE_BIT : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
  case lvk::ResolveMode_Min:
    return supported & VK_RESOLVE_MODE_MIN_BIT ? VK_RESOLVE_MODE_MIN_BIT : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
  case lvk::ResolveMode_Max:
    return supported & VK_RESOLVE_MODE_MAX_BIT ? VK_RESOLVE_MODE_MAX_BIT : VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
  }
  LVK_ASSERT(false);
  return VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
}

VkShaderStageFlagBits shaderStageToVkShaderStage(lvk::ShaderStage stage) {
  switch (stage) {
  case lvk::Stage_Vert:
    return VK_SHADER_STAGE_VERTEX_BIT;
  case lvk::Stage_Tesc:
    return VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
  case lvk::Stage_Tese:
    return VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
  case lvk::Stage_Geom:
    return VK_SHADER_STAGE_GEOMETRY_BIT;
  case lvk::Stage_Frag:
    return VK_SHADER_STAGE_FRAGMENT_BIT;
  case lvk::Stage_Comp:
    return VK_SHADER_STAGE_COMPUTE_BIT;
  case lvk::Stage_Task:
    return VK_SHADER_STAGE_TASK_BIT_EXT;
  case lvk::Stage_Mesh:
    return VK_SHADER_STAGE_MESH_BIT_EXT;
  case lvk::Stage_RayGen:
    return VK_SHADER_STAGE_RAYGEN_BIT_KHR;
  case lvk::Stage_AnyHit:
    return VK_SHADER_STAGE_ANY_HIT_BIT_KHR;
  case lvk::Stage_ClosestHit:
    return VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR;
  case lvk::Stage_Miss:
    return VK_SHADER_STAGE_MISS_BIT_KHR;
  case lvk::Stage_Intersection:
    return VK_SHADER_STAGE_INTERSECTION_BIT_KHR;
  case lvk::Stage_Callable:
    return VK_SHADER_STAGE_CALLABLE_BIT_KHR;
  case lvk::Stage_DataGraph:
    break; // VK_ARM_data_graph has no shader stage bit
  };
  LVK_ASSERT(false);
  return VK_SHADER_STAGE_FLAG_BITS_MAX_ENUM;
}

VkMemoryPropertyFlags storageTypeToVkMemoryPropertyFlags(lvk::StorageType storage) {
  VkMemoryPropertyFlags memFlags{0};

  switch (storage) {
  case lvk::StorageType_Device:
    memFlags |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    break;
  case lvk::StorageType_HostVisible:
    memFlags |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    break;
  case lvk::StorageType_Memoryless:
    memFlags |= VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
    break;
  }
  return memFlags;
}

VkBuildAccelerationStructureFlagsKHR buildFlagsToVkBuildAccelerationStructureFlags(uint8_t buildFlags) {
  VkBuildAccelerationStructureFlagsKHR flags = 0;

  if (buildFlags & lvk::AccelStructBuildFlagBits_AllowUpdate) {
    flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
  }
  if (buildFlags & lvk::AccelStructBuildFlagBits_AllowCompaction) {
    flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
  }
  if (buildFlags & lvk::AccelStructBuildFlagBits_PreferFastTrace) {
    flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  }
  if (buildFlags & lvk::AccelStructBuildFlagBits_PreferFastBuild) {
    flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
  }
  if (buildFlags & lvk::AccelStructBuildFlagBits_LowMemory) {
    flags |= VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR;
  }
  if (buildFlags & lvk::AccelStructBuildFlagBits_AllowDisableOpacityMicromaps) {
    flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DISABLE_OPACITY_MICROMAPS_BIT_KHR;
  }
  if (buildFlags & lvk::AccelStructBuildFlagBits_AllowDataAccess) {
    flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_DATA_ACCESS_BIT_KHR;
  }

  return flags;
}

VkPolygonMode polygonModeToVkPolygonMode(lvk::PolygonMode mode) {
  switch (mode) {
  case lvk::PolygonMode_Fill:
    return VK_POLYGON_MODE_FILL;
  case lvk::PolygonMode_Line:
    return VK_POLYGON_MODE_LINE;
  case lvk::PolygonMode_Point:
    return VK_POLYGON_MODE_POINT;
  }
  LVK_ASSERT_MSG(false, "Implement a missing polygon fill mode");
  return VK_POLYGON_MODE_FILL;
}

VkBlendFactor blendFactorToVkBlendFactor(lvk::BlendFactor value) {
  switch (value) {
  case lvk::BlendFactor_Zero:
    return VK_BLEND_FACTOR_ZERO;
  case lvk::BlendFactor_One:
    return VK_BLEND_FACTOR_ONE;
  case lvk::BlendFactor_SrcColor:
    return VK_BLEND_FACTOR_SRC_COLOR;
  case lvk::BlendFactor_OneMinusSrcColor:
    return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
  case lvk::BlendFactor_DstColor:
    return VK_BLEND_FACTOR_DST_COLOR;
  case lvk::BlendFactor_OneMinusDstColor:
    return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
  case lvk::BlendFactor_SrcAlpha:
    return VK_BLEND_FACTOR_SRC_ALPHA;
  case lvk::BlendFactor_OneMinusSrcAlpha:
    return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
  case lvk::BlendFactor_DstAlpha:
    return VK_BLEND_FACTOR_DST_ALPHA;
  case lvk::BlendFactor_OneMinusDstAlpha:
    return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
  case lvk::BlendFactor_BlendColor:
    return VK_BLEND_FACTOR_CONSTANT_COLOR;
  case lvk::BlendFactor_OneMinusBlendColor:
    return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
  case lvk::BlendFactor_BlendAlpha:
    return VK_BLEND_FACTOR_CONSTANT_ALPHA;
  case lvk::BlendFactor_OneMinusBlendAlpha:
    return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
  case lvk::BlendFactor_SrcAlphaSaturated:
    return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
  case lvk::BlendFactor_Src1Color:
    return VK_BLEND_FACTOR_SRC1_COLOR;
  case lvk::BlendFactor_OneMinusSrc1Color:
    return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
  case lvk::BlendFactor_Src1Alpha:
    return VK_BLEND_FACTOR_SRC1_ALPHA;
  case lvk::BlendFactor_OneMinusSrc1Alpha:
    return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
  default:
    LVK_ASSERT(false);
    return VK_BLEND_FACTOR_ONE; // default for unsupported values
  }
}

VkBlendOp blendOpToVkBlendOp(lvk::BlendOp value) {
  switch (value) {
  case lvk::BlendOp_Add:
    return VK_BLEND_OP_ADD;
  case lvk::BlendOp_Subtract:
    return VK_BLEND_OP_SUBTRACT;
  case lvk::BlendOp_ReverseSubtract:
    return VK_BLEND_OP_REVERSE_SUBTRACT;
  case lvk::BlendOp_Min:
    return VK_BLEND_OP_MIN;
  case lvk::BlendOp_Max:
    return VK_BLEND_OP_MAX;
  }

  LVK_ASSERT(false);
  return VK_BLEND_OP_ADD;
}

VkCullModeFlags cullModeToVkCullMode(lvk::CullMode mode) {
  switch (mode) {
  case lvk::CullMode_None:
    return VK_CULL_MODE_NONE;
  case lvk::CullMode_Front:
    return VK_CULL_MODE_FRONT_BIT;
  case lvk::CullMode_Back:
    return VK_CULL_MODE_BACK_BIT;
  }
  LVK_ASSERT_MSG(false, "Implement a missing cull mode");
  return VK_CULL_MODE_NONE;
}

VkFrontFace windingModeToVkFrontFace(lvk::WindingMode mode) {
  switch (mode) {
  case lvk::WindingMode_CCW:
    return VK_FRONT_FACE_COUNTER_CLOCKWISE;
  case lvk::WindingMode_CW:
    return VK_FRONT_FACE_CLOCKWISE;
  }
  LVK_ASSERT_MSG(false, "Wrong winding order (cannot be more than 2)");
  return VK_FRONT_FACE_CLOCKWISE;
}

VkStencilOp stencilOpToVkStencilOp(lvk::StencilOp op) {
  switch (op) {
  case lvk::StencilOp_Keep:
    return VK_STENCIL_OP_KEEP;
  case lvk::StencilOp_Zero:
    return VK_STENCIL_OP_ZERO;
  case lvk::StencilOp_Replace:
    return VK_STENCIL_OP_REPLACE;
  case lvk::StencilOp_IncrementClamp:
    return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
  case lvk::StencilOp_DecrementClamp:
    return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
  case lvk::StencilOp_Invert:
    return VK_STENCIL_OP_INVERT;
  case lvk::StencilOp_IncrementWrap:
    return VK_STENCIL_OP_INCREMENT_AND_WRAP;
  case lvk::StencilOp_DecrementWrap:
    return VK_STENCIL_OP_DECREMENT_AND_WRAP;
  }
  LVK_ASSERT(false);
  return VK_STENCIL_OP_KEEP;
}

VkVertexInputRate vertexInputRateToVkVertexInputRate(lvk::VertexInputRate rate) {
  switch (rate) {
  case lvk::VertexInputRate_Vertex:
    return VK_VERTEX_INPUT_RATE_VERTEX;
  case lvk::VertexInputRate_Instance:
    return VK_VERTEX_INPUT_RATE_INSTANCE;
  }
  LVK_ASSERT(false);
  return VK_VERTEX_INPUT_RATE_VERTEX;
}

VkFormat vertexFormatToVkFormat(lvk::VertexFormat fmt) {
  switch (fmt) {
  case lvk::VertexFormat_Invalid:
    LVK_ASSERT(false);
    return VK_FORMAT_UNDEFINED;
  case lvk::VertexFormat_Float1:
    return VK_FORMAT_R32_SFLOAT;
  case lvk::VertexFormat_Float2:
    return VK_FORMAT_R32G32_SFLOAT;
  case lvk::VertexFormat_Float3:
    return VK_FORMAT_R32G32B32_SFLOAT;
  case lvk::VertexFormat_Float4:
    return VK_FORMAT_R32G32B32A32_SFLOAT;
  case lvk::VertexFormat_Byte1:
    return VK_FORMAT_R8_SINT;
  case lvk::VertexFormat_Byte2:
    return VK_FORMAT_R8G8_SINT;
  case lvk::VertexFormat_Byte3:
    return VK_FORMAT_R8G8B8_SINT;
  case lvk::VertexFormat_Byte4:
    return VK_FORMAT_R8G8B8A8_SINT;
  case lvk::VertexFormat_UByte1:
    return VK_FORMAT_R8_UINT;
  case lvk::VertexFormat_UByte2:
    return VK_FORMAT_R8G8_UINT;
  case lvk::VertexFormat_UByte3:
    return VK_FORMAT_R8G8B8_UINT;
  case lvk::VertexFormat_UByte4:
    return VK_FORMAT_R8G8B8A8_UINT;
  case lvk::VertexFormat_Short1:
    return VK_FORMAT_R16_SINT;
  case lvk::VertexFormat_Short2:
    return VK_FORMAT_R16G16_SINT;
  case lvk::VertexFormat_Short3:
    return VK_FORMAT_R16G16B16_SINT;
  case lvk::VertexFormat_Short4:
    return VK_FORMAT_R16G16B16A16_SINT;
  case lvk::VertexFormat_UShort1:
    return VK_FORMAT_R16_UINT;
  case lvk::VertexFormat_UShort2:
    return VK_FORMAT_R16G16_UINT;
  case lvk::VertexFormat_UShort3:
    return VK_FORMAT_R16G16B16_UINT;
  case lvk::VertexFormat_UShort4:
    return VK_FORMAT_R16G16B16A16_UINT;
    // Normalized variants
  case lvk::VertexFormat_Byte2Norm:
    return VK_FORMAT_R8G8_SNORM;
  case lvk::VertexFormat_Byte4Norm:
    return VK_FORMAT_R8G8B8A8_SNORM;
  case lvk::VertexFormat_UByte2Norm:
    return VK_FORMAT_R8G8_UNORM;
  case lvk::VertexFormat_UByte4Norm:
    return VK_FORMAT_R8G8B8A8_UNORM;
  case lvk::VertexFormat_Short2Norm:
    return VK_FORMAT_R16G16_SNORM;
  case lvk::VertexFormat_Short4Norm:
    return VK_FORMAT_R16G16B16A16_SNORM;
  case lvk::VertexFormat_UShort2Norm:
    return VK_FORMAT_R16G16_UNORM;
  case lvk::VertexFormat_UShort4Norm:
    return VK_FORMAT_R16G16B16A16_UNORM;
  case lvk::VertexFormat_Int1:
    return VK_FORMAT_R32_SINT;
  case lvk::VertexFormat_Int2:
    return VK_FORMAT_R32G32_SINT;
  case lvk::VertexFormat_Int3:
    return VK_FORMAT_R32G32B32_SINT;
  case lvk::VertexFormat_Int4:
    return VK_FORMAT_R32G32B32A32_SINT;
  case lvk::VertexFormat_UInt1:
    return VK_FORMAT_R32_UINT;
  case lvk::VertexFormat_UInt2:
    return VK_FORMAT_R32G32_UINT;
  case lvk::VertexFormat_UInt3:
    return VK_FORMAT_R32G32B32_UINT;
  case lvk::VertexFormat_UInt4:
    return VK_FORMAT_R32G32B32A32_UINT;
  case lvk::VertexFormat_HalfFloat1:
    return VK_FORMAT_R16_SFLOAT;
  case lvk::VertexFormat_HalfFloat2:
    return VK_FORMAT_R16G16_SFLOAT;
  case lvk::VertexFormat_HalfFloat3:
    return VK_FORMAT_R16G16B16_SFLOAT;
  case lvk::VertexFormat_HalfFloat4:
    return VK_FORMAT_R16G16B16A16_SFLOAT;
  case lvk::VertexFormat_Int_2_10_10_10_REV:
    return VK_FORMAT_A2B10G10R10_SNORM_PACK32;
  }
  LVK_ASSERT(false);
  return VK_FORMAT_UNDEFINED;
}

/*
 * A shader-visible (sampled or storage) view must expose exactly one aspect, so a combined depth/stencil format has to
 * pick one. `VulkanImage::getImageAspectFlags()` reports every aspect the format has - use that one for attachments and
 * barriers, and this one for image views.
 */
VkImageAspectFlags getViewAspectFlags(bool isDepthFormat, bool isStencilFormat, lvk::TextureAspect aspect) {
  switch (aspect) {
  case lvk::TextureAspect_Depth:
    return VK_IMAGE_ASPECT_DEPTH_BIT;
  case lvk::TextureAspect_Stencil:
    return VK_IMAGE_ASPECT_STENCIL_BIT;
  case lvk::TextureAspect_Plane0:
    return VK_IMAGE_ASPECT_PLANE_0_BIT;
  case lvk::TextureAspect_Plane1:
    return VK_IMAGE_ASPECT_PLANE_1_BIT;
  case lvk::TextureAspect_Plane2:
    return VK_IMAGE_ASPECT_PLANE_2_BIT;
  case lvk::TextureAspect_Default:
    break;
  }

  if (!isDepthFormat && !isStencilFormat) {
    return VK_IMAGE_ASPECT_COLOR_BIT;
  }

  return isDepthFormat ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT;
}

/*
 * Vulkan requires a single-plane view of a multi-planar image to use that plane's own compatible format rather than the
 * image's; the view also drops the YCbCr conversion, so the plane reads back as an ordinary color texture.
 */
VkFormat getImagePlaneVkFormat(VkFormat format, uint32_t plane) {
  switch (format) {
  case VK_FORMAT_G8_B8R8_2PLANE_420_UNORM:
    return plane ? VK_FORMAT_R8G8_UNORM : VK_FORMAT_R8_UNORM;
  case VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM:
    return VK_FORMAT_R8_UNORM;
  default:
    return VK_FORMAT_UNDEFINED;
  }
}

std::vector<VkFormat> getCompatibleDepthStencilFormats(lvk::Format format) {
  switch (format) {
  case lvk::Format_Z_UN16:
    return {VK_FORMAT_D16_UNORM, VK_FORMAT_D16_UNORM_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT};
  case lvk::Format_Z_UN24:
    return {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM_S8_UINT};
  case lvk::Format_Z_F32:
    return {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT};
  case lvk::Format_Z_UN24_S_UI8:
    return {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM_S8_UINT};
  case lvk::Format_Z_F32_S_UI8:
    return {VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D16_UNORM_S8_UINT};
  case lvk::Format_S_UI8:
    // stencil-only: every fallback must still carry a stencil aspect
    return {VK_FORMAT_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D16_UNORM_S8_UINT};
  default:
    return {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT};
  }
}

bool validateImageLimits(VkImageType imageType,
                         VkSampleCountFlagBits samples,
                         const VkExtent3D& extent,
                         const VkPhysicalDeviceLimits& limits,
                         lvk::Result* outResult) {
  using lvk::Result;

  if (samples != VK_SAMPLE_COUNT_1_BIT && !LVK_VERIFY(imageType == VK_IMAGE_TYPE_2D)) {
    Result::setResult(outResult, Result(Result::Code::ArgumentOutOfRange, "Multisampling is supported only for 2D images"));
    return false;
  }

  if (imageType == VK_IMAGE_TYPE_2D &&
      !LVK_VERIFY(extent.width <= limits.maxImageDimension2D && extent.height <= limits.maxImageDimension2D)) {
    Result::setResult(outResult, Result(Result::Code::ArgumentOutOfRange, "2D texture size exceeded"));
    return false;
  }
  if (imageType == VK_IMAGE_TYPE_3D &&
      !LVK_VERIFY(extent.width <= limits.maxImageDimension3D && extent.height <= limits.maxImageDimension3D &&
                  extent.depth <= limits.maxImageDimension3D)) {
    Result::setResult(outResult, Result(Result::Code::ArgumentOutOfRange, "3D texture size exceeded"));
    return false;
  }

  return true;
}

lvk::Result validateRange(const VkExtent3D& ext, uint32_t numLevels, const lvk::TextureRangeDesc& range) {
  if (!LVK_VERIFY(range.dimensions.width > 0 && range.dimensions.height > 0 || range.dimensions.depth > 0 || range.numLayers > 0 ||
                  range.numMipLevels > 0)) {
    return lvk::Result{lvk::Result::Code::ArgumentOutOfRange, "width, height, depth numLayers, and numMipLevels must be > 0"};
  }
  if (range.mipLevel > numLevels) {
    return lvk::Result{lvk::Result::Code::ArgumentOutOfRange, "range.mipLevel exceeds texture mip-levels"};
  }

  const uint32_t texWidth = std::max(ext.width >> range.mipLevel, 1u);
  const uint32_t texHeight = std::max(ext.height >> range.mipLevel, 1u);
  const uint32_t texDepth = std::max(ext.depth >> range.mipLevel, 1u);

  if (range.dimensions.width > texWidth || range.dimensions.height > texHeight || range.dimensions.depth > texDepth) {
    return lvk::Result{lvk::Result::Code::ArgumentOutOfRange, "range dimensions exceed texture dimensions"};
  }
  if (range.offset.x > texWidth - range.dimensions.width || range.offset.y > texHeight - range.dimensions.height ||
      range.offset.z > texDepth - range.dimensions.depth) {
    return lvk::Result{lvk::Result::Code::ArgumentOutOfRange, "range dimensions exceed texture dimensions"};
  }

  return lvk::Result{};
}

bool isHostVisibleSingleHeapMemory(VkPhysicalDevice physDev) {
  VkPhysicalDeviceMemoryProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
  };

  vkGetPhysicalDeviceMemoryProperties2(physDev, &props);

  if (props.memoryProperties.memoryHeapCount != 1) {
    return false;
  }

  const uint32_t flag = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

  for (uint32_t i = 0; i < props.memoryProperties.memoryTypeCount; i++) {
    if ((props.memoryProperties.memoryTypes[i].propertyFlags & flag) == flag) {
      return true;
    }
  }

  return false;
}

void getDeviceExtensionProps(VkPhysicalDevice dev, std::vector<VkExtensionProperties>& props, const char* validationLayer = nullptr) {
  uint32_t numExtensions = 0;
  vkEnumerateDeviceExtensionProperties(dev, validationLayer, &numExtensions, nullptr);
  std::vector<VkExtensionProperties> p(numExtensions);
  vkEnumerateDeviceExtensionProperties(dev, validationLayer, &numExtensions, p.data());
  props.insert(props.end(), p.begin(), p.end());
}

bool hasExtension(const char* ext, const std::vector<VkExtensionProperties>& props) {
  for (const VkExtensionProperties& p : props) {
    if (strcmp(ext, p.extensionName) == 0)
      return true;
  }
  return false;
}

void transitionToColorAttachment(VkCommandBuffer buffer, lvk::VulkanImage* colorTex) {
  if (!LVK_VERIFY(colorTex)) {
    return;
  }

  if (!LVK_VERIFY(!colorTex->isDepthFormat_ && !colorTex->isStencilFormat_)) {
    LVK_ASSERT_MSG(false, "Color attachments cannot have depth/stencil formats");
    return;
  }
  LVK_ASSERT_MSG(colorTex->vkImageFormat_ != VK_FORMAT_UNDEFINED, "Invalid color attachment format");
  colorTex->transitionLayout(buffer,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
}

VkPipelineStageFlags2 pipelineStageFlagsToVkPipelineStageFlags2(lvk::PipelineStageFlags stages) {
  VkPipelineStageFlags2 flags = 0;
  // clang-format off
  if (stages & lvk::PipelineStageBits_DrawIndirect    ) flags |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  if (stages & lvk::PipelineStageBits_VertexInput     ) flags |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
  if (stages & lvk::PipelineStageBits_Vertex          ) flags |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
                                                                 VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                                                                 VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
                                                                 VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT;
  if (stages & lvk::PipelineStageBits_Task            ) flags |= VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT;
  if (stages & lvk::PipelineStageBits_Mesh            ) flags |= VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;
  if (stages & lvk::PipelineStageBits_DepthStencil    ) flags |= VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                                                                 VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
  if (stages & lvk::PipelineStageBits_Fragment        ) flags |= VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
  if (stages & lvk::PipelineStageBits_ColorAttachment ) flags |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
  if (stages & lvk::PipelineStageBits_Compute         ) flags |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  if (stages & lvk::PipelineStageBits_RayTracing      ) flags |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
  if (stages & lvk::PipelineStageBits_AccelStructBuild) flags |= VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
  if (stages & lvk::PipelineStageBits_Transfer        ) flags |= VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  if (stages & lvk::PipelineStageBits_Host            ) flags |= VK_PIPELINE_STAGE_2_HOST_BIT;
  if (stages & lvk::PipelineStageBits_AllCommands     ) flags |= VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  // clang-format on
  return flags;
}

// every access type a buffer can have in `stages`; attachment stages never access buffers and contribute none
VkAccessFlags2 getBufferAccessFlags(VkPipelineStageFlags2 stages) {
  const VkPipelineStageFlags2 shaderStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
                                             VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
                                             VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT |
                                             VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                                             VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                             VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
  const VkPipelineStageFlags2 allStages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;

  return ((stages & allStages) ? VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT : 0) |
         ((stages & shaderStages) ? VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT : 0) |
         ((stages & VK_PIPELINE_STAGE_2_TRANSFER_BIT) ? VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT : 0) |
         ((stages & VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT) ? VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT : 0) |
         ((stages & VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT) ? VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT : 0) |
         ((stages & VK_PIPELINE_STAGE_2_HOST_BIT) ? VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT : 0) |
         ((stages & VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR)
              ? VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                    VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
              : 0);
}

VkAccessFlags2 accessFlagsToVkAccessFlags2(lvk::AccessFlags access) {
  VkAccessFlags2 flags = 0;
  // clang-format off
  if (access & lvk::AccessBits_IndirectRead       ) flags |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
  if (access & lvk::AccessBits_IndexRead          ) flags |= VK_ACCESS_2_INDEX_READ_BIT;
  if (access & lvk::AccessBits_VertexAttributeRead) flags |= VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT;
  if (access & lvk::AccessBits_ShaderRead         ) flags |= VK_ACCESS_2_SHADER_READ_BIT;
  if (access & lvk::AccessBits_ShaderWrite        ) flags |= VK_ACCESS_2_SHADER_WRITE_BIT;
  if (access & lvk::AccessBits_ColorRead          ) flags |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT;
  if (access & lvk::AccessBits_ColorWrite         ) flags |= VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
  if (access & lvk::AccessBits_DepthStencilRead   ) flags |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
  if (access & lvk::AccessBits_DepthStencilWrite  ) flags |= VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  if (access & lvk::AccessBits_TransferRead       ) flags |= VK_ACCESS_2_TRANSFER_READ_BIT;
  if (access & lvk::AccessBits_TransferWrite      ) flags |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
  if (access & lvk::AccessBits_HostRead           ) flags |= VK_ACCESS_2_HOST_READ_BIT;
  if (access & lvk::AccessBits_HostWrite          ) flags |= VK_ACCESS_2_HOST_WRITE_BIT;
  if (access & lvk::AccessBits_AccelStructRead    ) flags |= VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
  if (access & lvk::AccessBits_AccelStructWrite   ) flags |= VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
  // clang-format on
  return flags;
}

VkPipelineStageFlags2 stripGraphicsStages(VkPipelineStageFlags2 stages, bool computeOnlyQueue) {
  constexpr VkPipelineStageFlags2 kGraphicsOnlyStages =
      VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
      VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
      VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
      VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT;

  return computeOnlyQueue ? (stages & ~kGraphicsOnlyStages) : stages;
}

StageAccess stripGraphicsStageAccess(StageAccess sa, bool computeOnlyQueue) {
  constexpr VkAccessFlags2 kGraphicsOnlyAccess = VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                                                 VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                                                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                                 VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

  return computeOnlyQueue ? StageAccess{stripGraphicsStages(sa.stage, true), sa.access & ~kGraphicsOnlyAccess} : sa;
}

void emitImageQFOTransfer(VkCommandBuffer cb,
                          const lvk::VulkanImage& img,
                          VkImageLayout oldLayout,
                          VkImageLayout newLayout,
                          StageAccess src,
                          StageAccess dst,
                          uint32_t srcQueueFamily,
                          uint32_t dstQueueFamily) {
  const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src.stage,
      .srcAccessMask = src.access,
      .dstStageMask = dst.stage,
      .dstAccessMask = dst.access,
      .oldLayout = oldLayout,
      .newLayout = newLayout,
      .srcQueueFamilyIndex = srcQueueFamily,
      .dstQueueFamilyIndex = dstQueueFamily,
      .image = img.vkImage_,
      .subresourceRange = {img.getImageAspectFlags(), 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS},
  };
  const VkDependencyInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &barrier,
  };
  vkCmdPipelineBarrier2(cb, &di);
}

VkSurfaceFormatKHR chooseSwapSurfaceFormat(const std::vector<VkSurfaceFormat2KHR>& formats,
                                           lvk::ColorSpace requestedColorSpace,
                                           bool hasSwapchainColorspaceExt) {
  LVK_ASSERT(!formats.empty());

  auto isNativeSwapChainBGR = [](const std::vector<VkSurfaceFormat2KHR>& formats) -> bool {
    for (const VkSurfaceFormat2KHR& format : formats) {
      const VkFormat fmt = format.surfaceFormat.format;
      // The preferred format should be the one which is closer to the beginning of the formats container.
      // If BGR is encountered earlier, it should be picked as the format of choice. If RGB happens to be earlier, take it.
      if (fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB || fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
        return false;
      }
      if (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB || fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        return true;
      }
    }
    return false;
  };

  auto colorSpaceToVkSurfaceFormat = [](lvk::ColorSpace colorSpace, bool isBGR, bool hasSwapchainColorspaceExt) -> VkSurfaceFormatKHR {
    switch (colorSpace) {
    case lvk::ColorSpace_SRGB_NONLINEAR:
      return VkSurfaceFormatKHR{isBGR ? VK_FORMAT_B8G8R8A8_UNORM : VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    case lvk::ColorSpace_SRGB_EXTENDED_LINEAR:
      if (hasSwapchainColorspaceExt)
        return VkSurfaceFormatKHR{VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT};
      [[fallthrough]];
    case lvk::ColorSpace_HDR10:
      if (hasSwapchainColorspaceExt) {
        return VkSurfaceFormatKHR{isBGR ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_A2R10G10B10_UNORM_PACK32,
                                  VK_COLOR_SPACE_HDR10_ST2084_EXT};
      }
      [[fallthrough]];
    default:
      // default to normal sRGB non linear.
      return VkSurfaceFormatKHR{isBGR ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    }
  };

  const VkSurfaceFormatKHR preferred =
      colorSpaceToVkSurfaceFormat(requestedColorSpace, isNativeSwapChainBGR(formats), hasSwapchainColorspaceExt);

  for (const VkSurfaceFormat2KHR& fmt : formats) {
    if (fmt.surfaceFormat.format == preferred.format && fmt.surfaceFormat.colorSpace == preferred.colorSpace) {
      return fmt.surfaceFormat;
    }
  }

  // if we can't find a matching format and color space, fallback on matching only format
  for (const VkSurfaceFormat2KHR& fmt : formats) {
    if (fmt.surfaceFormat.format == preferred.format) {
      return fmt.surfaceFormat;
    }
  }

  LLOGL("Could not find a native swap chain format that matched our designed swapchain format. Defaulting to first supported format.");

  return formats[0].surfaceFormat;
}

} // namespace

namespace lvk {

struct DeferredTask {
  DeferredTask(std::packaged_task<void()>&& task, SubmitHandle handle, SubmitHandle handleCompute) :
    task_(std::move(task)), handle_(handle), handleCompute_(handleCompute) {}
  std::packaged_task<void()> task_;
  SubmitHandle handle_;
  SubmitHandle handleCompute_;
};

struct VulkanContextImpl final {
  // Vulkan Memory Allocator
  VmaAllocator vma_ = VK_NULL_HANDLE;

  lvk::CommandBuffer currentCommandBuffer_;
  lvk::CommandBuffer currentComputeCommandBuffer_; // async-compute slot (coexists with the graphics one).

  std::vector<DeferredTask> deferredTasks_;

  struct YcbcrConversionData {
    VkSamplerYcbcrConversionInfo info;
    lvk::Holder<SamplerHandle> sampler;
  };
  YcbcrConversionData ycbcrConversionData_[256]; // indexed by lvk::Format
  uint32_t numYcbcrSamplers_ = 0;
  // Adreno 840: texture pool index of the active YUV texture for the single non-array descriptor slot
  uint32_t workaround_activeYuvTextureIndex_ = UINT32_MAX;

  slang::IGlobalSession* slangGlobalSession_ = nullptr;

#if defined(LVK_WITH_TRACY_GPU)
  TracyVkCtx tracyVkCtx_ = nullptr;
  VkCommandPool tracyCommandPool_ = VK_NULL_HANDLE;
  VkCommandBuffer tracyCommandBuffer_ = VK_NULL_HANDLE;
#endif // LVK_WITH_TRACY_GPU
};

} // namespace lvk

namespace {

// `vkFlushMappedMemoryRanges()` and `vkInvalidateMappedMemoryRanges()` require the range to be aligned to `nonCoherentAtomSize`
VkMappedMemoryRange getAlignedMemoryRange(VkDeviceMemory memory,
                                          VkDeviceSize offset,
                                          VkDeviceSize size,
                                          VkDeviceSize memorySize,
                                          VkDeviceSize atomSize) {
  LVK_ASSERT(atomSize);

  const VkDeviceSize alignedOffset = (offset / atomSize) * atomSize;
  const VkDeviceSize alignedEnd = ((offset + size + atomSize - 1) / atomSize) * atomSize;
  // the range should end either on a `nonCoherentAtomSize` boundary or at the end of the memory allocation
  const VkDeviceSize end = alignedEnd < memorySize ? alignedEnd : memorySize;

  return VkMappedMemoryRange{
      .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
      .memory = memory,
      .offset = alignedOffset,
      .size = end - alignedOffset,
  };
}

} // namespace

void lvk::VulkanBuffer::flushMappedMemory(const VulkanContext& ctx, VkDeviceSize offset, VkDeviceSize size) const {
  if (!LVK_VERIFY(isMapped())) {
    return;
  }

  if (LVK_VULKAN_USE_VMA) {
    vmaFlushAllocation((VmaAllocator)ctx.getVmaAllocator(), vmaAllocation_, offset, size);
  } else {
    const VkMappedMemoryRange range =
        getAlignedMemoryRange(vkMemory_, offset, size, vkMemorySize_, ctx.getVkPhysicalDeviceProperties().limits.nonCoherentAtomSize);
    vkFlushMappedMemoryRanges(ctx.getVkDevice(), 1, &range);
  }
}

void lvk::VulkanBuffer::invalidateMappedMemory(const VulkanContext& ctx, VkDeviceSize offset, VkDeviceSize size) const {
  if (!LVK_VERIFY(isMapped())) {
    return;
  }

  if (LVK_VULKAN_USE_VMA) {
    vmaInvalidateAllocation(static_cast<VmaAllocator>(ctx.getVmaAllocator()), vmaAllocation_, offset, size);
  } else {
    const VkMappedMemoryRange range =
        getAlignedMemoryRange(vkMemory_, offset, size, vkMemorySize_, ctx.getVkPhysicalDeviceProperties().limits.nonCoherentAtomSize);
    vkInvalidateMappedMemoryRanges(ctx.getVkDevice(), 1, &range);
  }
}

void lvk::VulkanBuffer::getBufferSubData(const VulkanContext& ctx, size_t offset, size_t size, void* data) {
  // only host-visible buffers can be downloaded this way
  LVK_ASSERT(mappedPtr_);

  if (!mappedPtr_) {
    return;
  }

  LVK_ASSERT(offset + size <= bufferSize_);

  if (!isCoherentMemory_) {
    invalidateMappedMemory(ctx, offset, size);
  }

  const uint8_t* src = static_cast<uint8_t*>(mappedPtr_) + offset;
  memcpy(data, src, size);
}

void lvk::VulkanBuffer::bufferSubData(const VulkanContext& ctx, size_t offset, size_t size, const void* data) {
  // only host-visible buffers can be uploaded this way
  LVK_ASSERT(mappedPtr_);

  if (!mappedPtr_) {
    return;
  }

  LVK_ASSERT(offset + size <= bufferSize_);

  if (data) {
    memcpy((uint8_t*)mappedPtr_ + offset, data, size);
  } else {
    memset((uint8_t*)mappedPtr_ + offset, 0, size);
  }

  if (!isCoherentMemory_) {
    flushMappedMemory(ctx, offset, size);
  }
}

VkImageView lvk::VulkanImage::createImageView(VkDevice device,
                                              VkImageViewType type,
                                              VkFormat format,
                                              VkImageAspectFlags aspectMask,
                                              uint32_t baseLevel,
                                              uint32_t numLevels,
                                              uint32_t baseLayer,
                                              uint32_t numLayers,
                                              const VkComponentMapping components,
                                              const VkSamplerYcbcrConversionInfo* ycbcr,
                                              VkImageViewCreateFlags flags,
                                              const char* debugName) const {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_CREATE);

  // a mutable-format image's usage may need features its view format lacks
  const VkImageViewUsageCreateInfo usageInfo = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
      .pNext = ycbcr,
      .usage = vkUsageFlags_,
  };
  const VkImageViewCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = isMutableFormat_ ? (const void*)&usageInfo : ycbcr,
      .flags = flags,
      .image = vkImage_,
      .viewType = type,
      .format = format,
      .components = components,
      .subresourceRange = {aspectMask, baseLevel, numLevels ? numLevels : numLevels_, baseLayer, numLayers},
  };
  VkImageView vkView = VK_NULL_HANDLE;
  VK_ASSERT(vkCreateImageView(device, &ci, nullptr, &vkView));
  VK_ASSERT(lvk::setDebugObjectName(device, VK_OBJECT_TYPE_IMAGE_VIEW, (uint64_t)vkView, debugName));

  return vkView;
}

void lvk::VulkanImage::transitionLayout(VkCommandBuffer commandBuffer,
                                        VkImageLayout newImageLayout,
                                        const VkImageSubresourceRange& subresourceRange,
                                        StageAccess extraDstStage,
                                        bool computeOnlyQueue) const {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_BARRIER);

  const VkImageLayout oldImageLayout =
      vkImageLayout_ == VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL
          ? (isDepthAttachment() ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
          : vkImageLayout_;

  if (newImageLayout == VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL) {
    newImageLayout = isDepthAttachment() ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  }

  StageAccess src = getPipelineStageAccess(oldImageLayout);
  StageAccess dst = getPipelineStageAccess(newImageLayout);

  dst.stage |= extraDstStage.stage;
  dst.access |= extraDstStage.access;

  if (isDepthAttachment() && isResolveAttachment) {
    // https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#renderpass-resolve-operations
    src.stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    dst.stage |= VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    src.access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    dst.access |= VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
  }

  // last: a compute-only queue supports none of the graphics stages added above either
  src = stripGraphicsStageAccess(src, computeOnlyQueue);
  dst = stripGraphicsStageAccess(dst, computeOnlyQueue);

  const VkImageMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src.stage,
      .srcAccessMask = src.access,
      .dstStageMask = dst.stage,
      .dstAccessMask = dst.access,
      .oldLayout = vkImageLayout_,
      .newLayout = newImageLayout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = vkImage_,
      .subresourceRange = subresourceRange,
  };

  const VkDependencyInfo depInfo{
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &barrier,
  };

  vkCmdPipelineBarrier2(commandBuffer, &depInfo);

  vkImageLayout_ = newImageLayout;
}

VkImageAspectFlags lvk::VulkanImage::getImageAspectFlags() const {
  VkImageAspectFlags flags = 0;

  flags |= isDepthFormat_ ? VK_IMAGE_ASPECT_DEPTH_BIT : 0;
  flags |= isStencilFormat_ ? VK_IMAGE_ASPECT_STENCIL_BIT : 0;
  flags |= !(isDepthFormat_ || isStencilFormat_) ? VK_IMAGE_ASPECT_COLOR_BIT : 0;

  return flags;
}

void lvk::VulkanImage::generateMipmap(VkCommandBuffer commandBuffer) const {
  LVK_PROFILER_FUNCTION();

  // Check if device supports downscaling for color or depth/stencil buffer based on image format
  {
    const uint32_t formatFeatureMask = (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT);

    const bool hardwareDownscalingSupported = (vkFormatProperties_.optimalTilingFeatures & formatFeatureMask) == formatFeatureMask;

    if (!hardwareDownscalingSupported) {
      LLOGW("Doesn't support hardware downscaling of this image format: %p", vkImageFormat_);
      return;
    }
  }

  // Choose linear filter for color formats if supported by the device, else use nearest filter
  // Choose nearest filter by default for depth/stencil formats
  const VkFilter blitFilter = [](bool isDepthOrStencilFormat, bool imageFilterLinear) {
    if (isDepthOrStencilFormat) {
      return VK_FILTER_NEAREST;
    }
    if (imageFilterLinear) {
      return VK_FILTER_LINEAR;
    }
    return VK_FILTER_NEAREST;
  }(isDepthFormat_ || isStencilFormat_, vkFormatProperties_.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);

  const VkImageAspectFlags imageAspectFlags = getImageAspectFlags();

  if (vkCmdBeginDebugUtilsLabelEXT) {
    const VkDebugUtilsLabelEXT utilsLabel = {
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
        .pLabelName = "Generate mipmaps",
        .color = {1.0f, 0.75f, 1.0f, 1.0f},
    };
    vkCmdBeginDebugUtilsLabelEXT(commandBuffer, &utilsLabel);
  }

  const VkImageLayout originalImageLayout = vkImageLayout_;

  LVK_ASSERT(originalImageLayout != VK_IMAGE_LAYOUT_UNDEFINED);

  // 0: Transition the first level and all layers into VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
  transitionLayout(commandBuffer, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VkImageSubresourceRange{imageAspectFlags, 0, 1, 0, numLayers_});

  for (uint32_t layer = 0; layer < numLayers_; ++layer) {
    int32_t mipWidth = (int32_t)vkExtent_.width;
    int32_t mipHeight = (int32_t)vkExtent_.height;
    int32_t mipDepth = (int32_t)vkExtent_.depth; // 3D textures downsample depth too (1 for 2D/array/cube).

    for (uint32_t i = 1; i < numLevels_; ++i) {
      // 1: Transition the i-th level to VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; it will be copied into from the (i-1)-th layer
      lvk::imageMemoryBarrier2(commandBuffer,
                               vkImage_,
                               StageAccess{.stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .access = VK_ACCESS_2_NONE},
                               StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
                               VK_IMAGE_LAYOUT_UNDEFINED, // oldImageLayout
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, // newImageLayout
                               VkImageSubresourceRange{imageAspectFlags, i, 1, layer, 1});

      const int32_t nextLevelWidth = mipWidth > 1 ? mipWidth / 2 : 1;
      const int32_t nextLevelHeight = mipHeight > 1 ? mipHeight / 2 : 1;
      const int32_t nextLevelDepth = mipDepth > 1 ? mipDepth / 2 : 1; // 3D blit downsamples depth (1 for 2D).

      const VkOffset3D srcOffsets[2] = {
          VkOffset3D{0, 0, 0},
          VkOffset3D{mipWidth, mipHeight, mipDepth},
      };
      const VkOffset3D dstOffsets[2] = {
          VkOffset3D{0, 0, 0},
          VkOffset3D{nextLevelWidth, nextLevelHeight, nextLevelDepth},
      };

      // 2: Blit the image from the prev mip-level (i-1) (VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) to the current mip-level (i)
      // (VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
#if LVK_VULKAN_PRINT_COMMANDS
      LLOGL("%p vkCmdBlitImage2()\n", commandBuffer);
#endif // LVK_VULKAN_PRINT_COMMANDS
      const VkImageBlit2 blit = {
          .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
          .srcSubresource = VkImageSubresourceLayers{imageAspectFlags, i - 1, layer, 1},
          .srcOffsets = {srcOffsets[0], srcOffsets[1]},
          .dstSubresource = VkImageSubresourceLayers{imageAspectFlags, i, layer, 1},
          .dstOffsets = {dstOffsets[0], dstOffsets[1]},
      };
      const VkBlitImageInfo2 blitInfo = {
          .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
          .srcImage = vkImage_,
          .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          .dstImage = vkImage_,
          .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          .regionCount = 1,
          .pRegions = &blit,
          .filter = blitFilter,
      };
      vkCmdBlitImage2(commandBuffer, &blitInfo);
      // 3: Transition i-th level to VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL as it will be read from in the next iteration
      lvk::imageMemoryBarrier2(commandBuffer,
                               vkImage_,
                               StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
                               StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_READ_BIT},
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, /* oldImageLayout */
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, /* newImageLayout */
                               VkImageSubresourceRange{imageAspectFlags, i, 1, layer, 1});

      // Compute the size of the next mip-level
      mipWidth = nextLevelWidth;
      mipHeight = nextLevelHeight;
      mipDepth = nextLevelDepth;
    }
  }

  // 4: Transition all levels and layers (faces) to their final layout
  lvk::imageMemoryBarrier2(
      commandBuffer,
      vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_READ_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, // oldImageLayout
      originalImageLayout, // newImageLayout
      VkImageSubresourceRange{imageAspectFlags, 0, numLevels_, 0, numLayers_});

  if (vkCmdEndDebugUtilsLabelEXT) {
    vkCmdEndDebugUtilsLabelEXT(commandBuffer);
  }

  vkImageLayout_ = originalImageLayout;
}

bool lvk::VulkanImage::isDepthFormat(VkFormat format) {
  return (format == VK_FORMAT_D16_UNORM) || (format == VK_FORMAT_X8_D24_UNORM_PACK32) || (format == VK_FORMAT_D32_SFLOAT) ||
         (format == VK_FORMAT_D16_UNORM_S8_UINT) || (format == VK_FORMAT_D24_UNORM_S8_UINT) || (format == VK_FORMAT_D32_SFLOAT_S8_UINT);
}

bool lvk::VulkanImage::isStencilFormat(VkFormat format) {
  return (format == VK_FORMAT_S8_UINT) || (format == VK_FORMAT_D16_UNORM_S8_UINT) || (format == VK_FORMAT_D24_UNORM_S8_UINT) ||
         (format == VK_FORMAT_D32_SFLOAT_S8_UINT);
}

VkImageView lvk::VulkanImage::getOrCreateVkImageViewForFramebuffer(VulkanContext& ctx, uint8_t level, uint16_t layer, uint32_t viewMask) {
  LVK_ASSERT(level < LVK_MAX_MIP_LEVELS);
  LVK_ASSERT(layer < LVK_ARRAY_NUM_ELEMENTS(imageViewForFramebuffer_[0]));
  LVK_ASSERT(!viewMask || layer == 0);

  if (level >= LVK_MAX_MIP_LEVELS || layer >= LVK_ARRAY_NUM_ELEMENTS(imageViewForFramebuffer_[0])) {
    return VK_NULL_HANDLE;
  }

  if (!viewMask && imageViewForFramebuffer_[level][layer] != VK_NULL_HANDLE) {
    return imageViewForFramebuffer_[level][layer];
  }
  if (viewMask && imageViewForFramebufferMultiview_[level] != VK_NULL_HANDLE) {
    return imageViewForFramebufferMultiview_[level];
  }

  char debugNameImageView[320] = {0};
  (void)snprintf(debugNameImageView,
                 sizeof(debugNameImageView) - 1,
                 "Image View: '%s' imageViewForFramebuffer[%u][%u][%u]",
                 debugName_,
                 level,
                 layer,
                 viewMask);

  const uint32_t numViews = viewMask ?
#if defined(_MSC_VER)
                                     _mm_popcnt_u32(viewMask)
#else
                                     __builtin_popcount(viewMask)
#endif
                                     : 1;

  VkImageView view = createImageView(ctx.getVkDevice(),
                                     viewMask ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
                                     vkImageFormat_,
                                     getImageAspectFlags(),
                                     level,
                                     1u,
                                     layer,
                                     numViews,
                                     {},
                                     nullptr,
                                     0,
                                     debugNameImageView);

  if (viewMask) {
    imageViewForFramebufferMultiview_[level] = view;
  } else {
    imageViewForFramebuffer_[level][layer] = view;
  }

  return view;
}

lvk::VulkanSwapchain::VulkanSwapchain(VulkanContext& ctx, uint32_t width, uint32_t height)
: ctx_(ctx)
, device_(ctx.vkDevice_)
, graphicsQueue_(ctx.deviceQueues_.graphicsQueue)
, width_(width)
, height_(height) {
  surfaceFormat_ =
      chooseSwapSurfaceFormat(ctx.deviceSurfaceFormats_, ctx.config_.swapchainRequestedColorSpace, ctx.has_EXT_swapchain_colorspace_);

  LVK_ASSERT_MSG(ctx.vkSurface_ != VK_NULL_HANDLE,
                 "You are trying to create a swapchain but your OS surface is empty. Did you want to "
                 "create an offscreen rendering context? If so, set 'width' and 'height' to 0 when you "
                 "create your lvk::IContext");

  VkBool32 queueFamilySupportsPresentation = VK_FALSE;
  VK_ASSERT(vkGetPhysicalDeviceSurfaceSupportKHR(
      ctx.getVkPhysicalDevice(), ctx.deviceQueues_.graphicsQueueFamilyIndex, ctx.vkSurface_, &queueFamilySupportsPresentation));
  LVK_ASSERT_MSG(queueFamilySupportsPresentation == VK_TRUE, "The queue family used with the swapchain does not support presentation");

  auto chooseSwapImageCount = [](const VkSurfaceCapabilitiesKHR& caps) -> uint32_t {
    const uint32_t desired = caps.minImageCount + 1;
    const bool exceeded = caps.maxImageCount > 0 && desired > caps.maxImageCount;
    return exceeded ? caps.maxImageCount : desired;
  };

  auto chooseSwapPresentMode = [config = &ctx.config_](const std::vector<VkPresentModeKHR>& modes) -> VkPresentModeKHR {
    for (lvk::PresentMode mode : config->presentModes) {
      const VkPresentModeKHR vkMode = presentModeToVkPresentMode(mode);
      if (std::find(modes.cbegin(), modes.cend(), vkMode) != modes.cend()) {
        return vkMode;
      }
    }
    return VK_PRESENT_MODE_FIFO_KHR;
  };

  VkSurfaceCapabilities2KHR caps = {.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
  if (ctx.has_KHR_swapchain_maintenance1_) {
    const VkPhysicalDeviceSurfaceInfo2KHR surfaceInfo = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
        .surface = ctx.vkSurface_,
    };
    vkGetPhysicalDeviceSurfaceCapabilities2KHR(ctx.getVkPhysicalDevice(), &surfaceInfo, &caps);
  } else {
    // legacy
    VK_ASSERT(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.getVkPhysicalDevice(), ctx.vkSurface_, &caps.surfaceCapabilities));
  }

  VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
  };
  vkGetPhysicalDeviceFormatProperties2(ctx.getVkPhysicalDevice(), surfaceFormat_.format, &props);

  // identity asks the presentation engine to rotate for us
  preTransform_ = ctx.config_.swapchainUseSurfacePreTransform ? caps.surfaceCapabilities.currentTransform
                                                              : VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
  if (preTransform_ & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)) {
    std::swap(width, height);
  }

  // trim the image extent
  width_ = width = std::min(width, caps.surfaceCapabilities.maxImageExtent.width);
  height_ = height = std::min(height, caps.surfaceCapabilities.maxImageExtent.height);

  auto chooseUsageFlags =
      [](TextureUsageFlags usage, const VkSurfaceCapabilitiesKHR& caps, const VkFormatProperties& props) -> VkImageUsageFlags {
    LVK_ASSERT_MSG(!(usage & ~(TextureUsageBits_Sampled | TextureUsageBits_Storage | TextureUsageBits_Attachment |
                               TextureUsageBits_InputAttachment)),
                   "Unsupported swapchain usage");

    const VkImageUsageFlags sampled = (usage & TextureUsageBits_Sampled) ? VK_IMAGE_USAGE_SAMPLED_BIT : 0;
    const VkImageUsageFlags storage = (usage & TextureUsageBits_Storage) ? VK_IMAGE_USAGE_STORAGE_BIT : 0;
    const VkImageUsageFlags attachment = (usage & TextureUsageBits_Attachment) ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0;
    const VkImageUsageFlags inputAttachment = (usage & TextureUsageBits_InputAttachment) ? VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT : 0;
    const VkImageUsageFlags requested =
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | sampled | storage | attachment | inputAttachment;

    const VkFormatFeatureFlags features = props.optimalTilingFeatures;
    const VkImageUsageFlags unsupportedByFormat = ((features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) ? 0 : VK_IMAGE_USAGE_SAMPLED_BIT) |
                                                  ((features & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ? 0 : VK_IMAGE_USAGE_STORAGE_BIT);
    const VkImageUsageFlags supported = requested & caps.supportedUsageFlags & ~unsupportedByFormat;

    if (requested != supported) {
      LLOGW("Swapchain image usage flags 0x%x are not supported and were dropped\n", requested & ~supported);
    }

    return supported;
  };

  currentPresentMode_ = chooseSwapPresentMode(ctx.devicePresentModes_);

  // query modes compatible with presentMode
  std::vector<VkPresentModeKHR> compatiblePresentModes;
  if (ctx.has_KHR_swapchain_maintenance1_) {
    const VkSurfacePresentModeKHR surfacePresentMode = {
        .sType = VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_KHR,
        .presentMode = currentPresentMode_,
    };
    const VkPhysicalDeviceSurfaceInfo2KHR surfaceInfo = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
        .pNext = &surfacePresentMode,
        .surface = ctx.vkSurface_,
    };
    VkSurfacePresentModeCompatibilityKHR compatibility = {
        .sType = VK_STRUCTURE_TYPE_SURFACE_PRESENT_MODE_COMPATIBILITY_KHR,
    };
    VkSurfaceCapabilities2KHR caps2 = {
        .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR,
        .pNext = &compatibility,
    };
    vkGetPhysicalDeviceSurfaceCapabilities2KHR(ctx.getVkPhysicalDevice(), &surfaceInfo, &caps2);
    compatiblePresentModes.resize(compatibility.presentModeCount);
    compatibility.pPresentModes = compatiblePresentModes.data();
    vkGetPhysicalDeviceSurfaceCapabilities2KHR(ctx.getVkPhysicalDevice(), &surfaceInfo, &caps2);
  }

  // register compatible present modes for dynamic switching (some drivers like llvmpipe may return an empty compatibility list)
  if (std::count(compatiblePresentModes.cbegin(), compatiblePresentModes.cend(), currentPresentMode_)) {
    registeredPresentModes_[numRegisteredPresentModes_++] = currentPresentMode_;
  }
  for (const lvk::PresentMode m : ctx.config_.presentModes) {
    const VkPresentModeKHR mode = presentModeToVkPresentMode(m);
    if (!std::count(compatiblePresentModes.cbegin(), compatiblePresentModes.cend(), mode)) {
      continue; // not compatible with the chosen presentMode
    }
    if (std::count(std::cbegin(registeredPresentModes_), std::cbegin(registeredPresentModes_) + numRegisteredPresentModes_, mode)) {
      continue; // already registered
    }
    if (!ctx.has_KHR_present_mode_fifo_latest_ready_ && (mode == VK_PRESENT_MODE_FIFO_LATEST_READY_KHR)) {
      continue; // not supported
    }
    if (!ctx.has_KHR_shared_presentable_image_ &&
        (mode == VK_PRESENT_MODE_SHARED_DEMAND_REFRESH_KHR || mode == VK_PRESENT_MODE_SHARED_CONTINUOUS_REFRESH_KHR)) {
      continue; // not supported
    }
    registeredPresentModes_[numRegisteredPresentModes_++] = mode;
  }
  if (numRegisteredPresentModes_) {
    (void)LVK_VERIFY(setCurrentPresentMode(currentPresentMode_));
  }

  const VkImageUsageFlags usageFlags = chooseUsageFlags(ctx.config_.swapchainUsageFlags, caps.surfaceCapabilities, props.formatProperties);
  const bool isCompositeAlphaOpaqueSupported =
      (ctx.deviceSurfaceCaps_.surfaceCapabilities.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) != 0;

  const VkSwapchainPresentModesCreateInfoKHR pmci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_KHR,
      .presentModeCount = numRegisteredPresentModes_,
      .pPresentModes = registeredPresentModes_,
  };
  const VkSwapchainCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
      .pNext = numRegisteredPresentModes_ ? &pmci : nullptr,
      .surface = ctx.vkSurface_,
      .minImageCount = chooseSwapImageCount(ctx.deviceSurfaceCaps_.surfaceCapabilities),
      .imageFormat = surfaceFormat_.format,
      .imageColorSpace = surfaceFormat_.colorSpace,
      .imageExtent = {.width = width, .height = height},
      .imageArrayLayers = 1,
      .imageUsage = usageFlags,
      .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 1,
      .pQueueFamilyIndices = &ctx.deviceQueues_.graphicsQueueFamilyIndex,
      .preTransform = preTransform_,
      .compositeAlpha = isCompositeAlphaOpaqueSupported ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
      .presentMode = currentPresentMode_,
      .clipped = VK_TRUE,
      .oldSwapchain = VK_NULL_HANDLE,
  };
  VK_ASSERT(vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_));

  if (ctx_.has_EXT_hdr_metadata_) {
    const VkHdrMetadataEXT metadata = {
        .sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT,
        .displayPrimaryRed = {.x = 0.680f, .y = 0.320f},
        .displayPrimaryGreen = {.x = 0.265f, .y = 0.690f},
        .displayPrimaryBlue = {.x = 0.150f, .y = 0.060f},
        .whitePoint = {.x = 0.3127f, .y = 0.3290f},
        .maxLuminance = 80.0f,
        .minLuminance = 0.001f,
        .maxContentLightLevel = 2000.0f,
        .maxFrameAverageLightLevel = 500.0f,
    };
    vkSetHdrMetadataEXT(device_, 1, &swapchain_, &metadata);
  }

  VkImage swapchainImages[LVK_MAX_SWAPCHAIN_IMAGES];
  VK_ASSERT(vkGetSwapchainImagesKHR(device_, swapchain_, &numSwapchainImages_, nullptr));
  if (numSwapchainImages_ > LVK_MAX_SWAPCHAIN_IMAGES) {
    LVK_ASSERT(numSwapchainImages_ <= LVK_MAX_SWAPCHAIN_IMAGES);
    numSwapchainImages_ = LVK_MAX_SWAPCHAIN_IMAGES;
  }
  VK_ASSERT(vkGetSwapchainImagesKHR(device_, swapchain_, &numSwapchainImages_, swapchainImages));

  LVK_ASSERT(numSwapchainImages_ > 0);

  char debugNameImage[256] = {0};
  char debugNameImageView[256] = {0};

  // create images, image views and framebuffers
  for (uint32_t i = 0; i < numSwapchainImages_; i++) {
    acquireSemaphore_[i] = lvk::createSemaphore(device_, "Semaphore: swapchain-acquire");

    if (!ctx_.has_KHR_swapchain_maintenance1_) {
      char debugNameFence[256] = {0};
      (void)snprintf(debugNameFence, sizeof(debugNameFence) - 1, "Fence: swapchain %u", i);
      acquireFence_[i] = lvk::createFence(device_, debugNameFence, true);
    }

    (void)snprintf(debugNameImage, sizeof(debugNameImage) - 1, "Image: swapchain %u", i);
    (void)snprintf(debugNameImageView, sizeof(debugNameImageView) - 1, "Image View: swapchain %u", i);
    VulkanImage image = {
        .vkImage_ = swapchainImages[i],
        .vkUsageFlags_ = usageFlags,
        .vkExtent_ = VkExtent3D{.width = width_, .height = height_, .depth = 1},
        .vkType_ = VK_IMAGE_TYPE_2D,
        .vkImageFormat_ = surfaceFormat_.format,
        .isSwapchainImage_ = true,
        .isOwningVkImage_ = false,
        .isDepthFormat_ = VulkanImage::isDepthFormat(surfaceFormat_.format),
        .isStencilFormat_ = VulkanImage::isStencilFormat(surfaceFormat_.format),
    };

    VK_ASSERT(lvk::setDebugObjectName(device_, VK_OBJECT_TYPE_IMAGE, (uint64_t)image.vkImage_, debugNameImage));

    image.imageView_ = image.createImageView(device_,
                                             VK_IMAGE_VIEW_TYPE_2D,
                                             surfaceFormat_.format,
                                             VK_IMAGE_ASPECT_COLOR_BIT,
                                             0,
                                             VK_REMAINING_MIP_LEVELS,
                                             0,
                                             1,
                                             {},
                                             nullptr,
                                             0,
                                             debugNameImageView);

    swapchainTextures_[i] = ctx_.texturesPool_.create(std::move(image));
  }
}

lvk::VulkanSwapchain::~VulkanSwapchain() {
  if (ctx_.has_KHR_swapchain_maintenance1_ && !getNextImage_) {
    // the image was acquired but never presented: give it back instead of letting it die with the swapchain
    const VkReleaseSwapchainImagesInfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_RELEASE_SWAPCHAIN_IMAGES_INFO_KHR,
        .swapchain = swapchain_,
        .imageIndexCount = 1,
        .pImageIndices = &currentImageIndex_,
    };
    VK_ASSERT(vkReleaseSwapchainImagesKHR(device_, &info));
  }

  for (TextureHandle handle : swapchainTextures_) {
    ctx_.destroy(handle);
  }
  vkDestroySwapchainKHR(device_, swapchain_, nullptr);
  for (VkSemaphore sem : acquireSemaphore_) {
    vkDestroySemaphore(device_, sem, nullptr);
  }
  for (VkFence fence : presentFence_) {
    if (fence)
      vkDestroyFence(device_, fence, nullptr);
  }
  for (VkFence fence : acquireFence_) {
    if (fence)
      vkDestroyFence(device_, fence, nullptr);
  }
}

VkImage lvk::VulkanSwapchain::getCurrentVkImage() const {
  if (LVK_VERIFY(currentImageIndex_ < numSwapchainImages_)) {
    lvk::VulkanImage* tex = ctx_.texturesPool_.get(swapchainTextures_[currentImageIndex_]);
    return tex->vkImage_;
  }
  return VK_NULL_HANDLE;
}

VkImageView lvk::VulkanSwapchain::getCurrentVkImageView() const {
  if (LVK_VERIFY(currentImageIndex_ < numSwapchainImages_)) {
    lvk::VulkanImage* tex = ctx_.texturesPool_.get(swapchainTextures_[currentImageIndex_]);
    return tex->imageView_;
  }
  return VK_NULL_HANDLE;
}

lvk::TextureHandle lvk::VulkanSwapchain::getCurrentTexture() {
  LVK_PROFILER_FUNCTION();

  if (getNextImage_) {
    // wait until the submission which last rendered into this image has completed
    const VkSemaphoreWaitInfo waitInfo = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &ctx_.immediate_->getTimelineSemaphore(),
        .pValues = &timelineWaitValues_[currentImageIndex_],
    };
    VK_ASSERT(vkWaitSemaphores(device_, &waitInfo, UINT64_MAX));

    VkFence acquireFence = VK_NULL_HANDLE;

    if (ctx_.has_KHR_swapchain_maintenance1_) {
      // VK_KHR_swapchain_maintenance1: before acquiring again, wait for the presentation operation to finish
      if (presentFence_[currentImageIndex_]) {
        VK_ASSERT(vkWaitForFences(device_, 1, &presentFence_[currentImageIndex_], VK_TRUE, UINT64_MAX));
        VK_ASSERT(vkResetFences(device_, 1, &presentFence_[currentImageIndex_]));
        // present done; drop the reuse guard (its fence was just reset)
        ctx_.immediate_->setLastPresentSemaphore(VK_NULL_HANDLE, VK_NULL_HANDLE);
      }
    } else {
      // without VK_KHR_swapchain_maintenance1: use acquire fences to synchronize semaphore reuse
      VK_ASSERT(vkWaitForFences(device_, 1, &acquireFence_[currentImageIndex_], VK_TRUE, UINT64_MAX));
      VK_ASSERT(vkResetFences(device_, 1, &acquireFence_[currentImageIndex_]));

      acquireFence = acquireFence_[currentImageIndex_];
    }

    VkSemaphore acquireSemaphore = acquireSemaphore_[currentImageIndex_];
    // when timeout is set to UINT64_MAX, we wait until the next image has been acquired
    VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, acquireSemaphore, acquireFence, &currentImageIndex_);
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR && r != VK_ERROR_OUT_OF_DATE_KHR) {
      VK_ASSERT(r);
    }
    getNextImage_ = false;
    ctx_.immediate_->waitSemaphore(acquireSemaphore);
  }

  if (LVK_VERIFY(currentImageIndex_ < numSwapchainImages_)) {
    return swapchainTextures_[currentImageIndex_];
  }

  return {};
}

const VkSurfaceFormatKHR& lvk::VulkanSwapchain::getSurfaceFormat() const {
  return surfaceFormat_;
}

uint32_t lvk::VulkanSwapchain::getNumSwapchainImages() const {
  return numSwapchainImages_;
}

uint32_t lvk::VulkanSwapchain::getSwapchainCurrentImageIndex() const {
  return currentImageIndex_;
}

lvk::SurfaceTransform lvk::VulkanSwapchain::getSurfaceTransform() const {
  switch (preTransform_) {
  case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
    return SurfaceTransform_Rotate90;
  case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
    return SurfaceTransform_Rotate180;
  case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
    return SurfaceTransform_Rotate270;
  default:
    return SurfaceTransform_Identity;
  }
}

bool lvk::VulkanSwapchain::setCurrentPresentMode(VkPresentModeKHR mode) {
  for (uint32_t i = 0; i != numRegisteredPresentModes_; i++) {
    if (registeredPresentModes_[i] == mode) {
      currentPresentMode_ = mode;
      presentFenceInfo_.pNext = &presentModeInfo_; // switch to the new present mode in the next present() call
      return true;
    }
  }
  return false;
}

lvk::Result lvk::VulkanSwapchain::present(VkSemaphore waitSemaphore) {
  LVK_PROFILER_FUNCTION();

  LVK_PROFILER_ZONE("vkQueuePresent()", LVK_PROFILER_COLOR_PRESENT);
  if (ctx_.has_KHR_swapchain_maintenance1_ && !presentFence_[currentImageIndex_]) {
    presentFence_[currentImageIndex_] = lvk::createFence(device_, "Fence: present-fence");
  }
  presentFenceInfo_.pFences = &presentFence_[currentImageIndex_];
  const VkPresentInfoKHR pi = {
      .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
      .pNext = ctx_.has_KHR_swapchain_maintenance1_ ? &presentFenceInfo_ : nullptr,
      .waitSemaphoreCount = 1,
      .pWaitSemaphores = &waitSemaphore,
      .swapchainCount = 1u,
      .pSwapchains = &swapchain_,
      .pImageIndices = &currentImageIndex_,
  };
  VkResult r = vkQueuePresentKHR(graphicsQueue_, &pi);
  if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR && r != VK_ERROR_OUT_OF_DATE_KHR) {
    VK_ASSERT(r);
  }
  LVK_PROFILER_ZONE_END();

  // let acquire() gate reuse of this command buffer's slot until the present has consumed its wait semaphore
  ctx_.immediate_->setLastPresentSemaphore(waitSemaphore, presentFence_[currentImageIndex_]);

  // drop the previous present mode so we don't set it again in the next `present()` call if the present mode is not switched at runtime
  presentFenceInfo_.pNext = nullptr;

  // ready to call `acquireNextImage()` on the next `getCurrentVulkanTexture()`
  getNextImage_ = true;

  LVK_PROFILER_FRAME(nullptr);

  return Result();
}

lvk::VulkanImmediateCommands::VulkanImmediateCommands(VkDevice device,
                                                      uint32_t queueFamilyIndex,
                                                      bool has_EXT_device_fault,
                                                      const char* debugName)
: device_(device)
, queueFamilyIndex_(queueFamilyIndex)
, has_EXT_device_fault_(has_EXT_device_fault)
, debugName_(debugName ? debugName : "") {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_CREATE);

  vkGetDeviceQueue(device, queueFamilyIndex, 0, &queue_);

  const VkCommandPoolCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
      .queueFamilyIndex = queueFamilyIndex,
  };
  VK_ASSERT(vkCreateCommandPool(device, &ci, nullptr, &commandPool_));

  char objectName[256] = {0};
  (void)snprintf(objectName, sizeof(objectName) - 1, "Command Pool: %s", debugName_);
  VK_ASSERT(lvk::setDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_POOL, (uint64_t)commandPool_, objectName));

  const VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = commandPool_,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
  };

  for (uint32_t i = 0; i != kMaxCommandBuffers; i++) {
    CommandBufferWrapper& buf = buffers_[i];
    (void)snprintf(objectName, sizeof(objectName) - 1, "Semaphore: cmdbuf %u (%s)", i, debugName_);
    buf.semaphore_ = lvk::createSemaphore(device, objectName);
    VK_ASSERT(vkAllocateCommandBuffers(device, &ai, &buf.cmdBufAllocated_));
    (void)snprintf(objectName, sizeof(objectName) - 1, "Command Buffer: %u (%s)", i, debugName_);
    VK_ASSERT(lvk::setDebugObjectName(device, VK_OBJECT_TYPE_COMMAND_BUFFER, (uint64_t)buf.cmdBufAllocated_, objectName));
  }

  (void)snprintf(objectName, sizeof(objectName) - 1, "Semaphore: timeline (%s)", debugName_);
  submitTimelineSemaphore_ = lvk::createSemaphoreTimeline(device, 0, objectName);
}

lvk::VulkanImmediateCommands::~VulkanImmediateCommands() {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_DESTROY);

  waitAll();

  for (CommandBufferWrapper& buf : buffers_) {
    vkDestroySemaphore(device_, buf.semaphore_, nullptr);
  }

  vkDestroySemaphore(device_, submitTimelineSemaphore_, nullptr);
  vkDestroyCommandPool(device_, commandPool_, nullptr);
}

void lvk::VulkanImmediateCommands::purge() {
  LVK_PROFILER_FUNCTION();

  const uint64_t completedValue = getLastKnownCompletedValue();

  for (CommandBufferWrapper& buf : buffers_) {
    if (buf.cmdBuf_ == VK_NULL_HANDLE || buf.isEncoding_) {
      continue;
    }

    if (buf.signaledTimelineValue_ > completedValue) {
      continue; // still executing
    }

    VK_ASSERT(vkResetCommandBuffer(buf.cmdBuf_, VkCommandBufferResetFlags{0}));
    buf.cmdBuf_ = VK_NULL_HANDLE;
    numAvailableCommandBuffers_++;
  }
}

uint64_t lvk::VulkanImmediateCommands::getLastKnownCompletedValue() const {
  if (lastKnownCompletedValue_ >= lastSubmitHandle_.value_) {
    // every submission on this queue is known to have completed, and only submit() can raise the timeline any further
    return lastKnownCompletedValue_;
  }

  uint64_t value = 0;
  VK_ASSERT(vkGetSemaphoreCounterValue(device_, submitTimelineSemaphore_, &value));
  if (value > lastKnownCompletedValue_) {
    lastKnownCompletedValue_ = value;
  }
  return lastKnownCompletedValue_;
}

const lvk::VulkanImmediateCommands::CommandBufferWrapper& lvk::VulkanImmediateCommands::acquire() {
  LVK_PROFILER_FUNCTION();

  if (!numAvailableCommandBuffers_) {
    purge();
  }

  if (!numAvailableCommandBuffers_) {
    LLOGL("Waiting for command buffers...\n");
    LVK_PROFILER_ZONE("Waiting for command buffers...", LVK_PROFILER_COLOR_WAIT);
    // submissions complete in order, so the oldest one in flight always signals the next timeline value; waiting for it frees a slot
    wait({{{.queueFamilyIndex_ = queueFamilyIndex_, .value_ = lastKnownCompletedValue_ + 1}}});
    purge(); // wait() returns without purging if that value has been reached in the meantime
    LVK_PROFILER_ZONE_END();
  }

  VulkanImmediateCommands::CommandBufferWrapper* current = nullptr;

  // we are ok with any available buffer
  for (CommandBufferWrapper& buf : buffers_) {
    if (buf.cmdBuf_ == VK_NULL_HANDLE) {
      current = &buf;
      break;
    }
  }

  // make clang happy
  assert(current);

  LVK_ASSERT_MSG(numAvailableCommandBuffers_, "No available command buffers");
  LVK_ASSERT_MSG(current, "No available command buffers");
  LVK_ASSERT(current->cmdBufAllocated_ != VK_NULL_HANDLE);

  // wait for a pending present still using this slot's semaphore before reusing it (VUID-vkQueueSubmit2-semaphore-03868)
  if (current->semaphore_ == lastPresentSemaphore_ && lastPresentFence_) {
    VK_ASSERT(vkWaitForFences(device_, 1, &lastPresentFence_, VK_TRUE, UINT64_MAX));
    lastPresentSemaphore_ = VK_NULL_HANDLE;
    lastPresentFence_ = VK_NULL_HANDLE;
  }

  numAvailableCommandBuffers_--;

  current->cmdBuf_ = current->cmdBufAllocated_;
  current->isEncoding_ = true;
  const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  VK_ASSERT(vkBeginCommandBuffer(current->cmdBuf_, &bi));

  return *current;
}

void lvk::VulkanImmediateCommands::wait(const SubmitHandle handle) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_WAIT);

  if (handle.empty()) {
    vkDeviceWaitIdle(device_);
    return;
  }

  if (isReady(handle)) {
    return;
  }

  // a value from getNextSubmitHandle() may not be submitted yet; everything submitted so far is all there is to wait for
  const uint64_t waitValue = std::min<uint64_t>(handle.value_, lastSubmitHandle_.value_);
  const VkSemaphoreWaitInfo wi = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
      .semaphoreCount = 1,
      .pSemaphores = &submitTimelineSemaphore_,
      .pValues = &waitValue,
  };
  VK_ASSERT(vkWaitSemaphores(device_, &wi, UINT64_MAX));

  LVK_ASSERT(waitValue >= lastKnownCompletedValue_); // isReady() above refreshed the cache and found it below handle.value_
  lastKnownCompletedValue_ = waitValue;

  purge();
}

void lvk::VulkanImmediateCommands::waitAll() {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_WAIT);

  // the timeline is monotonic within a queue, so the newest submission's value covers every outstanding one
  const uint64_t waitValue = lastSubmitHandle_.value_;

  if (waitValue) {
    const VkSemaphoreWaitInfo wi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &submitTimelineSemaphore_,
        .pValues = &waitValue,
    };
    VK_ASSERT(vkWaitSemaphores(device_, &wi, UINT64_MAX));

    lastKnownCompletedValue_ = waitValue; // the whole queue has drained
  }

  purge();
}

bool lvk::VulkanImmediateCommands::isReady(const SubmitHandle handle) const {
  if (handle.value_ <= lastKnownCompletedValue_) {
    // a null handle, or a submission we already know has completed
    return true;
  }

  return getLastKnownCompletedValue() >= handle.value_;
}

lvk::SubmitHandle lvk::VulkanImmediateCommands::submit(const CommandBufferWrapper& wrapper) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_SUBMIT);
  LVK_ASSERT(wrapper.isEncoding_);
  VK_ASSERT(vkEndCommandBuffer(wrapper.cmdBuf_));

  // waits: swapchain-acquire + intra-queue chain + an optional cross-queue timeline wait (e.g. Dependencies::waitCompute)
  VkSemaphoreSubmitInfo waitSemaphores[3];
  uint32_t numWaitSemaphores = 0;
  if (waitSemaphore_.semaphore) {
    waitSemaphores[numWaitSemaphores++] = waitSemaphore_;
  }
  if (lastSubmitSemaphore_.semaphore) {
    waitSemaphores[numWaitSemaphores++] = lastSubmitSemaphore_;
  }
  if (waitTimeline_.semaphore) {
    waitSemaphores[numWaitSemaphores++] = waitTimeline_;
  }
  // Signals: per-slot binary semaphore (intra-queue chain / present) + the monotonic cross-queue timeline.
  // The next timeline value is one past the most recent submission's, which a SubmitHandle carries verbatim.
  const uint64_t timelineValue = lastSubmitHandle_.value_ + 1;
  const VkSemaphoreSubmitInfo signalSemaphores[] = {
      VkSemaphoreSubmitInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                            .semaphore = wrapper.semaphore_,
                            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
      VkSemaphoreSubmitInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                            .semaphore = submitTimelineSemaphore_,
                            .value = timelineValue,
                            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
  };
  wrapper.signaledTimelineValue_ = timelineValue;

  LVK_PROFILER_ZONE("vkQueueSubmit2()", LVK_PROFILER_COLOR_SUBMIT);
#if LVK_VULKAN_PRINT_COMMANDS
  LLOGL("%p vkQueueSubmit2()\n\n", wrapper.cmdBuf_);
#endif // LVK_VULKAN_PRINT_COMMANDS
  const VkCommandBufferSubmitInfo bufferSI = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = wrapper.cmdBuf_,
  };
  const VkSubmitInfo2 si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .waitSemaphoreInfoCount = numWaitSemaphores,
      .pWaitSemaphoreInfos = waitSemaphores,
      .commandBufferInfoCount = 1u,
      .pCommandBufferInfos = &bufferSI,
      .signalSemaphoreInfoCount = static_cast<uint32_t>(LVK_ARRAY_NUM_ELEMENTS(signalSemaphores)),
      .pSignalSemaphoreInfos = signalSemaphores,
  };
  const VkResult result = vkQueueSubmit2(queue_, 1u, &si, VK_NULL_HANDLE);
  if (has_EXT_device_fault_ && result == VK_ERROR_DEVICE_LOST) {
    VkDeviceFaultCountsEXT count = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT,
    };
    vkGetDeviceFaultInfoEXT(device_, &count, nullptr);
    std::vector<VkDeviceFaultAddressInfoEXT> addressInfo(count.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendorInfo(count.vendorInfoCount);
    std::vector<uint8_t> binary(count.vendorBinarySize);
    VkDeviceFaultInfoEXT info = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT,
        .pAddressInfos = addressInfo.data(),
        .pVendorInfos = vendorInfo.data(),
        .pVendorBinaryData = binary.data(),
    };
    vkGetDeviceFaultInfoEXT(device_, &count, &info);
    LLOGW("VK_ERROR_DEVICE_LOST: %s\n", info.description);
    for (const VkDeviceFaultAddressInfoEXT& aInfo : addressInfo) {
      VkDeviceSize lowerAddress = aInfo.reportedAddress & ~(aInfo.addressPrecision - 1);
      VkDeviceSize upperAddress = aInfo.reportedAddress | (aInfo.addressPrecision - 1);
      LLOGW("...address range [ %" PRIx64 ", %" PRIx64 " ]: %s\n",
            lowerAddress,
            upperAddress,
            getVkDeviceFaultAddressTypeString(aInfo.addressType));
    }
    for (const VkDeviceFaultVendorInfoEXT& vInfo : vendorInfo) {
      LLOGW("...caused by `%s` with error code %" PRIx64 " and data %" PRIx64 "\n",
            vInfo.description,
            vInfo.vendorFaultCode,
            vInfo.vendorFaultData);
    }
    const VkDeviceSize binarySize = count.vendorBinarySize;
    if (info.pVendorBinaryData && binarySize >= sizeof(VkDeviceFaultVendorBinaryHeaderVersionOneEXT)) {
      const VkDeviceFaultVendorBinaryHeaderVersionOneEXT* header =
          std::launder(reinterpret_cast<const VkDeviceFaultVendorBinaryHeaderVersionOneEXT*>(info.pVendorBinaryData));
      const char hexDigits[] = "0123456789abcdef";
      char uuid[VK_UUID_SIZE * 2 + 1] = {};
      for (uint32_t i = 0; i < VK_UUID_SIZE; ++i) {
        uuid[i * 2 + 0] = hexDigits[(header->pipelineCacheUUID[i] >> 4) & 0xF];
        uuid[i * 2 + 1] = hexDigits[header->pipelineCacheUUID[i] & 0xF];
      }
      LLOGW("VkDeviceFaultVendorBinaryHeaderVersionOne:");
      LLOGW("   headerSize        : %u\n", header->headerSize);
      LLOGW("   headerVersion     : %u\n", (uint32_t)header->headerVersion);
      LLOGW("   vendorID          : %u\n", header->vendorID);
      LLOGW("   deviceID          : %u\n", header->deviceID);
      LLOGW("   driverVersion     : %u\n", header->driverVersion);
      LLOGW("   pipelineCacheUUID : %s\n", uuid);
      if (header->applicationNameOffset && header->applicationNameOffset < binarySize) {
        LLOGW("   applicationName   : %s\n", (const char*)info.pVendorBinaryData + header->applicationNameOffset);
      }
      LLOGW("   applicationVersion: %i.%i.%i\n",
            VK_API_VERSION_MAJOR(header->applicationVersion),
            VK_API_VERSION_MINOR(header->applicationVersion),
            VK_API_VERSION_PATCH(header->applicationVersion));
      if (header->engineNameOffset && header->engineNameOffset < binarySize) {
        LLOGW("   engineName        : %s\n", (const char*)info.pVendorBinaryData + header->engineNameOffset);
      }
      LLOGW("   engineVersion     : %i.%i.%i\n",
            VK_API_VERSION_MAJOR(header->engineVersion),
            VK_API_VERSION_MINOR(header->engineVersion),
            VK_API_VERSION_PATCH(header->engineVersion));
      LLOGW("   apiVersion        : %i.%i.%i.%i\n",
            VK_API_VERSION_MAJOR(header->apiVersion),
            VK_API_VERSION_MINOR(header->apiVersion),
            VK_API_VERSION_PATCH(header->apiVersion),
            VK_API_VERSION_VARIANT(header->apiVersion));
    }
  }
  VK_ASSERT(result);
  LVK_PROFILER_ZONE_END();

  lastSubmitSemaphore_.semaphore = wrapper.semaphore_;
  lastSubmitHandle_ = {{{.queueFamilyIndex_ = queueFamilyIndex_, .value_ = timelineValue}}};
  waitSemaphore_.semaphore = VK_NULL_HANDLE;
  waitTimeline_.semaphore = VK_NULL_HANDLE;

  // reset
  wrapper.isEncoding_ = false;

  return lastSubmitHandle_;
}

void lvk::VulkanImmediateCommands::waitSemaphore(VkSemaphore semaphore) {
  LVK_ASSERT(waitSemaphore_.semaphore == VK_NULL_HANDLE);

  waitSemaphore_.semaphore = semaphore;
}

void lvk::VulkanImmediateCommands::waitTimelineSemaphore(VkSemaphore semaphore, uint64_t value) {
  LVK_ASSERT(waitTimeline_.semaphore == VK_NULL_HANDLE);

  waitTimeline_.semaphore = semaphore;
  waitTimeline_.value = value;
}

VkSemaphore lvk::VulkanImmediateCommands::acquireLastSubmitSemaphore() {
  return std::exchange(lastSubmitSemaphore_.semaphore, VK_NULL_HANDLE);
}

void lvk::VulkanImmediateCommands::setLastPresentSemaphore(VkSemaphore semaphore, VkFence presentFence) {
  lastPresentSemaphore_ = semaphore;
  lastPresentFence_ = presentFence;
}

lvk::SubmitHandle lvk::VulkanImmediateCommands::getLastSubmitHandle() const {
  return lastSubmitHandle_;
}

lvk::SubmitHandle lvk::VulkanImmediateCommands::getNextSubmitHandle() const {
  return {{{.queueFamilyIndex_ = queueFamilyIndex_, .value_ = lastSubmitHandle_.value_ + 1}}};
}

lvk::VulkanPipelineBuilder::VulkanPipelineBuilder()
: vertexInputState_(VkPipelineVertexInputStateCreateInfo{
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 0,
      .pVertexBindingDescriptions = nullptr,
      .vertexAttributeDescriptionCount = 0,
      .pVertexAttributeDescriptions = nullptr,
  })
, inputAssembly_({
      // primitive restart is dynamic state
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .flags = 0,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
  })
, rasterizationState_({
      // depth bias and its enable are dynamic state
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .flags = 0,
      .depthClampEnable = VK_FALSE,
      .rasterizerDiscardEnable = VK_FALSE,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
  })
, multisampleState_({
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      .sampleShadingEnable = VK_FALSE,
      .minSampleShading = 0.0f,
      .pSampleMask = nullptr,
      .alphaToCoverageEnable = VK_FALSE,
      .alphaToOneEnable = VK_FALSE,
  })
, tessellationState_({
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .flags = 0,
      .patchControlPoints = 0,
  }) {}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::dynamicState(VkDynamicState state, bool enable) {
  if (!enable) {
    return *this;
  }
  LVK_ASSERT(numDynamicStates_ < LVK_MAX_DYNAMIC_STATES);
  dynamicStates_[numDynamicStates_++] = state;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::createFlags(VkPipelineCreateFlags flags, bool enable) {
  if (enable) {
    flags_ |= flags;
  }
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::primitiveTopology(VkPrimitiveTopology topology) {
  inputAssembly_.topology = topology;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::rasterizationSamples(VkSampleCountFlagBits samples, float minSampleShading) {
  multisampleState_.rasterizationSamples = samples;
  multisampleState_.sampleShadingEnable = minSampleShading > 0 ? VK_TRUE : VK_FALSE;
  multisampleState_.minSampleShading = minSampleShading;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::alphaToCoverage(bool enable) {
  multisampleState_.alphaToCoverageEnable = enable ? VK_TRUE : VK_FALSE;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::cullMode(VkCullModeFlags mode) {
  rasterizationState_.cullMode = mode;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::frontFace(VkFrontFace mode) {
  rasterizationState_.frontFace = mode;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::polygonMode(VkPolygonMode mode) {
  rasterizationState_.polygonMode = mode;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::provokingVertex(VkProvokingVertexModeEXT mode, bool enable) {
  // the first vertex is what Vulkan does anyway, so it needs no structure in the rasterization state
  if (!enable || mode == VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT) {
    return *this;
  }
  provokingVertexState_ = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
      .pNext = rasterizationState_.pNext,
      .provokingVertexMode = mode,
  };
  rasterizationState_.pNext = &provokingVertexState_;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::vertexInputState(const VkPipelineVertexInputStateCreateInfo& state) {
  vertexInputState_ = state;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::viewMask(uint32_t mask) {
  viewMask_ = mask;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::colorAttachments(const VkPipelineColorBlendAttachmentState* states,
                                                                         const VkFormat* formats,
                                                                         uint32_t numColorAttachments) {
  LVK_ASSERT(states);
  LVK_ASSERT(formats);
  LVK_ASSERT(numColorAttachments <= LVK_ARRAY_NUM_ELEMENTS(colorBlendAttachmentStates_));
  LVK_ASSERT(numColorAttachments <= LVK_ARRAY_NUM_ELEMENTS(colorAttachmentFormats_));
  for (uint32_t i = 0; i != numColorAttachments; i++) {
    colorBlendAttachmentStates_[i] = states[i];
    colorAttachmentFormats_[i] = formats[i];
  }
  numColorAttachments_ = numColorAttachments;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::depthAttachmentFormat(VkFormat format) {
  depthAttachmentFormat_ = format;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::stencilAttachmentFormat(VkFormat format) {
  stencilAttachmentFormat_ = format;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::patchControlPoints(uint32_t numPoints) {
  tessellationState_.patchControlPoints = numPoints;
  return *this;
}

lvk::VulkanPipelineBuilder& lvk::VulkanPipelineBuilder::shaderStage(VkPipelineShaderStageCreateInfo stage) {
  // populated stage either has a real VkShaderModule (.module) or chains a VkShaderModuleCreateInfo via .pNext
  if (stage.pNext || stage.module) {
    LVK_ASSERT(numShaderStages_ < LVK_ARRAY_NUM_ELEMENTS(shaderStages_));
    shaderStages_[numShaderStages_++] = stage;
  }
  return *this;
}

VkResult lvk::VulkanPipelineBuilder::build(VkDevice device,
                                           VkPipelineCache pipelineCache,
                                           VkPipelineLayout pipelineLayout,
                                           VkPipeline* outPipeline,
                                           const char* debugName) noexcept {
  const VkPipelineDynamicStateCreateInfo dynamicState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = numDynamicStates_,
      .pDynamicStates = dynamicStates_,
  };
  // viewport and scissor can be NULL if the viewport state is dynamic
  // https://www.khronos.org/registry/vulkan/specs/1.3-extensions/man/html/VkPipelineViewportStateCreateInfo.html
  const VkPipelineViewportStateCreateInfo viewportState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = nullptr,
      .scissorCount = 1,
      .pScissors = nullptr,
  };
  const VkPipelineColorBlendStateCreateInfo colorBlendState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .logicOpEnable = VK_FALSE,
      .logicOp = VK_LOGIC_OP_COPY,
      .attachmentCount = numColorAttachments_,
      .pAttachments = colorBlendAttachmentStates_,
  };
  // all fields are dynamic state; the pointer itself is still required
  // (only allows NULL with VK_EXT_extended_dynamic_state3)
  const VkPipelineDepthStencilStateCreateInfo depthStencilState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
  };
  const VkPipelineRenderingCreateInfo renderingInfo = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR,
      .pNext = nullptr,
      .viewMask = viewMask_,
      .colorAttachmentCount = numColorAttachments_,
      .pColorAttachmentFormats = colorAttachmentFormats_,
      .depthAttachmentFormat = depthAttachmentFormat_,
      .stencilAttachmentFormat = stencilAttachmentFormat_,
  };

  const VkGraphicsPipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &renderingInfo,
      .flags = flags_,
      .stageCount = numShaderStages_,
      .pStages = shaderStages_,
      .pVertexInputState = &vertexInputState_,
      .pInputAssemblyState = &inputAssembly_,
      .pTessellationState = &tessellationState_,
      .pViewportState = &viewportState,
      .pRasterizationState = &rasterizationState_,
      .pMultisampleState = &multisampleState_,
      .pDepthStencilState = &depthStencilState,
      .pColorBlendState = &colorBlendState,
      .pDynamicState = &dynamicState,
      .layout = pipelineLayout,
      .renderPass = VK_NULL_HANDLE,
      .subpass = 0,
      .basePipelineHandle = VK_NULL_HANDLE,
      .basePipelineIndex = -1,
  };

#if defined(ANDROID)
  LLOGD("vkCreateGraphicsPipelines(): %s\n", debugName);
#endif // defined(ANDROID)
  const VkResult result = vkCreateGraphicsPipelines(device, pipelineCache, 1, &ci, nullptr, outPipeline);

  if (!LVK_VERIFY(result == VK_SUCCESS)) {
    return result;
  }

  numPipelinesCreated_++;

  // set debug name
  return lvk::setDebugObjectName(device, VK_OBJECT_TYPE_PIPELINE, (uint64_t)*outPipeline, debugName);
}

lvk::CommandBuffer::CommandBuffer(VulkanContext* ctx, VulkanImmediateCommands& immediate, uint32_t queueFamilyIndex)
: ctx_(ctx)
, wrapper_(&immediate.acquire())
, immediate_(&immediate)
, queueFamilyIndex_(queueFamilyIndex) {}

bool lvk::CommandBuffer::isComputeOnlyQueue() const {
  return ctx_->immediateCompute_ && immediate_ == ctx_->immediateCompute_.get();
}

lvk::CommandBuffer::~CommandBuffer() {
  // did you forget to call cmdEndRendering()?
  LVK_ASSERT(!isRendering_);
}

void lvk::CommandBuffer::addCrossQueueDependencies(const Dependencies& deps) {
  if (!ctx_->immediateCompute_) {
    return; // no async-compute queue: all work runs on graphics and the intra-queue chain orders it
  }

  // validate before any early-out so a foreign handle is caught on either queue, even though same-queue deps are ignored below
  for (SubmitHandle dep : deps.waitCompute) {
    LVK_ASSERT_MSG(dep.empty() || dep.queueFamilyIndex_ == ctx_->deviceQueues_.computeQueueFamilyIndex,
                   "Dependencies::waitCompute expects SubmitHandles produced by acquireCommandBuffer(dedicatedCompute = true)");
  }
  for (SubmitHandle dep : deps.waitGraphics) {
    LVK_ASSERT_MSG(dep.empty() || dep.queueFamilyIndex_ == ctx_->deviceQueues_.graphicsQueueFamilyIndex,
                   "Dependencies::waitGraphics expects SubmitHandles produced by acquireCommandBuffer(dedicatedCompute = false)");
  }

  // each queue only needs to wait on the *other* queue's timeline; same-queue ordering is the intra-queue chain's job
  const bool isCompute = immediate_ == ctx_->immediateCompute_.get();
  const ldr::Span<SubmitHandle> crossDeps = isCompute ? deps.waitGraphics : deps.waitCompute;
  uint64_t& waitValue = isCompute ? crossQueueGraphicsWaitValue_ : crossQueueComputeWaitValue_;

  // each queue signals one monotonic timeline, so waiting on the highest required value covers every dependency at once
  for (SubmitHandle dep : crossDeps) {
    if (dep.empty()) {
      continue;
    }
    waitValue = std::max<uint64_t>(waitValue, dep.value_);
  }
}

bool lvk::CommandBuffer::acquireOwnershipIfPending(lvk::VulkanImage& img, StageAccess dst) const {
  if (img.pendingAcquireSrcFamily_ == VK_QUEUE_FAMILY_IGNORED || img.pendingAcquireSrcFamily_ == queueFamilyIndex_) {
    return false;
  }

  // acquire half of a cross-queue ownership transfer: it must replay the producer's release layouts (src/dst) exactly
  dst = stripGraphicsStageAccess(dst, isComputeOnlyQueue());
  emitImageQFOTransfer(
      wrapper_->cmdBuf_, img, img.qfotSrcLayout_, img.qfotDstLayout_, StageAccess{}, dst, img.pendingAcquireSrcFamily_, queueFamilyIndex_);
  img.pendingAcquireSrcFamily_ = VK_QUEUE_FAMILY_IGNORED;
  img.ownerQueueFamily_ = queueFamilyIndex_;
  img.vkImageLayout_ = img.qfotDstLayout_;
  return true;
}

void lvk::CommandBuffer::cmdBarrier(const Barrier& barrier) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_BARRIER);

  LVK_ASSERT_MSG(!isRendering_, "cmdBarrier() must be called outside cmdBeginRendering()/cmdEndRendering()");

  const PipelineStageFlags allStages = barrier.srcStages | barrier.dstStages;

  LVK_ASSERT_MSG(!(allStages & (lvk::PipelineStageBits_RayTracing | lvk::PipelineStageBits_AccelStructBuild)) ||
                     ctx_->has_KHR_acceleration_structure_,
                 "Ray tracing stages require VK_KHR_acceleration_structure");
  LVK_ASSERT_MSG(!(allStages & (lvk::PipelineStageBits_Task | lvk::PipelineStageBits_Mesh)) || ctx_->has_EXT_mesh_shader_,
                 "Task and mesh stages require VK_EXT_mesh_shader");

  const bool computeOnlyQueue = isComputeOnlyQueue();

  // a compute-only queue supports neither the graphics stages nor the access types which belong to them
  StageAccess src = stripGraphicsStageAccess(
      {pipelineStageFlagsToVkPipelineStageFlags2(barrier.srcStages), accessFlagsToVkAccessFlags2(barrier.srcAccess)}, computeOnlyQueue);
  StageAccess dst = stripGraphicsStageAccess(
      {pipelineStageFlagsToVkPipelineStageFlags2(barrier.dstStages), accessFlagsToVkAccessFlags2(barrier.dstAccess)}, computeOnlyQueue);

  // an access mask needs at least one stage which supports it, so a fully stripped stage mask takes its access with it
  if (!src.stage) src.access = VK_ACCESS_2_NONE;
  if (!dst.stage) dst.access = VK_ACCESS_2_NONE;

  const VkMemoryBarrier2 memoryBarrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src.stage,
      .srcAccessMask = src.access,
      .dstStageMask = dst.stage,
      .dstAccessMask = dst.access,
  };
  const VkDependencyInfo depInfo = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memoryBarrier,
  };

  vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &depInfo);
}

void lvk::CommandBuffer::cmdTransitionToGeneral(const ldr::Span<TextureHandle>& textures, lvk::ShaderStage extraDstStage) const {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_BARRIER);

  StageAccess extraDstAccess = {};

  if (extraDstStage == lvk::Stage_Comp) {
    extraDstAccess.stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  }
  if (extraDstStage >= lvk::Stage_RayGen && extraDstStage <= lvk::Stage_Callable) {
    extraDstAccess.stage |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
  }

  for (TextureHandle handle : textures) {
    LVK_ASSERT(!handle.empty());
    lvk::VulkanImage& tex = *ctx_->texturesPool_.get(handle);

    StageAccess dst = getPipelineStageAccess(VK_IMAGE_LAYOUT_GENERAL);
    dst.stage |= extraDstAccess.stage;
    dst.access |= extraDstAccess.access;

    // Reading an image another queue released to us (e.g. compute reading a graphics-produced storage image): complete the acquire.
    const bool acquired = acquireOwnershipIfPending(tex, dst);

    if (!acquired && tex.ownerQueueFamily_ != VK_QUEUE_FAMILY_IGNORED && tex.ownerQueueFamily_ != queueFamilyIndex_) {
      // foreign-owned with no handoff armed: we are overwriting, so discard the stale contents instead of acquiring them
      tex.vkImageLayout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    }

    tex.transitionLayout(wrapper_->cmdBuf_,
                         VK_IMAGE_LAYOUT_GENERAL,
                         VkImageSubresourceRange{tex.getImageAspectFlags(), 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS},
                         extraDstAccess,
                         isComputeOnlyQueue());
    tex.ownerQueueFamily_ = queueFamilyIndex_;
  }
}

void lvk::CommandBuffer::cmdTransitionToRenderingLocalRead(const ldr::Span<TextureHandle>& textures) const {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_BARRIER);

  for (TextureHandle handle : textures) {
    const lvk::VulkanImage& img = *ctx_->texturesPool_.get(handle);

    LVK_ASSERT(!img.isSwapchainImage_);
    LVK_ASSERT_MSG(img.vkUsageFlags_ & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT,
                   "Input attachment texture must have VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT (lvk::TextureUsageBits_InputAttachment)");

    const VkImageAspectFlags flags = img.getImageAspectFlags();
    img.transitionLayout(wrapper_->cmdBuf_,
                         VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR,
                         VkImageSubresourceRange{flags, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
  }
}

void lvk::CommandBuffer::cmdTransitionToShaderReadOnly(const ldr::Span<TextureHandle>& textures, lvk::ShaderStage extraDstStage) const {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_BARRIER);

  StageAccess extraDstAccess = {};

  if (extraDstStage == lvk::Stage_Comp) {
    extraDstAccess.stage |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  }
  if (extraDstStage >= lvk::Stage_RayGen && extraDstStage <= lvk::Stage_Callable) {
    extraDstAccess.stage |= VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
  }

  for (TextureHandle handle : textures) {
    lvk::VulkanImage& img = *ctx_->texturesPool_.get(handle);

    LVK_ASSERT(!img.isSwapchainImage_);

    // transition only non-multisampled images - MSAA images cannot be accessed from shaders
    if (img.vkSamples_ != VK_SAMPLE_COUNT_1_BIT) {
      continue;
    }
    LVK_ASSERT_MSG(img.vkUsageFlags_ & VK_IMAGE_USAGE_SAMPLED_BIT,
                   "Texture must have VK_IMAGE_USAGE_SAMPLED_BIT (lvk::TextureUsageBits_Sampled)");

    StageAccess dst = getPipelineStageAccess(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    dst.stage |= extraDstAccess.stage;
    dst.access |= extraDstAccess.access;

    // Complete a pending cross-queue handoff (acquire half). It replays the producer's rendezvous layout.
    if (acquireOwnershipIfPending(img, dst) && img.vkImageLayout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
      continue; // acquired directly into the layout we need (e.g. compute->graphics handoff)
    }

    // Either no handoff, or acquired into a different rendezvous layout (e.g. GENERAL): finish with a same-queue transition.
    const VkImageAspectFlags flags = img.getImageAspectFlags();
    img.transitionLayout(wrapper_->cmdBuf_,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VkImageSubresourceRange{flags, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS},
                         extraDstAccess,
                         isComputeOnlyQueue());
    if (img.ownerQueueFamily_ == VK_QUEUE_FAMILY_IGNORED) {
      img.ownerQueueFamily_ = queueFamilyIndex_;
    }
  }
}

void lvk::CommandBuffer::cmdBindRayTracingPipeline(lvk::RayTracingPipelineHandle handle) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(!handle.empty() && ctx_->has_KHR_ray_tracing_pipeline_)) {
    return;
  }

  currentPipelineGraphics_ = {};
  currentPipelineCompute_ = {};
  currentPipelineRayTracing_ = handle;

  VkPipeline pipeline = ctx_->getVkPipeline(handle);

  const lvk::RayTracingPipelineState* rtps = ctx_->rayTracingPipelinesPool_.get(handle);

  LVK_ASSERT(rtps);
  LVK_ASSERT(pipeline != VK_NULL_HANDLE);

  if (lastPipelineBound_ != pipeline) {
    lastPipelineBound_ = pipeline;
    vkCmdBindPipeline(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipeline);
    if (rtps->stackSize_) {
      vkCmdSetRayTracingPipelineStackSizeKHR(wrapper_->cmdBuf_, rtps->stackSize_);
    }
    ctx_->checkAndUpdateDescriptorSets();
    ctx_->bindDefaultDescriptorSets(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, rtps->pipelineLayout_);
  }
}

void lvk::CommandBuffer::cmdBindComputePipeline(lvk::ComputePipelineHandle handle) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(!handle.empty())) {
    return;
  }

  currentPipelineGraphics_ = {};
  currentPipelineCompute_ = handle;
  currentPipelineRayTracing_ = {};

  VkPipeline pipeline = ctx_->getVkPipeline(handle);

  const lvk::ComputePipelineState* cps = ctx_->computePipelinesPool_.get(handle);

  LVK_ASSERT(cps);
  LVK_ASSERT(pipeline != VK_NULL_HANDLE);

  if (lastPipelineBound_ != pipeline) {
    lastPipelineBound_ = pipeline;
    vkCmdBindPipeline(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    ctx_->checkAndUpdateDescriptorSets();
    ctx_->bindDefaultDescriptorSets(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_COMPUTE, cps->pipelineLayout_);
  }
}

void lvk::CommandBuffer::cmdDispatch(const Dimensions& groupCount, const Dependencies& deps) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDispatch()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DISPATCH);

  LVK_ASSERT(!isRendering_);

  addCrossQueueDependencies(deps);
  cmdTransitionToShaderReadOnly(deps.sampledImages, Stage_Comp);
  cmdTransitionToGeneral(deps.storageImages, Stage_Comp);

  for (size_t i = 0; i != deps.buffers.size(); i++) {
    [[maybe_unused]] const lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(deps.buffers[i]);
    LVK_ASSERT_MSG(buf->vkUsageFlags_ & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   "Did you forget to specify BufferUsageBits_Storage on your buffer?");
    bufferBarrier(
        deps.buffers[i], pipelineStageFlagsToVkPipelineStageFlags2(deps.buffersSrcStages), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  }
  tensorBarriers(deps.tensors,
                 VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

  vkCmdDispatch(wrapper_->cmdBuf_, groupCount.width, groupCount.height, groupCount.depth);
}

void lvk::CommandBuffer::cmdDispatchIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, const Dependencies& deps) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDispatchIndirect()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DISPATCH);

  LVK_ASSERT(!isRendering_);

  addCrossQueueDependencies(deps);
  cmdTransitionToShaderReadOnly(deps.sampledImages, Stage_Comp);
  cmdTransitionToGeneral(deps.storageImages, Stage_Comp);

  for (size_t i = 0; i != deps.buffers.size(); i++) {
    [[maybe_unused]] const lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(deps.buffers[i]);
    LVK_ASSERT_MSG(buf->vkUsageFlags_ & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                   "Did you forget to specify BufferUsageBits_Storage on your buffer?");
    bufferBarrier(
        deps.buffers[i], pipelineStageFlagsToVkPipelineStageFlags2(deps.buffersSrcStages), VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  }
  tensorBarriers(deps.tensors,
                 VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT |
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);

  const lvk::VulkanBuffer* indBuf = ctx_->buffersPool_.get(indirectBuffer);

  LVK_ASSERT(indBuf);
  LVK_ASSERT(indBuf->vkUsageFlags_ & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
  LVK_ASSERT(indirectBufferOffset % sizeof(uint32_t) == 0);

  bufferBarrier(
      indirectBuffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);

  if (ctx_->has_KHR_device_address_commands_) {
    LVK_ASSERT(indBuf->vkDeviceAddress_);
    const VkDispatchIndirect2InfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
        .addressRange = {.address = indBuf->vkDeviceAddress_ + indirectBufferOffset, .size = sizeof(VkDispatchIndirectCommand)},
        .addressFlags = indBuf->getVkAddressCommandFlags(),
    };
    vkCmdDispatchIndirect2KHR(wrapper_->cmdBuf_, &info);
  } else {
    vkCmdDispatchIndirect(wrapper_->cmdBuf_, indBuf->vkBuffer_, indirectBufferOffset);
  }
}

void lvk::CommandBuffer::cmdPushDebugGroupLabel(const char* label, uint32_t colorRGBA) const {
  LVK_ASSERT(label);

  if (!label || !vkCmdBeginDebugUtilsLabelEXT) {
    return;
  }
  const VkDebugUtilsLabelEXT utilsLabel = {
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
      .pNext = nullptr,
      .pLabelName = label,
      .color = {float((colorRGBA >> 0) & 0xff) / 255.0f,
                float((colorRGBA >> 8) & 0xff) / 255.0f,
                float((colorRGBA >> 16) & 0xff) / 255.0f,
                float((colorRGBA >> 24) & 0xff) / 255.0f},
  };
  vkCmdBeginDebugUtilsLabelEXT(wrapper_->cmdBuf_, &utilsLabel);
}

void lvk::CommandBuffer::cmdInsertDebugEventLabel(const char* label, uint32_t colorRGBA) const {
  LVK_ASSERT(label);

  if (!label || !vkCmdInsertDebugUtilsLabelEXT) {
    return;
  }
  const VkDebugUtilsLabelEXT utilsLabel = {
      .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT,
      .pNext = nullptr,
      .pLabelName = label,
      .color = {float((colorRGBA >> 0) & 0xff) / 255.0f,
                float((colorRGBA >> 8) & 0xff) / 255.0f,
                float((colorRGBA >> 16) & 0xff) / 255.0f,
                float((colorRGBA >> 24) & 0xff) / 255.0f},
  };
  vkCmdInsertDebugUtilsLabelEXT(wrapper_->cmdBuf_, &utilsLabel);
}

void lvk::CommandBuffer::cmdPopDebugGroupLabel() const {
  if (!vkCmdEndDebugUtilsLabelEXT) {
    return;
  }
  vkCmdEndDebugUtilsLabelEXT(wrapper_->cmdBuf_);
}

void lvk::CommandBuffer::bufferBarrier(BufferHandle handle,
                                       VkPipelineStageFlags2 srcStage,
                                       VkPipelineStageFlags2 dstStage,
                                       VkDeviceSize offset,
                                       VkDeviceSize size) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_BARRIER);

  lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(handle);

  LVK_ASSERT(buf);

  const bool computeOnlyQueue = isComputeOnlyQueue();
  srcStage = stripGraphicsStages(srcStage, computeOnlyQueue);
  dstStage = stripGraphicsStages(dstStage, computeOnlyQueue);

  const VkBufferMemoryBarrier2 barrier = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = srcStage,
      .srcAccessMask = getBufferAccessFlags(srcStage),
      .dstStageMask = dstStage,
      .dstAccessMask = getBufferAccessFlags(dstStage),
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .buffer = buf->vkBuffer_,
      .offset = offset,
      .size = size,
  };

  const VkDependencyInfo depInfo = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &barrier,
  };

  vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &depInfo);
}

void lvk::CommandBuffer::cmdBeginRendering(const lvk::RenderPass& renderPass, const lvk::Framebuffer& fb, const Dependencies& deps) {
  LVK_PROFILER_FUNCTION();

  LVK_ASSERT(!isRendering_);

  isRendering_ = true;
  renderPassState_ = {
      .viewMask = renderPass.viewMask,
      .hasAttachmentFDM = fb.fragmentDensityMap.valid(),
      .hasAttachmentFSR = fb.shadingRateAttachment.valid(),
  };

  addCrossQueueDependencies(deps);
  cmdTransitionToShaderReadOnly(deps.sampledImages, {});
  cmdTransitionToGeneral(deps.storageImages, {});

  for (size_t i = 0; i != deps.buffers.size(); i++) {
    VkPipelineStageFlags2 dstStageFlags =
        VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
        (ctx_->has_EXT_mesh_shader_ ? VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT : 0);
    const lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(deps.buffers[i]);
    LVK_ASSERT(buf);
    if ((buf->vkUsageFlags_ & VK_BUFFER_USAGE_INDEX_BUFFER_BIT) || (buf->vkUsageFlags_ & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
      dstStageFlags |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
    }
    if (buf->vkUsageFlags_ & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) {
      dstStageFlags |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    }
    bufferBarrier(deps.buffers[i], pipelineStageFlagsToVkPipelineStageFlags2(deps.buffersSrcStages), dstStageFlags);
  }
  tensorBarriers(deps.tensors,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
                 VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT);

  const uint32_t numFbColorAttachments = fb.getNumColorAttachments();

  LVK_ASSERT(renderPass.getNumColorAttachments() == numFbColorAttachments);

  framebuffer_ = fb;

  // transition all the color attachments
  for (uint32_t i = 0; i != numFbColorAttachments; i++) {
    if (TextureHandle handle = fb.color[i].texture) {
      lvk::VulkanImage* colorTex = ctx_->texturesPool_.get(handle);
      transitionToColorAttachment(wrapper_->cmdBuf_, colorTex);
    }
    // handle MSAA
    if (TextureHandle handle = fb.color[i].resolveTexture) {
      lvk::VulkanImage* colorResolveTex = ctx_->texturesPool_.get(handle);
      colorResolveTex->isResolveAttachment = true;
      transitionToColorAttachment(wrapper_->cmdBuf_, colorResolveTex);
    }
  }
  // transition depth-stencil attachment
  TextureHandle depthTex = fb.depthStencil.texture;
  if (depthTex) {
    const lvk::VulkanImage& depthImg = *ctx_->texturesPool_.get(depthTex);
    LVK_ASSERT_MSG(depthImg.vkImageFormat_ != VK_FORMAT_UNDEFINED, "Invalid depth attachment format");
    LVK_ASSERT_MSG(depthImg.isDepthFormat_ || depthImg.isStencilFormat_, "Invalid depth attachment format");
    const VkImageAspectFlags flags = depthImg.getImageAspectFlags();
    depthImg.transitionLayout(wrapper_->cmdBuf_,
                              VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                              VkImageSubresourceRange{flags, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
  }
  // handle depth MSAA
  if (TextureHandle handle = fb.depthStencil.resolveTexture) {
    lvk::VulkanImage& depthResolveImg = *ctx_->texturesPool_.get(handle);
    LVK_ASSERT_MSG(depthResolveImg.isDepthFormat_, "Invalid resolve depth attachment format");
    depthResolveImg.isResolveAttachment = true;
    const VkImageAspectFlags flags = depthResolveImg.getImageAspectFlags();
    depthResolveImg.transitionLayout(wrapper_->cmdBuf_,
                                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                     VkImageSubresourceRange{flags, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
  }

  // calculate and transition input attachments
  {
    uint32_t i = 0;
    if (LVK_VERIFY(deps.inputAttachments.size() <= LVK_MAX_COLOR_ATTACHMENTS)) {
      cmdTransitionToRenderingLocalRead(deps.inputAttachments);
      for (; i != deps.inputAttachments.size(); i++) {
        const lvk::TextureHandle handle = deps.inputAttachments[i];
        const lvk::VulkanImage* tex = ctx_->texturesPool_.get(handle);
        LVK_ASSERT(tex);
        inputAttachments_.imageInfos[i] = {
            .sampler = VK_NULL_HANDLE,
            .imageView = tex->imageView_,
            .imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR,
        };
        inputAttachments_.writes[i] = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = VK_NULL_HANDLE, // ignored for push descriptors
            .dstBinding = i,
            .dstArrayElement = 0,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
            .pImageInfo = &inputAttachments_.imageInfos[i],
        };
      }
    }
    inputAttachments_.count = i;
  }

  VkSampleCountFlagBits colorSamples = VK_SAMPLE_COUNT_1_BIT;
  uint32_t mipLevel = 0;
  uint32_t fbWidth = 0;
  uint32_t fbHeight = 0;

  VkRenderingAttachmentInfo colorAttachments[LVK_MAX_COLOR_ATTACHMENTS];

  for (uint32_t i = 0; i != numFbColorAttachments; i++) {
    const lvk::Framebuffer::AttachmentDesc& attachment = fb.color[i];
    LVK_ASSERT(!attachment.texture.empty());

    lvk::VulkanImage& colorTexture = *ctx_->texturesPool_.get(attachment.texture);
    const lvk::RenderPass::AttachmentDesc& descColor = renderPass.color[i];
    if (mipLevel && descColor.level) {
      LVK_ASSERT_MSG(descColor.level == mipLevel, "All color attachments should have the same mip-level");
    }
    const VkExtent3D dim = colorTexture.vkExtent_;
    if (fbWidth) {
      LVK_ASSERT_MSG(dim.width == fbWidth, "All attachments should have the same width");
    }
    if (fbHeight) {
      LVK_ASSERT_MSG(dim.height == fbHeight, "All attachments should have the same height");
    }
    mipLevel = descColor.level;
    fbWidth = dim.width;
    fbHeight = dim.height;
    colorSamples = colorTexture.vkSamples_;
    colorAttachments[i] = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .pNext = nullptr,
        .imageView = colorTexture.getOrCreateVkImageViewForFramebuffer(*ctx_, descColor.level, descColor.layer, renderPassState_.viewMask),
        .imageLayout = colorTexture.vkImageLayout_, // VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .resolveMode = (colorSamples > 1) ? resolveModeToVkResolveModeFlagBits(descColor.resolveMode, VK_RESOLVE_MODE_FLAG_BITS_MAX_ENUM)
                                          : VK_RESOLVE_MODE_NONE,
        .resolveImageView = VK_NULL_HANDLE,
        .resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .loadOp = loadOpToVkAttachmentLoadOp(descColor.loadOp),
        .storeOp = storeOpToVkAttachmentStoreOp(descColor.storeOp),
    };
    memcpy(&colorAttachments[i].clearValue.color, &descColor.clearColor, sizeof(descColor.clearColor));
    // handle MSAA
    if (attachment.resolveTexture) {
      LVK_ASSERT(colorSamples > 1);
      LVK_ASSERT_MSG(colorAttachments[i].storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE,
                     "Multisampled attachments should have store op DONT_CARE");
      LVK_ASSERT_MSG(!attachment.resolveTexture.empty(), "Framebuffer attachment should contain a resolve texture");
      lvk::VulkanImage& colorResolveTexture = *ctx_->texturesPool_.get(attachment.resolveTexture);
      colorAttachments[i].resolveImageView =
          colorResolveTexture.getOrCreateVkImageViewForFramebuffer(*ctx_, descColor.level, descColor.layer, renderPassState_.viewMask);
      colorAttachments[i].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
  }

  VkRenderingAttachmentInfo depthAttachment = {};

  if (fb.depthStencil.texture) {
    lvk::VulkanImage& depthTexture = *ctx_->texturesPool_.get(fb.depthStencil.texture);
    const RenderPass::AttachmentDesc& descDepth = renderPass.depth;
    LVK_ASSERT_MSG(descDepth.level == mipLevel, "Depth attachment should have the same mip-level as color attachments");
    depthAttachment = {
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .pNext = nullptr,
        .imageView = depthTexture.getOrCreateVkImageViewForFramebuffer(*ctx_, descDepth.level, descDepth.layer, renderPassState_.viewMask),
        .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .resolveMode = VK_RESOLVE_MODE_NONE,
        .resolveImageView = VK_NULL_HANDLE,
        .resolveImageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .loadOp = loadOpToVkAttachmentLoadOp(descDepth.loadOp),
        .storeOp = storeOpToVkAttachmentStoreOp(descDepth.storeOp),
        .clearValue = {.depthStencil = {.depth = descDepth.clearDepth, .stencil = descDepth.clearStencil}},
    };
    // handle depth MSAA
    if (fb.depthStencil.resolveTexture) {
      LVK_ASSERT(depthTexture.vkSamples_ > 1);
      LVK_ASSERT(!numFbColorAttachments || depthTexture.vkSamples_ == colorSamples);
      const lvk::Framebuffer::AttachmentDesc& attachment = fb.depthStencil;
      LVK_ASSERT_MSG(!attachment.resolveTexture.empty(), "Framebuffer depth attachment should contain a resolve texture");
      lvk::VulkanImage& depthResolveTexture = *ctx_->texturesPool_.get(attachment.resolveTexture);
      depthAttachment.resolveImageView =
          depthResolveTexture.getOrCreateVkImageViewForFramebuffer(*ctx_, descDepth.level, descDepth.layer, renderPassState_.viewMask);
      depthAttachment.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
      depthAttachment.resolveMode =
          resolveModeToVkResolveModeFlagBits(descDepth.resolveMode, ctx_->vkPhysicalDeviceVulkan12Properties_.supportedDepthResolveModes);
    }
    const VkExtent3D dim = depthTexture.vkExtent_;
    if (fbWidth) {
      LVK_ASSERT_MSG(dim.width == fbWidth, "All attachments should have the same width");
    }
    if (fbHeight) {
      LVK_ASSERT_MSG(dim.height == fbHeight, "All attachments should have the same height");
    }
    mipLevel = descDepth.level;
    fbWidth = dim.width;
    fbHeight = dim.height;
  }

  LVK_ASSERT_MSG(fbWidth || (renderPass.attachmentlessWidth && renderPass.attachmentlessHeight),
                 "The framebuffer has no attachments: set RenderPass::attachmentlessWidth and RenderPass::attachmentlessHeight");

  const uint32_t width = fbWidth ? std::max(fbWidth >> mipLevel, 1u) : std::max(renderPass.attachmentlessWidth, 1u);
  const uint32_t height = fbHeight ? std::max(fbHeight >> mipLevel, 1u) : std::max(renderPass.attachmentlessHeight, 1u);
  const lvk::Viewport viewport = {0.0f, 0.0f, (float)width, (float)height, 0.0f, +1.0f};
  const lvk::ScissorRect scissor = {0, 0, width, height};

  VkRenderingAttachmentInfo stencilAttachment = depthAttachment;

  const bool isStencilFormat = (renderPass.stencil.loadOp != lvk::LoadOp_DontCare) || (renderPass.stencil.storeOp != lvk::StoreOp_DontCare);

  if (depthTex && isStencilFormat) {
    stencilAttachment.loadOp = loadOpToVkAttachmentLoadOp(renderPass.stencil.loadOp);
    stencilAttachment.storeOp = storeOpToVkAttachmentStoreOp(renderPass.stencil.storeOp);
    stencilAttachment.clearValue.depthStencil.stencil = renderPass.stencil.clearStencil;
  }

  const bool hasDepthAspect = depthTex && ctx_->texturesPool_.get(depthTex)->isDepthFormat_;

  // optional fragment density map (VK_EXT_fragment_density_map)
  const VkRenderingFragmentDensityMapAttachmentInfoEXT fragmentDensityMapInfo = [this, &fb]() {
    if (!fb.fragmentDensityMap)
      return VkRenderingFragmentDensityMapAttachmentInfoEXT{};

    LVK_ASSERT_MSG(ctx_->has_EXT_fragment_density_map_, "VK_EXT_fragment_density_map is not supported");
    LVK_ASSERT_MSG(ctx_->vkFragmentDensityMapFeatures_.fragmentDensityMapNonSubsampledImages,
                   "fragmentDensityMapNonSubsampledImages is required to use a fragment density map with LVK's non-subsampled attachments");
    const lvk::VulkanImage& fdmImage = *ctx_->texturesPool_.get(fb.fragmentDensityMap);
    LVK_ASSERT_MSG(fdmImage.vkUsageFlags_ & VK_IMAGE_USAGE_FRAGMENT_DENSITY_MAP_BIT_EXT,
                   "Fragment density map must be created with TextureUsageBits_FragmentDensityMap");
    fdmImage.transitionLayout(wrapper_->cmdBuf_,
                              VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT,
                              VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
    return VkRenderingFragmentDensityMapAttachmentInfoEXT{
        .sType = VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_INFO_EXT,
        .imageView = fdmImage.imageView_,
        .imageLayout = VK_IMAGE_LAYOUT_FRAGMENT_DENSITY_MAP_OPTIMAL_EXT,
    };
  }();

  // optional shading rate attachment (VK_KHR_fragment_shading_rate)
  const VkRenderingFragmentShadingRateAttachmentInfoKHR shadingRateInfo = [this, &fb]() {
    if (!fb.shadingRateAttachment)
      return VkRenderingFragmentShadingRateAttachmentInfoKHR{};

    const Dimensions& texelSize = fb.shadingRateAttachmentTexelSize;
    const Dimensions minTexelSize = ctx_->getShadingRateAttachmentMinTexelSize();
    const Dimensions maxTexelSize = ctx_->getShadingRateAttachmentMaxTexelSize();
    LVK_ASSERT_MSG(texelSize.width >= minTexelSize.width && texelSize.width <= maxTexelSize.width &&
                       texelSize.height >= minTexelSize.height && texelSize.height <= maxTexelSize.height,
                   "Framebuffer::shadingRateAttachmentTexelSize is outside min/maxFragmentShadingRateAttachmentTexelSize");
    const lvk::VulkanImage& sraImage = *ctx_->texturesPool_.get(fb.shadingRateAttachment);
    LVK_ASSERT_MSG(sraImage.vkUsageFlags_ & VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
                   "Shading rate attachment must be created with TextureUsageBits_ShadingRateAttachment");
    sraImage.transitionLayout(wrapper_->cmdBuf_,
                              VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
                              VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
    return VkRenderingFragmentShadingRateAttachmentInfoKHR{
        .sType = VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR,
        .imageView = sraImage.imageView_,
        .imageLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR,
        .shadingRateAttachmentTexelSize = {texelSize.width, texelSize.height},
    };
  }();

  const VkRenderingInfo renderingInfo = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .pNext = fb.fragmentDensityMap ? (const void*)&fragmentDensityMapInfo : (fb.shadingRateAttachment ? &shadingRateInfo : nullptr),
      .flags = 0,
      .renderArea = {VkOffset2D{(int32_t)scissor.x, (int32_t)scissor.y}, VkExtent2D{scissor.width, scissor.height}},
      .layerCount = renderPass.layerCount,
      .viewMask = renderPass.viewMask,
      .colorAttachmentCount = numFbColorAttachments,
      .pColorAttachments = colorAttachments,
      .pDepthAttachment = hasDepthAspect ? &depthAttachment : nullptr,
      .pStencilAttachment = (depthTex && isStencilFormat) ? &stencilAttachment : nullptr,
  };

  cmdBindViewport(viewport);
  cmdBindScissorRect(scissor);
  cmdBindDepthState({});
  cmdSetDepthBounds(0.0f, 1.0f);
  cmdBindStencilState({});

  ctx_->checkAndUpdateDescriptorSets();

  vkCmdSetDepthCompareOp(wrapper_->cmdBuf_, VK_COMPARE_OP_ALWAYS);
  vkCmdSetDepthBiasEnable(wrapper_->cmdBuf_, VK_FALSE);
  vkCmdSetPrimitiveRestartEnable(wrapper_->cmdBuf_, VK_FALSE);

  if (ctx_->has_KHR_fragment_shading_rate_) {
    // the dynamic state is enabled on every pipeline, so it must be set before any draw; 1x1 is the full rate and is always supported
    cmdSetFragmentShadingRate({}, ShadingRateCombinerOp_Keep, ShadingRateCombinerOp_Keep);
  }

  vkCmdBeginRendering(wrapper_->cmdBuf_, &renderingInfo);
}

void lvk::CommandBuffer::cmdEndRendering() {
  LVK_ASSERT(isRendering_);

  isRendering_ = false;

  vkCmdEndRendering(wrapper_->cmdBuf_);

  framebuffer_ = {};
}

void lvk::CommandBuffer::cmdNextSubpass() {
  LVK_ASSERT(isRendering_);

  const VkMemoryBarrier2 memoryBarrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
  };

  const VkDependencyInfo dependencyInfo = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memoryBarrier,
  };

  vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &dependencyInfo);
}

void lvk::CommandBuffer::cmdBindViewport(const Viewport& viewport) {
  // https://www.saschawillems.de/blog/2019/03/29/flipping-the-vulkan-viewport/
  const VkViewport vp = {
      .x = viewport.x, // float x;
      .y = viewport.y + viewport.height, // float y; the bottom edge of the rect, correct for any viewport.y
      .width = viewport.width, // float width;
      .height = -viewport.height, // float height;
      .minDepth = viewport.minDepth, // float minDepth;
      .maxDepth = viewport.maxDepth, // float maxDepth;
  };
  vkCmdSetViewport(wrapper_->cmdBuf_, 0, 1, &vp);
}

void lvk::CommandBuffer::cmdBindScissorRect(const ScissorRect& rect) {
  const VkRect2D scissor = {
      VkOffset2D{(int32_t)rect.x, (int32_t)rect.y},
      VkExtent2D{rect.width, rect.height},
  };
  vkCmdSetScissor(wrapper_->cmdBuf_, 0, 1, &scissor);
}

void lvk::CommandBuffer::cmdBindRenderPipeline(lvk::RenderPipelineHandle handle) {
  if (!LVK_VERIFY(!handle.empty())) {
    return;
  }

  currentPipelineGraphics_ = handle;
  currentPipelineCompute_ = {};
  currentPipelineRayTracing_ = {};

  const lvk::RenderPipelineState* rps = ctx_->renderPipelinesPool_.get(handle);

  LVK_ASSERT(rps);

  const bool hasDepthAttachmentPipeline = rps->desc_.depthFormat != Format_Invalid;
  const bool hasDepthAttachmentPass = !framebuffer_.depthStencil.texture.empty() &&
                                      ctx_->texturesPool_.get(framebuffer_.depthStencil.texture)->isDepthFormat_;

  // VK_EXT_dynamic_rendering_unused_attachments allows the depth attachments of a render pass and a render pipeline to mismatch
  if (hasDepthAttachmentPipeline != hasDepthAttachmentPass && !ctx_->has_EXT_dynamic_rendering_unused_attachments_) {
    LVK_ASSERT(false);
    LLOGW("Make sure your render pass and render pipeline both have matching depth attachments");
  }

  VkPipeline pipeline = ctx_->getVkPipeline(handle, renderPassState_);

  LVK_ASSERT(pipeline != VK_NULL_HANDLE);

  if (lastPipelineBound_ != pipeline) {
    lastPipelineBound_ = pipeline;
    vkCmdBindPipeline(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    ctx_->bindDefaultDescriptorSets(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_GRAPHICS, rps->pipelineLayout_);
    if (inputAttachments_.count) {
      vkCmdPushDescriptorSet(wrapper_->cmdBuf_,
                             VK_PIPELINE_BIND_POINT_GRAPHICS,
                             rps->pipelineLayout_,
                             kDescriptorSet_InputAttachments,
                             inputAttachments_.count,
                             inputAttachments_.writes);
    }
  }
}

void lvk::CommandBuffer::cmdBindDepthState(const DepthState& desc) {
  LVK_PROFILER_FUNCTION();

  const VkCompareOp op = compareOpToVkCompareOp(desc.compareOp);
  vkCmdSetDepthWriteEnable(wrapper_->cmdBuf_, desc.isDepthWriteEnabled ? VK_TRUE : VK_FALSE);
  vkCmdSetDepthTestEnable(wrapper_->cmdBuf_, (op != VK_COMPARE_OP_ALWAYS || desc.isDepthWriteEnabled) ? VK_TRUE : VK_FALSE);
  vkCmdSetDepthBoundsTestEnable(wrapper_->cmdBuf_, desc.isDepthBoundsTestEnabled ? VK_TRUE : VK_FALSE);

  if (desc.isDepthBoundsTestEnabled) {
    LVK_ASSERT_MSG(ctx_->supportsDepthBounds(), "The depth bounds test requires the `depthBounds` feature (see supportsDepthBounds())");
  }

#if defined(ANDROID)
  // This is a workaround for the issue.
  // On Android (Mali-G715-Immortalis MC11 v1.r38p1-01eac0.c1a71ccca2acf211eb87c5db5322f569)
  // if depth-stencil texture is not set, call of vkCmdSetDepthCompareOp leads to disappearing of all content.
  if (!framebuffer_.depthStencil.texture) {
    return;
  }
#endif
  vkCmdSetDepthCompareOp(wrapper_->cmdBuf_, op);
}

void lvk::CommandBuffer::cmdBindStencilState(const StencilState& state) {
  LVK_PROFILER_FUNCTION();

  vkCmdSetStencilTestEnable(wrapper_->cmdBuf_, state.enable ? VK_TRUE : VK_FALSE);

  if (!state.enable) {
    // the rest of the stencil state is only required while the test is enabled
    return;
  }

  const StencilFaceState& front = state.front;
  const StencilFaceState& back = state.back;

  const VkStencilOp frontFailOp = stencilOpToVkStencilOp(front.stencilFailureOp);
  const VkStencilOp frontPassOp = stencilOpToVkStencilOp(front.depthStencilPassOp);
  const VkStencilOp frontDepthFailOp = stencilOpToVkStencilOp(front.depthFailureOp);
  const VkCompareOp frontCompareOp = compareOpToVkCompareOp(front.stencilCompareOp);
  const VkStencilOp backFailOp = stencilOpToVkStencilOp(back.stencilFailureOp);
  const VkStencilOp backPassOp = stencilOpToVkStencilOp(back.depthStencilPassOp);
  const VkStencilOp backDepthFailOp = stencilOpToVkStencilOp(back.depthFailureOp);
  const VkCompareOp backCompareOp = compareOpToVkCompareOp(back.stencilCompareOp);

  vkCmdSetStencilCompareMask(wrapper_->cmdBuf_, VK_STENCIL_FACE_FRONT_BIT, front.readMask);
  vkCmdSetStencilWriteMask(wrapper_->cmdBuf_, VK_STENCIL_FACE_FRONT_BIT, front.writeMask);
  vkCmdSetStencilReference(wrapper_->cmdBuf_, VK_STENCIL_FACE_FRONT_BIT, front.reference);
  vkCmdSetStencilCompareMask(wrapper_->cmdBuf_, VK_STENCIL_FACE_BACK_BIT, back.readMask);
  vkCmdSetStencilWriteMask(wrapper_->cmdBuf_, VK_STENCIL_FACE_BACK_BIT, back.writeMask);
  vkCmdSetStencilReference(wrapper_->cmdBuf_, VK_STENCIL_FACE_BACK_BIT, back.reference);

  vkCmdSetStencilOp(wrapper_->cmdBuf_, VK_STENCIL_FACE_FRONT_BIT, frontFailOp, frontPassOp, frontDepthFailOp, frontCompareOp);
  vkCmdSetStencilOp(wrapper_->cmdBuf_, VK_STENCIL_FACE_BACK_BIT, backFailOp, backPassOp, backDepthFailOp, backCompareOp);
}

void lvk::CommandBuffer::cmdBindVertexBuffer(uint32_t index, BufferHandle buffer, uint64_t bufferOffset, uint64_t bufferSize) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(!buffer.empty())) {
    return;
  }

  lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(buffer);

  LVK_ASSERT(buf->vkUsageFlags_ & VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);

  vkCmdBindVertexBuffers2(wrapper_->cmdBuf_, index, 1, &buf->vkBuffer_, &bufferOffset, &bufferSize, nullptr);
}

void lvk::CommandBuffer::cmdBindIndexBuffer(BufferHandle indexBuffer, IndexFormat indexFormat, uint64_t bufferOffset, uint64_t bufferSize) {
  lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(indexBuffer);

  LVK_ASSERT(!buf || buf->vkUsageFlags_ & VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
  LVK_ASSERT_MSG(buf || ctx_->has_KHR_maintenance6_, "An empty index buffer requires `.maintenance6`");
  LVK_ASSERT_MSG(buf || bufferOffset == 0, "An empty index buffer requires a zero `bufferOffset`");

  const VkIndexType type = indexFormatToVkIndexType(indexFormat);
  const VkBuffer vkBuffer = buf ? buf->vkBuffer_ : VK_NULL_HANDLE;

  if (ctx_->workaround_noMaintenance5_) {
    // VK_KHR_maintenance5 (which exposes vkCmdBindIndexBuffer2KHR) isn't advertised on Quest 3:
    // fall back to the original entry point; bufferSize is ignored (full buffer from offset is used)
    vkCmdBindIndexBuffer(wrapper_->cmdBuf_, vkBuffer, bufferOffset, type);
  } else {
    vkCmdBindIndexBuffer2(wrapper_->cmdBuf_, vkBuffer, bufferOffset, bufferSize, type);
  }
}

void lvk::CommandBuffer::cmdPushConstants(const void* data, size_t size, size_t offset) {
  LVK_PROFILER_FUNCTION();

  LVK_ASSERT(size % 4 == 0); // VUID-vkCmdPushConstants-size-00369: size must be a multiple of 4

  // check push constant size is within max size
  const VkPhysicalDeviceLimits& limits = ctx_->getVkPhysicalDeviceProperties().limits;
  if (!LVK_VERIFY(size + offset <= limits.maxPushConstantsSize)) {
    LLOGW("Push constants size exceeded %u (max %u bytes)", size + offset, limits.maxPushConstantsSize);
  }

  if (currentPipelineGraphics_.empty() && currentPipelineCompute_.empty() && currentPipelineRayTracing_.empty()) {
    LVK_ASSERT_MSG(false, "No pipeline bound - cannot set push constants");
    return;
  }

  const lvk::RenderPipelineState* stateGraphics = ctx_->renderPipelinesPool_.get(currentPipelineGraphics_);
  const lvk::ComputePipelineState* stateCompute = ctx_->computePipelinesPool_.get(currentPipelineCompute_);
  const lvk::RayTracingPipelineState* stateRayTracing = ctx_->rayTracingPipelinesPool_.get(currentPipelineRayTracing_);

  LVK_ASSERT(stateGraphics || stateCompute || stateRayTracing);

  VkPipelineLayout layout = stateGraphics ? stateGraphics->pipelineLayout_
                                          : (stateCompute ? stateCompute->pipelineLayout_ : stateRayTracing->pipelineLayout_);
  VkShaderStageFlags shaderStageFlags = stateGraphics ? stateGraphics->shaderStageFlags_
                                                      : (stateCompute ? VK_SHADER_STAGE_COMPUTE_BIT : stateRayTracing->shaderStageFlags_);

  vkCmdPushConstants(wrapper_->cmdBuf_, layout, shaderStageFlags, (uint32_t)offset, (uint32_t)size, data);
}

void lvk::CommandBuffer::cmdFillBuffer(BufferHandle buffer, size_t bufferOffset, size_t size, uint32_t data) {
  LVK_PROFILER_FUNCTION();
  LVK_ASSERT(buffer.valid());
  LVK_ASSERT(size);
  LVK_ASSERT((size == VK_WHOLE_SIZE) || (size % 4 == 0));
  LVK_ASSERT(bufferOffset % 4 == 0);

  lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(buffer);

  bufferBarrier(buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);

  if (ctx_->has_KHR_device_address_commands_ && buf->vkDeviceAddress_) {
    // vkCmdFillBuffer() is a legacy command when VK_KHR_device_address_commands is enabled
    const VkDeviceAddressRangeKHR range = {
        .address = buf->vkDeviceAddress_ + bufferOffset,
        .size = size == VK_WHOLE_SIZE ? (buf->bufferSize_ - bufferOffset) & ~VkDeviceSize(3) : size,
    };
    vkCmdFillMemoryKHR(wrapper_->cmdBuf_, &range, buf->getVkAddressCommandFlags(), data);
  } else {
    vkCmdFillBuffer(wrapper_->cmdBuf_, buf->vkBuffer_, bufferOffset, size, data);
  }

  VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

  if (buf->vkUsageFlags_ & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) {
    dstStage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  }
  if (buf->vkUsageFlags_ & (VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
    dstStage |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
  }

  bufferBarrier(buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT, dstStage);
}

void lvk::CommandBuffer::cmdCopyBuffer(BufferHandle srcBuffer, BufferHandle dstBuffer, size_t srcOffset, size_t dstOffset, size_t size) {
  LVK_PROFILER_FUNCTION();
  LVK_ASSERT(srcBuffer.valid());
  LVK_ASSERT(dstBuffer.valid());
  LVK_ASSERT(size);
  // Check buffer regions do not overlap
  if (srcBuffer == dstBuffer) {
    if (srcOffset < dstOffset) {
      LVK_ASSERT(dstOffset - srcOffset >= size);
    } else {
      LVK_ASSERT(srcOffset - dstOffset >= size);
    }
  }

  lvk::VulkanBuffer* srcBuf = ctx_->buffersPool_.get(srcBuffer);
  lvk::VulkanBuffer* dstBuf = ctx_->buffersPool_.get(dstBuffer);

  bufferBarrier(srcBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);
  bufferBarrier(dstBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);

  const bool hasDeviceAddresses = srcBuf->vkDeviceAddress_ && dstBuf->vkDeviceAddress_;

  if (ctx_->has_KHR_device_address_commands_ && hasDeviceAddresses) {
    // vkCmdCopyBuffer2() is a legacy command when VK_KHR_device_address_commands is enabled
    const VkDeviceMemoryCopyKHR memoryCopy = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
        .srcRange = {.address = srcBuf->vkDeviceAddress_ + srcOffset, .size = size},
        .srcFlags = srcBuf->getVkAddressCommandFlags(),
        .dstRange = {.address = dstBuf->vkDeviceAddress_ + dstOffset, .size = size},
        .dstFlags = dstBuf->getVkAddressCommandFlags(),
    };
    const VkCopyDeviceMemoryInfoKHR copyInfo = {
        .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
        .regionCount = 1,
        .pRegions = &memoryCopy,
    };
    vkCmdCopyMemoryKHR(wrapper_->cmdBuf_, &copyInfo);
  } else {
    const VkBufferCopy2 copyRegion = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2,
        .srcOffset = srcOffset,
        .dstOffset = dstOffset,
        .size = size,
    };
    const VkCopyBufferInfo2 copyInfo = {
        .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2,
        .srcBuffer = srcBuf->vkBuffer_,
        .dstBuffer = dstBuf->vkBuffer_,
        .regionCount = 1,
        .pRegions = &copyRegion,
    };
    vkCmdCopyBuffer2(wrapper_->cmdBuf_, &copyInfo);
  }

  VkPipelineStageFlags2 srcStage = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

  if (srcBuf->vkUsageFlags_ & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) {
    srcStage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  }
  if (srcBuf->vkUsageFlags_ & (VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
    srcStage |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
  }

  VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

  if (dstBuf->vkUsageFlags_ & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) {
    dstStage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  }
  if (dstBuf->vkUsageFlags_ & (VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
    dstStage |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
  }

  bufferBarrier(srcBuffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT, srcStage);
  bufferBarrier(dstBuffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT, dstStage);
}

void lvk::CommandBuffer::cmdUpdateBuffer(BufferHandle buffer, size_t bufferOffset, size_t size, const void* data) {
  LVK_PROFILER_FUNCTION();
  LVK_ASSERT(buffer.valid());
  LVK_ASSERT(data);
  LVK_ASSERT(size && size <= 65536);
  LVK_ASSERT(size % 4 == 0);
  LVK_ASSERT(bufferOffset % 4 == 0);

  lvk::VulkanBuffer* buf = ctx_->buffersPool_.get(buffer);

  bufferBarrier(buffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);

  if (ctx_->has_KHR_device_address_commands_ && buf->vkDeviceAddress_) {
    // vkCmdUpdateBuffer() is a legacy command when VK_KHR_device_address_commands is enabled
    const VkDeviceAddressRangeKHR range = {.address = buf->vkDeviceAddress_ + bufferOffset, .size = size};
    vkCmdUpdateMemoryKHR(wrapper_->cmdBuf_, &range, buf->getVkAddressCommandFlags(), size, data);
  } else {
    vkCmdUpdateBuffer(wrapper_->cmdBuf_, buf->vkBuffer_, bufferOffset, size, data);
  }

  VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;

  if (buf->vkUsageFlags_ & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT) {
    dstStage |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
  }
  if (buf->vkUsageFlags_ & (VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT)) {
    dstStage |= VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
  }

  bufferBarrier(buffer, VK_PIPELINE_STAGE_2_TRANSFER_BIT, dstStage);
}

void lvk::CommandBuffer::cmdDraw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t baseInstance) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDraw()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  if (vertexCount == 0) {
    return;
  }

  vkCmdDraw(wrapper_->cmdBuf_, vertexCount, instanceCount, firstVertex, baseInstance);
}

void lvk::CommandBuffer::cmdDrawIndexed(uint32_t indexCount,
                                        uint32_t instanceCount,
                                        uint32_t firstIndex,
                                        int32_t vertexOffset,
                                        uint32_t baseInstance) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDrawIndexed()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  if (indexCount == 0) {
    return;
  }

  LVK_ASSERT(ctx_->awaitingCreation_ == false);

  vkCmdDrawIndexed(wrapper_->cmdBuf_, indexCount, instanceCount, firstIndex, vertexOffset, baseInstance);
}

void lvk::CommandBuffer::cmdDrawIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, uint32_t drawCount, uint32_t stride) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDrawIndirect()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  lvk::VulkanBuffer* bufIndirect = ctx_->buffersPool_.get(indirectBuffer);

  LVK_ASSERT(bufIndirect);

  stride = stride ? stride : sizeof(VkDrawIndirectCommand);

  if (ctx_->has_KHR_device_address_commands_) {
    LVK_ASSERT(bufIndirect->vkDeviceAddress_);
    const VkDrawIndirect2InfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
        .addressRange = {.address = bufIndirect->vkDeviceAddress_ + indirectBufferOffset,
                         .size = bufIndirect->bufferSize_ - indirectBufferOffset,
                         .stride = stride},
        .addressFlags = bufIndirect->getVkAddressCommandFlags(),
        .drawCount = drawCount,
    };
    vkCmdDrawIndirect2KHR(wrapper_->cmdBuf_, &info);
  } else {
    vkCmdDrawIndirect(wrapper_->cmdBuf_, bufIndirect->vkBuffer_, indirectBufferOffset, drawCount, stride);
  }
}

void lvk::CommandBuffer::cmdDrawIndexedIndirect(BufferHandle indirectBuffer,
                                                size_t indirectBufferOffset,
                                                uint32_t drawCount,
                                                uint32_t stride) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDrawIndexedIndirect()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  lvk::VulkanBuffer* bufIndirect = ctx_->buffersPool_.get(indirectBuffer);

  LVK_ASSERT(bufIndirect);

  stride = stride ? stride : sizeof(VkDrawIndexedIndirectCommand);

  if (ctx_->has_KHR_device_address_commands_) {
    LVK_ASSERT(bufIndirect->vkDeviceAddress_);
    const VkDrawIndirect2InfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
        .addressRange = {.address = bufIndirect->vkDeviceAddress_ + indirectBufferOffset,
                         .size = bufIndirect->bufferSize_ - indirectBufferOffset,
                         .stride = stride},
        .addressFlags = bufIndirect->getVkAddressCommandFlags(),
        .drawCount = drawCount,
    };
    vkCmdDrawIndexedIndirect2KHR(wrapper_->cmdBuf_, &info);
  } else {
    vkCmdDrawIndexedIndirect(wrapper_->cmdBuf_, bufIndirect->vkBuffer_, indirectBufferOffset, drawCount, stride);
  }
}

void lvk::CommandBuffer::cmdDrawIndexedIndirectCount(BufferHandle indirectBuffer,
                                                     size_t indirectBufferOffset,
                                                     BufferHandle countBuffer,
                                                     size_t countBufferOffset,
                                                     uint32_t maxDrawCount,
                                                     uint32_t stride) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDrawIndexedIndirectCount()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  lvk::VulkanBuffer* bufIndirect = ctx_->buffersPool_.get(indirectBuffer);
  lvk::VulkanBuffer* bufCount = ctx_->buffersPool_.get(countBuffer);

  LVK_ASSERT(bufIndirect);
  LVK_ASSERT(bufCount);

  stride = stride ? stride : sizeof(VkDrawIndexedIndirectCommand);

  if (ctx_->has_KHR_device_address_commands_) {
    LVK_ASSERT(bufIndirect->vkDeviceAddress_);
    LVK_ASSERT(bufCount->vkDeviceAddress_);
    const VkDrawIndirectCount2InfoKHR info = {
        .sType = VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
        .addressRange = {.address = bufIndirect->vkDeviceAddress_ + indirectBufferOffset,
                         .size = bufIndirect->bufferSize_ - indirectBufferOffset,
                         .stride = stride},
        .addressFlags = bufIndirect->getVkAddressCommandFlags(),
        .countAddressRange = {.address = bufCount->vkDeviceAddress_ + countBufferOffset, .size = sizeof(uint32_t)},
        .countAddressFlags = bufCount->getVkAddressCommandFlags(),
        .maxDrawCount = maxDrawCount,
    };
    vkCmdDrawIndexedIndirectCount2KHR(wrapper_->cmdBuf_, &info);
  } else {
    vkCmdDrawIndexedIndirectCount(wrapper_->cmdBuf_,
                                  bufIndirect->vkBuffer_,
                                  indirectBufferOffset,
                                  bufCount->vkBuffer_,
                                  countBufferOffset,
                                  maxDrawCount,
                                  stride);
  }
}

void lvk::CommandBuffer::cmdDrawMeshTasks(const Dimensions& threadgroupCount) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDrawMeshTasks()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  LVK_ASSERT_MSG(ctx_->has_EXT_mesh_shader_, "Mesh shaders not supported\n");

  vkCmdDrawMeshTasksEXT(wrapper_->cmdBuf_, threadgroupCount.width, threadgroupCount.height, threadgroupCount.depth);
}

void lvk::CommandBuffer::cmdDrawMeshTasksIndirect(BufferHandle indirectBuffer,
                                                  size_t indirectBufferOffset,
                                                  uint32_t drawCount,
                                                  uint32_t stride) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDrawMeshTasksIndirect()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  LVK_ASSERT_MSG(ctx_->has_EXT_mesh_shader_, "Mesh shaders not supported\n");

  lvk::VulkanBuffer* bufIndirect = ctx_->buffersPool_.get(indirectBuffer);

  LVK_ASSERT(bufIndirect);

  vkCmdDrawMeshTasksIndirectEXT(wrapper_->cmdBuf_,
                                bufIndirect->vkBuffer_,
                                indirectBufferOffset,
                                drawCount,
                                stride ? stride : sizeof(VkDrawMeshTasksIndirectCommandEXT));
}

void lvk::CommandBuffer::cmdDrawMeshTasksIndirectCount(BufferHandle indirectBuffer,
                                                       size_t indirectBufferOffset,
                                                       BufferHandle countBuffer,
                                                       size_t countBufferOffset,
                                                       uint32_t maxDrawCount,
                                                       uint32_t stride) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDrawMeshTasksIndirectCount()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DRAW);

  LVK_ASSERT_MSG(ctx_->has_EXT_mesh_shader_, "Mesh shaders not supported\n");

  lvk::VulkanBuffer* bufIndirect = ctx_->buffersPool_.get(indirectBuffer);
  lvk::VulkanBuffer* bufCount = ctx_->buffersPool_.get(countBuffer);

  LVK_ASSERT(bufIndirect);
  LVK_ASSERT(bufCount);

  vkCmdDrawMeshTasksIndirectCountEXT(wrapper_->cmdBuf_,
                                     bufIndirect->vkBuffer_,
                                     indirectBufferOffset,
                                     bufCount->vkBuffer_,
                                     countBufferOffset,
                                     maxDrawCount,
                                     stride ? stride : sizeof(VkDrawMeshTasksIndirectCommandEXT));
}

void lvk::CommandBuffer::cmdTraceRays(uint32_t width, uint32_t height, uint32_t depth, const Dependencies& deps) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdTraceRays()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_RTX);

  lvk::RayTracingPipelineState* rtps = ctx_->rayTracingPipelinesPool_.get(currentPipelineRayTracing_);

  if (!LVK_VERIFY(rtps)) {
    return;
  }

  LVK_ASSERT(!isRendering_);

  addCrossQueueDependencies(deps);
  cmdTransitionToShaderReadOnly(deps.sampledImages, Stage_RayGen);
  cmdTransitionToGeneral(deps.storageImages, Stage_RayGen);

  for (size_t i = 0; i != deps.buffers.size(); i++) {
    bufferBarrier(
        deps.buffers[i], pipelineStageFlagsToVkPipelineStageFlags2(deps.buffersSrcStages), VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);
  }
  tensorBarriers(deps.tensors,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
                 VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);

  vkCmdTraceRaysKHR(
      wrapper_->cmdBuf_, &rtps->sbtEntryRayGen, &rtps->sbtEntryMiss, &rtps->sbtEntryHit, &rtps->sbtEntryCallable, width, height, depth);
}

void lvk::CommandBuffer::cmdTraceRaysIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, const Dependencies& deps) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdTraceRaysIndirect()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_RTX);

  lvk::RayTracingPipelineState* rtps = ctx_->rayTracingPipelinesPool_.get(currentPipelineRayTracing_);

  if (!LVK_VERIFY(rtps)) {
    return;
  }

  LVK_ASSERT(!isRendering_);

  addCrossQueueDependencies(deps);
  cmdTransitionToShaderReadOnly(deps.sampledImages, Stage_RayGen);
  cmdTransitionToGeneral(deps.storageImages, Stage_RayGen);

  for (size_t i = 0; i != deps.buffers.size(); i++) {
    bufferBarrier(
        deps.buffers[i], pipelineStageFlagsToVkPipelineStageFlags2(deps.buffersSrcStages), VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);
  }
  tensorBarriers(deps.tensors,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM,
                 VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR);

  const lvk::VulkanBuffer* indBuf = ctx_->buffersPool_.get(indirectBuffer);

  LVK_ASSERT(indBuf);
  LVK_ASSERT(indBuf->vkUsageFlags_ & VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
  LVK_ASSERT(indirectBufferOffset % sizeof(uint32_t) == 0);

  bufferBarrier(
      indirectBuffer, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);

  LVK_ASSERT(indBuf->vkDeviceAddress_);
  vkCmdTraceRaysIndirectKHR(wrapper_->cmdBuf_,
                            &rtps->sbtEntryRayGen,
                            &rtps->sbtEntryMiss,
                            &rtps->sbtEntryHit,
                            &rtps->sbtEntryCallable,
                            indBuf->vkDeviceAddress_ + indirectBufferOffset);
}

void lvk::CommandBuffer::cmdSetBlendColor(const float color[4]) {
  vkCmdSetBlendConstants(wrapper_->cmdBuf_, color);
}

void lvk::CommandBuffer::cmdSetDepthBias(float constantFactor, float slopeFactor, float clamp) {
  vkCmdSetDepthBias(wrapper_->cmdBuf_, constantFactor, clamp, slopeFactor);
}

void lvk::CommandBuffer::cmdSetDepthBiasEnable(bool enable) {
  vkCmdSetDepthBiasEnable(wrapper_->cmdBuf_, enable ? VK_TRUE : VK_FALSE);
}

void lvk::CommandBuffer::cmdSetDepthBounds(float minDepthBounds, float maxDepthBounds) {
  vkCmdSetDepthBounds(wrapper_->cmdBuf_, minDepthBounds, maxDepthBounds);
}

void lvk::CommandBuffer::cmdSetPrimitiveRestartEnable(bool enable) {
  vkCmdSetPrimitiveRestartEnable(wrapper_->cmdBuf_, enable ? VK_TRUE : VK_FALSE);
}

void lvk::CommandBuffer::cmdSetFragmentShadingRate(const Dimensions& fragmentSize,
                                                   ShadingRateCombinerOp primitiveOp,
                                                   ShadingRateCombinerOp attachmentOp) {
  LVK_ASSERT_MSG(ctx_->has_KHR_fragment_shading_rate_,
                 "VK_KHR_fragment_shading_rate is not enabled (see `ContextConfig::enableFragmentShadingRate`)");
  LVK_ASSERT_MSG(fragmentSize.depth == 1, "The fragment shading rate is 2D: `depth` must be 1");
  // `VkPhysicalDeviceFragmentShadingRateKHR::sampleCounts` restricts some fragment sizes to fewer samples (e.g. 4x4 to 1 sample).
  // It is not checked here because the pipeline used for the draw is not known yet - this is dynamic state
  LVK_ASSERT_MSG(std::find(ctx_->fragmentShadingRates_.cbegin(), ctx_->fragmentShadingRates_.cend(), fragmentSize) !=
                     ctx_->fragmentShadingRates_.cend(),
                 "This fragment size is not in IContext::getSupportedFragmentShadingRates()");

  const VkExtent2D vkFragmentSize = {fragmentSize.width, fragmentSize.height};
  const VkFragmentShadingRateCombinerOpKHR combinerOps[2] = {
      (VkFragmentShadingRateCombinerOpKHR)primitiveOp,
      (VkFragmentShadingRateCombinerOpKHR)attachmentOp,
  };
  vkCmdSetFragmentShadingRateKHR(wrapper_->cmdBuf_, &vkFragmentSize, combinerOps);
}

void lvk::CommandBuffer::cmdResetQueryPool(QueryPoolHandle pool, uint32_t firstQuery, uint32_t queryCount) {
  VkQueryPool vkPool = *ctx_->queriesPool_.get(pool);

  vkCmdResetQueryPool(wrapper_->cmdBuf_, vkPool, firstQuery, queryCount);
}

void lvk::CommandBuffer::cmdWriteTimestamp(QueryPoolHandle pool, uint32_t query) {
  VkQueryPool vkPool = *ctx_->queriesPool_.get(pool);

  vkCmdWriteTimestamp2(wrapper_->cmdBuf_, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, vkPool, query);
}

void lvk::CommandBuffer::cmdClearColorImage(TextureHandle tex, const ClearColorValue& value, const TextureLayers& layers) {
  LVK_PROFILER_GPU_ZONE("cmdClearColorImage()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_COPY);

  static_assert(sizeof(ClearColorValue) == sizeof(VkClearColorValue));

  lvk::VulkanImage* img = ctx_->texturesPool_.get(tex);

  if (!LVK_VERIFY(img)) {
    return;
  }

  const VkImageSubresourceRange range = {
      .aspectMask = img->getImageAspectFlags(),
      .baseMipLevel = layers.mipLevel,
      .levelCount = VK_REMAINING_MIP_LEVELS,
      .baseArrayLayer = layers.layer,
      .layerCount = layers.numLayers,
  };

  lvk::imageMemoryBarrier2(
      wrapper_->cmdBuf_,
      img->vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
      img->vkImageLayout_,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      range);

  vkCmdClearColorImage(wrapper_->cmdBuf_,
                       img->vkImage_,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       reinterpret_cast<const VkClearColorValue*>(&value),
                       1,
                       &range);

  // a ternary cascade...
  const VkImageLayout newLayout = img->vkImageLayout_ == VK_IMAGE_LAYOUT_UNDEFINED
                                      ? (img->isAttachment()     ? VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL
                                         : img->isSampledImage() ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                 : VK_IMAGE_LAYOUT_GENERAL)
                                      : img->vkImageLayout_;

  lvk::imageMemoryBarrier2(
      wrapper_->cmdBuf_,
      img->vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      newLayout,
      range);

  img->vkImageLayout_ = newLayout;
}

void lvk::CommandBuffer::cmdCopyImage(TextureHandle src,
                                      TextureHandle dst,
                                      const Dimensions& extent,
                                      const Offset3D& srcOffset,
                                      const Offset3D& dstOffset,
                                      const TextureLayers& srcLayers,
                                      const TextureLayers& dstLayers) {
  LVK_PROFILER_GPU_ZONE("cmdCopyImage()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_COPY);

  lvk::VulkanImage* imgSrc = ctx_->texturesPool_.get(src);
  lvk::VulkanImage* imgDst = ctx_->texturesPool_.get(dst);

  LVK_ASSERT(imgSrc && imgDst);
  LVK_ASSERT(srcLayers.numLayers == dstLayers.numLayers);

  if (!imgSrc || !imgDst) {
    return;
  }

  const VkImageSubresourceRange rangeSrc = {
      .aspectMask = imgSrc->getImageAspectFlags(),
      .baseMipLevel = srcLayers.mipLevel,
      .levelCount = 1,
      .baseArrayLayer = srcLayers.layer,
      .layerCount = srcLayers.numLayers,
  };
  const VkImageSubresourceRange rangeDst = {
      .aspectMask = imgDst->getImageAspectFlags(),
      .baseMipLevel = dstLayers.mipLevel,
      .levelCount = 1,
      .baseArrayLayer = dstLayers.layer,
      .layerCount = dstLayers.numLayers,
  };

  LVK_ASSERT(imgSrc->vkImageLayout_ != VK_IMAGE_LAYOUT_UNDEFINED);

  const VkExtent3D dstExtent = imgDst->vkExtent_;
  const bool coversFullDstImage = dstExtent.width == extent.width && dstExtent.height == extent.height && dstExtent.depth == extent.depth &&
                                  dstOffset.x == 0 && dstOffset.y == 0 && dstOffset.z == 0;

  LVK_ASSERT(coversFullDstImage || imgDst->vkImageLayout_ != VK_IMAGE_LAYOUT_UNDEFINED);

  lvk::imageMemoryBarrier2(
      wrapper_->cmdBuf_,
      imgSrc->vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_READ_BIT},
      imgSrc->vkImageLayout_,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      rangeSrc);
  lvk::imageMemoryBarrier2(
      wrapper_->cmdBuf_,
      imgDst->vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
      coversFullDstImage ? VK_IMAGE_LAYOUT_UNDEFINED : imgDst->vkImageLayout_,
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      rangeDst);

  const VkImageCopy2 regionCopy = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource =
          {
              .aspectMask = imgSrc->getImageAspectFlags(),
              .mipLevel = srcLayers.mipLevel,
              .baseArrayLayer = srcLayers.layer,
              .layerCount = srcLayers.numLayers,
          },
      .srcOffset = {.x = srcOffset.x, .y = srcOffset.y, .z = srcOffset.z},
      .dstSubresource =
          {
              .aspectMask = imgDst->getImageAspectFlags(),
              .mipLevel = dstLayers.mipLevel,
              .baseArrayLayer = dstLayers.layer,
              .layerCount = dstLayers.numLayers,
          },
      .dstOffset = {.x = dstOffset.x, .y = dstOffset.y, .z = dstOffset.z},
      .extent = {.width = extent.width, .height = extent.height, .depth = extent.depth},
  };
  const VkImageBlit2 regionBlit = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
      .srcSubresource = regionCopy.srcSubresource,
      .srcOffsets = {{},
                     {.x = int32_t(srcOffset.x + imgSrc->vkExtent_.width),
                      .y = int32_t(srcOffset.y + imgSrc->vkExtent_.height),
                      .z = int32_t(srcOffset.z + imgSrc->vkExtent_.depth)}},
      .dstSubresource = regionCopy.dstSubresource,
      .dstOffsets = {{},
                     {.x = int32_t(dstOffset.x + imgDst->vkExtent_.width),
                      .y = int32_t(dstOffset.y + imgDst->vkExtent_.height),
                      .z = int32_t(dstOffset.z + imgDst->vkExtent_.depth)}},
  };

  const bool isCompatible = getBytesPerPixel(imgSrc->vkImageFormat_) == getBytesPerPixel(imgDst->vkImageFormat_);

  isCompatible ? vkCmdCopyImage2(wrapper_->cmdBuf_,
                                 &(const VkCopyImageInfo2&)VkCopyImageInfo2{
                                     .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
                                     .srcImage = imgSrc->vkImage_,
                                     .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     .dstImage = imgDst->vkImage_,
                                     .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     .regionCount = 1,
                                     .pRegions = &regionCopy,
                                 })
               : vkCmdBlitImage2(wrapper_->cmdBuf_,
                                 &(const VkBlitImageInfo2&)VkBlitImageInfo2{
                                     .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
                                     .srcImage = imgSrc->vkImage_,
                                     .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     .dstImage = imgDst->vkImage_,
                                     .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                     .regionCount = 1,
                                     .pRegions = &regionBlit,
                                     .filter = VK_FILTER_LINEAR,
                                 });

  lvk::imageMemoryBarrier2(
      wrapper_->cmdBuf_,
      imgSrc->vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_READ_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      imgSrc->vkImageLayout_,
      rangeSrc);

  // a ternary cascade...
  const VkImageLayout newLayout = imgDst->vkImageLayout_ == VK_IMAGE_LAYOUT_UNDEFINED
                                      ? (imgDst->isAttachment()     ? VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL
                                         : imgDst->isSampledImage() ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                    : VK_IMAGE_LAYOUT_GENERAL)
                                      : imgDst->vkImageLayout_;

  lvk::imageMemoryBarrier2(
      wrapper_->cmdBuf_,
      imgDst->vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      newLayout,
      rangeDst);

  imgDst->vkImageLayout_ = newLayout;
}

void lvk::CommandBuffer::cmdGenerateMipmap(TextureHandle handle) {
  if (handle.empty()) {
    return;
  }

  const lvk::VulkanImage* tex = ctx_->texturesPool_.get(handle);

  if (tex->numLevels_ <= 1) {
    return;
  }

  LVK_ASSERT(tex->vkImageLayout_ != VK_IMAGE_LAYOUT_UNDEFINED);

  tex->generateMipmap(wrapper_->cmdBuf_);
}

void lvk::CommandBuffer::cmdUpdateTLAS(AccelStructHandle handle, BufferHandle instancesBuffer) {
  LVK_PROFILER_GPU_ZONE("cmdUpdateTLAS()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_RTX);

  if (handle.empty()) {
    return;
  }

  lvk::AccelerationStructure* as = ctx_->accelStructuresPool_.get(handle);

  // see createTLAS(): such TLASes are built without AllowUpdate
  const bool rebuild = ctx_->workaround_noMultiInstanceTLASUpdate_ && as->buildRangeInfo.primitiveCount > 1;

  LVK_ASSERT_MSG((as->buildFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) || rebuild,
                 "TLAS must be created with AccelStructBuildFlagBits_AllowUpdate to be updated");

  const VkAccelerationStructureGeometryKHR accelerationStructureGeometry{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry =
          {
              .instances =
                  {
                      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                      .arrayOfPointers = VK_FALSE,
                      .data = {.deviceAddress = ctx_->gpuAddress(instancesBuffer)},
                  },
          },
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
  };

  VkAccelerationStructureBuildGeometryInfoKHR accelerationStructureBuildGeometryInfo{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = as->buildFlags,
      .geometryCount = 1,
      .pGeometries = &accelerationStructureGeometry,
  };
  VkAccelerationStructureBuildSizesInfoKHR accelerationStructureBuildSizesInfo{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
  };
  vkGetAccelerationStructureBuildSizesKHR(ctx_->getVkDevice(),
                                          VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                          &accelerationStructureBuildGeometryInfo,
                                          &as->buildRangeInfo.primitiveCount,
                                          &accelerationStructureBuildSizesInfo);

  const uint32_t alignment = ctx_->accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment;
  accelerationStructureBuildSizesInfo.accelerationStructureSize += alignment;
  accelerationStructureBuildSizesInfo.updateScratchSize += alignment;
  accelerationStructureBuildSizesInfo.buildScratchSize += alignment;

  const VkDeviceSize scratchSize =
      rebuild ? accelerationStructureBuildSizesInfo.buildScratchSize : accelerationStructureBuildSizesInfo.updateScratchSize;

  if (!as->scratchBuffer.valid() || getBufferSize(ctx_, as->scratchBuffer) < scratchSize) {
    LLOGD("Recreating scratch buffer for TLAS update");
    as->scratchBuffer = ctx_->createBuffer(
        lvk::BufferDesc{
            .usage = lvk::BufferUsageBits_Storage,
            .storage = lvk::StorageType_Device,
            .size = scratchSize,
            .debugName = "scratchBuffer",
        },
        nullptr,
        nullptr);
  }

  const VkAccelerationStructureBuildGeometryInfoKHR accelerationBuildGeometryInfo = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = as->buildFlags,
      .mode = rebuild ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
      .srcAccelerationStructure = rebuild ? VK_NULL_HANDLE : as->vkHandle,
      .dstAccelerationStructure = as->vkHandle,
      .geometryCount = 1,
      .pGeometries = &accelerationStructureGeometry,
      .scratchData = {.deviceAddress =
                          getAlignedAddress(ctx_->gpuAddress(as->scratchBuffer),
                                            ctx_->accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment)},
  };

  const VkAccelerationStructureBuildRangeInfoKHR* accelerationBuildStructureRangeInfos[] = {&as->buildRangeInfo};

  const VkPipelineStageFlags2 readStages =
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      (ctx_->has_EXT_mesh_shader_ ? VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT : 0) |
      (ctx_->has_KHR_ray_tracing_pipeline_ ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0);

  {
    const VkBufferMemoryBarrier2 barriers[] = {
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = readStages,
            .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            .buffer = getVkBuffer(ctx_, handle),
            .size = VK_WHOLE_SIZE,
        },
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
            .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
            .buffer = getVkBuffer(ctx_, instancesBuffer),
            .size = VK_WHOLE_SIZE,
        },
    };
    const VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .bufferMemoryBarrierCount = LVK_ARRAY_NUM_ELEMENTS(barriers),
        .pBufferMemoryBarriers = barriers,
    };
    vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &dependencyInfo);
  }
  vkCmdBuildAccelerationStructuresKHR(wrapper_->cmdBuf_, 1, &accelerationBuildGeometryInfo, accelerationBuildStructureRangeInfos);
  {
    const VkBufferMemoryBarrier2 barrier = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = readStages,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
        .buffer = getVkBuffer(ctx_, handle),
        .offset = 0,
        .size = VK_WHOLE_SIZE,
    };
    const VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &dependencyInfo);
  }
}

void lvk::CommandBuffer::cmdUpdateBLAS(const ldr::Span<AccelStructHandle>& handles) {
  LVK_PROFILER_FUNCTION();

  if (handles.empty()) {
    return;
  }

  std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos;
  std::vector<VkAccelerationStructureBuildRangeInfoKHR*> ranges;
  buildInfos.reserve(handles.size());
  ranges.reserve(handles.size());

  for (AccelStructHandle handle : handles) {
    lvk::AccelerationStructure* as = ctx_->accelStructuresPool_.get(handle);
    LVK_ASSERT(as && !as->isTLAS);
    LVK_ASSERT_MSG(as->buildFlags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
                   "BLAS must be built with AccelStructBuildFlagBits_AllowUpdate to be refit");
    as->geometry.geometry.triangles.pNext = as->opacityMicromap.sType ? &as->opacityMicromap : nullptr;
    buildInfos.push_back(VkAccelerationStructureBuildGeometryInfoKHR{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        .flags = as->buildFlags,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
        .srcAccelerationStructure = as->vkHandle,
        .dstAccelerationStructure = as->vkHandle,
        .geometryCount = 1,
        .pGeometries = &as->geometry,
        .scratchData = {.deviceAddress =
                            getAlignedAddress(ctx_->gpuAddress(as->scratchBuffer),
                                              ctx_->accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment)},
    });
    ranges.push_back(&as->buildRangeInfo);
  }

  const VkPipelineStageFlags2 readStages =
      VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
      (ctx_->has_EXT_mesh_shader_ ? VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT : 0) |
      (ctx_->has_KHR_ray_tracing_pipeline_ ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0);

  {
    const VkMemoryBarrier2 barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | readStages,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    const VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &dependencyInfo);
  }

  vkCmdBuildAccelerationStructuresKHR(
      wrapper_->cmdBuf_, static_cast<uint32_t>(buildInfos.size()), buildInfos.data(), ranges.data());

  {
    const VkMemoryBarrier2 barrier = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | readStages,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
    };
    const VkDependencyInfo dependencyInfo{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &barrier};
    vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &dependencyInfo);
  }
}

lvk::VulkanStagingDevice::VulkanStagingDevice(VulkanContext& ctx) : ctx_(ctx) {
  LVK_PROFILER_FUNCTION();

  const VkDeviceSize maxMemoryAllocationSize = ctx_.vkPhysicalDeviceVulkan11Properties_.maxMemoryAllocationSize;

  LVK_ASSERT(ctx_.config_.maxStagingBufferSize <= maxMemoryAllocationSize);

  // clamped to the max limits
  maxBufferSize_ = std::min(maxMemoryAllocationSize, ctx_.config_.maxStagingBufferSize);
  minBufferSize_ = std::min(minBufferSize_, maxBufferSize_);
}

void lvk::VulkanStagingDevice::bufferSubData(VulkanBuffer& buffer, size_t dstOffset, size_t size, const void* data) {
  LVK_PROFILER_FUNCTION();

  if (buffer.isMapped()) {
    buffer.bufferSubData(ctx_, dstOffset, size, data);
    return;
  }

  // capture the destination handle: an oversized upload grows the staging buffer below (prevent dangling buffer references)
  const VkBuffer dstVkBuffer = buffer.vkBuffer_;
  const VkDeviceAddress dstVkDeviceAddress = buffer.vkDeviceAddress_;
  const VkAddressCommandFlagsKHR dstVkAddressFlags = buffer.getVkAddressCommandFlags();

  const size_t origDstOffset = dstOffset;
  const size_t origSize = size;

  while (size) {
    // next free staging offset (grows the staging buffer if the upload doesn't fit)
    MemoryRegionDesc desc = getNextFreeOffset(size);
    const VkDeviceSize chunkSize = std::min<VkDeviceSize>(size, desc.size_);
    const bool isLast = (chunkSize == size);

    // fetch the staging buffer after getNextFreeOffset() so the pointer is valid even if it just grew
    lvk::VulkanBuffer* stagingBuffer = ctx_.buffersPool_.get(stagingBuffer_);

    LVK_ASSERT(stagingBuffer);

    // copy data into staging buffer
    stagingBuffer->bufferSubData(ctx_, desc.offset_, chunkSize, data);

    // do the transfer
    const lvk::VulkanImmediateCommands::CommandBufferWrapper& wrapper = ctx_.immediate_->acquire();
    if (ctx_.has_KHR_device_address_commands_ && stagingBuffer->vkDeviceAddress_ && dstVkDeviceAddress) {
      // vkCmdCopyBuffer() is a legacy command when VK_KHR_device_address_commands is enabled
      const VkDeviceMemoryCopyKHR memoryCopy = {
          .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
          .srcRange = {.address = stagingBuffer->vkDeviceAddress_ + desc.offset_, .size = chunkSize},
          .srcFlags = stagingBuffer->getVkAddressCommandFlags(),
          .dstRange = {.address = dstVkDeviceAddress + dstOffset, .size = chunkSize},
          .dstFlags = dstVkAddressFlags,
      };
      const VkCopyDeviceMemoryInfoKHR copyInfo = {
          .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
          .regionCount = 1,
          .pRegions = &memoryCopy,
      };
      vkCmdCopyMemoryKHR(wrapper.cmdBuf_, &copyInfo);
    } else {
      const VkBufferCopy copy = {
          .srcOffset = desc.offset_,
          .dstOffset = dstOffset,
          .size = chunkSize,
      };
      vkCmdCopyBuffer(wrapper.cmdBuf_, stagingBuffer->vkBuffer_, dstVkBuffer, 1, &copy);
    }
    // one barrier covering the full destination range
    if (isLast) {
      const VkBufferMemoryBarrier2 barrier = {
          .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
          .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
          .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
          .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
          .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = dstVkBuffer,
          .offset = origDstOffset,
          .size = origSize,
      };
      const VkDependencyInfo depInfo = {
          .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
          .bufferMemoryBarrierCount = 1,
          .pBufferMemoryBarriers = &barrier,
      };
      vkCmdPipelineBarrier2(wrapper.cmdBuf_, &depInfo);
    }
    desc.handle_ = ctx_.immediate_->submit(wrapper);
    insertRegion(desc);

    size -= chunkSize;
    data = (uint8_t*)data + chunkSize;
    dstOffset += chunkSize;
  }
}

void lvk::VulkanStagingDevice::imageData2D(VulkanImage& image,
                                           const VkRect2D& imageRegion,
                                           uint32_t baseMipLevel,
                                           uint32_t numMipLevels,
                                           uint32_t baseLayer,
                                           uint32_t numLayers,
                                           VkFormat format,
                                           const void* data,
                                           uint32_t bufferRowLength) {
  LVK_PROFILER_FUNCTION();

  // only images which can be sampled or read as input attachments are allowed to use VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
  // (fragment density maps and shading rate attachments are not)
  const VkImageLayout layoutAfterUpload = (image.vkUsageFlags_ & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT))
                                              ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                              : VK_IMAGE_LAYOUT_GENERAL;

  LVK_ASSERT(numMipLevels <= LVK_MAX_MIP_LEVELS);

  const Format texFormat = vkFormatToFormat(format);

  // divide the width and height by 2 until we get to the size of level 'baseMipLevel'
  const uint32_t width = image.vkExtent_.width >> baseMipLevel;
  const uint32_t height = image.vkExtent_.height >> baseMipLevel;
  const bool coversFullImage = !imageRegion.offset.x && !imageRegion.offset.y && imageRegion.extent.width == width &&
                               imageRegion.extent.height == height;

  LVK_ASSERT(coversFullImage || image.vkImageLayout_ != VK_IMAGE_LAYOUT_UNDEFINED);

  if (numMipLevels > 1 || numLayers > 1) {
    LVK_ASSERT(!bufferRowLength);
    LVK_ASSERT_MSG(coversFullImage, "Uploading mip-levels with an image region that is smaller than the base mip-level is not supported");
  }

  // Fast path: copy from host memory (no staging buffer or submit) using VK_EXT_host_image_copy.
  //
  // Only the 1st, full-image upload of a freshly created image (layout still UNDEFINED): host image copies are NOT synced, so
  // re-uploading a texture the GPU may still be sampling would race.
  // Once `vkImageLayout_` leaves UNDEFINED the image may be in use, so later uploads fall through to the traditional synced staging path.
  const bool isFirstUpload = coversFullImage && image.vkImageLayout_ == VK_IMAGE_LAYOUT_UNDEFINED;
  // a combined depth+stencil image is rejected here: `VkMemoryToImageCopy::imageSubresource` accepts only one aspect at a time
  const VkImageAspectFlags hostCopyAspect = image.getImageAspectFlags();
  const bool isSingleAspect = (hostCopyAspect & (hostCopyAspect - 1)) == 0;
  const bool isSinglePlane = lvk::getNumImagePlanes(image.vkImageFormat_) == 1; // multi-planar images fall through to the staging path
  const bool hasHostTransfer = image.vkUsageFlags_ & VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
  if (isFirstUpload && isSingleAspect && isSinglePlane && hasHostTransfer) {
    std::vector<VkMemoryToImageCopy> regions;
    regions.reserve((size_t)numMipLevels * numLayers);

    // `data` is laid out mip-major, layer-minor (same accounting as `storageSize` below)
    uint64_t srcOffset = 0;
    for (uint32_t mipLevel = 0; mipLevel != numMipLevels; mipLevel++) {
      for (uint32_t layer = 0; layer != numLayers; layer++) {
        const uint32_t currentMipLevel = baseMipLevel + mipLevel;
        const uint32_t currentLayer = baseLayer + layer;

        LVK_ASSERT(currentMipLevel < image.numLevels_);
        LVK_ASSERT(currentLayer < image.numLayers_);

        regions.push_back(VkMemoryToImageCopy{
            .sType = VK_STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
            .pHostPointer = (const uint8_t*)data + srcOffset,
            .memoryRowLength = bufferRowLength,
            .memoryImageHeight = 0,
            .imageSubresource = VkImageSubresourceLayers{hostCopyAspect, currentMipLevel, currentLayer, 1},
            .imageOffset = {.x = imageRegion.offset.x >> mipLevel, .y = imageRegion.offset.y >> mipLevel, .z = 0},
            .imageExtent = {.width = std::max(1u, imageRegion.extent.width >> mipLevel),
                            .height = std::max(1u, imageRegion.extent.height >> mipLevel),
                            .depth = 1u},
        });
        srcOffset += lvk::getTextureBytesPerLayer(
            bufferRowLength ? bufferRowLength : imageRegion.extent.width, imageRegion.extent.height, texFormat, mipLevel);
      }
    }

    // oldLayout is UNDEFINED because the fast path only runs on a freshly created image (see `isFirstUpload` above)
    const VkHostImageLayoutTransitionInfo transition = {
        .sType = VK_STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO,
        .image = image.vkImage_,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = layoutAfterUpload,
        .subresourceRange = {hostCopyAspect, baseMipLevel, numMipLevels, baseLayer, numLayers},
    };
    VK_ASSERT(vkTransitionImageLayout(ctx_.vkDevice_, 1, &transition));

    const VkCopyMemoryToImageInfo copyInfo = {
        .sType = VK_STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
        .dstImage = image.vkImage_,
        .dstImageLayout = layoutAfterUpload,
        .regionCount = (uint32_t)regions.size(),
        .pRegions = regions.data(),
    };
    VK_ASSERT(vkCopyMemoryToImage(ctx_.vkDevice_, &copyInfo));

    image.vkImageLayout_ = layoutAfterUpload;
    return;
  }

  // find the storage size for all mip-levels being uploaded
  uint32_t layerStorageSize = 0;
  for (uint32_t i = 0; i < numMipLevels; ++i) {
    const uint32_t mipSize =
        lvk::getTextureBytesPerLayer(bufferRowLength ? bufferRowLength : imageRegion.extent.width, imageRegion.extent.height, texFormat, i);
    layerStorageSize += mipSize;
  }

  const uint64_t storageSize = (uint64_t)layerStorageSize * numLayers;

  ensureStagingBufferSize(storageSize);

  LVK_ASSERT(storageSize <= stagingBufferSize_);

  MemoryRegionDesc desc = getNextFreeOffset(storageSize);
  // No support for copying image in multiple smaller chunk sizes. If we get smaller buffer size than storageSize, we will wait for GPU idle
  // and get bigger chunk.
  if (desc.size_ < storageSize) {
    waitAndReset();
    desc = getNextFreeOffset(storageSize);
  }
  LVK_ASSERT(desc.size_ >= storageSize);

  const lvk::VulkanImmediateCommands::CommandBufferWrapper& wrapper = ctx_.immediate_->acquire();

  lvk::VulkanBuffer* stagingBuffer = ctx_.buffersPool_.get(stagingBuffer_);

  stagingBuffer->bufferSubData(ctx_, desc.offset_, storageSize, data);

  uint32_t offset = 0;

  const uint32_t numPlanes = lvk::getNumImagePlanes(image.vkImageFormat_);

  if (numPlanes > 1) {
    LVK_ASSERT(baseLayer == 0 && baseMipLevel == 0);
    LVK_ASSERT(numLayers == 1 && numMipLevels == 1);
    LVK_ASSERT(imageRegion.offset.x == 0 && imageRegion.offset.y == 0);
    LVK_ASSERT(image.vkType_ == VK_IMAGE_TYPE_2D);
    LVK_ASSERT(image.vkExtent_.width == imageRegion.extent.width && image.vkExtent_.height == imageRegion.extent.height);
  }

  VkImageAspectFlags imageAspect = VK_IMAGE_ASPECT_COLOR_BIT;

  if (numPlanes == 2) {
    imageAspect = VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT;
  }
  if (numPlanes == 3) {
    imageAspect = VK_IMAGE_ASPECT_PLANE_0_BIT | VK_IMAGE_ASPECT_PLANE_1_BIT | VK_IMAGE_ASPECT_PLANE_2_BIT;
  }

  // https://registry.khronos.org/KTX/specs/1.0/ktxspec.v1.html
  for (uint32_t mipLevel = 0; mipLevel < numMipLevels; ++mipLevel) {
    for (uint32_t layer = 0; layer != numLayers; layer++) {
      const uint32_t currentMipLevel = baseMipLevel + mipLevel;
      const uint32_t currentLayer = baseLayer + layer;

      LVK_ASSERT(currentMipLevel < image.numLevels_);
      LVK_ASSERT(mipLevel < image.numLevels_);
      LVK_ASSERT(currentLayer < image.numLayers_);

      // 1. Transition initial image layout into TRANSFER_DST_OPTIMAL
      lvk::imageMemoryBarrier2(wrapper.cmdBuf_,
                               image.vkImage_,
                               StageAccess{.stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .access = VK_ACCESS_2_NONE},
                               StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
                               coversFullImage ? VK_IMAGE_LAYOUT_UNDEFINED : image.vkImageLayout_,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               VkImageSubresourceRange{imageAspect, currentMipLevel, 1, currentLayer, 1});

#if LVK_VULKAN_PRINT_COMMANDS
      LLOGL("%p vkCmdCopyBufferToImage2()\n", wrapper.cmdBuf_);
#endif // LVK_VULKAN_PRINT_COMMANDS
      // 2. Copy the pixel data from the staging buffer into the image
      uint32_t planeOffset = 0;
      for (uint32_t plane = 0; plane != numPlanes; plane++) {
        const VkExtent2D extent = lvk::getImagePlaneExtent(
            {
                .width = std::max(1u, imageRegion.extent.width >> mipLevel),
                .height = std::max(1u, imageRegion.extent.height >> mipLevel),
            },
            vkFormatToFormat(format),
            plane);
        const VkRect2D region = {
            .offset = {.x = imageRegion.offset.x >> mipLevel, .y = imageRegion.offset.y >> mipLevel},
            .extent = extent,
        };
        const VkBufferImageCopy2 copy = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            // the offset for this level is at the start of all mip-levels plus the size of all previous mip-levels being uploaded
            .bufferOffset = desc.offset_ + offset + planeOffset,
            .bufferRowLength = bufferRowLength,
            .bufferImageHeight = 0,
            .imageSubresource =
                VkImageSubresourceLayers{
                    numPlanes > 1 ? VK_IMAGE_ASPECT_PLANE_0_BIT << plane : imageAspect, currentMipLevel, currentLayer, 1},
            .imageOffset = {.x = region.offset.x, .y = region.offset.y, .z = 0},
            .imageExtent = {.width = region.extent.width, .height = region.extent.height, .depth = 1u},
        };
        if (ctx_.has_KHR_device_address_commands_) {
          // vkCmdCopyBufferToImage2() is a legacy command when VK_KHR_device_address_commands is enabled
          const VkDeviceMemoryImageCopyKHR memoryCopy = {
              .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
              .addressRange = {.address = stagingBuffer->vkDeviceAddress_ + copy.bufferOffset,
                               .size = stagingBufferSize_ - copy.bufferOffset},
              .addressFlags = stagingBuffer->getVkAddressCommandFlags(),
              .addressRowLength = copy.bufferRowLength,
              .addressImageHeight = copy.bufferImageHeight,
              .imageSubresource = copy.imageSubresource,
              .imageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              .imageOffset = copy.imageOffset,
              .imageExtent = copy.imageExtent,
          };
          const VkCopyDeviceMemoryImageInfoKHR copyInfo = {
              .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
              .image = image.vkImage_,
              .regionCount = 1,
              .pRegions = &memoryCopy,
          };
          vkCmdCopyMemoryToImageKHR(wrapper.cmdBuf_, &copyInfo);
        } else {
          const VkCopyBufferToImageInfo2 copyInfo = {
              .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
              .srcBuffer = stagingBuffer->vkBuffer_,
              .dstImage = image.vkImage_,
              .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
              .regionCount = 1,
              .pRegions = &copy,
          };
          vkCmdCopyBufferToImage2(wrapper.cmdBuf_, &copyInfo);
        }
        planeOffset += lvk::getTextureBytesPerPlane(imageRegion.extent.width, imageRegion.extent.height, vkFormatToFormat(format), plane);
      }

      // 3. Transition TRANSFER_DST_OPTIMAL into the layout the image can actually use
      lvk::imageMemoryBarrier2(
          wrapper.cmdBuf_,
          image.vkImage_,
          StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
          StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          layoutAfterUpload,
          VkImageSubresourceRange{imageAspect, currentMipLevel, 1, currentLayer, 1});

      offset += lvk::getTextureBytesPerLayer(imageRegion.extent.width, imageRegion.extent.height, texFormat, mipLevel);
    }
  }

  image.vkImageLayout_ = layoutAfterUpload;

  desc.handle_ = ctx_.immediate_->submit(wrapper);
  insertRegion(desc);
}

void lvk::VulkanStagingDevice::imageData3D(VulkanImage& image,
                                           const VkOffset3D& offset,
                                           const VkExtent3D& extent,
                                           uint32_t baseMipLevel,
                                           uint32_t numMipLevels,
                                           VkFormat format,
                                           const void* data) {
  LVK_PROFILER_FUNCTION();
  LVK_ASSERT(baseMipLevel + numMipLevels <= image.numLevels_);
  // only images which can be sampled are allowed to use VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
  const VkImageLayout layoutAfterUpload = (image.vkUsageFlags_ & VK_IMAGE_USAGE_SAMPLED_BIT) ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                                                                                             : VK_IMAGE_LAYOUT_GENERAL;

  const bool coversFullImage = !offset.x && !offset.y && !offset.z && extent.width == std::max(1u, image.vkExtent_.width >> baseMipLevel) &&
                               extent.height == std::max(1u, image.vkExtent_.height >> baseMipLevel) &&
                               extent.depth == std::max(1u, image.vkExtent_.depth >> baseMipLevel);

  LVK_ASSERT(coversFullImage || image.vkImageLayout_ != VK_IMAGE_LAYOUT_UNDEFINED);
  LVK_ASSERT_MSG(numMipLevels == 1 || coversFullImage,
                 "Uploading mip-levels with an image region that is smaller than the base mip-level is not supported");

  const uint8_t* srcPtr = static_cast<const uint8_t*>(data);

  for (uint32_t mipLevel = 0; mipLevel != numMipLevels; mipLevel++) {
    const uint32_t currentMipLevel = baseMipLevel + mipLevel;
    const VkExtent3D levelExtent = {
        .width = std::max(1u, extent.width >> mipLevel),
        .height = std::max(1u, extent.height >> mipLevel),
        .depth = std::max(1u, extent.depth >> mipLevel),
    };

    const uint64_t sliceBytes64 = (uint64_t)levelExtent.width * levelExtent.height * getBytesPerPixel(format);
    LVK_ASSERT_MSG(sliceBytes64 <= UINT32_MAX, "Single depth slice exceeds 4 GB");
    const uint32_t sliceBytes = (uint32_t)sliceBytes64;

    const uint32_t maxSlicesPerBatch = std::max(1u, (uint32_t)(ctx_.config_.maxStagingBufferSize / sliceBytes));

    ensureStagingBufferSize((VkDeviceSize)sliceBytes * std::min(maxSlicesPerBatch, levelExtent.depth));

    lvk::VulkanBuffer* stagingBuffer = ctx_.buffersPool_.get(stagingBuffer_);

    for (uint32_t slice = 0; slice < levelExtent.depth; slice += maxSlicesPerBatch) {
      const uint32_t batchSlices = std::min(levelExtent.depth - slice, maxSlicesPerBatch);
      const VkDeviceSize batchBytes = (VkDeviceSize)batchSlices * sliceBytes;
      const bool isFirstBatch = slice == 0;
      const bool isLastBatch = slice + batchSlices == levelExtent.depth;

      MemoryRegionDesc desc = getNextFreeOffset(batchBytes);
      if (desc.size_ < batchBytes) {
        waitAndReset();
        desc = getNextFreeOffset(batchBytes);
      }
      LVK_ASSERT(desc.size_ >= batchBytes);

      stagingBuffer->bufferSubData(ctx_, desc.offset_, batchBytes, srcPtr);

      const lvk::VulkanImmediateCommands::CommandBufferWrapper& wrapper = ctx_.immediate_->acquire();

      if (isFirstBatch) {
        lvk::imageMemoryBarrier2(wrapper.cmdBuf_,
                                 image.vkImage_,
                                 StageAccess{.stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .access = VK_ACCESS_2_NONE},
                                 StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
                                 coversFullImage ? VK_IMAGE_LAYOUT_UNDEFINED : image.vkImageLayout_,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, currentMipLevel, 1, 0, 1});
      }

      const VkBufferImageCopy2 copy = {
          .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
          .bufferOffset = desc.offset_,
          .bufferRowLength = 0,
          .bufferImageHeight = 0,
          .imageSubresource = VkImageSubresourceLayers{VK_IMAGE_ASPECT_COLOR_BIT, currentMipLevel, 0, 1},
          .imageOffset = {.x = offset.x, .y = offset.y, .z = offset.z + (int32_t)slice},
          .imageExtent = {.width = levelExtent.width, .height = levelExtent.height, .depth = batchSlices},
      };
      if (ctx_.has_KHR_device_address_commands_) {
        // vkCmdCopyBufferToImage2() is a legacy command when VK_KHR_device_address_commands is enabled
        const VkDeviceMemoryImageCopyKHR memoryCopy = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
            .addressRange = {.address = stagingBuffer->vkDeviceAddress_ + copy.bufferOffset,
                             .size = stagingBufferSize_ - copy.bufferOffset},
            .addressFlags = stagingBuffer->getVkAddressCommandFlags(),
            .imageSubresource = copy.imageSubresource,
            .imageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .imageOffset = copy.imageOffset,
            .imageExtent = copy.imageExtent,
        };
        const VkCopyDeviceMemoryImageInfoKHR copyInfo = {
            .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
            .image = image.vkImage_,
            .regionCount = 1,
            .pRegions = &memoryCopy,
        };
        vkCmdCopyMemoryToImageKHR(wrapper.cmdBuf_, &copyInfo);
      } else {
        const VkCopyBufferToImageInfo2 copyInfo = {
            .sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2,
            .srcBuffer = stagingBuffer->vkBuffer_,
            .dstImage = image.vkImage_,
            .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .regionCount = 1,
            .pRegions = &copy,
        };
        vkCmdCopyBufferToImage2(wrapper.cmdBuf_, &copyInfo);
      }

      if (isLastBatch) {
        lvk::imageMemoryBarrier2(wrapper.cmdBuf_,
                                 image.vkImage_,
                                 StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_WRITE_BIT},
                                 StageAccess{.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                             .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 layoutAfterUpload,
                                 VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, currentMipLevel, 1, 0, 1});
      }

      desc.handle_ = ctx_.immediate_->submit(wrapper);
      insertRegion(desc);

      srcPtr += batchBytes;
    }
  }

  image.vkImageLayout_ = layoutAfterUpload;
}

void lvk::VulkanStagingDevice::getImageData(VulkanImage& image,
                                            const VkOffset3D& offset,
                                            const VkExtent3D& extent,
                                            VkImageSubresourceRange range,
                                            VkFormat format,
                                            void* outData) {
  LVK_ASSERT(image.vkImageLayout_ != VK_IMAGE_LAYOUT_UNDEFINED);
  LVK_ASSERT(range.layerCount == 1);

  const uint64_t storageSize = (uint64_t)extent.width * extent.height * extent.depth * getBytesPerPixel(format);

  ensureStagingBufferSize(storageSize);

  LVK_ASSERT(storageSize <= stagingBufferSize_);

  // get next staging buffer free offset
  MemoryRegionDesc desc = getNextFreeOffset(storageSize);

  // No support for copying image in multiple smaller chunk sizes.
  // If we get smaller buffer size than storageSize, we will wait for GPU idle and get a bigger chunk.
  if (desc.size_ < storageSize) {
    waitAndReset();
    desc = getNextFreeOffset(storageSize);
  }

  LVK_ASSERT(desc.size_ >= storageSize);

  lvk::VulkanBuffer* stagingBuffer = ctx_.buffersPool_.get(stagingBuffer_);

  const lvk::VulkanImmediateCommands::CommandBufferWrapper& wrapper1 = ctx_.immediate_->acquire();

  // 1. Transition to VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
  lvk::imageMemoryBarrier2(
      wrapper1.cmdBuf_,
      image.vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_READ_BIT},
      image.vkImageLayout_,
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      range);

  // 2.  Copy the pixel data from the image into the staging buffer
  const VkBufferImageCopy2 copy = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
      .bufferOffset = desc.offset_,
      .bufferRowLength = 0,
      .bufferImageHeight = extent.height,
      .imageSubresource =
          VkImageSubresourceLayers{
              .aspectMask = range.aspectMask,
              .mipLevel = range.baseMipLevel,
              .baseArrayLayer = range.baseArrayLayer,
              .layerCount = range.layerCount,
          },
      .imageOffset = offset,
      .imageExtent = extent,
  };
  if (ctx_.has_KHR_device_address_commands_) {
    // vkCmdCopyImageToBuffer2() is a legacy command when VK_KHR_device_address_commands is enabled
    const VkDeviceMemoryImageCopyKHR memoryCopy = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
        .addressRange = {.address = stagingBuffer->vkDeviceAddress_ + copy.bufferOffset, .size = stagingBufferSize_ - copy.bufferOffset},
        .addressFlags = stagingBuffer->getVkAddressCommandFlags(),
        .addressRowLength = copy.bufferRowLength,
        .addressImageHeight = copy.bufferImageHeight,
        .imageSubresource = copy.imageSubresource,
        .imageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .imageOffset = copy.imageOffset,
        .imageExtent = copy.imageExtent,
    };
    const VkCopyDeviceMemoryImageInfoKHR copyInfo = {
        .sType = VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
        .image = image.vkImage_,
        .regionCount = 1,
        .pRegions = &memoryCopy,
    };
    vkCmdCopyImageToMemoryKHR(wrapper1.cmdBuf_, &copyInfo);
  } else {
    const VkCopyImageToBufferInfo2 copyInfo = {
        .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
        .srcImage = image.vkImage_,
        .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .dstBuffer = stagingBuffer->vkBuffer_,
        .regionCount = 1,
        .pRegions = &copy,
    };
    vkCmdCopyImageToBuffer2(wrapper1.cmdBuf_, &copyInfo);
  }

  desc.handle_ = ctx_.immediate_->submit(wrapper1);
  insertRegion(desc);

  waitAndReset();

  if (!stagingBuffer->isCoherentMemory_) {
    stagingBuffer->invalidateMappedMemory(ctx_, desc.offset_, desc.size_);
  }

  // 3. Copy data from staging buffer into data
  memcpy(outData, stagingBuffer->getMappedPtr() + desc.offset_, storageSize);

  // 4. Transition back to the initial image layout
  const lvk::VulkanImmediateCommands::CommandBufferWrapper& wrapper2 = ctx_.immediate_->acquire();

  lvk::imageMemoryBarrier2(
      wrapper2.cmdBuf_,
      image.vkImage_,
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .access = VK_ACCESS_2_TRANSFER_READ_BIT},
      StageAccess{.stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, .access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT},
      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      image.vkImageLayout_,
      range);

  ctx_.immediate_->wait(ctx_.immediate_->submit(wrapper2));
}

void lvk::VulkanStagingDevice::ensureStagingBufferSize(VkDeviceSize sizeNeeded) {
  LVK_PROFILER_FUNCTION();

  const VkDeviceSize alignedSize = std::max(getAlignedSize(sizeNeeded, kStagingBufferAlignment), minBufferSize_);

  sizeNeeded = alignedSize < ctx_.config_.maxStagingBufferSize ? alignedSize : ctx_.config_.maxStagingBufferSize;

  if (!stagingBuffer_.empty()) {
    const bool isEnoughSize = sizeNeeded <= stagingBufferSize_;
    const bool isMaxSize = stagingBufferSize_ == ctx_.config_.maxStagingBufferSize;

    if (isEnoughSize || isMaxSize) {
      return;
    }
  }

  waitAndReset();

  // deallocate the previous staging buffer
  stagingBuffer_ = nullptr;

  // if the combined size of the new staging buffer and the existing one is larger than the limit imposed by some architectures on buffers
  // that are device and host visible, we need to wait for the current buffer to be destroyed before we can allocate a new one
  if ((sizeNeeded + stagingBufferSize_) > ctx_.config_.maxStagingBufferSize) {
    ctx_.waitDeferredTasks();
  }

  stagingBufferSize_ = sizeNeeded;

  char debugName[256] = {0};
  (void)snprintf(debugName, sizeof(debugName) - 1, "Buffer: staging buffer %u", stagingBufferCounter_++);

  stagingBuffer_ = {&ctx_,
                    ctx_.createBuffer(stagingBufferSize_,
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                          VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                      nullptr,
                                      debugName)};
  LVK_ASSERT(!stagingBuffer_.empty());

  regions_.clear();
  regions_.push_back({0, stagingBufferSize_, SubmitHandle()});
}

void lvk::VulkanStagingDevice::insertRegion(const MemoryRegionDesc& region) {
  // keep regions_ sorted by offset so adjacent free regions can be merged
  auto it = regions_.begin();
  while (it != regions_.end() && it->offset_ < region.offset_) {
    ++it;
  }
  regions_.insert(it, region);
}

lvk::VulkanStagingDevice::MemoryRegionDesc lvk::VulkanStagingDevice::getNextFreeOffset(VkDeviceSize size) {
  LVK_PROFILER_FUNCTION();

  const VkDeviceSize requestedAlignedSize = getAlignedSize(size, kStagingBufferAlignment);

  ensureStagingBufferSize(requestedAlignedSize);

  LVK_ASSERT(!regions_.empty());

  // `regions_` is kept sorted by offset, so one forward pass merges adjacent free (ready) regions.
  // Each region's readiness is queried only once: `next` becomes the following `cur`, so its result is cached in `curReady`
  if (regions_.size() > 1) {
    size_t write = 0;
    bool curReady = ctx_.immediate_->isReady(regions_[0].handle_);
    for (size_t read = 1; read < regions_.size(); ++read) {
      MemoryRegionDesc& cur = regions_[write];
      const MemoryRegionDesc& next = regions_[read];
      const bool nextReady = ctx_.immediate_->isReady(next.handle_);
      if (curReady && nextReady && cur.offset_ + cur.size_ == next.offset_) {
        cur.size_ += next.size_;
        cur.handle_ = SubmitHandle(); // the merged region is free, so `curReady` stays true
      } else {
        regions_[++write] = next;
        curReady = nextReady;
      }
    }
    regions_.resize(write + 1);
  }

  // if we can't find an available region that is big enough to store requestedAlignedSize, return whatever we could find, which will be
  // stored in bestNextIt
  auto bestNextIt = regions_.end();

  for (auto it = regions_.begin(); it != regions_.end(); ++it) {
    if (ctx_.immediate_->isReady(it->handle_)) {
      // This region is free, but is it big enough?
      if (it->size_ >= requestedAlignedSize) {
        // It is big enough!
        const VkDeviceSize unusedSize = it->size_ - requestedAlignedSize;
        const VkDeviceSize unusedOffset = it->offset_ + requestedAlignedSize;

        // Return this region and add the remaining unused size to the regions_ vector
        SCOPE_EXIT {
          regions_.erase(it);
          if (unusedSize > 0) {
            insertRegion({unusedOffset, unusedSize, SubmitHandle()});
          }
        };

        return {it->offset_, requestedAlignedSize, SubmitHandle()};
      }
      // cache the largest available region that isn't as big as the one we're looking for
      if (bestNextIt == regions_.end() || it->size_ > bestNextIt->size_) {
        bestNextIt = it;
      }
    }
  }

  // we found a region that is available that is smaller than the requested size. It's the best we can do
  if (bestNextIt != regions_.end() && ctx_.immediate_->isReady(bestNextIt->handle_)) {
    SCOPE_EXIT {
      regions_.erase(bestNextIt);
    };

    return {bestNextIt->offset_, bestNextIt->size_, SubmitHandle()};
  }

  // nothing was available. Let's wait for the entire staging buffer to become free
  waitAndReset();

  // waitAndReset() adds a region that spans the entire buffer. Since we'll be using part of it, we need to replace it with a used block and
  // an unused portion
  regions_.clear();

  // store the unused size in the vector first...
  const uint64_t unusedSize = stagingBufferSize_ > requestedAlignedSize ? stagingBufferSize_ - requestedAlignedSize : 0;

  if (unusedSize) {
    const uint64_t unusedOffset = stagingBufferSize_ - unusedSize;
    regions_.insert(regions_.begin(), {unusedOffset, unusedSize, SubmitHandle()});
  }

  // ...and then return the smallest free region that can hold the requested size
  return {
      .offset_ = 0,
      .size_ = stagingBufferSize_ - unusedSize,
      .handle_ = SubmitHandle(),
  };
}

void lvk::VulkanStagingDevice::waitAndReset() {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_WAIT);

  for (const MemoryRegionDesc& r : regions_) {
    ctx_.immediate_->wait(r.handle_);
  };

  regions_.clear();
  regions_.push_back({0, stagingBufferSize_, SubmitHandle()});
}

lvk::VulkanContext::VulkanContext(const lvk::ContextConfig& config, void* window, void* display, VkSurfaceKHR surface)
: vkSurface_(surface)
, config_(config) {
  LVK_PROFILER_THREAD("MainThread");

  pimpl_ = std::make_unique<VulkanContextImpl>();

  if (config_.customVkGetInstanceProcAddr) {
    volkInitializeCustom((PFN_vkGetInstanceProcAddr)config_.customVkGetInstanceProcAddr);
  } else if (volkInitialize() != VK_SUCCESS) {
    LLOGW("volkInitialize() failed\n");
    exit(255);
  };

  glslang_initialize_process();

  if (!LVK_VERIFY(createInstance().isOk())) {
    LLOGW("createInstance() failed\n");
    exit(255);
  }

  if (!surface) {
    if (config_.enableHeadlessSurface && vkCreateHeadlessSurfaceEXT) {
      createHeadlessSurface();
    } else if (window || display) {
      createSurface(window, display);
    }
  }
}

lvk::VulkanContext::~VulkanContext() {
  LVK_PROFILER_FUNCTION();

  if (vkDevice_) {
    VK_ASSERT(vkDeviceWaitIdle(vkDevice_));
#if defined(LVK_WITH_TRACY_GPU)
    if (pimpl_->tracyVkCtx_) {
      TracyVkDestroy(pimpl_->tracyVkCtx_);
    }
    if (pimpl_->tracyCommandPool_) {
      vkDestroyCommandPool(vkDevice_, pimpl_->tracyCommandPool_, nullptr);
    }
#endif // LVK_WITH_TRACY_GPU
  }

  stagingDevice_.reset(nullptr);
  swapchain_.reset(nullptr); // swapchain has to be destroyed prior to Surface

  // the dummies are destroyed right below: turn the descriptor writes in pending deferred tasks into no-ops
  awaitingCreation_ = true;

  destroy(dummyTexture_);

  if (dummyTLAS_) {
    vkDestroyAccelerationStructureKHR(vkDevice_, dummyTLAS_, nullptr);
    destroy(dummyTLASBuffer_);
  }

  for (VulkanContextImpl::YcbcrConversionData& data : pimpl_->ycbcrConversionData_) {
    if (data.info.conversion != VK_NULL_HANDLE) {
      vkDestroySamplerYcbcrConversion(vkDevice_, data.info.conversion, nullptr);
      data.sampler.reset();
    }
  }

  waitDeferredTasks(); // frees pool slots, so it has to run before the leak checks and the pool teardown

  if (shaderModulesPool_.numObjects()) {
    LLOGW("Leaked %u shader modules\n", shaderModulesPool_.numObjects());
  }
  if (renderPipelinesPool_.numObjects()) {
    LLOGW("Leaked %u render pipelines\n", renderPipelinesPool_.numObjects());
  }
  if (computePipelinesPool_.numObjects()) {
    LLOGW("Leaked %u compute pipelines\n", computePipelinesPool_.numObjects());
  }
  if (samplersPool_.numObjects() > 1) {
    // the dummy value is owned by the context
    LLOGW("Leaked %u samplers\n", samplersPool_.numObjects() - 1);
  }
  if (texturesPool_.numObjects()) {
    LLOGW("Leaked %u textures\n", texturesPool_.numObjects());
  }
  if (buffersPool_.numObjects()) {
    LLOGW("Leaked %u buffers\n", buffersPool_.numObjects());
  }
  if (tensorsPool_.numObjects()) {
    LLOGW("Leaked %u tensors\n", tensorsPool_.numObjects());
  }
  if (dataGraphPipelinesPool_.numObjects()) {
    LLOGW("Leaked %u data graph pipelines\n", dataGraphPipelinesPool_.numObjects());
  }

  // manually destroy the dummy sampler
  if (!samplersPool_.objects_.empty()) {
    vkDestroySampler(vkDevice_, samplersPool_.objects_.front(), nullptr);
  }
  samplersPool_.clear();
  computePipelinesPool_.clear();
  renderPipelinesPool_.clear();
  shaderModulesPool_.clear();
  texturesPool_.clear();
  tensorsPool_.clear();
  dataGraphPipelinesPool_.clear();

  immediateCompute_.reset(nullptr);
  immediate_.reset(nullptr);

  if (vkDevice_) {
    for (const DescriptorSet& dset : DSets_) {
      vkDestroyDescriptorPool(vkDevice_, dset.vkDPool, nullptr);
      vkDestroyDescriptorSetLayout(vkDevice_, dset.vkDSL, nullptr);
    }
    vkDestroyDescriptorSetLayout(vkDevice_, dslInputAttachments_, nullptr);
    vkDestroyPipelineCache(vkDevice_, pipelineCache_, nullptr);

    // Clean up VMA
    if (LVK_VULKAN_USE_VMA) {
      vmaDestroyAllocator(pimpl_->vma_);
    }

    // Device has to be destroyed prior to Instance
    vkDestroyDevice(vkDevice_, nullptr);
  }

  if (vkSurface_) {
    vkDestroySurfaceKHR(vkInstance_, vkSurface_, nullptr);
  }
  if (vkDebugUtilsMessenger_) {
    vkDestroyDebugUtilsMessengerEXT(vkInstance_, vkDebugUtilsMessenger_, nullptr);
  }
  vkDestroyInstance(vkInstance_, nullptr);

#if defined(LVK_WITH_SLANG) && LVK_WITH_SLANG
  destroySlangGlobalSession(pimpl_->slangGlobalSession_);
#endif // defined(LVK_WITH_SLANG) && LVK_WITH_SLANG

  glslang_finalize_process();

  LLOGL("Vulkan graphics pipelines created: %u\n", VulkanPipelineBuilder::getNumPipelinesCreated());
}

lvk::ICommandBuffer& lvk::VulkanContext::acquireCommandBuffer(bool dedicatedCompute) {
  LVK_PROFILER_FUNCTION();

  if (dedicatedCompute && !immediateCompute_) {
    // Fall back to the graphics command buffer when there is no dedicated async-compute queue
    return pimpl_->currentCommandBuffer_.ctx_ ? pimpl_->currentCommandBuffer_ : acquireCommandBuffer();
  }

  lvk::CommandBuffer& commandBuffer = dedicatedCompute ? pimpl_->currentComputeCommandBuffer_ : pimpl_->currentCommandBuffer_;

  LVK_ASSERT_MSG(!commandBuffer.ctx_, "Cannot acquire more than 1 command buffer simultaneously");

#if defined(_M_ARM64)
  vkDeviceWaitIdle(vkDevice_); // a temporary workaround for Windows on Snapdragon
#endif

  commandBuffer = dedicatedCompute ? CommandBuffer(this, *immediateCompute_, deviceQueues_.computeQueueFamilyIndex)
                                   : CommandBuffer(this, *immediate_, deviceQueues_.graphicsQueueFamilyIndex);

  return commandBuffer;
}

lvk::SubmitHandle lvk::VulkanContext::submit(lvk::ICommandBuffer& commandBuffer,
                                             TextureHandle present,
                                             const ldr::Span<TextureHandle>& release) {
  LVK_PROFILER_FUNCTION();

  CommandBuffer* vkCmdBuffer = static_cast<CommandBuffer*>(&commandBuffer);

  LVK_ASSERT(vkCmdBuffer);
  LVK_ASSERT(vkCmdBuffer->ctx_);
  LVK_ASSERT(vkCmdBuffer->wrapper_);

#if defined(LVK_WITH_TRACY_GPU)
  TracyVkCollect(pimpl_->tracyVkCtx_, vkCmdBuffer->wrapper_->cmdBuf_);
#endif // LVK_WITH_TRACY_GPU

  if (present) {
    const lvk::VulkanImage& tex = *texturesPool_.get(present);

    LVK_ASSERT(tex.isSwapchainImage_);

    tex.transitionLayout(vkCmdBuffer->wrapper_->cmdBuf_,
                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                         VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS},
                         {},
                         vkCmdBuffer->isComputeOnlyQueue());
  }

  const bool shouldPresent = hasSwapchain() && present;

  // Submit on the command buffer's own queue (graphics or async-compute)
  LVK_ASSERT(vkCmdBuffer->immediate_);
  lvk::VulkanImmediateCommands& imm = *vkCmdBuffer->immediate_;

  // QFOT release: hand the named images to the other queue (destination implied by this CB's queue). The matching acquire is
  // emitted automatically when the destination queue first uses the image
  if (immediateCompute_ && !release.empty()) {
    const bool isCompute = vkCmdBuffer->isComputeOnlyQueue();
    const uint32_t srcQueueFamily = isCompute ? deviceQueues_.computeQueueFamilyIndex : deviceQueues_.graphicsQueueFamilyIndex;
    const uint32_t dstQueueFamily = isCompute ? deviceQueues_.graphicsQueueFamilyIndex : deviceQueues_.computeQueueFamilyIndex;
    // compute->graphics: graphics samples the storage output as SHADER_READ_ONLY_OPTIMAL
    // graphics->compute: GENERAL is valid for both sampled and storage reads on compute
    const VkImageLayout dstLayout = isCompute ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
    for (TextureHandle handle : release) {
      LVK_ASSERT(!handle.empty());
      lvk::VulkanImage& img = *texturesPool_.get(handle);
      const VkImageLayout oldLayout = img.vkImageLayout_;
      // compute->graphics: the producer's scope is the compute storage write; graphics->compute: implied by the final layout
      const StageAccess srcStage =
          isCompute ? StageAccess{.stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
                    : getPipelineStageAccess(oldLayout);
      emitImageQFOTransfer(
          vkCmdBuffer->wrapper_->cmdBuf_, img, oldLayout, dstLayout, srcStage, StageAccess{}, srcQueueFamily, dstQueueFamily);
      img.qfotSrcLayout_ = oldLayout;
      img.qfotDstLayout_ = dstLayout;
      img.vkImageLayout_ = dstLayout;
      img.pendingAcquireSrcFamily_ = srcQueueFamily; // the destination queue completes the transfer on first use
    }
  }

  if (&imm == immediateCompute_.get()) {
    // Compute waits on the graphics submit timeline for BOTH the write-after-read guard (don't overwrite images the graphics queue
    // may still be reading) and any explicit Dependencies::waitGraphics (read-after-write). A single wait on the highest value covers both.
    const uint64_t waitValue = std::max<uint64_t>(immediate_->getLastSubmitHandle().value_, vkCmdBuffer->crossQueueGraphicsWaitValue_);
    if (waitValue) {
      immediateCompute_->waitTimelineSemaphore(immediate_->getTimelineSemaphore(), waitValue);
    }
  } else if (vkCmdBuffer->crossQueueComputeWaitValue_) {
    // Cross-queue execution dependency: wait until the required async-compute submits complete (from Dependencies::waitCompute)
    imm.waitTimelineSemaphore(immediateCompute_->getTimelineSemaphore(), vkCmdBuffer->crossQueueComputeWaitValue_);
  }

  vkCmdBuffer->lastSubmitHandle_ = imm.submit(*vkCmdBuffer->wrapper_);

  if (shouldPresent) {
    LVK_ASSERT_MSG(&imm == immediate_.get(), "Only the graphics queue can present");
    // we wait for this value next time we want to acquire this swapchain image
    swapchain_->timelineWaitValues_[swapchain_->currentImageIndex_] = vkCmdBuffer->lastSubmitHandle_.value_;
    swapchain_->present(immediate_->acquireLastSubmitSemaphore());
  }

  processDeferredTasks();

  SubmitHandle handle = vkCmdBuffer->lastSubmitHandle_;

  // assign the last submit handle to all previous "orphan" dsets
  const size_t numSets = DSets_.size();
  for (size_t count = 0; count != numSets; count++) {
    // calculate index wrapping backwards
    const size_t idx = (lastUpdatedDSet_ + numSets - 1 - count) % numSets;
    if (!DSets_[idx].handle_.empty()) {
      // break once we reach a "non-orphan" dset
      break;
    }
    DSets_[idx].handle_ = handle;
  }

  // Reset the just-submitted slot (graphics or async-compute). Consumers reference a compute submission by SubmitHandle (a value
  // looked up against the compute queue's timeline), not by a CommandBuffer pointer, so nothing needs this object to outlive submit().
  if (&imm == immediateCompute_.get()) {
    pimpl_->currentComputeCommandBuffer_ = {};
  } else {
    pimpl_->currentCommandBuffer_ = {};
  }

  return handle;
}

lvk::VulkanImmediateCommands* lvk::VulkanContext::getImmediateCommands(SubmitHandle handle) const {
  // the async-compute queue exists only when its family differs from the graphics one, so the family index is unambiguous
  const bool isComputeQueue = immediateCompute_ && !handle.empty() && handle.queueFamilyIndex_ == deviceQueues_.computeQueueFamilyIndex;

  return isComputeQueue ? immediateCompute_.get() : immediate_.get();
}

void lvk::VulkanContext::wait(SubmitHandle handle) {
  getImmediateCommands(handle)->wait(handle);
}

bool lvk::VulkanContext::isReady(SubmitHandle handle) const {
  return getImmediateCommands(handle)->isReady(handle);
}

lvk::Holder<lvk::BufferHandle> lvk::VulkanContext::createBuffer(const BufferDesc& requestedDesc, const char* debugName, Result* outResult) {
  BufferDesc desc = requestedDesc;

  if (debugName && *debugName)
    desc.debugName = debugName;

  if (!useStaging_ && (desc.storage == StorageType_Device)) {
    desc.storage = StorageType_HostVisible;
  }

  // Use staging device to transfer data into the buffer when the storage is private to the device
  VkBufferUsageFlags usageFlags = (desc.storage == StorageType_Device) ? VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                                                       : 0;

  if (desc.usage == 0) {
    Result::setResult(outResult, Result(Result::Code::ArgumentOutOfRange, "Invalid buffer usage"));
    return {};
  }

  if (desc.usage & BufferUsageBits_Index) {
    usageFlags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
  }
  if (desc.usage & BufferUsageBits_Vertex) {
    usageFlags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
  }
  if (desc.usage & BufferUsageBits_Uniform) {
    usageFlags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  }

  if (desc.usage & BufferUsageBits_Storage) {
    usageFlags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                  VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  }

  if (desc.usage & BufferUsageBits_Indirect) {
    usageFlags |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  }

  if (desc.usage & BufferUsageBits_ShaderBindingTable) {
    usageFlags |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  }

  if (desc.usage & BufferUsageBits_AccelStructBuildInputReadOnly) {
    usageFlags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  }

  if (desc.usage & BufferUsageBits_AccelStructStorage) {
    usageFlags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  }

  LVK_ASSERT_MSG(usageFlags, "Invalid buffer usage");

  const VkMemoryPropertyFlags memFlags = storageTypeToVkMemoryPropertyFlags(desc.storage);

  Result result;
  BufferHandle handle = createBuffer(desc.size, usageFlags, memFlags, &result, desc.debugName);

  if (!LVK_VERIFY(result.isOk())) {
    Result::setResult(outResult, result);
    return {};
  }

  if (desc.data) {
    upload(handle, desc.data, desc.size, 0);
  }

  Result::setResult(outResult, Result());

  return {this, handle};
}

lvk::Holder<lvk::QueryPoolHandle> lvk::VulkanContext::createQueryPool(uint32_t numQueries, const char* debugName, Result* outResult) {
  LVK_PROFILER_FUNCTION();

  const VkQueryPoolCreateInfo createInfo = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .flags = 0,
      .queryType = VK_QUERY_TYPE_TIMESTAMP,
      .queryCount = numQueries,
      .pipelineStatistics = 0,
  };

  VkQueryPool queryPool = VK_NULL_HANDLE;
  VK_ASSERT(vkCreateQueryPool(vkDevice_, &createInfo, 0, &queryPool));

  if (!queryPool) {
    Result::setResult(outResult, Result(Result::Code::RuntimeError, "Cannot create QueryPool"));
    return {};
  }

  if (debugName && *debugName) {
    VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_QUERY_POOL, (uint64_t)queryPool, debugName));
  }

  lvk::QueryPoolHandle handle = queriesPool_.create(std::move(queryPool));

  return {this, handle};
}

lvk::Holder<lvk::AccelStructHandle> lvk::VulkanContext::createAccelerationStructure(const AccelStructDesc& desc, Result* outResult) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(has_KHR_acceleration_structure_)) {
    Result::setResult(outResult, Result(Result::Code::RuntimeError, "VK_KHR_acceleration_structure is not enabled"));
    return {};
  }

  Result result;

  AccelStructHandle handle;

  switch (desc.type) {
  case AccelStructType_BLAS:
    handle = createBLAS(desc, &result);
    break;
  case AccelStructType_TLAS:
    handle = createTLAS(desc, &result);
    break;
  case AccelStructType_OpacityMicromap:
    if (!LVK_VERIFY(has_KHR_opacity_micromap_)) {
      Result::setResult(outResult, Result(Result::Code::RuntimeError, "VK_KHR_opacity_micromap is not enabled"));
      return {};
    }
    handle = createOpacityMicromap(desc, &result);
    break;
  default:
    LVK_ASSERT_MSG(false, "Invalid acceleration structure type");
    Result::setResult(outResult, Result(Result::Code::ArgumentOutOfRange, "Invalid acceleration structure type"));
    return {};
  }

  if (!LVK_VERIFY(result.isOk() && handle.valid())) {
    Result::setResult(outResult, Result(Result::Code::RuntimeError, "Cannot create AccelerationStructure"));
    return {};
  }

  Result::setResult(outResult, result);

  createDummyTLAS();

  if (!writeAccelStructDescriptor(handle.index())) {
    awaitingCreation_ = true;
  }

  return {this, handle};
}

lvk::Holder<lvk::SamplerHandle> lvk::VulkanContext::createSampler(const SamplerStateDesc& desc, Result* outResult) {
  LVK_PROFILER_FUNCTION();

  Result result;

  const VkSamplerCreateInfo info = samplerStateDescToVkSamplerCreateInfo(desc, getVkPhysicalDeviceProperties().limits);

  SamplerHandle handle = createSampler(info, &result, Format_Invalid, desc.debugName);

  if (!LVK_VERIFY(result.isOk())) {
    Result::setResult(outResult, Result(Result::Code::RuntimeError, "Cannot create Sampler"));
    return {};
  }

  Result::setResult(outResult, result);

  return {this, handle};
}

lvk::Holder<lvk::TextureHandle> lvk::VulkanContext::createTexture(const TextureDesc& requestedDesc,
                                                                  const char* debugName,
                                                                  Result* outResult) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_CREATE);

  TextureDesc desc(requestedDesc);

  if (debugName && *debugName) {
    desc.debugName = debugName;
  }

  auto getClosestDepthStencilFormat = [this](lvk::Format desiredFormat) -> VkFormat {
    // Get a list of compatible depth formats for a given desired format.
    // The list will contain depth format that are ordered from most to least closest
    const std::vector<VkFormat> compatibleDepthStencilFormatList = getCompatibleDepthStencilFormats(desiredFormat);

    // check if any of the format in compatible list is supported
    for (VkFormat format : compatibleDepthStencilFormatList) {
      if (std::find(deviceDepthFormats_.cbegin(), deviceDepthFormats_.cend(), format) != deviceDepthFormats_.cend()) {
        return format;
      }
    }

    // no matching found, choose the first supported format
    return !deviceDepthFormats_.empty() ? deviceDepthFormats_[0] : VK_FORMAT_D24_UNORM_S8_UINT;
  };

  const VkFormat vkFormat = lvk::isDepthOrStencilFormat(desc.format) ? getClosestDepthStencilFormat(desc.format)
                                                                     : formatToVkFormat(desc.format);

  LVK_ASSERT_MSG(vkFormat != VK_FORMAT_UNDEFINED, "Invalid VkFormat value");

  const lvk::TextureType type = desc.type;
  if (!LVK_VERIFY(type == TextureType_2D || type == TextureType_Cube || type == TextureType_3D)) {
    LVK_ASSERT_MSG(false, "Only 2D, 3D and Cube textures are supported");
    Result::setResult(outResult, Result::Code::RuntimeError);
    return {};
  }

  if (desc.numMipLevels == 0) {
    LVK_ASSERT_MSG(false, "The number of mip levels specified must be greater than 0");
    desc.numMipLevels = 1;
  }

  if (desc.numSamples > 1 && desc.numMipLevels != 1) {
    LVK_ASSERT_MSG(false, "The number of mip levels for multisampled images should be 1");
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "The number of mip-levels for multisampled images should be 1");
    return {};
  }

  if (desc.numSamples > 1 && type == TextureType_3D) {
    LVK_ASSERT_MSG(false, "Multisampled 3D images are not supported");
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Multisampled 3D images are not supported");
    return {};
  }

  if (!LVK_VERIFY(desc.numMipLevels <= lvk::calcNumMipLevels(desc.dimensions.width, desc.dimensions.height))) {
    Result::setResult(outResult,
                      Result::Code::ArgumentOutOfRange,
                      "The number of specified mip-levels is greater than the maximum possible "
                      "number of mip-levels.");
    return {};
  }

  if (desc.usage == 0) {
    LVK_ASSERT_MSG(false, "Texture usage flags are not set");
    desc.usage = lvk::TextureUsageBits_Sampled;
  }

  /* Use staging device to transfer data into the image when the storage is private to the device */
  VkImageUsageFlags usageFlags = (desc.storage == StorageType_Device) ? VK_IMAGE_USAGE_TRANSFER_DST_BIT : 0;

  if (desc.usage & lvk::TextureUsageBits_Sampled) {
    usageFlags |= VK_IMAGE_USAGE_SAMPLED_BIT;
  }
  if (desc.usage & lvk::TextureUsageBits_Storage) {
    LVK_ASSERT_MSG(desc.numSamples <= 1, "Storage images cannot be multisampled");
    usageFlags |= VK_IMAGE_USAGE_STORAGE_BIT;
  }
  if (desc.usage & lvk::TextureUsageBits_Attachment) {
    usageFlags |= lvk::isDepthOrStencilFormat(desc.format) ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                           : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (desc.storage == lvk::StorageType_Memoryless) {
      usageFlags |= VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
    }
  }
  if (desc.usage & lvk::TextureUsageBits_InputAttachment) {
    LVK_ASSERT_MSG(desc.usage & lvk::TextureUsageBits_Attachment, "Input attachments must be TextureUsageBits_Attachment");
    usageFlags |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
  }
  if (desc.usage & lvk::TextureUsageBits_FragmentDensityMap) {
    LVK_ASSERT_MSG(has_EXT_fragment_density_map_, "VK_EXT_fragment_density_map is not supported");
    usageFlags |= VK_IMAGE_USAGE_FRAGMENT_DENSITY_MAP_BIT_EXT;
  }
  if (desc.usage & lvk::TextureUsageBits_ShadingRateAttachment) {
    LVK_ASSERT_MSG(has_KHR_fragment_shading_rate_,
                   "VK_KHR_fragment_shading_rate is not enabled (see `ContextConfig::enableFragmentShadingRate`)");
    usageFlags |= VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
  }

  if (desc.storage != lvk::StorageType_Memoryless) {
    // For now, always set this flag so we can read it back
    usageFlags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
  }
  const bool isTensorAliasing = (desc.usage & lvk::TextureUsageBits_TensorAliasing) != 0;
  if (isTensorAliasing) {
    if (!LVK_VERIFY(has_ARM_tensors_)) {
      Result::setResult(outResult, Result::Code::RuntimeError, "VK_ARM_tensors is not supported (see supportsTensorsARM())");
      return {};
    }
    usageFlags |= VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM;
  }

  LVK_ASSERT_MSG(usageFlags != 0, "Invalid usage flags");

  const VkMemoryPropertyFlags memFlags = storageTypeToVkMemoryPropertyFlags(desc.storage);

  const bool hasDebugName = desc.debugName && *desc.debugName;

  char debugNameImage[256] = {0};
  char debugNameImageView[256] = {0};

  if (hasDebugName) {
    (void)snprintf(debugNameImage, sizeof(debugNameImage) - 1, "Image: %s", desc.debugName);
    (void)snprintf(debugNameImageView, sizeof(debugNameImageView) - 1, "Image View: %s", desc.debugName);
  }

  VkImageCreateFlags vkCreateFlags = 0;
  VkImageViewType vkImageViewType;
  VkImageType vkImageType;
  VkSampleCountFlagBits vkSamples = VK_SAMPLE_COUNT_1_BIT;
  uint32_t numLayers = desc.numLayers;
  switch (desc.type) {
  case TextureType_2D:
    vkImageViewType = numLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    vkImageType = VK_IMAGE_TYPE_2D;
    vkSamples = lvk::getVulkanSampleCountFlags(desc.numSamples, getFramebufferMSAABitMask());
    break;
  case TextureType_3D:
    vkImageViewType = VK_IMAGE_VIEW_TYPE_3D;
    vkImageType = VK_IMAGE_TYPE_3D;
    break;
  case TextureType_Cube:
    vkImageViewType = numLayers > 1 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    vkImageType = VK_IMAGE_TYPE_2D;
    vkCreateFlags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    numLayers *= 6;
    break;
  default:
    LVK_ASSERT_MSG(false, "Code should NOT be reached");
    Result::setResult(outResult, Result::Code::RuntimeError, "Unsupported texture type");
    return {};
  }

  const VkExtent3D vkExtent{desc.dimensions.width, desc.dimensions.height, desc.dimensions.depth};
  const uint32_t numLevels = desc.numMipLevels;

  if (!LVK_VERIFY(validateImageLimits(vkImageType, vkSamples, vkExtent, getVkPhysicalDeviceProperties().limits, outResult))) {
    return {};
  }

  if (!formatProperties_[desc.format].sType) {
    // precache format properties
    formatProperties_[desc.format].sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, vkFormat, &formatProperties_[desc.format]);
  }

  if (usageFlags & VK_IMAGE_USAGE_SAMPLED_BIT) {
    if (!LVK_VERIFY(formatProperties_[desc.format].formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
      Result::setResult(outResult, Result::Code::RuntimeError, "Format does not support sampled images on this device");
      return {};
    }
  }
  if (usageFlags & VK_IMAGE_USAGE_STORAGE_BIT) {
    if (!LVK_VERIFY(formatProperties_[desc.format].formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
      Result::setResult(outResult, Result::Code::RuntimeError, "Format does not support storage images on this device");
      return {};
    }
  }

  if (desc.mutableFormat) {
    vkCreateFlags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
  }

  LVK_ASSERT_MSG(numLevels > 0, "The image must contain at least one mip-level");
  LVK_ASSERT_MSG(numLayers > 0, "The image must contain at least one layer");
  LVK_ASSERT_MSG(vkSamples > 0, "The image must contain at least one sample");
  LVK_ASSERT(vkExtent.width > 0);
  LVK_ASSERT(vkExtent.height > 0);
  LVK_ASSERT(vkExtent.depth > 0);

  // add VK_IMAGE_USAGE_HOST_TRANSFER_BIT to eligible single-plane images to enable the staging-free imageData2D() path
  if (desc.storage != lvk::StorageType_Memoryless && lvk::getNumImagePlanes(desc.format) == 1 && !isTensorAliasing) {
    const VkImageCreateInfo hostCopyProbe = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .flags = vkCreateFlags,
        .imageType = vkImageType,
        .format = vkFormat,
        .extent = vkExtent,
        .mipLevels = numLevels,
        .arrayLayers = numLayers,
        .samples = vkSamples,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usageFlags,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (shouldEnableHostImageCopy(hostCopyProbe)) {
      usageFlags |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
    }
  }

  lvk::VulkanImage image = {
      .vkUsageFlags_ = usageFlags,
      .vkUsageFlagsImage_ = usageFlags,
      .vkExtent_ = vkExtent,
      .vkType_ = vkImageType,
      .vkImageFormat_ = vkFormat,
      .vkSamples_ = vkSamples,
      .isMutableFormat_ = desc.mutableFormat,
      .numLevels_ = numLevels,
      .numLayers_ = numLayers,
      .isDepthFormat_ = VulkanImage::isDepthFormat(vkFormat),
      .isStencilFormat_ = VulkanImage::isStencilFormat(vkFormat),
  };

  if (hasDebugName) {
    // store debug name
    (void)snprintf(image.debugName_, sizeof(image.debugName_) - 1, "%s", desc.debugName);
  }

  const uint32_t numPlanes = lvk::getNumImagePlanes(desc.format);
  const bool isMultiplanar = numPlanes > 1;
  bool isDisjoint = false;

  if (isMultiplanar) {
    // some constraints for multiplanar image formats
    LVK_ASSERT(vkImageType == VK_IMAGE_TYPE_2D);
    LVK_ASSERT(vkSamples == VK_SAMPLE_COUNT_1_BIT);
    LVK_ASSERT(numLayers == 1);
    LVK_ASSERT(numLevels == 1);
    VkFormatProperties2 props = {
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    };
    vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, vkFormat, &props);
    // VK_IMAGE_CREATE_DISJOINT_BIT is only legal when the image format advertises VK_FORMAT_FEATURE_DISJOINT_BIT
    // Some GPUs expose multiplanar formats without it, in which case all planes are backed by a single memory allocation
    isDisjoint = (props.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_DISJOINT_BIT) != 0;
    if (isDisjoint) {
      vkCreateFlags |= VK_IMAGE_CREATE_DISJOINT_BIT;
    }
    vkCreateFlags |= VK_IMAGE_CREATE_ALIAS_BIT | VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    awaitingNewImmutableSamplers_ = true;
  }

  const VkImageCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = nullptr,
      .flags = vkCreateFlags,
      .imageType = vkImageType,
      .format = vkFormat,
      .extent = vkExtent,
      .mipLevels = numLevels,
      .arrayLayers = numLayers,
      .samples = vkSamples,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = usageFlags,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };

  if (LVK_VULKAN_USE_VMA && numPlanes == 1) {
    // "prefer device" alone silently lands device-only images in system memory once VMA finds no device-local type for them
    // (e.g. HOST_TRANSFER images without resizable BAR), so require DEVICE_LOCAL and retry without it only if that fails
    const bool isDeviceOnly = (memFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    // VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE requires the host-access flag to land in host-visible memory so vmaMapMemory() below works
    const VmaAllocationCreateInfo vmaAllocInfo = {
        // aliasing memory must not be a dedicated allocation, which VMA could otherwise make for large images
        .flags =
            (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT : VmaAllocationCreateFlags{0}) |
            (isTensorAliasing ? VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT : VmaAllocationCreateFlags{0}),
        .usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        .requiredFlags = isDeviceOnly ? VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) : VkMemoryPropertyFlags{0},
    };
    VkResult result = vmaCreateImage((VmaAllocator)getVmaAllocator(), &ci, &vmaAllocInfo, &image.vkImage_, &image.vmaAllocation_, nullptr);
    if (result != VK_SUCCESS && isDeviceOnly) {
      LLOGW("vmaCreateImage(): no device-local memory for a %ux%u image (VkResult %d); retrying with any memory type\n",
            vkExtent.width,
            vkExtent.height,
            result);
      const VmaAllocationCreateInfo vmaAllocInfoAnyMemory = {.flags = vmaAllocInfo.flags, .usage = vmaAllocInfo.usage};
      result =
          vmaCreateImage((VmaAllocator)getVmaAllocator(), &ci, &vmaAllocInfoAnyMemory, &image.vkImage_, &image.vmaAllocation_, nullptr);
    }

    if (!LVK_VERIFY(result == VK_SUCCESS)) {
      LLOGW("Failed: error result: %d, memflags: %d,  imageformat: %d\n", result, memFlags, image.vkImageFormat_);
      Result::setResult(outResult, Result::Code::RuntimeError, "vmaCreateImage() failed");
      return {};
    }

    // handle memory-mapped buffers
    if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      vmaMapMemory((VmaAllocator)getVmaAllocator(), image.vmaAllocation_, &image.mappedPtr_);
    }
  } else {
    // create image
    VK_ASSERT(vkCreateImage(vkDevice_, &ci, nullptr, &image.vkImage_));

    // back the image with some memory
    constexpr uint32_t kNumMaxImagePlanes = LVK_ARRAY_NUM_ELEMENTS(image.vkMemory_);

    VkMemoryRequirements2 memRequirements[kNumMaxImagePlanes] = {
        {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2},
        {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2},
        {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2},
    };

    const VkImagePlaneMemoryRequirementsInfo planes[kNumMaxImagePlanes] = {
        {.sType = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, .planeAspect = VK_IMAGE_ASPECT_PLANE_0_BIT},
        {.sType = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, .planeAspect = VK_IMAGE_ASPECT_PLANE_1_BIT},
        {.sType = VK_STRUCTURE_TYPE_IMAGE_PLANE_MEMORY_REQUIREMENTS_INFO, .planeAspect = VK_IMAGE_ASPECT_PLANE_2_BIT},
    };

    const VkImage img = image.vkImage_;

    // a non-disjoint image (including a non-disjoint multiplanar image) is backed by a single memory allocation spanning all planes,
    // so its per-plane VkImagePlaneMemoryRequirementsInfo must not be chained in.
    const uint32_t numMemoryAllocations = isDisjoint ? numPlanes : 1;

    const VkImageMemoryRequirementsInfo2 imgRequirements[kNumMaxImagePlanes] = {
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .pNext = isDisjoint ? &planes[0] : nullptr, .image = img},
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .pNext = isDisjoint ? &planes[1] : nullptr, .image = img},
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, .pNext = isDisjoint ? &planes[2] : nullptr, .image = img},
    };

    [[maybe_unused]] const VkDeviceSize maxMemoryAllocationSize = vkPhysicalDeviceVulkan11Properties_.maxMemoryAllocationSize;

    for (uint32_t p = 0; p != numMemoryAllocations; p++) {
      vkGetImageMemoryRequirements2(vkDevice_, &imgRequirements[p], &memRequirements[p]);
      LVK_ASSERT(memRequirements[p].memoryRequirements.size <= maxMemoryAllocationSize);
      VK_ASSERT(lvk::allocateMemory2(vkPhysicalDevice_, vkDevice_, &memRequirements[p], memFlags, &image.vkMemory_[p]));
    }

    const VkBindImagePlaneMemoryInfo bindImagePlaneMemoryInfo[kNumMaxImagePlanes] = {
        {VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO, nullptr, VK_IMAGE_ASPECT_PLANE_0_BIT},
        {VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO, nullptr, VK_IMAGE_ASPECT_PLANE_1_BIT},
        {VK_STRUCTURE_TYPE_BIND_IMAGE_PLANE_MEMORY_INFO, nullptr, VK_IMAGE_ASPECT_PLANE_2_BIT},
    };
    const VkBindImageMemoryInfo bindInfo[kNumMaxImagePlanes] = {
        lvk::getBindImageMemoryInfo(isDisjoint ? &bindImagePlaneMemoryInfo[0] : nullptr, img, image.vkMemory_[0]),
        lvk::getBindImageMemoryInfo(&bindImagePlaneMemoryInfo[1], img, image.vkMemory_[1]),
        lvk::getBindImageMemoryInfo(&bindImagePlaneMemoryInfo[2], img, image.vkMemory_[2]),
    };
    VK_ASSERT(vkBindImageMemory2(vkDevice_, numMemoryAllocations, bindInfo));

    // handle memory-mapped images
    if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT && numPlanes == 1) {
      VK_ASSERT(vkMapMemory(vkDevice_, image.vkMemory_[0], 0, VK_WHOLE_SIZE, 0, &image.mappedPtr_));
    }
  }

  VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_IMAGE, (uint64_t)image.vkImage_, debugNameImage));

  // get physical device's properties for the image's format
  {
    VkFormatProperties2 props = {
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    };
    vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, image.vkImageFormat_, &props);
    image.vkFormatProperties_ = props.formatProperties;
  }

  const VkImageAspectFlags aspect = getViewAspectFlags(image.isDepthFormat_, image.isStencilFormat_, lvk::TextureAspect_Default);

  const VkComponentMapping components = {
      .r = VkComponentSwizzle(desc.components.r),
      .g = VkComponentSwizzle(desc.components.g),
      .b = VkComponentSwizzle(desc.components.b),
      .a = VkComponentSwizzle(desc.components.a),
  };

  // a sampled view of a multiplanar (YUV) format always needs the Y'CbCr conversion chained in, regardless of whether the image is disjoint
  const VkSamplerYcbcrConversionInfo* ycbcrInfo = isMultiplanar ? getOrCreateYcbcrConversionInfo(desc.format) : nullptr;

  // defer the host FDM read-lock to vkEndCommandBuffer() via VK_EXT_fragment_density_map2,
  // so the map can be updated after cmdBeginRendering() (e.g. late gaze latching). Applied automatically when supported
  const VkImageViewCreateFlags viewFlags =
      (desc.usage & lvk::TextureUsageBits_FragmentDensityMap) && has_EXT_fragment_density_map2_
          ? VK_IMAGE_VIEW_CREATE_FRAGMENT_DENSITY_MAP_DEFERRED_BIT_EXT // fragmentDensityMapDeferred is mandatory when FDM2 is present
          : 0;

  image.imageView_ = image.createImageView(vkDevice_,
                                           vkImageViewType,
                                           vkFormat,
                                           aspect,
                                           0,
                                           VK_REMAINING_MIP_LEVELS,
                                           0,
                                           numLayers,
                                           components,
                                           ycbcrInfo,
                                           viewFlags,
                                           debugNameImageView);

  if (image.vkUsageFlags_ & VK_IMAGE_USAGE_STORAGE_BIT) {
    if (!desc.components.identity()) {
      // use identity swizzle for storage images
      image.imageViewStorage_ = image.createImageView(
          vkDevice_, vkImageViewType, vkFormat, aspect, 0, VK_REMAINING_MIP_LEVELS, 0, numLayers, {}, ycbcrInfo, 0, debugNameImageView);
      LVK_ASSERT(image.imageViewStorage_ != VK_NULL_HANDLE);
    }
  }

  if (!LVK_VERIFY(image.imageView_ != VK_NULL_HANDLE)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "Cannot create VkImageView");
    return {};
  }

  TextureHandle handle = texturesPool_.create(std::move(image));

  if (!writeTextureDescriptor(handle.index())) {
    awaitingCreation_ = true;
  }

  if (desc.data) {
    LVK_ASSERT(desc.type == TextureType_2D || desc.type == TextureType_3D || desc.type == TextureType_Cube);
    LVK_ASSERT(desc.dataNumMipLevels <= desc.numMipLevels);
    const uint32_t numLayers = desc.type == TextureType_Cube ? 6 : 1;
    Result res = upload(handle, {.dimensions = desc.dimensions, .numLayers = numLayers, .numMipLevels = desc.dataNumMipLevels}, desc.data);
    if (!res.isOk()) {
      Result::setResult(outResult, res);
      return {};
    }
    if (desc.generateMipmaps) {
      this->generateMipmap(handle);
    }
  }

  Result::setResult(outResult, Result());

  return {this, handle};
}

lvk::Holder<lvk::TextureHandle> lvk::VulkanContext::createTextureView(lvk::TextureHandle texture,
                                                                      const TextureViewDesc& desc,
                                                                      const char* debugName,
                                                                      Result* outResult) {
  if (!texture) {
    LVK_ASSERT(texture.valid());
    return {};
  }

  // make a copy and make it non-owning
  VulkanImage image = *texturesPool_.get(texture);
  image.isOwningVkImage_ = false;

  // drop all existing image views - they belong to the base image
  memset(&image.imageViewStorage_, 0, sizeof(image.imageViewStorage_));
  memset(&image.imageViewForFramebuffer_, 0, sizeof(image.imageViewForFramebuffer_));
  memset(&image.imageViewForFramebufferMultiview_, 0, sizeof(image.imageViewForFramebufferMultiview_));

  if (!LVK_VERIFY(desc.aspect != TextureAspect_Depth || image.isDepthFormat_)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "TextureAspect_Depth needs a format with a depth aspect");
    return {};
  }
  if (!LVK_VERIFY(desc.aspect != TextureAspect_Stencil || image.isStencilFormat_)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "TextureAspect_Stencil needs a format with a stencil aspect");
    return {};
  }

  const uint32_t numPlanes = lvk::getNumImagePlanes(image.vkImageFormat_);
  const bool isPlaneView = desc.aspect >= TextureAspect_Plane0;

  if (isPlaneView) {
    if (!LVK_VERIFY(desc.aspect - TextureAspect_Plane0 < numPlanes)) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "This texture does not have the requested plane");
      return {};
    }
  } else if (!LVK_VERIFY(numPlanes == 1)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "A multiplanar texture can only be viewed one plane at a time");
    return {};
  }

  const VkImageAspectFlags aspect = getViewAspectFlags(image.isDepthFormat_, image.isStencilFormat_, desc.aspect);

  if (isPlaneView) {
    // the view takes on the plane's own format and extent, so it behaves like any other single-plane texture
    const uint32_t plane = desc.aspect - TextureAspect_Plane0;
    const VkFormat planeFormat = getImagePlaneVkFormat(image.vkImageFormat_, plane);
    if (!LVK_VERIFY(planeFormat != VK_FORMAT_UNDEFINED)) {
      Result::setResult(outResult, Result::Code::RuntimeError, "Unsupported multiplanar format");
      return {};
    }
    const VkExtent2D extent = lvk::getImagePlaneExtent(VkExtent2D{image.vkExtent_.width, image.vkExtent_.height},
                                                       vkFormatToFormat(image.vkImageFormat_),
                                                       plane);
    image.vkImageFormat_ = planeFormat;
    image.vkExtent_ = VkExtent3D{extent.width, extent.height, 1u};
  }

  const lvk::Format format = vkFormatToFormat(image.vkImageFormat_);
  const bool isReinterpreted = desc.format != Format_Invalid && desc.format != format;

  if (isReinterpreted) {
    const bool isSinglePlaneColor = !lvk::isDepthOrStencilFormat(desc.format) && lvk::getNumImagePlanes(desc.format) == 1 &&
                                    !lvk::isDepthOrStencilFormat(format) && lvk::getNumImagePlanes(format) == 1;
    const bool isCompatible = isSinglePlaneColor && !isPlaneView &&
                              lvk::getTextureBytesPerLayer(4, 4, desc.format, 0) == lvk::getTextureBytesPerLayer(4, 4, format, 0);
    if (!LVK_VERIFY(image.isMutableFormat_ && isCompatible)) {
      Result::setResult(outResult,
                        Result::Code::ArgumentOutOfRange,
                        "A view format needs TextureDesc::mutableFormat and a color format of the texture's size");
      return {};
    }
    const VkFormat viewFormat = formatToVkFormat(desc.format);
    VkFormatProperties2 props = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
    vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, viewFormat, &props);
    // the view gets only the usage its own format supports, so a UNORM storage texture can have an sRGB sampled view
    const VkFormatFeatureFlags features = props.formatProperties.optimalTilingFeatures;
    const VkImageUsageFlags unsupportedUsage =
        (features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT ? 0u : VK_IMAGE_USAGE_SAMPLED_BIT) |
        (features & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT ? 0u : VK_IMAGE_USAGE_STORAGE_BIT) |
        (features & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT ? 0u : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
    image.vkImageFormat_ = viewFormat;
    image.vkFormatProperties_ = props.formatProperties;
    image.vkUsageFlags_ = image.vkUsageFlagsImage_ & ~unsupportedUsage;
  }

  VkImageViewType vkImageViewType = VK_IMAGE_VIEW_TYPE_MAX_ENUM;
  switch (desc.type) {
  case TextureType_2D:
    vkImageViewType = desc.numLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    break;
  case TextureType_3D:
    vkImageViewType = VK_IMAGE_VIEW_TYPE_3D;
    break;
  case TextureType_Cube:
    vkImageViewType = desc.numLayers > 1 ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    break;
  default:
    LVK_ASSERT_MSG(false, "Code should NOT be reached");
    Result::setResult(outResult, Result::Code::RuntimeError, "Unsupported texture view type");
    return {};
  }

  const VkComponentMapping components = {
      .r = VkComponentSwizzle(desc.components.r),
      .g = VkComponentSwizzle(desc.components.g),
      .b = VkComponentSwizzle(desc.components.b),
      .a = VkComponentSwizzle(desc.components.a),
  };

  image.imageView_ = image.createImageView(vkDevice_,
                                           vkImageViewType,
                                           image.vkImageFormat_,
                                           aspect,
                                           desc.mipLevel,
                                           desc.numMipLevels,
                                           desc.layer,
                                           desc.numLayers,
                                           components,
                                           nullptr,
                                           0,
                                           debugName);

  if (!LVK_VERIFY(image.imageView_ != VK_NULL_HANDLE)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "Cannot create VkImageView");
    return {};
  }

  if (image.vkUsageFlags_ & VK_IMAGE_USAGE_STORAGE_BIT) {
    if (!desc.components.identity()) {
      // use identity swizzle for storage images
      image.imageViewStorage_ = image.createImageView(vkDevice_,
                                                      vkImageViewType,
                                                      image.vkImageFormat_,
                                                      aspect,
                                                      desc.mipLevel,
                                                      desc.numMipLevels,
                                                      desc.layer,
                                                      desc.numLayers,
                                                      {},
                                                      nullptr,
                                                      0,
                                                      debugName);
      LVK_ASSERT(image.imageViewStorage_ != VK_NULL_HANDLE);
    }
  }

  TextureHandle handle = texturesPool_.create(std::move(image));

  if (!writeTextureDescriptor(handle.index())) {
    awaitingCreation_ = true;
  }

  return {this, handle};
}

lvk::AccelStructHandle lvk::VulkanContext::createBLAS(const AccelStructDesc& desc, Result* outResult) {
  VkAccelerationStructureGeometryKHR accelerationStructureGeometry{};
  VkAccelerationStructureTrianglesOpacityMicromapKHR opacityMicromap{};
  VkAccelerationStructureBuildSizesInfoKHR accelerationStructureBuildSizesInfo{};
  getBuildInfoBLAS(desc, accelerationStructureGeometry, opacityMicromap, accelerationStructureBuildSizesInfo);

  char debugNameBuffer[256] = {0};
  if (desc.debugName) {
    (void)snprintf(debugNameBuffer, sizeof(debugNameBuffer) - 1, "Buffer: %s", desc.debugName);
  }
  lvk::AccelerationStructure accelStruct = {
      .buildFlags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .buildRangeInfo =
          {
              .primitiveCount = desc.buildRange.primitiveCount,
              .primitiveOffset = desc.buildRange.primitiveOffset,
              .firstVertex = desc.buildRange.firstVertex,
              .transformOffset = desc.buildRange.transformOffset,
          },
      .buffer = createBuffer(
          {
              .usage = lvk::BufferUsageBits_AccelStructStorage,
              .storage = lvk::StorageType_Device,
              .size = accelerationStructureBuildSizesInfo.accelerationStructureSize,
              .debugName = debugNameBuffer,
          },
          nullptr,
          outResult),
      .geometry = accelerationStructureGeometry,
      .opacityMicromap = opacityMicromap,
  };
  // must not point to the stack; cmdUpdateBLAS() re-links it
  accelStruct.geometry.geometry.triangles.pNext = nullptr;

  if (has_KHR_device_address_commands_) {
    // vkCreateAccelerationStructureKHR() is a legacy command when VK_KHR_device_address_commands is enabled
    const lvk::VulkanBuffer* buf = buffersPool_.get(accelStruct.buffer);
    const VkAccelerationStructureCreateInfo2KHR ciAccelerationStructure = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_2_KHR,
        .addressRange = {.address = buf->vkDeviceAddress_, .size = accelerationStructureBuildSizesInfo.accelerationStructureSize},
        .addressFlags = buf->getVkAddressCommandFlags(),
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
    };
    VK_ASSERT(vkCreateAccelerationStructure2KHR(vkDevice_, &ciAccelerationStructure, nullptr, &accelStruct.vkHandle));
  } else {
    const VkAccelerationStructureCreateInfoKHR ciAccelerationStructure = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = getVkBuffer(this, accelStruct.buffer),
        .size = accelerationStructureBuildSizesInfo.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
    };
    VK_ASSERT(vkCreateAccelerationStructureKHR(vkDevice_, &ciAccelerationStructure, nullptr, &accelStruct.vkHandle));
  }

  if (!LVK_VERIFY(accelStruct.vkHandle)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "Cannot create VkAccelerationStructureKHR");
    return {};
  }

  lvk::Holder<lvk::BufferHandle> scratchBuffer = createBuffer(
      {
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = std::max(accelerationStructureBuildSizesInfo.buildScratchSize,
                           accelerationStructureBuildSizesInfo.updateScratchSize),
          .debugName = "Buffer: BLAS scratch",
      },
      nullptr,
      outResult);

  const VkAccelerationStructureBuildGeometryInfoKHR accelerationBuildGeometryInfo{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .dstAccelerationStructure = accelStruct.vkHandle,
      .geometryCount = 1,
      .pGeometries = &accelerationStructureGeometry,
      .scratchData = {.deviceAddress = getAlignedAddress(gpuAddress(scratchBuffer),
                                                         accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment)},
  };

  const VkAccelerationStructureBuildRangeInfoKHR* accelerationBuildStructureRangeInfos[] = {&accelStruct.buildRangeInfo};

  lvk::ICommandBuffer& buffer = acquireCommandBuffer();
  vkCmdBuildAccelerationStructuresKHR(
      lvk::getVkCommandBuffer(buffer), 1, &accelerationBuildGeometryInfo, accelerationBuildStructureRangeInfos);
  wait(submit(buffer, {}, {}));

  const VkAccelerationStructureDeviceAddressInfoKHR accelerationDeviceAddressInfo{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = accelStruct.vkHandle,
  };
  accelStruct.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(vkDevice_, &accelerationDeviceAddressInfo);

  if (desc.buildFlags & lvk::AccelStructBuildFlagBits_AllowUpdate) {
    accelStruct.scratchBuffer = std::move(scratchBuffer);
  }

  return accelStructuresPool_.create(std::move(accelStruct));
}

lvk::AccelStructHandle lvk::VulkanContext::createOpacityMicromap(const AccelStructDesc& desc, Result* outResult) {
  VkAccelerationStructureGeometryKHR accelerationStructureGeometry{};
  VkAccelerationStructureGeometryMicromapDataKHR micromapData{};
  std::vector<VkMicromapUsageKHR> usageCounts;
  VkAccelerationStructureBuildSizesInfoKHR accelerationStructureBuildSizesInfo{};
  getBuildInfoOpacityMicromap(desc, accelerationStructureGeometry, micromapData, usageCounts, accelerationStructureBuildSizesInfo);

  char debugNameBuffer[256] = {0};
  if (desc.debugName) {
    (void)snprintf(debugNameBuffer, sizeof(debugNameBuffer) - 1, "Buffer: %s", desc.debugName);
  }
  lvk::AccelerationStructure accelStruct = {
      .buildFlags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .buffer = createBuffer(
          {
              .usage = lvk::BufferUsageBits_AccelStructStorage,
              .storage = lvk::StorageType_Device,
              .size = accelerationStructureBuildSizesInfo.accelerationStructureSize,
              .debugName = debugNameBuffer,
          },
          nullptr,
          outResult),
  };

  // VUID-VkAccelerationStructureCreateInfo2KHR-addressRange-11605
  LVK_ASSERT_MSG(gpuAddress(accelStruct.buffer) % 256 == 0, "Opacity micromap storage must be 256-byte aligned");

  const VkAccelerationStructureCreateInfo2KHR ciAccelerationStructure = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_2_KHR,
      .addressRange =
          {
              .address = gpuAddress(accelStruct.buffer),
              .size = accelerationStructureBuildSizesInfo.accelerationStructureSize,
          },
      .type = VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR,
  };
  VK_ASSERT(vkCreateAccelerationStructure2KHR(vkDevice_, &ciAccelerationStructure, nullptr, &accelStruct.vkHandle));

  if (!LVK_VERIFY(accelStruct.vkHandle)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "Cannot create VkAccelerationStructureKHR (opacity micromap)");
    return {};
  }

  if (desc.debugName) {
    VK_ASSERT(lvk::setDebugObjectName(
        vkDevice_, VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, (uint64_t)accelStruct.vkHandle, desc.debugName));
  }

  lvk::Holder<lvk::BufferHandle> scratchBuffer = createBuffer(
      {
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = accelerationStructureBuildSizesInfo.buildScratchSize,
          .debugName = "Buffer: opacity micromap scratch",
      },
      nullptr,
      outResult);

  const VkAccelerationStructureBuildGeometryInfoKHR accelerationBuildGeometryInfo{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR,
      .flags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .dstAccelerationStructure = accelStruct.vkHandle,
      .geometryCount = 1,
      .pGeometries = &accelerationStructureGeometry,
      .scratchData = {.deviceAddress = getAlignedAddress(gpuAddress(scratchBuffer),
                                                         accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment)},
  };

  const VkAccelerationStructureBuildRangeInfoKHR* accelerationBuildStructureRangeInfos[] = {nullptr};

  lvk::ICommandBuffer& buffer = acquireCommandBuffer();
  vkCmdBuildAccelerationStructuresKHR(
      lvk::getVkCommandBuffer(buffer), 1, &accelerationBuildGeometryInfo, accelerationBuildStructureRangeInfos);
  wait(submit(buffer, {}, {}));

  return accelStructuresPool_.create(std::move(accelStruct));
}

lvk::AccelStructHandle lvk::VulkanContext::createTLAS(const AccelStructDesc& desc, Result* outResult) {
  // see cmdUpdateTLAS(): such TLASes are rebuilt instead of updated
  if (workaround_noMultiInstanceTLASUpdate_ && (desc.buildFlags & AccelStructBuildFlagBits_AllowUpdate) &&
      desc.buildRange.primitiveCount > 1) {
    AccelStructDesc descNoUpdate = desc;
    descNoUpdate.buildFlags &= ~AccelStructBuildFlagBits_AllowUpdate;
    return createTLAS(descNoUpdate, outResult);
  }

  VkAccelerationStructureGeometryKHR accelerationStructureGeometry{};
  VkAccelerationStructureBuildSizesInfoKHR accelerationStructureBuildSizesInfo{};
  getBuildInfoTLAS(desc, accelerationStructureGeometry, accelerationStructureBuildSizesInfo);

  char debugNameBuffer[256] = {0};
  if (desc.debugName) {
    (void)snprintf(debugNameBuffer, sizeof(debugNameBuffer) - 1, "Buffer: %s", desc.debugName);
  }
  lvk::AccelerationStructure accelStruct = {
      .isTLAS = true,
      .buildFlags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .buildRangeInfo =
          {
              .primitiveCount = desc.buildRange.primitiveCount,
              .primitiveOffset = desc.buildRange.primitiveOffset,
              .firstVertex = desc.buildRange.firstVertex,
              .transformOffset = desc.buildRange.transformOffset,
          },
      .buffer = createBuffer(
          {
              .usage = lvk::BufferUsageBits_AccelStructStorage,
              .storage = lvk::StorageType_Device,
              .size = accelerationStructureBuildSizesInfo.accelerationStructureSize,
              .debugName = debugNameBuffer,
          },
          nullptr,
          outResult),
  };

  if (has_KHR_device_address_commands_) {
    // vkCreateAccelerationStructureKHR() is a legacy command when VK_KHR_device_address_commands is enabled
    const lvk::VulkanBuffer* buf = buffersPool_.get(accelStruct.buffer);
    const VkAccelerationStructureCreateInfo2KHR ciAccelerationStructure = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_2_KHR,
        .addressRange = {.address = buf->vkDeviceAddress_, .size = accelerationStructureBuildSizesInfo.accelerationStructureSize},
        .addressFlags = buf->getVkAddressCommandFlags(),
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    };
    VK_ASSERT(vkCreateAccelerationStructure2KHR(vkDevice_, &ciAccelerationStructure, nullptr, &accelStruct.vkHandle));
  } else {
    const VkAccelerationStructureCreateInfoKHR ciAccelerationStructure = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = getVkBuffer(this, accelStruct.buffer),
        .size = accelerationStructureBuildSizesInfo.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    };
    VK_ASSERT(vkCreateAccelerationStructureKHR(vkDevice_, &ciAccelerationStructure, nullptr, &accelStruct.vkHandle));
  }

  if (!LVK_VERIFY(accelStruct.vkHandle)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "Cannot create VkAccelerationStructureKHR");
    return {};
  }

  lvk::Holder<lvk::BufferHandle> scratchBuffer = createBuffer(
      {
          .usage = lvk::BufferUsageBits_Storage,
          .storage = lvk::StorageType_Device,
          .size = accelerationStructureBuildSizesInfo.buildScratchSize,
          .debugName = "Buffer: TLAS scratch",
      },
      nullptr,
      outResult);

  const VkAccelerationStructureBuildGeometryInfoKHR accelerationBuildGeometryInfo = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .dstAccelerationStructure = accelStruct.vkHandle,
      .geometryCount = 1,
      .pGeometries = &accelerationStructureGeometry,
      .scratchData = {.deviceAddress = getAlignedAddress(gpuAddress(scratchBuffer),
                                                         accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment)},
  };
  if (desc.buildFlags & lvk::AccelStructBuildFlagBits_AllowUpdate) {
    // Store scratch buffer for future updates
    accelStruct.scratchBuffer = std::move(scratchBuffer);
  }

  const VkAccelerationStructureBuildRangeInfoKHR* accelerationBuildStructureRangeInfos[] = {&accelStruct.buildRangeInfo};

  lvk::ICommandBuffer& buffer = acquireCommandBuffer();
  vkCmdBuildAccelerationStructuresKHR(
      lvk::getVkCommandBuffer(buffer), 1, &accelerationBuildGeometryInfo, accelerationBuildStructureRangeInfos);
  wait(submit(buffer, {}, {}));

  const VkAccelerationStructureDeviceAddressInfoKHR accelerationDeviceAddressInfo = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = accelStruct.vkHandle,
  };
  accelStruct.deviceAddress = vkGetAccelerationStructureDeviceAddressKHR(vkDevice_, &accelerationDeviceAddressInfo);

  return accelStructuresPool_.create(std::move(accelStruct));
}

static_assert(1 << (sizeof(lvk::Format) * 8) <= LVK_ARRAY_NUM_ELEMENTS(lvk::VulkanContextImpl::ycbcrConversionData_),
              "There aren't enough elements in `ycbcrConversionData_` to be accessed by lvk::Format");

VkSampler lvk::VulkanContext::getOrCreateYcbcrSampler(lvk::Format format) {
  const VkSamplerYcbcrConversionInfo* info = getOrCreateYcbcrConversionInfo(format);

  if (!info) {
    return VK_NULL_HANDLE;
  }

  return *samplersPool_.get(pimpl_->ycbcrConversionData_[format].sampler);
}

const VkSamplerYcbcrConversionInfo* lvk::VulkanContext::getOrCreateYcbcrConversionInfo(lvk::Format format) {
  if (pimpl_->ycbcrConversionData_[format].info.sType) {
    return &pimpl_->ycbcrConversionData_[format].info;
  }

  if (!LVK_VERIFY(vkFeatures11_.samplerYcbcrConversion)) {
    LVK_ASSERT_MSG(false, "Ycbcr samplers are not supported");
    return nullptr;
  }

  const VkFormat vkFormat = lvk::formatToVkFormat(format);

  VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
  };
  vkGetPhysicalDeviceFormatProperties2(getVkPhysicalDevice(), vkFormat, &props);

  const bool cosited = (props.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT) != 0;
  const bool midpoint = (props.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT) != 0;
  const bool isDisjoint = (props.formatProperties.optimalTilingFeatures & VK_FORMAT_FEATURE_DISJOINT_BIT) != 0;

  if (!LVK_VERIFY(cosited || midpoint)) {
    LVK_ASSERT_MSG(cosited || midpoint, "Unsupported Ycbcr feature");
    return nullptr;
  }

  const VkSamplerYcbcrConversionCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO,
      .format = vkFormat,
      .ycbcrModel = VK_SAMPLER_YCBCR_MODEL_CONVERSION_YCBCR_709,
      .ycbcrRange = VK_SAMPLER_YCBCR_RANGE_ITU_NARROW,
      .components = {VK_COMPONENT_SWIZZLE_IDENTITY,
                     VK_COMPONENT_SWIZZLE_IDENTITY,
                     VK_COMPONENT_SWIZZLE_IDENTITY,
                     VK_COMPONENT_SWIZZLE_IDENTITY},
      .xChromaOffset = midpoint ? VK_CHROMA_LOCATION_MIDPOINT : VK_CHROMA_LOCATION_COSITED_EVEN,
      .yChromaOffset = midpoint ? VK_CHROMA_LOCATION_MIDPOINT : VK_CHROMA_LOCATION_COSITED_EVEN,
      .chromaFilter = VK_FILTER_LINEAR,
      .forceExplicitReconstruction = VK_FALSE,
  };

  VkSamplerYcbcrConversionInfo info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO,
      .pNext = nullptr,
  };
  vkCreateSamplerYcbcrConversion(vkDevice_, &ci, nullptr, &info.conversion);

  // check properties
  VkSamplerYcbcrConversionImageFormatProperties samplerYcbcrConversionImageFormatProps = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_IMAGE_FORMAT_PROPERTIES,
  };
  VkImageFormatProperties2 imageFormatProps = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = &samplerYcbcrConversionImageFormatProps,
  };
  const VkPhysicalDeviceImageFormatInfo2 imageFormatInfo = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
      .format = vkFormat,
      .type = VK_IMAGE_TYPE_2D,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_SAMPLED_BIT,
      .flags = isDisjoint ? VK_IMAGE_CREATE_DISJOINT_BIT : VkImageCreateFlags{0},
  };
  vkGetPhysicalDeviceImageFormatProperties2(getVkPhysicalDevice(), &imageFormatInfo, &imageFormatProps);

  LVK_ASSERT(samplerYcbcrConversionImageFormatProps.combinedImageSamplerDescriptorCount <= 3);

  const VkSamplerCreateInfo cinfo = samplerStateDescToVkSamplerCreateInfo({}, getVkPhysicalDeviceProperties().limits);

  pimpl_->ycbcrConversionData_[format].info = info;
  pimpl_->ycbcrConversionData_[format].sampler = {this, this->createSampler(cinfo, nullptr, format, "YUV sampler")};
  pimpl_->numYcbcrSamplers_++;
  awaitingNewImmutableSamplers_ = true;

  return &pimpl_->ycbcrConversionData_[format].info;
}

VkPipeline lvk::VulkanContext::getVkPipeline(RenderPipelineHandle handle, RenderPassState passState) {
  lvk::RenderPipelineState* rps = renderPipelinesPool_.get(handle);

  if (!rps) {
    return VK_NULL_HANDLE;
  }

  // Adreno 840: infer the active YUV texture index from the pipeline's specialization constant (the same value that indexed kSamplersYUV[]
  // in the original shader before array stripping)
  if (workaround_noYcbcrSamplerArray_ && pimpl_->numYcbcrSamplers_ &&
      rps->workaround_yuvTextureIndex_ != pimpl_->workaround_activeYuvTextureIndex_) {
    const uint32_t idx = rps->workaround_yuvTextureIndex_; // some ad hoc guessing...
    const bool isYuv = idx < texturesPool_.objects_.size() && lvk::getNumImagePlanes(texturesPool_.objects_[idx].vkImageFormat_) > 1;
    if (isYuv) {
      pimpl_->workaround_activeYuvTextureIndex_ = idx;
      awaitingNewImmutableSamplers_ = true;
      awaitingCreation_ = true;
    }
  }

  checkAndUpdateDescriptorSets();

  const DescriptorSet& dset = DSets_[lastUpdatedDSet_];

  if (rps->lastVkDescriptorSetLayout_ != dset.vkDSL || rps->renderPassState_ != passState) {
    deferredTask(std::packaged_task<void()>(
        [device = getVkDevice(), pipeline = rps->pipeline_]() { vkDestroyPipeline(device, pipeline, nullptr); }));
    deferredTask(std::packaged_task<void()>(
        [device = getVkDevice(), layout = rps->pipelineLayout_]() { vkDestroyPipelineLayout(device, layout, nullptr); }));
    rps->pipeline_ = VK_NULL_HANDLE;
    rps->lastVkDescriptorSetLayout_ = dset.vkDSL;
    rps->renderPassState_ = passState;
  }

  if (rps->pipeline_ != VK_NULL_HANDLE) {
    return rps->pipeline_;
  }

  // build a new Vulkan pipeline

  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;

  const RenderPipelineDesc& desc = rps->desc_;

  const uint32_t numColorAttachments = rps->desc_.getNumColorAttachments();

  // Not all attachments are valid. We need to create color blend attachments only for active attachments
  VkPipelineColorBlendAttachmentState colorBlendAttachmentStates[LVK_MAX_COLOR_ATTACHMENTS] = {};
  VkFormat colorAttachmentFormats[LVK_MAX_COLOR_ATTACHMENTS] = {};

  for (uint32_t i = 0; i != numColorAttachments; i++) {
    const lvk::ColorAttachment& attachment = desc.color[i];
    LVK_ASSERT(attachment.format != Format_Invalid);
    colorAttachmentFormats[i] = formatToVkFormat(attachment.format);
    if (!attachment.blendEnabled) {
      colorBlendAttachmentStates[i] = VkPipelineColorBlendAttachmentState{
          .blendEnable = VK_FALSE,
          .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
          .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
          .colorBlendOp = VK_BLEND_OP_ADD,
          .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
          .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
          .alphaBlendOp = VK_BLEND_OP_ADD,
          .colorWriteMask = (VkColorComponentFlags)attachment.colorWriteMask,
      };
    } else {
      colorBlendAttachmentStates[i] = VkPipelineColorBlendAttachmentState{
          .blendEnable = VK_TRUE,
          .srcColorBlendFactor = blendFactorToVkBlendFactor(attachment.srcRGBBlendFactor),
          .dstColorBlendFactor = blendFactorToVkBlendFactor(attachment.dstRGBBlendFactor),
          .colorBlendOp = blendOpToVkBlendOp(attachment.rgbBlendOp),
          .srcAlphaBlendFactor = blendFactorToVkBlendFactor(attachment.srcAlphaBlendFactor),
          .dstAlphaBlendFactor = blendFactorToVkBlendFactor(attachment.dstAlphaBlendFactor),
          .alphaBlendOp = blendOpToVkBlendOp(attachment.alphaBlendOp),
          .colorWriteMask = (VkColorComponentFlags)attachment.colorWriteMask,
      };
    }
  }

  const lvk::ShaderModuleState* vertModule = shaderModulesPool_.get(desc.smVert);
  const lvk::ShaderModuleState* tescModule = shaderModulesPool_.get(desc.smTesc);
  const lvk::ShaderModuleState* teseModule = shaderModulesPool_.get(desc.smTese);
  const lvk::ShaderModuleState* geomModule = shaderModulesPool_.get(desc.smGeom);
  const lvk::ShaderModuleState* fragModule = shaderModulesPool_.get(desc.smFrag);
  const lvk::ShaderModuleState* taskModule = shaderModulesPool_.get(desc.smTask);
  const lvk::ShaderModuleState* meshModule = shaderModulesPool_.get(desc.smMesh);

  LVK_ASSERT(vertModule || meshModule);

  if (tescModule || teseModule || desc.patchControlPoints) {
    LVK_ASSERT_MSG(tescModule && teseModule, "Both tessellation control and evaluation shaders should be provided");
    LVK_ASSERT(desc.patchControlPoints > 0 &&
               desc.patchControlPoints <= vkPhysicalDeviceProperties2_.properties.limits.maxTessellationPatchSize);
  }

  const VkPipelineVertexInputStateCreateInfo ciVertexInputState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = rps->numBindings_,
      .pVertexBindingDescriptions = rps->numBindings_ ? rps->vkBindings_ : nullptr,
      .vertexAttributeDescriptionCount = rps->numAttributes_,
      .pVertexAttributeDescriptions = rps->numAttributes_ ? rps->vkAttributes_ : nullptr,
  };

  VkSpecializationMapEntry entries[SpecializationConstantDesc::LVK_SPECIALIZATION_CONSTANTS_MAX] = {};

  const VkSpecializationInfo si = lvk::getPipelineShaderStageSpecializationInfo(desc.specInfo, entries);

  // create pipeline layout
  {
#define UPDATE_PUSH_CONSTANT_SIZE(sm, bit)                                  \
  if (sm) {                                                                 \
    pushConstantsSize = std::max(pushConstantsSize, sm->pushConstantsSize); \
    rps->shaderStageFlags_ |= bit;                                          \
  }
    rps->shaderStageFlags_ = 0;
    uint32_t pushConstantsSize = 0;
    UPDATE_PUSH_CONSTANT_SIZE(vertModule, VK_SHADER_STAGE_VERTEX_BIT);
    UPDATE_PUSH_CONSTANT_SIZE(tescModule, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT);
    UPDATE_PUSH_CONSTANT_SIZE(teseModule, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT);
    UPDATE_PUSH_CONSTANT_SIZE(geomModule, VK_SHADER_STAGE_GEOMETRY_BIT);
    UPDATE_PUSH_CONSTANT_SIZE(fragModule, VK_SHADER_STAGE_FRAGMENT_BIT);
    UPDATE_PUSH_CONSTANT_SIZE(taskModule, VK_SHADER_STAGE_TASK_BIT_EXT);
    UPDATE_PUSH_CONSTANT_SIZE(meshModule, VK_SHADER_STAGE_MESH_BIT_EXT);
#undef UPDATE_PUSH_CONSTANT_SIZE

    // maxPushConstantsSize is guaranteed to be at least 128 bytes
    // https://www.khronos.org/registry/vulkan/specs/1.3/html/vkspec.html#features-limits
    // Table 32. Required Limits
    const VkPhysicalDeviceLimits& limits = getVkPhysicalDeviceProperties().limits;
    if (!LVK_VERIFY(pushConstantsSize <= limits.maxPushConstantsSize)) {
      LLOGW("Push constants size exceeded %u (max %u bytes)", pushConstantsSize, limits.maxPushConstantsSize);
    }

    const VkDescriptorSetLayout dsls[] = {dset.vkDSL, dslInputAttachments_};
    const VkPushConstantRange range = {
        .stageFlags = rps->shaderStageFlags_,
        .offset = 0,
        .size = (uint32_t)getAlignedSize(pushConstantsSize, 16),
    };
    const VkPipelineLayoutCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = (uint32_t)LVK_ARRAY_NUM_ELEMENTS(dsls),
        .pSetLayouts = dsls,
        .pushConstantRangeCount = pushConstantsSize ? 1u : 0u,
        .pPushConstantRanges = pushConstantsSize ? &range : nullptr,
    };
    VK_ASSERT(vkCreatePipelineLayout(vkDevice_, &ci, nullptr, &layout));
    char pipelineLayoutName[256] = {0};
    if (rps->desc_.debugName) {
      (void)snprintf(pipelineLayoutName, sizeof(pipelineLayoutName) - 1, "Pipeline Layout: %s", rps->desc_.debugName);
    }
    VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_PIPELINE_LAYOUT, (uint64_t)layout, pipelineLayoutName));
  }

  lvk::VulkanPipelineBuilder()
      // from Vulkan 1.0
      .dynamicState(VK_DYNAMIC_STATE_VIEWPORT)
      .dynamicState(VK_DYNAMIC_STATE_SCISSOR)
      .dynamicState(VK_DYNAMIC_STATE_DEPTH_BIAS)
      .dynamicState(VK_DYNAMIC_STATE_BLEND_CONSTANTS)
      .dynamicState(VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK)
      .dynamicState(VK_DYNAMIC_STATE_STENCIL_WRITE_MASK)
      .dynamicState(VK_DYNAMIC_STATE_STENCIL_REFERENCE)
      .dynamicState(VK_DYNAMIC_STATE_DEPTH_BOUNDS)
      // from Vulkan 1.3 or VK_EXT_extended_dynamic_state
      .dynamicState(VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE)
      .dynamicState(VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE)
      .dynamicState(VK_DYNAMIC_STATE_DEPTH_COMPARE_OP)
      .dynamicState(VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE)
      .dynamicState(VK_DYNAMIC_STATE_STENCIL_OP)
      .dynamicState(VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE)
      // from Vulkan 1.3 or VK_EXT_extended_dynamic_state2
      .dynamicState(VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE)
      .dynamicState(VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE, meshModule == nullptr) // forbidden on mesh pipelines (no input assembly)
      // from VK_KHR_fragment_shading_rate
      .dynamicState(VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR, has_KHR_fragment_shading_rate_)
      .createFlags(VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR, passState.hasAttachmentFSR)
      // from VK_EXT_fragment_density_map
      .createFlags(VK_PIPELINE_CREATE_RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_BIT_EXT, passState.hasAttachmentFDM)
      .primitiveTopology(topologyToVkPrimitiveTopology(desc.topology))
      .rasterizationSamples(getVulkanSampleCountFlags(desc.samplesCount, getFramebufferMSAABitMask()), desc.minSampleShading)
      .alphaToCoverage(desc.alphaToCoverage)
      .polygonMode(polygonModeToVkPolygonMode(desc.polygonMode))
      .provokingVertex(desc.provokingVertexLast ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
                       has_EXT_provoking_vertex_)
      .shaderStage(taskModule ? lvk::getPipelineShaderStageCreateInfo(
                                    VK_SHADER_STAGE_TASK_BIT_EXT, taskModule->ci, desc.entryPointTask, &si, taskModule->sm)
                              : VkPipelineShaderStageCreateInfo{.module = VK_NULL_HANDLE})
      .shaderStage(meshModule ? lvk::getPipelineShaderStageCreateInfo(
                                    VK_SHADER_STAGE_MESH_BIT_EXT, meshModule->ci, desc.entryPointMesh, &si, meshModule->sm)
                              : lvk::getPipelineShaderStageCreateInfo(
                                    VK_SHADER_STAGE_VERTEX_BIT, vertModule->ci, desc.entryPointVert, &si, vertModule->sm))
      .shaderStage(fragModule ? lvk::getPipelineShaderStageCreateInfo(
                                    VK_SHADER_STAGE_FRAGMENT_BIT, fragModule->ci, desc.entryPointFrag, &si, fragModule->sm)
                              : VkPipelineShaderStageCreateInfo{.module = VK_NULL_HANDLE})
      .shaderStage(tescModule ? lvk::getPipelineShaderStageCreateInfo(
                                    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, tescModule->ci, desc.entryPointTesc, &si, tescModule->sm)
                              : VkPipelineShaderStageCreateInfo{.module = VK_NULL_HANDLE})
      .shaderStage(teseModule ? lvk::getPipelineShaderStageCreateInfo(
                                    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, teseModule->ci, desc.entryPointTese, &si, teseModule->sm)
                              : VkPipelineShaderStageCreateInfo{.module = VK_NULL_HANDLE})
      .shaderStage(geomModule ? lvk::getPipelineShaderStageCreateInfo(
                                    VK_SHADER_STAGE_GEOMETRY_BIT, geomModule->ci, desc.entryPointGeom, &si, geomModule->sm)
                              : VkPipelineShaderStageCreateInfo{.module = VK_NULL_HANDLE})
      .cullMode(cullModeToVkCullMode(desc.cullMode))
      .frontFace(windingModeToVkFrontFace(desc.frontFace))
      .vertexInputState(ciVertexInputState)
      .viewMask(passState.viewMask)
      .colorAttachments(colorBlendAttachmentStates, colorAttachmentFormats, numColorAttachments)
      .depthAttachmentFormat(formatToVkFormat(desc.depthFormat))
      .stencilAttachmentFormat(formatToVkFormat(desc.stencilFormat))
      .patchControlPoints(desc.patchControlPoints)
      .build(vkDevice_, pipelineCache_, layout, &pipeline, desc.debugName);

  rps->pipeline_ = pipeline;
  rps->pipelineLayout_ = layout;

  return pipeline;
}

VkPipeline lvk::VulkanContext::getVkPipeline(RayTracingPipelineHandle handle) {
  lvk::RayTracingPipelineState* rtps = rayTracingPipelinesPool_.get(handle);

  if (!rtps) {
    return VK_NULL_HANDLE;
  }

  checkAndUpdateDescriptorSets();

  const DescriptorSet& dset = DSets_[lastUpdatedDSet_];

  if (rtps->lastVkDescriptorSetLayout_ != dset.vkDSL) {
    deferredTask(
        std::packaged_task<void()>([device = vkDevice_, pipeline = rtps->pipeline_]() { vkDestroyPipeline(device, pipeline, nullptr); }));
    deferredTask(std::packaged_task<void()>(
        [device = vkDevice_, layout = rtps->pipelineLayout_]() { vkDestroyPipelineLayout(device, layout, nullptr); }));
    rtps->pipeline_ = VK_NULL_HANDLE;
    rtps->pipelineLayout_ = VK_NULL_HANDLE;
    rtps->lastVkDescriptorSetLayout_ = dset.vkDSL;
  }

  if (rtps->pipeline_) {
    return rtps->pipeline_;
  }

  // build a new Vulkan ray tracing pipeline
  LVK_ASSERT(!rtps->smRayGen_.empty());

  // create pipeline layout
  {
#define UPDATE_PUSH_CONSTANT_SIZE(sm, bit)                                                        \
  if (const ShaderModuleState* sms = shaderModulesPool_.get(sm); sms && sms->pushConstantsSize) { \
    pushConstantsSize = std::max(pushConstantsSize, sms->pushConstantsSize);                      \
    rtps->shaderStageFlags_ |= bit;                                                               \
  }
    rtps->shaderStageFlags_ = 0;
    uint32_t pushConstantsSize = 0;
    for (const ShaderModuleHandle sm : rtps->smRayGen_)
      UPDATE_PUSH_CONSTANT_SIZE(sm, VK_SHADER_STAGE_RAYGEN_BIT_KHR);
    for (const ShaderModuleHandle sm : rtps->smMiss_)
      UPDATE_PUSH_CONSTANT_SIZE(sm, VK_SHADER_STAGE_MISS_BIT_KHR);
    for (const ShaderModuleHandle sm : rtps->smCallable_)
      UPDATE_PUSH_CONSTANT_SIZE(sm, VK_SHADER_STAGE_CALLABLE_BIT_KHR);
    for (const RayTracingHitGroupDesc& hg : rtps->hitGroups_) {
      UPDATE_PUSH_CONSTANT_SIZE(hg.smAnyHit, VK_SHADER_STAGE_ANY_HIT_BIT_KHR);
      UPDATE_PUSH_CONSTANT_SIZE(hg.smClosestHit, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR);
      UPDATE_PUSH_CONSTANT_SIZE(hg.smIntersection, VK_SHADER_STAGE_INTERSECTION_BIT_KHR);
    }
#undef UPDATE_PUSH_CONSTANT_SIZE

    // maxPushConstantsSize is guaranteed to be at least 128 bytes
    // https://www.khronos.org/registry/vulkan/specs/1.3/html/vkspec.html#features-limits
    // Table 32. Required Limits
    const VkPhysicalDeviceLimits& limits = getVkPhysicalDeviceProperties().limits;
    if (!LVK_VERIFY(pushConstantsSize <= limits.maxPushConstantsSize)) {
      LLOGW("Push constants size exceeded %u (max %u bytes)", pushConstantsSize, limits.maxPushConstantsSize);
    }

    const VkPushConstantRange range = {
        .stageFlags = rtps->shaderStageFlags_,
        .size = (uint32_t)getAlignedSize(pushConstantsSize, 16),
    };

    const VkPipelineLayoutCreateInfo ciPipelineLayout = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dset.vkDSL,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    };
    VK_ASSERT(vkCreatePipelineLayout(vkDevice_, &ciPipelineLayout, nullptr, &rtps->pipelineLayout_));
    char pipelineLayoutName[256] = {0};
    if (rtps->debugName_) {
      (void)snprintf(pipelineLayoutName, sizeof(pipelineLayoutName) - 1, "Pipeline Layout: %s", rtps->debugName_);
    }
    VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_PIPELINE_LAYOUT, (uint64_t)rtps->pipelineLayout_, pipelineLayoutName));
  }

  VkSpecializationMapEntry entries[SpecializationConstantDesc::LVK_SPECIALIZATION_CONSTANTS_MAX] = {};

  const VkSpecializationInfo siComp = lvk::getPipelineShaderStageSpecializationInfo(rtps->specInfo_, entries);

  // each hit group can have up to 3 shader stages
  const size_t kMaxRayTracingShaderStages =
      rtps->smRayGen_.size() + rtps->smMiss_.size() + rtps->smCallable_.size() + 3 * rtps->hitGroups_.size();
  std::vector<VkPipelineShaderStageCreateInfo> ciShaderStages(kMaxRayTracingShaderStages);
  uint32_t numShaderStages = 0;

  // append a shader stage entry and return its index into ciShaderStages[], or VK_SHADER_UNUSED_KHR if no shader
  auto addStage = [&](VkShaderStageFlagBits flag, ShaderModuleHandle sm) -> uint32_t {
    const ShaderModuleState* state = shaderModulesPool_.get(sm);
    if (!state || !state->ci.pCode)
      return VK_SHADER_UNUSED_KHR;
    ciShaderStages[numShaderStages] = lvk::getPipelineShaderStageCreateInfo(flag, state->ci, "main", &siComp, state->sm);
    return numShaderStages++;
  };

  const uint32_t kMaxShaderGroups =
      (uint32_t)(rtps->smRayGen_.size() + rtps->smMiss_.size() + rtps->smCallable_.size() + rtps->hitGroups_.size());
  std::vector<VkRayTracingShaderGroupCreateInfoKHR> shaderGroups(kMaxShaderGroups);
  uint32_t numShaderGroups = 0;
  uint32_t idxMiss = 0;
  uint32_t numMissGroups = 0;
  uint32_t idxHit = 0;
  uint32_t numHitGroups = 0;
  uint32_t idxCallable = 0;
  uint32_t numCallableGroups = 0;

  // ray generation groups
  for (const ShaderModuleHandle sm : rtps->smRayGen_) {
    if (shaderModulesPool_.get(sm)) {
      shaderGroups[numShaderGroups++] = VkRayTracingShaderGroupCreateInfoKHR{
          .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = addStage(VK_SHADER_STAGE_RAYGEN_BIT_KHR, sm),
          .closestHitShader = VK_SHADER_UNUSED_KHR,
          .anyHitShader = VK_SHADER_UNUSED_KHR,
          .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
    }
  }
  // miss groups
  for (const ShaderModuleHandle sm : rtps->smMiss_) {
    if (shaderModulesPool_.get(sm)) {
      if (!numMissGroups)
        idxMiss = numShaderGroups;
      numMissGroups++;
      shaderGroups[numShaderGroups++] = VkRayTracingShaderGroupCreateInfoKHR{
          .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = addStage(VK_SHADER_STAGE_MISS_BIT_KHR, sm),
          .closestHitShader = VK_SHADER_UNUSED_KHR,
          .anyHitShader = VK_SHADER_UNUSED_KHR,
          .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
    }
  }
  // hit groups: add chit/ahit/intr stages per-group so indices are correct for each pairing
  for (const RayTracingHitGroupDesc& hg : rtps->hitGroups_) {
    if (hg.smAnyHit || hg.smClosestHit || hg.smIntersection) {
      if (!numHitGroups)
        idxHit = numShaderGroups;
      numHitGroups++;
      shaderGroups[numShaderGroups++] = VkRayTracingShaderGroupCreateInfoKHR{
          .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
          .generalShader = VK_SHADER_UNUSED_KHR,
          .closestHitShader = addStage(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, hg.smClosestHit),
          .anyHitShader = addStage(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, hg.smAnyHit),
          .intersectionShader = addStage(VK_SHADER_STAGE_INTERSECTION_BIT_KHR, hg.smIntersection),
      };
    }
  }
  // callable groups
  for (const ShaderModuleHandle sm : rtps->smCallable_) {
    if (shaderModulesPool_.get(sm)) {
      if (!numCallableGroups)
        idxCallable = numShaderGroups;
      numCallableGroups++;
      shaderGroups[numShaderGroups++] = VkRayTracingShaderGroupCreateInfoKHR{
          .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
          .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
          .generalShader = addStage(VK_SHADER_STAGE_CALLABLE_BIT_KHR, sm),
          .closestHitShader = VK_SHADER_UNUSED_KHR,
          .anyHitShader = VK_SHADER_UNUSED_KHR,
          .intersectionShader = VK_SHADER_UNUSED_KHR,
      };
    }
  }

  const uint32_t maxDepth = rayTracingPipelineProperties_.maxRayRecursionDepth;
  const uint32_t depth = rtps->maxRecursionDepth_ ? rtps->maxRecursionDepth_ : config_.maxRayRecursionDepth;
  const VkDynamicState dynamicState = VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
  const VkPipelineDynamicStateCreateInfo ciDynamicState = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dynamicState,
  };
  const VkRayTracingPipelineCreateInfoKHR ciRayTracingPipeline = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .flags = rtps->opacityMicromaps_ ? VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_KHR : 0u,
      .stageCount = numShaderStages,
      .pStages = ciShaderStages.data(),
      .groupCount = numShaderGroups,
      .pGroups = shaderGroups.data(),
      .maxPipelineRayRecursionDepth = depth ? std::min(depth, maxDepth) : maxDepth,
      .pDynamicState = rtps->stackSize_ ? &ciDynamicState : nullptr,
      .layout = rtps->pipelineLayout_,
  };
  VK_ASSERT(vkCreateRayTracingPipelinesKHR(vkDevice_, VK_NULL_HANDLE, pipelineCache_, 1, &ciRayTracingPipeline, nullptr, &rtps->pipeline_));

  // shader binding table
  const VkPhysicalDeviceRayTracingPipelinePropertiesKHR& props = rayTracingPipelineProperties_;
  const uint32_t handleSize = props.shaderGroupHandleSize;
  const uint32_t handleSizeAligned = getAlignedSize(props.shaderGroupHandleSize, props.shaderGroupHandleAlignment);
  const uint32_t sbtSize = numShaderGroups * handleSizeAligned;

  LVK_ASSERT(sbtSize);

  std::vector<uint8_t> shaderHandleStorage(sbtSize);
  VK_ASSERT(vkGetRayTracingShaderGroupHandlesKHR(vkDevice_, rtps->pipeline_, 0, numShaderGroups, sbtSize, shaderHandleStorage.data()));

  const VkDeviceSize sbtEntrySizeAligned = getAlignedSize(handleSizeAligned, props.shaderGroupBaseAlignment);
  const VkDeviceSize sbtBufferSize = numShaderGroups * sbtEntrySizeAligned;

  // repack SBT respecting `shaderGroupBaseAlignment`
  std::vector<uint8_t> sbtStorage(sbtBufferSize);
  for (uint32_t i = 0; i != numShaderGroups; i++) {
    memcpy(sbtStorage.data() + i * sbtEntrySizeAligned, shaderHandleStorage.data() + i * handleSizeAligned, handleSize);
  }

  rtps->sbt = createBuffer(
      {
          .usage = lvk::BufferUsageBits_ShaderBindingTable,
          .storage = lvk::StorageType_Device,
          .size = sbtBufferSize + props.shaderGroupBaseAlignment,
          .debugName = "Buffer: SBT",
      },
      nullptr,
      nullptr);
  const uint64_t baseAddress = getAlignedAddress(gpuAddress(rtps->sbt), props.shaderGroupBaseAlignment);
  const uint64_t offset = baseAddress - gpuAddress(rtps->sbt);
  upload(rtps->sbt, sbtStorage.data(), sbtBufferSize, offset);
  // generate SBT entries; stride must be sbtEntrySizeAligned (respects shaderGroupBaseAlignment),
  // and size must cover all records in each group so the hardware can index into them correctly
  rtps->sbtEntryRayGen = {
      .deviceAddress = baseAddress,
      .stride = sbtEntrySizeAligned,
      .size = sbtEntrySizeAligned, // ray gen: size == stride (exactly one record used at a time)
  };
  rtps->sbtEntryMiss = {
      .deviceAddress = numMissGroups ? baseAddress + idxMiss * sbtEntrySizeAligned : 0,
      .stride = sbtEntrySizeAligned,
      .size = numMissGroups * sbtEntrySizeAligned,
  };
  rtps->sbtEntryHit = {
      .deviceAddress = numHitGroups ? baseAddress + idxHit * sbtEntrySizeAligned : 0,
      .stride = sbtEntrySizeAligned,
      .size = numHitGroups * sbtEntrySizeAligned,
  };
  rtps->sbtEntryCallable = {
      .deviceAddress = numCallableGroups ? baseAddress + idxCallable * sbtEntrySizeAligned : 0,
      .stride = sbtEntrySizeAligned,
      .size = numCallableGroups * sbtEntrySizeAligned,
  };

  return rtps->pipeline_;
}

VkPipeline lvk::VulkanContext::getVkPipeline(ComputePipelineHandle handle) {
  lvk::ComputePipelineState* cps = computePipelinesPool_.get(handle);

  if (!cps) {
    return VK_NULL_HANDLE;
  }

  checkAndUpdateDescriptorSets();

  const DescriptorSet& dset = DSets_[lastUpdatedDSet_];

  if (cps->lastVkDescriptorSetLayout_ != dset.vkDSL) {
    deferredTask(
        std::packaged_task<void()>([device = vkDevice_, pipeline = cps->pipeline_]() { vkDestroyPipeline(device, pipeline, nullptr); }));
    deferredTask(std::packaged_task<void()>(
        [device = vkDevice_, layout = cps->pipelineLayout_]() { vkDestroyPipelineLayout(device, layout, nullptr); }));
    cps->pipeline_ = VK_NULL_HANDLE;
    cps->pipelineLayout_ = VK_NULL_HANDLE;
    cps->lastVkDescriptorSetLayout_ = dset.vkDSL;
  }

  if (cps->pipeline_ == VK_NULL_HANDLE) {
    const lvk::ShaderModuleState* sm = shaderModulesPool_.get(cps->desc_.smComp);

    LVK_ASSERT(sm);

    VkSpecializationMapEntry entries[SpecializationConstantDesc::LVK_SPECIALIZATION_CONSTANTS_MAX] = {};

    const VkSpecializationInfo siComp = lvk::getPipelineShaderStageSpecializationInfo(cps->desc_.specInfo, entries);

    // create pipeline layout
    {
      const VkPushConstantRange range = {
          .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
          .offset = 0,
          .size = (uint32_t)getAlignedSize(sm->pushConstantsSize, 16),
      };
      const VkPipelineLayoutCreateInfo ci = {
          .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
          .setLayoutCount = 1,
          .pSetLayouts = &dset.vkDSL,
          .pushConstantRangeCount = 1,
          .pPushConstantRanges = &range,
      };
      VK_ASSERT(vkCreatePipelineLayout(vkDevice_, &ci, nullptr, &cps->pipelineLayout_));
      char pipelineLayoutName[256] = {0};
      if (cps->desc_.debugName) {
        (void)snprintf(pipelineLayoutName, sizeof(pipelineLayoutName) - 1, "Pipeline Layout: %s", cps->desc_.debugName);
      }
      VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_PIPELINE_LAYOUT, (uint64_t)cps->pipelineLayout_, pipelineLayoutName));
    }

    const VkComputePipelineCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = 0,
        .stage = lvk::getPipelineShaderStageCreateInfo(VK_SHADER_STAGE_COMPUTE_BIT, sm->ci, cps->desc_.entryPoint, &siComp, sm->sm),
        .layout = cps->pipelineLayout_,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = -1,
    };
    VK_ASSERT(vkCreateComputePipelines(vkDevice_, pipelineCache_, 1, &ci, nullptr, &cps->pipeline_));
    VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_PIPELINE, (uint64_t)cps->pipeline_, cps->desc_.debugName));
  }

  return cps->pipeline_;
}

lvk::Holder<lvk::ComputePipelineHandle> lvk::VulkanContext::createComputePipeline(const ComputePipelineDesc& desc, Result* outResult) {
  if (!LVK_VERIFY(desc.smComp.valid())) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Missing compute shader");
    return {};
  }

  lvk::ComputePipelineState cps{desc};

  if (desc.specInfo.data && desc.specInfo.dataSize) {
    // copy into a local storage
    cps.specConstantDataStorage_ = malloc(desc.specInfo.dataSize);
    memcpy(cps.specConstantDataStorage_, desc.specInfo.data, desc.specInfo.dataSize);
    cps.desc_.specInfo.data = cps.specConstantDataStorage_;
  }

  return {this, computePipelinesPool_.create(std::move(cps))};
}

lvk::Holder<lvk::RayTracingPipelineHandle> lvk::VulkanContext::createRayTracingPipeline(const RayTracingPipelineDesc& desc,
                                                                                        Result* outResult) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(has_KHR_ray_tracing_pipeline_)) {
    Result::setResult(outResult, Result(Result::Code::RuntimeError, "VK_KHR_ray_tracing_pipeline is not enabled"));
    return {};
  }

  if (desc.opacityMicromaps && !LVK_VERIFY(has_KHR_opacity_micromap_)) {
    Result::setResult(outResult, Result(Result::Code::RuntimeError, "VK_KHR_opacity_micromap is not enabled"));
    return {};
  }

  RayTracingPipelineState rtps = {
      .smRayGen_ = {desc.smRayGen.cbegin(), desc.smRayGen.cend()},
      .smMiss_ = {desc.smMiss.cbegin(), desc.smMiss.cend()},
      .smCallable_ = {desc.smCallable.cbegin(), desc.smCallable.cend()},
      .hitGroups_ = {desc.hitGroups.cbegin(), desc.hitGroups.cend()},
      .specInfo_ = desc.specInfo,
      .maxRecursionDepth_ = desc.maxRecursionDepth,
      .stackSize_ = desc.stackSize,
      .opacityMicromaps_ = desc.opacityMicromaps,
      .debugName_ = desc.debugName,
  };

  if (desc.specInfo.data && desc.specInfo.dataSize) {
    // copy into a local storage
    rtps.specConstantDataStorage_ = malloc(desc.specInfo.dataSize);
    memcpy(rtps.specConstantDataStorage_, desc.specInfo.data, desc.specInfo.dataSize);
    rtps.specInfo_.data = rtps.specConstantDataStorage_;
  }

  return {this, rayTracingPipelinesPool_.create(std::move(rtps))};
}

lvk::Holder<lvk::RenderPipelineHandle> lvk::VulkanContext::createRenderPipeline(const RenderPipelineDesc& desc, Result* outResult) {
  if (desc.smMesh.valid()) {
    if (!LVK_VERIFY(!desc.vertexInput.getNumAttributes() && !desc.vertexInput.getNumInputBindings())) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Cannot have vertexInput with mesh shaders");
      return {};
    }
    if (!LVK_VERIFY(!desc.smVert.valid())) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Cannot have both vertex and mesh shaders");
      return {};
    }
    if (!LVK_VERIFY(!desc.smTesc.valid() && !desc.smTese.valid())) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Cannot have both tessellation and mesh shaders");
      return {};
    }
    if (!LVK_VERIFY(!desc.smGeom.valid())) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Cannot have both geometry and mesh shaders");
      return {};
    }
  } else {
    if (!LVK_VERIFY(desc.smVert.valid())) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Missing vertex shader");
      return {};
    }
  }

  RenderPipelineState rps = {.desc_ = desc};

  // Adreno 840: find the spec constant whose value is a valid YUV texture index (the one that was used to index
  // kSamplersYUV[] before array stripping)
  if (workaround_noYcbcrSamplerArray_ && desc.specInfo.data) {
    for (uint32_t i = 0; i != desc.specInfo.getNumSpecializationConstants(); i++) {
      const SpecializationConstantEntry& entry = desc.specInfo.entries[i];
      // some ad hoc guessing...
      if (entry.size == sizeof(uint32_t) && entry.offset + sizeof(uint32_t) <= desc.specInfo.dataSize) {
        const uint32_t value = *(const uint32_t*)((const uint8_t*)desc.specInfo.data + entry.offset);
        if (value < texturesPool_.objects_.size() && lvk::getNumImagePlanes(texturesPool_.objects_[value].vkImageFormat_) > 1) {
          rps.workaround_yuvTextureIndex_ = value;
          break;
        }
      }
    }
  }

  // Iterate and cache vertex input bindings and attributes
  const lvk::VertexInput& vstate = rps.desc_.vertexInput;

  bool bufferAlreadyBound[VertexInput::LVK_VERTEX_BUFFER_MAX] = {};

  rps.numAttributes_ = vstate.getNumAttributes();

  for (uint32_t i = 0; i != rps.numAttributes_; i++) {
    const VertexInput::VertexAttribute& attr = vstate.attributes[i];

    rps.vkAttributes_[i] = {
        .location = attr.location, .binding = attr.binding, .format = vertexFormatToVkFormat(attr.format), .offset = (uint32_t)attr.offset};

    if (!bufferAlreadyBound[attr.binding]) {
      bufferAlreadyBound[attr.binding] = true;
      rps.vkBindings_[rps.numBindings_++] = {
          .binding = attr.binding,
          .stride = vstate.inputBindings[attr.binding].stride,
          .inputRate = vertexInputRateToVkVertexInputRate(vstate.inputBindings[attr.binding].inputRate),
      };
    }
  }

  if (desc.specInfo.data && desc.specInfo.dataSize) {
    // copy into a local storage
    rps.specConstantDataStorage_ = malloc(desc.specInfo.dataSize);
    memcpy(rps.specConstantDataStorage_, desc.specInfo.data, desc.specInfo.dataSize);
    rps.desc_.specInfo.data = rps.specConstantDataStorage_;
  }

  return {this, renderPipelinesPool_.create(std::move(rps))};
}

void lvk::VulkanContext::destroy(lvk::RayTracingPipelineHandle handle) {
  lvk::RayTracingPipelineState* rtps = rayTracingPipelinesPool_.get(handle);

  if (!rtps) {
    return;
  }

  free(rtps->specConstantDataStorage_);

  deferredTask(
      std::packaged_task<void()>([device = getVkDevice(), pipeline = rtps->pipeline_]() { vkDestroyPipeline(device, pipeline, nullptr); }));
  deferredTask(std::packaged_task<void()>(
      [device = getVkDevice(), layout = rtps->pipelineLayout_]() { vkDestroyPipelineLayout(device, layout, nullptr); }));

  rayTracingPipelinesPool_.destroy(handle);
}

void lvk::VulkanContext::destroy(lvk::ComputePipelineHandle handle) {
  lvk::ComputePipelineState* cps = computePipelinesPool_.get(handle);

  if (!cps) {
    return;
  }

  free(cps->specConstantDataStorage_);

  deferredTask(
      std::packaged_task<void()>([device = getVkDevice(), pipeline = cps->pipeline_]() { vkDestroyPipeline(device, pipeline, nullptr); }));
  deferredTask(std::packaged_task<void()>(
      [device = getVkDevice(), layout = cps->pipelineLayout_]() { vkDestroyPipelineLayout(device, layout, nullptr); }));

  computePipelinesPool_.destroy(handle);
}

void lvk::VulkanContext::destroy(lvk::RenderPipelineHandle handle) {
  lvk::RenderPipelineState* rps = renderPipelinesPool_.get(handle);

  if (!rps) {
    return;
  }

  free(rps->specConstantDataStorage_);

  deferredTask(
      std::packaged_task<void()>([device = getVkDevice(), pipeline = rps->pipeline_]() { vkDestroyPipeline(device, pipeline, nullptr); }));
  deferredTask(std::packaged_task<void()>(
      [device = getVkDevice(), layout = rps->pipelineLayout_]() { vkDestroyPipelineLayout(device, layout, nullptr); }));

  renderPipelinesPool_.destroy(handle);
}

void lvk::VulkanContext::destroy(lvk::ShaderModuleHandle handle) {
  const lvk::ShaderModuleState* state = shaderModulesPool_.get(handle);

  if (!state) {
    return;
  }

  if (state->sm) {
    // a shader module can be destroyed while pipelines created using its shaders are still in use
    // https://registry.khronos.org/vulkan/specs/1.3/html/chap9.html#vkDestroyShaderModule
    vkDestroyShaderModule(vkDevice_, state->sm, nullptr);
  }
  free((void*)state->ci.pCode);

  shaderModulesPool_.destroy(handle);
}

void lvk::VulkanContext::destroy(SamplerHandle handle) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_DESTROY);

  VkSampler sampler = *samplersPool_.get(handle);

  if (!sampler) {
    // a null sampler means it has already been destroyed
    return;
  }

  *samplersPool_.get(handle) = VK_NULL_HANDLE; // a repeated destroy() is a no-op; the descriptor set falls back to the dummy sampler

  // return the slot to the free list only after the last submission using it has completed
  deferredTask(std::packaged_task<void()>([this, handle]() { samplersPool_.destroy(handle); }));
  deferredTask(std::packaged_task<void()>([device = vkDevice_, sampler = sampler]() { vkDestroySampler(device, sampler, nullptr); }));
}

void lvk::VulkanContext::destroy(BufferHandle handle) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_DESTROY);

  SCOPE_EXIT {
    buffersPool_.destroy(handle);
  };

  lvk::VulkanBuffer* buf = buffersPool_.get(handle);

  if (!buf) {
    return;
  }

  for (const lvk::VulkanTensor& tensor : tensorsPool_.objects_) {
    LVK_ASSERT_MSG(!tensor.vkTensor_ || tensor.aliasBuffer_ != handle,
                   "A tensor aliasing this buffer is bound to its memory and has to be destroyed first");
  }

  if (LVK_VULKAN_USE_VMA) {
    if (buf->mappedPtr_) {
      vmaUnmapMemory((VmaAllocator)getVmaAllocator(), buf->vmaAllocation_);
    }
    deferredTask(std::packaged_task<void()>([vma = getVmaAllocator(), buffer = buf->vkBuffer_, allocation = buf->vmaAllocation_]() {
      vmaDestroyBuffer((VmaAllocator)vma, buffer, allocation);
    }));
  } else {
    if (buf->mappedPtr_) {
      vkUnmapMemory(vkDevice_, buf->vkMemory_);
    }
    deferredTask(std::packaged_task<void()>([device = vkDevice_, buffer = buf->vkBuffer_, memory = buf->vkMemory_]() {
      vkDestroyBuffer(device, buffer, nullptr);
      vkFreeMemory(device, memory, nullptr);
    }));
  }
}

void lvk::VulkanContext::destroy(lvk::TextureHandle handle) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_DESTROY);

  lvk::VulkanImage* tex = texturesPool_.get(handle);

  if (!tex || !tex->vkImage_) {
    // a null `vkImage_` means the texture has already been destroyed
    return;
  }

  // the YUV binding is only refreshed by a full rebuild of the descriptor set
  const bool isYUV = lvk::getNumImagePlanes(tex->vkImageFormat_) > 1;

  SCOPE_EXIT {
    *tex = VulkanImage{}; // a repeated destroy() is a no-op
    if (isYUV) {
      awaitingCreation_ = true;
    }
    // once no in-flight submission can read the slot, point it at the dummy texture and return it to the free list
    // (a slot reused earlier could be patched into the descriptor set while an in-flight command buffer still reads it)
    deferredTask(std::packaged_task<void()>([this, handle]() {
      (void)writeTextureDescriptor(handle.index()); // false: a pending full rebuild covers the slot
      texturesPool_.destroy(handle);
    }));
  };

  deferredTask(std::packaged_task<void()>(
      [device = getVkDevice(), imageView = tex->imageView_]() { vkDestroyImageView(device, imageView, nullptr); }));
  if (tex->imageViewStorage_) {
    deferredTask(std::packaged_task<void()>(
        [device = getVkDevice(), imageView = tex->imageViewStorage_]() { vkDestroyImageView(device, imageView, nullptr); }));
  }

  for (size_t i = 0; i != LVK_MAX_MIP_LEVELS; i++) {
    for (size_t j = 0; j != LVK_ARRAY_NUM_ELEMENTS(tex->imageViewForFramebuffer_[0]); j++) {
      VkImageView v = tex->imageViewForFramebuffer_[i][j];
      if (v != VK_NULL_HANDLE) {
        deferredTask(
            std::packaged_task<void()>([device = getVkDevice(), imageView = v]() { vkDestroyImageView(device, imageView, nullptr); }));
      }
    }
    VkImageView v = tex->imageViewForFramebufferMultiview_[i];
    if (v != VK_NULL_HANDLE) {
      deferredTask(
          std::packaged_task<void()>([device = getVkDevice(), imageView = v]() { vkDestroyImageView(device, imageView, nullptr); }));
    }
  }

  for (const lvk::VulkanTensor& tensor : tensorsPool_.objects_) {
    LVK_ASSERT_MSG(!tensor.vkTensor_ || tensor.aliasTexture_ != handle,
                   "A tensor aliasing this texture is bound to its memory and has to be destroyed first");
  }

  if (!tex->isOwningVkImage_) {
    return;
  }

  if (tex->vmaAllocation_) {
    if (tex->mappedPtr_) {
      vmaUnmapMemory((VmaAllocator)getVmaAllocator(), tex->vmaAllocation_);
    }
    deferredTask(std::packaged_task<void()>([vma = getVmaAllocator(), image = tex->vkImage_, allocation = tex->vmaAllocation_]() {
      vmaDestroyImage((VmaAllocator)vma, image, allocation);
    }));
  } else {
    if (tex->mappedPtr_) {
      vkUnmapMemory(vkDevice_, tex->vkMemory_[0]);
    }
    deferredTask(std::packaged_task<void()>([device = vkDevice_,
                                             image = tex->vkImage_,
                                             memory0 = tex->vkMemory_[0],
                                             memory1 = tex->vkMemory_[1],
                                             memory2 = tex->vkMemory_[2]]() {
      vkDestroyImage(device, image, nullptr);
      if (memory0 != VK_NULL_HANDLE) {
        vkFreeMemory(device, memory0, nullptr);
      }
      if (memory1 != VK_NULL_HANDLE) {
        vkFreeMemory(device, memory1, nullptr);
      }
      if (memory2 != VK_NULL_HANDLE) {
        vkFreeMemory(device, memory2, nullptr);
      }
    }));
  }
}

void lvk::VulkanContext::destroy(lvk::QueryPoolHandle handle) {
  VkQueryPool pool = *queriesPool_.get(handle);

  queriesPool_.destroy(handle);

  deferredTask(std::packaged_task<void()>([device = vkDevice_, pool = pool]() { vkDestroyQueryPool(device, pool, nullptr); }));
}

void lvk::VulkanContext::destroy(lvk::AccelStructHandle handle) {
  AccelerationStructure* accelStruct = accelStructuresPool_.get(handle);

  if (!accelStruct->vkHandle) {
    // a null `vkHandle` means the acceleration structure has already been destroyed
    return;
  }

  SCOPE_EXIT {
    // a repeated destroy() is a no-op; this also releases the backing buffers
    *accelStruct = AccelerationStructure{};
    // return the slot to the free list only after the last submission using it has completed
    // (a slot reused earlier could be patched into the descriptor set while an in-flight command buffer still reads it)
    deferredTask(std::packaged_task<void()>([this, handle]() { accelStructuresPool_.destroy(handle); }));
  };

  deferredTask(std::packaged_task<void()>(
      [device = vkDevice_, as = accelStruct->vkHandle]() { vkDestroyAccelerationStructureKHR(device, as, nullptr); }));
}

void lvk::VulkanContext::destroy(Framebuffer& fb) {
  auto destroyFbTexture = [this](TextureHandle& handle) {
    {
      if (handle.empty())
        return;
      lvk::VulkanImage* tex = texturesPool_.get(handle);
      if (!tex || !tex->isOwningVkImage_)
        return;
      destroy(handle);
      handle = {};
    }
  };

  for (Framebuffer::AttachmentDesc& a : fb.color) {
    destroyFbTexture(a.texture);
    destroyFbTexture(a.resolveTexture);
  }
  destroyFbTexture(fb.depthStencil.texture);
  destroyFbTexture(fb.depthStencil.resolveTexture);
  destroyFbTexture(fb.fragmentDensityMap);
  destroyFbTexture(fb.shadingRateAttachment);
}

uint64_t lvk::VulkanContext::gpuAddress(AccelStructHandle handle) const {
  const lvk::AccelerationStructure* as = accelStructuresPool_.get(handle);

  LVK_ASSERT(as && as->deviceAddress);

  return as ? (uint64_t)as->deviceAddress : 0u;
}

lvk::Result lvk::VulkanContext::upload(lvk::BufferHandle handle, const void* data, size_t size, size_t offset) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(data)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  LVK_ASSERT_MSG(size, "Data size should be non-zero");

  lvk::VulkanBuffer* buf = buffersPool_.get(handle);

  if (!LVK_VERIFY(buf)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  if (!LVK_VERIFY(offset + size <= buf->bufferSize_)) {
    return Result(Result::Code::ArgumentOutOfRange, "Out of range");
  }

  stagingDevice_->bufferSubData(*buf, offset, size, data);

  return Result();
}

lvk::Result lvk::VulkanContext::download(lvk::BufferHandle handle, void* data, size_t size, size_t offset) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(data)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  LVK_ASSERT_MSG(size, "Data size should be non-zero");

  lvk::VulkanBuffer* buf = buffersPool_.get(handle);

  if (!LVK_VERIFY(buf)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  if (!LVK_VERIFY(offset + size <= buf->bufferSize_)) {
    return Result(Result::Code::ArgumentOutOfRange, "Out of range");
  }

  buf->getBufferSubData(*this, offset, size, data);

  return Result();
}

uint8_t* lvk::VulkanContext::getMappedPtr(BufferHandle handle) const {
  const lvk::VulkanBuffer* buf = buffersPool_.get(handle);

  LVK_ASSERT(buf);

  return buf->isMapped() ? buf->getMappedPtr() : nullptr;
}

uint64_t lvk::VulkanContext::gpuAddress(BufferHandle handle, size_t offset) const {
  LVK_ASSERT_MSG((offset & 7) == 0, "Buffer offset must be 8 bytes aligned as per GLSL_EXT_buffer_reference spec.");

  const lvk::VulkanBuffer* buf = buffersPool_.get(handle);

  LVK_ASSERT(buf && buf->vkDeviceAddress_);

  return buf ? (uint64_t)buf->vkDeviceAddress_ + offset : 0u;
}

void lvk::VulkanContext::flushMappedMemory(BufferHandle handle, size_t offset, size_t size) const {
  const lvk::VulkanBuffer* buf = buffersPool_.get(handle);

  LVK_ASSERT(buf);

  buf->flushMappedMemory(*this, offset, size);
}

void lvk::VulkanContext::invalidateMappedMemory(BufferHandle handle, size_t offset, size_t size) const {
  const lvk::VulkanBuffer* buf = buffersPool_.get(handle);

  LVK_ASSERT(buf);

  buf->invalidateMappedMemory(*this, offset, size);
}

lvk::Result lvk::VulkanContext::download(lvk::TextureHandle handle, const TextureRangeDesc& range, void* outData) {
  if (!outData) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  lvk::VulkanImage* texture = texturesPool_.get(handle);

  LVK_ASSERT(texture);

  if (!texture) {
    return Result(Result::Code::RuntimeError);
  }

  // VUID-VkBufferImageCopy2-aspectMask-09103: a buffer-image copy region can reference only one image aspect, so combined
  // depth/stencil textures would need one copy region per aspect
  if (texture->isDepthFormat_ && texture->isStencilFormat_) {
    LVK_ASSERT_MSG(false, "Cannot download combined depth/stencil textures");
    return Result(Result::Code::ArgumentOutOfRange, "Cannot download combined depth/stencil textures");
  }

  const Result result = validateRange(texture->vkExtent_, texture->numLevels_, range);

  if (!LVK_VERIFY(result.isOk())) {
    return result;
  }

  stagingDevice_->getImageData(*texture,
                               VkOffset3D{range.offset.x, range.offset.y, range.offset.z},
                               VkExtent3D{range.dimensions.width, range.dimensions.height, range.dimensions.depth},
                               VkImageSubresourceRange{
                                   .aspectMask = texture->getImageAspectFlags(),
                                   .baseMipLevel = range.mipLevel,
                                   .levelCount = range.numMipLevels,
                                   .baseArrayLayer = range.layer,
                                   .layerCount = range.numLayers,
                               },
                               texture->vkImageFormat_,
                               outData);

  return Result();
}

lvk::Result lvk::VulkanContext::upload(lvk::TextureHandle handle,
                                       const TextureRangeDesc& range,
                                       const void* data,
                                       uint32_t bufferRowLength) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(data)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  lvk::VulkanImage* texture = texturesPool_.get(handle);

  if (!LVK_VERIFY(texture)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  const Result result = validateRange(texture->vkExtent_, texture->numLevels_, range);

  if (!LVK_VERIFY(result.isOk())) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  VkFormat vkFormat = texture->vkImageFormat_;

  if (texture->vkType_ == VK_IMAGE_TYPE_3D) {
    LVK_ASSERT_MSG(!bufferRowLength, "`bufferRowLength` is not supported for 3D textures");
    stagingDevice_->imageData3D(*texture,
                                VkOffset3D{range.offset.x, range.offset.y, range.offset.z},
                                VkExtent3D{range.dimensions.width, range.dimensions.height, range.dimensions.depth},
                                range.mipLevel,
                                range.numMipLevels,
                                vkFormat,
                                data);
  } else {
    const VkRect2D imageRegion = {
        .offset = {.x = range.offset.x, .y = range.offset.y},
        .extent = {.width = range.dimensions.width, .height = range.dimensions.height},
    };
    stagingDevice_->imageData2D(
        *texture, imageRegion, range.mipLevel, range.numMipLevels, range.layer, range.numLayers, vkFormat, data, bufferRowLength);
  }

  return Result();
}

lvk::Dimensions lvk::VulkanContext::getDimensions(TextureHandle handle) const {
  if (!handle) {
    return {};
  }

  const lvk::VulkanImage* tex = texturesPool_.get(handle);

  LVK_ASSERT(tex);

  if (!tex) {
    return {};
  }

  return {
      .width = tex->vkExtent_.width,
      .height = tex->vkExtent_.height,
      .depth = tex->vkExtent_.depth,
  };
}

float lvk::VulkanContext::getAspectRatio(TextureHandle handle) const {
  if (!handle) {
    return 1.0f;
  }

  const lvk::VulkanImage* tex = texturesPool_.get(handle);

  LVK_ASSERT(tex);

  if (!tex) {
    return 1.0f;
  }

  return static_cast<float>(tex->vkExtent_.width) / static_cast<float>(tex->vkExtent_.height);
}

void lvk::VulkanContext::generateMipmap(TextureHandle handle) const {
  if (handle.empty()) {
    return;
  }

  const lvk::VulkanImage* tex = texturesPool_.get(handle);

  if (tex->numLevels_ <= 1) {
    return;
  }

  LVK_ASSERT(tex->vkImageLayout_ != VK_IMAGE_LAYOUT_UNDEFINED);
  const lvk::VulkanImmediateCommands::CommandBufferWrapper& wrapper = immediate_->acquire();
  tex->generateMipmap(wrapper.cmdBuf_);
  immediate_->submit(wrapper);
}

lvk::Format lvk::VulkanContext::getFormat(TextureHandle handle) const {
  if (handle.empty()) {
    return Format_Invalid;
  }

  return vkFormatToFormat(texturesPool_.get(handle)->vkImageFormat_);
}

lvk::Holder<lvk::ShaderModuleHandle> lvk::VulkanContext::createShaderModule(const ShaderModuleDesc& desc, Result* outResult) {
  Result result;
  auto isSlang = [](const char* code) {
    if (!code)
      return false;
    return strstr(code, "[shader(\"") != nullptr;
  };
  ShaderModuleState sm =
      desc.dataSize ? createShaderModuleFromSPIRV(desc.data, desc.dataSize, desc.debugName, &result) // binary
      : isSlang(desc.data) // text
          ? createShaderModuleFromSlang(desc.stage, desc.data, desc.entryPointName, desc.optimizeSPIRV, desc.debugName, &result)
          : createShaderModuleFromGLSL(desc.stage, desc.data, desc.optimizeSPIRV, desc.debugName, &result);

  if (!result.isOk()) {
    Result::setResult(outResult, result);
    return {};
  }
  Result::setResult(outResult, result);

  return {this, shaderModulesPool_.create(std::move(sm))};
}

lvk::ShaderModuleState lvk::VulkanContext::createShaderModuleFromSPIRV(const void* spirv,
                                                                       size_t numBytes,
                                                                       const char* debugName,
                                                                       Result* outResult) const {
  (void)debugName;

  if (!spirv || !numBytes) {
    Result::setResult(outResult, Result(Result::Code::ArgumentOutOfRange, "Expecting non-empty SPIR-V code"));
    return {};
  }

  SpvReflectShaderModule mdl;
  const SpvReflectResult result = spvReflectCreateShaderModule(numBytes, spirv, &mdl);
  (void)LVK_VERIFY(result == SPV_REFLECT_RESULT_SUCCESS);
  SCOPE_EXIT {
    spvReflectDestroyShaderModule(&mdl);
  };

  uint32_t pushConstantsSize = 0;

  for (uint32_t i = 0; i < mdl.push_constant_block_count; ++i) {
    const SpvReflectBlockVariable& block = mdl.push_constant_blocks[i];
    pushConstantsSize = std::max(pushConstantsSize, block.offset + block.size);
  }

  const VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = numBytes,
      .pCode = (const uint32_t*)malloc(numBytes),
  };

  memcpy((void*)ci.pCode, spirv, numBytes);

  VkShaderModule sm = VK_NULL_HANDLE;
  if (workaround_noMaintenance5_) {
    VK_ASSERT(vkCreateShaderModule(vkDevice_, &ci, nullptr, &sm));
    VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_SHADER_MODULE, (uint64_t)sm, debugName));
  }

  return {
      .ci = ci,
      .sm = sm,
      .pushConstantsSize = pushConstantsSize,
  };
}

lvk::ShaderModuleState lvk::VulkanContext::createShaderModuleFromGLSL(ShaderStage stage,
                                                                      const char* source,
                                                                      bool optimizeSPIRV,
                                                                      const char* debugName,
                                                                      Result* outResult) const {
  const VkShaderStageFlagBits vkStage = shaderStageToVkShaderStage(stage);
  LVK_ASSERT(vkStage != VK_SHADER_STAGE_FLAG_BITS_MAX_ENUM);
  LVK_ASSERT(source);

  std::string sourcePatched;

  if (!source || !*source) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Shader source is empty");
    return {};
  }

  auto addCode = [source, &sourcePatched](const char* substr, const char* code) -> void {
    if (strstr(source, substr)) {
      sourcePatched.append(code);
    }
  };

  if (strstr(source, "#version ") == nullptr) {
    if (vkStage == VK_SHADER_STAGE_TASK_BIT_EXT || vkStage == VK_SHADER_STAGE_MESH_BIT_EXT) {
      sourcePatched +=
          "#version 460\n"
          "#extension GL_EXT_buffer_reference : require\n"
          "#extension GL_EXT_buffer_reference_uvec2 : require\n"
          "#extension GL_EXT_debug_printf : enable\n"
          "#extension GL_EXT_nonuniform_qualifier : require\n"
          "#extension GL_EXT_samplerless_texture_functions : require\n"
          "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n"
          "#extension GL_EXT_mesh_shader : require\n";
      addCode("gl_PrimitiveShadingRateEXT", "#extension GL_EXT_fragment_shading_rate : require\n");
    }
    if (vkStage == VK_SHADER_STAGE_VERTEX_BIT || vkStage == VK_SHADER_STAGE_COMPUTE_BIT ||
        vkStage == VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT || vkStage == VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) {
      sourcePatched +=
          "#version 460\n"
          "#extension GL_EXT_buffer_reference : require\n"
          "#extension GL_EXT_buffer_reference_uvec2 : require\n"
          "#extension GL_EXT_debug_printf : enable\n"
          "#extension GL_EXT_nonuniform_qualifier : require\n"
          "#extension GL_EXT_samplerless_texture_functions : require\n"
          "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n";
      addCode("gl_PrimitiveShadingRateEXT", "#extension GL_EXT_fragment_shading_rate : require\n");
    }
    if (vkStage == VK_SHADER_STAGE_FRAGMENT_BIT) {
      // Note how nonuniformEXT() should be used:
      // https://github.com/KhronosGroup/Vulkan-Samples/blob/main/shaders/descriptor_indexing/glsl/nonuniform-quads.frag#L38
      sourcePatched +=
          "#version 460\n"
          "#extension GL_EXT_buffer_reference_uvec2 : require\n"
          "#extension GL_EXT_debug_printf : enable\n"
          "#extension GL_EXT_nonuniform_qualifier : require\n"
          "#extension GL_EXT_samplerless_texture_functions : require\n"
          "#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n"
          "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable\n"
          "#extension GL_EXT_shader_atomic_int64 : enable\n";
      addCode("gl_ShadingRateEXT", "#extension GL_EXT_fragment_shading_rate : require\n");
      addCode("kTLAS[",
              "#extension GL_EXT_buffer_reference : require\n"
              "#extension GL_EXT_ray_query : require\n"
              "layout(set = 0, binding = 4) uniform accelerationStructureEXT kTLAS[];\n");
      sourcePatched +=
          "layout (set = 0, binding = 0) uniform texture2D   kTextures2D[];\n"
          "layout (set = 0, binding = 0) uniform texture3D   kTextures3D[];\n"
          "layout (set = 0, binding = 0) uniform textureCube kTexturesCube[];\n"
          "layout (set = 0, binding = 0) uniform texture2D   kTextures2DShadow[];\n"
          "layout (set = 0, binding = 0) uniform utexture2D  kTextures2DUint[];\n" // integer format cannot be filtered
          "layout (set = 0, binding = 0) uniform itexture2D  kTextures2DInt[];\n" // integer format cannot be filtered
          "layout (set = 0, binding = 1) uniform sampler       kSamplers[];\n"
          "layout (set = 0, binding = 1) uniform samplerShadow kSamplersShadow[];\n"
          "layout (set = 0, binding = 3) uniform sampler2D     kSamplersYUV[];\n";
      addCode("textureBindless2D(",
              "vec4 textureBindless2D(uint textureid, uint samplerid, vec2 uv) {\n"
              "  return texture(nonuniformEXT(sampler2D(kTextures2D[textureid], kSamplers[samplerid])), uv);\n"
              "}\n");
      addCode("textureBindless2DLod(",
              "vec4 textureBindless2DLod(uint textureid, uint samplerid, vec2 uv, float lod) {\n"
              "  return textureLod(nonuniformEXT(sampler2D(kTextures2D[textureid], kSamplers[samplerid])), uv, lod);\n"
              "}\n");
      addCode("textureBindless2DShadow(",
              "float textureBindless2DShadow(uint textureid, uint samplerid, vec3 uvw) {"
              "  return texture(nonuniformEXT(sampler2DShadow(kTextures2DShadow[textureid], kSamplersShadow[samplerid])), uvw);\n"
              "}\n");
      addCode("textureBindlessSize2D(",
              "ivec2 textureBindlessSize2D(uint textureid) {\n"
              "  return textureSize(nonuniformEXT(kTextures2D[textureid]), 0);\n"
              "}\n");
      addCode("texelFetchBindlessUint2D(",
              "uvec4 texelFetchBindlessUint2D(uint textureid, ivec2 coord, int lod) {\n"
              "  return texelFetch(nonuniformEXT(kTextures2DUint[textureid]), coord, lod);\n"
              "}\n");
      addCode("texelFetchBindlessInt2D(",
              "ivec4 texelFetchBindlessInt2D(uint textureid, ivec2 coord, int lod) {\n"
              "  return texelFetch(nonuniformEXT(kTextures2DInt[textureid]), coord, lod);\n"
              "}\n");
      addCode("textureBindlessCube(",
              "vec4 textureBindlessCube(uint textureid, uint samplerid, vec3 uvw) {\n"
              "  return texture(nonuniformEXT(samplerCube(kTexturesCube[textureid], kSamplers[samplerid])), uvw);\n"
              "}\n");
      addCode("textureBindlessCubeLod(",
              "vec4 textureBindlessCubeLod(uint textureid, uint samplerid, vec3 uvw, float lod) {\n"
              "  return textureLod(nonuniformEXT(samplerCube(kTexturesCube[textureid], kSamplers[samplerid])), uvw, lod);\n"
              "}\n");
      addCode("textureBindless3D(",
              "vec4 textureBindless3D(uint textureid, uint samplerid, vec3 uvw) {\n"
              "  return texture(nonuniformEXT(sampler3D(kTextures3D[textureid], kSamplers[samplerid])), uvw);\n"
              "}\n");
      addCode("textureBindless3DLod(",
              "vec4 textureBindless3DLod(uint textureid, uint samplerid, vec3 uvw, float lod) {\n"
              "  return textureLod(nonuniformEXT(sampler3D(kTextures3D[textureid], kSamplers[samplerid])), uvw, lod);\n"
              "}\n");
      addCode("textureBindlessQueryLevels2D(",
              "int textureBindlessQueryLevels2D(uint textureid) {\n"
              "  return textureQueryLevels(nonuniformEXT(kTextures2D[textureid]));\n"
              "}\n");
      addCode("textureBindlessQueryLevelsCube(",
              "int textureBindlessQueryLevelsCube(uint textureid) {\n"
              "  return textureQueryLevels(nonuniformEXT(kTexturesCube[textureid]));\n"
              "}\n");
    }
    sourcePatched += source;
    source = sourcePatched.c_str();
  }

  // Adreno GPUs: rewrite unbounded kTLAS[] to fixed-size kTLAS[128]
  if (workaround_fixedSizeAccelStructArray_ && strstr(source, "kTLAS[]")) {
    if (sourcePatched.empty()) {
      sourcePatched = source;
    }
    replaceAll(sourcePatched, "kTLAS[]", "kTLAS[128]");
    source = sourcePatched.c_str();
  }

  // Adreno 840: strip array indexing from kSamplersYUV (YCbCr combined image samplers cannot be arrays)
  if (workaround_noYcbcrSamplerArray_ && strstr(source, "kSamplersYUV[")) {
    if (sourcePatched.empty()) {
      sourcePatched = source;
    }
    replaceAll(sourcePatched, "kSamplersYUV[]", "kSamplersYUV");
    stripArrayIndex(sourcePatched, "kSamplersYUV");
    source = sourcePatched.c_str();
  }

  const glslang_resource_t glslangResource =
      lvk::getGlslangResource(getVkPhysicalDeviceProperties().limits, has_EXT_mesh_shader_ ? &vkMeshShaderProperties_ : nullptr);

  std::vector<uint8_t> spirv;
  lvk::Result::setResult(outResult,
                         lvk::compileShaderGlslang(stage, source, &spirv, config_.generateSPIRVDebugInfo, &glslangResource, optimizeSPIRV));
  if (optimizeSPIRV) {
    lvk::optimizeSPIRV(spirv);
  }

  return createShaderModuleFromSPIRV(spirv.data(), spirv.size(), debugName, outResult);
}

lvk::ShaderModuleState lvk::VulkanContext::createShaderModuleFromSlang(ShaderStage stage,
                                                                       const char* source,
                                                                       const char* entryPointName,
                                                                       bool optimizeSPIRV,
                                                                       const char* debugName,
                                                                       Result* outResult) const {
  std::string sourcePatched;

  if (!source || !*source) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Shader source is empty");
    return {};
  }

  auto addCode = [source, &sourcePatched](const char* substr, const char* code) -> void {
    if (strstr(source, substr)) {
      sourcePatched.append(code);
    }
  };

  // Slang `v2026.11+` hard-codes a fast path for builtin matrix operators which skips `operator*` overload resolution
  // (https://github.com/shader-slang/slang/pull/11493 and https://github.com/shader-slang/slang/issues/11877).
  // Importing `glsl` puts the module into "GLSL operator scope", so the overloads below are used again.
  sourcePatched += "import glsl;\n";
  // overloaded operators to mimic GLSL matrix operations
  sourcePatched +=
      "float2x2 operator*(float2x2 a, float2x2 b) { return mul(b, a); }\n"
      "float2   operator*(float2x2 a, float2   b) { return mul(b, a); }\n"
      "float3x3 operator*(float3x3 a, float3x3 b) { return mul(b, a); }\n"
      "float3   operator*(float3x3 a, float3   b) { return mul(b, a); }\n"
      "float4x4 operator*(float4x4 a, float4x4 b) { return mul(b, a); }\n"
      "float4   operator*(float4x4 a, float4   b) { return mul(b, a); }\n";
  // bindless texture and sampler arrays
  sourcePatched +=
      "[[vk::binding(0, 0)]] Texture2D    kTextures2D[];\n"
      "[[vk::binding(0, 0)]] Texture3D    kTextures3D[];\n"
      "[[vk::binding(0, 0)]] TextureCube  kTexturesCube[];\n"
      "[[vk::binding(0, 0)]] Texture2D    kTextures2DShadow[];\n"
      "[[vk::binding(0, 0)]] Texture2D<uint4> kTextures2DUint[];\n"
      "[[vk::binding(0, 0)]] Texture2D<int4>  kTextures2DInt[];\n"
      "[[vk::binding(1, 0)]] SamplerState kSamplers[];\n"
      "[[vk::binding(1, 0)]] SamplerComparisonState kSamplersShadow[];\n"
      "[[vk::binding(3, 0)]] Sampler2D    kSamplersYUV[];\n";
  addCode("kTLAS[", "[[vk::binding(4, 0)]] RaytracingAccelerationStructure kTLAS[];\n");
  addCode("textureBindless2D(",
          "float4 textureBindless2D(uint textureid, uint samplerid, float2 uv) {\n"
          "  return kTextures2D[NonUniformResourceIndex(textureid)].Sample(\n"
          "    kSamplers[NonUniformResourceIndex(samplerid)], uv);\n"
          "}\n");
  addCode("textureBindless2DLod(",
          "float4 textureBindless2DLod(uint textureid, uint samplerid, float2 uv, float lod) {\n"
          "  return kTextures2D[NonUniformResourceIndex(textureid)].SampleLevel(\n"
          "    kSamplers[NonUniformResourceIndex(samplerid)], uv, lod);\n"
          "}\n");
  addCode("texelFetchBindlessUint2D(",
          "uint4 texelFetchBindlessUint2D(uint textureid, int2 coord, int lod) {\n"
          "  return kTextures2DUint[NonUniformResourceIndex(textureid)].Load(int3(coord, lod));\n"
          "}\n");
  addCode("texelFetchBindlessInt2D(",
          "int4 texelFetchBindlessInt2D(uint textureid, int2 coord, int lod) {\n"
          "  return kTextures2DInt[NonUniformResourceIndex(textureid)].Load(int3(coord, lod));\n"
          "}\n");
  addCode("textureBindlessCube(",
          "float4 textureBindlessCube(uint textureid, uint samplerid, float3 dir) {\n"
          "  return kTexturesCube[NonUniformResourceIndex(textureid)].Sample(\n"
          "    kSamplers[NonUniformResourceIndex(samplerid)], dir);\n"
          "}\n");
  addCode("textureBindlessSize2D(",
          "int2 textureBindlessSize2D(uint textureid) {\n"
          "  uint width, height;\n"
          "  kTextures2D[NonUniformResourceIndex(textureid)].GetDimensions(width, height);\n"
          "  return int2(width, height);\n"
          "}\n");
  addCode("textureBindless2DShadow(",
          "float textureBindless2DShadow(uint textureid, uint samplerid, float3 uvw) {\n"
          "  return kTextures2DShadow[NonUniformResourceIndex(textureid)].SampleCmpLevelZero(\n"
          "    kSamplersShadow[NonUniformResourceIndex(samplerid)], uvw.xy, uvw.z);\n"
          "}\n");
  addCode("textureBindless3D(",
          "float4 textureBindless3D(uint textureid, uint samplerid, float3 uvw) {\n"
          "  return kTextures3D[NonUniformResourceIndex(textureid)].Sample(\n"
          "    kSamplers[NonUniformResourceIndex(samplerid)], uvw);\n"
          "}\n");
  addCode("textureBindless3DLod(",
          "float4 textureBindless3DLod(uint textureid, uint samplerid, float3 uvw, float lod) {\n"
          "  return kTextures3D[NonUniformResourceIndex(textureid)].SampleLevel(\n"
          "    kSamplers[NonUniformResourceIndex(samplerid)], uvw, lod);\n"
          "}\n");

  sourcePatched += source;
  source = sourcePatched.c_str();

  // Adreno GPUs: rewrite unbounded kTLAS[] to fixed-size kTLAS[128]
  if (workaround_fixedSizeAccelStructArray_ && strstr(source, "kTLAS[]")) {
    replaceAll(sourcePatched, "kTLAS[]", "kTLAS[128]");
    source = sourcePatched.c_str();
  }

  // Adreno 840: strip array indexing from kSamplersYUV
  if (workaround_noYcbcrSamplerArray_ && strstr(source, "kSamplersYUV[")) {
    replaceAll(sourcePatched, "kSamplersYUV[]", "kSamplersYUV");
    stripArrayIndex(sourcePatched, "kSamplersYUV");
    source = sourcePatched.c_str();
  }

  std::vector<uint8_t> spirv;
  lvk::Result::setResult(outResult, lvk::compileShaderSlang(pimpl_->slangGlobalSession_, stage, source, entryPointName, &spirv));
  if (optimizeSPIRV) {
    lvk::optimizeSPIRV(spirv);
  }

  return createShaderModuleFromSPIRV(spirv.data(), spirv.size(), debugName, outResult);
}

lvk::Format lvk::VulkanContext::getSwapchainFormat() const {
  if (!hasSwapchain()) {
    return Format_Invalid;
  }

  return vkFormatToFormat(swapchain_->getSurfaceFormat().format);
}

lvk::ColorSpace lvk::VulkanContext::getSwapchainColorSpace() const {
  if (!hasSwapchain()) {
    return ColorSpace_SRGB_NONLINEAR;
  }

  return vkColorSpaceToColorSpace(swapchain_->getSurfaceFormat().colorSpace);
}

uint32_t lvk::VulkanContext::getNumSwapchainImages() const {
  return hasSwapchain() ? swapchain_->getNumSwapchainImages() : 0;
}

lvk::TextureHandle lvk::VulkanContext::getCurrentSwapchainTexture() {
  LVK_PROFILER_FUNCTION();

  if (!hasSwapchain()) {
    return {};
  }

  TextureHandle tex = swapchain_->getCurrentTexture();

  if (!LVK_VERIFY(tex.valid())) {
    LVK_ASSERT_MSG(false, "Swapchain has no valid texture");
    return {};
  }

  LVK_ASSERT_MSG(texturesPool_.get(tex)->vkImageFormat_ != VK_FORMAT_UNDEFINED, "Invalid image format");

  return tex;
}

lvk::SurfaceTransform lvk::VulkanContext::getSwapchainSurfaceTransform() const {
  return hasSwapchain() ? swapchain_->getSurfaceTransform() : SurfaceTransform_Identity;
}

uint32_t lvk::VulkanContext::getSwapchainCurrentImageIndex() const {
  if (hasSwapchain()) {
    // make sure we do not use a stale image
    (void)swapchain_->getCurrentTexture();
  }

  return hasSwapchain() ? swapchain_->getSwapchainCurrentImageIndex() : 0;
}

bool lvk::VulkanContext::setCurrentPresentMode(PresentMode mode) {
  if (!hasSwapchain() || !has_KHR_swapchain_maintenance1_) {
    return false;
  }

  return swapchain_->setCurrentPresentMode(presentModeToVkPresentMode(mode));
}

[[nodiscard]] lvk::PresentMode lvk::VulkanContext::getCurrentPresentMode() const {
  return swapchain_ ? vkPresentModeToPresentMode(swapchain_->currentPresentMode_) : PresentMode_FIFO;
}

uint32_t lvk::VulkanContext::getFramebufferMSAABitMask() const {
  const VkPhysicalDeviceLimits& limits = getVkPhysicalDeviceProperties().limits;
  return limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts;
}

lvk::Dimensions lvk::VulkanContext::getShadingRateAttachmentMinTexelSize() const {
  LVK_ASSERT_MSG(has_KHR_fragment_shading_rate_,
                 "VK_KHR_fragment_shading_rate is not enabled (see `ContextConfig::enableFragmentShadingRate`)");
  const VkExtent2D& size = vkFragmentShadingRateProperties_.minFragmentShadingRateAttachmentTexelSize;
  return {.width = size.width, .height = size.height};
}

lvk::Dimensions lvk::VulkanContext::getShadingRateAttachmentMaxTexelSize() const {
  LVK_ASSERT_MSG(has_KHR_fragment_shading_rate_,
                 "VK_KHR_fragment_shading_rate is not enabled (see `ContextConfig::enableFragmentShadingRate`)");
  const VkExtent2D& size = vkFragmentShadingRateProperties_.maxFragmentShadingRateAttachmentTexelSize;
  return {.width = size.width, .height = size.height};
}

ldr::Span<const lvk::Dimensions> lvk::VulkanContext::getSupportedFragmentShadingRates() const {
  // no assert: an empty span is how applications detect the lack of support
  return ldr::Span<const Dimensions>(fragmentShadingRates_.data(), fragmentShadingRates_.size());
}

lvk::Dimensions lvk::VulkanContext::getFragmentDensityMapMinTexelSize() const {
  LVK_ASSERT_MSG(has_EXT_fragment_density_map_, "VK_EXT_fragment_density_map is not enabled");
  const VkExtent2D& size = vkFragmentDensityMapProperties_.minFragmentDensityTexelSize;
  return {.width = size.width, .height = size.height};
}

double lvk::VulkanContext::getTimestampPeriodToMs() const {
  return double(getVkPhysicalDeviceProperties().limits.timestampPeriod) * 1e-6;
}

bool lvk::VulkanContext::getQueryPoolResults(QueryPoolHandle pool,
                                             uint32_t firstQuery,
                                             uint32_t queryCount,
                                             size_t dataSize,
                                             void* outData,
                                             size_t stride) const {
  VkQueryPool vkPool = *queriesPool_.get(pool);

  VK_ASSERT(vkGetQueryPoolResults(
      vkDevice_, vkPool, firstQuery, queryCount, dataSize, outData, stride, VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_64_BIT));

  return true;
}

lvk::AccelStructSizes lvk::VulkanContext::getAccelStructSizes(const AccelStructDesc& desc, Result* outResult) const {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(has_KHR_acceleration_structure_)) {
    Result::setResult(outResult, Result(Result::Code::RuntimeError, "VK_KHR_acceleration_structure is not enabled"));
    return {};
  }

  VkAccelerationStructureGeometryKHR accelerationStructureGeometry{};
  VkAccelerationStructureTrianglesOpacityMicromapKHR opacityMicromap{};
  VkAccelerationStructureGeometryMicromapDataKHR micromapData{};
  std::vector<VkMicromapUsageKHR> usageCounts;
  VkAccelerationStructureBuildSizesInfoKHR accelerationStructureBuildSizesInfo{};
  switch (desc.type) {
  case AccelStructType_BLAS:
    getBuildInfoBLAS(desc, accelerationStructureGeometry, opacityMicromap, accelerationStructureBuildSizesInfo);
    break;
  case AccelStructType_TLAS:
    getBuildInfoTLAS(desc, accelerationStructureGeometry, accelerationStructureBuildSizesInfo);
    break;
  case AccelStructType_OpacityMicromap:
    if (!LVK_VERIFY(has_KHR_opacity_micromap_)) {
      Result::setResult(outResult, Result(Result::Code::RuntimeError, "VK_KHR_opacity_micromap is not enabled"));
      return {};
    }
    getBuildInfoOpacityMicromap(desc, accelerationStructureGeometry, micromapData, usageCounts, accelerationStructureBuildSizesInfo);
    break;
  default:
    LVK_ASSERT_MSG(false, "Invalid acceleration structure type");
    Result::setResult(outResult, Result(Result::Code::ArgumentOutOfRange, "Invalid acceleration structure type"));
    return {};
  }

  Result::setResult(outResult, Result::Code::Ok);

  return lvk::AccelStructSizes{
      .accelerationStructureSize = accelerationStructureBuildSizesInfo.accelerationStructureSize,
      .updateScratchSize = accelerationStructureBuildSizesInfo.updateScratchSize,
      .buildScratchSize = accelerationStructureBuildSizesInfo.buildScratchSize,
  };
}

lvk::Result lvk::VulkanContext::createInstance() {
  vkInstance_ = VK_NULL_HANDLE;

  // check if we have validation layers and the requested custom layers in the system
  {
    uint32_t numLayerProperties = 0;
    vkEnumerateInstanceLayerProperties(&numLayerProperties, nullptr);
    std::vector<VkLayerProperties> layerProperties(numLayerProperties);
    vkEnumerateInstanceLayerProperties(&numLayerProperties, layerProperties.data());

    for (const char*& layer : config_.layers) {
      if (!layer) {
        continue;
      }
      bool isAvailable = false;
      for (const VkLayerProperties& props : layerProperties) {
        isAvailable = isAvailable || !strcmp(props.layerName, layer);
      }
      if (!isAvailable) {
        LLOGW("Layer `%s` is not available\n", layer);
        layer = nullptr;
      }
    }

    [this, &layerProperties]() -> void {
      for (const VkLayerProperties& props : layerProperties) {
        for (const char* layer : kDefaultValidationLayers) {
          if (!strcmp(props.layerName, layer)) {
            khronosValidationVersion_ = props.specVersion;
            return;
          }
        }
      }
      config_.enableValidation = false; // no validation layers available
    }();
  }

  // custom layers go first (closest to the application), so the validation layer checks the calls they emit
  std::vector<const char*> enabledLayers;
  for (const char* layer : config_.layers) {
    if (layer) {
      enabledLayers.push_back(layer);
      hasMLEmulationLayer_ = hasMLEmulationLayer_ || !strncmp(layer, "VK_LAYER_ML_", 12);
    }
  }
  if (config_.enableValidation) {
    enabledLayers.insert(enabledLayers.end(), std::begin(kDefaultValidationLayers), std::end(kDefaultValidationLayers));
  }

  std::vector<VkExtensionProperties> allInstanceExtensions;
  {
    uint32_t count = 0;
    VK_ASSERT(vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr));
    allInstanceExtensions.resize(count);
    VK_ASSERT(vkEnumerateInstanceExtensionProperties(nullptr, &count, allInstanceExtensions.data()));
  }
  // collect instance extensions from all enabled layers
  for (const char* layer : enabledLayers) {
    uint32_t count = 0;
    if (const VkResult result = vkEnumerateInstanceExtensionProperties(layer, &count, nullptr); result != VK_SUCCESS) {
      LLOGW("Vulkan layer `%s` is not available (%s)\n", layer, lvk::getVulkanResultString(result));
      continue; // vkCreateInstance() will fail
    }
    if (count > 0) {
      const size_t sz = allInstanceExtensions.size();
      allInstanceExtensions.resize(sz + count);
      VK_ASSERT(vkEnumerateInstanceExtensionProperties(layer, &count, allInstanceExtensions.data() + sz));
    }
  }

  enabledInstanceExtensionNames_ = {
      VK_KHR_SURFACE_EXTENSION_NAME,
#if defined(_WIN32)
      VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
#elif defined(VK_USE_PLATFORM_ANDROID_KHR)
      VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
#elif defined(__linux__)
#if defined(VK_USE_PLATFORM_WAYLAND_KHR)
      VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME,
#elif defined(VK_USE_PLATFORM_XLIB_KHR)
      VK_KHR_XLIB_SURFACE_EXTENSION_NAME,
#endif // VK_USE_PLATFORM_WAYLAND_KHR || VK_USE_PLATFORM_XLIB_KHR
#endif
  };

  const bool hasPortabilityEnumeration = hasExtension(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME, allInstanceExtensions);

#if defined(__APPLE__)
  if (hasExtension(VK_MVK_MACOS_SURFACE_EXTENSION_NAME, allInstanceExtensions)) {
    has_MVK_macos_surface_ = true;
    enabledInstanceExtensionNames_.push_back(VK_MVK_MACOS_SURFACE_EXTENSION_NAME);
  }
  if (hasExtension(VK_EXT_METAL_SURFACE_EXTENSION_NAME, allInstanceExtensions)) {
    enabledInstanceExtensionNames_.push_back(VK_EXT_METAL_SURFACE_EXTENSION_NAME);
  }
#endif // __APPLE__
  if (hasPortabilityEnumeration) {
    enabledInstanceExtensionNames_.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
  }

  // check if we have the VK_EXT_debug_utils extension
  const bool hasDebugUtils = hasExtension(VK_EXT_DEBUG_UTILS_EXTENSION_NAME, allInstanceExtensions);

  if (hasDebugUtils) {
    enabledInstanceExtensionNames_.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
  }

  if (hasExtension(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME, allInstanceExtensions)) {
    enabledInstanceExtensionNames_.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
  }

  if (config_.enableHeadlessSurface && hasExtension(VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME, allInstanceExtensions)) {
    enabledInstanceExtensionNames_.push_back(VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME);
  }

  if (hasExtension(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME, allInstanceExtensions)) {
    enabledInstanceExtensionNames_.push_back(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
  }
  // Lavapipe 25.3.3 supports both `VK_KHR_surface_maintenance` and `VK_EXT_surface_maintenance`,
  // but only supports `VK_EXT_swapchain_maintenance1`, which in turn requires `VK_EXT_surface_maintenance1`
  if (hasExtension(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME, allInstanceExtensions)) {
    // remove once VK_KHR_surface_maintenance1 becomes mandatory
    enabledInstanceExtensionNames_.push_back(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
  }

  if (hasExtension(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME, allInstanceExtensions)) {
    has_EXT_swapchain_colorspace_ = true;
    enabledInstanceExtensionNames_.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
  }

  if (hasExtension(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME, allInstanceExtensions)) {
    // required by the instance extension VK_EXT_surface_maintenance1
    enabledInstanceExtensionNames_.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
  }

  for (const char* ext : config_.extensionsInstance) {
    if (ext) {
      enabledInstanceExtensionNames_.push_back(ext);
    }
  }

  // GPU Assisted Validation doesn't work on Android.
  // It implicitly requires vertexPipelineStoresAndAtomics feature that's not supported even on high-end devices.
#if defined(ANDROID)
  const bool enableGpuAV = false;
#else
  const bool enableGpuAV = config_.enableValidation && config_.enableValidationGpuAV;
#endif // ANDROID

  const VkBool32 gpuav_enable = enableGpuAV ? VK_TRUE : VK_FALSE;
  const VkBool32 gpuav_post_process_descriptor_indexing = VK_FALSE; // https://github.com/KhronosGroup/Vulkan-ValidationLayers/issues/9222
  const VkBool32 syncval_enable = config_.enableValidation && config_.enableValidationSync ? VK_TRUE : VK_FALSE;
  const VkBool32 legacy_detection = config_.enableValidation ? VK_TRUE : VK_FALSE;
  const char* legacy_detection_mode = "ONLY_ENABLED";
#define LAYER_SETTINGS_BOOL32(name, var)         \
  VkLayerSettingEXT{                             \
      .pLayerName = kDefaultValidationLayers[0], \
      .pSettingName = name,                      \
      .type = VK_LAYER_SETTING_TYPE_BOOL32_EXT,  \
      .valueCount = 1,                           \
      .pValues = var,                            \
  }
#define LAYER_SETTINGS_STRING(name, var)                                                                                        \
  VkLayerSettingEXT {                                                                                                           \
    .pLayerName = kDefaultValidationLayers[0], .pSettingName = name, .type = VK_LAYER_SETTING_TYPE_STRING_EXT, .valueCount = 1, \
    .pValues = var,                                                                                                             \
  }
  const VkLayerSettingEXT settings[] = {
      LAYER_SETTINGS_BOOL32("gpuav_enable", &gpuav_enable),
      LAYER_SETTINGS_BOOL32("gpuav_post_process_descriptor_indexing", &gpuav_post_process_descriptor_indexing),
      LAYER_SETTINGS_BOOL32("validate_sync", &syncval_enable),
      LAYER_SETTINGS_BOOL32("syncval_submit_time_validation", &syncval_enable),
      LAYER_SETTINGS_BOOL32("legacy_detection", &legacy_detection),
      LAYER_SETTINGS_STRING("legacy_detection_mode", &legacy_detection_mode),
  };
#undef LAYER_SETTINGS_BOOL32
#undef LAYER_SETTINGS_STRING
  const VkLayerSettingsCreateInfoEXT layerSettingsCreateInfo = {
      .sType = VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
      .settingCount = (uint32_t)LVK_ARRAY_NUM_ELEMENTS(settings),
      .pSettings = settings,
  };

  // check extensions
  {
    std::string missingExtensions;
    for (const char* ext : enabledInstanceExtensionNames_) {
      if (!hasExtension(ext, allInstanceExtensions))
        missingExtensions += "\n   " + std::string(ext);
    }
    if (!missingExtensions.empty()) {
      MINILOG_LOG_PROC(minilog::FatalError, "Missing Vulkan instance extensions: %s\n", missingExtensions.c_str());
      assert(false);
      return Result(Result::Code::RuntimeError);
    }
  }

  const VkApplicationInfo appInfo = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pNext = nullptr,
      .pApplicationName = "LVK/Vulkan",
      .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
      .pEngineName = "LVK/Vulkan",
      .engineVersion = VK_MAKE_VERSION(1, 0, 0),
      .apiVersion = config_.vulkanVersion == VulkanVersion_1_3 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_4,
  };

  const VkInstanceCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pNext = hasExtension(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME, allInstanceExtensions) ? &layerSettingsCreateInfo : nullptr,
      .flags = hasPortabilityEnumeration ? VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR : 0u,
      .pApplicationInfo = &appInfo,
      .enabledLayerCount = (uint32_t)enabledLayers.size(),
      .ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data(),
      .enabledExtensionCount = (uint32_t)enabledInstanceExtensionNames_.size(),
      .ppEnabledExtensionNames = enabledInstanceExtensionNames_.data(),
  };
  VK_ASSERT(vkCreateInstance(&ci, nullptr, &vkInstance_));

  volkLoadInstance(vkInstance_);

  // debug messenger
  if (hasDebugUtils) {
    const VkDebugUtilsMessengerCreateInfoEXT ci = {
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = &vulkanDebugCallback,
        .pUserData = this,
    };
    VK_ASSERT(vkCreateDebugUtilsMessengerEXT(vkInstance_, &ci, nullptr, &vkDebugUtilsMessenger_));
  }

  LLOGL("%s layer version: %u.%u.%u\n",
        kDefaultValidationLayers[0],
        VK_VERSION_MAJOR(khronosValidationVersion_),
        VK_VERSION_MINOR(khronosValidationVersion_),
        VK_VERSION_PATCH(khronosValidationVersion_));

  // log available instance extensions
  LLOGL("\nVulkan instance extensions:\n");

  for (const VkExtensionProperties& extension : allInstanceExtensions) {
    LLOGL("  %s\n", extension.extensionName);
  }

  return Result();
}

void lvk::VulkanContext::createHeadlessSurface() {
  const VkHeadlessSurfaceCreateInfoEXT ci = {
      .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
      .pNext = nullptr,
      .flags = 0,
  };
  VK_ASSERT(vkCreateHeadlessSurfaceEXT(vkInstance_, &ci, nullptr, &vkSurface_));
}

void lvk::VulkanContext::createSurface(void* window, void* display) {
#if defined(VK_USE_PLATFORM_WIN32_KHR)
  const VkWin32SurfaceCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR,
      .hinstance = GetModuleHandle(nullptr),
      .hwnd = (HWND)window,
  };
  VK_ASSERT(vkCreateWin32SurfaceKHR(vkInstance_, &ci, nullptr, &vkSurface_));
#elif defined(VK_USE_PLATFORM_ANDROID_KHR)
  const VkAndroidSurfaceCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR,
      .pNext = nullptr,
      .flags = 0,
      .window = (ANativeWindow*)window,
  };
  VK_ASSERT(vkCreateAndroidSurfaceKHR(vkInstance_, &ci, nullptr, &vkSurface_));
#elif defined(VK_USE_PLATFORM_XLIB_KHR)
  const VkXlibSurfaceCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_XLIB_SURFACE_CREATE_INFO_KHR,
      .flags = 0,
      .dpy = (Display*)display,
      .window = (Window)window,
  };
  VK_ASSERT(vkCreateXlibSurfaceKHR(vkInstance_, &ci, nullptr, &vkSurface_));
#elif defined(VK_USE_PLATFORM_WAYLAND_KHR)
  const VkWaylandSurfaceCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .flags = 0,
      .display = (wl_display*)display,
      .surface = (wl_surface*)window,
  };
  VK_ASSERT(vkCreateWaylandSurfaceKHR(vkInstance_, &ci, nullptr, &vkSurface_));
#elif defined(VK_USE_PLATFORM_MACOS_MVK) || defined(VK_USE_PLATFORM_METAL_EXT)
  if (has_MVK_macos_surface_) {
    const VkMacOSSurfaceCreateInfoMVK ci = {
        .sType = VK_STRUCTURE_TYPE_MACOS_SURFACE_CREATE_INFO_MVK,
        .flags = 0,
        .pView = window,
    };
    VK_ASSERT(vkCreateMacOSSurfaceMVK(vkInstance_, &ci, nullptr, &vkSurface_));
  } else {
    const VkMetalSurfaceCreateInfoEXT ci = {
        .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
        .flags = 0,
        .pLayer = display, // layer
    };
    VK_ASSERT(vkCreateMetalSurfaceEXT(vkInstance_, &ci, nullptr, &vkSurface_));
  }
#else
  LVK_ASSERT_MSG(false, "No windowed surface API available; use createHeadlessSurface()");
#endif
}

uint32_t lvk::VulkanContext::queryDevices(HWDeviceDesc* outDevices, uint32_t maxOutDevices) {
  // Physical devices
  uint32_t deviceCount = 0;
  VK_ASSERT(vkEnumeratePhysicalDevices(vkInstance_, &deviceCount, nullptr));
  std::vector<VkPhysicalDevice> vkDevices(deviceCount);
  VK_ASSERT(vkEnumeratePhysicalDevices(vkInstance_, &deviceCount, vkDevices.data()));

  auto convertVulkanDeviceTypeToLVK = [](VkPhysicalDeviceType vkDeviceType) -> HWDeviceType {
    switch (vkDeviceType) {
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
      return HWDeviceType_Integrated;
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
      return HWDeviceType_Discrete;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
      return HWDeviceType_External;
    case VK_PHYSICAL_DEVICE_TYPE_CPU:
      return HWDeviceType_Software;
    default:
      return HWDeviceType_Software;
    }
  };

  uint32_t numCompatibleDevices = 0;

  for (uint32_t i = 0; i < deviceCount; ++i) {
    VkPhysicalDevice physicalDevice = vkDevices[i];
    VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    vkGetPhysicalDeviceProperties2(physicalDevice, &props2);

    const HWDeviceType deviceType = convertVulkanDeviceTypeToLVK(props2.properties.deviceType);

    if (outDevices && numCompatibleDevices < maxOutDevices) {
      outDevices[numCompatibleDevices] = {.guid = (uintptr_t)vkDevices[i], .type = deviceType};
      strncpy(outDevices[numCompatibleDevices].name, props2.properties.deviceName, strlen(props2.properties.deviceName));
      numCompatibleDevices++;
    }
  }

  return numCompatibleDevices;
}

void lvk::VulkanContext::addNextPhysicalDeviceProperties(void* properties) {
  if (!properties)
    return;

  std::launder(reinterpret_cast<VkBaseOutStructure*>(properties))->pNext =
      std::launder(reinterpret_cast<VkBaseOutStructure*>(vkPhysicalDeviceProperties2_.pNext));

  vkPhysicalDeviceProperties2_.pNext = properties;
}

bool lvk::VulkanContext::shouldEnableHostImageCopy(const VkImageCreateInfo& ci) const {
  if (!has_EXT_host_image_copy_) {
    return false;
  }

  // only sampled/transfer images: host-copying device-written (storage/attachment) images hangs some drivers
  if (ci.usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                  VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT)) {
    return false;
  }

  // format must support host image transfer
  VkFormatProperties3 formatProps3 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
  VkFormatProperties2 formatProps2 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &formatProps3};
  vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, ci.format, &formatProps2);
  if (!(formatProps3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_HOST_IMAGE_TRANSFER_BIT)) {
    return false;
  }

  // imageData2D() copies into SHADER_READ_ONLY_OPTIMAL for sampled images and GENERAL otherwise, so that layout must be a
  // supported copy destination
  const bool isSampled = (ci.usage & (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT)) != 0;
  if (!(isSampled ? hostImageCopyToShaderReadOnly_ : hostImageCopyToGeneral_)) {
    return false;
  }

  // if HOST_TRANSFER never changes the memory type requirements, it is always free
  if (hostImageCopyIdenticalMemoryTypeRequirements_) {
    return true;
  }

  // createTexture() adds HOST_TRANSFER as an upload shortcut, letting imageData2D() write texels straight into the image instead of
  // going through the staging buffer. On some drivers (e.g. NVIDIA without resizable BAR) such images may only live in CPU-addressable
  // memory (a ~256 MiB BAR window or system RAM), which would silently move textures out of VRAM. The simpler alternative is to drop
  // the check below and always upload through the staging buffer, trading a small load-time saving for less code.
  const auto vramHeapsAllowedFor = [this](const VkImageCreateInfo& imageInfo) -> uint32_t {
    const VkDeviceImageMemoryRequirements imageReqInfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
        .pCreateInfo = &imageInfo,
    };
    VkMemoryRequirements2 memReq = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    vkGetDeviceImageMemoryRequirements(vkDevice_, &imageReqInfo, &memReq);
    uint32_t vramHeaps = 0; // bit N set: the image may be placed in DEVICE_LOCAL heap N
    for (uint32_t i = 0; i != memoryProperties_.memoryTypeCount; ++i) {
      const uint32_t heapIndex = memoryProperties_.memoryTypes[i].heapIndex;
      const bool isAllowedMemoryType = (memReq.memoryRequirements.memoryTypeBits & (1u << i)) != 0;
      const bool isDeviceLocalHeap = (memoryProperties_.memoryHeaps[heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
      if (isAllowedMemoryType && isDeviceLocalHeap) {
        vramHeaps |= 1u << heapIndex;
      }
    }
    return vramHeaps;
  };

  VkImageCreateInfo ciWithHostTransfer = ci;
  ciWithHostTransfer.usage |= VK_IMAGE_USAGE_HOST_TRANSFER_BIT;
  const uint32_t vramHeapsForPlainImage = vramHeapsAllowedFor(ci);
  const uint32_t vramHeapsWithHostTransfer = vramHeapsAllowedFor(ciWithHostTransfer);

  // use the shortcut only if HOST_TRANSFER keeps every VRAM heap the plain image could have used
  return (vramHeapsForPlainImage & ~vramHeapsWithHostTransfer) == 0;
}

void lvk::VulkanContext::getBuildInfoBLAS(const AccelStructDesc& desc,
                                          VkAccelerationStructureGeometryKHR& outGeometry,
                                          VkAccelerationStructureTrianglesOpacityMicromapKHR& outOpacityMicromap,
                                          VkAccelerationStructureBuildSizesInfoKHR& outSizesInfo) const {
  LVK_ASSERT(desc.type == AccelStructType_BLAS);
  LVK_ASSERT(desc.geometryType == AccelStructGeomType_Triangles);
  LVK_ASSERT(desc.numVertices);
  LVK_ASSERT(desc.indexBuffer.valid());
  LVK_ASSERT(desc.vertexBuffer.valid());
  LVK_ASSERT(desc.buildRange.primitiveCount);

  LVK_ASSERT(buffersPool_.get(desc.indexBuffer)->vkUsageFlags_ & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
  LVK_ASSERT(buffersPool_.get(desc.vertexBuffer)->vkUsageFlags_ & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
  LVK_ASSERT(!desc.transformBuffer.valid() || (buffersPool_.get(desc.transformBuffer)->vkUsageFlags_ &
                                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));

  VkGeometryFlagsKHR geometryFlags = 0;

  if (desc.geometryFlags & AccelStructGeometryFlagBits_Opaque) {
    geometryFlags |= VK_GEOMETRY_OPAQUE_BIT_KHR;
  }
  if (desc.geometryFlags & AccelStructGeometryFlagBits_NoDuplicateAnyHit) {
    geometryFlags |= VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
  }

  outGeometry = VkAccelerationStructureGeometryKHR{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry =
          {
              .triangles =
                  {
                      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                      .vertexFormat = vertexFormatToVkFormat(desc.vertexFormat),
                      .vertexData = {.deviceAddress = gpuAddress(desc.vertexBuffer)},
                      .vertexStride = desc.vertexStride ? desc.vertexStride : lvk::getVertexFormatSize(desc.vertexFormat),
                      .maxVertex = desc.numVertices - 1,
                      .indexType = indexFormatToVkIndexType(desc.indexFormat),
                      .indexData = {.deviceAddress = gpuAddress(desc.indexBuffer)},
                      .transformData = {.deviceAddress = desc.transformBuffer.valid() ? gpuAddress(desc.transformBuffer) : 0},
                  },
          },
      .flags = geometryFlags,
  };

  outOpacityMicromap = {};

  if (desc.micromap.valid()) {
    LVK_ASSERT(has_KHR_opacity_micromap_);
    const AccelerationStructure* micromap = accelStructuresPool_.get(desc.micromap);
    const lvk::VulkanBuffer* indexBuffer = buffersPool_.get(desc.micromapIndexBuffer);
    LVK_ASSERT(micromap && micromap->vkHandle);
    LVK_ASSERT(indexBuffer && (indexBuffer->vkUsageFlags_ & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR));
    const uint32_t indexStride = desc.micromapIndexFormat == IndexFormat_UI8    ? sizeof(uint8_t)
                                 : desc.micromapIndexFormat == IndexFormat_UI16 ? sizeof(uint16_t)
                                                                                       : sizeof(uint32_t);
    // VUID-vkCmdBuildAccelerationStructuresKHR-indexBuffer-11577
    LVK_ASSERT(desc.micromapIndexOffset % indexStride == 0);
    LVK_ASSERT(desc.micromapIndexOffset + (VkDeviceSize)indexStride * desc.buildRange.primitiveCount <= indexBuffer->bufferSize_);
    outOpacityMicromap = VkAccelerationStructureTrianglesOpacityMicromapKHR{
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_KHR,
        .indexType = indexFormatToVkIndexType(desc.micromapIndexFormat),
        .indexBuffer = gpuAddress(desc.micromapIndexBuffer) + desc.micromapIndexOffset,
        .indexStride = indexStride,
        .micromap = micromap->vkHandle,
    };
    outGeometry.geometry.triangles.pNext = &outOpacityMicromap;
  }

  const VkAccelerationStructureBuildGeometryInfoKHR accelerationBuildGeometryInfo{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .geometryCount = 1,
      .pGeometries = &outGeometry,
  };

  outSizesInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
  vkGetAccelerationStructureBuildSizesKHR(vkDevice_,
                                          VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                          &accelerationBuildGeometryInfo,
                                          &desc.buildRange.primitiveCount,
                                          &outSizesInfo);
  const uint32_t alignment = accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment;
  outSizesInfo.accelerationStructureSize += alignment;
  outSizesInfo.updateScratchSize += alignment;
  outSizesInfo.buildScratchSize += alignment;
}

void lvk::VulkanContext::getBuildInfoTLAS(const AccelStructDesc& desc,
                                          VkAccelerationStructureGeometryKHR& outGeometry,
                                          VkAccelerationStructureBuildSizesInfoKHR& outSizesInfo) const {
  LVK_ASSERT(desc.type == AccelStructType_TLAS);
  LVK_ASSERT(desc.geometryType == AccelStructGeomType_Instances);
  LVK_ASSERT(desc.numVertices == 0);
  LVK_ASSERT(desc.instancesBuffer.valid());
  LVK_ASSERT(desc.buildRange.primitiveCount);
  LVK_ASSERT(buffersPool_.get(desc.instancesBuffer)->vkUsageFlags_ & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);

  VkGeometryFlagsKHR geometryFlags = 0;

  if (desc.geometryFlags & AccelStructGeometryFlagBits_Opaque) {
    geometryFlags |= VK_GEOMETRY_OPAQUE_BIT_KHR;
  }
  if (desc.geometryFlags & AccelStructGeometryFlagBits_NoDuplicateAnyHit) {
    geometryFlags |= VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
  }

  outGeometry = VkAccelerationStructureGeometryKHR{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry =
          {
              .instances =
                  {
                      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                      .arrayOfPointers = VK_FALSE,
                      .data = {.deviceAddress = gpuAddress(desc.instancesBuffer)},
                  },
          },
      .flags = geometryFlags,
  };

  const VkAccelerationStructureBuildGeometryInfoKHR accelerationStructureBuildGeometryInfo = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
      .flags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .geometryCount = 1,
      .pGeometries = &outGeometry,
  };

  outSizesInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
  vkGetAccelerationStructureBuildSizesKHR(vkDevice_,
                                          VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                          &accelerationStructureBuildGeometryInfo,
                                          &desc.buildRange.primitiveCount,
                                          &outSizesInfo);
  const uint32_t alignment = accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment;
  outSizesInfo.accelerationStructureSize += alignment;
  outSizesInfo.updateScratchSize += alignment;
  outSizesInfo.buildScratchSize += alignment;
}

void lvk::VulkanContext::getBuildInfoOpacityMicromap(const AccelStructDesc& desc,
                                                     VkAccelerationStructureGeometryKHR& outGeometry,
                                                     VkAccelerationStructureGeometryMicromapDataKHR& outMicromapData,
                                                     std::vector<VkMicromapUsageKHR>& outUsageCounts,
                                                     VkAccelerationStructureBuildSizesInfoKHR& outSizesInfo) const {
  LVK_ASSERT(desc.type == AccelStructType_OpacityMicromap);
  LVK_ASSERT(desc.micromapData.valid());
  LVK_ASSERT(desc.micromapTriangles.valid());
  LVK_ASSERT(desc.micromapUsageCounts && desc.micromapNumUsageCounts);

  const lvk::VulkanBuffer* dataBuffer = buffersPool_.get(desc.micromapData);
  const lvk::VulkanBuffer* trianglesBuffer = buffersPool_.get(desc.micromapTriangles);

  // VUID-vkCmdBuildAccelerationStructuresKHR-micromap-11551
  LVK_ASSERT(dataBuffer->vkUsageFlags_ & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);
  LVK_ASSERT(trianglesBuffer->vkUsageFlags_ & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR);

  const VkDeviceAddress data = gpuAddress(desc.micromapData);
  const VkDeviceAddress triangleArray = gpuAddress(desc.micromapTriangles);

  // VUID-vkCmdBuildAccelerationStructuresKHR-micromap-11552 (guaranteed by createBuffer())
  LVK_ASSERT(data % 128 == 0 && triangleArray % 128 == 0);

  outUsageCounts.clear();
  outUsageCounts.reserve(desc.micromapNumUsageCounts);

  [[maybe_unused]] uint64_t numTriangles = 0;

  for (uint32_t i = 0; i != desc.micromapNumUsageCounts; i++) {
    const OpacityMicromapUsage& usage = desc.micromapUsageCounts[i];
    // VUID-VkAccelerationStructureGeometryMicromapDataKHR-subdivisionLevel-11645
    // VUID-VkAccelerationStructureBuildGeometryInfoKHR-subdivisionLevel-11564
    const uint32_t maxSubdivisionLevel = usage.format == OpacityMicromapFormat_2State
                                             ? opacityMicromapProperties_.maxOpacity2StateSubdivisionLevel
                                             : opacityMicromapProperties_.maxOpacity4StateSubdivisionLevel;
    LVK_ASSERT_MSG(usage.subdivisionLevel <= maxSubdivisionLevel, "Opacity micromap subdivision level is not supported");
    numTriangles += usage.count;
    outUsageCounts.push_back(VkMicromapUsageKHR{
        .count = usage.count,
        .subdivisionLevel = usage.subdivisionLevel,
        .format = static_cast<VkOpacityMicromapFormatKHR>(usage.format),
    });
  }

  // VUID-VkAccelerationStructureGeometryMicromapDataKHR-count-11643
  LVK_ASSERT(numTriangles <= opacityMicromapProperties_.maxMicromapTriangles);
  // VUID-vkCmdBuildAccelerationStructuresKHR-micromap-11554
  LVK_ASSERT(numTriangles * sizeof(VkMicromapTriangleKHR) <= trianglesBuffer->bufferSize_);

  outMicromapData = VkAccelerationStructureGeometryMicromapDataKHR{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_MICROMAP_DATA_KHR,
      .usageCountsCount = (uint32_t)outUsageCounts.size(),
      .pUsageCounts = outUsageCounts.data(),
      .data = data,
      .triangleArray = triangleArray,
      .triangleArrayStride = sizeof(VkMicromapTriangleKHR),
  };

  outGeometry = VkAccelerationStructureGeometryKHR{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .pNext = &outMicromapData,
      .geometryType = VK_GEOMETRY_TYPE_MICROMAP_KHR,
  };

  const VkAccelerationStructureBuildGeometryInfoKHR accelerationBuildGeometryInfo{
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR,
      .flags = buildFlagsToVkBuildAccelerationStructureFlags(desc.buildFlags),
      .geometryCount = 1,
      .pGeometries = &outGeometry,
  };

  outSizesInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
  vkGetAccelerationStructureBuildSizesKHR(
      vkDevice_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &accelerationBuildGeometryInfo, nullptr, &outSizesInfo);
  const uint32_t alignment = accelerationStructureProperties_.minAccelerationStructureScratchOffsetAlignment;
  outSizesInfo.accelerationStructureSize += alignment;
  outSizesInfo.buildScratchSize += alignment;
}

lvk::Result lvk::VulkanContext::initContext(const HWDeviceDesc& desc) {
  if (desc.guid == 0UL) {
    LLOGW("Invalid hardwareGuid(%lu)", desc.guid);
    return Result(Result::Code::RuntimeError, "Vulkan is not supported");
  }

  vkPhysicalDevice_ = (VkPhysicalDevice)desc.guid;

  useStaging_ = !isHostVisibleSingleHeapMemory(vkPhysicalDevice_);

  std::vector<VkExtensionProperties> allDeviceExtensions;
  getDeviceExtensionProps(vkPhysicalDevice_, allDeviceExtensions);
  for (const char* layer : config_.layers) {
    if (layer) {
      getDeviceExtensionProps(vkPhysicalDevice_, allDeviceExtensions, layer);
    }
  }
  if (config_.enableValidation) {
    for (const char* layer : kDefaultValidationLayers) {
      getDeviceExtensionProps(vkPhysicalDevice_, allDeviceExtensions, layer);
    }
  }

  if (hasExtension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, allDeviceExtensions)) {
    addNextPhysicalDeviceProperties(&accelerationStructureProperties_);
  }
  if (hasExtension(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, allDeviceExtensions)) {
    addNextPhysicalDeviceProperties(&rayTracingPipelineProperties_);
  }
  if (hasExtension(VK_EXT_MESH_SHADER_EXTENSION_NAME, allDeviceExtensions)) {
    addNextPhysicalDeviceProperties(&vkMeshShaderProperties_);
    // check which features are supported before enabling them
    vkMeshShaderFeatures_.pNext = vkFeatures10_.pNext;
    vkFeatures10_.pNext = &vkMeshShaderFeatures_;
  }
  if (hasExtension(VK_EXT_FRAGMENT_DENSITY_MAP_EXTENSION_NAME, allDeviceExtensions)) {
    addNextPhysicalDeviceProperties(&vkFragmentDensityMapProperties_);
    // check whether non-subsampled attachments are supported
    vkFragmentDensityMapFeatures_.pNext = vkFeatures10_.pNext;
    vkFeatures10_.pNext = &vkFragmentDensityMapFeatures_;
  }
  if (config_.enableFragmentShadingRate && hasExtension(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME, allDeviceExtensions)) {
    addNextPhysicalDeviceProperties(&vkFragmentShadingRateProperties_);
  }
  if (hasExtension(VK_ARM_TENSORS_EXTENSION_NAME, allDeviceExtensions)) {
    addNextPhysicalDeviceProperties(&vkTensorProperties_);
    vkTensorFeatures_.pNext = vkFeatures10_.pNext;
    vkFeatures10_.pNext = &vkTensorFeatures_;
  }
  if (hasExtension(VK_ARM_DATA_GRAPH_EXTENSION_NAME, allDeviceExtensions)) {
    vkDataGraphFeatures_.pNext = vkFeatures10_.pNext;
    vkFeatures10_.pNext = &vkDataGraphFeatures_;
  }
  if (hasExtension(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME, allDeviceExtensions)) {
    vkComputeShaderDerivativesFeatures_.pNext = vkFeatures10_.pNext;
    vkFeatures10_.pNext = &vkComputeShaderDerivativesFeatures_;
  }
  if (hasExtension(VK_KHR_OPACITY_MICROMAP_EXTENSION_NAME, allDeviceExtensions)) {
    addNextPhysicalDeviceProperties(&opacityMicromapProperties_);
  }

  if (config_.vulkanVersion >= VulkanVersion_1_4) {
    addNextPhysicalDeviceProperties(&vkPhysicalDeviceVulkan14Properties_);
    vkFeatures13_.pNext = &vkFeatures14_;
  } else if (hasExtension(VK_KHR_MAINTENANCE_6_EXTENSION_NAME, allDeviceExtensions)) {
    // Quest 3 does not support `VK_KHR_maintenance6`
    addNextPhysicalDeviceProperties(&vkMaintenance6Properties_);
  }

  vkGetPhysicalDeviceFeatures2(vkPhysicalDevice_, &vkFeatures10_);
  vkGetPhysicalDeviceProperties2(vkPhysicalDevice_, &vkPhysicalDeviceProperties2_);

  const uint32_t apiVersion = vkPhysicalDeviceProperties2_.properties.apiVersion;

  workaround_fixedSizeAccelStructArray_ = strstr(vkPhysicalDeviceProperties2_.properties.deviceName, "Adreno") != nullptr;
  // Adreno 840 cannot handle arrays (of any size) of combined image samplers with YCbCr immutable samplers
  workaround_noYcbcrSamplerArray_ = strstr(vkPhysicalDeviceProperties2_.properties.deviceName, "Adreno (TM) 840") != nullptr;
  workaround_noMultiInstanceTLASUpdate_ = strstr(vkPhysicalDeviceProperties2_.properties.deviceName, "Adreno (TM) 840") != nullptr;
  // Quest 3 does not advertise VK_KHR_maintenance5: cannot rely on the shader-module-identifier pipeline path
  // LVK must materialize a real VkShaderModule for each pipeline stage instead
  workaround_noMaintenance5_ = !hasExtension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME, allDeviceExtensions);

  LLOGL("Vulkan physical device: %s\n", vkPhysicalDeviceProperties2_.properties.deviceName);
  LLOGL("           API version: %i.%i.%i.%i\n",
        VK_API_VERSION_MAJOR(apiVersion),
        VK_API_VERSION_MINOR(apiVersion),
        VK_API_VERSION_PATCH(apiVersion),
        VK_API_VERSION_VARIANT(apiVersion));
  LLOGL("           Driver info: %s %s\n", vkPhysicalDeviceDriverProperties_.driverName, vkPhysicalDeviceDriverProperties_.driverInfo);

  LLOGL("Vulkan physical device extensions:\n");

  // log available physical device extensions
  for (const VkExtensionProperties& ext : allDeviceExtensions) {
    LLOGL("  %s\n", ext.extensionName);
  }

  deviceQueues_.graphicsQueueFamilyIndex = lvk::findQueueFamilyIndex(vkPhysicalDevice_, VK_QUEUE_GRAPHICS_BIT);
  deviceQueues_.computeQueueFamilyIndex = lvk::findQueueFamilyIndex(vkPhysicalDevice_, VK_QUEUE_COMPUTE_BIT);

  if (deviceQueues_.graphicsQueueFamilyIndex == DeviceQueues::INVALID) {
    LLOGW("VK_QUEUE_GRAPHICS_BIT is not supported");
    return Result(Result::Code::RuntimeError, "VK_QUEUE_GRAPHICS_BIT is not supported");
  }

  if (deviceQueues_.computeQueueFamilyIndex == DeviceQueues::INVALID) {
    LLOGW("VK_QUEUE_COMPUTE_BIT is not supported");
    return Result(Result::Code::RuntimeError, "VK_QUEUE_COMPUTE_BIT is not supported");
  }

  const float queuePriority = 1.0f;

  const VkDeviceQueueCreateInfo ciQueue[2] = {
      {
          .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
          .queueFamilyIndex = deviceQueues_.graphicsQueueFamilyIndex,
          .queueCount = 1,
          .pQueuePriorities = &queuePriority,
      },
      {
          .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
          .queueFamilyIndex = deviceQueues_.computeQueueFamilyIndex,
          .queueCount = 1,
          .pQueuePriorities = &queuePriority,
      },
  };
  const uint32_t numQueues = ciQueue[0].queueFamilyIndex == ciQueue[1].queueFamilyIndex ? 1 : 2;

  enabledDeviceExtensionNames_ = {
      VK_KHR_SWAPCHAIN_EXTENSION_NAME,
  };

  if (hasExtension("VK_KHR_portability_subset", allDeviceExtensions)) {
    enabledDeviceExtensionNames_.push_back("VK_KHR_portability_subset");
  }

  for (const char* ext : config_.extensionsDevice) {
    if (ext) {
      enabledDeviceExtensionNames_.push_back(ext);
    }
  }

  VkPhysicalDeviceFeatures deviceFeatures10 = {
      .fullDrawIndexUint32 = VK_TRUE,
      .imageCubeArray = VK_TRUE,
      .independentBlend = VK_TRUE,
      .geometryShader = vkFeatures10_.features.geometryShader, // enable if supported
      .tessellationShader = vkFeatures10_.features.tessellationShader, // enable if supported
      .sampleRateShading = VK_TRUE,
      .dualSrcBlend = VK_TRUE,
      .multiDrawIndirect = VK_TRUE,
      .drawIndirectFirstInstance = VK_TRUE,
      .depthClamp = VK_TRUE,
      .depthBiasClamp = VK_TRUE,
      .fillModeNonSolid = vkFeatures10_.features.fillModeNonSolid, // enable if supported
      .depthBounds = vkFeatures10_.features.depthBounds, // enable if supported
      .largePoints = VK_TRUE,
      .samplerAnisotropy = VK_TRUE,
      .textureCompressionETC2 = vkFeatures10_.features.textureCompressionETC2, // enable if supported
      .textureCompressionASTC_LDR = vkFeatures10_.features.textureCompressionASTC_LDR, // enable if supported
      .textureCompressionBC = vkFeatures10_.features.textureCompressionBC, // enable if supported
      .vertexPipelineStoresAndAtomics = vkFeatures10_.features.vertexPipelineStoresAndAtomics, // enable if supported
      .fragmentStoresAndAtomics = VK_TRUE,
      .shaderImageGatherExtended = VK_TRUE,
      .shaderStorageImageExtendedFormats = VK_TRUE,
      .shaderStorageImageMultisample = vkFeatures10_.features.shaderStorageImageMultisample,
      .shaderStorageImageReadWithoutFormat = vkFeatures10_.features.shaderStorageImageReadWithoutFormat,
      .shaderStorageImageWriteWithoutFormat = VK_TRUE,
      .shaderUniformBufferArrayDynamicIndexing = VK_TRUE,
      .shaderSampledImageArrayDynamicIndexing = VK_TRUE,
      .shaderStorageBufferArrayDynamicIndexing = VK_TRUE,
      .shaderStorageImageArrayDynamicIndexing = VK_TRUE,
      .shaderInt64 = vkFeatures10_.features.shaderInt64, // enable if supported
      .shaderInt16 = VK_TRUE,
  };
  VkPhysicalDeviceVulkan11Features deviceFeatures11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = config_.extensionsDeviceFeatures,
      .storageBuffer16BitAccess = VK_TRUE,
      .storagePushConstant16 = vkFeatures11_.storagePushConstant16, // enable if supported
      .storageInputOutput16 = vkFeatures11_.storageInputOutput16, // enable if supported
      .multiview = vkFeatures11_.multiview, // enable if supported
      .variablePointersStorageBuffer = VK_TRUE,
      .variablePointers = VK_TRUE,
      .samplerYcbcrConversion = VK_TRUE,
      .shaderDrawParameters = VK_TRUE,
  };
  VkPhysicalDeviceVulkan12Features deviceFeatures12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &deviceFeatures11,
      .samplerMirrorClampToEdge = VK_TRUE,
      .drawIndirectCount = vkFeatures12_.drawIndirectCount, // enable if supported
      .storageBuffer8BitAccess = VK_TRUE,
      .uniformAndStorageBuffer8BitAccess = vkFeatures12_.uniformAndStorageBuffer8BitAccess, // enable if supported
      .storagePushConstant8 = vkFeatures12_.storagePushConstant8, // enable if supported
      .shaderBufferInt64Atomics = vkFeatures12_.shaderBufferInt64Atomics, // enable if supported
      .shaderSharedInt64Atomics = vkFeatures12_.shaderSharedInt64Atomics, // enable if supported
      .shaderFloat16 = VK_TRUE,
      .shaderInt8 = VK_TRUE,
      .descriptorIndexing = VK_TRUE,
      .shaderInputAttachmentArrayDynamicIndexing = VK_TRUE,
      .shaderUniformTexelBufferArrayDynamicIndexing = VK_TRUE,
      .shaderStorageTexelBufferArrayDynamicIndexing = VK_TRUE,
      .shaderSampledImageArrayNonUniformIndexing = VK_TRUE,
      .shaderStorageImageArrayNonUniformIndexing = VK_TRUE,
      .descriptorBindingSampledImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingStorageImageUpdateAfterBind = VK_TRUE,
      .descriptorBindingUpdateUnusedWhilePending = VK_TRUE,
      .descriptorBindingPartiallyBound = VK_TRUE,
      .descriptorBindingVariableDescriptorCount = VK_TRUE,
      .runtimeDescriptorArray = VK_TRUE,
      .scalarBlockLayout = VK_TRUE,
      .uniformBufferStandardLayout = VK_TRUE,
      .shaderSubgroupExtendedTypes = vkFeatures12_.shaderSubgroupExtendedTypes, // enable if supported
      .hostQueryReset = vkFeatures12_.hostQueryReset, // enable if supported
      .timelineSemaphore = VK_TRUE,
      .bufferDeviceAddress = VK_TRUE,
      .vulkanMemoryModel = VK_TRUE,
      .vulkanMemoryModelDeviceScope = VK_TRUE,
      .vulkanMemoryModelAvailabilityVisibilityChains = vkFeatures12_.vulkanMemoryModelAvailabilityVisibilityChains, // enable if supported
  };
  VkPhysicalDeviceVulkan13Features deviceFeatures13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &deviceFeatures12,
      .shaderDemoteToHelperInvocation = vkFeatures13_.shaderDemoteToHelperInvocation, // enable if supported
      .shaderTerminateInvocation = vkFeatures13_.shaderTerminateInvocation, // enable if supported
      .subgroupSizeControl = VK_TRUE,
      .synchronization2 = VK_TRUE,
      .textureCompressionASTC_HDR = vkFeatures13_.textureCompressionASTC_HDR, // enable if supported
      .dynamicRendering = VK_TRUE,
      .maintenance4 = VK_TRUE,
  };
  VkPhysicalDeviceVulkan14Features deviceFeatures14 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES,
      .pNext = &deviceFeatures13,
      .indexTypeUint8 = VK_TRUE,
      .dynamicRenderingLocalRead = VK_TRUE,
      .maintenance5 = VK_TRUE,
      .maintenance6 = VK_TRUE,
      .hostImageCopy = vkFeatures14_.hostImageCopy, // enable if supported
      .pushDescriptor = VK_TRUE,
  };

  void* createInfoNext = config_.vulkanVersion >= VulkanVersion_1_4 ? (void*)&deviceFeatures14 : (void*)&deviceFeatures13;

  VkPhysicalDeviceAccelerationStructureFeaturesKHR accelerationStructureFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .accelerationStructure = VK_TRUE,
      .accelerationStructureCaptureReplay = VK_FALSE,
      .accelerationStructureIndirectBuild = VK_FALSE,
      .accelerationStructureHostCommands = VK_FALSE,
      .descriptorBindingAccelerationStructureUpdateAfterBind = VK_TRUE,
  };
  VkPhysicalDeviceRayTracingPipelineFeaturesKHR rayTracingFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .rayTracingPipeline = VK_TRUE,
      .rayTracingPipelineShaderGroupHandleCaptureReplay = VK_FALSE,
      .rayTracingPipelineShaderGroupHandleCaptureReplayMixed = VK_FALSE,
      .rayTracingPipelineTraceRaysIndirect = VK_TRUE,
      .rayTraversalPrimitiveCulling = VK_FALSE,
  };
  VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
      .rayQuery = VK_TRUE,
  };
  VkPhysicalDeviceOpacityMicromapFeaturesKHR opacityMicromapFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_KHR,
      .micromap = VK_TRUE,
  };
  VkPhysicalDeviceDeviceAddressCommandsFeaturesKHR deviceAddressCommandsFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_ADDRESS_COMMANDS_FEATURES_KHR,
      .deviceAddressCommands = VK_TRUE,
  };
  VkPhysicalDeviceTensorFeaturesARM tensorFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM,
      .tensorNonPacked = vkTensorFeatures_.tensorNonPacked,
      .tensors = VK_TRUE,
  };
  VkPhysicalDeviceDataGraphFeaturesARM dataGraphFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM,
      .dataGraph = VK_TRUE,
      .dataGraphShaderModule = VK_TRUE,
  };
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR computeShaderDerivativesFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR,
      .computeDerivativeGroupQuads = vkComputeShaderDerivativesFeatures_.computeDerivativeGroupQuads,
      .computeDerivativeGroupLinear = vkComputeShaderDerivativesFeatures_.computeDerivativeGroupLinear,
  };
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cooperativeMatrixFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
      .cooperativeMatrix = VK_TRUE,
  };
  VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT rayTracingInvocationReorderFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT,
      .rayTracingInvocationReorder = VK_TRUE,
  };
  VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR swapchainMaintenance1Features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR,
      .swapchainMaintenance1 = VK_TRUE,
  };
  VkPhysicalDeviceIndexTypeUint8FeaturesEXT indexTypeUint8Features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_EXT,
      .indexTypeUint8 = VK_TRUE,
  };
  VkPhysicalDeviceFaultFeaturesEXT deviceFaultFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT,
      .deviceFault = VK_TRUE,
  };
  VkPhysicalDeviceMaintenance5FeaturesKHR maintenance5Features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR,
      .maintenance5 = VK_TRUE,
  };
  VkPhysicalDeviceMaintenance6FeaturesKHR maintenance6Features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR,
      .maintenance6 = VK_TRUE,
  };
  VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR dynamicRenderingLocalReadFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
      .dynamicRenderingLocalRead = VK_TRUE,
  };
  VkPhysicalDeviceShaderTileImageFeaturesEXT shaderTileImageFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_TILE_IMAGE_FEATURES_EXT,
      .shaderTileImageColorReadAccess = VK_TRUE,
      .shaderTileImageDepthReadAccess = VK_TRUE,
  };
  VkPhysicalDeviceMeshShaderFeaturesEXT meshShaderFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .taskShader = VK_TRUE,
      .meshShader = VK_TRUE,
      .multiviewMeshShader = vkMeshShaderFeatures_.multiviewMeshShader,
      // VUID-VkPhysicalDeviceMeshShaderFeaturesEXT-primitiveFragmentShadingRateMeshShader-07033 requires `primitiveFragmentShadingRate`
      .primitiveFragmentShadingRateMeshShader = vkMeshShaderFeatures_.primitiveFragmentShadingRateMeshShader &&
                                                has_KHR_fragment_shading_rate_,
  };
  VkPhysicalDeviceProvokingVertexFeaturesEXT provokingVertexFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
      .provokingVertexLast = VK_TRUE,
  };
  VkPhysicalDeviceShaderReplicatedCompositesFeaturesEXT shaderReplicatedCompositesFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_REPLICATED_COMPOSITES_FEATURES_EXT,
      .shaderReplicatedComposites = VK_TRUE,
  };
  VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT fragmentShaderInterlockFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT,
      .fragmentShaderSampleInterlock = VK_TRUE,
      .fragmentShaderPixelInterlock = VK_TRUE,
  };
  VkPhysicalDevicePresentModeFifoLatestReadyFeaturesKHR presentModeLatestReadyFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_MODE_FIFO_LATEST_READY_FEATURES_KHR,
      .presentModeFifoLatestReady = VK_TRUE,
  };
  VkPhysicalDeviceHostImageCopyFeaturesEXT hostImageCopyFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT,
      .hostImageCopy = VK_TRUE,
  };
  VkPhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT dynamicRenderingUnusedAttachmentsFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT,
      .dynamicRenderingUnusedAttachments = VK_TRUE,
  };
  VkPhysicalDeviceFragmentDensityMapFeaturesEXT fragmentDensityMapFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_FEATURES_EXT,
      .fragmentDensityMap = VK_TRUE,
      .fragmentDensityMapDynamic = vkFragmentDensityMapFeatures_.fragmentDensityMapDynamic,
      .fragmentDensityMapNonSubsampledImages = vkFragmentDensityMapFeatures_.fragmentDensityMapNonSubsampledImages,
  };
  VkPhysicalDeviceFragmentDensityMap2FeaturesEXT fragmentDensityMap2Features = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_2_FEATURES_EXT,
      .fragmentDensityMapDeferred = VK_TRUE,
  };
  VkPhysicalDeviceFragmentShadingRateFeaturesKHR fragmentShadingRateFeatures = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR,
      .pipelineFragmentShadingRate = VK_TRUE,
      .primitiveFragmentShadingRate = VK_TRUE,
      .attachmentFragmentShadingRate = VK_TRUE,
  };

  auto addExtension = [&allDeviceExtensions, this, &createInfoNext](const char* name, void* features = nullptr) mutable -> void {
    if (!hasExtension(name, allDeviceExtensions)) {
      LLOGW("Unsupported mandatory extension `%s`\n", name);
      return;
    }
    enabledDeviceExtensionNames_.push_back(name);
    if (features) {
      std::launder(reinterpret_cast<VkBaseOutStructure*>(features))->pNext =
          std::launder(reinterpret_cast<VkBaseOutStructure*>(createInfoNext));
      createInfoNext = features;
    }
  };

  auto addOptionalExtension = [&allDeviceExtensions, this, &createInfoNext](
                                  const char* name, bool& enabled, void* features = nullptr) mutable -> bool {
    if (!hasExtension(name, allDeviceExtensions))
      return false;
    enabled = true;
    enabledDeviceExtensionNames_.push_back(name);
    if (features) {
      std::launder(reinterpret_cast<VkBaseOutStructure*>(features))->pNext =
          std::launder(reinterpret_cast<VkBaseOutStructure*>(createInfoNext));
      createInfoNext = features;
    }
    return true;
  };
  auto addOptionalExtensions = [&allDeviceExtensions, this, &createInfoNext](
                                   const char* name1, const char* name2, bool& enabled, void* features = nullptr) mutable {
    if (!hasExtension(name1, allDeviceExtensions) || !hasExtension(name2, allDeviceExtensions))
      return;
    enabled = true;
    enabledDeviceExtensionNames_.push_back(name1);
    enabledDeviceExtensionNames_.push_back(name2);
    if (features) {
      std::launder(reinterpret_cast<VkBaseOutStructure*>(features))->pNext =
          std::launder(reinterpret_cast<VkBaseOutStructure*>(createInfoNext));
      createInfoNext = features;
    }
  };

  if (config_.vulkanVersion < VulkanVersion_1_4) {
    addExtension(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME, nullptr);
    addExtension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME, &maintenance5Features);
    addExtension(VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME, &dynamicRenderingLocalReadFeatures);
    addOptionalExtension(VK_KHR_MAINTENANCE_6_EXTENSION_NAME, has_KHR_maintenance6_, &maintenance6Features); // Quest 3 does not support it
    if (!addOptionalExtension(VK_KHR_INDEX_TYPE_UINT8_EXTENSION_NAME, has_8BitIndices_, &indexTypeUint8Features)) {
      addOptionalExtension(VK_EXT_INDEX_TYPE_UINT8_EXTENSION_NAME, has_8BitIndices_, &indexTypeUint8Features);
    }
    addOptionalExtension(VK_EXT_HOST_IMAGE_COPY_EXTENSION_NAME, has_EXT_host_image_copy_, &hostImageCopyFeatures);
  } else {
    has_KHR_maintenance6_ = vkFeatures14_.maintenance6 == VK_TRUE; // promoted to core in Vulkan 1.4
    has_EXT_host_image_copy_ = vkFeatures14_.hostImageCopy == VK_TRUE; // promoted to core in Vulkan 1.4
  }
#if defined(LVK_WITH_TRACY)
  addOptionalExtension(VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME, has_KHR_calibrated_timestamps_, nullptr);
#endif
  addOptionalExtensions(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
                        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
                        has_KHR_acceleration_structure_,
                        &accelerationStructureFeatures);
  addOptionalExtension(VK_KHR_RAY_QUERY_EXTENSION_NAME, has_KHR_ray_query_, &rayQueryFeatures);
  if (vkComputeShaderDerivativesFeatures_.computeDerivativeGroupQuads || vkComputeShaderDerivativesFeatures_.computeDerivativeGroupLinear) {
    addOptionalExtension(
        VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME, has_KHR_compute_shader_derivatives_, &computeShaderDerivativesFeatures);
  }
  addOptionalExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME, has_KHR_cooperative_matrix_, &cooperativeMatrixFeatures);
  addOptionalExtension(VK_KHR_DEVICE_ADDRESS_COMMANDS_EXTENSION_NAME, has_KHR_device_address_commands_, &deviceAddressCommandsFeatures);
  if (has_KHR_acceleration_structure_ && has_KHR_device_address_commands_) {
    // opacity micromaps only be created with vkCreateAccelerationStructure2KHR()
    addOptionalExtension(VK_KHR_OPACITY_MICROMAP_EXTENSION_NAME, has_KHR_opacity_micromap_, &opacityMicromapFeatures);
  }
  // only ask for the feature bits the device reports, otherwise vkCreateDevice() fails
  if (vkTensorFeatures_.tensors) {
    addOptionalExtension(VK_ARM_TENSORS_EXTENSION_NAME, has_ARM_tensors_, &tensorFeatures);
  }
  // data graphs are dispatched on the graphics queue, so its queue family has to support them
  auto hasDataGraphQueue = [this]() -> bool {
    uint32_t numQueueFamilies = 0;
    vkGetPhysicalDeviceQueueFamilyProperties2(vkPhysicalDevice_, &numQueueFamilies, nullptr);
    std::vector<VkQueueFamilyProperties2> queueFamilies(numQueueFamilies, {.sType = VK_STRUCTURE_TYPE_QUEUE_FAMILY_PROPERTIES_2});
    vkGetPhysicalDeviceQueueFamilyProperties2(vkPhysicalDevice_, &numQueueFamilies, queueFamilies.data());
    const uint32_t idx = deviceQueues_.graphicsQueueFamilyIndex;
    return idx < numQueueFamilies && (queueFamilies[idx].queueFamilyProperties.queueFlags & VK_QUEUE_DATA_GRAPH_BIT_ARM);
  };
  if (has_ARM_tensors_ && vkDataGraphFeatures_.dataGraph && vkDataGraphFeatures_.dataGraphShaderModule && !hasDataGraphQueue()) {
    LLOGW("VK_ARM_data_graph: the graphics queue family does not support data graph dispatches\n");
  } else if (has_ARM_tensors_ && vkDataGraphFeatures_.dataGraph && vkDataGraphFeatures_.dataGraphShaderModule) {
    // data graphs consume tensors, and their pipelines are built through VK_KHR_deferred_host_operations
    bool hasDeferredHostOperations = has_KHR_acceleration_structure_;
    if (!hasDeferredHostOperations) {
      addOptionalExtension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, hasDeferredHostOperations);
    }
    if (hasDeferredHostOperations) {
      addOptionalExtension(VK_ARM_DATA_GRAPH_EXTENSION_NAME, has_ARM_data_graph_, &dataGraphFeatures);
    }
  }
  addOptionalExtension(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME, has_KHR_ray_tracing_pipeline_, &rayTracingFeatures);
  addOptionalExtension(
      VK_EXT_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME, has_EXT_ray_tracing_invocation_reorder, &rayTracingInvocationReorderFeatures);
  if (!addOptionalExtension(
          VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME, has_KHR_swapchain_maintenance1_, &swapchainMaintenance1Features)) {
    addOptionalExtension(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME, has_KHR_swapchain_maintenance1_, &swapchainMaintenance1Features);
  }
  addOptionalExtension(VK_EXT_HDR_METADATA_EXTENSION_NAME, has_EXT_hdr_metadata_);
  if (!addOptionalExtension(VK_KHR_DEVICE_FAULT_EXTENSION_NAME, has_EXT_device_fault_, &deviceFaultFeatures)) {
    addOptionalExtension(VK_EXT_DEVICE_FAULT_EXTENSION_NAME, has_EXT_device_fault_, &deviceFaultFeatures);
  }
  addOptionalExtension(VK_EXT_SHADER_TILE_IMAGE_EXTENSION_NAME, has_EXT_shader_tile_image, &shaderTileImageFeatures);
  addOptionalExtension(VK_EXT_MESH_SHADER_EXTENSION_NAME, has_EXT_mesh_shader_, &meshShaderFeatures);
  // VUID-VkDeviceCreateInfo-fragmentDensityMap-04481/04482/04483: the FSR is mutually exclusive with FDM, so enable only one of them
  if (!config_.enableFragmentShadingRate ||
      !addOptionalExtension(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME, has_KHR_fragment_shading_rate_, &fragmentShadingRateFeatures)) {
    addOptionalExtension(VK_EXT_FRAGMENT_DENSITY_MAP_EXTENSION_NAME, has_EXT_fragment_density_map_, &fragmentDensityMapFeatures);
    addOptionalExtension(VK_EXT_FRAGMENT_DENSITY_MAP_2_EXTENSION_NAME, has_EXT_fragment_density_map2_, &fragmentDensityMap2Features);
  }
  addOptionalExtension(VK_EXT_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_EXTENSION_NAME,
                       has_EXT_dynamic_rendering_unused_attachments_,
                       &dynamicRenderingUnusedAttachmentsFeatures);
  addOptionalExtension(VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME, has_EXT_provoking_vertex_, &provokingVertexFeatures);
  addOptionalExtension(
      VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME, has_EXT_shader_replicated_composites_, &shaderReplicatedCompositesFeatures);
  addOptionalExtension(
      VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME, has_EXT_fragment_shader_interlock_, &fragmentShaderInterlockFeatures);
  addOptionalExtension(VK_KHR_SHARED_PRESENTABLE_IMAGE_EXTENSION_NAME, has_KHR_shared_presentable_image_);
  addOptionalExtension(
      VK_KHR_PRESENT_MODE_FIFO_LATEST_READY_EXTENSION_NAME, has_KHR_present_mode_fifo_latest_ready_, &presentModeLatestReadyFeatures);

  if (has_EXT_host_image_copy_) {
    // query VK_EXT_host_image_copy properties (copy dst layouts + memory-type requirements)
    VkPhysicalDeviceHostImageCopyProperties props = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_HOST_IMAGE_COPY_PROPERTIES,
    };
    VkPhysicalDeviceProperties2 props2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &props,
    };
    vkGetPhysicalDeviceProperties2(vkPhysicalDevice_, &props2);
    std::vector<VkImageLayout> dstLayouts(props.copyDstLayoutCount);
    props.copySrcLayoutCount = 0;
    props.pCopyDstLayouts = dstLayouts.data();
    vkGetPhysicalDeviceProperties2(vkPhysicalDevice_, &props2);

    // imageData2D() copies into whichever layout the uploaded image can use
    hostImageCopyToShaderReadOnly_ =
        std::find(dstLayouts.begin(), dstLayouts.end(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) != dstLayouts.end();
    hostImageCopyToGeneral_ = std::find(dstLayouts.begin(), dstLayouts.end(), VK_IMAGE_LAYOUT_GENERAL) != dstLayouts.end();
    hostImageCopyIdenticalMemoryTypeRequirements_ = props.identicalMemoryTypeRequirements == VK_TRUE;

    // memory types and heaps, used to check whether HOST_TRANSFER keeps an image in VRAM
    VkPhysicalDeviceMemoryProperties2 memProps2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
    vkGetPhysicalDeviceMemoryProperties2(vkPhysicalDevice_, &memProps2);
    memoryProperties_ = memProps2.memoryProperties;

    LLOGD("VK_EXT_host_image_copy: enabled (identicalMemoryTypeRequirements: %s, SHADER_READ_ONLY_OPTIMAL: %s)\n",
          hostImageCopyIdenticalMemoryTypeRequirements_ ? "true" : "false",
          hostImageCopyToShaderReadOnly_ ? "true" : "false");
  }

  if (has_KHR_fragment_shading_rate_) {
    uint32_t numRates = 0;
    VK_ASSERT(vkGetPhysicalDeviceFragmentShadingRatesKHR(vkPhysicalDevice_, &numRates, nullptr));
    std::vector<VkPhysicalDeviceFragmentShadingRateKHR> rates(
        numRates, VkPhysicalDeviceFragmentShadingRateKHR{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_KHR});
    VK_ASSERT(vkGetPhysicalDeviceFragmentShadingRatesKHR(vkPhysicalDevice_, &numRates, rates.data()));
    // `sampleCounts` is dropped here - the number of samples belongs to the pipeline, not to the fragment size
    fragmentShadingRates_.reserve(numRates);
    for (const VkPhysicalDeviceFragmentShadingRateKHR& rate : rates) {
      fragmentShadingRates_.push_back({.width = rate.fragmentSize.width, .height = rate.fragmentSize.height, .depth = 1});
    }
  }

  // check extensions
  {
    std::string missingExtensions;
    for (const char* ext : enabledDeviceExtensionNames_) {
      if (!hasExtension(ext, allDeviceExtensions))
        missingExtensions += "\n   " + std::string(ext);
    }
    if (!missingExtensions.empty()) {
      MINILOG_LOG_PROC(minilog::FatalError, "Missing Vulkan device extensions: %s\n", missingExtensions.c_str());
      assert(false);
      return Result(Result::Code::RuntimeError);
    }
  }

  // check features
  {
    std::string missingFeatures;
#define CHECK_VULKAN_FEATURE(reqFeatures, availFeatures, feature, version)     \
  if ((reqFeatures.feature == VK_TRUE) && (availFeatures.feature == VK_FALSE)) \
    missingFeatures.append("\n   " version " ." #feature);
#define CHECK_FEATURE_1_0(feature) CHECK_VULKAN_FEATURE(deviceFeatures10, vkFeatures10_.features, feature, "1.0 ");
    CHECK_FEATURE_1_0(robustBufferAccess);
    CHECK_FEATURE_1_0(fullDrawIndexUint32);
    CHECK_FEATURE_1_0(imageCubeArray);
    CHECK_FEATURE_1_0(independentBlend);
    CHECK_FEATURE_1_0(geometryShader);
    CHECK_FEATURE_1_0(tessellationShader);
    CHECK_FEATURE_1_0(sampleRateShading);
    CHECK_FEATURE_1_0(dualSrcBlend);
    CHECK_FEATURE_1_0(logicOp);
    CHECK_FEATURE_1_0(multiDrawIndirect);
    CHECK_FEATURE_1_0(drawIndirectFirstInstance);
    CHECK_FEATURE_1_0(depthClamp);
    CHECK_FEATURE_1_0(depthBiasClamp);
    CHECK_FEATURE_1_0(fillModeNonSolid);
    CHECK_FEATURE_1_0(depthBounds);
    CHECK_FEATURE_1_0(wideLines);
    CHECK_FEATURE_1_0(largePoints);
    CHECK_FEATURE_1_0(alphaToOne);
    CHECK_FEATURE_1_0(multiViewport);
    CHECK_FEATURE_1_0(samplerAnisotropy);
    CHECK_FEATURE_1_0(textureCompressionETC2);
    CHECK_FEATURE_1_0(textureCompressionASTC_LDR);
    CHECK_FEATURE_1_0(textureCompressionBC);
    CHECK_FEATURE_1_0(occlusionQueryPrecise);
    CHECK_FEATURE_1_0(pipelineStatisticsQuery);
    CHECK_FEATURE_1_0(vertexPipelineStoresAndAtomics);
    CHECK_FEATURE_1_0(fragmentStoresAndAtomics);
    CHECK_FEATURE_1_0(shaderTessellationAndGeometryPointSize);
    CHECK_FEATURE_1_0(shaderImageGatherExtended);
    CHECK_FEATURE_1_0(shaderStorageImageExtendedFormats);
    CHECK_FEATURE_1_0(shaderStorageImageMultisample);
    CHECK_FEATURE_1_0(shaderStorageImageReadWithoutFormat);
    CHECK_FEATURE_1_0(shaderStorageImageWriteWithoutFormat);
    CHECK_FEATURE_1_0(shaderUniformBufferArrayDynamicIndexing);
    CHECK_FEATURE_1_0(shaderSampledImageArrayDynamicIndexing);
    CHECK_FEATURE_1_0(shaderStorageBufferArrayDynamicIndexing);
    CHECK_FEATURE_1_0(shaderStorageImageArrayDynamicIndexing);
    CHECK_FEATURE_1_0(shaderClipDistance);
    CHECK_FEATURE_1_0(shaderCullDistance);
    CHECK_FEATURE_1_0(shaderFloat64);
    CHECK_FEATURE_1_0(shaderInt64);
    CHECK_FEATURE_1_0(shaderInt16);
    CHECK_FEATURE_1_0(shaderResourceResidency);
    CHECK_FEATURE_1_0(shaderResourceMinLod);
    CHECK_FEATURE_1_0(sparseBinding);
    CHECK_FEATURE_1_0(sparseResidencyBuffer);
    CHECK_FEATURE_1_0(sparseResidencyImage2D);
    CHECK_FEATURE_1_0(sparseResidencyImage3D);
    CHECK_FEATURE_1_0(sparseResidency2Samples);
    CHECK_FEATURE_1_0(sparseResidency4Samples);
    CHECK_FEATURE_1_0(sparseResidency8Samples);
    CHECK_FEATURE_1_0(sparseResidency16Samples);
    CHECK_FEATURE_1_0(sparseResidencyAliased);
    CHECK_FEATURE_1_0(variableMultisampleRate);
    CHECK_FEATURE_1_0(inheritedQueries);
#undef CHECK_FEATURE_1_0
#define CHECK_FEATURE_1_1(feature) CHECK_VULKAN_FEATURE(deviceFeatures11, vkFeatures11_, feature, "1.1 ");
    CHECK_FEATURE_1_1(storageBuffer16BitAccess);
    CHECK_FEATURE_1_1(uniformAndStorageBuffer16BitAccess);
    CHECK_FEATURE_1_1(storagePushConstant16);
    CHECK_FEATURE_1_1(storageInputOutput16);
    CHECK_FEATURE_1_1(multiview);
    CHECK_FEATURE_1_1(multiviewGeometryShader);
    CHECK_FEATURE_1_1(multiviewTessellationShader);
    CHECK_FEATURE_1_1(variablePointersStorageBuffer);
    CHECK_FEATURE_1_1(variablePointers);
    CHECK_FEATURE_1_1(protectedMemory);
    CHECK_FEATURE_1_1(samplerYcbcrConversion);
    CHECK_FEATURE_1_1(shaderDrawParameters);
#undef CHECK_FEATURE_1_1
#define CHECK_FEATURE_1_2(feature) CHECK_VULKAN_FEATURE(deviceFeatures12, vkFeatures12_, feature, "1.2 ");
    CHECK_FEATURE_1_2(samplerMirrorClampToEdge);
    CHECK_FEATURE_1_2(drawIndirectCount);
    CHECK_FEATURE_1_2(storageBuffer8BitAccess);
    CHECK_FEATURE_1_2(uniformAndStorageBuffer8BitAccess);
    CHECK_FEATURE_1_2(storagePushConstant8);
    CHECK_FEATURE_1_2(shaderBufferInt64Atomics);
    CHECK_FEATURE_1_2(shaderSharedInt64Atomics);
    CHECK_FEATURE_1_2(shaderFloat16);
    CHECK_FEATURE_1_2(shaderInt8);
    CHECK_FEATURE_1_2(descriptorIndexing);
    CHECK_FEATURE_1_2(shaderInputAttachmentArrayDynamicIndexing);
    CHECK_FEATURE_1_2(shaderUniformTexelBufferArrayDynamicIndexing);
    CHECK_FEATURE_1_2(shaderStorageTexelBufferArrayDynamicIndexing);
    CHECK_FEATURE_1_2(shaderUniformBufferArrayNonUniformIndexing);
    CHECK_FEATURE_1_2(shaderSampledImageArrayNonUniformIndexing);
    CHECK_FEATURE_1_2(shaderStorageBufferArrayNonUniformIndexing);
    CHECK_FEATURE_1_2(shaderStorageImageArrayNonUniformIndexing);
    CHECK_FEATURE_1_2(shaderInputAttachmentArrayNonUniformIndexing);
    CHECK_FEATURE_1_2(shaderUniformTexelBufferArrayNonUniformIndexing);
    CHECK_FEATURE_1_2(shaderStorageTexelBufferArrayNonUniformIndexing);
    CHECK_FEATURE_1_2(descriptorBindingUniformBufferUpdateAfterBind);
    CHECK_FEATURE_1_2(descriptorBindingSampledImageUpdateAfterBind);
    CHECK_FEATURE_1_2(descriptorBindingStorageImageUpdateAfterBind);
    CHECK_FEATURE_1_2(descriptorBindingStorageBufferUpdateAfterBind);
    CHECK_FEATURE_1_2(descriptorBindingUniformTexelBufferUpdateAfterBind);
    CHECK_FEATURE_1_2(descriptorBindingStorageTexelBufferUpdateAfterBind);
    CHECK_FEATURE_1_2(descriptorBindingUpdateUnusedWhilePending);
    CHECK_FEATURE_1_2(descriptorBindingPartiallyBound);
    CHECK_FEATURE_1_2(descriptorBindingVariableDescriptorCount);
    CHECK_FEATURE_1_2(runtimeDescriptorArray);
    CHECK_FEATURE_1_2(samplerFilterMinmax);
    CHECK_FEATURE_1_2(scalarBlockLayout);
    CHECK_FEATURE_1_2(imagelessFramebuffer);
    CHECK_FEATURE_1_2(uniformBufferStandardLayout);
    CHECK_FEATURE_1_2(shaderSubgroupExtendedTypes);
    CHECK_FEATURE_1_2(separateDepthStencilLayouts);
    CHECK_FEATURE_1_2(hostQueryReset);
    CHECK_FEATURE_1_2(timelineSemaphore);
    CHECK_FEATURE_1_2(bufferDeviceAddress);
    CHECK_FEATURE_1_2(bufferDeviceAddressCaptureReplay);
    CHECK_FEATURE_1_2(bufferDeviceAddressMultiDevice);
    CHECK_FEATURE_1_2(vulkanMemoryModel);
    CHECK_FEATURE_1_2(vulkanMemoryModelDeviceScope);
    CHECK_FEATURE_1_2(vulkanMemoryModelAvailabilityVisibilityChains);
    CHECK_FEATURE_1_2(shaderOutputViewportIndex);
    CHECK_FEATURE_1_2(shaderOutputLayer);
    CHECK_FEATURE_1_2(subgroupBroadcastDynamicId);
#undef CHECK_FEATURE_1_2
#define CHECK_FEATURE_1_3(feature) CHECK_VULKAN_FEATURE(deviceFeatures13, vkFeatures13_, feature, "1.3 ");
    CHECK_FEATURE_1_3(robustImageAccess);
    CHECK_FEATURE_1_3(inlineUniformBlock);
    CHECK_FEATURE_1_3(descriptorBindingInlineUniformBlockUpdateAfterBind);
    CHECK_FEATURE_1_3(pipelineCreationCacheControl);
    CHECK_FEATURE_1_3(privateData);
    CHECK_FEATURE_1_3(shaderDemoteToHelperInvocation);
    CHECK_FEATURE_1_3(shaderTerminateInvocation);
    CHECK_FEATURE_1_3(subgroupSizeControl);
    CHECK_FEATURE_1_3(computeFullSubgroups);
    CHECK_FEATURE_1_3(synchronization2);
    CHECK_FEATURE_1_3(textureCompressionASTC_HDR);
    CHECK_FEATURE_1_3(shaderZeroInitializeWorkgroupMemory);
    CHECK_FEATURE_1_3(dynamicRendering);
    CHECK_FEATURE_1_3(shaderIntegerDotProduct);
    CHECK_FEATURE_1_3(maintenance4);
#undef CHECK_FEATURE_1_3
    if (!missingFeatures.empty()) {
      MINILOG_LOG_PROC(minilog::FatalError, "Missing Vulkan features: %s\n", missingFeatures.c_str());
      assert(false);
      return Result(Result::Code::RuntimeError);
    }
  }

  const VkDeviceCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = createInfoNext,
      .queueCreateInfoCount = numQueues,
      .pQueueCreateInfos = ciQueue,
      .enabledExtensionCount = (uint32_t)enabledDeviceExtensionNames_.size(),
      .ppEnabledExtensionNames = enabledDeviceExtensionNames_.data(),
      .pEnabledFeatures = &deviceFeatures10,
  };
  if (workaround_noMaintenance5_) {
    // Quest 3 / Adreno 740 driver bug (Vulkan 1.3.295): the first vkCreateDevice call in a process
    // fails with VK_ERROR_FEATURE_NOT_PRESENT when requesting non-trivial features. A prior minimal
    // vkCreateDevice + vkDestroyDevice "warms up" the driver so the real call below succeeds.
    const float qprio = 1.0f;
    const VkDeviceQueueCreateInfo qInfo = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                           .queueFamilyIndex = deviceQueues_.graphicsQueueFamilyIndex,
                                           .queueCount = 1,
                                           .pQueuePriorities = &qprio};
    const VkDeviceCreateInfo warmupCi = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qInfo};
    VkDevice warmupDev = VK_NULL_HANDLE;
    vkCreateDevice(vkPhysicalDevice_, &warmupCi, nullptr, &warmupDev);
    if (warmupDev) {
      vkDestroyDevice(warmupDev, nullptr);
    }
  }
  VK_ASSERT_RETURN(vkCreateDevice(vkPhysicalDevice_, &ci, nullptr, &vkDevice_));

  volkLoadDevice(vkDevice_);

  // promoted to Vulkan 1.4
  if (!vkTransitionImageLayout)
    vkTransitionImageLayout = vkTransitionImageLayoutEXT;
  if (!vkCopyMemoryToImage)
    vkCopyMemoryToImage = vkCopyMemoryToImageEXT;
  if (!vkCmdPushDescriptorSet)
    vkCmdPushDescriptorSet = vkCmdPushDescriptorSetKHR;
  if (!vkCmdBindIndexBuffer2)
    vkCmdBindIndexBuffer2 = vkCmdBindIndexBuffer2KHR;
  if (!vkReleaseSwapchainImagesKHR)
    vkReleaseSwapchainImagesKHR = vkReleaseSwapchainImagesEXT;

  vkGetDeviceQueue(vkDevice_, deviceQueues_.graphicsQueueFamilyIndex, 0, &deviceQueues_.graphicsQueue);
  vkGetDeviceQueue(vkDevice_, deviceQueues_.computeQueueFamilyIndex, 0, &deviceQueues_.computeQueue);

  VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_DEVICE, (uint64_t)vkDevice_, "Device: VulkanContext::vkDevice_"));

  immediate_ = std::make_unique<lvk::VulkanImmediateCommands>(
      vkDevice_, deviceQueues_.graphicsQueueFamilyIndex, has_EXT_device_fault_, "VulkanContext::immediate_");

  if (deviceQueues_.computeQueueFamilyIndex != DeviceQueues::INVALID &&
      deviceQueues_.computeQueueFamilyIndex != deviceQueues_.graphicsQueueFamilyIndex) {
    immediateCompute_ = std::make_unique<lvk::VulkanImmediateCommands>(
        vkDevice_, deviceQueues_.computeQueueFamilyIndex, has_EXT_device_fault_, "VulkanContext::immediateCompute_");
  }

  // create Vulkan pipeline cache
  {
    const VkPipelineCacheCreateInfo ci = {
        VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        nullptr,
        VkPipelineCacheCreateFlags(0),
        config_.pipelineCacheDataSize,
        config_.pipelineCacheData,
    };
    vkCreatePipelineCache(vkDevice_, &ci, nullptr, &pipelineCache_);
  }

  if (LVK_VULKAN_USE_VMA) {
    pimpl_->vma_ = lvk::createVmaAllocator(
        vkPhysicalDevice_, vkDevice_, vkInstance_, apiVersion > VK_API_VERSION_1_3 ? VK_API_VERSION_1_3 : apiVersion);
    LVK_ASSERT(pimpl_->vma_ != VK_NULL_HANDLE);
  }

  stagingDevice_ = std::make_unique<lvk::VulkanStagingDevice>(*this);

  // default texture
  {
    const uint32_t pixel = 0xFF000000;
    Result result;
    dummyTexture_ = this->createTexture(
                            {
                                .format = lvk::Format_RGBA_UN8,
                                .dimensions = {1, 1, 1},
                                .usage = TextureUsageBits_Sampled | TextureUsageBits_Storage,
                                .data = &pixel,
                            },
                            "Dummy 1x1 (black)",
                            &result)
                        .release();
    if (!LVK_VERIFY(result.isOk())) {
      return result;
    }
    LVK_ASSERT(texturesPool_.numObjects() == 1);
  }

  // default sampler
  LVK_ASSERT(samplersPool_.numObjects() == 0);
  createSampler(
      {
          .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
          .pNext = nullptr,
          .flags = 0,
          .magFilter = VK_FILTER_LINEAR,
          .minFilter = VK_FILTER_LINEAR,
          .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
          .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
          .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
          .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
          .mipLodBias = 0.0f,
          .anisotropyEnable = VK_FALSE,
          .maxAnisotropy = 0.0f,
          .compareEnable = VK_FALSE,
          .compareOp = VK_COMPARE_OP_ALWAYS,
          .minLod = 0.0f,
          .maxLod = static_cast<float>(LVK_MAX_MIP_LEVELS - 1),
          .borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
          .unnormalizedCoordinates = VK_FALSE,
      },
      nullptr,
      Format_Invalid,
      "Sampler: default");

  querySurfaceCapabilities();

#if defined(LVK_WITH_TRACY_GPU)
  std::vector<VkTimeDomainEXT> timeDomains;

  if (has_KHR_calibrated_timestamps_) {
    uint32_t numTimeDomains = 0;
    VK_ASSERT(vkGetPhysicalDeviceCalibrateableTimeDomainsKHR(vkPhysicalDevice_, &numTimeDomains, nullptr));
    timeDomains.resize(numTimeDomains);
    VK_ASSERT(vkGetPhysicalDeviceCalibrateableTimeDomainsKHR(vkPhysicalDevice_, &numTimeDomains, timeDomains.data()));
  }

  const bool hasHostQuery = vkFeatures12_.hostQueryReset && [&timeDomains]() -> bool {
    for (VkTimeDomainEXT domain : timeDomains)
      if (domain == VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_KHR || domain == VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_KHR)
        return true;
    return false;
  }();

  if (hasHostQuery) {
    pimpl_->tracyVkCtx_ = TracyVkContextHostCalibrated(
        vkPhysicalDevice_, vkDevice_, vkResetQueryPool, vkGetPhysicalDeviceCalibrateableTimeDomainsKHR, vkGetCalibratedTimestampsKHR);
  } else {
    const VkCommandPoolCreateInfo ciCommandPool = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = deviceQueues_.graphicsQueueFamilyIndex,
    };
    VK_ASSERT(vkCreateCommandPool(vkDevice_, &ciCommandPool, nullptr, &pimpl_->tracyCommandPool_));
    VK_ASSERT(lvk::setDebugObjectName(
        vkDevice_, VK_OBJECT_TYPE_COMMAND_POOL, (uint64_t)pimpl_->tracyCommandPool_, "Command Pool: VulkanContextImpl::tracyCommandPool_"));
    const VkCommandBufferAllocateInfo aiCommandBuffer = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pimpl_->tracyCommandPool_,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_ASSERT(vkAllocateCommandBuffers(vkDevice_, &aiCommandBuffer, &pimpl_->tracyCommandBuffer_));
    if (has_KHR_calibrated_timestamps_) {
      pimpl_->tracyVkCtx_ = TracyVkContextCalibrated(vkPhysicalDevice_,
                                                     vkDevice_,
                                                     deviceQueues_.graphicsQueue,
                                                     pimpl_->tracyCommandBuffer_,
                                                     vkGetPhysicalDeviceCalibrateableTimeDomainsKHR,
                                                     vkGetCalibratedTimestampsKHR);
    } else {
      pimpl_->tracyVkCtx_ = TracyVkContext(vkPhysicalDevice_, vkDevice_, deviceQueues_.graphicsQueue, pimpl_->tracyCommandBuffer_);
    }
  }
  LVK_ASSERT(pimpl_->tracyVkCtx_);
#endif // LVK_WITH_TRACY_GPU

  // add one empty dset
  DSets_.push_back({});

  // create one separate DSL for input attachments
  {
    VkDescriptorSetLayoutBinding bindings[LVK_MAX_COLOR_ATTACHMENTS];
    for (uint32_t i = 0; i != LVK_ARRAY_NUM_ELEMENTS(bindings); i++) {
      bindings[i] = lvk::getDSLBinding(i, VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, 1, VK_SHADER_STAGE_FRAGMENT_BIT);
    };
    const VkPhysicalDeviceLimits& limits = this->getVkPhysicalDeviceProperties().limits;
    const VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        .bindingCount = std::min((uint32_t)LVK_MAX_COLOR_ATTACHMENTS, limits.maxPerStageDescriptorInputAttachments),
        .pBindings = bindings,
    };
    VK_ASSERT(vkCreateDescriptorSetLayout(vkDevice_, &dslci, nullptr, &dslInputAttachments_));
    VK_ASSERT(lvk::setDebugObjectName(vkDevice_,
                                      VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT,
                                      (uint64_t)dslInputAttachments_,
                                      "Descriptor Set Layout: VulkanContext::dslInputAttachments_"));
  }
  return Result();
}

lvk::Result lvk::VulkanContext::initSwapchain(uint32_t width, uint32_t height) {
  if (!vkDevice_ || !immediate_) {
    LLOGW("Call initContext() first");
    return Result(Result::Code::RuntimeError, "Call initContext() first");
  }

  if (swapchain_) {
    // destroy the old swapchain first
    VK_ASSERT(vkDeviceWaitIdle(vkDevice_));
    // the guard fence belongs to the swapchain we are about to destroy
    immediate_->setLastPresentSemaphore(VK_NULL_HANDLE, VK_NULL_HANDLE);
    // so does a pending acquire semaphore: drop it, otherwise the next submit() would wait on a destroyed semaphore
    immediate_->waitSemaphore_.semaphore = VK_NULL_HANDLE;
    swapchain_ = nullptr;
  }

  if (!width || !height) {
    return Result(Result::Code::ArgumentOutOfRange, "Width and Height cannot be 0");
  }

  swapchain_ = std::make_unique<lvk::VulkanSwapchain>(*this, width, height);

  return swapchain_ ? Result() : Result(Result::Code::RuntimeError, "Failed to create swapchain");
}

lvk::Result lvk::VulkanContext::recreateSurface(void* window, void* display, uint32_t width, uint32_t height) {
  if (!vkDevice_ || !immediate_) {
    LLOGW("Call initContext() first");
    return Result(Result::Code::RuntimeError, "Call initContext() first");
  }

  VK_ASSERT(vkDeviceWaitIdle(vkDevice_));

  if (swapchain_) {
    // the guard fence and any pending acquire belong to the swapchain that is going away
    immediate_->setLastPresentSemaphore(VK_NULL_HANDLE, VK_NULL_HANDLE);
    immediate_->waitSemaphore_.semaphore = VK_NULL_HANDLE;
    swapchain_ = nullptr;
  }

  // the swapchain is gone, so the surface it was created from can go too
  vkDestroySurfaceKHR(vkInstance_, vkSurface_, nullptr);
  vkSurface_ = VK_NULL_HANDLE;

  createSurface(window, display);

  return initSwapchain(width, height);
}

lvk::Result lvk::VulkanContext::growDescriptorPool(VulkanContext::DescriptorSet& dset,
                                                   uint32_t maxTextures,
                                                   uint32_t maxSamplers,
                                                   uint32_t maxAccelStructs) {
  if (maxTextures == dset.maxTextures && maxSamplers == dset.maxSamplers && maxAccelStructs == dset.maxAccelStructs &&
      !awaitingNewImmutableSamplers_) {
    return Result();
  }

  dset.maxTextures = maxTextures;
  dset.maxSamplers = maxSamplers;
  dset.maxAccelStructs = maxAccelStructs;

#if LVK_VULKAN_PRINT_COMMANDS
  LLOGL("growDescriptorPool(%u, %u)\n", maxTextures, maxSamplers);
#endif // LVK_VULKAN_PRINT_COMMANDS

  if (!LVK_VERIFY(maxTextures <= vkPhysicalDeviceVulkan12Properties_.maxDescriptorSetUpdateAfterBindSampledImages)) {
    LLOGW("Max Textures exceeded: %u (max %u)",
          maxTextures,
          vkPhysicalDeviceVulkan12Properties_.maxDescriptorSetUpdateAfterBindSampledImages);
  }

  if (!LVK_VERIFY(maxSamplers <= vkPhysicalDeviceVulkan12Properties_.maxDescriptorSetUpdateAfterBindSamplers)) {
    LLOGW("Max Samplers exceeded %u (max %u)", maxSamplers, vkPhysicalDeviceVulkan12Properties_.maxDescriptorSetUpdateAfterBindSamplers);
  }

  if (dset.vkDSL != VK_NULL_HANDLE) {
    deferredTask(
        std::packaged_task<void()>([device = vkDevice_, dsl = dset.vkDSL]() { vkDestroyDescriptorSetLayout(device, dsl, nullptr); }));
  }
  if (dset.vkDPool != VK_NULL_HANDLE) {
    deferredTask(std::packaged_task<void()>([device = vkDevice_, dp = dset.vkDPool]() { vkDestroyDescriptorPool(device, dp, nullptr); }));
  }

  VkSampler firstYcbcrSampler = VK_NULL_HANDLE;

  // check if we have any YUV images
  for (const VulkanImage& img : texturesPool_.objects_) {
    // multisampled images cannot be directly accessed from shaders
    const bool isTextureAvailable = (img.vkSamples_ & VK_SAMPLE_COUNT_1_BIT) == VK_SAMPLE_COUNT_1_BIT;
    const bool isYUVImage = isTextureAvailable && img.isSampledImage() && lvk::getNumImagePlanes(img.vkImageFormat_) > 1;
    if (isYUVImage) {
      // find the first Ycbcr sampler and use it as a dummy
      // (https://docs.vulkan.org/spec/latest/chapters/descriptorsets.html#VUID-VkDescriptorSetLayoutBinding-descriptorType-12200)
      firstYcbcrSampler = getOrCreateYcbcrSampler(vkFormatToFormat(img.vkImageFormat_));
      break;
    }
  }

  std::vector<VkSampler> immutableSamplers;
  const VkSampler* immutableSamplersData = nullptr;

  if (firstYcbcrSampler) {
    if (workaround_noYcbcrSamplerArray_) {
      // Adreno 840: single descriptor slot - use the active YUV texture's format sampler
      const uint32_t idx = pimpl_->workaround_activeYuvTextureIndex_;
      const bool isValidYuv = idx < texturesPool_.objects_.size() && lvk::getNumImagePlanes(texturesPool_.objects_[idx].vkImageFormat_) > 1;
      immutableSamplers.push_back(isValidYuv ? getOrCreateYcbcrSampler(vkFormatToFormat(texturesPool_.objects_[idx].vkImageFormat_))
                                             : firstYcbcrSampler);
    } else {
      immutableSamplers.resize(maxTextures, firstYcbcrSampler);
      for (size_t i = 0; i != texturesPool_.objects_.size(); i++) {
        const VulkanImage& img = texturesPool_.objects_[i];
        // multisampled images cannot be directly accessed from shaders
        const bool isTextureAvailable = (img.vkSamples_ & VK_SAMPLE_COUNT_1_BIT) == VK_SAMPLE_COUNT_1_BIT;
        const bool isYUVImage = isTextureAvailable && img.isSampledImage() && lvk::getNumImagePlanes(img.vkImageFormat_) > 1;
        immutableSamplers[i] = isYUVImage ? getOrCreateYcbcrSampler(vkFormatToFormat(img.vkImageFormat_)) : firstYcbcrSampler;
      }
    }
    immutableSamplersData = immutableSamplers.data();
  }

  // create default descriptor set layout which is going to be shared by graphics pipelines
  VkShaderStageFlags stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
                                  VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
  if (has_EXT_mesh_shader_) {
    stageFlags |= VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT;
  }
  if (has_KHR_ray_tracing_pipeline_) {
    stageFlags |= (VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_ANY_HIT_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR |
                   VK_SHADER_STAGE_MISS_BIT_KHR | VK_SHADER_STAGE_INTERSECTION_BIT_KHR | VK_SHADER_STAGE_CALLABLE_BIT_KHR);
  }
  const VkDescriptorSetLayoutBinding bindings[kBinding_NumBindings] = {
      lvk::getDSLBinding(kBinding_Textures, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, maxTextures, stageFlags),
      lvk::getDSLBinding(kBinding_Samplers, VK_DESCRIPTOR_TYPE_SAMPLER, maxSamplers, stageFlags),
      lvk::getDSLBinding(kBinding_StorageImages, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxTextures, stageFlags),
      lvk::getDSLBinding(kBinding_YUVImages,
                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                         (uint32_t)immutableSamplers.size() ? (workaround_noYcbcrSamplerArray_ ? 1u : maxTextures) : 0,
                         stageFlags,
                         immutableSamplersData),
      lvk::getDSLBinding(kBinding_AccelerationStructures, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, maxAccelStructs, stageFlags),
  };
  const uint32_t flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                         VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
  VkDescriptorBindingFlags bindingFlags[kBinding_NumBindings];
  for (int i = 0; i < kBinding_NumBindings; ++i) {
    bindingFlags[i] = flags;
  }
  const VkDescriptorSetLayoutBindingFlagsCreateInfo setLayoutBindingFlagsCI = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO_EXT,
      .bindingCount = uint32_t(has_KHR_acceleration_structure_ ? kBinding_NumBindings : kBinding_NumBindings - 1),
      .pBindingFlags = bindingFlags,
  };
  const VkDescriptorSetLayoutCreateInfo dslci = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .pNext = &setLayoutBindingFlagsCI,
      .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT_EXT,
      .bindingCount = uint32_t(has_KHR_acceleration_structure_ ? kBinding_NumBindings : kBinding_NumBindings - 1),
      .pBindings = bindings,
  };
  VK_ASSERT(vkCreateDescriptorSetLayout(vkDevice_, &dslci, nullptr, &dset.vkDSL));
  VK_ASSERT(lvk::setDebugObjectName(
      vkDevice_, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, (uint64_t)dset.vkDSL, "Descriptor Set Layout: VulkanContext::vkDSL"));

  {
    // create default descriptor pool and allocate 1 descriptor set
    VkDescriptorPoolSize poolSizes[kBinding_NumBindings] = {
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, maxTextures},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_SAMPLER, maxSamplers},
        VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, maxTextures},
    };
    uint32_t numPoolSizes = 3;
    if (!immutableSamplers.empty()) {
      // a combined image sampler of a multi-planar YCbCr format may consume several descriptors (at most 3, one per plane)
      const uint32_t maxCombinedImageSamplerDescriptorCount =
          config_.vulkanVersion >= VulkanVersion_1_4 ? vkPhysicalDeviceVulkan14Properties_.maxCombinedImageSamplerDescriptorCount
          : has_KHR_maintenance6_                    ? vkMaintenance6Properties_.maxCombinedImageSamplerDescriptorCount
                                                     : 3u;
      poolSizes[numPoolSizes++] = VkDescriptorPoolSize{
          VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          maxCombinedImageSamplerDescriptorCount * (workaround_noYcbcrSamplerArray_ ? 1u : maxTextures),
      };
    }
    if (has_KHR_acceleration_structure_) {
      poolSizes[numPoolSizes++] = VkDescriptorPoolSize{VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, maxAccelStructs};
    }
    LVK_ASSERT(numPoolSizes <= kBinding_NumBindings);
    const VkDescriptorPoolCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT,
        .maxSets = 1,
        .poolSizeCount = numPoolSizes,
        .pPoolSizes = poolSizes,
    };
    VK_ASSERT_RETURN(vkCreateDescriptorPool(vkDevice_, &ci, nullptr, &dset.vkDPool));
    const VkDescriptorSetAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dset.vkDPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &dset.vkDSL,
    };
    VK_ASSERT_RETURN(vkAllocateDescriptorSets(vkDevice_, &ai, &dset.vkDSet));
  }

  awaitingNewImmutableSamplers_ = false;

  return Result();
}

lvk::BufferHandle lvk::VulkanContext::createBuffer(VkDeviceSize bufferSize,
                                                   VkBufferUsageFlags usageFlags,
                                                   VkMemoryPropertyFlags memFlags,
                                                   lvk::Result* outResult,
                                                   const char* debugName) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_CREATE);

  LVK_ASSERT(bufferSize > 0);

#define ENSURE_BUFFER_SIZE(flag, maxSize)                                                             \
  if (usageFlags & flag) {                                                                            \
    if (!LVK_VERIFY(bufferSize <= maxSize)) {                                                         \
      Result::setResult(outResult, Result(Result::Code::RuntimeError, "Buffer size exceeded" #flag)); \
      return {};                                                                                      \
    }                                                                                                 \
  }

  const VkPhysicalDeviceLimits& limits = getVkPhysicalDeviceProperties().limits;

  ENSURE_BUFFER_SIZE(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, limits.maxUniformBufferRange);
  ENSURE_BUFFER_SIZE(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, limits.maxStorageBufferRange);
  // any buffer
  ENSURE_BUFFER_SIZE(VK_BUFFER_USAGE_FLAG_BITS_MAX_ENUM, vkPhysicalDeviceVulkan11Properties_.maxMemoryAllocationSize);
#undef ENSURE_BUFFER_SIZE

  VulkanBuffer buf = {
      .bufferSize_ = bufferSize,
      .vkUsageFlags_ = usageFlags,
      .vkMemFlags_ = memFlags,
  };

  const VkBufferCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .size = bufferSize,
      .usage = usageFlags,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
  };

  if (LVK_VULKAN_USE_VMA) {
    VmaAllocationCreateInfo vmaAllocInfo = {};

    // Initialize VmaAllocation Info
    if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      vmaAllocInfo = {
          .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
          .requiredFlags = memFlags,
          .preferredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
      };
    }

    vmaAllocInfo.usage = VMA_MEMORY_USAGE_AUTO;
    // createTensorBufferAliasing() can put a tensor on a storage buffer, and memory dedicated to the buffer cannot back the tensor
    if (has_ARM_tensors_ && (usageFlags & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
      vmaAllocInfo.flags |= VMA_ALLOCATION_CREATE_CAN_ALIAS_BIT;
    }
    vmaAllocInfo.minAlignment = [usageFlags]() -> VkDeviceSize {
      // VUID-VkAccelerationStructureCreateInfo2KHR-addressRange-11605: acceleration structure storage must be 256-byte aligned
      if (usageFlags & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR)
        return 256;
      // VUID-vkCmdBuildAccelerationStructuresKHR-micromap-11552: opacity micromap build inputs must be 128-byte aligned
      if (usageFlags & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
        return 128;
      return 16;
    }();

    vmaCreateBuffer((VmaAllocator)getVmaAllocator(), &ci, &vmaAllocInfo, &buf.vkBuffer_, &buf.vmaAllocation_, nullptr);

    // handle memory-mapped buffers
    if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      // `VK_MEMORY_PROPERTY_HOST_COHERENT_BIT` is only a preference here, hence ask VMA what we actually got
      VkMemoryPropertyFlags allocMemFlags = 0;
      vmaGetAllocationMemoryProperties((VmaAllocator)getVmaAllocator(), buf.vmaAllocation_, &allocMemFlags);
      buf.isCoherentMemory_ = (allocMemFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;

      vmaMapMemory((VmaAllocator)getVmaAllocator(), buf.vmaAllocation_, &buf.mappedPtr_);
    }
  } else {
    // create buffer
    VK_ASSERT(vkCreateBuffer(vkDevice_, &ci, nullptr, &buf.vkBuffer_));

    // back the buffer with some memory
    {
      const VkBufferMemoryRequirementsInfo2 ri = {
          .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2,
          .buffer = buf.vkBuffer_,
      };
      VkMemoryRequirements2 requirements = {
          .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
      };
      vkGetBufferMemoryRequirements2(vkDevice_, &ri, &requirements);

      // `memFlags` are only the required properties, hence ask which memory type we actually got
      VkMemoryPropertyFlags allocMemFlags = 0;
      VK_ASSERT(lvk::allocateMemory2(vkPhysicalDevice_, vkDevice_, &requirements, memFlags, &buf.vkMemory_, &allocMemFlags));
      VK_ASSERT(vkBindBufferMemory(vkDevice_, buf.vkBuffer_, buf.vkMemory_, 0));
      buf.isCoherentMemory_ = (allocMemFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
      buf.vkMemorySize_ = requirements.memoryRequirements.size;
    }

    // handle memory-mapped buffers
    if (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      // map the entire allocation so that non-coherent memory can be flushed/invalidated in `nonCoherentAtomSize` chunks
      VK_ASSERT(vkMapMemory(vkDevice_, buf.vkMemory_, 0, VK_WHOLE_SIZE, 0, &buf.mappedPtr_));
    }
  }

  LVK_ASSERT(buf.vkBuffer_ != VK_NULL_HANDLE);

  // set debug name
  VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_BUFFER, (uint64_t)buf.vkBuffer_, debugName));

  // handle shader access
  if (usageFlags & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
    const VkBufferDeviceAddressInfo ai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = buf.vkBuffer_,
    };
    buf.vkDeviceAddress_ = vkGetBufferDeviceAddress(vkDevice_, &ai);
    LVK_ASSERT(buf.vkDeviceAddress_);
  }

  return buffersPool_.create(std::move(buf));
}

void lvk::VulkanContext::bindDefaultDescriptorSets(VkCommandBuffer cmdBuf, VkPipelineBindPoint bindPoint, VkPipelineLayout layout) const {
  LVK_PROFILER_FUNCTION();
  vkCmdBindDescriptorSets(cmdBuf, bindPoint, layout, 0, 1, &DSets_[lastUpdatedDSet_].vkDSet, 0, nullptr);
}

// A newly created resource occupies a slot no pending command buffer can reference: a fresh index has never been bound, and a recycled
// one is only returned to the free list once the submission which used it has retired. Together with
// VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT this makes it safe to patch the live descriptor set in place
bool lvk::VulkanContext::writeTextureDescriptor(uint32_t index) {
  if (awaitingCreation_ || awaitingNewImmutableSamplers_ || DSets_.empty()) {
    // a full rebuild is already pending and covers this slot too (immutable samplers require a full rebuild of the descriptor set layout)
    return false;
  }

  const DescriptorSet& dset = DSets_[lastUpdatedDSet_];

  if (!dset.vkDSet || index >= dset.maxTextures) {
    return false; // the descriptor array has to grow first
  }

  const VulkanImage& img = texturesPool_.objects_[index];

  if (lvk::getNumImagePlanes(img.vkImageFormat_) > 1) {
    // a YUV texture needs an immutable sampler, which is baked into the layout and cannot be patched per slot
    return false;
  }

  const VkImageView dummyImageView = texturesPool_.objects_[0].imageView_;
  const VkImageView view = img.imageView_;
  const VkImageView storageView = img.imageViewStorage_ ? img.imageViewStorage_ : view;
  // multisampled images cannot be directly accessed from shaders
  const bool isTextureAvailable = (img.vkSamples_ & VK_SAMPLE_COUNT_1_BIT) == VK_SAMPLE_COUNT_1_BIT;
  const bool isSampledImage = isTextureAvailable && img.isSampledImage();
  const bool isStorageImage = isTextureAvailable && img.isStorageImage();

  const VkDescriptorImageInfo infoSampledImage = {
      .imageView = isSampledImage ? view : dummyImageView,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
  };
  const VkDescriptorImageInfo infoStorageImage = {
      .imageView = isStorageImage ? storageView : dummyImageView,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
  };

  const VkWriteDescriptorSet write[] = {
      VkWriteDescriptorSet{
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = dset.vkDSet,
          .dstBinding = kBinding_Textures,
          .dstArrayElement = index,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
          .pImageInfo = &infoSampledImage,
      },
      VkWriteDescriptorSet{
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = dset.vkDSet,
          .dstBinding = kBinding_StorageImages,
          .dstArrayElement = index,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
          .pImageInfo = &infoStorageImage,
      },
  };

  vkUpdateDescriptorSets(vkDevice_, LVK_ARRAY_NUM_ELEMENTS(write), write, 0, nullptr);

  return true;
}

bool lvk::VulkanContext::writeSamplerDescriptor(uint32_t index) {
  if (awaitingCreation_ || awaitingNewImmutableSamplers_ || DSets_.empty()) {
    // a full rebuild is already pending and covers this slot too (immutable samplers require a full rebuild of the descriptor set layout)
    return false;
  }

  const DescriptorSet& dset = DSets_[lastUpdatedDSet_];

  if (!dset.vkDSet || index >= dset.maxSamplers) {
    return false; // the descriptor array has to grow first
  }

  const VkDescriptorImageInfo info = {
      .sampler = samplersPool_.objects_[index],
  };
  const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = dset.vkDSet,
      .dstBinding = kBinding_Samplers,
      .dstArrayElement = index,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
      .pImageInfo = &info,
  };

  vkUpdateDescriptorSets(vkDevice_, 1, &write, 0, nullptr);

  return true;
}

// Every element of `kBinding_AccelerationStructures` has to be a valid TLAS. It is never built - never access it from a shader
void lvk::VulkanContext::createDummyTLAS() {
  if (dummyTLAS_) {
    return;
  }

  const VkDeviceSize kDummyTLASSize = 256; // just a reservation inside the buffer

  lvk::Holder<lvk::BufferHandle> buffer = createBuffer(
      {
          .usage = lvk::BufferUsageBits_AccelStructStorage,
          .storage = lvk::StorageType_Device,
          .size = kDummyTLASSize,
      },
      "Buffer: dummy TLAS",
      nullptr);

  if (!LVK_VERIFY(buffer.valid())) {
    return;
  }

  if (has_KHR_device_address_commands_) {
    // vkCreateAccelerationStructureKHR() is a legacy command when VK_KHR_device_address_commands is enabled
    const lvk::VulkanBuffer* buf = buffersPool_.get(buffer);
    const VkAccelerationStructureCreateInfo2KHR ciAccelerationStructure = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_2_KHR,
        .addressRange = {.address = buf->vkDeviceAddress_, .size = kDummyTLASSize},
        .addressFlags = buf->getVkAddressCommandFlags(),
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    };
    VK_ASSERT(vkCreateAccelerationStructure2KHR(vkDevice_, &ciAccelerationStructure, nullptr, &dummyTLAS_));
  } else {
    const VkAccelerationStructureCreateInfoKHR ciAccelerationStructure = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = getVkBuffer(this, buffer),
        .size = kDummyTLASSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    };
    VK_ASSERT(vkCreateAccelerationStructureKHR(vkDevice_, &ciAccelerationStructure, nullptr, &dummyTLAS_));
  }

  if (LVK_VERIFY(dummyTLAS_)) {
    dummyTLASBuffer_ = buffer.release();
  }
}

bool lvk::VulkanContext::writeAccelStructDescriptor(uint32_t index) {
  if (awaitingCreation_ || awaitingNewImmutableSamplers_ || DSets_.empty()) {
    // a full rebuild is already pending and covers this slot too (immutable samplers require a full rebuild of the descriptor set layout)
    return false;
  }

  if (!dummyTLAS_) {
    return false; // a BLAS slot cannot be written without it
  }

  const DescriptorSet& dset = DSets_[lastUpdatedDSet_];

  if (!dset.vkDSet || index >= dset.maxAccelStructs) {
    return false; // the descriptor array has to grow first
  }

  const AccelerationStructure& as = accelStructuresPool_.objects_[index];
  const VkAccelerationStructureKHR handle = as.isTLAS ? as.vkHandle : dummyTLAS_;

  const VkWriteDescriptorSetAccelerationStructureKHR writeAccelStruct = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &handle,
  };
  const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .pNext = &writeAccelStruct,
      .dstSet = dset.vkDSet,
      .dstBinding = kBinding_AccelerationStructures,
      .dstArrayElement = index,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
  };

  vkUpdateDescriptorSets(vkDevice_, 1, &write, 0, nullptr);

  return true;
}

void lvk::VulkanContext::checkAndUpdateDescriptorSets() {
  if (!awaitingCreation_) {
    // nothing to update here
    return;
  }

  // newly created resources can be used immediately - make sure they are put into descriptor sets
  LVK_PROFILER_FUNCTION();

  // update Vulkan descriptor set here

  lastUpdatedDSet_ = (lastUpdatedDSet_ + 1) % DSets_.size();

  if (const DescriptorSet& dset = DSets_[lastUpdatedDSet_]; dset.vkDSet) {
    // we can't reuse a dset that's either waiting to be submitted in a draw call
    // (which happens when textures are created mid-frame) or is still being processed
    // async-compute submits stamp dsets too, so the handle has to be checked against the queue which produced it
    if (dset.handle_.empty() || !isReady(dset.handle_)) {
      // add a new empty dset to be populated right away
      lastUpdatedDSet_ = DSets_.size();
      DSets_.push_back({});
    }
  }

  DescriptorSet& dset = DSets_[lastUpdatedDSet_];

  dset.handle_ = {};

  // make sure the guard values are always there
  LVK_ASSERT(texturesPool_.numObjects() >= 1);
  LVK_ASSERT(samplersPool_.numObjects() >= 1);

  uint32_t newMaxTextures = std::max(dset.maxTextures, config_.initialMaxTextures);
  uint32_t newMaxSamplers = std::max(dset.maxSamplers, config_.initialMaxSamplers);
  uint32_t newMaxAccelStructs = std::max(dset.maxAccelStructs, workaround_fixedSizeAccelStructArray_ ? 128u : 1u);

  while (texturesPool_.objects_.size() > newMaxTextures) {
    newMaxTextures *= 2;
  }
  while (samplersPool_.objects_.size() > newMaxSamplers) {
    newMaxSamplers *= 2;
  }
  while (accelStructuresPool_.objects_.size() > newMaxAccelStructs) {
    newMaxAccelStructs *= 2;
  }
  growDescriptorPool(dset, newMaxTextures, newMaxSamplers, newMaxAccelStructs);

  // 1. Sampled and storage images
  std::vector<VkDescriptorImageInfo> infoSampledImages;
  std::vector<VkDescriptorImageInfo> infoStorageImages;
  std::vector<VkDescriptorImageInfo> infoYUVImages;

  infoSampledImages.reserve(texturesPool_.numObjects());
  infoStorageImages.reserve(texturesPool_.numObjects());

  const bool hasYcbcrSamplers = pimpl_->numYcbcrSamplers_ > 0;

  if (hasYcbcrSamplers) {
    infoYUVImages.reserve(texturesPool_.numObjects());
  }

  // use dummies to avoid sparse arrays
  VkImageView dummyImageView = texturesPool_.objects_[0].imageView_;
  VkSampler dummySampler = samplersPool_.objects_[0];

  // dummy slots use the first YUV texture's Ycbcr sampler, so they need its view too: a written view must carry the same
  // conversion as its sampler (VUID-VkWriteDescriptorSet-descriptorType-01948)
  VkImageView dummyYUVImageView = VK_NULL_HANDLE;

  for (const VulkanImage& img : texturesPool_.objects_) {
    const bool isTextureAvailable = (img.vkSamples_ & VK_SAMPLE_COUNT_1_BIT) == VK_SAMPLE_COUNT_1_BIT;
    if (isTextureAvailable && img.isSampledImage() && lvk::getNumImagePlanes(img.vkImageFormat_) > 1) {
      dummyYUVImageView = img.imageView_;
      break;
    }
  }

  for (const VulkanImage& img : texturesPool_.objects_) {
    const VkImageView view = img.imageView_;
    const VkImageView storageView = img.imageViewStorage_ ? img.imageViewStorage_ : view;
    // multisampled images cannot be directly accessed from shaders
    const bool isTextureAvailable = (img.vkSamples_ & VK_SAMPLE_COUNT_1_BIT) == VK_SAMPLE_COUNT_1_BIT;
    const bool isYUVImage = isTextureAvailable && img.isSampledImage() && lvk::getNumImagePlanes(img.vkImageFormat_) > 1;
    const bool isSampledImage = isTextureAvailable && img.isSampledImage() && !isYUVImage;
    const bool isStorageImage = isTextureAvailable && img.isStorageImage();
    infoSampledImages.push_back(VkDescriptorImageInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = isSampledImage ? view : dummyImageView,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    });
    LVK_ASSERT(infoSampledImages.back().imageView != VK_NULL_HANDLE);
    infoStorageImages.push_back(VkDescriptorImageInfo{
        .sampler = VK_NULL_HANDLE,
        .imageView = isStorageImage ? storageView : dummyImageView,
        .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
    });
    if (dummyYUVImageView && !workaround_noYcbcrSamplerArray_) {
      // we don't need to update this if there're no YUV samplers
      infoYUVImages.push_back(VkDescriptorImageInfo{
          .sampler = dummySampler, // this will be replaced by immutable samplers from VkPipeline
          .imageView = isYUVImage ? view : dummyYUVImageView,
          .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      });
    }
  }

  // Adreno 840: single YUV descriptor using the active texture inferred from spec constants
  if (dummyYUVImageView && workaround_noYcbcrSamplerArray_) {
    const uint32_t idx = pimpl_->workaround_activeYuvTextureIndex_;
    const bool isValidYuv = idx < texturesPool_.objects_.size() && lvk::getNumImagePlanes(texturesPool_.objects_[idx].vkImageFormat_) > 1;
    infoYUVImages.push_back(VkDescriptorImageInfo{
        .sampler = dummySampler,
        .imageView = isValidYuv ? texturesPool_.objects_[idx].imageView_ : dummyYUVImageView,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    });
  }

  // 2. Samplers
  std::vector<VkDescriptorImageInfo> infoSamplers;
  infoSamplers.reserve(samplersPool_.objects_.size());

  for (const VkSampler& sampler : samplersPool_.objects_) {
    infoSamplers.push_back({
        .sampler = sampler ? sampler : samplersPool_.objects_[0],
        .imageView = VK_NULL_HANDLE,
        .imageLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    });
  }

  // 3. Acceleration structures
  std::vector<VkAccelerationStructureKHR> handlesAccelStructs;
  handlesAccelStructs.reserve(accelStructuresPool_.objects_.size());

  for (const lvk::AccelerationStructure& as : accelStructuresPool_.objects_) {
    handlesAccelStructs.push_back(as.isTLAS ? as.vkHandle : dummyTLAS_);
  }

  VkWriteDescriptorSetAccelerationStructureKHR writeAccelStruct = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = (uint32_t)handlesAccelStructs.size(),
      .pAccelerationStructures = handlesAccelStructs.data(),
  };

  VkWriteDescriptorSet write[kBinding_NumBindings] = {};
  uint32_t numWrites = 0;

  if (!handlesAccelStructs.empty() && dummyTLAS_) {
    write[numWrites++] = VkWriteDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = &writeAccelStruct,
        .dstSet = dset.vkDSet,
        .dstBinding = kBinding_AccelerationStructures,
        .dstArrayElement = 0,
        .descriptorCount = (uint32_t)handlesAccelStructs.size(),
        .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
    };
  }

  if (!infoSampledImages.empty()) {
    write[numWrites++] = VkWriteDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset.vkDSet,
        .dstBinding = kBinding_Textures,
        .dstArrayElement = 0,
        .descriptorCount = (uint32_t)infoSampledImages.size(),
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = infoSampledImages.data(),
    };
  }

  if (!infoSamplers.empty()) {
    write[numWrites++] = VkWriteDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset.vkDSet,
        .dstBinding = kBinding_Samplers,
        .dstArrayElement = 0,
        .descriptorCount = (uint32_t)infoSamplers.size(),
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER,
        .pImageInfo = infoSamplers.data(),
    };
  }

  if (!infoStorageImages.empty()) {
    write[numWrites++] = VkWriteDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset.vkDSet,
        .dstBinding = kBinding_StorageImages,
        .dstArrayElement = 0,
        .descriptorCount = (uint32_t)infoStorageImages.size(),
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo = infoStorageImages.data(),
    };
  }

  if (!infoYUVImages.empty()) {
    write[numWrites++] = VkWriteDescriptorSet{
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = dset.vkDSet,
        .dstBinding = kBinding_YUVImages,
        .dstArrayElement = 0,
        .descriptorCount = (uint32_t)infoYUVImages.size(),
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = infoYUVImages.data(),
    };
  }

  // do not switch to the next descriptor set if there is nothing to update
  if (numWrites) {
#if LVK_VULKAN_PRINT_COMMANDS
    LLOGL("vkUpdateDescriptorSets()\n");
#endif // LVK_VULKAN_PRINT_COMMANDS
    LVK_PROFILER_ZONE("vkUpdateDescriptorSets()", LVK_PROFILER_COLOR_PRESENT);
    vkUpdateDescriptorSets(vkDevice_, numWrites, write, 0, nullptr);
    LVK_PROFILER_ZONE_END();
  }

  awaitingCreation_ = false;
}

lvk::SamplerHandle lvk::VulkanContext::createSampler(const VkSamplerCreateInfo& ci,
                                                     lvk::Result* outResult,
                                                     lvk::Format yuvFormat,
                                                     const char* debugName) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_CREATE);

  VkSamplerCreateInfo cinfo = ci;

  if (yuvFormat != Format_Invalid) {
    cinfo.pNext = getOrCreateYcbcrConversionInfo(yuvFormat);
    // must be CLAMP_TO_EDGE
    // https://vulkan.lunarg.com/doc/view/1.3.268.0/windows/1.3-extensions/vkspec.html#VUID-VkSamplerCreateInfo-addressModeU-01646
    cinfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    cinfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    cinfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    cinfo.anisotropyEnable = VK_FALSE;
    cinfo.unnormalizedCoordinates = VK_FALSE;
  }

  VkSampler sampler = VK_NULL_HANDLE;
  VK_ASSERT(vkCreateSampler(vkDevice_, &cinfo, nullptr, &sampler));

  if (!LVK_VERIFY(sampler)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "Cannot create VkSampler");
    return {};
  }

  VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_SAMPLER, (uint64_t)sampler, debugName));

  SamplerHandle handle = samplersPool_.create(VkSampler(sampler));

  if (!writeSamplerDescriptor(handle.index())) {
    awaitingCreation_ = true;
  }

  return handle;
}

void lvk::VulkanContext::querySurfaceCapabilities() {
  // enumerate only the formats we are using
  const VkFormat depthFormats[] = {VK_FORMAT_D32_SFLOAT_S8_UINT,
                                   VK_FORMAT_D24_UNORM_S8_UINT,
                                   VK_FORMAT_D16_UNORM_S8_UINT,
                                   VK_FORMAT_D32_SFLOAT,
                                   VK_FORMAT_D16_UNORM,
                                   VK_FORMAT_S8_UINT};
  for (const VkFormat& depthFormat : depthFormats) {
    VkFormatProperties2 props = {
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
    };
    vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, depthFormat, &props);

    if (props.formatProperties.optimalTilingFeatures) {
      deviceDepthFormats_.push_back(depthFormat);
    }
  }

  if (vkSurface_ == VK_NULL_HANDLE) {
    return;
  }

  if (has_KHR_swapchain_maintenance1_) {
    const VkPhysicalDeviceSurfaceInfo2KHR surfaceInfo = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
        .surface = vkSurface_,
    };
    VK_ASSERT(vkGetPhysicalDeviceSurfaceCapabilities2KHR(vkPhysicalDevice_, &surfaceInfo, &deviceSurfaceCaps_));
    uint32_t formatCount; // uninitialized
    VK_ASSERT(vkGetPhysicalDeviceSurfaceFormats2KHR(vkPhysicalDevice_, &surfaceInfo, &formatCount, nullptr));
    if (formatCount) {
      deviceSurfaceFormats_.resize(formatCount, VkSurfaceFormat2KHR{.sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR});
      VK_ASSERT(vkGetPhysicalDeviceSurfaceFormats2KHR(vkPhysicalDevice_, &surfaceInfo, &formatCount, deviceSurfaceFormats_.data()));
    }
  } else {
    // legacy
    VK_ASSERT(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vkPhysicalDevice_, vkSurface_, &deviceSurfaceCaps_.surfaceCapabilities));
    uint32_t formatCount; // uninitialized
    VK_ASSERT(vkGetPhysicalDeviceSurfaceFormatsKHR(vkPhysicalDevice_, vkSurface_, &formatCount, nullptr));
    if (formatCount) {
      std::vector<VkSurfaceFormatKHR> formats(formatCount);
      VK_ASSERT(vkGetPhysicalDeviceSurfaceFormatsKHR(vkPhysicalDevice_, vkSurface_, &formatCount, formats.data()));
      for (const VkSurfaceFormatKHR& f : formats) {
        deviceSurfaceFormats_.push_back(VkSurfaceFormat2KHR{.sType = VK_STRUCTURE_TYPE_SURFACE_FORMAT_2_KHR, .surfaceFormat = f});
      }
    }
  }

  uint32_t presentModeCount;
  VK_ASSERT(vkGetPhysicalDeviceSurfacePresentModesKHR(vkPhysicalDevice_, vkSurface_, &presentModeCount, nullptr));

  if (presentModeCount) {
    devicePresentModes_.resize(presentModeCount);
    VK_ASSERT(vkGetPhysicalDeviceSurfacePresentModesKHR(vkPhysicalDevice_, vkSurface_, &presentModeCount, devicePresentModes_.data()));
  }
}

size_t lvk::VulkanContext::getPipelineCacheData(void* outData, size_t dataSize) const {
  if (!pipelineCache_) {
    return 0;
  }

  size_t size = outData ? dataSize : 0;
  const VkResult result = vkGetPipelineCacheData(vkDevice_, pipelineCache_, &size, outData);

  return (result == VK_SUCCESS || result == VK_INCOMPLETE) ? size : 0; // VK_INCOMPLETE: partial data
}

void lvk::VulkanContext::deferredTask(std::packaged_task<void()>&& task, SubmitHandle handle) const {
  // A resource can be in flight on either queue, and the two submit timelines are independent.
  // An idle queue may never submit again: wait for its next submit only while a command buffer is encoded on it.
  if (handle.empty()) {
    handle = pimpl_->currentCommandBuffer_.ctx_ ? immediate_->getNextSubmitHandle() : immediate_->getLastSubmitHandle();
  }
  const SubmitHandle handleCompute = !immediateCompute_                         ? SubmitHandle()
                                     : pimpl_->currentComputeCommandBuffer_.ctx_ ? immediateCompute_->getNextSubmitHandle()
                                                                                 : immediateCompute_->getLastSubmitHandle();
  pimpl_->deferredTasks_.emplace_back(std::move(task), handle, handleCompute);
}

void* lvk::VulkanContext::getVmaAllocator() const {
  return pimpl_->vma_;
}

void lvk::VulkanContext::processDeferredTasks() const {
  std::vector<DeferredTask>::iterator it = pimpl_->deferredTasks_.begin();

  while (it != pimpl_->deferredTasks_.end() && immediate_->isReady(it->handle_) &&
         (!immediateCompute_ || immediateCompute_->isReady(it->handleCompute_))) {
    (it++)->task_();
  }

  pimpl_->deferredTasks_.erase(pimpl_->deferredTasks_.begin(), it);
}

void lvk::VulkanContext::waitDeferredTasks() {
  for (auto& task : pimpl_->deferredTasks_) {
    immediate_->wait(task.handle_);
    if (immediateCompute_ && !task.handleCompute_.empty()) {
      immediateCompute_->wait(task.handleCompute_);
    }
    task.task_();
  }
  pimpl_->deferredTasks_.clear();
}

uint32_t lvk::VulkanContext::getMaxStorageBufferRange() const {
  return vkPhysicalDeviceProperties2_.properties.limits.maxStorageBufferRange;
}

bool lvk::VulkanContext::isExtensionEnabled(const char* ext) const {
  for (const char* name : enabledInstanceExtensionNames_) {
    if (strcmp(ext, name) == 0)
      return true;
  }
  for (const char* name : enabledDeviceExtensionNames_) {
    if (strcmp(ext, name) == 0)
      return true;
  }
  return false;
}

bool lvk::VulkanContext::supportsTextureFormat(Format format, TextureUsageFlags usageFlags) const {
  const VkFormat vkFormat = lvk::formatToVkFormat(format);

  if (vkFormat == VK_FORMAT_UNDEFINED) {
    return false;
  }
  if ((usageFlags & lvk::TextureUsageBits_FragmentDensityMap) && !has_EXT_fragment_density_map_) {
    return false;
  }
  if ((usageFlags & lvk::TextureUsageBits_ShadingRateAttachment) && !has_KHR_fragment_shading_rate_) {
    return false;
  }

  VkFormatFeatureFlags requiredFeatures = 0;

  if (usageFlags & lvk::TextureUsageBits_Sampled) {
    requiredFeatures |= VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
  }
  if (usageFlags & lvk::TextureUsageBits_Storage) {
    requiredFeatures |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
  }
  if (usageFlags & (lvk::TextureUsageBits_Attachment | lvk::TextureUsageBits_InputAttachment)) {
    // an input attachment needs the same feature bit as the attachment it reads
    requiredFeatures |= lvk::isDepthOrStencilFormat(format) ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                            : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
  }
  if (usageFlags & lvk::TextureUsageBits_FragmentDensityMap) {
    requiredFeatures |= VK_FORMAT_FEATURE_FRAGMENT_DENSITY_MAP_BIT_EXT;
  }
  if (usageFlags & lvk::TextureUsageBits_ShadingRateAttachment) {
    requiredFeatures |= VK_FORMAT_FEATURE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
  }

  VkFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
  };
  vkGetPhysicalDeviceFormatProperties2(getVkPhysicalDevice(), vkFormat, &props);

  return (props.formatProperties.optimalTilingFeatures & requiredFeatures) == requiredFeatures;
}

lvk::TensorProperties lvk::VulkanContext::getTensorProperties() const {
  if (!has_ARM_tensors_) {
    return {};
  }
  return {
      .maxTensorDimensionCount = vkTensorProperties_.maxTensorDimensionCount,
      .maxTensorElements = vkTensorProperties_.maxTensorElements,
      .maxPerDimensionTensorElements = vkTensorProperties_.maxPerDimensionTensorElements,
      .maxTensorStride = vkTensorProperties_.maxTensorStride,
      .maxTensorSize = vkTensorProperties_.maxTensorSize,
      .tensorNonPacked = vkTensorFeatures_.tensorNonPacked == VK_TRUE,
  };
}

lvk::TensorUsageFlags lvk::VulkanContext::getTensorFormatSupport(Format format, TensorTiling tiling) const {
  if (!has_ARM_tensors_ || format == Format_Invalid) {
    return 0;
  }
  VkTensorFormatPropertiesARM tensorProps = {.sType = VK_STRUCTURE_TYPE_TENSOR_FORMAT_PROPERTIES_ARM};
  VkFormatProperties2 props = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &tensorProps};
  vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, formatToVkFormat(format), &props);
  const VkFormatFeatureFlags2 features = tiling == TensorTiling_Linear ? tensorProps.linearTilingTensorFeatures
                                                                       : tensorProps.optimalTilingTensorFeatures;
  TensorUsageFlags usage = 0;
  if (features & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT) {
    usage |= TensorUsageBits_TransferSrc;
  }
  if (features & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT) {
    usage |= TensorUsageBits_TransferDst;
  }
  if (features & VK_FORMAT_FEATURE_2_TENSOR_IMAGE_ALIASING_BIT_ARM) {
    usage |= TensorUsageBits_ImageAliasing;
  }
  if (has_ARM_data_graph_ && (features & VK_FORMAT_FEATURE_2_TENSOR_DATA_GRAPH_BIT_ARM)) {
    usage |= TensorUsageBits_DataGraph;
  }
  return usage;
}

namespace {

VkTensorUsageFlagsARM tensorUsageToVkTensorUsage(lvk::TensorUsageFlags usage) {
  VkTensorUsageFlagsARM flags = 0;
  if (usage & lvk::TensorUsageBits_TransferSrc) {
    flags |= VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM;
  }
  if (usage & lvk::TensorUsageBits_TransferDst) {
    flags |= VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM;
  }
  if (usage & lvk::TensorUsageBits_ImageAliasing) {
    flags |= VK_TENSOR_USAGE_IMAGE_ALIASING_BIT_ARM;
  }
  if (usage & lvk::TensorUsageBits_DataGraph) {
    flags |= VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM;
  }
  return flags;
}

lvk::TensorUsageFlags vkTensorUsageToTensorUsage(VkTensorUsageFlagsARM flags) {
  lvk::TensorUsageFlags usage = 0;
  if (flags & VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM) {
    usage |= lvk::TensorUsageBits_TransferSrc;
  }
  if (flags & VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM) {
    usage |= lvk::TensorUsageBits_TransferDst;
  }
  if (flags & VK_TENSOR_USAGE_IMAGE_ALIASING_BIT_ARM) {
    usage |= lvk::TensorUsageBits_ImageAliasing;
  }
  if (flags & VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM) {
    usage |= lvk::TensorUsageBits_DataGraph;
  }
  return usage;
}

// the innermost stride is always the element size (VUID-VkTensorDescriptionARM-pStrides-09736), so rows are contiguous
void copyTensorDataStrided(void* strided,
                           void* packed,
                           const lvk::VulkanTensor& tensor,
                           uint64_t packedOffset,
                           uint64_t size,
                           bool packedToStrided) {
  const uint32_t rank = tensor.rank_;
  const bool isPacked = (uint64_t)tensor.strides_[0] * (uint64_t)tensor.dimensions_[0] == tensor.dataSize_;
  const uint64_t rowSize = isPacked ? tensor.dataSize_ : (uint64_t)tensor.dimensions_[rank - 1] * tensor.elementSize_;
  const uint64_t end = packedOffset + size;

  for (uint64_t offset = packedOffset; offset < end;) {
    uint64_t row = offset / rowSize;
    uint64_t stridedOffset = offset % rowSize;
    for (uint32_t i = rank - 1; i > 0 && !isPacked; i--) {
      stridedOffset += (row % (uint64_t)tensor.dimensions_[i - 1]) * (uint64_t)tensor.strides_[i - 1];
      row /= (uint64_t)tensor.dimensions_[i - 1];
    }
    const uint64_t run = std::min(end - offset, rowSize - offset % rowSize);
    uint8_t* packedPtr = static_cast<uint8_t*>(packed) + (offset - packedOffset);
    uint8_t* stridedPtr = static_cast<uint8_t*>(strided) + stridedOffset;
    if (packedToStrided) {
      memcpy(stridedPtr, packedPtr, run);
    } else {
      memcpy(packedPtr, stridedPtr, run);
    }
    offset += run;
  }
}

VkAccessFlags2 tensorAccessFlagsForStages(VkPipelineStageFlags2 stages) {
  if (stages & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) {
    return VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
  }
  VkAccessFlags2 access = 0;
  if (stages & VK_PIPELINE_STAGE_2_TRANSFER_BIT) {
    access |= VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  }
  if (stages & VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM) {
    access |= VK_ACCESS_2_DATA_GRAPH_READ_BIT_ARM | VK_ACCESS_2_DATA_GRAPH_WRITE_BIT_ARM;
  }
  if (stages & ~(VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM)) {
    access |= VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
  }
  return access;
}

} // namespace

uint64_t lvk::VulkanContext::getTensorBufferSize(const TensorDesc& desc) const {
  const uint64_t dataSize = getTensorDataSize(desc);
  if (!has_ARM_tensors_ || !desc.rank || desc.rank > LVK_MAX_TENSOR_RANK) {
    return dataSize;
  }
  const bool needsOptimalTensor = (desc.usage & TensorUsageBits_DataGraph) &&
                                  !(getTensorFormatSupport(desc.format, TensorTiling_Linear) & TensorUsageBits_DataGraph);
  const TensorUsageFlags usage = needsOptimalTensor ? (TensorUsageFlags)((desc.usage & ~TensorUsageBits_DataGraph) |
                                                                         TensorUsageBits_TransferSrc | TensorUsageBits_TransferDst)
                                                    : desc.usage;
  bool hasCustomStrides = false;
  for (uint32_t i = 0; i != desc.rank; i++) {
    hasCustomStrides = hasCustomStrides || desc.strides[i] != 0;
  }
  const VkTensorDescriptionARM description = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
      .tiling = VK_TENSOR_TILING_LINEAR_ARM, // as in createTensorBufferAliasing()
      .format = lvk::formatToVkFormat(desc.format),
      .dimensionCount = desc.rank,
      .pDimensions = desc.dimensions,
      .pStrides = hasCustomStrides ? desc.strides : nullptr,
      .usage = tensorUsageToVkTensorUsage(usage),
  };
  const VkTensorCreateInfoARM ci = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM,
      .pDescription = &description,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
  };
  const VkDeviceTensorMemoryRequirementsARM info = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_TENSOR_MEMORY_REQUIREMENTS_ARM,
      .pCreateInfo = &ci,
  };
  VkMemoryRequirements2 requirements = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
  vkGetDeviceTensorMemoryRequirementsARM(vkDevice_, &info, &requirements);
  return std::max(dataSize, (uint64_t)requirements.memoryRequirements.size);
}

lvk::TensorHandle lvk::VulkanContext::createTensor(const VkTensorDescriptionARM& description,
                                                   VkMemoryPropertyFlags memFlags,
                                                   BufferHandle aliasBuffer,
                                                   uint64_t aliasOffset,
                                                   TextureHandle aliasTexture,
                                                   const char* debugName,
                                                   Result* outResult) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_CREATE);

  const uint32_t bytesPerPixel = lvk::getBytesPerPixel(description.format);
  const lvk::VulkanBuffer* aliasedBuf = buffersPool_.get(aliasBuffer);

  VulkanTensor tensor = {
      .vkFormat_ = description.format,
      .vkTiling_ = description.tiling,
      .vkUsageFlags_ = description.usage,
      .vkMemFlags_ = memFlags,
      .rank_ = description.dimensionCount,
      .dataSize_ = bytesPerPixel,
      .elementSize_ = bytesPerPixel,
      .mappedPtr_ = aliasedBuf && aliasedBuf->mappedPtr_ ? aliasedBuf->getMappedPtr() + aliasOffset : nullptr,
      .isCoherentMemory_ = aliasedBuf && aliasedBuf->isCoherentMemory_,
      .aliasTexture_ = aliasTexture,
      .aliasBuffer_ = aliasBuffer,
      .aliasBufferOffset_ = aliasOffset,
  };
  for (uint32_t i = 0; i != tensor.rank_; i++) {
    tensor.dimensions_[i] = description.pDimensions[i];
    tensor.dataSize_ *= (uint64_t)description.pDimensions[i];
  }
  if (description.tiling == VK_TENSOR_TILING_LINEAR_ARM) {
    if (description.pStrides) {
      for (uint32_t i = 0; i != tensor.rank_; i++) {
        tensor.strides_[i] = description.pStrides[i];
      }
    } else {
      tensor.strides_[tensor.rank_ - 1] = (int64_t)tensor.elementSize_;
      for (uint32_t i = tensor.rank_ - 1; i > 0; i--) {
        tensor.strides_[i - 1] = tensor.strides_[i] * tensor.dimensions_[i];
      }
    }
  }

  {
    VkTensorFormatPropertiesARM tensorProps = {.sType = VK_STRUCTURE_TYPE_TENSOR_FORMAT_PROPERTIES_ARM};
    VkFormatProperties2 props = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &tensorProps};
    vkGetPhysicalDeviceFormatProperties2(vkPhysicalDevice_, description.format, &props);
    const VkFormatFeatureFlags2 features = description.tiling == VK_TENSOR_TILING_LINEAR_ARM ? tensorProps.linearTilingTensorFeatures
                                                                                             : tensorProps.optimalTilingTensorFeatures;
    const bool needsDataGraph = (description.usage & VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM) != 0;
    const bool needsAliasing = (description.usage & VK_TENSOR_USAGE_IMAGE_ALIASING_BIT_ARM) != 0;
    if (!LVK_VERIFY(!needsDataGraph || (features & VK_FORMAT_FEATURE_2_TENSOR_DATA_GRAPH_BIT_ARM))) {
      Result::setResult(outResult, Result::Code::RuntimeError, "The tensor format does not support data graphs on this device");
      return {};
    }
    if (!LVK_VERIFY(!needsAliasing || (features & VK_FORMAT_FEATURE_2_TENSOR_IMAGE_ALIASING_BIT_ARM))) {
      Result::setResult(outResult, Result::Code::RuntimeError, "The tensor format does not support image aliasing on this device");
      return {};
    }
  }

  const VkTensorCreateInfoARM ci = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_CREATE_INFO_ARM,
      .flags = 0,
      .pDescription = &description,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .queueFamilyIndexCount = 0,
      .pQueueFamilyIndices = nullptr,
  };
  const VkResult createResult = vkCreateTensorARM(vkDevice_, &ci, nullptr, &tensor.vkTensor_);
  if (!LVK_VERIFY(createResult == VK_SUCCESS)) {
    lvk::setResultFrom(outResult, createResult);
    return {};
  }

  VkMemoryDedicatedRequirements dedicatedRequirements = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
  VkMemoryRequirements2 requirements = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, .pNext = &dedicatedRequirements};
  {
    const VkTensorMemoryRequirementsInfoARM ri = {.sType = VK_STRUCTURE_TYPE_TENSOR_MEMORY_REQUIREMENTS_INFO_ARM,
                                                  .tensor = tensor.vkTensor_};
    vkGetTensorMemoryRequirementsARM(vkDevice_, &ri, &requirements);
  }

  const bool isHostVisible = (memFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
  const bool useVma = LVK_VULKAN_USE_VMA && !dedicatedRequirements.requiresDedicatedAllocation;

  if (aliasBuffer.valid() || aliasTexture.valid()) {
    // bind the tensor to the memory of the aliased buffer or texture (both are validated by the callers)
    const lvk::VulkanImage* aliasedImg = texturesPool_.get(aliasTexture);
    const VmaAllocation allocation = aliasedBuf ? aliasedBuf->vmaAllocation_ : aliasedImg->vmaAllocation_;
    VmaAllocationInfo allocInfo = {};
    if (allocation) {
      vmaGetAllocationInfo((VmaAllocator)getVmaAllocator(), allocation, &allocInfo);
    } else {
      VkMemoryRequirements aliasedRequirements = {};
      aliasedBuf ? vkGetBufferMemoryRequirements(vkDevice_, aliasedBuf->vkBuffer_, &aliasedRequirements)
                 : vkGetImageMemoryRequirements(vkDevice_, aliasedImg->vkImage_, &aliasedRequirements);
      allocInfo = {
          .memoryType = lvk::findMemoryType(vkPhysicalDevice_, aliasedRequirements.memoryTypeBits, memFlags),
          .deviceMemory = aliasedBuf ? aliasedBuf->vkMemory_ : aliasedImg->vkMemory_[0],
          .size = aliasedRequirements.size,
      };
    }
    const VkMemoryRequirements& req = requirements.memoryRequirements;
    const VkDeviceSize memoryOffset = allocInfo.offset + aliasOffset;
    const bool isIncompatibleMemory = dedicatedRequirements.requiresDedicatedAllocation ||
                                      !(req.memoryTypeBits & (1u << allocInfo.memoryType));
    const bool isMisaligned = !req.alignment || memoryOffset % req.alignment;
    const bool isTooLarge = aliasOffset + req.size > (aliasedBuf ? aliasedBuf->bufferSize_ : allocInfo.size);
    const char* error = isIncompatibleMemory ? "The aliased memory cannot back this tensor (dedicated allocation or memory type)"
                        : isMisaligned       ? "The aliased memory offset does not satisfy the tensor alignment"
                        : isTooLarge         ? "The tensor does not fit into the aliased memory"
                                             : nullptr;
    if (!LVK_VERIFY(!error)) {
      LLOGW("Tensor `%s`: %s (offset %llu, size %llu, alignment %llu)\n",
            debugName ? debugName : "",
            error,
            (unsigned long long)memoryOffset,
            (unsigned long long)req.size,
            (unsigned long long)req.alignment);
      vkDestroyTensorARM(vkDevice_, tensor.vkTensor_, nullptr);
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, error);
      return {};
    }
    tensor.vkMemory_ = allocInfo.deviceMemory;
    tensor.vkMemoryOffset_ = memoryOffset;
  } else if (useVma) {
    const VmaAllocationCreateInfo vmaAllocInfo = {
        .flags = isHostVisible ? VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
                               : VmaAllocationCreateFlags{0},
        .usage = VMA_MEMORY_USAGE_UNKNOWN,
        .requiredFlags = memFlags,
        .preferredFlags = isHostVisible ? VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT
                                        : VkMemoryPropertyFlags{0},
    };
    VmaAllocationInfo allocInfo = {};
    const VkResult allocResult = vmaAllocateMemory(
        (VmaAllocator)getVmaAllocator(), &requirements.memoryRequirements, &vmaAllocInfo, &tensor.vmaAllocation_, &allocInfo);
    if (!LVK_VERIFY(allocResult == VK_SUCCESS)) {
      vkDestroyTensorARM(vkDevice_, tensor.vkTensor_, nullptr);
      lvk::setResultFrom(outResult, allocResult);
      return {};
    }
    tensor.vkMemory_ = allocInfo.deviceMemory;
    tensor.vkMemoryOffset_ = allocInfo.offset;
    tensor.mappedPtr_ = allocInfo.pMappedData;
    if (isHostVisible) {
      VkMemoryPropertyFlags allocMemFlags = 0;
      vmaGetAllocationMemoryProperties((VmaAllocator)getVmaAllocator(), tensor.vmaAllocation_, &allocMemFlags);
      tensor.isCoherentMemory_ = (allocMemFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    }
  } else {
    const VkMemoryDedicatedAllocateInfoTensorARM dedicatedInfo = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO_TENSOR_ARM,
        .tensor = tensor.vkTensor_,
    };
    VkMemoryPropertyFlags allocMemFlags = 0;
    const VkResult allocResult = lvk::allocateMemory2(vkPhysicalDevice_,
                                                      vkDevice_,
                                                      &requirements,
                                                      memFlags,
                                                      &tensor.vkMemory_,
                                                      &allocMemFlags,
                                                      dedicatedRequirements.requiresDedicatedAllocation ? &dedicatedInfo : nullptr);
    if (!LVK_VERIFY(allocResult == VK_SUCCESS)) {
      vkDestroyTensorARM(vkDevice_, tensor.vkTensor_, nullptr);
      lvk::setResultFrom(outResult, allocResult);
      return {};
    }
    tensor.isCoherentMemory_ = (allocMemFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (isHostVisible) {
      VK_ASSERT(vkMapMemory(vkDevice_, tensor.vkMemory_, 0, VK_WHOLE_SIZE, 0, &tensor.mappedPtr_));
    }
  }

  {
    const VkBindTensorMemoryInfoARM bindInfo = {
        .sType = VK_STRUCTURE_TYPE_BIND_TENSOR_MEMORY_INFO_ARM,
        .tensor = tensor.vkTensor_,
        .memory = tensor.vkMemory_,
        .memoryOffset = tensor.vkMemoryOffset_,
    };
    VK_ASSERT(vkBindTensorMemoryARM(vkDevice_, 1, &bindInfo));
  }

  if (!hasMLEmulationLayer_) {
    VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_TENSOR_ARM, (uint64_t)tensor.vkTensor_, debugName));
  }

  if (description.usage & VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM) {
    const VkTensorViewCreateInfoARM vci = {
        .sType = VK_STRUCTURE_TYPE_TENSOR_VIEW_CREATE_INFO_ARM,
        .flags = 0,
        .tensor = tensor.vkTensor_,
        .format = description.format,
    };
    VK_ASSERT(vkCreateTensorViewARM(vkDevice_, &vci, nullptr, &tensor.vkTensorView_));
    if (!hasMLEmulationLayer_) {
      char viewName[256] = {0};
      if (debugName && *debugName) {
        (void)snprintf(viewName, sizeof(viewName) - 1, "Tensor View: %s", debugName);
      }
      VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_TENSOR_VIEW_ARM, (uint64_t)tensor.vkTensorView_, viewName));
    }
  }

  Result::setResult(outResult, Result());

  return tensorsPool_.create(std::move(tensor));
}

lvk::Holder<lvk::TensorHandle> lvk::VulkanContext::createTensor(const TensorDesc& desc, const char* debugName, Result* outResult) {
  return createTensorImpl(desc, {}, 0, {}, debugName, outResult);
}

lvk::Holder<lvk::TensorHandle> lvk::VulkanContext::createTensorBufferAliasing(BufferHandle buffer,
                                                                              uint64_t bufferOffset,
                                                                              const TensorDesc& desc,
                                                                              const char* debugName,
                                                                              Result* outResult) {
  const lvk::VulkanBuffer* buf = buffersPool_.get(buffer);
  if (!LVK_VERIFY(buf && buf->vkBuffer_)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Invalid buffer to alias the tensor");
    return {};
  }
  const bool needsOptimalTensor = (desc.usage & TensorUsageBits_DataGraph) &&
                                  !(getTensorFormatSupport(desc.format, TensorTiling_Linear) & TensorUsageBits_DataGraph);
  // buffer memory has no tiling, and it is host-visible whenever the buffer is
  TensorDesc aliasDesc = desc;
  aliasDesc.tiling = TensorTiling_Linear;
  aliasDesc.storage = (buf->vkMemFlags_ & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? StorageType_HostVisible : StorageType_Device;
  if (needsOptimalTensor) {
    aliasDesc.usage =
        (TensorUsageFlags)((desc.usage & ~TensorUsageBits_DataGraph) | TensorUsageBits_TransferSrc | TensorUsageBits_TransferDst);
  }
  Holder<TensorHandle> tensor = createTensorImpl(aliasDesc, buffer, bufferOffset, {}, debugName, outResult);
  if (!tensor.valid() || !needsOptimalTensor) {
    return tensor;
  }
  TensorDesc optimalDesc = {
      .format = desc.format,
      .rank = desc.rank,
      .tiling = TensorTiling_Optimal,
      .usage = TensorUsageBits_DataGraph | TensorUsageBits_TransferSrc | TensorUsageBits_TransferDst,
  };
  for (uint32_t i = 0; i != desc.rank; i++) {
    optimalDesc.dimensions[i] = desc.dimensions[i];
  }
  Result result;
  Holder<TensorHandle> optimalTensor = createTensorImpl(optimalDesc, {}, 0, {}, debugName, &result);
  if (!result.isOk()) {
    Result::setResult(outResult, result);
    return {};
  }
  LLOGL("Tensor `%s`: linear tensors cannot be used by data graphs, the graphs use an optimally tiled copy\n", debugName ? debugName : "");
  tensorsPool_.get(tensor)->optimalTensor_ = optimalTensor.release();
  return tensor;
}

lvk::Holder<lvk::TensorHandle> lvk::VulkanContext::createTensorTextureAliasing(TextureHandle texture,
                                                                               const TensorDesc& desc,
                                                                               const char* debugName,
                                                                               Result* outResult) {
  const lvk::VulkanImage* img = texturesPool_.get(texture);
  if (!LVK_VERIFY(img && img->vkImage_ && img->isOwningVkImage_ && (img->vkUsageFlags_ & VK_IMAGE_USAGE_TENSOR_ALIASING_BIT_ARM))) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "The texture needs TextureUsageBits_TensorAliasing");
    return {};
  }
  if (!LVK_VERIFY(img->vkType_ == VK_IMAGE_TYPE_2D && img->numLevels_ == 1 && img->numLayers_ == 1 &&
                  img->vkSamples_ == VK_SAMPLE_COUNT_1_BIT)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Only single-level 2D textures can be aliased by tensors");
    return {};
  }
  if (desc.rank == 4) {
    const uint32_t elementSize = lvk::getBytesPerPixel(lvk::formatToVkFormat(desc.format));
    const uint32_t numComponents = elementSize ? lvk::getBytesPerPixel(img->vkImageFormat_) / elementSize : 0;
    const bool isMatching = desc.dimensions[0] == 1 && desc.dimensions[1] == (int64_t)img->vkExtent_.height &&
                            desc.dimensions[2] == (int64_t)img->vkExtent_.width && desc.dimensions[3] == (int64_t)numComponents;
    if (!LVK_VERIFY(isMatching)) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "The texture size and format do not match the [1, H, W, C] tensor");
      return {};
    }
  }
  TensorDesc aliasDesc = desc;
  aliasDesc.tiling = TensorTiling_Optimal;
  aliasDesc.usage |= TensorUsageBits_ImageAliasing;
  aliasDesc.storage = StorageType_Device;
  return createTensorImpl(aliasDesc, {}, 0, texture, debugName, outResult);
}

lvk::Holder<lvk::TensorHandle> lvk::VulkanContext::createTensorImpl(const TensorDesc& desc,
                                                                    BufferHandle aliasBuffer,
                                                                    uint64_t aliasOffset,
                                                                    TextureHandle aliasTexture,
                                                                    const char* debugName,
                                                                    Result* outResult) {
  if (!LVK_VERIFY(has_ARM_tensors_)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "VK_ARM_tensors is not supported (see supportsTensorsARM())");
    return {};
  }
  if (!LVK_VERIFY(desc.rank > 0 && desc.rank <= LVK_MAX_TENSOR_RANK && desc.rank <= vkTensorProperties_.maxTensorDimensionCount)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Unsupported tensor rank");
    return {};
  }
  for (uint32_t i = 0; i != desc.rank; i++) {
    LVK_ASSERT_MSG(desc.dimensions[i] > 0, "Tensor dimensions must be positive");
    if (!LVK_VERIFY((uint64_t)desc.dimensions[i] <= vkTensorProperties_.maxPerDimensionTensorElements)) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Tensor dimension exceeds maxPerDimensionTensorElements");
      return {};
    }
  }
  const uint64_t numElements = getTensorNumElements(desc);
  if (!LVK_VERIFY(numElements <= vkTensorProperties_.maxTensorElements)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Tensor exceeds maxTensorElements");
    return {};
  }
  const VkFormat vkFormat = lvk::formatToVkFormat(desc.format);
  if (!LVK_VERIFY(desc.format >= Format_R_UN8 && desc.format <= Format_R_F32)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Tensors need a single-channel format (Format_R_*)");
    return {};
  }
  if (!LVK_VERIFY(desc.usage)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Tensor usage flags are not set");
    return {};
  }
  const bool isHostVisible = desc.storage == StorageType_HostVisible;
  if (!LVK_VERIFY(!isHostVisible || desc.tiling == TensorTiling_Linear)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Host-visible tensors must use TensorTiling_Linear");
    return {};
  }

  TensorUsageFlags usage = desc.usage;
  if (desc.data && !isHostVisible) {
    usage |= TensorUsageBits_TransferDst;
  }

  bool hasCustomStrides = false;
  for (uint32_t i = 0; i != desc.rank; i++) {
    hasCustomStrides = hasCustomStrides || desc.strides[i] != 0;
  }
  if (!LVK_VERIFY(!hasCustomStrides || desc.tiling == TensorTiling_Linear)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Custom strides require TensorTiling_Linear");
    return {};
  }
  if (hasCustomStrides) {
    bool isPacked = true;
    int64_t packedStride = lvk::getBytesPerPixel(vkFormat);
    for (uint32_t i = desc.rank; i != 0; i--) {
      isPacked = isPacked && desc.strides[i - 1] == packedStride;
      packedStride *= desc.dimensions[i - 1];
    }
    if (!LVK_VERIFY(isPacked || vkTensorFeatures_.tensorNonPacked)) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Non-packed tensor strides require the tensorNonPacked feature");
      return {};
    }
  }
  const uint64_t tensorSize = hasCustomStrides ? (uint64_t)desc.strides[0] * (uint64_t)desc.dimensions[0] : getTensorDataSize(desc);
  if (!LVK_VERIFY(tensorSize <= vkTensorProperties_.maxTensorSize)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Tensor exceeds maxTensorSize");
    return {};
  }

  const VkTensorDescriptionARM description = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
      .tiling = desc.tiling == TensorTiling_Linear ? VK_TENSOR_TILING_LINEAR_ARM : VK_TENSOR_TILING_OPTIMAL_ARM,
      .format = vkFormat,
      .dimensionCount = desc.rank,
      .pDimensions = desc.dimensions,
      .pStrides = hasCustomStrides ? desc.strides : nullptr,
      .usage = tensorUsageToVkTensorUsage(usage),
  };

  const char* name = debugName ? debugName : desc.debugName;

  Result result;
  const TensorHandle handle =
      createTensor(description, storageTypeToVkMemoryPropertyFlags(desc.storage), aliasBuffer, aliasOffset, aliasTexture, name, &result);

  if (!result.isOk()) {
    Result::setResult(outResult, result);
    return {};
  }

  if (desc.data) {
    const Result uploadResult = upload(handle, desc.data, getTensorDataSize(desc), 0);
    if (!uploadResult.isOk()) {
      destroy(handle);
      Result::setResult(outResult, uploadResult);
      return {};
    }
  }

  Result::setResult(outResult, Result());

  return {this, handle};
}

void lvk::VulkanContext::destroy(lvk::TensorHandle handle) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_DESTROY);

  lvk::VulkanTensor* tensor = tensorsPool_.get(handle);

  if (!tensor || !tensor->vkTensor_) {
    return;
  }

  if (tensor->optimalTensor_.valid()) {
    destroy(tensor->optimalTensor_);
  }

  SCOPE_EXIT {
    *tensor = VulkanTensor{};
    deferredTask(std::packaged_task<void()>([this, handle]() { tensorsPool_.destroy(handle); }));
  };

  if (tensor->vkTensorView_) {
    deferredTask(std::packaged_task<void()>(
        [device = vkDevice_, view = tensor->vkTensorView_]() { vkDestroyTensorViewARM(device, view, nullptr); }));
  }

  if (tensor->aliasBuffer_.valid() || tensor->aliasTexture_.valid()) {
    deferredTask(
        std::packaged_task<void()>([device = vkDevice_, tensor = tensor->vkTensor_]() { vkDestroyTensorARM(device, tensor, nullptr); }));
  } else if (tensor->vmaAllocation_) {
    deferredTask(std::packaged_task<void()>(
        [device = vkDevice_, vma = getVmaAllocator(), tensor = tensor->vkTensor_, allocation = tensor->vmaAllocation_]() {
          vkDestroyTensorARM(device, tensor, nullptr);
          vmaFreeMemory((VmaAllocator)vma, allocation);
        }));
  } else {
    if (tensor->mappedPtr_) {
      vkUnmapMemory(vkDevice_, tensor->vkMemory_);
    }
    deferredTask(std::packaged_task<void()>([device = vkDevice_, tensor = tensor->vkTensor_, memory = tensor->vkMemory_]() {
      vkDestroyTensorARM(device, tensor, nullptr);
      vkFreeMemory(device, memory, nullptr);
    }));
  }
}

lvk::Result lvk::VulkanContext::upload(lvk::TensorHandle handle, const void* data, size_t size, size_t offset) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(data)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  LVK_ASSERT_MSG(size, "Data size should be non-zero");

  lvk::VulkanTensor* tensor = tensorsPool_.get(handle);

  if (!LVK_VERIFY(tensor && tensor->vkTensor_)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  if (!LVK_VERIFY(offset + size <= tensor->dataSize_)) {
    return Result(Result::Code::ArgumentOutOfRange, "Out of range");
  }

  if (tensor->isMapped()) {
    LVK_ASSERT(tensor->isLinear());
    copyTensorDataStrided(tensor->mappedPtr_, const_cast<void*>(data), *tensor, offset, size, true);
    if (!tensor->isCoherentMemory_) {
      if (const lvk::VulkanBuffer* buf = buffersPool_.get(tensor->aliasBuffer_)) {
        buf->flushMappedMemory(*this, tensor->aliasBufferOffset_, tensor->strides_[0] * tensor->dimensions_[0]);
      } else if (tensor->vmaAllocation_) {
        vmaFlushAllocation((VmaAllocator)getVmaAllocator(), tensor->vmaAllocation_, 0, VK_WHOLE_SIZE);
      } else {
        const VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = tensor->vkMemory_,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        VK_ASSERT(vkFlushMappedMemoryRanges(vkDevice_, 1, &range));
      }
    }
    return Result();
  }

  if (!LVK_VERIFY(offset == 0 && size == tensor->dataSize_)) {
    return Result(Result::Code::ArgumentOutOfRange, "Partial uploads are supported only for host-visible tensors");
  }
  if (!LVK_VERIFY(tensor->vkUsageFlags_ & VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM)) {
    return Result(Result::Code::ArgumentOutOfRange, "Did you forget to specify TensorUsageBits_TransferDst on your tensor?");
  }

  const VkTensorDescriptionARM stagingDescription = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
      .tiling = VK_TENSOR_TILING_LINEAR_ARM,
      .format = tensor->vkFormat_,
      .dimensionCount = tensor->rank_,
      .pDimensions = tensor->dimensions_,
      .pStrides = nullptr,
      .usage = VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM,
  };
  Result result;
  const TensorHandle staging = createTensor(
      stagingDescription, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, {}, 0, {}, "Staging tensor", &result);
  if (!result.isOk()) {
    return result;
  }
  const Result stagingUpload = upload(staging, data, size, 0);
  if (!stagingUpload.isOk()) {
    destroy(staging);
    return stagingUpload;
  }

  {
    lvk::CommandBuffer cmd(this, *immediate_, deviceQueues_.graphicsQueueFamilyIndex);
    cmd.cmdCopyTensor(staging, handle);
    immediate_->submit(*cmd.wrapper_);
  }
  destroy(staging);

  return Result();
}

lvk::Result lvk::VulkanContext::download(lvk::TensorHandle handle, void* data, size_t size, size_t offset) {
  LVK_PROFILER_FUNCTION();

  if (!LVK_VERIFY(data)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  lvk::VulkanTensor* tensor = tensorsPool_.get(handle);

  if (!LVK_VERIFY(tensor && tensor->vkTensor_)) {
    return Result(Result::Code::ArgumentOutOfRange);
  }

  if (!LVK_VERIFY(offset + size <= tensor->dataSize_)) {
    return Result(Result::Code::ArgumentOutOfRange, "Out of range");
  }

  if (tensor->isMapped()) {
    LVK_ASSERT(tensor->isLinear());
    if (!tensor->isCoherentMemory_) {
      if (const lvk::VulkanBuffer* buf = buffersPool_.get(tensor->aliasBuffer_)) {
        buf->invalidateMappedMemory(*this, tensor->aliasBufferOffset_, tensor->strides_[0] * tensor->dimensions_[0]);
      } else if (tensor->vmaAllocation_) {
        vmaInvalidateAllocation((VmaAllocator)getVmaAllocator(), tensor->vmaAllocation_, 0, VK_WHOLE_SIZE);
      } else {
        const VkMappedMemoryRange range = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = tensor->vkMemory_,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        VK_ASSERT(vkInvalidateMappedMemoryRanges(vkDevice_, 1, &range));
      }
    }
    copyTensorDataStrided(tensor->mappedPtr_, data, *tensor, offset, size, false);
    return Result();
  }

  if (!LVK_VERIFY(tensor->vkUsageFlags_ & VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM)) {
    return Result(Result::Code::ArgumentOutOfRange, "Did you forget to specify TensorUsageBits_TransferSrc on your tensor?");
  }

  const VkTensorDescriptionARM stagingDescription = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
      .tiling = VK_TENSOR_TILING_LINEAR_ARM,
      .format = tensor->vkFormat_,
      .dimensionCount = tensor->rank_,
      .pDimensions = tensor->dimensions_,
      .pStrides = nullptr,
      .usage = VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM,
  };
  Result result;
  const TensorHandle staging = createTensor(
      stagingDescription, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, {}, 0, {}, "Staging tensor", &result);
  if (!result.isOk()) {
    return result;
  }

  {
    lvk::CommandBuffer cmd(this, *immediate_, deviceQueues_.graphicsQueueFamilyIndex);
    cmd.cmdCopyTensor(handle, staging);
    immediate_->wait(immediate_->submit(*cmd.wrapper_));
  }

  const Result stagingDownload = download(staging, data, size, offset);
  destroy(staging);

  return stagingDownload;
}

uint8_t* lvk::VulkanContext::getMappedPtr(lvk::TensorHandle handle) const {
  const lvk::VulkanTensor* tensor = tensorsPool_.get(handle);

  LVK_ASSERT(tensor);

  return tensor->isMapped() ? static_cast<uint8_t*>(tensor->mappedPtr_) : nullptr;
}

lvk::TensorDesc lvk::VulkanContext::getTensorDesc(lvk::TensorHandle handle) const {
  const lvk::VulkanTensor* tensor = tensorsPool_.get(handle);

  if (!LVK_VERIFY(tensor && tensor->vkTensor_)) {
    return {};
  }

  TensorDesc desc = {
      .format = lvk::vkFormatToFormat(tensor->vkFormat_),
      .rank = tensor->rank_,
      .tiling = tensor->isLinear() ? TensorTiling_Linear : TensorTiling_Optimal,
      .usage = (TensorUsageFlags)(vkTensorUsageToTensorUsage(tensor->vkUsageFlags_) |
                                  (tensor->optimalTensor_.valid() ? TensorUsageBits_DataGraph : 0)),
      .storage = (tensor->vkMemFlags_ & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) ? StorageType_HostVisible : StorageType_Device,
  };
  for (uint32_t i = 0; i != tensor->rank_; i++) {
    desc.dimensions[i] = tensor->dimensions_[i];
    desc.strides[i] = tensor->strides_[i];
  }
  return desc;
}

VkDescriptorSet lvk::VulkanContext::getTensorDescriptorSet(DataGraphPipelineState& state, const ldr::Span<const TensorHandle>& tensors) {
  // createDataGraphPipeline() limits the number of tensors to LVK_MAX_DATA_GRAPH_TENSORS
  const uint32_t numTensors = (uint32_t)state.tensorDescs_.size();

  LVK_ASSERT(tensors.size() == numTensors);

  for (const DataGraphPipelineState::TensorSet& set : state.tensorSets_) {
    if (std::equal(tensors.begin(), tensors.end(), set.tensors)) {
      return set.dset;
    }
  }

  if (!LVK_VERIFY(state.tensorSets_.size() < LVK_MAX_DATA_GRAPH_TENSOR_SETS)) {
    LLOGW("Data graph `%s`: dispatched with more than %u different sets of tensors (see LVK_MAX_DATA_GRAPH_TENSOR_SETS)\n",
          state.debugName_,
          (uint32_t)LVK_MAX_DATA_GRAPH_TENSOR_SETS);
    return VK_NULL_HANDLE;
  }

  const VkDescriptorSetAllocateInfo dsai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = state.dpool_,
      .descriptorSetCount = 1,
      .pSetLayouts = &state.dsl_,
  };
  VkDescriptorSet dset = VK_NULL_HANDLE;
  if (vkAllocateDescriptorSets(vkDevice_, &dsai, &dset) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }

  VkWriteDescriptorSetTensorARM writeTensors[LVK_MAX_DATA_GRAPH_TENSORS] = {};
  VkWriteDescriptorSet writes[LVK_MAX_DATA_GRAPH_TENSORS] = {};
  for (uint32_t i = 0; i != numTensors; i++) {
    const VulkanTensor* tensor = tensorsPool_.get(tensors[i]);
    writeTensors[i] = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_TENSOR_ARM,
        .tensorViewCount = 1,
        .pTensorViews = &tensor->vkTensorView_,
    };
    writes[i] = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .pNext = &writeTensors[i],
        .dstSet = dset,
        .dstBinding = state.bindings_[i],
        .dstArrayElement = 0,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_TENSOR_ARM,
    };
  }
  if (numTensors) {
    vkUpdateDescriptorSets(vkDevice_, numTensors, writes, 0, nullptr);
  }

  DataGraphPipelineState::TensorSet& set = state.tensorSets_.emplace_back();
  std::copy(tensors.begin(), tensors.end(), set.tensors);
  set.dset = dset;

  return dset;
}

void lvk::VulkanContext::destroyDataGraphPipelineState(DataGraphPipelineState& state) {
  // a single deferred task destroys everything: the session first, then its memory, then the pipeline objects
  deferredTask(std::packaged_task<void()>([device = vkDevice_,
                                           vma = getVmaAllocator(),
                                           session = state.session_,
                                           allocations = std::move(state.sessionAllocations_),
                                           memory = std::move(state.sessionMemory_),
                                           pipeline = state.pipeline_,
                                           layout = state.pipelineLayout_,
                                           pool = state.dpool_,
                                           dsl = state.dsl_]() {
    if (session) {
      vkDestroyDataGraphPipelineSessionARM(device, session, nullptr);
    }
    for (VmaAllocation allocation : allocations) {
      vmaFreeMemory((VmaAllocator)vma, allocation);
    }
    for (VkDeviceMemory mem : memory) {
      vkFreeMemory(device, mem, nullptr);
    }
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorPool(device, pool, nullptr);
    vkDestroyDescriptorSetLayout(device, dsl, nullptr);
  }));
  state = DataGraphPipelineState{};
}

namespace {

void getTensorFormatElement(VkFormat format, bool& outIsFloat, uint32_t& outBits) {
  switch (format) {
  case VK_FORMAT_R16_SFLOAT:
  case VK_FORMAT_R32_SFLOAT:
  case VK_FORMAT_R64_SFLOAT:
    outIsFloat = true;
    break;
  default:
    outIsFloat = false;
    break;
  }
  outBits = lvk::getBytesPerPixel(format) * 8;
}

} // namespace

lvk::Holder<lvk::DataGraphPipelineHandle> lvk::VulkanContext::createDataGraphPipeline(const DataGraphPipelineDesc& desc,
                                                                                      Result* outResult) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_CREATE);

  if (!LVK_VERIFY(has_ARM_data_graph_)) {
    Result::setResult(outResult, Result::Code::RuntimeError, "VK_ARM_data_graph is not supported (see supportsDataGraphARM())");
    return {};
  }

  const ShaderModuleState* sm = shaderModulesPool_.get(desc.smGraph);

  if (!LVK_VERIFY(sm && sm->ci.pCode)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Invalid graph module");
    return {};
  }

  if (!LVK_VERIFY(desc.inputs.size() + desc.outputs.size() <= LVK_MAX_DATA_GRAPH_TENSORS)) {
    Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Too many tensors (see LVK_MAX_DATA_GRAPH_TENSORS)");
    return {};
  }

  // an empty entry point selects the first graph in the module
  const char* entryPoint = desc.entryPoint ? desc.entryPoint : "main";

  DataGraphPipelineState state = {
      .smGraph_ = desc.smGraph,
      .debugName_ = desc.debugName ? desc.debugName : "",
  };
  state.tensorDescs_.insert(state.tensorDescs_.end(), desc.inputs.begin(), desc.inputs.end());
  state.tensorDescs_.insert(state.tensorDescs_.end(), desc.outputs.begin(), desc.outputs.end());
  for (TensorDesc& d : state.tensorDescs_) {
    if (!LVK_VERIFY(d.rank > 0 && d.rank <= LVK_MAX_TENSOR_RANK && d.format >= Format_R_UN8 && d.format <= Format_R_F32)) {
      Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Tensors need a positive rank and a single-channel format");
      return {};
    }
    if (d.tiling == TensorTiling_Linear && !(getTensorFormatSupport(d.format, TensorTiling_Linear) & TensorUsageBits_DataGraph)) {
      d.tiling = TensorTiling_Optimal;
      std::fill(std::begin(d.strides), std::end(d.strides), 0);
    }
    bool hasCustomStrides = false;
    for (uint32_t i = 0; i != d.rank; i++) {
      if (!LVK_VERIFY(d.dimensions[i] > 0)) {
        Result::setResult(outResult, Result::Code::ArgumentOutOfRange, "Tensor dimensions must be positive");
        return {};
      }
      hasCustomStrides = hasCustomStrides || d.strides[i];
    }
    if (d.tiling == TensorTiling_Linear && !hasCustomStrides) {
      d.strides[d.rank - 1] = (int64_t)getTensorDataSize(TensorDesc{.format = d.format, .rank = 1, .dimensions = {1}});
      for (uint32_t i = d.rank - 1; i != 0; i--) {
        d.strides[i - 1] = d.strides[i] * d.dimensions[i];
      }
    }
  }

  auto fail = [this, &state, outResult](const char* message) -> Holder<DataGraphPipelineHandle> {
    destroyDataGraphPipelineState(state);
    Result::setResult(outResult, Result::Code::RuntimeError, message);
    return {};
  };

  SpvReflectShaderModule mdl;
  if (spvReflectCreateShaderModule(sm->ci.codeSize, sm->ci.pCode, &mdl) != SPV_REFLECT_RESULT_SUCCESS) {
    LLOGW("Data graph `%s`: SPIRV-Reflect cannot parse the module\n", state.debugName_);
    return fail("Cannot reflect the graph module");
  }
  SCOPE_EXIT {
    spvReflectDestroyShaderModule(&mdl);
  };
  const SpvReflectGraphEntryPoint* graph = *entryPoint ? spvReflectGetGraphEntryPoint(&mdl, entryPoint)
                                                       : (mdl.graph_entry_point_count ? &mdl.graph_entry_points[0] : nullptr);
  if (!graph) {
    LLOGW("Data graph `%s`: graph entry point `%s` not found in the module\n", state.debugName_, entryPoint);
    return fail("Cannot reflect the graph module");
  }
  if (!LVK_VERIFY(desc.inputs.size() == graph->input_count && desc.outputs.size() == graph->output_count)) {
    LLOGW("Data graph `%s`: the module declares %u inputs and %u outputs, got %zu and %zu\n",
          state.debugName_,
          graph->input_count,
          graph->output_count,
          desc.inputs.size(),
          desc.outputs.size());
    return fail("The number of tensors does not match the graph interface");
  }
  // SPIRV-Reflect stores the outputs right after the inputs in one array
  const uint32_t numResources = graph->input_count + graph->output_count;
  for (uint32_t i = 0; i != numResources; i++) {
    if (!LVK_VERIFY(graph->inputs[i])) {
      return fail("Graph interface variable is not a descriptor binding");
    }
    const SpvReflectDescriptorBinding& res = *graph->inputs[i];
    const SpvReflectTypeDescription* type = res.type_description;
    const TensorDesc& tensorDesc = state.tensorDescs_[i];
    if (!LVK_VERIFY(tensorDesc.usage & TensorUsageBits_DataGraph)) {
      return fail("Data graph tensors need TensorUsageBits_DataGraph");
    }
    if (!LVK_VERIFY(res.set == 0)) {
      return fail("Graph modules using descriptor sets other than 0 are not supported");
    }
    if (!LVK_VERIFY(type && (type->type_flags & SPV_REFLECT_TYPE_FLAG_EXTERNAL_TENSOR_ARM))) {
      return fail("Graph interface variable is not a tensor");
    }
    const SpvReflectTensorTraits& tensor = type->traits.tensor;
    const bool resIsFloat = type->type_flags & SPV_REFLECT_TYPE_FLAG_FLOAT;
    const uint32_t resElementBits = (type->type_flags & SPV_REFLECT_TYPE_FLAG_BOOL) ? 8u : type->traits.numeric.scalar.width;
    const uint32_t resRank = tensor.rank == ~0u ? 0u : tensor.rank;
    if (!LVK_VERIFY(resRank <= LVK_MAX_TENSOR_RANK)) {
      return fail("Graph tensor rank is too large");
    }
    const bool resShaped = resRank && tensor.dims[0];
    bool isFloat = false;
    uint32_t elementBits = 0;
    getTensorFormatElement(formatToVkFormat(tensorDesc.format), isFloat, elementBits);
    const bool rankMatches = !resRank || resRank == tensorDesc.rank;
    bool shapeMatches = !resShaped || resRank == tensorDesc.rank;
    for (uint32_t d = 0; resShaped && shapeMatches && d < resRank; d++) {
      shapeMatches = tensor.dims[d] == ~0u || (int64_t)tensor.dims[d] == tensorDesc.dimensions[d];
    }
    if (!LVK_VERIFY(isFloat == resIsFloat && elementBits == resElementBits && rankMatches && shapeMatches)) {
      std::string shape;
      for (uint32_t d = 0; resShaped && d < resRank; d++) {
        shape += (shape.empty() ? "" : ", ") + (tensor.dims[d] == ~0u ? std::string("-1") : std::to_string(tensor.dims[d]));
      }
      LLOGW("Data graph `%s`: %s %u expects a %u-bit %s tensor of rank %u [%s]\n",
            state.debugName_,
            i < graph->input_count ? "input" : "output",
            i < graph->input_count ? i : i - graph->input_count,
            resElementBits,
            resIsFloat ? "float" : "integer",
            resRank,
            shape.c_str());
      return fail("A tensor does not match the graph interface");
    }
  }

  std::vector<VkDescriptorSetLayoutBinding> bindings;
  bindings.reserve(numResources);
  for (uint32_t i = 0; i != numResources; i++) {
    const uint32_t binding = graph->inputs[i]->binding;
    bindings.push_back(lvk::getDSLBinding(binding, VK_DESCRIPTOR_TYPE_TENSOR_ARM, 1, VK_SHADER_STAGE_ALL));
    state.bindings_.push_back(binding);
  }
  {
    const VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = 0,
        .bindingCount = (uint32_t)bindings.size(),
        .pBindings = bindings.data(),
    };
    if (vkCreateDescriptorSetLayout(vkDevice_, &dslci, nullptr, &state.dsl_) != VK_SUCCESS) {
      return fail("vkCreateDescriptorSetLayout() failed for the data graph module");
    }
    const VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &state.dsl_,
    };
    if (vkCreatePipelineLayout(vkDevice_, &plci, nullptr, &state.pipelineLayout_) != VK_SUCCESS) {
      return fail("vkCreatePipelineLayout() failed for the data graph module");
    }
  }

  std::vector<VkTensorDescriptionARM> resourceDescriptions(state.tensorDescs_.size());
  std::vector<VkDataGraphPipelineResourceInfoARM> resourceInfos(state.tensorDescs_.size());
  for (size_t i = 0; i != state.tensorDescs_.size(); i++) {
    const TensorDesc& tensorDesc = state.tensorDescs_[i];
    resourceDescriptions[i] = {
        .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
        .tiling = tensorDesc.tiling == TensorTiling_Linear ? VK_TENSOR_TILING_LINEAR_ARM : VK_TENSOR_TILING_OPTIMAL_ARM,
        .format = formatToVkFormat(tensorDesc.format),
        .dimensionCount = tensorDesc.rank,
        .pDimensions = tensorDesc.dimensions,
        .pStrides = tensorDesc.tiling == TensorTiling_Linear ? tensorDesc.strides : nullptr,
        .usage = tensorUsageToVkTensorUsage(tensorDesc.usage),
    };
    resourceInfos[i] = {
        .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_RESOURCE_INFO_ARM,
        .pNext = &resourceDescriptions[i],
        .descriptorSet = graph->inputs[i]->set,
        .binding = graph->inputs[i]->binding,
        .arrayElement = 0,
    };
  }
  std::vector<VkTensorDescriptionARM> constantDescriptions(desc.constants.size());
  std::vector<VkDataGraphPipelineConstantARM> constants(desc.constants.size());
  for (size_t i = 0; i != desc.constants.size(); i++) {
    const DataGraphConstant& c = desc.constants[i];
    const VkFormat vkFormat = lvk::formatToVkFormat(c.format);
    if (!LVK_VERIFY(c.data && c.rank > 0 && c.rank <= LVK_MAX_TENSOR_RANK && vkFormat != VK_FORMAT_UNDEFINED)) {
      return fail("Invalid data graph constant");
    }
    constantDescriptions[i] = {
        .sType = VK_STRUCTURE_TYPE_TENSOR_DESCRIPTION_ARM,
        .tiling = VK_TENSOR_TILING_LINEAR_ARM,
        .format = vkFormat,
        .dimensionCount = c.rank,
        .pDimensions = c.dimensions,
        .pStrides = nullptr,
        .usage = VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM,
    };
    constants[i] = {
        .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CONSTANT_ARM,
        .pNext = &constantDescriptions[i],
        .id = c.id,
        .pConstantData = c.data,
    };
  }
  {
    const VkDataGraphPipelineShaderModuleCreateInfoARM smci = {
        .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SHADER_MODULE_CREATE_INFO_ARM,
        .pNext = &sm->ci,
        .module = VK_NULL_HANDLE,
        .pName = graph->name,
        .pSpecializationInfo = nullptr,
        .constantCount = (uint32_t)constants.size(),
        .pConstants = constants.data(),
    };
    const VkDataGraphPipelineCreateInfoARM ci = {
        .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_CREATE_INFO_ARM,
        .pNext = &smci,
        .flags = 0,
        .layout = state.pipelineLayout_,
        .resourceInfoCount = (uint32_t)resourceInfos.size(),
        .pResourceInfos = resourceInfos.data(),
    };
    const VkResult pipelineResult =
        vkCreateDataGraphPipelinesARM(vkDevice_, VK_NULL_HANDLE, pipelineCache_, 1, &ci, nullptr, &state.pipeline_);
    if (!LVK_VERIFY(pipelineResult == VK_SUCCESS)) {
      return fail("vkCreateDataGraphPipelinesARM() failed");
    }
    if (!hasMLEmulationLayer_) {
      VK_ASSERT(lvk::setDebugObjectName(vkDevice_, VK_OBJECT_TYPE_PIPELINE, (uint64_t)state.pipeline_, state.debugName_));
    }
  }

  {
    const VkDataGraphPipelineSessionCreateInfoARM sci = {
        .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_CREATE_INFO_ARM,
        .flags = 0,
        .dataGraphPipeline = state.pipeline_,
    };
    const VkResult sessionResult = vkCreateDataGraphPipelineSessionARM(vkDevice_, &sci, nullptr, &state.session_);
    if (!LVK_VERIFY(sessionResult == VK_SUCCESS)) {
      return fail("vkCreateDataGraphPipelineSessionARM() failed");
    }
    const VkDataGraphPipelineSessionBindPointRequirementsInfoARM bpri = {
        .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENTS_INFO_ARM,
        .session = state.session_,
    };
    uint32_t numRequirements = 0;
    VK_ASSERT(vkGetDataGraphPipelineSessionBindPointRequirementsARM(vkDevice_, &bpri, &numRequirements, nullptr));
    std::vector<VkDataGraphPipelineSessionBindPointRequirementARM> requirements(
        numRequirements, {.sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_REQUIREMENT_ARM});
    VK_ASSERT(vkGetDataGraphPipelineSessionBindPointRequirementsARM(vkDevice_, &bpri, &numRequirements, requirements.data()));

    for (const VkDataGraphPipelineSessionBindPointRequirementARM& req : requirements) {
      if (req.bindPointType != VK_DATA_GRAPH_PIPELINE_SESSION_BIND_POINT_TYPE_MEMORY_ARM) {
        continue;
      }
      for (uint32_t objectIndex = 0; objectIndex != req.numObjects; objectIndex++) {
        const VkDataGraphPipelineSessionMemoryRequirementsInfoARM mri = {
            .sType = VK_STRUCTURE_TYPE_DATA_GRAPH_PIPELINE_SESSION_MEMORY_REQUIREMENTS_INFO_ARM,
            .session = state.session_,
            .bindPoint = req.bindPoint,
            .objectIndex = objectIndex,
        };
        VkMemoryRequirements2 memRequirements = {.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
        vkGetDataGraphPipelineSessionMemoryRequirementsARM(vkDevice_, &mri, &memRequirements);
        if (!memRequirements.memoryRequirements.size) {
          continue;
        }
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize memoryOffset = 0;
        if (LVK_VULKAN_USE_VMA) {
          const VmaAllocationCreateInfo vmaAllocInfo = {
              .usage = VMA_MEMORY_USAGE_UNKNOWN,
              .requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
          };
          VmaAllocation allocation = VK_NULL_HANDLE;
          VmaAllocationInfo allocInfo = {};
          const VkResult allocResult = vmaAllocateMemory(
              (VmaAllocator)getVmaAllocator(), &memRequirements.memoryRequirements, &vmaAllocInfo, &allocation, &allocInfo);
          if (!LVK_VERIFY(allocResult == VK_SUCCESS)) {
            return fail("Cannot allocate data graph session memory");
          }
          state.sessionAllocations_.push_back(allocation);
          memory = allocInfo.deviceMemory;
          memoryOffset = allocInfo.offset;
        } else {
          const VkResult allocResult =
              lvk::allocateMemory2(vkPhysicalDevice_, vkDevice_, &memRequirements, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &memory);
          if (!LVK_VERIFY(allocResult == VK_SUCCESS)) {
            return fail("Cannot allocate data graph session memory");
          }
          state.sessionMemory_.push_back(memory);
        }
        const VkBindDataGraphPipelineSessionMemoryInfoARM bindInfo = {
            .sType = VK_STRUCTURE_TYPE_BIND_DATA_GRAPH_PIPELINE_SESSION_MEMORY_INFO_ARM,
            .session = state.session_,
            .bindPoint = req.bindPoint,
            .objectIndex = objectIndex,
            .memory = memory,
            .memoryOffset = memoryOffset,
        };
        if (vkBindDataGraphPipelineSessionMemoryARM(vkDevice_, 1, &bindInfo) != VK_SUCCESS) {
          return fail("Cannot bind data graph session memory");
        }
      }
    }
  }

  {
    const VkDescriptorPoolSize poolSize = {VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                                           LVK_MAX_DATA_GRAPH_TENSOR_SETS * std::max(1u, (uint32_t)state.tensorDescs_.size())};
    const VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = 0,
        .maxSets = LVK_MAX_DATA_GRAPH_TENSOR_SETS,
        .poolSizeCount = 1,
        .pPoolSizes = &poolSize,
    };
    if (vkCreateDescriptorPool(vkDevice_, &dpci, nullptr, &state.dpool_) != VK_SUCCESS) {
      return fail("Cannot create the data graph descriptor pool");
    }
  }

  Result::setResult(outResult, Result());

  return {this, dataGraphPipelinesPool_.create(std::move(state))};
}

void lvk::VulkanContext::destroy(lvk::DataGraphPipelineHandle handle) {
  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_DESTROY);

  DataGraphPipelineState* state = dataGraphPipelinesPool_.get(handle);

  if (!state) {
    return;
  }

  destroyDataGraphPipelineState(*state);

  dataGraphPipelinesPool_.destroy(handle);
}

void lvk::CommandBuffer::tensorBarriers(const ldr::Span<TensorHandle>& tensors,
                                        VkPipelineStageFlags2 srcStage,
                                        VkPipelineStageFlags2 dstStage) {
  if (tensors.empty()) {
    return;
  }

  LVK_PROFILER_FUNCTION_COLOR(LVK_PROFILER_COLOR_BARRIER);

  const bool computeOnlyQueue = isComputeOnlyQueue();
  srcStage = stripGraphicsStages(srcStage, computeOnlyQueue);
  dstStage = stripGraphicsStages(dstStage, computeOnlyQueue);

  if (!ctx_->has_ARM_data_graph_ || computeOnlyQueue) {
    srcStage &= ~VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM;
    dstStage &= ~VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM;
  }

  std::vector<VkTensorMemoryBarrierARM> barriers;
  barriers.reserve(tensors.size());

  bool aliasesBuffer = false;

  for (TensorHandle handle : tensors) {
    const lvk::VulkanTensor* tensor = ctx_->tensorsPool_.get(handle);
    if (!LVK_VERIFY(tensor && tensor->vkTensor_)) {
      continue;
    }
    barriers.push_back({
        .sType = VK_STRUCTURE_TYPE_TENSOR_MEMORY_BARRIER_ARM,
        .srcStageMask = srcStage,
        .srcAccessMask = tensorAccessFlagsForStages(srcStage),
        .dstStageMask = dstStage,
        .dstAccessMask = tensorAccessFlagsForStages(dstStage),
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .tensor = tensor->vkTensor_,
    });
    aliasesBuffer = aliasesBuffer || tensor->aliasBuffer_.valid();
    // tensors access the memory of an aliased texture in its own layout
    const lvk::VulkanImage* img = ctx_->texturesPool_.get(tensor->aliasTexture_);
    if (img && img->vkImageLayout_ != VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM) {
      img->transitionLayout(wrapper_->cmdBuf_,
                            VK_IMAGE_LAYOUT_TENSOR_ALIASING_ARM,
                            VkImageSubresourceRange{
                                .aspectMask = img->getImageAspectFlags(),
                                .levelCount = VK_REMAINING_MIP_LEVELS,
                                .layerCount = VK_REMAINING_ARRAY_LAYERS,
                            },
                            {},
                            computeOnlyQueue);
    }
  }

  if (barriers.empty()) {
    return;
  }

  const VkTensorDependencyInfoARM tensorDependencyInfo = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_DEPENDENCY_INFO_ARM,
      .tensorMemoryBarrierCount = (uint32_t)barriers.size(),
      .pTensorMemoryBarriers = barriers.data(),
  };
  // tensor barriers do not cover accesses to the same memory through an aliased buffer
  const VkMemoryBarrier2 aliasBarrier = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = srcStage,
      .srcAccessMask = tensorAccessFlagsForStages(srcStage),
      .dstStageMask = dstStage,
      .dstAccessMask = tensorAccessFlagsForStages(dstStage),
  };
  const VkDependencyInfo dependencyInfo = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .pNext = &tensorDependencyInfo,
      .memoryBarrierCount = aliasesBuffer ? 1u : 0u,
      .pMemoryBarriers = &aliasBarrier,
  };
  vkCmdPipelineBarrier2(wrapper_->cmdBuf_, &dependencyInfo);
}

void lvk::CommandBuffer::cmdCopyTensor(TensorHandle src, TensorHandle dst) {
  LVK_PROFILER_FUNCTION();

  const lvk::VulkanTensor* srcTensor = ctx_->tensorsPool_.get(src);
  const lvk::VulkanTensor* dstTensor = ctx_->tensorsPool_.get(dst);

  if (!LVK_VERIFY(srcTensor && srcTensor->vkTensor_ && dstTensor && dstTensor->vkTensor_)) {
    return;
  }
  LVK_ASSERT_MSG(srcTensor->vkUsageFlags_ & VK_TENSOR_USAGE_TRANSFER_SRC_BIT_ARM, "The source tensor needs TensorUsageBits_TransferSrc");
  LVK_ASSERT_MSG(dstTensor->vkUsageFlags_ & VK_TENSOR_USAGE_TRANSFER_DST_BIT_ARM,
                 "The destination tensor needs TensorUsageBits_TransferDst");
  if (!LVK_VERIFY(srcTensor->rank_ == dstTensor->rank_ && srcTensor->vkFormat_ == dstTensor->vkFormat_)) {
    return;
  }
  uint64_t offsets[LVK_MAX_TENSOR_RANK] = {};
  uint64_t extent[LVK_MAX_TENSOR_RANK] = {};
  for (uint32_t i = 0; i != srcTensor->rank_; i++) {
    if (!LVK_VERIFY(srcTensor->dimensions_[i] == dstTensor->dimensions_[i])) {
      return;
    }
    extent[i] = (uint64_t)srcTensor->dimensions_[i];
  }

  tensorBarriers({src, dst}, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT);

  const VkTensorCopyARM region = {
      .sType = VK_STRUCTURE_TYPE_TENSOR_COPY_ARM,
      .dimensionCount = srcTensor->rank_,
      .pSrcOffset = offsets,
      .pDstOffset = offsets,
      .pExtent = extent,
  };
  const VkCopyTensorInfoARM copyInfo = {
      .sType = VK_STRUCTURE_TYPE_COPY_TENSOR_INFO_ARM,
      .srcTensor = srcTensor->vkTensor_,
      .dstTensor = dstTensor->vkTensor_,
      .regionCount = 1,
      .pRegions = &region,
  };
  vkCmdCopyTensorARM(wrapper_->cmdBuf_, &copyInfo);

  tensorBarriers({src, dst}, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
}

void lvk::CommandBuffer::cmdDispatchDataGraph(DataGraphPipelineHandle handle,
                                              const ldr::Span<const TensorHandle>& inputs,
                                              const ldr::Span<const TensorHandle>& outputs,
                                              const Dependencies& deps) {
  LVK_PROFILER_FUNCTION();
  LVK_PROFILER_GPU_ZONE("cmdDispatchDataGraph()", ctx_, wrapper_->cmdBuf_, LVK_PROFILER_COLOR_CMD_DISPATCH);

  LVK_ASSERT(!isRendering_);

  DataGraphPipelineState* state = ctx_->dataGraphPipelinesPool_.get(handle);

  if (!LVK_VERIFY(state && state->pipeline_ && state->session_)) {
    return;
  }
  LVK_ASSERT_MSG(!isComputeOnlyQueue(), "Data graphs are dispatched on the graphics queue");

  TensorHandle tensors[LVK_MAX_DATA_GRAPH_TENSORS] = {};
  const size_t numTensors = inputs.size() + outputs.size();
  if (!LVK_VERIFY(numTensors == state->tensorDescs_.size())) {
    return;
  }
  std::copy(inputs.begin(), inputs.end(), tensors);
  std::copy(outputs.begin(), outputs.end(), tensors + inputs.size());

  // linear tensors the data graph cannot use are replaced with their optimally tiled copies
  TensorHandle graphTensors[LVK_MAX_DATA_GRAPH_TENSORS] = {};
  for (size_t i = 0; i != numTensors; i++) {
    const VulkanTensor* tensor = ctx_->tensorsPool_.get(tensors[i]);
    graphTensors[i] = tensor && tensor->optimalTensor_.valid() ? tensor->optimalTensor_ : tensors[i];
  }

  for (size_t i = 0; i != numTensors; i++) {
    const VulkanTensor* tensor = ctx_->tensorsPool_.get(graphTensors[i]);
    if (!LVK_VERIFY(tensor && tensor->vkTensorView_)) {
      return;
    }
    const TensorDesc& d = state->tensorDescs_[i];
    bool matches = tensor->vkFormat_ == formatToVkFormat(d.format) && tensor->rank_ == d.rank &&
                   tensor->isLinear() == (d.tiling == TensorTiling_Linear) && (tensor->vkUsageFlags_ & VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM);
    for (uint32_t k = 0; matches && k != d.rank; k++) {
      matches = tensor->dimensions_[k] == d.dimensions[k] && (!tensor->isLinear() || tensor->strides_[k] == d.strides[k]);
    }
    if (!LVK_VERIFY(matches)) {
      LLOGW("Data graph `%s`: tensor %zu does not match the description the pipeline was created with\n", state->debugName_, i);
      return;
    }
  }

  const VkDescriptorSet dset = ctx_->getTensorDescriptorSet(*state, {graphTensors, numTensors});
  if (!LVK_VERIFY(dset)) {
    return;
  }

  addCrossQueueDependencies(deps);

  const VkPipelineStageFlags2 srcStages = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                          VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                          VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM;
  for (size_t i = 0; i != inputs.size(); i++) {
    if (graphTensors[i] != tensors[i]) {
      cmdCopyTensor(tensors[i], graphTensors[i]);
    }
  }
  tensorBarriers({graphTensors, numTensors}, srcStages, VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM);
  std::vector<TensorHandle> depTensors;
  for (const TensorHandle tensor : deps.tensors) {
    if (std::find(tensors, tensors + numTensors, tensor) == tensors + numTensors) {
      depTensors.push_back(tensor);
    }
  }
  tensorBarriers({depTensors.data(), depTensors.size()}, srcStages, VK_PIPELINE_STAGE_2_DATA_GRAPH_BIT_ARM);

  vkCmdBindPipeline(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM, state->pipeline_);
  vkCmdBindDescriptorSets(wrapper_->cmdBuf_, VK_PIPELINE_BIND_POINT_DATA_GRAPH_ARM, state->pipelineLayout_, 0, 1, &dset, 0, nullptr);
  vkCmdDispatchDataGraphARM(wrapper_->cmdBuf_, state->session_, nullptr);

  for (size_t i = inputs.size(); i != numTensors; i++) {
    if (graphTensors[i] != tensors[i]) {
      cmdCopyTensor(graphTensors[i], tensors[i]);
    }
  }

  lastPipelineBound_ = VK_NULL_HANDLE;
}
