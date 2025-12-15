/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>

#include <ldrutils/lutils/Handle.h>
#include <ldrutils/lutils/Span.h>

// clang-format off
#if defined(LVK_WITH_MINILOG)
  #include <minilog/minilog.h>
#else
  #if !defined(MINILOG_LOG_PROC)
    #define MINILOG_LOG_PROC(...)
  #endif
  #if !defined(LLOGP)
    #define LLOGP(...)
  #endif
  #if !defined(LLOGD)
    #define LLOGD(...)
  #endif
  #if !defined(LLOGL)
    #define LLOGL(...)
  #endif
  #if !defined(LLOGW)
    #define LLOGW(...)
  #endif
  #if !defined(LLOGE)
    #define LLOGE(...)
  #endif
#endif
// clang-format on

#if defined(ANDROID)
#include <android/native_window.h>
#endif

#define VMA_VULKAN_VERSION 1003000
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1

// set to 1 to see very verbose debug console logs with Vulkan commands
#define LVK_VULKAN_PRINT_COMMANDS 0

#if !defined(VK_NO_PROTOTYPES)
#define VK_NO_PROTOTYPES 1
#endif // !defined(VK_NO_PROTOTYPES)

// enable to use VulkanMemoryAllocator (VMA)
#define LVK_VULKAN_USE_VMA 1

#include <volk.h>
#include <vk_mem_alloc.h>

// clang-format off
#if defined(LVK_WITH_TRACY)
  #include "tracy/Tracy.hpp"
  // predefined RGB colors for "heavy" point-of-interest operations
  #define LVK_PROFILER_COLOR_WAIT 0xff0000
  #define LVK_PROFILER_COLOR_SUBMIT 0x0000ff
  #define LVK_PROFILER_COLOR_PRESENT 0x00ff00
  #define LVK_PROFILER_COLOR_CREATE 0xff6600
  #define LVK_PROFILER_COLOR_DESTROY 0xffa500
  #define LVK_PROFILER_COLOR_BARRIER 0xffffff
  #define LVK_PROFILER_COLOR_CMD_DRAW 0x8b0000
  #define LVK_PROFILER_COLOR_CMD_COPY 0x8b0a50
  #define LVK_PROFILER_COLOR_CMD_RTX 0x8b0000
  #define LVK_PROFILER_COLOR_CMD_DISPATCH 0x8b0000
  //
  #define LVK_PROFILER_FUNCTION() ZoneScoped
  #define LVK_PROFILER_FUNCTION_COLOR(color) ZoneScopedC(color)
  #define LVK_PROFILER_ZONE(name, color) \
    {                                    \
      ZoneScopedC(color);                \
      ZoneName(name, strlen(name))
  #define LVK_PROFILER_ZONE_END() }
  #define LVK_PROFILER_THREAD(name) tracy::SetThreadName(name)
  #define LVK_PROFILER_FRAME(name) FrameMarkNamed(name)
#else
  #define LVK_PROFILER_FUNCTION()
  #define LVK_PROFILER_FUNCTION_COLOR(color)
  #define LVK_PROFILER_ZONE(name, color) {
  #define LVK_PROFILER_ZONE_END() }
  #define LVK_PROFILER_THREAD(name)
  #define LVK_PROFILER_FRAME(name)
#endif // LVK_WITH_TRACY
// clang-format on

#define LVK_ARRAY_NUM_ELEMENTS(x) (sizeof(x) / sizeof((x)[0]))

namespace lvk {

class IContext;

bool Assert(bool cond, const char* file, int line, const char* format, ...);

// specialized with dummy structs for type safety
using ComputePipelineHandle = ldr::Handle<struct ComputePipeline>;
using RenderPipelineHandle = ldr::Handle<struct RenderPipeline>;
using RayTracingPipelineHandle = ldr::Handle<struct RayTracingPipeline>;
using ShaderModuleHandle = ldr::Handle<struct ShaderModule>;
using SamplerHandle = ldr::Handle<struct Sampler>;
using BufferHandle = ldr::Handle<struct Buffer>;
using TextureHandle = ldr::Handle<struct Texture>;
using QueryPoolHandle = ldr::Handle<struct QueryPool>;
using AccelStructHandle = ldr::Handle<struct AccelerationStructure>;
using TensorHandle = ldr::Handle<struct Tensor>;
using DataGraphPipelineHandle = ldr::Handle<struct DataGraphPipeline>;

// forward declarations to access incomplete type IContext
void destroy(lvk::IContext* ctx, lvk::ComputePipelineHandle handle);
void destroy(lvk::IContext* ctx, lvk::RenderPipelineHandle handle);
void destroy(lvk::IContext* ctx, lvk::RayTracingPipelineHandle handle);
void destroy(lvk::IContext* ctx, lvk::ShaderModuleHandle handle);
void destroy(lvk::IContext* ctx, lvk::SamplerHandle handle);
void destroy(lvk::IContext* ctx, lvk::BufferHandle handle);
void destroy(lvk::IContext* ctx, lvk::TextureHandle handle);
void destroy(lvk::IContext* ctx, lvk::QueryPoolHandle handle);
void destroy(lvk::IContext* ctx, lvk::AccelStructHandle handle);
void destroy(lvk::IContext* ctx, lvk::TensorHandle handle);
void destroy(lvk::IContext* ctx, lvk::DataGraphPipelineHandle handle);

template<typename HandleType>
class Holder final {
 public:
  Holder() = default;
  Holder(lvk::IContext* ctx, HandleType handle) : ctx_(ctx), handle_(handle) {}
  ~Holder() {
    lvk::destroy(ctx_, handle_);
  }
  Holder(const Holder&) = delete;
  Holder(Holder&& other) : ctx_(other.ctx_), handle_(other.handle_) {
    other.ctx_ = nullptr;
    other.handle_ = HandleType{};
  }
  Holder& operator=(const Holder&) = delete;
  Holder& operator=(Holder&& other) {
    std::swap(ctx_, other.ctx_);
    std::swap(handle_, other.handle_);
    return *this;
  }
  Holder& operator=(std::nullptr_t) {
    this->reset();
    return *this;
  }

  inline operator HandleType() const {
    return handle_;
  }

  bool valid() const {
    return handle_.valid();
  }

  bool empty() const {
    return handle_.empty();
  }

  void reset() {
    lvk::destroy(ctx_, handle_);
    ctx_ = nullptr;
    handle_ = HandleType{};
  }

  HandleType release() {
    ctx_ = nullptr;
    return std::exchange(handle_, HandleType{});
  }

  uint32_t gen() const {
    return handle_.gen();
  }
  uint32_t index() const {
    return handle_.index();
  }
  void* indexAsVoid() const {
    return handle_.indexAsVoid();
  }
  void* handleAsVoid() const {
    return handle_.handleAsVoid();
  }

 private:
  lvk::IContext* ctx_ = nullptr;
  HandleType handle_ = {};
};

} // namespace lvk

// clang-format off
#if !defined(NDEBUG) && (defined(DEBUG) || defined(_DEBUG) || defined(__DEBUG))
  #define LVK_VERIFY(cond) ::lvk::Assert((cond), __FILE__, __LINE__, #cond)
  #define LVK_ASSERT(cond) (void)LVK_VERIFY(cond)
  #define LVK_ASSERT_MSG(cond, format, ...) (void)::lvk::Assert((cond), __FILE__, __LINE__, (format), ##__VA_ARGS__)
#else
  #define LVK_VERIFY(cond) (cond)
  #define LVK_ASSERT(cond)
  #define LVK_ASSERT_MSG(cond, format, ...)
#endif
// clang-format on

namespace lvk {

enum { LVK_MAX_COLOR_ATTACHMENTS = 8 };
enum { LVK_MAX_MIP_LEVELS = 16 };

inline bool isQuarterTurn(VkSurfaceTransformFlagBitsKHR transform) {
  return transform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR || transform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR;
}

inline void getSurfaceTransformRotation(VkSurfaceTransformFlagBitsKHR transform, float& outCos, float& outSin) {
  switch (transform) {
  case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
    outCos = 0.0f;
    outSin = -1.0f;
    break;
  case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
    outCos = -1.0f;
    outSin = 0.0f;
    break;
  case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
    outCos = 0.0f;
    outSin = 1.0f;
    break;
  default:
    outCos = 1.0f;
    outSin = 0.0f;
    break;
  }
}

enum TextureType : uint8_t {
  TextureType_2D,
  TextureType_3D,
  TextureType_Cube,
};

enum StorageType {
  StorageType_Device,
  StorageType_HostVisible,
  StorageType_Memoryless,
};

struct Result {
  enum class Code {
    Ok,
    ArgumentOutOfRange,
    RuntimeError,
  };

  Code code = Code::Ok;
  const char* message = "";
  explicit Result() = default;
  explicit Result(Code code, const char* message = "") : code(code), message(message) {}

  bool isOk() const {
    return code == Result::Code::Ok;
  }

  static void setResult(Result* outResult, Code code, const char* message = "") {
    if (outResult) {
      outResult->code = code;
      outResult->message = message;
    }
  }

  static void setResult(Result* outResult, const Result& sourceResult) {
    if (outResult) {
      *outResult = sourceResult;
    }
  }
};

struct ScissorRect {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t width = 0;
  uint32_t height = 0;
};

struct Dimensions {
  uint32_t width = 1;
  uint32_t height = 1;
  uint32_t depth = 1;
  inline Dimensions divide1D(uint32_t v) const {
    return {.width = width / v, .height = height, .depth = depth};
  }
  inline Dimensions divide2D(uint32_t v) const {
    return {.width = width / v, .height = height / v, .depth = depth};
  }
  inline Dimensions divide3D(uint32_t v) const {
    return {.width = width / v, .height = height / v, .depth = depth / v};
  }
  inline bool operator==(const Dimensions& other) const {
    return width == other.width && height == other.height && depth == other.depth;
  }
};

struct Viewport {
  float x = 0.0f;
  float y = 0.0f;
  float width = 1.0f;
  float height = 1.0f;
  float minDepth = 0.0f;
  float maxDepth = 1.0f;
};

struct SamplerStateDesc {
  VkFilter minFilter = VK_FILTER_LINEAR;
  VkFilter magFilter = VK_FILTER_LINEAR;
  VkSamplerMipmapMode mipMap = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  VkSamplerAddressMode wrapU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  VkSamplerAddressMode wrapV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  VkSamplerAddressMode wrapW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
  VkCompareOp depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
  uint8_t mipLodMin = 0;
  uint8_t mipLodMax = LVK_MAX_MIP_LEVELS - 1;
  uint8_t maxAnisotropic = 1;
  bool depthCompareEnabled = false;
  const char* debugName = "";
};

struct StencilFaceState {
  VkStencilOp stencilFailureOp = VK_STENCIL_OP_KEEP;
  VkStencilOp depthFailureOp = VK_STENCIL_OP_KEEP;
  VkStencilOp depthStencilPassOp = VK_STENCIL_OP_KEEP;
  VkCompareOp stencilCompareOp = VK_COMPARE_OP_ALWAYS;
  uint32_t readMask = (uint32_t)~0;
  uint32_t writeMask = (uint32_t)~0;
  uint32_t reference = 0;
};

struct StencilState {
  bool enable = false;
  StencilFaceState front = {};
  StencilFaceState back = {};
};

struct DepthState {
  VkCompareOp compareOp = VK_COMPARE_OP_ALWAYS;
  bool isDepthWriteEnabled = false;
  bool isDepthBoundsTestEnabled = false; // requires `IContext::supportsDepthBounds()`; set the range with `cmdSetDepthBounds()`
};

enum VertexFormat : uint8_t {
  VertexFormat_Invalid = 0,

  VertexFormat_Float1,
  VertexFormat_Float2,
  VertexFormat_Float3,
  VertexFormat_Float4,

  VertexFormat_Byte1,
  VertexFormat_Byte2,
  VertexFormat_Byte3,
  VertexFormat_Byte4,

  VertexFormat_UByte1,
  VertexFormat_UByte2,
  VertexFormat_UByte3,
  VertexFormat_UByte4,

  VertexFormat_Short1,
  VertexFormat_Short2,
  VertexFormat_Short3,
  VertexFormat_Short4,

  VertexFormat_UShort1,
  VertexFormat_UShort2,
  VertexFormat_UShort3,
  VertexFormat_UShort4,

  VertexFormat_Byte2Norm,
  VertexFormat_Byte4Norm,

  VertexFormat_UByte2Norm,
  VertexFormat_UByte4Norm,

  VertexFormat_Short2Norm,
  VertexFormat_Short4Norm,

  VertexFormat_UShort2Norm,
  VertexFormat_UShort4Norm,

  VertexFormat_Int1,
  VertexFormat_Int2,
  VertexFormat_Int3,
  VertexFormat_Int4,

  VertexFormat_UInt1,
  VertexFormat_UInt2,
  VertexFormat_UInt3,
  VertexFormat_UInt4,

  VertexFormat_HalfFloat1,
  VertexFormat_HalfFloat2,
  VertexFormat_HalfFloat3,
  VertexFormat_HalfFloat4,

  VertexFormat_Int_2_10_10_10_REV,
};

enum Format : uint8_t {
  Format_Invalid = 0,

  Format_R_UN8,
  Format_R_UI8,
  Format_R_I8,
  Format_R_UI16,
  Format_R_I16,
  Format_R_UI32,
  Format_R_I32,
  Format_R_UN16,
  Format_R_F16,
  Format_R_F32,

  Format_A_UN8,

  Format_RG_UN8,
  Format_RG_UI8,
  Format_RG_I8,
  Format_RG_UI16,
  Format_RG_I16,
  Format_RG_UI32,
  Format_RG_I32,
  Format_RG_UN16,
  Format_RG_F16,
  Format_RG_F32,

  Format_RGBA_UN8,
  Format_RGBA_SN8,
  Format_RGBA_UI8,
  Format_RGBA_I8,
  Format_RGBA_UI16,
  Format_RGBA_I16,
  Format_RGBA_UI32,
  Format_RGBA_I32,
  Format_RGBA_UN16,
  Format_RGBA_F16,
  Format_RGBA_F32,
  Format_RGBA_SRGB8,

  Format_BGRA_UN8,
  Format_BGRA_UI8,
  Format_BGRA_SRGB8,

  Format_A2B10G10R10_UN,
  Format_A2R10G10B10_UN,
  Format_A1B5G5R5_UN,
  Format_R4G4B4A4_UN,
  Format_R5G5B5A1_UN,
  Format_R5G6B5_UN,

  // packed floating-point formats, as used for HDR render targets and irradiance data
  Format_B10G11R11_UF,
  Format_E5B9G9R9_UF,

  Format_ETC2_RGB8,
  Format_ETC2_SRGB8,
  Format_EAC_RG11,
  Format_BC1_RGB,
  Format_BC1_SRGB,
  Format_BC1_RGBA,
  Format_BC1_SRGBA,
  Format_BC2_RGBA,
  Format_BC2_SRGBA,
  Format_BC3_RGBA,
  Format_BC3_SRGBA,
  Format_BC4_R,
  Format_BC5_RG, // 2-channel block compression (tangent-space normal maps etc)
  Format_BC5_RG_SN, // signed variant of `Format_BC5_RG`
  Format_BC7_RGBA,
  Format_BC7_SRGBA,
  Format_ASTC_4x4_RGBA, // requires `textureCompressionASTC_LDR`
  Format_ASTC_4x4_SRGBA, // requires `textureCompressionASTC_LDR`
  Format_ASTC_5x5_RGBA, // requires `textureCompressionASTC_LDR`
  Format_ASTC_5x5_SRGBA, // requires `textureCompressionASTC_LDR`
  Format_ASTC_6x6_RGBA, // requires `textureCompressionASTC_LDR`
  Format_ASTC_6x6_SRGBA, // requires `textureCompressionASTC_LDR`

  Format_Z_UN16,
  Format_Z_UN24,
  Format_Z_F32,
  Format_Z_UN24_S_UI8,
  Format_Z_F32_S_UI8,
  Format_S_UI8, // stencil-only

  Format_YUV_NV12,
  Format_YUV_420p,
};

enum ShaderStage : uint8_t {
  Stage_Vert,
  Stage_Tesc,
  Stage_Tese,
  Stage_Geom,
  Stage_Frag,
  Stage_Comp,
  Stage_Task,
  Stage_Mesh,
  // ray tracing
  Stage_RayGen,
  Stage_AnyHit,
  Stage_ClosestHit,
  Stage_Miss,
  Stage_Intersection,
  Stage_Callable,
  // VK_ARM_data_graph
  Stage_DataGraph,
};

struct StageAccess {
  VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_NONE;
  VkAccessFlags2 access = VK_ACCESS_2_NONE;
};

struct VertexInput final {
  enum { LVK_VERTEX_ATTRIBUTES_MAX = 16 };
  enum { LVK_VERTEX_BUFFER_MAX = 16 };
  struct VertexAttribute final {
    uint32_t location = 0; // a buffer which contains this attribute stream
    uint32_t binding = 0;
    VertexFormat format = VertexFormat_Invalid; // per-element format
    uintptr_t offset = 0; // an offset where the first element of this attribute stream starts
  } attributes[LVK_VERTEX_ATTRIBUTES_MAX];
  struct VertexInputBinding final {
    uint32_t stride = 0;
    VkVertexInputRate inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
  } inputBindings[LVK_VERTEX_BUFFER_MAX];

  // clang-format off
  uint32_t getNumAttributes() const {
    uint32_t n = 0;
    while (n < LVK_VERTEX_ATTRIBUTES_MAX && attributes[n].format != VertexFormat_Invalid) n++;
    return n;
  }
  uint32_t getNumInputBindings() const {
    uint32_t n = 0;
    while (n < LVK_VERTEX_BUFFER_MAX && inputBindings[n].stride) n++;
    return n;
  }
  // clang-format on

  uint32_t getVertexSize() const;
};

struct ColorAttachment {
  Format format = Format_Invalid;
  bool blendEnabled = false;
  VkBlendOp rgbBlendOp = VK_BLEND_OP_ADD;
  VkBlendOp alphaBlendOp = VK_BLEND_OP_ADD;
  VkBlendFactor srcRGBBlendFactor = VK_BLEND_FACTOR_ONE;
  VkBlendFactor srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
  VkBlendFactor dstRGBBlendFactor = VK_BLEND_FACTOR_ZERO;
  VkBlendFactor dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
  VkColorComponentFlags colorWriteMask =
      VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
};

struct ShaderModuleDesc {
  ShaderStage stage = Stage_Frag;
  const char* data = nullptr;
  size_t dataSize = 0; // if `dataSize` is non-zero, interpret `data` as binary SPIR-V shader data
  bool optimizeSPIRV = true;
  const char* entryPointName = nullptr;
  const char* debugName = "";

  ShaderModuleDesc(const char* source, lvk::ShaderStage stage, const char* debugName) : stage(stage), data(source), debugName(debugName) {}
  ShaderModuleDesc(const char* source, const char* entryPointName, lvk::ShaderStage stage, const char* debugName)
  : stage(stage)
  , data(source)
  , entryPointName(entryPointName)
  , debugName(debugName) {}
  ShaderModuleDesc(const void* data, size_t dataLength, lvk::ShaderStage stage, const char* debugName)
  : stage(stage)
  , data(static_cast<const char*>(data))
  , dataSize(dataLength)
  , debugName(debugName) {
    LVK_ASSERT(dataSize);
  }
};

struct SpecializationConstantEntry {
  uint32_t constantId = 0;
  uint32_t offset = 0; // offset within SpecializationConstantDesc::data
  size_t size = 0;
};

struct SpecializationConstantDesc {
  enum { LVK_SPECIALIZATION_CONSTANTS_MAX = 16 };
  SpecializationConstantEntry entries[LVK_SPECIALIZATION_CONSTANTS_MAX] = {};
  const void* data = nullptr;
  size_t dataSize = 0;
  uint32_t getNumSpecializationConstants() const {
    uint32_t n = 0;
    while (n < LVK_SPECIALIZATION_CONSTANTS_MAX && entries[n].size) {
      n++;
    }
    return n;
  }
};

struct RenderPipelineDesc final {
  VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

  lvk::VertexInput vertexInput;

  ShaderModuleHandle smVert;
  ShaderModuleHandle smTesc;
  ShaderModuleHandle smTese;
  ShaderModuleHandle smGeom;
  ShaderModuleHandle smTask;
  ShaderModuleHandle smMesh;
  ShaderModuleHandle smFrag;

  SpecializationConstantDesc specInfo = {};

  const char* entryPointVert = "main";
  const char* entryPointTesc = "main";
  const char* entryPointTese = "main";
  const char* entryPointGeom = "main";
  const char* entryPointTask = "main";
  const char* entryPointMesh = "main";
  const char* entryPointFrag = "main";

  ColorAttachment color[LVK_MAX_COLOR_ATTACHMENTS] = {};
  Format depthFormat = Format_Invalid;
  Format stencilFormat = Format_Invalid;

  VkCullModeFlags cullMode = VK_CULL_MODE_NONE;
  VkFrontFace frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  VkPolygonMode polygonMode = VK_POLYGON_MODE_FILL;
  bool provokingVertexLast = false; // requires `VK_EXT_provoking_vertex`

  uint32_t samplesCount = 1u;
  uint32_t patchControlPoints = 0;
  float minSampleShading = 0.0f;
  bool alphaToCoverage = false;

  const char* debugName = "";

  uint32_t getNumColorAttachments() const {
    uint32_t n = 0;
    while (n < LVK_MAX_COLOR_ATTACHMENTS && color[n].format != Format_Invalid) {
      n++;
    }
    return n;
  }
};

struct ComputePipelineDesc final {
  ShaderModuleHandle smComp;
  SpecializationConstantDesc specInfo = {};
  const char* entryPoint = "main";
  const char* debugName = "";
};

// a single hit group - one "material" worth of shaders
struct RayTracingHitGroupDesc final {
  ShaderModuleHandle smClosestHit = {};
  ShaderModuleHandle smAnyHit = {};
  ShaderModuleHandle smIntersection = {};
};

struct RayTracingPipelineDesc final {
  ldr::Span<ShaderModuleHandle> smRayGen = {}; // typically just one, but spec allows more
  ldr::Span<ShaderModuleHandle> smMiss = {}; // index 0 for primary rays, 1 for shadow rays, etc
  ldr::Span<ShaderModuleHandle> smCallable = {};
  ldr::Span<RayTracingHitGroupDesc> hitGroups = {}; // hit groups - one per material
  SpecializationConstantDesc specInfo = {};
  uint32_t maxRecursionDepth = 0; // 0 = ContextConfig::maxRayRecursionDepth
  uint32_t stackSize = 0; // in bytes; 0 = driver default
  bool opacityMicromaps = false; // required to trace BLASes with opacity micromaps, see `IContext::supportsOpacityMicromap()`
  const char* debugName = "";
};

struct RenderPass final {
  struct AttachmentDesc final {
    VkAttachmentLoadOp loadOp = VK_ATTACHMENT_LOAD_OP_MAX_ENUM; // invalid default value to detect uninitialized attachments
    VkAttachmentStoreOp storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkResolveModeFlagBits resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    uint8_t layer = 0;
    uint8_t level = 0;
    VkClearColorValue clearColor = {.float32 = {0.0f, 0.0f, 0.0f, 0.0f}};
    float clearDepth = 1.0f;
    uint32_t clearStencil = 0;
  };

  AttachmentDesc color[LVK_MAX_COLOR_ATTACHMENTS] = {};
  AttachmentDesc depth = {.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE};
  AttachmentDesc stencil = {.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE};

  uint32_t layerCount = 1;
  uint32_t viewMask = 0;
  // the render area of an attachmentless render pass - both must be set explicitly, there is no attachment to derive them from
  uint32_t attachmentlessWidth = 0;
  uint32_t attachmentlessHeight = 0;

  uint32_t getNumColorAttachments() const {
    uint32_t n = 0;
    while (n < LVK_MAX_COLOR_ATTACHMENTS && color[n].loadOp != VK_ATTACHMENT_LOAD_OP_MAX_ENUM) {
      n++;
    }
    return n;
  }
};

struct Framebuffer final {
  struct AttachmentDesc {
    TextureHandle texture;
    TextureHandle resolveTexture;
  };

  AttachmentDesc color[LVK_MAX_COLOR_ATTACHMENTS] = {};
  AttachmentDesc depthStencil;
  TextureHandle fragmentDensityMap; // optional RG_UN8 map for VK_EXT_fragment_density_map; with TextureUsageBits_FragmentDensityMap
  TextureHandle shadingRateAttachment; // optional R_UI8 map for VK_KHR_fragment_shading_rate; with TextureUsageBits_ShadingRateAttachment
  Dimensions shadingRateAttachmentTexelSize; // size in pixels of one texel of `shadingRateAttachment`

  const char* debugName = "";

  uint32_t getNumColorAttachments() const {
    uint32_t n = 0;
    while (n < LVK_MAX_COLOR_ATTACHMENTS && color[n].texture) {
      n++;
    }
    return n;
  }
};

enum BufferUsageBits : uint8_t {
  BufferUsageBits_Index = 1 << 0,
  BufferUsageBits_Vertex = 1 << 1,
  BufferUsageBits_Uniform = 1 << 2,
  BufferUsageBits_Storage = 1 << 3,
  BufferUsageBits_Indirect = 1 << 4,
  // ray tracing
  BufferUsageBits_ShaderBindingTable = 1 << 5,
  BufferUsageBits_AccelStructBuildInputReadOnly = 1 << 6,
  BufferUsageBits_AccelStructStorage = 1 << 7
};

using BufferUsageFlags = uint8_t;

struct BufferDesc final {
  BufferUsageFlags usage = 0;
  StorageType storage = StorageType_HostVisible;
  size_t size = 0;
  const void* data = nullptr;
  const char* debugName = "";
};

struct Offset3D {
  int32_t x = 0;
  int32_t y = 0;
  int32_t z = 0;
};

struct TextureLayers {
  uint32_t mipLevel = 0;
  uint32_t layer = 0;
  uint32_t numLayers = 1;
};

struct TextureRangeDesc {
  Offset3D offset = {};
  Dimensions dimensions = {1, 1, 1};
  uint32_t layer = 0;
  uint32_t numLayers = 1;
  uint32_t mipLevel = 0;
  uint32_t numMipLevels = 1;
};

enum TextureUsageBits : uint8_t {
  TextureUsageBits_Sampled = 1 << 0,
  TextureUsageBits_Storage = 1 << 1,
  TextureUsageBits_Attachment = 1 << 2,
  TextureUsageBits_InputAttachment = 1 << 3,
  TextureUsageBits_FragmentDensityMap = 1 << 4,
  TextureUsageBits_ShadingRateAttachment = 1 << 5,
  TextureUsageBits_TensorAliasing = 1 << 6,
};

using TextureUsageFlags = uint8_t;

struct TextureDesc {
  TextureType type = TextureType_2D;
  Format format = Format_Invalid;

  Dimensions dimensions = {1, 1, 1};
  uint32_t numLayers = 1;
  uint32_t numSamples = 1;
  TextureUsageFlags usage = TextureUsageBits_Sampled;
  uint32_t numMipLevels = 1;
  StorageType storage = StorageType_Device;
  VkComponentMapping components = {};
  bool mutableFormat = false; // views can reinterpret it as any color format of the same size; may disable compression
  const void* data = nullptr;
  uint32_t dataNumMipLevels = 1; // how many mip-levels we want to upload
  bool generateMipmaps = false; // generate mip-levels immediately, valid only with non-null data
  const char* debugName = "";
};

struct TextureViewDesc {
  TextureType type = TextureType_2D;
  uint32_t layer = 0;
  uint32_t numLayers = 1;
  uint32_t mipLevel = 0;
  uint32_t numMipLevels = 1;
  VkComponentMapping components = {};
  // Shader-visible views expose exactly one aspect, so a combined depth/stencil texture needs one selected:
  //   VK_IMAGE_ASPECT_NONE: color for color formats, depth for any format carrying a depth aspect, stencil for stencil-only formats
  //   VK_IMAGE_ASPECT_DEPTH_BIT or VK_IMAGE_ASPECT_STENCIL_BIT
  //   VK_IMAGE_ASPECT_PLANE_0_BIT..VK_IMAGE_ASPECT_PLANE_2_BIT: a single plane of a multi-planar texture, sampled as an ordinary
  //     color texture with the plane's own format (`Format_YUV_NV12`: R_UN8+RG_UN8 and `Format_YUV_420p`: R_UN8+R_UN8) and
  //     without a YCbCr conversion
  VkImageAspectFlagBits aspect = VK_IMAGE_ASPECT_NONE;
  Format format = Format_Invalid; // another format of the same size needs `TextureDesc::mutableFormat`; Format_Invalid inherits it
};

struct AccelStructInstance {
  VkTransformMatrixKHR transform;
  uint32_t instanceCustomIndex : 24 = 0;
  uint32_t mask : 8 = 0xff;
  uint32_t instanceShaderBindingTableRecordOffset : 24 = 0;
  uint32_t flags : 8 = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR; // VkGeometryInstanceFlagsKHR
  uint64_t accelerationStructureReference = 0;
};

struct AccelStructDesc {
  // VK_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_KHR requires `IContext::supportsOpacityMicromap()`
  VkAccelerationStructureTypeKHR type = VK_ACCELERATION_STRUCTURE_TYPE_MAX_ENUM_KHR; // invalid default value to detect uninitialized descs
  VkGeometryTypeKHR geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
  VkGeometryFlagsKHR geometryFlags = VK_GEOMETRY_OPAQUE_BIT_KHR;

  VertexFormat vertexFormat = VertexFormat_Invalid;
  BufferHandle vertexBuffer;
  uint32_t vertexStride = 0; // zero means the size of `vertexFormat`
  uint32_t numVertices = 0;
  VkIndexType indexType = VK_INDEX_TYPE_UINT32;
  BufferHandle indexBuffer;
  BufferHandle transformBuffer;
  BufferHandle instancesBuffer;
  AccelStructHandle micromap; // BLAS: optional
  BufferHandle micromapIndexBuffer; // BLAS: indices into `micromap` triangles or `VkOpacityMicromapSpecialIndexKHR` values
  // packed micro-triangle states, 1 bit (2-state) or 2 bits (4-state) each, in bird curve order:
  // 0 transparent, 1 opaque, 2 unknown-transparent, 3 unknown-opaque (unknown states go to any-hit shaders or ray query candidates)
  BufferHandle micromapData;
  BufferHandle micromapTriangles; // VkMicromapTriangleKHR[]: `dataOffset` is in bytes into `micromapData`
  VkIndexType micromapIndexType = VK_INDEX_TYPE_UINT32;
  uint32_t micromapIndexOffset = 0; // in bytes
  const VkMicromapUsageKHR* micromapUsageCounts = nullptr; // how many triangles use each subdivision level and format
  uint32_t micromapNumUsageCounts = 0;
  VkAccelerationStructureBuildRangeInfoKHR buildRange = {};
  VkBuildAccelerationStructureFlagsKHR buildFlags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  const char* debugName = "";
};

enum { LVK_MAX_TENSOR_RANK = 6 };
enum { LVK_MAX_DATA_GRAPH_TENSORS = 16 };
enum { LVK_MAX_DATA_GRAPH_TENSOR_SETS = 8 };

struct TensorDesc {
  Format format = Format_Invalid;
  uint32_t rank = 0;
  int64_t dimensions[LVK_MAX_TENSOR_RANK] = {};
  int64_t strides[LVK_MAX_TENSOR_RANK] = {};
  VkTensorTilingARM tiling = VK_TENSOR_TILING_OPTIMAL_ARM;
  VkTensorUsageFlagsARM usage = VK_TENSOR_USAGE_DATA_GRAPH_BIT_ARM;
  StorageType storage = StorageType_Device;
  const void* data = nullptr;
  const char* debugName = "";
};

[[nodiscard]] uint64_t getTensorNumElements(const TensorDesc& desc);
[[nodiscard]] uint64_t getTensorDataSize(const TensorDesc& desc);

struct DataGraphConstant final {
  uint32_t id = 0;
  Format format = Format_Invalid;
  uint32_t rank = 0;
  int64_t dimensions[LVK_MAX_TENSOR_RANK] = {};
  const void* data = nullptr;
};

struct DataGraphPipelineDesc final {
  ShaderModuleHandle smGraph;
  const char* entryPoint = "main";
  ldr::Span<const TensorDesc> inputs = {};
  ldr::Span<const TensorDesc> outputs = {};
  ldr::Span<const DataGraphConstant> constants = {};
  const char* debugName = "";
};

struct SubmitHandle {
  union {
    struct {
      uint64_t queueFamilyIndex_ : 16; // Vulkan queue family this submission ran on; makes a handle self-describing
      uint64_t value_            : 48; // value signaled on that queue's timeline semaphore once this submission completes
    };
    uint64_t handle_ = 0;
  };
  bool empty() const {
    return value_ == 0;
  }
  uint64_t handle() const {
    return handle_;
  }
};

static_assert(sizeof(SubmitHandle) == sizeof(uint64_t));

struct Dependencies {
  ldr::Span<TextureHandle> sampledImages = {};
  ldr::Span<TextureHandle> storageImages = {};
  ldr::Span<BufferHandle> buffers = {};
  // stages that wrote `buffers` before this command; add more if `buffers` were written by other stages
  VkPipelineStageFlags2 buffersSrcStages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  ldr::Span<TextureHandle> inputAttachments = {};
  ldr::Span<TensorHandle> tensors = {};
  // Cross-queue waits only: dependencies on work submitted to the *other* queue. Same-queue ordering is already
  // guaranteed automatically (by barriers within a command buffer and by the intra-queue chain between submits).
  ldr::Span<SubmitHandle> waitCompute = {}; // async-compute work a graphics submit must wait for
  ldr::Span<SubmitHandle> waitGraphics = {}; // graphics work an async-compute submit must wait for
};

// A global memory and execution barrier for the hazards not covered by `Dependencies`
// Image layouts are not changed by this: use `Dependencies` or `cmdTransitionToShaderReadOnly()`
struct Barrier {
  VkPipelineStageFlags2 srcStages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkAccessFlags2 srcAccess = 0;
  VkPipelineStageFlags2 dstStages = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkAccessFlags2 dstAccess = 0;
};

class ICommandBuffer {
 public:
  virtual ~ICommandBuffer() = default;

  virtual void cmdBarrier(const Barrier& barrier) = 0; // don't call between cmdBeginRendering()/cmdEndRendering()
  virtual void cmdTransitionToGeneral(const ldr::Span<TextureHandle>& textures, const lvk::StageAccess& extraDstAccess) const = 0;
  virtual void cmdTransitionToShaderReadOnly(const ldr::Span<TextureHandle>& textures, const lvk::StageAccess& extraDstAccess) const = 0;
  // no extraDstStage parameter: this is only used within a render pass
  virtual void cmdTransitionToRenderingLocalRead(const ldr::Span<TextureHandle>& textures) const = 0;

  virtual void cmdPushDebugGroupLabel(const char* label, uint32_t colorRGBA = 0xffffffff) const = 0;
  virtual void cmdInsertDebugEventLabel(const char* label, uint32_t colorRGBA = 0xffffffff) const = 0;
  virtual void cmdPopDebugGroupLabel() const = 0;

  virtual void cmdBindRayTracingPipeline(lvk::RayTracingPipelineHandle handle) = 0;

  virtual void cmdBindComputePipeline(lvk::ComputePipelineHandle handle) = 0;
  virtual void cmdDispatch(const Dimensions& groupCount, const Dependencies& deps = {}) = 0;
  virtual void cmdDispatchIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset = 0, const Dependencies& deps = {}) = 0;

  virtual void cmdBeginRendering(const lvk::RenderPass& renderPass, const lvk::Framebuffer& desc, const Dependencies& deps = {}) = 0;
  virtual void cmdEndRendering() = 0;
  virtual void cmdNextSubpass() = 0;

  virtual void cmdBindViewport(const Viewport& viewport) = 0;
  virtual void cmdBindScissorRect(const ScissorRect& rect) = 0;

  virtual void cmdBindRenderPipeline(lvk::RenderPipelineHandle handle) = 0;
  virtual void cmdBindDepthState(const DepthState& state) = 0;
  virtual void cmdBindStencilState(const StencilState& state) = 0;

  virtual void cmdBindVertexBuffer(uint32_t index, BufferHandle buffer, uint64_t bufferOffset = 0, uint64_t bufferSize = VK_WHOLE_SIZE) = 0;
  virtual void cmdBindIndexBuffer(BufferHandle indexBuffer,
                                  VkIndexType indexType,
                                  uint64_t bufferOffset = 0,
                                  uint64_t bufferSize = VK_WHOLE_SIZE) = 0;
  virtual void cmdPushConstants(const void* data, size_t size, size_t offset = 0) = 0;
  template<typename Struct>
  void cmdPushConstants(const Struct& data, size_t offset = 0) {
    this->cmdPushConstants(&data, sizeof(Struct), offset);
  }

  virtual void cmdCopyBuffer(BufferHandle srcBuffer, BufferHandle dstBuffer, size_t srcOffset, size_t dstOffset, size_t size) = 0;
  virtual void cmdFillBuffer(BufferHandle buffer, size_t bufferOffset, size_t size, uint32_t data) = 0;
  virtual void cmdUpdateBuffer(BufferHandle buffer, size_t bufferOffset, size_t size, const void* data) = 0;
  template<typename Struct>
  void cmdUpdateBuffer(BufferHandle buffer, const Struct& data, size_t bufferOffset = 0) {
    this->cmdUpdateBuffer(buffer, bufferOffset, sizeof(Struct), &data);
  }

  virtual void cmdDraw(uint32_t vertexCount, uint32_t instanceCount = 1, uint32_t firstVertex = 0, uint32_t baseInstance = 0) = 0;
  virtual void cmdDrawIndexed(uint32_t indexCount,
                              uint32_t instanceCount = 1,
                              uint32_t firstIndex = 0,
                              int32_t vertexOffset = 0,
                              uint32_t baseInstance = 0) = 0;
  virtual void cmdDrawIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, uint32_t drawCount, uint32_t stride = 0) = 0;
  virtual void cmdDrawIndexedIndirect(BufferHandle indirectBuffer,
                                      size_t indirectBufferOffset,
                                      uint32_t drawCount,
                                      uint32_t stride = 0) = 0;
  virtual void cmdDrawIndexedIndirectCount(BufferHandle indirectBuffer,
                                           size_t indirectBufferOffset,
                                           BufferHandle countBuffer,
                                           size_t countBufferOffset,
                                           uint32_t maxDrawCount,
                                           uint32_t stride = 0) = 0;
  virtual void cmdDrawMeshTasks(const Dimensions& threadgroupCount) = 0;
  virtual void cmdDrawMeshTasksIndirect(BufferHandle indirectBuffer,
                                        size_t indirectBufferOffset,
                                        uint32_t drawCount,
                                        uint32_t stride = 0) = 0;
  virtual void cmdDrawMeshTasksIndirectCount(BufferHandle indirectBuffer,
                                             size_t indirectBufferOffset,
                                             BufferHandle countBuffer,
                                             size_t countBufferOffset,
                                             uint32_t maxDrawCount,
                                             uint32_t stride = 0) = 0;
  virtual void cmdTraceRays(uint32_t width, uint32_t height, uint32_t depth = 1, const Dependencies& deps = {}) = 0;
  virtual void cmdTraceRaysIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset = 0, const Dependencies& deps = {}) = 0;

  virtual void cmdSetBlendColor(const float color[4]) = 0;
  // the argument order is correct, so the `clamp` parameter can have a default value
  virtual void cmdSetDepthBias(float constantFactor, float slopeFactor, float clamp = 0.0f) = 0;
  virtual void cmdSetDepthBiasEnable(bool enable) = 0;
  virtual void cmdSetDepthBounds(float minDepthBounds, float maxDepthBounds) = 0;
  // requires `VK_PRIMITIVE_TOPOLOGY_LINE_STRIP` or `VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP`;
  // the restart index is the max value representable by the bound `VkIndexType`
  virtual void cmdSetPrimitiveRestartEnable(bool enable) = 0;
  virtual void cmdSetFragmentShadingRate(
      const Dimensions& fragmentSize, // 2D, e.g. 1x1 (full rate) or 2x2
      VkFragmentShadingRateCombinerOpKHR primitiveOp = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
      VkFragmentShadingRateCombinerOpKHR attachmentOp = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR) = 0;

  virtual void cmdResetQueryPool(QueryPoolHandle pool, uint32_t firstQuery, uint32_t queryCount) = 0;
  virtual void cmdWriteTimestamp(QueryPoolHandle pool, uint32_t query) = 0;

  virtual void cmdClearColorImage(TextureHandle tex, const VkClearColorValue& value, const TextureLayers& layers = {}) = 0;
  virtual void cmdCopyImage(TextureHandle src,
                            TextureHandle dst,
                            const Dimensions& extent,
                            const Offset3D& srcOffset = {},
                            const Offset3D& dstOffset = {},
                            const TextureLayers& srcLayers = {},
                            const TextureLayers& dstLayers = {}) = 0;
  virtual void cmdGenerateMipmap(TextureHandle handle) = 0;
  virtual void cmdUpdateTLAS(AccelStructHandle handle, BufferHandle instancesBuffer) = 0;
  virtual void cmdUpdateBLAS(const ldr::Span<AccelStructHandle>& handles) = 0;

  virtual void cmdCopyTensor(TensorHandle src, TensorHandle dst) = 0;
  virtual void cmdDispatchDataGraph(DataGraphPipelineHandle handle,
                                    const ldr::Span<const TensorHandle>& inputs,
                                    const ldr::Span<const TensorHandle>& outputs,
                                    const Dependencies& deps = {}) = 0;

  virtual operator VkCommandBuffer() const = 0;
};

class IContext {
 protected:
  IContext() = default;

 public:
  virtual ~IContext() = default;

  virtual ICommandBuffer& acquireCommandBuffer(bool dedicatedCompute = false) = 0;

  virtual SubmitHandle submit(ICommandBuffer& commandBuffer,
                              TextureHandle present = {},
                              const ldr::Span<TextureHandle>& release = {}) = 0; // hand these images to the other queue (destination
                                                                                 // implied by the CB's queue); the acquire is automatic
  virtual void wait(SubmitHandle handle) = 0; // waiting on an empty handle results in vkDeviceWaitIdle()
  [[nodiscard]] virtual bool isReady(SubmitHandle handle) const = 0; // non-blocking; an empty handle is always ready

  [[nodiscard]] virtual Holder<BufferHandle> createBuffer(const BufferDesc& desc,
                                                          const char* debugName = nullptr,
                                                          Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<SamplerHandle> createSampler(const SamplerStateDesc& desc, Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<TextureHandle> createTexture(const TextureDesc& desc,
                                                            const char* debugName = nullptr,
                                                            Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<TextureHandle> createTextureView(TextureHandle texture,
                                                                const TextureViewDesc& desc,
                                                                const char* debugName = nullptr,
                                                                Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<ComputePipelineHandle> createComputePipeline(const ComputePipelineDesc& desc,
                                                                            Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<RenderPipelineHandle> createRenderPipeline(const RenderPipelineDesc& desc, Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<RayTracingPipelineHandle> createRayTracingPipeline(const RayTracingPipelineDesc& desc,
                                                                                  Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<ShaderModuleHandle> createShaderModule(const ShaderModuleDesc& desc, Result* outResult = nullptr) = 0;

  [[nodiscard]] virtual Holder<QueryPoolHandle> createQueryPool(uint32_t numQueries,
                                                                const char* debugName,
                                                                Result* outResult = nullptr) = 0;

  [[nodiscard]] virtual Holder<AccelStructHandle> createAccelerationStructure(const AccelStructDesc& desc, Result* outResult = nullptr) = 0;

  [[nodiscard]] virtual Holder<TensorHandle> createTensor(const TensorDesc& desc,
                                                          const char* debugName = nullptr,
                                                          Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<TensorHandle> createTensorBufferAliasing(BufferHandle buffer,
                                                                        uint64_t bufferOffset,
                                                                        const TensorDesc& desc,
                                                                        const char* debugName = nullptr,
                                                                        Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<TensorHandle> createTensorTextureAliasing(TextureHandle texture,
                                                                         const TensorDesc& desc,
                                                                         const char* debugName = nullptr,
                                                                         Result* outResult = nullptr) = 0;
  [[nodiscard]] virtual Holder<DataGraphPipelineHandle> createDataGraphPipeline(const DataGraphPipelineDesc& desc,
                                                                                Result* outResult = nullptr) = 0;

  virtual void destroy(ComputePipelineHandle handle) = 0;
  virtual void destroy(RenderPipelineHandle handle) = 0;
  virtual void destroy(RayTracingPipelineHandle) = 0;
  virtual void destroy(ShaderModuleHandle handle) = 0;
  virtual void destroy(SamplerHandle handle) = 0;
  virtual void destroy(BufferHandle handle) = 0;
  virtual void destroy(TextureHandle handle) = 0;
  virtual void destroy(QueryPoolHandle handle) = 0;
  virtual void destroy(AccelStructHandle handle) = 0;
  virtual void destroy(TensorHandle handle) = 0;
  virtual void destroy(DataGraphPipelineHandle handle) = 0;
  virtual void destroy(Framebuffer& fb) = 0;

  [[nodiscard]] virtual uint64_t gpuAddress(AccelStructHandle handle) const = 0;

#pragma region Acceleration structure functions
  [[nodiscard]] virtual VkAccelerationStructureBuildSizesInfoKHR getAccelStructSizes(const AccelStructDesc& desc,
                                                                                     Result* outResult = nullptr) const = 0;
#pragma endregion

#pragma region Buffer functions
  virtual Result upload(BufferHandle handle, const void* data, size_t size, size_t offset = 0) = 0;
  virtual Result download(BufferHandle handle, void* data, size_t size, size_t offset) = 0;
  [[nodiscard]] virtual uint8_t* getMappedPtr(BufferHandle handle) const = 0;
  [[nodiscard]] virtual uint64_t gpuAddress(BufferHandle handle, size_t offset = 0) const = 0;
  virtual void flushMappedMemory(BufferHandle handle, size_t offset, size_t size) const = 0;
  virtual void invalidateMappedMemory(BufferHandle handle, size_t offset, size_t size) const = 0;
  [[nodiscard]] virtual uint32_t getMaxStorageBufferRange() const = 0;
#pragma endregion

#pragma region Tensor functions (VK_ARM_tensors)
  virtual Result upload(TensorHandle handle, const void* data, size_t size, size_t offset = 0) = 0;
  virtual Result download(TensorHandle handle, void* data, size_t size, size_t offset = 0) = 0;
  [[nodiscard]] virtual uint8_t* getMappedPtr(TensorHandle handle) const = 0;
  [[nodiscard]] virtual TensorDesc getTensorDesc(TensorHandle handle) const = 0;
#pragma endregion

#pragma region Texture functions
  // `data` is laid out as in https://registry.khronos.org/KTX/specs/1.0/ktxspec.v1.html without `imageSize` and padding;
  // `bufferRowLength` overrides the row length in texels (2D only, one mip-level and one layer)
  virtual Result upload(TextureHandle handle, const TextureRangeDesc& range, const void* data, uint32_t bufferRowLength = 0) = 0;
  virtual Result download(TextureHandle handle, const TextureRangeDesc& range, void* outData) = 0;
  [[nodiscard]] virtual Dimensions getDimensions(TextureHandle handle) const = 0;
  [[nodiscard]] virtual float getAspectRatio(TextureHandle handle) const = 0;
  [[nodiscard]] virtual Format getFormat(TextureHandle handle) const = 0;
#pragma endregion

  virtual Result initSwapchain(uint32_t width, uint32_t height) = 0; // recreates the existing swapchain as well
  virtual TextureHandle getCurrentSwapchainTexture() = 0;
  virtual Format getSwapchainFormat() const = 0;
  virtual VkColorSpaceKHR getSwapchainColorSpace() const = 0;
  virtual uint32_t getSwapchainCurrentImageIndex() const = 0;
  virtual uint32_t getNumSwapchainImages() const = 0;
  [[nodiscard]] virtual VkSurfaceTransformFlagBitsKHR getSwapchainSurfaceTransform() const = 0;
  [[nodiscard]] virtual bool setCurrentPresentMode(VkPresentModeKHR mode) = 0; // VK_KHR_swapchain_maintenance1
  [[nodiscard]] virtual VkPresentModeKHR getCurrentPresentMode() const = 0;

  // MSAA level is supported if ((samples & bitmask) != 0), where samples must be power of two.
  virtual uint32_t getFramebufferMSAABitMask() const = 0;

  // valid range for `Framebuffer::shadingRateAttachmentTexelSize` (requires VK_KHR_fragment_shading_rate)
  [[nodiscard]] virtual Dimensions getShadingRateAttachmentMinTexelSize() const = 0;
  [[nodiscard]] virtual Dimensions getShadingRateAttachmentMaxTexelSize() const = 0;
  // fragment sizes accepted by `cmdSetFragmentShadingRate()`; empty unless VK_KHR_fragment_shading_rate is enabled
  [[nodiscard]] virtual ldr::Span<const Dimensions> getSupportedFragmentShadingRates() const = 0;

  // one texel of `Framebuffer::fragmentDensityMap` covers at least this many pixels,
  // so the FDM can be at most `framebufferSize / minTexelSize` (requires VK_EXT_fragment_density_map)
  [[nodiscard]] virtual Dimensions getFragmentDensityMapMinTexelSize() const = 0;

  virtual bool isExtensionEnabled(const char* ext) const = 0;
  virtual bool supportsAsyncCompute() const = 0;
  virtual bool supportsDepthBounds() const = 0;
  virtual bool supportsMeshShader() const = 0;
  virtual bool supportsProvokingVertex() const = 0;
  virtual bool supportsRayQuery() const = 0;
  virtual bool supportsRayTracingPipeline() const = 0;
  virtual bool supportsOpacityMicromap() const = 0; // VK_KHR_opacity_micromap
  virtual bool supportsShaderInterlock() const = 0;
  virtual bool supportsCooperativeMatrix() const = 0; // VK_KHR_cooperative_matrix
  virtual bool supportsTextureFormat(Format format, TextureUsageFlags usageFlags = TextureUsageBits_Sampled) const = 0;
  virtual bool supportsTensorsARM() const = 0;
  virtual bool supportsDataGraphARM() const = 0;
  virtual bool supportsTensorNonPacked() const = 0; // `VkPhysicalDeviceTensorFeaturesARM::tensorNonPacked`
  // valid only if `supportsTensorsARM()`
  [[nodiscard]] virtual const VkPhysicalDeviceTensorPropertiesARM& getTensorProperties() const = 0;
  // `VkTensorFormatPropertiesARM` features for this tiling; `VK_FORMAT_FEATURE_2_TENSOR_DATA_GRAPH_BIT_ARM` requires
  // `supportsDataGraphARM()`
  [[nodiscard]] virtual VkFormatFeatureFlags2 getTensorFormatSupport(Format format, VkTensorTilingARM tiling) const = 0;
  [[nodiscard]] virtual uint64_t getTensorBufferSize(const TensorDesc& desc) const = 0; // for createTensorBufferAliasing()

  // the maximum number of views in a multiview render pass, i.e. 1 unless multiview is supported
  [[nodiscard]] virtual uint32_t getMultiviewMaxViewCount() const = 0;
  [[nodiscard]] virtual uint32_t getMultiviewMaxMeshViewCount() const = 0;

  [[nodiscard]] virtual size_t getPipelineCacheData(void* outData, size_t dataSize) const = 0; // nullptr `outData` -> required size

#pragma region Performance queries
  virtual double getTimestampPeriodToMs() const = 0;
  virtual bool getQueryPoolResults(QueryPoolHandle pool,
                                   uint32_t firstQuery,
                                   uint32_t queryCount,
                                   size_t dataSize,
                                   void* outData,
                                   size_t stride) const = 0;
#pragma endregion
};

} // namespace lvk

#if LVK_WITH_GLFW
typedef struct GLFWwindow GLFWwindow;
#endif

#if LVK_WITH_SDL3
typedef struct SDL_Window SDL_Window;
typedef struct SDL_KeyboardEvent SDL_KeyboardEvent;
typedef struct SDL_MouseButtonEvent SDL_MouseButtonEvent;
#endif

namespace lvk {

constexpr uint32_t kMaxCustomExtensions = 32;
constexpr uint32_t kMaxCustomLayers = 8;
constexpr uint32_t kMaxPresentModes = 8;

enum VulkanVersion {
  VulkanVersion_1_3,
  VulkanVersion_1_4,
};

struct ContextConfig {
  VulkanVersion vulkanVersion = VulkanVersion_1_3;
  bool terminateOnValidationError = false; // invoke std::terminate() on any validation error
  bool enableValidation = true;
  bool enableValidationGpuAV = true;
  bool enableValidationSync = true;
  bool generateSPIRVDebugInfo = true;
  VkColorSpaceKHR swapchainRequestedColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
  bool swapchainUseSurfacePreTransform = false; // apps should rotate their own output based on getSwapchainSurfaceTransform()
  TextureUsageFlags swapchainUsageFlags = TextureUsageBits_Attachment;
  // owned by the application - should be alive until createVulkanContextWithSwapchain() returns
  const void* pipelineCacheData = nullptr; // see IContext::getPipelineCacheData()
  size_t pipelineCacheDataSize = 0;
  uint32_t maxRayRecursionDepth = 0; // default for ray tracing pipelines (clamped to the device limit); 0 = device maximum
  const char* deviceName = nullptr; // createVulkanContextWithSwapchain() picks the first physical device whose name contains it
  // Define preferred present modes, the first available present mode will  be used. VK_PRESENT_MODE_FIFO_KHR is always available
  VkPresentModeKHR presentModes[kMaxPresentModes] = {
#if defined(__linux__) || defined(_M_ARM64)
      VK_PRESENT_MODE_IMMEDIATE_KHR,
#endif // __linux__
      VK_PRESENT_MODE_MAILBOX_KHR,
      VK_PRESENT_MODE_IMMEDIATE_KHR,
      VK_PRESENT_MODE_FIFO_RELAXED_KHR,
      VK_PRESENT_MODE_FIFO_KHR,
  };
  const char* layers[kMaxCustomLayers] = {}; // enable extra instance layers before the validation layer
  const char* extensionsInstance[kMaxCustomExtensions] = {}; // add extra instance extensions on top of required ones
  const char* extensionsDevice[kMaxCustomExtensions] = {}; // add extra device extensions on top of required ones
  void* extensionsDeviceFeatures = nullptr; // inserted into VkPhysicalDeviceVulkan11Features::pNext
  void* customVkGetInstanceProcAddr = nullptr; // PFN_vkGetInstanceProcAddr of an interposing loader

  // LVK knows about these extensions and can manage them automatically upon request
  bool enableHeadlessSurface = false; // VK_EXT_headless_surface
  // VK_KHR_fragment_shading_rate is mutually exclusive with VK_EXT_fragment_density_map. When the device supports FSR, requesting it here
  // disables FDM (otherwise fragment density map is enabled as usual)
  bool enableFragmentShadingRate = false;

  uint64_t maxStagingBufferSize = 128ull * 1024ull * 1024ull; // a reasonable default

  // the bindless arrays start this large and double when they run out (every growth recreates all pipelines)
  uint32_t initialMaxTextures = 16;
  uint32_t initialMaxSamplers = 16;
};

[[nodiscard]] bool isDepthOrStencilFormat(lvk::Format format);
[[nodiscard]] uint32_t getNumImagePlanes(lvk::Format format);
[[nodiscard]] uint32_t getTextureBytesPerLayer(uint32_t width, uint32_t height, lvk::Format format, uint32_t level);
[[nodiscard]] uint32_t getTextureBytesPerPlane(uint32_t width, uint32_t height, lvk::Format format, uint32_t plane);
[[nodiscard]] uint32_t getVertexFormatSize(lvk::VertexFormat format);
void logShaderSource(const char* text);

constexpr uint32_t calcNumMipLevels(uint32_t width, uint32_t height) {
  uint32_t levels = 1;

  while ((width | height) >> levels)
    levels++;

  return levels;
}

#if LVK_WITH_GLFW || LVK_WITH_SDL3 || defined(ANDROID)
#if defined(ANDROID)
using LVKwindow = ANativeWindow;
#elif LVK_WITH_GLFW
using LVKwindow = GLFWwindow;
#elif LVK_WITH_SDL3
using LVKwindow = SDL_Window;
#endif
std::unique_ptr<lvk::IContext> createVulkanContextWithSwapchain(
    LVKwindow* window,
    uint32_t width,
    uint32_t height,
    const lvk::ContextConfig& cfg,
    VkPhysicalDeviceType preferredDeviceType = VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
    int selectedDevice = -1);
#endif // LVK_WITH_GLFW || LVK_WITH_SDL3 || defined(ANDROID)

#if LVK_WITH_GLFW || LVK_WITH_SDL3
/*
 * width/height  > 0: window size in pixels
 * width/height == 0: take the whole monitor work area
 * width/height  < 0: take a percentage of the monitor work area, for example (-95, -90)
 *   The actual values in pixels are returned in parameters.
 */
LVKwindow* initWindow(const char* windowTitle, int& outWidth, int& outHeight, bool resizable = false, bool headless = false);
#endif // LVK_WITH_GLFW || LVK_WITH_SDL3

} // namespace lvk
