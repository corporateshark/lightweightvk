/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <ldrutils/lutils/Pool.h>
#include <lvk/vulkan/VulkanUtils.h>

#include <future>
#include <memory>
#include <vector>

namespace lvk {

class VulkanContext;

struct DeviceQueues final {
  const static uint32_t INVALID = 0xFFFFFFFF;
  uint32_t graphicsQueueFamilyIndex = INVALID;
  uint32_t computeQueueFamilyIndex = INVALID;

  VkQueue graphicsQueue = VK_NULL_HANDLE;
  VkQueue computeQueue = VK_NULL_HANDLE;
};

struct VulkanBuffer final {
  // clang-format off
  [[nodiscard]] inline uint8_t* getMappedPtr() const { return static_cast<uint8_t*>(mappedPtr_); }
  [[nodiscard]] inline bool isMapped() const { return mappedPtr_ != nullptr;  }
  // clang-format on

  // VK_KHR_device_address_commands: the storage usage of a buffer must be declared in its address flags
  [[nodiscard]] inline VkAddressCommandFlagsKHR getVkAddressCommandFlags() const {
    return VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR |
           ((vkUsageFlags_ & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ? VK_ADDRESS_COMMAND_STORAGE_BUFFER_USAGE_BIT_KHR : 0);
  }

  void bufferSubData(const VulkanContext& ctx, size_t offset, size_t size, const void* data);
  void getBufferSubData(const VulkanContext& ctx, size_t offset, size_t size, void* data);
  void flushMappedMemory(const VulkanContext& ctx, VkDeviceSize offset, VkDeviceSize size) const;
  void invalidateMappedMemory(const VulkanContext& ctx, VkDeviceSize offset, VkDeviceSize size) const;

 public:
  VkBuffer vkBuffer_ = VK_NULL_HANDLE;
  VkDeviceMemory vkMemory_ = VK_NULL_HANDLE;
  VkDeviceSize vkMemorySize_ = 0; // the size of the `vkMemory_` allocation; used only when `LVK_VULKAN_USE_VMA` is 0
  VmaAllocation vmaAllocation_ = VK_NULL_HANDLE;
  VkDeviceAddress vkDeviceAddress_ = 0;
  VkDeviceSize bufferSize_ = 0;
  VkBufferUsageFlags vkUsageFlags_ = 0;
  VkMemoryPropertyFlags vkMemFlags_ = 0;
  void* mappedPtr_ = nullptr;
  bool isCoherentMemory_ = false;
};

struct VulkanImage final {
  // clang-format off
  [[nodiscard]] inline bool isSampledImage() const { return (vkUsageFlags_ & VK_IMAGE_USAGE_SAMPLED_BIT) > 0; }
  [[nodiscard]] inline bool isStorageImage() const { return (vkUsageFlags_ & VK_IMAGE_USAGE_STORAGE_BIT) > 0; }
  [[nodiscard]] inline bool isColorAttachment() const { return (vkUsageFlags_ & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) > 0; }
  [[nodiscard]] inline bool isDepthAttachment() const { return (vkUsageFlags_ & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) > 0; }
  [[nodiscard]] inline bool isAttachment() const { return (vkUsageFlags_ & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) > 0; }
  // clang-format on

  /*
   * Setting `numLevels` to a non-zero value will override `mipLevels_` value from the original Vulkan image, and can be used to create
   * image views with different number of levels.
   */
  [[nodiscard]] VkImageView createImageView(VkDevice device,
                                            VkImageViewType type,
                                            VkFormat format,
                                            VkImageAspectFlags aspectMask,
                                            uint32_t baseLevel,
                                            uint32_t numLevels = VK_REMAINING_MIP_LEVELS,
                                            uint32_t baseLayer = 0,
                                            uint32_t numLayers = 1,
                                            const VkComponentMapping mapping = {.r = VK_COMPONENT_SWIZZLE_IDENTITY,
                                                                                .g = VK_COMPONENT_SWIZZLE_IDENTITY,
                                                                                .b = VK_COMPONENT_SWIZZLE_IDENTITY,
                                                                                .a = VK_COMPONENT_SWIZZLE_IDENTITY},
                                            const VkSamplerYcbcrConversionInfo* ycbcr = nullptr,
                                            VkImageViewCreateFlags flags = 0,
                                            const char* debugName = nullptr) const;

  void generateMipmap(VkCommandBuffer commandBuffer) const;
  void transitionLayout(VkCommandBuffer commandBuffer,
                        VkImageLayout newImageLayout,
                        const VkImageSubresourceRange& subresourceRange,
                        StageAccess extraDstStage = {},
                        bool computeOnlyQueue = false) const;

  [[nodiscard]] VkImageAspectFlags getImageAspectFlags() const;

  // framebuffers can render only into one level/layer
  [[nodiscard]] VkImageView getOrCreateVkImageViewForFramebuffer(VulkanContext& ctx, uint8_t level, uint16_t layer, uint32_t viewMask);

  [[nodiscard]] static bool isDepthFormat(VkFormat format);
  [[nodiscard]] static bool isStencilFormat(VkFormat format);

 public:
  VkImage vkImage_ = VK_NULL_HANDLE;
  VkImageUsageFlags vkUsageFlags_ = 0; // what this view's format supports out of `vkUsageFlagsImage_`
  VkImageUsageFlags vkUsageFlagsImage_ = 0; // the usage the VkImage was created with
  VkDeviceMemory vkMemory_[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
  VmaAllocation vmaAllocation_ = VK_NULL_HANDLE;
  VkFormatProperties vkFormatProperties_ = {};
  VkExtent3D vkExtent_ = {0, 0, 0};
  VkImageType vkType_ = VK_IMAGE_TYPE_MAX_ENUM;
  VkFormat vkImageFormat_ = VK_FORMAT_UNDEFINED;
  VkSampleCountFlagBits vkSamples_ = VK_SAMPLE_COUNT_1_BIT;
  void* mappedPtr_ = nullptr;
  bool isSwapchainImage_ = false;
  bool isOwningVkImage_ = true;
  bool isMutableFormat_ = false; // `TextureDesc::mutableFormat`
  bool isResolveAttachment = false; // autoset by cmdBeginRendering() for extra synchronization
  uint32_t numLevels_ = 1u;
  uint32_t numLayers_ = 1u;
  bool isDepthFormat_ = false;
  bool isStencilFormat_ = false;
  char debugName_[256] = {0};
  // current image layout
  mutable VkImageLayout vkImageLayout_ = VK_IMAGE_LAYOUT_UNDEFINED;
  mutable uint32_t ownerQueueFamily_ = VK_QUEUE_FAMILY_IGNORED;
  mutable uint32_t pendingAcquireSrcFamily_ = VK_QUEUE_FAMILY_IGNORED; // released in `submit()`, consumed by `acquireOwnershipIfPending()`
  mutable VkImageLayout qfotSrcLayout_ = VK_IMAGE_LAYOUT_UNDEFINED; // oldLayout the acquire must match the release
  mutable VkImageLayout qfotDstLayout_ = VK_IMAGE_LAYOUT_UNDEFINED; // newLayout (rendezvous layout) the acquire must match the release
  // precached image views - owned by this VulkanImage
  VkImageView imageView_ = VK_NULL_HANDLE; // default view with all mip-levels
  VkImageView imageViewStorage_ = VK_NULL_HANDLE; // default view with identity swizzle (all mip-levels)
  VkImageView imageViewForFramebuffer_[LVK_MAX_MIP_LEVELS][6] = {}; // max 6 faces for cubemap rendering
  VkImageView imageViewForFramebufferMultiview_[LVK_MAX_MIP_LEVELS] = {};
};

class VulkanSwapchain final {
  enum { LVK_MAX_SWAPCHAIN_IMAGES = 16 };

 public:
  VulkanSwapchain(VulkanContext& ctx, uint32_t width, uint32_t height);
  ~VulkanSwapchain();

  Result present(VkSemaphore waitSemaphore);
  VkImage getCurrentVkImage() const;
  VkImageView getCurrentVkImageView() const;
  TextureHandle getCurrentTexture();
  const VkSurfaceFormatKHR& getSurfaceFormat() const;
  uint32_t getSwapchainCurrentImageIndex() const;
  uint32_t getNumSwapchainImages() const;
  SurfaceTransform getSurfaceTransform() const;
  // runtime present mode switching without swapchain recreation (VK_KHR_swapchain_maintenance1), returns `false` if the mode cannot be set
  [[nodiscard]] bool setCurrentPresentMode(VkPresentModeKHR mode);

 public:
  VulkanContext& ctx_;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue graphicsQueue_ = VK_NULL_HANDLE;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  uint32_t numSwapchainImages_ = 0;
  uint32_t currentImageIndex_ = 0; // [0...numSwapchainImages_)
  bool getNextImage_ = true;
  VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
  VkSurfaceFormatKHR surfaceFormat_ = {.format = VK_FORMAT_UNDEFINED};
  VkSurfaceTransformFlagBitsKHR preTransform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
  VkPresentModeKHR currentPresentMode_ = VK_PRESENT_MODE_FIFO_KHR; // rewritten at swapchain creation
  VkPresentModeKHR registeredPresentModes_[kMaxPresentModes] = {};
  uint32_t numRegisteredPresentModes_ = 0;
  const VkSwapchainPresentModeInfoKHR presentModeInfo_ = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_KHR,
      .swapchainCount = 1,
      .pPresentModes = &currentPresentMode_, // allows runtime present mode switching without swapchain recreation
  };
  VkSwapchainPresentFenceInfoKHR presentFenceInfo_ = {
      .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR,
      .swapchainCount = 1,
      .pFences = nullptr, // we set `pFences` in present() to the current image's present fence
  };
  TextureHandle swapchainTextures_[LVK_MAX_SWAPCHAIN_IMAGES] = {};
  VkSemaphore acquireSemaphore_[LVK_MAX_SWAPCHAIN_IMAGES] = {};
  VkFence presentFence_[LVK_MAX_SWAPCHAIN_IMAGES] = {};
  VkFence acquireFence_[LVK_MAX_SWAPCHAIN_IMAGES] = {}; // remove once VK_EXT_swapchain_maintenance1 becomes mandatory
  uint64_t timelineWaitValues_[LVK_MAX_SWAPCHAIN_IMAGES] = {};
};

class VulkanImmediateCommands final {
 public:
  // the maximum number of command buffers which can similtaneously exist in the system; when we run out of buffers, we stall and wait until
  // an existing buffer becomes available
  enum { kMaxCommandBuffers = 64 };

  VulkanImmediateCommands(VkDevice device, uint32_t queueFamilyIndex, bool has_EXT_device_fault, const char* debugName);
  ~VulkanImmediateCommands();
  VulkanImmediateCommands(const VulkanImmediateCommands&) = delete;
  VulkanImmediateCommands& operator=(const VulkanImmediateCommands&) = delete;

  struct CommandBufferWrapper {
    VkCommandBuffer cmdBuf_ = VK_NULL_HANDLE;
    VkCommandBuffer cmdBufAllocated_ = VK_NULL_HANDLE;
    VkSemaphore semaphore_ = VK_NULL_HANDLE;
    mutable uint64_t signaledTimelineValue_ = 0; // purge() recycles this slot once the timeline reaches this value
    mutable bool isEncoding_ = false;
  };

  // returns the current command buffer (creates one if it does not exist)
  const CommandBufferWrapper& acquire();
  SubmitHandle submit(const CommandBufferWrapper& wrapper);
  void waitSemaphore(VkSemaphore semaphore);
  void waitTimelineSemaphore(VkSemaphore semaphore, uint64_t value);
  VkSemaphore acquireLastSubmitSemaphore();
  // timeline semaphore signaled by every submit() on this queue; lets another queue wait for a specific submission to complete
  const VkSemaphore& getTimelineSemaphore() const {
    return submitTimelineSemaphore_;
  }
  void setLastPresentSemaphore(VkSemaphore semaphore, VkFence presentFence);
  SubmitHandle getLastSubmitHandle() const;
  SubmitHandle getNextSubmitHandle() const;
  bool isReady(SubmitHandle handle) const;
  void wait(SubmitHandle handle);
  void waitAll();

 private:
  friend class lvk::VulkanContext;

  void purge();
  uint64_t getLastKnownCompletedValue() const; // the highest timeline value the queue has finished executing

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  VkCommandPool commandPool_ = VK_NULL_HANDLE;
  uint32_t queueFamilyIndex_ = 0;
  bool has_EXT_device_fault_ = false;
  const char* debugName_ = "";
  CommandBufferWrapper buffers_[kMaxCommandBuffers];
  SubmitHandle lastSubmitHandle_ = SubmitHandle();
  VkSemaphoreSubmitInfo lastSubmitSemaphore_ = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                                .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT};
  VkSemaphoreSubmitInfo waitSemaphore_ = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                          .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}; // extra "wait" semaphore
  VkSemaphoreSubmitInfo waitTimeline_ = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT}; // timeline wait (cross-queue)
  VkSemaphore lastPresentSemaphore_ = VK_NULL_HANDLE; // present-wait semaphore of the last vkQueuePresentKHR()
  VkFence lastPresentFence_ = VK_NULL_HANDLE; // its present fence; acquire() waits it before reusing that slot
  VkSemaphore submitTimelineSemaphore_ = VK_NULL_HANDLE; // monotonic timeline signaled by every submit() (cross-queue waits)
  // the timeline only ever grows, so a submission known to be complete never has to be queried again
  mutable uint64_t lastKnownCompletedValue_ = 0;
  uint32_t numAvailableCommandBuffers_ = kMaxCommandBuffers;
};

// the properties of a "render pass" a VkPipeline is created for; the VkPipeline has to be recreated whenever they change
struct RenderPassState final {
  uint32_t viewMask = 0;
  uint32_t hasAttachmentFDM : 1 = 0; // VK_PIPELINE_CREATE_RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_BIT_EXT
  uint32_t hasAttachmentFSR : 1 = 0; // VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR

  bool operator==(const RenderPassState&) const = default;
};

struct RenderPipelineState final {
  RenderPipelineDesc desc_;

  // Adreno 840: YUV texture index from spec constant, cached at creation time before the data pointer goes stale
  uint32_t workaround_yuvTextureIndex_ = UINT32_MAX;

  uint32_t numBindings_ = 0;
  uint32_t numAttributes_ = 0;
  VkVertexInputBindingDescription vkBindings_[VertexInput::LVK_VERTEX_BUFFER_MAX] = {};
  VkVertexInputAttributeDescription vkAttributes_[VertexInput::LVK_VERTEX_ATTRIBUTES_MAX] = {};

  // non-owning, the last seen VkDescriptorSetLayout from VulkanContext::vkDSL_ (if the context has a new layout, invalidate all VkPipelines)
  VkDescriptorSetLayout lastVkDescriptorSetLayout_ = VK_NULL_HANDLE;

  VkShaderStageFlags shaderStageFlags_ = 0;
  VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;

  void* specConstantDataStorage_ = nullptr;

  RenderPassState renderPassState_ = {}; // the "render pass" this VkPipeline was created for
};

class VulkanPipelineBuilder final {
 public:
  VulkanPipelineBuilder();
  ~VulkanPipelineBuilder() = default;

  VulkanPipelineBuilder& dynamicState(VkDynamicState state, bool enable = true);
  VulkanPipelineBuilder& createFlags(VkPipelineCreateFlags flags, bool enable = true);
  VulkanPipelineBuilder& primitiveTopology(VkPrimitiveTopology topology);
  VulkanPipelineBuilder& rasterizationSamples(VkSampleCountFlagBits samples, float minSampleShading);
  VulkanPipelineBuilder& alphaToCoverage(bool enable);
  VulkanPipelineBuilder& shaderStage(VkPipelineShaderStageCreateInfo stage);
  VulkanPipelineBuilder& cullMode(VkCullModeFlags mode);
  VulkanPipelineBuilder& frontFace(VkFrontFace mode);
  VulkanPipelineBuilder& polygonMode(VkPolygonMode mode);
  VulkanPipelineBuilder& provokingVertex(VkProvokingVertexModeEXT mode, bool enable = true);
  VulkanPipelineBuilder& vertexInputState(const VkPipelineVertexInputStateCreateInfo& state);
  VulkanPipelineBuilder& viewMask(uint32_t mask);
  VulkanPipelineBuilder& colorAttachments(const VkPipelineColorBlendAttachmentState* states,
                                          const VkFormat* formats,
                                          uint32_t numColorAttachments);
  VulkanPipelineBuilder& depthAttachmentFormat(VkFormat format);
  VulkanPipelineBuilder& stencilAttachmentFormat(VkFormat format);
  VulkanPipelineBuilder& patchControlPoints(uint32_t numPoints);

  VkResult build(VkDevice device,
                 VkPipelineCache pipelineCache,
                 VkPipelineLayout pipelineLayout,
                 VkPipeline* outPipeline,
                 const char* debugName = nullptr) noexcept;

  static uint32_t getNumPipelinesCreated() {
    return numPipelinesCreated_;
  }

 private:
  enum { LVK_MAX_DYNAMIC_STATES = 128 };
  uint32_t numDynamicStates_ = 0;
  VkPipelineCreateFlags flags_ = 0;
  VkDynamicState dynamicStates_[LVK_MAX_DYNAMIC_STATES] = {};

  uint32_t numShaderStages_ = 0;
  VkPipelineShaderStageCreateInfo shaderStages_[Stage_Frag + 1] = {};

  VkPipelineVertexInputStateCreateInfo vertexInputState_;
  VkPipelineInputAssemblyStateCreateInfo inputAssembly_;
  VkPipelineRasterizationStateCreateInfo rasterizationState_;
  VkPipelineRasterizationProvokingVertexStateCreateInfoEXT provokingVertexState_ = {};
  VkPipelineMultisampleStateCreateInfo multisampleState_;
  VkPipelineTessellationStateCreateInfo tessellationState_;

  uint32_t viewMask_ = 0;
  uint32_t numColorAttachments_ = 0;
  VkPipelineColorBlendAttachmentState colorBlendAttachmentStates_[LVK_MAX_COLOR_ATTACHMENTS] = {};
  VkFormat colorAttachmentFormats_[LVK_MAX_COLOR_ATTACHMENTS] = {};

  VkFormat depthAttachmentFormat_ = VK_FORMAT_UNDEFINED;
  VkFormat stencilAttachmentFormat_ = VK_FORMAT_UNDEFINED;

  static uint32_t numPipelinesCreated_;
};

struct ComputePipelineState final {
  ComputePipelineDesc desc_;

  // non-owning, the last seen VkDescriptorSetLayout from VulkanContext::vkDSL_ (invalidate all VkPipeline objects on new layout)
  VkDescriptorSetLayout lastVkDescriptorSetLayout_ = VK_NULL_HANDLE;

  VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;

  void* specConstantDataStorage_ = nullptr;
};

struct RayTracingPipelineState final {
  std::vector<ShaderModuleHandle> smRayGen_;
  std::vector<ShaderModuleHandle> smMiss_;
  std::vector<ShaderModuleHandle> smCallable_;
  std::vector<RayTracingHitGroupDesc> hitGroups_;
  SpecializationConstantDesc specInfo_ = {};
  uint32_t maxRecursionDepth_ = 0;
  uint32_t stackSize_ = 0;
  bool opacityMicromaps_ = false;
  const char* debugName_ = "";

  // non-owning, the last seen VkDescriptorSetLayout from VulkanContext::vkDSL_ (invalidate all VkPipeline objects on new layout)
  VkDescriptorSetLayout lastVkDescriptorSetLayout_ = VK_NULL_HANDLE;

  VkShaderStageFlags shaderStageFlags_ = 0;
  VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;

  void* specConstantDataStorage_ = nullptr;

  lvk::Holder<lvk::BufferHandle> sbt;

  VkStridedDeviceAddressRegionKHR sbtEntryRayGen = {};
  VkStridedDeviceAddressRegionKHR sbtEntryMiss = {};
  VkStridedDeviceAddressRegionKHR sbtEntryHit = {};
  VkStridedDeviceAddressRegionKHR sbtEntryCallable = {};
};

struct ShaderModuleState final {
  VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .pNext = nullptr,
      .flags = 0,
      .codeSize = 0,
      .pCode = nullptr,
  };
  // populated only on devices that lack VK_KHR_maintenance5 (see workaround_noMaintenance5_) - the
  // shader module identifier path in VkPipelineShaderStageCreateInfo isn't usable, so we keep a
  // real VkShaderModule alive for the lifetime of this state and bind it via .module
  VkShaderModule sm = VK_NULL_HANDLE;
  uint32_t pushConstantsSize = 0;
};

struct AccelerationStructure {
  bool isTLAS = false;
  VkBuildAccelerationStructureFlagsKHR buildFlags = 0; // an update has to be built with the same flags
  VkAccelerationStructureBuildRangeInfoKHR buildRangeInfo = {};
  VkAccelerationStructureKHR vkHandle = VK_NULL_HANDLE;
  uint64_t deviceAddress = 0;
  lvk::Holder<lvk::BufferHandle> buffer;
  lvk::Holder<lvk::BufferHandle> scratchBuffer; // TLAS, and BLAS built with AllowUpdate
  VkAccelerationStructureGeometryKHR geometry = {};
  // BLAS only: `geometry.geometry.triangles.pNext` is re-linked here before every use because pool slots move
  VkAccelerationStructureTrianglesOpacityMicromapKHR opacityMicromap = {};
};

struct VulkanTensor final {
  // clang-format off
  [[nodiscard]] inline bool isMapped() const { return mappedPtr_ != nullptr; }
  [[nodiscard]] inline bool isLinear() const { return vkTiling_ == VK_TENSOR_TILING_LINEAR_ARM; }
  // clang-format on

  VkTensorARM vkTensor_ = VK_NULL_HANDLE;
  VkTensorViewARM vkTensorView_ = VK_NULL_HANDLE;
  VkDeviceMemory vkMemory_ = VK_NULL_HANDLE;
  VkDeviceSize vkMemoryOffset_ = 0;
  VmaAllocation vmaAllocation_ = VK_NULL_HANDLE;
  VkFormat vkFormat_ = VK_FORMAT_UNDEFINED;
  VkTensorTilingARM vkTiling_ = VK_TENSOR_TILING_OPTIMAL_ARM;
  VkTensorUsageFlagsARM vkUsageFlags_ = 0;
  VkMemoryPropertyFlags vkMemFlags_ = 0;
  uint32_t rank_ = 0;
  int64_t dimensions_[LVK_MAX_TENSOR_RANK] = {};
  int64_t strides_[LVK_MAX_TENSOR_RANK] = {};
  uint64_t dataSize_ = 0;
  uint32_t elementSize_ = 0;
  void* mappedPtr_ = nullptr;
  bool isCoherentMemory_ = false;
  // the tensor is bound to the memory of one of these and does not own it
  TextureHandle aliasTexture_;
  BufferHandle aliasBuffer_;
  uint64_t aliasBufferOffset_ = 0;
  // owned optimally tiled copy for data graphs when this linear tensor cannot be used by them (see createTensorBufferAliasing())
  TensorHandle optimalTensor_;
};

struct DataGraphPipelineState final {
  ShaderModuleHandle smGraph_;
  std::vector<TensorDesc> tensorDescs_; // inputs, then outputs
  std::vector<uint32_t> bindings_;
  // descriptor sets for every distinct combination of tensors the pipeline was dispatched with
  struct TensorSet final {
    TensorHandle tensors[LVK_MAX_DATA_GRAPH_TENSORS] = {};
    VkDescriptorSet dset = VK_NULL_HANDLE;
  };
  std::vector<TensorSet> tensorSets_;
  VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
  VkDescriptorPool dpool_ = VK_NULL_HANDLE;
  VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkDataGraphPipelineSessionARM session_ = VK_NULL_HANDLE;
  std::vector<VkDeviceMemory> sessionMemory_;
  std::vector<VmaAllocation> sessionAllocations_;
  const char* debugName_ = "";
};

class CommandBuffer final : public ICommandBuffer {
 public:
  CommandBuffer() = default;
  CommandBuffer(VulkanContext* ctx, VulkanImmediateCommands& immediate, uint32_t queueFamilyIndex);
  ~CommandBuffer() override;

  CommandBuffer& operator=(CommandBuffer&& other) = default;

  void cmdBarrier(const Barrier& barrier) override;
  void cmdTransitionToGeneral(const ldr::Span<TextureHandle>& textures, lvk::ShaderStage extraDstStage) const override;
  void cmdTransitionToShaderReadOnly(const ldr::Span<TextureHandle>& textures, lvk::ShaderStage extraDstStage) const override;
  void cmdTransitionToRenderingLocalRead(const ldr::Span<TextureHandle>& textures) const override;

  void cmdBindRayTracingPipeline(lvk::RayTracingPipelineHandle handle) override;

  void cmdBindComputePipeline(lvk::ComputePipelineHandle handle) override;
  void cmdDispatch(const Dimensions& groupCount, const Dependencies& deps) override;
  void cmdDispatchIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, const Dependencies& deps) override;

  void cmdPushDebugGroupLabel(const char* label, uint32_t colorRGBA) const override;
  void cmdInsertDebugEventLabel(const char* label, uint32_t colorRGBA) const override;
  void cmdPopDebugGroupLabel() const override;

  void cmdBeginRendering(const lvk::RenderPass& renderPass, const lvk::Framebuffer& desc, const Dependencies& deps) override;
  void cmdEndRendering() override;
  void cmdNextSubpass() override;

  void cmdBindViewport(const Viewport& viewport) override;
  void cmdBindScissorRect(const ScissorRect& rect) override;

  void cmdBindRenderPipeline(lvk::RenderPipelineHandle handle) override;
  void cmdBindDepthState(const DepthState& state) override;
  void cmdBindStencilState(const StencilState& state) override;

  void cmdBindVertexBuffer(uint32_t index, BufferHandle buffer, uint64_t bufferOffset, uint64_t bufferSize) override;
  void cmdBindIndexBuffer(BufferHandle indexBuffer, IndexFormat indexFormat, uint64_t bufferOffset, uint64_t bufferSize) override;
  void cmdPushConstants(const void* data, size_t size, size_t offset) override;

  void cmdCopyBuffer(BufferHandle srcBuffer, BufferHandle dstBuffer, size_t srcOffset, size_t dstOffset, size_t size) override;
  void cmdFillBuffer(BufferHandle buffer, size_t bufferOffset, size_t size, uint32_t data) override;
  void cmdUpdateBuffer(BufferHandle buffer, size_t bufferOffset, size_t size, const void* data) override;

  void cmdDraw(uint32_t vertexCount, uint32_t instanceCount, uint32_t firstVertex, uint32_t baseInstance) override;
  void cmdDrawIndexed(uint32_t indexCount,
                      uint32_t instanceCount,
                      uint32_t firstIndex,
                      int32_t vertexOffset,
                      uint32_t baseInstance) override;
  void cmdDrawIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, uint32_t drawCount, uint32_t stride = 0) override;
  void cmdDrawIndexedIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, uint32_t drawCount, uint32_t stride = 0) override;
  void cmdDrawIndexedIndirectCount(BufferHandle indirectBuffer,
                                   size_t indirectBufferOffset,
                                   BufferHandle countBuffer,
                                   size_t countBufferOffset,
                                   uint32_t maxDrawCount,
                                   uint32_t stride = 0) override;
  void cmdDrawMeshTasks(const Dimensions& threadgroupCount) override;
  void cmdDrawMeshTasksIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, uint32_t drawCount, uint32_t stride = 0) override;
  void cmdDrawMeshTasksIndirectCount(BufferHandle indirectBuffer,
                                     size_t indirectBufferOffset,
                                     BufferHandle countBuffer,
                                     size_t countBufferOffset,
                                     uint32_t maxDrawCount,
                                     uint32_t stride = 0) override;
  void cmdTraceRays(uint32_t width, uint32_t height, uint32_t depth, const Dependencies& deps) override;
  void cmdTraceRaysIndirect(BufferHandle indirectBuffer, size_t indirectBufferOffset, const Dependencies& deps) override;

  void cmdSetBlendColor(const float color[4]) override;
  void cmdSetDepthBias(float constantFactor, float slopeFactor, float clamp) override;
  void cmdSetDepthBiasEnable(bool enable) override;
  void cmdSetDepthBounds(float minDepthBounds, float maxDepthBounds) override;
  void cmdSetPrimitiveRestartEnable(bool enable) override;
  void cmdSetFragmentShadingRate(const Dimensions& fragmentSize,
                                 ShadingRateCombinerOp primitiveOp,
                                 ShadingRateCombinerOp attachmentOp) override;

  void cmdResetQueryPool(QueryPoolHandle pool, uint32_t firstQuery, uint32_t queryCount) override;
  void cmdWriteTimestamp(QueryPoolHandle pool, uint32_t query) override;

  void cmdClearColorImage(TextureHandle tex, const ClearColorValue& value, const TextureLayers& layers) override;
  void cmdCopyImage(TextureHandle src,
                    TextureHandle dst,
                    const Dimensions& extent,
                    const Offset3D& srcOffset,
                    const Offset3D& dstOffset,
                    const TextureLayers& srcLayers,
                    const TextureLayers& dstLayers) override;
  void cmdGenerateMipmap(TextureHandle handle) override;
  void cmdUpdateTLAS(AccelStructHandle handle, BufferHandle instancesBuffer) override;
  void cmdUpdateBLAS(const ldr::Span<AccelStructHandle>& handles) override;
  void cmdCopyTensor(TensorHandle src, TensorHandle dst) override;
  void cmdDispatchDataGraph(DataGraphPipelineHandle handle,
                            const ldr::Span<const TensorHandle>& inputs,
                            const ldr::Span<const TensorHandle>& outputs,
                            const Dependencies& deps) override;

  operator VkCommandBuffer() const
#if defined(LVK_WITH_RAW_VULKAN)
      override
#endif // defined(LVK_WITH_RAW_VULKAN)
  {
    return getVkCommandBuffer();
  }

  VkCommandBuffer getVkCommandBuffer() const {
    return wrapper_ ? wrapper_->cmdBuf_ : VK_NULL_HANDLE;
  }

  void invalidateBoundPipeline() {
    lastPipelineBound_ = VK_NULL_HANDLE;
  }

 private:
  void bufferBarrier(BufferHandle handle,
                     VkPipelineStageFlags2 srcStage,
                     VkPipelineStageFlags2 dstStage,
                     VkDeviceSize offset = 0,
                     VkDeviceSize size = VK_WHOLE_SIZE);
  void tensorBarriers(const ldr::Span<TensorHandle>& tensors, VkPipelineStageFlags2 srcStage, VkPipelineStageFlags2 dstStage);

  void addCrossQueueDependencies(const Dependencies& deps);
  // Completes a cross-queue ownership transfer for `img` if the producing queue armed one; returns true if an acquire was emitted
  bool acquireOwnershipIfPending(lvk::VulkanImage& img, StageAccess dst) const;
  bool isComputeOnlyQueue() const;

 private:
  friend class VulkanContext;

  VulkanContext* ctx_ = nullptr;
  const VulkanImmediateCommands::CommandBufferWrapper* wrapper_ = nullptr;
  VulkanImmediateCommands* immediate_ = nullptr; // which queue this buffer was acquired from and submits to

  // Highest async-compute timeline value a graphics CB depends on (from Dependencies::waitCompute); waited cross-queue at `submit()`
  uint64_t crossQueueComputeWaitValue_ = 0;
  // Highest graphics timeline value an async-compute CB depends on (from Dependencies::waitGraphics); waited cross-queue at `submit()`
  uint64_t crossQueueGraphicsWaitValue_ = 0;
  uint32_t queueFamilyIndex_ = 0;

  lvk::Framebuffer framebuffer_ = {};
  lvk::SubmitHandle lastSubmitHandle_ = {};

  struct {
    VkDescriptorImageInfo imageInfos[LVK_MAX_COLOR_ATTACHMENTS] = {};
    VkWriteDescriptorSet writes[LVK_MAX_COLOR_ATTACHMENTS] = {};
    uint32_t count = 0;
  } inputAttachments_;

  VkPipeline lastPipelineBound_ = VK_NULL_HANDLE;

  bool isRendering_ = false;
  RenderPassState renderPassState_ = {}; // the "render pass" currently being recorded

  lvk::RenderPipelineHandle currentPipelineGraphics_ = {};
  lvk::ComputePipelineHandle currentPipelineCompute_ = {};
  lvk::RayTracingPipelineHandle currentPipelineRayTracing_ = {};
};

class VulkanStagingDevice final {
 public:
  explicit VulkanStagingDevice(VulkanContext& ctx);
  ~VulkanStagingDevice() = default;

  VulkanStagingDevice(const VulkanStagingDevice&) = delete;
  VulkanStagingDevice& operator=(const VulkanStagingDevice&) = delete;

  void bufferSubData(VulkanBuffer& buffer, size_t dstOffset, size_t size, const void* data);
  void imageData2D(VulkanImage& image,
                   const VkRect2D& imageRegion,
                   uint32_t baseMipLevel,
                   uint32_t numMipLevels,
                   uint32_t baseLayer,
                   uint32_t numLayers,
                   VkFormat format,
                   const void* data,
                   uint32_t bufferRowLength);
  void imageData3D(VulkanImage& image,
                   const VkOffset3D& offset,
                   const VkExtent3D& extent,
                   uint32_t baseMipLevel,
                   uint32_t numMipLevels,
                   VkFormat format,
                   const void* data);
  void getImageData(VulkanImage& image,
                    const VkOffset3D& offset,
                    const VkExtent3D& extent,
                    VkImageSubresourceRange range,
                    VkFormat format,
                    void* outData);

 private:
  enum { kStagingBufferAlignment = 16 }; // updated to support BC7 compressed image

  struct MemoryRegionDesc {
    uint64_t offset_ = 0;
    uint64_t size_ = 0;
    SubmitHandle handle_ = {};
  };

  MemoryRegionDesc getNextFreeOffset(VkDeviceSize size);
  void ensureStagingBufferSize(VkDeviceSize sizeNeeded);
  void insertRegion(const MemoryRegionDesc& region);
  void waitAndReset();

 private:
  VulkanContext& ctx_;
  lvk::Holder<BufferHandle> stagingBuffer_;
  VkDeviceSize stagingBufferSize_ = 0;
  uint32_t stagingBufferCounter_ = 0;
  // the staging buffer grows from minBufferSize up to maxBufferSize as needed
  VkDeviceSize maxBufferSize_ = 0;
  VkDeviceSize minBufferSize_ = 4u * 2048u * 2048u; // ad hoc value to avoid frequent reallocations
  std::vector<MemoryRegionDesc> regions_;
};

class VulkanContext final : public IContext {
 public:
  VulkanContext(const lvk::ContextConfig& config, void* window, void* display = nullptr, VkSurfaceKHR surface = VK_NULL_HANDLE);
  ~VulkanContext() override;

  ICommandBuffer& acquireCommandBuffer(bool dedicatedCompute = false) override;

  SubmitHandle submit(lvk::ICommandBuffer& commandBuffer, TextureHandle present, const ldr::Span<TextureHandle>& release = {}) override;
  void wait(SubmitHandle handle) override;
  [[nodiscard]] bool isReady(SubmitHandle handle) const override;

  Holder<BufferHandle> createBuffer(const BufferDesc& desc, const char* debugName, Result* outResult) override;
  Holder<SamplerHandle> createSampler(const SamplerStateDesc& desc, Result* outResult) override;
  Holder<TextureHandle> createTexture(const TextureDesc& desc, const char* debugName, Result* outResult) override;
  Holder<TextureHandle> createTextureView(TextureHandle texture,
                                          const TextureViewDesc& desc,
                                          const char* debugName,
                                          Result* outResult) override;

  Holder<ComputePipelineHandle> createComputePipeline(const ComputePipelineDesc& desc, Result* outResult) override;
  Holder<RenderPipelineHandle> createRenderPipeline(const RenderPipelineDesc& desc, Result* outResult) override;
  Holder<RayTracingPipelineHandle> createRayTracingPipeline(const RayTracingPipelineDesc& desc, Result* outResult = nullptr) override;
  Holder<ShaderModuleHandle> createShaderModule(const ShaderModuleDesc& desc, Result* outResult) override;

  Holder<QueryPoolHandle> createQueryPool(uint32_t numQueries, const char* debugName, Result* outResult) override;

  Holder<AccelStructHandle> createAccelerationStructure(const AccelStructDesc& desc, Result* outResult) override;
  Holder<TensorHandle> createTensor(const TensorDesc& desc, const char* debugName, Result* outResult) override;
  Holder<TensorHandle> createTensorBufferAliasing(BufferHandle buffer,
                                                  uint64_t bufferOffset,
                                                  const TensorDesc& desc,
                                                  const char* debugName,
                                                  Result* outResult) override;
  Holder<TensorHandle> createTensorTextureAliasing(TextureHandle texture,
                                                   const TensorDesc& desc,
                                                   const char* debugName,
                                                   Result* outResult) override;
  Holder<DataGraphPipelineHandle> createDataGraphPipeline(const DataGraphPipelineDesc& desc, Result* outResult) override;

  void destroy(ComputePipelineHandle handle) override;
  void destroy(RenderPipelineHandle handle) override;
  void destroy(RayTracingPipelineHandle handle) override;
  void destroy(ShaderModuleHandle handle) override;
  void destroy(SamplerHandle handle) override;
  void destroy(BufferHandle handle) override;
  void destroy(TextureHandle handle) override;
  void destroy(QueryPoolHandle handle) override;
  void destroy(AccelStructHandle handle) override;
  void destroy(TensorHandle handle) override;
  void destroy(DataGraphPipelineHandle handle) override;
  void destroy(Framebuffer& fb) override;

  uint64_t gpuAddress(AccelStructHandle handle) const override;

  Result upload(BufferHandle handle, const void* data, size_t size, size_t offset) override;
  Result download(BufferHandle handle, void* data, size_t size, size_t offset) override;
  uint8_t* getMappedPtr(BufferHandle handle) const override;
  uint64_t gpuAddress(BufferHandle handle, size_t offset = 0) const override;
  void flushMappedMemory(BufferHandle handle, size_t offset, size_t size) const override;
  void invalidateMappedMemory(BufferHandle handle, size_t offset, size_t size) const override;

  Result upload(TextureHandle handle, const TextureRangeDesc& range, const void* data, uint32_t bufferRowLength = 0) override;
  Result download(TextureHandle handle, const TextureRangeDesc& range, void* outData) override;
  Result upload(TensorHandle handle, const void* data, size_t size, size_t offset) override;
  Result download(TensorHandle handle, void* data, size_t size, size_t offset) override;
  uint8_t* getMappedPtr(TensorHandle handle) const override;
  TensorDesc getTensorDesc(TensorHandle handle) const override;
  Dimensions getDimensions(TextureHandle handle) const override;
  float getAspectRatio(TextureHandle handle) const override;
  Format getFormat(TextureHandle handle) const override;

  TextureHandle getCurrentSwapchainTexture() override;
  Format getSwapchainFormat() const override;
  ColorSpace getSwapchainColorSpace() const override;
  uint32_t getSwapchainCurrentImageIndex() const override;
  SurfaceTransform getSwapchainSurfaceTransform() const override;
  uint32_t getNumSwapchainImages() const override;
  bool setCurrentPresentMode(PresentMode mode) override;
  PresentMode getCurrentPresentMode() const override;

  uint32_t getFramebufferMSAABitMask() const override;
  [[nodiscard]] Dimensions getShadingRateAttachmentMinTexelSize() const override;
  [[nodiscard]] Dimensions getShadingRateAttachmentMaxTexelSize() const override;
  [[nodiscard]] ldr::Span<const Dimensions> getSupportedFragmentShadingRates() const override;
  [[nodiscard]] Dimensions getFragmentDensityMapMinTexelSize() const override;
  bool isExtensionEnabled(const char* ext) const override;
  bool supportsAsyncCompute() const override {
    return immediateCompute_ != nullptr;
  }
  bool supportsDepthBounds() const override {
    return vkFeatures10_.features.depthBounds == VK_TRUE;
  }
  bool supportsTextureFormat(Format format, TextureUsageFlags usageFlags) const override;
  bool supportsTensorsARM() const override {
    return has_ARM_tensors_;
  }
  bool supportsDataGraphARM() const override {
    return has_ARM_data_graph_;
  }
  bool supportsShaderInterlock() const override {
    return has_EXT_fragment_shader_interlock_;
  }
  bool supportsCooperativeMatrix() const override {
    return has_KHR_cooperative_matrix_;
  }
  bool supportsRayQuery() const override {
    return has_KHR_acceleration_structure_ && has_KHR_ray_query_;
  }
  bool supportsRayTracingPipeline() const override {
    return has_KHR_acceleration_structure_ && has_KHR_ray_tracing_pipeline_;
  }
  bool supportsOpacityMicromap() const override {
    return has_KHR_acceleration_structure_ && has_KHR_opacity_micromap_;
  }
  bool supportsMeshShader() const override {
    return has_EXT_mesh_shader_;
  }
  bool supportsProvokingVertex() const override {
    return has_EXT_provoking_vertex_;
  }
  [[nodiscard]] uint32_t getMultiviewMaxViewCount() const override {
    return vkFeatures11_.multiview ? vkPhysicalDeviceVulkan11Properties_.maxMultiviewViewCount : 1u;
  }
  [[nodiscard]] uint32_t getMultiviewMaxMeshViewCount() const override {
    return has_EXT_mesh_shader_ && vkFeatures11_.multiview && vkMeshShaderFeatures_.multiviewMeshShader
               ? vkMeshShaderProperties_.maxMeshMultiviewViewCount
               : 1u;
  }
  [[nodiscard]] size_t getPipelineCacheData(void* outData, size_t dataSize) const override;
  [[nodiscard]] TensorProperties getTensorProperties() const override;
  [[nodiscard]] TensorUsageFlags getTensorFormatSupport(Format format, TensorTiling tiling) const override;
  [[nodiscard]] uint64_t getTensorBufferSize(const TensorDesc& desc) const override;

  double getTimestampPeriodToMs() const override;
  bool getQueryPoolResults(QueryPoolHandle pool, uint32_t firstQuery, uint32_t queryCount, size_t dataSize, void* outData, size_t stride)
      const override;

  [[nodiscard]] AccelStructSizes getAccelStructSizes(const AccelStructDesc& desc, Result* outResult) const override;

  ///////////////

  VkPipeline getVkPipeline(ComputePipelineHandle handle);
  VkPipeline getVkPipeline(RenderPipelineHandle handle, RenderPassState passState);
  VkPipeline getVkPipeline(RayTracingPipelineHandle handle);

  // the queue a SubmitHandle was produced on (a SubmitHandle is self-describing via its queue family index)
  lvk::VulkanImmediateCommands* getImmediateCommands(SubmitHandle handle) const;

  uint32_t queryDevices(HWDeviceDesc* outDevices, uint32_t maxOutDevices = 1);
  lvk::Result initContext(const HWDeviceDesc& desc);
  lvk::Result initSwapchain(uint32_t width, uint32_t height) override;
  // destroys the swapchain and the surface, then creates both for the new window: all swapchain texture handles become stale
  lvk::Result recreateSurface(void* window, void* display, uint32_t width, uint32_t height);

  BufferHandle createBuffer(VkDeviceSize bufferSize,
                            VkBufferUsageFlags usageFlags,
                            VkMemoryPropertyFlags memFlags,
                            lvk::Result* outResult,
                            const char* debugName = nullptr);
  SamplerHandle createSampler(const VkSamplerCreateInfo& ci,
                              lvk::Result* outResult,
                              lvk::Format yuvFormat = Format_Invalid,
                              const char* debugName = nullptr);
  AccelStructHandle createBLAS(const AccelStructDesc& desc, Result* outResult);
  AccelStructHandle createTLAS(const AccelStructDesc& desc, Result* outResult);
  AccelStructHandle createOpacityMicromap(const AccelStructDesc& desc, Result* outResult);

  bool hasSwapchain() const noexcept {
    return swapchain_ != nullptr;
  }

  const VkPhysicalDeviceProperties& getVkPhysicalDeviceProperties() const {
    return vkPhysicalDeviceProperties2_.properties;
  }
  const VkPhysicalDeviceVulkan11Properties& getVkPhysicalDeviceVulkan11Properties() const {
    return vkPhysicalDeviceVulkan11Properties_;
  }
  const VkPhysicalDeviceVulkan12Properties& getVkPhysicalDeviceVulkan12Properties() const {
    return vkPhysicalDeviceVulkan12Properties_;
  }
  const VkPhysicalDeviceVulkan13Properties& getVkPhysicalDeviceVulkan13Properties() const {
    return vkPhysicalDeviceVulkan13Properties_;
  }

  // OpenXR needs Vulkan instance to find physical device
  VkInstance getVkInstance() const {
    return vkInstance_;
  }
  VkDevice getVkDevice() const {
    return vkDevice_;
  }
  VkPhysicalDevice getVkPhysicalDevice() const {
    return vkPhysicalDevice_;
  }

  // execute a task some time in the future after the submit handle finished processing
  void deferredTask(std::packaged_task<void()>&& task, SubmitHandle handle = SubmitHandle()) const;

  void* getVmaAllocator() const;

  void checkAndUpdateDescriptorSets();
  // patch one slot of the descriptor set in use instead of rebuilding all of them;
  // return `false` when the caller has to fall back to a full rebuild via `awaitingCreation_`
  [[nodiscard]] bool writeTextureDescriptor(uint32_t index);
  [[nodiscard]] bool writeSamplerDescriptor(uint32_t index);
  [[nodiscard]] bool writeAccelStructDescriptor(uint32_t index);
  void bindDefaultDescriptorSets(VkCommandBuffer cmdBuf, VkPipelineBindPoint bindPoint, VkPipelineLayout layout) const;

  [[nodiscard]] uint32_t getMaxStorageBufferRange() const override;

 private:
  struct DescriptorSet {
    uint32_t maxTextures = 0;
    uint32_t maxSamplers = 0;
    uint32_t maxAccelStructs = 0;
    VkDescriptorSetLayout vkDSL = VK_NULL_HANDLE;
    VkDescriptorPool vkDPool = VK_NULL_HANDLE;
    VkDescriptorSet vkDSet = VK_NULL_HANDLE;
    SubmitHandle handle_ = {}; // last use
  };

  lvk::Result createInstance();
  void createSurface(void* window, void* display);
  void createHeadlessSurface();
  void querySurfaceCapabilities();
  void processDeferredTasks() const;
  void waitDeferredTasks();
  void generateMipmap(TextureHandle handle) const;
  lvk::Result growDescriptorPool(VulkanContext::DescriptorSet& dset, uint32_t maxTextures, uint32_t maxSamplers, uint32_t maxAccelStructs);
  Holder<TensorHandle> createTensorImpl(const TensorDesc& desc,
                                        BufferHandle aliasBuffer,
                                        uint64_t aliasOffset,
                                        TextureHandle aliasTexture,
                                        const char* debugName,
                                        Result* outResult);
  VkDescriptorSet getTensorDescriptorSet(DataGraphPipelineState& state, const ldr::Span<const TensorHandle>& tensors);
  void destroyDataGraphPipelineState(DataGraphPipelineState& state);
  ShaderModuleState createShaderModuleFromSPIRV(const void* spirv, size_t numBytes, const char* debugName, Result* outResult) const;
  ShaderModuleState createShaderModuleFromGLSL(ShaderStage stage,
                                               const char* source,
                                               bool optimizeSPIRV,
                                               const char* debugName,
                                               Result* outResult) const;
  ShaderModuleState createShaderModuleFromSlang(ShaderStage stage,
                                                const char* source,
                                                const char* entryPointName,
                                                bool optimizeSPIRV,
                                                const char* debugName,
                                                Result* outResult) const;
  const VkSamplerYcbcrConversionInfo* getOrCreateYcbcrConversionInfo(lvk::Format format);
  VkSampler getOrCreateYcbcrSampler(lvk::Format format);
  void addNextPhysicalDeviceProperties(void* properties);
  // whether to add VK_IMAGE_USAGE_HOST_TRANSFER_BIT to the image described by `ci` (`ci.usage` must not include it yet)
  [[nodiscard]] bool shouldEnableHostImageCopy(const VkImageCreateInfo& ci) const;

  void getBuildInfoBLAS(const AccelStructDesc& desc,
                        VkAccelerationStructureGeometryKHR& geom,
                        VkAccelerationStructureTrianglesOpacityMicromapKHR& outOpacityMicromap,
                        VkAccelerationStructureBuildSizesInfoKHR& outSizesInfo) const;
  void getBuildInfoTLAS(const AccelStructDesc& desc,
                        VkAccelerationStructureGeometryKHR& outGeometry,
                        VkAccelerationStructureBuildSizesInfoKHR& outSizesInfo) const;
  void getBuildInfoOpacityMicromap(const AccelStructDesc& desc,
                                   VkAccelerationStructureGeometryKHR& outGeometry,
                                   VkAccelerationStructureGeometryMicromapDataKHR& outMicromapData,
                                   std::vector<VkMicromapUsageKHR>& outUsageCounts,
                                   VkAccelerationStructureBuildSizesInfoKHR& outSizesInfo) const;
  void createDummyTLAS();
  TensorHandle createTensor(const VkTensorDescriptionARM& description,
                            VkMemoryPropertyFlags memFlags,
                            BufferHandle aliasBuffer,
                            uint64_t aliasOffset,
                            TextureHandle aliasTexture,
                            const char* debugName,
                            Result* outResult);

 private:
  friend class lvk::VulkanSwapchain;
  friend class lvk::VulkanStagingDevice;
  friend class lvk::CommandBuffer;

  VkInstance vkInstance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT vkDebugUtilsMessenger_ = VK_NULL_HANDLE;
  VkSurfaceKHR vkSurface_ = VK_NULL_HANDLE;
  VkPhysicalDevice vkPhysicalDevice_ = VK_NULL_HANDLE;
  VkDevice vkDevice_ = VK_NULL_HANDLE;

  uint32_t khronosValidationVersion_ = 0;

  VkPhysicalDeviceVulkan14Features vkFeatures14_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES};
  VkPhysicalDeviceVulkan13Features vkFeatures13_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features vkFeatures12_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                                    .pNext = &vkFeatures13_};
  VkPhysicalDeviceVulkan11Features vkFeatures11_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                                    .pNext = &vkFeatures12_};
  VkPhysicalDeviceFeatures2 vkFeatures10_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &vkFeatures11_};

 public:
  VkPhysicalDeviceRayTracingPipelinePropertiesKHR rayTracingPipelineProperties_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
  VkPhysicalDeviceAccelerationStructurePropertiesKHR accelerationStructureProperties_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
  VkPhysicalDeviceDriverProperties vkPhysicalDeviceDriverProperties_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
  VkPhysicalDeviceMaintenance6Properties vkMaintenance6Properties_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES};
  VkPhysicalDeviceFragmentDensityMapPropertiesEXT vkFragmentDensityMapProperties_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_PROPERTIES_EXT};
  VkPhysicalDeviceMeshShaderPropertiesEXT vkMeshShaderProperties_ = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT};
  // queried (not chained by default) - only added to vkFeatures10_ when VK_EXT_mesh_shader is supported
  VkPhysicalDeviceMeshShaderFeaturesEXT vkMeshShaderFeatures_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT};
  // queried (not chained by default) - only added to vkFeatures10_ when VK_EXT_fragment_density_map is supported
  VkPhysicalDeviceFragmentDensityMapFeaturesEXT vkFragmentDensityMapFeatures_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_FEATURES_EXT};
  // queried (not chained by default) - only added to vkFeatures10_ when VK_ARM_tensors / VK_ARM_data_graph are supported
  VkPhysicalDeviceTensorFeaturesARM vkTensorFeatures_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_FEATURES_ARM};
  VkPhysicalDeviceDataGraphFeaturesARM vkDataGraphFeatures_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DATA_GRAPH_FEATURES_ARM};
  VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR vkComputeShaderDerivativesFeatures_ = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR};
  // only queried when VK_KHR_opacity_micromap is supported
  VkPhysicalDeviceOpacityMicromapPropertiesKHR opacityMicromapProperties_ = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_KHR};
  // provided by Vulkan 1.4
  VkPhysicalDeviceVulkan14Properties vkPhysicalDeviceVulkan14Properties_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_PROPERTIES,
      &vkPhysicalDeviceDriverProperties_,
  };
  // provided by Vulkan 1.3
  VkPhysicalDeviceVulkan13Properties vkPhysicalDeviceVulkan13Properties_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
      &vkPhysicalDeviceDriverProperties_,
  };
  // provided by Vulkan 1.2
  VkPhysicalDeviceVulkan12Properties vkPhysicalDeviceVulkan12Properties_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
      &vkPhysicalDeviceVulkan13Properties_,
  };
  // provided by Vulkan 1.1
  VkPhysicalDeviceVulkan11Properties vkPhysicalDeviceVulkan11Properties_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
      &vkPhysicalDeviceVulkan12Properties_,
  };
  VkPhysicalDeviceProperties2 vkPhysicalDeviceProperties2_ = {
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      &vkPhysicalDeviceVulkan11Properties_,
      VkPhysicalDeviceProperties{},
  };
  VkPhysicalDeviceFragmentShadingRatePropertiesKHR vkFragmentShadingRateProperties_ = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR};
  VkPhysicalDeviceTensorPropertiesARM vkTensorProperties_ = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TENSOR_PROPERTIES_ARM};

  std::vector<VkFormat> deviceDepthFormats_;
  std::vector<VkSurfaceFormat2KHR> deviceSurfaceFormats_;
  std::vector<Dimensions> fragmentShadingRates_; // fragment sizes from vkGetPhysicalDeviceFragmentShadingRatesKHR()
  VkSurfaceCapabilities2KHR deviceSurfaceCaps_ = {.sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR};
  std::vector<VkPresentModeKHR> devicePresentModes_;

 public:
  DeviceQueues deviceQueues_;
  std::unique_ptr<lvk::VulkanSwapchain> swapchain_;
  std::unique_ptr<lvk::VulkanImmediateCommands> immediate_;
  std::unique_ptr<lvk::VulkanImmediateCommands> immediateCompute_; // dedicated async-compute queue (optional)
  std::unique_ptr<lvk::VulkanStagingDevice> stagingDevice_;
  VkDescriptorSetLayout dslInputAttachments_ = VK_NULL_HANDLE;
  std::vector<DescriptorSet> DSets_ = {};
  size_t lastUpdatedDSet_ = 0;
  // don't use staging on devices with shared host-visible memory
  bool useStaging_ = true;

  std::unique_ptr<struct VulkanContextImpl> pimpl_;

  VkPipelineCache pipelineCache_ = VK_NULL_HANDLE;

  // a texture/sampler was created since the last descriptor set update
  mutable bool awaitingCreation_ = false;
  mutable bool awaitingNewImmutableSamplers_ = false;

  lvk::ContextConfig config_;
  // Adreno GPUs do not support unbounded arrays of acceleration structures (kTLAS[]) - use a fixed-size array declaration in shaders
  bool workaround_fixedSizeAccelStructArray_ = false;
  // Adreno GPUs do not support arrays (of any size) of combined image samplers with YCbCr immutable samplers - use one non-array sampler
  bool workaround_noYcbcrSamplerArray_ = false;
  // Adreno 840 returns no hits from a TLAS with multiple instances built with AllowUpdate - build it without and rebuild it on updates
  bool workaround_noMultiInstanceTLASUpdate_ = false;
  // Quest 3 (Adreno 740) lacks `VK_KHR_maintenance5` - cannot use the shader module identifier path
  // in `VkPipelineShaderStageCreateInfo`; must materialize a real `VkShaderModule` for each stage
  bool workaround_noMaintenance5_ = false;

  bool has_KHR_acceleration_structure_ = false;
  bool has_KHR_ray_query_ = false;
  bool has_KHR_ray_tracing_pipeline_ = false;
  bool has_KHR_device_address_commands_ = false;
  bool has_KHR_opacity_micromap_ = false; // requires VK_KHR_device_address_commands
  bool has_EXT_ray_tracing_invocation_reorder = false;
  bool has_8BitIndices_ = false; // VK_KHR_index_type_uint8 or VK_EXT_index_type_uint8
  bool has_KHR_calibrated_timestamps_ = false;
  bool has_EXT_swapchain_colorspace_ = false;
  bool has_KHR_swapchain_maintenance1_ = false; // VK_KHR_swapchain_maintenance1 or VK_EXT_swapchain_maintenance1
  bool has_EXT_hdr_metadata_ = false;
  bool has_EXT_device_fault_ = false;
  bool has_EXT_shader_tile_image = false;
  bool has_EXT_mesh_shader_ = false;
  bool has_EXT_provoking_vertex_ = false;
  bool has_EXT_shader_replicated_composites_ = false;
  bool has_EXT_fragment_shader_interlock_ = false;
  bool has_MVK_macos_surface_ = false;
  bool has_KHR_compute_shader_derivatives_ = false;
  bool has_KHR_cooperative_matrix_ = false;
  bool has_KHR_shared_presentable_image_ = false;
  bool has_KHR_present_mode_fifo_latest_ready_ = false;
  bool has_KHR_maintenance6_ = false; // promoted to Vulkan 1.4; optional because Quest 3 does not support it
  bool has_KHR_fragment_shading_rate_ = false;
  bool has_EXT_fragment_density_map_ = false;
  bool has_EXT_fragment_density_map2_ = false;
  bool has_EXT_host_image_copy_ = false; // promoted to Vulkan 1.4
  bool has_EXT_dynamic_rendering_unused_attachments_ = false;
  bool has_ARM_tensors_ = false;
  bool has_ARM_data_graph_ = false;
  bool hasMLEmulationLayer_ = false;
  // VK_EXT_host_image_copy
  bool hostImageCopyToShaderReadOnly_ = false; // SHADER_READ_ONLY_OPTIMAL is a usable copy destination
  bool hostImageCopyToGeneral_ = false; // GENERAL is a usable copy destination (for images which cannot be sampled)
  bool hostImageCopyIdenticalMemoryTypeRequirements_ = false; // HOST_TRANSFER preserves memory type requirements
  VkPhysicalDeviceMemoryProperties memoryProperties_ = {}; // memory types and heaps (filled only when VK_EXT_host_image_copy is enabled)
  std::vector<const char*> enabledInstanceExtensionNames_;
  std::vector<const char*> enabledDeviceExtensionNames_;
  std::vector<VkFormatProperties2> formatProperties_{lvk::Format_YUV_420p + 1};

  TextureHandle dummyTexture_;
  // BLAS and empty slots of `kBinding_AccelerationStructures` need a valid TLAS too
  BufferHandle dummyTLASBuffer_;
  VkAccelerationStructureKHR dummyTLAS_ = VK_NULL_HANDLE;

  ldr::Pool<lvk::ShaderModule, lvk::ShaderModuleState> shaderModulesPool_;
  ldr::Pool<lvk::RenderPipeline, lvk::RenderPipelineState> renderPipelinesPool_;
  ldr::Pool<lvk::ComputePipeline, lvk::ComputePipelineState> computePipelinesPool_;
  ldr::Pool<lvk::RayTracingPipeline, lvk::RayTracingPipelineState> rayTracingPipelinesPool_;
  ldr::Pool<lvk::Sampler, VkSampler> samplersPool_;
  ldr::Pool<lvk::Buffer, lvk::VulkanBuffer> buffersPool_;
  ldr::Pool<lvk::Texture, lvk::VulkanImage> texturesPool_;
  ldr::Pool<lvk::QueryPool, VkQueryPool> queriesPool_;
  ldr::Pool<lvk::AccelerationStructure, lvk::AccelerationStructure> accelStructuresPool_;
  ldr::Pool<lvk::Tensor, lvk::VulkanTensor> tensorsPool_;
  ldr::Pool<lvk::DataGraphPipeline, lvk::DataGraphPipelineState> dataGraphPipelinesPool_;
};

} // namespace lvk
