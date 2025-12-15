/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "HelpersImGui.h"

#if !defined(LVK_IMGUI_EXTERNAL)
#include "imgui/imgui.cpp"
#include "imgui/imgui_draw.cpp"
#include "imgui/imgui_tables.cpp"
#include "imgui/imgui_widgets.cpp"

#if LVK_WITH_GLFW
#include "imgui/backends/imgui_impl_glfw.cpp"
#endif // LVK_WITH_GLFW

#if LVK_WITH_SDL3
#include "imgui/backends/imgui_impl_sdl3.cpp"
#endif // LVK_WITH_SDL3

#else // LVK_IMGUI_EXTERNAL

#if LVK_WITH_GLFW
#include <imgui_impl_glfw.h>
#endif // LVK_WITH_GLFW

#if LVK_WITH_SDL3
#include <imgui_impl_sdl3.h>
#endif // LVK_WITH_SDL3

#endif // !defined(LVK_IMGUI_EXTERNAL)

#if defined(LVK_WITH_IMPLOT)
#if !defined(LVK_IMPLOT_EXTERNAL)
#include "implot/implot.cpp"
#include "implot/implot_items.cpp"
#else // LVK_IMPLOT_EXTERNAL
#include <implot.h>
#endif // !defined(LVK_IMPLOT_EXTERNAL)
#endif // LVK_WITH_IMPLOT

#include <math.h>

#include <vector>

namespace {

static const char* codeVS = R"(
layout (location = 0) out vec4 out_color;
layout (location = 1) out vec2 out_uv;

struct Vertex {
  float x, y;
  float u, v;
  uint rgba;
};

layout(std430, buffer_reference) readonly buffer VertexBuffer {
  Vertex vertices[];
};

layout(push_constant) uniform PushConstants {
  vec4 LRTB;
  VertexBuffer vb;
  uint textureId;
  uint samplerId;
  vec2 clipRotation;
} pc;

void main() {
  float L = pc.LRTB.x;
  float R = pc.LRTB.y;
  float T = pc.LRTB.z;
  float B = pc.LRTB.w;
  mat4 proj = mat4(
    2.0 / (R - L),                   0.0,  0.0, 0.0,
    0.0,                   2.0 / (T - B),  0.0, 0.0,
    0.0,                             0.0, -1.0, 0.0,
    (R + L) / (L - R), (T + B) / (B - T),  0.0, 1.0);
  Vertex v = pc.vb.vertices[gl_VertexIndex];
  out_color = unpackUnorm4x8(v.rgba);
  out_uv = vec2(v.u, v.v);
  vec4 p = proj * vec4(v.x, v.y, 0, 1);
  float c = pc.clipRotation.x;
  float s = pc.clipRotation.y;
  gl_Position = vec4(c * p.x - s * p.y, s * p.x + c * p.y, p.z, p.w);
})";

static const char* codeFS = R"(
layout (location = 0) in vec4 in_color;
layout (location = 1) in vec2 in_uv;

layout (location = 0) out vec4 out_color;

layout (constant_id = 0) const bool kNonLinearColorSpace = false;

layout(push_constant) uniform PushConstants {
  vec4 LRTB;
  vec2 vb;
  uint textureId;
  uint samplerId;
  vec2 clipRotation;
} pc;

void main() {
  vec4 c = in_color * texture(nonuniformEXT(sampler2D(kTextures2D[pc.textureId], kSamplers[pc.samplerId])), in_uv);
  // Render UI in linear color space to sRGB framebuffer.
  out_color = kNonLinearColorSpace ? vec4(pow(c.rgb, vec3(2.2)), c.a) : c;
})";

void rotateRect(VkSurfaceTransformFlagBitsKHR transform, uint32_t imageWidth, uint32_t imageHeight, float& x, float& y, float& w, float& h) {
  const float x0 = x;
  const float y0 = y;
  switch (transform) {
  case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
    x = (float)imageWidth - y0 - h;
    y = x0;
    std::swap(w, h);
    break;
  case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
    x = (float)imageWidth - x0 - w;
    y = (float)imageHeight - y0 - h;
    break;
  case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
    x = y0;
    y = (float)imageHeight - x0 - w;
    std::swap(w, h);
    break;
  default:
    break;
  }
}

} // namespace

namespace lvk {

struct ImGuiRendererImpl {
  std::vector<lvk::Holder<lvk::TextureHandle>> textures_;
};

lvk::Holder<lvk::RenderPipelineHandle> ImGuiRenderer::createNewPipelineState(const lvk::Framebuffer& desc) {
  const uint32_t nonLinearColorSpace = ctx_.getSwapchainColorSpace() == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR ? 1u : 0u;
  static_assert(LVK_MAX_COLOR_ATTACHMENTS == 8, "Update all color attachments below");
  return ctx_.createRenderPipeline(
      {
          .smVert = vert_,
          .smFrag = frag_,
          .specInfo = {.entries = {{.constantId = 0, .size = sizeof(nonLinearColorSpace)}},
                       .data = &nonLinearColorSpace,
                       .dataSize = sizeof(nonLinearColorSpace)},
          .color = {{.format = ctx_.getFormat(desc.color[0].texture),
                     .blendEnabled = true,
                     .srcRGBBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
                     .dstRGBBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                     .dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA},
                    {.format = desc.color[1].texture ? ctx_.getFormat(desc.color[1].texture) : lvk::Format_Invalid},
                    {.format = desc.color[2].texture ? ctx_.getFormat(desc.color[2].texture) : lvk::Format_Invalid},
                    {.format = desc.color[3].texture ? ctx_.getFormat(desc.color[3].texture) : lvk::Format_Invalid},
                    {.format = desc.color[4].texture ? ctx_.getFormat(desc.color[4].texture) : lvk::Format_Invalid},
                    {.format = desc.color[5].texture ? ctx_.getFormat(desc.color[5].texture) : lvk::Format_Invalid},
                    {.format = desc.color[6].texture ? ctx_.getFormat(desc.color[6].texture) : lvk::Format_Invalid},
                    {.format = desc.color[7].texture ? ctx_.getFormat(desc.color[7].texture) : lvk::Format_Invalid}},
          .depthFormat = desc.depthStencil.texture ? ctx_.getFormat(desc.depthStencil.texture) : lvk::Format_Invalid,
          .cullMode = VK_CULL_MODE_NONE,
          .debugName = "ImGuiRenderer: createNewPipelineState()",
      },
      nullptr);
}

ImGuiRenderer::ImGuiRenderer(lvk::IContext& device, lvk::LVKwindow* window, const char* defaultFontTTF, float fontSizePixels)
: ImGuiRenderer(device, window, nullptr, 0, fontSizePixels) {
  if (defaultFontTTF) {
    ImGui::GetIO().Fonts->Clear();
    updateFont(defaultFontTTF, nullptr, 0, fontSizePixels);
  }
}

ImGuiRenderer::ImGuiRenderer(lvk::IContext& device, lvk::LVKwindow* window, const void* fontData, size_t fontDataSize, float fontSizePixels)
: ctx_(device)
, pimpl_(new ImGuiRendererImpl)
, window_(window)
, hasUnusedAttachments_(device.isExtensionEnabled("VK_EXT_dynamic_rendering_unused_attachments")) {
  ImGui::CreateContext();
#if defined(LVK_WITH_IMPLOT)
  ImPlot::CreateContext();
#endif // LVK_WITH_IMPLOT

  ImGuiIO& io = ImGui::GetIO();
  io.BackendRendererName = "imgui-lvk";
  io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
  io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;

#if LVK_WITH_GLFW
  if (window_) {
    ImGui_ImplGlfw_InitForOther(window_, true);
  }
#endif // LVK_WITH_GLFW
#if LVK_WITH_SDL3
  if (window_) {
    ImGui_ImplSDL3_InitForOther(window);
  }
#endif // LVK_WITH_SDL3

  updateFont(nullptr, fontData, fontDataSize, fontSizePixels);

  vert_ = ctx_.createShaderModule({codeVS, Stage_Vert, "Shader Module: imgui (vert)"});
  frag_ = ctx_.createShaderModule({codeFS, Stage_Frag, "Shader Module: imgui (frag)"});
  samplerClamp_ = ctx_.createSampler({
      .wrapU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .wrapV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .wrapW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
      .mipLodMax = 0,
  });
}

ImGuiRenderer::~ImGuiRenderer() {
  ImGuiIO& io = ImGui::GetIO();
  io.Fonts->TexRef = ImTextureRef();
#if LVK_WITH_GLFW
  if (window_) {
    ImGui_ImplGlfw_Shutdown();
  }
#endif // LVK_WITH_GLFW
#if LVK_WITH_SDL3
  if (window_) {
    ImGui_ImplSDL3_Shutdown();
  }
#endif // LVK_WITH_SDL3
#if defined(LVK_WITH_IMPLOT)
  ImPlot::DestroyContext();
#endif // LVK_WITH_IMPLOT
  ImGui::DestroyContext();

  delete (pimpl_);
}

void ImGuiRenderer::updateFont(const char* defaultFontTTF, const void* fontData, size_t fontDataSize, float fontSizePixels) {
  ImGuiIO& io = ImGui::GetIO();

  ImFontConfig cfg = ImFontConfig();
  cfg.RasterizerMultiply = 1.5f;
  cfg.SizePixels = ceilf(fontSizePixels);
  cfg.PixelSnapH = true;
  cfg.OversampleH = 4;
  cfg.OversampleV = 4;

  ImFont* font = nullptr;
  if (defaultFontTTF) {
    cfg.FontDataOwnedByAtlas = true;
    font = io.Fonts->AddFontFromFileTTF(defaultFontTTF, cfg.SizePixels, &cfg);
  } else if (fontData && fontDataSize) {
    cfg.FontDataOwnedByAtlas = false;
    font = io.Fonts->AddFontFromMemoryTTF(const_cast<void*>(fontData), (int)fontDataSize, cfg.SizePixels, &cfg);
  } else {
    font = io.Fonts->AddFontDefault(&cfg);
  }

  io.Fonts->Flags |= ImFontAtlasFlags_NoPowerOfTwoHeight;

  io.FontDefault = font;
}

void ImGuiRenderer::beginFrame(const lvk::Framebuffer& desc) {
  ImGuiIO& io = ImGui::GetIO();
  io.IniFilename = nullptr;

  const lvk::Format colorFormat = ctx_.getFormat(desc.color[0].texture);
  const lvk::Format depthFormat = desc.depthStencil.texture ? ctx_.getFormat(desc.depthStencil.texture) : lvk::Format_Invalid;
  if (pipeline_.empty() || pipelineColorFormat_ != colorFormat || pipelineDepthFormat_ != depthFormat) {
    // ImGui writes only into the first color attachment; `VK_EXT_dynamic_rendering_unused_attachments` allows us to leave all the
    // other attachments out of the pipeline, so that it can be used with any framebuffer layout
    pipeline_ = createNewPipelineState(hasUnusedAttachments_ ? lvk::Framebuffer{.color = {{.texture = desc.color[0].texture}}} : desc);
    pipelineColorFormat_ = colorFormat;
    pipelineDepthFormat_ = depthFormat;
  }
#if LVK_WITH_GLFW || LVK_WITH_SDL3
  if (window_) {
#if LVK_WITH_GLFW
    ImGui_ImplGlfw_NewFrame();
#endif // LVK_WITH_GLFW
#if LVK_WITH_SDL3
    ImGui_ImplSDL3_NewFrame();
#endif // LVK_WITH_SDL3
  } else
#endif // LVK_WITH_GLFW || LVK_WITH_SDL3
  {
    const lvk::Dimensions dim = ctx_.getDimensions(desc.color[0].texture);
    const bool quarterTurn = lvk::isQuarterTurn(ctx_.getSwapchainSurfaceTransform());
    io.DisplaySize = quarterTurn ? ImVec2((float)dim.height, (float)dim.width) : ImVec2((float)dim.width, (float)dim.height);
  }
  ImGui::NewFrame();
}

void ImGuiRenderer::endFrame(lvk::ICommandBuffer& cmdBuffer) {
  static_assert(sizeof(ImDrawIdx) == 2);
  LVK_ASSERT_MSG(sizeof(ImDrawIdx) == 2, "The constants below may not work with the ImGui data.");

  ImGui::EndFrame();
  ImGui::Render();

  ImDrawData* dd = ImGui::GetDrawData();

  if (dd->Textures) {
    for (ImTextureData* tex : *dd->Textures) {
      switch (tex->Status) {
      case ImTextureStatus_OK:
        continue;
      case ImTextureStatus_Destroyed:
        continue;
      case ImTextureStatus_WantCreate:
        LVK_ASSERT(tex->TexID == ImTextureID_Invalid && !tex->BackendUserData);
        LVK_ASSERT(tex->Format == ImTextureFormat_RGBA32);
        LVK_ASSERT(tex->BytesPerPixel == 4);
        pimpl_->textures_.emplace_back(ctx_.createTexture({
            .type = lvk::TextureType_2D,
            .format = lvk::Format_RGBA_UN8,
            .dimensions = {(uint32_t)tex->Width, (uint32_t)tex->Height},
            .usage = lvk::TextureUsageBits_Sampled,
            .data = tex->Pixels,
            .debugName = "ImGuiTexture",
        }));
        tex->SetTexID((ImTextureID)pimpl_->textures_.back().index());
        tex->BackendUserData = pimpl_->textures_.back().handleAsVoid();
        tex->SetStatus(ImTextureStatus_OK);
        continue;
      case ImTextureStatus_WantUpdates:
        LVK_ASSERT(tex->Format == ImTextureFormat_RGBA32);
        LVK_ASSERT(tex->BytesPerPixel == 4);
        ctx_.upload(TextureHandle(tex->BackendUserData),
                    TextureRangeDesc{
                        .offset = {tex->UpdateRect.x, tex->UpdateRect.y, 0},
                        .dimensions = {tex->UpdateRect.w, tex->UpdateRect.h, 1},
                    },
                    tex->GetPixelsAt(tex->UpdateRect.x, tex->UpdateRect.y),
                    tex->Width);
        tex->SetStatus(ImTextureStatus_OK);
        continue;
      case ImTextureStatus_WantDestroy:
        for (lvk::Holder<TextureHandle>& holder : pimpl_->textures_) {
          if (holder.handleAsVoid() == tex->BackendUserData) {
            holder = std::move(pimpl_->textures_.back());
            pimpl_->textures_.pop_back();
            break;
          }
        }
        tex->SetTexID(ImTextureID_Invalid);
        tex->SetStatus(ImTextureStatus_Destroyed);
        tex->BackendUserData = nullptr;
        continue;
      }
    }
  }

  // textures were updated above even when there is nothing to render
  const float fb_width = dd->DisplaySize.x * dd->FramebufferScale.x;
  const float fb_height = dd->DisplaySize.y * dd->FramebufferScale.y;
  if (fb_width <= 0 || fb_height <= 0 || !dd->CmdLists.Size) {
    return;
  }

  const VkSurfaceTransformFlagBitsKHR surfaceTransform = ctx_.getSwapchainSurfaceTransform();
  float rotationCos = 1.0f;
  float rotationSin = 0.0f;
  lvk::getSurfaceTransformRotation(surfaceTransform, rotationCos, rotationSin);
  const bool quarterTurn = lvk::isQuarterTurn(surfaceTransform);
  const float image_width = quarterTurn ? fb_height : fb_width;
  const float image_height = quarterTurn ? fb_width : fb_height;

  cmdBuffer.cmdPushDebugGroupLabel("ImGui Rendering", 0xff00ff00);
  cmdBuffer.cmdBindDepthState({});
  cmdBuffer.cmdBindViewport({
      .x = 0.0f,
      .y = 0.0f,
      .width = image_width,
      .height = image_height,
  });

  const float L = dd->DisplayPos.x;
  const float R = dd->DisplayPos.x + dd->DisplaySize.x;
  const float T = dd->DisplayPos.y;
  const float B = dd->DisplayPos.y + dd->DisplaySize.y;

  const ImVec2 clip_off = dd->DisplayPos;
  const ImVec2 clip_scale = dd->FramebufferScale;

  DrawableData& drawableData = drawables_[frameIndex_];
  frameIndex_ = (frameIndex_ + 1) % LVK_ARRAY_NUM_ELEMENTS(drawables_);

  if (drawableData.numAllocatedIndices_ < dd->TotalIdxCount) {
    drawableData.ib_ = ctx_.createBuffer({
        .usage = lvk::BufferUsageBits_Index,
        .storage = lvk::StorageType_HostVisible,
        .size = dd->TotalIdxCount * sizeof(ImDrawIdx),
        .debugName = "ImGui: drawableData.ib_",
    });
    drawableData.numAllocatedIndices_ = dd->TotalIdxCount;
  }
  if (drawableData.numAllocatedVerteices_ < dd->TotalVtxCount) {
    drawableData.vb_ = ctx_.createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_HostVisible,
        .size = dd->TotalVtxCount * sizeof(ImDrawVert),
        .debugName = "ImGui: drawableData.vb_",
    });
    drawableData.numAllocatedVerteices_ = dd->TotalVtxCount;
  }

  // upload vertex/index buffers; a non-empty list of draw commands can still contain no vertices (e.g. only user callbacks)
  if (dd->TotalVtxCount) {
    ImDrawVert* vtx = (ImDrawVert*)ctx_.getMappedPtr(drawableData.vb_);
    uint16_t* idx = (uint16_t*)ctx_.getMappedPtr(drawableData.ib_);
    for (const ImDrawList* cmdList : dd->CmdLists) {
      memcpy(vtx, cmdList->VtxBuffer.Data, cmdList->VtxBuffer.Size * sizeof(ImDrawVert));
      memcpy(idx, cmdList->IdxBuffer.Data, cmdList->IdxBuffer.Size * sizeof(ImDrawIdx));
      vtx += cmdList->VtxBuffer.Size;
      idx += cmdList->IdxBuffer.Size;
    }
    ctx_.flushMappedMemory(drawableData.vb_, 0, dd->TotalVtxCount * sizeof(ImDrawVert));
    ctx_.flushMappedMemory(drawableData.ib_, 0, dd->TotalIdxCount * sizeof(ImDrawIdx));
  }

  uint32_t idxOffset = 0;
  uint32_t vtxOffset = 0;

  cmdBuffer.cmdBindIndexBuffer(drawableData.ib_, VK_INDEX_TYPE_UINT16);
  cmdBuffer.cmdBindRenderPipeline(pipeline_);

  for (const ImDrawList* cmdList : dd->CmdLists) {
    for (int cmd_i = 0; cmd_i < cmdList->CmdBuffer.Size; cmd_i++) {
      const ImDrawCmd cmd = cmdList->CmdBuffer[cmd_i];

      if (cmd.UserCallback) {
        if (cmd.UserCallback == ImDrawCallback_ResetRenderState) {
          cmdBuffer.cmdBindViewport({.x = 0.0f, .y = 0.0f, .width = fb_width, .height = fb_height});
          cmdBuffer.cmdBindIndexBuffer(drawableData.ib_, VK_INDEX_TYPE_UINT16);
          cmdBuffer.cmdBindRenderPipeline(pipeline_);
        } else {
          cmd.UserCallback(cmdList, &cmd);
        }
        continue;
      }

      ImVec2 clipMin((cmd.ClipRect.x - clip_off.x) * clip_scale.x, (cmd.ClipRect.y - clip_off.y) * clip_scale.y);
      ImVec2 clipMax((cmd.ClipRect.z - clip_off.x) * clip_scale.x, (cmd.ClipRect.w - clip_off.y) * clip_scale.y);
      // clang-format off
      if (clipMin.x < 0.0f) clipMin.x = 0.0f;
      if (clipMin.y < 0.0f) clipMin.y = 0.0f;
      if (clipMax.x > fb_width ) clipMax.x = fb_width;
      if (clipMax.y > fb_height) clipMax.y = fb_height;
      if (clipMax.x <= clipMin.x || clipMax.y <= clipMin.y)
         continue;
      // clang-format on
      struct VulkanImguiBindData {
        float LRTB[4]; // ortho projection: left, right, top, bottom
        uint64_t vb = 0;
        uint32_t textureId = 0;
        uint32_t samplerId = 0;
        float clipRotation[2] = {1.0f, 0.0f};
      } bindData = {
          .LRTB = {L, R, T, B},
          .vb = ctx_.gpuAddress(drawableData.vb_),
          .textureId = static_cast<uint32_t>(cmd.GetTexID()),
          .samplerId = samplerClamp_.index(),
          .clipRotation = {rotationCos, rotationSin},
      };
      cmdBuffer.cmdPushConstants(bindData);
      float scissorX = clipMin.x;
      float scissorY = clipMin.y;
      float scissorW = clipMax.x - clipMin.x;
      float scissorH = clipMax.y - clipMin.y;
      rotateRect(surfaceTransform, uint32_t(image_width), uint32_t(image_height), scissorX, scissorY, scissorW, scissorH);
      cmdBuffer.cmdBindScissorRect({uint32_t(scissorX), uint32_t(scissorY), uint32_t(scissorW), uint32_t(scissorH)});
      cmdBuffer.cmdDrawIndexed(cmd.ElemCount, 1u, idxOffset + cmd.IdxOffset, int32_t(vtxOffset + cmd.VtxOffset));
    }
    idxOffset += cmdList->IdxBuffer.Size;
    vtxOffset += cmdList->VtxBuffer.Size;
  }

  // restore the full framebuffer scissor rect
  cmdBuffer.cmdBindScissorRect({.width = uint32_t(fb_width), .height = uint32_t(fb_height)});

  cmdBuffer.cmdPopDebugGroupLabel();
}

} // namespace lvk
