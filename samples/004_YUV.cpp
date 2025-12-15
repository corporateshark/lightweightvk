/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "VulkanApp.h"
#include <ldrutils/lutils/ScopeExit.h>

#include <filesystem>

const char* codeSlang = R"(
struct VertexOutput {
  float4 sv_Position : SV_Position;
  float2 uv          : TEXCOORD0;
};

static const float2 pos[4] = {
  float2(-1.0, -1.0),
  float2(-1.0, +1.0),
  float2(+1.0, -1.0),
  float2(+1.0, +1.0)
};

[[vk::constant_id(0)]] const uint textureId = 0;

[shader("vertex")]
VertexOutput vertexMain(uint vertexID : SV_VertexID) {
  VertexOutput out;
  out.sv_Position = float4(pos[vertexID], 0.0, 1.0);
  out.uv = pos[vertexID] * 0.5 + 0.5;
  out.uv.y = 1.0 - out.uv.y;
  return out;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target0 {
  return kSamplersYUV[textureId].Sample(input.uv);
}
)";

const char* codeVS = R"(
#version 460
layout (location=0) out vec2 uv;
const vec2 pos[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2(-1.0, +1.0),
  vec2(+1.0, -1.0),
  vec2(+1.0, +1.0)
);
void main() {
  gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
  uv = pos[gl_VertexIndex] * 0.5 + 0.5;
    uv.y = 1.0-uv.y;
}
)";

const char* codeFS = R"(
layout (location=0) in vec2 uv;
layout (location=0) out vec4 out_FragColor;

layout (constant_id = 0) const uint textureId = 0;

void main() {
  out_FragColor = texture(kSamplersYUV[textureId], uv);
}
)";

size_t currentDemo_ = 0;

// demonstrate different YUV formats
struct YUVFormatDemo {
  const char* name;
  lvk::Format format;
  lvk::Holder<lvk::TextureHandle> texture;
  lvk::Holder<lvk::RenderPipelineHandle> renderPipelineState;
  lvk::Holder<lvk::TextureHandle> planes[3]; // views of the individual planes: Y and UV (NV12) or Y, U and V (420p)
};

struct Resources {
  lvk::Holder<lvk::ShaderModuleHandle> vert;
  lvk::Holder<lvk::ShaderModuleHandle> frag;
  std::vector<YUVFormatDemo> demos;
};

Resources res_;

void createDemo(VulkanApp& app, const char* name, lvk::Format format, const char* fileName) {
  const std::string filePath = (std::filesystem::path(app.folderContentRoot_) / "src" / fileName).string();
  const int32_t texWidth = 1920;
  const int32_t texHeight = 1080;

  std::vector<uint8_t> pixels = app.loadFile(filePath.c_str());

  LVK_ASSERT_MSG(!pixels.empty(), "Cannot load textures. Run `deploy_content.py`/`deploy_content_android.py` before running this app.");
  if (pixels.empty()) {
    printf("Cannot load textures. Run `deploy_content.py`/`deploy_content_android.py` before running this app.");
    std::terminate();
  }

  LVK_ASSERT(pixels.size() == (size_t)texWidth * texHeight * 3 / 2);

  lvk::IContext* ctx = app.ctx_.get();

  lvk::Holder<lvk::TextureHandle> texture = ctx->createTexture({
      .type = lvk::TextureType_2D,
      .format = format,
      .dimensions = {(uint32_t)texWidth, (uint32_t)texHeight},
      .usage = lvk::TextureUsageBits_Sampled,
      .data = pixels.data(),
      .debugName = name,
  });

  const uint32_t textureId = texture.index();

  // a plane view samples the plane with its own format (R8 or RG8) and without the Y'CbCr conversion
  lvk::Holder<lvk::TextureHandle> planes[3];
  for (uint32_t p = 0; p != lvk::getNumImagePlanes(format); p++) {
    const bool isSingleChannel = !(format == lvk::Format_YUV_NV12 && p == 1);
    const VkComponentMapping grayscale = {
        .r = VK_COMPONENT_SWIZZLE_R, .g = VK_COMPONENT_SWIZZLE_R, .b = VK_COMPONENT_SWIZZLE_R, .a = VK_COMPONENT_SWIZZLE_ONE};
    char debugName[256] = {0};
    (void)snprintf(debugName, sizeof(debugName) - 1, "%s (plane %u)", name, p);
    planes[p] = ctx->createTextureView(texture,
                                       {
                                           .components = isSingleChannel ? grayscale : VkComponentMapping{},
                                           .aspect = VkImageAspectFlagBits(VK_IMAGE_ASPECT_PLANE_0_BIT << p),
                                       },
                                       debugName);
  }

  res_.demos.push_back({
      .name = name,
      .format = format,
      .texture = std::move(texture),
      .renderPipelineState = ctx->createRenderPipeline({
          .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
          .smVert = res_.vert,
          .smFrag = res_.frag,
          .specInfo = {.entries = {{.constantId = 0, .size = sizeof(uint32_t)}}, .data = &textureId, .dataSize = sizeof(textureId)},
          .color = {{.format = ctx->getSwapchainFormat()}},
          .debugName = name,
      }),
      .planes = {std::move(planes[0]), std::move(planes[1]), std::move(planes[2])},
  });
}

VULKAN_APP_MAIN {
  const VulkanAppConfig cfg{
      .width = 0,
      .height = 0,
  };
  VULKAN_APP_DECLARE(app, cfg);

  lvk::IContext* ctx = app.ctx_.get();

#if defined(LVK_DEMO_WITH_SLANG)
  res_.vert = ctx->createShaderModule({codeSlang, lvk::Stage_Vert, "Shader Module: main (vert)"});
  res_.frag = ctx->createShaderModule({codeSlang, lvk::Stage_Frag, "Shader Module: main (frag)"});
#else
  res_.vert = ctx->createShaderModule({codeVS, lvk::Stage_Vert, "Shader Module: main (vert)"});
  res_.frag = ctx->createShaderModule({codeFS, lvk::Stage_Frag, "Shader Module: main (frag)"});
#endif // defined(LVK_DEMO_WITH_SLANG)

  createDemo(app, "YUV NV12", lvk::Format_YUV_NV12, "igl-samples/output_frame_900.nv12.yuv");
  createDemo(app, "YUV 420p", lvk::Format_YUV_420p, "igl-samples/output_frame_900.420p.yuv");

#if !defined(ANDROID)
#if LVK_WITH_GLFW
  app.addMouseButtonCallback([](auto* window, int button, int action, int mods) {
    if (action == GLFW_PRESS && !res_.demos.empty() && !ImGui::GetIO().WantCaptureMouse) {
      currentDemo_ = (currentDemo_ + 1) % res_.demos.size();
    }
  });
  app.addKeyCallback([](GLFWwindow* window, int key, int, int action, int) {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
      glfwSetWindowShouldClose(window, GLFW_TRUE);
    } else if (key == GLFW_KEY_T && action == GLFW_PRESS) {
      currentDemo_ = 0;
      if (!res_.demos.empty()) {
        res_.demos.pop_back();
      }
    } else if (action == GLFW_PRESS && !res_.demos.empty()) {
      currentDemo_ = (currentDemo_ + 1) % res_.demos.size();
    }
  });
#elif LVK_WITH_SDL3
  app.addMouseButtonCallback([](auto* window, SDL_MouseButtonEvent* event) {
    if (event->down && !res_.demos.empty() && !ImGui::GetIO().WantCaptureMouse) {
      currentDemo_ = (currentDemo_ + 1) % res_.demos.size();
    }
  });
  app.addKeyCallback([](auto* window, SDL_KeyboardEvent* event) {
    if (event->key == SDLK_ESCAPE && event->down) {
      SDL_Event quitEvent = {.type = SDL_EVENT_QUIT};
      SDL_PushEvent(&quitEvent);
    } else if (event->key == SDLK_T && event->down) {
      currentDemo_ = 0;
      if (!res_.demos.empty())
        res_.demos.pop_back();
    } else if (event->down && !res_.demos.empty()) {
      currentDemo_ = (currentDemo_ + 1) % res_.demos.size();
    }
  });
#endif
#endif // !ANDROID

  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
#if defined(ANDROID)
    // cycle through demos on touch release
    if (app.touchReleased_ && !res_.demos.empty()) {
      currentDemo_ = (currentDemo_ + 1) % res_.demos.size();
    }
#endif // ANDROID

    const lvk::Framebuffer framebuffer = {
        .color = {{.texture = ctx->getCurrentSwapchainTexture()}},
    };

    lvk::ICommandBuffer& buffer = ctx->acquireCommandBuffer();

    buffer.cmdBeginRendering({.color = {{.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE}}}, framebuffer);

    if (!res_.demos.empty()) {
      const YUVFormatDemo& demo = res_.demos[currentDemo_];
      buffer.cmdBindRenderPipeline(demo.renderPipelineState);
      buffer.cmdDraw(4);
      {
        app.imgui_->beginFrame(framebuffer);
        const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                       ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav |
                                       ImGuiWindowFlags_NoMove;
        ImGui::SetNextWindowPos({15.0f, 15.0f});
        ImGui::SetNextWindowBgAlpha(0.30f);
        ImGui::Begin("##FormatYUV", nullptr, flags);
        ImGui::Text("%s", demo.name);
        ImGui::Text("Press any key to change");
        ImGui::End();
        ImGui::SetNextWindowPos({15.0f, 90.0f}, ImGuiCond_FirstUseEver);
        if (ImGui::Begin("Planes", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
          const uint32_t numPlanes = lvk::getNumImagePlanes(demo.format);
          uint32_t heightPlanes = 0;
          for (uint32_t p = 0; p != numPlanes; p++) {
            heightPlanes += ctx->getDimensions(demo.planes[p]).height;
          }
          // the Y plane takes at most 1/4 of the screen width and all planes together at most 1/2 of its height
          const ImVec2 displaySize = ImGui::GetIO().DisplaySize;
          const float scaleX = 0.25f * displaySize.x / ctx->getDimensions(demo.planes[0]).width;
          const float scaleY = 0.5f * displaySize.y / heightPlanes;
          const float scale = glm::min(glm::min(scaleX, scaleY), 0.5f);
          for (uint32_t p = 0; p != numPlanes; p++) {
            const char* planeName = p == 0 ? "Y" : numPlanes == 2 ? "UV" : p == 1 ? "U" : "V";
            const lvk::Dimensions dim = ctx->getDimensions(demo.planes[p]);
            if (p) {
              ImGui::Separator();
            }
            ImGui::Text("Plane %u: %s (%ux%u)", p, planeName, dim.width, dim.height);
            ImGui::Image(demo.planes[p].index(), ImVec2(scale * dim.width, scale * dim.height));
          }
        }
        ImGui::End();
        app.drawFPS();
        app.imgui_->endFrame(buffer);
      }
    }

    buffer.cmdEndRendering();

    ctx->submit(buffer, ctx->getCurrentSwapchainTexture());
  });

  // destroy all the Vulkan stuff before closing the window
  res_ = {};

  VULKAN_APP_EXIT();
}
