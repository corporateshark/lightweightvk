/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "LVK.h"

#include <assert.h>

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#if LVK_WITH_GLFW
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

// clang-format off
#ifdef _WIN32
#  define GLFW_EXPOSE_NATIVE_WIN32
#elif defined(__linux__)
#  if defined(LVK_WITH_WAYLAND)
#    define GLFW_EXPOSE_NATIVE_WAYLAND
#  else
#    define GLFW_EXPOSE_NATIVE_X11
#  endif
#elif __APPLE__
#  define GLFW_EXPOSE_NATIVE_COCOA
#else
#  error Unsupported OS
#endif
// clang-format on

#include <GLFW/glfw3native.h>
#endif // LVK_WITH_GLFW

#if LVK_WITH_SDL3
#include <SDL3/SDL.h>
#endif // LVK_WITH_SDL3

#if defined(__APPLE__) && (LVK_WITH_GLFW || LVK_WITH_SDL3)
void* createCocoaWindowView(void* window, void** outLayer);
#endif

#include <lvk/vulkan/VulkanClasses.h>

namespace {

struct TextureFormatProperties {
  const lvk::Format format = lvk::Format_Invalid;
  const uint8_t bytesPerBlock : 5 = 1;
  const uint8_t blockWidth : 3 = 1;
  const uint8_t blockHeight : 3 = 1;
  const uint8_t minBlocksX : 2 = 1;
  const uint8_t minBlocksY : 2 = 1;
  const bool depth : 1 = false;
  const bool stencil : 1 = false;
  const bool compressed : 1 = false;
  const uint8_t numPlanes : 2 = 1;
};

// clang-format off
#define PROPS(fmt, bpb, ...) \
  TextureFormatProperties { .format = lvk::Format_##fmt, .bytesPerBlock = bpb, ##__VA_ARGS__ }
// clang-format on

static constexpr TextureFormatProperties properties[] = {
    PROPS(Invalid, 1),
    PROPS(R_UN8, 1),
    PROPS(R_UI8, 1),
    PROPS(R_I8, 1),
    PROPS(R_UI16, 2),
    PROPS(R_I16, 2),
    PROPS(R_UI32, 4),
    PROPS(R_I32, 4),
    PROPS(R_UN16, 2),
    PROPS(R_F16, 2),
    PROPS(R_F32, 4),
    PROPS(A_UN8, 1),
    PROPS(RG_UN8, 2),
    PROPS(RG_UI8, 2),
    PROPS(RG_I8, 2),
    PROPS(RG_UI16, 4),
    PROPS(RG_I16, 4),
    PROPS(RG_UI32, 8),
    PROPS(RG_I32, 8),
    PROPS(RG_UN16, 4),
    PROPS(RG_F16, 4),
    PROPS(RG_F32, 8),
    PROPS(RGBA_UN8, 4),
    PROPS(RGBA_SN8, 4),
    PROPS(RGBA_UI8, 4),
    PROPS(RGBA_I8, 4),
    PROPS(RGBA_UI16, 8),
    PROPS(RGBA_I16, 8),
    PROPS(RGBA_UI32, 16),
    PROPS(RGBA_I32, 16),
    PROPS(RGBA_UN16, 8),
    PROPS(RGBA_F16, 8),
    PROPS(RGBA_F32, 16),
    PROPS(RGBA_SRGB8, 4),
    PROPS(BGRA_UN8, 4),
    PROPS(BGRA_UI8, 4),
    PROPS(BGRA_SRGB8, 4),
    PROPS(A2B10G10R10_UN, 4),
    PROPS(A2R10G10B10_UN, 4),
    PROPS(A1B5G5R5_UN, 2),
    PROPS(R4G4B4A4_UN, 2),
    PROPS(R5G5B5A1_UN, 2),
    PROPS(R5G6B5_UN, 2),
    PROPS(B10G11R11_UF, 4),
    PROPS(E5B9G9R9_UF, 4),
    PROPS(ETC2_RGB8, 8, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(ETC2_SRGB8, 8, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(EAC_RG11, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC1_RGB, 8, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC1_SRGB, 8, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC1_RGBA, 8, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC1_SRGBA, 8, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC2_RGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC2_SRGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC3_RGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC3_SRGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC4_R, 8, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC5_RG, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC5_RG_SN, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC7_RGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(BC7_SRGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(ASTC_4x4_RGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(ASTC_4x4_SRGBA, 16, .blockWidth = 4, .blockHeight = 4, .compressed = true),
    PROPS(ASTC_5x5_RGBA, 16, .blockWidth = 5, .blockHeight = 5, .compressed = true),
    PROPS(ASTC_5x5_SRGBA, 16, .blockWidth = 5, .blockHeight = 5, .compressed = true),
    PROPS(ASTC_6x6_RGBA, 16, .blockWidth = 6, .blockHeight = 6, .compressed = true),
    PROPS(ASTC_6x6_SRGBA, 16, .blockWidth = 6, .blockHeight = 6, .compressed = true),
    PROPS(Z_UN16, 2, .depth = true),
    PROPS(Z_UN24, 4, .depth = true), // implemented as `VK_FORMAT_D24_UNORM_S8_UINT`
    PROPS(Z_F32, 4, .depth = true),
    PROPS(Z_UN24_S_UI8, 4, .depth = true, .stencil = true),
    PROPS(Z_F32_S_UI8, 5, .depth = true, .stencil = true),
    PROPS(S_UI8, 1, .stencil = true),
    PROPS(YUV_NV12, 24, .blockWidth = 4, .blockHeight = 4, .compressed = true, .numPlanes = 2), // Subsampled 420
    PROPS(YUV_420p, 24, .blockWidth = 4, .blockHeight = 4, .compressed = true, .numPlanes = 3), // Subsampled 420
};

} // namespace

static_assert(sizeof(TextureFormatProperties) <= sizeof(uint32_t));
static_assert(LVK_ARRAY_NUM_ELEMENTS(properties) == lvk::Format_YUV_420p + 1);

bool lvk::isDepthOrStencilFormat(lvk::Format format) {
  return properties[format].depth || properties[format].stencil;
}

uint32_t lvk::getNumImagePlanes(lvk::Format format) {
  return properties[format].numPlanes;
}

uint32_t lvk::getVertexFormatSize(VkFormat format) {
#define SIZE(Size, Type) \
  case Type:             \
    return Size;
  switch (format) {
    SIZE(1 * sizeof(float), VK_FORMAT_R32_SFLOAT);
    SIZE(2 * sizeof(float), VK_FORMAT_R32G32_SFLOAT);
    SIZE(3 * sizeof(float), VK_FORMAT_R32G32B32_SFLOAT);
    SIZE(4 * sizeof(float), VK_FORMAT_R32G32B32A32_SFLOAT);
    SIZE(1 * sizeof(uint8_t), VK_FORMAT_R8_SINT);
    SIZE(2 * sizeof(uint8_t), VK_FORMAT_R8G8_SINT);
    SIZE(3 * sizeof(uint8_t), VK_FORMAT_R8G8B8_SINT);
    SIZE(4 * sizeof(uint8_t), VK_FORMAT_R8G8B8A8_SINT);
    SIZE(1 * sizeof(uint8_t), VK_FORMAT_R8_UINT);
    SIZE(2 * sizeof(uint8_t), VK_FORMAT_R8G8_UINT);
    SIZE(3 * sizeof(uint8_t), VK_FORMAT_R8G8B8_UINT);
    SIZE(4 * sizeof(uint8_t), VK_FORMAT_R8G8B8A8_UINT);
    SIZE(1 * sizeof(uint16_t), VK_FORMAT_R16_SINT);
    SIZE(2 * sizeof(uint16_t), VK_FORMAT_R16G16_SINT);
    SIZE(3 * sizeof(uint16_t), VK_FORMAT_R16G16B16_SINT);
    SIZE(4 * sizeof(uint16_t), VK_FORMAT_R16G16B16A16_SINT);
    SIZE(1 * sizeof(uint16_t), VK_FORMAT_R16_UINT);
    SIZE(2 * sizeof(uint16_t), VK_FORMAT_R16G16_UINT);
    SIZE(3 * sizeof(uint16_t), VK_FORMAT_R16G16B16_UINT);
    SIZE(4 * sizeof(uint16_t), VK_FORMAT_R16G16B16A16_UINT);
    // Normalized variants
    SIZE(2 * sizeof(uint8_t), VK_FORMAT_R8G8_SNORM);
    SIZE(4 * sizeof(uint8_t), VK_FORMAT_R8G8B8A8_SNORM);
    SIZE(2 * sizeof(uint8_t), VK_FORMAT_R8G8_UNORM);
    SIZE(4 * sizeof(uint8_t), VK_FORMAT_R8G8B8A8_UNORM);
    SIZE(2 * sizeof(uint16_t), VK_FORMAT_R16G16_SNORM);
    SIZE(4 * sizeof(uint16_t), VK_FORMAT_R16G16B16A16_SNORM);
    SIZE(2 * sizeof(uint16_t), VK_FORMAT_R16G16_UNORM);
    SIZE(4 * sizeof(uint16_t), VK_FORMAT_R16G16B16A16_UNORM);
    SIZE(1 * sizeof(uint32_t), VK_FORMAT_R32_SINT);
    SIZE(2 * sizeof(uint32_t), VK_FORMAT_R32G32_SINT);
    SIZE(3 * sizeof(uint32_t), VK_FORMAT_R32G32B32_SINT);
    SIZE(4 * sizeof(uint32_t), VK_FORMAT_R32G32B32A32_SINT);
    SIZE(1 * sizeof(uint32_t), VK_FORMAT_R32_UINT);
    SIZE(2 * sizeof(uint32_t), VK_FORMAT_R32G32_UINT);
    SIZE(3 * sizeof(uint32_t), VK_FORMAT_R32G32B32_UINT);
    SIZE(4 * sizeof(uint32_t), VK_FORMAT_R32G32B32A32_UINT);
    SIZE(1 * sizeof(uint16_t), VK_FORMAT_R16_SFLOAT);
    SIZE(2 * sizeof(uint16_t), VK_FORMAT_R16G16_SFLOAT);
    SIZE(3 * sizeof(uint16_t), VK_FORMAT_R16G16B16_SFLOAT);
    SIZE(4 * sizeof(uint16_t), VK_FORMAT_R16G16B16A16_SFLOAT);
    SIZE(sizeof(uint32_t), VK_FORMAT_A2B10G10R10_SNORM_PACK32);
  default:
    assert(false);
    return 0;
  }
#undef SIZE
}

uint32_t lvk::getTextureBytesPerLayer(uint32_t width, uint32_t height, lvk::Format format, uint32_t level) {
  const uint32_t levelWidth = std::max(width >> level, 1u);
  const uint32_t levelHeight = std::max(height >> level, 1u);

  const TextureFormatProperties props = properties[format];

  if (!props.compressed) {
    return props.bytesPerBlock * levelWidth * levelHeight;
  }

  const uint32_t blockWidth = std::max((uint32_t)props.blockWidth, 1u);
  const uint32_t blockHeight = std::max((uint32_t)props.blockHeight, 1u);
  const uint32_t widthInBlocks = (levelWidth + blockWidth - 1) / blockWidth;
  const uint32_t heightInBlocks = (levelHeight + blockHeight - 1) / blockHeight;
  return widthInBlocks * heightInBlocks * props.bytesPerBlock;
}

uint32_t lvk::getTextureBytesPerPlane(uint32_t width, uint32_t height, lvk::Format format, uint32_t plane) {
  (void)LVK_VERIFY(plane < properties[format].numPlanes);

  switch (format) {
  case Format_YUV_NV12:
    return width * height / (plane + 1);
  case Format_YUV_420p:
    return width * height / (plane ? 4 : 1);
  default:;
  }

  return getTextureBytesPerLayer(width, height, format, 0);
}

bool lvk::Assert(bool cond, const char* file, int line, const char* format, ...) {
  if (!cond) {
    va_list ap;
    va_start(ap, format);
    LLOGW("[LVK] Assertion failed in %s:%d: ", file, line);
    MINILOG_LOG_PROC(minilog::Warning, format, ap);
    LLOGW("\n");
    va_end(ap);
    assert(false);
  }
  return cond;
}

void lvk::destroy(lvk::IContext* ctx, lvk::ComputePipelineHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::RenderPipelineHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::RayTracingPipelineHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::ShaderModuleHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::SamplerHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::BufferHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::TextureHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::QueryPoolHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::AccelStructHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::TensorHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

void lvk::destroy(lvk::IContext* ctx, lvk::DataGraphPipelineHandle handle) {
  if (ctx) {
    ctx->destroy(handle);
  }
}

uint64_t lvk::getTensorNumElements(const TensorDesc& desc) {
  LVK_ASSERT(desc.rank > 0 && desc.rank <= LVK_MAX_TENSOR_RANK);

  uint64_t numElements = 1;
  for (uint32_t i = 0; i != desc.rank; i++) {
    numElements *= (uint64_t)desc.dimensions[i];
  }
  return numElements;
}

uint64_t lvk::getTensorDataSize(const TensorDesc& desc) {
  return getTensorNumElements(desc) * properties[desc.format].bytesPerBlock;
}

// Logs GLSL shaders with line numbers annotation
void lvk::logShaderSource(const char* text) {
  uint32_t line = 0;
  uint32_t numChars = 0;
  const char* lineStart = text;

  while (text && *text) {
    if (*text == '\n') {
      if (numChars) {
#if defined(MINILOG_RAW_OUTPUT)
        LLOGL("(%3u) %.*s\n", ++line, numChars, lineStart);
#else
        LLOGL("(%3u) %.*s", ++line, numChars, lineStart);
#endif // MINILOG_RAW_OUTPUT
      } else {
#if defined(MINILOG_RAW_OUTPUT)
        LLOGL("(%3u)\n", ++line);
#else
        LLOGL("(%3u)", ++line);
#endif // MINILOG_RAW_OUTPUT
      }
      numChars = 0;
      lineStart = text + 1;
    } else if (*text == '\r') {
      // skip it to support Windows/UNIX EOLs
      numChars = 0;
      lineStart = text + 1;
    } else {
      numChars++;
    }
    text++;
  }
  if (numChars) {
#if defined(MINILOG_RAW_OUTPUT)
    LLOGL("(%3u) %.*s\n", ++line, numChars, lineStart);
#else
    LLOGL("(%3u) %.*s", ++line, numChars, lineStart);
#endif // MINILOG_RAW_OUTPUT
  }
  LLOGL("\n");
}

uint32_t lvk::VertexInput::getVertexSize() const {
  uint32_t vertexSize = 0;
  for (uint32_t i = 0; i < LVK_VERTEX_ATTRIBUTES_MAX && attributes[i].format != VK_FORMAT_UNDEFINED; i++) {
    LVK_ASSERT_MSG(attributes[i].offset == vertexSize, "Unsupported vertex attributes format");
    vertexSize += lvk::getVertexFormatSize(attributes[i].format);
  }
  return vertexSize;
}

#if LVK_WITH_GLFW
lvk::LVKwindow* lvk::initWindow(const char* windowTitle, int& outWidth, int& outHeight, bool resizable, bool headless) {
  if (headless || !glfwInit()) {
    LVK_ASSERT_MSG(headless, "glfwInit() failed. Make sure the headless mode is enabled");
    return nullptr;
  }

  const bool wantsWholeArea = outWidth <= 0 || outHeight <= 0;

  glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
  glfwWindowHint(GLFW_RESIZABLE, wantsWholeArea || !resizable ? GLFW_FALSE : GLFW_TRUE);

  // render full screen without overlapping taskbar
  GLFWmonitor* monitor = glfwGetPrimaryMonitor();

  int x = 0;
  int y = 0;
  int w = outWidth;
  int h = outHeight;

  if (wantsWholeArea) {
    int areaW = 0;
    int areaH = 0;
    glfwGetMonitorWorkarea(monitor, &x, &y, &areaW, &areaH);
    auto getPercent = [](int value, int percent) {
      assert(percent > 0 && percent <= 100);
      return static_cast<int>(static_cast<float>(value) * static_cast<float>(percent) / 100.0f);
    };
    if (outWidth < 0) {
      w = getPercent(areaW, -outWidth);
      x = (areaW - w) / 2;
    } else {
      w = areaW;
    }
    if (outHeight < 0) {
      h = getPercent(areaH, -outHeight);
      y = (areaH - h) / 2;
    } else {
      h = areaH;
    }
  }

  GLFWwindow* window = glfwCreateWindow(w, h, windowTitle, nullptr, nullptr);

  if (!window) {
    glfwTerminate();
    return nullptr;
  }

  if (wantsWholeArea) {
    glfwSetWindowPos(window, x, y);
  }

  glfwGetFramebufferSize(window, &outWidth, &outHeight);

  glfwSetKeyCallback(window, [](GLFWwindow* window, int key, int, int action, int) {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
      glfwSetWindowShouldClose(window, GLFW_TRUE);
    }
  });

  glfwSetErrorCallback([](int error, const char* description) { LLOGE("GLFW Error (%i): %s\n", error, description); });

  return window;
}
#endif // LVK_WITH_GLFW

#if LVK_WITH_SDL3
lvk::LVKwindow* lvk::initWindow(const char* windowTitle, int& outWidth, int& outHeight, bool resizable, bool headless) {
  if (headless) {
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
  }

  if (!SDL_Init(SDL_INIT_VIDEO)) {
    LLOGW("Failed to initialize SDL: %s", SDL_GetError());
    return nullptr;
  }

  const bool wantsWholeArea = outWidth <= 0 || outHeight <= 0;

  int x = SDL_WINDOWPOS_CENTERED;
  int y = SDL_WINDOWPOS_CENTERED;
  int w = outWidth;
  int h = outHeight;

  if (wantsWholeArea) {
    SDL_DisplayID displayID = SDL_GetPrimaryDisplay();
    SDL_Rect workArea;

    if (SDL_GetDisplayUsableBounds(displayID, &workArea)) {
      auto getPercent = [](int value, int percent) {
        assert(percent > 0 && percent <= 100);
        return static_cast<int>(static_cast<float>(value) * static_cast<float>(percent) / 100.0f);
      };

      if (outWidth < 0) {
        w = getPercent(workArea.w, -outWidth);
        x = workArea.x + (workArea.w - w) / 2;
      } else {
        w = workArea.w;
        x = workArea.x;
      }

      if (outHeight < 0) {
        h = getPercent(workArea.h, -outHeight);
        y = workArea.y + (workArea.h - h) / 2;
      } else {
        h = workArea.h;
        y = workArea.y;
      }
    } else {
      LLOGW("Failed to get display bounds: %s", SDL_GetError());
      // Fall back to reasonable defaults
      w = (outWidth < 0) ? 1280 : outWidth;
      h = (outHeight < 0) ? 720 : outHeight;
    }
  }

  Uint32 windowFlags = SDL_WINDOW_VULKAN;
  if (wantsWholeArea || resizable) {
    windowFlags |= SDL_WINDOW_RESIZABLE;
  }

  SDL_Window* window = SDL_CreateWindow(windowTitle, w, h, windowFlags);

  if (!window) {
    LLOGW("Failed to create window: %s", SDL_GetError());
    SDL_Quit();
    return nullptr;
  }

  if (wantsWholeArea && x != SDL_WINDOWPOS_CENTERED) {
    SDL_SetWindowPosition(window, x, y);
  }

  SDL_GetWindowSize(window, &outWidth, &outHeight);

  return window;
}
#endif // LVK_WITH_SDL3

#if LVK_WITH_GLFW || LVK_WITH_SDL3 || defined(ANDROID)
std::unique_ptr<lvk::IContext> lvk::createVulkanContextWithSwapchain(LVKwindow* window,
                                                                     uint32_t width,
                                                                     uint32_t height,
                                                                     const lvk::ContextConfig& cfg,
                                                                     VkPhysicalDeviceType preferredDeviceType,
                                                                     int selectedDevice) {
  using namespace lvk;

  std::unique_ptr<VulkanContext> ctx;

#if defined(ANDROID)
  ctx = std::make_unique<VulkanContext>(cfg, (void*)window);
#elif defined(_WIN32)
#if defined(LVK_WITH_GLFW)
  ctx = std::make_unique<VulkanContext>(cfg, window ? (void*)glfwGetWin32Window(window) : nullptr);
#elif defined(LVK_WITH_SDL3)
  SDL_PropertiesID props = SDL_GetWindowProperties(window);
  void* hwnd = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
  if (!hwnd) {
    LVK_ASSERT_MSG(false, "Failed to get Win32 window handle");
    return nullptr;
  }
  ctx = std::make_unique<VulkanContext>(cfg, (void*)hwnd);
#else
  // assume `window` is HWND
  ctx = std::make_unique<VulkanContext>(cfg, (void*)window);
#endif // LVK_WITH_GLFW/LVK_WITH_SDL3
#elif defined(__linux__)
#if defined(LVK_WITH_WAYLAND)
#if defined(LVK_WITH_GLFW)
  wl_surface* waylandWindow = glfwGetWaylandWindow(window);
  if (!cfg.enableHeadlessSurface && !waylandWindow) {
    LVK_ASSERT_MSG(false, "Wayland window not found");
    return nullptr;
  }
  ctx = std::make_unique<VulkanContext>(cfg, (void*)waylandWindow, (void*)glfwGetWaylandDisplay());
#elif defined(LVK_WITH_SDL3)
  SDL_PropertiesID props = SDL_GetWindowProperties(window);
  void* waylandSurface = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, nullptr);
  void* waylandDisplay = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER, nullptr);
  if (!cfg.enableHeadlessSurface && (!waylandSurface || !waylandDisplay)) {
    LVK_ASSERT_MSG(false, "Failed to get Wayland window/display");
    return nullptr;
  }
  ctx = std::make_unique<VulkanContext>(cfg, (void*)waylandSurface, (void*)waylandDisplay);
#endif
#else
#if defined(LVK_WITH_GLFW)
  ctx = std::make_unique<VulkanContext>(cfg, (void*)glfwGetX11Window(window), (void*)glfwGetX11Display());
#elif defined(LVK_WITH_SDL3)
  SDL_PropertiesID props = SDL_GetWindowProperties(window);
  Sint64 x11Window = SDL_GetNumberProperty(props, SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0);
  void* x11Display = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_X11_DISPLAY_POINTER, nullptr);
  if (!cfg.enableHeadlessSurface && (!x11Window || !x11Display)) {
    LVK_ASSERT_MSG(false, "Failed to get X11 window/display");
    return nullptr;
  }
  ctx = std::make_unique<VulkanContext>(cfg, (void*)x11Window, (void*)x11Display);
#endif
#endif
#elif defined(__APPLE__)
#if defined(LVK_WITH_GLFW)
  void* nativeWindow = (void*)glfwGetCocoaWindow(window);
#elif defined(LVK_WITH_SDL3)
  SDL_PropertiesID props = SDL_GetWindowProperties(window);
  void* nativeWindow = SDL_GetPointerProperty(props, SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr);
  if (!nativeWindow) {
    LVK_ASSERT_MSG(false, "Failed to get Cocoa window");
    return nullptr;
  }
#endif
  void* layer = nullptr;
  void* contentView = createCocoaWindowView(nativeWindow, &layer);
  ctx = std::make_unique<VulkanContext>(cfg, contentView, layer);
#else
#error Unsupported OS
#endif

  VkPhysicalDevice devices[16];
  VkPhysicalDeviceProperties devicePeroperties[16];
  const uint32_t numDevices = ctx->queryDevices(devices, devicePeroperties, LVK_ARRAY_NUM_ELEMENTS(devices));

  if (!numDevices) {
    LVK_ASSERT_MSG(false, "GPU is not found");
    return nullptr;
  }

  LVK_ASSERT_MSG(selectedDevice < 0 || !cfg.deviceName, "Specify either `selectedDevice` or `ContextConfig::deviceName`, not both");

  if (selectedDevice < 0 && cfg.deviceName) {
    for (uint32_t i = 0; i != numDevices && selectedDevice < 0; i++) {
      if (strstr(devicePeroperties[i].deviceName, cfg.deviceName)) {
        selectedDevice = (int)i;
      }
    }
    if (selectedDevice < 0) {
      LLOGW("No physical device name contains `%s`\n", cfg.deviceName);
    }
  }

  if (selectedDevice < 0) {
    selectedDevice = [preferredDeviceType, &devices, &devicePeroperties, numDevices]() -> int {
      // define device type priority order
      VkPhysicalDeviceType priority[4] = {preferredDeviceType};
      {
        int index = 1;
        for (int type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU; type <= VK_PHYSICAL_DEVICE_TYPE_CPU; type++) {
          if (type != preferredDeviceType)
            priority[index++] = (VkPhysicalDeviceType)type;
        }
      }
      // search devices in priority order
      for (VkPhysicalDeviceType type : priority) {
        for (uint32_t i = 0; i < numDevices; i++) {
          if (devicePeroperties[i].deviceType == type)
            return (int)i;
        }
      }
      return 0;
    }();
  }

  if (selectedDevice >= numDevices) {
    LVK_ASSERT_MSG(false, "Invalid device index");
    return nullptr;
  }

  Result res = ctx->initContext(devices[selectedDevice]);

  if (!res.isOk()) {
    LVK_ASSERT_MSG(false, "createVulkanContextWithSwapchain() failed");
    return nullptr;
  }

  if (width > 0 && height > 0) {
    res = ctx->initSwapchain(width, height);
    if (!res.isOk()) {
      LVK_ASSERT_MSG(false, "initSwapchain() failed");
      return nullptr;
    }
  }

  return std::move(ctx);
}
#endif // LVK_WITH_GLFW || LVK_WITH_SDL3 || defined(ANDROID)
