/*
 * LightweightVK
 *
 * Copyright (c) 2023-2026 Sergey Kosarevsky and contributors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 Volumetric clouds (JangaFX CloudPack, CC0) from a neural representation 162x smaller than their float16 leaves: per cloud a bit
 per 8x8x8 leaf and 4 latent bytes per leaf corner, shared by all a tiling 32^3 detail texture and a 16-32-32-1 MLP. Levels of
 detail come from coarser detail mips. Data: `deploy_content.py`, or `make_nvdb.py` in third-party/content/src/neural/nvdb.

 Inference (`--inference`): `cm` int8 cooperative matrices and `graph` int8 VK_ARM_data_graph (identical) decode visible leaves
 into a brick cache at levels 0-1 over all clouds at level 2; `glsl` evaluates the float MLP per sample. The int8 network is made
 out of the float one at start-up (calibration and quantization-aware fine-tuning on the CPU) and cached as `nvdb_int8.bin` in the
 content folder; `--requantize` makes it again.

 Renderers (`--mode`): `realtime` marches one ray per pixel with a sun shadow volume and a multiple scattering volume the path
 tracer bakes after sun changes; `reference` path traces (delta tracking, Jendersie-d'Eon Mie phase, forward peak as a delta
 in the sun beam).

 Options: --neural, --requantize, --model FILE, --data DIR, --inference cm|graph|glsl, --mode realtime|reference, --spp N,
 --reference-lod N, --lod-bias P, --clouds N, --sun-elevation E, --sun-azimuth A, --exposure E, --camera X Y Z, --target X Y Z,
 --timings, --no-ui.
*/

#include <algorithm>
#include <cstring>
#include <string>

#include "Bistro.h"

enum {
  kMaxClouds = 10,
  kLeafSize = 8,
  kLeafVoxels = kLeafSize * kLeafSize * kLeafSize,
  kScatterScale = 4,
  kScatterPasses = 96,
  kCoarseScale = 4,
  kScatterSettling = 8,
  kScatterCloudsSettling = 3,
  kScatterPaths = 2,
  kGraphLeavesPerFrame = 2048,
  kCooperativeRows = 256,
  kMaxLod = 3,
  kBaseLod = 2,
  kBrickLods = 2,
  kBrickKeepFrames = 16,
  kCacheCandidates = 4096,
  kCacheQueue = 8192,
  kNeuralCloudsMagic = 0x4E4B564C, // 'LVKN'
  kNeuralCloudsVersion = 3, // version 2 also has the int8 network, which the sample now quantizes itself
  kLeavesMagic = 0x4C4B564C, // 'LVKL'
  kLeavesVersion = 1,
};

#define CLOUD_TYPES_GLSL \
  R"(
const float kPi = 3.14159265358979;
const float kLeaf = 8.0;
const float kInfinity = 1e30;

struct Instance {
  vec4 originScale;
  vec4 rotation;
  vec4 dims;
  uint texDensity;
  uint texMajorant;
  uint texLight;
  uint texScatter;
  vec4 latentLo;
  vec4 latentRange;
  vec4 latentSize;
  uint texLatent;
  uint texLeaves;
  uint cellBase;
  uint padding2;
};

layout(std430, buffer_reference) readonly buffer Instances {
  Instance instance[];
};

layout(std430, buffer_reference) buffer Cells {
  uint v[];
};

)"

#define CLOUD_FUNCTIONS_GLSL \
  R"(
//CLOUD_NEURAL_BLOCK
uint pcg(inout uint state) {
  state = state * 747796405u + 2891336453u;
  uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

float rand(inout uint state) {
  return float(pcg(state) >> 8u) * (1.0 / 16777216.0);
}

vec3 rotateToLocal(Instance c, vec3 v) {
  return vec3(c.rotation.x * v.x - c.rotation.y * v.z, c.rotation.y * v.x + c.rotation.x * v.z, v.y);
}

vec3 rotateToWorld(Instance c, vec3 l) {
  return vec3(c.rotation.x * l.x + c.rotation.y * l.y, l.z, c.rotation.x * l.y - c.rotation.y * l.x);
}

vec3 toLocal(Instance c, vec3 p) {
  return rotateToLocal(c, p - c.originScale.xyz) / c.originScale.w;
}

vec3 toWorld(Instance c, vec3 l) {
  return c.originScale.xyz + rotateToWorld(c, l) * c.originScale.w;
}

vec3 safeDirection(vec3 d) {
  vec3 s = vec3(d.x < 0.0 ? -1.0 : 1.0, d.y < 0.0 ? -1.0 : 1.0, d.z < 0.0 ? -1.0 : 1.0);
  return s * max(abs(d), vec3(1e-6));
}

float sampleDensity(Instance c, vec3 l) {
#ifdef CLOUD_NEURAL
  return decodeDensity(c, l);
#else
  return textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texDensity)], kSamplers[kSamplerLinear]), l / c.dims.xyz, 0.0).r * c.dims.w;
#endif
}

float fetchMajorant(Instance c, ivec3 cell) {
  return texelFetch(kTextures3D[nonuniformEXT(c.texMajorant)], cell, 0).r;
}

bool intersectBox(vec3 o, vec3 invD, vec3 size, out float t0, out float t1) {
  vec3 a = -o * invD;
  vec3 b = (size - o) * invD;
  vec3 lo = min(a, b);
  vec3 hi = max(a, b);
  t0 = max(max(lo.x, lo.y), max(lo.z, 0.0));
  t1 = min(min(hi.x, hi.y), hi.z);
  return t0 < t1;
}

struct Walk {
  ivec3 cell;
  ivec3 cells;
  ivec3 stride;
  vec3 next;
  vec3 delta;
};

Walk beginWalk(Instance c, vec3 o, vec3 d, vec3 invD, float t0) {
  Walk w;
  w.cells = ivec3(c.dims.xyz / kLeaf);
  w.cell = clamp(ivec3(floor((o + d * t0) / kLeaf)), ivec3(0), w.cells - 1);
  w.stride = ivec3(sign(d));
  w.next = (vec3(w.cell + max(w.stride, ivec3(0))) * kLeaf - o) * invD;
  w.delta = kLeaf * abs(invD);
  return w;
}

bool stepWalk(inout Walk w) {
  if (w.next.x <= w.next.y && w.next.x <= w.next.z) {
    w.cell.x += w.stride.x;
    w.next.x += w.delta.x;
  } else if (w.next.y <= w.next.z) {
    w.cell.y += w.stride.y;
    w.next.y += w.delta.y;
  } else {
    w.cell.z += w.stride.z;
    w.next.z += w.delta.z;
  }
  return all(greaterThanEqual(w.cell, ivec3(0))) && all(lessThan(w.cell, w.cells));
}

float trackCollision(Instance c, vec3 o, vec3 d, float t0, float t1, float sigmaScale, inout uint rng) {
  vec3 invD = 1.0 / d;
  Walk w = beginWalk(c, o, d, invD, t0);
  float t = t0;
  for (int i = 0; i != 512; i++) {
    float tExit = min(min(min(w.next.x, w.next.y), w.next.z), t1);
    float majorant = fetchMajorant(c, w.cell) * sigmaScale;
    if (majorant > 0.0) {
      float tc = t;
      for (int k = 0; k != 256; k++) {
        tc -= log(1.0 - rand(rng)) / majorant;
        if (tc >= tExit) {
          break;
        }
        if (rand(rng) * majorant < sampleDensity(c, o + d * tc) * sigmaScale) {
          return tc;
        }
      }
    }
    if (tExit >= t1) {
      break;
    }
    t = tExit;
    if (!stepWalk(w)) {
      break;
    }
  }
  return -1.0;
}

float opticalDepth(Instance c, vec3 o, vec3 d, float t0, float t1, float stepSize) {
  vec3 invD = 1.0 / d;
  Walk w = beginWalk(c, o, d, invD, t0);
  float t = t0;
  float sum = 0.0;
  for (int i = 0; i != 512; i++) {
    float tExit = min(min(min(w.next.x, w.next.y), w.next.z), t1);
    if (fetchMajorant(c, w.cell) > 0.0 && tExit > t) {
      float count = ceil((tExit - t) / stepSize);
      float ds = (tExit - t) / count;
      for (float k = 0.5; k < count; k += 1.0) {
        sum += sampleDensity(c, o + d * (t + k * ds)) * ds;
      }
    }
    if (tExit >= t1) {
      break;
    }
    t = tExit;
    if (!stepWalk(w)) {
      break;
    }
  }
  return sum;
}
)"

const char* kCodeLightCS = R"(
layout (local_size_x = 8, local_size_y = 8) in;

layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2, r16f) uniform writeonly image3D kImages3D[];

#define kSamplerLinear pc.samplerLinear
)" CLOUD_TYPES_GLSL R"(
layout(push_constant) uniform constants {
  vec4 sunDir;
  Instances instances;
  uint numInstances;
  uint instance;
  uint slice;
  uint lightScale;
  uint samplerLinear;
  uint imageLight;
} pc;
)" CLOUD_FUNCTIONS_GLSL R"(

void main() {
  Instance c = pc.instances.instance[pc.instance];
  ivec3 coord = ivec3(gl_GlobalInvocationID.xy, gl_GlobalInvocationID.z + pc.slice);
  ivec3 size = ivec3(c.dims.xyz) / int(pc.lightScale);
  if (any(greaterThanEqual(coord, size))) {
    return;
  }
  vec3 p = toWorld(c, (vec3(coord) + 0.5) * float(pc.lightScale));
  float tau = 0.0;
  for (uint i = 0u; i != pc.numInstances; i++) {
    Instance o = pc.instances.instance[i];
    vec3 lo = toLocal(o, p);
    vec3 ld = safeDirection(rotateToLocal(o, pc.sunDir.xyz));
    float t0;
    float t1;
    if (intersectBox(lo, 1.0 / ld, o.dims.xyz, t0, t1)) {
      tau += opticalDepth(o, lo, ld, t0, t1, pc.sunDir.w) * o.originScale.w;
    }
  }
  imageStore(kImages3D[pc.imageLight], coord, vec4(tau));
}
)";

const char* kCodeFullscreenVS = FULLSCREEN_TRIANGLE_GLSL R"(
layout(push_constant) uniform constants {
  vec2 clipRotation;
} pc;

layout (location=0) out vec2 uv;

void main() {
  gl_Position = fullscreenTriangle(pc.clipRotation, uv);
}
)";

#define CLOUD_FRAME_GLSL \
  R"(
#extension GL_EXT_buffer_reference : require

#define kSamplerLinear pc.frame.samplerLinear
)" CLOUD_TYPES_GLSL R"(
layout(std430, buffer_reference) readonly buffer Frame {
  vec4 cameraPos;
  vec4 cameraRight;
  vec4 cameraUp;
  vec4 cameraForward;
  vec4 sunDir;
  vec4 sunIrradiance;
  vec4 phase;
  Instances instances;
  uint numInstances;
  uint maxBounces;
  uint samplerLinear;
  uint texPrevious;
  uint sampleIndex;
  uint samplesPerFrame;
  uint frameSeed;
  float densityScale;
  vec2 resolution;
  uint padding0[4];
  vec4 march;
  Cells bricks;
  Cells feedback;
  uint texAtlas[2];
  uint atlasSlots[2];
  uint isLeafCache;
  uint stamp;
  float pixelsPerVoxel;
  uint padding;
};

layout(push_constant) uniform constants {
  vec2 clipRotation;
  Frame frame;
#ifdef CLOUD_COMPUTE
  uint instance;
  uint imageScatter;
  uint pass;
  uint numPaths;
  uint seed;
  uint padding;
  Instances traceInstances;
#endif
} pc;
)" CLOUD_FUNCTIONS_GLSL R"(

#ifndef CLOUD_COMPUTE
layout (location=0) in vec2 uv;

layout (location=0) out vec4 out_FragColor;
#endif

const vec3 kRayleighDepth = vec3(0.046, 0.108, 0.265);
const float kMieDepth = 0.04;
const float kSunCos = 0.99998892;
const float kSunSolidAngle = 6.96e-5;
const vec3 kGroundAlbedo = vec3(0.10, 0.12, 0.07);
const float kHazeDistance = 40000.0;

float phaseHG(float g, float mu) {
  float k = 1.0 + g * g - 2.0 * g * mu;
  return (1.0 - g * g) / (4.0 * kPi * k * sqrt(k));
}

float draineFactor(float g, float alpha, float mu) {
  return (1.0 + alpha * mu * mu) / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0);
}

float phaseSun(float mu, bool isForward) {
  vec4 ph = pc.frame.phase;
  float broad = ph.w * phaseHG(ph.y, mu) * draineFactor(ph.y, ph.z, mu);
  return isForward ? broad + (1.0 - ph.w) * phaseHG(ph.x, mu) : broad;
}

float sampleHG(float g, float xi) {
  float s = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi);
  return clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
}

vec3 deflect(vec3 d, float mu, float phi) {
  vec3 t = normalize(abs(d.y) < 0.99 ? cross(d, vec3(0.0, 1.0, 0.0)) : cross(d, vec3(1.0, 0.0, 0.0)));
  vec3 b = cross(d, t);
  return normalize(d * mu + (t * cos(phi) + b * sin(phi)) * sqrt(max(0.0, 1.0 - mu * mu)));
}

vec3 scatter(vec3 d, inout uint rng, out bool isPeak) {
  vec4 ph = pc.frame.phase;
  isPeak = rand(rng) >= ph.w;
  float mu = sampleHG(isPeak ? ph.x : ph.y, rand(rng));
  if (!isPeak) {
    for (int i = 0; i != 32 && rand(rng) * (1.0 + ph.z) >= 1.0 + ph.z * mu * mu; i++) {
      mu = sampleHG(ph.y, rand(rng));
    }
  }
  return deflect(d, mu, 2.0 * kPi * rand(rng));
}

float airMass(float mu) {
  float zenith = degrees(acos(clamp(mu, 0.0, 1.0)));
  return 1.0 / (mu + 0.15 * pow(93.885 - zenith, -1.253));
}

vec3 sunTransmittance() {
  return exp(-(kRayleighDepth + kMieDepth) * airMass(pc.frame.sunDir.y));
}

vec3 inscatter(vec3 depth, float massView, float massSun) {
  float difference = massView - massSun;
  if (abs(difference) < 1e-3) {
    return depth * massView * exp(-depth * massView);
  }
  return (exp(-depth * massSun) - exp(-depth * massView)) * (massView / difference);
}

vec3 skyRadiance(vec3 d, float sunWeight) {
  vec3 sun = pc.frame.sunDir.xyz;
  float massView = airMass(d.y);
  float massSun = airMass(sun.y);
  float mu = dot(d, sun);
  vec3 depth = kRayleighDepth + kMieDepth;
  vec3 scattered = kRayleighDepth * ((3.0 / (16.0 * kPi)) * (1.0 + mu * mu)) + kMieDepth * phaseHG(0.76, mu);
  vec3 single = inscatter(depth, massView, massSun) * scattered / depth;
  vec3 multiple = (1.0 - exp(-kRayleighDepth * massView)) * exp(-depth * massSun) * 0.08;
  vec3 radiance = pc.frame.sunIrradiance.rgb * (single + multiple);
  if (mu > kSunCos) {
    radiance += pc.frame.sunIrradiance.rgb * sunTransmittance() * (sunWeight / kSunSolidAngle);
  }
  return radiance;
}
)"

#define CLOUD_TRACE_GLSL \
  R"(
bool isSunVisible(vec3 p, inout uint rng) {
  for (uint i = 0u; i != pc.frame.numInstances; i++) {
    Instance c = kTraceInstances.instance[i];
    vec3 lo = toLocal(c, p);
    vec3 ld = safeDirection(rotateToLocal(c, pc.frame.sunDir.xyz));
    float t0;
    float t1;
    if (intersectBox(lo, 1.0 / ld, c.dims.xyz, t0, t1)) {
      if (trackCollision(c, lo, ld, t0, t1, pc.frame.densityScale * pc.frame.phase.w * c.originScale.w, rng) >= 0.0) {
        return false;
      }
    }
  }
  return true;
}

vec3 groundRadiance(vec3 p, vec3 d, float distance, inout uint rng) {
  vec3 sun = pc.frame.sunDir.xyz;
  vec3 irradiance = kPi * 1.5 * skyRadiance(vec3(0.0, 1.0, 0.0), 0.0);
  if (sun.y > 0.0 && isSunVisible(p, rng)) {
    irradiance += pc.frame.sunIrradiance.rgb * sunTransmittance() * sun.y;
  }
  vec3 horizon = skyRadiance(normalize(vec3(d.x, 0.0, d.z)), 0.0);
  return mix(horizon, kGroundAlbedo * irradiance / kPi, exp(-distance / kHazeDistance));
}

#ifdef CLOUD_COMPUTE
vec4 loadScatter(Instance c, vec3 l) {
  ivec3 size = imageSize(kImagesScatter[c.texScatter]);
  vec3 g = clamp(l / float(kScatterScale) - 0.5, vec3(0.0), vec3(size - 1));
  ivec3 i0 = ivec3(floor(g));
  ivec3 i1 = min(i0 + 1, size - 1);
  vec3 f = g - vec3(i0);
  vec4 x00 = mix(imageLoad(kImagesScatter[c.texScatter], i0), imageLoad(kImagesScatter[c.texScatter], ivec3(i1.x, i0.y, i0.z)), f.x);
  vec4 x10 = mix(imageLoad(kImagesScatter[c.texScatter], ivec3(i0.x, i1.y, i0.z)), imageLoad(kImagesScatter[c.texScatter], ivec3(i1.x, i1.y, i0.z)), f.x);
  vec4 x01 = mix(imageLoad(kImagesScatter[c.texScatter], ivec3(i0.x, i0.y, i1.z)), imageLoad(kImagesScatter[c.texScatter], ivec3(i1.x, i0.y, i1.z)), f.x);
  vec4 x11 = mix(imageLoad(kImagesScatter[c.texScatter], ivec3(i0.x, i1.y, i1.z)), imageLoad(kImagesScatter[c.texScatter], i1), f.x);
  return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

vec3 cachedScatter(Instance c, vec3 l, vec3 d) {
  vec4 scattered = loadScatter(c, l);
  float slope = clamp(3.0 * scattered.a / max(dot(scattered.rgb, vec3(1.0 / 3.0)), 1e-6), -1.0, 1.0);
  return scattered.rgb * (1.0 + slope * dot(d, pc.frame.sunDir.xyz));
}
#endif

vec3 tracePath(vec3 o, vec3 d, bool isForward, float sunWeight, uint maxBounces, inout uint rng) {
  vec3 radiance = vec3(0.0);
  vec3 sunLight = pc.frame.sunIrradiance.rgb * sunTransmittance();
  for (uint bounce = 0u; bounce <= maxBounces; bounce++) {
    float tGround = d.y < 0.0 ? -o.y / d.y : kInfinity;
    float tHit = tGround;
    int hit = -1;
    for (uint i = 0u; i != pc.frame.numInstances; i++) {
      Instance c = kTraceInstances.instance[i];
      vec3 lo = toLocal(c, o);
      vec3 ld = safeDirection(rotateToLocal(c, d));
      float t0;
      float t1;
      if (!intersectBox(lo, 1.0 / ld, c.dims.xyz, t0, t1)) {
        continue;
      }
      t1 = min(t1, tHit / c.originScale.w);
      if (t0 >= t1) {
        continue;
      }
      float tc = trackCollision(c, lo, ld, t0, t1, pc.frame.densityScale * c.originScale.w, rng);
      if (tc >= 0.0) {
        tHit = tc * c.originScale.w;
        hit = int(i);
      }
    }
    if (hit < 0) {
      if (tGround < kInfinity) {
        radiance += groundRadiance(o + d * tGround, d, tGround, rng);
      } else {
        radiance += skyRadiance(d, bounce == 0u ? sunWeight : 0.0);
      }
      break;
    }
    o += d * tHit;
    Instance c = kTraceInstances.instance[hit];
    float tau = textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texLight)], kSamplers[kSamplerLinear]), toLocal(c, o) / c.dims.xyz, 0.0).r;
    float transmittance = exp(-tau * pc.frame.densityScale * pc.frame.phase.w);
    radiance += sunLight * (phaseSun(dot(d, pc.frame.sunDir.xyz), isForward) * transmittance);
#ifdef CLOUD_COMPUTE
    if (bounce == maxBounces) {
      radiance += cachedScatter(c, toLocal(c, o), d);
      break;
    }
#endif
    bool isPeak;
    d = scatter(d, rng, isPeak);
    isForward = isForward && isPeak;
  }
  return radiance;
}
)"

const char* kCodeTraceFS = CLOUD_FRAME_GLSL "#define kTraceInstances pc.frame.instances\n" CLOUD_TRACE_GLSL R"(
void main() {
  ivec2 pixel = ivec2(gl_FragCoord.xy);
  uint rng = uint(pixel.x) * 1973u + uint(pixel.y) * 9277u + pc.frame.frameSeed * 26699u;
  pcg(rng);
  vec3 sum = vec3(0.0);
  for (uint i = 0u; i != pc.frame.samplesPerFrame; i++) {
    vec2 ndc = (vec2(pixel) + vec2(rand(rng), rand(rng))) / pc.frame.resolution * 2.0 - 1.0;
    vec3 d = normalize(pc.frame.cameraForward.xyz + ndc.x * pc.frame.cameraRight.xyz - ndc.y * pc.frame.cameraUp.xyz);
    sum += tracePath(pc.frame.cameraPos.xyz, d, true, 1.0, pc.frame.maxBounces, rng);
  }
  vec3 color = sum / float(pc.frame.samplesPerFrame);
  if (any(isnan(color)) || any(isinf(color))) {
    color = vec3(0.0);
  }
  vec3 previous = texelFetch(kTextures2D[pc.frame.texPrevious], pixel, 0).rgb;
  out_FragColor = vec4(mix(previous, color, 1.0 / float(pc.frame.sampleIndex + 1u)), 1.0);
}
)";

const char* kCodeMajorantCS = R"(
layout (local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2, r32f) uniform image3D kImages3D[];

#define kSamplerLinear pc.samplerLinear
)" CLOUD_TYPES_GLSL R"(
layout(push_constant) uniform constants {
  Instances instances;
  uint instance;
  uint samplerLinear;
  uint imageMajorant;
} pc;
)" CLOUD_FUNCTIONS_GLSL R"(
void main() {
  Instance c = pc.instances.instance[pc.instance];
  ivec3 cell = ivec3(gl_GlobalInvocationID);
  if (any(greaterThanEqual(cell, ivec3(c.dims.xyz / kLeaf))) || imageLoad(kImages3D[pc.imageMajorant], cell).r <= 0.0) {
    return;
  }
  float majorant = 0.0;
  for (int z = 0; z != 8; z++) {
    for (int y = 0; y != 8; y++) {
      for (int x = 0; x != 8; x++) {
        majorant = max(majorant, sampleDensity(c, vec3(cell * 8 + ivec3(x, y, z)) + 0.5));
      }
    }
  }
  imageStore(kImages3D[pc.imageMajorant], cell, vec4(max(majorant * 1.3, 1e-4)));
}
)";

const char* kCodeMajorantDenseCS = R"(
layout (local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2, r32f) uniform writeonly image3D kImages3D[];

#define kSamplerLinear pc.samplerLinear
)" CLOUD_TYPES_GLSL R"(
layout(push_constant) uniform constants {
  Instances instances;
  uint instance;
  uint samplerLinear;
  uint imageMajorant;
} pc;

void main() {
  Instance c = pc.instances.instance[pc.instance];
  ivec3 cell = ivec3(gl_GlobalInvocationID);
  if (any(greaterThanEqual(cell, ivec3(c.dims.xyz / kLeaf)))) {
    return;
  }
  ivec3 size = textureSize(kTextures3D[nonuniformEXT(c.texDensity)], 0);
  int n = size.x / int(c.dims.x / kLeaf);
  ivec3 lo = max(cell * n - 1, ivec3(0));
  ivec3 hi = min(cell * n + n, size - 1);
  float majorant = 0.0;
  for (int z = lo.z; z <= hi.z; z++) {
    for (int y = lo.y; y <= hi.y; y++) {
      for (int x = lo.x; x <= hi.x; x++) {
        majorant = max(majorant, texelFetch(kTextures3D[nonuniformEXT(c.texDensity)], ivec3(x, y, z), 0).r);
      }
    }
  }
  imageStore(kImages3D[pc.imageMajorant], cell, vec4(majorant * c.dims.w));
}
)";

#define CLOUD_DECODE_GLSL \
  R"(
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#ifdef CLOUD_COOPERATIVE
layout (local_size_x = 256) in;
#else
layout (local_size_x = 64) in;
#endif

layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2, r8) uniform writeonly image3D kImages3D[];

#define kSamplerLinear pc.samplerLinear
)" CLOUD_TYPES_GLSL R"(
layout(std430, buffer_reference) readonly buffer LeafList {
  uint v[];
};

layout(std430, buffer_reference) buffer TensorBytes {
  int8_t value[];
};

layout(std430, buffer_reference) readonly buffer CooperativeWeights {
  int8_t v[];
};

layout(std430, buffer_reference) readonly buffer CooperativeParams {
  int v[];
};

layout(std430, buffer_reference) readonly buffer Batch {
  uint start;
  uint count;
};

layout(push_constant) uniform constants {
  Instances instances;
  LeafList leaves;
  TensorBytes tensor;
  CooperativeWeights weights;
  CooperativeParams params;
  Cells bricks;
  Batch batch;
  uint firstLeaf;
  uint numRows;
  uint samplerLinear;
  uint lod;
  uint imageDensity;
  uint slots;
} pc;
)" CLOUD_FUNCTIONS_GLSL R"(
const uint kLeafVoxels = 512u;

bool getVoxel(uint row, out Instance c, out ivec3 voxel, out vec3 l) {
  uint n = 8u >> pc.lod;
  if (pc.slots != 0u) {
    uint size = n + 2u;
    if (row >= pc.batch.count * size * size * size) {
      return false;
    }
    uint brick = (pc.batch.start + row / (size * size * size)) % pc.numRows;
    uint index = row % (size * size * size);
    uint packed = pc.leaves.v[brick * 4u + 1u];
    uint slot = pc.leaves.v[brick * 4u + 2u];
    c = pc.instances.instance[pc.leaves.v[brick * 4u]];
    ivec3 cell = ivec3(packed & 1023u, (packed >> 10u) & 1023u, packed >> 20u);
    ivec3 offset = ivec3(index % size, (index / size) % size, index / (size * size));
    voxel = ivec3(slot % pc.slots, (slot / pc.slots) % pc.slots, slot / (pc.slots * pc.slots)) * int(size) + offset;
    l = (vec3(cell * int(n) + offset - 1) + 0.5) * float(1u << pc.lod);
    if (index == 0u) {
      ivec3 cells = ivec3(c.dims.xyz / kLeaf);
      uint cellIndex = c.cellBase + uint(cell.x + cells.x * (cell.y + cells.y * cell.z));
      uint entry = ((pc.lod + 1u) << 28u) | slot;
      if (pc.bricks.v[cellIndex] == (entry | (1u << 27u))) {
        pc.bricks.v[cellIndex] = entry;
      }
    }
    return true;
  }
  if (row >= pc.numRows) {
    return false;
  }
  uint perLeaf = n * n * n;
  uint leaf = pc.firstLeaf + row / perLeaf;
  uint index = row % perLeaf;
  uint cell = pc.leaves.v[leaf * 2u + 1u];
  c = pc.instances.instance[pc.leaves.v[leaf * 2u]];
  voxel = ivec3(cell & 1023u, (cell >> 10u) & 1023u, cell >> 20u) * int(n) + ivec3(index % n, (index / n) % n, index / (n * n));
  l = (vec3(voxel) + 0.5) * float(1u << pc.lod);
  return true;
}

void storeVoxel(Instance c, ivec3 voxel, vec3 l, int q) {
  float fade = clamp(leafFade(c, l), 0.0, 1.0);
  imageStore(kImages3D[pc.imageDensity], voxel, vec4((float(q) + 128.0) / 255.0 * fade));
}
)"

const char* kCodeGraphPackCS = CLOUD_DECODE_GLSL R"(
void main() {
  Instance c;
  ivec3 voxel;
  vec3 l;
  uint row = gl_GlobalInvocationID.y * kLeafVoxels + gl_GlobalInvocationID.x;
  if (!getVoxel(row, c, voxel, l)) {
    return;
  }
  vec4 features[1 + kNumPeriods];
  decodeFeatures(c, l, float(pc.lod), features);
  for (int i = 0; i != 1 + kNumPeriods; i++) {
    ivec4 q = clamp(ivec4(round(features[i] * 255.0)) - 128, ivec4(-128), ivec4(127));
    pc.tensor.value[row * uint(kNumInputs) + uint(4 * i)] = int8_t(q.x);
    pc.tensor.value[row * uint(kNumInputs) + uint(4 * i + 1)] = int8_t(q.y);
    pc.tensor.value[row * uint(kNumInputs) + uint(4 * i + 2)] = int8_t(q.z);
    pc.tensor.value[row * uint(kNumInputs) + uint(4 * i + 3)] = int8_t(q.w);
  }
}
)";

const char* kCodeGraphUnpackCS = CLOUD_DECODE_GLSL R"(
void main() {
  Instance c;
  ivec3 voxel;
  vec3 l;
  uint row = gl_GlobalInvocationID.y * kLeafVoxels + gl_GlobalInvocationID.x;
  if (!getVoxel(row, c, voxel, l)) {
    return;
  }
  storeVoxel(c, voxel, l, int(pc.tensor.value[row]));
}
)";

const char* kCodeCacheCS = R"(
layout (local_size_x = 64) in;

layout(std430, buffer_reference) buffer Words {
  uint v[];
};

struct AtlasState {
  uint freeCount;
  uint want;
  uint requested;
  uint need;
  uint evicted;
  uint head;
  uint tail;
  uint batchStart;
  uint batchCount;
  uint dropped;
  uint cooperative[3];
  uint graph[3];
};

layout(std430, buffer_reference) buffer States {
  AtlasState s[2];
};

layout(push_constant) uniform constants {
  Words leafCells;
  Words leafList;
  Words bricks;
  Words feedback;
  Words owners;
  Words lastUsed;
  Words freeSlots;
  Words candidates;
  Words queue;
  States states;
  uint numLeaves;
  uint stamp;
  uint pass;
  uint numSlots0;
  uint numSlots1;
  uint budget0;
  uint budget1;
} pc;

const uint kPending = 1u << 27u;
const uint kSlotMask = kPending - 1u;
const uint kOrphan = 0xFFFFFFFFu;
const uint kKeepFrames = 16u;
const uint kCandidates = 4096u;
const uint kQueue = 8192u;

uint slotBase(uint lod) {
  return lod == 0u ? 0u : pc.numSlots0;
}

void request(uint leaf) {
  if (leaf >= pc.numLeaves) {
    return;
  }
  uint cell = pc.leafCells.v[leaf];
  uint value = pc.feedback.v[cell];
  if (value == 0u || (value >> 2u) + 3u < pc.stamp) {
    return;
  }
  uint wanted = value & 3u;
  uint entry = pc.bricks.v[cell];
  if (entry >= (1u << 28u)) {
    uint lod = (entry >> 28u) - 1u;
    pc.lastUsed.v[slotBase(lod) + (entry & kSlotMask)] = pc.stamp;
    if (lod <= wanted || (entry & kPending) != 0u) {
      return;
    }
  }
  uint k = atomicAdd(pc.states.s[wanted].want, 1u);
  if (k < kCandidates) {
    pc.candidates.v[wanted * kCandidates + k] = leaf;
  }
}

void plan(uint lod) {
  uint want = min(pc.states.s[lod].want, kCandidates);
  uint requested = min(want, kQueue - (pc.states.s[lod].tail - pc.states.s[lod].head));
  uint freeCount = pc.states.s[lod].freeCount;
  pc.states.s[lod].requested = requested;
  pc.states.s[lod].need = requested > freeCount ? requested - freeCount : 0u;
  pc.states.s[lod].evicted = 0u;
}

void evict(uint slot, uint lod) {
  if (slot >= (lod == 0u ? pc.numSlots0 : pc.numSlots1)) {
    return;
  }
  uint base = slotBase(lod);
  uint owner = pc.owners.v[base + slot];
  bool isOrphan = owner == kOrphan;
  bool isStale = owner != 0u && !isOrphan && pc.lastUsed.v[base + slot] + kKeepFrames < pc.stamp;
  if (!isOrphan && !(isStale && atomicAdd(pc.states.s[lod].evicted, 1u) < pc.states.s[lod].need)) {
    return;
  }
  if (isStale && pc.bricks.v[owner - 1u] == (((lod + 1u) << 28u) | slot)) {
    pc.bricks.v[owner - 1u] = 0u;
  }
  pc.owners.v[base + slot] = 0u;
  pc.freeSlots.v[base + atomicAdd(pc.states.s[lod].freeCount, 1u)] = slot;
}

void allocate(uint r, uint lod) {
  uint freeCount = pc.states.s[lod].freeCount;
  if (r >= min(pc.states.s[lod].requested, freeCount)) {
    return;
  }
  uint base = slotBase(lod);
  uint leaf = pc.candidates.v[lod * kCandidates + r];
  uint slot = pc.freeSlots.v[base + freeCount - 1u - r];
  uint cell = pc.leafCells.v[leaf];
  uint entry = pc.bricks.v[cell];
  if (entry >= (1u << 28u)) {
    pc.owners.v[slotBase((entry >> 28u) - 1u) + (entry & kSlotMask)] = kOrphan;
  }
  pc.owners.v[base + slot] = cell + 1u;
  pc.lastUsed.v[base + slot] = pc.stamp;
  pc.bricks.v[cell] = ((lod + 1u) << 28u) | kPending | slot;
  uint q = (lod * kQueue + (pc.states.s[lod].tail + r) % kQueue) * 4u;
  pc.queue.v[q] = pc.leafList.v[2u * leaf];
  pc.queue.v[q + 1u] = pc.leafList.v[2u * leaf + 1u];
  pc.queue.v[q + 2u] = slot;
  pc.queue.v[q + 3u] = 0u;
}

void finish(uint lod) {
  AtlasState state = pc.states.s[lod];
  uint allocated = min(state.requested, state.freeCount);
  state.freeCount -= allocated;
  state.tail += allocated;
  state.dropped = state.want - allocated;
  state.want = 0u;
  uint count = min(state.tail - state.head, lod == 0u ? pc.budget0 : pc.budget1);
  state.batchStart = state.head % kQueue;
  state.batchCount = count;
  state.head += count;
  uint size = (8u >> lod) + 2u;
  uint rows = count * size * size * size;
  state.cooperative[0] = (rows + 255u) / 256u;
  state.cooperative[1] = 1u;
  state.cooperative[2] = 1u;
  state.graph[0] = 8u;
  state.graph[1] = (rows + 511u) / 512u;
  state.graph[2] = 1u;
  pc.states.s[lod] = state;
}

void main() {
  uint x = gl_GlobalInvocationID.x;
  uint lod = gl_GlobalInvocationID.y;
  if (pc.pass == 0u) {
    request(x);
  } else if (pc.pass == 1u && x < 2u) {
    plan(x);
  } else if (pc.pass == 2u) {
    evict(x, lod);
  } else if (pc.pass == 3u) {
    allocate(x, lod);
  } else if (pc.pass == 4u && x < 2u) {
    finish(x);
  }
}
)";

const char* kCodeDecodeCooperativePrefix = R"(
#define CLOUD_COOPERATIVE 1
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
)";

const char* kCodeDecodeCooperative = CLOUD_DECODE_GLSL;

const char* kCodeDecodeCooperativeCS = R"(
shared int8_t sA[kRows * kStrideA];
shared int sC[kRows / kMinSubgroupSize * kTileM * kStrideC];

)" TOSA_RESCALE_GLSL R"(

void main() {
  const uint firstRow = gl_SubgroupID * gl_SubgroupSize;
  const uint row = firstRow + gl_SubgroupInvocationID;
  const uint tileC = gl_SubgroupID * kTileM * kStrideC;
  Instance c;
  ivec3 voxel;
  vec3 l;
  const bool isValid = getVoxel(gl_WorkGroupID.x * kRows + row, c, voxel, l);
  if (isValid) {
    vec4 features[1 + kNumPeriods];
    decodeFeatures(c, l, float(pc.lod), features);
    for (int i = 0; i != 1 + kNumPeriods; i++) {
      ivec4 q = clamp(ivec4(round(features[i] * 255.0)) - 128, ivec4(-128), ivec4(127));
      sA[row * kStrideA + uint(4 * i)] = int8_t(q.x);
      sA[row * kStrideA + uint(4 * i + 1)] = int8_t(q.y);
      sA[row * kStrideA + uint(4 * i + 2)] = int8_t(q.z);
      sA[row * kStrideA + uint(4 * i + 3)] = int8_t(q.w);
    }
  }
  subgroupMemoryBarrierShared();
  subgroupBarrier();

  for (uint tileRow = firstRow; tileRow != firstRow + gl_SubgroupSize; tileRow += kTileM) {
    [[unroll]] for (uint layer = 0u; layer != kNumLayers; layer++) {
      const uint paddedOutputs = kPaddedOutputs[layer];
      [[unroll]] for (uint m = 0u; m != paddedOutputs; m += kTileN) {
        coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator> acc = coopmat<int, gl_ScopeSubgroup, kTileM, kTileN, gl_MatrixUseAccumulator>(0);
        [[unroll]] for (uint k = 0u; k != kPaddedInputs[layer]; k += kTileK) {
          coopmat<int8_t, gl_ScopeSubgroup, kTileM, kTileK, gl_MatrixUseA> a;
          coopMatLoad(a, sA, tileRow * kStrideA + k, kStrideA, gl_CooperativeMatrixLayoutRowMajor);
          coopmat<int8_t, gl_ScopeSubgroup, kTileK, kTileN, gl_MatrixUseB> b;
          coopMatLoad(b, pc.weights.v, kWeightsAt[layer] + k * paddedOutputs + m, paddedOutputs, gl_CooperativeMatrixLayoutRowMajor);
          acc = coopMatMulAdd(a, b, acc);
        }
        coopMatStore(acc, sC, tileC + m, kStrideC, gl_CooperativeMatrixLayoutRowMajor);
      }
      subgroupMemoryBarrierShared();
      subgroupBarrier();
      const uint outputs = kOutputs[layer];
      const uint params = kParamsAt[layer];
      const int zeroPoint = kOutputZeroPoints[layer];
      for (uint i = gl_SubgroupInvocationID; i < kTileM * outputs; i += gl_SubgroupSize) {
        const uint r = i / outputs;
        const uint column = i % outputs;
        const int value = sC[tileC + r * kStrideC + column] + pc.params.v[params + column];
        sA[(tileRow + r) * kStrideA + column] =
            int8_t(rescale(value, pc.params.v[params + paddedOutputs + column], pc.params.v[params + 2u * paddedOutputs + column], zeroPoint));
      }
      subgroupMemoryBarrierShared();
      subgroupBarrier();
    }
  }

  if (isValid) {
    storeVoxel(c, voxel, l, int(sA[row * kStrideA]));
  }
}
)";

const char* kCodeScatterPrefix = R"(
#define CLOUD_COMPUTE 1

layout (local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

layout (set = 0, binding = 0) uniform texture3D kTextures3D[];
layout (set = 0, binding = 1) uniform sampler kSamplers[];
layout (set = 0, binding = 2, rgba16f) uniform image3D kImagesScatter[];

const int kScatterScale = 4;
const uint kScatterBounces = 8u;
const uint kScatterWarmup = 32u;
const uint kScatterHistory = 8u;
)";

const char* kCodeScatterCS = CLOUD_FRAME_GLSL "#define kTraceInstances pc.traceInstances\n" CLOUD_TRACE_GLSL R"(

void main() {
  Instance c = kTraceInstances.instance[pc.instance];
  ivec3 coord = ivec3(gl_GlobalInvocationID);
  if (any(greaterThanEqual(coord, imageSize(kImagesScatter[pc.imageScatter])))) {
    return;
  }
  vec3 l = (vec3(coord) + 0.5) * float(kScatterScale);
  ivec3 last = ivec3(c.dims.xyz / kLeaf) - 1;
  bool isNear = false;
  for (int i = 0; i != 8; i++) {
    vec3 corner = l + (vec3(i & 1, (i >> 1) & 1, i >> 2) * 2.0 - 1.0) * float(kScatterScale);
    isNear = isNear || fetchMajorant(c, clamp(ivec3(floor(corner / kLeaf)), ivec3(0), last)) > 0.0;
  }
  if (!isNear) {
    return;
  }
  vec3 p = toWorld(c, l);
  uint rng = uint(coord.x) * 1973u + uint(coord.y) * 9277u + uint(coord.z) * 26699u + pc.seed * 7919u;
  pcg(rng);
  vec4 sum = vec4(0.0);
  for (uint i = 0u; i != pc.numPaths; i++) {
    float z = 1.0 - 2.0 * rand(rng);
    float phi = 2.0 * kPi * rand(rng);
    float r = sqrt(max(0.0, 1.0 - z * z));
    vec3 view = vec3(r * cos(phi), z, r * sin(phi));
    bool isPeak;
    vec3 d = scatter(view, rng, isPeak);
    vec3 radiance = tracePath(p, d, false, 0.0, kScatterBounces, rng);
    sum += vec4(radiance, dot(radiance, vec3(1.0 / 3.0)) * dot(view, pc.frame.sunDir.xyz));
  }
  vec4 value = sum / float(pc.numPaths);
  if (any(isnan(value)) || any(isinf(value))) {
    value = vec4(0.0);
  }
  vec4 previous = imageLoad(kImagesScatter[pc.imageScatter], coord);
  float weight = pc.pass < kScatterWarmup ? 1.0 / float(min(pc.pass, kScatterHistory) + 1u)
                                          : 1.0 / float(pc.pass - kScatterWarmup + kScatterHistory + 1u);
  imageStore(kImagesScatter[pc.imageScatter], coord, mix(previous, value, weight));
}
)";

#define CLOUD_MARCH_GLSL \
  R"(
float interleavedGradientNoise(vec2 p) {
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float groundShadow(vec3 p) {
  vec3 sun = pc.frame.sunDir.xyz;
  float tNearest = kInfinity;
  float tau = 0.0;
  for (uint i = 0u; i != pc.frame.numInstances; i++) {
    Instance c = pc.frame.instances.instance[i];
    vec3 lo = toLocal(c, p);
    vec3 ld = safeDirection(rotateToLocal(c, sun));
    float t0;
    float t1;
    if (!intersectBox(lo, 1.0 / ld, c.dims.xyz, t0, t1) || t0 * c.originScale.w >= tNearest) {
      continue;
    }
    tNearest = t0 * c.originScale.w;
    tau = textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texLight)], kSamplers[kSamplerLinear]), (lo + ld * t0) / c.dims.xyz, 0.0).r;
  }
  return exp(-tau * pc.frame.densityScale * pc.frame.phase.w);
}

struct Lights {
  vec3 sun;
  float mu;
};

vec3 cloudRadiance(Instance c, vec3 l, Lights lights) {
  vec3 uvw = l / c.dims.xyz;
  float tauSun = textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texLight)], kSamplers[kSamplerLinear]), uvw, 0.0).r;
  vec4 scattered = textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texScatter)], kSamplers[kSamplerLinear]), uvw, 0.0);
  float slope = clamp(3.0 * scattered.a / max(dot(scattered.rgb, vec3(1.0 / 3.0)), 1e-6), -1.0, 1.0);
  vec3 single = lights.sun * (phaseSun(lights.mu, true) * exp(-tauSun * pc.frame.densityScale * pc.frame.phase.w));
  return single + scattered.rgb * (1.0 + slope * lights.mu);
}

Lights getLights(vec3 d, out vec3 skyZenith) {
  skyZenith = skyRadiance(vec3(0.0, 1.0, 0.0), 0.0);
  Lights lights;
  lights.sun = pc.frame.sunIrradiance.rgb * sunTransmittance();
  lights.mu = dot(d, pc.frame.sunDir.xyz);
  return lights;
}

vec3 getBackground(vec3 o, vec3 d, float tGround, vec3 sunLight, vec3 skyZenith) {
  if (tGround >= kInfinity) {
    return skyRadiance(d, 1.0);
  }
  vec3 irradiance = kPi * 1.5 * skyZenith + sunLight * max(pc.frame.sunDir.y, 0.0) * groundShadow(o + d * tGround);
  vec3 horizon = skyRadiance(normalize(vec3(d.x, 0.0, d.z)), 0.0);
  return mix(horizon, kGroundAlbedo * irradiance / kPi, exp(-tGround / kHazeDistance));
}

uint orderInstances(vec3 o, vec3 d, float tMax, out uint order[10]) {
  float entry[10];
  uint count = 0u;
  for (uint i = 0u; i != pc.frame.numInstances; i++) {
    Instance c = pc.frame.instances.instance[i];
    vec3 ld = safeDirection(rotateToLocal(c, d));
    float t0;
    float t1;
    if (!intersectBox(toLocal(c, o), 1.0 / ld, c.dims.xyz, t0, t1) || t0 * c.originScale.w >= tMax) {
      continue;
    }
    float key = t0 * c.originScale.w;
    uint slot = count++;
    for (; slot != 0u && entry[slot - 1u] > key; slot--) {
      entry[slot] = entry[slot - 1u];
      order[slot] = order[slot - 1u];
    }
    entry[slot] = key;
    order[slot] = i;
  }
  return count;
}
)"

const char* kCodeMarchFS = CLOUD_FRAME_GLSL CLOUD_MARCH_GLSL R"(
vec4 marchClouds(vec3 o, vec3 d, float tMax, float jitter, Lights lights) {
  uint order[10];
  uint count = orderInstances(o, d, tMax, order);
#ifdef CLOUD_BRICKS
  Cells bricks = pc.frame.bricks;
  Cells feedback = pc.frame.feedback;
  uint texAtlas[2] = pc.frame.texAtlas;
  uint atlasSlots[2] = pc.frame.atlasSlots;
  uint stamp = pc.frame.stamp << 2u;
  float levelScale = pc.frame.march.y * pc.frame.pixelsPerVoxel;
#endif
  uint samplerLinear = pc.frame.samplerLinear;
  float stepSize = pc.frame.march.x;
  float pixelAngle = pc.frame.march.y;
  float extinction = pc.frame.densityScale * pc.frame.phase.w;
  vec3 radiance = vec3(0.0);
  float transmittance = 1.0;
  for (uint n = 0u; n != count; n++) {
    Instance c = pc.frame.instances.instance[order[n]];
    vec3 lo = toLocal(c, o);
    vec3 ld = safeDirection(rotateToLocal(c, d));
    vec3 invD = 1.0 / ld;
    float t0;
    float t1;
    intersectBox(lo, invD, c.dims.xyz, t0, t1);
    t1 = min(t1, tMax / c.originScale.w);
    ivec3 cells = ivec3(c.dims.xyz / kLeaf);
    Walk w = beginWalk(c, lo, ld, invD, t0);
    float t = t0;
    for (int k = 0; k != 512; k++) {
      float tExit = min(min(min(w.next.x, w.next.y), w.next.z), t1);
      if (fetchMajorant(c, w.cell) > 0.0) {
        uint entry = 0u;
        float cellScale = c.rotation.z;
        uint texCell = c.texDensity;
        vec3 cellBase = vec3(0.0);
        vec3 cellUvw = 1.0 / c.dims.xyz;
#ifdef CLOUD_BRICKS
        {
          uint cellIndex = c.cellBase + uint(w.cell.x + cells.x * (w.cell.y + cells.y * w.cell.z));
          entry = bricks.v[cellIndex];
          uint wanted = uint(log2(max(t * levelScale, 1.0)));
          if (wanted < 2u && feedback.v[cellIndex] != (stamp | wanted)) {
            feedback.v[cellIndex] = stamp | wanted;
          }
          if (entry >= (1u << 28u) && (entry & (1u << 27u)) == 0u) {
            uint lod = (entry >> 28u) - 1u;
            uint slot = entry & 0x07FFFFFFu;
            uint slots = atlasSlots[lod];
            float size = float((8u >> lod) + 2u);
            float atlasSize = float(slots) * size;
            cellScale = float(1u << lod);
            texCell = texAtlas[lod];
            cellUvw = vec3(1.0 / (cellScale * atlasSize));
            cellBase = (vec3(slot % slots, (slot / slots) % slots, slot / (slots * slots)) * size + 1.0) / atlasSize - vec3(w.cell) * (kLeaf * cellUvw);
          }
        }
#endif
        float ds = max(stepSize * cellScale, t0 * pixelAngle);
        float sigma = extinction * c.originScale.w * ds;
        for (float ts = (ceil(t / ds - jitter) + jitter) * ds; ts < tExit; ts += ds) {
          vec3 l = lo + ld * ts;
#ifdef CLOUD_NEURAL
          float density = sampleDensity(c, l);
#else
          float density = textureLod(sampler3D(kTextures3D[nonuniformEXT(texCell)], kSamplers[samplerLinear]), cellBase + l * cellUvw, 0.0).r * c.dims.w;
#endif
          if (density <= 0.0) {
            continue;
          }
          float alpha = 1.0 - exp(-density * sigma);
          radiance += (transmittance * alpha) * cloudRadiance(c, l, lights);
          transmittance *= 1.0 - alpha;
          if (transmittance < 0.003) {
            return vec4(radiance, 0.0);
          }
        }
      }
      if (tExit >= t1) {
        break;
      }
      t = tExit;
      if (!stepWalk(w)) {
        break;
      }
    }
  }
  return vec4(radiance, transmittance);
}

void main() {
  vec2 ndc = gl_FragCoord.xy / pc.frame.resolution * 2.0 - 1.0;
  vec3 o = pc.frame.cameraPos.xyz;
  vec3 d = normalize(pc.frame.cameraForward.xyz + ndc.x * pc.frame.cameraRight.xyz - ndc.y * pc.frame.cameraUp.xyz);
  vec3 skyZenith;
  Lights lights = getLights(d, skyZenith);
  float tGround = d.y < 0.0 ? -o.y / d.y : kInfinity;
  float jitter = fract(interleavedGradientNoise(gl_FragCoord.xy) + float(pc.frame.sampleIndex) * 0.61803399);
  vec4 clouds = marchClouds(o, d, tGround, jitter, lights);
  vec3 color = clouds.rgb + clouds.a * getBackground(o, d, tGround, lights.sun, skyZenith);
  vec3 previous = texelFetch(kTextures2D[pc.frame.texPrevious], ivec2(gl_FragCoord.xy), 0).rgb;
  out_FragColor = vec4(mix(previous, color, 1.0 / float(pc.frame.sampleIndex + 1u)), 1.0);
}
)";

const char* kCodePresentFS = R"(
layout(push_constant) uniform constants {
  vec2 clipRotation;
  uint texColor;
  uint sampler0;
  float exposure;
  uint isSRGB;
} pc;

layout (location=0) in vec2 uv;

layout (location=0) out vec4 out_FragColor;

vec3 tonemapACES(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  vec3 hdr = textureBindless2D(pc.texColor, pc.sampler0, uv).rgb * pc.exposure;
  float peak = max(max(hdr.r, hdr.g), max(hdr.b, 1e-6));
  vec3 color = mix(tonemapACES(hdr), hdr * (tonemapACES(vec3(peak)).r / peak), 0.7);
  if (pc.isSRGB == 0u) {
    color = pow(color, vec3(1.0 / 2.2));
  }
  out_FragColor = vec4(color, 1.0);
}
)";

enum RenderMode {
  RenderMode_RealTime = 0,
  RenderMode_Reference,
};

enum Inference {
  Inference_GLSL = 0,
  Inference_Cooperative,
  Inference_Graph,
};

enum GPUTimestamp {
  GPUTimestamp_Begin = 0,
  GPUTimestamp_Decode,
  GPUTimestamp_Light,
  GPUTimestamp_Trace,
  GPUTimestamp_Present,
  GPUTimestamp_NUM,
};

struct GPUInstance {
  vec4 originScale;
  vec4 rotation;
  vec4 dims;
  uint32_t texDensity;
  uint32_t texMajorant;
  uint32_t texLight;
  uint32_t texScatter;
  vec4 latentLo;
  vec4 latentRange;
  vec4 latentSize;
  uint32_t texLatent;
  uint32_t texLeaves;
  uint32_t cellBase;
  uint32_t padding;
};

struct GPUFrame {
  vec4 cameraPos;
  vec4 cameraRight;
  vec4 cameraUp;
  vec4 cameraForward;
  vec4 sunDir;
  vec4 sunIrradiance;
  vec4 phase;
  uint64_t instances;
  uint32_t numInstances;
  uint32_t maxBounces;
  uint32_t samplerLinear;
  uint32_t texPrevious;
  uint32_t sampleIndex;
  uint32_t samplesPerFrame;
  uint32_t frameSeed;
  float densityScale;
  vec2 resolution;
  uint32_t padding0[4];
  vec4 march;
  uint64_t bricks;
  uint64_t feedback;
  uint32_t texAtlas[2];
  uint32_t atlasSlots[2];
  uint32_t isLeafCache;
  uint32_t stamp;
  float pixelsPerVoxel;
  uint32_t padding1;
};

// std430 aligns `march` to 16 bytes, which `padding0` does in C++
static_assert(offsetof(GPUFrame, march) == 176);

struct ScatterPushConstants {
  vec2 clipRotation;
  uint64_t frame;
  uint32_t instance;
  uint32_t imageScatter;
  uint32_t pass;
  uint32_t numPaths;
  uint32_t seed;
  uint32_t padding;
  uint64_t instances;
};

struct DecodePushConstants {
  uint64_t instances;
  uint64_t leaves;
  uint64_t tensor;
  uint64_t weights;
  uint64_t params;
  uint64_t bricks;
  uint64_t batch;
  uint32_t firstLeaf;
  uint32_t numRows;
  uint32_t samplerLinear;
  uint32_t lod;
  uint32_t imageDensity;
  uint32_t slots;
};

struct CachePushConstants {
  uint64_t leafCells;
  uint64_t leafList;
  uint64_t bricks;
  uint64_t feedback;
  uint64_t owners;
  uint64_t lastUsed;
  uint64_t freeSlots;
  uint64_t candidates;
  uint64_t queue;
  uint64_t states;
  uint32_t numLeaves;
  uint32_t stamp;
  uint32_t pass;
  uint32_t numSlots0;
  uint32_t numSlots1;
  uint32_t budget0;
  uint32_t budget1;
};

struct AtlasState {
  uint32_t freeCount;
  uint32_t want;
  uint32_t requested;
  uint32_t need;
  uint32_t evicted;
  uint32_t head;
  uint32_t tail;
  uint32_t batchStart;
  uint32_t batchCount;
  uint32_t dropped;
  uint32_t cooperative[3];
  uint32_t graph[3];
};

struct BrickAtlas {
  uint32_t slotsPerAxis = 0;
  uint32_t slotSize = 0;
  uint32_t numSlots = 0;
  lvk::Holder<lvk::TextureHandle> texture;
};

struct MajorantPushConstants {
  uint64_t instances;
  uint32_t instance;
  uint32_t samplerLinear;
  uint32_t imageMajorant;
};

struct LightPushConstants {
  vec4 sunDir;
  uint64_t instances;
  uint32_t numInstances;
  uint32_t instance;
  uint32_t slice;
  uint32_t lightScale;
  uint32_t samplerLinear;
  uint32_t imageLight;
};

struct TracePushConstants {
  vec2 clipRotation;
  uint64_t frame;
};

struct PresentPushConstants {
  vec2 clipRotation;
  uint32_t texColor;
  uint32_t sampler0;
  float exposure;
  uint32_t isSRGB;
};

struct Cloud {
  lvk::Dimensions dims;
  uint32_t numLeaves = 0;
  lvk::Holder<lvk::TextureHandle> texDensity;
  lvk::Holder<lvk::TextureHandle> texCoarse;
  lvk::Holder<lvk::TextureHandle> texMajorant;
  lvk::Holder<lvk::TextureHandle> texLight;
  lvk::Holder<lvk::TextureHandle> texScatter;
  lvk::Holder<lvk::TextureHandle> texLatent;
  lvk::Holder<lvk::TextureHandle> texLeaves;
  vec4 latentLo = vec4(0.0f);
  vec4 latentRange = vec4(0.0f);
  vec4 latentSize = vec4(1.0f);
  float densityScale = 1.0f;
  int lod = -1;
  int pendingLod = -1;
  lvk::Holder<lvk::TextureHandle> texPending;
  uint32_t pendingRow = 0;
  uint32_t firstLeaf = 0;
  bool isSwapReady = false;
  bool isMajorantDirty = false;
  uint32_t cellBase = 0;
};

// the float network of `clouds.nvdb` and what its int8 form is calibrated on: the latents and the leaves of every cloud in the
// file, and the detail texture with its mip levels
struct NeuralNetwork {
  struct CloudData {
    uint32_t gx = 0;
    uint32_t gy = 0;
    uint32_t gz = 0;
    std::vector<uint8_t> latents; // RGBA8 per leaf corner, x innermost
    std::vector<uint32_t> leaves; // x | y << 10 | z << 20
  };
  uint32_t numInputs = 0;
  uint32_t numHidden = 0;
  float warp = 0.0f;
  uint32_t detailSize = 0;
  uint32_t numDetailLevels = 0;
  std::vector<float> periods;
  std::vector<float> rotations; // a 3x3 matrix per period, row-major: u = x * R
  std::vector<float> inputLo; // the latents, then the detail of every period
  std::vector<float> inputRange;
  std::vector<uint8_t> detail; // RGBA8, every mip level, x innermost
  std::vector<float> w1;
  std::vector<float> b1;
  std::vector<float> w2;
  std::vector<float> b2;
  std::vector<float> w3;
  std::vector<float> b3;
  std::vector<CloudData> clouds;
};

struct NeuralModel {
  std::string glsl;
  lvk::Holder<lvk::TextureHandle> texDetail;
  NeuralNetwork network;
  std::vector<uint8_t> shippedMlpBlob; // a version 2 file's own int8 network, only compared against
  float shippedOutputLimit = 0.0f;
  std::vector<uint8_t> mlpBlob;
  lvk::Mlp mlp; // points into `mlpBlob`
  std::vector<uint32_t> leafList;
  float outputLimit = 1.0f;
  size_t fileSize = 0;
  size_t sharedSize = 0;
  size_t textureSize = 0;
};

struct CloudPlacement {
  vec2 center;
  float altitude;
  float yaw;
};

const CloudPlacement kPlacements[kMaxClouds] = {
    {.center = vec2(0.0f, 0.0f), .altitude = 1500.0f, .yaw = 20.0f},
    {.center = vec2(-2.7f, 0.7f), .altitude = 1650.0f, .yaw = 75.0f},
    {.center = vec2(2.8f, -0.2f), .altitude = 1400.0f, .yaw = 140.0f},
    {.center = vec2(-1.3f, 3.1f), .altitude = 1750.0f, .yaw = 200.0f},
    {.center = vec2(1.6f, 3.3f), .altitude = 1550.0f, .yaw = 260.0f},
    {.center = vec2(-5.1f, 2.5f), .altitude = 1450.0f, .yaw = 310.0f},
    {.center = vec2(4.8f, 2.8f), .altitude = 1700.0f, .yaw = 35.0f},
    {.center = vec2(-3.7f, 5.8f), .altitude = 1600.0f, .yaw = 115.0f},
    {.center = vec2(0.3f, 6.2f), .altitude = 1800.0f, .yaw = 170.0f},
    {.center = vec2(3.9f, 6.4f), .altitude = 1500.0f, .yaw = 230.0f},
};

const float kVoxelSize = 4.0f;

void createLightTextures(lvk::IContext* ctx, uint32_t lightScale, Cloud& cloud) {
  const lvk::Dimensions dims = cloud.dims;
  const std::vector<uint8_t> zeros(size_t(dims.width / lightScale) * (dims.height / lightScale) * (dims.depth / lightScale) * 2 +
                                       size_t(dims.width) * dims.height * dims.depth / (kScatterScale * kScatterScale * kScatterScale) * 8,
                                   0);
  cloud.texLight = ctx->createTexture({
      .type = lvk::TextureType_3D,
      .format = lvk::Format_R_F16,
      .dimensions = {dims.width / lightScale, dims.height / lightScale, dims.depth / lightScale},
      .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
      .data = zeros.data(),
      .debugName = "Texture: cloud light",
  });
  cloud.texScatter = ctx->createTexture({
      .type = lvk::TextureType_3D,
      .format = lvk::Format_RGBA_F16,
      .dimensions = {dims.width / kScatterScale, dims.height / kScatterScale, dims.depth / kScatterScale},
      .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
      .data = zeros.data(),
      .debugName = "Texture: cloud scattering",
  });
}

lvk::Holder<lvk::TextureHandle> createDecodedTexture(lvk::IContext* ctx, lvk::Dimensions dims, int lod) {
  const lvk::Dimensions size = {dims.width >> lod, dims.height >> lod, dims.depth >> lod};
  const std::vector<uint8_t> zeros(size_t(size.width) * size.height * size.depth, 0);
  return ctx->createTexture({
      .type = lvk::TextureType_3D,
      .format = lvk::Format_R_UN8,
      .dimensions = size,
      .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
      .data = zeros.data(),
      .debugName = "Texture: cloud density decoded",
  });
}

void appendFloats(std::string& out, const char* name, const float* values, size_t count) {
  char text[32];
  out += "const float ";
  out += name;
  out += "[" + std::to_string(count) + "] = float[" + std::to_string(count) + "](";
  for (size_t i = 0; i != count; i++) {
    snprintf(text, sizeof(text), i ? ", %.9g" : "%.9g", values[i]);
    out += text;
  }
  out += ");\n";
}

bool loadNeuralClouds(lvk::IContext* ctx,
                      const std::vector<uint8_t>& file,
                      uint32_t numClouds,
                      uint32_t lightScale,
                      bool isDecodedToVoxels,
                      Cloud* outClouds,
                      NeuralModel& outModel) {
  struct Header {
    uint32_t magic;
    uint32_t version;
    uint32_t numClouds;
    uint32_t spacing;
    uint32_t channels;
    uint32_t detailSize;
    uint32_t detailChannels;
    uint32_t numPeriods;
    uint32_t hidden;
    float warp;
  };
  if (file.size() < sizeof(Header)) {
    return false;
  }
  Header header;
  memcpy(&header, file.data(), sizeof(header));
  const bool isVersion2 = header.version == 2;
  const bool isValid = header.magic == kNeuralCloudsMagic && (header.version == kNeuralCloudsVersion || isVersion2) &&
                       header.numClouds >= numClouds && header.spacing == kLeafSize && header.channels == 4 && header.detailChannels == 4 &&
                       header.numPeriods <= 4 && header.detailSize && header.hidden && header.hidden <= 64;
  if (!isValid) {
    return false;
  }
  // every read goes through take(), which returns nullptr past the end of the file
  const uint8_t* cursor = file.data() + sizeof(Header);
  const uint8_t* const end = file.data() + file.size();
  auto take = [&cursor, end](size_t numBytes) -> const uint8_t* {
    if (!cursor || numBytes > size_t(end - cursor)) {
      cursor = nullptr;
      return nullptr;
    }
    const uint8_t* start = cursor;
    cursor += numBytes;
    return start;
  };
  auto readFloats = [&take](size_t count) -> std::vector<float> {
    std::vector<float> values(count, 0.0f);
    const uint8_t* data = take(count * sizeof(float));
    if (data) {
      memcpy(values.data(), data, count * sizeof(float));
    }
    return values;
  };
  const uint32_t numInputs = header.channels + header.numPeriods * header.detailChannels;
  const std::vector<float> periods = readFloats(header.numPeriods);
  const std::vector<float> rotations = readFloats(9 * header.numPeriods);
  const std::vector<float> detailLo = readFloats(4);
  const std::vector<float> detailRange = readFloats(4);
  const std::vector<float> latentLo = readFloats(4);
  const std::vector<float> latentRange = readFloats(4);
  const uint32_t P = header.detailSize;
  const uint8_t* detailBytes = take(size_t(P) * P * P * 4);
  if (!detailBytes) {
    return false;
  }
  std::vector<uint8_t> detail(detailBytes, detailBytes + size_t(P) * P * P * 4);
  uint32_t numDetailLevels = 1;
  size_t levelAt = 0;
  for (uint32_t size = P; size > 1; size /= 2) {
    const uint32_t half = size / 2;
    const size_t nextAt = detail.size();
    detail.resize(nextAt + size_t(half) * half * half * 4);
    for (uint32_t z = 0; z != half; z++) {
      for (uint32_t y = 0; y != half; y++) {
        for (uint32_t x = 0; x != half; x++) {
          for (uint32_t channel = 0; channel != 4; channel++) {
            uint32_t sum = 4;
            for (uint32_t n = 0; n != 8; n++) {
              sum +=
                  detail[levelAt + ((2 * x + (n & 1)) + size_t(size) * ((2 * y + (n >> 1 & 1)) + size_t(size) * (2 * z + (n >> 2)))) * 4 +
                         channel];
            }
            detail[nextAt + (x + size_t(half) * (y + size_t(half) * z)) * 4 + channel] = uint8_t(sum / 8);
          }
        }
      }
    }
    levelAt = nextAt;
    numDetailLevels++;
  }
  outModel.texDetail = ctx->createTexture({
      .type = lvk::TextureType_3D,
      .format = lvk::Format_RGBA_UN8,
      .dimensions = {P, P, P},
      .usage = lvk::TextureUsageBits_Sampled,
      .numMipLevels = numDetailLevels,
      .data = detail.data(),
      .dataNumMipLevels = numDetailLevels,
      .debugName = "Texture: cloud detail",
  });
  const std::vector<float> w1 = readFloats(size_t(header.hidden) * numInputs);
  const std::vector<float> b1 = readFloats(header.hidden);
  const std::vector<float> w2 = readFloats(size_t(header.hidden) * header.hidden);
  const std::vector<float> b2 = readFloats(header.hidden);
  const std::vector<float> w3 = readFloats(header.hidden);
  const std::vector<float> b3 = readFloats(1);
  if (isVersion2) {
    outModel.shippedOutputLimit = readFloats(1)[0];
    const uint8_t* blobSizeBytes = take(sizeof(uint32_t));
    uint32_t blobSize = 0;
    if (blobSizeBytes) {
      memcpy(&blobSize, blobSizeBytes, sizeof(blobSize));
    }
    const uint8_t* blob = take(blobSize);
    if (!blob || !take((blobSize + 3) / 4 * 4 - blobSize)) {
      return false;
    }
    outModel.shippedMlpBlob.assign(blob, blob + blobSize);
  }
  if (!cursor) {
    return false;
  }
  outModel.sharedSize = size_t(cursor - file.data());
  outModel.fileSize = file.size();
  outModel.textureSize = size_t(P) * P * P * 4;
  std::vector<float> inputLo = latentLo;
  std::vector<float> inputRange = latentRange;
  for (uint32_t i = 0; i != header.numPeriods; i++) {
    inputLo.insert(inputLo.end(), detailLo.begin(), detailLo.end());
    inputRange.insert(inputRange.end(), detailRange.begin(), detailRange.end());
  }
  outModel.network = {
      .numInputs = numInputs,
      .numHidden = header.hidden,
      .warp = header.warp,
      .detailSize = P,
      .numDetailLevels = numDetailLevels,
      .periods = periods,
      .rotations = rotations,
      .inputLo = inputLo,
      .inputRange = inputRange,
      .detail = detail,
      .w1 = w1,
      .b1 = b1,
      .w2 = w2,
      .b2 = b2,
      .w3 = w3,
      .b3 = b3,
  };

  std::string& glsl = outModel.glsl;
  char text[256];
  snprintf(text,
           sizeof(text),
           "const float kWarp = %.9g;\nconst float kDetailSize = %u.0;\nconst int kNumPeriods = %u;\nconst int kNumInputs = %u;\nconst int "
           "kHidden = %u;\n",
           header.warp,
           P,
           header.numPeriods,
           numInputs,
           header.hidden);
  glsl += text;
  snprintf(
      text, sizeof(text), "const vec4 kDetailLo = vec4(%.9g, %.9g, %.9g, %.9g);\n", detailLo[0], detailLo[1], detailLo[2], detailLo[3]);
  glsl += text;
  snprintf(text,
           sizeof(text),
           "const vec4 kDetailRange = vec4(%.9g, %.9g, %.9g, %.9g);\n",
           detailRange[0],
           detailRange[1],
           detailRange[2],
           detailRange[3]);
  glsl += text;
  glsl += "const mat3 kRotation[" + std::to_string(header.numPeriods) + "] = mat3[" + std::to_string(header.numPeriods) + "](";
  for (uint32_t i = 0; i != header.numPeriods; i++) {
    const float* r = rotations.data() + 9 * i;
    snprintf(text,
             sizeof(text),
             "%smat3(%.9g, %.9g, %.9g, %.9g, %.9g, %.9g, %.9g, %.9g, %.9g)",
             i ? ", " : "",
             r[0],
             r[3],
             r[6],
             r[1],
             r[4],
             r[7],
             r[2],
             r[5],
             r[8]);
    glsl += text;
  }
  glsl += ");\n";
  appendFloats(glsl, "kPeriod", periods.data(), periods.size());
  std::vector<float> periodLods;
  for (const float period : periods) {
    periodLods.push_back(log2f(period));
  }
  appendFloats(glsl, "kPeriodLod", periodLods.data(), periodLods.size());
  appendFloats(glsl, "kW1", w1.data(), w1.size());
  appendFloats(glsl, "kB1", b1.data(), b1.size());
  appendFloats(glsl, "kW2", w2.data(), w2.size());
  appendFloats(glsl, "kB2", b2.data(), b2.size());
  appendFloats(glsl, "kW3", w3.data(), w3.size());
  snprintf(text, sizeof(text), "const float kB3 = %.9g;\n", b3[0]);
  glsl += text;
  glsl += R"(
float leafFade(Instance c, vec3 l) {
  vec3 uvw = (l / kLeaf + 1.0) / (c.latentSize.xyz + 1.0);
  return 2.0 * textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texLeaves)], kSamplers[kSamplerLinear]), uvw, 0.0).r - 1.0;
}

void decodeFeatures(Instance c, vec3 l, float lod, out vec4 features[1 + kNumPeriods]) {
  vec3 uvw = ((l - 0.5) / kLeaf + 0.5) / c.latentSize.xyz;
  features[0] = textureLod(sampler3D(kTextures3D[nonuniformEXT(c.texLatent)], kSamplers[kSamplerLinear]), uvw, 0.0);
  vec3 x = l + tanh(c.latentLo.xyz + c.latentRange.xyz * features[0].xyz) * kWarp;
  for (int i = 0; i != kNumPeriods; i++) {
    vec3 u = (x * kRotation[i]) / kPeriod[i] + 7.3 * float(i);
    features[1 + i] =
        textureLod(sampler3D(kTextures3D[kTexDetail], kSamplers[kSamplerRepeat]), (u + 0.5) / kDetailSize, max(lod - kPeriodLod[i], 0.0));
  }
}

float decodeDensity(Instance c, vec3 l) {
  float fade = leafFade(c, l);
  if (fade <= 0.0) {
    return 0.0;
  }
  vec4 features[1 + kNumPeriods];
  decodeFeatures(c, l, 0.0, features);
  float inputs[kNumInputs];
  vec4 z = c.latentLo + c.latentRange * features[0];
  inputs[0] = z.x;
  inputs[1] = z.y;
  inputs[2] = z.z;
  inputs[3] = z.w;
  for (int i = 0; i != kNumPeriods; i++) {
    vec4 d = kDetailLo + kDetailRange * features[1 + i];
    inputs[4 + 4 * i] = d.x;
    inputs[5 + 4 * i] = d.y;
    inputs[6 + 4 * i] = d.z;
    inputs[7 + 4 * i] = d.w;
  }
  float hidden1[kHidden];
  for (int i = 0; i != kHidden; i++) {
    float sum = kB1[i];
    for (int k = 0; k != kNumInputs; k++) {
      sum += kW1[i * kNumInputs + k] * inputs[k];
    }
    hidden1[i] = max(sum, 0.0);
  }
  float result = kB3;
  for (int i = 0; i != kHidden; i++) {
    float sum = kB2[i];
    for (int k = 0; k != kHidden; k++) {
      sum += kW2[i * kHidden + k] * hidden1[k];
    }
    result += kW3[i] * max(sum, 0.0);
  }
  return max(result, 0.0) * min(fade, 1.0);
}
)";

  // every cloud of the file calibrates the int8 network; only the first `numClouds` are rendered
  for (uint32_t index = 0; index != header.numClouds; index++) {
    const uint8_t* infoBytes = take(4 * sizeof(uint32_t));
    if (!infoBytes) {
      return false;
    }
    uint32_t info[4];
    memcpy(info, infoBytes, sizeof(info));
    const uint32_t lx = info[0];
    const uint32_t ly = info[1];
    const uint32_t lz = info[2];
    const size_t numCells = size_t(lx) * ly * lz;
    const uint8_t* bits = take((numCells + 7) / 8);
    const uint8_t* numNodesBytes = take(sizeof(uint32_t));
    if (!bits || !numNodesBytes) {
      return false;
    }
    auto hasLeaf = [&](int32_t x, int32_t y, int32_t z) -> bool {
      const bool isOutside = x < 0 || y < 0 || z < 0 || x >= (int32_t)lx || y >= (int32_t)ly || z >= (int32_t)lz;
      if (isOutside) {
        return false;
      }
      const size_t cell = x + size_t(lx) * (y + size_t(ly) * z);
      return (bits[cell / 8] >> (cell % 8)) & 1;
    };
    uint32_t numNodes = 0;
    memcpy(&numNodes, numNodesBytes, sizeof(numNodes));
    const uint8_t* nodes = take(size_t(numNodes) * 4);
    if (!nodes) {
      return false;
    }
    const uint32_t gx = lx + 1;
    const uint32_t gy = ly + 1;
    const uint32_t gz = lz + 1;
    std::vector<uint8_t> latents(size_t(gx) * gy * gz * 4, 0);
    uint32_t node = 0;
    for (int32_t z = 0; z != (int32_t)gz; z++) {
      for (int32_t y = 0; y != (int32_t)gy; y++) {
        for (int32_t x = 0; x != (int32_t)gx; x++) {
          const bool isUsed = hasLeaf(x, y, z) || hasLeaf(x - 1, y, z) || hasLeaf(x, y - 1, z) || hasLeaf(x - 1, y - 1, z) ||
                              hasLeaf(x, y, z - 1) || hasLeaf(x - 1, y, z - 1) || hasLeaf(x, y - 1, z - 1) || hasLeaf(x - 1, y - 1, z - 1);
          if (isUsed && node != numNodes) {
            memcpy(&latents[(x + size_t(gx) * (y + size_t(gy) * z)) * 4], nodes + size_t(node) * 4, 4);
            node++;
          }
        }
      }
    }
    if (node != numNodes) {
      return false;
    }
    std::vector<uint32_t> leafCoords;
    for (int32_t z = 0; z != (int32_t)lz; z++) {
      for (int32_t y = 0; y != (int32_t)ly; y++) {
        for (int32_t x = 0; x != (int32_t)lx; x++) {
          if (hasLeaf(x, y, z)) {
            leafCoords.push_back(uint32_t(x) | uint32_t(y) << 10 | uint32_t(z) << 20);
          }
        }
      }
    }
    if (index >= numClouds) {
      outModel.network.clouds.push_back({.gx = gx, .gy = gy, .gz = gz, .latents = std::move(latents), .leaves = std::move(leafCoords)});
      continue;
    }
    Cloud& cloud = outClouds[index];
    cloud.firstLeaf = uint32_t(outModel.leafList.size() / 2);
    std::vector<uint8_t> leaves(size_t(lx + 2) * (ly + 2) * (lz + 2), 0);
    std::vector<float> majorant(numCells, 0.0f);
    for (int32_t z = 0; z != (int32_t)lz; z++) {
      for (int32_t y = 0; y != (int32_t)ly; y++) {
        for (int32_t x = 0; x != (int32_t)lx; x++) {
          bool isNear = hasLeaf(x, y, z);
          for (int32_t n = 0; isDecodedToVoxels && !isNear && n != 27; n++) {
            isNear = hasLeaf(x + n % 3 - 1, y + n / 3 % 3 - 1, z + n / 9 - 1);
          }
          majorant[x + size_t(lx) * (y + size_t(ly) * z)] = isNear ? 1.0f : 0.0f;
          leaves[(x + 1) + size_t(lx + 2) * ((y + 1) + size_t(ly + 2) * (z + 1))] = hasLeaf(x, y, z) ? 255 : 0;
        }
      }
    }
    for (const uint32_t leaf : isDecodedToVoxels ? leafCoords : std::vector<uint32_t>()) {
      outModel.leafList.push_back(index);
      outModel.leafList.push_back(leaf);
    }
    cloud.dims = {lx * kLeafSize, ly * kLeafSize, lz * kLeafSize};
    cloud.numLeaves = info[3];
    cloud.latentLo = vec4(latentLo[0], latentLo[1], latentLo[2], latentLo[3]);
    cloud.latentRange = vec4(latentRange[0], latentRange[1], latentRange[2], latentRange[3]);
    if (isDecodedToVoxels) {
      cloud.texDensity = createDecodedTexture(ctx, cloud.dims, kMaxLod);
    }
    cloud.latentSize = vec4(gx, gy, gz, 0.0f);
    cloud.texLatent = ctx->createTexture({
        .type = lvk::TextureType_3D,
        .format = lvk::Format_RGBA_UN8,
        .dimensions = {gx, gy, gz},
        .usage = lvk::TextureUsageBits_Sampled,
        .data = latents.data(),
        .debugName = "Texture: cloud latents",
    });
    cloud.texMajorant = ctx->createTexture({
        .type = lvk::TextureType_3D,
        .format = lvk::Format_R_F32,
        .dimensions = {lx, ly, lz},
        .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
        .data = majorant.data(),
        .debugName = "Texture: cloud majorant",
    });
    cloud.texLeaves = ctx->createTexture({
        .type = lvk::TextureType_3D,
        .format = lvk::Format_R_UN8,
        .dimensions = {lx + 2, ly + 2, lz + 2},
        .usage = lvk::TextureUsageBits_Sampled,
        .data = leaves.data(),
        .debugName = "Texture: cloud leaves",
    });
    outModel.textureSize += latents.size() + majorant.size() * sizeof(float) + leaves.size();
    createLightTextures(ctx, lightScale, cloud);
    outModel.network.clouds.push_back({.gx = gx, .gy = gy, .gz = gz, .latents = std::move(latents), .leaves = std::move(leafCoords)});
  }
  return true;
}

// the int8 network of the decoders, made out of the float one at start-up as TOSA runs it: input ranges folded into the first
// layer, activation ranges calibrated on the voxels of every cloud at every level of detail (the 99.99th percentile of the
// hidden layers, the largest output), a few epochs of quantization-aware fine-tuning (fake-quantized weights, biases and
// activations, gradients passed straight through the rounding) and per-channel int8 weights with TOSA `scale32` RESCALEs
enum {
  kCalibrationSamples = 25000, // per cloud and level of detail
  kCalibrationLimitsSamples = 250000, // the percentiles of the hidden layers come from the first ones
  kQatEpochs = 12,
  kQatBatch = 16384,
  kQatChunks = 64, // per batch; the gradients sum over them in order, so that any number of threads gets the same network
  kQatCheckSamples = 100000,
  kMlpMagic = 0x51504C4D, // 'MLPQ', as `lvk::parseMlp()` reads it
  kMlpZeroPoint = -128,
  kInt8CacheMagic = 0x51564B4C, // 'LKVQ'
  kInt8CacheVersion = 1,
};

const float kQatLearningRate = 2e-4f;
const float kCalibrationPercentile = 0.9999f;

struct Pcg {
  uint64_t state = 0;
  uint32_t next() {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    const uint32_t xorShifted = uint32_t(((state >> 18u) ^ state) >> 27u);
    const uint32_t rotation = uint32_t(state >> 59u);
    return (xorShifted >> rotation) | (xorShifted << ((32u - rotation) & 31u));
  }
  // uniform in [0, n)
  uint32_t below(uint32_t n) {
    return uint32_t((uint64_t(next()) * n) >> 32);
  }
};

// runs `job(i)` for every i in [0, count) on every hardware thread
template<typename Job>
void parallelFor(uint32_t count, const Job& job) {
  const uint32_t numThreads = std::max(1u, std::min(count, std::thread::hardware_concurrency()));
  std::atomic<uint32_t> nextJob = 0;
  std::vector<std::thread> threads;
  for (uint32_t t = 0; t != numThreads; t++) {
    threads.emplace_back([&nextJob, count, &job]() {
      for (uint32_t i = nextJob++; i < count; i = nextJob++) {
        job(i);
      }
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
}

// `textureLod()` of a latent grid with a linear clamped sampler, `p` in nodes (a node every leaf corner)
void sampleLatents(const NeuralNetwork::CloudData& cloud, const vec3& p, float out[4]) {
  const glm::ivec3 size = glm::ivec3(cloud.gx, cloud.gy, cloud.gz);
  const glm::ivec3 i0 = glm::clamp(glm::ivec3(glm::floor(p)), glm::ivec3(0), size - 2);
  const vec3 f = glm::clamp(p - vec3(i0), vec3(0.0f), vec3(1.0f));
  for (uint32_t c = 0; c != 4; c++) {
    out[c] = 0.0f;
  }
  for (uint32_t n = 0; n != 8; n++) {
    const glm::ivec3 corner = i0 + glm::ivec3(n & 1, (n >> 1) & 1, n >> 2);
    const float weight = ((n & 1) ? f.x : 1.0f - f.x) * (((n >> 1) & 1) ? f.y : 1.0f - f.y) * ((n >> 2) ? f.z : 1.0f - f.z);
    const uint8_t* texel = &cloud.latents[(corner.x + size_t(size.x) * (corner.y + size_t(size.y) * corner.z)) * 4];
    for (uint32_t c = 0; c != 4; c++) {
      out[c] += weight * float(texel[c]) / 255.0f;
    }
  }
}

// a mip level of the tiling detail texture, texel i centred on i
void sampleDetailLevel(const NeuralNetwork& network, uint32_t level, const vec3& t, float out[4]) {
  size_t offset = 0;
  for (uint32_t l = 0; l != level; l++) {
    const size_t size = network.detailSize >> l;
    offset += size * size * size * 4;
  }
  const int32_t size = int32_t(network.detailSize >> level);
  const vec3 wrapped = t - glm::floor(t / float(size)) * float(size);
  const glm::ivec3 i0 = glm::min(glm::ivec3(glm::floor(wrapped)), glm::ivec3(size - 1));
  const vec3 f = wrapped - vec3(i0);
  for (uint32_t c = 0; c != 4; c++) {
    out[c] = 0.0f;
  }
  for (uint32_t n = 0; n != 8; n++) {
    const glm::ivec3 corner = (i0 + glm::ivec3(n & 1, (n >> 1) & 1, n >> 2)) % size;
    const float weight = ((n & 1) ? f.x : 1.0f - f.x) * (((n >> 1) & 1) ? f.y : 1.0f - f.y) * ((n >> 2) ? f.z : 1.0f - f.z);
    const uint8_t* texel = &network.detail[offset + (corner.x + size_t(size) * (corner.y + size_t(size) * corner.z)) * 4];
    for (uint32_t c = 0; c != 4; c++) {
      out[c] += weight * float(texel[c]) / 255.0f;
    }
  }
}

// `textureLod()` of the detail texture with a repeating trilinear sampler, `u` in texels
void sampleDetail(const NeuralNetwork& network, const vec3& u, float lod, float out[4]) {
  const float clampedLod = std::clamp(lod, 0.0f, float(network.numDetailLevels - 1));
  const uint32_t level = uint32_t(clampedLod);
  const float fraction = clampedLod - float(level);
  sampleDetailLevel(network, level, (u + 0.5f) / float(1u << level) - 0.5f, out);
  if (fraction < 1e-6f) {
    return;
  }
  float next[4] = {};
  sampleDetailLevel(network, level + 1, (u + 0.5f) / float(1u << (level + 1)) - 0.5f, next);
  for (uint32_t c = 0; c != 4; c++) {
    out[c] += (next[c] - out[c]) * fraction;
  }
}

// the network inputs at voxel `p` (in voxels of level 0) of a cloud decoded at `lod`, as `decodeFeatures()` of the shaders
// samples them: the latents, then the detail of every period, all in [0, 1]
void getCalibrationInputs(const NeuralNetwork& network, const NeuralNetwork::CloudData& cloud, const vec3& p, float lod, float* out) {
  sampleLatents(cloud, p / float(kLeafSize), out);
  const vec3 z = vec3(network.inputLo[0], network.inputLo[1], network.inputLo[2]) +
                 vec3(network.inputRange[0], network.inputRange[1], network.inputRange[2]) * vec3(out[0], out[1], out[2]);
  const vec3 x = p + 0.5f + glm::tanh(z) * network.warp;
  for (uint32_t i = 0; i != network.periods.size(); i++) {
    const float* r = &network.rotations[9 * i];
    const vec3 rotated =
        vec3(x.x * r[0] + x.y * r[3] + x.z * r[6], x.x * r[1] + x.y * r[4] + x.z * r[7], x.x * r[2] + x.y * r[5] + x.z * r[8]);
    const float period = network.periods[i];
    sampleDetail(network, rotated / period + 7.3f * float(i), lod - log2f(period), out + 4 + 4 * i);
  }
}

// a ReLU layer, out x in weights, row-major
struct DenseLayer {
  uint32_t numInputs = 0;
  uint32_t numOutputs = 0;
  std::vector<float> weights;
  std::vector<float> biases;
};

// what the int8 network computes in float: weights rounded to their per-channel scale, biases to the scale of their
// accumulator, outputs to `limit / 255` steps in [0, limit] (which is the ReLU too)
struct FakeQuantizedLayer {
  std::vector<float> weights;
  std::vector<float> biases;
  float outputStep = 0.0f;
};

float getWeightScale(const DenseLayer& layer, uint32_t o) {
  float maxWeight = 0.0f;
  for (uint32_t i = 0; i != layer.numInputs; i++) {
    maxWeight = std::max(maxWeight, fabsf(layer.weights[size_t(o) * layer.numInputs + i]));
  }
  return std::max(maxWeight, 1e-6f) / 127.0f;
}

FakeQuantizedLayer fakeQuantize(const DenseLayer& layer, float inputStep, float limit) {
  FakeQuantizedLayer out = {
      .weights = std::vector<float>(layer.weights.size()),
      .biases = std::vector<float>(layer.numOutputs),
      .outputStep = limit / 255.0f,
  };
  for (uint32_t o = 0; o != layer.numOutputs; o++) {
    const float scale = getWeightScale(layer, o);
    for (uint32_t i = 0; i != layer.numInputs; i++) {
      const size_t at = size_t(o) * layer.numInputs + i;
      out.weights[at] = nearbyintf(layer.weights[at] / scale) * scale;
    }
    const float biasScale = inputStep * scale;
    out.biases[o] = nearbyintf(layer.biases[o] / biasScale) * biasScale;
  }
  return out;
}

// TOSA's `scale32`: `scale = multiplier * 2^-shift`, the multiplier in [2^30, 2^31)
void quantizeMultiplier(double scale, int32_t& outMultiplier, int8_t& outShift) {
  int exponent = 0;
  const double mantissa = frexp(scale, &exponent);
  int64_t multiplier = (int64_t)nearbyint(mantissa * double(1ll << 31));
  int32_t shift = 31 - exponent;
  if (multiplier == (1ll << 31)) {
    multiplier /= 2;
    shift--;
  }
  outMultiplier = (int32_t)multiplier;
  outShift = (int8_t)std::clamp(shift, 2, 62);
}

// a blob `lvk::parseMlp()` reads: int8 weights, int32 biases, per-channel RESCALEs, every zero point -128
std::vector<uint8_t> quantizeLayers(const std::vector<DenseLayer>& layers, const float* limits) {
  std::vector<uint32_t> header = {kMlpMagic, layers.front().numInputs, (uint32_t)layers.size(), uint32_t(kMlpZeroPoint)};
  for (const DenseLayer& layer : layers) {
    header.insert(header.end(), {layer.numOutputs, lvk::MlpActivation_ReLU, uint32_t(kMlpZeroPoint)});
  }
  std::vector<uint8_t> blob((const uint8_t*)header.data(), (const uint8_t*)(header.data() + header.size()));
  auto append = [&blob](const void* data, size_t size) {
    blob.insert(blob.end(), (const uint8_t*)data, (const uint8_t*)data + size);
  };
  double inputScale = 1.0 / 255.0;
  for (size_t l = 0; l != layers.size(); l++) {
    const DenseLayer& layer = layers[l];
    const double outputScale = double(limits[l]) / 255.0;
    std::vector<int8_t> weights(layer.weights.size());
    std::vector<int32_t> biases(layer.numOutputs);
    std::vector<int32_t> multipliers(layer.numOutputs);
    std::vector<int8_t> shifts(layer.numOutputs);
    for (uint32_t o = 0; o != layer.numOutputs; o++) {
      const float scale = getWeightScale(layer, o);
      for (uint32_t i = 0; i != layer.numInputs; i++) {
        const size_t at = size_t(o) * layer.numInputs + i;
        weights[at] = (int8_t)std::clamp(nearbyintf(layer.weights[at] / scale), -127.0f, 127.0f);
      }
      biases[o] = (int32_t)nearbyint(double(layer.biases[o]) / (inputScale * double(scale)));
      quantizeMultiplier(inputScale * double(scale) / outputScale, multipliers[o], shifts[o]);
    }
    append(weights.data(), weights.size());
    append(biases.data(), biases.size() * sizeof(int32_t));
    append(multipliers.data(), multipliers.size() * sizeof(int32_t));
    append(shifts.data(), shifts.size());
    inputScale = outputScale;
  }
  return blob;
}

// the integer network as the decoders run it, its output dequantized to [0, limit]
float runMlpInt8(const lvk::Mlp& mlp, const float* inputs, float limit) {
  int32_t values[64] = {};
  int32_t next[64] = {};
  for (uint32_t i = 0; i != mlp.numInputs; i++) {
    values[i] = std::clamp(int32_t(nearbyintf(inputs[i] * 255.0f)) + mlp.inputZeroPoint, -128, 127);
  }
  int32_t inputZeroPoint = mlp.inputZeroPoint;
  for (uint32_t l = 0; l != mlp.numLayers; l++) {
    const lvk::MlpLayer& layer = mlp.layers[l];
    for (uint32_t o = 0; o != layer.numOutputs; o++) {
      int64_t acc = layer.biases[o];
      for (uint32_t i = 0; i != layer.numInputs; i++) {
        acc += int64_t(values[i] - inputZeroPoint) * layer.weights[size_t(o) * layer.numInputs + i];
      }
      const int64_t scaled = (acc * layer.multipliers[o] + (int64_t(1) << (layer.shifts[o] - 1))) >> layer.shifts[o];
      next[o] = (int32_t)std::clamp(scaled + layer.outputZeroPoint, int64_t(-128), int64_t(127));
    }
    memcpy(values, next, sizeof(values));
    inputZeroPoint = layer.outputZeroPoint;
  }
  return float(values[0] - inputZeroPoint) / 255.0f * limit;
}

// linear interpolation between the closest ranks, as `torch.quantile()`
float getPercentile(std::vector<float>& values, float percentile) {
  const double position = double(percentile) * double(values.size() - 1);
  const size_t below = size_t(position);
  std::nth_element(values.begin(), values.begin() + below, values.end());
  const float lower = values[below];
  const float upper = below + 1 < values.size() ? *std::min_element(values.begin() + below + 1, values.end()) : lower;
  return lower + (upper - lower) * float(position - double(below));
}

// the int8 network of `network` as an `MLPQ` blob, and the density its largest output stands for
std::vector<uint8_t> quantizeNeuralNetwork(const NeuralNetwork& network,
                                           float& outOutputLimit,
                                           const std::vector<uint8_t>& shippedBlob,
                                           float shippedLimit) {
  const double startTime = glfwGetTime();
  const uint32_t numInputs = network.numInputs;
  const uint32_t numHidden = network.numHidden;
  const uint32_t numClouds = (uint32_t)network.clouds.size();

  // the calibration set: random voxels of random leaves of every cloud at every level of detail, as `export_nvdb.py` drew them
  const uint32_t numSamples = numClouds * (kMaxLod + 1) * kCalibrationSamples;
  std::vector<float> inputs(size_t(numSamples) * numInputs);
  parallelFor(numClouds * (kMaxLod + 1), [&](uint32_t job) {
    const NeuralNetwork::CloudData& cloud = network.clouds[job / (kMaxLod + 1)];
    const uint32_t lod = job % (kMaxLod + 1);
    const uint32_t n = kLeafSize >> lod;
    Pcg rng = {.state = 0x9E3779B97F4A7C15ull * (job + 1)};
    for (uint32_t s = 0; s != kCalibrationSamples; s++) {
      const uint32_t leaf = cloud.leaves[rng.below((uint32_t)cloud.leaves.size())];
      const glm::ivec3 voxel = glm::ivec3(leaf & 1023, (leaf >> 10) & 1023, leaf >> 20) * int32_t(n) +
                          glm::ivec3(rng.below(n), rng.below(n), rng.below(n));
      const vec3 p = (vec3(voxel) + 0.5f) * float(1u << lod) - 0.5f;
      getCalibrationInputs(network, cloud, p, float(lod), &inputs[(size_t(job) * kCalibrationSamples + s) * numInputs]);
    }
  });

  // the input ranges folded into the first layer: the network takes the 8-bit textures as they are sampled, in [0, 1]
  DenseLayer layers[3] = {
      {.numInputs = numInputs, .numOutputs = numHidden, .weights = network.w1, .biases = network.b1},
      {.numInputs = numHidden, .numOutputs = numHidden, .weights = network.w2, .biases = network.b2},
      {.numInputs = numHidden, .numOutputs = 1, .weights = network.w3, .biases = network.b3},
  };
  for (uint32_t o = 0; o != numHidden; o++) {
    for (uint32_t i = 0; i != numInputs; i++) {
      float& weight = layers[0].weights[size_t(o) * numInputs + i];
      layers[0].biases[o] += weight * network.inputLo[i];
      weight *= network.inputRange[i];
    }
  }

  // the float network's targets and activations, which set the ranges of the int8 ones
  std::vector<float> targets(numSamples);
  std::vector<float> hidden1(size_t(std::min<uint32_t>(numSamples, kCalibrationLimitsSamples)) * numHidden);
  std::vector<float> hidden2(hidden1.size());
  parallelFor(numSamples / kCalibrationSamples, [&](uint32_t job) {
    float h1[64] = {};
    float h2[64] = {};
    for (uint32_t s = job * kCalibrationSamples; s != (job + 1) * kCalibrationSamples; s++) {
      const float* x = &inputs[size_t(s) * numInputs];
      for (uint32_t o = 0; o != numHidden; o++) {
        float sum = layers[0].biases[o];
        for (uint32_t i = 0; i != numInputs; i++) {
          sum += layers[0].weights[size_t(o) * numInputs + i] * x[i];
        }
        h1[o] = std::max(sum, 0.0f);
      }
      float output = layers[2].biases[0];
      for (uint32_t o = 0; o != numHidden; o++) {
        float sum = layers[1].biases[o];
        for (uint32_t i = 0; i != numHidden; i++) {
          sum += layers[1].weights[size_t(o) * numHidden + i] * h1[i];
        }
        h2[o] = std::max(sum, 0.0f);
        output += layers[2].weights[o] * h2[o];
      }
      targets[s] = std::max(output, 0.0f);
      if (s < kCalibrationLimitsSamples) {
        memcpy(&hidden1[size_t(s) * numHidden], h1, numHidden * sizeof(float));
        memcpy(&hidden2[size_t(s) * numHidden], h2, numHidden * sizeof(float));
      }
    }
  });
  const float limits[3] = {
      getPercentile(hidden1, kCalibrationPercentile),
      getPercentile(hidden2, kCalibrationPercentile),
      *std::max_element(targets.begin(), targets.end()),
  };

  // quantization-aware fine-tuning: Adam on the MSE of the fake-quantized network against the float one
  std::vector<float*> parameters;
  std::vector<size_t> parameterSizes;
  for (DenseLayer& layer : layers) {
    parameters.insert(parameters.end(), {layer.weights.data(), layer.biases.data()});
    parameterSizes.insert(parameterSizes.end(), {layer.weights.size(), layer.biases.size()});
  }
  size_t numParameters = 0;
  for (const size_t size : parameterSizes) {
    numParameters += size;
  }
  std::vector<float> adamM(numParameters, 0.0f);
  std::vector<float> adamV(numParameters, 0.0f);
  std::vector<float> chunkGradients(size_t(kQatChunks) * numParameters);
  std::vector<uint32_t> order(numSamples);
  for (uint32_t i = 0; i != numSamples; i++) {
    order[i] = i;
  }
  Pcg rng = {.state = 0x5851F42D4C957F2Dull};
  uint32_t step = 0;
  for (uint32_t epoch = 0; epoch != kQatEpochs; epoch++) {
    for (uint32_t i = numSamples - 1; i; i--) {
      std::swap(order[i], order[rng.below(i + 1)]);
    }
    for (uint32_t first = 0; first < numSamples; first += kQatBatch) {
      const uint32_t batch = std::min<uint32_t>(kQatBatch, numSamples - first);
      const FakeQuantizedLayer q[3] = {
          fakeQuantize(layers[0], 1.0f / 255.0f, limits[0]),
          fakeQuantize(layers[1], limits[0] / 255.0f, limits[1]),
          fakeQuantize(layers[2], limits[1] / 255.0f, limits[2]),
      };
      parallelFor(kQatChunks, [&](uint32_t chunk) {
        float* gradient = &chunkGradients[size_t(chunk) * numParameters];
        std::fill(gradient, gradient + numParameters, 0.0f);
        float* gw1 = gradient;
        float* gb1 = gw1 + layers[0].weights.size();
        float* gw2 = gb1 + numHidden;
        float* gb2 = gw2 + layers[1].weights.size();
        float* gw3 = gb2 + numHidden;
        float* gb3 = gw3 + numHidden;
        // the output of a fake-quantized layer and whether the gradient passes its clamp to [0, 255] steps
        auto activate = [](float sum, float step, bool& outPasses) -> float {
          const float steps = nearbyintf(sum / step);
          outPasses = steps >= 0.0f && steps <= 255.0f;
          return std::clamp(steps, 0.0f, 255.0f) * step;
        };
        for (uint32_t b = batch * chunk / kQatChunks; b != batch * (chunk + 1) / kQatChunks; b++) {
          const uint32_t s = order[first + b];
          float x[64] = {};
          float a1[64] = {};
          float a2[64] = {};
          bool pass1[64] = {};
          bool pass2[64] = {};
          for (uint32_t i = 0; i != numInputs; i++) {
            x[i] = nearbyintf(std::clamp(inputs[size_t(s) * numInputs + i], 0.0f, 1.0f) * 255.0f) / 255.0f;
          }
          for (uint32_t o = 0; o != numHidden; o++) {
            float sum = q[0].biases[o];
            for (uint32_t i = 0; i != numInputs; i++) {
              sum += q[0].weights[size_t(o) * numInputs + i] * x[i];
            }
            a1[o] = activate(sum, q[0].outputStep, pass1[o]);
          }
          float sum3 = q[2].biases[0];
          for (uint32_t o = 0; o != numHidden; o++) {
            float sum = q[1].biases[o];
            for (uint32_t i = 0; i != numHidden; i++) {
              sum += q[1].weights[size_t(o) * numHidden + i] * a1[i];
            }
            a2[o] = activate(sum, q[1].outputStep, pass2[o]);
            sum3 += q[2].weights[o] * a2[o];
          }
          bool pass3 = false;
          const float output = activate(sum3, q[2].outputStep, pass3);
          const float g3 = pass3 ? 2.0f * (output - targets[s]) / float(batch) : 0.0f;
          if (!g3) {
            continue;
          }
          gb3[0] += g3;
          float g2[64] = {};
          for (uint32_t o = 0; o != numHidden; o++) {
            gw3[o] += g3 * a2[o];
            g2[o] = pass2[o] ? g3 * q[2].weights[o] : 0.0f;
          }
          float g1[64] = {};
          for (uint32_t o = 0; o != numHidden; o++) {
            if (!g2[o]) {
              continue;
            }
            gb2[o] += g2[o];
            for (uint32_t i = 0; i != numHidden; i++) {
              gw2[size_t(o) * numHidden + i] += g2[o] * a1[i];
              g1[i] += g2[o] * q[1].weights[size_t(o) * numHidden + i];
            }
          }
          for (uint32_t o = 0; o != numHidden; o++) {
            if (!pass1[o] || !g1[o]) {
              continue;
            }
            gb1[o] += g1[o];
            for (uint32_t i = 0; i != numInputs; i++) {
              gw1[size_t(o) * numInputs + i] += g1[o] * x[i];
            }
          }
        }
      });
      step++;
      const float correction1 = 1.0f - powf(0.9f, float(step));
      const float correction2 = 1.0f - powf(0.999f, float(step));
      size_t at = 0;
      for (size_t p = 0; p != parameters.size(); p++) {
        for (size_t i = 0; i != parameterSizes[p]; i++, at++) {
          float gradient = 0.0f;
          for (uint32_t chunk = 0; chunk != kQatChunks; chunk++) {
            gradient += chunkGradients[size_t(chunk) * numParameters + at];
          }
          adamM[at] = 0.9f * adamM[at] + 0.1f * gradient;
          adamV[at] = 0.999f * adamV[at] + 0.001f * gradient * gradient;
          parameters[p][i] -= kQatLearningRate * (adamM[at] / correction1) / (sqrtf(adamV[at] / correction2) + 1e-8f);
        }
      }
    }
  }

  const std::vector<DenseLayer> trained = {layers[0], layers[1], layers[2]};
  std::vector<uint8_t> blob = quantizeLayers(trained, limits);
  outOutputLimit = limits[2];

  // how close the integer network is to the float one, and the int8 network a version 2 file came with
  auto getError = [&](const std::vector<uint8_t>& mlpBlob, float limit) -> double {
    lvk::Mlp mlp;
    if (!lvk::parseMlp(mlpBlob.data(), mlpBlob.size(), mlp) || mlp.numInputs != numInputs) {
      return -1.0;
    }
    const uint32_t numChecked = std::min<uint32_t>(numSamples, kQatCheckSamples);
    double sum = 0.0;
    for (uint32_t i = 0; i != numChecked; i++) {
      const uint32_t s = uint32_t(uint64_t(i) * numSamples / numChecked);
      const double error = double(runMlpInt8(mlp, &inputs[size_t(s) * numInputs], limit)) - double(targets[s]);
      sum += error * error;
    }
    return sqrt(sum / numChecked);
  };
  const double error = getError(blob, limits[2]);
  const double shippedError = shippedBlob.empty() ? -1.0 : getError(shippedBlob, shippedLimit);
  LLOGL("Neural clouds: int8 network quantized in %.1f s (limits %.3f, %.3f, %.3f), RMSE against the float network %.5f",
        glfwGetTime() - startTime,
        limits[0],
        limits[1],
        limits[2],
        error);
  if (shippedError >= 0.0) {
    LLOGL(" (the file's own int8 network: %.5f)", shippedError);
  }
  LLOGL("\n");
  return blob;
}

uint64_t hashBytes(uint64_t hash, const void* data, size_t size) {
  for (size_t i = 0; i != size; i++) {
    hash = (hash ^ ((const uint8_t*)data)[i]) * 1099511628211ull;
  }
  return hash;
}

// the int8 network of the model file: from the cache next to the content when it was made out of the same file, otherwise
// quantized again and cached
bool loadQuantizedNetwork(const std::string& cachePath, const std::vector<uint8_t>& modelFile, bool isRequantized, NeuralModel& model) {
  struct CacheHeader {
    uint32_t magic;
    uint32_t version;
    uint64_t key;
    float outputLimit;
    uint32_t blobSize;
  };
  const uint64_t key = hashBytes(14695981039346656037ull, modelFile.data(), modelFile.size());
  if (FILE* file = isRequantized ? nullptr : fopen(cachePath.c_str(), "rb")) {
    CacheHeader header = {};
    std::vector<uint8_t> blob;
    const bool isHeaderValid = fread(&header, sizeof(header), 1, file) == 1 && header.magic == kInt8CacheMagic &&
                               header.version == kInt8CacheVersion && header.key == key && header.blobSize;
    if (isHeaderValid) {
      blob.resize(header.blobSize);
    }
    const bool isValid = isHeaderValid && fread(blob.data(), blob.size(), 1, file) == 1;
    fclose(file);
    if (isValid) {
      model.mlpBlob = std::move(blob);
      model.outputLimit = header.outputLimit;
      LLOGL("Neural clouds: the int8 network from `%s`\n", cachePath.c_str());
      return lvk::parseMlp(model.mlpBlob.data(), model.mlpBlob.size(), model.mlp);
    }
  }
  LLOGL("Neural clouds: quantizing the network (once; `--requantize` does it again)...\n");
  model.mlpBlob = quantizeNeuralNetwork(model.network, model.outputLimit, model.shippedMlpBlob, model.shippedOutputLimit);
  if (!lvk::parseMlp(model.mlpBlob.data(), model.mlpBlob.size(), model.mlp)) {
    return false;
  }
  FILE* file = fopen(cachePath.c_str(), "wb");
  if (!file) {
    LLOGW("Cannot write `%s`\n", cachePath.c_str());
    return true;
  }
  const CacheHeader header = {
      .magic = kInt8CacheMagic,
      .version = kInt8CacheVersion,
      .key = key,
      .outputLimit = model.outputLimit,
      .blobSize = (uint32_t)model.mlpBlob.size(),
  };
  const bool isWritten = fwrite(&header, sizeof(header), 1, file) == 1 && fwrite(model.mlpBlob.data(), model.mlpBlob.size(), 1, file) == 1;
  fclose(file);
  if (!isWritten) {
    LLOGW("Cannot write `%s`\n", cachePath.c_str());
    remove(cachePath.c_str());
  }
  return true;
}

bool loadCloud(const VulkanApp& app, lvk::IContext* ctx, const std::string& folder, uint32_t index, uint32_t lightScale, Cloud& outCloud) {
  char fileName[32];
  snprintf(fileName, sizeof(fileName), "/cloud_%02u.leaves", index + 1);
  const std::vector<uint8_t> file = app.loadFile((folder + fileName).c_str());
  struct Header {
    uint32_t magic;
    uint32_t version;
    uint32_t dimsLeaves[3];
    uint32_t numLeaves;
  };
  if (file.size() < sizeof(Header)) {
    return false;
  }
  Header header;
  memcpy(&header, file.data(), sizeof(header));
  const size_t leafBytes = 3 * sizeof(int32_t) + kLeafVoxels * sizeof(uint16_t);
  const bool isValid =
      header.magic == kLeavesMagic && header.version == kLeavesVersion && file.size() == sizeof(Header) + header.numLeaves * leafBytes;
  if (!isValid) {
    return false;
  }
  const int32_t* coords = (const int32_t*)(file.data() + sizeof(Header));
  const uint16_t* values = (const uint16_t*)(file.data() + sizeof(Header) + header.numLeaves * 3 * sizeof(int32_t));
  const uint32_t lx = header.dimsLeaves[0];
  const uint32_t ly = header.dimsLeaves[1];
  const uint32_t lz = header.dimsLeaves[2];
  const lvk::Dimensions dims = {lx * kLeafSize, ly * kLeafSize, lz * kLeafSize};
  std::vector<uint16_t> density(size_t(dims.width) * dims.height * dims.depth, 0);
  std::vector<float> leafMax(size_t(lx) * ly * lz, 0.0f);
  for (uint32_t leaf = 0; leaf != header.numLeaves; leaf++) {
    const int32_t* c = coords + 3 * leaf;
    const uint16_t* v = values + size_t(leaf) * kLeafVoxels;
    float maxValue = 0.0f;
    for (uint32_t x = 0; x != kLeafSize; x++) {
      for (uint32_t y = 0; y != kLeafSize; y++) {
        for (uint32_t z = 0; z != kLeafSize; z++) {
          const uint16_t value = v[(x * kLeafSize + y) * kLeafSize + z];
          density[(c[0] * kLeafSize + x) + size_t(dims.width) * ((c[1] * kLeafSize + y) + size_t(dims.height) * (c[2] * kLeafSize + z))] =
              value;
          maxValue = std::max(maxValue, glm::unpackHalf1x16(value));
        }
      }
    }
    leafMax[c[0] + size_t(lx) * (c[1] + size_t(ly) * c[2])] = maxValue;
  }
  std::vector<float> majorant(leafMax.size(), 0.0f);
  for (int32_t z = 0; z != (int32_t)lz; z++) {
    for (int32_t y = 0; y != (int32_t)ly; y++) {
      for (int32_t x = 0; x != (int32_t)lx; x++) {
        float maxValue = 0.0f;
        for (int32_t dz = std::max(z - 1, 0); dz <= std::min(z + 1, (int32_t)lz - 1); dz++) {
          for (int32_t dy = std::max(y - 1, 0); dy <= std::min(y + 1, (int32_t)ly - 1); dy++) {
            for (int32_t dx = std::max(x - 1, 0); dx <= std::min(x + 1, (int32_t)lx - 1); dx++) {
              maxValue = std::max(maxValue, leafMax[dx + size_t(lx) * (dy + size_t(ly) * dz)]);
            }
          }
        }
        majorant[x + size_t(lx) * (y + size_t(ly) * z)] = maxValue;
      }
    }
  }
  outCloud.dims = dims;
  outCloud.numLeaves = header.numLeaves;
  outCloud.texDensity = ctx->createTexture({
      .type = lvk::TextureType_3D,
      .format = lvk::Format_R_F16,
      .dimensions = dims,
      .usage = lvk::TextureUsageBits_Sampled,
      .data = density.data(),
      .debugName = "Texture: cloud density",
  });
  const lvk::Dimensions coarseDims = {dims.width / kCoarseScale, dims.height / kCoarseScale, dims.depth / kCoarseScale};
  std::vector<uint16_t> coarse(size_t(coarseDims.width) * coarseDims.height * coarseDims.depth, 0);
  for (uint32_t z = 0; z != coarseDims.depth; z++) {
    for (uint32_t y = 0; y != coarseDims.height; y++) {
      for (uint32_t x = 0; x != coarseDims.width; x++) {
        float sum = 0.0f;
        for (uint32_t i = 0; i != kCoarseScale * kCoarseScale * kCoarseScale; i++) {
          const uint32_t vx = x * kCoarseScale + i % kCoarseScale;
          const uint32_t vy = y * kCoarseScale + (i / kCoarseScale) % kCoarseScale;
          const uint32_t vz = z * kCoarseScale + i / (kCoarseScale * kCoarseScale);
          sum += glm::unpackHalf1x16(density[vx + size_t(dims.width) * (vy + size_t(dims.height) * vz)]);
        }
        coarse[x + size_t(coarseDims.width) * (y + size_t(coarseDims.height) * z)] =
            glm::packHalf1x16(sum / float(kCoarseScale * kCoarseScale * kCoarseScale));
      }
    }
  }
  outCloud.texCoarse = ctx->createTexture({
      .type = lvk::TextureType_3D,
      .format = lvk::Format_R_F16,
      .dimensions = coarseDims,
      .usage = lvk::TextureUsageBits_Sampled,
      .data = coarse.data(),
      .debugName = "Texture: coarse cloud density",
  });
  outCloud.texMajorant = ctx->createTexture({
      .type = lvk::TextureType_3D,
      .format = lvk::Format_R_F32,
      .dimensions = {lx, ly, lz},
      .usage = lvk::TextureUsageBits_Sampled,
      .data = majorant.data(),
      .debugName = "Texture: cloud majorant",
  });
  createLightTextures(ctx, lightScale, outCloud);
  return true;
}

VULKAN_APP_MAIN {
  const VulkanAppConfig cfg{
      .width = 0,
      .height = 0,
      .resizable = false,
      .initialCameraPos = vec3(-600.0f, 900.0f, -3200.0f),
      .initialCameraTarget = vec3(0.0f, 1550.0f, 800.0f),
      .contextConfig =
          {
              .enableValidationGpuAV = false,
              .swapchainUseSurfacePreTransform = true,
              .layers = {"VK_LAYER_ML_Graph_Emulation", "VK_LAYER_ML_Tensor_Emulation"},
          },
  };
  VULKAN_APP_DECLARE(app, cfg);

  int numClouds = kMaxClouds;
  int samplesPerFrame = 1;
  int referenceLod = 0;
  int renderMode = RenderMode_RealTime;
  int inference = Inference_Cooperative;
  float sunElevation = 35.0f;
  float sunAzimuth = 110.0f;
  float exposure = 0.35f;
  float lodBias = 2.0f;
  bool isNeural = false;
  bool measureTime = false;
  bool showUI = true;
  bool isRequantized = false;
  vec3 cameraPos = cfg.initialCameraPos;
  vec3 cameraTarget = cfg.initialCameraTarget;

  const int maxBounces = 256;
  const float densityScale = 0.4f;
  const float dropletDiameter = 20.0f;
  const float stepSize = 1.0f;
  const int brickSlots[kBrickLods] = {32, 40};
  std::string dataFolder = app.folderContentRoot_ + "src/nvdb";
  std::string modelFile = app.folderContentRoot_ + "src/nvdb/clouds.nvdb";

  for (int i = 1; i < argc; i++) {
    const char* arg = argv[i];
    const char* next = i + 1 < argc ? argv[i + 1] : nullptr;
    if (!strcmp(arg, "--timings")) {
      measureTime = true;
    } else if (!strcmp(arg, "--no-ui")) {
      showUI = false;
    } else if (!strcmp(arg, "--neural")) {
      isNeural = true;
    } else if (!strcmp(arg, "--requantize")) {
      isRequantized = true;
    } else if (!next) {
      continue;
    } else if (!strcmp(arg, "--inference")) {
      const char* name = argv[++i];
      inference = !strcmp(name, "graph") ? Inference_Graph : !strcmp(name, "cm") ? Inference_Cooperative : Inference_GLSL;
      isNeural = true;
    } else if (!strcmp(arg, "--model")) {
      modelFile = argv[++i];
      isNeural = true;
    } else if (!strcmp(arg, "--data")) {
      dataFolder = argv[++i];
    } else if (!strcmp(arg, "--mode")) {
      renderMode = !strcmp(argv[++i], "reference") ? RenderMode_Reference : RenderMode_RealTime;
    } else if (!strcmp(arg, "--spp")) {
      samplesPerFrame = atoi(argv[++i]);
    } else if (!strcmp(arg, "--reference-lod")) {
      referenceLod = atoi(argv[++i]);
    } else if (!strcmp(arg, "--lod-bias")) {
      lodBias = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--clouds")) {
      numClouds = atoi(argv[++i]);
    } else if (!strcmp(arg, "--sun-elevation")) {
      sunElevation = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--sun-azimuth")) {
      sunAzimuth = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--exposure")) {
      exposure = (float)atof(argv[++i]);
    } else if (!strcmp(arg, "--camera") && i + 3 < argc) {
      cameraPos = vec3((float)atof(argv[i + 1]), (float)atof(argv[i + 2]), (float)atof(argv[i + 3]));
      i += 3;
    } else if (!strcmp(arg, "--target") && i + 3 < argc) {
      cameraTarget = vec3((float)atof(argv[i + 1]), (float)atof(argv[i + 2]), (float)atof(argv[i + 3]));
      i += 3;
    }
  }
  numClouds = std::clamp(numClouds, 1, (int)kMaxClouds);
  const bool isNeuralWanted = isNeural;
  const std::vector<uint8_t> modelData = app.loadFile(modelFile.c_str());
  isNeural = isNeural || !modelData.empty();
  const int lightScale = 4;

  lvk::IContext* ctx = app.ctx_.get();

  app.positioner_ = CameraPositioner_FirstPerson(cameraPos, cameraTarget, vec3(0.0f, 1.0f, 0.0f));
  app.positioner_.maxSpeed_ = 400.0f;
  app.positioner_.acceleration_ = 2000.0f;

  Cloud clouds[kMaxClouds];
  GPUInstance instances[kMaxClouds] = {};
  double densityMB = 0.0;
  double lightMB = 0.0;
  uint32_t numLeaves = 0;
  uint32_t numCells = 0;

  NeuralModel model;
  const bool isGraphMissing = isNeural && inference == Inference_Graph && !(ctx->supportsTensorsARM() && ctx->supportsDataGraphARM());
  if (isGraphMissing) {
    LLOGW("VK_ARM_tensors and VK_ARM_data_graph are not available (configure with LVK_WITH_ML_EMULATION_LAYER=ON to emulate them)\n");
    inference = Inference_GLSL;
  }
  const lvk::CooperativeMatrixShape tile =
      isNeural && inference == Inference_Cooperative
          ? lvk::getCooperativeMatrixShape(*ctx, lvk::Format_R_I8, lvk::Format_R_I8, lvk::Format_R_I32, 32)
          : lvk::CooperativeMatrixShape{};
  const bool isCooperativeMissing = isNeural && inference == Inference_Cooperative && !tile.m;
  if (isCooperativeMissing) {
    LLOGW("int8 cooperative matrices (VK_KHR_cooperative_matrix) are not available: the float network runs instead\n");
    inference = Inference_GLSL;
  }
  const bool isCooperative = isNeural && inference == Inference_Cooperative;
  const bool isVoxelDecode = isNeural && inference != Inference_GLSL;
  const bool isNeuralSampling = isNeural && !isVoxelDecode;
  if (isNeural && !loadNeuralClouds(ctx, modelData, (uint32_t)numClouds, (uint32_t)lightScale, isVoxelDecode, clouds, model)) {
    LVK_ASSERT_MSG(false, "Cannot load the neural clouds. Run `deploy_content.py` before running this app.");
    VULKAN_APP_EXIT();
  }
  // the decoders run the int8 network, which the sample makes out of the float one; the GLSL inference runs the float one
  if (isVoxelDecode && !loadQuantizedNetwork(app.folderContentRoot_ + "nvdb_int8.bin", modelData, isRequantized, model)) {
    LVK_ASSERT_MSG(false, "Cannot quantize the neural clouds.");
    VULKAN_APP_EXIT();
  }
  for (int i = 0; isVoxelDecode && i != numClouds; i++) {
    clouds[i].densityScale = model.outputLimit;
  }

  auto makeInstance = [&](const Cloud& cloud, uint32_t texDensity, int i, uint32_t cellBase) -> GPUInstance {
    const lvk::Dimensions dims = cloud.dims;
    const float yaw = glm::radians(kPlacements[i].yaw);
    const vec4 rotation = vec4(cosf(yaw), sinf(yaw), 1.0f, 0.0f);
    const vec3 half = 0.5f * vec3(dims.width, dims.height, dims.depth);
    const vec3 halfWorld = vec3(rotation.x * half.x + rotation.y * half.y, 0.0f, rotation.x * half.y - rotation.y * half.x) * kVoxelSize;
    const vec3 center = vec3(kPlacements[i].center.x * 1000.0f, kPlacements[i].altitude, kPlacements[i].center.y * 1000.0f);
    return {
        .originScale = vec4(center - halfWorld, kVoxelSize),
        .rotation = rotation,
        .dims = vec4(dims.width, dims.height, dims.depth, cloud.densityScale),
        .texDensity = texDensity,
        .texMajorant = cloud.texMajorant.index(),
        .texLight = cloud.texLight.index(),
        .texScatter = cloud.texScatter.index(),
        .latentLo = cloud.latentLo,
        .latentRange = cloud.latentRange,
        .latentSize = cloud.latentSize,
        .texLatent = cloud.texLatent.index(),
        .texLeaves = cloud.texLeaves.index(),
        .cellBase = cellBase,
    };
  };

  for (int i = 0; i != numClouds; i++) {
    if (!isNeural && !loadCloud(app, ctx, dataFolder, (uint32_t)i, (uint32_t)lightScale, clouds[i])) {
      LVK_ASSERT_MSG(false, "Cannot load a cloud. Run `deploy_content.py` before running this app.");
      VULKAN_APP_EXIT();
    }
    const lvk::Dimensions dims = clouds[i].dims;
    instances[i] = makeInstance(clouds[i], clouds[i].texDensity.index(), i, numCells);
    const double voxels = double(dims.width) * dims.height * dims.depth;
    densityMB += isNeural ? 0.0 : voxels * 2.0 / (1024.0 * 1024.0);
    lightMB += voxels * 2.0 / (1024.0 * 1024.0) / double(lightScale * lightScale * lightScale);
    numLeaves += clouds[i].numLeaves;
    clouds[i].cellBase = numCells;
    numCells += dims.width * dims.height * dims.depth / kLeafVoxels;
  }

  Cloud denseClouds[kMaxClouds];
  GPUInstance denseInstances[kMaxClouds] = {};
  double denseDensityMB = 0.0;
  double denseLightMB = 0.0;
  bool hasDenseSet = isVoxelDecode;
  for (int i = 0; hasDenseSet && i != numClouds; i++) {
    hasDenseSet = loadCloud(app, ctx, dataFolder, (uint32_t)i, (uint32_t)lightScale, denseClouds[i]);
    if (!hasDenseSet) {
      break;
    }
    const lvk::Dimensions dims = denseClouds[i].dims;
    denseInstances[i] = makeInstance(denseClouds[i], denseClouds[i].texDensity.index(), i, 0);
    const double voxels = double(dims.width) * dims.height * dims.depth;
    denseDensityMB += voxels * 2.0 / (1024.0 * 1024.0);
    denseLightMB += voxels * 2.0 / (1024.0 * 1024.0) / double(lightScale * lightScale * lightScale);
  }
  const bool isDenseSetMissing = !hasDenseSet && !isNeuralWanted && !isVoxelDecode && isNeural;
  if (isDenseSetMissing) {
    LLOGW("The uncompressed clouds cannot be shown next to the float network: only the neural clouds are loaded\n");
  }
  bool useNeural = isNeuralWanted || !hasDenseSet;

  LLOGL("Clouds: %i, %u leaves (%.1f MB as float16), dense density %.1f MB, light %.1f MB\n",
        numClouds,
        numLeaves,
        double(numLeaves) * double(kLeafVoxels) * 2.0 / (1024.0 * 1024.0),
        densityMB,
        lightMB);
  if (isNeural) {
    densityMB = double(model.textureSize) / (1024.0 * 1024.0);
    LLOGL("Neural clouds: file %.3f MB (%.0f KB shared), x%.0f smaller than the float16 leaves, %.2f MB of textures\n",
          double(model.fileSize) / (1024.0 * 1024.0),
          double(model.sharedSize) / 1024.0,
          double(numLeaves) * double(kLeafVoxels) * 2.0 / double(model.fileSize),
          densityMB);
  }

  lvk::Holder<lvk::BufferHandle> bufInstances = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_Device,
      .size = sizeof(instances),
      .data = instances,
      .debugName = "Buffer: cloud instances",
  });
  GPUInstance coarseInstances[2][kMaxClouds] = {};
  for (int i = 0; i != numClouds; i++) {
    const Cloud& cloud = clouds[i];
    coarseInstances[0][i] =
        makeInstance(cloud, cloud.texCoarse.valid() ? cloud.texCoarse.index() : cloud.texDensity.index(), i, cloud.cellBase);
    coarseInstances[1][i] = hasDenseSet ? makeInstance(denseClouds[i], denseClouds[i].texCoarse.index(), i, 0) : GPUInstance{};
  }
  lvk::Holder<lvk::BufferHandle> bufCoarseInstances[2];
  for (int set = 0; set != (hasDenseSet ? 2 : 1); set++) {
    if (set == 0 && isNeural) {
      continue;
    }
    bufCoarseInstances[set] = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(coarseInstances[set]),
        .data = coarseInstances[set],
        .debugName = "Buffer: coarse cloud instances",
    });
  }
  lvk::Holder<lvk::BufferHandle> bufDenseInstances;
  if (hasDenseSet) {
    bufDenseInstances = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = sizeof(denseInstances),
        .data = denseInstances,
        .debugName = "Buffer: uncompressed cloud instances",
    });
  }
  lvk::Holder<lvk::BufferHandle> bufFrame = ctx->createBuffer({
      .usage = lvk::BufferUsageBits_Storage,
      .storage = lvk::StorageType_HostVisible,
      .size = sizeof(GPUFrame),
      .debugName = "Buffer: frame",
  });

  lvk::Holder<lvk::SamplerHandle> samplerClamp = ctx->createSampler({
      .wrapU = lvk::SamplerWrap_Clamp,
      .wrapV = lvk::SamplerWrap_Clamp,
      .wrapW = lvk::SamplerWrap_Clamp,
      .debugName = "Sampler: clamp",
  });

  lvk::Holder<lvk::SamplerHandle> samplerRepeat = ctx->createSampler({
      .mipMap = lvk::SamplerMip_Linear,
      .wrapU = lvk::SamplerWrap_Repeat,
      .wrapV = lvk::SamplerWrap_Repeat,
      .wrapW = lvk::SamplerWrap_Repeat,
      .debugName = "Sampler: repeat",
  });

  const lvk::Format formatAccumulation = lvk::Format_RGBA_F32;

  const std::string neuralBlock = "#define CLOUD_NEURAL 1\nconst uint kTexDetail = " + std::to_string(model.texDetail.index()) +
                                  ";\nconst uint kSamplerRepeat = " + std::to_string(samplerRepeat.index()) + ";\n" + model.glsl;
  auto getShaderCode = [&](const char* code, bool withNetwork) -> std::string {
    std::string text = code;
    const char* marker = "//CLOUD_NEURAL_BLOCK";
    const size_t at = text.find(marker);
    if (withNetwork && at != std::string::npos) {
      text.replace(at, strlen(marker), neuralBlock);
    }
    return text;
  };
  const std::string codeLight = getShaderCode(kCodeLightCS, isNeuralSampling);
  const std::string codeTrace = getShaderCode(kCodeTraceFS, isNeuralSampling);
  const std::string codeScatter = kCodeScatterPrefix + getShaderCode(kCodeScatterCS, isNeuralSampling);
  const std::string codeMarch = getShaderCode(kCodeMarchFS, isNeuralSampling);
  const std::string codeMarchBricks = std::string("#define CLOUD_BRICKS 1\n") + kCodeMarchFS;
  const std::string codeMajorant = isVoxelDecode ? kCodeMajorantDenseCS : getShaderCode(kCodeMajorantCS, true);

  lvk::Holder<lvk::BufferHandle> bufLeafList;
  lvk::Holder<lvk::BufferHandle> tensorInputBuffer;
  lvk::Holder<lvk::BufferHandle> tensorOutputBuffer;
  lvk::Holder<lvk::TensorHandle> tensorInput;
  lvk::Holder<lvk::TensorHandle> tensorOutput;
  lvk::Holder<lvk::DataGraphPipelineHandle> pipelineGraph;
  lvk::Holder<lvk::ShaderModuleHandle> smGraphPackComp;
  lvk::Holder<lvk::ShaderModuleHandle> smGraphUnpackComp;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineGraphPack;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineGraphUnpack;
  std::vector<int8_t> cooperativeWeightsData;
  std::vector<int32_t> cooperativeParamsData;
  lvk::Holder<lvk::BufferHandle> cooperativeWeights;
  lvk::Holder<lvk::BufferHandle> cooperativeParams;
  lvk::Holder<lvk::ShaderModuleHandle> smCooperativeComp;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineCooperative;
  if (isCooperative) {
    uint32_t sharedMemory = 0;
    const std::string constants =
        buildMlpCooperative(model.mlp, tile, kCooperativeRows, cooperativeWeightsData, cooperativeParamsData, sharedMemory);
    if (sharedMemory > tile.maxSharedMemorySize) {
      LVK_ASSERT_MSG(false, "The integer network does not fit the cooperative matrices of this device.");
      VULKAN_APP_EXIT();
    }
    cooperativeWeights = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                            .storage = lvk::StorageType_Device,
                                            .size = cooperativeWeightsData.size(),
                                            .data = cooperativeWeightsData.data(),
                                            .debugName = "Clouds: cooperative matrix weights"});
    cooperativeParams = ctx->createBuffer({.usage = lvk::BufferUsageBits_Storage,
                                           .storage = lvk::StorageType_Device,
                                           .size = sizeof(int32_t) * cooperativeParamsData.size(),
                                           .data = cooperativeParamsData.data(),
                                           .debugName = "Clouds: cooperative matrix parameters"});
    const std::string code =
        std::string(kCodeDecodeCooperativePrefix) + getShaderCode(kCodeDecodeCooperative, true) + constants + kCodeDecodeCooperativeCS;
    smCooperativeComp = ctx->createShaderModule({code.c_str(), lvk::Stage_Comp, "Shader Module: decode cooperative (comp)"});
    pipelineCooperative = ctx->createComputePipeline({.smComp = smCooperativeComp});
    LLOGL("The network runs as %ux%ux%u int8 cooperative matrices\n", tile.m, tile.n, tile.k);
  }
  const uint32_t numGraphLeaves = uint32_t(model.leafList.size() / 2);
  BrickAtlas atlases[kBrickLods];
  lvk::Holder<lvk::BufferHandle> bufBricks;
  lvk::Holder<lvk::BufferHandle> bufFeedback;
  lvk::Holder<lvk::BufferHandle> bufLeafCells;
  lvk::Holder<lvk::BufferHandle> bufOwners;
  lvk::Holder<lvk::BufferHandle> bufLastUsed;
  lvk::Holder<lvk::BufferHandle> bufFreeSlots;
  lvk::Holder<lvk::BufferHandle> bufCandidates;
  lvk::Holder<lvk::BufferHandle> bufQueue;
  lvk::Holder<lvk::BufferHandle> bufAtlasStates;
  lvk::Holder<lvk::BufferHandle> bufAtlasStatesReadback;
  if (isVoxelDecode) {
    const std::vector<uint32_t> cellEntries(numCells, 0);
    std::vector<uint32_t> leafCells(numGraphLeaves, 0);
    for (uint32_t i = 0; i != numGraphLeaves; i++) {
      const Cloud& cloud = clouds[model.leafList[2 * i]];
      const uint32_t packed = model.leafList[2 * i + 1];
      const uint32_t lx = cloud.dims.width / kLeafSize;
      const uint32_t ly = cloud.dims.height / kLeafSize;
      leafCells[i] = cloud.cellBase + (packed & 1023) + lx * (((packed >> 10) & 1023) + ly * (packed >> 20));
    }
    for (uint32_t lod = 0; lod != kBrickLods; lod++) {
      BrickAtlas& atlas = atlases[lod];
      atlas.slotsPerAxis = (uint32_t)std::clamp(brickSlots[lod], 4, 64);
      atlas.slotSize = (kLeafSize >> lod) + 2;
      atlas.numSlots = atlas.slotsPerAxis * atlas.slotsPerAxis * atlas.slotsPerAxis;
      const uint32_t size = atlas.slotsPerAxis * atlas.slotSize;
      const std::vector<uint8_t> zeros(size_t(size) * size * size, 0);
      atlas.texture = ctx->createTexture({
          .type = lvk::TextureType_3D,
          .format = lvk::Format_R_UN8,
          .dimensions = {size, size, size},
          .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Storage,
          .data = zeros.data(),
          .debugName = "Texture: cloud bricks",
      });
    }
    bufBricks = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = cellEntries.size() * sizeof(uint32_t),
        .data = cellEntries.data(),
        .debugName = "Buffer: brick of every cell",
    });
    bufFeedback = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = cellEntries.size() * sizeof(uint32_t),
        .data = cellEntries.data(),
        .debugName = "Buffer: cell feedback",
    });
    const uint32_t numSlots = atlases[0].numSlots + atlases[1].numSlots;
    const std::vector<uint32_t> zeros(numSlots, 0);
    std::vector<uint32_t> freeSlots(numSlots, 0);
    for (uint32_t i = 0; i != numSlots; i++) {
      freeSlots[i] = i < atlases[0].numSlots ? i : i - atlases[0].numSlots;
    }
    const AtlasState states[kBrickLods] = {{.freeCount = atlases[0].numSlots}, {.freeCount = atlases[1].numSlots}};
    bufLeafCells = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = leafCells.size() * sizeof(uint32_t),
        .data = leafCells.data(),
        .debugName = "Buffer: cell of every leaf",
    });
    bufOwners = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = numSlots * sizeof(uint32_t),
        .data = zeros.data(),
        .debugName = "Buffer: brick owners",
    });
    bufLastUsed = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = numSlots * sizeof(uint32_t),
        .data = zeros.data(),
        .debugName = "Buffer: brick last use",
    });
    bufFreeSlots = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = numSlots * sizeof(uint32_t),
        .data = freeSlots.data(),
        .debugName = "Buffer: free brick slots",
    });
    bufCandidates = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = kBrickLods * kCacheCandidates * sizeof(uint32_t),
        .debugName = "Buffer: brick candidates",
    });
    bufQueue = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = kBrickLods * kCacheQueue * 4 * sizeof(uint32_t),
        .debugName = "Buffer: bricks to decode",
    });
    bufAtlasStates = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage | lvk::BufferUsageBits_Indirect,
        .storage = lvk::StorageType_Device,
        .size = sizeof(states),
        .data = states,
        .debugName = "Buffer: brick atlas states",
    });
    bufAtlasStatesReadback = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_HostVisible,
        .size = sizeof(states),
        .data = states,
        .debugName = "Buffer: brick atlas states readback",
    });
    bufLeafList = ctx->createBuffer({
        .usage = lvk::BufferUsageBits_Storage,
        .storage = lvk::StorageType_Device,
        .size = model.leafList.size() * sizeof(uint32_t),
        .data = model.leafList.data(),
        .debugName = "Buffer: leaves to decode",
    });
  }
  if (isVoxelDecode && !isCooperative) {
    auto tensorDesc = [](uint32_t channels) -> lvk::TensorDesc {
      return {.format = lvk::Format_R_I8, .rank = 4, .dimensions = {1, kGraphLeavesPerFrame, kLeafVoxels, channels}};
    };
    lvk::Result result;
    tensorInput = lvk::createTensorWithBuffer(*ctx, tensorDesc(model.mlp.numInputs), tensorInputBuffer, "Clouds: input tensor", &result);
    LVK_ASSERT(result.isOk());
    tensorOutput = lvk::createTensorWithBuffer(*ctx, tensorDesc(1), tensorOutputBuffer, "Clouds: output tensor", &result);
    LVK_ASSERT(result.isOk());
    pipelineGraph = lvk::createDataGraphPipelineFromMlp(*ctx, model.mlp, tensorInput, tensorOutput, "Clouds: data graph", &result);
    LVK_ASSERT(result.isOk());
    const std::string codePack = getShaderCode(kCodeGraphPackCS, true);
    const std::string codeUnpack = getShaderCode(kCodeGraphUnpackCS, true);
    smGraphPackComp = ctx->createShaderModule({codePack.c_str(), lvk::Stage_Comp, "Shader Module: graph pack (comp)"});
    smGraphUnpackComp = ctx->createShaderModule({codeUnpack.c_str(), lvk::Stage_Comp, "Shader Module: graph unpack (comp)"});
    pipelineGraphPack = ctx->createComputePipeline({.smComp = smGraphPackComp});
    pipelineGraphUnpack = ctx->createComputePipeline({.smComp = smGraphUnpackComp});
  }

  lvk::Holder<lvk::ShaderModuleHandle> smLightComp =
      ctx->createShaderModule({codeLight.c_str(), lvk::Stage_Comp, "Shader Module: light (comp)"});
  lvk::Holder<lvk::ShaderModuleHandle> smFullscreenVert =
      ctx->createShaderModule({kCodeFullscreenVS, lvk::Stage_Vert, "Shader Module: fullscreen (vert)"});
  lvk::Holder<lvk::ShaderModuleHandle> smTraceFrag =
      ctx->createShaderModule({codeTrace.c_str(), lvk::Stage_Frag, "Shader Module: trace (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> smScatterComp =
      ctx->createShaderModule({codeScatter.c_str(), lvk::Stage_Comp, "Shader Module: scattering (comp)"});
  lvk::Holder<lvk::ShaderModuleHandle> smMarchFrag =
      ctx->createShaderModule({codeMarch.c_str(), lvk::Stage_Frag, "Shader Module: march (frag)"});
  lvk::Holder<lvk::ShaderModuleHandle> smPresentFrag =
      ctx->createShaderModule({kCodePresentFS, lvk::Stage_Frag, "Shader Module: present (frag)"});

  lvk::Holder<lvk::ComputePipelineHandle> pipelineLight = ctx->createComputePipeline({.smComp = smLightComp});
  lvk::Holder<lvk::RenderPipelineHandle> pipelineTrace = ctx->createRenderPipeline({
      .smVert = smFullscreenVert,
      .smFrag = smTraceFrag,
      .color = {{.format = formatAccumulation}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: trace",
  });
  lvk::Holder<lvk::ComputePipelineHandle> pipelineScatter = ctx->createComputePipeline({.smComp = smScatterComp});
  lvk::Holder<lvk::ShaderModuleHandle> smMajorantComp;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineMajorant;
  lvk::Holder<lvk::ShaderModuleHandle> smCacheComp;
  lvk::Holder<lvk::ComputePipelineHandle> pipelineCache;
  if (isVoxelDecode) {
    smCacheComp = ctx->createShaderModule({kCodeCacheCS, lvk::Stage_Comp, "Shader Module: brick cache (comp)"});
    pipelineCache = ctx->createComputePipeline({.smComp = smCacheComp});
  }
  if (isNeural) {
    smMajorantComp = ctx->createShaderModule({codeMajorant.c_str(), lvk::Stage_Comp, "Shader Module: majorant (comp)"});
    pipelineMajorant = ctx->createComputePipeline({.smComp = smMajorantComp});
  }
  lvk::Holder<lvk::ShaderModuleHandle> smMarchBricksFrag;
  lvk::Holder<lvk::RenderPipelineHandle> pipelineMarchBricks;
  if (isVoxelDecode) {
    smMarchBricksFrag = ctx->createShaderModule({codeMarchBricks.c_str(), lvk::Stage_Frag, "Shader Module: march bricks (frag)"});
    pipelineMarchBricks = ctx->createRenderPipeline({
        .smVert = smFullscreenVert,
        .smFrag = smMarchBricksFrag,
        .color = {{.format = formatAccumulation}},
        .cullMode = lvk::CullMode_None,
        .debugName = "Pipeline: march bricks",
    });
  }
  lvk::Holder<lvk::RenderPipelineHandle> pipelineMarch = ctx->createRenderPipeline({
      .smVert = smFullscreenVert,
      .smFrag = smMarchFrag,
      .color = {{.format = formatAccumulation}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: march",
  });
  lvk::Holder<lvk::RenderPipelineHandle> pipelinePresent = ctx->createRenderPipeline({
      .smVert = smFullscreenVert,
      .smFrag = smPresentFrag,
      .color = {{.format = ctx->getSwapchainFormat()}},
      .cullMode = lvk::CullMode_None,
      .debugName = "Pipeline: present",
  });

  GPUStageTimer gpuTimer;
  gpuTimer.create(ctx, GPUTimestamp_NUM);

  lvk::Holder<lvk::TextureHandle> texAccumulation[2];
  uint32_t builtWidth = 0;
  uint32_t builtHeight = 0;

  uint32_t sampleIndex = 0;
  struct SetState {
    uint32_t lightCloud = 0;
    bool isMajorantReady = false;
    uint32_t scatterCloud = 0;
    uint32_t scatterPass = 0;
    bool isLightRefined = false;
    vec4 lastSun = vec4(0.0f);
  };
  SetState setStates[2];
  Cloud* const cloudSets[2] = {clouds, denseClouds};
  GPUInstance* const instanceSets[2] = {instances, denseInstances};
  const lvk::BufferHandle bufInstanceSets[2] = {bufInstances, bufDenseInstances};
  const lvk::BufferHandle bufLightInstanceSets[2] = {isNeural ? lvk::BufferHandle(bufInstances) : lvk::BufferHandle(bufCoarseInstances[0]),
                                                     bufCoarseInstances[1]};
  const double densityMBSets[2] = {densityMB, denseDensityMB};
  const double lightMBSets[2] = {lightMB, denseLightMB};
  const bool hasNeuralSet = isNeural;
  const bool isDecodeSet = isVoxelDecode;
  const bool isSamplingSet = isNeuralSampling;
  uint64_t frameIndex = 0;
  mat4 lastView = mat4(0.0f);
  vec4 lastParams = vec4(0.0f);
  float decodedMB = 0.0f;

  const lvk::Format formatSwapchain = ctx->getSwapchainFormat();
  const bool isSwapchainSRGB = formatSwapchain == lvk::Format_BGRA_SRGB8 || formatSwapchain == lvk::Format_RGBA_SRGB8;

  app.run([&](ldr::Span<const RenderView> views, float deltaSeconds) {
    LVK_PROFILER_FUNCTION();

    const int set = hasDenseSet && !useNeural ? 1 : 0;
    Cloud* const clouds = cloudSets[set];
    GPUInstance* const instances = instanceSets[set];
    const lvk::BufferHandle bufInstances = bufInstanceSets[set];
    const lvk::BufferHandle bufLightInstances = bufLightInstanceSets[set];
    const double densityMB = densityMBSets[set];
    const double lightMB = lightMBSets[set];
    const bool isNeural = hasNeuralSet && set == 0;
    const bool isVoxelDecode = isDecodeSet && set == 0;
    const bool isNeuralSampling = isSamplingSet && set == 0;
    uint32_t& lightCloud = setStates[set].lightCloud;
    bool& isMajorantReady = setStates[set].isMajorantReady;
    uint32_t& scatterCloud = setStates[set].scatterCloud;
    uint32_t& scatterPass = setStates[set].scatterPass;
    bool& isLightRefined = setStates[set].isLightRefined;
    vec4& lastSun = setStates[set].lastSun;

    const lvk::Dimensions dimSwapchain = ctx->getDimensions(views[0].colorTexture);
    const lvk::SurfaceTransform surfaceTransform = ctx->getSwapchainSurfaceTransform();
    const lvk::Dimensions dim = lvk::isQuarterTurn(surfaceTransform) ? lvk::Dimensions{dimSwapchain.height, dimSwapchain.width, 1}
                                                                     : dimSwapchain;

    if (builtWidth != dim.width || builtHeight != dim.height) {
      builtWidth = dim.width;
      builtHeight = dim.height;
      for (lvk::Holder<lvk::TextureHandle>& texture : texAccumulation) {
        texture = ctx->createTexture({
            .format = formatAccumulation,
            .dimensions = dim,
            .usage = lvk::TextureUsageBits_Sampled | lvk::TextureUsageBits_Attachment,
            .debugName = "Texture: accumulation",
        });
      }
      sampleIndex = 0;
    }

    samplesPerFrame = std::clamp(samplesPerFrame, 1, 64);

    const float elevation = glm::radians(sunElevation);
    const float azimuth = glm::radians(sunAzimuth);
    const vec4 sunDir = vec4(cosf(elevation) * sinf(azimuth), sinf(elevation), cosf(elevation) * cosf(azimuth), 0.0f);

    if (sunDir != lastSun) {
      lastSun = sunDir;
      lightCloud = 0;
      scatterPass = std::min(scatterPass, 1u);
    }

    const mat4 view = app.camera_.getViewMatrix();
    const bool isRealTime = renderMode == RenderMode_RealTime;
    const bool isLeafCache = isVoxelDecode && isRealTime;
    const vec4 params = vec4(float(set), float(renderMode), 0.0f, 0.0f);
    const mat4 cameraToWorld = glm::inverse(view);
    bool isDensityReady = true;
    bool isInstancesChanged = false;
    decodedMB = 0.0f;
    for (int i = 0; isVoxelDecode && i != numClouds; i++) {
      Cloud& cloud = clouds[i];
      if (cloud.isSwapReady) {
        cloud.isSwapReady = false;
        cloud.texDensity = std::move(cloud.texPending);
        cloud.lod = cloud.pendingLod;
        cloud.pendingLod = -1;
        cloud.isMajorantDirty = true;
        instances[i].texDensity = cloud.texDensity.index();
        instances[i].rotation.z = float(1 << cloud.lod);
        isInstancesChanged = true;
      }
      isDensityReady = isDensityReady && cloud.lod >= 0;
      decodedMB += float(cloud.dims.width >> std::max(cloud.lod, 0)) * float(cloud.dims.height >> std::max(cloud.lod, 0)) *
                   float(cloud.dims.depth >> std::max(cloud.lod, 0)) / (1024.0f * 1024.0f);
      const int wanted = cloud.lod < 0 ? kMaxLod : isLeafCache ? kBaseLod : std::clamp(referenceLod, 0, (int)kMaxLod);
      if (cloud.pendingLod < 0 && wanted != cloud.lod) {
        cloud.pendingLod = wanted;
        cloud.pendingRow = 0;
        cloud.texPending = createDecodedTexture(ctx, cloud.dims, wanted);
      }
    }
    if (isInstancesChanged) {
      ctx->upload(bufInstances, instances, sizeof(GPUInstance) * kMaxClouds);
    }
    bool isRefining = false;
    for (int i = 0; isVoxelDecode && i != numClouds; i++) {
      isRefining = isRefining || clouds[i].pendingLod >= 0;
    }
    const uint32_t stamp = uint32_t(frameIndex) & 0x3FFFFFFF;
    const bool isCacheActive = isLeafCache && isDensityReady && !isRefining;
    const bool isLightUnrefined = isVoxelDecode && isDensityReady && !isRefining && !isLightRefined;
    if (isLightUnrefined) {
      isLightRefined = true;
      lightCloud = 0;
      scatterCloud = 0;
      scatterPass = 0;
    }
    const bool isLightReady = lightCloud == (uint32_t)numClouds;
    const bool isAccumulationReset = view != lastView || params != lastParams || isInstancesChanged || !isLightReady || isRealTime;
    if (isAccumulationReset) {
      lastView = view;
      lastParams = params;
      sampleIndex = 0;
    }

    const mat4 invView = glm::inverse(view);
    const float tanHalfFov = tanf(glm::radians(45.0f) * 0.5f);
    const float aspect = float(dim.width) / float(dim.height);
    const float d = dropletDiameter;

    const GPUFrame frame = {
        .cameraPos = invView[3],
        .cameraRight = invView[0] * (tanHalfFov * aspect),
        .cameraUp = invView[1] * tanHalfFov,
        .cameraForward = -invView[2],
        .sunDir = sunDir,
        .sunIrradiance = vec4(vec3(4.0f * float(M_PI)), 0.0f),
        .phase = vec4(expf(-0.0990567f / (d - 1.67154f)),
                      expf(-2.20679f / (d + 3.91029f) - 0.428934f),
                      expf(3.62489f - 8.29288f / (d + 5.52825f)),
                      expf(-0.599085f / (d - 0.641583f) - 0.665888f)),
        .instances = ctx->gpuAddress(bufInstances),
        .numInstances = (uint32_t)numClouds,
        .maxBounces = (uint32_t)maxBounces,
        .samplerLinear = samplerClamp.index(),
        .texPrevious = texAccumulation[(frameIndex + 1) % 2].index(),
        .sampleIndex = sampleIndex,
        .samplesPerFrame = (uint32_t)samplesPerFrame,
        .frameSeed = (uint32_t)frameIndex,
        .densityScale = densityScale,
        .resolution = vec2(dim.width, dim.height),
        .march = vec4(stepSize, 2.0f * tanHalfFov / float(dim.height), 0.0f, 0.0f),
        .bricks = isVoxelDecode ? ctx->gpuAddress(bufBricks) : 0,
        .feedback = isVoxelDecode ? ctx->gpuAddress(bufFeedback) : 0,
        .texAtlas = {atlases[0].texture.index(), atlases[1].texture.index()},
        .atlasSlots = {atlases[0].slotsPerAxis, atlases[1].slotsPerAxis},
        .isLeafCache = isLeafCache ? 1u : 0u,
        .stamp = stamp,
        .pixelsPerVoxel = lodBias,
    };
    ctx->upload(bufFrame, &frame, sizeof(frame));

    lvk::ICommandBuffer& buf = ctx->acquireCommandBuffer();

    gpuTimer.beginFrame(buf, frameIndex);

    lvk::TextureHandle majorantTextures[kMaxClouds];
    for (int i = 0; i != numClouds; i++) {
      majorantTextures[i] = clouds[i].texMajorant;
    }

    uint32_t decodeBudget = isVoxelDecode ? kGraphLeavesPerFrame * kLeafVoxels : 0;
    for (int i = 0; decodeBudget && i != numClouds; i++) {
      Cloud& cloud = clouds[i];
      if (cloud.pendingLod < 0 || cloud.isSwapReady) {
        continue;
      }
      const uint32_t perLeaf = kLeafVoxels >> (3 * cloud.pendingLod);
      const uint32_t rows = std::min(decodeBudget, cloud.numLeaves * perLeaf - cloud.pendingRow);
      auto decodePushConstants = [&](uint64_t tensor) -> DecodePushConstants {
        return {
            .instances = ctx->gpuAddress(bufInstances),
            .leaves = ctx->gpuAddress(bufLeafList),
            .tensor = tensor,
            .weights = isCooperative ? ctx->gpuAddress(cooperativeWeights) : 0,
            .params = isCooperative ? ctx->gpuAddress(cooperativeParams) : 0,
            .firstLeaf = cloud.firstLeaf + cloud.pendingRow / perLeaf,
            .numRows = rows,
            .samplerLinear = samplerClamp.index(),
            .lod = (uint32_t)cloud.pendingLod,
            .imageDensity = cloud.texPending.index(),
        };
      };
      if (isCooperative) {
        buf.cmdBindComputePipeline(pipelineCooperative);
        buf.cmdPushConstants(decodePushConstants(0));
        buf.cmdDispatch(
            {(rows + kCooperativeRows - 1) / kCooperativeRows, 1, 1},
            {.storageImages = {cloud.texPending}, .buffers = {bufInstances, bufLeafList, cooperativeWeights, cooperativeParams}});
        decodeBudget -= rows;
      } else {
        const lvk::Dimensions groups = {kLeafVoxels / 64, (rows + kLeafVoxels - 1) / kLeafVoxels, 1};
        buf.cmdBindComputePipeline(pipelineGraphPack);
        buf.cmdPushConstants(decodePushConstants(ctx->gpuAddress(tensorInputBuffer)));
        buf.cmdDispatch(groups, {.buffers = {bufInstances, bufLeafList}, .tensors = {tensorInput}});
        const lvk::TensorHandle graphInputs[] = {tensorInput};
        const lvk::TensorHandle graphOutputs[] = {tensorOutput};
        buf.cmdDispatchDataGraph(pipelineGraph, graphInputs, graphOutputs);
        buf.cmdBindComputePipeline(pipelineGraphUnpack);
        buf.cmdPushConstants(decodePushConstants(ctx->gpuAddress(tensorOutputBuffer)));
        buf.cmdDispatch(groups, {.storageImages = {cloud.texPending}, .buffers = {bufInstances, bufLeafList}, .tensors = {tensorOutput}});
        decodeBudget = 0;
      }
      cloud.pendingRow += rows;
      if (cloud.pendingRow == cloud.numLeaves * perLeaf) {
        cloud.isSwapReady = true;
        LLOGL("Cloud %i: level of detail %i, %.2f M voxels\n", i + 1, cloud.pendingLod, double(cloud.numLeaves) * perLeaf / 1e6);
      }
    }

    if (isCacheActive) {
      ctx->invalidateMappedMemory(bufAtlasStatesReadback, 0, sizeof(AtlasState) * kBrickLods);
      const AtlasState* lastStates = (const AtlasState*)ctx->getMappedPtr(bufAtlasStatesReadback);
      const uint32_t graphLod = uint32_t(frameIndex % kBrickLods);
      const bool isGraphBusy = lastStates[graphLod].batchCount || lastStates[graphLod].tail != lastStates[graphLod].head;
      uint32_t budgets[kBrickLods] = {};
      for (uint32_t lod = 0; lod != kBrickLods; lod++) {
        const uint32_t perBrick = atlases[lod].slotSize * atlases[lod].slotSize * atlases[lod].slotSize;
        const uint32_t rows = kGraphLeavesPerFrame * kLeafVoxels;
        budgets[lod] = isCooperative ? rows / kBrickLods / perBrick : lod == graphLod && isGraphBusy ? rows / perBrick : 0;
      }
      auto cachePushConstants = [&](uint32_t pass) -> CachePushConstants {
        return {
            .leafCells = ctx->gpuAddress(bufLeafCells),
            .leafList = ctx->gpuAddress(bufLeafList),
            .bricks = ctx->gpuAddress(bufBricks),
            .feedback = ctx->gpuAddress(bufFeedback),
            .owners = ctx->gpuAddress(bufOwners),
            .lastUsed = ctx->gpuAddress(bufLastUsed),
            .freeSlots = ctx->gpuAddress(bufFreeSlots),
            .candidates = ctx->gpuAddress(bufCandidates),
            .queue = ctx->gpuAddress(bufQueue),
            .states = ctx->gpuAddress(bufAtlasStates),
            .numLeaves = numGraphLeaves,
            .stamp = stamp,
            .pass = pass,
            .numSlots0 = atlases[0].numSlots,
            .numSlots1 = atlases[1].numSlots,
            .budget0 = budgets[0],
            .budget1 = budgets[1],
        };
      };
      lvk::BufferHandle cacheBuffers[] = {
          bufLeafCells, bufBricks, bufFeedback, bufOwners, bufLastUsed, bufFreeSlots, bufCandidates, bufQueue, bufAtlasStates};
      const uint32_t maxSlots = std::max(atlases[0].numSlots, atlases[1].numSlots);
      const lvk::Dimensions groups[] = {{(numGraphLeaves + 63) / 64, 1, 1},
                                        {1, 1, 1},
                                        {(maxSlots + 63) / 64, kBrickLods, 1},
                                        {kCacheCandidates / 64, kBrickLods, 1},
                                        {1, 1, 1}};
      buf.cmdBindComputePipeline(pipelineCache);
      for (uint32_t pass = 0; pass != 5; pass++) {
        buf.cmdPushConstants(cachePushConstants(pass));
        buf.cmdDispatch(groups[pass],
                        {.buffers = {cacheBuffers, std::size(cacheBuffers)},
                         .buffersSrcStages = lvk::PipelineStageFlags(lvk::PipelineStageBits_Fragment | lvk::PipelineStageBits_Compute |
                                                                     lvk::PipelineStageBits_Transfer)});
      }
      for (uint32_t lod = 0; lod != kBrickLods; lod++) {
        // the data graph decodes one atlas per frame, and only when its queue holds bricks
        const bool isDecoded = isCooperative || (lod == graphLod && isGraphBusy);
        if (!isDecoded) {
          continue;
        }
        const BrickAtlas& atlas = atlases[lod];
        const size_t stateOffset = lod * sizeof(AtlasState);
        auto decodePushConstants = [&](uint64_t tensor) -> DecodePushConstants {
          return {
              .instances = ctx->gpuAddress(bufInstances),
              .leaves = ctx->gpuAddress(bufQueue) + lod * kCacheQueue * 4 * sizeof(uint32_t),
              .tensor = tensor,
              .weights = isCooperative ? ctx->gpuAddress(cooperativeWeights) : 0,
              .params = isCooperative ? ctx->gpuAddress(cooperativeParams) : 0,
              .bricks = ctx->gpuAddress(bufBricks),
              .batch = ctx->gpuAddress(bufAtlasStates) + stateOffset + offsetof(AtlasState, batchStart),
              .numRows = kCacheQueue,
              .samplerLinear = samplerClamp.index(),
              .lod = lod,
              .imageDensity = atlas.texture.index(),
              .slots = atlas.slotsPerAxis,
          };
        };
        if (isCooperative) {
          buf.cmdBindComputePipeline(pipelineCooperative);
          buf.cmdPushConstants(decodePushConstants(0));
          buf.cmdDispatchIndirect(
              bufAtlasStates,
              stateOffset + offsetof(AtlasState, cooperative),
              {.storageImages = {atlas.texture}, .buffers = {bufInstances, bufQueue, bufBricks, cooperativeWeights, cooperativeParams}});
        } else {
          buf.cmdBindComputePipeline(pipelineGraphPack);
          buf.cmdPushConstants(decodePushConstants(ctx->gpuAddress(tensorInputBuffer)));
          buf.cmdDispatchIndirect(bufAtlasStates,
                                  stateOffset + offsetof(AtlasState, graph),
                                  {.buffers = {bufInstances, bufQueue, bufBricks}, .tensors = {tensorInput}});
          const lvk::TensorHandle graphInputs[] = {tensorInput};
          const lvk::TensorHandle graphOutputs[] = {tensorOutput};
          buf.cmdDispatchDataGraph(pipelineGraph, graphInputs, graphOutputs);
          buf.cmdBindComputePipeline(pipelineGraphUnpack);
          buf.cmdPushConstants(decodePushConstants(ctx->gpuAddress(tensorOutputBuffer)));
          buf.cmdDispatchIndirect(
              bufAtlasStates,
              stateOffset + offsetof(AtlasState, graph),
              {.storageImages = {atlas.texture}, .buffers = {bufInstances, bufQueue, bufBricks}, .tensors = {tensorOutput}});
        }
      }
      buf.cmdCopyBuffer(bufAtlasStates, bufAtlasStatesReadback, 0, 0, sizeof(AtlasState) * kBrickLods);
    }

    gpuTimer.timestamp(buf, GPUTimestamp_Decode);

    const bool isMajorantUpdated = isNeural && (isVoxelDecode || !isMajorantReady);
    if (isMajorantUpdated) {
      buf.cmdBindComputePipeline(pipelineMajorant);
      for (int i = 0; i != numClouds; i++) {
        Cloud& cloud = clouds[i];
        if (isVoxelDecode && !cloud.isMajorantDirty) {
          continue;
        }
        cloud.isMajorantDirty = false;
        buf.cmdPushConstants(MajorantPushConstants{
            .instances = ctx->gpuAddress(bufInstances),
            .instance = (uint32_t)i,
            .samplerLinear = samplerClamp.index(),
            .imageMajorant = cloud.texMajorant.index(),
        });
        lvk::TextureHandle texDensity[1] = {cloud.texDensity};
        buf.cmdDispatch(
            {(cloud.dims.width / kLeafSize + 3) / 4, (cloud.dims.height / kLeafSize + 3) / 4, (cloud.dims.depth / kLeafSize + 3) / 4},
            {.sampledImages = {texDensity, isVoxelDecode ? size_t(1) : size_t(0)},
             .storageImages = {cloud.texMajorant},
             .buffers = {bufInstances}});
      }
    }

    isMajorantReady = isMajorantReady || isDensityReady;

    if (!isLightReady && isDensityReady) {
      buf.cmdBindComputePipeline(pipelineLight);
      for (; lightCloud != (uint32_t)numClouds; lightCloud++) {
        const Cloud& cloud = clouds[lightCloud];
        buf.cmdPushConstants(LightPushConstants{
            .sunDir = vec4(vec3(sunDir), 2.0f),
            .instances = ctx->gpuAddress(bufLightInstances),
            .numInstances = (uint32_t)numClouds,
            .instance = lightCloud,
            .slice = 0,
            .lightScale = (uint32_t)lightScale,
            .samplerLinear = samplerClamp.index(),
            .imageLight = cloud.texLight.index(),
        });
        buf.cmdDispatch(
            {(cloud.dims.width / lightScale + 7) / 8, (cloud.dims.height / lightScale + 7) / 8, cloud.dims.depth / lightScale},
            {.sampledImages = {majorantTextures, (size_t)numClouds}, .storageImages = {cloud.texLight}, .buffers = {bufLightInstances}});
      }
    }

    const uint32_t numScatterClouds = scatterPass < kScatterSettling ? kScatterCloudsSettling : 1;
    for (uint32_t n = 0; isRealTime && isDensityReady && scatterPass != kScatterPasses && n != numScatterClouds; n++) {
      const Cloud& cloud = clouds[scatterCloud];
      lvk::TextureHandle scatterInputs[2 * kMaxClouds];
      lvk::TextureHandle scatterImages[kMaxClouds];
      for (int i = 0; i != numClouds; i++) {
        scatterInputs[i] = clouds[i].texLight;
        scatterInputs[numClouds + i] = clouds[i].texMajorant;
        scatterImages[i] = clouds[i].texScatter;
      }
      buf.cmdBindComputePipeline(pipelineScatter);
      buf.cmdPushConstants(ScatterPushConstants{
          .clipRotation = vec2(1.0f, 0.0f),
          .frame = ctx->gpuAddress(bufFrame),
          .instance = scatterCloud,
          .imageScatter = cloud.texScatter.index(),
          .pass = scatterPass,
          .numPaths = kScatterPaths,
          .seed = (uint32_t)frameIndex,
          .instances = ctx->gpuAddress(bufLightInstances),
      });
      buf.cmdDispatch({(cloud.dims.width / kScatterScale + 3) / 4,
                       (cloud.dims.height / kScatterScale + 3) / 4,
                       (cloud.dims.depth / kScatterScale + 3) / 4},
                      {.sampledImages = {scatterInputs, 2 * (size_t)numClouds},
                       .storageImages = {scatterImages, (size_t)numClouds},
                       .buffers = {bufLightInstances}});
      scatterCloud++;
      if (scatterCloud == (uint32_t)numClouds) {
        scatterCloud = 0;
        scatterPass++;
      }
    }

    gpuTimer.timestamp(buf, GPUTimestamp_Light);

    lvk::TextureHandle sampledTextures[3 * kMaxClouds + 1 + kBrickLods];
    lvk::BufferHandle marchBuffers[3] = {bufInstances, bufBricks, bufFeedback};
    const size_t numSampledTextures = 3 * (size_t)numClouds + 1 + (isVoxelDecode ? (size_t)kBrickLods : 0);
    for (int i = 0; isVoxelDecode && i != kBrickLods; i++) {
      sampledTextures[3 * numClouds + 1 + i] = atlases[i].texture;
    }
    for (int i = 0; i != numClouds; i++) {
      sampledTextures[i] = clouds[i].texLight;
      sampledTextures[numClouds + 1 + i] = clouds[i].texScatter;
      sampledTextures[2 * numClouds + 1 + i] = clouds[i].texMajorant;
    }
    const lvk::TextureHandle texCurrent = texAccumulation[frameIndex % 2];
    const lvk::TextureHandle texPrevious = texAccumulation[(frameIndex + 1) % 2];
    sampledTextures[numClouds] = texPrevious;

    {
      buf.cmdBeginRendering(
          lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
          lvk::Framebuffer{.color = {{.texture = texCurrent}}},
          {.sampledImages = {sampledTextures, numSampledTextures}, .buffers = {marchBuffers, isVoxelDecode ? size_t(3) : size_t(1)}});
      buf.cmdBindRenderPipeline(isLeafCache ? pipelineMarchBricks : isRealTime ? pipelineMarch : pipelineTrace);
      buf.cmdPushConstants(TracePushConstants{
          .clipRotation = vec2(1.0f, 0.0f),
          .frame = ctx->gpuAddress(bufFrame),
      });
      buf.cmdDraw(3);
      buf.cmdEndRendering();
    }

    gpuTimer.timestamp(buf, GPUTimestamp_Trace);

    const lvk::Framebuffer framebuffer = {.color = {{.texture = views[0].colorTexture}}};

    buf.cmdBeginRendering(lvk::RenderPass{.color = {{.loadOp = lvk::LoadOp_DontCare, .storeOp = lvk::StoreOp_Store}}},
                          framebuffer,
                          {.sampledImages = {texCurrent}});
    buf.cmdBindRenderPipeline(pipelinePresent);
    buf.cmdPushConstants(PresentPushConstants{
        .clipRotation = getClipRotation(ctx),
        .texColor = texCurrent.index(),
        .sampler0 = samplerClamp.index(),
        .exposure = exposure,
        .isSRGB = isSwapchainSRGB ? 1u : 0u,
    });
    buf.cmdDraw(3);

    app.imgui_->beginFrame(framebuffer);
    if (showUI) {
      ImGui::Begin("Clouds", nullptr, ImGuiWindowFlags_AlwaysAutoResize);
      ImGui::RadioButton("Real-time", &renderMode, RenderMode_RealTime);
      ImGui::SameLine();
      ImGui::RadioButton("Reference", &renderMode, RenderMode_Reference);
      if (!isRealTime) {
        ImGui::Text("Samples per pixel: %u", sampleIndex * samplesPerFrame);
        ImGui::SliderInt("Paths per frame", &samplesPerFrame, 1, 16);
        if (isVoxelDecode) {
          ImGui::SliderInt("Level of detail", &referenceLod, 0, kMaxLod);
        }
      }
      ImGui::SliderFloat("Sun elevation", &sunElevation, 0.5f, 90.0f, "%.1f");
      ImGui::SliderFloat("Sun azimuth", &sunAzimuth, 0.0f, 360.0f, "%.1f");
      ImGui::SliderFloat("Exposure", &exposure, 0.01f, 4.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
      if (hasDenseSet) {
        ImGui::Checkbox("Neural compression", &useNeural);
      }
      if (isVoxelDecode) {
        float atlasMB = 0.0f;
        for (const BrickAtlas& atlas : atlases) {
          const float size = float(atlas.slotsPerAxis * atlas.slotSize);
          atlasMB += isLeafCache ? size * size * size / (1024.0f * 1024.0f) : 0.0f;
        }
        ImGui::Text("Neural clouds: %.1f MB on the GPU from a %.2f MB file",
                    densityMB + decodedMB + atlasMB,
                    double(model.fileSize) / (1024.0 * 1024.0));
      } else {
        ImGui::Text("%s clouds: %.1f MB on the GPU", isNeural ? "Neural" : "Uncompressed", densityMB);
      }
      ImGui::End();
      const GPUStageTimer::Row rows[] = {
          {"Frame", GPUTimestamp_Begin, ImVec4(1.0f, 1.0f, 1.0f, 1.0f)},
          {"Decode", GPUTimestamp_Decode, ImVec4(1.0f, 0.5f, 0.2f, 1.0f)},
          {"Light", GPUTimestamp_Light, ImVec4(1.0f, 0.85f, 0.3f, 1.0f)},
          {"Clouds", GPUTimestamp_Trace, ImVec4(0.4f, 0.7f, 1.0f, 1.0f)},
          {"Present", GPUTimestamp_Present, ImVec4(0.75f, 0.6f, 1.0f, 1.0f)},
      };
      gpuTimer.drawWindow(rows);
      app.drawFPS();
    }
    app.imgui_->endFrame(buf);

    buf.cmdEndRendering();

    gpuTimer.timestamp(buf, GPUTimestamp_Present);

    ctx->submit(buf, views[0].colorTexture);

    gpuTimer.endFrame(ctx);
    const bool isTimingLogged = measureTime && gpuTimer.isMeasuring && frameIndex % 100 == 0;
    if (isTimingLogged) {
      LLOGL("GPU time, ms: frame %.2f | decode %.2f, light %.2f, clouds %.2f, present %.2f | %u spp | decoded %.1f MB\n",
            gpuTimer.frameTime,
            gpuTimer.stageTime[GPUTimestamp_Decode],
            gpuTimer.stageTime[GPUTimestamp_Light],
            gpuTimer.stageTime[GPUTimestamp_Trace],
            gpuTimer.stageTime[GPUTimestamp_Present],
            sampleIndex * samplesPerFrame,
            decodedMB);
    }
    if (measureTime && isLeafCache && frameIndex % 10 == 0) {
      const AtlasState* states = (const AtlasState*)ctx->getMappedPtr(bufAtlasStatesReadback);
      LLOGL("Bricks, frame %u: %u at level 0, %u at level 1, %u decoded, %u queued, %u dropped\n",
            (uint32_t)frameIndex,
            atlases[0].numSlots - states[0].freeCount,
            atlases[1].numSlots - states[1].freeCount,
            states[0].batchCount + states[1].batchCount,
            states[0].tail - states[0].head + states[1].tail - states[1].head,
            states[0].dropped + states[1].dropped);
    }

    sampleIndex++;
    frameIndex++;
  });

  ctx->wait({});

  VULKAN_APP_EXIT();
}
