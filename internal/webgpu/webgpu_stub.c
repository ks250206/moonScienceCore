/*
 * moonScienceCore internal/webgpu native backend:
 *   1. Zero-build-dependency dynamic WebGPU (webgpu.h C ABI) loader for wgpu-native / Dawn.
 *      Auto-discovers MOONSCI_WEBGPU_LIB or system libwgpu_native / libwebgpu_dawn, or accepts
 *      an explicit path via moonsci_wgpu_load().
 *   2. Built-in runtime-dispatched AVX-512 / AVX2+FMA / C99 restrict f32 CPU fallback kernels
 *      (SGEMM, CSR SpMV, Conv2D, 3D Lennard-Jones forces) with explicit _mm256_zeroupper().
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <moonbit.h>

#if defined(_WIN32)
  #include <windows.h>
  typedef HMODULE dynlib_t;
  static dynlib_t dyn_open(const char *path) { return LoadLibraryA(path); }
  static void *dyn_sym(dynlib_t h, const char *s) { return (void *)GetProcAddress(h, s); }
  static void dyn_close(dynlib_t h) { if (h) FreeLibrary(h); }
  static void sleep_ms(unsigned int ms) { Sleep(ms); }
#else
  #include <dlfcn.h>
  #include <time.h>
  typedef void *dynlib_t;
  static dynlib_t dyn_open(const char *path) { return dlopen(path, RTLD_LAZY | RTLD_LOCAL); }
  static void *dyn_sym(dynlib_t h, const char *s) { return dlsym(h, s); }
  static void dyn_close(dynlib_t h) { if (h) dlclose(h); }
  static void sleep_ms(unsigned int ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000u;
    ts.tv_nsec = (long)(ms % 1000u) * 1000000L;
    nanosleep(&ts, NULL);
  }
#endif

#if (defined(__linux__) || defined(__APPLE__)) && !defined(MOONSCI_NO_THREADS)
  #include <pthread.h>
  #include <unistd.h>
  #define MOONSCI_PTHREADS 1
#else
  #define MOONSCI_PTHREADS 0
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define ATOMIC_LOAD_I32(p)        __atomic_load_n((p), __ATOMIC_ACQUIRE)
  #define ATOMIC_STORE_I32(p, v)    __atomic_store_n((p), (v), __ATOMIC_RELEASE)
  #define ATOMIC_XCHG_I32(p, v)     __atomic_exchange_n((p), (v), __ATOMIC_ACQ_REL)
#elif defined(_MSC_VER)
  #define ATOMIC_LOAD_I32(p)        ((int)InterlockedOr((volatile LONG *)(p), 0))
  #define ATOMIC_STORE_I32(p, v)    ((void)InterlockedExchange((volatile LONG *)(p), (LONG)(v)))
  #define ATOMIC_XCHG_I32(p, v)     ((int)InterlockedExchange((volatile LONG *)(p), (LONG)(v)))
#else
  #define ATOMIC_LOAD_I32(p)        (*(volatile int *)(p))
  #define ATOMIC_STORE_I32(p, v)    (*(volatile int *)(p) = (v))
  #define ATOMIC_XCHG_I32(p, v)     ((*(volatile int *)(p) = (v)), (v))
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
  #include <immintrin.h>
  #include <cpuid.h>
  #define MOONSCI_X86_SIMD 1
#else
  #define MOONSCI_X86_SIMD 0
#endif

/* ============================================================================
 * Minimal exact webgpu.h (v24+/v29 standard C ABI) definitions
 * ============================================================================ */

typedef uint64_t WGPUFlags;
typedef uint32_t WGPUBool;

#define WGPU_STRLEN ((size_t)-1)
#define WGPU_WHOLE_SIZE ((uint64_t)-1)

typedef void *WGPUInstance;
typedef void *WGPUAdapter;
typedef void *WGPUDevice;
typedef void *WGPUQueue;
typedef void *WGPUBuffer;
typedef void *WGPUShaderModule;
typedef void *WGPUComputePipeline;
typedef void *WGPUPipelineLayout;
typedef void *WGPUBindGroupLayout;
typedef void *WGPUBindGroup;
typedef void *WGPUCommandEncoder;
typedef void *WGPUComputePassEncoder;
typedef void *WGPUCommandBuffer;
typedef void *WGPUSampler;
typedef void *WGPUTextureView;
typedef void *WGPUSurface;

typedef enum WGPUSType {
  WGPUSType_ShaderSourceSPIRV = 0x00000001,
  WGPUSType_ShaderSourceWGSL  = 0x00000002,
  WGPUSType_Force32           = 0x7FFFFFFF
} WGPUSType;

typedef enum WGPUCallbackMode {
  WGPUCallbackMode_WaitAnyOnly        = 0x00000001,
  WGPUCallbackMode_AllowProcessEvents = 0x00000002,
  WGPUCallbackMode_AllowSpontaneous   = 0x00000003,
  WGPUCallbackMode_Force32            = 0x7FFFFFFF
} WGPUCallbackMode;

typedef uint32_t WGPUFeatureLevel;
typedef uint32_t WGPUPowerPreference;
typedef uint32_t WGPUBackendType;
typedef uint32_t WGPUAdapterType;
typedef uint32_t WGPUStatus;
typedef uint32_t WGPUWaitStatus;
typedef uint32_t WGPURequestAdapterStatus;
typedef uint32_t WGPURequestDeviceStatus;
typedef uint32_t WGPUMapAsyncStatus;
typedef uint32_t WGPUDeviceLostReason;
typedef uint32_t WGPUErrorType;
typedef uint32_t WGPUFeatureName;
typedef uint32_t WGPUInstanceFeatureName;

#define WGPU_STATUS_SUCCESS 1u
#define WGPU_POWER_HIGH_PERFORMANCE 2u
#define WGPU_INSTANCE_FEATURE_TIMED_WAIT_ANY 1u

#define WGPU_ERROR_FILTER_VALIDATION   1u
#define WGPU_ERROR_FILTER_OUT_OF_MEM   2u
#define WGPU_ERROR_FILTER_INTERNAL     3u

#define WGPU_POP_SCOPE_SUCCESS         1u
#define WGPU_ERROR_TYPE_NO_ERROR       1u

#define WGPU_LIMIT_U32_UNDEFINED       0xFFFFFFFFu
#define WGPU_LIMIT_U64_UNDEFINED       0xFFFFFFFFFFFFFFFFULL

#define WGPU_BUF_MAP_READ  ((WGPUFlags)0x00000001ULL)
#define WGPU_BUF_MAP_WRITE ((WGPUFlags)0x00000002ULL)
#define WGPU_BUF_COPY_SRC  ((WGPUFlags)0x00000004ULL)
#define WGPU_BUF_COPY_DST  ((WGPUFlags)0x00000008ULL)
#define WGPU_BUF_UNIFORM   ((WGPUFlags)0x00000040ULL)
#define WGPU_BUF_STORAGE   ((WGPUFlags)0x00000080ULL)

#define WGPU_MAP_READ      ((WGPUFlags)0x00000001ULL)

typedef struct WGPUStringView {
  const char *data;
  size_t length;
} WGPUStringView;

typedef struct WGPUChainedStruct {
  struct WGPUChainedStruct *next;
  WGPUSType sType;
} WGPUChainedStruct;

typedef struct WGPUFuture {
  uint64_t id;
} WGPUFuture;

typedef struct WGPUFutureWaitInfo {
  WGPUFuture future;
  WGPUBool completed;
} WGPUFutureWaitInfo;

typedef struct WGPUShaderSourceWGSL {
  WGPUChainedStruct chain;
  WGPUStringView code;
} WGPUShaderSourceWGSL;

typedef struct WGPUShaderModuleDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
} WGPUShaderModuleDescriptor;

typedef struct WGPUComputeState {
  WGPUChainedStruct *nextInChain;
  WGPUShaderModule module;
  WGPUStringView entryPoint;
  size_t constantCount;
  const void *constants;
} WGPUComputeState;

typedef struct WGPUComputePipelineDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
  WGPUPipelineLayout layout;
  WGPUComputeState compute;
} WGPUComputePipelineDescriptor;

typedef struct WGPUBufferDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
  WGPUFlags usage;
  uint64_t size;
  WGPUBool mappedAtCreation;
} WGPUBufferDescriptor;

typedef struct WGPUBindGroupEntry {
  WGPUChainedStruct *nextInChain;
  uint32_t binding;
  WGPUBuffer buffer;
  uint64_t offset;
  uint64_t size;
  WGPUSampler sampler;
  WGPUTextureView textureView;
} WGPUBindGroupEntry;

typedef struct WGPUBindGroupDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
  WGPUBindGroupLayout layout;
  size_t entryCount;
  const WGPUBindGroupEntry *entries;
} WGPUBindGroupDescriptor;

typedef struct WGPUCommandEncoderDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
} WGPUCommandEncoderDescriptor;

typedef struct WGPUComputePassDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
  const void *timestampWrites;
} WGPUComputePassDescriptor;

typedef struct WGPUCommandBufferDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
} WGPUCommandBufferDescriptor;

typedef struct WGPURequestAdapterOptions {
  WGPUChainedStruct *nextInChain;
  WGPUFeatureLevel featureLevel;
  WGPUPowerPreference powerPreference;
  WGPUBool forceFallbackAdapter;
  WGPUBackendType backendType;
  WGPUSurface compatibleSurface;
} WGPURequestAdapterOptions;

typedef void (*WGPURequestAdapterCallback)(
  WGPURequestAdapterStatus status, WGPUAdapter adapter,
  WGPUStringView message, void *userdata1, void *userdata2
);

typedef void (*WGPURequestDeviceCallback)(
  WGPURequestDeviceStatus status, WGPUDevice device,
  WGPUStringView message, void *userdata1, void *userdata2
);

typedef void (*WGPUBufferMapCallback)(
  WGPUMapAsyncStatus status, WGPUStringView message,
  void *userdata1, void *userdata2
);

typedef void (*WGPUDeviceLostCallback)(
  const WGPUDevice *device, WGPUDeviceLostReason reason,
  WGPUStringView message, void *userdata1, void *userdata2
);

typedef void (*WGPUUncapturedErrorCallback)(
  const WGPUDevice *device, WGPUErrorType type,
  WGPUStringView message, void *userdata1, void *userdata2
);

typedef struct WGPURequestAdapterCallbackInfo {
  WGPUChainedStruct *nextInChain;
  WGPUCallbackMode mode;
  WGPURequestAdapterCallback callback;
  void *userdata1;
  void *userdata2;
} WGPURequestAdapterCallbackInfo;

typedef struct WGPUQueueDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
} WGPUQueueDescriptor;

typedef struct WGPUDeviceLostCallbackInfo {
  WGPUChainedStruct *nextInChain;
  WGPUCallbackMode mode;
  WGPUDeviceLostCallback callback;
  void *userdata1;
  void *userdata2;
} WGPUDeviceLostCallbackInfo;

typedef struct WGPUUncapturedErrorCallbackInfo {
  WGPUChainedStruct *nextInChain;
  WGPUUncapturedErrorCallback callback;
  void *userdata1;
  void *userdata2;
} WGPUUncapturedErrorCallbackInfo;

typedef struct WGPUDeviceDescriptor {
  WGPUChainedStruct *nextInChain;
  WGPUStringView label;
  size_t requiredFeatureCount;
  const WGPUFeatureName *requiredFeatures;
  const void *requiredLimits;
  WGPUQueueDescriptor defaultQueue;
  WGPUDeviceLostCallbackInfo deviceLostCallbackInfo;
  WGPUUncapturedErrorCallbackInfo uncapturedErrorCallbackInfo;
} WGPUDeviceDescriptor;

typedef struct WGPURequestDeviceCallbackInfo {
  WGPUChainedStruct *nextInChain;
  WGPUCallbackMode mode;
  WGPURequestDeviceCallback callback;
  void *userdata1;
  void *userdata2;
} WGPURequestDeviceCallbackInfo;

typedef struct WGPUBufferMapCallbackInfo {
  WGPUChainedStruct *nextInChain;
  WGPUCallbackMode mode;
  WGPUBufferMapCallback callback;
  void *userdata1;
  void *userdata2;
} WGPUBufferMapCallbackInfo;

typedef struct WGPUAdapterInfo {
  WGPUChainedStruct *nextInChain;
  WGPUStringView vendor;
  WGPUStringView architecture;
  WGPUStringView device;
  WGPUStringView description;
  WGPUBackendType backendType;
  WGPUAdapterType adapterType;
  uint32_t vendorID;
  uint32_t deviceID;
  uint32_t subgroupMinSize;
  uint32_t subgroupMaxSize;
} WGPUAdapterInfo;

typedef struct WGPUInstanceLimits {
  WGPUChainedStruct *nextInChain;
  size_t timedWaitAnyMaxCount;
} WGPUInstanceLimits;

typedef struct WGPUInstanceDescriptor {
  WGPUChainedStruct *nextInChain;
  size_t requiredFeatureCount;
  const WGPUInstanceFeatureName *requiredFeatures;
  const WGPUInstanceLimits *requiredLimits;
} WGPUInstanceDescriptor;

typedef struct WGPULimits {
  WGPUChainedStruct *nextInChain;
  uint32_t maxTextureDimension1D;
  uint32_t maxTextureDimension2D;
  uint32_t maxTextureDimension3D;
  uint32_t maxTextureArrayLayers;
  uint32_t maxBindGroups;
  uint32_t maxBindGroupsPlusVertexBuffers;
  uint32_t maxBindingsPerBindGroup;
  uint32_t maxDynamicUniformBuffersPerPipelineLayout;
  uint32_t maxDynamicStorageBuffersPerPipelineLayout;
  uint32_t maxSampledTexturesPerShaderStage;
  uint32_t maxSamplersPerShaderStage;
  uint32_t maxStorageBuffersPerShaderStage;
  uint32_t maxStorageTexturesPerShaderStage;
  uint32_t maxUniformBuffersPerShaderStage;
  uint64_t maxUniformBufferBindingSize;
  uint64_t maxStorageBufferBindingSize;
  uint32_t minUniformBufferOffsetAlignment;
  uint32_t minStorageBufferOffsetAlignment;
  uint32_t maxVertexBuffers;
  uint64_t maxBufferSize;
  uint32_t maxVertexAttributes;
  uint32_t maxVertexBufferArrayStride;
  uint32_t maxInterStageShaderVariables;
  uint32_t maxColorAttachments;
  uint32_t maxColorAttachmentBytesPerSample;
  uint32_t maxComputeWorkgroupStorageSize;
  uint32_t maxComputeInvocationsPerWorkgroup;
  uint32_t maxComputeWorkgroupSizeX;
  uint32_t maxComputeWorkgroupSizeY;
  uint32_t maxComputeWorkgroupSizeZ;
  uint32_t maxComputeWorkgroupsPerDimension;
  uint32_t maxImmediateSize;
  uint32_t _future_pad[8];
} WGPULimits;

typedef void (*WGPUPopErrorScopeCallback)(
  uint32_t status, WGPUErrorType type, WGPUStringView message,
  void *userdata1, void *userdata2
);

typedef struct WGPUPopErrorScopeCallbackInfo {
  WGPUChainedStruct *nextInChain;
  WGPUCallbackMode mode;
  WGPUPopErrorScopeCallback callback;
  void *userdata1;
  void *userdata2;
} WGPUPopErrorScopeCallbackInfo;

/* Dynamic function pointer types */
typedef uint32_t (*pfn_wgpuGetVersion)(void);
typedef WGPUBool (*pfn_wgpuHasInstanceFeature)(WGPUInstanceFeatureName);
typedef WGPUInstance (*pfn_wgpuCreateInstance)(const WGPUInstanceDescriptor *);
typedef WGPUFuture (*pfn_wgpuInstanceRequestAdapter)(WGPUInstance, const WGPURequestAdapterOptions *, WGPURequestAdapterCallbackInfo);
typedef void (*pfn_wgpuInstanceProcessEvents)(WGPUInstance);
typedef WGPUWaitStatus (*pfn_wgpuInstanceWaitAny)(WGPUInstance, size_t, WGPUFutureWaitInfo *, uint64_t);
typedef void (*pfn_wgpuInstanceRelease)(WGPUInstance);
typedef WGPUStatus (*pfn_wgpuAdapterGetInfo)(WGPUAdapter, WGPUAdapterInfo *);
typedef void (*pfn_wgpuAdapterInfoFreeMembers)(WGPUAdapterInfo);
typedef WGPUFuture (*pfn_wgpuAdapterRequestDevice)(WGPUAdapter, const WGPUDeviceDescriptor *, WGPURequestDeviceCallbackInfo);
typedef void (*pfn_wgpuAdapterRelease)(WGPUAdapter);
typedef WGPUQueue (*pfn_wgpuDeviceGetQueue)(WGPUDevice);
typedef WGPUStatus (*pfn_wgpuDeviceGetLimits)(WGPUDevice, WGPULimits *);
typedef void (*pfn_wgpuDevicePushErrorScope)(WGPUDevice, uint32_t);
typedef WGPUFuture (*pfn_wgpuDevicePopErrorScope)(WGPUDevice, WGPUPopErrorScopeCallbackInfo);
typedef WGPUShaderModule (*pfn_wgpuDeviceCreateShaderModule)(WGPUDevice, const WGPUShaderModuleDescriptor *);
typedef WGPUComputePipeline (*pfn_wgpuDeviceCreateComputePipeline)(WGPUDevice, const WGPUComputePipelineDescriptor *);
typedef WGPUBuffer (*pfn_wgpuDeviceCreateBuffer)(WGPUDevice, const WGPUBufferDescriptor *);
typedef WGPUBindGroup (*pfn_wgpuDeviceCreateBindGroup)(WGPUDevice, const WGPUBindGroupDescriptor *);
typedef WGPUCommandEncoder (*pfn_wgpuDeviceCreateCommandEncoder)(WGPUDevice, const WGPUCommandEncoderDescriptor *);
typedef void (*pfn_wgpuDeviceRelease)(WGPUDevice);
typedef WGPUBool (*pfn_wgpuDevicePoll)(WGPUDevice, WGPUBool, const void *);
typedef WGPUBindGroupLayout (*pfn_wgpuComputePipelineGetBindGroupLayout)(WGPUComputePipeline, uint32_t);
typedef void (*pfn_wgpuComputePipelineRelease)(WGPUComputePipeline);
typedef void (*pfn_wgpuShaderModuleRelease)(WGPUShaderModule);
typedef void (*pfn_wgpuBindGroupLayoutRelease)(WGPUBindGroupLayout);
typedef void (*pfn_wgpuBindGroupRelease)(WGPUBindGroup);
typedef WGPUComputePassEncoder (*pfn_wgpuCommandEncoderBeginComputePass)(WGPUCommandEncoder, const WGPUComputePassDescriptor *);
typedef void (*pfn_wgpuCommandEncoderCopyBufferToBuffer)(WGPUCommandEncoder, WGPUBuffer, uint64_t, WGPUBuffer, uint64_t, uint64_t);
typedef WGPUCommandBuffer (*pfn_wgpuCommandEncoderFinish)(WGPUCommandEncoder, const WGPUCommandBufferDescriptor *);
typedef void (*pfn_wgpuCommandEncoderRelease)(WGPUCommandEncoder);
typedef void (*pfn_wgpuComputePassEncoderSetPipeline)(WGPUComputePassEncoder, WGPUComputePipeline);
typedef void (*pfn_wgpuComputePassEncoderSetBindGroup)(WGPUComputePassEncoder, uint32_t, WGPUBindGroup, size_t, const uint32_t *);
typedef void (*pfn_wgpuComputePassEncoderDispatchWorkgroups)(WGPUComputePassEncoder, uint32_t, uint32_t, uint32_t);
typedef void (*pfn_wgpuComputePassEncoderEnd)(WGPUComputePassEncoder);
typedef void (*pfn_wgpuComputePassEncoderRelease)(WGPUComputePassEncoder);
typedef void (*pfn_wgpuCommandBufferRelease)(WGPUCommandBuffer);
typedef void (*pfn_wgpuQueueWriteBuffer)(WGPUQueue, WGPUBuffer, uint64_t, const void *, size_t);
typedef void (*pfn_wgpuQueueSubmit)(WGPUQueue, size_t, const WGPUCommandBuffer *);
typedef void (*pfn_wgpuQueueRelease)(WGPUQueue);
typedef WGPUFuture (*pfn_wgpuBufferMapAsync)(WGPUBuffer, WGPUFlags, size_t, size_t, WGPUBufferMapCallbackInfo);
typedef const void *(*pfn_wgpuBufferGetConstMappedRange)(WGPUBuffer, size_t, size_t);
typedef void (*pfn_wgpuBufferUnmap)(WGPUBuffer);
typedef void (*pfn_wgpuBufferDestroy)(WGPUBuffer);
typedef void (*pfn_wgpuBufferRelease)(WGPUBuffer);

typedef struct WgpuFuncs {
  pfn_wgpuGetVersion fn_GetVersion;
  pfn_wgpuHasInstanceFeature fn_HasInstanceFeature;
  pfn_wgpuCreateInstance fn_CreateInstance;
  pfn_wgpuInstanceRequestAdapter fn_InstanceRequestAdapter;
  pfn_wgpuInstanceProcessEvents fn_InstanceProcessEvents;
  pfn_wgpuInstanceWaitAny fn_InstanceWaitAny;
  pfn_wgpuInstanceRelease fn_InstanceRelease;
  pfn_wgpuAdapterGetInfo fn_AdapterGetInfo;
  pfn_wgpuAdapterInfoFreeMembers fn_AdapterInfoFreeMembers;
  pfn_wgpuAdapterRequestDevice fn_AdapterRequestDevice;
  pfn_wgpuAdapterRelease fn_AdapterRelease;
  pfn_wgpuDeviceGetQueue fn_DeviceGetQueue;
  pfn_wgpuDeviceGetLimits fn_DeviceGetLimits;
  pfn_wgpuDevicePushErrorScope fn_DevicePushErrorScope;
  pfn_wgpuDevicePopErrorScope fn_DevicePopErrorScope;
  pfn_wgpuDeviceCreateShaderModule fn_DeviceCreateShaderModule;
  pfn_wgpuDeviceCreateComputePipeline fn_DeviceCreateComputePipeline;
  pfn_wgpuDeviceCreateBuffer fn_DeviceCreateBuffer;
  pfn_wgpuDeviceCreateBindGroup fn_DeviceCreateBindGroup;
  pfn_wgpuDeviceCreateCommandEncoder fn_DeviceCreateCommandEncoder;
  pfn_wgpuDeviceRelease fn_DeviceRelease;
  pfn_wgpuDevicePoll fn_DevicePoll;
  pfn_wgpuComputePipelineGetBindGroupLayout fn_ComputePipelineGetBindGroupLayout;
  pfn_wgpuComputePipelineRelease fn_ComputePipelineRelease;
  pfn_wgpuShaderModuleRelease fn_ShaderModuleRelease;
  pfn_wgpuBindGroupLayoutRelease fn_BindGroupLayoutRelease;
  pfn_wgpuBindGroupRelease fn_BindGroupRelease;
  pfn_wgpuCommandEncoderBeginComputePass fn_CommandEncoderBeginComputePass;
  pfn_wgpuCommandEncoderCopyBufferToBuffer fn_CommandEncoderCopyBufferToBuffer;
  pfn_wgpuCommandEncoderFinish fn_CommandEncoderFinish;
  pfn_wgpuCommandEncoderRelease fn_CommandEncoderRelease;
  pfn_wgpuComputePassEncoderSetPipeline fn_ComputePassEncoderSetPipeline;
  pfn_wgpuComputePassEncoderSetBindGroup fn_ComputePassEncoderSetBindGroup;
  pfn_wgpuComputePassEncoderDispatchWorkgroups fn_ComputePassEncoderDispatchWorkgroups;
  pfn_wgpuComputePassEncoderEnd fn_ComputePassEncoderEnd;
  pfn_wgpuComputePassEncoderRelease fn_ComputePassEncoderRelease;
  pfn_wgpuCommandBufferRelease fn_CommandBufferRelease;
  pfn_wgpuQueueWriteBuffer fn_QueueWriteBuffer;
  pfn_wgpuQueueSubmit fn_QueueSubmit;
  pfn_wgpuQueueRelease fn_QueueRelease;
  pfn_wgpuBufferMapAsync fn_BufferMapAsync;
  pfn_wgpuBufferGetConstMappedRange fn_BufferGetConstMappedRange;
  pfn_wgpuBufferUnmap fn_BufferUnmap;
  pfn_wgpuBufferDestroy fn_BufferDestroy;
  pfn_wgpuBufferRelease fn_BufferRelease;
} WgpuFuncs;

/* ============================================================================
 * Runtime WebGPU State & Generation-Checked Handle Pools
 * ============================================================================ */

#define MAX_GPU_BUFFERS   4096
#define MAX_GPU_PIPELINES 256
#define MAX_BINDINGS      16

typedef struct {
  WGPUBuffer buf;
  uint64_t size;
  uint32_t gen;
  int is_uniform;
  int in_use;
  int batch_used;
} GpuBufSlot;

typedef struct {
  WGPUComputePipeline pipeline;
  WGPUBindGroupLayout layout0;
  uint64_t hash;
  char *wgsl;
  size_t wgsl_len;
  char *entry;
  size_t entry_len;
  uint32_t gen;
  int in_use;
} GpuPipeSlot;

static struct {
  int initialized;
  int simd_level; /* 0=portable, 1=AVX2+FMA, 2=AVX512F */
  int ready;
  int has_timed_wait_any;
  uint32_t handle_epoch;
  dynlib_t lib;

  WgpuFuncs fn;

  /* Active WebGPU objects */
  WGPUInstance instance;
  WGPUAdapter adapter;
  WGPUDevice device;
  WGPUQueue queue;

  /* Queried device limits */
  uint32_t max_wg_per_dim;
  uint64_t max_storage_binding_size;
  uint64_t max_uniform_binding_size;
  uint64_t max_buffer_size;

  /* Reusable staging readback buffer */
  WGPUBuffer staging_buf;
  uint64_t staging_cap;

  /* Active multi-pass command batching state */
  WGPUCommandEncoder batch_enc;
  int batch_depth;
  int batch_failed;
  WGPUBuffer deferred_destroy[256];
  int deferred_count;

  /* Native CPU fallback thread count (1..8) */
  int num_threads;

  /* Resource pools */
  GpuBufSlot buffers[MAX_GPU_BUFFERS];
  GpuPipeSlot pipelines[MAX_GPU_PIPELINES];

  char info_str[256];
  char last_err[512];
  int had_error;
} g_wgpu = {0};

static void set_error_msg(const char *msg, size_t len) {
  if (!msg) return;
  if (len == WGPU_STRLEN) len = strlen(msg);
  if (len >= sizeof(g_wgpu.last_err)) len = sizeof(g_wgpu.last_err) - 1;
  memcpy(g_wgpu.last_err, msg, len);
  g_wgpu.last_err[len] = '\0';
  ATOMIC_STORE_I32(&g_wgpu.had_error, 1);
}

static void on_uncaptured_error(
  const WGPUDevice *device, WGPUErrorType type,
  WGPUStringView message, void *userdata1, void *userdata2
) {
  (void)device; (void)type; (void)userdata1; (void)userdata2;
  if (message.data && message.length > 0) {
    set_error_msg(message.data, message.length);
  } else {
    set_error_msg("WebGPU uncaptured error", WGPU_STRLEN);
  }
}

static void on_device_lost(
  const WGPUDevice *device, WGPUDeviceLostReason reason,
  WGPUStringView message, void *userdata1, void *userdata2
) {
  (void)device; (void)reason; (void)userdata1; (void)userdata2;
  if (message.data && message.length > 0) {
    set_error_msg(message.data, message.length);
  }
}

/* Heap-allocated callback state structs: state = 0 (pending), 1 (done), 2 (abandoned) */
typedef struct {
  int state;
  WGPURequestAdapterStatus status;
  WGPUAdapter adapter;
  pfn_wgpuAdapterRelease release_fn;
} AdapterReqState;

static void on_adapter_ready(
  WGPURequestAdapterStatus status, WGPUAdapter adapter,
  WGPUStringView message, void *userdata1, void *userdata2
) {
  (void)userdata2;
  AdapterReqState *st = (AdapterReqState *)userdata1;
  if (!st) return;
  st->status = status;
  st->adapter = adapter;
  if (status != WGPU_STATUS_SUCCESS && message.data) {
    set_error_msg(message.data, message.length);
  }
  int prev = ATOMIC_XCHG_I32(&st->state, 1);
  if (prev == 2) {
    if (adapter && st->release_fn) st->release_fn(adapter);
    free(st);
  }
}

typedef struct {
  int state;
  WGPURequestDeviceStatus status;
  WGPUDevice device;
  pfn_wgpuDeviceRelease release_fn;
} DeviceReqState;

static void on_device_ready(
  WGPURequestDeviceStatus status, WGPUDevice device,
  WGPUStringView message, void *userdata1, void *userdata2
) {
  (void)userdata2;
  DeviceReqState *st = (DeviceReqState *)userdata1;
  if (!st) return;
  st->status = status;
  st->device = device;
  if (status != WGPU_STATUS_SUCCESS && message.data) {
    set_error_msg(message.data, message.length);
  }
  int prev = ATOMIC_XCHG_I32(&st->state, 1);
  if (prev == 2) {
    if (device && st->release_fn) st->release_fn(device);
    free(st);
  }
}

typedef struct {
  int state;
  WGPUMapAsyncStatus status;
} MapReqState;

static void on_buffer_mapped(
  WGPUMapAsyncStatus status, WGPUStringView message,
  void *userdata1, void *userdata2
) {
  (void)userdata2;
  MapReqState *st = (MapReqState *)userdata1;
  if (!st) return;
  st->status = status;
  if (status != WGPU_STATUS_SUCCESS && message.data) {
    set_error_msg(message.data, message.length);
  }
  int prev = ATOMIC_XCHG_I32(&st->state, 1);
  if (prev == 2) {
    free(st);
  }
}

typedef struct {
  int state;
  uint32_t pop_status;
  WGPUErrorType err_type;
  char msg[256];
} ErrorScopeState;

static void on_error_scope_popped(
  uint32_t status, WGPUErrorType type, WGPUStringView message,
  void *userdata1, void *userdata2
) {
  (void)userdata2;
  ErrorScopeState *st = (ErrorScopeState *)userdata1;
  if (!st) return;
  st->pop_status = status;
  st->err_type = type;
  st->msg[0] = '\0';
  if (message.data) {
    size_t len = (message.length == WGPU_STRLEN) ? strlen(message.data) : message.length;
    if (len >= sizeof(st->msg)) len = sizeof(st->msg) - 1;
    memcpy(st->msg, message.data, len);
    st->msg[len] = '\0';
  }
  int prev = ATOMIC_XCHG_I32(&st->state, 1);
  if (prev == 2) {
    free(st);
  }
}

static void wgpu_wait_future(WGPUFuture fut, int *state_ptr, uint64_t timeout_ns, int wait_device) {
  if (ATOMIC_LOAD_I32(state_ptr) != 0) return;
  if (wait_device && g_wgpu.device && g_wgpu.fn.fn_DevicePoll) {
    g_wgpu.fn.fn_DevicePoll(g_wgpu.device, 1, NULL);
    if (ATOMIC_LOAD_I32(state_ptr) != 0) return;
  }
  if (g_wgpu.instance && g_wgpu.fn.fn_InstanceWaitAny) {
    WGPUFutureWaitInfo wi = { fut, 0 };
    uint64_t wait_t = g_wgpu.has_timed_wait_any ? timeout_ns : 0ULL;
    g_wgpu.fn.fn_InstanceWaitAny(g_wgpu.instance, 1, &wi, wait_t);
    if (ATOMIC_LOAD_I32(state_ptr) != 0) return;
  }
  int max_iters = (timeout_ns > 0) ? 2000 : 16;
  for (int iter = 0; iter < max_iters && ATOMIC_LOAD_I32(state_ptr) == 0; iter++) {
    if (g_wgpu.device && g_wgpu.fn.fn_DevicePoll) {
      g_wgpu.fn.fn_DevicePoll(g_wgpu.device, wait_device ? 1 : 0, NULL);
    }
    if (g_wgpu.instance && g_wgpu.fn.fn_InstanceProcessEvents) {
      g_wgpu.fn.fn_InstanceProcessEvents(g_wgpu.instance);
    }
    if (ATOMIC_LOAD_I32(state_ptr) != 0) return;
    if (g_wgpu.instance && g_wgpu.fn.fn_InstanceWaitAny) {
      WGPUFutureWaitInfo wi = { fut, 0 };
      g_wgpu.fn.fn_InstanceWaitAny(g_wgpu.instance, 1, &wi, 0ULL);
    }
    if (ATOMIC_LOAD_I32(state_ptr) != 0) return;
    if (timeout_ns > 0 && iter >= 4) {
      sleep_ms(1);
    }
  }
}

static int wgpu_scope_push(uint32_t filter) {
  if (!g_wgpu.device || !g_wgpu.fn.fn_DevicePushErrorScope || !g_wgpu.fn.fn_DevicePopErrorScope) {
    return 0;
  }
  g_wgpu.fn.fn_DevicePushErrorScope(g_wgpu.device, filter);
  return 1;
}

static int wgpu_scope_pop(int pushed, uint64_t timeout_ns) {
  if (!pushed) {
    return ATOMIC_LOAD_I32(&g_wgpu.had_error) ? -1 : 0;
  }
  ErrorScopeState *st = (ErrorScopeState *)calloc(1, sizeof(ErrorScopeState));
  if (!st) return -1;
  WGPUPopErrorScopeCallbackInfo cb;
  memset(&cb, 0, sizeof(cb));
  cb.mode = WGPUCallbackMode_AllowSpontaneous;
  cb.callback = on_error_scope_popped;
  cb.userdata1 = st;
  WGPUFuture fut = g_wgpu.fn.fn_DevicePopErrorScope(g_wgpu.device, cb);
  wgpu_wait_future(fut, &st->state, timeout_ns, 0);
  int prev = ATOMIC_XCHG_I32(&st->state, 2);
  if (prev != 1) {
    set_error_msg("WebGPU error scope timed out", WGPU_STRLEN);
    return -1;
  }
  int failed = 0;
  if (st->pop_status != WGPU_POP_SCOPE_SUCCESS || st->err_type != WGPU_ERROR_TYPE_NO_ERROR) {
    if (st->msg[0] != '\0') {
      set_error_msg(st->msg, WGPU_STRLEN);
    } else {
      set_error_msg("WebGPU validation/OOM error", WGPU_STRLEN);
    }
    failed = 1;
  }
  free(st);
  return failed ? -1 : 0;
}

static uint32_t next_handle_gen(void) {
  g_wgpu.handle_epoch = (g_wgpu.handle_epoch % 0x7FFEu) + 1u;
  return g_wgpu.handle_epoch;
}

static int32_t encode_handle(uint32_t slot, uint32_t gen) {
  return (int32_t)(((gen & 0x7FFFu) << 16) | ((slot + 1u) & 0xFFFFu));
}

static GpuBufSlot *get_buf_slot(int32_t handle) {
  if (handle <= 0) return NULL;
  uint32_t idx1 = (uint32_t)handle & 0xFFFFu;
  uint32_t gen = ((uint32_t)handle >> 16) & 0x7FFFu;
  if (idx1 == 0u || idx1 > (uint32_t)MAX_GPU_BUFFERS || gen == 0u) return NULL;
  GpuBufSlot *s = &g_wgpu.buffers[idx1 - 1u];
  if (!s->in_use || !s->buf || s->gen != gen) return NULL;
  return s;
}

static GpuPipeSlot *get_pipe_slot(int32_t handle) {
  if (handle <= 0) return NULL;
  uint32_t idx1 = (uint32_t)handle & 0xFFFFu;
  uint32_t gen = ((uint32_t)handle >> 16) & 0x7FFFu;
  if (idx1 == 0u || idx1 > (uint32_t)MAX_GPU_PIPELINES || gen == 0u) return NULL;
  GpuPipeSlot *s = &g_wgpu.pipelines[idx1 - 1u];
  if (!s->in_use || !s->pipeline || !s->layout0 || s->gen != gen) return NULL;
  return s;
}

static uint64_t fnv1a_hash(const char *s, size_t n, uint64_t seed) {
  uint64_t h = seed;
  for (size_t i = 0; i < n; i++) {
    h ^= (uint8_t)s[i];
    h *= 1099511628211ULL;
  }
  return h;
}

static void detect_simd(void) {
#if MOONSCI_X86_SIMD
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
    int has_osxsave = (ecx & (1u << 27)) != 0;
    int has_avx     = (ecx & (1u << 28)) != 0;
    int has_fma     = (ecx & (1u << 12)) != 0;
    if (has_osxsave && has_avx) {
      unsigned int xcr0_lo = 0, xcr0_hi = 0;
      __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
      int os_avx = ((xcr0_lo & 0x6u) == 0x6u);
      int os_avx512 = ((xcr0_lo & 0xE6u) == 0xE6u);
      if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        int has_avx2 = (ebx & (1u << 5)) != 0;
        int has_avx512f = (ebx & (1u << 16)) != 0;
        if (os_avx512 && has_avx512f) {
          g_wgpu.simd_level = 2;
          return;
        }
        if (os_avx && has_avx2 && has_fma) {
          g_wgpu.simd_level = 1;
          return;
        }
      }
    }
  }
#endif
  g_wgpu.simd_level = 0;
}

static void drain_deferred_destroys(void) {
  for (int i = 0; i < g_wgpu.deferred_count; i++) {
    WGPUBuffer b = g_wgpu.deferred_destroy[i];
    if (b) {
      if (g_wgpu.fn.fn_BufferDestroy) g_wgpu.fn.fn_BufferDestroy(b);
      if (g_wgpu.fn.fn_BufferRelease) g_wgpu.fn.fn_BufferRelease(b);
    }
    g_wgpu.deferred_destroy[i] = NULL;
  }
  g_wgpu.deferred_count = 0;
}

static int flush_batch_encoder(int reopen) {
  if (!g_wgpu.batch_enc) {
    drain_deferred_destroys();
    return g_wgpu.batch_failed ? -1 : 0;
  }
  WGPUCommandEncoder enc = g_wgpu.batch_enc;
  g_wgpu.batch_enc = NULL;
  int prev_failed = g_wgpu.batch_failed;
  g_wgpu.batch_failed = 0;

  int sv1 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUCommandBufferDescriptor cbdesc;
  memset(&cbdesc, 0, sizeof(cbdesc));
  WGPUCommandBuffer cmd = g_wgpu.fn.fn_CommandEncoderFinish(enc, &cbdesc);
  g_wgpu.fn.fn_CommandEncoderRelease(enc);
  int ev1 = wgpu_scope_pop(sv1, 1000000000ULL);
  int rc = 0;
  if (prev_failed || ev1 != 0 || !cmd) {
    if (cmd) g_wgpu.fn.fn_CommandBufferRelease(cmd);
    rc = -1;
  } else {
    int sv2 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
    g_wgpu.fn.fn_QueueSubmit(g_wgpu.queue, 1, &cmd);
    g_wgpu.fn.fn_CommandBufferRelease(cmd);
    if (wgpu_scope_pop(sv2, 1000000000ULL) != 0) rc = -1;
  }
  drain_deferred_destroys();
  for (int i = 0; i < MAX_GPU_BUFFERS; i++) {
    g_wgpu.buffers[i].batch_used = 0;
  }

  if (reopen && g_wgpu.ready && g_wgpu.batch_depth > 0) {
    int sv3 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
    WGPUCommandEncoderDescriptor edesc;
    memset(&edesc, 0, sizeof(edesc));
    g_wgpu.batch_enc = g_wgpu.fn.fn_DeviceCreateCommandEncoder(g_wgpu.device, &edesc);
    if (wgpu_scope_pop(sv3, 1000000000ULL) != 0 || !g_wgpu.batch_enc) {
      if (g_wgpu.batch_enc) {
        g_wgpu.fn.fn_CommandEncoderRelease(g_wgpu.batch_enc);
        g_wgpu.batch_enc = NULL;
      }
      g_wgpu.batch_failed = 1;
      rc = -1;
    }
  }
  return rc;
}

static void cleanup_wgpu_state(void) {
  if (g_wgpu.batch_enc) {
    if (g_wgpu.fn.fn_CommandEncoderRelease) g_wgpu.fn.fn_CommandEncoderRelease(g_wgpu.batch_enc);
    g_wgpu.batch_enc = NULL;
  }
  g_wgpu.batch_depth = 0;
  g_wgpu.batch_failed = 0;
  drain_deferred_destroys();
  for (int i = 0; i < MAX_GPU_BUFFERS; i++) {
    if (g_wgpu.buffers[i].in_use) {
      if (g_wgpu.buffers[i].buf) {
        if (g_wgpu.fn.fn_BufferDestroy) g_wgpu.fn.fn_BufferDestroy(g_wgpu.buffers[i].buf);
        if (g_wgpu.fn.fn_BufferRelease) g_wgpu.fn.fn_BufferRelease(g_wgpu.buffers[i].buf);
      }
      memset(&g_wgpu.buffers[i], 0, sizeof(GpuBufSlot));
    }
  }
  for (int i = 0; i < MAX_GPU_PIPELINES; i++) {
    if (g_wgpu.pipelines[i].in_use) {
      if (g_wgpu.pipelines[i].layout0 && g_wgpu.fn.fn_BindGroupLayoutRelease)
        g_wgpu.fn.fn_BindGroupLayoutRelease(g_wgpu.pipelines[i].layout0);
      if (g_wgpu.pipelines[i].pipeline && g_wgpu.fn.fn_ComputePipelineRelease)
        g_wgpu.fn.fn_ComputePipelineRelease(g_wgpu.pipelines[i].pipeline);
      free(g_wgpu.pipelines[i].wgsl);
      free(g_wgpu.pipelines[i].entry);
      memset(&g_wgpu.pipelines[i], 0, sizeof(GpuPipeSlot));
    }
  }
  if (g_wgpu.staging_buf) {
    if (g_wgpu.fn.fn_BufferDestroy) g_wgpu.fn.fn_BufferDestroy(g_wgpu.staging_buf);
    if (g_wgpu.fn.fn_BufferRelease) g_wgpu.fn.fn_BufferRelease(g_wgpu.staging_buf);
    g_wgpu.staging_buf = NULL;
    g_wgpu.staging_cap = 0;
  }
  if (g_wgpu.queue && g_wgpu.fn.fn_QueueRelease) { g_wgpu.fn.fn_QueueRelease(g_wgpu.queue); g_wgpu.queue = NULL; }
  if (g_wgpu.device && g_wgpu.fn.fn_DeviceRelease) { g_wgpu.fn.fn_DeviceRelease(g_wgpu.device); g_wgpu.device = NULL; }
  if (g_wgpu.adapter && g_wgpu.fn.fn_AdapterRelease) { g_wgpu.fn.fn_AdapterRelease(g_wgpu.adapter); g_wgpu.adapter = NULL; }
  if (g_wgpu.instance && g_wgpu.fn.fn_InstanceRelease) { g_wgpu.fn.fn_InstanceRelease(g_wgpu.instance); g_wgpu.instance = NULL; }
  g_wgpu.ready = 0;
  g_wgpu.has_timed_wait_any = 0;
  /* Advance generation epoch so handles from a prior device never alias */
  g_wgpu.handle_epoch = ((g_wgpu.handle_epoch + 17u) % 0x7FFEu) + 1u;
}

static int try_load_wgpu_path(const char *path) {
  dynlib_t lib = dyn_open(path);
  if (!lib) return 0;

  /* Resolve all symbols into a temporary struct before touching any active device */
  WgpuFuncs f;
  memset(&f, 0, sizeof(f));

#define LOAD_REQ(field, sym) \
  do { \
    f.field = (pfn_##sym)dyn_sym(lib, #sym); \
    if (!f.field) { dyn_close(lib); return 0; } \
  } while (0)

#define LOAD_OPT(field, sym) \
  do { f.field = (pfn_##sym)dyn_sym(lib, #sym); } while (0)

  LOAD_OPT(fn_GetVersion, wgpuGetVersion);
  if (f.fn_GetVersion) {
    uint32_t ver = f.fn_GetVersion();
    /* Require wgpu-native v24+ (Futures / WGPUStringView ABI) to avoid ABI mismatch crashes */
    if (ver < 0x18000000u) {
      dyn_close(lib);
      return 0;
    }
  }

  /* Require wgpuInstanceWaitAny (only present in webgpu.h v24+ Futures ABI) */
  LOAD_OPT(fn_HasInstanceFeature, wgpuHasInstanceFeature);
  LOAD_REQ(fn_InstanceWaitAny, wgpuInstanceWaitAny);
  LOAD_REQ(fn_CreateInstance, wgpuCreateInstance);
  LOAD_REQ(fn_InstanceRequestAdapter, wgpuInstanceRequestAdapter);
  LOAD_OPT(fn_InstanceProcessEvents, wgpuInstanceProcessEvents);
  LOAD_REQ(fn_InstanceRelease, wgpuInstanceRelease);
  LOAD_OPT(fn_AdapterGetInfo, wgpuAdapterGetInfo);
  LOAD_OPT(fn_AdapterInfoFreeMembers, wgpuAdapterInfoFreeMembers);
  LOAD_REQ(fn_AdapterRequestDevice, wgpuAdapterRequestDevice);
  LOAD_REQ(fn_AdapterRelease, wgpuAdapterRelease);
  LOAD_REQ(fn_DeviceGetQueue, wgpuDeviceGetQueue);
  LOAD_OPT(fn_DeviceGetLimits, wgpuDeviceGetLimits);
  LOAD_OPT(fn_DevicePushErrorScope, wgpuDevicePushErrorScope);
  LOAD_OPT(fn_DevicePopErrorScope, wgpuDevicePopErrorScope);
  LOAD_REQ(fn_DeviceCreateShaderModule, wgpuDeviceCreateShaderModule);
  LOAD_REQ(fn_DeviceCreateComputePipeline, wgpuDeviceCreateComputePipeline);
  LOAD_REQ(fn_DeviceCreateBuffer, wgpuDeviceCreateBuffer);
  LOAD_REQ(fn_DeviceCreateBindGroup, wgpuDeviceCreateBindGroup);
  LOAD_REQ(fn_DeviceCreateCommandEncoder, wgpuDeviceCreateCommandEncoder);
  LOAD_REQ(fn_DeviceRelease, wgpuDeviceRelease);
  LOAD_OPT(fn_DevicePoll, wgpuDevicePoll);
  LOAD_REQ(fn_ComputePipelineGetBindGroupLayout, wgpuComputePipelineGetBindGroupLayout);
  LOAD_REQ(fn_ComputePipelineRelease, wgpuComputePipelineRelease);
  LOAD_REQ(fn_ShaderModuleRelease, wgpuShaderModuleRelease);
  LOAD_REQ(fn_BindGroupLayoutRelease, wgpuBindGroupLayoutRelease);
  LOAD_REQ(fn_BindGroupRelease, wgpuBindGroupRelease);
  LOAD_REQ(fn_CommandEncoderBeginComputePass, wgpuCommandEncoderBeginComputePass);
  LOAD_REQ(fn_CommandEncoderCopyBufferToBuffer, wgpuCommandEncoderCopyBufferToBuffer);
  LOAD_REQ(fn_CommandEncoderFinish, wgpuCommandEncoderFinish);
  LOAD_REQ(fn_CommandEncoderRelease, wgpuCommandEncoderRelease);
  LOAD_REQ(fn_ComputePassEncoderSetPipeline, wgpuComputePassEncoderSetPipeline);
  LOAD_REQ(fn_ComputePassEncoderSetBindGroup, wgpuComputePassEncoderSetBindGroup);
  LOAD_REQ(fn_ComputePassEncoderDispatchWorkgroups, wgpuComputePassEncoderDispatchWorkgroups);
  LOAD_REQ(fn_ComputePassEncoderEnd, wgpuComputePassEncoderEnd);
  LOAD_REQ(fn_ComputePassEncoderRelease, wgpuComputePassEncoderRelease);
  LOAD_REQ(fn_CommandBufferRelease, wgpuCommandBufferRelease);
  LOAD_REQ(fn_QueueWriteBuffer, wgpuQueueWriteBuffer);
  LOAD_REQ(fn_QueueSubmit, wgpuQueueSubmit);
  LOAD_REQ(fn_QueueRelease, wgpuQueueRelease);
  LOAD_REQ(fn_BufferMapAsync, wgpuBufferMapAsync);
  LOAD_REQ(fn_BufferGetConstMappedRange, wgpuBufferGetConstMappedRange);
  LOAD_REQ(fn_BufferUnmap, wgpuBufferUnmap);
  LOAD_REQ(fn_BufferDestroy, wgpuBufferDestroy);
  LOAD_REQ(fn_BufferRelease, wgpuBufferRelease);

#undef LOAD_REQ
#undef LOAD_OPT

  /* Tear down previous device only after new library symbols & ABI are verified */
  cleanup_wgpu_state();
  if (g_wgpu.lib) { dyn_close(g_wgpu.lib); g_wgpu.lib = NULL; }

  g_wgpu.fn = f;
  g_wgpu.lib = lib;
  ATOMIC_STORE_I32(&g_wgpu.had_error, 0);
  g_wgpu.last_err[0] = '\0';

  /* Enable TimedWaitAny only on non-wgpu-native backends (e.g. Dawn) that advertise it;
   * wgpu-native panics on TimedWaitAny / wgpuHasInstanceFeature and uses wgpuDevicePoll instead. */
  g_wgpu.has_timed_wait_any = 0;
  if (!g_wgpu.fn.fn_GetVersion &&
      g_wgpu.fn.fn_HasInstanceFeature &&
      g_wgpu.fn.fn_HasInstanceFeature(WGPU_INSTANCE_FEATURE_TIMED_WAIT_ANY)) {
    WGPUInstanceFeatureName timed_feat = WGPU_INSTANCE_FEATURE_TIMED_WAIT_ANY;
    WGPUInstanceLimits ilim;
    memset(&ilim, 0, sizeof(ilim));
    ilim.timedWaitAnyMaxCount = 1;
    WGPUInstanceDescriptor idesc;
    memset(&idesc, 0, sizeof(idesc));
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = &timed_feat;
    idesc.requiredLimits = &ilim;
    g_wgpu.instance = g_wgpu.fn.fn_CreateInstance(&idesc);
    if (g_wgpu.instance) {
      g_wgpu.has_timed_wait_any = 1;
    }
  }
  if (!g_wgpu.instance) {
    g_wgpu.instance = g_wgpu.fn.fn_CreateInstance(NULL);
  }
  if (!g_wgpu.instance) {
    cleanup_wgpu_state();
    return 0;
  }

  /* Request Adapter with heap-allocated callback state */
  WGPURequestAdapterOptions aopt;
  memset(&aopt, 0, sizeof(aopt));
  aopt.powerPreference = WGPU_POWER_HIGH_PERFORMANCE;

  AdapterReqState *ast = (AdapterReqState *)calloc(1, sizeof(AdapterReqState));
  if (!ast) {
    cleanup_wgpu_state();
    return 0;
  }
  ast->release_fn = g_wgpu.fn.fn_AdapterRelease;

  WGPURequestAdapterCallbackInfo acb;
  memset(&acb, 0, sizeof(acb));
  acb.mode = WGPUCallbackMode_AllowSpontaneous;
  acb.callback = on_adapter_ready;
  acb.userdata1 = ast;

  WGPUFuture afut = g_wgpu.fn.fn_InstanceRequestAdapter(g_wgpu.instance, &aopt, acb);
  wgpu_wait_future(afut, &ast->state, 5000000000ULL, 0);
  int aprev = ATOMIC_XCHG_I32(&ast->state, 2);
  if (aprev != 1) {
    set_error_msg("WebGPU adapter request timed out", WGPU_STRLEN);
    cleanup_wgpu_state();
    return 0;
  }
  WGPURequestAdapterStatus astatus = ast->status;
  WGPUAdapter adapter = ast->adapter;
  free(ast);
  if (astatus != WGPU_STATUS_SUCCESS || !adapter) {
    cleanup_wgpu_state();
    return 0;
  }
  g_wgpu.adapter = adapter;

  /* Query Adapter Info */
  snprintf(g_wgpu.info_str, sizeof(g_wgpu.info_str), "WebGPU (native)");
  if (g_wgpu.fn.fn_AdapterGetInfo) {
    WGPUAdapterInfo info;
    memset(&info, 0, sizeof(info));
    if (g_wgpu.fn.fn_AdapterGetInfo(g_wgpu.adapter, &info) == WGPU_STATUS_SUCCESS) {
      const char *dev = "GPU";
      size_t dlen = 3;
      if (info.device.data) {
        size_t raw_len = (info.device.length == WGPU_STRLEN) ? strlen(info.device.data) : info.device.length;
        if (raw_len > 0) {
          dev = info.device.data;
          dlen = raw_len > 120 ? 120 : raw_len;
        }
      }
      const char *bname = "WebGPU";
      switch (info.backendType) {
        case 1: bname = "WebGPU/Null"; break;
        case 2: bname = "WebGPU/WebGPU"; break;
        case 3: bname = "WebGPU/D3D11"; break;
        case 4: bname = "WebGPU/D3D12"; break;
        case 5: bname = "WebGPU/Metal"; break;
        case 6: bname = "WebGPU/Vulkan"; break;
        case 7: bname = "WebGPU/OpenGL"; break;
        case 8: bname = "WebGPU/OpenGLES"; break;
        default: bname = "WebGPU/Native"; break;
      }
      snprintf(g_wgpu.info_str, sizeof(g_wgpu.info_str), "%s (%.*s)", bname, (int)dlen, dev);
      if (g_wgpu.fn.fn_AdapterInfoFreeMembers) {
        g_wgpu.fn.fn_AdapterInfoFreeMembers(info);
      }
    }
  }

  /* Request Device with heap-allocated callback state */
  WGPUDeviceDescriptor ddesc;
  memset(&ddesc, 0, sizeof(ddesc));
  ddesc.label.data = "moonScienceCore";
  ddesc.label.length = 15;
  ddesc.defaultQueue.label.data = "main";
  ddesc.defaultQueue.label.length = 4;
  ddesc.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
  ddesc.deviceLostCallbackInfo.callback = on_device_lost;
  ddesc.uncapturedErrorCallbackInfo.callback = on_uncaptured_error;

  DeviceReqState *dst = (DeviceReqState *)calloc(1, sizeof(DeviceReqState));
  if (!dst) {
    cleanup_wgpu_state();
    return 0;
  }
  dst->release_fn = g_wgpu.fn.fn_DeviceRelease;

  WGPURequestDeviceCallbackInfo dcb;
  memset(&dcb, 0, sizeof(dcb));
  dcb.mode = WGPUCallbackMode_AllowSpontaneous;
  dcb.callback = on_device_ready;
  dcb.userdata1 = dst;

  WGPUFuture dfut = g_wgpu.fn.fn_AdapterRequestDevice(g_wgpu.adapter, &ddesc, dcb);
  wgpu_wait_future(dfut, &dst->state, 5000000000ULL, 0);
  int dprev = ATOMIC_XCHG_I32(&dst->state, 2);
  if (dprev != 1) {
    set_error_msg("WebGPU device request timed out", WGPU_STRLEN);
    cleanup_wgpu_state();
    return 0;
  }
  WGPURequestDeviceStatus dstatus = dst->status;
  WGPUDevice device = dst->device;
  free(dst);
  if (dstatus != WGPU_STATUS_SUCCESS || !device) {
    cleanup_wgpu_state();
    return 0;
  }

  g_wgpu.device = device;
  g_wgpu.queue = g_wgpu.fn.fn_DeviceGetQueue(g_wgpu.device);
  if (!g_wgpu.queue) {
    cleanup_wgpu_state();
    return 0;
  }

  /* Query actual device limits (defaulting to WebGPU minimum-guaranteed spec limits) */
  g_wgpu.max_wg_per_dim = 65535u;
  g_wgpu.max_storage_binding_size = 134217728ULL; /* 128 MiB */
  g_wgpu.max_uniform_binding_size = 65536ULL;     /* 64 KiB */
  g_wgpu.max_buffer_size = 268435456ULL;          /* 256 MiB */
  if (g_wgpu.fn.fn_DeviceGetLimits) {
    WGPULimits lim;
    memset(&lim, 0, sizeof(lim));
    if (g_wgpu.fn.fn_DeviceGetLimits(g_wgpu.device, &lim) == WGPU_STATUS_SUCCESS) {
      if (lim.maxComputeWorkgroupsPerDimension > 0u && lim.maxComputeWorkgroupsPerDimension != WGPU_LIMIT_U32_UNDEFINED) {
        g_wgpu.max_wg_per_dim = lim.maxComputeWorkgroupsPerDimension;
      }
      if (lim.maxStorageBufferBindingSize > 0ULL && lim.maxStorageBufferBindingSize != WGPU_LIMIT_U64_UNDEFINED) {
        g_wgpu.max_storage_binding_size = lim.maxStorageBufferBindingSize;
      }
      if (lim.maxUniformBufferBindingSize > 0ULL && lim.maxUniformBufferBindingSize != WGPU_LIMIT_U64_UNDEFINED) {
        g_wgpu.max_uniform_binding_size = lim.maxUniformBufferBindingSize;
      }
      if (lim.maxBufferSize > 0ULL && lim.maxBufferSize != WGPU_LIMIT_U64_UNDEFINED) {
        g_wgpu.max_buffer_size = lim.maxBufferSize;
      }
    }
  }

  g_wgpu.ready = 1;
  return 1;
}

static void detect_threads(void) {
  int nt = 1;
#if MOONSCI_PTHREADS
  const char *env = getenv("MOONSCI_NUM_THREADS");
  if (env && env[0] != '\0') {
    char *endp = NULL;
    long parsed = strtol(env, &endp, 10);
    if (endp != env) {
      if (parsed < 1L) nt = 1;
      else if (parsed > 8L) nt = 8;
      else nt = (int)parsed;
    }
  } else {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    nt = (ncpu > 1) ? (int)ncpu : 1;
  }
  if (nt < 1) nt = 1;
  if (nt > 8) nt = 8;
#endif
  g_wgpu.num_threads = nt;
}

static void ensure_simd_init(void) {
  if (!g_wgpu.initialized) {
    detect_simd();
    detect_threads();
  }
}

static void ensure_init(void) {
  if (g_wgpu.initialized) return;
  g_wgpu.initialized = 1;
  detect_simd();
  detect_threads();

  const char *disable_env = getenv("MOONSCI_WEBGPU_DISABLE");
  if (disable_env && disable_env[0] != '\0' && strcmp(disable_env, "0") != 0) {
    return;
  }

  const char *env_path = getenv("MOONSCI_WEBGPU_LIB");
  if (env_path && env_path[0] != '\0') {
    if (try_load_wgpu_path(env_path)) return;
  }

#if defined(__APPLE__)
  static const char *candidates[] = {
    "libwgpu_native.dylib",
    "/usr/local/lib/libwgpu_native.dylib",
    "/opt/homebrew/lib/libwgpu_native.dylib",
    "libwebgpu_dawn.dylib",
    NULL
  };
#elif defined(_WIN32)
  static const char *candidates[] = {
    "wgpu_native.dll",
    "webgpu_dawn.dll",
    NULL
  };
#else
  static const char *candidates[] = {
    "libwgpu_native.so",
    "/usr/local/lib/libwgpu_native.so",
    "/usr/lib/libwgpu_native.so",
    "/usr/lib/x86_64-linux-gnu/libwgpu_native.so",
    "libwebgpu_dawn.so",
    NULL
  };
#endif

  for (int i = 0; candidates[i] != NULL; i++) {
    if (try_load_wgpu_path(candidates[i])) return;
  }
}

/* ============================================================================
 * Public WebGPU FFI entrypoints
 * ============================================================================ */

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_load(moonbit_bytes_t path_utf8, int32_t len) {
  ensure_simd_init();
  g_wgpu.initialized = 1;
  if (!path_utf8 || len <= 0) return 0;
  char *buf = (char *)malloc((size_t)len + 1);
  if (!buf) return 0;
  memcpy(buf, path_utf8, (size_t)len);
  buf[len] = '\0';
  int ok = try_load_wgpu_path(buf);
  free(buf);
  return ok ? 1 : 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_is_available(void) {
  ensure_init();
  return g_wgpu.ready ? 1 : 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_max_workgroups_per_dim(void) {
  ensure_init();
  if (!g_wgpu.ready || g_wgpu.max_wg_per_dim == 0u) return 65535;
  return (g_wgpu.max_wg_per_dim > 65535u) ? 65535 : (int32_t)g_wgpu.max_wg_per_dim;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_device_info(uint8_t *out_buf, int32_t max_len) {
  ensure_init();
  if (!out_buf || max_len <= 0) return 0;
  const char *src = g_wgpu.ready ? g_wgpu.info_str :
    (g_wgpu.simd_level == 2 ? "CPU Fallback (AVX-512F f32)" :
     g_wgpu.simd_level == 1 ? "CPU Fallback (AVX2+FMA f32)" :
                              "CPU Fallback (C99 f32)");
  size_t len = strlen(src);
  if ((int32_t)len > max_len) len = (size_t)max_len;
  memcpy(out_buf, src, len);
  return (int32_t)len;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_last_error(uint8_t *out_buf, int32_t max_len) {
  ensure_init();
  if (!out_buf || max_len <= 0 || !ATOMIC_LOAD_I32(&g_wgpu.had_error)) return 0;
  size_t len = strlen(g_wgpu.last_err);
  if ((int32_t)len > max_len) len = (size_t)max_len;
  memcpy(out_buf, g_wgpu.last_err, len);
  return (int32_t)len;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_buffer_create(int32_t byte_size, int32_t is_uniform) {
  ensure_init();
  if (!g_wgpu.ready || byte_size <= 0) return -1;

  /* Align buffer size to 16 bytes (required for uniform buffers & safe for storage) */
  uint64_t aligned = ((uint64_t)byte_size + 15ULL) & ~15ULL;
  if (aligned < 16ULL) aligned = 16ULL;

  uint64_t max_bind = is_uniform ? g_wgpu.max_uniform_binding_size : g_wgpu.max_storage_binding_size;
  if (aligned > g_wgpu.max_buffer_size || aligned > max_bind) {
    set_error_msg("WebGPU buffer size exceeds device binding/buffer limit", WGPU_STRLEN);
    return -1;
  }

  int slot = -1;
  for (int i = 0; i < MAX_GPU_BUFFERS; i++) {
    if (!g_wgpu.buffers[i].in_use) { slot = i; break; }
  }
  if (slot < 0) {
    set_error_msg("WebGPU buffer pool exhausted", WGPU_STRLEN);
    return -1;
  }

  WGPUBufferDescriptor desc;
  memset(&desc, 0, sizeof(desc));
  desc.size = aligned;
  desc.usage = is_uniform
    ? (WGPU_BUF_UNIFORM | WGPU_BUF_COPY_DST)
    : (WGPU_BUF_STORAGE | WGPU_BUF_COPY_SRC | WGPU_BUF_COPY_DST);
  desc.mappedAtCreation = 0;

  int sv = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  int so = wgpu_scope_push(WGPU_ERROR_FILTER_OUT_OF_MEM);
  WGPUBuffer buf = g_wgpu.fn.fn_DeviceCreateBuffer(g_wgpu.device, &desc);
  int eo = wgpu_scope_pop(so, 1000000000ULL);
  int ev = wgpu_scope_pop(sv, 1000000000ULL);
  if (!buf || eo != 0 || ev != 0) {
    if (buf) {
      g_wgpu.fn.fn_BufferDestroy(buf);
      g_wgpu.fn.fn_BufferRelease(buf);
    }
    return -1;
  }

  uint32_t gen = next_handle_gen();
  g_wgpu.buffers[slot].buf = buf;
  g_wgpu.buffers[slot].size = aligned;
  g_wgpu.buffers[slot].gen = gen;
  g_wgpu.buffers[slot].is_uniform = is_uniform ? 1 : 0;
  g_wgpu.buffers[slot].in_use = 1;
  return encode_handle((uint32_t)slot, gen);
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_batch_begin(void) {
  ensure_init();
  if (!g_wgpu.ready) return 0;
  if (g_wgpu.batch_depth == 0) {
    int sv = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
    WGPUCommandEncoderDescriptor edesc;
    memset(&edesc, 0, sizeof(edesc));
    g_wgpu.batch_enc = g_wgpu.fn.fn_DeviceCreateCommandEncoder(g_wgpu.device, &edesc);
    if (wgpu_scope_pop(sv, 1000000000ULL) != 0 || !g_wgpu.batch_enc) {
      if (g_wgpu.batch_enc) {
        g_wgpu.fn.fn_CommandEncoderRelease(g_wgpu.batch_enc);
        g_wgpu.batch_enc = NULL;
      }
      return -1;
    }
    g_wgpu.batch_failed = 0;
  }
  g_wgpu.batch_depth++;
  return 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_batch_end(void) {
  if (!g_wgpu.ready || g_wgpu.batch_depth <= 0) return 0;
  g_wgpu.batch_depth--;
  if (g_wgpu.batch_depth == 0) {
    return flush_batch_encoder(0);
  }
  return g_wgpu.batch_failed ? -1 : 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_buffer_write_f32(
  int32_t handle, const float *data, int32_t count
) {
  ensure_init();
  if (!g_wgpu.ready || count < 0) return -1;
  GpuBufSlot *s = get_buf_slot(handle);
  if (!s) return -1;
  if (count == 0) return 0;
  uint64_t bytes = (uint64_t)count * sizeof(float);
  if (bytes > s->size) return -1;
  if (g_wgpu.batch_enc && s->batch_used) {
    if (flush_batch_encoder(1) != 0) return -1;
  }
  g_wgpu.fn.fn_QueueWriteBuffer(g_wgpu.queue, s->buf, 0, data, (size_t)bytes);
  return 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_buffer_write_u32(
  int32_t handle, const uint32_t *data, int32_t count
) {
  ensure_init();
  if (!g_wgpu.ready || count < 0) return -1;
  GpuBufSlot *s = get_buf_slot(handle);
  if (!s) return -1;
  if (count == 0) return 0;
  uint64_t bytes = (uint64_t)count * sizeof(uint32_t);
  if (bytes > s->size) return -1;
  if (g_wgpu.batch_enc && s->batch_used) {
    if (flush_batch_encoder(1) != 0) return -1;
  }
  g_wgpu.fn.fn_QueueWriteBuffer(g_wgpu.queue, s->buf, 0, data, (size_t)bytes);
  return 0;
}

static int ensure_staging_buffer(uint64_t needed) {
  if (needed > g_wgpu.max_buffer_size) {
    set_error_msg("WebGPU staging readback exceeds maxBufferSize", WGPU_STRLEN);
    return 0;
  }
  if (g_wgpu.staging_buf && g_wgpu.staging_cap >= needed) return 1;
  if (g_wgpu.staging_buf) {
    g_wgpu.fn.fn_BufferDestroy(g_wgpu.staging_buf);
    g_wgpu.fn.fn_BufferRelease(g_wgpu.staging_buf);
    g_wgpu.staging_buf = NULL;
    g_wgpu.staging_cap = 0;
  }
  uint64_t cap = (needed + 4095ULL) & ~4095ULL;
  if (cap < 4096ULL) cap = 4096ULL;
  if (cap > g_wgpu.max_buffer_size) cap = needed;
  WGPUBufferDescriptor sdesc;
  memset(&sdesc, 0, sizeof(sdesc));
  sdesc.size = cap;
  sdesc.usage = WGPU_BUF_MAP_READ | WGPU_BUF_COPY_DST;
  sdesc.mappedAtCreation = 0;
  int sv = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  int so = wgpu_scope_push(WGPU_ERROR_FILTER_OUT_OF_MEM);
  WGPUBuffer sb = g_wgpu.fn.fn_DeviceCreateBuffer(g_wgpu.device, &sdesc);
  int eo = wgpu_scope_pop(so, 1000000000ULL);
  int ev = wgpu_scope_pop(sv, 1000000000ULL);
  if (!sb || eo != 0 || ev != 0) {
    if (sb) {
      g_wgpu.fn.fn_BufferDestroy(sb);
      g_wgpu.fn.fn_BufferRelease(sb);
    }
    return 0;
  }
  g_wgpu.staging_buf = sb;
  g_wgpu.staging_cap = cap;
  return 1;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_buffer_read_f32(
  int32_t handle, float *out, int32_t count
) {
  ensure_init();
  if (!g_wgpu.ready || count < 0) return -1;
  GpuBufSlot *s = get_buf_slot(handle);
  if (!s) return -1;
  if (count == 0) return 0;
  uint64_t bytes = (uint64_t)count * sizeof(float);
  uint64_t copy_bytes = (bytes + 3ULL) & ~3ULL;
  if (copy_bytes > s->size) return -1;
  if (g_wgpu.batch_enc) {
    if (flush_batch_encoder(1) != 0) return -1;
  }
  if (!ensure_staging_buffer(copy_bytes)) return -1;

  int sv = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUCommandEncoderDescriptor edesc;
  memset(&edesc, 0, sizeof(edesc));
  WGPUCommandEncoder enc = g_wgpu.fn.fn_DeviceCreateCommandEncoder(g_wgpu.device, &edesc);
  if (!enc) {
    (void)wgpu_scope_pop(sv, 1000000000ULL);
    return -1;
  }
  g_wgpu.fn.fn_CommandEncoderCopyBufferToBuffer(enc, s->buf, 0, g_wgpu.staging_buf, 0, copy_bytes);
  WGPUCommandBufferDescriptor cbdesc;
  memset(&cbdesc, 0, sizeof(cbdesc));
  WGPUCommandBuffer cmd = g_wgpu.fn.fn_CommandEncoderFinish(enc, &cbdesc);
  g_wgpu.fn.fn_CommandEncoderRelease(enc);
  if (wgpu_scope_pop(sv, 1000000000ULL) != 0 || !cmd) {
    if (cmd) g_wgpu.fn.fn_CommandBufferRelease(cmd);
    return -1;
  }
  int sv2 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  g_wgpu.fn.fn_QueueSubmit(g_wgpu.queue, 1, &cmd);
  g_wgpu.fn.fn_CommandBufferRelease(cmd);
  if (wgpu_scope_pop(sv2, 1000000000ULL) != 0) return -1;

  MapReqState *mst = (MapReqState *)calloc(1, sizeof(MapReqState));
  if (!mst) return -1;
  WGPUBufferMapCallbackInfo mcb;
  memset(&mcb, 0, sizeof(mcb));
  mcb.mode = WGPUCallbackMode_AllowSpontaneous;
  mcb.callback = on_buffer_mapped;
  mcb.userdata1 = mst;

  WGPUFuture mfut = g_wgpu.fn.fn_BufferMapAsync(g_wgpu.staging_buf, WGPU_MAP_READ, 0, (size_t)copy_bytes, mcb);
  wgpu_wait_future(mfut, &mst->state, 10000000000ULL, 1);
  int mprev = ATOMIC_XCHG_I32(&mst->state, 2);
  if (mprev != 1) {
    /* Timed out: abandon staging_buf so it is never reused in a pending-map state */
    set_error_msg("WebGPU buffer map timed out", WGPU_STRLEN);
    g_wgpu.fn.fn_BufferDestroy(g_wgpu.staging_buf);
    g_wgpu.fn.fn_BufferRelease(g_wgpu.staging_buf);
    g_wgpu.staging_buf = NULL;
    g_wgpu.staging_cap = 0;
    return -1;
  }
  WGPUMapAsyncStatus mstatus = mst->status;
  free(mst);
  if (mstatus != WGPU_STATUS_SUCCESS) return -1;

  const void *ptr = g_wgpu.fn.fn_BufferGetConstMappedRange(g_wgpu.staging_buf, 0, (size_t)copy_bytes);
  if (!ptr) {
    g_wgpu.fn.fn_BufferUnmap(g_wgpu.staging_buf);
    return -1;
  }
  memcpy(out, ptr, (size_t)bytes);
  g_wgpu.fn.fn_BufferUnmap(g_wgpu.staging_buf);
  return 0;
}

MOONBIT_FFI_EXPORT void moonsci_wgpu_buffer_destroy(int32_t handle) {
  if (!g_wgpu.ready) return;
  GpuBufSlot *s = get_buf_slot(handle);
  if (!s) return;
  WGPUBuffer b = s->buf;
  int was_used = s->batch_used;
  memset(s, 0, sizeof(GpuBufSlot));
  if (!b) return;
  if (g_wgpu.batch_enc && was_used) {
    if (g_wgpu.deferred_count >= 256) {
      (void)flush_batch_encoder(1);
    }
    if (g_wgpu.batch_enc && g_wgpu.deferred_count < 256) {
      g_wgpu.deferred_destroy[g_wgpu.deferred_count++] = b;
      return;
    }
  }
  g_wgpu.fn.fn_BufferDestroy(b);
  g_wgpu.fn.fn_BufferRelease(b);
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_buffer_copy(
  int32_t src_handle, int32_t dst_handle, int32_t byte_size
) {
  ensure_init();
  if (!g_wgpu.ready || byte_size < 0) return -1;
  GpuBufSlot *src = get_buf_slot(src_handle);
  GpuBufSlot *dst = get_buf_slot(dst_handle);
  if (!src || !dst) return -1;
  if (byte_size == 0) return 0;
  uint64_t copy_bytes = ((uint64_t)byte_size + 3ULL) & ~3ULL;
  if (copy_bytes > src->size || copy_bytes > dst->size) return -1;

  if (g_wgpu.batch_enc) {
    if (g_wgpu.batch_failed) return -1;
    src->batch_used = 1;
    dst->batch_used = 1;
    g_wgpu.fn.fn_CommandEncoderCopyBufferToBuffer(g_wgpu.batch_enc, src->buf, 0, dst->buf, 0, copy_bytes);
    return 0;
  }

  int sv = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUCommandEncoderDescriptor edesc;
  memset(&edesc, 0, sizeof(edesc));
  WGPUCommandEncoder enc = g_wgpu.fn.fn_DeviceCreateCommandEncoder(g_wgpu.device, &edesc);
  if (!enc) {
    (void)wgpu_scope_pop(sv, 1000000000ULL);
    return -1;
  }
  g_wgpu.fn.fn_CommandEncoderCopyBufferToBuffer(enc, src->buf, 0, dst->buf, 0, copy_bytes);
  WGPUCommandBufferDescriptor cbdesc;
  memset(&cbdesc, 0, sizeof(cbdesc));
  WGPUCommandBuffer cmd = g_wgpu.fn.fn_CommandEncoderFinish(enc, &cbdesc);
  g_wgpu.fn.fn_CommandEncoderRelease(enc);
  if (wgpu_scope_pop(sv, 1000000000ULL) != 0 || !cmd) {
    if (cmd) g_wgpu.fn.fn_CommandBufferRelease(cmd);
    return -1;
  }
  int sv2 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  g_wgpu.fn.fn_QueueSubmit(g_wgpu.queue, 1, &cmd);
  g_wgpu.fn.fn_CommandBufferRelease(cmd);
  return wgpu_scope_pop(sv2, 1000000000ULL);
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_pipeline_create(
  moonbit_bytes_t wgsl_utf8, int32_t wgsl_len,
  moonbit_bytes_t entry_utf8, int32_t entry_len
) {
  ensure_init();
  if (!g_wgpu.ready || !wgsl_utf8 || wgsl_len <= 0 || !entry_utf8 || entry_len <= 0) return -1;

  uint64_t h = fnv1a_hash((const char *)wgsl_utf8, (size_t)wgsl_len, 14695981039346656037ULL);
  h = fnv1a_hash((const char *)entry_utf8, (size_t)entry_len, h);

  /* Return cached pipeline if identical WGSL + entry point already compiled */
  int free_slot = -1;
  for (int i = 0; i < MAX_GPU_PIPELINES; i++) {
    if (g_wgpu.pipelines[i].in_use) {
      if (g_wgpu.pipelines[i].hash == h &&
          g_wgpu.pipelines[i].wgsl_len == (size_t)wgsl_len &&
          g_wgpu.pipelines[i].entry_len == (size_t)entry_len &&
          memcmp(g_wgpu.pipelines[i].wgsl, wgsl_utf8, (size_t)wgsl_len) == 0 &&
          memcmp(g_wgpu.pipelines[i].entry, entry_utf8, (size_t)entry_len) == 0) {
        return encode_handle((uint32_t)i, g_wgpu.pipelines[i].gen);
      }
    } else if (free_slot < 0) {
      free_slot = i;
    }
  }
  if (free_slot < 0) {
    set_error_msg("WebGPU pipeline cache full", WGPU_STRLEN);
    return -1;
  }

  int sv1 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUShaderSourceWGSL src_chain;
  memset(&src_chain, 0, sizeof(src_chain));
  src_chain.chain.sType = WGPUSType_ShaderSourceWGSL;
  src_chain.code.data = (const char *)wgsl_utf8;
  src_chain.code.length = (size_t)wgsl_len;

  WGPUShaderModuleDescriptor sm_desc;
  memset(&sm_desc, 0, sizeof(sm_desc));
  sm_desc.nextInChain = &src_chain.chain;

  WGPUShaderModule sm = g_wgpu.fn.fn_DeviceCreateShaderModule(g_wgpu.device, &sm_desc);
  if (wgpu_scope_pop(sv1, 2000000000ULL) != 0 || !sm) {
    if (sm) g_wgpu.fn.fn_ShaderModuleRelease(sm);
    return -1;
  }

  int sv2 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUComputePipelineDescriptor pdesc;
  memset(&pdesc, 0, sizeof(pdesc));
  pdesc.layout = NULL; /* auto layout */
  pdesc.compute.module = sm;
  pdesc.compute.entryPoint.data = (const char *)entry_utf8;
  pdesc.compute.entryPoint.length = (size_t)entry_len;

  WGPUComputePipeline pipe = g_wgpu.fn.fn_DeviceCreateComputePipeline(g_wgpu.device, &pdesc);
  g_wgpu.fn.fn_ShaderModuleRelease(sm);
  if (wgpu_scope_pop(sv2, 2000000000ULL) != 0 || !pipe) {
    if (pipe) g_wgpu.fn.fn_ComputePipelineRelease(pipe);
    return -1;
  }

  int sv3 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUBindGroupLayout bgl = g_wgpu.fn.fn_ComputePipelineGetBindGroupLayout(pipe, 0);
  if (wgpu_scope_pop(sv3, 2000000000ULL) != 0 || !bgl) {
    if (bgl) g_wgpu.fn.fn_BindGroupLayoutRelease(bgl);
    g_wgpu.fn.fn_ComputePipelineRelease(pipe);
    return -1;
  }

  char *wgsl_copy = (char *)malloc((size_t)wgsl_len + 1);
  char *entry_copy = (char *)malloc((size_t)entry_len + 1);
  if (!wgsl_copy || !entry_copy) {
    free(wgsl_copy);
    free(entry_copy);
    g_wgpu.fn.fn_BindGroupLayoutRelease(bgl);
    g_wgpu.fn.fn_ComputePipelineRelease(pipe);
    return -1;
  }
  memcpy(wgsl_copy, wgsl_utf8, (size_t)wgsl_len);
  wgsl_copy[wgsl_len] = '\0';
  memcpy(entry_copy, entry_utf8, (size_t)entry_len);
  entry_copy[entry_len] = '\0';

  uint32_t gen = next_handle_gen();
  GpuPipeSlot *ps = &g_wgpu.pipelines[free_slot];
  ps->pipeline = pipe;
  ps->layout0 = bgl;
  ps->hash = h;
  ps->wgsl = wgsl_copy;
  ps->wgsl_len = (size_t)wgsl_len;
  ps->entry = entry_copy;
  ps->entry_len = (size_t)entry_len;
  ps->gen = gen;
  ps->in_use = 1;
  return encode_handle((uint32_t)free_slot, gen);
}

MOONBIT_FFI_EXPORT void moonsci_wgpu_pipeline_destroy(int32_t handle) {
  /* Cached pipelines stay alive for reuse across dispatches; no-op unless needed. */
  (void)handle;
}

MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_dispatch(
  int32_t pipeline_handle,
  const int32_t *buf_handles,
  int32_t num_bindings,
  int32_t gx, int32_t gy, int32_t gz
) {
  ensure_init();
  if (!g_wgpu.ready) return -1;
  if (num_bindings <= 0 || num_bindings > MAX_BINDINGS) return -1;
  if (gx < 0 || gy < 0 || gz < 0) return -1;
  if (gx == 0 || gy == 0 || gz == 0) return 0;
  if ((uint32_t)gx > g_wgpu.max_wg_per_dim ||
      (uint32_t)gy > g_wgpu.max_wg_per_dim ||
      (uint32_t)gz > g_wgpu.max_wg_per_dim) {
    set_error_msg("WebGPU dispatch workgroup count exceeds maxComputeWorkgroupsPerDimension", WGPU_STRLEN);
    return -1;
  }

  GpuPipeSlot *ps = get_pipe_slot(pipeline_handle);
  if (!ps) return -1;

  WGPUBindGroupEntry entries[MAX_BINDINGS];
  memset(entries, 0, sizeof(entries));
  for (int i = 0; i < num_bindings; i++) {
    GpuBufSlot *bs = get_buf_slot(buf_handles[i]);
    if (!bs) return -1;
    entries[i].binding = (uint32_t)i;
    entries[i].buffer = bs->buf;
    entries[i].offset = 0;
    entries[i].size = WGPU_WHOLE_SIZE;
  }

  int sv1 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUBindGroupDescriptor bg_desc;
  memset(&bg_desc, 0, sizeof(bg_desc));
  bg_desc.layout = ps->layout0;
  bg_desc.entryCount = (size_t)num_bindings;
  bg_desc.entries = entries;
  WGPUBindGroup bg = g_wgpu.fn.fn_DeviceCreateBindGroup(g_wgpu.device, &bg_desc);
  if (wgpu_scope_pop(sv1, 1000000000ULL) != 0 || !bg) {
    if (bg) g_wgpu.fn.fn_BindGroupRelease(bg);
    return -1;
  }

  if (g_wgpu.batch_enc) {
    if (g_wgpu.batch_failed) {
      g_wgpu.fn.fn_BindGroupRelease(bg);
      return -1;
    }
    for (int i = 0; i < num_bindings; i++) {
      GpuBufSlot *bs = get_buf_slot(buf_handles[i]);
      if (bs) bs->batch_used = 1;
    }
    WGPUComputePassDescriptor cpdesc;
    memset(&cpdesc, 0, sizeof(cpdesc));
    WGPUComputePassEncoder pass = g_wgpu.fn.fn_CommandEncoderBeginComputePass(g_wgpu.batch_enc, &cpdesc);
    g_wgpu.fn.fn_ComputePassEncoderSetPipeline(pass, ps->pipeline);
    g_wgpu.fn.fn_ComputePassEncoderSetBindGroup(pass, 0, bg, 0, NULL);
    g_wgpu.fn.fn_ComputePassEncoderDispatchWorkgroups(pass, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
    g_wgpu.fn.fn_ComputePassEncoderEnd(pass);
    g_wgpu.fn.fn_ComputePassEncoderRelease(pass);
    g_wgpu.fn.fn_BindGroupRelease(bg);
    return 0;
  }

  int sv2 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUCommandEncoderDescriptor edesc;
  memset(&edesc, 0, sizeof(edesc));
  WGPUCommandEncoder enc = g_wgpu.fn.fn_DeviceCreateCommandEncoder(g_wgpu.device, &edesc);
  if (!enc) {
    g_wgpu.fn.fn_BindGroupRelease(bg);
    (void)wgpu_scope_pop(sv2, 1000000000ULL);
    return -1;
  }

  WGPUComputePassDescriptor cpdesc;
  memset(&cpdesc, 0, sizeof(cpdesc));
  WGPUComputePassEncoder pass = g_wgpu.fn.fn_CommandEncoderBeginComputePass(enc, &cpdesc);
  g_wgpu.fn.fn_ComputePassEncoderSetPipeline(pass, ps->pipeline);
  g_wgpu.fn.fn_ComputePassEncoderSetBindGroup(pass, 0, bg, 0, NULL);
  g_wgpu.fn.fn_ComputePassEncoderDispatchWorkgroups(pass, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
  g_wgpu.fn.fn_ComputePassEncoderEnd(pass);
  g_wgpu.fn.fn_ComputePassEncoderRelease(pass);

  WGPUCommandBufferDescriptor cbdesc;
  memset(&cbdesc, 0, sizeof(cbdesc));
  WGPUCommandBuffer cmd = g_wgpu.fn.fn_CommandEncoderFinish(enc, &cbdesc);
  g_wgpu.fn.fn_CommandEncoderRelease(enc);
  g_wgpu.fn.fn_BindGroupRelease(bg);
  if (wgpu_scope_pop(sv2, 1000000000ULL) != 0 || !cmd) {
    if (cmd) g_wgpu.fn.fn_CommandBufferRelease(cmd);
    return -1;
  }

  int sv3 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  g_wgpu.fn.fn_QueueSubmit(g_wgpu.queue, 1, &cmd);
  g_wgpu.fn.fn_CommandBufferRelease(cmd);
  return wgpu_scope_pop(sv3, 1000000000ULL);
}

/*
 * Batched ping-pong compute dispatch: encodes `steps` alternating passes
 * (binding 0 = src, binding 1 = dst, binding 2 = uniform, optional binding 3 = extra)
 * into a SINGLE command buffer submission for zero host round-trip per step!
 */
MOONBIT_FFI_EXPORT int32_t moonsci_wgpu_dispatch_pingpong(
  int32_t pipeline_handle,
  int32_t buf_a, int32_t buf_b,
  int32_t uniform_buf, int32_t extra_buf,
  int32_t steps,
  int32_t gx, int32_t gy, int32_t gz
) {
  ensure_init();
  if (!g_wgpu.ready) return -1;
  if (steps <= 0 || gx == 0 || gy == 0 || gz == 0) return 0;
  if (gx < 0 || gy < 0 || gz < 0) return -1;
  if ((uint32_t)gx > g_wgpu.max_wg_per_dim ||
      (uint32_t)gy > g_wgpu.max_wg_per_dim ||
      (uint32_t)gz > g_wgpu.max_wg_per_dim) {
    set_error_msg("WebGPU ping-pong dispatch workgroup count exceeds device limit", WGPU_STRLEN);
    return -1;
  }

  GpuPipeSlot *ps = get_pipe_slot(pipeline_handle);
  GpuBufSlot *sa = get_buf_slot(buf_a);
  GpuBufSlot *sb = get_buf_slot(buf_b);
  GpuBufSlot *su = get_buf_slot(uniform_buf);
  if (!ps || !sa || !sb || !su) return -1;

  int nbind = 3;
  GpuBufSlot *se = NULL;
  if (extra_buf > 0) {
    se = get_buf_slot(extra_buf);
    if (!se) return -1;
    nbind = 4;
  }

  WGPUBindGroupEntry e_ab[4], e_ba[4];
  memset(e_ab, 0, sizeof(e_ab));
  memset(e_ba, 0, sizeof(e_ba));

  e_ab[0].binding = 0; e_ab[0].buffer = sa->buf; e_ab[0].size = WGPU_WHOLE_SIZE;
  e_ab[1].binding = 1; e_ab[1].buffer = sb->buf; e_ab[1].size = WGPU_WHOLE_SIZE;
  e_ab[2].binding = 2; e_ab[2].buffer = su->buf; e_ab[2].size = WGPU_WHOLE_SIZE;

  e_ba[0].binding = 0; e_ba[0].buffer = sb->buf; e_ba[0].size = WGPU_WHOLE_SIZE;
  e_ba[1].binding = 1; e_ba[1].buffer = sa->buf; e_ba[1].size = WGPU_WHOLE_SIZE;
  e_ba[2].binding = 2; e_ba[2].buffer = su->buf; e_ba[2].size = WGPU_WHOLE_SIZE;

  if (nbind == 4) {
    e_ab[3].binding = 3; e_ab[3].buffer = se->buf; e_ab[3].size = WGPU_WHOLE_SIZE;
    e_ba[3].binding = 3; e_ba[3].buffer = se->buf; e_ba[3].size = WGPU_WHOLE_SIZE;
  }

  int sv1 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUBindGroupDescriptor d_ab, d_ba;
  memset(&d_ab, 0, sizeof(d_ab));
  d_ab.layout = ps->layout0; d_ab.entryCount = (size_t)nbind; d_ab.entries = e_ab;
  memset(&d_ba, 0, sizeof(d_ba));
  d_ba.layout = ps->layout0; d_ba.entryCount = (size_t)nbind; d_ba.entries = e_ba;

  WGPUBindGroup bg_ab = g_wgpu.fn.fn_DeviceCreateBindGroup(g_wgpu.device, &d_ab);
  WGPUBindGroup bg_ba = g_wgpu.fn.fn_DeviceCreateBindGroup(g_wgpu.device, &d_ba);
  if (wgpu_scope_pop(sv1, 1000000000ULL) != 0 || !bg_ab || !bg_ba) {
    if (bg_ab) g_wgpu.fn.fn_BindGroupRelease(bg_ab);
    if (bg_ba) g_wgpu.fn.fn_BindGroupRelease(bg_ba);
    return -1;
  }

  if (g_wgpu.batch_enc) {
    if (g_wgpu.batch_failed) {
      g_wgpu.fn.fn_BindGroupRelease(bg_ab);
      g_wgpu.fn.fn_BindGroupRelease(bg_ba);
      return -1;
    }
    sa->batch_used = 1;
    sb->batch_used = 1;
    su->batch_used = 1;
    if (se) se->batch_used = 1;
    WGPUComputePassDescriptor cpdesc;
    memset(&cpdesc, 0, sizeof(cpdesc));
    for (int s = 0; s < steps; s++) {
      WGPUComputePassEncoder pass = g_wgpu.fn.fn_CommandEncoderBeginComputePass(g_wgpu.batch_enc, &cpdesc);
      g_wgpu.fn.fn_ComputePassEncoderSetPipeline(pass, ps->pipeline);
      g_wgpu.fn.fn_ComputePassEncoderSetBindGroup(pass, 0, (s & 1) == 0 ? bg_ab : bg_ba, 0, NULL);
      g_wgpu.fn.fn_ComputePassEncoderDispatchWorkgroups(pass, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
      g_wgpu.fn.fn_ComputePassEncoderEnd(pass);
      g_wgpu.fn.fn_ComputePassEncoderRelease(pass);
    }
    g_wgpu.fn.fn_BindGroupRelease(bg_ab);
    g_wgpu.fn.fn_BindGroupRelease(bg_ba);
    return 0;
  }

  int sv2 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  WGPUCommandEncoderDescriptor edesc;
  memset(&edesc, 0, sizeof(edesc));
  WGPUCommandEncoder enc = g_wgpu.fn.fn_DeviceCreateCommandEncoder(g_wgpu.device, &edesc);
  if (!enc) {
    g_wgpu.fn.fn_BindGroupRelease(bg_ab);
    g_wgpu.fn.fn_BindGroupRelease(bg_ba);
    (void)wgpu_scope_pop(sv2, 1000000000ULL);
    return -1;
  }

  WGPUComputePassDescriptor cpdesc;
  memset(&cpdesc, 0, sizeof(cpdesc));
  for (int s = 0; s < steps; s++) {
    WGPUComputePassEncoder pass = g_wgpu.fn.fn_CommandEncoderBeginComputePass(enc, &cpdesc);
    g_wgpu.fn.fn_ComputePassEncoderSetPipeline(pass, ps->pipeline);
    g_wgpu.fn.fn_ComputePassEncoderSetBindGroup(pass, 0, (s & 1) == 0 ? bg_ab : bg_ba, 0, NULL);
    g_wgpu.fn.fn_ComputePassEncoderDispatchWorkgroups(pass, (uint32_t)gx, (uint32_t)gy, (uint32_t)gz);
    g_wgpu.fn.fn_ComputePassEncoderEnd(pass);
    g_wgpu.fn.fn_ComputePassEncoderRelease(pass);
  }

  WGPUCommandBufferDescriptor cbdesc;
  memset(&cbdesc, 0, sizeof(cbdesc));
  WGPUCommandBuffer cmd = g_wgpu.fn.fn_CommandEncoderFinish(enc, &cbdesc);
  g_wgpu.fn.fn_CommandEncoderRelease(enc);
  g_wgpu.fn.fn_BindGroupRelease(bg_ab);
  g_wgpu.fn.fn_BindGroupRelease(bg_ba);
  if (wgpu_scope_pop(sv2, 1000000000ULL) != 0 || !cmd) {
    if (cmd) g_wgpu.fn.fn_CommandBufferRelease(cmd);
    return -1;
  }

  int sv3 = wgpu_scope_push(WGPU_ERROR_FILTER_VALIDATION);
  g_wgpu.fn.fn_QueueSubmit(g_wgpu.queue, 1, &cmd);
  g_wgpu.fn.fn_CommandBufferRelease(cmd);
  return wgpu_scope_pop(sv3, 1000000000ULL);
}

/* ============================================================================
 * Built-in Zero-Dependency Native SIMD f32 CPU Fallback Accelerators
 * ============================================================================ */

#define SGEMM_KC 128

static void scale_c_f32(int m, int n, float beta, float * restrict c) {
  size_t total = (size_t)m * (size_t)n;
  if (beta == 0.0f) {
    memset(c, 0, total * sizeof(float));
  } else if (beta != 1.0f) {
    for (size_t i = 0; i < total; i++) c[i] *= beta;
  }
}

#if MOONSCI_X86_SIMD

__attribute__((target("avx512f")))
static inline void pack_b_f32_avx512(
  int kc, int nc, int ldb, const float * restrict b, float * restrict bp
) {
  if (nc == 32) {
    for (int p = 0; p < kc; p++) {
      const float *brow = b + (size_t)p * (size_t)ldb;
      float *dst = bp + (size_t)p * 32;
      _mm512_storeu_ps(dst, _mm512_loadu_ps(brow));
      _mm512_storeu_ps(dst + 16, _mm512_loadu_ps(brow + 16));
    }
  } else {
    for (int p = 0; p < kc; p++) {
      const float *brow = b + (size_t)p * (size_t)ldb;
      float *dst = bp + (size_t)p * 32;
      int j = 0;
      for (; j < nc; j++) dst[j] = brow[j];
      for (; j < 32; j++) dst[j] = 0.0f;
    }
  }
}

__attribute__((target("avx512f")))
static inline void microkernel_8x32_f32_avx512(
  int kc, float alpha, const float * restrict a, int lda,
  const float * restrict bp, float * restrict c, int ldc
) {
  __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
  __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
  __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
  __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
  __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
  __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
  __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
  __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();

  const float *a0 = a, *a1 = a0 + lda, *a2 = a1 + lda, *a3 = a2 + lda;
  const float *a4 = a3 + lda, *a5 = a4 + lda, *a6 = a5 + lda, *a7 = a6 + lda;

  for (int p = 0; p < kc; p++) {
    const float *bcur = bp + (size_t)p * 32;
    __m512 b0 = _mm512_loadu_ps(bcur);
    __m512 b1 = _mm512_loadu_ps(bcur + 16);
    __m512 av;
    av = _mm512_set1_ps(a0[p]); c00 = _mm512_fmadd_ps(av, b0, c00); c01 = _mm512_fmadd_ps(av, b1, c01);
    av = _mm512_set1_ps(a1[p]); c10 = _mm512_fmadd_ps(av, b0, c10); c11 = _mm512_fmadd_ps(av, b1, c11);
    av = _mm512_set1_ps(a2[p]); c20 = _mm512_fmadd_ps(av, b0, c20); c21 = _mm512_fmadd_ps(av, b1, c21);
    av = _mm512_set1_ps(a3[p]); c30 = _mm512_fmadd_ps(av, b0, c30); c31 = _mm512_fmadd_ps(av, b1, c31);
    av = _mm512_set1_ps(a4[p]); c40 = _mm512_fmadd_ps(av, b0, c40); c41 = _mm512_fmadd_ps(av, b1, c41);
    av = _mm512_set1_ps(a5[p]); c50 = _mm512_fmadd_ps(av, b0, c50); c51 = _mm512_fmadd_ps(av, b1, c51);
    av = _mm512_set1_ps(a6[p]); c60 = _mm512_fmadd_ps(av, b0, c60); c61 = _mm512_fmadd_ps(av, b1, c61);
    av = _mm512_set1_ps(a7[p]); c70 = _mm512_fmadd_ps(av, b0, c70); c71 = _mm512_fmadd_ps(av, b1, c71);
  }

  __m512 va = _mm512_set1_ps(alpha);
  float *r0 = c, *r1 = r0 + ldc, *r2 = r1 + ldc, *r3 = r2 + ldc;
  float *r4 = r3 + ldc, *r5 = r4 + ldc, *r6 = r5 + ldc, *r7 = r6 + ldc;
#define S512(R, C0, C1) do { \
    _mm512_storeu_ps((R),      _mm512_fmadd_ps(va, (C0), _mm512_loadu_ps((R)))); \
    _mm512_storeu_ps((R) + 16, _mm512_fmadd_ps(va, (C1), _mm512_loadu_ps((R) + 16))); \
  } while (0)
  S512(r0, c00, c01); S512(r1, c10, c11); S512(r2, c20, c21); S512(r3, c30, c31);
  S512(r4, c40, c41); S512(r5, c50, c51); S512(r6, c60, c61); S512(r7, c70, c71);
#undef S512
}

__attribute__((target("avx512f")))
static void sgemm_avx512(
  int m, int n, int k, float alpha,
  const float * restrict a, const float * restrict b, float beta, float * restrict c
) {
  scale_c_f32(m, n, beta, c);
  if (alpha == 0.0f || k == 0) return;
  float bp[SGEMM_KC * 32];
  for (int j0 = 0; j0 < n; j0 += 32) {
    int nc = (j0 + 32 <= n) ? 32 : (n - j0);
    for (int k0 = 0; k0 < k; k0 += SGEMM_KC) {
      int kc = (k0 + SGEMM_KC <= k) ? SGEMM_KC : (k - k0);
      pack_b_f32_avx512(kc, nc, n, b + (size_t)k0 * (size_t)n + j0, bp);
      int i = 0;
      if (nc == 32) {
        for (; i + 7 < m; i += 8) {
          microkernel_8x32_f32_avx512(kc, alpha, a + (size_t)i * (size_t)k + k0, k, bp, c + (size_t)i * (size_t)n + j0, n);
        }
      }
      for (; i < m; i++) {
        const float *arow = a + (size_t)i * (size_t)k + k0;
        float *crow = c + (size_t)i * (size_t)n + j0;
        if (nc == 32) {
          __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
          for (int p = 0; p < kc; p++) {
            __m512 av = _mm512_set1_ps(arow[p]);
            s0 = _mm512_fmadd_ps(av, _mm512_loadu_ps(bp + (size_t)p * 32), s0);
            s1 = _mm512_fmadd_ps(av, _mm512_loadu_ps(bp + (size_t)p * 32 + 16), s1);
          }
          __m512 va = _mm512_set1_ps(alpha);
          _mm512_storeu_ps(crow, _mm512_fmadd_ps(va, s0, _mm512_loadu_ps(crow)));
          _mm512_storeu_ps(crow + 16, _mm512_fmadd_ps(va, s1, _mm512_loadu_ps(crow + 16)));
        } else {
          float acc[32] = {0};
          for (int p = 0; p < kc; p++) {
            float av = arow[p];
            const float *bpr = bp + (size_t)p * 32;
            for (int j = 0; j < nc; j++) acc[j] += av * bpr[j];
          }
          for (int j = 0; j < nc; j++) crow[j] += alpha * acc[j];
        }
      }
    }
  }
  _mm256_zeroupper();
}

__attribute__((target("avx2,fma")))
static inline void pack_b_f32_avx2(
  int kc, int nc, int ldb, const float * restrict b, float * restrict bp
) {
  if (nc == 16) {
    for (int p = 0; p < kc; p++) {
      const float *brow = b + (size_t)p * (size_t)ldb;
      float *dst = bp + (size_t)p * 16;
      _mm256_storeu_ps(dst, _mm256_loadu_ps(brow));
      _mm256_storeu_ps(dst + 8, _mm256_loadu_ps(brow + 8));
    }
  } else {
    for (int p = 0; p < kc; p++) {
      const float *brow = b + (size_t)p * (size_t)ldb;
      float *dst = bp + (size_t)p * 16;
      int j = 0;
      for (; j < nc; j++) dst[j] = brow[j];
      for (; j < 16; j++) dst[j] = 0.0f;
    }
  }
}

__attribute__((target("avx2,fma")))
static void sgemm_avx2(
  int m, int n, int k, float alpha,
  const float * restrict a, const float * restrict b, float beta, float * restrict c
) {
  scale_c_f32(m, n, beta, c);
  if (alpha == 0.0f || k == 0) return;
  float bp[SGEMM_KC * 16];
  for (int j0 = 0; j0 < n; j0 += 16) {
    int nc = (j0 + 16 <= n) ? 16 : (n - j0);
    for (int k0 = 0; k0 < k; k0 += SGEMM_KC) {
      int kc = (k0 + SGEMM_KC <= k) ? SGEMM_KC : (k - k0);
      pack_b_f32_avx2(kc, nc, n, b + (size_t)k0 * (size_t)n + j0, bp);
      int i = 0;
      if (nc == 16) {
        for (; i + 5 < m; i += 6) {
          __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
          __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
          __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
          __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
          __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
          __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
          const float *a0 = a + (size_t)i * (size_t)k + k0;
          const float *a1 = a0 + k, *a2 = a1 + k, *a3 = a2 + k, *a4 = a3 + k, *a5 = a4 + k;
          for (int p = 0; p < kc; p++) {
            __m256 b0 = _mm256_loadu_ps(bp + (size_t)p * 16);
            __m256 b1 = _mm256_loadu_ps(bp + (size_t)p * 16 + 8);
            __m256 av;
            av = _mm256_set1_ps(a0[p]); c00 = _mm256_fmadd_ps(av, b0, c00); c01 = _mm256_fmadd_ps(av, b1, c01);
            av = _mm256_set1_ps(a1[p]); c10 = _mm256_fmadd_ps(av, b0, c10); c11 = _mm256_fmadd_ps(av, b1, c11);
            av = _mm256_set1_ps(a2[p]); c20 = _mm256_fmadd_ps(av, b0, c20); c21 = _mm256_fmadd_ps(av, b1, c21);
            av = _mm256_set1_ps(a3[p]); c30 = _mm256_fmadd_ps(av, b0, c30); c31 = _mm256_fmadd_ps(av, b1, c31);
            av = _mm256_set1_ps(a4[p]); c40 = _mm256_fmadd_ps(av, b0, c40); c41 = _mm256_fmadd_ps(av, b1, c41);
            av = _mm256_set1_ps(a5[p]); c50 = _mm256_fmadd_ps(av, b0, c50); c51 = _mm256_fmadd_ps(av, b1, c51);
          }
          __m256 va = _mm256_set1_ps(alpha);
          float *r0 = c + (size_t)i * (size_t)n + j0;
          float *r1 = r0 + n, *r2 = r1 + n, *r3 = r2 + n, *r4 = r3 + n, *r5 = r4 + n;
          _mm256_storeu_ps(r0, _mm256_fmadd_ps(va, c00, _mm256_loadu_ps(r0)));
          _mm256_storeu_ps(r0 + 8, _mm256_fmadd_ps(va, c01, _mm256_loadu_ps(r0 + 8)));
          _mm256_storeu_ps(r1, _mm256_fmadd_ps(va, c10, _mm256_loadu_ps(r1)));
          _mm256_storeu_ps(r1 + 8, _mm256_fmadd_ps(va, c11, _mm256_loadu_ps(r1 + 8)));
          _mm256_storeu_ps(r2, _mm256_fmadd_ps(va, c20, _mm256_loadu_ps(r2)));
          _mm256_storeu_ps(r2 + 8, _mm256_fmadd_ps(va, c21, _mm256_loadu_ps(r2 + 8)));
          _mm256_storeu_ps(r3, _mm256_fmadd_ps(va, c30, _mm256_loadu_ps(r3)));
          _mm256_storeu_ps(r3 + 8, _mm256_fmadd_ps(va, c31, _mm256_loadu_ps(r3 + 8)));
          _mm256_storeu_ps(r4, _mm256_fmadd_ps(va, c40, _mm256_loadu_ps(r4)));
          _mm256_storeu_ps(r4 + 8, _mm256_fmadd_ps(va, c41, _mm256_loadu_ps(r4 + 8)));
          _mm256_storeu_ps(r5, _mm256_fmadd_ps(va, c50, _mm256_loadu_ps(r5)));
          _mm256_storeu_ps(r5 + 8, _mm256_fmadd_ps(va, c51, _mm256_loadu_ps(r5 + 8)));
        }
      }
      for (; i < m; i++) {
        const float *arow = a + (size_t)i * (size_t)k + k0;
        float *crow = c + (size_t)i * (size_t)n + j0;
        float acc[16] = {0};
        for (int p = 0; p < kc; p++) {
          float av = arow[p];
          const float *bpr = bp + (size_t)p * 16;
          for (int j = 0; j < nc; j++) acc[j] += av * bpr[j];
        }
        for (int j = 0; j < nc; j++) crow[j] += alpha * acc[j];
      }
    }
  }
  _mm256_zeroupper();
}

#endif

static void sgemm_portable(
  int m, int n, int k, float alpha,
  const float * restrict a, const float * restrict b, float beta, float * restrict c
) {
  scale_c_f32(m, n, beta, c);
  if (alpha == 0.0f || k == 0) return;
  for (int i = 0; i < m; i++) {
    const float *ar = a + (size_t)i * (size_t)k;
    float *cr = c + (size_t)i * (size_t)n;
    for (int p = 0; p < k; p++) {
      float av = alpha * ar[p];
      const float *br = b + (size_t)p * (size_t)n;
      for (int j = 0; j < n; j++) cr[j] += av * br[j];
    }
  }
}

static void sgemm_dispatch_rows(
  int m, int n, int k, float alpha,
  const float *a, const float *b, float beta, float *c
) {
#if MOONSCI_X86_SIMD
  if (g_wgpu.simd_level == 2) { sgemm_avx512(m, n, k, alpha, a, b, beta, c); return; }
  if (g_wgpu.simd_level == 1) { sgemm_avx2(m, n, k, alpha, a, b, beta, c); return; }
#endif
  sgemm_portable(m, n, k, alpha, a, b, beta, c);
}

#if MOONSCI_PTHREADS
typedef void (*PoolTaskFn)(int tid, int n_active, void *ctx);

typedef struct {
  pthread_mutex_t run_mu;
  pthread_mutex_t mu;
  pthread_cond_t cv_start;
  pthread_cond_t cv_done;
  pthread_t workers[7];
  int worker_ids[7];
  int n_workers;
  int initialized;
  int shutdown;
  uint64_t gen;
  int active_tasks;
  int remaining;
  PoolTaskFn fn;
  void *ctx;
} MoonSciPool;

static MoonSciPool g_pool = {
  PTHREAD_MUTEX_INITIALIZER,
  PTHREAD_MUTEX_INITIALIZER,
  PTHREAD_COND_INITIALIZER,
  PTHREAD_COND_INITIALIZER,
  {0}, {1, 2, 3, 4, 5, 6, 7},
  0, 0, 0, 0, 0, 0, NULL, NULL
};

static void *pool_worker_main(void *arg) {
  int tid = *(int *)arg;
  uint64_t seen_gen = 0;
  for (;;) {
    pthread_mutex_lock(&g_pool.mu);
    while (!g_pool.shutdown && g_pool.gen == seen_gen) {
      pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
    }
    if (g_pool.shutdown) {
      pthread_mutex_unlock(&g_pool.mu);
      break;
    }
    seen_gen = g_pool.gen;
    int active = g_pool.active_tasks;
    PoolTaskFn fn = g_pool.fn;
    void *ctx = g_pool.ctx;
    pthread_mutex_unlock(&g_pool.mu);

    if (tid < active && fn) {
      fn(tid, active, ctx);
    }

    pthread_mutex_lock(&g_pool.mu);
    if (tid < active) {
      g_pool.remaining--;
      if (g_pool.remaining == 0) {
        pthread_cond_signal(&g_pool.cv_done);
      }
    }
    pthread_mutex_unlock(&g_pool.mu);
  }
  return NULL;
}

static void pool_shutdown_atexit(void) {
  pthread_mutex_lock(&g_pool.mu);
  if (!g_pool.initialized || g_pool.shutdown) {
    pthread_mutex_unlock(&g_pool.mu);
    return;
  }
  g_pool.shutdown = 1;
  pthread_cond_broadcast(&g_pool.cv_start);
  int nw = g_pool.n_workers;
  pthread_mutex_unlock(&g_pool.mu);
  for (int i = 0; i < nw; i++) {
    pthread_join(g_pool.workers[i], NULL);
  }
}

static int pool_ensure_init(int max_threads) {
  pthread_mutex_lock(&g_pool.mu);
  if (!g_pool.initialized) {
    int want = max_threads - 1;
    if (want < 0) want = 0;
    if (want > 7) want = 7;
    int created = 0;
    for (int i = 0; i < want; i++) {
      g_pool.worker_ids[i] = i + 1;
      if (pthread_create(&g_pool.workers[i], NULL, pool_worker_main, &g_pool.worker_ids[i]) == 0) {
        created++;
      } else {
        break;
      }
    }
    g_pool.n_workers = created;
    g_pool.initialized = 1;
    if (created > 0) atexit(pool_shutdown_atexit);
  }
  int avail = g_pool.n_workers + 1;
  pthread_mutex_unlock(&g_pool.mu);
  return avail;
}

static int pool_run(int n_tasks, PoolTaskFn fn, void *ctx) {
  if (n_tasks <= 1) {
    fn(0, 1, ctx);
    return 1;
  }
  pthread_mutex_lock(&g_pool.run_mu);
  int avail = pool_ensure_init(g_wgpu.num_threads);
  if (avail <= 1) {
    pthread_mutex_unlock(&g_pool.run_mu);
    fn(0, 1, ctx);
    return 1;
  }
  if (n_tasks > avail) n_tasks = avail;
  pthread_mutex_lock(&g_pool.mu);
  if (g_pool.shutdown) {
    pthread_mutex_unlock(&g_pool.mu);
    pthread_mutex_unlock(&g_pool.run_mu);
    fn(0, 1, ctx);
    return 1;
  }
  g_pool.fn = fn;
  g_pool.ctx = ctx;
  g_pool.active_tasks = n_tasks;
  g_pool.remaining = n_tasks - 1;
  g_pool.gen++;
  pthread_cond_broadcast(&g_pool.cv_start);
  pthread_mutex_unlock(&g_pool.mu);

  fn(0, n_tasks, ctx);

  pthread_mutex_lock(&g_pool.mu);
  while (g_pool.remaining > 0) {
    pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
  }
  pthread_mutex_unlock(&g_pool.mu);
  pthread_mutex_unlock(&g_pool.run_mu);
  return n_tasks;
}

typedef struct {
  int m, n, k;
  float alpha, beta;
  const float *a;
  const float *b;
  float *c;
} SgemmPoolCtx;

static void sgemm_pool_task(int tid, int nt, void *arg) {
  SgemmPoolCtx *p = (SgemmPoolCtx *)arg;
  int chunk = (p->m + nt - 1) / nt;
  int ms = tid * chunk;
  if (ms >= p->m) return;
  int mc = (ms + chunk <= p->m) ? chunk : (p->m - ms);
  sgemm_dispatch_rows(
    mc, p->n, p->k, p->alpha,
    p->a + (size_t)ms * (size_t)p->k,
    p->b, p->beta,
    p->c + (size_t)ms * (size_t)p->n
  );
}
#endif

MOONBIT_FFI_EXPORT int32_t moonsci_cpu_sgemm_fast(
  int32_t m, int32_t n, int32_t k,
  float alpha, const float *a, const float *b, float beta, float *c
) {
  ensure_init();
  if (m <= 0 || n <= 0) return 0;
  if (k <= 0) { scale_c_f32(m, n, beta, c); return 0; }
#if MOONSCI_PTHREADS
  if (g_wgpu.num_threads > 1 && m >= 64 && (uint64_t)m * (uint64_t)n * (uint64_t)k >= 4000000ULL) {
    int nt = g_wgpu.num_threads;
    if (nt > m / 16) nt = m / 16;
    if (nt > 8) nt = 8;
    if (nt > 1) {
      SgemmPoolCtx ctx = { m, n, k, alpha, beta, a, b, c };
      pool_run(nt, sgemm_pool_task, &ctx);
      return 0;
    }
  }
#endif
  sgemm_dispatch_rows(m, n, k, alpha, a, b, beta, c);
  return 0;
}

static void spmv_csr_range(
  int32_t r0, int32_t r1,
  const uint32_t * restrict row_ptr,
  const uint32_t * restrict col_idx,
  const float * restrict vals,
  const float * restrict x,
  float * restrict y
) {
  for (int32_t i = r0; i < r1; i++) {
    uint32_t start = row_ptr[i];
    uint32_t end = row_ptr[i + 1];
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    uint32_t k = start;
    for (; k + 3 < end; k += 4) {
      s0 += vals[k]     * x[col_idx[k]];
      s1 += vals[k + 1] * x[col_idx[k + 1]];
      s2 += vals[k + 2] * x[col_idx[k + 2]];
      s3 += vals[k + 3] * x[col_idx[k + 3]];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; k < end; k++) sum += vals[k] * x[col_idx[k]];
    y[i] = sum;
  }
}

#if MOONSCI_PTHREADS
typedef struct {
  int32_t nrows;
  const uint32_t *row_ptr;
  const uint32_t *col_idx;
  const float *vals;
  const float *x;
  float *y;
} SpmvPoolCtx;

static void spmv_pool_task(int tid, int nt, void *arg) {
  SpmvPoolCtx *p = (SpmvPoolCtx *)arg;
  int32_t chunk = (p->nrows + nt - 1) / nt;
  int32_t r0 = tid * chunk;
  if (r0 >= p->nrows) return;
  int32_t r1 = (r0 + chunk <= p->nrows) ? (r0 + chunk) : p->nrows;
  spmv_csr_range(r0, r1, p->row_ptr, p->col_idx, p->vals, p->x, p->y);
}
#endif

MOONBIT_FFI_EXPORT int32_t moonsci_cpu_spmv_csr_f32(
  int32_t nrows,
  const uint32_t * restrict row_ptr,
  const uint32_t * restrict col_idx,
  const float * restrict vals,
  const float * restrict x,
  float * restrict y
) {
  ensure_init();
#if MOONSCI_PTHREADS
  if (g_wgpu.num_threads > 1 && nrows >= 4096 && row_ptr[nrows] >= 160000u) {
    int nt = g_wgpu.num_threads;
    if (nt > 8) nt = 8;
    SpmvPoolCtx ctx = { nrows, row_ptr, col_idx, vals, x, y };
    pool_run(nt, spmv_pool_task, &ctx);
    return 0;
  }
#endif
  spmv_csr_range(0, nrows, row_ptr, col_idx, vals, x, y);
  return 0;
}

MOONBIT_FFI_EXPORT int32_t moonsci_cpu_conv2d_f32(
  int32_t batch, int32_t c_in, int32_t h_in, int32_t w_in,
  int32_t c_out, int32_t kh, int32_t kw,
  int32_t sh, int32_t sw, int32_t ph, int32_t pw,
  const float * restrict x,
  const float * restrict w,
  const float * restrict bias,
  int32_t has_bias,
  float * restrict y
) {
  int32_t h_out = (h_in + 2 * ph - kh) / sh + 1;
  int32_t w_out = (w_in + 2 * pw - kw) / sw + 1;
  for (int32_t n = 0; n < batch; n++) {
    for (int32_t oc = 0; oc < c_out; oc++) {
      float bval = has_bias ? bias[oc] : 0.0f;
      float *y_plane = y + ((size_t)n * (size_t)c_out + (size_t)oc) * (size_t)h_out * (size_t)w_out;
      for (int32_t oh = 0; oh < h_out; oh++) {
        for (int32_t ow = 0; ow < w_out; ow++) {
          float acc = bval;
          int32_t ih0 = oh * sh - ph;
          int32_t iw0 = ow * sw - pw;
          for (int32_t ic = 0; ic < c_in; ic++) {
            const float *x_plane = x + ((size_t)n * (size_t)c_in + (size_t)ic) * (size_t)h_in * (size_t)w_in;
            const float *w_plane = w + ((size_t)oc * (size_t)c_in + (size_t)ic) * (size_t)kh * (size_t)kw;
            for (int32_t r = 0; r < kh; r++) {
              int32_t ih = ih0 + r;
              if ((uint32_t)ih >= (uint32_t)h_in) continue;
              const float *xr = x_plane + (size_t)ih * (size_t)w_in;
              const float *wr = w_plane + (size_t)r * (size_t)kw;
              for (int32_t s = 0; s < kw; s++) {
                int32_t iw = iw0 + s;
                if ((uint32_t)iw < (uint32_t)w_in) {
                  acc += xr[iw] * wr[s];
                }
              }
            }
          }
          y_plane[(size_t)oh * (size_t)w_out + (size_t)ow] = acc;
        }
      }
    }
  }
  return 0;
}

#if MOONSCI_PTHREADS
typedef struct {
  int32_t n;
  float eps, sigma2, rc2, box_len, half_box, inv_box;
  int use_pbc;
  const float *pos;
  float *forces;
  double pe[8];
} LjPoolCtx;

static void lj_pool_task(int tid, int nt, void *arg) {
  LjPoolCtx *t = (LjPoolCtx *)arg;
  int32_t chunk = (t->n + nt - 1) / nt;
  int32_t i0 = tid * chunk;
  if (i0 >= t->n) { t->pe[tid] = 0.0; return; }
  int32_t i1 = (i0 + chunk <= t->n) ? (i0 + chunk) : t->n;
  const float * restrict pos = t->pos;
  float * restrict forces = t->forces;
  double pe_sum = 0.0;
  for (int32_t i = i0; i < i1; i++) {
    float xi = pos[3 * i];
    float yi = pos[3 * i + 1];
    float zi = pos[3 * i + 2];
    float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;
    double pe_i = 0.0;
    for (int32_t j = 0; j < t->n; j++) {
      if (i == j) continue;
      float dx = xi - pos[3 * j];
      float dy = yi - pos[3 * j + 1];
      float dz = zi - pos[3 * j + 2];
      if (t->use_pbc) {
        if (dx > t->half_box || dx < -t->half_box) dx -= t->box_len * rintf(dx * t->inv_box);
        if (dy > t->half_box || dy < -t->half_box) dy -= t->box_len * rintf(dy * t->inv_box);
        if (dz > t->half_box || dz < -t->half_box) dz -= t->box_len * rintf(dz * t->inv_box);
      }
      float r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > 1.0e-12f && (t->rc2 <= 0.0f || r2 < t->rc2)) {
        float inv_r2 = 1.0f / r2;
        float sr2 = t->sigma2 * inv_r2;
        float sr6 = sr2 * sr2 * sr2;
        float sr12 = sr6 * sr6;
        float f_over_r = 24.0f * t->eps * inv_r2 * (2.0f * sr12 - sr6);
        fxi += f_over_r * dx;
        fyi += f_over_r * dy;
        fzi += f_over_r * dz;
        pe_i += (double)(4.0f * t->eps * (sr12 - sr6));
      }
    }
    forces[3 * i] = fxi;
    forces[3 * i + 1] = fyi;
    forces[3 * i + 2] = fzi;
    pe_sum += 0.5 * pe_i;
  }
  t->pe[tid] = pe_sum;
}
#endif

MOONBIT_FFI_EXPORT int32_t moonsci_cpu_lj_forces_f32(
  int32_t n, float eps, float sigma, float cutoff, float box_len,
  const float * restrict pos,
  float * restrict forces,
  double * restrict pe_out
) {
  ensure_init();
  float sigma2 = sigma * sigma;
  float rc2 = (cutoff > 0.0f) ? (cutoff * cutoff) : 0.0f;
  int use_pbc = box_len > 0.0f;
  float half_box = 0.5f * box_len;
  float inv_box = use_pbc ? (1.0f / box_len) : 0.0f;
  double pe_total = 0.0;

#if MOONSCI_PTHREADS
  if (g_wgpu.num_threads > 1 && n >= 384) {
    int nt = g_wgpu.num_threads;
    if (nt > 8) nt = 8;
    LjPoolCtx ctx;
    ctx.n = n;
    ctx.eps = eps; ctx.sigma2 = sigma2; ctx.rc2 = rc2;
    ctx.box_len = box_len; ctx.half_box = half_box;
    ctx.inv_box = inv_box; ctx.use_pbc = use_pbc;
    ctx.pos = pos; ctx.forces = forces;
    for (int t = 0; t < 8; t++) ctx.pe[t] = 0.0;
    int ran = pool_run(nt, lj_pool_task, &ctx);
    for (int t = 0; t < ran; t++) pe_total += ctx.pe[t];
    if (pe_out) pe_out[0] = pe_total;
    return 0;
  }
#endif

  memset(forces, 0, (size_t)n * 3 * sizeof(float));

  /* Exploit Newton's 3rd law (j > i) for 2x fewer pair evaluations */
  for (int32_t i = 0; i < n; i++) {
    float xi = pos[3 * i];
    float yi = pos[3 * i + 1];
    float zi = pos[3 * i + 2];
    float fxi = forces[3 * i];
    float fyi = forces[3 * i + 1];
    float fzi = forces[3 * i + 2];
    for (int32_t j = i + 1; j < n; j++) {
      float dx = xi - pos[3 * j];
      float dy = yi - pos[3 * j + 1];
      float dz = zi - pos[3 * j + 2];
      if (use_pbc) {
        if (dx > half_box || dx < -half_box) dx -= box_len * rintf(dx * inv_box);
        if (dy > half_box || dy < -half_box) dy -= box_len * rintf(dy * inv_box);
        if (dz > half_box || dz < -half_box) dz -= box_len * rintf(dz * inv_box);
      }
      float r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > 1.0e-12f && (rc2 <= 0.0f || r2 < rc2)) {
        float inv_r2 = 1.0f / r2;
        float sr2 = sigma2 * inv_r2;
        float sr6 = sr2 * sr2 * sr2;
        float sr12 = sr6 * sr6;
        float f_over_r = 24.0f * eps * inv_r2 * (2.0f * sr12 - sr6);
        float fx = f_over_r * dx;
        float fy = f_over_r * dy;
        float fz = f_over_r * dz;
        fxi += fx;
        fyi += fy;
        fzi += fz;
        forces[3 * j]     -= fx;
        forces[3 * j + 1] -= fy;
        forces[3 * j + 2] -= fz;
        pe_total += (double)(4.0f * eps * (sr12 - sr6));
      }
    }
    forces[3 * i] = fxi;
    forces[3 * i + 1] = fyi;
    forces[3 * i + 2] = fzi;
  }
  if (pe_out) pe_out[0] = pe_total;
  return 0;
}

#if MOONSCI_X86_SIMD
__attribute__((target("avx2,fma")))
static void heat2d_interior_avx2(
  int32_t nx, int32_t ny, float r, const float * restrict src, float * restrict dst
) {
  __m256 vr = _mm256_set1_ps(r);
  __m256 vm4 = _mm256_set1_ps(-4.0f);
  for (int32_t y = 1; y < ny - 1; y++) {
    const float *sr = src + (size_t)y * (size_t)nx;
    const float *su = sr - nx;
    const float *sd = sr + nx;
    float *dr = dst + (size_t)y * (size_t)nx;
    int32_t x = 1;
    for (; x + 7 < nx - 1; x += 8) {
      __m256 c = _mm256_loadu_ps(sr + x);
      __m256 sum = _mm256_add_ps(_mm256_loadu_ps(sr + x - 1), _mm256_loadu_ps(sr + x + 1));
      sum = _mm256_add_ps(sum, _mm256_loadu_ps(su + x));
      sum = _mm256_add_ps(sum, _mm256_loadu_ps(sd + x));
      __m256 lap = _mm256_fmadd_ps(vm4, c, sum);
      _mm256_storeu_ps(dr + x, _mm256_fmadd_ps(vr, lap, c));
    }
    for (; x < nx - 1; x++) {
      float c = sr[x];
      float lap = sr[x - 1] + sr[x + 1] + su[x] + sd[x] - 4.0f * c;
      dr[x] = c + r * lap;
    }
  }
  _mm256_zeroupper();
}
#endif

MOONBIT_FFI_EXPORT int32_t moonsci_cpu_heat2d_f32(
  int32_t nx, int32_t ny, float r, int32_t bc_mode, float dir_val, int32_t steps,
  float * restrict buf_a, float * restrict buf_b
) {
  ensure_init();
  float *src = buf_a;
  float *dst = buf_b;
  for (int32_t s = 0; s < steps; s++) {
    /* Fast branch-free interior sweep */
#if MOONSCI_X86_SIMD
    if (g_wgpu.simd_level >= 1 && nx >= 10 && ny >= 3) {
      heat2d_interior_avx2(nx, ny, r, src, dst);
    } else
#endif
    {
      for (int32_t y = 1; y < ny - 1; y++) {
        const float *sr = src + (size_t)y * (size_t)nx;
        const float *su = sr - nx;
        const float *sd = sr + nx;
        float *dr = dst + (size_t)y * (size_t)nx;
        for (int32_t x = 1; x < nx - 1; x++) {
          float c = sr[x];
          float lap = sr[x - 1] + sr[x + 1] + su[x] + sd[x] - 4.0f * c;
          dr[x] = c + r * lap;
        }
      }
    }
    /* Boundary rows y = 0 and y = ny - 1 */
    for (int32_t b = 0; b < 2; b++) {
      int32_t y = (b == 0) ? 0 : (ny - 1);
      if (b == 1 && ny == 1) break;
      int32_t ym = (bc_mode == 1) ? ((y + ny - 1) % ny) : (y == 0 ? 0 : y - 1);
      int32_t yp = (bc_mode == 1) ? ((y + 1) % ny) : (y + 1 >= ny ? ny - 1 : y + 1);
      for (int32_t x = 0; x < nx; x++) {
        if (bc_mode == 2) {
          dst[(size_t)y * nx + x] = dir_val;
        } else {
          int32_t xm = (bc_mode == 1) ? ((x + nx - 1) % nx) : (x == 0 ? 0 : x - 1);
          int32_t xp = (bc_mode == 1) ? ((x + 1) % nx) : (x + 1 >= nx ? nx - 1 : x + 1);
          float c = src[(size_t)y * nx + x];
          float lap = src[(size_t)y * nx + xm] + src[(size_t)y * nx + xp]
                    + src[(size_t)ym * nx + x] + src[(size_t)yp * nx + x] - 4.0f * c;
          dst[(size_t)y * nx + x] = c + r * lap;
        }
      }
    }
    /* Boundary cols x = 0 and x = nx - 1 (interior y) */
    for (int32_t y = 1; y < ny - 1; y++) {
      for (int32_t b = 0; b < 2; b++) {
        int32_t x = (b == 0) ? 0 : (nx - 1);
        if (b == 1 && nx == 1) break;
        if (bc_mode == 2) {
          dst[(size_t)y * nx + x] = dir_val;
        } else {
          int32_t xm = (bc_mode == 1) ? ((x + nx - 1) % nx) : (x == 0 ? 0 : x - 1);
          int32_t xp = (bc_mode == 1) ? ((x + 1) % nx) : (x + 1 >= nx ? nx - 1 : x + 1);
          float c = src[(size_t)y * nx + x];
          float lap = src[(size_t)y * nx + xm] + src[(size_t)y * nx + xp]
                    + src[(size_t)(y - 1) * nx + x] + src[(size_t)(y + 1) * nx + x] - 4.0f * c;
          dst[(size_t)y * nx + x] = c + r * lap;
        }
      }
    }
    float *tmp = src; src = dst; dst = tmp;
  }
  return (steps & 1);
}
