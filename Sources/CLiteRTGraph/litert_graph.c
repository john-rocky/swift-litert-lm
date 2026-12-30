#include "litert_graph.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(kLiteRtDelegatePrecisionFp16 == 1, "Unexpected FP16 precision");
_Static_assert(kLiteRtDelegatePrecisionFp32 == 2, "Unexpected FP32 precision");
_Static_assert(kLiteRtDelegatePrecisionFp16WithFp32Accum == 3, "Unexpected mixed precision");

struct lrtg_environment { LiteRtEnvironment handle; };
struct lrtg_model {
  LiteRtEnvironment env;
  LiteRtModel model;
  LiteRtOptions options;
  LiteRtCompiledModel compiled;
};
typedef struct {
  LiteRtRankedTensorType type;
  lrtg_tensor info;
  size_t bytes;
} port;
typedef struct {
  size_t count;
  LiteRtTensorBuffer *buffers;
  port *items;
} port_list;
struct lrtg_signature {
  lrtg_model *model;
  size_t index;
  port_list inputs, outputs;
};

#define OK ((lrtg_result){0, "OK", NULL})
#define INVALID(message) ((lrtg_result){kLiteRtStatusErrorInvalidArgument, message, NULL})
#define NO_MEMORY ((lrtg_result){kLiteRtStatusErrorMemoryAllocationFailure, "Out of memory", NULL})
#define CALL(action, call) CHECK(NULL, action, call)
#define CHECK(port_name, action, call) do { \
  LiteRtStatus status = (call); \
  if (status != kLiteRtStatusOk) return (lrtg_result){status, "Could not " action, port_name}; \
} while (0)
#define BUILD(action, call) do { \
  LiteRtStatus status = (call); \
  if (status != kLiteRtStatusOk) { result = (lrtg_result){status, "Could not " action, NULL}; goto fail; } \
} while (0)

lrtg_result lrtg_environment_open(lrtg_environment **out) {
  if (!out) return INVALID("Missing environment output");
  *out = NULL;
  lrtg_environment *env = calloc(1, sizeof(*env));
  if (!env) return NO_MEMORY;
  LiteRtStatus status = LiteRtCreateEnvironment(0, NULL, &env->handle);
  if (status != kLiteRtStatusOk) {
    lrtg_environment_close(env);
    return (lrtg_result){status, "Could not create the runtime environment", NULL};
  }
  *out = env;
  return OK;
}

void lrtg_environment_close(lrtg_environment *env) {
  if (!env) return;
  if (env->handle) LiteRtDestroyEnvironment(env->handle);
  free(env);
}

lrtg_result lrtg_model_open(lrtg_environment *env, const char *path, int gpu_precision,
                           int cpu_threads, lrtg_model **out) {
  if (!out) return INVALID("Missing model output");
  *out = NULL;
  if (!env || !path || !*path || cpu_threads < 1) return INVALID("Invalid model settings");
  if (gpu_precision != 0 && gpu_precision != kLiteRtDelegatePrecisionFp16 &&
      gpu_precision != kLiteRtDelegatePrecisionFp32 &&
      gpu_precision != kLiteRtDelegatePrecisionFp16WithFp32Accum)
    return INVALID("Invalid GPU precision");
  lrtg_model *model = calloc(1, sizeof(*model));
  if (!model) return NO_MEMORY;
  model->env = env->handle;

  lrtg_result result;
  LiteRtOpaqueOptions opaque = NULL;
  char *payload = NULL;
  BUILD("load the model file", LiteRtCreateModelFromFile(model->env, path, &model->model));
  BUILD("create model options", LiteRtCreateOptions(&model->options));
  LiteRtHwAcceleratorSet accelerators = kLiteRtHwAcceleratorCpu;
  if (gpu_precision) accelerators |= kLiteRtHwAcceleratorGpu;
  BUILD("select hardware accelerators", LiteRtSetOptionsHardwareAccelerators(model->options, accelerators));

  char threads[48], gpu[96];
  snprintf(threads, sizeof(threads), "num_threads = %d\n", cpu_threads);
  // Audio encoders share weights across window lengths.
  snprintf(gpu, sizeof(gpu), "precision = %d\nenable_constant_tensors_sharing = true\n", gpu_precision);
  const char *values[] = {threads, gpu};
  const char *keys[] = {"xnnpack", "gpu_options"};
  for (int i = 0; i < (gpu_precision ? 2 : 1); ++i) {
    payload = malloc(strlen(values[i]) + 1);
    if (!payload) { result = NO_MEMORY; goto fail; }
    strcpy(payload, values[i]);
    BUILD("create accelerator options", LiteRtCreateOpaqueOptions(keys[i], payload, free, &opaque));
    payload = NULL;
    BUILD("apply accelerator options", LiteRtAddOpaqueOptions(model->options, opaque));
    opaque = NULL;
  }
  BUILD("compile the model", LiteRtCreateCompiledModel(model->env, model->model, model->options, &model->compiled));
  *out = model;
  return OK;

fail:
  free(payload);
  if (opaque) LiteRtDestroyOpaqueOptions(opaque);
  lrtg_model_close(model);
  return result;
}

void lrtg_model_close(lrtg_model *model) {
  if (!model) return;
  if (model->compiled) LiteRtDestroyCompiledModel(model->compiled);
  if (model->options) LiteRtDestroyOptions(model->options);
  if (model->model) LiteRtDestroyModel(model->model);
  free(model);
}

lrtg_result lrtg_gpu_nodes(lrtg_model *model, int *gpu, int *total) {
  if (!model || !gpu || !total) return INVALID("Missing model or placement");
  LiteRtDelegationMetricsConst metrics;
  LiteRtParamIndex count;
  CALL("read accelerator placement", LiteRtCompiledModelGetDelegationMetrics(model->compiled, &metrics));
  CALL("read accelerator placement", LiteRtGetDelegationMetricsTotalNodeCount(metrics, total));
  CALL("read accelerator placement", LiteRtGetNumDelegationMetricsAccelerators(metrics, &count));
  *gpu = 0;
  for (LiteRtParamIndex i = 0; i < count; ++i) {
    LiteRtAcceleratorDelegationMetricsConst accelerator;
    LiteRtHwAcceleratorSet hardware;
    CALL("read accelerator placement", LiteRtGetDelegationMetricsAccelerator(metrics, i, &accelerator));
    CALL("read accelerator placement", LiteRtGetAcceleratorDelegationMetricsHardwareType(accelerator, &hardware));
    if (hardware & kLiteRtHwAcceleratorGpu) {
      int nodes;
      CALL("read accelerator placement", LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(accelerator, &nodes));
      *gpu += nodes;
    }
  }
  return OK;
}

lrtg_result lrtg_signature_count(lrtg_model *model, size_t *out) {
  if (!model || !out) return INVALID("Missing model or signature count");
  CALL("count signatures", LiteRtGetNumModelSignatures(model->model, out));
  return OK;
}

static const char *type_name(LiteRtElementType type) {
  switch (type) {
    case kLiteRtElementTypeNone: return "none";
    case kLiteRtElementTypeBool: return "bool";
    case kLiteRtElementTypeInt2: return "int2";
    case kLiteRtElementTypeInt4: return "int4";
    case kLiteRtElementTypeInt8: return "int8";
    case kLiteRtElementTypeInt16: return "int16";
    case kLiteRtElementTypeInt32: return "int32";
    case kLiteRtElementTypeInt64: return "int64";
    case kLiteRtElementTypeUInt4: return "uint4";
    case kLiteRtElementTypeUInt8: return "uint8";
    case kLiteRtElementTypeUInt16: return "uint16";
    case kLiteRtElementTypeUInt32: return "uint32";
    case kLiteRtElementTypeUInt64: return "uint64";
    case kLiteRtElementTypeFloat8E4M3FN: return "float8e4m3fn";
    case kLiteRtElementTypeFloat8E5M2: return "float8e5m2";
    case kLiteRtElementTypeFloat16: return "float16";
    case kLiteRtElementTypeBFloat16: return "bfloat16";
    case kLiteRtElementTypeFloat32: return "float32";
    case kLiteRtElementTypeFloat64: return "float64";
    case kLiteRtElementTypeComplex64: return "complex64";
    case kLiteRtElementTypeComplex128: return "complex128";
    case kLiteRtElementTypeTfResource: return "resource";
    case kLiteRtElementTypeTfString: return "string";
    case kLiteRtElementTypeTfVariant: return "variant";
    default: return "unknown";
  }
}

static lrtg_result ports_open(LiteRtSignature signature, bool input, port_list *ports) {
  if (input) {
    CALL("count inputs", LiteRtGetNumSignatureInputs(signature, &ports->count));
  } else {
    CALL("count outputs", LiteRtGetNumSignatureOutputs(signature, &ports->count));
  }
  if (!ports->count) return OK;
  ports->items = calloc(ports->count, sizeof(*ports->items));
  if (!ports->items) return NO_MEMORY;

  for (size_t i = 0; i < ports->count; ++i) {
    LiteRtTensor tensor;
    port *item = &ports->items[i];
    lrtg_tensor *info = &item->info;
    if (input) {
      CALL("read the input name", LiteRtGetSignatureInputName(signature, i, &info->name));
      CHECK(info->name, "get the input tensor", LiteRtGetSignatureInputTensorByIndex(signature, i, &tensor));
    } else {
      CALL("read the output name", LiteRtGetSignatureOutputName(signature, i, &info->name));
      CHECK(info->name, "get the output tensor", LiteRtGetSignatureOutputTensorByIndex(signature, i, &tensor));
    }
    LiteRtTensorTypeId kind;
    CHECK(info->name, "read the tensor type", LiteRtGetTensorTypeId(tensor, &kind));
    if (kind == kLiteRtUnrankedTensorType) {
      LiteRtUnrankedTensorType unranked;
      CHECK(info->name, "read the unranked tensor type", LiteRtGetUnrankedTensorType(tensor, &unranked));
      item->type.element_type = unranked.element_type;
      item->type.layout.rank = 1;
      item->type.layout.dimensions[0] = -1;
    } else {
      CHECK(info->name, "read the tensor shape and type", LiteRtGetRankedTensorType(tensor, &item->type));
    }
    info->rank = item->type.layout.rank;
    if (info->rank > LITERT_TENSOR_MAX_RANK) return INVALID("Invalid tensor rank");
    info->dimensions = item->type.layout.dimensions;
    info->type_name = type_name(item->type.element_type);
    LiteRtQuantizationTypeId quantization;
    CHECK(info->name, "identify the quantization scheme", LiteRtGetQuantizationTypeId(tensor, &quantization));
    info->per_channel = quantization == kLiteRtQuantizationPerChannel;
    info->per_tensor = quantization == kLiteRtQuantizationPerTensor;
    if (info->per_tensor) {
      LiteRtQuantizationPerTensor parameters;
      CHECK(info->name, "read the quantization parameters", LiteRtGetPerTensorQuantization(tensor, &parameters));
      info->scale = parameters.scale;
      info->zero_point = parameters.zero_point;
    }
  }
  return OK;
}

lrtg_result lrtg_signature_describe(lrtg_model *model, size_t index, const char **key, lrtg_signature **out) {
  if (!model || !key || !out) return INVALID("Missing signature arguments");
  *out = NULL;
  LiteRtSignature signature;
  CALL("get the model signature", LiteRtGetModelSignature(model->model, index, &signature));
  CALL("read the signature name", LiteRtGetSignatureKey(signature, key));
  lrtg_signature *sig = calloc(1, sizeof(*sig));
  if (!sig) return NO_MEMORY;
  sig->index = index;
  sig->model = model;
  lrtg_result result = ports_open(signature, true, &sig->inputs);
  if (!result.code) result = ports_open(signature, false, &sig->outputs);
  if (result.code) { lrtg_signature_close(sig); return result; }
  *out = sig;
  return OK;
}

// Listing signatures should not allocate every length's input and output buffers.
lrtg_result lrtg_prepare_buffer(lrtg_signature *sig, bool input, size_t i, size_t bytes) {
  if (!sig) return INVALID("Missing signature");
  if (bytes > 2000000000) return INVALID("Tensor exceeds 2 GB");
  port_list *ports = input ? &sig->inputs : &sig->outputs;
  if (i >= ports->count) return INVALID("Tensor index is out of range");
  if (!ports->buffers) {
    ports->buffers = calloc(ports->count, sizeof(*ports->buffers));
    if (!ports->buffers) return NO_MEMORY;
  }
  port *item = &ports->items[i];
  if (ports->buffers[i]) {
    if (item->bytes != bytes) return INVALID("Prepared buffer size differs from requested size");
    return OK;
  }
  LiteRtTensorBufferRequirements requirements;
  lrtg_model *model = sig->model;
  if (input) {
    CALL("get input buffer requirements", LiteRtGetCompiledModelInputBufferRequirements(model->compiled, sig->index, i, &requirements));
  } else {
    CALL("get output buffer requirements", LiteRtGetCompiledModelOutputBufferRequirements(model->compiled, sig->index, i, &requirements));
  }
  LiteRtTensorBuffer buffer;
  CALL("allocate the tensor buffer", LiteRtCreateManagedTensorBufferFromRequirements(model->env, &item->type, requirements, &buffer));
  LiteRtStatus status = LiteRtGetTensorBufferPackedSize(buffer, &item->bytes);
  if (status != kLiteRtStatusOk) {
    LiteRtDestroyTensorBuffer(buffer);
    return (lrtg_result){status, "Could not read the packed buffer size", NULL};
  }
  if (item->bytes != bytes) {
    LiteRtDestroyTensorBuffer(buffer);
    return INVALID("Packed buffer size differs from tensor shape");
  }
  ports->buffers[i] = buffer;
  return OK;
}

static void ports_close(port_list *ports) {
  if (ports->buffers) {
    for (size_t i = 0; i < ports->count; ++i) {
      if (ports->buffers[i]) LiteRtDestroyTensorBuffer(ports->buffers[i]);
    }
  }
  free(ports->buffers);
  free(ports->items);
}

void lrtg_signature_close(lrtg_signature *sig) {
  if (!sig) return;
  ports_close(&sig->inputs);
  ports_close(&sig->outputs);
  free(sig);
}

lrtg_result lrtg_tensor_count(const lrtg_signature *sig, bool input, size_t *out) {
  if (!sig || !out) return INVALID("Missing signature or tensor count");
  *out = input ? sig->inputs.count : sig->outputs.count;
  return OK;
}

lrtg_result lrtg_tensor_info(const lrtg_signature *sig, bool input, size_t index,
                             lrtg_tensor *out) {
  if (!sig || !out) return INVALID("Missing signature or tensor information");
  const port_list *ports = input ? &sig->inputs : &sig->outputs;
  if (index >= ports->count) return INVALID("Tensor index is out of range");
  *out = ports->items[index].info;
  return OK;
}

lrtg_result lrtg_write(lrtg_signature *sig, size_t index, const void *data, size_t bytes) {
  if (!sig || index >= sig->inputs.count) return INVALID("Invalid input index");
  if (!sig->inputs.buffers || !sig->inputs.buffers[index]) return INVALID("Missing input buffer");
  if (bytes != sig->inputs.items[index].bytes || (!data && bytes)) return INVALID("Invalid input size");
  if (!bytes) return OK;
  LiteRtTensorBuffer buffer = sig->inputs.buffers[index];
  void *address;
  CALL("lock the tensor buffer", LiteRtLockTensorBuffer(buffer, &address, kLiteRtTensorBufferLockModeWrite));
  memcpy(address, data, bytes);
  CALL("unlock the tensor buffer", LiteRtUnlockTensorBuffer(buffer));
  return OK;
}

lrtg_result lrtg_run(lrtg_signature *sig) {
  if (!sig) return INVALID("Missing signature");
  for (size_t i = 0; i < sig->inputs.count; ++i) {
    if (!sig->inputs.buffers || !sig->inputs.buffers[i]) return INVALID("Missing input");
  }
  for (size_t i = 0; i < sig->outputs.count; ++i) {
    if (!sig->outputs.buffers || !sig->outputs.buffers[i]) return INVALID("Missing output buffer");
  }
  CALL("run the compiled model", LiteRtRunCompiledModel(sig->model->compiled, sig->index, sig->inputs.count, sig->inputs.buffers,
                              sig->outputs.count, sig->outputs.buffers));
  return OK;
}

lrtg_result lrtg_read(lrtg_signature *sig, size_t index, void *data, size_t bytes) {
  if (!sig || index >= sig->outputs.count) return INVALID("Invalid output index");
  if (!sig->outputs.buffers || !sig->outputs.buffers[index]) return INVALID("Missing output buffer");
  if (bytes != sig->outputs.items[index].bytes || (!data && bytes)) return INVALID("Invalid output size");
  if (!bytes) return OK;
  LiteRtTensorBuffer buffer = sig->outputs.buffers[index];
  void *address;
  CALL("lock the tensor buffer", LiteRtLockTensorBuffer(buffer, &address, kLiteRtTensorBufferLockModeRead));
  memcpy(data, address, bytes);
  CALL("unlock the tensor buffer", LiteRtUnlockTensorBuffer(buffer));
  return OK;
}
