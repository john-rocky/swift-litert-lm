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

struct lrtg_environment { LiteRtEnvironment handle; };
struct lrtg_model {
  LiteRtEnvironment env;
  LiteRtModel model;
  LiteRtOptions options;
  LiteRtCompiledModel compiled;
};
typedef struct {
  size_t count;
  LiteRtTensorBuffer *buffers;
  lrtg_tensor *info;
} port_list;
struct lrtg_signature {
  LiteRtCompiledModel compiled;
  size_t index;
  port_list inputs, outputs;
};

#define OK ((lrtg_result){0, "OK"})
#define INVALID(message) ((lrtg_result){kLiteRtStatusErrorInvalidArgument, message})
#define NO_MEMORY ((lrtg_result){kLiteRtStatusErrorMemoryAllocationFailure, "Out of memory"})
#define CALL(call) do { \
  LiteRtStatus status = (call); \
  if (status != kLiteRtStatusOk) return (lrtg_result){status, #call " failed"}; \
} while (0)
#define BUILD(call) do { \
  LiteRtStatus status = (call); \
  if (status != kLiteRtStatusOk) { result = (lrtg_result){status, #call " failed"}; goto fail; } \
} while (0)

lrtg_result lrtg_environment_open(lrtg_environment **out) {
  if (!out) return INVALID("Missing environment output");
  *out = NULL;
  lrtg_environment *env = calloc(1, sizeof(*env));
  if (!env) return NO_MEMORY;
  LiteRtStatus status = LiteRtCreateEnvironment(0, NULL, &env->handle);
  if (status != kLiteRtStatusOk) {
    lrtg_environment_close(env);
    return (lrtg_result){status, "LiteRtCreateEnvironment failed"};
  }
  *out = env;
  return OK;
}

void lrtg_environment_close(lrtg_environment *env) {
  if (!env) return;
  if (env->handle) LiteRtDestroyEnvironment(env->handle);
  free(env);
}

lrtg_result lrtg_model_open(lrtg_environment *env, const char *path, bool gpu,
                           int cpu_threads, lrtg_model **out) {
  if (!out) return INVALID("Missing model output");
  *out = NULL;
  if (!env || !path || !*path || cpu_threads < 1) return INVALID("Invalid model settings");
  lrtg_model *model = calloc(1, sizeof(*model));
  if (!model) return NO_MEMORY;
  model->env = env->handle;

  lrtg_result result;
  LiteRtOpaqueOptions opaque = NULL;
  char *payload = NULL;
  BUILD(LiteRtCreateModelFromFile(model->env, path, &model->model));
  BUILD(LiteRtCreateOptions(&model->options));
  LiteRtHwAcceleratorSet accelerators = kLiteRtHwAcceleratorCpu;
  if (gpu) accelerators |= kLiteRtHwAcceleratorGpu;
  BUILD(LiteRtSetOptionsHardwareAccelerators(model->options, accelerators));

  char threads[48];
  snprintf(threads, sizeof(threads), "num_threads = %d\n", cpu_threads);
  const char *values[] = {threads, "precision = 1\nenable_constant_tensors_sharing = true\n"};
  const char *keys[] = {"xnnpack", "gpu_options"};
  for (int i = 0; i < (gpu ? 2 : 1); ++i) {
    payload = malloc(strlen(values[i]) + 1);
    if (!payload) { result = NO_MEMORY; goto fail; }
    strcpy(payload, values[i]);
    BUILD(LiteRtCreateOpaqueOptions(keys[i], payload, free, &opaque));
    payload = NULL;
    BUILD(LiteRtAddOpaqueOptions(model->options, opaque));
    opaque = NULL;
  }
  BUILD(LiteRtCreateCompiledModel(model->env, model->model, model->options, &model->compiled));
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

static lrtg_result ports_open(lrtg_model *model, LiteRtSignature signature, size_t index,
                               bool input, port_list *ports) {
  if (input) {
    CALL(LiteRtGetNumSignatureInputs(signature, &ports->count));
  } else {
    CALL(LiteRtGetNumSignatureOutputs(signature, &ports->count));
  }
  if (!ports->count) return OK;
  ports->buffers = calloc(ports->count, sizeof(*ports->buffers));
  ports->info = calloc(ports->count, sizeof(*ports->info));
  if (!ports->buffers || !ports->info) return NO_MEMORY;

  for (size_t i = 0; i < ports->count; ++i) {
    LiteRtTensor tensor;
    LiteRtRankedTensorType type;
    LiteRtTensorBufferRequirements requirements;
    lrtg_tensor *info = &ports->info[i];
    if (input) {
      CALL(LiteRtGetSignatureInputName(signature, i, &info->name));
      CALL(LiteRtGetSignatureInputTensorByIndex(signature, i, &tensor));
      CALL(LiteRtGetCompiledModelInputBufferRequirements(model->compiled, index, i, &requirements));
    } else {
      CALL(LiteRtGetSignatureOutputName(signature, i, &info->name));
      CALL(LiteRtGetSignatureOutputTensorByIndex(signature, i, &tensor));
      CALL(LiteRtGetCompiledModelOutputBufferRequirements(model->compiled, index, i, &requirements));
    }
    CALL(LiteRtGetRankedTensorType(tensor, &type));
    CALL(LiteRtCreateManagedTensorBufferFromRequirements(model->env, &type, requirements,
                                                         &ports->buffers[i]));
    CALL(LiteRtGetTensorBufferPackedSize(ports->buffers[i], &info->bytes));
    if (type.element_type == kLiteRtElementTypeFloat32) info->type = LRTG_FLOAT32;
    if (type.element_type == kLiteRtElementTypeInt32) info->type = LRTG_INT32;
  }
  return OK;
}

lrtg_result lrtg_signature_open(lrtg_model *model, const char *key, lrtg_signature **out) {
  if (!out) return INVALID("Missing signature output");
  *out = NULL;
  if (!model) return INVALID("Missing model");
  size_t count;
  CALL(LiteRtGetNumModelSignatures(model->model, &count));
  for (size_t i = 0; i < count; ++i) {
    LiteRtSignature signature;
    const char *name;
    CALL(LiteRtGetModelSignature(model->model, i, &signature));
    CALL(LiteRtGetSignatureKey(signature, &name));
    if (key && (!name || strcmp(name, key))) continue;

    lrtg_signature *sig = calloc(1, sizeof(*sig));
    if (!sig) return NO_MEMORY;
    sig->index = i;
    sig->compiled = model->compiled;
    lrtg_result result = ports_open(model, signature, i, true, &sig->inputs);
    if (!result.code) result = ports_open(model, signature, i, false, &sig->outputs);
    if (result.code) { lrtg_signature_close(sig); return result; }
    *out = sig;
    return OK;
  }
  return (lrtg_result){kLiteRtStatusErrorNotFound, "Model signature not found"};
}

static void ports_close(port_list *ports) {
  if (ports->buffers) {
    for (size_t i = 0; i < ports->count; ++i) {
      if (ports->buffers[i]) LiteRtDestroyTensorBuffer(ports->buffers[i]);
    }
  }
  free(ports->buffers);
  free(ports->info);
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
  *out = ports->info[index];
  return OK;
}

lrtg_result lrtg_write(lrtg_signature *sig, size_t index, const void *data, size_t bytes) {
  lrtg_tensor info;
  lrtg_result result = lrtg_tensor_info(sig, true, index, &info);
  if (result.code) return result;
  if (!data || bytes != info.bytes) return INVALID("Incorrect input byte size or missing data");
  LiteRtTensorBuffer buffer = sig->inputs.buffers[index];
  void *address;
  CALL(LiteRtLockTensorBuffer(buffer, &address, kLiteRtTensorBufferLockModeWrite));
  memcpy(address, data, bytes);
  CALL(LiteRtUnlockTensorBuffer(buffer));
  return OK;
}

lrtg_result lrtg_run(lrtg_signature *sig) {
  if (!sig) return INVALID("Missing signature");
  CALL(LiteRtRunCompiledModel(sig->compiled, sig->index, sig->inputs.count, sig->inputs.buffers,
                              sig->outputs.count, sig->outputs.buffers));
  return OK;
}

lrtg_result lrtg_read(lrtg_signature *sig, size_t index, void *data, size_t bytes) {
  lrtg_tensor info;
  lrtg_result result = lrtg_tensor_info(sig, false, index, &info);
  if (result.code) return result;
  if (!data || bytes != info.bytes) return INVALID("Incorrect output byte size or missing data");
  LiteRtTensorBuffer buffer = sig->outputs.buffers[index];
  void *address;
  CALL(LiteRtLockTensorBuffer(buffer, &address, kLiteRtTensorBufferLockModeRead));
  memcpy(data, address, bytes);
  CALL(LiteRtUnlockTensorBuffer(buffer));
  return OK;
}
