#ifndef LITERT_GRAPH_H
#define LITERT_GRAPH_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lrtg_environment lrtg_environment;
typedef struct lrtg_model lrtg_model;
typedef struct lrtg_signature lrtg_signature;

typedef struct {
  int code;
  const char *message;
  const char *port;
} lrtg_result;

typedef struct {
  const char *name;
  size_t rank;
  const int32_t *dimensions;
  const char *type_name;
  bool per_tensor, per_channel;
  float scale;
  int64_t zero_point;
} lrtg_tensor;

// Signatures borrow the model, which borrows the environment.
lrtg_result lrtg_environment_open(lrtg_environment **out);
void lrtg_environment_close(lrtg_environment *env);
lrtg_result lrtg_model_open(lrtg_environment *env, const char *path, int gpu_precision,
                           int cpu_threads, lrtg_model **out);
void lrtg_model_close(lrtg_model *model);

lrtg_result lrtg_gpu_nodes(lrtg_model *model, int *gpu, int *total);
lrtg_result lrtg_signature_count(lrtg_model *model, size_t *out);
lrtg_result lrtg_signature_describe(lrtg_model *model, size_t index, const char **key, lrtg_signature **out);
void lrtg_signature_close(lrtg_signature *sig);
lrtg_result lrtg_tensor_count(const lrtg_signature *sig, bool input, size_t *out);
lrtg_result lrtg_tensor_info(const lrtg_signature *sig, bool input, size_t index,
                             lrtg_tensor *out);
lrtg_result lrtg_prepare_buffer(lrtg_signature *sig, bool input, size_t index, size_t bytes);
lrtg_result lrtg_write(lrtg_signature *sig, size_t index, const void *data, size_t bytes);
lrtg_result lrtg_run(lrtg_signature *sig);
lrtg_result lrtg_read(lrtg_signature *sig, size_t index, void *data, size_t bytes);

#ifdef __cplusplus
}
#endif
#endif
