#ifndef LITERT_GRAPH_H
#define LITERT_GRAPH_H

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lrtg_environment lrtg_environment;
typedef struct lrtg_model lrtg_model;
typedef struct lrtg_signature lrtg_signature;

typedef struct {
  int code;
  const char *message;
} lrtg_result;

typedef enum { LRTG_OTHER, LRTG_FLOAT32, LRTG_INT32 } lrtg_type;
typedef struct {
  const char *name;
  size_t bytes;
  lrtg_type type;
} lrtg_tensor;

// Close signatures before their model, and models before their environment.
// Serialize access to each model and its signatures.
lrtg_result lrtg_environment_open(lrtg_environment **out);
void lrtg_environment_close(lrtg_environment *env);
lrtg_result lrtg_model_open(lrtg_environment *env, const char *path, bool gpu,
                           int cpu_threads, lrtg_model **out);
void lrtg_model_close(lrtg_model *model);

// A null key selects the first signature.
lrtg_result lrtg_signature_open(lrtg_model *model, const char *key, lrtg_signature **out);
void lrtg_signature_close(lrtg_signature *sig);
lrtg_result lrtg_tensor_count(const lrtg_signature *sig, bool input, size_t *out);
lrtg_result lrtg_tensor_info(const lrtg_signature *sig, bool input, size_t index,
                             lrtg_tensor *out);
lrtg_result lrtg_write(lrtg_signature *sig, size_t index, const void *data, size_t bytes);
lrtg_result lrtg_run(lrtg_signature *sig);
lrtg_result lrtg_read(lrtg_signature *sig, size_t index, void *data, size_t bytes);

#ifdef __cplusplus
}
#endif
#endif
