// Minimal device-resident weight cache backend. All matrices are row-major FP32.
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    cublasHandle_t handle;
    float *a, *b, *c;
    size_t ca, cb, cc;
} Context;

static int reserve(float **ptr, size_t *cap, size_t count) {
    if (count <= *cap) return 0;
    if (*ptr && cudaFree(*ptr) != cudaSuccess) return 1;
    *ptr = NULL; *cap = 0;
    if (cudaMalloc((void **)ptr, count * sizeof(float)) != cudaSuccess) return 1;
    *cap = count;
    return 0;
}

void *ferric_gemm_create(void) {
    Context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    if (cublasCreate(&ctx->handle) != CUBLAS_STATUS_SUCCESS) { free(ctx); return NULL; }
    return ctx;
}
void ferric_gemm_destroy(void *opaque) {
    Context *ctx = opaque;
    cudaFree(ctx->a); cudaFree(ctx->b); cudaFree(ctx->c);
    cublasDestroy(ctx->handle);
    free(ctx);
}
void *ferric_gemm_upload(const float *src, size_t count) {
    float *dst = NULL;
    if (cudaMalloc((void **)&dst, count * sizeof(float)) != cudaSuccess) return NULL;
    if (cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dst); return NULL;
    }
    return dst;
}
void ferric_gemm_release(void *ptr) { cudaFree(ptr); }

int ferric_gemm_run(void *opaque, int m, int n, int k, int ta, int tb,
                    const float *a, const float *b, const float *resident_b, float *c) {
    Context *ctx = opaque;
    const size_t na = (size_t)m * k, nb = (size_t)n * k, nc = (size_t)m * n;
    if (reserve(&ctx->a, &ctx->ca, na) || reserve(&ctx->c, &ctx->cc, nc)) return 1;
    if (cudaMemcpy(ctx->a, a, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    if (!resident_b) {
        if (reserve(&ctx->b, &ctx->cb, nb)) return 3;
        if (cudaMemcpy(ctx->b, b, nb * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return 4;
        resident_b = ctx->b;
    }
    const float alpha = 1, beta = 0;
    // (AB)^T = B^T A^T; column-major BLAS on row-major storage.
    cublasStatus_t status;
    if (m == 1 && !ta) {
        status = cublasSgemv(ctx->handle, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                            tb ? k : n, tb ? n : k, &alpha,
                            resident_b, tb ? k : n, ctx->a, 1, &beta, ctx->c, 1);
    } else {
        status = cublasSgemm(ctx->handle, tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                            ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                            n, m, k, &alpha, resident_b, tb ? k : n,
                            ctx->a, ta ? m : k, &beta, ctx->c, n);
    }
    if (status != CUBLAS_STATUS_SUCCESS) return 100 + (int)status;
    if (cudaMemcpy(c, ctx->c, nc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return 5;
    return 0;
}
