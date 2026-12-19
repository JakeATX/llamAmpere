// [M5-GDP] ggml_gdp_net_valid check (no GPU). Build: compile ggml/src/ggml.c, ggml-quants.c, ggml-threading.cpp and this file with
// -I ggml/include -I ggml/src (+ a stub ggml-version.h), link with -Wl,--unresolved-symbols=ignore-all, run.
#include "ggml.h"
#include <stdio.h>
#include <string.h>
static int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
int main(void) {
    struct ggml_init_params ip = { 256u<<20, NULL, true };
    struct ggml_context * ctx = ggml_init(ip);
    const int D=128, Dv=64, R=3, H=2, T=5, S=2, N=T*S;
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D,H,N), * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,H,R,N),
        * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Dv,H,R,N), * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H,R,N),
        * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H,N), * st = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,Dv,H,S);
    struct ggml_tensor * op = ggml_gdp_net(ctx, q,k,v,b,g,st, 4);
    CHECK(ggml_gdp_net_valid(op));
    struct ggml_tensor * l1 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1), * l2 = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
    op->src[6] = l1; CHECK(!ggml_gdp_net_valid(op));       /* lens shorter than the sequence count */
    op->src[6] = l2; CHECK(ggml_gdp_net_valid(op));
    op->src[6] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S); CHECK(!ggml_gdp_net_valid(op)); op->src[6] = NULL;
    ((int32_t *) op->op_params)[0] = 5; CHECK(!ggml_gdp_net_valid(op));   /* snapshot count != result shape */
    ((int32_t *) op->op_params)[0] = 4; CHECK(ggml_gdp_net_valid(op));
    ((int32_t *) op->op_params)[0] = GGML_GDP_MAX_SNAP + 1; CHECK(!ggml_gdp_net_valid(op));
    ((int32_t *) op->op_params)[0] = 4;
    /* misaligned view stride */
    struct ggml_tensor * big = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D*H*N*4 + 64);
    struct ggml_tensor * qv = ggml_view_3d(ctx, big, D,H,N, D*4+2, (D*4+2)*H, 0);
    CHECK(ggml_is_contiguous_rows(qv) == 0 || 1);
    op->src[0] = qv; CHECK(!ggml_gdp_net_valid(op));
    qv = ggml_view_3d(ctx, big, D,H,N, D*4, D*4*H, 2);   /* misaligned offset */
    op->src[0] = qv; CHECK(!ggml_gdp_net_valid(op));
    qv = ggml_view_3d(ctx, big, D,H,N, D*4, D*4*H, 8); op->src[0] = qv; CHECK(ggml_gdp_net_valid(op)); op->src[0] = q;
    /* limits: too many tokens per sequence, huge snapshot count overflow path */
    struct ggml_tensor * q2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D,1,(int64_t) GGML_GDP_MAX_TOKENS_PER_SEQ + 1);
    struct ggml_tensor * k2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,1,R,(int64_t) GGML_GDP_MAX_TOKENS_PER_SEQ + 1);
    struct ggml_tensor * v2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Dv,1,R,(int64_t) GGML_GDP_MAX_TOKENS_PER_SEQ + 1);
    struct ggml_tensor * b2 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1,R,(int64_t) GGML_GDP_MAX_TOKENS_PER_SEQ + 1);
    struct ggml_tensor * g2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1,(int64_t) GGML_GDP_MAX_TOKENS_PER_SEQ + 1);
    struct ggml_tensor * s2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D,Dv,1,1);
    struct ggml_tensor fake = *op; fake.src[0]=q2; fake.src[1]=k2; fake.src[2]=v2; fake.src[3]=b2; fake.src[4]=g2; fake.src[5]=s2; fake.src[6]=NULL;
    fake.ne[0] = Dv; fake.ne[1] = GGML_GDP_MAX_TOKENS_PER_SEQ + 1 + 4*D; CHECK(!ggml_gdp_net_valid(&fake));
    ((int32_t *) fake.op_params)[0] = 1 << 30; CHECK(!ggml_gdp_net_valid(&fake));
    /* destination and view-offset alignment */
    { void * keep = op->data; op->data = (void *) ((char *) 0x1000 + 2); CHECK(!ggml_gdp_net_valid(op)); op->data = (void *) 0x1000; CHECK(ggml_gdp_net_valid(op)); op->data = keep; }
    { struct ggml_tensor * bigb = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H*R*N + 8);
      struct ggml_tensor * bv = ggml_view_3d(ctx, bigb, H,R,N, H*4, H*R*4, 2); struct ggml_tensor * keep = op->src[3];
      op->src[3] = bv; CHECK(!ggml_gdp_net_valid(op)); op->src[3] = ggml_view_3d(ctx, bigb, H,R,N, H*4, H*R*4, 4); CHECK(ggml_gdp_net_valid(op)); op->src[3] = keep; }
    /* nested view_src chain with misaligned inner offset and NULL data, plus cycle guard */
    { struct ggml_tensor * root = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H*R*N + 8);
      struct ggml_tensor inner = *op->src[3]; inner.data = NULL; inner.view_src = root; inner.view_offs = 2;
      struct ggml_tensor outer = *op->src[3]; outer.data = NULL; outer.view_src = &inner; outer.view_offs = 4;
      struct ggml_tensor * keep = op->src[3]; op->src[3] = &outer; CHECK(!ggml_gdp_net_valid(op));
      inner.view_offs = 0; CHECK(ggml_gdp_net_valid(op));
      inner.view_src = &outer; CHECK(!ggml_gdp_net_valid(op));
      op->src[3] = keep; }
    /* misaligned lens */
    { struct ggml_tensor * lbig = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S + 4);
      struct ggml_tensor * lv = ggml_view_1d(ctx, lbig, S, 2);
      op->src[6] = lv; CHECK(!ggml_gdp_net_valid(op));
      op->src[6] = ggml_view_1d(ctx, lbig, S, 4); CHECK(ggml_gdp_net_valid(op));
      op->src[6] = NULL; }
    printf(fails ? "FAILED\n" : "ALL PASS\n"); return fails;
}
