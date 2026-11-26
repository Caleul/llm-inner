#include "sampler.h"
#include <math.h>
#include <stdlib.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

static int cmp_sample_cand_desc(const void *a, const void *b) {
    float va = ((const SampleCand *)a)->val;
    float vb = ((const SampleCand *)b)->val;
    return (va < vb) ? 1 : ((va > vb) ? -1 : 0);
}

static void select_top_k_desc(SampleCand *arr, uint32_t n, uint32_t k) {
    if (k == 0u || k >= n) return;
    uint32_t lo = 0u, hi = n - 1u;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        float pivot = arr[mid].val;
        uint32_t i = lo, j = hi;
        while (i <= j) {
            while (arr[i].val > pivot) i++;
            while (arr[j].val < pivot) {
                if (j == 0u) break;
                j--;
            }
            if (i <= j) {
                SampleCand tmp = arr[i];
                arr[i] = arr[j];
                arr[j] = tmp;
                i++;
                if (j == 0u) break;
                j--;
            }
        }
        if (k <= j) {
            hi = j;
        } else if (k >= i) {
            lo = i;
        } else {
            break;
        }
    }
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rng_uniform_f32(uint64_t *state) {
    return (float)((splitmix64_next(state) >> 40) * (1.0 / 16777216.0));
}

static float find_max_logit(const float *logits, uint32_t vocab, uint32_t *outArgmax) {
    float maxV = -1e30f;
    uint32_t argmax = 0u;
    uint32_t i = 0u;
#ifdef __ARM_NEON
    float32x4_t vm0 = vdupq_n_f32(-1e30f);
    float32x4_t vm1 = vdupq_n_f32(-1e30f);
    float32x4_t vm2 = vdupq_n_f32(-1e30f);
    float32x4_t vm3 = vdupq_n_f32(-1e30f);
    uint32_t vecEnd = vocab & ~15u;
    for (; i < vecEnd; i += 16u) {
        vm0 = vmaxq_f32(vm0, vld1q_f32(logits + i));
        vm1 = vmaxq_f32(vm1, vld1q_f32(logits + i + 4u));
        vm2 = vmaxq_f32(vm2, vld1q_f32(logits + i + 8u));
        vm3 = vmaxq_f32(vm3, vld1q_f32(logits + i + 12u));
    }
    float32x4_t vm = vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3));
    maxV = vmaxvq_f32(vm);
    for (; i < vocab; i++) {
        if (logits[i] > maxV) maxV = logits[i];
    }
    if (outArgmax) {
        float32x4_t vTarget = vdupq_n_f32(maxV);
        uint32_t j = 0u;
        uint32_t end4 = vocab & ~3u;
        int found = 0;
        for (; j < end4; j += 4u) {
            uint32x4_t eq = vceqq_f32(vld1q_f32(logits + j), vTarget);
            if (vmaxvq_u32(eq) != 0u) {
                for (uint32_t k = 0u; k < 4u; k++) {
                    if (logits[j + k] == maxV) {
                        argmax = j + k;
                        found = 1;
                        break;
                    }
                }
                if (found) break;
            }
        }
        if (!found) {
            for (; j < vocab; j++) {
                if (logits[j] == maxV) {
                    argmax = j;
                    break;
                }
            }
        }
        *outArgmax = argmax;
    }
#else
    for (; i < vocab; i++) {
        float v = logits[i];
        if (v > maxV) {
            maxV = v;
            argmax = i;
        }
    }
    if (outArgmax) *outArgmax = argmax;
#endif
    return maxV;
}

uint32_t sample_from_logits(
    const float *logits,
    uint32_t vocab,
    float temperature,
    float topP,
    int topK,
    uint64_t *rngState,
    SampleCand *candBuf
) {
    if (temperature <= 1e-6f || topK == 1) {
        uint32_t argmax = 0u;
        (void)find_max_logit(logits, vocab, &argmax);
        return argmax;
    }

    float maxV = find_max_logit(logits, vocab, NULL);
    float thresh = maxV - 18.0f * temperature;
    uint32_t cnt = 0u;
    uint32_t i = 0u;
#ifdef __ARM_NEON
    float32x4_t vThresh = vdupq_n_f32(thresh);
    uint32_t end4 = vocab & ~3u;
    for (; i < end4; i += 4u) {
        float32x4_t lv = vld1q_f32(logits + i);
        uint32x4_t mask = vcgeq_f32(lv, vThresh);
        if (vmaxvq_u32(mask) != 0u) {
            float lane[4];
            vst1q_f32(lane, lv);
            for (uint32_t k = 0u; k < 4u; k++) {
                if (lane[k] >= thresh) {
                    candBuf[cnt].tok = i + k;
                    candBuf[cnt].val = lane[k];
                    cnt++;
                }
            }
        }
    }
#endif
    for (; i < vocab; i++) {
        float v = logits[i];
        if (v >= thresh) {
            candBuf[cnt].tok = i;
            candBuf[cnt].val = v;
            cnt++;
        }
    }
    if (cnt == 0u) {
        uint32_t argmax = 0u;
        (void)find_max_logit(logits, vocab, &argmax);
        return argmax;
    }
    if (topK > 0 && cnt > (uint32_t)topK) {
        select_top_k_desc(candBuf, cnt, (uint32_t)topK);
        cnt = (uint32_t)topK;
    }
    if (cnt > 1u) {
        qsort(candBuf, cnt, sizeof(SampleCand), cmp_sample_cand_desc);
    }

    double sumP = 0.0;
    float invT = 1.0f / temperature;
    for (uint32_t c = 0u; c < cnt; c++) {
        float p = expf((candBuf[c].val - maxV) * invT);
        candBuf[c].val = p;
        sumP += (double)p;
    }
    if (sumP <= 0.0) return candBuf[0].tok;

    uint32_t keep = cnt;
    double truncSum = sumP;
    if (topP > 0.0f && topP < 1.0f) {
        double target = (double)topP * sumP;
        double cum = 0.0;
        keep = 0u;
        for (uint32_t c = 0u; c < cnt; c++) {
            cum += (double)candBuf[c].val;
            keep = c + 1u;
            if (cum >= target) break;
        }
        truncSum = cum;
    }

    double r = (double)rng_uniform_f32(rngState) * truncSum;
    double acc = 0.0;
    for (uint32_t c = 0u; c < keep; c++) {
        acc += (double)candBuf[c].val;
        if (r <= acc) return candBuf[c].tok;
    }
    return candBuf[keep - 1u].tok;
}
