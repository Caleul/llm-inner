#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#define LLM_INNER_POSIX_FEATURE 1
#endif

#include "engine.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int core_is_stop_token(uint32_t tid, const uint32_t *stops, int nStops) {
    for (int i = 0; i < nStops; i++) {
        if (stops[i] == tid) return 1;
    }
    return 0;
}

#if HAS_MTP
static float core_mtp_margin_to_prob(float margin, float temp) {
    float eff = margin / ((temp > 1.0f) ? temp : 1.0f);
    float z = 0.85f * eff - 0.85f;
    if (z > 12.0f) return 0.95f;
    if (z < -12.0f) return 0.0f;
    return 0.95f / (1.0f + expf(-z));
}

static int core_adaptive_select_depth(const Top2Host *mT2, int probeD, float sampleTemp,
                                      double rateTokPerMs, uint32_t *outSaveTarget) {
    static const double kVerMs[5] = { 0.0, 58.82, 64.00, 64.44, 64.89 };
    const double kComMs = 1.52;
    double p[4] = { 0.0, 0.0, 0.0, 0.0 };
    for (int k = 0; k < probeD && k < 3; k++) {
        p[k] = (double)core_mtp_margin_to_prob(mT2[k].val1 - mT2[k].val2, sampleTemp);
    }
    int bestD = 0;
    double bestJ = -1e18;
    uint32_t bestTarget = 0u;
    double prod = 1.0, eTok = 1.0;
    for (int d = 0; d <= probeD && d <= 3; d++) {
        if (d > 0) {
            prod *= p[d - 1];
            eTok += prod;
        }
        uint32_t modeK = 0u;
        double bestPk = -1.0, pref = 1.0;
        for (int k = 0; k <= d; k++) {
            double pk = (k < d) ? (pref * (1.0 - p[k])) : pref;
            if (pk > bestPk) {
                bestPk = pk;
                modeK = (uint32_t)k;
            }
            if (k < d) pref *= p[k];
        }
        double pCom = (d == 0) ? 0.0 : (1.0 - bestPk);
        double costMs = kVerMs[d + 1] + pCom * kComMs;
        double J = eTok - rateTokPerMs * costMs;
        if (J > bestJ) {
            bestJ = J;
            bestD = d;
            bestTarget = modeK;
        }
    }
    if (outSaveTarget) *outSaveTarget = bestTarget;
    return bestD;
}
#endif

static void core_fill_linear_tree(uint32_t *inBatch, int32_t *parent, uint32_t *depth,
                                  uint32_t *ancMask, const uint32_t *tokens, uint32_t count,
                                  uint32_t *Bout) {
    for (uint32_t k = 0; k < count; k++) {
        inBatch[1 + k] = tokens[k];
        parent[1 + k] = (int32_t)k;
        depth[1 + k] = 1u + k;
        ancMask[1 + k] = (1u << (2u + k)) - 1u;
    }
    *Bout = 1u + count;
}

#if HAS_MTP
/* Hybrid tree: one MTP chain plus one PLD/NGram chain sharing the root (and
 * merging their common prefix). Node 0 is the current token and is filled by
 * the caller; indices 1..mtpCount are the MTP chain, the remaining ones the
 * PLD branch. Every node keeps a valid parent/depth/ancMask triple so the
 * existing exact tree verification can be reused unchanged. */
static uint32_t core_fill_hybrid_tree(uint32_t *inBatch, int32_t *parent, uint32_t *depth,
                                      uint32_t *ancMask, const uint32_t *mtpToks, int mtpCount,
                                      const uint32_t *pldToks, int pldCount, int *outHasBranch,
                                      uint32_t *outPldStart) {
    uint32_t n = 1u;
    for (int k = 0; k < mtpCount; k++) {
        inBatch[n] = mtpToks[k];
        parent[n] = (int32_t)k;
        depth[n] = 1u + (uint32_t)k;
        ancMask[n] = (1u << (2u + (uint32_t)k)) - 1u;
        n++;
    }
    int cp = 0;
    while (cp < pldCount && cp < mtpCount && pldToks[cp] == mtpToks[cp]) cp++;
    if (outPldStart) *outPldStart = n;
    int hasBranch = (cp < pldCount && cp < mtpCount) ? 1 : 0;
    for (int k = cp; k < pldCount; k++) {
        uint32_t idx = n;
        int32_t par = (k == cp) ? ((cp == 0) ? 0 : (int32_t)cp) : (int32_t)(idx - 1u);
        inBatch[idx] = pldToks[k];
        parent[idx] = par;
        depth[idx] = 1u + (uint32_t)k;
        ancMask[idx] = ancMask[par] | (1u << idx);
        n++;
    }
    if (outHasBranch) *outHasBranch = hasBranch;
    return n;
}
#endif

GenerateResult engine_generate(EngineState *st, const GenerateRequest *req) {
    GenerateResult res;
    memset(&res, 0, sizeof(res));
    res.finishReason = "length";
    res.cacheMode = "none";
    int traceEnabled = st->cfg.doTrace;
    if (traceEnabled) {
        memset(&st->trace, 0, sizeof(st->trace));
        if (st->ops->trace_reset) st->ops->trace_reset(st);
    }

    uint32_t maxCtx = st->cfg.maxCtx;
    uint32_t *hist = st->histBuf;
    int activeSlot = 0, activeMSlot = 0, hLen = 0;
    uint64_t rngState = req->rngState;
    int useExactLm = use_exact_lm_for_req(&st->cfg, req->doSample);
    double tPref0 = now_ms();
    float prevLastH[HIDDEN];
    uint32_t matchLen = 0u;

    int liveHit = (st->cfg.prefixCacheSlots > 0 && st->liveLen > 0u &&
                   st->liveLen < req->promptLen &&
                   memcmp(req->promptIds, st->liveTokens,
                          (size_t)st->liveLen * sizeof(uint32_t)) == 0);
    int snapIdx = prefix_cache_find_best(st, req->promptIds, req->promptLen);
    uint32_t snapLen = (snapIdx >= 0) ? st->prefixCache.slots[snapIdx].len : 0u;

    if (liveHit && st->liveLen >= snapLen) {
        matchLen = st->liveLen;
        activeSlot = st->liveSlot;
        activeMSlot = st->liveMSlot;
        memcpy(prevLastH, st->liveLastH, HIDDEN * sizeof(float));
        res.cacheMode = "live";
        st->prefixCache.hitsLive++;
    } else if (snapIdx >= 0) {
        matchLen = snapLen;
        prefix_cache_restore(st, snapIdx, prevLastH);
        activeSlot = 0;
        activeMSlot = 0;
        res.cacheMode = "snapshot";
        st->prefixCache.hitsSnapshot++;
    } else {
        if (st->ops->reset_state) st->ops->reset_state(st);
        matchLen = 0u;
        activeSlot = 0;
        activeMSlot = 0;
        res.cacheMode = "none";
        st->prefixCache.misses++;
    }
    res.cachedPrefixTokens = matchLen;

    for (uint32_t i = 0; i < req->promptLen && (uint32_t)hLen < maxCtx; i++) {
        hist[hLen++] = req->promptIds[i];
    }
    pld_reset(&st->pldIdx);
    pld_push_range(&st->pldIdx, hist, 0, hLen);

    uint32_t newLen = req->promptLen - matchLen;
    uint32_t splitSaveLen = 0u;
    int splitPinned = 0;
    if (st->prefixCache.maxSlots > 0) {
        if (req->cachePrefixLen >= 16u && req->cachePrefixLen > matchLen &&
            req->cachePrefixLen < req->promptLen && (req->promptLen - req->cachePrefixLen) >= 9u) {
            splitSaveLen = req->cachePrefixLen;
            splitPinned = 1;
        } else if (matchLen == 0u && st->cfg.prewarmEffort == PREWARM_LAZY) {
            uint32_t eLen = engine_detect_chat_prefix_len(st, req->promptIds, req->promptLen);
            if (eLen >= 16u && (req->promptLen - eLen) >= 9u) {
                splitSaveLen = eLen;
                splitPinned = 1;
            }
        }
    }

    uint32_t segStart = matchLen;
    float midLastH[HIDDEN];
    int haveMidLastH = 0;
    PrefillResult preOut;
    memset(&preOut, 0, sizeof(preOut));
    preOut.activeSlot = activeSlot;
    preOut.activeMSlot = activeMSlot;

    if (splitSaveLen > 0u) {
        PrefillRequest pr;
        memset(&pr, 0, sizeof(pr));
        pr.tokens = req->promptIds;
        pr.startPos = segStart;
        pr.endPos = splitSaveLen;
        pr.matchLen = matchLen;
        pr.fullLen = req->promptLen;
        pr.activeSlot = activeSlot;
        pr.activeMSlot = activeMSlot;
        pr.doLmHeadAtEnd = 0;
        pr.useExactLm = useExactLm;
        pr.prevLastH = (matchLen > 0u) ? prevLastH : NULL;
        PrefillResult mid;
        memset(&mid, 0, sizeof(mid));
        if (st->ops->prefill(st, &pr, &mid) != 0) {
            res.finishReason = "error";
            res.rngState = rngState;
            return res;
        }
        activeSlot = mid.activeSlot;
        activeMSlot = mid.activeMSlot;
        memcpy(midLastH, mid.lastH, HIDDEN * sizeof(float));
        haveMidLastH = 1;
        prefix_cache_save(st, req->promptIds, splitSaveLen, activeSlot, activeMSlot, mid.lastH,
                          splitPinned);
        segStart = splitSaveLen;
    }

    PrefillRequest full;
    memset(&full, 0, sizeof(full));
    full.tokens = req->promptIds;
    full.startPos = segStart;
    full.endPos = req->promptLen;
    full.matchLen = matchLen;
    full.fullLen = req->promptLen;
    full.activeSlot = activeSlot;
    full.activeMSlot = activeMSlot;
    full.doLmHeadAtEnd = 1;
    full.useExactLm = useExactLm;
    if (haveMidLastH) {
        full.prevLastH = midLastH;
    } else if (matchLen > 0u) {
        full.prevLastH = prevLastH;
    } else {
        full.prevLastH = NULL;
    }
    if (st->ops->prefill(st, &full, &preOut) != 0) {
        res.finishReason = "error";
        res.rngState = rngState;
        return res;
    }
    activeSlot = preOut.activeSlot;
    activeMSlot = preOut.activeMSlot;
    uint32_t lastPred = preOut.predTok;
    if (req->doSample && useExactLm && preOut.logitsValid) {
        lastPred = sample_from_logits(preOut.logits, VOCAB, req->temperature, req->topP,
                                      req->topK, &rngState, st->sampleCandBuf);
    }
    float lastH64[HIDDEN];
    memcpy(lastH64, preOut.lastH, HIDDEN * sizeof(float));
    res.prefillMs = now_ms() - tPref0;
    if (traceEnabled) {
        res.tracePrefill = st->trace;
        res.tracePrefill.hostMs = res.prefillMs - res.tracePrefill.cbWallMs;
        memset(&st->trace, 0, sizeof(st->trace));
        if (st->ops->trace_reset) st->ops->trace_reset(st);
    }

    int stopped = 0;
    if (core_is_stop_token(lastPred, req->stopTokens, req->numStopTokens)) {
        stopped = 1;
        res.finishReason = "stop";
    } else {
        if (req->outTokens) req->outTokens[res.numGenerated] = lastPred;
        if (req->onToken) req->onToken(lastPred, req->onTokenUser);
        res.numGenerated++;
        if ((uint32_t)hLen < maxCtx) {
            hist[hLen++] = lastPred;
            pld_push_range(&st->pldIdx, hist, hLen - 1, hLen);
        }
    }

    if (req->promptLen <= maxCtx) {
        memcpy(st->liveTokens, req->promptIds, (size_t)req->promptLen * sizeof(uint32_t));
        st->liveLen = req->promptLen;
        st->liveSlot = activeSlot;
        st->liveMSlot = activeMSlot;
        memcpy(st->liveLastH, lastH64, HIDDEN * sizeof(float));
    } else {
        st->liveLen = 0u;
    }
    if (st->prefixCache.maxSlots > 0 && req->promptLen >= 16u && newLen >= 8u) {
        prefix_cache_save(st, req->promptIds, req->promptLen, activeSlot, activeMSlot, lastH64, 0);
    }
    if (st->cfg.mode == MODE_DRAFT && st->ops->draft_prefill && !stopped &&
        req->promptLen > 0u) {
        if (st->ops->draft_prefill(st, req->promptIds, req->promptLen) != 0) {
            fprintf(stderr, "ERROR: draft model prefill failed\n");
            res.finishReason = "error";
            res.rngState = rngState;
            return res;
        }
    }

    uint32_t curTok = lastPred;
    uint32_t curPos = req->promptLen;
    if (traceEnabled) {
        memset(&st->trace, 0, sizeof(st->trace));
        if (st->ops->trace_reset) st->ops->trace_reset(st);
    }
    double tDec0 = now_ms();
    int autoMtpD = (MAX_B > 1) ? ((MAX_B - 1 < 3) ? (MAX_B - 1) : 3) : 0;
    double adaptRateEma = 0.0255;
    int specAbort = 0;

    while (!stopped && res.numGenerated < req->maxTokens && curPos + 8u < maxCtx) {
        int rem = req->maxTokens - res.numGenerated - 1;
        int ctxRem = (int)(maxCtx - 8u - curPos) - 1;
        if (ctxRem < rem) rem = ctxRem;
        if (rem < 0) rem = 0;

        uint32_t inBatch[MAX_B];
        int32_t parent[MAX_B];
        uint32_t depth[MAX_B];
        uint32_t ancMask[MAX_B];
        uint32_t B = 1u;
        int usedNg = 0, usedDraft = 0, usedHybrid = 0, isTree = 0, draftD = 0;
        int hybridHasBranch = 0;
        uint32_t hybridPldStart = 0xFFFFFFFFu;
        uint32_t hybridChainLen = 0u;
        double tStep0 = now_ms();
        inBatch[0] = curTok;
        parent[0] = -1;
        depth[0] = 0u;
        ancMask[0] = 1u;
        for (int i = 1; i < MAX_B; i++) {
            parent[i] = -1;
            depth[i] = 0;
            ancMask[i] = 1u;
            inBatch[i] = 0;
        }

        uint32_t wSlots[MAX_B];
        int wi = 0;
        for (int s = 0; s < RING_SLOTS && wi < MAX_B; s++) {
            if (s != activeSlot) wSlots[wi++] = (uint32_t)s;
        }
        uint32_t outT[MAX_B] = { 0 };
        uint32_t savedTarget = 0xFFFFFFFFu;
        int fusedRan = 0;
        const float *verifyLogits = NULL;
        int verifyLogitsValid = 0;
        const float *verifyHidden = NULL;
        int maxAllowedD = (MAX_B > 1) ? (MAX_B - 1) : 0;
        if (maxAllowedD > rem) maxAllowedD = rem;
        if (st->cfg.specAbort && !specAbort && res.verSteps >= 6) {
            int prop = res.ngProp + res.draftProp;
            int accTot = res.ngAcc + res.draftAcc;
            if (prop >= 12 && accTot * 2 < prop) specAbort = 1;
        }
        if (specAbort) maxAllowedD = 0;

        if (st->cfg.useNgram && st->cfg.mode != MODE_HYBRID &&
            (st->cfg.mode > 0 || !HAS_MTP) && maxAllowedD > 0) {
            int maxNg = st->cfg.pldMaxD;
            if (maxNg <= 0 || maxNg > maxAllowedD) maxNg = maxAllowedD;
            uint32_t ngDraft[MAX_B];
            int matchN = 0;
            int ngCnt = pld_lookup(&st->pldIdx, hist, hLen, ngDraft, maxNg, st->cfg.pldMinN,
                                   HAS_MTP ? 1 : 0, &matchN);
            if (ngCnt > 0) {
                usedNg = 1;
                res.ngProp += ngCnt;
                core_fill_linear_tree(inBatch, parent, depth, ancMask, ngDraft, (uint32_t)ngCnt,
                                      &B);
                savedTarget = (uint32_t)ngCnt;
            }
        }

#if HAS_MTP
        if (!usedNg && st->cfg.mode == MODE_HYBRID && st->ops->mtp_draft &&
            maxAllowedD > 0) {
            int dM = st->cfg.hybridMtpD > 0 ? st->cfg.hybridMtpD : 3;
            int dP = st->cfg.hybridPldD > 0 ? st->cfg.hybridPldD : 3;
            if (dM > maxAllowedD) dM = maxAllowedD;
            if (dP > maxAllowedD) dP = maxAllowedD;
            if (1 + dM + dP > MAX_B) dP = MAX_B - 1 - dM;
            if (dP < 0) dP = 0;
            if (1 + dM + dP > MAX_B) dM = MAX_B - 1 - dP;
            uint32_t pldDraft[MAX_B];
            int pldCnt = 0;
            int pldMatchN = 0;
            if (st->cfg.useNgram && dP > 0) {
                int maxNg = st->cfg.pldMaxD;
                if (maxNg <= 0 || maxNg > dP) maxNg = dP;
                pldCnt = pld_lookup(&st->pldIdx, hist, hLen, pldDraft, maxNg,
                                    st->cfg.pldMinN, 1, &pldMatchN);
                if (pldCnt < 0) pldCnt = 0;
            }
            if (st->cfg.hybridPldStrong > 0 && pldCnt > 0 &&
                pldMatchN >= st->cfg.hybridPldStrong) {
                dM = 0; /* strong PLD repetition: the MTP branch cannot add value */
            }
            uint32_t mtpDraft[MAX_B];
            int mtpCnt = 0;
            if (dM > 0) {
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = (uint32_t)dM;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP hybrid draft failed\n");
                    res.finishReason = "error";
                    break;
                }
                res.mtpMs += now_ms() - tm0;
                mtpCnt = (int)dres.count;
                if (mtpCnt > dM) mtpCnt = dM;
                if (mtpCnt < 0) mtpCnt = 0;
                for (int k = 0; k < mtpCnt; k++) mtpDraft[k] = dres.tokens[k];
            }
            if (pldCnt > 0 || mtpCnt > 0) {
                usedHybrid = 1;
                if (1 + mtpCnt + pldCnt > MAX_B) pldCnt = MAX_B - 1 - mtpCnt;
                B = core_fill_hybrid_tree(inBatch, parent, depth, ancMask, mtpDraft, mtpCnt,
                                          pldDraft, pldCnt, &hybridHasBranch, &hybridPldStart);
                hybridChainLen = B - 1u;
                savedTarget = hybridHasBranch ? 0u : hybridChainLen;
                res.ngProp += pldCnt;
                res.draftProp += mtpCnt;
                draftD = mtpCnt;
            }
        }
#endif

        if (!usedNg && !usedHybrid && st->cfg.mode == MODE_DRAFT && st->ops->draft_propose &&
            maxAllowedD > 0) {
            int d = (st->cfg.draftDepth > 0) ? st->cfg.draftDepth : 3;
            if (d > maxAllowedD) d = maxAllowedD;
            double tm0 = now_ms();
            uint32_t dToks[MAX_B];
            int got = st->ops->draft_propose(st, curTok, curPos, (uint32_t)d, dToks);
            res.mtpMs += (now_ms() - tm0);
            if (got > 0) {
                if (got > maxAllowedD) got = maxAllowedD;
                usedDraft = 1;
                draftD = got;
                core_fill_linear_tree(inBatch, parent, depth, ancMask, dToks, (uint32_t)got, &B);
                savedTarget = (uint32_t)got;
                res.draftProp += got;
            }
        }

#if HAS_MTP
        if (!usedNg && !usedDraft && !usedHybrid && st->cfg.mode > 0 &&
            st->cfg.mode != MODE_DRAFT && st->cfg.mode != MODE_HYBRID && maxAllowedD > 0) {
            int mode = st->cfg.mode;
            if (mode == 1 || mode == 2 || mode == 6) {
                int d = (mode == 1) ? 3 : ((mode == 2) ? 4 : autoMtpD);
                if (d > maxAllowedD) d = maxAllowedD;
                draftD = d;
                B = (uint32_t)(1 + d);
                savedTarget = (uint32_t)d;
                res.draftProp += d;
                TreeRequest tr;
                memset(&tr, 0, sizeof(tr));
                tr.source = TREE_SOURCE_MTP_LINEAR;
                tr.B = (uint32_t)d;
                tr.curTok = curTok;
                tr.curPos = curPos;
                tr.mtpDepth = (uint32_t)d;
                tr.activeSlot = activeSlot;
                tr.activeMSlot = activeMSlot;
                tr.workSlots = wSlots;
                tr.doLmHead = 1;
                tr.useExactLm = useExactLm;
                tr.mSaveTarget = savedTarget;
                tr.lastH = lastH64;
                TreeResult tout;
                memset(&tout, 0, sizeof(tout));
                double tm0 = now_ms();
                if (st->ops->forward_tree(st, &tr, &tout) != 0) {
                    fprintf(stderr, "ERROR: MTP fused verify failed\n");
                    res.finishReason = "error";
                    break;
                }
                res.verMs += now_ms() - tm0;
                res.verSteps++;
                fusedRan = 1;
                B = tout.B;
                for (uint32_t b = 0; b < B && b < MAX_B; b++) {
                    inBatch[b] = tout.inBatch[b];
                    parent[b] = tout.parent[b];
                    depth[b] = tout.depth[b];
                    ancMask[b] = tout.ancMask[b];
                    outT[b] = tout.outT[b];
                }
                verifyLogits = tout.logits;
                verifyLogitsValid = tout.logitsValid;
                verifyHidden = tout.hidden;
            } else if (mode == 3) {
                int probeD = (st->cfg.adaptMaxD < maxAllowedD) ? st->cfg.adaptMaxD : maxAllowedD;
                if (probeD > 3) probeD = 3;
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = (uint32_t)probeD;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP probe failed\n");
                    res.finishReason = "error";
                    break;
                }
                int d = core_adaptive_select_depth(dres.top2, probeD,
                                                   req->doSample ? req->temperature : 0.0f,
                                                   adaptRateEma, &savedTarget);
                if (d > maxAllowedD) d = maxAllowedD;
                draftD = d;
                core_fill_linear_tree(inBatch, parent, depth, ancMask, dres.tokens,
                                      (uint32_t)d, &B);
                res.draftProp += d;
                res.mtpMs += now_ms() - tm0;
            } else if (mode == 4 && maxAllowedD >= 5) {
                isTree = 1;
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = 5u;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft == NULL) {
                    fprintf(stderr, "ERROR: mode=tree6 requires mtp_draft\n");
                    res.finishReason = "error";
                    break;
                }
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP tree6 draft failed\n");
                    res.finishReason = "error";
                    break;
                }
                inBatch[1] = dres.tokens[0]; parent[1] = 0; depth[1] = 1; ancMask[1] = 0x03u;
                inBatch[2] = dres.tokens[2]; parent[2] = 1; depth[2] = 2; ancMask[2] = 0x07u;
                inBatch[3] = dres.tokens[4]; parent[3] = 2; depth[3] = 3; ancMask[3] = 0x0Fu;
                inBatch[4] = dres.tokens[1]; parent[4] = 0; depth[4] = 1; ancMask[4] = 0x11u;
                inBatch[5] = dres.tokens[3]; parent[5] = 4; depth[5] = 2; ancMask[5] = 0x31u;
                B = 6u;
                res.draftProp += 5;
                res.mtpMs += now_ms() - tm0;
            } else if (mode == 5 && maxAllowedD >= 7) {
                isTree = 1;
                MtpDraftRequest dr;
                memset(&dr, 0, sizeof(dr));
                dr.curTok = curTok;
                dr.curPos = curPos;
                dr.depth = 7u;
                dr.activeSlot = activeSlot;
                dr.activeMSlot = activeMSlot;
                dr.lastH = lastH64;
                MtpDraftResult dres;
                memset(&dres, 0, sizeof(dres));
                double tm0 = now_ms();
                if (st->ops->mtp_draft == NULL) {
                    fprintf(stderr, "ERROR: mode=tree8 requires mtp_draft\n");
                    res.finishReason = "error";
                    break;
                }
                if (st->ops->mtp_draft(st, &dr, &dres) != 0) {
                    fprintf(stderr, "ERROR: MTP tree8 draft failed\n");
                    res.finishReason = "error";
                    break;
                }
                inBatch[1] = dres.tokens[0]; parent[1] = 0; depth[1] = 1; ancMask[1] = 0x03u;
                inBatch[2] = dres.tokens[2]; parent[2] = 1; depth[2] = 2; ancMask[2] = 0x07u;
                inBatch[3] = dres.tokens[4]; parent[3] = 2; depth[3] = 3; ancMask[3] = 0x0Fu;
                inBatch[4] = dres.tokens[6]; parent[4] = 3; depth[4] = 4; ancMask[4] = 0x1Fu;
                inBatch[5] = dres.tokens[1]; parent[5] = 0; depth[5] = 1; ancMask[5] = 0x21u;
                inBatch[6] = dres.tokens[3]; parent[6] = 5; depth[6] = 2; ancMask[6] = 0x61u;
                inBatch[7] = dres.tokens[5]; parent[7] = 6; depth[7] = 3; ancMask[7] = 0xE1u;
                B = 8u;
                res.draftProp += 7;
                res.mtpMs += now_ms() - tm0;
            } else {
                int d = (maxAllowedD > 3) ? 3 : maxAllowedD;
                draftD = d;
                B = (uint32_t)(1 + d);
                savedTarget = (uint32_t)d;
                res.draftProp += d;
                TreeRequest tr;
                memset(&tr, 0, sizeof(tr));
                tr.source = TREE_SOURCE_MTP_LINEAR;
                tr.B = (uint32_t)d;
                tr.curTok = curTok;
                tr.curPos = curPos;
                tr.mtpDepth = (uint32_t)d;
                tr.activeSlot = activeSlot;
                tr.activeMSlot = activeMSlot;
                tr.workSlots = wSlots;
                tr.doLmHead = 1;
                tr.useExactLm = useExactLm;
                tr.mSaveTarget = savedTarget;
                tr.lastH = lastH64;
                TreeResult tout;
                memset(&tout, 0, sizeof(tout));
                double tm0 = now_ms();
                if (st->ops->forward_tree(st, &tr, &tout) != 0) {
                    fprintf(stderr, "ERROR: MTP verify failed\n");
                    res.finishReason = "error";
                    break;
                }
                res.verMs += now_ms() - tm0;
                res.verSteps++;
                fusedRan = 1;
                B = tout.B;
                for (uint32_t b = 0; b < B && b < MAX_B; b++) {
                    inBatch[b] = tout.inBatch[b];
                    parent[b] = tout.parent[b];
                    depth[b] = tout.depth[b];
                    ancMask[b] = tout.ancMask[b];
                    outT[b] = tout.outT[b];
                }
                verifyLogits = tout.logits;
                verifyLogitsValid = tout.logitsValid;
                verifyHidden = tout.hidden;
            }
        }
#endif

        if (usedHybrid && hybridHasBranch) isTree = 1;

        TreeResult vout;
        memset(&vout, 0, sizeof(vout));
        if (!fusedRan) {
            TreeRequest tr;
            memset(&tr, 0, sizeof(tr));
            tr.source = TREE_SOURCE_MANUAL;
            tr.inBatch = inBatch;
            tr.parent = parent;
            tr.depth = depth;
            tr.ancMask = ancMask;
            tr.B = B;
            tr.curTok = curTok;
            tr.curPos = curPos;
            tr.activeSlot = activeSlot;
            tr.activeMSlot = activeMSlot;
            tr.workSlots = wSlots;
            tr.doLmHead = 1;
            tr.useExactLm = useExactLm;
            tr.mSaveTarget = savedTarget;
            double tv0 = now_ms();
            if (st->ops->forward_tree(st, &tr, &vout) != 0) {
                fprintf(stderr, "ERROR: verify forward failed\n");
                res.finishReason = "error";
                break;
            }
            res.verMs += now_ms() - tv0;
            res.verSteps++;
            for (uint32_t b = 0; b < B && b < MAX_B; b++) outT[b] = vout.outT[b];
        } else {
            vout.logits = verifyLogits;
            vout.logitsValid = verifyLogitsValid;
            vout.hidden = verifyHidden;
        }

        uint32_t path[MAX_B];
        int pathLen = 1;
        path[0] = 0u;
        uint32_t curNode = 0u;
        uint32_t bonusTok = 0u;
        const float *exactLogits = vout.logitsValid ? vout.logits : NULL;
        for (;;) {
            uint32_t pred = (req->doSample && useExactLm && exactLogits)
                                ? sample_from_logits(exactLogits + (size_t)curNode * VOCAB, VOCAB,
                                                     req->temperature, req->topP, req->topK,
                                                     &rngState, st->sampleCandBuf)
                                : outT[curNode];
            int nextN = -1;
            for (uint32_t c = curNode + 1u; c < B; c++) {
                if (parent[c] == (int32_t)curNode && inBatch[c] == pred) {
                    nextN = (int)c;
                    break;
                }
            }
            if (nextN < 0) {
                bonusTok = pred;
                break;
            }
            path[pathLen++] = (uint32_t)nextN;
            curNode = (uint32_t)nextN;
        }

        int acc = pathLen - 1;
        int emitAcc = acc;
        for (int k = 1; k <= acc; k++) {
            if (res.numGenerated + (k - 1) >= req->maxTokens) {
                emitAcc = k - 1;
                break;
            }
            if (core_is_stop_token(inBatch[path[k]], req->stopTokens, req->numStopTokens)) {
                emitAcc = k;
                break;
            }
        }
        if (emitAcc < acc) {
            acc = emitAcc;
            pathLen = 1 + acc;
            curNode = path[acc];
        }

        float nodeH[HIDDEN];
        if (vout.hidden) {
            memcpy(nodeH, vout.hidden + (size_t)curNode * HIDDEN, HIDDEN * sizeof(float));
        } else {
            memcpy(nodeH, lastH64, HIDDEN * sizeof(float));
        }

        int tookAlt = 0;
        if (isTree && acc > 0) {
            for (int k = 1; k <= acc; k++) {
                if (path[k] != (uint32_t)k) {
                    tookAlt = 1;
                    break;
                }
            }
        }
        if (tookAlt) {
            res.altWins++;
            CommitRequest cr;
            memset(&cr, 0, sizeof(cr));
            cr.altWon = 1;
            cr.curPos = curPos;
            cr.pathLen = pathLen;
            for (int pi = 0; pi < pathLen; pi++) cr.path[pi] = path[pi];
            if (st->ops->commit_delta) st->ops->commit_delta(st, &cr);
        }
        if (usedHybrid) {
            uint32_t lastNode = (acc > 0) ? path[acc] : 0u;
            if (acc > 0 && lastNode >= hybridPldStart) {
                res.ngAcc += acc;
            } else {
                res.draftAcc += acc;
            }
        } else if (usedNg) {
            res.ngAcc += acc;
        } else {
            res.draftAcc += acc;
            if (st->cfg.mode == 6 && draftD > 0) {
                int maxAutoD = (MAX_B > 1) ? ((MAX_B - 1 < 5) ? (MAX_B - 1) : 5) : 0;
                if (acc == draftD && autoMtpD < maxAutoD) autoMtpD++;
                else if (acc <= 1 && autoMtpD > 2) autoMtpD--;
            }
        }

        activeSlot = (int)wSlots[curNode];
        int hasBr = 0;
        for (uint32_t bi = 1; bi < B; bi++) {
            if (parent[bi] != (int32_t)(bi - 1u)) hasBr = 1;
        }
        uint32_t effSavedTarget = (st->cfg.useDeltaWy && !hasBr && savedTarget < B)
                                      ? savedTarget
                                      : ((B == 1u || hasBr) ? 0u : (B - 1u));
        int skipCommit = (B == 1u) || (!hasBr && (uint32_t)acc == effSavedTarget) ||
                         (hasBr && pathLen == 1);
        if (skipCommit) {
            activeMSlot = 1 - activeMSlot;
        } else {
            if (st->ops->commit_delta) {
                CommitRequest cr;
                memset(&cr, 0, sizeof(cr));
                cr.record = 1;
                cr.mAct = activeMSlot;
                cr.mScr = 1 - activeMSlot;
                cr.pathLen = pathLen;
                for (int pi = 0; pi < pathLen; pi++) cr.path[pi] = path[pi];
                if (st->ops->commit_delta(st, &cr) != 0) {
                    fprintf(stderr, "ERROR: DeltaNet commit failed\n");
                    res.finishReason = "error";
                    break;
                }
            }
            activeMSlot = 1 - activeMSlot;
            res.commitSteps++;
        }
        res.bHist[(B <= MAX_B) ? (B - 1u) : (MAX_B - 1u)]++;

        int prevHLen = hLen;
        for (int k = 1; k <= acc && res.numGenerated < req->maxTokens && !stopped; k++) {
            uint32_t t = inBatch[path[k]];
            if (core_is_stop_token(t, req->stopTokens, req->numStopTokens)) {
                stopped = 1;
                res.finishReason = "stop";
                break;
            }
            if (req->outTokens) req->outTokens[res.numGenerated] = t;
            if (req->onToken) req->onToken(t, req->onTokenUser);
            res.numGenerated++;
            if ((uint32_t)hLen < maxCtx) hist[hLen++] = t;
        }
        if (!stopped && res.numGenerated < req->maxTokens) {
            if (core_is_stop_token(bonusTok, req->stopTokens, req->numStopTokens)) {
                stopped = 1;
                res.finishReason = "stop";
            } else {
                if (req->outTokens) req->outTokens[res.numGenerated] = bonusTok;
                if (req->onToken) req->onToken(bonusTok, req->onTokenUser);
                res.numGenerated++;
                if ((uint32_t)hLen < maxCtx) hist[hLen++] = bonusTok;
            }
        }
        if (hLen > prevHLen) {
            pld_push_range(&st->pldIdx, hist, prevHLen, hLen);
        }
        if (st->cfg.mode == MODE_DRAFT && st->ops->draft_commit) {
            if (usedDraft) {
                st->ops->draft_commit(st, acc, curPos + (uint32_t)(1 + acc));
            } else if (!stopped && res.numGenerated < req->maxTokens && st->ops->draft_feed) {
                uint32_t feedToks[MAX_B];
                int nFeed = 0;
                for (int k = 0; k <= acc && k < MAX_B; k++) feedToks[nFeed++] = inBatch[path[k]];
                double tm0 = now_ms();
                st->ops->draft_feed(st, feedToks, (uint32_t)nFeed, curPos);
                res.mtpMs += now_ms() - tm0;
            }
        }
#if HAS_MTP
        if ((usedNg || usedHybrid) && st->cfg.mode > 0 && st->cfg.mode != MODE_DRAFT &&
            curPos >= 1u && st->ops->mtp_catchup) {
            MtpCatchupRequest mc;
            memset(&mc, 0, sizeof(mc));
            mc.startPos = curPos - 1u;
            mc.curPos = curPos;
            mc.acc = acc;
            mc.pathLen = pathLen;
            for (uint32_t b = 0; b < B && b < MAX_B; b++) mc.inBatch[b] = inBatch[b];
            for (int pi = 0; pi < pathLen; pi++) mc.path[pi] = path[pi];
            memcpy(mc.lastH, lastH64, HIDDEN * sizeof(float));
            if (st->ops->mtp_catchup(st, &mc) != 0) {
                fprintf(stderr, "WARN: MTP KV catchup failed\n");
            }
        }
#endif
        double stepMs = now_ms() - tStep0;
        if (stepMs > 1.0) {
            adaptRateEma = 0.90 * adaptRateEma + 0.10 * ((double)(1 + acc) / stepMs);
        }
        memcpy(lastH64, nodeH, HIDDEN * sizeof(float));

        if (curPos + (uint32_t)(1 + acc) <= maxCtx) {
            for (int k = 0; k <= acc; k++) {
                st->liveTokens[curPos + (uint32_t)k] = inBatch[path[k]];
            }
            st->liveLen = curPos + (uint32_t)(1 + acc);
            st->liveSlot = activeSlot;
            st->liveMSlot = activeMSlot;
            memcpy(st->liveLastH, lastH64, HIDDEN * sizeof(float));
        } else {
            st->liveLen = 0u;
        }
        curTok = bonusTok;
        curPos += (uint32_t)(1 + acc);
    }

    if (st->ops->commit_delta) {
        CommitRequest cr;
        memset(&cr, 0, sizeof(cr));
        cr.flush = 1;
        st->ops->commit_delta(st, &cr);
    }
    res.decodeMs = now_ms() - tDec0;
    if (traceEnabled) {
        res.traceDecode = st->trace;
        res.traceDecode.hostMs = res.decodeMs - res.traceDecode.cbWallMs;
        res.hasTrace = 1;
    }
    res.rngState = rngState;
    return res;
}
#ifdef LLM_INNER_POSIX_FEATURE
#undef _POSIX_C_SOURCE
#undef LLM_INNER_POSIX_FEATURE
#endif
