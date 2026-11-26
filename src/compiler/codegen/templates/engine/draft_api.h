#ifndef LLM_INNER_DRAFT_API_H
#define LLM_INNER_DRAFT_API_H

#include <stdint.h>

typedef void *(*LlmDraftCreateFn)(
    const char *weightsPath,
    uint32_t maxCtx,
    uint32_t prefillB,
    int useExactLm,
    int mipsK
);
typedef uint32_t (*LlmDraftVocabFn)(void *handle);
typedef int (*LlmDraftPrefillFn)(void *handle, const uint32_t *toks, uint32_t len);
typedef int (*LlmDraftFeedFn)(void *handle, const uint32_t *toks, uint32_t count, uint32_t startPos);
typedef int (*LlmDraftProposeFn)(
    void *handle,
    uint32_t startTok,
    uint32_t startPos,
    uint32_t maxD,
    uint32_t *outToks
);
typedef int (*LlmDraftCommitFn)(void *handle, int acc, uint32_t newPos);
typedef void (*LlmDraftDestroyFn)(void *handle);

typedef struct {
    void *dlHandle;
    void *draftHandle;
    uint32_t vocabSize;
    LlmDraftCreateFn createFn;
    LlmDraftVocabFn vocabFn;
    LlmDraftPrefillFn prefillFn;
    LlmDraftFeedFn feedFn;
    LlmDraftProposeFn proposeFn;
    LlmDraftCommitFn commitFn;
    LlmDraftDestroyFn destroyFn;
} LlmDraftClient;

int llm_draft_client_open(
    LlmDraftClient *client,
    const char *artifactDir,
    uint32_t expectedVocab,
    uint32_t maxCtx
);
void llm_draft_client_close(LlmDraftClient *client);

#endif /* LLM_INNER_DRAFT_API_H */
