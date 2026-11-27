#ifndef LLM_INNER_ENGINE_UTILS_H
#define LLM_INNER_ENGINE_UTILS_H

#include "engine.h"
#include <stdio.h>

double now_ms(void);
double get_rss_gb(void);
int parse_sb(const uint8_t *base, size_t len, size_t *off, uint32_t rows, uint32_t cols,
             const char *file, const char *what, QMatSB *out);
int parse_sb_at(const uint8_t *base, size_t len, size_t off, uint32_t rows, uint32_t cols,
                const char *file, const char *what, QMatSB *out);
uint8_t *read_file_all(const char *path, size_t *outLen);
int load_vocab(const char *path, VocabDec *out);
int load_vocab_mem(const uint8_t *data, size_t len, VocabDec *out);
Prompt *load_prompts(const char *path, uint32_t *outN);
Prompt *load_prompts_mem(const uint8_t *data, size_t len, uint32_t *outN);
void free_prompts(Prompt *ps, uint32_t n);
void json_escape_print(FILE *f, const char *s, size_t n);
int ngram_lookup(const uint32_t *hist, int hLen, uint32_t *draftOut, int maxD);
void pld_reset(PldIndex *idx);
void pld_push_range(PldIndex *idx, const uint32_t *hist, int oldLen, int newLen);
int pld_lookup(const PldIndex *idx, const uint32_t *hist, int hLen, uint32_t *draftOut,
               int maxD, int minN, int requireUniqueOnMinN, int *outMatchLen);
uint32_t xt_stride_for_B(uint32_t B);
uint32_t fnv1a_tokens(const uint32_t *toks, int n);

#endif /* LLM_INNER_ENGINE_UTILS_H */
