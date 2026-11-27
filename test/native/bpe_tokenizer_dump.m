/*
 * Tokenizer parity harness (F7-T02).
 *
 * Usage: bpe_tokenizer_dump <bpe_encoder.bin> <text>...
 * Prints one comma-separated token id line per text argument.
 */
#include "bpe_tokenizer.h"
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <bpe_encoder.bin> <text>...\n", argv[0]);
        return 2;
    }
    BpeEncoder enc;
    if (bpe_load_file(&enc, argv[1]) != 0) {
        fprintf(stderr, "ERROR: failed to load %s\n", argv[1]);
        return 1;
    }
    uint32_t cap = (uint32_t)strlen(argv[2]) * 4u + 64u;
    uint32_t *ids = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    if (!ids) return 1;
    for (int i = 2; i < argc; i++) {
        uint32_t n = bpe_encode(&enc, argv[i], ids, cap);
        for (uint32_t k = 0; k < n; k++) printf("%s%u", k ? "," : "", ids[k]);
        printf("\n");
    }
    free(ids);
    bpe_free(&enc);
    return 0;
}
