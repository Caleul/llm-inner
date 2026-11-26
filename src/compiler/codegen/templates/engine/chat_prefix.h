#ifndef LLM_INNER_CHAT_PREFIX_H
#define LLM_INNER_CHAT_PREFIX_H

#include <stddef.h>
#include <stdint.h>

#define CHAT_PREFIX_MAGIC 0x31504843u /* "CHP1" */
#define CHAT_PREFIX_VERSION 1u
#define CHAT_PREFIX_FLAG_PREWARM 1u

typedef struct {
    const char *name;
    uint32_t *ids;
    uint32_t len;
    uint32_t flags;
} ChatPrefixEntry;

typedef struct {
    int loaded;
    uint32_t count;
    ChatPrefixEntry *entries;
    uint8_t *ownedBuf;
} ChatPrefixTable;

int chat_prefix_load_mem(ChatPrefixTable *table, const uint8_t *data, size_t size);
int chat_prefix_load_file(ChatPrefixTable *table, const char *path);
void chat_prefix_free(ChatPrefixTable *table);
const ChatPrefixEntry *chat_prefix_find(const ChatPrefixTable *table, const char *name);
uint32_t chat_prefix_longest_match(
    const ChatPrefixTable *table,
    const uint32_t *ids,
    uint32_t len,
    const ChatPrefixEntry **outEntry
);

#endif /* LLM_INNER_CHAT_PREFIX_H */
