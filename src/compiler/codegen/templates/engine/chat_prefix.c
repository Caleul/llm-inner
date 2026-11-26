#include "chat_prefix.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t chat_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static size_t chat_align4(size_t value) {
    return (value + 3u) & ~(size_t)3u;
}

int chat_prefix_load_mem(ChatPrefixTable *table, const uint8_t *data, size_t size) {
    if (!table || !data || size < 12u) return -1;
    memset(table, 0, sizeof(*table));
    if (chat_rd_u32(data) != CHAT_PREFIX_MAGIC ||
        chat_rd_u32(data + 4u) != CHAT_PREFIX_VERSION) {
        return -1;
    }
    uint32_t count = chat_rd_u32(data + 8u);
    if (count == 0u || count > 4096u) return -1;
    ChatPrefixEntry *entries = (ChatPrefixEntry *)calloc(count, sizeof(ChatPrefixEntry));
    if (!entries) return -1;
    size_t pos = 12u;
    for (uint32_t i = 0; i < count; i++) {
        if (pos + 12u > size) goto fail;
        uint32_t nameLen = chat_rd_u32(data + pos);
        uint32_t tokenLen = chat_rd_u32(data + pos + 4u);
        uint32_t flags = chat_rd_u32(data + pos + 8u);
        pos += 12u;
        if (nameLen < 2u || tokenLen == 0u || tokenLen > (1u << 20u) ||
            pos + nameLen > size) {
            goto fail;
        }
        const char *name = (const char *)(data + pos);
        if (name[nameLen - 1u] != '\0') goto fail;
        pos = chat_align4(pos + nameLen);
        if (pos + (size_t)tokenLen * 4u > size) goto fail;
        uint32_t *ids = (uint32_t *)malloc((size_t)tokenLen * sizeof(uint32_t));
        if (!ids) goto fail;
        for (uint32_t j = 0; j < tokenLen; j++) {
            ids[j] = chat_rd_u32(data + pos + (size_t)j * 4u);
        }
        pos += (size_t)tokenLen * 4u;
        entries[i].name = name;
        entries[i].ids = ids;
        entries[i].len = tokenLen;
        entries[i].flags = flags;
    }
    table->loaded = 1;
    table->count = count;
    table->entries = entries;
    return 0;
fail:
    for (uint32_t i = 0; i < count; i++) free(entries[i].ids);
    free(entries);
    return -1;
}

int chat_prefix_load_file(ChatPrefixTable *table, const char *path) {
    if (!table || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -1;
    }
    long end = ftell(f);
    if (end <= 0) {
        fclose(f);
        return -1;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)end);
    if (!buf) {
        fclose(f);
        return -1;
    }
    size_t got = fread(buf, 1u, (size_t)end, f);
    fclose(f);
    if (got != (size_t)end) {
        free(buf);
        return -1;
    }
    if (chat_prefix_load_mem(table, buf, got) != 0) {
        free(buf);
        return -1;
    }
    table->ownedBuf = buf;
    return 0;
}

void chat_prefix_free(ChatPrefixTable *table) {
    if (!table) return;
    for (uint32_t i = 0; i < table->count; i++) free(table->entries[i].ids);
    free(table->entries);
    free(table->ownedBuf);
    memset(table, 0, sizeof(*table));
}

const ChatPrefixEntry *chat_prefix_find(const ChatPrefixTable *table, const char *name) {
    if (!table || !table->loaded || !name) return NULL;
    for (uint32_t i = 0; i < table->count; i++) {
        if (strcmp(table->entries[i].name, name) == 0) return &table->entries[i];
    }
    return NULL;
}

uint32_t chat_prefix_longest_match(
    const ChatPrefixTable *table,
    const uint32_t *ids,
    uint32_t len,
    const ChatPrefixEntry **outEntry
) {
    const ChatPrefixEntry *best = NULL;
    uint32_t bestLen = 0u;
    if (outEntry) *outEntry = NULL;
    if (!table || !table->loaded || !ids) return 0u;
    for (uint32_t i = 0; i < table->count; i++) {
        const ChatPrefixEntry *entry = &table->entries[i];
        if (entry->len <= bestLen || entry->len > len) continue;
        if (memcmp(ids, entry->ids, (size_t)entry->len * sizeof(uint32_t)) == 0) {
            best = entry;
            bestLen = entry->len;
        }
    }
    if (outEntry) *outEntry = best;
    return bestLen;
}
