/* Exact, capped byte-level BPE for the pinned packed-text lexer. */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EXPORT __attribute__((visibility("default")))
enum { UPPER = 1, LOWER = 2, LETTER = 4, NUMBER = 8, SPACE = 16 };
enum { MAX_PIECE = 32, NATIVE = 0, LITERAL = 1, LONG = 2, INVALID = 3 };

typedef struct { uint64_t hash; uint32_t offset, size, id_plus_one; } Exact;
typedef struct { uint64_t pair; uint32_t id, rank_plus_one; } Merge;
typedef struct { uint32_t next[256]; bool end; } Trie;

typedef struct {
    const uint8_t *classes;
    uint8_t *words;
    Exact *exact;
    Merge *merges;
    Trie *literals;
    size_t exact_mask, merge_mask;
    uint32_t bytes[256];
} Encoder;

typedef struct { const uint8_t *end; size_t fuel; } Scan;
typedef struct { const uint8_t *next; uint8_t flags; } Glyph;

static inline bool newline(uint8_t byte) { return byte == '\r' || byte == '\n'; }

/* A zero width denotes invalid UTF-8, including non-scalar code points. */
static inline unsigned scalar(const uint8_t *p, const uint8_t *end, uint32_t *value) {
    uint8_t first = p[0];
    if (first < 0x80) {
        *value = first;
        return 1;
    }
    if (first < 0xc2 || first > 0xf4) return 0;
    unsigned size = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    if ((size_t)(end - p) < size) return 0;
    uint32_t code = first & (0x7f >> size);
    for (unsigned i = 1; i < size; ++i) {
        if ((p[i] & 0xc0) != 0x80) return 0;
        code = (code << 6) | (p[i] & 0x3f);
    }
    if ((size == 3 && code < 0x800) || (size == 4 && code < 0x10000) ||
        (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff) return 0;
    *value = code;
    return size;
}

static inline Glyph glyph(const Encoder *encoder, Scan *scan, const uint8_t *p) {
    if (p == scan->end || !scan->fuel) return (Glyph){p, 0};
    --scan->fuel;
    if (*p < 0x80) return (Glyph){p + 1, encoder->classes[*p]};
    uint32_t code = 0;
    unsigned width = scalar(p, scan->end, &code);
    return (Glyph){p + width, encoder->classes[code]};
}

static int validate(const Encoder *encoder, const uint8_t *p, const uint8_t *end) {
    int status = NATIVE;
    for (; p < end; ) {
        if (status == NATIVE) {
            uint32_t node = encoder->literals[0].next[*p];
            for (const uint8_t *q = p + 1; node; ++q) {
                if (encoder->literals[node].end) {
                    status = LITERAL;
                    break;
                }
                if (q == end) break;
                node = encoder->literals[node].next[*q];
            }
        }
        if (*p < 0x80) {
            ++p;
        } else {
            uint32_t code;
            unsigned width = scalar(p, end, &code);
            if (!width) return INVALID;
            p += width;
        }
    }
    return status;
}

static const uint8_t *word(const Encoder *encoder, Scan *scan, const uint8_t *start, bool lower_arm) {
    const uint8_t *p = start, *shared = NULL;
    Glyph g = glyph(encoder, scan, p);
    while (g.flags & UPPER) {
        if (g.flags & LOWER) shared = p;
        p = g.next;
        g = glyph(encoder, scan, p);
    }
    if (lower_arm && !(g.flags & LOWER)) {
        if (!shared) return NULL;
        p = shared;
        g = glyph(encoder, scan, p);
    } else if (!lower_arm && p == start) {
        return NULL;
    }
    while (g.flags & LOWER) {
        p = g.next;
        g = glyph(encoder, scan, p);
    }
    return p;
}

static const uint8_t *piece(const Encoder *encoder, Scan *scan, const uint8_t *begin) {
    Glyph first = glyph(encoder, scan, begin);
    bool prefix = !newline(*begin) && !(first.flags & (LETTER | NUMBER));
    for (int lower_arm = 1; lower_arm >= 0; --lower_arm) {
        const uint8_t *end = prefix ? word(encoder, scan, first.next, lower_arm) : NULL;
        if (!end) end = word(encoder, scan, begin, lower_arm);
        if (end) return end;
    }
    if (first.flags & NUMBER) return first.next;
    const uint8_t *start = begin + (*begin == ' '), *p = start;
    for (Glyph g = glyph(encoder, scan, p); g.next > p && !(g.flags & (LETTER | NUMBER | SPACE)); ) {
        p = g.next;
        g = glyph(encoder, scan, p);
    }
    if (p != start) {
        while (p < scan->end && (newline(*p) || *p == '/')) ++p;
        return p;
    }
    p = begin;
    const uint8_t *last = begin, *last_newline = NULL;
    for (Glyph g = first; g.flags & SPACE; ) {
        last = p;
        if (newline(*p)) last_newline = g.next;
        p = g.next;
        g = glyph(encoder, scan, p);
    }
    if (last_newline) return last_newline;
    return p == scan->end || last == begin ? p : last;
}

static inline uint64_t hash_word(const uint8_t *p, size_t size) {
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < size; ++i) hash = (hash ^ p[i]) * UINT64_C(0x100000001b3);
    return hash;
}

static size_t exact_slot(const Encoder *encoder, const uint8_t *p, uint32_t size, uint64_t hash) {
    size_t slot = (hash ^ (hash >> 32)) & encoder->exact_mask;
    while (encoder->exact[slot].id_plus_one) {
        const Exact *entry = encoder->exact + slot;
        if (entry->hash == hash && entry->size == size && !memcmp(encoder->words + entry->offset, p, size)) break;
        slot = (slot + 1) & encoder->exact_mask;
    }
    return slot;
}

static size_t merge_slot(const Encoder *encoder, uint64_t pair) {
    uint64_t hash = (pair ^ (pair >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    hash = (hash ^ (hash >> 27)) * UINT64_C(0x94d049bb133111eb);
    size_t slot = (hash ^ (hash >> 31)) & encoder->merge_mask;
    while (encoder->merges[slot].rank_plus_one && encoder->merges[slot].pair != pair) {
        slot = (slot + 1) & encoder->merge_mask;
    }
    return slot;
}

static uint64_t pair_key(uint32_t left, uint32_t right) { return ((uint64_t)left << 32) | right; }

static unsigned merge(const Encoder *encoder, const uint8_t *p, unsigned size, uint32_t *tokens) {
    for (unsigned i = 0; i < size; ++i) tokens[i] = encoder->bytes[p[i]];
    while (size > 1) {
        const Merge *best = NULL;
        unsigned position = 0;
        for (unsigned i = 0; i + 1 < size; ++i) {
            const Merge *candidate = encoder->merges + merge_slot(encoder, pair_key(tokens[i], tokens[i + 1]));
            if (candidate->rank_plus_one && (!best || candidate->rank_plus_one < best->rank_plus_one)) {
                best = candidate;
                position = i;
            }
        }
        if (!best) break;
        tokens[position] = best->id;
        memmove(tokens + position + 1, tokens + position + 2, (size - position - 2) * sizeof(*tokens));
        --size;
    }
    return size;
}

EXPORT void release_encoder(Encoder *encoder) {
    if (encoder) {
        free(encoder->words);
        free(encoder->exact);
        free(encoder->merges);
        free(encoder->literals);
        free(encoder);
    }
}

static size_t capacity(size_t count) {
    size_t size = 1;
    while (size < 2 * count) size *= 2;
    return size;
}

/* Only the two fingerprinted serializations reach this reader. The ByteLevel alphabet
   has no controls, and the snapshots escape only quotes and backslashes. */
typedef struct { const uint8_t *p, *end; const int16_t *alphabet; } Table;

static bool consume(Table *table, uint8_t expected) {
    while (table->p < table->end && (*table->p == ' ' || *table->p == '\n' ||
                                     *table->p == '\r' || *table->p == '\t')) ++table->p;
    if (table->p == table->end || *table->p != expected) return false;
    ++table->p;
    return true;
}

static bool read_bytes(Table *table, uint8_t *out, size_t limit, uint32_t *size) {
    if (!consume(table, '"')) return false;
    uint32_t n = 0;
    while (table->p < table->end && *table->p != '"') {
        if (*table->p == '\\') {
            ++table->p;
            if (table->p == table->end || (*table->p != '"' && *table->p != '\\')) return false;
        }
        uint32_t code;
        unsigned width = scalar(table->p, table->end, &code);
        if (!width || code >= 512 || table->alphabet[code] < 0 || n >= limit) return false;
        out[n++] = (uint8_t)table->alphabet[code];
        table->p += width;
    }
    *size = n;
    return n && consume(table, '"');
}

static uint32_t lookup(const Encoder *encoder, const uint8_t *p, uint32_t size) {
    return encoder->exact[exact_slot(encoder, p, size, hash_word(p, size))].id_plus_one;
}

static bool read_words(Encoder *encoder, Table table, uint32_t count) {
    size_t limit = table.end - table.p;
    uint32_t offset = 0;
    for (uint32_t id = 0; id < count; ++id) {
        uint32_t size;
        uint8_t *word = encoder->words + offset;
        if (!read_bytes(&table, word, limit - offset, &size) || !consume(&table, ':')) return false;
        while (table.p < table.end && *table.p == ' ') ++table.p;
        const uint8_t *start = table.p;
        uint32_t value = 0;
        while (table.p < table.end && *table.p >= '0' && *table.p <= '9') {
            value = value * 10 + (*table.p++ - '0');
            if (value >= count) return false;
        }
        if (table.p == start || value != id || !consume(&table, id + 1 == count ? '}' : ',')) return false;
        uint64_t hash = hash_word(word, size);
        Exact *entry = encoder->exact + exact_slot(encoder, word, size, hash);
        if (entry->id_plus_one) return false;
        *entry = (Exact){hash, offset, size, id + 1};
        offset += size;
    }
    for (unsigned i = 0; i < 256; ++i) {
        uint8_t byte = (uint8_t)i;
        uint32_t id = lookup(encoder, &byte, 1);
        if (!id) return false;
        encoder->bytes[i] = id - 1;
    }
    return true;
}

static bool read_merges(Encoder *encoder, Table table, uint32_t limit) {
    uint8_t word[256];
    for (uint32_t rank = 0; rank < limit; ++rank) {
        uint32_t a, b;
        if (!consume(&table, '[') || !read_bytes(&table, word, sizeof(word), &a) || !consume(&table, ',') ||
            !read_bytes(&table, word + a, sizeof(word) - a, &b) || !consume(&table, ']')) return false;
        uint32_t left = lookup(encoder, word, a), right = lookup(encoder, word + a, b);
        uint32_t joined = lookup(encoder, word, a + b);
        if (!left || !right || !joined) return false;
        uint64_t key = pair_key(left - 1, right - 1);
        Merge *entry = encoder->merges + merge_slot(encoder, key);
        if (entry->rank_plus_one) return false;
        *entry = (Merge){key, joined - 1, rank + 1};
        if (!consume(&table, ',')) return consume(&table, ']');
    }
    return false;
}

EXPORT Encoder *create_encoder(const uint8_t *classes, const int16_t *alphabet, const uint8_t *snapshot,
                               size_t size, size_t vocab, size_t merges, uint32_t word_count, uint32_t rank_limit,
                               const uint8_t *literals, uint32_t literal_bytes) {
    if (vocab >= merges || merges >= size || size > UINT32_MAX ||
        !word_count || word_count > (1 << 20) || !rank_limit || rank_limit > (1 << 20) ||
        !literal_bytes || literal_bytes > (1 << 16)) return NULL;
    Encoder *encoder = calloc(1, sizeof(*encoder));
    if (!encoder) return NULL;
    encoder->classes = classes;
    encoder->words = malloc(merges - vocab);
    encoder->exact_mask = capacity(word_count) - 1;
    encoder->merge_mask = capacity(rank_limit) - 1;
    encoder->exact = calloc(encoder->exact_mask + 1, sizeof(*encoder->exact));
    encoder->merges = calloc(encoder->merge_mask + 1, sizeof(*encoder->merges));
    encoder->literals = calloc(literal_bytes + 1, sizeof(*encoder->literals));
    if (!encoder->words || !encoder->exact || !encoder->merges || !encoder->literals) goto fail;
    Table words = {snapshot + vocab, snapshot + merges, alphabet};
    Table ranks = {snapshot + merges, snapshot + size, alphabet};
    if (!read_words(encoder, words, word_count) || !read_merges(encoder, ranks, rank_limit)) goto fail;
    uint32_t used = 0, node = 0;
    for (uint32_t i = 0; i < literal_bytes; ++i) {
        if (!literals[i]) {
            if (!node) goto fail;
            encoder->literals[node].end = true;
            node = 0;
        } else {
            uint32_t *edge = &encoder->literals[node].next[literals[i]];
            if (!*edge) *edge = ++used;
            node = *edge;
        }
    }
    if (node) goto fail;
    return encoder;

fail:
    release_encoder(encoder);
    return NULL;
}

static int encode_row(const Encoder *encoder, const uint8_t *p, size_t size, uint32_t width, int32_t eos,
                      uint32_t *tokens, uint32_t *count) {
    /* The queue already charges the complete input. Only the piece buffer needs a fixed bound. */
    if (size > INT32_MAX) return LONG;
    Scan scan = {p + size, 24 * size + 64};
    int status = validate(encoder, p, scan.end);
    if (status) return status;
    uint32_t length = 0;
    while (p < scan.end && length < width) {
        const uint8_t *end = piece(encoder, &scan, p);
        if (end <= p || !scan.fuel) return LONG;
        uint32_t size = (uint32_t)(end - p), completed[MAX_PIECE];
        uint32_t hit = lookup(encoder, p, size);
        if (hit) {
            tokens[length++] = hit - 1;
        } else {
            if (size > MAX_PIECE) return LONG;
            unsigned take = merge(encoder, p, size, completed);
            if (take > width - length) take = width - length;
            memcpy(tokens + length, completed, take * sizeof(*tokens));
            length += take;
        }
        p = end;
    }
    if (eos >= 0 && length < width) tokens[length++] = (uint32_t)eos;
    *count = length;
    return NATIVE;
}

static inline int64_t value_offset(const void *offsets, size_t i, bool large) {
    return large ? ((const int64_t *)offsets)[i] : ((const int32_t *)offsets)[i];
}

EXPORT int encode_batch(const Encoder *encoder, const uint8_t *data, size_t size, const void *offsets,
                        size_t first, const uint8_t *valid, uint32_t rows, bool large, uint32_t width, int32_t eos,
                        uint32_t *values, uint32_t capacity, int32_t *out, uint8_t *status) {
    uint32_t used = 0;
    out[0] = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        size_t index = first + i;
        int64_t begin = value_offset(offsets, index, large), end = value_offset(offsets, index + 1, large);
        if (begin < 0 || end < begin || (uint64_t)end > size) return -1;
        uint32_t count = 0;
        status[i] = NATIVE;
        if ((!valid || (valid[index / 8] & (1u << (index % 8)))) && end > begin) {
            uint64_t needed = (uint64_t)(end - begin) + (eos >= 0);
            if (needed > width) needed = width;
            if (needed > capacity - used) return -1;
            status[i] = (uint8_t)encode_row(encoder, data + begin, end - begin, width, eos, values + used, &count);
            if (status[i] == NATIVE) used += count;
        }
        out[i + 1] = (int32_t)used;
    }
    return (int)used;
}
