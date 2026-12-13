#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

enum {
    LETTER = 1, NUMBER = 2, SPACE = 4, BYTE_ALPHABET_END = 0x144, SHORT_PIECE = 32, UNICODE_COUNT = 0x110000,
    WORD_MEMO_SIZE = 2048
};

#define WORD_MULTIPLIER UINT64_C(0x9E3779B185EBCA87)
#define BYTE_HIGH_BITS UINT64_C(0x8080808080808080)

typedef struct {
    uint64_t hash;
    uint32_t offset, length, id_plus_one;
} Word;

typedef struct {
    uint64_t bytes;
    uint32_t length, id_plus_one;
} WordMemo;

typedef struct {
    uint64_t *keys;
    uint32_t *ids;
    size_t mask;
    uint32_t pairs[1 << 16];
} ShortWords;

typedef struct {
    uint64_t key;
    uint32_t token, rank_plus_one;
} Merge;

typedef struct {
    char *pieces;
    Word *words;
    Merge *merges;
    ShortWords short_words;
    size_t word_mask, merge_mask;
    uint32_t bytes[256];
    uint8_t classes[UNICODE_COUNT];
} Encoder;

typedef struct {
    uint32_t code, flags;
    uint8_t width;
} Character;

typedef struct {
    uint32_t token, previous, next;
} Symbol;

typedef struct {
    uint32_t rank, token, left, right, left_token, right_token;
} Candidate;

typedef struct {
    Symbol *symbols;
    Candidate *queue;
    size_t symbol_capacity, queue_capacity, size;
} Workspace;

static size_t table_capacity(size_t count, size_t entry_size) {
    if (count > SIZE_MAX / 2) {
        return 0;
    }
    size_t capacity = 1;
    while (capacity < count * 2) {
        if (capacity > SIZE_MAX / 2) {
            return 0;
        }
        capacity *= 2;
    }
    return capacity <= SIZE_MAX / entry_size ? capacity : 0;
}

static inline uint64_t load_word_tail(const char *text, uint32_t length) {
    // Load the two ends with fixed-width copies, overlapping for lengths between powers of two.
    // The encoder is enabled on little-endian hosts only.
    if (length >= 4) {
        uint32_t first, last;
        memcpy(&first, text, sizeof(first));
        memcpy(&last, text + length - sizeof(last), sizeof(last));
        return first | ((uint64_t)last << (8 * (length - sizeof(last))));
    }
    if (length >= 2) {
        uint16_t first, last;
        memcpy(&first, text, sizeof(first));
        memcpy(&last, text + length - sizeof(last), sizeof(last));
        return first | ((uint64_t)last << (8 * (length - sizeof(last))));
    }
    return length ? (uint8_t)*text : 0;
}

static inline uint64_t short_key(uint64_t bytes, uint32_t length) {
    // Lengths below eight have a spare byte. Eight-byte keys use the high bit when it was clear.
    if (length < sizeof(bytes)) {
        return bytes | ((uint64_t)length << 56);
    }
    return bytes < (UINT64_C(1) << 63) ? bytes | (UINT64_C(1) << 63) : 0;
}

static inline size_t short_slot(const ShortWords *words, uint64_t key) {
    const uint64_t hash = (key ^ (key >> 32)) * WORD_MULTIPLIER;
    size_t slot = (hash ^ (hash >> 32)) & words->mask;
    while (words->keys[slot] && words->keys[slot] != key) {
        slot = (slot + 1) & words->mask;
    }
    return slot;
}

static inline uint64_t word_hash(const char *text, uint32_t length) {
    // Mix a word at a time, then mix both ends of the hash before masking it for the lookup table.
    uint64_t hash = length;
    while (length >= sizeof(uint64_t)) {
        uint64_t word;
        memcpy(&word, text, sizeof(word));
        hash = (hash ^ word) * WORD_MULTIPLIER;
        text += sizeof(word);
        length -= sizeof(word);
    }
    hash = (hash ^ load_word_tail(text, length)) * WORD_MULTIPLIER;
    return hash ^ (hash >> 32);
}

static inline size_t word_slot(const Encoder *encoder, const char *text, uint32_t length, uint64_t hash) {
    size_t slot = hash & encoder->word_mask;
    while (encoder->words[slot].id_plus_one) {
        const Word *entry = &encoder->words[slot];
        if (entry->hash == hash && entry->length == length && !memcmp(encoder->pieces + entry->offset, text, length)) {
            break;
        }
        slot = (slot + 1) & encoder->word_mask;
    }
    return slot;
}

static inline uint32_t exact_word(const Encoder *encoder, const char *text, uint32_t length, uint64_t scanned_bytes,
                                  WordMemo *memo) {
    if (length == 2) {
        return encoder->short_words.pairs[scanned_bytes ? scanned_bytes : load_word_tail(text, length)];
    }
    if (length > sizeof(uint64_t)) {
        return encoder->words[word_slot(encoder, text, length, word_hash(text, length))].id_plus_one;
    }
    const uint64_t bytes = scanned_bytes ? scanned_bytes : load_word_tail(text, length);
    const uint64_t key = short_key(bytes, length);
    if (key) {
        return encoder->short_words.ids[short_slot(&encoder->short_words, key)];
    }
    uint64_t hash = (bytes ^ length) * WORD_MULTIPLIER;
    if (length == sizeof(bytes)) {
        hash *= WORD_MULTIPLIER;
    }
    hash ^= hash >> 32;
    WordMemo *entry = &memo[hash & (WORD_MEMO_SIZE - 1)];
    if (entry->length == length && entry->bytes == bytes) {
        return entry->id_plus_one;
    }
    const uint32_t id = encoder->words[word_slot(encoder, text, length, hash)].id_plus_one;
    *entry = (WordMemo){bytes, length, id};
    return id;
}

static inline uint64_t pair_key(uint32_t left, uint32_t right) {
    return ((uint64_t)left << 32) | right;
}

static inline size_t merge_slot(const Encoder *encoder, uint32_t left, uint32_t right) {
    // Both IDs contribute to the low bits used by the power-of-two table.
    size_t slot = ((left * UINT32_C(0x9E3779B1)) ^ (right * UINT32_C(0x85EBCA77))) & encoder->merge_mask;
    const uint64_t key = pair_key(left, right);
    while (encoder->merges[slot].rank_plus_one && encoder->merges[slot].key != key) {
        slot = (slot + 1) & encoder->merge_mask;
    }
    return slot;
}

EXPORT void destroy_encoder(void *pointer) {
    Encoder *encoder = pointer;
    if (encoder) {
        free(encoder->pieces);
        free(encoder->words);
        free(encoder->merges);
        free(encoder->short_words.keys);
        free(encoder->short_words.ids);
        free(encoder);
    }
}

static bool consume(const char **cursor, char expected) {
    const char *next = *cursor;
    while (*next == ' ' || *next == '\t' || *next == '\r' || *next == '\n') {
        ++next;
    }
    *cursor = next;
    if (*next != expected) {
        return false;
    }
    *cursor = next + 1;
    return true;
}

static bool read_piece(const char **cursor, char *piece, size_t capacity, uint32_t *length,
                       const int16_t *alphabet) {
    if (!consume(cursor, '"')) {
        return false;
    }
    const unsigned char *source = (const unsigned char *)*cursor;
    size_t size = 0;
    while (*source != '"') {
        unsigned int code = *source++;
        if (code == '\\') {
            code = *source++;
            if (code != '"' && code != '\\' && code != '/') {
                return false;
            }
        } else if (code >= 0x80) {
            if (code < 0xC2 || code > 0xC5 || *source < 0x80 || *source >= 0xC0) {
                return false;
            }
            code = ((code & 0x1F) << 6) | (*source++ & 0x3F);
        }
        // The serialized ByteLevel alphabet has no control characters or three-byte scalars.
        if (code >= BYTE_ALPHABET_END || alphabet[code] < 0 || size >= capacity) {
            return false;
        }
        piece[size++] = (char)alphabet[code];
    }
    *cursor = (const char *)source + 1;
    *length = (uint32_t)size;
    return size != 0;
}

static bool populate_words(Encoder *encoder, const char *cursor, size_t capacity, uint32_t count,
                           const int16_t *alphabet) {
    uint32_t offset = 0;
    for (uint32_t id = 0; id < count; ++id) {
        uint32_t length;
        char *piece = encoder->pieces + offset;
        if (!read_piece(&cursor, piece, capacity - offset, &length, alphabet) || !consume(&cursor, ':')) {
            return false;
        }
        char *end;
        if (strtoul(cursor, &end, 10) != id || cursor == end) {
            return false;
        }
        cursor = end;
        if (!consume(&cursor, id + 1 == count ? '}' : ',')) {
            return false;
        }
        const uint64_t hash = word_hash(piece, length);
        Word *word = &encoder->words[word_slot(encoder, piece, length, hash)];
        if (word->id_plus_one) {
            return false;
        }
        *word = (Word){hash, offset, length, id + 1};
        offset += length;
    }
    for (uint32_t byte = 0; byte < 256; ++byte) {
        char single = (char)byte;
        const uint32_t id = encoder->words[word_slot(encoder, &single, 1, word_hash(&single, 1))].id_plus_one;
        if (!id) {
            return false;
        }
        encoder->bytes[byte] = id - 1;
    }
    return true;
}

static bool populate_short_words(Encoder *encoder) {
    ShortWords *short_words = &encoder->short_words;
    size_t count = 0;
    for (size_t slot = 0; slot <= encoder->word_mask; ++slot) {
        const Word *entry = &encoder->words[slot];
        count += entry->length >= 3 && entry->length <= sizeof(uint64_t);
    }
    const size_t capacity = table_capacity(count, sizeof(uint64_t));
    if (!capacity) {
        return false;
    }
    short_words->keys = calloc(capacity, sizeof(*short_words->keys));
    short_words->ids = calloc(capacity, sizeof(*short_words->ids));
    if (!short_words->keys || !short_words->ids) {
        return false;
    }
    short_words->mask = capacity - 1;
    for (size_t slot = 0; slot <= encoder->word_mask; ++slot) {
        const Word *entry = &encoder->words[slot];
        const uint32_t length = entry->length;
        if (length < 2 || length > sizeof(uint64_t)) {
            continue;
        }
        const uint64_t bytes = load_word_tail(encoder->pieces + entry->offset, length);
        if (length == 2) {
            short_words->pairs[bytes] = entry->id_plus_one;
        } else {
            const uint64_t key = short_key(bytes, length);
            if (key) {
                const size_t destination = short_slot(short_words, key);
                short_words->keys[destination] = key;
                short_words->ids[destination] = entry->id_plus_one;
            }
        }
    }
    return true;
}

static bool populate_merges(Encoder *encoder, const char *cursor, char *piece, size_t capacity, uint32_t count,
                            const int16_t *alphabet) {
    if (consume(&cursor, ']')) {
        return true;
    }
    for (uint32_t rank = 0; rank < count; ++rank) {
        uint32_t left_length, right_length;
        if (!consume(&cursor, '[') || !read_piece(&cursor, piece, capacity, &left_length, alphabet) ||
            !consume(&cursor, ',') ||
            !read_piece(&cursor, piece + left_length, capacity - left_length, &right_length, alphabet) ||
            !consume(&cursor, ']')) {
            return false;
        }
        const char *right_piece = piece + left_length;
        const uint32_t length = left_length + right_length;
        const size_t left_slot = word_slot(encoder, piece, left_length, word_hash(piece, left_length));
        const size_t right_slot = word_slot(encoder, right_piece, right_length, word_hash(right_piece, right_length));
        const size_t joined_slot = word_slot(encoder, piece, length, word_hash(piece, length));
        const uint32_t left = encoder->words[left_slot].id_plus_one;
        const uint32_t right = encoder->words[right_slot].id_plus_one;
        const uint32_t joined = encoder->words[joined_slot].id_plus_one;
        if (!left || !right || !joined) {
            return false;
        }
        Merge *merge = &encoder->merges[merge_slot(encoder, left - 1, right - 1)];
        if (merge->rank_plus_one) {
            return false;
        }
        *merge = (Merge){pair_key(left - 1, right - 1), joined - 1, rank + 1};
        if (!consume(&cursor, ',')) {
            return consume(&cursor, ']');
        }
    }
    return false;
}

EXPORT void *build_encoder(const char *snapshot, uint32_t vocab, uint32_t merges_start, uint32_t count,
                           const uint8_t *classes) {
    const size_t words = table_capacity(count, sizeof(Word)), merges = table_capacity(count, sizeof(Merge));
    const size_t capacity = merges_start - vocab;
    if (!words || !merges || !count || vocab >= merges_start) {
        return NULL;
    }
    Encoder *encoder = calloc(1, sizeof(*encoder));
    if (!encoder) {
        return NULL;
    }
    encoder->pieces = malloc(capacity);
    encoder->words = calloc(words, sizeof(Word));
    encoder->merges = calloc(merges, sizeof(Merge));
    if (!encoder->pieces || !encoder->words || !encoder->merges) {
        destroy_encoder(encoder);
        return NULL;
    }
    memcpy(encoder->classes, classes, UNICODE_COUNT);
    encoder->word_mask = words - 1;
    encoder->merge_mask = merges - 1;
    int16_t alphabet[BYTE_ALPHABET_END];
    unsigned int extended = 256;
    for (unsigned int byte = 0; byte < 256; ++byte) {
        const bool direct = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || byte >= 174;
        alphabet[byte] = direct ? (int16_t)byte : -1;
        if (!direct) {
            alphabet[extended++] = (int16_t)byte;
        }
    }
    char *piece = malloc(capacity);
    const bool populated = piece && populate_words(encoder, snapshot + vocab, capacity, count, alphabet) &&
                           populate_merges(encoder, snapshot + merges_start, piece, capacity, count, alphabet) &&
                           populate_short_words(encoder);
    free(piece);
    if (!populated) {
        destroy_encoder(encoder);
        return NULL;
    }
    return encoder;
}

static inline Character character(const Encoder *encoder, const char *begin, const char *end) {
    if (begin == end) {
        return (Character){0, 0, 0};
    }
    const uint8_t lead = (uint8_t)*begin;
    if (lead < 0x80) {
        return (Character){lead, encoder->classes[lead], 1};
    }
    const uint8_t width = lead < 0xE0 ? 2 : (lead < 0xF0 ? 3 : 4);
    uint32_t value = lead & (0x7F >> width);
    for (uint8_t offset = 1; offset < width; ++offset) {
        value = (value << 6) | ((uint8_t)begin[offset] & 0x3F);
    }
    return (Character){value, encoder->classes[value], width};
}

static inline bool newline(Character value) {
    return value.code == '\r' || value.code == '\n';
}

static inline bool punctuation(Character value) {
    return value.width && !value.flags;
}

static uint8_t contraction(const char *begin, const char *end) {
    if (*begin != '\'' || end - begin < 2) {
        return 0;
    }
    const unsigned int first = (uint8_t)begin[1] | 0x20;
    if (first == 's' || first == 't' || first == 'm' || first == 'd') {
        return 2;
    }
    if (end - begin < 3) {
        return 0;
    }
    const unsigned int second = (uint8_t)begin[2] | 0x20;
    if (((first == 'r' || first == 'v') && second == 'e') || (first == 'l' && second == 'l')) {
        return 3;
    }
    // U+017F is the non-ASCII case fold of 's' in this pattern.
    return (uint8_t)begin[1] == 0xC5 && (uint8_t)begin[2] == 0xBF ? 3 : 0;
}

static inline bool ascii_letter(unsigned char value) {
    return (unsigned int)(value | 0x20) - 'a' <= 'z' - 'a';
}

static inline const char *split_ascii_word(const char *begin, const char *end, uint64_t *scanned_bytes) {
    const char *next = begin + (*begin == ' ');
    if (next == end || !ascii_letter((uint8_t)*next)) {
        return NULL;
    }
    if (end - begin >= (ptrdiff_t)sizeof(uint64_t)) {
        uint64_t bytes;
        memcpy(&bytes, begin, sizeof(bytes));
        // Clear the lane high bits so the range comparisons cannot carry into adjacent bytes.
        const uint64_t folded = (bytes | UINT64_C(0x2020202020202020)) & ~BYTE_HIGH_BITS;
        const uint64_t letters = ((folded + UINT64_C(0x1f1f1f1f1f1f1f1f)) ^
                                  (folded + UINT64_C(0x0505050505050505))) & ~bytes;
        uint64_t stops = ~letters & BYTE_HIGH_BITS;
        stops &= ~(next == begin ? UINT64_C(0) : UINT64_C(0x80));
        if (stops) {
            const unsigned int length = (unsigned int)__builtin_ctzll(stops) / 8;
            next = begin + length;
            if ((uint8_t)*next >= 0x80) {
                return NULL;
            }
            *scanned_bytes = bytes & (UINT64_MAX >> (64 - length * 8));
            return next;
        }
        next = begin + sizeof(bytes);
        if (next == end || !ascii_letter((uint8_t)*next)) {
            if (next != end && (uint8_t)*next >= 0x80) {
                return NULL;
            }
            *scanned_bytes = bytes;
            return next;
        }
    }
    do {
        ++next;
    } while (next != end && ascii_letter((uint8_t)*next));
    // A non-ASCII scalar can continue the letter run.
    return next == end || (uint8_t)*next < 0x80 ? next : NULL;
}

static const char *split(const Encoder *encoder, const char *begin, const char *end) {
    const uint8_t contracted = contraction(begin, end);
    if (contracted) {
        return begin + contracted;
    }
    const Character current = character(encoder, begin, end);
    const char *next = begin + current.width;
    if (current.flags & NUMBER) {
        return next;
    }
    Character following = character(encoder, next, end);
    if ((current.flags & LETTER) || (!newline(current) && (following.flags & LETTER))) {
        while (following.flags & LETTER) {
            next += following.width;
            following = character(encoder, next, end);
        }
        return next;
    }
    if (punctuation(current) || (current.code == ' ' && punctuation(following))) {
        while (punctuation(following)) {
            next += following.width;
            following = character(encoder, next, end);
        }
        while (newline(following)) {
            next += following.width;
            following = character(encoder, next, end);
        }
        return next;
    }

    const char *last_space = begin, *last_line_end = newline(current) ? next : NULL;
    while (following.flags & SPACE) {
        last_space = next;
        next += following.width;
        if (newline(following)) {
            last_line_end = next;
        }
        following = character(encoder, next, end);
    }
    if (last_line_end) {
        return last_line_end;
    }
    return next == end || last_space == begin ? next : last_space;
}

static uint32_t *encode_short(const Encoder *encoder, const char *piece, uint32_t count, uint32_t *output) {
    uint32_t tokens[SHORT_PIECE];
    for (uint32_t i = 0; i < count; ++i) {
        tokens[i] = encoder->bytes[(uint8_t)piece[i]];
    }
    while (count > 1) {
        const Merge *best = NULL;
        uint32_t position = 0;
        for (uint32_t i = 0; i + 1 < count; ++i) {
            const Merge *candidate = &encoder->merges[merge_slot(encoder, tokens[i], tokens[i + 1])];
            if (candidate->rank_plus_one && (!best || candidate->rank_plus_one < best->rank_plus_one)) {
                best = candidate;
                position = i;
            }
        }
        if (!best) {
            break;
        }
        tokens[position] = best->token;
        memmove(tokens + position + 1, tokens + position + 2, (count - position - 2) * sizeof(*tokens));
        --count;
    }
    memcpy(output, tokens, count * sizeof(*tokens));
    return output + count;
}

static void *grow(void *memory, size_t *capacity, size_t needed, size_t entry_size) {
    if (needed <= *capacity) {
        return memory;
    }
    const size_t max_entries = SIZE_MAX / entry_size;
    if (needed > max_entries) {
        return NULL;
    }
    size_t next = *capacity > max_entries / 2 ? max_entries : *capacity * 2;
    if (next < needed) {
        next = needed;
    }
    void *expanded = realloc(memory, next * entry_size);
    if (expanded) {
        *capacity = next;
    }
    return expanded;
}

static inline bool preferred(Candidate a, Candidate b) {
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static bool enqueue(const Encoder *encoder, Workspace *work, uint32_t left, uint32_t right, uint32_t count) {
    if (left >= count || right >= count) {
        return true;
    }
    const uint32_t left_token = work->symbols[left].token, right_token = work->symbols[right].token;
    const Merge *merge = &encoder->merges[merge_slot(encoder, left_token, right_token)];
    if (!merge->rank_plus_one) {
        return true;
    }
    Candidate *queue = grow(work->queue, &work->queue_capacity, work->size + 1, sizeof(Candidate));
    if (!queue) {
        return false;
    }
    work->queue = queue;
    const Candidate option = {merge->rank_plus_one, merge->token, left, right, left_token, right_token};
    size_t position = work->size++;
    while (position) {
        const size_t parent = (position - 1) / 2;
        if (!preferred(option, queue[parent])) {
            break;
        }
        queue[position] = queue[parent];
        position = parent;
    }
    queue[position] = option;
    return true;
}

static Candidate dequeue(Workspace *work) {
    Candidate *queue = work->queue;
    const Candidate first = queue[0], last = queue[--work->size];
    size_t position = 0;
    while (position < work->size / 2) {
        size_t child = position * 2 + 1;
        if (child + 1 < work->size && preferred(queue[child + 1], queue[child])) {
            ++child;
        }
        if (!preferred(queue[child], last)) {
            break;
        }
        queue[position] = queue[child];
        position = child;
    }
    queue[position] = last;
    return first;
}

static uint32_t *encode_long(const Encoder *encoder, const char *piece, uint32_t count, uint32_t *output,
                             Workspace *work) {
    Symbol *symbols = grow(work->symbols, &work->symbol_capacity, count, sizeof(Symbol));
    if (!symbols) {
        return NULL;
    }
    work->symbols = symbols;
    work->size = 0;
    for (uint32_t i = 0; i < count; ++i) {
        symbols[i] = (Symbol){encoder->bytes[(uint8_t)piece[i]], i ? i - 1 : count, i + 1};
    }
    for (uint32_t i = 0; i + 1 < count; ++i) {
        if (!enqueue(encoder, work, i, i + 1, count)) {
            return NULL;
        }
    }
    while (work->size) {
        const Candidate option = dequeue(work);
        Symbol *left = &symbols[option.left], *right = &symbols[option.right];
        if (left->next != option.right || left->token != option.left_token || right->token != option.right_token) {
            continue;
        }
        left->token = option.token;
        left->next = right->next;
        right->next = count;
        if (left->next != count) {
            symbols[left->next].previous = option.left;
        }
        if (!enqueue(encoder, work, left->previous, option.left, count) ||
            !enqueue(encoder, work, option.left, left->next, count)) {
            return NULL;
        }
    }
    for (uint32_t i = 0; i != count; i = symbols[i].next) {
        *output++ = symbols[i].token;
    }
    return output;
}

EXPORT void inspect_utf8(const uint8_t *data, const int64_t *offsets, uint32_t rows, uint32_t prefix,
                         const uint8_t *unicode32_unassigned, uint8_t *inspect) {
    enum { INSPECT_ASCII = 1, PYTHON_NFC, RUST_NFC };
    const uint64_t low = UINT64_C(0x0101010101010101), high = UINT64_C(0x8080808080808080);
    const uint64_t repeated = low * (uint8_t)prefix;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint8_t *begin = data + offsets[row], *end = data + offsets[row + 1];
        uint8_t result = prefix == UNICODE_COUNT ? INSPECT_ASCII : 0;
        while (begin != end) {
            if (end - begin >= (ptrdiff_t)sizeof(uint64_t)) {
                uint64_t word;
                memcpy(&word, begin, sizeof(word));
                const uint64_t non_ascii = word & high;
                if (!non_ascii) {
                    if (!result && prefix < 0x80) {
                        const uint64_t match = word ^ repeated;
                        if ((match - low) & ~match & high) {
                            result = INSPECT_ASCII;
                        }
                    }
                    begin += sizeof(word);
                    continue;
                }
                // With little-endian words, the lowest marked byte starts the next non-ASCII sequence.
                begin += __builtin_ctzll(non_ascii) / 8;
            }
            const uint32_t lead = *begin++;
            if (lead < 0x80) {
                if (!result && lead == prefix) {
                    result = INSPECT_ASCII;
                }
                continue;
            }
            // Python still decodes the whole row strictly. Here only the byte bounds and NFC choice matter.
            const bool three = lead >= 0xe0;
            if (lead < 0xc2 || lead >= 0xf0 || end - begin < 1 + three) {
                result = RUST_NFC;
                break;
            }
            uint32_t codepoint = ((lead & (three ? 0x0f : 0x1f)) << 6) | (*begin++ & 0x3f);
            if (three) {
                codepoint = (codepoint << 6) | (*begin++ & 0x3f);
            }
            if (unicode32_unassigned[codepoint]) {
                result = RUST_NFC;
                break;
            }
            result = PYTHON_NFC;
        }
        inspect[row] = result;
    }
}

EXPORT int encode_batch(const void *pointer, const char *data, const int64_t *input_offsets, uint32_t rows,
                        const char *changes, const uint32_t *change_rows, const uint32_t *change_offsets,
                        uint32_t change_count, uint32_t eos, uint32_t max_tokens, uint32_t *output,
                        uint32_t *output_offsets) {
    const Encoder *encoder = pointer;
    Workspace work = {0};
    WordMemo words[WORD_MEMO_SIZE] = {0};
    uint32_t *cursor = output;
    output_offsets[0] = 0;
    uint32_t changed = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const char *begin = data + input_offsets[row], *end = data + input_offsets[row + 1];
        if (changed < change_count && change_rows[changed] == row) {
            begin = changes + change_offsets[changed];
            end = changes + change_offsets[++changed];
        }
        // The byte capacity covers all IDs from the crossing piece before the clip.
        const size_t capacity = (size_t)(end - begin) + 1;
        uint32_t *limit = cursor + (max_tokens && max_tokens < capacity ? max_tokens : capacity);
        while (begin != end) {
            uint64_t scanned_bytes = 0;
            const char *stop = split_ascii_word(begin, end, &scanned_bytes);
            if (!stop) {
                stop = split(encoder, begin, end);
            }
            const uint32_t length = (uint32_t)(stop - begin);
            if (length == 1) {
                *cursor++ = encoder->bytes[(uint8_t)*begin];
            } else {
                const uint32_t id = exact_word(encoder, begin, length, scanned_bytes, words);
                // Ranked merging was checked for every standalone piece in the guarded vocabulary.
                if (id) {
                    *cursor++ = id - 1;
                } else if (length <= SHORT_PIECE) {
                    cursor = encode_short(encoder, begin, length, cursor);
                } else {
                    cursor = encode_long(encoder, begin, length, cursor, &work);
                    if (!cursor) {
                        goto done;
                    }
                }
            }
            if (cursor >= limit) {
                cursor = limit;
                goto row_encoded;
            }
            begin = stop;
        }
        *cursor++ = eos;
    row_encoded:
        output_offsets[row + 1] = (uint32_t)(cursor - output);
    }
done:
    free(work.symbols);
    free(work.queue);
    return cursor ? 0 : -1;
}
