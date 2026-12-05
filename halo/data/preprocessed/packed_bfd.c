#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

typedef struct {
    uint32_t length, index;
} Document;

typedef struct {
    uint32_t head, tail;
} Bin;

typedef struct {
    uint32_t remaining, bin;
} OpenBin;

static int descending_length(const void *left, const void *right) {
    const Document *a = left, *b = right;
    if (a->length != b->length) {
        return a->length > b->length ? -1 : 1;
    }
    return (a->index > b->index) - (a->index < b->index);
}

static uint32_t bin_bound(const OpenBin *open, uint32_t count, uint32_t minimum) {
    uint32_t start = 0;
    while (start < count) {
        const uint32_t middle = start + (count - start) / 2;
        if (open[middle].remaining < minimum) {
            start = middle + 1;
        } else {
            count = middle;
        }
    }
    return start;
}

EXPORT int pack_bfd_ids(const int32_t *tokens, const int32_t *offsets, uint32_t rows, uint32_t width,
                        int32_t *output, int32_t *lengths, int32_t *token_ends, int32_t *length_ends) {
    // This works on one bounded preparation group. Open bins stay sorted by free space.
    Document *docs = malloc(rows * sizeof(*docs));
    OpenBin *open = malloc(rows * sizeof(*open));
    Bin *bins = malloc(rows * sizeof(*bins));
    uint32_t *next = malloc(rows * sizeof(*next));
    int result = -1;
    if (!docs || !open || !bins || !next) {
        goto done;
    }
    uint32_t count = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t length = (uint32_t)(offsets[row + 1] - offsets[row]);
        if (length) {
            docs[count++] = (Document){length < width ? length : width, row};
        }
        next[row] = rows;
    }
    qsort(docs, count, sizeof(*docs), descending_length);

    uint32_t bin_count = 0, open_count = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const Document doc = docs[i];
        const uint32_t fit = bin_bound(open, open_count, doc.length);
        OpenBin choice;
        if (fit == open_count) {
            choice = (OpenBin){width, bin_count++};
            bins[choice.bin].head = doc.index;
        } else {
            choice = open[fit];
            --open_count;
            memmove(open + fit, open + fit + 1, (open_count - fit) * sizeof(*open));
            next[bins[choice.bin].tail] = doc.index;
        }
        bins[choice.bin].tail = doc.index;
        choice.remaining -= doc.length;
        if (choice.remaining) {
            // TRL reuses the oldest bin among those with the same remaining capacity.
            const uint32_t insert = bin_bound(open, open_count, choice.remaining + 1);
            memmove(open + insert + 1, open + insert, (open_count - insert) * sizeof(*open));
            open[insert] = choice;
            ++open_count;
        }
    }
    int32_t token_count = 0, segment_count = 0;
    token_ends[0] = length_ends[0] = 0;
    for (uint32_t b = 0; b < bin_count; ++b) {
        for (uint32_t row = bins[b].head; row != rows; row = next[row]) {
            const uint32_t length = (uint32_t)(offsets[row + 1] - offsets[row]);
            const int32_t size = (int32_t)(length < width ? length : width);
            memcpy(output + token_count, tokens + offsets[row], (size_t)size * sizeof(*output));
            token_count += size;
            lengths[segment_count++] = size;
        }
        token_ends[b + 1] = token_count;
        length_ends[b + 1] = segment_count;
    }
    result = (int)bin_count;
done:
    free(docs);
    free(open);
    free(bins);
    free(next);
    return result;
}
