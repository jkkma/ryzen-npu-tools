/*
 * npu-prefetch: Parallel, cache-aware page-cache prefetcher for FastFlowLM models.
 *
 * Inspects SafeTensors/Q4NX headers dynamically to prefetch only the eager-loaded
 * weight byte ranges into Linux page cache while flm parses tokenizer.json and
 * initializes XRT contexts. Skips spans already resident in RAM via fast sampled
 * mincore() checks (<1 ms when warm) and automatically exits if its parent dies.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    uint64_t start;
    uint64_t end;
} span_t;

typedef struct {
    int fd;
    uint64_t off;
    size_t len;
} chunk_t;

static volatile sig_atomic_t g_stop = 0;
static chunk_t *g_chunks = NULL;
static size_t g_nchunks = 0;
static size_t g_chunk_cap = 0;
static _Atomic size_t g_next_chunk = 0;
static int g_fds[32];
static int g_nfds = 0;
static int g_verbose = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static int cmp_span(const void *a, const void *b) {
    const span_t *sa = (const span_t *)a;
    const span_t *sb = (const span_t *)b;
    if (sa->start < sb->start) return -1;
    if (sa->start > sb->start) return 1;
    if (sa->end < sb->end) return -1;
    if (sa->end > sb->end) return 1;
    return 0;
}

/* Sample up to 16 single pages across [off, off+len); return true if >=90% resident. */
static bool span_mostly_resident(int fd, uint64_t off, uint64_t len) {
    long ps_l = sysconf(_SC_PAGESIZE);
    if (ps_l <= 0 || len == 0) return false;
    uint64_t ps = (uint64_t)ps_l;
    const int nsamples = 16;
    int hits = 0;
    int checked = 0;
    for (int i = 0; i < nsamples; i++) {
        uint64_t pos = off + (len * (uint64_t)i) / (uint64_t)nsamples;
        uint64_t page_off = (pos / ps) * ps;
        void *p = mmap(NULL, (size_t)ps, PROT_NONE, MAP_SHARED, fd, (off_t)page_off);
        if (p == MAP_FAILED) continue;
        unsigned char vec = 0;
        if (mincore(p, (size_t)ps, &vec) == 0) {
            checked++;
            if (vec & 1) hits++;
        }
        munmap(p, (size_t)ps);
    }
    return checked > 0 && (hits * 10 >= checked * 9);
}

static void add_chunks_for_span(int fd, uint64_t off, uint64_t len) {
    const size_t chunk_sz = 16 * 1024 * 1024;
    if (len == 0) return;
    if (span_mostly_resident(fd, off, len)) {
        if (g_verbose) {
            fprintf(stderr, "[npu-prefetch] skip resident [%.2f..%.2f MB]\n",
                    off / 1e6, (off + len) / 1e6);
        }
        return;
    }
    posix_fadvise(fd, (off_t)off, (off_t)len, POSIX_FADV_SEQUENTIAL);
    if (g_verbose) {
        fprintf(stderr, "[npu-prefetch] queue cold    [%.2f..%.2f MB] (%.2f MB)\n",
                off / 1e6, (off + len) / 1e6, len / 1e6);
    }
    uint64_t pos = 0;
    while (pos < len) {
        size_t step = (len - pos > chunk_sz) ? chunk_sz : (size_t)(len - pos);
        if (g_nchunks == g_chunk_cap) {
            g_chunk_cap = g_chunk_cap ? g_chunk_cap * 2 : 256;
            chunk_t *nc = realloc(g_chunks, g_chunk_cap * sizeof(chunk_t));
            if (!nc) return;
            g_chunks = nc;
        }
        g_chunks[g_nchunks++] = (chunk_t){fd, off + pos, step};
        pos += step;
    }
}

typedef enum {
    FILTER_ALL = 0,
    FILTER_GEMMA_MAIN,
    FILTER_PREFIX_VISION,
    FILTER_PREFIX_AUDIO,
} filter_t;

static bool match_tensor_name(const char *name, size_t nlen, filter_t flt) {
    if (nlen == 12 && memcmp(name, "__metadata__", 12) == 0) return false;
    switch (flt) {
        case FILTER_ALL:
            return true;
        case FILTER_GEMMA_MAIN:
            if (nlen >= 19 && memcmp(name, "model.embed_tokens.", 19) == 0) return false;
            if (nlen >= 27 && memcmp(name, "model.per_layer_token_embd.", 27) == 0) return false;
            return true;
        case FILTER_PREFIX_VISION:
            return nlen >= 13 && memcmp(name, "model.vision.", 13) == 0;
        case FILTER_PREFIX_AUDIO:
            return nlen >= 12 && memcmp(name, "model.audio.", 12) == 0;
    }
    return false;
}

static const char *skip_ws(const char *p, const char *end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

/* Parse a JSON string starting at '"', returning pointer past closing '"'. */
static const char *parse_json_str(const char *p, const char *end, const char **out_s, size_t *out_len) {
    if (p >= end || *p != '"') return NULL;
    p++;
    const char *start = p;
    while (p < end) {
        if (*p == '\\' && p + 1 < end) {
            p += 2;
            continue;
        }
        if (*p == '"') {
            if (out_s) *out_s = start;
            if (out_len) *out_len = (size_t)(p - start);
            return p + 1;
        }
        p++;
    }
    return NULL;
}

/* Skip any JSON value starting at p, returning pointer after it. */
static const char *skip_json_val(const char *p, const char *end) {
    p = skip_ws(p, end);
    if (p >= end) return NULL;
    if (*p == '"') return parse_json_str(p, end, NULL, NULL);
    if (*p == '{' || *p == '[') {
        char open_c = *p;
        char close_c = (open_c == '{') ? '}' : ']';
        int depth = 0;
        while (p < end) {
            if (*p == '"') {
                p = parse_json_str(p, end, NULL, NULL);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) {
                depth--;
                if (depth == 0) return p + 1;
            }
            p++;
        }
        return NULL;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') {
        p++;
    }
    return p;
}

/* Parse SafeTensors header and queue filtered tensor spans (merged within 256 KiB). */
static void queue_safetensors_filtered(const char *path, filter_t flt) {
    if (g_nfds >= 32) return;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 8) {
        close(fd);
        return;
    }
    uint64_t fsize = (uint64_t)st.st_size;
    if (flt == FILTER_ALL) {
        g_fds[g_nfds++] = fd;
        add_chunks_for_span(fd, 0, fsize);
        return;
    }

    uint64_t hlen = 0;
    if (pread(fd, &hlen, 8, 0) != 8 || hlen == 0 || hlen > 16ULL * 1024 * 1024 || 8 + hlen > fsize) {
        close(fd);
        return;
    }
    char *hdr = malloc((size_t)hlen + 1);
    if (!hdr) {
        close(fd);
        return;
    }
    size_t got = 0;
    while (got < (size_t)hlen) {
        ssize_t r = pread(fd, hdr + got, (size_t)hlen - got, (off_t)(8 + got));
        if (r <= 0) break;
        got += (size_t)r;
    }
    if (got != (size_t)hlen) {
        free(hdr);
        close(fd);
        return;
    }
    hdr[hlen] = '\0';

    uint64_t data_base = 8 + hlen;
    span_t *spans = NULL;
    size_t nspans = 0, scap = 0;

    const char *p = hdr;
    const char *end = hdr + hlen;
    p = skip_ws(p, end);
    if (p < end && *p == '{') {
        p++;
        while (p < end) {
            p = skip_ws(p, end);
            if (p >= end || *p == '}') break;
            if (*p == ',') { p++; continue; }
            const char *tname = NULL;
            size_t tnlen = 0;
            p = parse_json_str(p, end, &tname, &tnlen);
            if (!p) break;
            p = skip_ws(p, end);
            if (p >= end || *p != ':') break;
            p = skip_ws(p + 1, end);

            const char *val_start = p;
            const char *val_end = skip_json_val(p, end);
            if (!val_end) break;
            p = val_end;

            if (!match_tensor_name(tname, tnlen, flt)) continue;

            /* Find "data_offsets" inside [val_start, val_end). */
            const char *q = strstr(val_start, "\"data_offsets\"");
            if (!q || q >= val_end) continue;
            q += 14;
            while (q < val_end && *q != '[') q++;
            if (q >= val_end) continue;
            q++;
            char *ep1 = NULL;
            unsigned long long a = strtoull(q, &ep1, 10);
            if (!ep1 || ep1 >= val_end) continue;
            while (ep1 < val_end && (*ep1 == ' ' || *ep1 == ',' || *ep1 == '\t')) ep1++;
            char *ep2 = NULL;
            unsigned long long b = strtoull(ep1, &ep2, 10);
            if (!ep2 || ep2 > val_end || b <= a) continue;
            uint64_t abs_a = data_base + (uint64_t)a;
            uint64_t abs_b = data_base + (uint64_t)b;
            if (abs_b > fsize) abs_b = fsize;
            if (abs_b <= abs_a) continue;

            if (nspans == scap) {
                scap = scap ? scap * 2 : 512;
                span_t *ns = realloc(spans, scap * sizeof(span_t));
                if (!ns) break;
                spans = ns;
            }
            spans[nspans++] = (span_t){abs_a, abs_b};
        }
    }
    free(hdr);

    if (nspans == 0) {
        free(spans);
        close(fd);
        return;
    }

    qsort(spans, nspans, sizeof(span_t), cmp_span);
    /* Merge spans separated by <= 256 KiB. */
    size_t out_n = 0;
    for (size_t i = 0; i < nspans; i++) {
        if (out_n > 0 && spans[i].start <= spans[out_n - 1].end + 262144ULL) {
            if (spans[i].end > spans[out_n - 1].end) spans[out_n - 1].end = spans[i].end;
        } else {
            spans[out_n++] = spans[i];
        }
    }

    g_fds[g_nfds++] = fd;
    for (size_t i = 0; i < out_n; i++) {
        add_chunks_for_span(fd, spans[i].start, spans[i].end - spans[i].start);
    }
    free(spans);
}

static void queue_whole_file(const char *path) {
    queue_safetensors_filtered(path, FILTER_ALL);
}

static void *worker_fn(void *arg) {
    (void)arg;
    const size_t buf_sz = 4 * 1024 * 1024;
    void *buf = aligned_alloc(4096, buf_sz);
    if (!buf) return NULL;
    while (!g_stop) {
        size_t idx = atomic_fetch_add(&g_next_chunk, 1);
        if (idx >= g_nchunks) break;
        chunk_t c = g_chunks[idx];
        size_t pos = 0;
        while (pos < c.len && !g_stop) {
            size_t step = c.len - pos;
            if (step > buf_sz) step = buf_sz;
            ssize_t r = pread(c.fd, buf, step, (off_t)(c.off + pos));
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                break;
            }
            pos += (size_t)r;
        }
    }
    free(buf);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *mode = argv[1];
    const char *dir = argv[2];
    if (argc >= 4 && strcmp(argv[3], "-v") == 0) g_verbose = 1;

    /* Automatically terminate if parent process dies. */
    pid_t orig_ppid = getppid();
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    if (getppid() != orig_ppid) return 0;

    /* Stay polite so we never preempt tokenizer parsing on Zen 5 cores. */
    if (nice(5) == -1 && errno != 0) {
        /* non-fatal */
    }

    char path[PATH_MAX];
    if (strcmp(mode, "gemma") == 0) {
        snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
        queue_whole_file(path);
        snprintf(path, sizeof(path), "%s/model.q4nx", dir);
        queue_safetensors_filtered(path, FILTER_GEMMA_MAIN);
        snprintf(path, sizeof(path), "%s/vision_weight.q4nx", dir);
        queue_safetensors_filtered(path, FILTER_PREFIX_VISION);
        snprintf(path, sizeof(path), "%s/audio_weight.q4nx", dir);
        queue_safetensors_filtered(path, FILTER_PREFIX_AUDIO);
    } else if (strcmp(mode, "cohere") == 0) {
        snprintf(path, sizeof(path), "%s/model.safetensors", dir);
        queue_whole_file(path);
        snprintf(path, sizeof(path), "%s/tokenizer.json", dir);
        queue_whole_file(path);
        snprintf(path, sizeof(path), "%s/alignment_tokenizer/tokenizer.json", dir);
        queue_whole_file(path);
    } else {
        return 2;
    }

    if (g_nchunks > 0 && !g_stop) {
        int nthreads = 4;
        if ((size_t)nthreads > g_nchunks) nthreads = (int)g_nchunks;
        pthread_t th[4];
        int started = 0;
        for (int i = 0; i < nthreads; i++) {
            if (pthread_create(&th[i], NULL, worker_fn, NULL) == 0) started++;
        }
        for (int i = 0; i < started; i++) pthread_join(th[i], NULL);
    }

    for (int i = 0; i < g_nfds; i++) close(g_fds[i]);
    free(g_chunks);
    return 0;
}
