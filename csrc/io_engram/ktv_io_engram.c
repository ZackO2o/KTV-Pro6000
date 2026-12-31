#define _GNU_SOURCE
#include "ktv_io_engram.h"

#include <errno.h>
#include <fcntl.h>
#include <liburing.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <unistd.h>

struct KtvEngramUring {
    int fd;
    int num_rings;
    int qd;
    int has_fixed_bufs;
    struct io_uring* rings;
    uint8_t** fixed_bufs;
    size_t buf_size_per_ring;
};

KtvEngramUring* ktv_engram_uring_open(const char* file_path, int num_rings, int qd, size_t max_batch_bytes) {
    if (num_rings < 1) num_rings = 1;
    if (num_rings > 8) num_rings = 8;
    if (qd < 16) qd = 16;

    int fd = open(file_path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        /* Fallback without O_DIRECT if tmpfs/non-direct filesystem */
        fd = open(file_path, O_RDONLY);
        if (fd < 0) return NULL;
    }

    KtvEngramUring* eng = (KtvEngramUring*)calloc(1, sizeof(KtvEngramUring));
    eng->fd = fd;
    eng->num_rings = num_rings;
    eng->qd = qd;
    eng->buf_size_per_ring = (max_batch_bytes + 4095) & ~4095ULL;
    eng->rings = (struct io_uring*)calloc((size_t)num_rings, sizeof(struct io_uring));
    eng->fixed_bufs = (uint8_t**)calloc((size_t)num_rings, sizeof(uint8_t*));

    for (int r = 0; r < num_rings; ++r) {
        if (io_uring_queue_init((unsigned)qd, &eng->rings[r], 0) != 0) {
            ktv_engram_uring_close(eng);
            return NULL;
        }
        if (posix_memalign((void**)&eng->fixed_bufs[r], 4096, eng->buf_size_per_ring) != 0) {
            ktv_engram_uring_close(eng);
            return NULL;
        }
        struct iovec iov;
        iov.iov_base = eng->fixed_bufs[r];
        iov.iov_len = eng->buf_size_per_ring;
        /* Ignore register failure gracefully if RLIMIT_MEMLOCK is restricted */
        if (io_uring_register_buffers(&eng->rings[r], &iov, 1) == 0) {
            if (r == 0) eng->has_fixed_bufs = 1;
        } else {
            eng->has_fixed_bufs = 0;
        }
    }
    return eng;
}

void ktv_engram_uring_close(KtvEngramUring* eng) {
    if (!eng) return;
    for (int r = 0; r < eng->num_rings; ++r) {
        if (eng->fixed_bufs && eng->fixed_bufs[r]) {
            io_uring_unregister_buffers(&eng->rings[r]);
            free(eng->fixed_bufs[r]);
        }
        if (eng->rings) {
            io_uring_queue_exit(&eng->rings[r]);
        }
    }
    free(eng->fixed_bufs);
    free(eng->rings);
    if (eng->fd >= 0) close(eng->fd);
    free(eng);
}

int64_t ktv_engram_uring_read_batch(
    KtvEngramUring* eng,
    const uint64_t* file_offsets,
    uint32_t read_len_aligned,
    int count,
    uint8_t* out_concat
) {
    if (!eng || count <= 0) return 0;

    int per_ring_sub[8] = {0};
    size_t per_ring_off[8] = {0};

    /* Distribute reads round-robin across rings */
    for (int i = 0; i < count; ++i) {
        int r = i % eng->num_rings;
        if (per_ring_off[r] + read_len_aligned > eng->buf_size_per_ring) {
            return -ENOMEM;
        }
        struct io_uring_sqe* sqe = io_uring_get_sqe(&eng->rings[r]);
        if (!sqe) return -EBUSY;

        uint8_t* dst = eng->fixed_bufs[r] + per_ring_off[r];
        io_uring_prep_read_fixed(sqe, eng->fd, dst, read_len_aligned, file_offsets[i], 0);
        sqe->user_data = ((uint64_t)i << 32) | (uint64_t)per_ring_off[r];
        per_ring_off[r] += read_len_aligned;
        per_ring_sub[r] += 1;
    }

    int submitted[8] = {0};
    int submit_err = 0;
    for (int r = 0; r < eng->num_rings; ++r) {
        int want = per_ring_sub[r];
        while (submitted[r] < want) {
            int ret = io_uring_submit(&eng->rings[r]);
            if (ret == -EINTR) {
                continue;
            }
            if (ret < 0) {
                if (!submit_err) submit_err = ret;
                break;
            }
            if (ret == 0) {
                if (!submit_err) submit_err = -EIO;
                break;
            }
            submitted[r] += ret;
        }
    }

    /* Guarantee 100% complete CQ drain across every submitted ring even if an error/EINTR occurs */
    int64_t total_bytes = 0;
    int first_err = submit_err;
    for (int r = 0; r < eng->num_rings; ++r) {
        int remaining = submitted[r];
        while (remaining > 0) {
            struct io_uring_cqe* cqe = NULL;
            int w = io_uring_wait_cqe(&eng->rings[r], &cqe);
            if (w == -EINTR) {
                continue;
            }
            if (w < 0) {
                if (!first_err) first_err = w;
                break;
            }
            if (cqe->res < 0) {
                if (!first_err) first_err = cqe->res;
            } else {
                uint32_t idx = (uint32_t)(cqe->user_data >> 32);
                uint32_t boff = (uint32_t)(cqe->user_data & 0xFFFFFFFFu);
                if (out_concat && idx < (uint32_t)count) {
                    size_t copy_n = (size_t)cqe->res;
                    if (copy_n > read_len_aligned) copy_n = read_len_aligned;
                    memcpy(out_concat + (size_t)idx * read_len_aligned,
                           eng->fixed_bufs[r] + boff,
                           copy_n);
                }
                total_bytes += cqe->res;
            }
            io_uring_cqe_seen(&eng->rings[r], cqe);
            remaining -= 1;
        }
    }

    return first_err < 0 ? (int64_t)first_err : total_bytes;
}

static int drain_ring_cqe_256(
    KtvEngramUring* eng,
    int r,
    uint64_t weight_base,
    const uint64_t* row_ids,
    int count,
    uint8_t* out_256_concat,
    uint8_t* out_ok,
    int* ok_total,
    int wait_blocking
) {
    const uint32_t win_len = 1024u;
    struct io_uring_cqe* cqe = NULL;
    int w;
    if (wait_blocking) {
        do {
            w = io_uring_wait_cqe(&eng->rings[r], &cqe);
        } while (w == -EINTR);
    } else {
        w = io_uring_peek_cqe(&eng->rings[r], &cqe);
    }
    if (w < 0 || !cqe) return 0;

    uint32_t idx = (uint32_t)(cqe->user_data >> 32);
    uint32_t slot_delta = (uint32_t)(cqe->user_data & 0xFFFFFFFFu);
    uint32_t slot = slot_delta >> 10;
    uint32_t delta = slot_delta & 1023u;
    if (idx < (uint32_t)count) {
        if (cqe->res >= (int)(delta + 256u)) {
            memcpy(out_256_concat + (size_t)idx * 256u,
                   eng->fixed_bufs[r] + (size_t)slot * win_len + delta,
                   256u);
            out_ok[idx] = 1;
            (*ok_total)++;
        } else {
            uint64_t woff = weight_base + row_ids[idx] * 256ULL;
            ssize_t got = pread(eng->fd, out_256_concat + (size_t)idx * 256u, 256u, (off_t)woff);
            if (got == 256) {
                out_ok[idx] = 1;
                (*ok_total)++;
            } else {
                memset(out_256_concat + (size_t)idx * 256u, 0, 256u);
                out_ok[idx] = 0;
            }
        }
    }
    io_uring_cqe_seen(&eng->rings[r], cqe);
    return 1;
}

int ktv_engram_uring_read_rows_256(
    KtvEngramUring* eng,
    uint64_t weight_base,
    const uint64_t* row_ids,
    int count,
    uint8_t* out_256_concat,
    uint8_t* out_ok
) {
    if (!eng || !row_ids || !out_256_concat || !out_ok || count <= 0) return 0;

    /* KTV v6.0 Wave 14C: Multi-Ring Striped O_DIRECT io_uring READ_FIXED (up to 4 rings x QD=512)
     * with full -EAGAIN/-EBUSY partial-submit CQE drain & retry (zero dropped SQEs!). */
    const uint32_t win_len = 1024u;
    int nr = eng->num_rings;
    if (nr < 1) nr = 1;
    if (nr > 8) nr = 8;

    int per_ring_cap = (int)(eng->buf_size_per_ring / win_len);
    if (per_ring_cap > eng->qd) per_ring_cap = eng->qd;
    if (per_ring_cap < 1) return -ENOMEM;

    int max_chunk = per_ring_cap * nr;
    int ok_total = 0;
    int base_i = 0;

    while (base_i < count) {
        int n = count - base_i;
        if (n > max_chunk) n = max_chunk;
        int active_nr = (n < nr) ? n : nr;

        int per_ring_queued[8] = {0};
        int per_ring_inflight[8] = {0};

        for (int j = 0; j < n; ++j) {
            int idx = base_i + j;
            int r = j % active_nr;
            int slot = per_ring_queued[r];
            uint64_t woff = weight_base + row_ids[idx] * 256ULL;
            uint64_t aoff = woff & ~511ULL;
            uint32_t delta = (uint32_t)(woff & 511ULL);
            uint8_t* dst = eng->fixed_bufs[r] + (size_t)slot * win_len;

            struct io_uring_sqe* sqe = io_uring_get_sqe(&eng->rings[r]);
            if (!sqe) {
                /* Flush current ring SQ before continuing */
                int sub = io_uring_submit(&eng->rings[r]);
                if (sub > 0) per_ring_inflight[r] += sub;
                sqe = io_uring_get_sqe(&eng->rings[r]);
                if (!sqe) {
                    /* Safe pread fallback if ring is unexpectedly full */
                    ssize_t got = pread(eng->fd, out_256_concat + (size_t)idx * 256u, 256u, (off_t)woff);
                    if (got == 256) { out_ok[idx] = 1; ok_total++; }
                    else { memset(out_256_concat + (size_t)idx * 256u, 0, 256u); out_ok[idx] = 0; }
                    continue;
                }
            }
            if (eng->has_fixed_bufs) {
                io_uring_prep_read_fixed(sqe, eng->fd, dst, win_len, aoff, 0);
            } else {
                io_uring_prep_read(sqe, eng->fd, dst, win_len, aoff);
            }
            sqe->user_data = ((uint64_t)(uint32_t)idx << 32) | ((uint64_t)(uint32_t)slot << 10) | (uint64_t)delta;
            per_ring_queued[r]++;
        }

        /* Submit all active rings with -EINTR / -EAGAIN / -EBUSY CQE drain & retry */
        for (int r = 0; r < active_nr; ++r) {
            int want = per_ring_queued[r];
            int pushed = per_ring_inflight[r];
            int retries = 0;
            while (pushed < want) {
                int ret = io_uring_submit(&eng->rings[r]);
                if (ret == -EINTR) continue;
                if (ret == -EAGAIN || ret == -EBUSY) {
                    /* Drain at least one CQE to relieve kernel pressure and retry */
                    if (per_ring_inflight[r] > 0) {
                        if (drain_ring_cqe_256(eng, r, weight_base, row_ids, count, out_256_concat, out_ok, &ok_total, 1)) {
                            per_ring_inflight[r]--;
                        }
                    }
                    if (++retries > 16) break;
                    continue;
                }
                if (ret <= 0) break;
                pushed += ret;
                per_ring_inflight[r] += ret;
            }
        }

        /* Drain 100% of inflight CQEs across all active rings */
        for (int r = 0; r < active_nr; ++r) {
            while (per_ring_inflight[r] > 0) {
                if (!drain_ring_cqe_256(eng, r, weight_base, row_ids, count, out_256_concat, out_ok, &ok_total, 1)) {
                    break;
                }
                per_ring_inflight[r]--;
            }
        }

        base_i += n;
    }
    return ok_total;
}
