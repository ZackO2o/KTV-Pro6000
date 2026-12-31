#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KtvEngramUring KtvEngramUring;

/* Create 4-ring O_DIRECT io_uring reader with registered fixed buffers for Engram tables. */
KtvEngramUring* ktv_engram_uring_open(const char* file_path, int num_rings, int qd, size_t max_batch_bytes);
void ktv_engram_uring_close(KtvEngramUring* eng);

/* Submit a batch of aligned O_DIRECT reads and completely drain every submitted CQE.
 * Returns number of bytes read on success, or negative errno on error. */
int64_t ktv_engram_uring_read_batch(
    KtvEngramUring* eng,
    const uint64_t* file_offsets,
    uint32_t read_len_aligned,
    int count,
    uint8_t* out_concat
);

/* KTV v6.0 Zero-Thread-Spawn QD=256 O_DIRECT + READ_FIXED 256-byte Engram row batch reader.
 * Handles arbitrary 64B-aligned weight_base via 512B-aligned 1024B window reads into fixed buffers,
 * slicing exact 256B rows into out_256_concat[i*256..+256] and setting out_ok[i] = 1/0. */
int ktv_engram_uring_read_rows_256(
    KtvEngramUring* eng,
    uint64_t weight_base,
    const uint64_t* row_ids,
    int count,
    uint8_t* out_256_concat,
    uint8_t* out_ok
);

#ifdef __cplusplus
}
#endif
