/* Decoding a cmx (bf16ref BFR8, 32 lanes) archive held in GPU memory straight into GPU memory, so that a model can run
 * from its compressed weights: the archive stays on the GPU and each layer's weights are decoded just before the layer
 * runs (python/cmx_torch.py).  Built into libcmxgpu.so (make CUDA=1 libcmxgpu.so).
 *
 * A group is a set of coded segments of one archive, decoded together into one output buffer.  cmxg_prepare parses
 * them once (it runs the parse kernels and waits for them); cmxg_decode then only launches the decode kernels.
 * Functions return 0, or 1 with a message in msg. */
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct cmxg_group cmxg_group;
/* arc: the archive in GPU memory (alen bytes, and 16 more readable bytes after them); ref: the reference in GPU memory
 * (rlen bytes and 16 more), or NULL.  Both must stay allocated while the group is used.  sw: the archive's sub-stream
 * size in weights (its header, bytes 40..43).  Segment i (kind[i]: 1 coded alone, 2 coded given the reference) has
 * len[i] decoded bytes, written at byte dof[i] of the output; its coded block is ainlen[i] bytes at byte ain[i] of the
 * archive, and its reference range starts at byte roff[i] of ref.  Offsets and lengths must be even. */
int cmxg_prepare(const void *arc, size_t alen, const void *ref, size_t rlen, uint64_t sw, size_t nseg, const int *kind, const uint64_t *len,
                 const uint64_t *dof, const uint64_t *roff, const uint64_t *ain, const uint64_t *ainlen, cmxg_group **group, char *msg, size_t msglen);
/* decodes the group into dst (GPU memory) on stream (a cudaStream_t; NULL for the default stream), without waiting.
 * Not thread-safe. */
int cmxg_decode(cmxg_group *group, void *dst, void *stream, char *msg, size_t msglen);
/* the same, reading the archive's bytes at arc instead of where cmxg_prepare found them: the same bytes, copied there
 * since (a fine-tune moved out of GPU memory and back, at another address); NULL: where they were.  The tables the
 * parse kernels wrote stay in the group's own GPU memory. */
int cmxg_decode_from(cmxg_group *group, const void *arc, void *dst, void *stream, char *msg, size_t msglen);
/* waits for the GPU and returns the error bits of the group's decodes so far: 0 when every one was good */
unsigned cmxg_errors(cmxg_group *group);
void cmxg_free(cmxg_group *group);
/* Integrity checks on the host, as cmx d makes them (bf16ref.c): the check stored in segment record i of an archive
 * (seg_check: four interleaved CRC32C chains) of n ranges of host memory, range i being len[i] bytes at base + off[i],
 * written to out[i] (computed in parallel); and the fingerprint of a reference of len bytes (bf16ref.c
 * ref_fingerprint), from the bytes it samples gathered in order: its first min(len, 1 MiB) bytes, then (if len is
 * larger) its last min(len - 1 MiB, 1 MiB) bytes, then (if len > 4096) 256 blocks of 4096 bytes, block k at offset
 * (len - 4096) / 255 * k; gathered_len must be their total. */
void cmxg_seg_checks(const void *base, size_t n, const uint64_t *off, const uint64_t *len, uint64_t *out);
int cmxg_ref_fingerprint(const void *gathered, size_t gathered_len, uint64_t len, uint64_t *fp);
#ifdef __cplusplus
}
#endif
