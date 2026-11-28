// Aggregate only. No pathname, PID, stack, or individual access leaves the kernel.
#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include "counters.h"

#pragma clang attribute push (__attribute__((preserve_access_index)), apply_to = record)
struct super_block { unsigned int s_dev; };
struct inode { unsigned long i_ino; struct super_block *i_sb; };
struct file { struct inode *f_inode; };
struct vm_area_struct { struct file *vm_file; };
struct vm_fault { struct vm_area_struct *vma; };
struct block_device { unsigned int bd_dev; };
struct bvec_iter { unsigned long bi_sector; unsigned int bi_size; };
struct bio { struct block_device *bi_bdev; unsigned int bi_opf; struct bvec_iter bi_iter; };
#pragma clang attribute pop

const volatile struct target target;
struct {
    __uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
    __uint(max_entries, 1);
    __type(key, unsigned int);
    __type(value, struct counts);
} totals SEC(".maps");

SEC("fentry/submit_bio")
int BPF_PROG(on_read, struct bio *bio)
{
    if ((bio->bi_opf & 255) != 0 || bio->bi_bdev->bd_dev != target.dev)
        return 0; // REQ_OP_READ, at the filesystem device, before DM remapping
    unsigned long long start = bio->bi_iter.bi_sector;
    unsigned long long end = start + (bio->bi_iter.bi_size >> 9), sectors = 0;
    for (unsigned int i = 0; i < MAX_EXTENTS; i++) {
        if (i >= target.nr) break;
        unsigned long long lo = target.ranges[i].start, hi = target.ranges[i].end;
        if (hi <= start || lo >= end) continue;
        sectors += (hi < end ? hi : end) - (lo > start ? lo : start);
    }
    if (sectors) {
        unsigned int key = 0;
        struct counts *c = bpf_map_lookup_elem(&totals, &key);
        if (c) { __sync_fetch_and_add(&c->bios, 1); __sync_fetch_and_add(&c->bytes, sectors << 9); }
    }
    return 0;
}

SEC("fexit/filemap_fault")
int BPF_PROG(on_fault, struct vm_fault *vmf, unsigned int ret)
{
    if (!(ret & 4)) return 0; // VM_FAULT_MAJOR; not the count of all mmap reads
    struct inode *ino = vmf->vma->vm_file->f_inode;
    if (ino->i_ino == target.ino && ino->i_sb->s_dev == target.dev) {
        unsigned int key = 0;
        struct counts *c = bpf_map_lookup_elem(&totals, &key);
        if (c) __sync_fetch_and_add(&c->major, 1);
    }
    return 0;
}
char LICENSE[] SEC("license") = "GPL";
