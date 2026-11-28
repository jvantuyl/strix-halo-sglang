// Linux/libbpf. Hold a read-only FD for the entire observation.
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <err.h>
#include <fcntl.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include "counters.h"

static void identify(int fd, struct target *t)
{
    struct stat st;
    if (fstat(fd, &st)) err(1, "fstat");
    if (!S_ISREG(st.st_mode) || !st.st_size || st.st_size % 512)
        errx(1, "need an immutable, sector-aligned regular file");
    t->ino = st.st_ino;
    t->dev = (major(st.st_dev) << 20) | minor(st.st_dev);
    struct fiemap *m = calloc(1, sizeof(*m) + MAX_EXTENTS*sizeof(struct fiemap_extent));
    if (!m) err(1, "calloc");
    m->fm_length = FIEMAP_MAX_OFFSET;
    m->fm_extent_count = MAX_EXTENTS;
    if (ioctl(fd, FS_IOC_FIEMAP, m)) err(1, "FIEMAP");
    unsigned long long pos = 0;
    for (unsigned i=0; i<m->fm_mapped_extents; i++) {
        struct fiemap_extent *e = &m->fm_extents[i];
        if ((e->fe_flags & ~FIEMAP_EXTENT_LAST) || e->fe_logical != pos ||
            (e->fe_physical | e->fe_length) % 512)
            errx(1, "unsupported sparse, shared, unwritten, or non-aligned extent");
        t->ranges[i].start = e->fe_physical / 512;
        t->ranges[i].end = t->ranges[i].start + e->fe_length / 512;
        pos += e->fe_length;
    }
    t->nr = m->fm_mapped_extents;
    if (!t->nr || !(m->fm_extents[t->nr-1].fe_flags & FIEMAP_EXTENT_LAST) ||
        pos != (unsigned long long)st.st_size)
        errx(1, "incomplete FIEMAP: unsupported layout or more than %d extents", MAX_EXTENTS);
    free(m);
}

int main(int argc, char **argv)
{
    if (argc != 3) errx(1,"usage: observer trace.bpf.o file");
    int fd = open(argv[2], O_RDONLY | O_NOFOLLOW);
    if (fd < 0) err(1, "open");
    struct target target = {0};
    identify(fd, &target);
    struct bpf_object *obj = bpf_object__open_file(argv[1], NULL);
    if (!obj) err(1, "open BPF object");
    struct bpf_map *config = bpf_object__find_map_by_name(obj, ".rodata");
    if (!config || bpf_map__set_initial_value(config, &target, sizeof(target)) ||
        bpf_object__load(obj)) errx(1, "load BPF programs/config");
    struct bpf_program *prog;
    struct bpf_link *links[2]; unsigned n = 0;
    bpf_object__for_each_program(prog, obj) {
        if (n==2 || !(links[n]=bpf_program__attach(prog))) err(1,"attach");
        n++;
    }
    if (n!=2) errx(1, "expected both hooks");
    int cpus = libbpf_num_possible_cpus();
    if (cpus <= 0) errx(1, "CPU count");
    struct counts *values = calloc(cpus, sizeof(*values));
    if (!values) err(1,"calloc");
    int map = bpf_object__find_map_fd_by_name(obj, "totals");
    printf("READY %u\n", target.nr); fflush(stdout);
    char line[16];
    while (fgets(line, sizeof(line), stdin)) {
        if (!strcmp(line, "quit\n")) break;
        if (strcmp(line, "read\n")) errx(1, "expected read or quit");
        unsigned key = 0;
        if (bpf_map_lookup_elem(map,&key,values)) err(1,"BPF counters");
        struct counts c = {0};
        for (int i=0; i<cpus; i++) { c.bios+=values[i].bios; c.bytes+=values[i].bytes; c.major+=values[i].major; }
        printf("%llu %llu %llu\n",c.bios,c.bytes,c.major); fflush(stdout);
    }
    while(n) bpf_link__destroy(links[--n]);
    bpf_object__close(obj);
    struct target after = {0};
    identify(fd, &after);
    if (memcmp(&after,&target,sizeof(target))) errx(1, "extents changed; discard measurement");
    free(values); close(fd);
}
