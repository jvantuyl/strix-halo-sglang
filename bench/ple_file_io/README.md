# Measure storage reads behind a file-backed PLE-like mmap

This Linux diagnostic tests page-cache observability, **not** the application's PLE row-hotset hit rate. Only the observer runs with elevated privileges. The workload uses its own files; it never opens the production model, writes to sysctls, clears system caches, or attaches to a server process.

## Reproduce

Requires a C compiler, Clang with the BPF target, Linux UAPI headers, libbpf development headers/library, BTF, tracing privileges and Python 3.11+. Tested on Debian amd64 and block-backed XFS on LVM. Build in a private directory, inspect the sources before running the observer as root, and use a scratch path on the filesystem of interest. The runner creates and unlinks its own two test files, each `--mib` in size. It refuses to overwrite a results file.

```sh
src=/home/llm/strix-halo-sglang/bench/ple_file_io
build=$(mktemp -d /home/llm/scratch/ple-io-test.XXXXXX)
scratch=$(mktemp -d /opt/llm/ple-io-sandbox.XXXXXX)
clang -O2 -g -target bpf -I/usr/include/x86_64-linux-gnu \
  -Wall -Werror -c "$src/trace.bpf.c" -o "$build/trace.bpf.o"
cc -O2 -Wall -Wextra -Werror "$src/observer.c" -lbpf -o "$build/observer"
cc -O2 -Wall -Wextra -Werror "$src/gather.c" -o "$build/gather"
taskset -c 11 python3 "$src/run.py" --build "$build" --scratch "$scratch" \
  --out "$build/paired.jsonl" --pairs 20 --mib 64
rmdir "$scratch"
```

Choose an available CPU on other hosts. `sudo -n` is used only to run the compiled observer. No daemon, pinned BPF object, package service or persistent probe is created. The observer holds a read-only FD and checks that the extent map hasn't changed when it exits. Its line protocol is `READY <extent_count>` on attachment, `read` to snapshot cumulative `bios bytes major`, `quit` or EOF to detach.

## What the counters mean

- `bios`, `bytes`: read BIOs submitted by the filesystem and bytes overlapping the target's FIEMAP extents at `fentry/submit_bio`, **before** device-mapper remapping. Count any submitting thread, including readahead. Count an overlapping BIO once; clip bytes to the union of target extents. This counts storage reads submitted, not SSD completions, physical NAND traffic, or unrelated metadata I/O.
- `major`: `filemap_fault` calls returning `VM_FAULT_MAJOR` for the same filesystem device and inode. This measures demand-side fault activity; it does not count every application load. Multiple row accesses can use the same page. Readahead can fetch many pages on one fault. Resident, already mapped reads generally enter neither probe.
- Counters are per CPU. Only totals are read, once per second while attached and at measurement boundaries; no event stream, paths, row IDs or prompt contents are logged. The kernel hooks are global with early filters, **not free for other processes**. The unrelated-file case measures that distinction.

This experiment deliberately rejects sparse, shared, unwritten, unaligned or incompletely mapped files, including more than 64 extents. The file must remain immutable and have a stable local block mapping; a snapshot while it is being rewritten is not a supported use. It does not cover DAX, NFS or arbitrary multi-device filesystems.

## Ground truth and overhead

The runner independently writes two byte-identical files, interleaving allocation to exercise multiple extents. Every timed case is a fresh unprivileged process. It drops **only that test file's clean pages** with `POSIX_FADV_DONTNEED`, preloads an exact fraction, and checks actual page residency with `mincore` before starting the timer. Both copies receive the same seeded page order and 160-byte reads; pairs must have equal checksums. All timings are unprofiled wall and process CPU time from inside the gather loop, excluding setup, cache preparation and attachment. Observer setup is timed separately.

- Random accesses touch each page once with readahead disabled. **Only in this controlled case** can `1 − major_faults / page_touches` be interpreted as the initial page-cache hit fraction. The harness also checks independent process `ru_majflt` and `/proc/self/io` `read_bytes` against the known number of initially absent pages.
- `warm` uses a fresh mapping over resident pages; `mapped-repeat` prefaults the mapping and makes 256 passes. Both must read zero storage bytes.
- `readahead` starts cold and scans sequentially with readahead enabled. Validate the **byte total** against known file size; do not expect one fault per page or one BIO per fault.
- `unrelated-cold` reads the other file with the hooks active. The reader must account for the full cold read while **all three target counters stay zero**.
- The uninstrumented arm has neither BPF program attached. Case order is shuffled per pair. The attached/detached order alternates each pair; the traced copy swaps every two pairs. Report the median **paired** elapsed-time change, its pair-bootstrap interval, and the observed extremes, not the ratio of two independently chosen best runs. On a shared host this is an experiment-specific uncertainty estimate, not a universal overhead bound.

For production interpretation, use the existing application row-hit counter for the lookup denominator; compare storage bytes/s and major faults/s over the same window. A ratio of BIOs or major faults to arbitrary row lookups is **not** a general page-cache hit rate.
