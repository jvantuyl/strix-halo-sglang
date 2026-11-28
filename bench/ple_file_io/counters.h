#define MAX_EXTENTS 64
struct sectors { unsigned long long start, end; };
struct target {
    unsigned long long ino;
    unsigned int dev, nr;
    struct sectors ranges[MAX_EXTENTS];
};
struct counts { unsigned long long bios, bytes, major; };
