// Unprivileged worker. All setup and residency sampling are outside the timed loop.
#define _GNU_SOURCE
#include <err.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static uint32_t rnd(uint32_t *s) { *s ^= *s<<13; *s ^= *s>>17; *s ^= *s<<5; return *s; }
static double now(clockid_t id) { struct timespec t; if(clock_gettime(id,&t)) err(1,"clock"); return t.tv_sec+t.tv_nsec*1e-9; }
static unsigned long long io_bytes(void) {
    FILE *f=fopen("/proc/self/io","r"); if(!f) err(1,"proc io");
    char line[100]; unsigned long long n;
    while(fgets(line,sizeof(line),f)) if(sscanf(line,"read_bytes: %llu",&n)==1) { fclose(f); return n; }
    errx(1,"missing read_bytes");
}
int main(int argc, char **argv) {
    if(argc!=5) errx(1,"usage: gather file warm_percent random|repeat|seq seed");
    unsigned page=getpagesize(), percent=atoi(argv[2]);
    uint32_t seed=strtoul(argv[4],NULL,10);
    int seq=!strcmp(argv[3],"seq"), repeat=!strcmp(argv[3],"repeat");
    int fd=open(argv[1],O_RDONLY); struct stat st;
    if(fd<0 || fstat(fd,&st)) err(1,"open/stat");
    if(!seed || percent>100 || st.st_size%page || st.st_size<=0 || st.st_size/page>UINT32_MAX ||
       (repeat && percent!=100)) errx(1,"invalid workload");
    size_t size=st.st_size, n=size/page, warm=n*percent/100;
    uint32_t *order=malloc(n*sizeof(*order)); unsigned char *res=malloc(n);
    if(!order || !res) err(1,"alloc");
    for(size_t i=0;i<n;i++) order[i]=i;
    if(!seq) for(size_t i=n-1;i;i--) {
        size_t j=rnd(&seed)%(i+1); uint32_t tmp=order[i]; order[i]=order[j]; order[j]=tmp;
    }
    if(posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED) || posix_fadvise(fd,0,0,POSIX_FADV_RANDOM))
        errx(1,"per-file fadvise failed");
    char buf[65536];
    for(size_t off=0;off<warm*page;) {
        size_t len=warm*page-off; if(len>sizeof(buf)) len=sizeof(buf);
        if(pread(fd,buf,len,off)!=(ssize_t)len) err(1,"prewarm");
        off+=len;
    }
    if(seq && posix_fadvise(fd,0,0,POSIX_FADV_NORMAL)) errx(1,"normal fadvise");
    unsigned char *data=mmap(NULL,size,PROT_READ,MAP_SHARED,fd,0);
    if(data==MAP_FAILED || madvise(data,size,seq?MADV_SEQUENTIAL:MADV_RANDOM)) err(1,"mmap/madvise");
    unsigned rounds=repeat?256:1;
    if(repeat && madvise(data,size,MADV_POPULATE_READ)) err(1,"prefault");
    if(mincore(data,size,res)) err(1,"mincore");
    size_t resident=0; for(size_t i=0;i<n;i++) resident+=res[i]&1;
    if(resident!=warm) errx(1,"expected %zu pre-resident pages, found %zu",warm,resident);
    puts("READY"); fflush(stdout); if(getchar()!='g') errx(1,"missing go");
    struct rusage before,after;
    unsigned long long bytes=io_bytes(), sum=0;
    getrusage(RUSAGE_SELF,&before);
    double cpu=now(CLOCK_PROCESS_CPUTIME_ID),start=now(CLOCK_MONOTONIC_RAW);
    for(unsigned r=0;r<rounds;r++) for(size_t i=0;i<n;i++) {
        size_t pg=order[i];
        // A 160-byte embedding-sized read entirely within each selected page.
        const uint64_t *row=(const uint64_t *)(data+pg*page+((pg+r)%((page-160)/32+1))*32);
        for(unsigned k=0;k<160/sizeof(*row);k++) sum+=row[k];
    }
    double wall=now(CLOCK_MONOTONIC_RAW)-start; cpu=now(CLOCK_PROCESS_CPUTIME_ID)-cpu;
    getrusage(RUSAGE_SELF,&after);
    printf("{\"wall\":%.9f,\"cpu\":%.9f,\"read_bytes\":%llu,\"majflt\":%ld,\"pages\":%zu,"
           "\"resident\":%zu,\"accesses\":%zu,\"checksum\":\"%llu\"}\n",
           wall,cpu,io_bytes()-bytes,after.ru_majflt-before.ru_majflt,n,resident,n*rounds,sum);
    munmap(data,size); close(fd); free(order); free(res);
}
