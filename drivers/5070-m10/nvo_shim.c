// nvo_shim.c - LD_PRELOAD helper for the side-by-side open NVIDIA modules ("nvidiao", character major 196).
// The NVIDIA userspace libraries insist that /dev/nvidiactl and /dev/nvidiaN have major 195 (they stat the node and
// otherwise try to recreate it). Inside the nvo-run.sh namespace those paths are the open module's nodes (major 196),
// so this shim reports major 195 for them in stat results. Nothing else is changed.
//   gcc -O2 -shared -fPIC -o libnvo_shim.so nvo_shim.c -ldl
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/types.h>

#define NVO_MAJOR 196
#define NV_MAJOR 195

static void fix(struct stat* st) {
    if (st && S_ISCHR(st->st_mode) && major(st->st_rdev) == NVO_MAJOR) st->st_rdev = makedev(NV_MAJOR, minor(st->st_rdev));
}

int stat(const char* path, struct stat* st) {
    static int (*real)(const char*, struct stat*);
    if (!real) real = dlsym(RTLD_NEXT, "stat");
    int r = real(path, st);
    if (r == 0) fix(st);
    return r;
}

int lstat(const char* path, struct stat* st) {
    static int (*real)(const char*, struct stat*);
    if (!real) real = dlsym(RTLD_NEXT, "lstat");
    int r = real(path, st);
    if (r == 0) fix(st);
    return r;
}

int fstat(int fd, struct stat* st) {
    static int (*real)(int, struct stat*);
    if (!real) real = dlsym(RTLD_NEXT, "fstat");
    int r = real(fd, st);
    if (r == 0) fix(st);
    return r;
}

int fstatat(int dirfd, const char* path, struct stat* st, int flags) {
    static int (*real)(int, const char*, struct stat*, int);
    if (!real) real = dlsym(RTLD_NEXT, "fstatat");
    int r = real(dirfd, path, st, flags);
    if (r == 0) fix(st);
    return r;
}

int stat64(const char* path, struct stat64* st) {
    static int (*real)(const char*, struct stat64*);
    if (!real) real = dlsym(RTLD_NEXT, "stat64");
    int r = real(path, st);
    if (r == 0) fix((struct stat*) st);
    return r;
}

int fstat64(int fd, struct stat64* st) {
    static int (*real)(int, struct stat64*);
    if (!real) real = dlsym(RTLD_NEXT, "fstat64");
    int r = real(fd, st);
    if (r == 0) fix((struct stat*) st);
    return r;
}

// Libraries built against an old glibc (the NVIDIA ones) call the versioned entry points instead.
int __xstat(int ver, const char* path, struct stat* st) {
    static int (*real)(int, const char*, struct stat*);
    if (!real) real = dlsym(RTLD_NEXT, "__xstat");
    int r = real(ver, path, st);
    if (r == 0) fix(st);
    return r;
}

int __lxstat(int ver, const char* path, struct stat* st) {
    static int (*real)(int, const char*, struct stat*);
    if (!real) real = dlsym(RTLD_NEXT, "__lxstat");
    int r = real(ver, path, st);
    if (r == 0) fix(st);
    return r;
}

int __fxstat(int ver, int fd, struct stat* st) {
    static int (*real)(int, int, struct stat*);
    if (!real) real = dlsym(RTLD_NEXT, "__fxstat");
    int r = real(ver, fd, st);
    if (r == 0) fix(st);
    return r;
}

int __xstat64(int ver, const char* path, struct stat64* st) {
    static int (*real)(int, const char*, struct stat64*);
    if (!real) real = dlsym(RTLD_NEXT, "__xstat64");
    int r = real(ver, path, st);
    if (r == 0) fix((struct stat*) st);
    return r;
}

int __fxstat64(int ver, int fd, struct stat64* st) {
    static int (*real)(int, int, struct stat64*);
    if (!real) real = dlsym(RTLD_NEXT, "__fxstat64");
    int r = real(ver, fd, st);
    if (r == 0) fix((struct stat*) st);
    return r;
}
