// membw: read bandwidth of N threads over large arrays (GB/s), to calibrate the dual-channel emulation (resctrl MBA).
//   gcc -O2 -pthread membw.c -o membw && ./membw 15 [seconds]
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static size_t BYTES = (size_t) 1 << 30;
static double secs = 3.0;
static volatile int go = 0;
typedef struct { int cpu; double gb; uint64_t sink; } Job;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static void* run(void* p) {
    Job* j = (Job*) p;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(j->cpu, &s);
    pthread_setaffinity_np(pthread_self(), sizeof s, &s);
    uint64_t* a = (uint64_t*) aligned_alloc(4096, BYTES);
    memset(a, 1, BYTES);
    while (!go) sched_yield();
    const double t0 = now();
    uint64_t sum = 0, n = 0;
    while (now() - t0 < secs) {
        for (size_t i = 0; i < BYTES / 8; i += 8) sum += a[i] + a[i + 1] + a[i + 2] + a[i + 3] + a[i + 4] + a[i + 5] + a[i + 6] + a[i + 7];
        ++n;
    }
    j->gb = (double) n * BYTES / 1e9 / (now() - t0);
    j->sink = sum;
    free(a);
    return NULL;
}

int main(int argc, char** argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 15;
    if (argc > 2) secs = atof(argv[2]);
    pthread_t th[64]; Job jobs[64];
    for (int i = 0; i < n; ++i) { jobs[i].cpu = 1 + i; pthread_create(&th[i], NULL, run, &jobs[i]); }
    struct timespec w = {2, 0}; nanosleep(&w, NULL);
    go = 1;
    double tot = 0;
    for (int i = 0; i < n; ++i) { pthread_join(th[i], NULL); tot += jobs[i].gb; }
    printf("%d threads on CPUs 1..%d: %.1f GB/s read\n", n, n, tot);
    return 0;
}
