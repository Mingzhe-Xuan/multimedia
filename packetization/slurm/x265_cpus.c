/* The bundled x265 build 75 reads host CPU counts even under a Slurm allocation.
   Bound just its thread-pool sizing. Keep every other sysconf result unchanged. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if !defined(X265_CPUS) || X265_CPUS < 1 || X265_CPUS > 4
#error "Expected a task-private limit between 1 and 4"
#endif

long sysconf(int name)
{
    long (*system_query)(int) = dlsym(RTLD_NEXT, "sysconf");
    if (!system_query)
        abort();
    long count = system_query(name);
    if ((name == _SC_NPROCESSORS_ONLN || name == _SC_NPROCESSORS_CONF) && count > X265_CPUS) {
        Dl_info info;
        if (dladdr(__builtin_return_address(0), &info) && info.dli_fname) {
            const char *slash = strrchr(info.dli_fname, '/');
            if (!strcmp(slash ? slash + 1 : info.dli_fname, "libx265.so.75")) {
                static atomic_flag reported = ATOMIC_FLAG_INIT;
                if (!atomic_flag_test_and_set(&reported))
                    fprintf(stderr, "BPG x265 build 75 CPU cap %ld -> %d\n", count, X265_CPUS);
                return X265_CPUS;
            }
        }
    }
    return count;
}
