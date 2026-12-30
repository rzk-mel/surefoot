/* For test_journal.py: keeps a copy of each file as it was at its last fsync. After a power failure, nothing else is
   sure to be there. Built and loaded with LD_PRELOAD, so that it sits between SQLite and the system. */
#define _GNU_SOURCE
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static pthread_mutex_t one = PTHREAD_MUTEX_INITIALIZER;

/* What was deleted is only gone for sure after the folder was synced. */
static void sweep(const char *path, const char *made) {
    char one[4096], other[4096];
    DIR *folder = opendir(made);
    struct dirent *entry;
    while (folder && (entry = readdir(folder))) {
        snprintf(one, sizeof one, "%s/%s", path, entry->d_name);
        snprintf(other, sizeof other, "%s/%s", made, entry->d_name);
        if (access(one, F_OK)) unlink(other);
    }
    if (folder) closedir(folder);
}

static void keep(int fd) {
    char link[64], path[2048], made[4096], buffer[65536];
    const char *from = getenv("POWER_FROM"), *to = getenv("POWER_TO");
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t size = readlink(link, path, sizeof path - 1);
    if (!from || !to || size < 0) return;
    path[size] = 0;
    if (strncmp(path, from, strlen(from))) return;
    struct stat about;
    if (fstat(fd, &about)) return;
    snprintf(made, sizeof made, "%s%s", to, path + strlen(from));
    if (S_ISDIR(about.st_mode)) {
        pthread_mutex_lock(&one);
        sweep(path, made);
        pthread_mutex_unlock(&one);
    }
    if (!S_ISREG(about.st_mode)) return;
    for (char *p = made + strlen(to) + 1; (p = strchr(p, '/')); p++) {
        *p = 0; mkdir(made, 0700); *p = '/';
    }
    char new[4200];
    snprintf(new, sizeof new, "%s.new", made);
    pthread_mutex_lock(&one);
    int in = open(link, O_RDONLY), out = open(new, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    ssize_t n;
    while ((n = read(in, buffer, sizeof buffer)) > 0) if (write(out, buffer, n) != n) abort();
    close(in); close(out);
    if (rename(new, made)) abort();
    pthread_mutex_unlock(&one);
}

int fsync(int fd) {
    int (*real)(int) = dlsym(RTLD_NEXT, "fsync");
    int done = real(fd);
    keep(fd);
    return done;
}

int fdatasync(int fd) {
    int (*real)(int) = dlsym(RTLD_NEXT, "fdatasync");
    int done = real(fd);
    keep(fd);
    return done;
}
