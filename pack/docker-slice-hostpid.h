/* Shared protocol for the Docker slice PID broker and HAMi client. */
#ifndef GPUSTACK_DOCKER_SLICE_HOSTPID_H
#define GPUSTACK_DOCKER_SLICE_HOSTPID_H

#include <errno.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define GPUSTACK_HOSTPID_SOCKET "/run/gpustack-slice-hostpid/ipc/pid.sock"

static inline int32_t gpustack_host_pid(const char *path) {
    struct sockaddr_un address = {.sun_family = AF_UNIX};
    if (strlen(path) >= sizeof(address.sun_path)) {
        return -1;
    }
    strcpy(address.sun_path, path);
    int client;
    const struct timeval timeout = {.tv_sec = 5};
    const struct timespec interval = {.tv_nsec = 50000000};
    for (int attempt = 0; ; ++attempt) {
        client = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (client < 0) {
            return -1;
        }
        if (setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) < 0 ||
            setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) < 0) {
            close(client);
            return -1;
        }
        if (connect(client, (struct sockaddr *)&address, sizeof(address)) == 0) {
            break;
        }
        int error = errno;
        close(client);
        if (attempt >= 99 ||
            (error != ENOENT && error != ECONNREFUSED && error != EINTR)) {
            return -1;
        }
        nanosleep(&interval, NULL);
    }
    int32_t pid = -1;
    ssize_t received;
    do {
        received = recv(client, &pid, sizeof(pid), MSG_TRUNC);
    } while (received < 0 && errno == EINTR);
    close(client);
    return received == (ssize_t)sizeof(pid) && pid > 0 ? pid : -1;
}

#endif
