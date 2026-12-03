#define _GNU_SOURCE
#include "docker-slice-hostpid.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

static int listen_for_clients(const char *path) {
    struct sockaddr_un address = {.sun_family = AF_UNIX};
    if (strlen(path) >= sizeof(address.sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    strcpy(address.sun_path, path);
    int server = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (server < 0) {
        return -1;
    }
    if ((unlink(path) < 0 && errno != ENOENT) ||
        bind(server, (struct sockaddr *)&address, sizeof(address)) < 0 ||
        chmod(path, 0666) < 0 || listen(server, 32) < 0) {
        close(server);
        return -1;
    }
    return server;
}

static int reply_to_client(int server) {
    int client = accept4(server, NULL, NULL, SOCK_CLOEXEC | SOCK_NONBLOCK);
    if (client < 0) {
        return errno == EINTR ? 0 : -1;
    }
    struct ucred credentials;
    socklen_t length = sizeof(credentials);
    if (getsockopt(client, SOL_SOCKET, SO_PEERCRED, &credentials, &length) == 0 &&
        length == sizeof(credentials) && credentials.pid > 0) {
        int32_t pid = credentials.pid;
        send(client, &pid, sizeof(pid), MSG_NOSIGNAL);
    }
    close(client);
    return 0;
}

#ifdef GPUSTACK_HOSTPID_TEST
#include <assert.h>
#include <sys/wait.h>

int main(void) {
    char directory[] = "/tmp/gpustack-hostpid-test.XXXXXX";
    assert(mkdtemp(directory));
    char path[sizeof(directory) + 10];
    snprintf(path, sizeof(path), "%s/pid.sock", directory);
    int server = listen_for_clients(path);
    assert(server >= 0);
    pid_t children[4];
    for (int index = 0; index < 4; ++index) {
        children[index] = fork();
        assert(children[index] >= 0);
        if (children[index] == 0) {
            close(server);
            _exit(gpustack_host_pid(path) == getpid() ? 0 : 1);
        }
    }
    for (int index = 0; index < 4; ++index) {
        assert(reply_to_client(server) == 0);
    }
    for (int index = 0; index < 4; ++index) {
        int status;
        assert(waitpid(children[index], &status, 0) == children[index]);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    close(server);
    assert(unlink(path) == 0);
    assert(rmdir(directory) == 0);
    assert(gpustack_host_pid(path) < 0);
    return 0;
}
#else
int main(void) {
    int server = listen_for_clients(GPUSTACK_HOSTPID_SOCKET);
    if (server < 0) {
        perror("Docker GPU host PID broker could not listen");
        return EXIT_FAILURE;
    }
    while (reply_to_client(server) == 0) {
    }
    perror("Docker GPU host PID broker could not accept a connection");
    close(server);
    return EXIT_FAILURE;
}
#endif
