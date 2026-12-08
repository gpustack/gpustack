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
    // The private volume is read-only in the runner. Linux requires write
    // permission on a Unix socket to connect, including for arbitrary runner UIDs.
    if ((unlink(path) < 0 && errno != ENOENT) ||
        bind(server, (struct sockaddr *)&address, sizeof(address)) < 0 ||
        chmod(path, 0666) < 0 || listen(server, 32) < 0) {
        close(server);
        return -1;
    }
    return server;
}

static int reply_to_client(int server) {
    int client = accept4(server, NULL, NULL, SOCK_CLOEXEC);
    if (client < 0) {
        return (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK ||
                errno == ECONNABORTED) ? 0 : -1;
    }
    struct ucred credentials;
    socklen_t length = sizeof(credentials);
    if (getsockopt(client, SOL_SOCKET, SO_PEERCRED, &credentials, &length) == 0 &&
        length == sizeof(credentials) && credentials.pid > 0) {
        int32_t pid = credentials.pid;
        const struct timeval timeout = {.tv_usec = 100000};
        if (setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) == 0) {
            ssize_t sent;
            do {
                sent = send(client, &pid, sizeof(pid), MSG_NOSIGNAL);
            } while (sent < 0 && errno == EINTR);
            // A disconnected client has already abandoned its lookup.
            if (sent < 0 && errno != EPIPE && errno != ECONNRESET) {
                perror("Docker GPU host PID broker could not reply");
            }
        }
    }
    close(client);
    return 0;
}

#ifdef GPUSTACK_HOSTPID_TEST
#include <assert.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>

static void interrupt_receive(int signal_number) {
    (void)signal_number;
}

int main(void) {
    char directory[] = "/tmp/gpustack-hostpid-test.XXXXXX";
    assert(mkdtemp(directory));
    char path[sizeof(directory) + 10];
    snprintf(path, sizeof(path), "%s/pid.sock", directory);
    int server = listen_for_clients(path);
    assert(server >= 0);
    int flags = fcntl(server, F_GETFL);
    assert(flags >= 0 && fcntl(server, F_SETFL, flags | O_NONBLOCK) == 0);
    assert(reply_to_client(server) == 0);
    assert(fcntl(server, F_SETFL, flags) == 0);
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
    // A restarted broker leaves its old socket name until the new listener binds.
    pid_t delayed = fork();
    assert(delayed >= 0);
    if (delayed == 0) {
        _exit(gpustack_host_pid(path) == getpid() ? 0 : 1);
    }
    usleep(150000);
    server = listen_for_clients(path);
    assert(server >= 0);
    struct pollfd pending = {.fd = server, .events = POLLIN};
    assert(poll(&pending, 1, 5000) == 1);
    assert(reply_to_client(server) == 0);
    int status;
    assert(waitpid(delayed, &status, 0) == delayed);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    // Interrupt a client's receive while it waits for the broker's reply.
    pid_t interrupted = fork();
    assert(interrupted >= 0);
    if (interrupted == 0) {
        struct sigaction action = {.sa_handler = interrupt_receive};
        sigemptyset(&action.sa_mask);
        assert(sigaction(SIGUSR1, &action, NULL) == 0);
        _exit(gpustack_host_pid(path) == getpid() ? 0 : 1);
    }
    int peer = accept(server, NULL, NULL);
    assert(peer >= 0);
    usleep(50000);
    assert(kill(interrupted, SIGUSR1) == 0);
    usleep(50000);
    int32_t expected = interrupted;
    assert(send(peer, &expected, sizeof(expected), MSG_NOSIGNAL) == sizeof(expected));
    close(peer);
    assert(waitpid(interrupted, &status, 0) == interrupted);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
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
