/*
 * mt_common.h — shared helpers for the MalTwin behaviour emulators.
 *
 * SAFETY: every emulator in this folder is a harmless program written by the
 * MalTwin team. It contains no exploit, no self-propagation, no persistence
 * and no destructive payload. It only reproduces the *network behaviour* of
 * IoT malware (scanning, command-and-control beacons, payload downloads,
 * Modbus write floods) so the Digital Twin can be evaluated without live
 * malware.
 *
 * Every connection goes through mt_allowed(), which refuses any address
 * outside the twin subnet (172.30.0.0/24 by default). Running an emulator
 * outside the twin therefore sends nothing anywhere else.
 */
#ifndef MT_COMMON_H
#define MT_COMMON_H

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define MT_SUBNET   "172.30.0.0"
#define MT_MASK     0xFFFFFF00u   /* /24 */

static inline int mt_allowed(const char *ip) {
    struct in_addr a, net;
    if (inet_pton(AF_INET, ip, &a) != 1) return 0;
    inet_pton(AF_INET, MT_SUBNET, &net);
    return (ntohl(a.s_addr) & MT_MASK) == (ntohl(net.s_addr) & MT_MASK);
}

static inline double mt_now(void) {
    struct timeval tv; gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

static inline void mt_sleep_ms(long ms) {
    struct timespec ts = { ms / 1000, (ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

static inline int mt_env_int(const char *name, int dflt) {
    const char *v = getenv(name);
    return (v && *v) ? atoi(v) : dflt;
}

static inline const char *mt_env_str(const char *name, const char *dflt) {
    const char *v = getenv(name);
    return (v && *v) ? v : dflt;
}

/* Non-blocking TCP connect with a timeout. Returns a connected fd, or -1. */
static inline int mt_connect(const char *ip, int port, int timeout_ms) {
    if (!mt_allowed(ip)) {
        fprintf(stderr, "refused: %s is outside the twin subnet\n", ip);
        return -1;
    }
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    struct sockaddr_in sa; memset(&sa, 0, sizeof sa);
    sa.sin_family = AF_INET; sa.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, ip, &sa.sin_addr);
    int r = connect(fd, (struct sockaddr *)&sa, sizeof sa);
    if (r < 0 && errno != EINPROGRESS) { close(fd); return -1; }
    if (r < 0) {
        fd_set w; FD_ZERO(&w); FD_SET(fd, &w);
        struct timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
        if (select(fd + 1, NULL, &w, NULL, &tv) <= 0) { close(fd); return -1; }
        int err = 0; socklen_t len = sizeof err;
        getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len);
        if (err) { close(fd); return -1; }
    }
    fcntl(fd, F_SETFL, fl);
    struct timeval rt = { 2, 0 };
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt);
    return fd;
}

/* Modbus/TCP "write single register" (function 0x06) request. */
static inline int mt_modbus_write(int fd, uint16_t tid, uint16_t reg, uint16_t val) {
    unsigned char p[12] = {
        tid >> 8, tid & 0xFF, 0, 0, 0, 6, 1, 0x06,
        reg >> 8, reg & 0xFF, val >> 8, val & 0xFF };
    if (send(fd, p, sizeof p, 0) != (ssize_t)sizeof p) return -1;
    unsigned char resp[64];
    return (int)recv(fd, resp, sizeof resp, 0);
}

/* Modbus/TCP "read holding registers" (function 0x03) request. */
static inline int mt_modbus_read(int fd, uint16_t tid, uint16_t reg, uint16_t n) {
    unsigned char p[12] = {
        tid >> 8, tid & 0xFF, 0, 0, 0, 6, 1, 0x03,
        reg >> 8, reg & 0xFF, n >> 8, n & 0xFF };
    if (send(fd, p, sizeof p, 0) != (ssize_t)sizeof p) return -1;
    unsigned char resp[260];
    return (int)recv(fd, resp, sizeof resp, 0);
}

#endif
