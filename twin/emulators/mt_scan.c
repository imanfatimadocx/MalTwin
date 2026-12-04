/* mt_scan — horizontal Telnet scan of the twin subnet, the first stage of a
 * Mirai-style botnet: opens connections to random addresses in batches,
 * closes them at once, never logs in or sends a payload. Twin subnet only
 * (see mt_common.h). */
#include "mt_common.h"

#define BATCH 24

int main(void) {
    int duration = mt_env_int("MT_DURATION", 30);
    int pause_ms = mt_env_int("MT_PAUSE_MS", 150);
    const int ports[] = {23, 23, 23, 2323, 22, 80};
    double end = mt_now() + duration;
    srand((unsigned)time(NULL) ^ (unsigned)getpid());
    long probes = 0, open_ = 0;
    while (mt_now() < end) {
        int fds[BATCH]; int n = 0;
        for (int i = 0; i < BATCH; i++) {
            /* Real scanners hit random addresses; most of the subnet is empty,
             * the field-device range (140-179) answers. */
            int host = (rand() % 3) ? 140 + rand() % 40 : 1 + rand() % 254;
            char ip[32]; snprintf(ip, sizeof ip, "172.30.0.%d", host);
            if (!mt_allowed(ip)) continue;
            int fd = socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) continue;
            fcntl(fd, F_SETFL, fcntl(fd, F_GETFL, 0) | O_NONBLOCK);
            struct sockaddr_in sa; memset(&sa, 0, sizeof sa);
            sa.sin_family = AF_INET; sa.sin_port = htons((uint16_t)ports[rand() % 6]);
            inet_pton(AF_INET, ip, &sa.sin_addr);
            connect(fd, (struct sockaddr *)&sa, sizeof sa);
            fds[n++] = fd; probes++;
        }
        mt_sleep_ms(250);
        for (int i = 0; i < n; i++) {
            int err = 0; socklen_t len = sizeof err;
            if (getsockopt(fds[i], SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0) {
                struct sockaddr_in peer; socklen_t pl = sizeof peer;
                if (getpeername(fds[i], (struct sockaddr *)&peer, &pl) == 0) open_++;
            }
            close(fds[i]);
        }
        printf("[scan] %ld probes, %ld answered\n", probes, open_); fflush(stdout);
        mt_sleep_ms(pause_ms);
    }
    printf("[scan] done: %ld probes, %ld answered\n", probes, open_);
    return 0;
}
