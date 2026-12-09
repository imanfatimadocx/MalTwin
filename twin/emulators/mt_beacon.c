/* mt_beacon — command-and-control heartbeat: connects to the twin's C2 stub
 * at a regular interval with jitter, says PING, reads the reply. Harmless. */
#include "mt_common.h"

int main(void) {
    int duration = mt_env_int("MT_DURATION", 30);
    int interval = mt_env_int("MT_INTERVAL", 3);
    const char *c2 = mt_env_str("MT_C2", "172.30.0.66");
    int port = mt_env_int("MT_C2_PORT", 6667);
    double end = mt_now() + duration;
    srand((unsigned)time(NULL));
    int n = 0;
    while (mt_now() < end) {
        int fd = mt_connect(c2, port, 1000);
        if (fd >= 0) {
            char msg[64]; snprintf(msg, sizeof msg, "PING bot-%04x %d\r\n", rand() & 0xFFFF, n);
            send(fd, msg, strlen(msg), 0);
            char buf[256]; ssize_t r = recv(fd, buf, sizeof buf - 1, 0);
            if (r > 0) { buf[r] = 0; printf("[beacon] %d -> %s", n, buf); }
            close(fd);
        } else printf("[beacon] %d -> C2 unreachable\n", n);
        fflush(stdout); n++;
        mt_sleep_ms(interval * 1000L + rand() % 700);
    }
    return 0;
}
