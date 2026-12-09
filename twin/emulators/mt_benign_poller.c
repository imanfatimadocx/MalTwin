/* mt_benign_poller — a well-behaved IIoT client: keeps one Modbus connection
 * to the PLC open, reads the process registers every 2 s, and checks the
 * historian's status page every 10 s. Used as the benign sample. */
#include "mt_common.h"

int main(void) {
    int duration = mt_env_int("MT_DURATION", 30);
    const char *plc = mt_env_str("MT_PLC", "172.30.0.20");
    const char *hist = mt_env_str("MT_HISTORIAN", "172.30.0.50");
    double end = mt_now() + duration, next_http = 0;
    uint16_t tid = 1; int fd = -1;
    while (mt_now() < end) {
        if (fd < 0) fd = mt_connect(plc, 502, 1000);
        if (fd >= 0 && mt_modbus_read(fd, tid++, 0, 4) <= 0) { close(fd); fd = -1; }
        else printf("[poller] read 4 registers\n");
        if (mt_now() >= next_http) {
            int h = mt_connect(hist, 8080, 1000);
            if (h >= 0) {
                const char *req = "GET /status HTTP/1.0\r\n\r\n";
                send(h, req, strlen(req), 0);
                char buf[1024]; while (recv(h, buf, sizeof buf, 0) > 0) {}
                close(h); printf("[poller] historian status ok\n");
            }
            next_http = mt_now() + 10;
        }
        fflush(stdout);
        mt_sleep_ms(2000);
    }
    if (fd >= 0) close(fd);
    return 0;
}
