/* mt_multistage — a "variant" that chains the stages of an IoT botnet:
 * check in with C2, scan for neighbours, fetch a second stage, then attack
 * the PLC. Each stage is a quarter of MT_DURATION. Harmless (see mt_common.h). */
#include "mt_common.h"

int main(void) {
    int duration = mt_env_int("MT_DURATION", 40);
    int q = duration / 4 > 0 ? duration / 4 : 1;
    char dur[16]; snprintf(dur, sizeof dur, "%d", q);
    setenv("MT_DURATION", dur, 1);
    const char *dir = mt_env_str("MT_BIN_DIR", "/samples");
    const char *stages[] = {"mt_beacon", "mt_scan", "mt_download", "mt_modbus_attack"};
    for (int i = 0; i < 4; i++) {
        char cmd[256]; snprintf(cmd, sizeof cmd, "%s/%s", dir, stages[i]);
        printf("[multistage] stage %d: %s\n", i + 1, stages[i]); fflush(stdout);
        if (system(cmd) != 0) printf("[multistage] stage %s exited non-zero\n", stages[i]);
    }
    return 0;
}
