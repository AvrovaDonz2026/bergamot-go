#include "libbergamot.h"
#include <stdio.h>

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: %s MODELS_DIR FROM TO TEXT\n", argv[0]);
        return 2;
    }

    char *error = NULL;
    uint64_t engine = bergamot_open(argv[1], 0, &error);
    if (!engine) {
        fprintf(stderr, "%s\n", error);
        bergamot_free(error);
        return 1;
    }
    char *result = bergamot_translate(engine, argv[2], argv[3], argv[4], &error);
    bergamot_close(engine);
    if (!result) {
        fprintf(stderr, "%s\n", error);
        bergamot_free(error);
        return 1;
    }
    puts(result);
    bergamot_free(result);
    return 0;
}
