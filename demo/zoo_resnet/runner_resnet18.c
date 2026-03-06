#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define C 3
#define H 224
#define W 224
#define INPUT_COUNT (C * H * W)
#define OUTPUT_COUNT 1000

void entry(const float tensor_x[1][C][H][W], float tensor_191[1][OUTPUT_COUNT]);

static int load_f32_tensor(const char *path, float *dst, size_t count)
{
    FILE *f = fopen(path, "rb");
    size_t need_bytes = count * sizeof(float);
    size_t got;

    if (!f) {
        fprintf(stderr, "Failed to open %s: %s\n", path, strerror(errno));
        return 1;
    }

    got = fread(dst, 1, need_bytes, f);
    if (got != need_bytes) {
        fprintf(stderr, "Expected %zu bytes, got %zu bytes\n", need_bytes, got);
        fclose(f);
        return 1;
    }

    if (fgetc(f) != EOF) {
        fprintf(stderr, "Input file has extra bytes\n");
        fclose(f);
        return 1;
    }

    fclose(f);
    return 0;
}

static void print_top5(const float out[OUTPUT_COUNT])
{
    int idx[5] = {-1, -1, -1, -1, -1};
    float val[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    int i;
    int k;

    for (i = 0; i < OUTPUT_COUNT; ++i) {
        float v = out[i];
        for (k = 0; k < 5; ++k) {
            if (v > val[k]) {
                int s;
                for (s = 4; s > k; --s) {
                    val[s] = val[s - 1];
                    idx[s] = idx[s - 1];
                }
                val[k] = v;
                idx[k] = i;
                break;
            }
        }
    }

    printf("top5:");
    for (k = 0; k < 5; ++k) {
        printf(" #%d(class=%d, score=%.6f)", k + 1, idx[k], val[k]);
    }
    printf("\n");
}

int main(int argc, char **argv)
{
    static float input[1][C][H][W];
    static float output[1][OUTPUT_COUNT];
    const char *path;

    if (argc >= 2) {
        path = argv[1];
    } else {
        path = "/app/sample_zeros_f32.bin";
    }

    if (load_f32_tensor(path, &input[0][0][0][0], INPUT_COUNT) != 0) {
        return 1;
    }

    entry(input, output);

    print_top5(output[0]);
    return 0;
}
