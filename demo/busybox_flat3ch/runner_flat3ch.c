#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define H 5
#define W 5
#define C 3
#define INPUT_SIZE (H * W * C)
#define OUT_SIZE 16

void entry(float tensor_conv2d_input[1][H][W][C], float tensor_flatten[1][OUT_SIZE]);

static int read_exact_file(const char *path, uint8_t *buf, size_t n)
{
    FILE *f = fopen(path, "rb");
    size_t got;

    if (f == NULL) {
        fprintf(stderr, "Failed to open %s: %s\n", path, strerror(errno));
        return 1;
    }

    got = fread(buf, 1, n, f);
    if (got != n) {
        fprintf(stderr, "Expected %zu bytes, got %zu bytes\n", n, got);
        fclose(f);
        return 1;
    }

    if (fgetc(f) != EOF) {
        fprintf(stderr, "Input file has extra bytes. Expected exactly %zu bytes\n", n);
        fclose(f);
        return 1;
    }

    fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    uint8_t flat_u8[INPUT_SIZE];
    float input[1][H][W][C] = {{{{0}}}};
    float output[1][OUT_SIZE] = {{0}};
    size_t idx = 0;
    int h;
    int w;
    int c;
    int i;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s /path/to/flat_uchar.bin\n", argv[0]);
        fprintf(stderr, "Binary layout: HWC, %dx%dx%d => %d bytes\n", H, W, C, INPUT_SIZE);
        return 2;
    }

    if (read_exact_file(argv[1], flat_u8, INPUT_SIZE) != 0) {
        return 1;
    }

    for (h = 0; h < H; ++h) {
        for (w = 0; w < W; ++w) {
            for (c = 0; c < C; ++c) {
                input[0][h][w][c] = (float)flat_u8[idx++];
            }
        }
    }

    entry(input, output);

    printf("output:");
    for (i = 0; i < OUT_SIZE; ++i) {
        printf(" %d:%.6f", i, output[0][i]);
    }
    printf("\n");

    return 0;
}
