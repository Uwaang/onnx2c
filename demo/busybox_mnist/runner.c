#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define IMG_W 28
#define IMG_H 28
#define IMG_PIXELS (IMG_W * IMG_H)

void entry(float input[1][1][IMG_H][IMG_W], float output[1][10]);

static int next_token(FILE *f, char *buf, size_t buf_sz)
{
    int ch;
    size_t i = 0;

    while (1) {
        ch = fgetc(f);
        if (ch == EOF) {
            return 0;
        }
        if (ch == '#') {
            while (ch != '\n' && ch != EOF) {
                ch = fgetc(f);
            }
            continue;
        }
        if (!isspace(ch)) {
            break;
        }
    }

    do {
        if (i + 1 < buf_sz) {
            buf[i++] = (char)ch;
        }
        ch = fgetc(f);
    } while (ch != EOF && !isspace(ch));

    buf[i] = '\0';
    return 1;
}

static int read_pgm(const char *path, uint8_t out[IMG_PIXELS])
{
    FILE *f = fopen(path, "rb");
    char tok[64];
    char magic[3];
    long width;
    long height;
    long maxv;
    size_t i;

    if (f == NULL) {
        fprintf(stderr, "Failed to open %s: %s\n", path, strerror(errno));
        return 1;
    }

    if (!next_token(f, tok, sizeof(tok))) {
        fprintf(stderr, "Invalid PGM: missing magic\n");
        fclose(f);
        return 1;
    }
    strncpy(magic, tok, sizeof(magic) - 1);
    magic[sizeof(magic) - 1] = '\0';

    if (strcmp(magic, "P5") != 0 && strcmp(magic, "P2") != 0) {
        fprintf(stderr, "Unsupported PGM format: %s (expected P5/P2)\n", magic);
        fclose(f);
        return 1;
    }

    if (!next_token(f, tok, sizeof(tok))) {
        fclose(f);
        return 1;
    }
    width = strtol(tok, NULL, 10);

    if (!next_token(f, tok, sizeof(tok))) {
        fclose(f);
        return 1;
    }
    height = strtol(tok, NULL, 10);

    if (!next_token(f, tok, sizeof(tok))) {
        fclose(f);
        return 1;
    }
    maxv = strtol(tok, NULL, 10);

    if (width != IMG_W || height != IMG_H || maxv <= 0 || maxv > 255) {
        fprintf(stderr, "Expected 28x28 max<=255, got %ldx%ld max=%ld\n", width, height, maxv);
        fclose(f);
        return 1;
    }

    if (strcmp(magic, "P5") == 0) {
        int ch;
        do {
            ch = fgetc(f);
        } while (isspace(ch));
        if (ch == EOF) {
            fclose(f);
            return 1;
        }
        ungetc(ch, f);

        if (fread(out, 1, IMG_PIXELS, f) != IMG_PIXELS) {
            fprintf(stderr, "Failed to read binary pixels\n");
            fclose(f);
            return 1;
        }
    } else {
        for (i = 0; i < IMG_PIXELS; ++i) {
            long v;
            if (!next_token(f, tok, sizeof(tok))) {
                fprintf(stderr, "Failed to read ascii pixel #%zu\n", i);
                fclose(f);
                return 1;
            }
            v = strtol(tok, NULL, 10);
            if (v < 0 || v > maxv) {
                fprintf(stderr, "Pixel out of range at #%zu\n", i);
                fclose(f);
                return 1;
            }
            out[i] = (uint8_t)v;
        }
    }

    fclose(f);
    return 0;
}

int main(int argc, char **argv)
{
    uint8_t image_u8[IMG_PIXELS];
    float input[1][1][IMG_H][IMG_W] = {{{{0}}}};
    float output[1][10] = {{0}};
    int r;
    int c;
    int best_idx;
    float best;

    if (argc != 2) {
        fprintf(stderr, "Usage: %s /path/to/28x28.pgm\n", argv[0]);
        return 2;
    }

    if (read_pgm(argv[1], image_u8) != 0) {
        return 1;
    }

    for (r = 0; r < IMG_H; ++r) {
        for (c = 0; c < IMG_W; ++c) {
            input[0][0][r][c] = (float)image_u8[r * IMG_W + c] / 255.0f;
        }
    }

    entry(input, output);

    best = output[0][0];
    best_idx = 0;
    for (r = 1; r < 10; ++r) {
        if (output[0][r] > best) {
            best = output[0][r];
            best_idx = r;
        }
    }

    printf("predicted_digit=%d\n", best_idx);
    printf("logits:");
    for (r = 0; r < 10; ++r) {
        printf(" %d:%.6f", r, output[0][r]);
    }
    printf("\n");

    return 0;
}
