#include <inttypes.h>
#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "coco80_labels.h"

void entry(
    const float tensor_images[1][3][640][640],
    int64_t tensor_num_dets[1][1],
    float tensor_det_boxes[1][101][4],
    float tensor_det_scores[1][101],
    int64_t tensor_det_classes[1][101]);

static int read_ppm_token(FILE* fp, char* buf, size_t buf_size)
{
    int c;
    size_t len = 0;

    do {
        c = fgetc(fp);
        if (c == '#') {
            do {
                c = fgetc(fp);
            } while (c != EOF && c != '\n');
        }
    } while (c != EOF && isspace((unsigned char)c));

    if (c == EOF)
        return 0;

    do {
        if (len + 1 >= buf_size) {
            fprintf(stderr, "PPM token too long.\n");
            return 0;
        }
        buf[len++] = (char)c;
        c = fgetc(fp);
    } while (c != EOF && !isspace((unsigned char)c));

    buf[len] = '\0';
    return 1;
}

static int load_ppm(
    const char* path,
    float images[1][3][640][640])
{
    FILE* fp;
    char token[64];
    int width, height, maxval;
    static unsigned char rgb[640 * 640 * 3];

    fp = fopen(path, "rb");
    if (fp == NULL) {
        fprintf(stderr, "Failed to open %s\n", path);
        return 0;
    }

    if (!read_ppm_token(fp, token, sizeof(token)) || strcmp(token, "P6") != 0) {
        fprintf(stderr, "Unsupported PPM magic in %s\n", path);
        fclose(fp);
        return 0;
    }
    if (!read_ppm_token(fp, token, sizeof(token))) {
        fprintf(stderr, "Missing width in %s\n", path);
        fclose(fp);
        return 0;
    }
    width = atoi(token);
    if (!read_ppm_token(fp, token, sizeof(token))) {
        fprintf(stderr, "Missing height in %s\n", path);
        fclose(fp);
        return 0;
    }
    height = atoi(token);
    if (!read_ppm_token(fp, token, sizeof(token))) {
        fprintf(stderr, "Missing maxval in %s\n", path);
        fclose(fp);
        return 0;
    }
    maxval = atoi(token);

    if (width != 640 || height != 640 || maxval != 255) {
        fprintf(
            stderr,
            "Expected 640x640 P6 PPM with maxval 255, got %dx%d maxval=%d\n",
            width,
            height,
            maxval);
        fclose(fp);
        return 0;
    }

    if (fread(rgb, 1, sizeof(rgb), fp) != sizeof(rgb)) {
        fprintf(stderr, "Failed to read pixel data from %s\n", path);
        fclose(fp);
        return 0;
    }
    fclose(fp);

    for (int y = 0; y < 640; ++y) {
        for (int x = 0; x < 640; ++x) {
            size_t idx = (size_t)(y * 640 + x) * 3;
            images[0][0][y][x] = rgb[idx + 0] / 255.0f;
            images[0][1][y][x] = rgb[idx + 1] / 255.0f;
            images[0][2][y][x] = rgb[idx + 2] / 255.0f;
        }
    }

    return 1;
}

int main(int argc, char** argv)
{
    const char* ppm_path;
    float score_threshold = 0.25f;
    static float images[1][3][640][640];
    static int64_t num_dets[1][1];
    static float det_boxes[1][101][4];
    static float det_scores[1][101];
    static int64_t det_classes[1][101];

    if (argc < 2 || argc > 3) {
        fprintf(stderr, "Usage: %s <image.ppm> [score_threshold]\n", argv[0]);
        return 2;
    }
    ppm_path = argv[1];
    if (argc == 3)
        score_threshold = (float)atof(argv[2]);

    memset(images, 0, sizeof(images));
    memset(num_dets, 0, sizeof(num_dets));
    memset(det_boxes, 0, sizeof(det_boxes));
    memset(det_scores, 0, sizeof(det_scores));
    memset(det_classes, 0, sizeof(det_classes));

    if (!load_ppm(ppm_path, images))
        return 1;

    entry(images, num_dets, det_boxes, det_scores, det_classes);

    printf("num_dets=%" PRId64 "\n", num_dets[0][0]);
    for (int i = 0; i < num_dets[0][0] && i < 101; ++i) {
        if (det_scores[0][i] < score_threshold)
            continue;
        printf(
            "#%d class=%" PRId64 " (%s) score=%.6f box=[%.2f %.2f %.2f %.2f]\n",
            i,
            det_classes[0][i],
            coco80_label_or_unknown(det_classes[0][i]),
            det_scores[0][i],
            det_boxes[0][i][0],
            det_boxes[0][i][1],
            det_boxes[0][i][2],
            det_boxes[0][i][3]);
    }

    return 0;
}
