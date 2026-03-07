#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

void entry(
    const float tensor_images[1][3][640][640],
    int64_t tensor_num_dets[1][1],
    float tensor_det_boxes[1][101][4],
    float tensor_det_scores[1][101],
    int64_t tensor_det_classes[1][101]);

int main(void)
{
    static float images[1][3][640][640];
    static int64_t num_dets[1][1];
    static float det_boxes[1][101][4];
    static float det_scores[1][101];
    static int64_t det_classes[1][101];

    memset(images, 0, sizeof(images));
    memset(num_dets, 0, sizeof(num_dets));
    memset(det_boxes, 0, sizeof(det_boxes));
    memset(det_scores, 0, sizeof(det_scores));
    memset(det_classes, 0, sizeof(det_classes));

    entry(images, num_dets, det_boxes, det_scores, det_classes);

    printf("num_dets=%" PRId64 "\n", num_dets[0][0]);
    for (int i = 0; i < 5 && i < 101; ++i) {
        printf(
            "#%d class=%" PRId64 " score=%.6f box=[%.6f %.6f %.6f %.6f]\n",
            i,
            det_classes[0][i],
            det_scores[0][i],
            det_boxes[0][i][0],
            det_boxes[0][i][1],
            det_boxes[0][i][2],
            det_boxes[0][i][3]);
    }

    return 0;
}
