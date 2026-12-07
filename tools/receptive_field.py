# -*- coding: utf-8 -*-
"""算 VGG19 各层的理论感受野，用于说明"AdaIN 注入在哪一层决定了能搬什么"。

规则（3x3 conv, stride 1, SAME padding；2x2 maxpool, stride 2）：
    r_out = r_in + (k - 1) * j_in
    j_out = j_in * stride
"""

CONFIG = [
    ('conv1_1', 3, 1), ('conv1_2', 3, 1), ('pool1', 2, 2),
    ('conv2_1', 3, 1), ('conv2_2', 3, 1), ('pool2', 2, 2),
    ('conv3_1', 3, 1), ('conv3_2', 3, 1), ('conv3_3', 3, 1), ('conv3_4', 3, 1), ('pool3', 2, 2),
    ('conv4_1', 3, 1), ('conv4_2', 3, 1), ('conv4_3', 3, 1), ('conv4_4', 3, 1), ('pool4', 2, 2),
]

r, j = 1, 1
table = {}
for name, k, s in CONFIG:
    r = r + (k - 1) * j
    j = j * s
    table[name] = r

print(f"{'层':>9}{'感受野(px)':>12}{'占512输入的':>12}")
for n in ['conv1_2', 'conv2_2', 'conv3_4', 'conv4_1', 'conv4_4']:
    print(f"{n:>9}{table[n]:>12}{table[n] / 512 * 100:>11.1f}%")

print()
print(f"AdaIN 注入层 relu4_1（= conv4_1 之后）感受野 {table['conv4_1']} px，"
      f"占 512 输入的 {table['conv4_1'] / 512 * 100:.1f}%")
print(f"浅层 relu1_2 感受野 {table['conv1_2']} px，占 {table['conv1_2'] / 512 * 100:.1f}%")
