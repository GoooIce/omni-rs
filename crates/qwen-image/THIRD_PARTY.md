# Attention implementation references

`src/flash_attention.metal` implements tiled attention and online softmax in
precompiled Metal 4 MSL (`mpp::tensor_ops::matmul2d`). The M5 cooperative-tensor
lane mapping and register tiling were translated with reference to Apple MLX
commit `388f227f466ef600243bcfce64181ad0d675c476`, particularly
`steel/attn/nax.h` and `steel/attn/kernels/steel_attention_nax.h`. No MLX
library, runtime, or shader source is linked or compiled by the image crate.

The associated MIT license is retained below. CubeCL's compiler sources are
separately vendored under their original MIT / Apache-2.0 licenses.

MIT License

Copyright © 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
