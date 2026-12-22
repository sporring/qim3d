# ChunkProcessing reference vectors

These four JSON files are byte-for-byte copies from the
[ChunkProcessing 0.1.0 test fixtures](https://github.com/sporring/ChunkProcessing/tree/a26188c89cc9dbf25fc045f110299c30c0837e0b/tests/fixtures)
at commit `a26188c89cc9dbf25fc045f110299c30c0837e0b`. The upstream
[Mozilla Public License 2.0](https://github.com/sporring/ChunkProcessing/blob/a26188c89cc9dbf25fc045f110299c30c0837e0b/LICENSE)
applies to the copied files. They are test inputs, outside the qim3d package.

The vectors cover the median and Sobel examples, Gaussian singleton
rounding including the fused result, maximum boundaries and strict UInt16
threshold equality. Do not regenerate them from the implementation under
test. When updating, compare each file against the new upstream revision,
review numerical changes independently and record the pin here.

To verify from the qim3d root with an optional upstream checkout, run

```sh
for f in tests/fixtures/chunkprocessing/*.json
do
    git -C ../ChunkProcessing show "a26188c89cc9dbf25fc045f110299c30c0837e0b:tests/fixtures/${f##*/}" | cmp - "$f" || exit 1
done
```
