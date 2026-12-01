"""Compare the ideal GEMM, Lei Mao's scaled integer path and its FP32 reference.

The expressions follow the published gemm.py on 64-bit NumPy, including the
INT32 matrix product, INT64 correction sums and order of zero-point addition.
Source: https://leimao.github.io/article/Neural-Networks-Quantization/

Run from this directory with uv run --locked python leimao_gemm_counterexample.py.
"""

import numpy as np

from oracle import GemmCase, Quantizer, check_gemm, exact_gemm


def repeated_dot(*, sx, sb, x=1, w=1, bias=1, length=1, sw=1, zx=0, zy=0):
    """One output entry with constant operand codes along the reduction axis."""
    return GemmCase(((x,) * length,), ((w,),) * length, (bias,),
                    Quantizer(sx, zx), (Quantizer(sw),),
                    (Quantizer(sb, qmin=-2**31, qmax=2**31-1),), (Quantizer(1, zy),))


def decode_fp32(codes, scale, zero_point=0):
    return (scale * (codes.astype(np.int32, copy=False) - zero_point)).astype(np.float32)


def round_int8(argument):
    return np.clip(np.rint(argument), -128, 127).astype(np.int8)


def reproduce(name, case, expected_codes):
    xq, wq, bq, yq = case.x_quant, case.w_quant[0], case.bias_quant[0], case.y_quant[0]
    sx, sw, sb, sy = (float(q.scale) for q in (xq, wq, bq, yq))
    zx, zw, zb, zy = (q.zero_point for q in (xq, wq, bq, yq))
    # The posted functions widen input and bias codes to INT32 before arithmetic.
    x = np.asarray(case.x, dtype=np.int32)
    w = np.asarray(case.w, dtype=np.int32)
    bias = np.asarray([case.bias], dtype=np.int32)

    fp_result = np.matmul(decode_fp32(x, sx, zx), decode_fp32(w, sw, zw)) + decode_fp32(bias, sb, zb)
    fp_argument = (1 / sy) * fp_result + zy
    fp_code = round_int8(fp_argument)

    raw_dot = np.matmul(x, w)
    row_sum = x.sum(axis=1, keepdims=True, dtype=np.int64)
    column_sum = w.sum(axis=0, keepdims=True, dtype=np.int64)
    corrected_dot = raw_dot - zw * row_sum - zx * column_sum + w.shape[0] * zx * zw
    integer_argument = zy + (sb / sy) * (bias - zb) + (sx * sw / sy) * corrected_dot
    integer_code = round_int8(integer_argument)

    dot = sum((a - zx) * (row[0] - zw) for a, row in zip(case.x[0], case.w))
    ideal_argument = (xq.scale * wq.scale * dot + bq.decode(case.bias[0])) / yq.scale + zy
    exact_code = exact_gemm(case)[0][0]
    observed = (exact_code, integer_code.item(), fp_code.item())
    assert observed == expected_codes, (name, observed, expected_codes)
    assert fp_argument.dtype == np.float32 and integer_argument.dtype == np.float64
    codes_equal = np.array_equal(integer_code, fp_code)
    decoded_equal = np.array_equal(decode_fp32(integer_code, sy, zy), decode_fp32(fp_code, sy, zy))
    assert codes_equal == decoded_equal == (expected_codes[1] == expected_codes[2])
    for output in (integer_code, fp_code):
        verdict = check_gemm(case, output, exact_fallback=True).verdict
        assert verdict == ('pass' if output.item() == exact_code else 'fail'), (name, verdict)

    print(f'{name}: exact / quantized / FP32 codes = {observed}')
    print(f'  Before integer rounding: {ideal_argument} (exact), '
          f'{integer_argument.item()!r} (FP64), {fp_argument.item()!r} (FP32)')
    print(f'  Integer outputs equal: {codes_equal}. Decoded outputs equal: {decoded_equal}.')


def main():
    print(f'NumPy: {np.__version__}')
    k = 2**24
    scale = (k - 1) / 2**49
    # Expected triples are (ideal code, posted quantized path, posted FP32 path).
    cases = (
        ('FP32 loses an independently scaled bias', repeated_dot(sx=0.5, sb=2.0**-26), (1, 1, 0)),
        ('FP32 loses an accumulator-unit bias',
         repeated_dot(sx=2.0**-25, sb=2.0**-25, x=-128, w=-64, length=2048), (1, 1, 0)),
        ('Both paths lose an independently scaled bias', repeated_dot(sx=0.5, sb=2.0**-55), (1, 0, 0)),
        ('Both paths round up at the output zero point',
         repeated_dot(sx=scale, sb=scale, x=0, bias=k+1, zy=63), (63, 64, 64)),
        ('INT32 raw dot wraps before INT64 zero-point correction',
         repeated_dot(sx=2.0**-16, sw=2.0**-16, sb=2.0**-32, x=-128, zx=-128,
                      w=-64, bias=0, length=2**18), (0, -1, 0)),
    )
    for name, case, expected_codes in cases:
        reproduce(name, case, expected_codes)


if __name__ == '__main__':
    main()
