// Compare both individual scalar primitives and the upstream INT8 output pipeline.
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
// Keep this probe scalar on every host, including hosts that enable SIMD by
// default. The platform header's guard prevents a second detection below.
#include "internal/detect_platform.h"
#undef GEMMLOWP_NEON
#undef GEMMLOWP_AVX2
#undef GEMMLOWP_SSE4
#undef GEMMLOWP_MSA
#undef GEMMLOWP_WASMSIMD
#include "public/map.h"
#include "internal/output.h"

static_assert((-3 >> 1) == -2, "gemmlowp requires an arithmetic signed right shift");

int output_stage(std::int32_t acc, std::int32_t multiplier, int shift, std::int32_t zero) {
  // Check the precondition before the upstream stage performs its signed addition.
  const auto product = gemmlowp::SaturatingRoundingDoublingHighMul(acc, multiplier);
  const auto scaled = gemmlowp::RoundingDivideByPOT(product, shift);
  const auto offset = static_cast<std::int64_t>(scaled) + zero;
  if (offset < std::numeric_limits<std::int32_t>::min() ||
      offset > std::numeric_limits<std::int32_t>::max()) {
    throw std::overflow_error("zero-point addition exceeds INT32");
  }

  using Buffer = gemmlowp::RegisterBuffer<std::int32_t, 1>;
  Buffer input;
  input.reg[0] = acc;
  gemmlowp::OutputStageQuantizeDownInt32ByFixedPoint scale{multiplier, shift, zero};
  gemmlowp::OutputStageSaturatingCastToInt8 cast{};
  gemmlowp::OutputStageEvalBufferImpl<decltype(scale), Buffer> requantize(scale);
  gemmlowp::OutputStageEvalBufferImpl<decltype(cast), Buffer> narrow(cast);
  return narrow.Eval(requantize.Eval(input)).reg[0];
}

int main() {
  char op;
  std::int32_t a, b, shift, zero;
  while (std::cin >> op >> a >> b) {
    if (op == 'h') {
      std::cout << gemmlowp::SaturatingRoundingDoublingHighMul(a, b) << '\n';
    } else if (op == 'd') {
      std::cout << gemmlowp::RoundingDivideByPOT(a, b) << '\n';
    } else if (op == 'q' && std::cin >> shift >> zero) {
      std::cout << output_stage(a, b, shift, zero) << '\n';
    } else {
      return 1;
    }
  }
  return std::cin.eof() ? 0 : 1;
}
