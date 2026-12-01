---
title: 'Testing Quantized Operators: From First Principles to Mathematical Proof'
date: 2026-09-05 13:25:00 +0800
last_modified_at: 2026-12-02 00:26:00 +0800
permalink: /posts/quantization-unit-tests-proof/
description: 'Prove the exact reference contract for quantized operators and understand why matching inputs does not guarantee bitwise agreement with a floating-point reference.'
categories: [Machine Learning]
tags: [quantization, neural-networks, unit-testing]
math: true
mermaid: true
---

{::options smart_quotes="apos,apos,quot,quot" /}

## Abstract.

Testing a quantized operator asks whether it follows the intended calculation. Measuring model accuracy asks how much quantization changes predictions. A fair reference starts from the same stored integer inputs, converts them back to the values they represent, performs the operation, and quantizes the result. Under exact arithmetic, we prove that matching this reference for every legal input is equivalent to matching the forward computation simulated by fake quantization.

Real machines also round intermediate results. Near a rounding boundary, a tiny difference can change the final integer code, so shared inputs alone do not guarantee bitwise equality. The implementation and reference need agreed rules for scaling, rounding, clipping, and intermediate arithmetic. The reference's expected code must also be justified.

A simple deterministic check uses a lower and an upper bound known to contain the exact result. If increasing the input never decreases the output code, and both endpoints produce the same code, that code is correct throughout the interval. For a deterministic kernel, sampled tests establish agreement on the inputs checked. Extending that conclusion to the full domain requires exhaustive coverage or a separate proof.

## Introduction

A quantized neural network deliberately changes the numbers it computes with. That makes testing surprisingly subtle: when an output differs from the original model, how do we tell whether the difference is expected quantization error or an implementation bug?

Start by giving the implementation and its reference **the same represented inputs and an explicit numerical contract**. That contract includes the output quantization rule and the arithmetic used to compute it. Matching the inputs and final rounding rule alone does not guarantee bitwise agreement. Measuring how much quantization affects the model's predictions is a separate, equally useful test.

This article develops that distinction from a small numerical example to a mathematical proof, then shows why ordinary floating-point arithmetic complicates exact comparisons. You need basic algebra and an understanding of unit tests; previous experience writing quantized kernels is optional. A *kernel* here simply means the implementation of an operation, such as matrix multiplication, in an inference runtime.

An optional [Lean appendix](#appendix-checking-the-proof-with-lean) provides machine-checked versions of the main mathematical claims and explains their verification scope.

Lei Mao's testing procedure compares integer outputs against a floating-point reference computed from quantized and then dequantized inputs. We prove the basis of that shared-input construction under an exact arithmetic contract. The posted paths can disagree, and they can also agree on an incorrect code. Both outcomes occur in the GEMM examples below. [Quantization for Neural Networks](https://leimao.github.io/article/Neural-Networks-Quantization/#Quantization-Implementation-Unit-Tests)

## Where quantization fits

During *inference*, a trained model processes new inputs to make predictions. Its weights are learned parameters; its activations are the intermediate values produced as inputs move through the model. These values are stored in *tensors*, which are multidimensional arrays.

Integer quantization represents such values using a finite set of integer codes together with parameters that describe what each code means. For example, replacing a 32-bit value with an 8-bit code reduces the raw storage for that value from four bytes to one, before accounting for metadata. Suitable hardware can also perform the resulting computations more efficiently. Actual benefits depend on the model and runtime. [TensorFlow's quantization overview](https://www.tensorflow.org/model_optimization/guide/quantization/training) describes the deployment motivation.

Two common workflows lead to quantized inference:

- **Post-training quantization (PTQ)** converts an already trained model. Some forms use representative data to determine suitable quantization parameters. See the [TensorFlow PTQ guide](https://www.tensorflow.org/model_optimization/guide/quantization/post_training).
- **Quantization-aware training (QAT)** simulates quantization during training so the model can adapt to it. A typical simulation rounds values to a quantization grid while continuing to store them as floating-point values. This is called *fake quantization*. See the [TensorFlow QAT guide](https://www.tensorflow.org/model_optimization/guide/quantization/training).

Both workflows need reliable operators at deployment. It helps to distinguish three questions:

| Question | What to compare |
| --- | --- |
| Does the quantized model retain useful accuracy? | Predictions or evaluation metrics on representative data. |
| Does this kernel implement the chosen numerical specification? | Its output codes against a reference for that specification. |
| Does this kernel agree with a particular deployment backend? | Its outputs against that backend's arithmetic rules and permitted tolerances. |
{: .table-text-wrap}

This article focuses on the second question and explains how the third can change the reference. We hold quantization parameters fixed for each comparison. Choosing those parameters, including calibration or dynamic parameter estimation, requires its own checks.

## Integer codes and the values they represent

Consider an evenly spaced grid of representable values. The **scale** $s$ is the distance between adjacent grid points. The **zero point** $z$ locates real zero on the grid; it is a usable zero code when it lies in the allowed code range.

We use the following affine quantization and dequantization functions:

$$
\begin{equation}
Q_{s,z}(x)
=
\operatorname{clip}_{[q_{\min},q_{\max}]}
\left(R\left(\frac{x}{s}+z\right)\right),
\qquad
D_{s,z}(q)=s(q-z).
\notag
\end{equation}
$$

Here $s>0$, the endpoints and $z$ are integers with $q_{\min}\le q_{\max}$, and $R:\mathbb R\to\mathbb Z$ is a deterministic rounding rule that leaves integers unchanged. For example, *round to nearest, ties to even* chooses the nearest integer and resolves an exact halfway case by choosing the even one: $R(0.5)=0$ and $R(1.5)=2$. Clipping, also called *saturation*, clamps a result to the allowed integer range.

The legal scalar code domain is the nonempty set

$$
\begin{equation}
C=\{q\in\mathbb Z\mid q_{\min}\le q\le q_{\max}\}.
\notag
\end{equation}
$$

The formula $D(z)=0$ gives a legal representation of zero only when $z\in C$. The round-trip and equivalence proofs below do not require this extra condition; the ReLU simplification states it explicitly. We write $C_x$ and $C_y$ for the legal input and output code domains. For tensors or multiple inputs, these domains contain collections of legal codes with the required shapes.

For a small example, use $s=0.25$, $z=4$, integer codes from $0$ through $15$, and round to nearest with ties to even. The represented real values range from $-1$ to $2.75$.

| Original value $x$ | Stored code $Q(x)$ | Represented value $D(Q(x))$ |
| ---: | ---: | ---: |
| $-0.4$ | $2$ | $-0.5$ |
| $0$ | $4$ | $0$ |
| $0.6$ | $6$ | $0.5$ |
| $4$ | $15$ | $2.75$ |
{: .table-text-wrap}

The third row illustrates rounding; the last illustrates clipping. In particular, code $6$ means $0.5$ under these parameters. Arithmetic on codes must account for that meaning.

The notation used throughout the article is:

| Symbol | Meaning |
| --- | --- |
| $x$ | An original real input, or a collection of inputs. |
| $q$ | An integer encoding of an input. |
| $\widehat x=D_x(q)$ | The real value represented by that encoding. |
| $Q_x,D_x$ | Input quantization and dequantization. |
| $Q_y,D_y$ | Output quantization and dequantization, possibly with different parameters. |
| $f$ | The mathematical operation we want to compute. |
| $K$ | Its implementation that accepts and returns integer codes. |
{: .table-text-wrap}

For tensors, quantization acts element by element. Quantized weights and biases count as inputs too, each with their own parameters. The notation initially uses one scale and zero point per tensor. The equivalence proof also applies to fixed parameters per channel, provided every element uses the correct positive scale and zero point.

The placement of rounding is part of the specification. This article puts $z$ inside $R$. With ties to even, $R(0.5+1)=2$ and $R(0.5)+1=1$. If the output range contains both codes, a kernel and a reference that both move $z$ outside $R$ agree on code $1$ even though the contract requires $2$. With output range $[0,1]$, clipping maps both results to $1$. Choose the convention from the specification before testing the implementation.

This distinction also appears in [PyTorch's quantized convolution tests, v2.5.1][pytorch-convolution]. Their comments give a ties-to-even example in which changing the order of rounding and zero-point addition changes the result by one code. Those tests explicitly accommodate that difference with `decimal=0`. This is a comparison policy for those tests, not a general allowance for one-code errors in quantized kernels.

### What survives a round trip?

Ideal fake quantization has the forward mapping

$$
\begin{equation}
P(x)=D(Q(x)).
\notag
\end{equation}
$$

It snaps a value to the grid and returns the represented value. As the table shows, $D(Q(x))$ generally differs from $x$.

There is a useful identity in the opposite direction. For every legal integer code $q$, **in exact arithmetic**,

$$
\begin{equation}
Q(D(q))
=
\operatorname{clip}\left(
R\left(\frac{s(q-z)}{s}+z\right)
\right)
=
\operatorname{clip}(R(q))
=
q.
\tag{1}
\end{equation}
$$

Decoding a code and encoding it again recovers the code. This follows because the scale cancels, rounding preserves an integer, and clipping preserves a value already in range. It does not recover information lost when the original real input was quantized.

Until the section on floating-point arithmetic, all real-valued formulas use exact arithmetic. We also assume that $f$ is defined on every decoded legal input and that $K$ returns legal output codes.

## Constructing an exact reference from the represented inputs

Suppose we want to test a quantized implementation $K$ of an operation $f$. Its quantization parameters are arguments or configuration of the kernel; we omit them from $K(q)$ to keep the equations readable.

For the ideal exact arithmetic contract, a reference comparison proceeds as follows:

1. Fix the input and output parameters, integer ranges, and rounding rules.
2. Choose legal integer inputs $q$, either directly or by quantizing real inputs: $q=Q_x(x)$.
3. Decode those inputs and evaluate the mathematical reference: $f(D_x(q))$.
4. Quantize the reference output using the output parameters, and compare it with $K(q)$.

```mermaid
flowchart LR
    q["Shared integer input q"] --> d["Dequantize input"]
    d --> f["Evaluate reference operator"]
    f --> r["Quantize output"]
    r --> ref["Reference integer output"]
    q --> k["Run integer implementation"]
    k --> impl["Implementation integer output"]
    ref --> check["Compare integer outputs"]
    impl --> check
```

Both paths start from the same codes. In symbols,

$$
\begin{aligned}
q_{\mathrm{ref}}&=Q_y\bigl(f(D_x(q))\bigr),\\
q_{\mathrm{impl}}&=K(q).
\end{aligned}
$$

The equality being tested is therefore

$$
\begin{equation}
\boxed{
K(q)=Q_y\bigl(f(D_x(q))\bigr).
}
\tag{2}
\end{equation}
$$

**Equation (2) specifies the final output code for each legal input.** Any implementation that returns that code for every $q\in C_x$ satisfies the ideal specification. For example, the identity operation with matching input and output quantizers can return $q$ directly, since Equation (1) gives $Q(D(q))=q$.

An executable example of this reference structure is [PyTorch v2.5.1's `test_qmatmul`][pytorch-qmatmul]: it dequantizes the quantized operands, applies `torch.matmul`, requantizes the result, and compares integer codes with the quantized operator's output. This illustrates the testing pattern; passing those generated cases does not establish correctness for every legal input.

An executable reference must implement the chosen contract. Exact rational arithmetic can evaluate Equation (2) for rational scales and operations such as addition and multiplication. Using floating-point operations requires justification that numerical errors cannot change the expected code. A backend emulator can instead model a different, explicitly specified arithmetic contract.

### Preserve the stored scale, not just its printed decimal

If the contract takes FP32 scale metadata, the exact reference must use the rational value of those stored bits. The decimal string `"0.1"` and the FP32 value printed as `0.1` denote different numbers. This difference can change a reference code even when every later calculation is exact:

```python
from fractions import Fraction
import struct

stored_scale = struct.unpack("<f", struct.pack("<f", 0.1))[0]
decimal_scale = Fraction("0.1")
binary_scale = Fraction.from_float(stored_scale)

# Input code 5; zero points 0; output scale 1; no clipping needed.
assert round(5 * decimal_scale) == 0  # Exactly 1/2, a ties-to-even case.
assert round(5 * binary_scale) == 1   # Strictly above 1/2.
print(binary_scale)                  # 13421773/134217728
```

Widening an FP32 value to a Python float preserves it exactly. With NumPy metadata, use `Fraction.from_float(float(scale32))`; avoid reconstructing the scale from its printed string or applying `limit_denominator()`. [Python's `Fraction` documentation](https://docs.python.org/3.12/library/fractions.html) distinguishes conversion of a stored float from conversion of a decimal string. A contract can instead specify an exact decimal or rational scale, but that is a different input parameter. The [executable oracle](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/oracle.py) accepts explicit `Fraction` values and preserves finite Python floats exactly.

## Equivalence to fake quantization in exact arithmetic

The reference above has a precise connection to an ideal fake-quantized forward computation. With exact arithmetic and fake quantization at the input and output of $f$, the result is

$$
\begin{equation}
F_{\mathrm{fake}}(x)
=
D_y\left(
Q_y\left(f(D_x(Q_x(x)))\right)
\right).
\notag
\end{equation}
$$

Read this from the inside outward: encode the input, decode it onto the grid, apply the operation, encode the output, and decode that output onto its grid.

[Wu et al.][wu-integer-quantization] define fake quantization as a quantize-then-dequantize operation in Section 5.2, Equation (12), and relate simulated matrix multiplication to its integer implementation in Section 3.2. [MLIR's quantization design][mlir-quantization] likewise converts `fake_quant` operations to `qcast` followed by `dcast` and describes replacing a `DQ → op → Q` pattern with a quantized operation. These sources establish the context for the construction; the proof below states the round-trip and injectivity assumptions needed for the exact equivalence.

Integer inference followed by output dequantization gives

$$
\begin{equation}
F_{\mathrm{int}}(x)=D_y\left(K(Q_x(x))\right).
\notag
\end{equation}
$$

We can now prove that matching the integer reference for every legal code is equivalent to matching this fake-quantized computation for every input. The proof concerns the forward pass; it makes no claim about the gradient approximations used in QAT.

### From integer correctness to forward equivalence

Assume Equation (2) holds for every legal input code. Substituting $q=Q_x(x)$ gives

$$
\begin{equation}
\begin{aligned}
F_{\mathrm{int}}(x)
&=D_y\left(K(Q_x(x))\right)\\
&=D_y\left(Q_y\left(f(D_x(Q_x(x)))\right)\right)\\
&=F_{\mathrm{fake}}(x).
\end{aligned}
\tag{3}
\end{equation}
$$

This proves sufficiency under these exact arithmetic definitions: satisfying the integer specification is enough to obtain the same decoded output.

### From forward equivalence to integer correctness

Now assume $F_{\mathrm{int}}(x)=F_{\mathrm{fake}}(x)$ for every $x$. Choose any legal integer input $q$ and set $x=D_x(q)$. Equation (1) gives $Q_x(x)=q$, so

$$
\begin{equation}
D_y(K(q))
=
D_y\left(Q_y(f(D_x(q)))\right).
\notag
\end{equation}
$$

Because $s_y>0$, output dequantization is *injective*: different codes represent different exact real values. Algebraically,

$$
\begin{equation}
D_y(a)=D_y(b)
\iff
s_y(a-z_y)=s_y(b-z_y)
\iff a=b.
\notag
\end{equation}
$$

The two output codes must therefore be equal, which is Equation (2). Combining both directions,

$$
\begin{equation}
\boxed{
\begin{aligned}
&\left[\forall q\in C_x,\ K(q)=Q_y(f(D_x(q)))\right]\\
&\qquad\iff
\left[\forall x,\ F_{\mathrm{int}}(x)=F_{\mathrm{fake}}(x)\right].
\end{aligned}
}
\tag{4}
\end{equation}
$$

Here $\forall$ means "for every," and $\iff$ means that the implication holds in both directions. This establishes the equivalence of the ideal integer and fake-quantized specifications.

The right-hand side ranges over the inputs to $Q_x$. Equation (1) supplies an input in that space for each legal code. Both forward computations evaluate $f$ on the decoded grid. Agreement on a dataset covers the codes reached by that dataset. Applying Equation (4) to a particular kernel still requires showing that it satisfies one of the two specifications.

The quantization boundaries matter. A fused sequence of operations with one output quantizer can have different semantics from a sequence that rounds an intermediate result. Apply the theorem to the computation and quantization boundaries that the kernel actually promises to implement.

## When decoded outputs must also agree

Once the integer outputs agree, what does a second assertion on the dequantized outputs add? In exact arithmetic,

$$
\begin{equation}
D_y(q_{\mathrm{impl}})-D_y(q_{\mathrm{ref}})
=
s_y(q_{\mathrm{impl}}-q_{\mathrm{ref}}).
\tag{5}
\end{equation}
$$

Thus equality of the codes and equality of their represented values are equivalent.

On a real machine, equal integer tensors also produce identical floating-point bit patterns if both use **the same deterministic dequantization implementation, parameters, data type, and floating-point environment**. The multiplication may round, but the same computation rounds the same way on both calls. This second assertion can help check the output conversion path, although it follows from integer equality under those assumptions.

The reverse implication needs care on a machine: finite-precision decoding can, in some configurations, map distinct codes to the same floating-point value. Comparing the integer codes directly preserves the distinction. Also, a numerical floating-point equality assertion is not automatically a bit-pattern comparison; for example, positive and negative zero compare numerically equal.

## Worked operator proofs

The theorem specifies what an implementation should do. To prove a particular implementation correct, we still need to derive its computation. Matrix multiplication illustrates the scaling and accumulation; ReLU gives a smaller example that we can test exhaustively.

### Matrix multiplication with bias

A dense neural-network layer computes $XW+b$. Let $X$ have shape $m\times p$, $W$ have shape $p\times n$, and the bias $b$ contain one value for each of the $n$ output columns. Each output entry sums $p$ products and adds a bias.

The affine arithmetic below follows the integer-inference construction in [Jacob et al., Sections 2.2–2.4][jacob-quantization], which derives the scale and zero-point transformations for integer matrix multiplication and fused layers.

Let the integer encodings be $A$, $B$, and $c$. For this derivation, each tensor has one scale and zero point:

$$
\begin{equation}
\widehat X_{ik}=s_X(A_{ik}-z_X),\quad
\widehat W_{kj}=s_W(B_{kj}-z_W),\quad
\widehat b_j=s_b(c_j-z_b).
\notag
\end{equation}
$$

The mathematical reference acts on these represented inputs:

$$
\begin{equation}
f(\widehat X,\widehat W,\widehat b)_{ij}
=
\sum_{k=1}^{p}\widehat X_{ik}\widehat W_{kj}+\widehat b_j.
\notag
\end{equation}
$$

Substituting the dequantization formulas gives

$$
\begin{equation}
f(\widehat X,\widehat W,\widehat b)_{ij}
=
s_Xs_W T_{ij}+s_b(c_j-z_b),
\notag
\end{equation}
$$

where

$$
\begin{equation}
\begin{aligned}
T_{ij}
&=\sum_{k=1}^{p}(A_{ik}-z_X)(B_{kj}-z_W)\\
&=\sum_{k=1}^{p}A_{ik}B_{kj}
-z_W\sum_{k=1}^{p}A_{ik}
-z_X\sum_{k=1}^{p}B_{kj}
+pz_Xz_W.
\end{aligned}
\tag{6}
\end{equation}
$$

Every term in $T_{ij}$ is an integer. The expansion separates the ordinary integer dot product from the corrections required by the zero points.

Applying output quantization gives

$$
\begin{equation}
\boxed{
(q_{\mathrm{ref}})_{ij}
=
\operatorname{clip}_y
\left[
R\left(
\frac{s_Xs_W}{s_Y}T_{ij}
+
\frac{s_b}{s_Y}(c_j-z_b)
+
z_Y
\right)
\right].
}
\tag{7}
\end{equation}
$$

The factor $s_Xs_W/s_Y$ converts the accumulator into output-code units. This conversion, including its rounding and clipping, is often called *requantization*.

An implementation satisfies the ideal specification if it computes Equation (6) without unintended overflow and performs Equation (7) with the required arithmetic. Both conditions matter: low-bit inputs do not imply that their products or sums fit in the same low-bit type. Widening must also happen before a subtraction or multiplication that could overflow.

When $s_b=s_Xs_W$ **as exact values** and $z_b=0$, the bias code can be added directly to $T_{ij}$ before requantization. A contract can define the bias scale implicitly as that product. LiteRT specifies the input-scale product for convolution biases. [LiteRT 8-bit quantization specification](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec)

When $s_b$ is supplied as separate FP32 metadata, Equation (7) uses the value of those stored bits. For example, take $s_X=s_W=1+2^{-23}$. Their exact product is $1+2^{-22}+2^{-46}$, but the nearest FP32 product stored in $s_b$ is $1+2^{-22}$. Let $T_{ij}=0$, $c_j=1$, $s_Y=2s_b$, and all zero points be zero. With nearest-even rounding and an output range containing $0$ and $1$, Equation (7) gives $R(s_b/s_Y)=R(1/2)=0$. Folding the bias into the accumulator would give $R(s_Xs_W/s_Y)=1$, since its argument is just above $1/2$.

#### A checkable accumulation bound

For the direct centered dot product, define

$$
\begin{aligned}
M_X&=\max_{a\in C_X}|a-z_X|,\\
M_W&=\max_{b\in C_W}|b-z_W|.
\end{aligned}
$$

Suppose the exact scale equality $s_b=s_Xs_W$ holds. The integer added to the accumulator is then $c_{\mathrm{acc}}=c-z_b$, where $c$ is the stored bias code. Assume the widened operands and centered subtractions fit INT32. For a nonempty dot product, a sufficient condition for each product, every accumulation prefix and the final bias addition to fit INT32 is

$$
\begin{equation}
pM_XM_W+|c_{\mathrm{acc}}|\le 2^{31}-1.
\notag
\end{equation}
$$

Each product has magnitude at most $M_XM_W$, and a prefix of length $k\le p$ has magnitude at most $kM_XM_W$. The triangle inequality gives the displayed bound after adding $c_{\mathrm{acc}}$. This symmetric estimate leaves the extra negative INT32 value $-2^{31}$ unused. A different bias scale requires a separate analysis of the conversion into accumulator units.

Using the raw bias code can miss an overflow. Consider the one-term dot product $1\cdot1$ with both code ranges $[0,1]$ and both operand zero points $0$. Then $p=M_X=M_W=1$. Write $L=2^{31}-1$ and take $c=L-1$ and $z_b=-1$. Using $|c|$ gives a bound of $L$. The actual bias addend is $L$, so the sum is $L+1$.

For INT8 operands and in-range INT8 zero points, the worst-case centered magnitudes are both $255$. With zero bias, $p=33025$ satisfies this bound, while $p=33026$ can overflow. Pass $c_{\mathrm{acc}}$ as `bias` to the companion's `centered_dot_bound` and `checked_centered_dot`. The first computes the sufficient bound. The second checks the actual centered products, partial sums and final bias addition.

For the expanded expression in Equation (6), the arithmetic contract determines how to handle an out-of-range intermediate. Take three pairs with $A_k=B_k=z_X=z_W=127$. Their centered dot product is zero, but their raw dot product is $3\cdot127^2=48387$. Checked INT16 arithmetic rejects the raw sum. If each operation explicitly wraps modulo $2^{16}$, all four terms of the expansion have the same residue $u=48387$ (signed value $-17149$), so $u-u-u+u$ recovers zero. This cancellation follows from modular arithmetic. In C++, overflowing an ordinary signed arithmetic operation has undefined behavior. [C++ integer arithmetic](https://eel.is/c++draft/basic.fundamental#2)

### ReLU

The rectified linear unit, or ReLU, replaces negative values with zero: $\operatorname{ReLU}(u)=\max(u,0)$. Because $s_x>0$,

$$
\begin{equation}
\operatorname{ReLU}(D_x(q))
=
\max(s_x(q-z_x),0)
=
s_x\max(q-z_x,0).
\notag
\end{equation}
$$

Its quantized reference is therefore

$$
\begin{equation}
q_{\mathrm{ref}}
=
\operatorname{clip}_y
\left[
R\left(
\frac{s_x}{s_y}\max(q-z_x,0)+z_y
\right)
\right].
\tag{8}
\end{equation}
$$

If input and output have the same scale, zero point, and integer range, and $z$ is in that range, the expression inside rounding is already a legal integer. It simplifies to

$$
\begin{equation}
\boxed{
q_{\mathrm{ref}}=\max(q,z).
}
\tag{9}
\end{equation}
$$

That proves the integer implementation $K(q)=\max(q,z)$ correct under these conditions. The threshold is $z$, because that code represents real zero.

For example, with $s=0.25$ and $z=4$, code $2$ represents $-0.5$. ReLU must return code $4$, representing $0$. The tempting implementation `max(q, 0)` would return code $2$ and leave the represented negative value unchanged.

### A runnable test with exact arithmetic

The following example uses only the Python standard library. `Fraction` stores rational values exactly, so the reference avoids floating-point rounding. Python's `round` on a `Fraction` uses nearest-integer rounding with ties to even.

```python
from fractions import Fraction

qmin, qmax = -128, 127
scale = Fraction(1, 4)
zero_point = 5

def quantize(x):
    code = round(x / scale + zero_point)
    return min(qmax, max(qmin, code))

def dequantize(code):
    return scale * (code - zero_point)

def quantized_relu(code):
    return max(code, zero_point)

for q_input in range(qmin, qmax + 1):
    represented_input = dequantize(q_input)
    reference_output = max(represented_input, 0)
    q_reference = quantize(reference_output)
    q_actual = quantized_relu(q_input)
    assert q_actual == q_reference, (q_input, q_actual, q_reference)

print("All 256 input codes passed.")
```

This covers every scalar input code for one parameter configuration. Replacing `max(code, zero_point)` with `max(code, 0)` makes the test fail. The reference takes a different computational path from the kernel, so the comparison can catch that zero-point mistake.

The example checks the mathematical rule using Python integers; it does not exercise a device kernel, tensor layout, or fixed-width overflow. Those need tests against the actual implementation.

## Why the original floating-point input is a different reference

It may seem simpler to evaluate $f(x)$ on the original input and compare it with the quantized implementation. But the integer kernel receives $Q_x(x)$, which can discard information before the operation even begins.

Take $s_x=s_y=1$, $z_x=z_y=0$, $f(x)=2x$, and $x=0.49$. Use nearest-integer rounding for both quantizers and an integer range wide enough to avoid clipping. Then

$$
\begin{equation}
Q_x(x)=0.
\notag
\end{equation}
$$

The correct integer output is

$$
\begin{equation}
K(0)=Q_y(f(D_x(0)))=Q_y(0)=0.
\notag
\end{equation}
$$

Using the original input instead gives

$$
\begin{equation}
Q_y(f(0.49))=Q_y(0.98)=1.
\notag
\end{equation}
$$

The implementation can be correct while this comparison fails. The two paths applied the operation to different inputs: one saw $0$, and the other saw $0.49$.

For an original input $x$ in the domain of $f$, let $y_{\mathrm{impl}}=F_{\mathrm{int}}(x)$. Both $f(x)$ and $f(D_x(Q_x(x)))$ are then defined, and we can decompose the error as

$$
\begin{equation}
\underbrace{y_{\mathrm{impl}}-f(x)}_{\text{total deviation}}
=
\underbrace{y_{\mathrm{impl}}-F_{\mathrm{fake}}(x)}_{\text{implementation error}}
+
\underbrace{F_{\mathrm{fake}}(x)-f(x)}_{\text{quantization error}}.
\tag{10}
\end{equation}
$$

A tolerance check on the total deviation mixes two effects. A small total deviation does not establish that the implementation error is zero; the two terms could even partly cancel. For kernel correctness, compare against the chosen quantized specification. For model quality, measure the effect of quantization on representative inputs and application metrics.

## Exact arithmetic and floating-point references

The proof used exact real arithmetic. An FP32 reference program uses 32-bit floating-point arithmetic, which rounds intermediate results. Consequently, **an exact quantized implementation can disagree with an ordinary FP32 reference**.

### Relating the proof to Lei Mao's test

In Lei Mao's [testing procedure](https://leimao.github.io/article/Neural-Networks-Quantization/#Quantization-Implementation-Unit-Tests), step 6 runs an actual floating-point operation and step 7 runs the quantized implementation. Step 8 requires their integer output tensors to be bitwise identical. To connect that requirement to Equation (4), distinguish the exact specification from the executable reference:

$$
\begin{aligned}
K_{\mathrm{spec}}(q)&=Q_y\bigl(f(D_x(q))\bigr),\\
\operatorname{Ref}_{\mathrm{fp}}(q)
&=Q_y^{\mathrm{fp}}\bigl(f_{\mathrm{fp}}(D_x^{\mathrm{fp}}(q))\bigr).
\end{aligned}
$$

The superscripts and subscripts $\mathrm{fp}$ denote the actual finite-precision computations, including decoding and output quantization. Deriving agreement between a machine implementation and this reference by way of the exact specification involves two separate claims:

$$
\begin{aligned}
K_{\mathrm{machine}}(q)&=K_{\mathrm{spec}}(q),\\
\operatorname{Ref}_{\mathrm{fp}}(q)&=K_{\mathrm{spec}}(q).
\end{aligned}
$$

The first is the kernel-correctness claim being tested. The second is what makes the floating-point program an exact oracle for that claim. Equation (4) establishes neither implementation claim: the kernel and reference arithmetic each need their own justification. The counterexample below shows why the reference equality cannot be assumed from shared inputs alone.

A different contract can explicitly require $K_{\mathrm{machine}}=\operatorname{Ref}_{\mathrm{fp}}$ for a specified floating-point backend. Bitwise comparison then tests that contract directly, and an implementation satisfying the ideal real-arithmetic formula may fail it. The numerical contract determines which result is correct. The shared-input procedure is also one validation method among several: exact references, backend emulators, and direct implementation proofs can establish correctness under their respective assumptions.

### A small counterexample

Consider addition, $f(u,v)=u+v$, with integer inputs and quantization parameters

$$
\begin{equation}
q_u=q_v=1,\quad
s_u=2^{-1},\quad s_v=2^{-26},\quad
z_u=z_v=0.
\notag
\end{equation}
$$

Use $s_y=1$, $z_y=0$, nearest-even rounding, and an output range containing both $0$ and $1$. The represented inputs are

$$
\begin{equation}
u=\frac12,\qquad v=2^{-26}.
\notag
\end{equation}
$$

Both inputs are exactly representable in FP32. Their exact sum lies just above $0.5$, so the ideal output code is

$$
\begin{equation}
q_{\mathrm{ideal}}
=
R\left(\frac12+2^{-26}\right)
=
1.
\tag{11}
\end{equation}
$$

However, the distance from $0.5$ to the next larger FP32 value is $2^{-24}$. The added amount $2^{-26}$ is only one quarter of that distance. Under nearest-even floating-point rounding, the sum rounds back to $0.5$:

$$
\begin{equation}
\operatorname{fl}_{32}\left(\frac12+2^{-26}\right)
=
\frac12.
\notag
\end{equation}
$$

Here $\operatorname{fl}_{32}$ denotes rounding to FP32. Applying output quantization to that rounded sum gives

$$
\begin{equation}
q_{\mathrm{FP32}}=R(0.5)=0.
\tag{12}
\end{equation}
$$

You can reproduce the discrepancy without installing a numerical library:

```python
from fractions import Fraction
import struct

def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]

exact_sum = Fraction(1, 2) + Fraction(1, 2**26)
rounded_sum = fp32(fp32(0.5) + fp32(2.0**-26))

print(round(exact_sum))    # 1: quantize the exact sum
print(round(rounded_sum))  # 0: quantize after FP32 rounding
assert round(exact_sum) == 1 and round(rounded_sum) == 0
```

The explicit `fp32` conversion after addition models the FP32 result for these particular values. The example demonstrates two rounding stages: rounding the sum to a floating-point value, then rounding that value to an integer code. Even exactly represented inputs do not eliminate intermediate rounding error.

### The same discrepancy in the posted matrix-multiplication functions

The counterexample also fits a $1\times1$ matrix multiplication with bias. Use signed 8-bit codes, set every zero point to zero, and choose

$$
\begin{aligned}
X_q=W_q=b_q&=[1],\\
s_X&=\tfrac12,\qquad s_W=s_Y=1,\qquad s_b=2^{-26}.
\end{aligned}
$$

The represented computation is again $\tfrac12\cdot1+2^{-26}$. The table shows the values immediately before integer rounding on CPython 3.12.13 with NumPy 2.5.5. Both paths use identical integer arrays and Python `float` scales. An earlier run with NumPy 1.26.4 produced the same output codes.

| Path | Value before integer rounding | Output code |
| --- | --- | --- |
| Exact specification | $\tfrac12+2^{-26}$ | `[[1]]` |
| Posted quantized matrix-multiplication function | $\tfrac12+2^{-26}$ in FP64 | `[[1]]` |
| Posted FP32 reference path | $\tfrac12$ in FP32 | `[[0]]` |
{: .table-text-wrap}

All inputs decode exactly. The FP32 reference loses the small bias when adding it to $0.5$. The quantized path scales the integer accumulator in FP64, preserving the bias until integer rounding. Both the integer codes and their decoded outputs therefore differ between the paths for these inputs. Lei Mao's original random example uses different parameters.

The discrepancy also occurs when the bias uses accumulator units, $s_b=s_Xs_W$, with an INT32 bias code. Take a dot product of length $p=2048$, set all input codes to $-128$, all weight codes to $-64$, the bias code to $1$, and every zero point to zero. Choose $s_X=s_b=2^{-25}$ and $s_W=s_Y=1$. Then

$$
\begin{aligned}
T&=2048\cdot(-128)\cdot(-64)=2^{24},\\
r&=2^{-25}(T+1)=\tfrac12+2^{-25}.
\end{aligned}
$$

Both the dot product and the bias-adjusted integer accumulator fit INT32. The decoded products are powers of two and sum exactly to $0.5$ in this example. Adding the decoded bias lands halfway between adjacent FP32 values, so nearest-even floating-point addition returns $0.5$. The scaled accumulator gives the exact output code `1` and the FP32 reference gives `0`, even with the common bias-scale constraint.

#### When the two paths agree on the wrong code

Change just the bias scale in the first example from $2^{-26}$ to $2^{-55}$. The exact value is still above $1/2$. Now even the FP64 addition rounds back to $1/2$, so both paths emit code `0`. Both of step 8's equality assertions pass, although the ideal code is `1`.

The same failure is possible with an accumulator-unit bias. Let $k=2^{24}$, take a zero dot product and an INT32 bias code $c=k+1$. Set $s_X=s_b=(k-1)/2^{49}$, $s_W=s_Y=1$, $z_Y=63$, and all other zero points to zero. The exact argument to integer rounding is

$$
63+\frac{(k+1)(k-1)}{2^{49}}=63.5-2^{-49}.
$$

The ideal code is `63`. Adding the output zero point in FP64 rounds the argument to `63.5`. The FP32 path also reaches `63.5`, and both return the even code `64`. Each scale is exactly representable in FP32.

#### When only the posted quantized path is wrong

Take $p=2^{18}$ copies of $A_k=z_X=-128$ and $B_k=-64$ with $z_W=0$. Use zero bias, $s_X=s_W=2^{-16}$, $s_b=2^{-32}$, $s_Y=1$ and $z_b=z_Y=0$. Every activation decodes to zero, so every centered product and the FP32 result are exactly zero.

In the posted expansion of Equation (6), the raw INT32 dot product $2^{31}$ wraps to $-2^{31}$. On 64-bit NumPy the column sum produces an INT64 zero-point correction of $+2^{31}$. Subtracting it gives $-2^{32}$. Multiplying by $2^{-32}$ yields output code `−1` without clipping. The modular cancellation discussed after Equation (6) requires *all* of its terms to use the same modulus.

| Boundary case | Ideal code | Posted quantized path | Posted FP32 reference |
| --- | ---: | ---: | ---: |
| Independent bias, $1/2+2^{-26}$ | 1 | 1 | 0 |
| Accumulator-unit bias, $1/2+2^{-25}$ | 1 | 1 | 0 |
| Independent bias, $1/2+2^{-55}$ | 1 | 0 | 0 |
| Accumulator-unit bias, $63.5-2^{-49}$ | 63 | 64 | 64 |
| Zero centered dot, mixed-width correction | 0 | −1 | 0 |
{: .table-text-wrap}

The standalone reproduction checks all five triples against the rational oracle. It prints the normalized arguments and checks equality of both the codes and their decoded outputs. Run it from the repository root with Python 3.12 or later and the NumPy 2.x release pinned in `uv.lock`. [Reproduction script](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/leimao_gemm_counterexample.py) · [Project configuration](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/pyproject.toml)

```sh
cd tools/quantization-proof
uv run --locked python leimao_gemm_counterexample.py
```

### When small errors cannot change a code

For one output element, define the ideal value just before integer rounding, its ideal output code, and its distance to the nearest rounding boundary:

$$
\begin{aligned}
t&=\frac{f(D_x(q))}{s_y}+z_y,\\
q_*&=\operatorname{clip}_y(R(t)),\\
m(t)&=\operatorname{dist}\left(t,\mathbb Z+\tfrac12\right).
\end{aligned}
$$

Suppose the actual reference and implementation outputs have the form

$$
\begin{aligned}
q_{\mathrm{ref}}&=\operatorname{clip}_y(R(t+\delta_{\mathrm{ref}})),\\
q_{\mathrm{impl}}&=\operatorname{clip}_y(R(t+\delta_{\mathrm{impl}})).
\end{aligned}
$$

These expressions require finite values before rounding and the same final rounding rule, clipping range, and integer encoding. All errors from decoding, operator evaluation, scale conversion, and zero-point addition belong in the $\delta$ terms. Intermediate overflow or additional rounding stages must be accounted for in the error analysis.

For nearest-integer rounding with the same tie rule and output range, a sufficient condition for equal output codes is

$$
\begin{equation}
\boxed{
\max\bigl(
|\delta_{\mathrm{ref}}|,
|\delta_{\mathrm{impl}}|
\bigr)
<
\operatorname{dist}\left(t,\mathbb Z+\tfrac12\right).
}
\tag{13}
\end{equation}
$$

The expression on the right is the distance to the nearest half-integer rounding boundary, such as $0.5$ or $1.5$. If both errors are smaller than that distance, both computed values and $t$ lie in the same open rounding interval. All three round to the same integer, and applying the same clipping rule preserves equality.

To apply this result, establish error bounds $\lvert\delta_{\mathrm{ref}}\rvert\le\varepsilon_{\mathrm{ref}}$ and $\lvert\delta_{\mathrm{impl}}\rvert\le\varepsilon_{\mathrm{impl}}$, measured in output-code units. A conditional version of the bitwise agreement claim is then

$$
\begin{equation}
\boxed{
\max(\varepsilon_{\mathrm{ref}},\varepsilon_{\mathrm{impl}})<m(t)
\quad\Longrightarrow\quad
q_{\mathrm{ref}}=q_{\mathrm{impl}}=q_*.
}
\tag{14}
\end{equation}
$$

To certify a whole tensor using Equation (14), apply this sufficient condition to every output element. Equal codes subsequently produce identical floating-point bit patterns per element when decoded by the same deterministic implementation with the same parameters, data type, and floating-point environment.

For example, $t=2.2$ has margin $0.3$, so errors strictly below $0.3$ cannot change its code. At $t=2.5$, the margin is zero; exact ties need separate analysis using the tie rule. Equation (14) is sufficient, not necessary: clipping can also make different rounded integers produce the same final code.

The earlier counterexample explains why the strict inequality matters. There,

$$
\begin{aligned}
t&=\tfrac12+2^{-26},&m(t)&=2^{-26},\\
\delta_{\mathrm{ref}}&=-2^{-26},&\delta_{\mathrm{impl}}&=0.
\end{aligned}
$$

The reference error equals the margin and lands exactly on $0.5$. Ties-to-even produces code $0$, while the other path produces code $1$. Thus replacing $<$ by $\le$ in the general condition is invalid. Neither Equation (13) nor Equation (14) supplies a program's error bounds; those remain separate proof obligations.

Often only an estimate $\hat t$ of the ideal $t$ is available. Suppose $|t-\hat t|\le\eta$, with $\eta$ and both path error bounds in output-code units. Choose a nearest half-integer $h$ to $t$. The triangle inequality gives $m(\hat t)\le|\hat t-h|\le\eta+|t-h|=\eta+m(t)$. Thus $m(t)\ge m(\hat t)-\eta$, and Equation (14) gives

$$
\begin{equation}
\max(\varepsilon_{\mathrm{ref}},\varepsilon_{\mathrm{impl}})+\eta<m(\hat t)
\quad\Longrightarrow\quad q_{\mathrm{ref}}=q_{\mathrm{impl}}=q_*.
\tag{14a}
\end{equation}
$$

For example, let the exact value be $15/32$, the reference and estimate both be $12/32$, and the implementation's argument be $17/32$. The maximum path error $3/32$ is smaller than $m(\hat t)=4/32$, yet the paths round to `0` and `1`. Here $\eta=3/32$ and the true margin is $1/32$. Including $\eta$ correctly leaves the result uncertified. When computing the right side numerically, use a certified lower bound on $m(\hat t)$.

### When comparison with the reference establishes correctness

To justify a unit-test oracle, first establish the reference's code independently of the implementation under test. For example, the absolute error bound $|\delta_{\mathrm{ref}}|\le\varepsilon_{\mathrm{ref}}<m(t)$ for the reference path alone proves

$$
\begin{equation}
\operatorname{Ref}_{\mathrm{fp}}(q)=K_{\mathrm{spec}}(q).
\notag
\end{equation}
$$

For any candidate implementation $K$, equality substitution then gives

$$
\begin{equation}
\boxed{
K(q)=\operatorname{Ref}_{\mathrm{fp}}(q)
\iff
K(q)=K_{\mathrm{spec}}(q).
}
\tag{15}
\end{equation}
$$

Once exact arithmetic or an interval certificate establishes $K_{\mathrm{spec}}(q)=c$, compare the candidate directly with $c$. To use an existing floating-point program as the reference in Equation (15), first check that $\operatorname{Ref}_{\mathrm{fp}}(q)=c$ as well. For $1/2+2^{-26}$ the interval example below certifies `1`, while the actual FP32 reference returns `0`. No error bound on the candidate is needed. [Deterministic interval certificate](#a-deterministic-interval-certificate)

The equivalence applies input by input wherever reference validity has been proved. For a deterministic $K$, passing a tested subset $T$ establishes agreement on $T$. An exhaustive test or a separate proof can establish correctness on the full domain.

### A conditional bound of one code value

Without a certified rounding margin, a weaker conclusion is sometimes available. Keep the same nearest-integer rounding and clipping assumptions, and let $a=t+\delta_{\mathrm{ref}}$ and $b=t+\delta_{\mathrm{impl}}$ be the actual values before final rounding. Then

$$
\begin{equation}
\boxed{
|a-b|<1
\quad\Longrightarrow\quad
|q_{\mathrm{ref}}-q_{\mathrm{impl}}|\le1.
}
\tag{16}
\end{equation}
$$

Each nearest-integer rounding changes its argument by at most $1/2$, so

$$
\begin{equation}
|R(a)-R(b)|
\le |R(a)-a|+|a-b|+|b-R(b)|
<2.
\notag
\end{equation}
$$

The left side is an integer and is therefore at most $1$. Applying the same clipping function cannot increase the difference. A sufficient way to establish the premise is $\varepsilon_{\mathrm{ref}}+\varepsilon_{\mathrm{impl}}<1$, again in output-code units.

The strict premise matters here too: with ties-to-even, $a=0.5$ and $b=1.5$ are one unit apart but round to $0$ and $2$. If the output range contains both codes, clipping preserves that difference. Equation (16) therefore provides a conditional difference bound, not a general allowance for one-code discrepancies. It compares the two paths without establishing either one's correctness relative to the ideal specification.

### A deterministic interval certificate

The following elementary result certifies an expected output code from an interval. Its statement and proof use only order properties.

**Proposition.** Let $C$ be a nonempty set of integer codes with its usual order, and let $Q:\mathbb R\to C$ be a fixed, nondecreasing quantizer: $u\le v$ implies $Q(u)\le Q(v)$. Let $r$ be the exact scalar value to quantize, and suppose independently established finite bounds satisfy $a\le r\le b$. Then

$$
\begin{equation}
Q(a)\le Q(r)\le Q(b).
\tag{17}
\end{equation}
$$

If the endpoint codes coincide, $Q(a)=Q(b)=c$, the quantizer is constant on the entire interval:

$$
\begin{equation}
\boxed{\forall u\in[a,b],\quad Q(u)=c.}
\tag{18}
\end{equation}
$$

**Proof.** For any $u\in[a,b]$, monotonicity gives $Q(a)\le Q(u)\le Q(b)$. When both endpoints equal $c$, this becomes $c\le Q(u)\le c$, so $Q(u)=c$. Taking $u=r$ gives the certified expected code. No distributional or probabilistic assumption is needed.

The affine quantizer $Q_{s,z}(x)=\operatorname{clip}(R(x/s+z))$ satisfies the monotonicity hypothesis when its parameters are fixed, $s>0$, and $R$ is nondecreasing. Scale conversion, zero-point addition, rounding, and clipping then each preserve order. Standard nearest-integer rounding with a fixed tie convention, including ties-to-even, has this property. Integer-preserving rounding alone, as assumed for the earlier round-trip theorem, does not imply monotonicity; it is an explicit extra hypothesis here.

To use the certificate as a test oracle, establish the bounds and the endpoint codes independently of the candidate kernel. If the endpoints both give $c$, comparing the candidate's code with $c$ tests the exact quantization contract for that input, without assuming that the candidate is correct. If the endpoint codes differ, Equation (17) can still reject codes outside their range, but a code inside the range is not thereby certified as correct. For tensors, apply the argument to every output element.

The bounds must enclose the ideal value rigorously, and endpoint quantization must follow the specified arithmetic and tie rule. Interval arithmetic with outward rounding or exact rational arithmetic can provide such evidence; an ordinary floating-point evaluation of the endpoints needs its own justification. The proposition does not calculate those bounds.

For a self-contained example, take $Q$ to round to nearest with ties to even and clip to the signed 8-bit range $[-128,127]$, with scale $1$ and zero point $0$. Suppose a separate analysis encloses $r$ in $[\widehat r-\eta,\widehat r+\eta]$, where $\widehat r=\tfrac12+2^{-26}$.

- With $\eta=2^{-27}$, the endpoints are $\tfrac12+2^{-27}$ and $\tfrac12+3\cdot2^{-27}$. Both round to $1$, certifying that output code for every value in the interval.
- With $\eta=2^{-26}$, the endpoints are $\tfrac12$ and $\tfrac12+2^{-25}$. They quantize to $0$ and $1$, respectively. This interval does not determine a unique expected code; additional information about $r$ would be needed.

The same proof covers saturation plateaus. With this quantizer, $Q(128)=Q(130)=127$, so every real value in $[128,130]$ quantizes to $127$, even though the interval crosses integer-rounding boundaries.

### An executable GEMM certificate

The companion oracle constructs enclosures for rational GEMM, with separate weight, bias and output parameters per column. It validates nonempty matrix shapes, legal input codes, positive finite scales and nonempty code ranges. It checks tensor rank before iteration and requires a known scalar integer for each code. Boolean codes, extra singleton dimensions and masked values are rejected before conversion can hide them. [Oracle implementation](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/oracle.py)

For each output, it computes the centered dot product $T$ using unbounded Python integers. The interval passed to `check_interval` bounds the decoded output $r$ in real-value units. The function applies the output quantizer, including division by $s_Y$ and addition of $z_Y$. An interval already expressed in the code units of Equation (14) can be converted back with $r=s_Y(t-z_Y)$. At precision $b$, the GEMM oracle encloses a rational coefficient $v$ by outward rounding onto a dyadic grid.

$$
\begin{equation}
I_b(v)=\left[\frac{\lfloor 2^b v\rfloor}{2^b},\frac{\lceil 2^b v\rceil}{2^b}\right].
\notag
\end{equation}
$$

The decoded result is enclosed by $T I_b(s_Xs_W)+(c-z_b)I_b(s_b)$. Multiplication by a negative integer reverses the interval endpoints. Interval addition adds lower endpoints and upper endpoints separately.

A `Fraction` can retain a NumPy integer as its numerator or denominator. For example, rounding `Fraction(np.int32(256), 511)` outward at $b=24$ requires the numerator $256\cdot2^{24}=2^{32}$. With NumPy's default INT32 scalar arithmetic that product wraps to zero and gives a false enclosure. The oracle converts both components to Python `int` before arithmetic, so the enclosure and the exact fallback both use unbounded integers. The final quantizer evaluates both endpoints exactly with the stored output scale. This certifies the ideal GEMM result. FP32 accumulation needs separate bounds on its rounding errors.

`check_gemm` returns one of three verdicts for each element and for the tensor:

| Evidence | Verdict |
| --- | --- |
| Both endpoint codes are the candidate code | `pass` |
| The candidate code is outside the endpoint-code range | `fail` |
| Endpoint codes differ and the candidate lies within their range | `inconclusive` |
{: .table-text-wrap}

These endpoint verdicts apply to the built-in nearest-even affine output quantizer. For a custom encoder and a non-singleton interval, the interval step returns `inconclusive` and leaves `code_bounds` unset. Equal endpoint codes alone cannot establish monotonicity. For example, take $T=256$, $s_Xs_W=1/256$ and zero bias. A zero-bit coefficient enclosure gives the decoded interval $[0,256]$, which contains the exact result `1`. An INT8 wrapping encoder with output scale `1` and zero point `0` maps both endpoints to `0`, but maps the actual result to `1`. A singleton interval gives the exact input to any fixed deterministic encoder.

Any failing element makes the tensor fail. Otherwise any inconclusive element makes it inconclusive. With `exact_fallback=True`, the checker evaluates unresolved elements against the exact `DQ → products → sum + bias → Q` path, including the selected output encoder. This also resolves exact ties. When an input decoder is customized, the oracle encloses the directly decoded result to account for its arithmetic. Each element records the method used, the original code bounds when certified, and the expected code when known.

Run the standard-library demonstration from the repository root:

```sh
python tools/quantization-proof/demo_oracle.py
```

For the $\tfrac12+2^{-26}$ example, 24-bit coefficient enclosures give code bounds `[0, 1]`. Candidate `0` is inconclusive, while candidate `2` fails immediately. At 27 bits the endpoints both give `1`. Exact fallback at 24 bits rejects candidate `0` and accepts candidate `1`. This is a small correctness reference, not a throughput-optimized GEMM implementation; exact fallback can be expensive for large tensors.

### The backend may specify another arithmetic path

A deployment kernel may approximate a real scale ratio with an integer multiplier and a shift. The [gemmlowp implementation documentation](https://github.com/google/gemmlowp/blob/master/doc/quantization.md#implementation-of-quantized-matrix-multiplication) explains this approach. Such a kernel has additional rounding decisions that the exact formula alone does not describe.

[Jacob et al., Appendix B][jacob-quantization] give a concrete hardware example: the tie handling of ARM's `RSHL` instruction differs from their intended right-shift semantics and requires correction. Specifying the arithmetic therefore includes the behavior of the instructions used to implement it.

Decide which behavior a test is intended to enforce:

| Intended contract | Suitable reference and comparison |
| --- | --- |
| The exact quantization formula | Exact arithmetic where practical, or a reference with sufficient error analysis to establish the expected code. Compare codes exactly. |
| A backend's specified integer arithmetic | Model its multiplier, shifts, accumulation width, rounding order, and saturation. Compare exactly where the contract requires it. |
| A specification that permits numerical variation | Apply the specified per-operation tolerances and check model quality separately. |
{: .table-text-wrap}

LiteRT's [quantization specification](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec) explicitly allows for hardware deviations from bit-exact behavior and discusses tests with per-operation tolerances. This does not make arbitrary discrepancies acceptable; it makes the chosen contract essential to interpreting a failure.

Using FP64 instead of FP32 can reduce reference error, but higher precision alone does not prove exact agreement for every input. A result sufficiently close to a rounding boundary still needs analysis.

#### A concrete scalar backend arithmetic model

The companion [gemmlowp model](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/gemmlowp_model.py) specifies one path using the [upstream scalar INT32 primitives at revision `16e8662`](https://github.com/google/gemmlowp/blob/16e8662c34917be0065110bfcd9cc27d30f52fdf/fixedpoint/fixedpoint.h). It checks the centered accumulation and accumulator-unit bias, applies `SaturatingRoundingDoublingHighMul` with a nonnegative supplied multiplier, applies `RoundingDivideByPOT` with a supplied right shift from 0 to 31, adds the output zero point, then clips to INT8. Each non-saturating INT32 operation must fit. Multiplier selection and left shifts are outside this small model.

The high multiply resolves halfway cases toward positive infinity and the right shift resolves them away from zero. For accumulator `1`, multiplier $2^{30}$ and right shift `1`, the two stages produce `1` and then `1`. A single multiplication by the effective ratio $1/4$ with nearest-even rounding produces `0`.

The executable output stage also resolves an ambiguity in the upstream public header. With accumulator `-2`, multiplier $2^{30}$, right shift `1` and zero output offset, the high multiply gives `-1`. The header's positive-nudge formula would shift $(-1+1)$ to `0`. The implementation calls `RoundingDivideByPOT(-1, 1)` and returns `-1`. The Python model follows this executable stage. Upstream assumes arithmetic right shift for negative signed integers. The C++11 probe checks that `-3 >> 1` gives `-2` on the host. [Public header formula](https://github.com/google/gemmlowp/blob/16e8662c34917be0065110bfcd9cc27d30f52fdf/public/output_stages.h#L74-L85) · [Scalar output stage](https://github.com/google/gemmlowp/blob/16e8662c34917be0065110bfcd9cc27d30f52fdf/internal/output.h#L132-L143) · [Signed shift assumption](https://github.com/google/gemmlowp/blob/16e8662c34917be0065110bfcd9cc27d30f52fdf/fixedpoint/fixedpoint.h#L137-L143)

The upstream comparison compiles headers from the pinned revision in a temporary directory and checks 2,590 boundary and seeded cases against the Python model. It tests the individual primitives and runs the upstream fixed-point output stage followed by its INT8 saturating cast, including the negative halfway case above. The check covers scalar arithmetic on the host. Run it with `g++` and network access. [Comparison script](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/check_gemmlowp.py)

```sh
python tools/quantization-proof/check_gemmlowp.py
```

## Turning the proof into useful tests

A reference comparison is most useful when failures reveal which assumption broke. Alongside representative random inputs, include cases that exercise the numerical decisions explicitly:

| Test case | What it can reveal |
| --- | --- |
| Zero and nonzero zero points; codes just below and above $z$ | Incorrect zero-point subtraction or activation thresholds. |
| Halfway rounding cases, including negative values | A different tie rule or rounding order. |
| Values at and beyond the output range | Incorrect clipping, or integer wrapping before clipping. |
| Long dot products with large legal inputs | Overflow in products, accumulators, or zero-point corrections. |
| Different input/output scales and channel parameters | Incorrect requantization or parameters applied along the wrong axis. |
| The same integer output passed through each conversion path | Mismatched scales, data types, or dequantization behavior. |
{: .table-text-wrap}

Use independently checked quantization utilities for the reference. If both paths share a buggy helper, agreement can hide the defect. For a backend comparison, document the required arithmetic before choosing exact equality or a tolerance.

The operator boundaries must also match. If the implementation fuses matrix multiplication and an activation, construct a reference with the same intermediate rounding behavior. The unfused model's outputs can still be useful for model-quality evaluation, but they need not define the fused kernel's exact output codes.

[Nagel et al., Sections 2.3.2–2.3.3][nagel-white-paper] discuss activation fusion and hardware-dependent modeling of layers, including differences between simulated quantization and deployment behavior. These are reasons to check that the reference models the computation promised by the target implementation.

The [executable tests](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/test_oracle.py) exhaust all INT8 codes for several quantizers and ReLU zero points, check positive and negative ties, clipping plateaus, exact fallback and malformed inputs, and exercise INT32 accumulation boundaries. Eighty seeded small GEMM configurations vary shapes, zero points and channel scales; their enclosures are checked against independently decoded rational results at three interval precisions. These samples supplement the proofs rather than extending their scope.

The suite also deliberately omits a zero point, swaps channel parameters, changes a tie rule, rounds before adding bias, and wraps an output before clipping. Each mutation must be rejected on a targeted input. This checks fault detection as well as agreement on correct examples. The exact and interval paths share the output quantizer, so direct tests of its tie rule, scale interpretation, clipping and round-trip behavior remain necessary.

The oracle rejects boolean codes before integer conversion. In NumPy 2.2.6, `operator.index(np.bool_(True))` still returns `1` with a `DeprecationWarning`. In 2.5.5 it raises `TypeError`. A regression test passes a boolean tensor to a GEMM whose expected integer code is `1` and checks for the exception.

From the repository root, run the unit tests, all five GEMM boundary cases, the oracle demonstration and all Python code blocks in this article.

```sh
cd tools/quantization-proof
uv run --locked python verify.py --python-only
```

To update NumPy 2.x in the lockfile, run `uv lock --upgrade-package numpy` in this directory and repeat the checks. CI runs the Python suite on CPython 3.12, 3.13, 3.14 and 3.15. The 3.12 job also checks the pinned upstream C++ implementation and the Lean proofs. These checks run on relevant pull requests and before site deployment. Lean warnings fail the check. The axiom audit allows `propext`, `Classical.choice` and `Quot.sound`, and the workflow checks the committed dependency locks. [Verification workflow](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/.github/workflows/quantization-proof.yml)

## What unit tests establish

Let $\Omega$ be the legal input domain and $T$ the tested subset. Suppose $T\subsetneq\Omega$ and the output domain $C_y$ contains at least two legal outputs. An implementation $K:\Omega\to C_y$ can then match the specification on $T$ and fail elsewhere.

$$
\begin{equation}
\left[
\forall q\in T,\ K(q)=K_{\mathrm{spec}}(q)
\right]
\not\Rightarrow
\left[
\forall q\in\Omega,\ K(q)=K_{\mathrm{spec}}(q)
\right].
\notag
\end{equation}
$$

Pick an untested input $q_0\in\Omega\setminus T$. Define $K$ to return the specified output $K_{\mathrm{spec}}(q)$ everywhere except at $q_0$, where it returns a different legal output. It passes every test in $T$ and fails at $q_0$. If $C_y$ contains a single output, every implementation returning legal outputs already agrees with the specification on all of $\Omega$.

Here $K$ is a deterministic function. If a kernel permits several reduction orders, a match certifies the observed execution. For example, in FP32 with ties to even, $(2^{24}+1)-2^{24}$ gives `0` and $(2^{24}-2^{24})+1$ gives `1`. A guarantee for all executions must fix the order or cover every permitted schedule $\omega$ in $K(q,\omega)$, even when the input codes are exhaustively tested.

The ReLU example exhausts a small scalar domain for fixed parameters. Its algebraic proof covers all parameter choices satisfying the stated assumptions. For matrix multiplication, exhaustive tensor inputs are usually impractical, so algebraic derivation, boundary cases, randomized comparisons, and checks of the actual machine arithmetic provide complementary evidence.

Shared-input references test a specified numerical contract. Their expected equality must be justified by that contract and the arithmetic of both paths. A correct kernel can still belong to a model with poor prediction accuracy, and a model with good accuracy can still hide a kernel bug. Writing down the numerical contract lets each test answer a precise question.

## Related work and references

The Q/DQ construction and integer arithmetic used here have an established basis in quantization research and framework implementations. The following papers provide context for the numerical constructions and testing questions discussed here. Equations (4), (14), and (15) remain mathematical implications under this article's stated assumptions; the cited simulation schemes and framework tests do not establish an unconditional bitwise-agreement guarantee for arbitrary floating-point reference programs.

1. **Benoit Jacob et al.**, [*Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*][jacob-quantization], arXiv:1712.05877 (2017). Sections 2.2–2.4 develop integer matrix multiplication, zero-point corrections, and fused-layer arithmetic; Section 3 describes simulated quantization. Appendix B discusses instruction-level rounding details.
2. **Hao Wu et al.**, [*Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*][wu-integer-quantization], arXiv:2004.09602 (2020). Section 3.2 derives integer matrix multiplication from quantized operands, and Section 5.2 explicitly defines fake quantization through quantization and dequantization.
3. **Markus Nagel et al.**, [*A White Paper on Neural Network Quantization*][nagel-white-paper], arXiv:2106.08295 (2021). Section 2.3 explains quantization simulation, activation fusion, and modeling choices that affect agreement with deployed quantized computation.
4. **Xinyi Shi**, [*Beyond atol and rtol: Sound Test Oracles for Low-Precision GPU Kernels*][shi-test-oracles], arXiv:2610.38983. Section 4.8 and Lemma 5.2 relate numerical error bounds to intervals of possible outputs after final floating-point rounding, under explicit arithmetic and implementation assumptions. The connection to Equations (13)–(15) is the use of error bounds and rounding intervals to evaluate an implementation's outputs; the paper's results concern floating-point output intervals rather than the integer-code agreement studied here.

## Appendix: checking the proof with Lean

The [companion Lean project](https://github.com/zhiqwang/zhiqwang.github.io/tree/main/tools/quantization-proof) formalizes the exact-arithmetic claims using Lean 4.24.0 and Mathlib v4.24.0. The toolchain and dependency revisions are recorded in the project. Its [proof source](https://github.com/zhiqwang/zhiqwang.github.io/blob/main/tools/quantization-proof/QuantizationProof.lean) builds without `sorry`, Lean's placeholder for an unfinished proof. The proofs do not verify Lei Mao's NumPy functions or establish that a floating-point reference implements the exact specification.

### The core equivalence

Equation (4) needs only the input round-trip identity and output decoding injectivity. The central theorem is:

```lean
theorem correct_iff_fake
    {X Y Cx Cy : Type*}
    (Qx : X → Cx) (Dx : Cx → X)
    (Qy : Y → Cy) (Dy : Cy → Y)
    (f : X → Y) (K : Cx → Cy)
    (input_roundtrip : ∀ q, Qx (Dx q) = q)
    (output_injective : Function.Injective Dy) :
    (∀ q, K q = Qy (f (Dx q))) ↔
    (∀ x, Dy (K (Qx x)) = Dy (Qy (f (Dx (Qx x))))) := by
  constructor
  · intro h x
    rw [h (Qx x)]
  · intro h q
    apply output_injective
    simpa only [input_roundtrip] using h (Dx q)
```

Here `X` and `Y` are input and output value types, and `Cx` and `Cy` are code types. In the affine specialization, legal codes have the subtype `{q : ℤ // qmin ≤ q ∧ q ≤ qmax}`: each code carries a proof that it is in range. The types of `Qx`, `Qy`, and `K` therefore enforce legal outputs.

The first branch substitutes `Qx x` into integer correctness. The second applies output injectivity and specializes forward equivalence to `Dx q`, simplifying with the input round-trip identity. The affine part of the project proves these two hypotheses from the actual quantization definitions, including clipping, positive scales, and integer-preserving rounding.

### Which claims are checked?

| Article result | Lean declarations |
| --- | --- |
| Round trip (1) and decoding injectivity | `Affine.encode_decode`, `Affine.decode_injective` |
| Equivalence (4), including affine quantization | `correct_iff_fake`, `Affine.correct_iff_fake_affine` |
| Decoded-output difference (5) | `Affine.decoded_difference` |
| Dot-product expansion and requantization (6), (7) | `centered_dot_expansion`, `decoded_dot`, `matmul_reference_entry` |
| ReLU with matching parameters (9) | `Affine.relu_correct` |
| Error decomposition (10) | `error_decomposition` |
| Integer-rounding facts in (11), (12) | `exact_sum_and_half_round_differ` |
| Rounding stability within an open cell | `rounding_stable_in_cell`, `nearestEven_in_cell` |
| Equality to the ideal code under certified error bounds (14), in cell form | `quantized_paths_eq_of_error_bounds` |
| Estimated-center condition (14a), in cell form | `quantized_paths_eq_of_estimated_center` |
| Correctness-test equivalence (15) for a certified reference cell | `reference_test_iff_in_cell` |
| Conditional one-code difference bound (16) | `quantized_difference_le_one`, `nearestEven_error_le_half` |
| Deterministic interval enclosure and endpoint certificate (17), (18) | `quantizer_interval_enclosure`, `quantizer_interval_certificate` |
| Monotonicity and the certificate for the concrete nearest-even affine quantizer | `nearestEven_monotone`, `Affine.encode_monotone`, `nearestEvenAffine_interval_certificate` |
{: .table-text-wrap}

The rounding convention needs particular attention. Mathlib v4.24.0's [`round`](https://github.com/leanprover-community/mathlib4/blob/v4.24.0/Mathlib/Algebra/Order/Round.lean) rounds halfway cases toward positive infinity. The companion defines `nearestEven` separately and proves that it preserves integers and rounds points inside each open nearest-integer cell to its center. It also checks the counterexample to moving an integer zero point outside ties-to-even rounding.

For stability, the formalization uses an explicit cell $n-\tfrac12<t<n+\tfrac12$, with $n\in\mathbb Z$, and the margin

$$
\begin{equation}
m_n(t)=\min\left(t-\left(n-\tfrac12\right),\left(n+\tfrac12\right)-t\right).
\notag
\end{equation}
$$

Errors strictly below this margin leave both rounded values equal to $n$. For Equation (14a), Lean uses $|t-\hat t|\le\eta$ to bound both distances to the cell edges at the ideal value. The reference-test lemma uses the same cell margin and makes no correctness assumption about the candidate output. Inside the cell, the margin equals the distance to the nearest half-integer in Equation (13). The machine check uses the explicit cell form.

The one-code bound is proved from the nearest-rounding error bound $\lvert R(u)-u\rvert\le1/2$ and the fact that clipping cannot enlarge a difference. The project also proves this rounding bound for `nearestEven` and checks the two-code difference at the excluded endpoint $\lvert a-b\rvert=1$.

The generic interval-certificate lemmas take monotonicity as a hypothesis. The project also proves `nearestEven` monotone, lifts monotonicity through positive-scale affine encoding and clipping, and instantiates the certificate with `nearestEvenAffine`. Only the enclosure and endpoint-code equalities remain hypotheses in that concrete result. These Lean proofs do not verify the Python enclosure generator or the C++ backend comparison; those are separately tested executable artifacts.

The scope of the machine check follows the types: `ℝ` denotes exact real arithmetic, and `ℤ` denotes unbounded integers. Numerical error bounds enter the new theorems as hypotheses; the proofs do not derive them for a NumPy or device implementation. The formalization checks the two integer-rounding results in the FP32 example; the IEEE-754 addition that produces $0.5$ is demonstrated by the Python example and is not formalized here. Verifying a particular device kernel additionally requires a model of its arithmetic, overflow behavior, rounding order, and data access.

### Reproducing the check

With the pinned Lean toolchain, `uv`, `g++` and network access available, run these commands from the repository root. The cache command downloads the compiled dependencies needed by this project. Keep the committed `lake-manifest.json`; `lake update` is for an intentional dependency update, not part of this reproduction.

```sh
cd tools/quantization-proof
MATHLIB_NO_CACHE_ON_UPDATE=1 lake exe cache get Mathlib.Data.Real.Archimedean Mathlib.Data.Rat.Floor \
  Mathlib.Algebra.Order.Floor.Ring Mathlib.Algebra.BigOperators.Fin \
  Mathlib.Tactic.FieldSimp Mathlib.Tactic.Linarith \
  Mathlib.Tactic.NormNum Mathlib.Tactic.Ring
uv run --locked python verify.py --backend
```

The verifier runs `lake build`, rechecks the proof source with warnings treated as errors and requires axiom reports for an independent list of declarations covering the table above. It requires empty dependencies for `correct_iff_fake`, `quantizer_interval_enclosure` and `quantizer_interval_certificate`. Other reports may use only `propext`, `Classical.choice` and `Quot.sound`. This checks the mathematical implications for inputs satisfying their hypotheses. A deployed kernel still needs evidence that it implements the specification.

[pytorch-qmatmul]: https://github.com/pytorch/pytorch/blob/v2.5.1/test/quantization/core/test_quantized_op.py#L1180-L1189
[pytorch-convolution]: https://github.com/pytorch/pytorch/blob/v2.5.1/test/quantization/core/test_quantized_op.py#L5100-L5117
[mlir-quantization]: https://mlir.llvm.org/docs/Quantization/#integration-with-simulated-quantization-at-training-time
[jacob-quantization]: https://arxiv.org/html/1712.05877v1
[wu-integer-quantization]: https://arxiv.org/html/2004.09602v1
[nagel-white-paper]: https://arxiv.org/html/2106.08295v1
[shi-test-oracles]: https://arxiv.org/html/2610.38983v1
