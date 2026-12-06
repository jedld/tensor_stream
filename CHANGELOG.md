# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.4.0] - 2026-12-06

### Performance
- Axis-wise `reduce_sum`/`reduce_prod`/`reduce_mean` now run through
  numo-narray kernels (`na.sum(axis)` etc.) instead of ruby row
  reductions: ~5-7x faster (reduce_sum 1000x100: 68ms -> 11ms).
- Fused numo kernels for `softmax`, `log_softmax`,
  `softmax_cross_entropy_with_logits(_v2)` and
  `sparse_softmax_cross_entropy_with_logits` (max-shift stable, row
  batched): cross entropy 1000x100 116ms -> 24ms, log_softmax 47ms ->
  14ms; gradients of cross entropy follow through the fused backprop
  buffer (122ms -> 37ms).
- `bias_add` / `bias_add_grad` use numo broadcasting / axis sums
  (37ms -> 13ms at 1000x100).
- `gather` (embedding lookup along axis 0) uses numo row indexing,
  verified identical to the boxed path including negative indexes.
- New benchmark: `bench/nn_bench.rb` (NN layer hot paths).

### Fixed
- `NumoBuffer.float_operand?` called the non-existent
  `Numo::NArray#float_type?`, so buffer operands always raised into
  the rescue: the float fast path for `div`/`pow` never ran (now ~4x
  faster) and int-int div/pow fell back to the ruby path by accident
  rather than by design.
- `reduce_mean` of float tensors with numo enabled (the axis fast
  path was previously not reached).
- `EvaluatorUtils.get_evaluator_classes` memoized the evaluator class list
  globally on the utility class, so creating one Session with a specific
  evaluator (e.g. `tf.session(:ruby_evaluator)`) pinned every later
  Session process-wide. Names now resolve per call and accept `:ruby` /
  `:opencl` (bare) in addition to `:ruby_evaluator` style names.
- The eager runtime now explicitly pins the ruby evaluator for its
  session; eager evaluation never routes through foreign evaluators
  (OpenCL buffers do not interoperate with the eager value/tape
  pipeline).

## [1.3.0] - 2026-12-06

### Added
- Tape gradient kernels for classification: `softmax`, `log_softmax`,
  `softmax_cross_entropy_with_logits(_v2)` (uses the fused backprob the
  evaluator already computes), `index` (tuple selection and first-axis
  indexing), `reshape`, and `abs`. Eager `fit_eager` now trains
  classifiers end to end (verified step-for-step against graph-mode
  symbolic Adam, 80%+ accuracy on a 3-class toy problem).
- Tape gradient specs for the new kernels (softmax/cross-entropy vs the
  symbolic program, hand-derived log_softmax, reshape, index).

### Fixed
- Symbolic gradient of `index` silently produced **zero** gradients when
  the indexed tensor came from a placeholder/variable (the op-level
  shape is unknown for those; the declared shape from op options is now
  used as fallback).
- `Session#prepare_evaluators` crashed when a gradient program stored a
  multi-gradient array as a graph node; non-Tensor node entries are now
  skipped during device placement scans.

## [1.2.0] - 2026-12-06

### Added
- Layers API (`TensorStream.layers.dense`): fully connected layers with
  trainable kernel/bias variables, named variable reuse across forward
  rebuilds, and symbol activations (relu/sigmoid/tanh/softmax).
- `TensorStream.fit_eager(optimizer, steps:) { loss }`: full eager tape
  training loop (forward rebuild + tape backprop + optimizer apply),
  returning per-step losses.
- Optimizer factory helpers (`tf.train.adam_optimizer`,
  `momentum_optimizer`, `gradient_descent_optimizer`, `rmsprop_optimizer`,
  `adagrad_optimizer`, `adadelta_optimizer`).
- `bench/eager_bench.rb`: eager vs deferred timings; tape-based eager
  training beats deferred symbolic gradients (~324ms vs ~445ms for 20
  Adam steps on a 100x50->32->10 dense net).

## [1.1.0] - 2026-12-06

### Added
- **Tape based reverse-mode autodiff** (`TensorStream.tape_gradients`):
  records evaluated ops during the forward pass and backpropagates with
  op-local Numo gradient kernels. No gradient program is added to the
  graph and forward values are not re-evaluated, so it runs ~2x faster
  than the symbolic tf.gradients pipeline for supported ops (see
  bench/tape_bench.rb). Covers elementwise math, relu/max, matmul
  (with transposes), sum/mean reductions and broadcasting; unsupported
  ops raise instead of silently returning wrong gradients. Requires
  numo-narray. This is the gradient path for the eager mode below.
- **Eager execution (Phase 3)**: `TensorStream.enable_eager_execution` now
  evaluates every operation at creation time (TF2-style). Constants, math,
  broadcasting, matmul, and variable ops all return immediate values via
  `tensor.value`; variables initialize at creation (no
  `global_variables_initializer` session run needed), and `assign` /
  `assign_add` / `assign_sub` update reads in place. `TensorStream.run`
  returns eager values directly. Placeholders are rejected in eager mode
  (use deferred graphs or feed constants).
- `TensorStream.with_tape` captures gradients during eager execution using
  the `Autodiff::Tape` (requires numo-narray); tape gradients match the
  symbolic gradient program on random dense models.
- `Optimizer#apply_tape_gradients` applies tape gradient values with any
  built-in optimizer (Adam, momentum, RMSProp, ...) in eager mode; eager
  Adam training matches graph-mode Adam bit for bit.
- Every variable creation path (`tf.variable`, `get_variable`, optimizer
  slots, `global_step`) initializes eagerly; shape-dependent initializer
  ops are re-evaluated once the variable shape is stamped onto them.

### Fixed
- Eager caching: variable reads are now invalidated whenever a mutating
  op runs, so optimizer slots (`m`, `v`, beta powers) no longer use stale
  values inside the eager evaluator context.
- Symbolic `mat_mul` gradient generation raised `NameError` (`ta`/`tb`
  undefined for `transpose_b: true` inputs) — gradient programs for
  expressions containing matrix multiplication now build.
- Tape cross-validation fixed a sign error in the `rsqrt` gradient kernel
  (`rsqrt_grad` evaluated +0.5*grad*y^3 instead of -0.5*grad*y^3), which
  also corrupted gradients through composite ops such as
  `nn.l2_normalize`; affected table specs were corrected against
  central-difference verified values and `rsqrt` joined the numeric
  gradient-check suite.
- `Graph#reset` now clears eager execution state and the eager value cache
  so graph names cannot collide across resets.

### Tests
- Tape gradient suite comparing against the symbolic gradient program for
  29 op/graph configurations; eager execution suite (16 examples).

## [1.0.11] - 2026-12-06
- [PERFORMANCE] - Numo::NArray buffer fast path for elementwise binary ops
  and matmul in the ruby evaluator (matmul 250x250 ~67x faster, elementwise
  ops ~3x, dense training step ~2x; see bench/math_bench.rb)
- [PERFORMANCE] - Buffer native evaluator values (phase 1.5): constants,
  placeholder feeds, arithmetic and matmul results are flat typed Numo
  buffers inside the evaluator; values convert to nested ruby arrays only
  at API boundaries (Session#run results, checkpoint packing, OpenCL
  buffers, non-migrated op fallbacks). Chained math graphs run ~15x faster
  than the boxed representation (50-op chain, 250x250: 0.98s -> 0.065s);
  unary math ops (exp/log/tanh/sigmoid/sqrt...) now run on Numo::NMath
  kernels (~4x); dense training step ~2.6x faster than the 1.0.9 ruby path
- [TESTS] - Numerical gradient check suite validating analytic gradients
  against central differences (17 ops)
- [DEPENDENCY] - `numo-narray` supported as an optional accelerator gem for
  the ruby evaluator fast path (pure ruby fallback when absent)

## [1.0.10] - 2026-12-06
- [BUG FIX] - Fix Ruby 3+ keyword argument separation error in `cons`/`i_cons` op helpers (cause of the majority of spec failures)
- [BUG FIX] - Fix YAML graph loading on Psych 4+ (`YAML.safe_load` keyword arguments)
- [BUG FIX] - Opt-in arithmetic monkey patch: `x / tensor` performed multiplication instead of division (`monkey_patches/op_patch.rb`)
- [BUG FIX] - Replace removed `File.exists?` with `File.exist?`
- [DEPENDENCY] - Declare `matrix`, `ostruct` and `base64` as runtime dependencies (removed from the standard library on Ruby >= 3.4)
- [DEPENDENCY] - Require `concurrent-ruby >= 1.3.2`, update rake to 13, drop `byepry`, `standard` and the `tensor_stream-opencl` dev dependency (it pins tensor_stream 1.0.7)
- [BUILD] - GitHub Actions CI for Ruby 3.1 - 3.4 (OpenCL specs excluded); remove dead Travis and CircleCI configs
- [BUILD] - Set `required_ruby_version >= 3.1`; modernize `.rubocop.yml` for RuboCop 1.x

## [1.0.9] - 2020-12-27
- [BUG FIX] - Fix `assign_sub` and add variable ops to non constant operations
- [BUG FIX] - Fix Yaml loader and specs
- [INTERNAL] - Refactor variable storage management
- [INTERNAL] - Convert placeholder to ops if needed

## [1.0.8] - 2019-06-13
- [NEW] - Support for jpeg decoding
- [BUG FIX] - Bug fix for grayscale jpg images

## [1.0.7] - 2019-04-08
- [NEW]    - Support for nn.embedding_lookup
- [NEW]    - l2_normalize, dynamic_partition
- [NEW OP] - New Ops: rsqrt, top_k, strided_slice
- [NEW]    - Support for ranges in tensors (e.g. t[0...2] via strided slice)
- [SAMPLES] - Add samples for handling word vectors

## [1.0.5] - 2019-03-20
- [BUG FIX] - Fix not wrapping a stack op on some arrays. Should fix rnn sample
 
## [0.9.10] - 2019-01-02
- [BUG FIX] - remove pry-byebug include (Thanks @samgooi4189)
- Update Changelog for 0.9.9

## [0.9.9] - 2019-01-01
- Basic Object mixins for Integer, Float, Array to improve model syntax
- Internal code changes to improve model serialization

## [0.9.8] - 2018-11-25
- [BUG FIX] - conv2d, conv2d_backprop_filter, conv2d_backprop_input -> stride support bug fixes

## [0.9.6] - 2018-11-18
- [NEW OP] Convolutional networks - conv2d, conv2d_backprop_filter, conv2d_backprop_input
- [IMAGE] Exposed image resampling options
- [BUG FIX] fix argmin, argmax handling of NaN values
 
## [0.9.5] - 2018-11-05
- [NEW OP] assert_equal, relu6
- [TRAINING] learning_rate_decay, dropout
- [BUG FIX] argmin, argmax now works properly
- [BUG FIX] shape inference fixes

## [0.9.2] - 2018-10-19
- Add profiling support
- Make sure sparse ruby arrays are caught
- Enhancements to support multi-gpu execution

## [0.9.1] - 2018-10-19
- Bug fix release

## [0.9.0] - 2018-10-05
- Bug fix release for OpenCL gem

## [0.8.6] - 2018-09-11

### Added
- [TRAINING] Added RMSPropOptimizer, AdagradOptimizer
- [NEW OP] shape_n, sparse_softmax_cross_entropy_with_logits, split, unstack
- Added RNN sample

### Fixes
- Fixed gradient computation when passing an array of tensors to a function
- Added gradients for various other ops

## [0.8.5] - 2018-09-06

### Added
- [TRAINING] Added AdadeltaOptimizer
- [NEW OP] squeeze, encode_png, decode_png

### Others
- The OpenCL evaluator has now been decoupled and is not on its own gem (tensor_stream-opencl)

## [0.8.1] - 2018-08-30
- [TRAINING] Added AdamOptimizer

## [0.8.0] - 2018-08-29
### Added
- [TRAINING] Added new supported optimizer, MomentumOptimizer loosely based on tensorflow's implementation (with nesterov support)
- [NEW OP] fill, stack, atan, cumprod, gather, invert_permutation, setdiff1d

### Fixes
- Fixed device delegator where it does not pick the correct evaluator to use in some cases
- [GRADIENTS] Properly implement gradient computation for prod, tile, transpose
- Fixed gradient computation for softmax_cross_entropy_with_logits_v2 (now based on tensorflow's implementation)

## [0.7.0] - 2018-08-08
### Added
- [NEW OP] expand_dims, min, acos, asin, add_n
- Add parse_from_string support. Parse tensorflow pbtext files into tensor_stream

### Fixes
- Tweaks to GradientDescentOptimizer to expose additional methods based on tensorflow

## [0.6.0] - 2018-07-21
### Added
- [NEW OP] fill, floor_div, dynamic_stitch, mod, range, size, squared_difference

### Fixes
- [General] Some auto-differentation fixes
- [softmax_cross_entropy_with_logits_v2] Use numerically stable way of calculating values
- Other fixes related to shape computation

## [0.5.1] - 2018-06-27
### Added
- Added support for control_dependencies
- [NEW OP] floor, ceil

### Fixes
- fixed variable assignment of value sometimes not working
- variable assignment now checks for data types properly

## [0.5.0] - 2018-06-25
### Added
- [OpenCL] boolean types now use short by default
- [OpenCL] Supported multiple OpenCL devices in one model
- Added support for tf.device to alter device placement when using OpenCL
- Internal changes to allow placement of tensor nodes to specific evaluators/devices

### Fixes
- removed dependency on SciRuby distribution for the pure ruby evaluator for better compatibility

## [0.4.1] - 2018-06-17
### Fixes
- [OpenCL] disable program writes to /tmp

## [0.4.0] - 2018-06-17
### Added
- Allow float64, int16 datatypes for the OpenCL evaluator
- Various bug fixes
- Tweaked data type checking to be more tensorflow like
- initial work on docs
- [OpenCL] tweaked best device detector
- [NEW OP] Added op softmax_cross_entropy_with_logits
- [NEW OP] check_numerics
### Fixes
- fixed/improved softmax behavior


## [0.3.0] - 2018-06-05
### Added
- hardware acceleration using OpenCL
- working nearest neighbor sample (use opencl evaluator for best performance)

## [0.2.0] - 2018-05-27
### Added
- working logistic regression sample
- reworked auto differentiation, fix a number of bugs related to auto differentiation, smaller derivative programs
- alpha support for saving to pbtext format, added graphml generation
- significant number of ops added
- ops that support broadcasting now work better
