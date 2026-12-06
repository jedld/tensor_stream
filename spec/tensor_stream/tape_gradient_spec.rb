require "spec_helper"

#
# Tape-based autodiff (TensorStream::Autodiff) must agree with the
# symbolic gradient program (validated numerically by
# numeric_gradient_check_spec). The tape covers the core numeric ops;
# any divergence here means a gradient kernel is wrong.
#
RSpec.describe "tape gradients" do
  let(:tf) { TensorStream }

  before(:each) do
    skip "tape gradients require numo-narray" unless TensorStream::Autodiff.enabled?
  end

  def max_abs_diff(a, b)
    a = a.flatten
    b = b.flatten
    raise "shape mismatch #{a.size} vs #{b.size}" if a.size != b.size

    a.zip(b).collect { |u, v| (u - v).abs }.max
  end

  # build f(x), tape gradients of reduce_sum(f) wrt x, compare against
  # the symbolic gradient program evaluated in the same graph
  def compare_tape_vs_symbolic(x_values, label = nil, tol = 1e-8, wrt = :input)
    tf.reset_default_graph
    x = tf.placeholder(:float64, shape: [x_values.size])
    y = yield(x)
    loss = tf.reduce_sum(y)

    target = wrt == :input ? x : wrt
    symbolic = tf.session.run(tf.gradients(loss, [target]), feed_dict: {x => x_values})[0]
    _loss_value, tape = tf.tape_gradients(loss, [target], feed_dict: {x => x_values})

    expect(max_abs_diff(Array(tape[0]), Array(symbolic))).to be < tol,
      "tape/symbolic gradient mismatch for #{label}"
  end

  describe "unary ops" do
    it("exp") { compare_tape_vs_symbolic([0.3, 1.2, 2.0, -1.5], :exp) { |x| tf.exp(x) } }
    it("log") { compare_tape_vs_symbolic([0.5, 1.5, 3.0, 7.25], :log) { |x| tf.log(x) } }
    it("tanh") { compare_tape_vs_symbolic([-1.0, -0.2, 0.4, 1.2], :tanh) { |x| tf.tanh(x) } }
    it("sigmoid") { compare_tape_vs_symbolic([-3.0, -0.5, 0.5, 3.0], :sigmoid) { |x| tf.sigmoid(x) } }
    it("sqrt") { compare_tape_vs_symbolic([0.25, 1.0, 4.0, 9.5], :sqrt) { |x| tf.sqrt(x) } }
    it("rsqrt") { compare_tape_vs_symbolic([0.25, 1.0, 4.0, 9.5], :rsqrt) { |x| tf.rsqrt(x) } }
    it("square") { compare_tape_vs_symbolic([-2.0, -0.5, 1.5, 3.0], :square) { |x| tf.square(x) } }
    it("reciprocal") { compare_tape_vs_symbolic([0.5, 1.5, -2.0, 4.0], :reciprocal) { |x| tf.reciprocal(x) } }
    it("negative") { compare_tape_vs_symbolic([-2.0, -0.5, 1.5, 3.0], :neg) { |x| tf.negative(x) } }
    it("sin") { compare_tape_vs_symbolic([0.1, 1.0, 2.5, 4.0], :sin) { |x| tf.sin(x) } }
    it("cos") { compare_tape_vs_symbolic([0.1, 1.0, 2.5, 4.0], :cos) { |x| tf.cos(x) } }
    it("relu") { compare_tape_vs_symbolic([-2.0, -0.5, 1.5, 3.0], :relu) { |x| tf.nn.relu(x) } }
    it("abs") { compare_tape_vs_symbolic([-2.0, -0.5, 1.5, 3.0], :abs) { |x| tf.abs(x) } }
    it("power") { compare_tape_vs_symbolic([0.5, 1.5, 2.0, 3.0], :pow) { |x| x**3 } }
  end

  describe "classification and shape ops" do
    def compare_2d(x_values, label, tol = 1e-8, &block)
      tf.reset_default_graph
      x = tf.placeholder(:float64, shape: [x_values.size, x_values[0].size])
      y = block.call(x)
      loss = tf.reduce_sum(y)

      symbolic = tf.session.run(tf.gradients(loss, [x]), feed_dict: {x => x_values})[0]
      _loss_value, tape = tf.tape_gradients(loss, [x], feed_dict: {x => x_values})
      expect(max_abs_diff(Array(tape[0]).flatten, Array(symbolic).flatten)).to be < tol,
        "tape/symbolic gradient mismatch for #{label}"
    end

    it "softmax" do
      compare_2d([[0.5, 1.0, 2.0], [-1.0, 0.25, 0.75]], :softmax) { |x| tf.nn.softmax(x) }
    end

    it "softmax_cross_entropy_with_logits_v2" do
      labels = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
      compare_2d([[1.5, -0.5, 0.25], [0.1, 2.0, -1.75]], :cross_entropy) { |x|
        tf.nn.softmax_cross_entropy_with_logits_v2(
          labels: tf.constant(labels, dtype: :float64), logits: x)
      }
    end

    it "log_softmax against hand-derived gradient" do
      tf.reset_default_graph
      row = [0.5, 1.0, 2.0]
      x = tf.constant([row])
      loss = tf.reduce_sum(tf.nn.log_softmax(x))
      _loss_value, tape = tf.tape_gradients(loss, [x])

      exps = row.collect { |v| Math.exp(v) }
      sum = exps.reduce(:+)
      probs = exps.collect { |v| v / sum }
      expected = probs.collect { |p| 1.0 - probs.size * p } # d sum(log_softmax)/dx_j = 1 - n*p_j
      expect(max_abs_diff(tape[0].flatten, expected)).to be < 1e-9
    end

    it "reshape" do
      tf.reset_default_graph
      x = tf.placeholder(:float64, shape: [4])
      y = tf.reshape(x, [2, 2])
      loss = tf.reduce_sum(y)
      symbolic = tf.session.run(tf.gradients(loss, [x]), feed_dict: {x => [1.0, 2.0, 3.0, 4.0]})[0]
      _lv, tape = tf.tape_gradients(loss, [x], feed_dict: {x => [1.0, 2.0, 3.0, 4.0]})
      expect(max_abs_diff(Array(tape[0]).flatten, Array(symbolic).flatten)).to be < 1e-9
    end

    it "index (first-axis selection)" do
      tf.reset_default_graph
      x = tf.placeholder(:float64, shape: [4])
      loss = tf.reduce_sum(x[0])
      symbolic = tf.session.run(tf.gradients(loss, [x]), feed_dict: {x => [1.0, 2.0, 3.0, 4.0]})[0]
      _lv, tape = tf.tape_gradients(loss, [x], feed_dict: {x => [1.0, 2.0, 3.0, 4.0]})
      expect(max_abs_diff(Array(tape[0]).flatten, Array(symbolic).flatten)).to be < 1e-9
    end
  end

  describe "binary ops with constants" do
    let(:c) { [2.5, -1.5, 3.0, 0.5] }
    let(:x) { [1.25, -2.0, 0.75, 4.5] }

    it("add") { compare_tape_vs_symbolic(x, :add) { |t| tf.add(t, tf.constant(c, dtype: :float64)) } }
    it("sub") { compare_tape_vs_symbolic(x, :sub) { |t| tf.subtract(t, tf.constant(c, dtype: :float64)) } }
    it("mul") { compare_tape_vs_symbolic(x, :mul) { |t| tf.multiply(t, tf.constant(c, dtype: :float64)) } }
    it("div") { compare_tape_vs_symbolic(x, :div) { |t| tf.div(t, tf.constant(c, dtype: :float64)) } }
  end

  describe "broadcasting" do
    it "scalar constant" do
      compare_tape_vs_symbolic([1.5, -2.0, 3.0], :scalar_mul) { |x| x * 2.5 }
    end

    it "chained broadcast" do
      compare_tape_vs_symbolic([1.5, -2.0, 3.0], :chain) { |x| tf.sigmoid(x * 2 + 0.5) * 3 }
    end
  end

  describe "reductions" do
    it "reduce_sum all" do
      compare_tape_vs_symbolic2d([1.5, -2.0, 0.5, 3.0, 1.0, -1.0], :sum_all) { |x| tf.reduce_sum(x) }
    end

    it "reduce_sum axis" do
      compare_tape_vs_symbolic2d([1.5, -2.0, 0.5, 3.0, 1.0, -1.0], :sum_axis) { |x| tf.reduce_sum(x, axis: 1) }
    end

    it "reduce_mean all" do
      compare_tape_vs_symbolic2d([1.5, -2.0, 0.5, 3.0, 1.0, -1.0], :mean_all) { |x| tf.reduce_mean(x) }
    end

    it "reduce_mean axis with keepdims" do
      compare_tape_vs_symbolic2d([1.5, -2.0, 0.5, 3.0, 1.0, -1.0], :mean_keep) do |x|
        tf.reduce_mean(x, 1, keepdims: true)
      end
    end
  end

  # helper for 2d inputs: placeholder [2,3], wrt the input itself
  def compare_tape_vs_symbolic2d(values, label, tol = 1e-8)
    tf.reset_default_graph
    x = tf.placeholder(:float64, shape: [2, 3])
    y = yield(x)
    loss = tf.reduce_sum(y)

    symbolic = tf.session.run(tf.gradients(loss, [x]), feed_dict: {x => values.each_slice(3).to_a})[0]
    _loss_value, tape = tf.tape_gradients(loss, [x], feed_dict: {x => values.each_slice(3).to_a})

    expect(max_abs_diff(tape[0], symbolic)).to be < tol,
      "tape/symbolic gradient mismatch for #{label}"
  end

  describe "matmul" do
    it "grad wrt both operands" do
      tf.reset_default_graph
      a_v = Array.new(4) { Array.new(3) { rand } }
      b_v = Array.new(3) { Array.new(5) { rand } }

      a = tf.placeholder(:float64, shape: [4, 3])
      b = tf.placeholder(:float64, shape: [3, 5])
      loss = tf.reduce_sum(tf.matmul(a, b))

      symbolic = tf.session.run(tf.gradients(loss, [a, b]), feed_dict: {a => a_v, b => b_v})
      _lv, tape = tf.tape_gradients(loss, [a, b], feed_dict: {a => a_v, b => b_v})

      expect(max_abs_diff(tape[0], symbolic[0])).to be < 1e-8
      expect(max_abs_diff(tape[1], symbolic[1])).to be < 1e-8
    end

    it "grad wrt operands with transpose_b" do
      tf.reset_default_graph
      a_v = Array.new(4) { Array.new(3) { rand } }
      b_v = Array.new(5) { Array.new(3) { rand } }

      a = tf.placeholder(:float64, shape: [4, 3])
      b = tf.placeholder(:float64, shape: [5, 3])
      loss = tf.reduce_sum(tf.matmul(a, b, transpose_b: true))

      symbolic = tf.session.run(tf.gradients(loss, [a, b]), feed_dict: {a => a_v, b => b_v})
      _lv, tape = tf.tape_gradients(loss, [a, b], feed_dict: {a => a_v, b => b_v})

      expect(max_abs_diff(tape[0], symbolic[0])).to be < 1e-8
      expect(max_abs_diff(tape[1], symbolic[1])).to be < 1e-8
    end
  end

  describe "variables and dense nets" do
    it "dense layer grads match symbolic" do
      tf.reset_default_graph
      srand 42
      xs = Array.new(20) { Array.new(6) { rand } }

      x = tf.placeholder(:float32, shape: [nil, 6])
      w = tf.variable(tf.truncated_normal([6, 4], stddev: 1), name: "w")
      b = tf.variable(tf.zeros([4]), name: "b")
      y = tf.matmul(x, w) + b
      loss = tf.reduce_mean(tf.square(y - 0.5))

      sess = tf.session
      sess.run(tf.global_variables_initializer)

      sym_sess = tf.session
      sym = sym_sess.run(tf.gradients(loss, [w, b]), feed_dict: {x => xs})
      _lv, tape = tf.tape_gradients(loss, [w, b], feed_dict: {x => xs})

      expect(max_abs_diff(tape[0], sym[0])).to be < 1e-5
      expect(max_abs_diff(tape[1], sym[1])).to be < 1e-5
    end

    it "two layer sigmoid net grads match symbolic" do
      tf.reset_default_graph
      srand 7
      xs = Array.new(15) { Array.new(5) { rand } }

      x = tf.placeholder(:float32, shape: [nil, 5])
      w1 = tf.variable(tf.truncated_normal([5, 8], stddev: 0.5), name: "w1")
      b1 = tf.variable(tf.zeros([8]), name: "b1")
      w2 = tf.variable(tf.truncated_normal([8, 3], stddev: 0.5), name: "w2")
      b2 = tf.variable(tf.zeros([3]), name: "b2")

      hidden = tf.nn.relu(tf.matmul(x, w1) + b1)
      logits = tf.matmul(hidden, w2) + b2
      loss = tf.reduce_mean(tf.square(logits - 0.3))

      sess = tf.session
      sess.run(tf.global_variables_initializer)
      params = [w1, b1, w2, b2]

      sym = tf.session.run(tf.gradients(loss, params), feed_dict: {x => xs})
      _lv, tape = tf.tape_gradients(loss, params, feed_dict: {x => xs})

      params.each_with_index do |p, i|
        expect(max_abs_diff(tape[i], sym[i])).to be < 1e-5, "mismatch for #{p.name}"
      end
    end
  end

  describe "error handling" do
    it "raises when no gradient path exists (unsupported op)" do
      tf.reset_default_graph
      x = tf.placeholder(:float32, shape: [4])
      y = tf.floor(x) # no tape kernel registered for floor
      loss = tf.reduce_sum(y)

      expect do
        tf.tape_gradients(loss, [x], feed_dict: {x => [-1.0, 2.0, -3.0, 4.0]})
      end.to raise_error(/no tape gradient path/)
    end

    it "stop_gradient blocks the path" do
      tf.reset_default_graph
      x = tf.placeholder(:float32, shape: [4])
      loss = tf.reduce_sum(tf.stop_gradient(x * 2.0))

      expect do
        tf.tape_gradients(loss, [x], feed_dict: {x => [1.0, 2.0, 3.0, 4.0]})
      end.to raise_error(/no tape gradient path/)
    end
  end
end
