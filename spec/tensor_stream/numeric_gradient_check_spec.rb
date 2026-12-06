require "spec_helper"

#
# Numerical gradient checks: compare analytic gradients produced by
# MathGradients against central differences on the forward function.
#
# This is the framework level correctness net for autodiff; it validates
# both the symbolic gradient programs today and any future tape based
# implementation.
#
RSpec.describe "numeric gradient checks" do
  let(:tf) { TensorStream }
  EPS = 1e-6

  def check_gradient(op_name, x_values, tol = 1e-5)
    tf.reset_default_graph
    x = tf.placeholder(:float64, shape: [x_values.size])
    y = yield(x)
    loss = tf.reduce_sum(y)
    grad = tf.gradients(loss, [x])[0]

    sess = tf.session
    analytic = sess.run(grad, feed_dict: { x => x_values })
    numeric = x_values.each_index.map do |i|
      up = x_values.dup
      down = x_values.dup
      up[i] += EPS
      down[i] -= EPS
      l_up = sess.run(loss, feed_dict: { x => up })
      l_down = sess.run(loss, feed_dict: { x => down })
      (l_up - l_down) / (2 * EPS)
    end

    max_diff = analytic.zip(numeric).collect { |a, n| (a - n).abs }.max
    expect(max_diff).to be < tol,
      "gradient mismatch for #{op_name}: max abs diff #{max_diff} (analytic #{analytic}, numeric #{numeric})"
  end

  describe "unary ops" do
    it("exp") { check_gradient(:exp, [0.3, 1.2, 2.0, -1.5]) { |x| tf.exp(x) } }
    it("log") { check_gradient(:log, [0.5, 1.5, 3.0, 7.25]) { |x| tf.log(x) } }
    it("sigmoid") do
      check_gradient(:sigmoid, [-3.0, -0.5, 0.5, 3.0]) { |x| tf.sigmoid(x) }
    end
    it("tanh") { check_gradient(:tanh, [-1.0, -0.2, 0.4, 1.2]) { |x| tf.tanh(x) } }
    it("sqrt") { check_gradient(:sqrt, [0.25, 1.0, 4.0, 9.5]) { |x| tf.sqrt(x) } }
    it("rsqrt") { check_gradient(:rsqrt, [0.25, 1.0, 4.0, 9.5]) { |x| tf.rsqrt(x) } }
    it("square") { check_gradient(:square, [-2.0, -0.5, 1.5, 3.0]) { |x| tf.square(x) } }
    it("reciprocal") do
      check_gradient(:reciprocal, [0.5, 1.5, -2.0, 4.0]) { |x| tf.reciprocal(x) }
    end
    it("neg") { check_gradient(:neg, [-2.0, -0.5, 1.5, 3.0]) { |x| tf.negative(x) } }
    it("sin") { check_gradient(:sin, [0.1, 1.0, 2.5, 4.0]) { |x| tf.sin(x) } }
    it("cos") { check_gradient(:cos, [0.1, 1.0, 2.5, 4.0]) { |x| tf.cos(x) } }
    it("atan") { check_gradient(:atan, [-2.0, -0.5, 0.5, 2.0]) { |x| tf.atan(x) } }
    it("relu") { check_gradient(:relu, [-2.0, -0.5, 1.5, 3.0]) { |x| tf.nn.relu(x) } }
    it("power") { check_gradient(:pow, [0.5, 1.5, 2.0, 3.0]) { |x| x**3 } }
  end

  describe "binary ops with constant vector" do
    let(:c) { [2.5, -1.5, 3.0, 0.5] }
    let(:x) { [1.25, -2.0, 0.75, 4.5] }

    it("add") do
      check_gradient(:add, x) { |t| tf.add(t, tf.constant(c, dtype: :float64)) }
    end
    it("sub") do
      check_gradient(:sub, x) { |t| tf.subtract(t, tf.constant(c, dtype: :float64)) }
    end
    it("mul") do
      check_gradient(:mul, x) { |t| tf.multiply(t, tf.constant(c, dtype: :float64)) }
    end
    it("div") do
      check_gradient(:div, x) { |t| tf.div(t, tf.constant(c, dtype: :float64)) }
    end
  end
end
