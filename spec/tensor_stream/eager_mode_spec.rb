require "spec_helper"

RSpec.describe "eager execution" do
  let(:tf) { TensorStream }

  before(:each) do
    tf.enable_eager_execution
  end

  describe "immediate evaluation" do
    it "constants and arithmetic carry values" do
      x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
      y = x * 2
      expect(y.value).to eq([[2.0, 4.0], [6.0, 8.0]])
    end

    it "matmul evaluates immediately" do
      x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
      expect(tf.matmul(x, x).value).to eq([[7.0, 10.0], [15.0, 22.0]])
    end

    it "unary math ops evaluate immediately" do
      x = tf.constant([0.0])
      expect(tf.sigmoid(x).value).to eq([0.5])
      expect(tf.exp(x).value).to eq([1.0])
    end

    it "chained ops carry values through intermediates" do
      x = tf.constant([1.0, 2.0])
      y = (tf.exp(x - 1) * 3).round
      expect(y.value).to eq([3.0, 8.0]) # e^0*3=3, e^1*3 rounded -> 8
    end

    it "broadcasting works" do
      x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
      expect((x + [10.0, 20.0]).value).to eq([[11.0, 22.0], [13.0, 24.0]])
    end

    it "TensorStream.run returns values directly" do
      z = tf.zeros([2, 2])
      expect(tf.run(z)).to eq([[0.0, 0.0], [0.0, 0.0]])
      a = tf.constant(1.0)
      b = tf.constant(2.0)
      expect(tf.run(a, b)).to eq([1.0, 2.0])
    end

    it "placeholders are rejected in eager mode" do
      expect { tf.placeholder(:float32, shape: [nil, 2]) }.to raise_error(/Placeholder cannot be used/)
    end
  end

  describe "variables" do
    it "are initialized at creation" do
      w = tf.variable(tf.zeros([3]), name: "w")
      expect(w.value).to eq([0.0, 0.0, 0.0])
    end

    it "read the updated value after assign" do
      w = tf.variable(tf.zeros([2]), name: "w")
      w.assign([3.0, 4.0])
      expect(w.value).to eq([3.0, 4.0])
    end

    it "ops created after assign observe the new value (read cache invalidated)" do
      w = tf.variable(tf.zeros([2]), name: "w")
      before = w * 1.0
      expect(before.value).to eq([0.0, 0.0])
      w.assign([5.0, 6.0])
      after = w * 1.0
      expect(after.value).to eq([5.0, 6.0])
    end

    it "assign_add mutates in place" do
      w = tf.variable(tf.constant([1.0, 2.0]), name: "w")
      w.assign_add([10.0, 20.0])
      expect((w + 0).value).to eq([11.0, 22.0])
    end
  end

  describe "graph reset" do
    it "clears the eager value cache so names cannot collide across resets" do
      w = tf.variable(tf.zeros([2]), name: "w")
      expect(w.value).to eq([0.0, 0.0])

      tf.reset_default_graph
      tf.enable_eager_execution
      w2 = tf.variable(tf.constant([9.0, 9.0]), name: "w")
      expect(w2.value).to eq([9.0, 9.0])
      expect((w2 * 1.0).value).to eq([9.0, 9.0])
    end
  end

  describe "variable creation paths" do
    it "initializer-object variables (get_variable/global_step) initialize eagerly" do
      step = tf.train.create_global_step
      expect(step.value).to eq(0)
      step.assign_add(1)
      expect(step.value).to eq(1)

      v = tf.get_variable("gl", shape: [3], initializer: tf.zeros_initializer)
      expect(v.value).to eq([0.0, 0.0, 0.0])
    end
  end

  describe "tape gradients in eager mode" do
    before(:each) do
      skip "tape gradients require numo-narray" unless TensorStream::Autodiff.enabled?
    end

    it "with_tape raises outside eager mode" do
      tf.disable_eager_execution
      expect { tf.with_tape { nil } }.to raise_error(/requires eager execution/)
    end

    it "computes variable gradients for a linear model" do
      x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
      w = tf.variable(tf.constant([[1.0, 0.0], [0.0, 1.0]]), name: "w")
      b = tf.variable(tf.zeros([2]), name: "b")

      tf.with_tape do |tape|
        loss = tf.reduce_mean(tf.square(tf.matmul(x, w) + b))
        grad_w, grad_b = tape.gradients(loss, [w, b], loss.value)

        # d mean(y^2)/dx_j = 2 * sum_i(y_i * dx_i/dx_j) / 4
        expect(grad_w).to eq([[5.0, 7.0], [7.0, 10.0]])
        expect(grad_b).to eq([2.0, 3.0])
      end
    end

    it "eager tape gradients match the symbolic gradient program" do
      xs = Array.new(10) { Array.new(5) { rand } }
      ys = Array.new(10) { Array.new(3) { rand } }

      # eager
      w0 = [[0.1] * 3] * 5
      b0 = [0.2] * 3
      eager_w = eager_b = nil
      tf.with_tape do |tape|
        x = tf.constant(xs)
        y_t = tf.constant(ys)
        w = tf.variable(tf.constant(w0), name: "w")
        b = tf.variable(tf.constant(b0), name: "b")
        loss = tf.reduce_mean(tf.square(tf.matmul(x, w) + b - y_t))
        eager_w, eager_b = tape.gradients(loss, [w, b], loss.value)
      end

      # symbolic (deferred)
      tf.reset_default_graph
      tf.disable_eager_execution
      xr = tf.constant(xs)
      yr = tf.constant(ys)
      wr = tf.constant(w0)
      br = tf.constant(b0)
      loss2 = tf.reduce_mean(tf.square(tf.matmul(xr, wr) + br - yr))
      sym = tf.session.run(tf.gradients(loss2, [wr, br]))

      diff = eager_w.flatten.zip(sym[0].flatten).collect { |a, c| (a - c).abs }.max
      expect(diff).to be < 1e-6
      diff = eager_b.flatten.zip(sym[1].flatten).collect { |a, c| (a - c).abs }.max
      expect(diff).to be < 1e-6
    end

    it "trains a dense net with tape gradients and assign" do
      srand 99
      xs = Array.new(16) { Array.new(4) { rand } }
      ys = Array.new(16) { Array.new(2) { rand } }

      x = tf.constant(xs)
      y = tf.constant(ys)
      w = tf.variable(tf.truncated_normal([4, 2], stddev: 0.5), name: "w")
      loss = nil

      initial = nil
      20.times do
        tf.with_tape do |tape|
          loss = tf.reduce_mean(tf.square(tf.matmul(x, w) - y))
          initial ||= loss.value
          gw = tape.gradients(loss, [w], loss.value)[0]
          wv = w.value
          w.assign(wv.each_with_index.collect { |row, i| row.each_with_index.collect { |v, j| v - 0.5 * gw[i][j] } })
        end
      end

      expect(loss.value).to be < initial
    end

    it "apply_tape_gradients with adam matches the graph-mode optimizer exactly" do
      srand 7
      xs = Array.new(16) { Array.new(4) { rand } }
      ys = Array.new(16) { Array.new(2) { rand } }
      w0 = Array.new(4) { Array.new(2) { rand } }
      b0 = Array.new(2) { rand }

      x = tf.constant(xs)
      y = tf.constant(ys)
      w = tf.variable(tf.constant(w0), name: "w")
      b = tf.variable(tf.constant(b0), name: "b")
      opt = TensorStream::Train::AdamOptimizer.new(0.05)
      15.times do
        tf.with_tape do |tape|
          loss = tf.reduce_mean(tf.square(tf.matmul(x, w) + b - y))
          grads = tape.gradients(loss, [w, b], loss.value)
          opt.apply_tape_gradients(grads.zip([w, b]))
        end
      end
      eager_w, eager_b = w.value, b.value

      # same data/init/optimizer in deferred mode: variables must match
      tf.reset_default_graph
      tf.disable_eager_execution
      xr = tf.constant(xs)
      yr = tf.constant(ys)
      wr = tf.variable(tf.constant(w0), name: "w")
      br = tf.variable(tf.constant(b0), name: "b")
      loss2 = tf.reduce_mean(tf.square(tf.matmul(xr, wr) + br - yr))
      train = TensorStream::Train::AdamOptimizer.new(0.05).minimize(loss2)
      sess = tf.session
      sess.run(tf.global_variables_initializer)
      15.times { sess.run(train) }

      diff = eager_w.flatten.zip(sess.run(wr).flatten).collect { |a, c| (a - c).abs }.max
      expect(diff).to be < 1e-9
      diff = eager_b.flatten.zip(sess.run(br).flatten).collect { |a, c| (a - c).abs }.max
      expect(diff).to be < 1e-9
    end

    it "apply_tape_gradients raises outside eager mode" do
      tf.disable_eager_execution
      opt = TensorStream::Train::GradientDescentOptimizer.new(0.1)
      grad_pair = [[[1.0, 1.0]], tf.constant([[1.0, 1.0]])]
      expect { opt.apply_tape_gradients([grad_pair]) }.to raise_error(/requires eager execution/)
    end
  end
end
