require "spec_helper"

RSpec.describe "layers api" do
  let(:tf) { TensorStream }

  before(:each) do
    tf.enable_eager_execution
  end

  describe "dense" do
    it "computes activation(input @ kernel + bias) with constant initializers" do
      x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
      k = tf.constant([[1.0, 0.0], [0.0, 1.0]])
      b = tf.constant([10.0, 20.0])
      y = tf.layers.dense(x, 2, name: "l1", kernel_initializer: k, bias_initializer: b)
      expect(y.value).to eq([[11.0, 22.0], [13.0, 24.0]])
    end

    it "applies symbol activations" do
      x = tf.constant([[2.0]])
      y = tf.layers.dense(x, 1, name: "l2",
        kernel_initializer: tf.constant([[1.0]]), bias_initializer: tf.constant([0.0]),
        activation: :sigmoid)
      expect(y.value.first.first).to be_within(1e-9).of(1.0 / (1.0 + Math.exp(-2.0)))
    end

    it "creates trainable kernel/bias variables and reuses them by name" do
      x = tf.constant([[1.0]])
      y1 = tf.layers.dense(x, 2, name: "l3")
      vars = tf.get_default_graph.layer_variables["l3"]
      expect(vars.size).to eq(2)
      expect(vars.all?(&:trainable?)).to eq(true)

      y2 = tf.layers.dense(x, 2, name: "l3")
      expect(tf.get_default_graph.layer_variables["l3"]).to equal(vars)
      expect(tf.get_default_graph.get_collection(TensorStream::GraphKeys::TRAINABLE_VARIABLES).size).to eq(2)
    end

    it "auto-names layers uniquely" do
      x = tf.constant([[1.0]])
      tf.layers.dense(x, 1)
      tf.layers.dense(x, 1)
      expect(tf.get_default_graph.layer_variables.size).to eq(2)
    end
  end

  describe "fit_eager" do
    it "raises outside eager mode" do
      tf.disable_eager_execution
      expect { tf.fit_eager(tf.train.adam_optimizer(0.1), steps: 1) { tf.constant(1.0) } }.to raise_error(/requires eager execution/)
    end

    it "trains a two layer network to lower loss" do
      skip "fit_eager requires numo-narray" unless TensorStream::Autodiff.enabled?

      srand 5
      xs = Array.new(32) { Array.new(4) { rand } }
      # learnable target: y = x @ W_true + b_true
      w_true = [[1.0, 0.5], [0.0, 2.0], [-1.0, 1.0], [0.5, -0.25]]
      ys = xs.collect { |row|
        Array.new(2) { |j| row.each_with_index.sum { |v, i| v * w_true[i][j] } + [0.3, -0.1][j] }
      }
      x = tf.constant(xs)
      y = tf.constant(ys)

      losses = tf.fit_eager(tf.train.adam_optimizer(0.05), steps: 60) do
        h = tf.layers.dense(x, 8, name: "h", activation: :relu)
        out = tf.layers.dense(h, 2, name: "out")
        tf.reduce_mean(tf.square(out - y))
      end

      expect(losses.first).to be > losses.last
      expect(losses.last).to be < 0.5 * losses.first
    end

    it "trains a classifier with softmax cross entropy and evaluates via argmax" do
      skip "fit_eager requires numo-narray" unless TensorStream::Autodiff.enabled?

      srand 3
      xs = Array.new(60) { Array.new(4) { rand } }
      w_true = [[2.0, -1.0, 0.0], [0.0, 1.0, 2.0], [-2.0, 0.5, 1.0], [1.0, 1.0, -2.0]]
      ys = xs.collect { |row|
        scores = (0..2).collect { |j| row.each_with_index.sum { |v, i| v * w_true[i][j] } }
        best = scores.index(scores.max)
        [best.zero? ? 1.0 : 0.0, best == 1 ? 1.0 : 0.0, best == 2 ? 1.0 : 0.0]
      }

      x = tf.constant(xs)
      y = tf.constant(ys)
      losses = tf.fit_eager(tf.train.adam_optimizer(0.05), steps: 80) do
        h = tf.layers.dense(x, 8, name: "h", activation: :relu)
        logits = tf.layers.dense(h, 3, name: "out")
        tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits_v2(labels: y, logits: logits))
      end

      expect(losses.first).to be > losses.last
      expect(losses.last).to be < 0.7 * losses.first

      # evaluate the trained model with argmax
      hv = tf.get_default_graph.layer_variables["h"].collect(&:value)
      ov = tf.get_default_graph.layer_variables["out"].collect(&:value)
      logits = tf.matmul(tf.nn.relu(tf.matmul(x, tf.constant(hv[0])) + tf.constant(hv[1])),
        tf.constant(ov[0])) + tf.constant(ov[1])
      preds = tf.argmax(logits, 1).value
      labels = ys.collect { |r| r.index(1.0) }
      accuracy = preds.each_with_index.count { |p, i| p == labels[i] }.to_f / ys.size
      expect(accuracy).to be > 0.8
    end

    it "matches graph-mode training on the same model step for step" do
      skip "fit_eager requires numo-narray" unless TensorStream::Autodiff.enabled?

      srand 11
      xs = Array.new(16) { Array.new(3) { rand } }
      ys = Array.new(16) { Array.new(2) { rand } }
      k0 = Array.new(3) { Array.new(2) { rand } }
      b0 = [0.5, -0.5]

      # eager: layers + fit_eager
      x = tf.constant(xs)
      y = tf.constant(ys)
      adam = tf.train.adam_optimizer(0.05)
      eager_losses = tf.fit_eager(adam, steps: 10) do
        out = tf.layers.dense(x, 2, name: "lin",
          kernel_initializer: tf.constant(k0), bias_initializer: tf.constant(b0))
        tf.reduce_mean(tf.square(out - y))
      end
      eager_kernel = tf.get_default_graph.layer_variables["lin"][0].value

      # deferred: same model, symbolic gradients, same optimizer
      tf.reset_default_graph
      tf.disable_eager_execution
      xr = tf.constant(xs)
      yr = tf.constant(ys)
      wr = tf.variable(tf.constant(k0), name: "lin_kernel")
      br = tf.variable(tf.constant(b0), name: "lin_bias")
      loss = tf.reduce_mean(tf.square(tf.matmul(xr, wr) + br - yr))
      train = TensorStream::Train::AdamOptimizer.new(0.05).minimize(loss)
      sess = tf.session
      sess.run(tf.global_variables_initializer)
      graph_losses = 10.times.collect { sess.run([train, loss])[1] }

      eager_losses.zip(graph_losses).each do |a, c|
        expect(a).to be_within(1e-9).of(c)
      end
      diff = eager_kernel.flatten.zip(sess.run(wr).flatten).collect { |a, c| (a - c).abs }.max
      expect(diff).to be < 1e-9
    end
  end
end
