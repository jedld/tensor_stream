#!/usr/bin/env ruby
# Eager mode benchmarks: overhead vs deferred execution, and tape training
# throughput. Usage: bundle exec ruby bench/eager_bench.rb
require "benchmark"
require "tensor_stream"

tf = TensorStream
srand 42

def rand_matrix(rows, cols)
  Array.new(rows) { Array.new(cols) { rand } }
end

def timed(label)
  t = Benchmark.realtime { yield }
  puts format("%-40s %8.1f ms", label, t * 1000)
end

N = 100
M = 50
DATA = rand_matrix(N, M)
CHAIN = 20

# deferred: one graph, many runs (graph reused, the deferred sweet spot)
tf.disable_eager_execution
x = tf.placeholder(:float32, shape: [N, M])
y = x
CHAIN.times { y = tf.sigmoid(y * 1.01) }
sess = tf.session
timed("deferred chain #{CHAIN} ops #{N}x#{M} (per run)") { 3.times { sess.run(y, feed_dict: {x => DATA}) } }

# eager: rebuild each iteration (constants recreate inputs, matching op churn)
timed("eager chain #{CHAIN} ops #{N}x#{M} (per build)") do
  3.times do
    tf.reset_default_graph
    tf.enable_eager_execution
    xe = tf.constant(DATA)
    ye = xe
    CHAIN.times { ye = tf.sigmoid(ye * 1.01) }
    ye.value
  end
end

# eager training throughput: dense net via layers + fit_eager (tape grads)
tf.reset_default_graph
tf.enable_eager_execution
unless TensorStream::Autodiff.enabled?
  puts "tape training skipped: numo-narray not installed"
  exit
end

xs = rand_matrix(N, M)
ys = Array.new(N) { Array.new(10) { rand } }
xa = tf.constant(xs)
ya = tf.constant(ys)
opt = tf.train.adam_optimizer(0.05)
timed("eager fit_eager adam 20 steps #{N}x#{M}->10") do
  tf.fit_eager(opt, steps: 20) do
    h = tf.layers.dense(xa, 32, name: "h", activation: :relu)
    out = tf.layers.dense(h, 10, name: "out")
    tf.reduce_mean(tf.square(out - ya))
  end
end

# graph mode equivalent for reference (symbolic gradients)
tf.reset_default_graph
tf.disable_eager_execution
xr = tf.constant(xs)
yr = tf.constant(ys)
wr = tf.variable(tf.truncated_normal([M, 32], stddev: 0.1), name: "w1")
br = tf.variable(tf.zeros([32]), name: "b1")
w2 = tf.variable(tf.truncated_normal([32, 10], stddev: 0.1), name: "w2")
b2 = tf.variable(tf.zeros([10]), name: "b2")
h = tf.nn.relu(tf.matmul(xr, wr) + br)
out = tf.matmul(h, w2) + b2
loss = tf.reduce_mean(tf.square(out - yr))
train = TensorStream::Train::AdamOptimizer.new(0.05).minimize(loss)
s2 = tf.session
s2.run(tf.global_variables_initializer)
timed("deferred symbolic adam 20 steps #{N}x#{M}->10") { 20.times { s2.run(train) } }
